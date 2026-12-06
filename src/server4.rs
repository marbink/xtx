//! Qwen4 (qwen4exp) behind `xtx serve`: the HTTP layer, request handlers, SSE and cancellation of server.rs, with the
//! Qwen4 engine: chat4.rs (template + upstream request handling), grammar4.rs (non-lazy upstream grammar, prefilled with
//! the generation-prompt tokens), toolparse.rs Qwen4 mode, batched prefill, MTP rounds (q4spec.rs, default 2 drafts)
//! or plain decode steps. Sampling as llama-server (section 16 of docs/QWEN4.md): temperature 0 without penalties = the
//! greedy argmax path (unchanged); otherwise the Qwen3.6 device sampler chain on the prefill / decode logits and on every
//! verify row of an MTP round (RNG = f(seed, position): a seeded request emits the same tokens with or without MTP; a
//! draft is accepted iff it equals the target's sample, so the emitted tokens follow the target distribution exactly).
//! The grammar is checked on every emitted token: a rejected draft is replaced by the masked choice (greedy: masked
//! argmax; sampled: the chain again on the masked row, independent RNG stream) of its verify row and the round rolled
//! back to it (Q4::spec_fixup), a rejected next token by the masked choice of its row.
//! Prompt cache (section 17): a device pool of recurrent-state snapshots (GDN conv + state, PLE ring, MTP pending row;
//! Q4::state_regions) taken where the prompt prefill ends and at the Opt 10 anchors (end of the first message, the
//! divergence point, every --anchor-interval tokens); a request whose prompt extends a live snapshot's prefix resumes
//! there (KV, MTP KV, indexer and pooled-key caches are position-indexed). A sequence the device leaves is kept in host
//! RAM (KV + indexer caches of its prefix + the snapshot; Q4::kv_regions) within --cache-ram MB (hard cap, LRU), and a
//! later request that extends it is restored from there instead of prefilled again.
use super::*;
use crate::grammar4::Toks4;
use crate::q4model::{Decoder, Spec as Spec4, Q4};

struct Snap4 { pos: usize, valid: bool, buf: DevBuf, toks: Vec<i32>, used: u64 }

fn pa(ptr: *mut c_void, off: usize) -> *mut c_void { unsafe { (ptr as *mut u8).add(off) as *mut c_void } }

pub(super) struct Engine4<'a, 'g> {
    m: &'a Q4<'g>, h: &'a Hip, tk: &'a Tokenizer, k: Toks4, gv: GVocab, spec: Option<Spec4>, dec: Decoder, ub: usize,
    cur: Vec<i32>, snaps: Vec<Snap4>, clock: u64, eog: Vec<i32>, sh: Arc<Shared>, log: bool,
    vram_base: usize, vram_peak: usize, total: usize,
    force_tc: bool, n_req: u64, n_fixups: u64, n_rollbacks: u64, n_cancel: u64, n_err: u64, hits: u64, misses: u64, reused_tokens: u64,
}

/// argmax over the tokens whose bit is set (lowest id on ties, as the device argmax)
fn masked_argmax(row: &[f32], bits: &[u32]) -> Option<i32> {
    let mut best: Option<(f32, usize)> = None;
    for (t, &x) in row.iter().enumerate() {
        if bits[t / 32] >> (t % 32) & 1 == 0 { continue; }
        if best.map(|b| x > b.0).unwrap_or(true) { best = Some((x, t)); }
    }
    best.map(|b| b.1 as i32)
}

impl<'a, 'g> Engine4<'a, 'g> {
    fn live(&self, i: usize) -> bool { let s = &self.snaps[i]; s.valid && s.pos <= self.cur.len() && s.toks[..] == self.cur[..s.pos] }
    fn snap_copy(&self, i: usize, save: bool) -> Result<()> {
        let mut off = 0;
        let b = &self.snaps[i].buf;
        for (ptr, len) in self.m.state_regions() {
            if off + len > b.bytes { bail!("snapshot buffer too small"); }
            if save { self.h.d2d_raw(pa(b.ptr, off), ptr, len)?; } else { self.h.d2d_raw(ptr, pa(b.ptr, off), len)?; }
            off += len;
        }
        self.h.sync()
    }
    fn take_snapshot(&mut self, pos: usize) -> Result<()> {
        if self.snaps.is_empty() { return Ok(()); }
        self.clock += 1;
        if let Some(i) = (0..self.snaps.len()).find(|&i| self.snaps[i].pos == pos && self.live(i)) { self.snaps[i].used = self.clock; return Ok(()); }
        let i = (0..self.snaps.len()).min_by_key(|&i| (self.live(i), self.snaps[i].used)).unwrap();
        self.snap_copy(i, true)?;
        let toks = self.cur[..pos].to_vec();
        let s = &mut self.snaps[i];
        s.pos = pos; s.valid = true; s.toks = toks; s.used = self.clock;
        Ok(())
    }
    /// resume at the longest live snapshot inside the prompt's common prefix with the device sequence (< prompt.len()),
    /// else start from an empty sequence; returns the reused length
    fn prepare(&mut self, prompt: &[i32]) -> Result<usize> {
        let l = lcp(prompt, &self.cur).min(prompt.len() - 1);
        let best = (0..self.snaps.len()).filter(|&i| self.snaps[i].pos > 0 && self.snaps[i].pos <= l && self.live(i)).max_by_key(|&i| self.snaps[i].pos);
        self.clock += 1;
        if let Some(i) = best {
            let pos = self.snaps[i].pos;
            self.snap_copy(i, false)?;
            self.m.set_pos(self.h, pos)?;
            self.snaps[i].used = self.clock;
            self.cur.truncate(pos);
            self.hits += 1; self.reused_tokens += pos as u64;
            return Ok(pos);
        }
        self.m.reset(self.h)?;
        self.cur.clear();
        self.misses += 1;
        Ok(0)
    }
    fn reset_all(&mut self) -> Result<()> { for s in self.snaps.iter_mut() { s.valid = false; } self.cur.clear(); self.m.reset(self.h) }
    /// the grammar's choice for a row whose own choice it rejects: greedy = masked argmax of the host row; sampled = the
    /// device chain on the masked row (dev: None = decode / prefill logits, Some(r) = verify row r; pos = the token's
    /// position, its RNG position)
    fn fix(&mut self, g: &ToolGrammar, samp: bool, row: &dyn Fn() -> Result<Vec<f32>>, dev: Option<usize>, pos: usize) -> Result<i32> {
        let bits = g.mask(&self.gv);
        self.n_fixups += 1;
        if samp {
            if !bits.iter().any(|&b| b != 0) { bail!("tool-call grammar allows no token"); }
            return self.m.masked_sample(self.h, dev, &bits, pos);
        }
        masked_argmax(&row()?, &bits).context("tool-call grammar allows no token")
    }

    fn generate(&mut self, r: &GenReq, mut grammar: Option<ToolGrammar>, cancel: &AtomicBool, on_step: &mut dyn FnMut(Step) -> bool) -> Result<GenOut> {
        let (m, h) = (self.m, self.h);
        let p = r.prompt.len();
        if p == 0 { return Err(bad("empty prompt")); }
        if p >= m.ctx {
            return Err(anyhow::Error::new(ReqError { code: 400, ty: "exceed_context_size_error",
                msg: format!("request ({p} tokens) exceeds the available context size ({} tokens), try increasing it", m.ctx),
                extra: json!({"n_prompt_tokens": p, "n_ctx": m.ctx}) }));
        }
        if let Some(&bad_id) = r.prompt.iter().find(|&&t| t < 0 || t as usize >= self.tk.n_vocab()) { return Err(bad(format!("invalid token id {bad_id} in prompt"))); }
        let t0 = Instant::now();
        let reused = self.prepare(&r.prompt)?;
        if reused < p - 1 {
            let mut at = reused;
            while at < p - 1 {
                if cancel.load(Ordering::SeqCst) {
                    self.cur.truncate(at.min(self.cur.len()));
                    return Ok(GenOut { toks: vec![], text: String::new(), finish: "cancelled", stop_word: String::new(), probs: vec![],
                        t: Timing { prompt_n: 0, cache_n: reused, prompt_ms: 0.0, gen_n: 0, gen_ms: 0.0, draft_n: 0, draft_acc: 0 } });
                }
                let end = (at + 4 * self.ub.max(1)).min(p - 1);
                m.prefill(h, &r.prompt[..at], &r.prompt[at..end], None, None)?;
                self.cur.extend_from_slice(&r.prompt[at..end]);
                at = end;
            }
            self.take_snapshot(p - 1)?;
        }
        let samp = m.set_sampling(h, &r.samp)?;
        m.prefill(h, &r.prompt[..p - 1], &r.prompt[p - 1..], None, None)?;
        self.cur.push(r.prompt[p - 1]);
        let mut first = if samp { m.sample_first(h, &r.prompt)? } else { m.read_i32(h, "tok")? };
        let mut probs: Vec<TokProb> = vec![];
        let mut row0: Option<Vec<f32>> = if r.n_probs > 0 { Some(m.logits(h)?) } else { None };
        if let Some(g) = grammar.as_mut() {
            // test hook: the first token forced to <tool_call> (a partial model never emits it; upstream's required-mode
            // grammar allows content before the call)
            if std::mem::take(&mut self.force_tc) && first != self.k.tc as i32 && g.allows(&self.gv, self.k.tc as i32) {
                first = self.k.tc as i32;
                m.set_token(h, first)?;
                self.n_fixups += 1;
            }
            if !g.allows(&self.gv, first) {
                if row0.is_none() && !samp { row0 = Some(m.logits(h)?); }
                let r0 = row0.clone();
                first = self.fix(g, samp, &|| Ok(r0.clone().unwrap()), None, p)?;
                m.set_token(h, first)?;
            }
            g.accept(&self.gv, first)?;
        }
        if r.n_probs > 0 { probs.push(row_probs(row0.as_ref().unwrap(), first, r.n_probs)); }
        let prompt_ms = t0.elapsed().as_secs_f64() * 1e3;
        let t1 = Instant::now();
        let stops: Vec<i32> = if r.ignore_eos { vec![] } else { self.eog.clone() };
        let mut seq: Vec<i32> = r.prompt.clone();   // committed tokens (positions 0..seq.len())
        let mut pending = first;                    // emitted, not yet committed
        let mut emit = vec![first];
        let mut out: Vec<i32> = vec![];
        let mut bytes: Vec<u8> = vec![];
        let (mut finish, mut stop_word, mut stop_cut) = ("length", String::new(), None::<usize>);
        let mut dec = Utf8Inc::default();
        let mut n_probs_sent = 0usize;
        if let Some(sp) = self.spec.as_mut() { m.spec_start(h)?; sp.reset(); sp.pol.reset_stats(); }
        'outer: loop {
            for &t in &emit {
                if stops.contains(&t) { finish = "stop"; break 'outer; }
                out.push(t);
                if r.q4text { crate::toolparse::q4_push(self.tk, &self.k, t, &mut bytes); } else { bytes.extend(self.tk.token_bytes(t)); }
                if out.len() >= r.max_new { break; }
            }
            let old_len = dec.text.len();
            dec.feed(&bytes);
            let text_now = dec.text.as_str();
            if let Some((cut, w)) = first_stop(text_now, old_len, &r.stops) { stop_cut = Some(cut); stop_word = w.clone(); finish = "stop"; break; }
            if out.len() >= r.max_new { break; }
            // only EOG can follow a complete tool-call grammar (llama.cpp samples it next)
            if grammar.as_ref().map(|g| g.g.finished()).unwrap_or(false) { finish = "stop"; break; }
            let hold = r.stops.iter().map(|s| partial_stop(text_now, s)).max().unwrap_or(0);
            if !on_step(Step { text: &text_now[..text_now.len() - hold], probs: &probs[n_probs_sent..], n_tokens: out.len() }) || cancel.load(Ordering::SeqCst) {
                finish = "cancelled"; break;
            }
            n_probs_sent = probs.len();
            if seq.len() + 1 >= m.ctx { break; }
            if r.test_delay_ms > 0 { std::thread::sleep(Duration::from_millis(r.test_delay_ms)); }
            if let Some(sp) = self.spec.as_mut() {
                let (em, mut nx) = sp.round(m, h, &seq, pending, None)?;
                let (nd, n) = (sp.last_nd, em.len() - 1);
                let mut new_emit: Vec<i32> = vec![];
                let mut committed = em.len();
                let mut rows: Vec<Vec<f32>> = vec![];
                if r.n_probs > 0 { for k in 0..=n { rows.push(m.verify_logits(h, k)?); } }
                let row = |k: usize, rows: &Vec<Vec<f32>>| -> Result<Vec<f32>> { if k < rows.len() { Ok(rows[k].clone()) } else { m.verify_logits(h, k) } };
                let mut done = false;
                if let Some(g) = grammar.as_mut() {
                    for k in 1..=n {
                        if g.allows(&self.gv, em[k]) {
                            g.accept(&self.gv, em[k])?;
                            new_emit.push(em[k]);
                            if g.g.finished() { committed = k + 1; done = true; break; }
                            continue;
                        }
                        // draft k rejected by the grammar: commit em[..k] (pending + k - 1 drafts), the masked choice
                        // of verify row k - 1 becomes the pending token
                        let t = if samp {
                            let bits = g.mask(&self.gv);
                            self.n_fixups += 1;
                            if !bits.iter().any(|&b| b != 0) { bail!("tool-call grammar allows no token"); }
                            m.masked_sample(h, Some(k - 1), &bits, seq.len() + k)?
                        } else {
                            let rk = row(k - 1, &rows)?;
                            let bits = g.mask(&self.gv);
                            self.n_fixups += 1;
                            masked_argmax(&rk, &bits).context("tool-call grammar allows no token")?
                        };
                        m.spec_fixup(h, nd, n, k - 1, t)?;
                        self.n_rollbacks += 1;
                        g.accept(&self.gv, t)?;
                        new_emit.push(t);
                        committed = k; nx = t; done = true;
                        break;
                    }
                    if !done {
                        if !g.allows(&self.gv, nx) {
                            let bits = g.mask(&self.gv);
                            self.n_fixups += 1;
                            nx = if samp {
                                if !bits.iter().any(|&b| b != 0) { bail!("tool-call grammar allows no token"); }
                                m.masked_sample(h, Some(n), &bits, seq.len() + n + 1)?
                            } else {
                                let rn = row(n, &rows)?;
                                masked_argmax(&rn, &bits).context("tool-call grammar allows no token")?
                            };
                            m.spec_fixup(h, nd, n, n, nx)?;
                        }
                        g.accept(&self.gv, nx)?;
                        new_emit.push(nx);
                    }
                } else {
                    new_emit.extend_from_slice(&em[1..]);
                    new_emit.push(nx);
                }
                if r.n_probs > 0 {
                    for (j, &t) in new_emit.iter().enumerate() { probs.push(row_probs(&rows[j.min(n)], t, r.n_probs)); }
                }
                seq.extend_from_slice(&em[..committed]);
                pending = nx;
                emit = new_emit;
            } else {
                seq.push(pending);
                if samp { m.sample_pre(h)?; }
                self.dec.step(m, h, &seq)?;
                if samp { m.sample_tok(h)?; }
                h.stream_sync()?;
                let mut t = m.host_tok();
                let mut row: Option<Vec<f32>> = if r.n_probs > 0 { Some(m.logits(h)?) } else { None };
                if let Some(g) = grammar.as_mut() {
                    if !g.allows(&self.gv, t) {
                        if row.is_none() && !samp { row = Some(m.logits(h)?); }
                        let r1 = row.clone();
                        t = self.fix(g, samp, &|| Ok(r1.clone().unwrap()), None, seq.len())?;
                        m.set_token(h, t)?;
                    }
                    g.accept(&self.gv, t)?;
                }
                if r.n_probs > 0 { probs.push(row_probs(row.as_ref().unwrap(), t, r.n_probs)); }
                pending = t;
                emit = vec![t];
            }
        }
        let (dr, ac) = if self.spec.is_some() { let s = m.spec_stats(h)?; m.spec_end(h)?; s } else { (0, 0) };
        h.sync()?;
        let gen_ms = t1.elapsed().as_secs_f64() * 1e3;
        self.cur = seq;
        let used = self.total - h.mem_info()?.0;
        self.vram_peak = self.vram_peak.max(used);
        let mut text = String::from_utf8_lossy(&bytes).into_owned();
        if let Some(c) = stop_cut { text.truncate(c); }
        probs.truncate(out.len());
        if self.log { println!("request: prompt {p} tokens (reused {reused}), generated {} tokens, finish {finish}, drafted {dr} accepted {ac}, grammar {}, {}",
                               out.len(), if grammar.is_some() { "on" } else { "off" }, if samp { "sampled" } else { "greedy" }); }
        Ok(GenOut { toks: out.clone(), text, finish, stop_word, probs,
            t: Timing { prompt_n: p - reused, cache_n: reused, prompt_ms, gen_n: out.len(), gen_ms, draft_n: dr, draft_acc: ac } })
    }
}

impl<'a, 'g> Eng<'a> for Engine4<'a, 'g> {
    fn tk(&self) -> &'a Tokenizer { self.tk }
    fn sh(&self) -> &Arc<Shared> { &self.sh }
    fn count_cancel(&mut self) { self.n_cancel += 1; }
    fn chat_setup(&mut self, b: &Value) -> Result<ChatSetup> {
        // test hook (partial models never emit <tool_call>): tool_choice required (the prompt does not depend on it) and
        // the first token forced to <tool_call> (generate)
        let forced;
        self.force_tc = false;
        let b = if b.get("xtx_test_grammar_active").and_then(|v| v.as_bool()).unwrap_or(false) && b.get("tools").is_some() {
            self.force_tc = true;
            let mut c = b.clone(); c["tool_choice"] = json!("required"); forced = c; &forced
        } else { b };
        let ap = crate::chat4::apply(b, &self.k).map_err(|x| bad(format!("{x:#}")))?;
        let prompt = self.tk.encode(&ap.prompt, true);
        let info = if ap.choice_none { None } else { ToolsInfo::from_request_q4(b).map(|i| i.retain(&ap.allowed)) };
        let grammar = match &ap.grammar {
            Some(gb) => {
                let mut g = ToolGrammar::new(gb, -1).map_err(|x| bad(format!("{x:#}")))?;
                g.awaiting = false;
                for t in crate::chat4::prefill_tokens(self.tk, &ap.gen_prompt) { g.accept(&self.gv, t)?; }
                Some(g)
            }
            None => None,
        };
        Ok(ChatSetup { prompt, thinking: true, info, grammar, q4_prefix: Some(ap.parse_prefix) })
    }
    fn gen(&mut self, r: &GenReq, g: Option<ToolGrammar>, cancel: &AtomicBool, on_step: &mut dyn FnMut(Step) -> bool) -> Result<GenOut> {
        self.generate(r, g, cancel, on_step)
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn serve(a: &[String], path: &str, host: String, port: u16, ctx: usize, ub: usize, cache_ram: usize, nsnap: usize, budget: usize,
                    vram_limit: usize, nd: usize, log: bool) -> Result<()> {
    let g = crate::q4cmd::open(a, path)?;
    let tk = Tokenizer::from_gguf(&g)?;
    let k = Toks4::from_tokenizer(&tk)?;
    let name = argv(a, &["-a", "--alias"]).or_else(|| std::env::var("LLAMA_ARG_ALIAS").ok().filter(|s| !s.is_empty())).unwrap_or_else(|| std::path::Path::new(path).file_name().unwrap().to_string_lossy().into_owned());
    // sampling defaults of requests that leave a field out (llama-server): flags > GGUF general.sampling.* > llama.cpp
    let defaults = sampling_defaults(a, &g);
    println!("sampling defaults: temperature {}, top_k {}, top_p {}, min_p {}, repeat_penalty {} (last {}), presence {}, frequency {}",
             defaults.temp, defaults.top_k, defaults.top_p, defaults.min_p, defaults.rep, defaults.last_n, defaults.pres, defaults.freq);
    let sh = Arc::new(Shared { tk: OnceLock::new(), model_name: name, ctx, info: Mutex::new(json!({})), state: AtomicU8::new(LOADING),
        queued: AtomicUsize::new(0), busy: AtomicBool::new(false), defaults, dv: Mutex::new(json!({"enabled": false})), prof: Mutex::new(json!({"running": false})) });
    let _ = sh.tk.set(Tokenizer::from_gguf(&g)?);
    let (jtx, jrx): (Sender<Job>, Receiver<Job>) = channel();
    let listener = TcpListener::bind((host.as_str(), port)).with_context(|| format!("bind {host}:{port}"))?;
    {
        let sh = sh.clone();
        std::thread::spawn(move || {
            for st in listener.incoming().flatten() {
                let (tx, sh) = (jtx.clone(), sh.clone());
                std::thread::spawn(move || { let _ = handle_conn(st, tx, sh); });
            }
        });
    }
    println!("xtx serve (Qwen4): listening on {host}:{port}, loading {path}");
    let h = Hip::new()?;
    let (free0, total) = h.mem_info()?;
    println!("VRAM before load: device used {} MB of {} MB (all processes)", (total - free0) >> 20, total >> 20);
    let layers = opt(a, "--layers").map(|v| v.split(',').map(|x| x.parse().unwrap()).collect());
    let m = Q4::new(&h, &g, path, layers, ctx, flag(a, "--stream"), budget, ub, crate::q4cmd::ple_mode(a)?, nd > 0)?;
    let graphs = !m.stream && !flag(a, "--no-graph");
    let dec = Decoder::new(&m, &h, graphs)?;
    let spec = if nd > 0 {
        let dh = m.draft_head_args(&h, a)?;
        let sp = Spec4::new(&m, &h, nd, graphs)?.with_draft(dh)?.with_policy(a, "off")?;
        println!("mtp: {nd} drafts per round ({})", sp.pol.describe());
        Some(sp)
    } else { None };
    let snap_bytes: usize = m.state_regions().iter().map(|r| r.1).sum();
    let room = budget.saturating_sub(m.plan_mb) << 20;
    let nsnap = if nsnap * snap_bytes > room { let k = room / snap_bytes.max(1); println!("prompt cache: --snapshots {nsnap} does not fit --budget-mb {budget}: {k}"); k } else { nsnap };
    let mut snaps = vec![];
    for _ in 0..nsnap { snaps.push(Snap4 { pos: 0, valid: false, buf: h.alloc(snap_bytes)?, toks: vec![], used: 0 }); }
    let snap_mb = snap_bytes as f64 / 1048576.0;
    println!("prompt cache: {nsnap} device snapshots x {snap_mb:.1} MB (GDN conv + state, PLE ring, MTP row); host RAM cache: not implemented for Qwen4 (--cache-ram {cache_ram} ignored)");
    let used_load = total - h.mem_info()?.0;
    println!("VRAM after load: device used {} MB, xtx {} MB", used_load >> 20, (used_load - (total - free0)) >> 20);
    if vram_limit > 0 && (used_load >> 20) > vram_limit { bail!("device VRAM after load {} MB > --vram-limit-mb {vram_limit}", used_load >> 20); }
    let eog = tk.eog_ids();
    let gv = GVocab::new(tk.pieces(), &eog);
    *sh.info.lock().unwrap() = json!({"model": "qwen4", "vram_before_load_mb": (total - free0) >> 20, "vram_after_load_mb": used_load >> 20,
        "xtx_vram_after_load_mb": (used_load - (total - free0)) >> 20, "mtp": nd, "ctx": ctx, "ub": ub, "snapshots": nsnap,
        "snapshot_mb": (snap_mb * 10.0).round() / 10.0, "cache_ram_mb": 0, "sampling": "llama.cpp chain (penalties, top_k, top_p, min_p, temperature); greedy path at temperature 0"});
    let mut e = Engine4 { m: &m, h: &h, tk: &tk, k, gv, spec, dec, ub, cur: vec![], snaps, clock: 0, eog, sh: sh.clone(), log, force_tc: false,
        vram_base: total - free0, vram_peak: used_load, total, n_req: 0, n_fixups: 0, n_rollbacks: 0, n_cancel: 0, n_err: 0, hits: 0, misses: 0, reused_tokens: 0 };
    unsafe { signal(15, on_signal); signal(2, on_signal); }
    sh.state.store(READY, Ordering::SeqCst);
    println!("xtx serve (Qwen4): ready (ctx {ctx}, ub {ub}, mtp {nd}, prompt cache: {nsnap} device snapshots)");
    loop {
        if STOP.load(Ordering::SeqCst) { println!("xtx serve: stopping (signal)"); std::process::exit(0); }
        let job = match jrx.recv_timeout(Duration::from_millis(250)) { Ok(j) => j, Err(RecvTimeoutError::Timeout) => continue, Err(RecvTimeoutError::Disconnected) => break };
        sh.queued.fetch_sub(1, Ordering::SeqCst);
        if matches!(job.kind, Kind::Prof | Kind::DvReload | Kind::DvReset) {
            job.tx.send(Out::Done(501, err_of(501, "not supported for Qwen4"))).ok();
            continue;
        }
        if job.cancel.load(Ordering::SeqCst) { e.n_cancel += 1; continue; }
        sh.busy.store(true, Ordering::SeqCst);
        e.n_req += 1;
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| match job.kind {
            Kind::Chat => chat_job(&mut e as &mut dyn Eng, &job.body, &job.tx, &job.cancel),
            Kind::Native => completion_job(&mut e as &mut dyn Eng, &job.body, &job.tx, &job.cancel, false),
            Kind::OaiText => completion_job(&mut e as &mut dyn Eng, &job.body, &job.tx, &job.cancel, true),
            _ => Ok(()),
        }));
        let r = match r { Ok(r) => r, Err(p) => Err(anyhow::anyhow!("internal error: {}", p.downcast_ref::<String>().cloned().or_else(|| p.downcast_ref::<&str>().map(|s| s.to_string())).unwrap_or_default())) };
        if let Err(err) = r {
            let (code, body) = match err.downcast_ref::<ReqError>() {
                Some(re) => { let mut v = json!({"error": {"code": re.code, "message": re.msg, "type": re.ty}}); if let Value::Object(x) = &re.extra { for (k, val) in x { v["error"][k] = val.clone(); } } (re.code, v.to_string()) }
                None => (500, err_of(500, &format!("{err:#}"))),
            };
            if code == 500 {
                e.n_err += 1;
                println!("request error: {err:#}");
                let spec_end = if e.spec.is_some() { m.spec_end(&h).is_ok() } else { true };
                if !spec_end || e.reset_all().is_err() || h.sync().is_err() {
                    sh.state.store(FATAL, Ordering::SeqCst);
                    job.tx.send(Out::Done(500, body)).ok();
                    println!("xtx serve: GPU unusable after the error, exiting (restart the container)");
                    std::thread::sleep(Duration::from_millis(500));
                    std::process::exit(3);
                }
            }
            job.tx.send(Out::Done(code, body)).ok();
        }
        sh.busy.store(false, Ordering::SeqCst);
        let now = total - h.mem_info().map(|x| x.0).unwrap_or(0);
        e.vram_peak = e.vram_peak.max(now);
        let mut info = sh.info.lock().unwrap();
        info["vram_now_mb"] = json!(now >> 20);
        info["vram_peak_mb"] = json!(e.vram_peak >> 20);
        info["xtx_vram_now_mb"] = json!(now.saturating_sub(e.vram_base) >> 20);
        info["xtx_vram_peak_mb"] = json!(e.vram_peak.saturating_sub(e.vram_base) >> 20);
        info["host_cache_mb"] = json!(0);
        info["prompt_cache"] = json!({"hits": e.hits, "miss": e.misses, "reused_tokens": e.reused_tokens,
            "pool": e.snaps.iter().filter(|s| s.valid).map(|s| s.pos).collect::<Vec<_>>()});
        info["requests"] = json!(e.n_req); info["cancelled"] = json!(e.n_cancel); info["errors"] = json!(e.n_err);
        info["grammar_fixups"] = json!(e.n_fixups); info["grammar_rollbacks"] = json!(e.n_rollbacks);
    }
    Ok(())
}

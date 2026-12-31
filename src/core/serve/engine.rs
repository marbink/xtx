//! The generic server engine: the single-slot request path (`generate`), the adaptive draft vocabulary driver, the
//! single-slot job loop and the `Eng` boundary to the HTTP handlers. `Engine<M>` is generic over the model (`ServeModel`)
//! and monomorphised: the per-token and per-round calls are static. The multi-slot scheduler is in sched.rs.
//!
//! Sampling as llama-server: temperature 0 without penalties = the greedy argmax path; otherwise the device sampler chain
//! on the prefill / decode logits and on every verify row of a speculative round (RNG = f(seed, position): a seeded request
//! emits the same tokens with or without speculation; a draft is accepted iff it equals the target's sample). The grammar
//! is checked on every emitted token: a rejected draft is replaced by the masked choice (greedy: masked argmax; sampled:
//! the chain again on the masked row) of its verify row and the round is rolled back to it (`SpecDecode::spec_fixup`),
//! a rejected next token by the masked choice of its row.
use crate::core::chat::grammar::{GVocab, ToolGrammar};
use crate::core::chat::ChatFormat;
use crate::core::engine::{Decode, DeviceSampling, SpecDecode, SpecRound, Decoder};
use crate::core::hip::Hip;
use crate::core::serve::cache::{PromptCache, PromptKv};
use crate::core::serve::http::*;
use crate::core::serve::stats;
use crate::core::spec::dvocab::DraftVocab;
use crate::core::tok::tokenizer::Tokenizer;
use anyhow::{bail, Context, Result};
use serde_json::{json, Value};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, RecvTimeoutError};
use std::sync::Arc;
use std::time::{Duration, Instant};

/// The switches of the model that the engine reads, taken once when the engine starts.
#[derive(Clone, Copy, Debug)]
pub struct ServeOpts {
    /// evaluate the last prompt token with the captured decode graph instead of the batched prefill
    pub last_dec: bool,
    /// require estimated KV pool room before a concurrent slot is admitted
    pub admit_guard: bool,
    /// decode steps between two concurrent prefill chunks
    pub dec_per_chunk: usize,
    /// test limit of generated tokens per request
    pub test_max_new: usize,
}

/// What the engine needs from the chat side of a model: the grammar vocabulary, the token that the forced-call test hook
/// emits, and the bytes of one token for the response text.
pub trait ServePrep {
    fn gv(&self) -> &GVocab;
    fn tool_token(&self) -> i32;
    /// append the bytes of token `t` to `bytes` (`special`: the request asked for the model's own text form)
    fn push_text(&self, tk: &Tokenizer, special: bool, t: i32, bytes: &mut Vec<u8>);
}

/// The host-side view of a model's speculative round driver (`SpecRound`) that the engine uses between rounds.
pub trait ServeSpec<M: SpecDecode + ?Sized>: SpecRound<M> {
    /// draft count of the last round, and whether its drafts came from the n-gram drafter
    fn last_nd(&self) -> usize;
    fn last_ng(&self) -> bool;
    /// a new request starts: the policy forgets its acceptance history, the timing records are cleared
    fn begin_request(&mut self);
    /// the generated tokens of a finished request (the n-gram drafter learns from them)
    fn record_response(&mut self, out: &[i32]);
    /// n-gram drafter statistics line, when the drafter is on
    fn ngram_stats(&self) -> Option<String>;
    /// n-gram drafter totals: rounds by n-gram, rounds by the draft block, tokens by n-gram, tokens by the draft block
    fn ngram_tot(&self) -> Option<[u64; 4]>;
    /// the reduced draft head (for the adaptive draft vocabulary)
    fn draft_mut(&mut self) -> Option<&mut M::Draft>;
    fn draft(&self) -> Option<&M::Draft>;
    /// most tokens of a round (the pending token and the drafts)
    const BMAX: usize;
    /// the draft count of a round (the maximum with an adaptive policy)
    fn max_draft(&self) -> usize;
}

/// A model that the server can run: paged KV and slot state (`PromptKv`), decode, speculative decode, device sampling and
/// the draft vocabulary. The associated types are the chat side and the speculative round driver of the model.
pub trait ServeModel: PromptKv + Decode + SpecDecode + DeviceSampling + DraftVocab {
    /// the name in error texts
    const NAME: &'static str;
    type Prep: ChatFormat + ServePrep + 'static;
    type Spec: ServeSpec<Self>;
    fn serve_opts() -> ServeOpts;
    /// batched prefill of `toks` after `hist` at the current position of slot 0
    fn prefill_chunk(&self, h: &Hip, hist: &[i32], toks: &[i32]) -> Result<()>;
    /// hint before a prefill call: `toks[at..end]` are the tokens that a later call continues with. A model that reads data from the
    /// disk for its prompt tokens can start on them while the GPU works; the results must not depend on it. Default: nothing
    fn prefill_ahead(&self, _toks: &[i32], _at: usize, _end: usize) {}
    /// the token of the last step or sample (device read)
    fn read_tok(&self, h: &Hip) -> Result<i32>;
    /// feed the draft block with the last prompt token evaluated by the decode graph
    fn ingest_last_tok(&self, h: &Hip, tok: i32, pos: usize) -> Result<()>;
    /// batched prefill of `toks` after `hist` at position `pos0` into `slot`; `want_last`: keep the logits of the last token
    fn prefill_slot(&self, h: &Hip, slot: usize, pos0: usize, hist: &[i32], toks: &[i32], want_last: bool) -> Result<()>;
    /// the override of the draft count of concurrent batched rounds, when the model has one
    fn batch_mtp_nd() -> Option<usize>;
}

/// anonymous resident memory of this process (RssAnon of /proc/self/status, kB -> MB): the host prompt cache lives there
pub(crate) fn rss_anon_mb() -> u64 {
    std::fs::read_to_string("/proc/self/status").ok().and_then(|s| s.lines().find(|l| l.starts_with("RssAnon:"))
        .and_then(|l| l.split_whitespace().nth(1)).and_then(|v| v.parse::<u64>().ok())).unwrap_or(0) >> 10
}

pub(crate) struct Engine<'a, M: ServeModel> {
    pub(crate) m: &'a M, pub(crate) h: &'a Hip, pub(crate) tk: &'a Tokenizer, pub(crate) prep: Arc<M::Prep>, pub(crate) spec: Option<M::Spec>, pub(crate) dec: Decoder, pub(crate) ub: usize,
    pub(crate) pc: PromptCache, pub(crate) eog: Vec<i32>, pub(crate) sh: Arc<Shared>, pub(crate) log: bool,
    pub(crate) vram_base: usize, pub(crate) vram_peak: usize, pub(crate) total: usize,
    pub(crate) force_tc: bool, pub(crate) n_req: u64, pub(crate) n_fixups: u64, pub(crate) n_rollbacks: u64, pub(crate) n_cancel: u64, pub(crate) n_err: u64,
    /// the host RSS at load; the switches of the model (read once)
    pub(crate) rss_base: u64, pub(crate) opts: ServeOpts,
    /// this request's numbers for /stats (host integers, set by generate)
    pub(crate) rec: stats::GenRec,
    /// adaptive draft vocabulary (persisted to --draft-vocab-state / XTX_ARG_DRAFT_VOCAB_STATE)
    pub(crate) dv: Option<crate::core::spec::adapt::Adapt>,
    pub(crate) dv_prompt: bool,
}


/// argmax over the tokens whose bit is set (lowest id on ties, as the device argmax)
pub(crate) fn masked_argmax(row: &[f32], bits: &[u32]) -> Option<i32> {
    let mut best: Option<(f32, usize)> = None;
    for (t, &x) in row.iter().enumerate() {
        if bits[t / 32] >> (t % 32) & 1 == 0 { continue; }
        if best.map(|b| x > b.0).unwrap_or(true) { best = Some((x, t)); }
    }
    best.map(|b| b.1 as i32)
}

impl<'a, M: ServeModel> Engine<'a, M> {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(m: &'a M, h: &'a Hip, tk: &'a Tokenizer, prep: Arc<M::Prep>, spec: Option<M::Spec>, dec: Decoder, ub: usize, pc: PromptCache,
                      eog: Vec<i32>, sh: Arc<Shared>, log: bool, vram_base: usize, vram_peak: usize, total: usize,
                      dv: Option<crate::core::spec::adapt::Adapt>, dv_prompt: bool) -> Self {
        Engine { m, h, tk, prep, spec, dec, ub, pc, eog, sh, log, force_tc: false, vram_base, vram_peak, total, n_req: 0, n_fixups: 0, n_rollbacks: 0,
                 n_cancel: 0, n_err: 0, rss_base: 0, opts: M::serve_opts(), rec: stats::GenRec::default(), dv, dv_prompt }
    }
    /// the grammar's choice for a row whose own choice it rejects: greedy = masked argmax of the host row; sampled = the
    /// device chain on the masked row (dev: None = decode / prefill logits, Some(r) = verify row r; pos = the token's
    /// position, its RNG position)
    pub(crate) fn fix(&mut self, g: &ToolGrammar, samp: bool, row: &dyn Fn() -> Result<Vec<f32>>, dev: Option<usize>, pos: usize) -> Result<i32> {
        let bits = g.mask(&self.prep.gv());
        self.n_fixups += 1;
        if samp {
            if !bits.iter().any(|&b| b != 0) { bail!("tool-call grammar allows no token"); }
            return self.m.masked_sample_slot(self.h, 0, dev, &bits, pos);
        }
        masked_argmax(&row()?, &bits).context("tool-call grammar allows no token")
    }

    pub(crate) fn generate(&mut self, r: &GenReq, mut grammar: Option<ToolGrammar>, cancel: &AtomicBool, on_step: &mut dyn FnMut(Step) -> bool) -> Result<GenOut> {
        let (m, h) = (self.m, self.h);
        let p = r.prompt.len();
        if p == 0 { return Err(bad("empty prompt")); }
        if p >= m.ctx() {
            return Err(anyhow::Error::new(ReqError { code: 400, ty: "exceed_context_size_error",
                msg: format!("request ({p} tokens) exceeds the available context size ({} tokens), try increasing it", m.ctx()),
                extra: json!({"n_prompt_tokens": p, "n_ctx": m.ctx()}) }));
        }
        if let Some(bad_id) = crate::core::serve::media::bad_id(&r.prompt, &r.held, self.tk.n_vocab()) { return Err(bad(format!("invalid token id {bad_id} in prompt"))); }
        if crate::core::trace::on() { crate::core::trace::request(0); }
        let t0 = Instant::now();
        self.rec = stats::GenRec::default();
        let (save0, snap0, rest0) = (self.pc.cs.save_ms, self.pc.cs.snap_ms, self.pc.cs.restore_ms);
        let (reused, l0) = self.pc.prepare(self.m, self.h, &r.prompt)?;
        self.m.set_layout(self.h, 0, &r.prompt)?;
        let prep_ms = t0.elapsed().as_secs_f64() * 1e3;
        self.pc.cs.requests += 1; self.pc.cs.prompt_tokens += p as u64; self.pc.cs.cache_tokens += reused as u64; self.pc.cs.prefill_tokens += (p - reused) as u64;
        // prefill up to the last prompt token in pieces (cancellable), stopping at the Opt 10 anchor positions and at the
        // end for a snapshot, then the last token
        if reused < p - 1 {
            let cuts = self.pc.anchor_cuts(&r.prompt, reused, l0);
            let mut at = reused;
            for (c, kind) in cuts.into_iter().chain([(p - 1, SnapKind::End)]) {
                while at < c {
                    if cancel.load(Ordering::SeqCst) {
                        self.pc.cur.truncate(at.min(self.pc.cur.len()));
                        let t = Timing { prompt_n: 0, cache_n: reused, prompt_ms: 0.0, gen_n: 0, gen_ms: 0.0, draft_n: 0, draft_acc: 0 };
                        self.rec.fin(p, &t, "cancelled");
                        return Ok(GenOut { toks: vec![], text: String::new(), finish: "cancelled", stop_word: String::new(), probs: vec![], t });
                    }
                    let end = (at + 4 * self.ub.max(1)).min(c);
                    m.prefill_ahead(&r.prompt, end, p - 1);
                    m.prefill_chunk(h, &r.prompt[..at], &r.prompt[at..end])?;
                    self.pc.cur.extend_from_slice(&r.prompt[at..end]);
                    at = end;
                }
                self.pc.take_snapshot(self.m, self.h, c, kind)?;
            }
        }
        let samp = m.set_sampling_slot(h, 0, &r.samp)?;
        if self.opts.last_dec {
            m.set_token(h, r.prompt[p - 1])?;
            self.dec.step(m, h, &r.prompt)?;
            if m.has_mtp() { m.ingest_last_tok(h, r.prompt[p - 1], p - 1)?; } else { h.stream_sync()?; }
        } else {
            m.prefill_chunk(h, &r.prompt[..p - 1], &r.prompt[p - 1..])?;
        }
        self.pc.cur.push(r.prompt[p - 1]);
        let mut first = if samp { m.sample_first_slot(h, 0, &r.prompt)? } else { m.read_tok(h)? };
        let mut probs: Vec<TokProb> = vec![];
        let mut row0: Option<Vec<f32>> = if r.n_probs > 0 { Some(m.logits(h)?) } else { None };
        if let Some(g) = grammar.as_mut() {
            // test hook: the first token forced to <tool_call> (a partial model never emits it; upstream's required-mode
            // grammar allows content before the call)
            if std::mem::take(&mut self.force_tc) && first != self.prep.tool_token() && g.allows(&self.prep.gv(), self.prep.tool_token()) {
                first = self.prep.tool_token();
                m.set_token(h, first)?;
                self.n_fixups += 1;
            }
            if !g.allows(&self.prep.gv(), first) {
                if row0.is_none() && !samp { row0 = Some(m.logits(h)?); }
                let r0 = row0.clone();
                first = self.fix(g, samp, &|| Ok(r0.clone().unwrap()), None, p)?;
                m.set_token(h, first)?;
            }
            g.accept(&self.prep.gv(), first)?;
        }
        if r.n_probs > 0 { probs.push(row_probs(row0.as_ref().unwrap(), first, r.n_probs)); }
        if self.dv_prompt {
            if let Some(sp) = self.spec.as_mut() { m.draft_prompt(h, sp.draft_mut(), &r.prompt)?; }
        }
        let prompt_ms = t0.elapsed().as_secs_f64() * 1e3;
        let t1 = Instant::now();
        let stops: Vec<i32> = if r.ignore_eos { vec![] } else { self.eog.clone() };
        // test hook XTX_TEST_MAX_NEW=N: at most N generated tokens (prompt-cache studies with a partial model replaying
        // recorded conversations: the cache policy depends on the prompts only, the generation is not wanted)
        let max_new = r.max_new.min(self.opts.test_max_new);
        let mut seq: Vec<i32> = r.prompt.clone();   // committed tokens (positions 0..seq.len())
        let mut pending = first;                    // emitted, not yet committed
        let mut emit = vec![first];
        let mut out: Vec<i32> = vec![];
        let mut bytes: Vec<u8> = vec![];
        let (mut finish, mut stop_word, mut stop_cut) = ("length", String::new(), None::<usize>);
        let mut dec = Utf8Inc::default();
        let mut n_probs_sent = 0usize;
        if let Some(sp) = self.spec.as_mut() {
            m.spec_start(h)?; sp.begin_request();
        }
        // W9 (roadmap section 17): the per-step / per-round timing records (read by decode-bench only) would grow without bound in a server
        self.dec.clear();
        'outer: loop {
            for &t in &emit {
                if stops.contains(&t) { finish = "stop"; break 'outer; }
                out.push(t);
                self.prep.push_text(self.tk, r.q4text, t, &mut bytes);
                if out.len() >= max_new { break; }
            }
            let old_len = dec.text.len();
            dec.feed(&bytes);
            let text_now = dec.text.as_str();
            if let Some((cut, w)) = first_stop(text_now, old_len, &r.stops) { stop_cut = Some(cut); stop_word = w.clone(); finish = "stop"; break; }
            if out.len() >= max_new { break; }
            // only EOG can follow a complete tool-call grammar (llama.cpp samples it next)
            if grammar.as_ref().map(|g| g.g.finished()).unwrap_or(false) { finish = "stop"; break; }
            let hold = r.stops.iter().map(|s| partial_stop(text_now, s)).max().unwrap_or(0);
            if !on_step(Step { text: &text_now[..text_now.len() - hold], probs: &probs[n_probs_sent..], n_tokens: out.len() }) || cancel.load(Ordering::SeqCst) {
                finish = "cancelled"; break;
            }
            n_probs_sent = probs.len();
            if seq.len() + 1 >= m.ctx() { break; }
            if r.test_delay_ms > 0 { std::thread::sleep(Duration::from_millis(r.test_delay_ms)); }
            if let Some(sp) = self.spec.as_mut() {
                let (em, mut nx) = sp.round(m, h, &seq, pending, None)?;
                let (nd, n) = (sp.last_nd(), em.len() - 1);
                self.rec.sp.round(sp.last_ng(), nd, n);
                let mut new_emit: Vec<i32> = vec![];
                let mut committed = em.len();
                let mut rows: Vec<Vec<f32>> = vec![];
                if r.n_probs > 0 { for k in 0..=n { rows.push(m.verify_logits(h, k)?); } }
                let row = |k: usize, rows: &Vec<Vec<f32>>| -> Result<Vec<f32>> { if k < rows.len() { Ok(rows[k].clone()) } else { m.verify_logits(h, k) } };
                let mut done = false;
                if let Some(g) = grammar.as_mut() {
                    for k in 1..=n {
                        if g.allows(&self.prep.gv(), em[k]) {
                            g.accept(&self.prep.gv(), em[k])?;
                            new_emit.push(em[k]);
                            if g.g.finished() { committed = k + 1; done = true; break; }
                            continue;
                        }
                        // draft k rejected by the grammar: commit em[..k] (pending + k - 1 drafts), the masked choice
                        // of verify row k - 1 becomes the pending token
                        let t = if samp {
                            let bits = g.mask(&self.prep.gv());
                            self.n_fixups += 1;
                            if !bits.iter().any(|&b| b != 0) { bail!("tool-call grammar allows no token"); }
                            m.masked_sample_slot(h, 0, Some(k - 1), &bits, seq.len() + k)?
                        } else {
                            let rk = row(k - 1, &rows)?;
                            let bits = g.mask(&self.prep.gv());
                            self.n_fixups += 1;
                            masked_argmax(&rk, &bits).context("tool-call grammar allows no token")?
                        };
                        m.spec_fixup(h, nd, n, k - 1, t)?;
                        self.n_rollbacks += 1;
                        g.accept(&self.prep.gv(), t)?;
                        new_emit.push(t);
                        committed = k; nx = t; done = true;
                        break;
                    }
                    if !done {
                        if !g.allows(&self.prep.gv(), nx) {
                            let bits = g.mask(&self.prep.gv());
                            self.n_fixups += 1;
                            nx = if samp {
                                if !bits.iter().any(|&b| b != 0) { bail!("tool-call grammar allows no token"); }
                                m.masked_sample_slot(h, 0, Some(n), &bits, seq.len() + n + 1)?
                            } else {
                                let rn = row(n, &rows)?;
                                masked_argmax(&rn, &bits).context("tool-call grammar allows no token")?
                            };
                            m.spec_fixup(h, nd, n, n, nx)?;
                        }
                        g.accept(&self.prep.gv(), nx)?;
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
                    if !g.allows(&self.prep.gv(), t) {
                        if row.is_none() && !samp { row = Some(m.logits(h)?); }
                        let r1 = row.clone();
                        t = self.fix(g, samp, &|| Ok(r1.clone().unwrap()), None, seq.len())?;
                        m.set_token(h, t)?;
                    }
                    g.accept(&self.prep.gv(), t)?;
                }
                if r.n_probs > 0 { probs.push(row_probs(row.as_ref().unwrap(), t, r.n_probs)); }
                pending = t;
                emit = vec![t];
            }
        }
        let (dr, ac) = if self.spec.is_some() { let s = m.spec_stats(h)?; m.spec_end(h)?; s } else { (0, 0) };
        if let Some(sp) = self.spec.as_mut() { sp.record_response(&out); }
        if let Some(dv) = self.dv.as_mut() {
            dv.observe_prompt(&r.prompt[reused..], r.learn);
            dv.observe_gen(&out, r.learn);
        }
        let ngs = self.spec.as_ref().and_then(|s| s.ngram_stats()).map(|n| format!(", {}", n)).unwrap_or_default();
        h.sync()?;
        let gen_ms = t1.elapsed().as_secs_f64() * 1e3;
        self.pc.cur = seq;
        let used = self.total - h.mem_info()?.0;
        self.vram_peak = self.vram_peak.max(used);
        let mut text = String::from_utf8_lossy(&bytes).into_owned();
        if let Some(c) = stop_cut { text.truncate(c); }
        probs.truncate(out.len());
        if self.log { println!("request: prompt {p} tokens (reused {reused}), generated {} tokens, finish {finish}, drafted {dr} accepted {ac}{ngs}, grammar {}, {}; \
                                prompt {prompt_ms:.1} ms (prepare {prep_ms:.1}: host save {:.1}, host restore {:.1}; snapshots {:.1})",
                               out.len(), if grammar.is_some() { "on" } else { "off" }, if samp { "sampled" } else { "greedy" },
                               self.pc.cs.save_ms - save0, self.pc.cs.restore_ms - rest0, self.pc.cs.snap_ms - snap0); }
        let t = Timing { prompt_n: p - reused, cache_n: reused, prompt_ms, gen_n: out.len(), gen_ms, draft_n: dr, draft_acc: ac };
        self.rec.fin(p, &t, finish);
        Ok(GenOut { toks: out.clone(), text, finish, stop_word, probs, t })
    }

    pub(crate) fn dv_rebuild(&mut self, reason: &str) -> Result<()> {
        let Some(dv) = self.dv.as_mut() else { return Ok(()) };
        let t0 = Instant::now();
        let order = dv.rank_order();
        let rank_ms = t0.elapsed().as_secs_f64() * 1e3;
        let mut set: Vec<i32> = order.iter().map(|&x| x as i32).collect();
        set.sort_unstable();
        let t1 = Instant::now();
        if let Some(sp) = self.spec.as_mut() {
            if self.dv_prompt { self.m.draft_set_base(sp.draft_mut(), order); }
            self.m.draft_set(self.h, sp.draft_mut(), &set)?;
        }
        let ms = t1.elapsed().as_secs_f64() * 1e3;
        dv.install(set, ms, rank_ms);
        dv.rebuilds += 1;
        if self.log || reason != "periodic" {
            println!("draft vocab: rebuild #{}, {reason} (rank {rank_ms:.1} ms, upload {ms:.1} ms, fnv {:016x})",
                     dv.rebuilds, crate::core::spec::adapt::set_hash(&dv.set));
        }
        Ok(())
    }

    pub(crate) fn dv_maintain(&mut self) {
        if self.dv.as_ref().map(|d| d.want_rebuild()).unwrap_or(false) {
            if let Err(e) = self.dv_rebuild("periodic") { println!("draft vocab: rebuild failed: {e:#}"); }
        }
        if let Some(dv) = self.dv.as_mut() {
            if dv.want_save() {
                if let Err(e) = dv.save() { println!("draft vocab: state not saved: {e:#}"); }
            }
            *self.sh.dv.lock().unwrap() = dv.info();
        }
    }

    pub(crate) fn dv_admin(&mut self, kind: Kind, b: &Value) -> (u16, String) {
        if self.dv.is_none() { return (400, err_of(400, "the adaptive draft vocabulary is off (--draft-vocab N with --draft-adaptive on)")); }
        let r = (|| -> Result<()> {
            if kind == Kind::DvReload {
                let f = b.get("file").and_then(|v| v.as_str()).ok_or_else(|| bad("\"file\" (ranked u32 id list) is required"))?;
                let ids = crate::core::spec::dvocab::load_ids(f).map_err(|e| bad(format!("{e:#}")))?;
                self.dv.as_mut().unwrap().set_seed(Some((&ids, f.to_string())));
                self.dv_rebuild("reload")?;
            } else {
                self.dv.as_mut().unwrap().reset_counts();
                self.dv_rebuild("reset")?;
            }
            Ok(())
        })();
        let info = self.dv.as_ref().unwrap().info();
        *self.sh.dv.lock().unwrap() = info.clone();
        match r {
            Ok(()) => (200, info.to_string()),
            Err(e) => match e.downcast_ref::<ReqError>() { Some(re) => (re.code, err_of(re.code, &re.msg)), None => (500, err_of(500, &format!("{e:#}"))) },
        }
    }
    pub(crate) fn chat_setup_slot(&self, b: &Value) -> Result<(ChatSetup, bool)> {
        self.prep.chat_setup(self.tk, b)
    }
    /// the single-slot request loop (-np 1 with the whole context): jobs in arrival order, one at a time
    pub(crate) fn run_single(&mut self, jrx: &Receiver<Job>) -> Result<()> {
    loop {
        if STOP.load(Ordering::SeqCst) {
            if let Some(dv) = self.dv.as_mut() {
                if dv.cfg.state.is_some() {
                    match dv.save() { Ok(()) => println!("draft vocab: state saved"), Err(x) => println!("draft vocab: state not saved: {x:#}") }
                }
            }
            println!("xtx serve: stopping (signal)");
            if !self.h.drain(crate::core::serve::sched::EXIT_WAIT) { println!("xtx serve: the GPU did not become idle"); }
            std::process::exit(0);
        }
        let job = match jrx.recv_timeout(Duration::from_millis(250)) { Ok(j) => j, Err(RecvTimeoutError::Timeout) => continue, Err(RecvTimeoutError::Disconnected) => break };
        self.sh.queued.fetch_sub(1, Ordering::SeqCst);
        if job.kind == Kind::Prof {
            job.tx.send(Out::Done(501, err_of(501, &format!("live /profile is not supported for {}", M::NAME)))).ok();
            continue;
        }
        if matches!(job.kind, Kind::DvReload | Kind::DvReset) {
            let (code, body) = self.dv_admin(job.kind, &job.body);
            job.tx.send(Out::Done(code, body)).ok();
            continue;
        }
        let queue_ms = job.t_in.elapsed().as_secs_f64() * 1e3;
        if job.cancel.load(Ordering::SeqCst) {
            self.n_cancel += 1;
            self.sh.stats.push(stats::Rec::new(kind_name(job.kind), 200, true, queue_ms, queue_ms, "", stats::GenRec::default()));
            continue;
        }
        self.sh.active_slots.store(1, Ordering::SeqCst);
        self.sh.busy.store(true, Ordering::SeqCst);
        self.n_req += 1;
        self.rec = stats::GenRec::default();
        let prepared = job.prepared;
        let (hits0, mut status) = (self.pc.cs.hits(), 200u16);
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            if let Some(pj) = prepared {
                self.force_tc = pj.force_tc;
                run_prepared_job(&mut *self as &mut dyn Eng, pj.resp, &job.cancel)
            } else {
                match job.kind {
                    Kind::Chat => chat_job(&mut *self as &mut dyn Eng, &job.body, &job.tx, &job.cancel),
                    Kind::Native => completion_job(&mut *self as &mut dyn Eng, &job.body, &job.tx, &job.cancel, false),
                    Kind::OaiText => completion_job(&mut *self as &mut dyn Eng, &job.body, &job.tx, &job.cancel, true),
                    _ => Ok(()),
                }
            }
        }));
        let r = match r { Ok(r) => r, Err(p) => Err(anyhow::anyhow!("internal error: {}", p.downcast_ref::<String>().cloned().or_else(|| p.downcast_ref::<&str>().map(|s| s.to_string())).unwrap_or_default())) };
        if let Err(err) = r {
            let (code, body) = match err.downcast_ref::<ReqError>() {
                Some(re) => { let mut v = json!({"error": {"code": re.code, "message": re.msg, "type": re.ty}}); if let Value::Object(x) = &re.extra { for (k, val) in x { v["error"][k] = val.clone(); } } (re.code, v.to_string()) }
                None => (500, err_of(500, &format!("{err:#}"))),
            };
            status = code;
            if code == 500 {
                self.n_err += 1;
                println!("request error: {err:#}");
                let spec_end = if self.spec.is_some() { self.m.spec_end(self.h).is_ok() } else { true };
                if !spec_end || self.pc.reset_all(self.m, self.h).is_err() || self.h.sync().is_err() {
                    self.sh.state.store(FATAL, Ordering::SeqCst);
                    job.tx.send(Out::Done(500, body)).ok();
                    println!("xtx serve: GPU unusable after the error, exiting (restart the container)");
                    std::thread::sleep(Duration::from_millis(500));
                    self.h.drain(crate::core::serve::sched::EXIT_WAIT);
                    std::process::exit(3);
                }
            }
            job.tx.send(Out::Done(code, body)).ok();
        }
        self.sh.stats.push(stats::Rec::new(kind_name(job.kind), status, false, queue_ms, job.t_in.elapsed().as_secs_f64() * 1e3, self.pc.cs.src_since(hits0), self.rec));
        self.dv_maintain();
        self.sh.active_slots.store(0, Ordering::SeqCst);
        self.sh.busy.store(false, Ordering::SeqCst);
        let now = self.total - self.h.mem_info().map(|x| x.0).unwrap_or(0);
        self.vram_peak = self.vram_peak.max(now);
        let mut info = self.sh.info.lock().unwrap();
        info["vram_now_mb"] = json!(now >> 20);
        info["vram_peak_mb"] = json!(self.vram_peak >> 20);
        info["xtx_vram_now_mb"] = json!(now.saturating_sub(self.vram_base) >> 20);
        info["xtx_vram_peak_mb"] = json!(self.vram_peak.saturating_sub(self.vram_base) >> 20);
        info["host_cache_mb"] = json!(self.pc.host_bytes() >> 20);
        let rss = rss_anon_mb();
        info["rss_anon_mb"] = json!(rss);
        info["rss_anon_growth_mb"] = json!(rss as i64 - self.rss_base as i64);
        info["prompt_cache"] = self.pc.cache_info(self.m);
        info["requests"] = json!(self.n_req); info["cancelled"] = json!(self.n_cancel); info["errors"] = json!(self.n_err);
        info["grammar_fixups"] = json!(self.n_fixups); info["grammar_rollbacks"] = json!(self.n_rollbacks);
        if let Some(tot) = self.spec.as_ref().and_then(|s| s.ngram_tot()) {
            info["ngram"] = json!({"ng_rounds": tot[0], "mtp_rounds": tot[1], "ng_tokens": tot[2], "mtp_tokens": tot[3]});
        }
        drop(info);
        *self.sh.stats.eng.lock().unwrap() = json!({"ctx_used": self.pc.cur.len(), "host_entries": self.pc.host.len(), "host_evicted": self.pc.cs.host_evicted,
            "host_pages_used": self.pc.hpages.len() - self.pc.hfree.len(), "host_pages_free": self.pc.hfree.len(), "host_pages_max": self.pc.host_pages_max});
    }
    Ok(())
    }
}

impl<'a, M: ServeModel> Eng<'a> for Engine<'a, M> {
    fn tk(&self) -> &'a Tokenizer { self.tk }
    fn sh(&self) -> &Arc<Shared> { &self.sh }
    fn count_cancel(&mut self) { self.n_cancel += 1; }
    fn chat_setup(&mut self, b: &Value) -> Result<ChatSetup> {
        let (cs, ftc) = self.chat_setup_slot(b)?;
        self.force_tc = ftc;
        Ok(cs)
    }
    fn gen(&mut self, r: &GenReq, g: Option<ToolGrammar>, cancel: &AtomicBool, on_step: &mut dyn FnMut(Step) -> bool) -> Result<GenOut> {
        self.generate(r, g, cancel, on_step)
    }
}


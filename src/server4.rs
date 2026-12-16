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
//! later request that extends it is restored from there instead of prefilled again. Host entries live in pinned pages
//! reserved at load (DMA both ways, no staging copy; section 19).
use super::*;
use crate::grammar4::Toks4;
use crate::q4model::{Decoder, Spec as Spec4, Q4};

/// XTX_Q4_LAST_DEC (default on, =0 off): evaluate the single trailing prompt token (u = 1) with the captured
/// decode hipGraph + single-token MTP ingest (~6 ms) instead of the batched WMMA prefill path (~48 ms).
fn last_dec_on() -> bool {
    static B: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *B.get_or_init(|| std::env::var("XTX_Q4_LAST_DEC").map(|v| v != "0").unwrap_or(true))
}

/// a device snapshot slot (allocated once at load): the recurrent state (Q4::state_regions) after the prefix `toks`
/// (pos tokens), usable while the device caches hold that prefix (toks a prefix of `cur`: live). kind: Opt 10 reason
struct Snap4 { pos: usize, valid: bool, buf: DevBuf, toks: Vec<i32>, used: u64, kind: SnapKind }
/// a host-RAM prompt-cache entry (section 17): the prefix and, in its pinned pages (in order), the position-indexed
/// caches of [0, pos) (Q4::kv_regions bytes, kv of them) followed by its recurrent state (state_regions bytes)
struct HostE4 { toks: Vec<i32>, pages: Vec<usize>, kv: usize, state: usize, used: u64 }
/// page of the host prompt cache (section 17.1): pinned host memory, all allocated at load (pinning runs at ~0.6-1.8 GB/s,
/// too slow for the request path), never freed, reused after evictions; an entry is a list of pages (no fragmentation)
const HPAGE: usize = 16 << 20;

fn pa(ptr: *mut c_void, off: usize) -> *mut c_void { unsafe { (ptr as *mut u8).add(off) as *mut c_void } }

/// anonymous resident memory of this process (RssAnon of /proc/self/status, kB -> MB): the host prompt cache lives there
pub(super) fn rss_anon_mb() -> u64 {
    std::fs::read_to_string("/proc/self/status").ok().and_then(|s| s.lines().find(|l| l.starts_with("RssAnon:"))
        .and_then(|l| l.split_whitespace().nth(1)).and_then(|v| v.parse::<u64>().ok())).unwrap_or(0) >> 10
}

pub(super) struct Engine4<'a, 'g> {
    m: &'a Q4<'g>, h: &'a Hip, tk: &'a Tokenizer, k: Toks4, gv: GVocab, spec: Option<Spec4>, dec: Decoder, ub: usize,
    cur: Vec<i32>, snaps: Vec<Snap4>, clock: u64, eog: Vec<i32>, sh: Arc<Shared>, log: bool,
    vram_base: usize, vram_peak: usize, total: usize,
    force_tc: bool, protect: crate::chat::Protect, n_req: u64, n_fixups: u64, n_rollbacks: u64, n_cancel: u64, n_err: u64,
    /// host-RAM prompt cache: entries, hard cap (bytes), the pinned pages (allocated <= host_pages_max) and the free ones
    host: Vec<HostE4>, host_budget: usize, hpages: Vec<DevBuf>, hfree: Vec<usize>, host_pages_max: usize,
    /// Opt 10 anchors (as Qwen3.6): policy, <|im_start|> id, counters, device MB per snapshot
    ac: AnchorCfg, im_start: Option<i32>, cs: CacheStats, snap_mb: f64, rss_base: u64, test_max_new: usize,
    /// this request's numbers for /stats (host integers, set by generate)
    rec: stats::GenRec,
    /// Opt 6: adaptive draft vocabulary (persisted to --draft-vocab-state / XTX_ARG_DRAFT_VOCAB_STATE)
    dv: Option<crate::adapt::Adapt>,
    dv_prompt: bool,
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
    /// device state regions <-> snapshot slot i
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
    /// the pool slot to overwrite: Qwen3.6 Opt 10 eviction order (server.rs Engine::snap_slot)
    fn snap_slot(&self) -> usize {
        let n = self.snaps.len();
        let live: Vec<bool> = (0..n).map(|i| self.live(i)).collect();
        let n_anchor = (0..n).filter(|&i| live[i] && self.snaps[i].kind.anchor()).count();
        let top = (0..n).filter(|&i| live[i]).map(|i| self.snaps[i].pos).max().unwrap_or(0);
        let tier = |i: usize| -> u8 {
            let s = &self.snaps[i];
            if !s.valid { return 0; }
            if !live[i] { return if s.kind.anchor() { 2 } else { 1 }; }
            let dom = s.pos < top;
            match s.kind {
                SnapKind::Interval => if dom { 3 } else { 6 },
                SnapKind::End => if dom { 4 } else { 6 },
                _ => if n_anchor > (n / 2).max(1) { 5 } else { 7 },
            }
        };
        (0..n).min_by_key(|&i| (tier(i), self.snaps[i].used, self.snaps[i].pos)).unwrap()
    }
    /// snapshot the recurrent state after `cur` (= the first pos prompt tokens, all prefilled)
    fn take_snapshot(&mut self, pos: usize, kind: SnapKind) -> Result<()> {
        if self.snaps.is_empty() { return Ok(()); }
        self.clock += 1;
        if let Some(i) = (0..self.snaps.len()).find(|&i| self.snaps[i].pos == pos && self.live(i)) {
            if kind.rank() > self.snaps[i].kind.rank() { self.snaps[i].kind = kind; }
            self.snaps[i].used = self.clock;
            return Ok(());
        }
        let t0 = Instant::now();
        let i = self.snap_slot();
        if self.live(i) { self.cs.evicted_live += 1; }
        self.snap_copy(i, true)?;
        let toks = self.cur[..pos].to_vec();
        let s = &mut self.snaps[i];
        s.pos = pos; s.valid = true; s.toks = toks; s.used = self.clock; s.kind = kind;
        if kind != SnapKind::End { self.cs.taken[kind.rank() as usize] += 1; }
        self.cs.snap_ms += t0.elapsed().as_secs_f64() * 1e3;
        Ok(())
    }
    /// Opt 10 anchor positions inside the prefill of prompt[reused..p-1] (as Qwen3.6 Engine::anchor_cuts)
    fn anchor_cuts(&self, prompt: &[i32], reused: usize, l0: usize) -> Vec<(usize, SnapKind)> {
        let end = prompt.len() - 1;
        let mut v: Vec<(usize, SnapKind)> = vec![];
        if !self.ac.on || self.snaps.len() < 2 { return v; }
        if let Some(im) = self.im_start {
            if let Some(hp) = prompt.iter().enumerate().filter(|(_, &t)| t == im).map(|(i, _)| i).nth(1) {
                if hp >= self.ac.head_min && hp > reused && hp < end { v.push((hp, SnapKind::Head)); }
            }
        }
        if l0 >= reused + self.ac.branch_min.max(1) && l0 < end { v.push((l0, SnapKind::Branch)); }
        if self.ac.interval > 0 {
            let mut k = (reused / self.ac.interval + 1) * self.ac.interval;
            while k < end { v.push((k, SnapKind::Interval)); k += self.ac.interval; }
        }
        v.sort_by_key(|&(pos, k)| (pos, std::cmp::Reverse(k.rank())));
        v.dedup_by_key(|x| x.0);
        v
    }
    /// host RAM the entries hold: their pinned pages + token lists (the reserved pinned pages: hpages.len() * HPAGE; both
    /// together stay <= --cache-ram MB)
    fn host_bytes(&self) -> usize { (self.hpages.len() - self.hfree.len()) * HPAGE + self.host.iter().map(|e| 4 * e.toks.capacity()).sum::<usize>() }
    /// pinned pages of a host entry at pos (kv + state)
    fn entry_pages(&self, pos: usize) -> usize {
        (self.m.kv_regions(pos).iter().map(|r| r.1).sum::<usize>() + self.snaps.first().map(|s| s.buf.bytes).unwrap_or(0)).div_ceil(HPAGE)
    }
    /// the copy pieces of entry e: device regions (kv_regions(pos) then the state, laid out in that order) split at the
    /// page boundaries -> (device address, host address, bytes)
    fn entry_pieces(&self, e: &HostE4, regions: &[(*mut c_void, usize)]) -> Result<Vec<(*mut c_void, *mut c_void, usize)>> {
        let mut v = vec![];
        let mut ho = 0usize;
        for &(dp, len) in regions {
            let mut d = 0;
            while d < len {
                let (pg, off) = ((ho + d) / HPAGE, (ho + d) % HPAGE);
                if pg >= e.pages.len() { bail!("host prompt cache: entry of {} pages too small", e.pages.len()); }
                let n = (len - d).min(HPAGE - off);
                v.push((pa(dp, d), pa(self.hpages[e.pages[pg]].ptr, off), n));
                d += n;
            }
            ho += len;
        }
        Ok(v)
    }
    /// n free pinned pages for a new entry (LRU evictions until there are n)
    fn take_pages(&mut self, n: usize) -> Result<Vec<usize>> {
        while self.hfree.len() < n {
            let i = (0..self.host.len()).min_by_key(|&i| self.host[i].used).context("host prompt cache: no entry to evict")?;
            let e = self.host.remove(i);
            self.hfree.extend(e.pages);
            self.cs.host_evicted += 1;
        }
        Ok(self.hfree.split_off(self.hfree.len() - n))
    }
    /// keep the device sequence in host RAM: the longest live snapshot (>= 512 tokens) with the caches of its prefix.
    /// LRU eviction keeps the total <= --cache-ram (allocated bytes; entries are allocated with exact capacity)
    fn save_to_host(&mut self) -> Result<()> {
        if self.host_pages_max == 0 { return Ok(()); }
        let Some(si) = (0..self.snaps.len()).filter(|&i| self.live(i)).max_by_key(|&i| self.snaps[i].pos) else { return Ok(()) };
        let pos = self.snaps[si].pos;
        if pos < 512 || pos > self.cur.len() || self.host.iter().any(|e| e.toks.len() == pos && e.toks[..] == self.cur[..pos]) { return Ok(()); }
        let need = self.entry_pages(pos);
        if need > self.host_pages_max { if self.log { println!("prompt cache: {pos} tokens need {} MB > --cache-ram", need * HPAGE >> 20); } return Ok(()); }
        let t0 = Instant::now();
        let pages = self.take_pages(need)?;
        // DMA straight into the pinned pages (no staging copy, no page faults): ~22 GB/s (section 17.1)
        let mut regions = self.m.kv_regions(pos);
        let kv: usize = regions.iter().map(|r| r.1).sum();
        let sb = &self.snaps[si].buf;
        regions.push((sb.ptr, sb.bytes));
        self.clock += 1;
        let e = HostE4 { toks: self.cur[..pos].to_vec(), pages, kv, state: sb.bytes, used: self.clock };
        let r = (|| -> Result<()> {
            for (dp, hp, n) in self.entry_pieces(&e, &regions)? { self.h.d2h_async(hp, dp, n)?; }
            self.h.stream_sync()
        })();
        if let Err(x) = r { self.hfree.extend(e.pages); return Err(x); }
        self.host.push(e);
        self.cs.host_saves += 1; self.cs.save_ms += t0.elapsed().as_secs_f64() * 1e3;
        if self.log { println!("prompt cache: saved {pos} tokens to host RAM ({} MB; {} entries, {} MB of {} MB) in {:.1} ms", need * HPAGE >> 20, self.host.len(),
                               self.host_bytes() >> 20, self.host_budget >> 20, t0.elapsed().as_secs_f64() * 1e3); }
        Ok(())
    }
    fn cache_info(&self) -> Value {
        let c = &self.cs;
        let pool: Vec<Value> = (0..self.snaps.len()).filter(|&i| self.snaps[i].valid)
            .map(|i| json!({"pos": self.snaps[i].pos, "kind": self.snaps[i].kind.name(), "live": self.live(i)})).collect();
        json!({"anchors": self.ac.on, "anchor_head_min": self.ac.head_min, "anchor_branch_min": self.ac.branch_min, "anchor_interval": self.ac.interval,
            "anchor_save_min": self.ac.save_min, "snapshots": self.snaps.len(), "snapshot_mb": (self.snap_mb * 10.0).round() / 10.0,
            "requests": c.requests, "prompt_tokens": c.prompt_tokens, "cache_tokens": c.cache_tokens, "prefill_tokens": c.prefill_tokens,
            "reuse_rate": if c.prompt_tokens > 0 { c.cache_tokens as f64 / c.prompt_tokens as f64 } else { 0.0 },
            "hits": {"end": c.hit_end, "anchor": c.hit_anchor, "host": c.hit_host, "miss": c.miss}, "anchor_hit_tokens": c.anchor_tokens,
            "anchors_taken": {"head": c.taken[3], "branch": c.taken[2], "interval": c.taken[1]},
            "host_saves": c.host_saves, "host_restores": c.host_restores, "host_entries": self.host.len(), "host_mb": self.host_bytes() >> 20,
            "host_budget_mb": self.host_budget >> 20, "host_pinned_mb": self.hpages.len() * HPAGE >> 20, "evicted_live": c.evicted_live, "snapshot_ms": (c.snap_ms * 10.0).round() / 10.0,
            "host_save_ms": c.save_ms.round(), "host_restore_ms": c.restore_ms.round(), "pool": pool})
    }
    /// bring the device to a state that holds a prefix of `prompt` (< prompt.len()): a host-RAM entry, a live device
    /// snapshot, or an empty sequence (Qwen3.6 Engine::prepare, Opt 10). Returns (the reused length, the common prefix
    /// with the previous device sequence)
    fn prepare(&mut self, prompt: &[i32]) -> Result<(usize, usize)> {
        let p = prompt.len();
        let l = lcp(prompt, &self.cur).min(p - 1);
        self.clock += 1;
        for i in 0..self.snaps.len() { if self.snaps[i].pos <= l && self.live(i) { self.snaps[i].used = self.clock; } }
        let dev = (0..self.snaps.len()).filter(|&i| self.snaps[i].pos > 0 && self.snaps[i].pos <= l && self.live(i)).max_by_key(|&i| self.snaps[i].pos)
            .map(|i| (i, self.snaps[i].pos));
        let dpos = dev.map(|d| d.1).unwrap_or(0);
        if self.ac.on {
            let tip = (0..self.snaps.len()).filter(|&i| self.live(i)).map(|i| self.snaps[i].pos).max().unwrap_or(0);
            if tip > l && tip - l >= self.ac.save_min { self.save_to_host()?; }
        }
        let hostc = self.host.iter().filter(|e| e.toks.len() < p && prompt[..e.toks.len()] == e.toks[..]).map(|e| e.toks.len()).max();
        if let Some(hpos) = hostc.filter(|&hp| hp > dpos + 256) {
            if !self.snaps.is_empty() {
                self.save_to_host()?;
                let t0 = Instant::now();
                if let Some(hi) = self.host.iter().position(|e| e.toks.len() == hpos && prompt[..hpos] == e.toks[..]) {
                    self.m.reset(self.h)?;
                    self.cur = prompt[..hpos].to_vec();
                    // the recurrent state through a pool slot (no allocation), which then is a valid snapshot at hpos
                    let si = self.snap_slot();
                    let e = &self.host[hi];
                    let mut regions = self.m.kv_regions(hpos);
                    let kvb: usize = regions.iter().map(|r| r.1).sum();
                    if kvb != e.kv || e.state != self.snaps[si].buf.bytes { bail!("host entry {} + {} bytes != {kvb} + {}", e.kv, e.state, self.snaps[si].buf.bytes); }
                    regions.push((self.snaps[si].buf.ptr, e.state));
                    // pinned pages -> device (KV in place, the state into pool slot si), then the slot into the live state
                    for (dp, hp, n) in self.entry_pieces(e, &regions)? { self.h.h2d_async(dp, hp, n)?; }
                    self.h.stream_sync()?;
                    self.snap_copy(si, false)?;
                    self.m.set_pos(self.h, hpos)?;
                    self.clock += 1;
                    self.host[hi].used = self.clock;
                    let toks = self.cur.clone();
                    let s = &mut self.snaps[si];
                    s.pos = hpos; s.used = self.clock; s.valid = true; s.toks = toks; s.kind = SnapKind::End;
                    self.cs.hit_host += 1; self.cs.host_restores += 1; self.cs.restore_ms += t0.elapsed().as_secs_f64() * 1e3;
                    if self.log { println!("prompt cache: restored {hpos} tokens from host RAM in {:.1} ms", t0.elapsed().as_secs_f64() * 1e3); }
                    return Ok((hpos, l));
                }
            }
        }
        if let Some((i, pos)) = dev {
            self.snap_copy(i, false)?;
            self.m.set_pos(self.h, pos)?;
            self.clock += 1;
            self.snaps[i].used = self.clock;
            if self.snaps[i].kind == SnapKind::End { self.cs.hit_end += 1; } else { self.cs.hit_anchor += 1; self.cs.anchor_tokens += pos as u64; }
            if self.log && self.snaps[i].kind != SnapKind::End { println!("prompt cache: resumed at a {} anchor, {pos} tokens (common prefix {l})", self.snaps[i].kind.name()); }
            self.cur.truncate(pos);
            return Ok((pos, l));
        }
        if l < 512 { self.save_to_host()?; }
        self.m.reset(self.h)?;
        if !self.ac.on { for s in self.snaps.iter_mut() { s.valid = false; } }
        self.cur.clear();
        self.cs.miss += 1;
        Ok((0, l))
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
        self.rec = stats::GenRec::default();
        let (save0, snap0, rest0) = (self.cs.save_ms, self.cs.snap_ms, self.cs.restore_ms);
        let (reused, l0) = self.prepare(&r.prompt)?;
        let prep_ms = t0.elapsed().as_secs_f64() * 1e3;
        self.cs.requests += 1; self.cs.prompt_tokens += p as u64; self.cs.cache_tokens += reused as u64; self.cs.prefill_tokens += (p - reused) as u64;
        // prefill up to the last prompt token in pieces (cancellable), stopping at the Opt 10 anchor positions and at the
        // end for a snapshot, then the last token
        if reused < p - 1 {
            let cuts = self.anchor_cuts(&r.prompt, reused, l0);
            let mut at = reused;
            for (c, kind) in cuts.into_iter().chain([(p - 1, SnapKind::End)]) {
                while at < c {
                    if cancel.load(Ordering::SeqCst) {
                        self.cur.truncate(at.min(self.cur.len()));
                        let t = Timing { prompt_n: 0, cache_n: reused, prompt_ms: 0.0, gen_n: 0, gen_ms: 0.0, draft_n: 0, draft_acc: 0 };
                        self.rec.fin(p, &t, "cancelled");
                        return Ok(GenOut { toks: vec![], text: String::new(), finish: "cancelled", stop_word: String::new(), probs: vec![], t });
                    }
                    let end = (at + 4 * self.ub.max(1)).min(c);
                    m.prefill(h, &r.prompt[..at], &r.prompt[at..end], None, None)?;
                    self.cur.extend_from_slice(&r.prompt[at..end]);
                    at = end;
                }
                self.take_snapshot(c, kind)?;
            }
        }
        let samp = m.set_sampling(h, &r.samp)?;
        if last_dec_on() {
            m.set_token(h, r.prompt[p - 1])?;
            self.dec.step(m, h, &r.prompt)?;
            if m.has_mtp() { m.ingest_last_tok(h, r.prompt[p - 1], p - 1)?; } else { h.stream_sync()?; }
        } else {
            m.prefill(h, &r.prompt[..p - 1], &r.prompt[p - 1..], None, None)?;
        }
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
        if self.dv_prompt {
            if let Some(sp) = self.spec.as_mut() { m.draft_head_prompt(h, sp.dh.as_mut(), &r.prompt)?; }
        }
        let prompt_ms = t0.elapsed().as_secs_f64() * 1e3;
        let t1 = Instant::now();
        let stops: Vec<i32> = if r.ignore_eos { vec![] } else { self.eog.clone() };
        // test hook XTX_TEST_MAX_NEW=N: at most N generated tokens (prompt-cache studies with a partial model replaying
        // recorded conversations: the cache policy depends on the prompts only, the generation is not wanted)
        let max_new = r.max_new.min(self.test_max_new);
        let mut seq: Vec<i32> = r.prompt.clone();   // committed tokens (positions 0..seq.len())
        let mut pending = first;                    // emitted, not yet committed
        let mut emit = vec![first];
        let mut out: Vec<i32> = vec![];
        let mut bytes: Vec<u8> = vec![];
        let (mut finish, mut stop_word, mut stop_cut) = ("length", String::new(), None::<usize>);
        let mut dec = Utf8Inc::default();
        let mut n_probs_sent = 0usize;
        if let Some(sp) = self.spec.as_mut() {
            m.spec_start(h)?; sp.reset(); sp.pol.reset_stats(); sp.gather_us.clear();
        }
        // W9 (roadmap section 17): the per-step / per-round timing records (read by decode-bench only) would grow without bound in a server
        self.dec.clear();
        'outer: loop {
            for &t in &emit {
                if stops.contains(&t) { finish = "stop"; break 'outer; }
                out.push(t);
                if r.q4text { crate::toolparse::q4_push(self.tk, &self.k, t, &mut bytes); } else { bytes.extend(self.tk.token_bytes(t)); }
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
            if seq.len() + 1 >= m.ctx { break; }
            if r.test_delay_ms > 0 { std::thread::sleep(Duration::from_millis(r.test_delay_ms)); }
            if let Some(sp) = self.spec.as_mut() {
                let (em, mut nx) = sp.round(m, h, &seq, pending, None)?;
                let (nd, n) = (sp.last_nd, em.len() - 1);
                self.rec.sp.round(sp.last_ng, nd, n);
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
        if let Some(ng) = self.spec.as_mut().and_then(|s| s.ng.as_mut()) { ng.record_response(&out); }
        if let Some(dv) = self.dv.as_mut() {
            dv.observe_prompt(&r.prompt[reused..], r.learn);
            dv.observe_gen(&out, r.learn);
        }
        let ngs = self.spec.as_ref().and_then(|s| s.ng.as_ref()).map(|n| format!(", {}", n.stats())).unwrap_or_default();
        h.sync()?;
        let gen_ms = t1.elapsed().as_secs_f64() * 1e3;
        self.cur = seq;
        let used = self.total - h.mem_info()?.0;
        self.vram_peak = self.vram_peak.max(used);
        let mut text = String::from_utf8_lossy(&bytes).into_owned();
        if let Some(c) = stop_cut { text.truncate(c); }
        probs.truncate(out.len());
        if self.log { println!("request: prompt {p} tokens (reused {reused}), generated {} tokens, finish {finish}, drafted {dr} accepted {ac}{ngs}, grammar {}, {}; \
                                prompt {prompt_ms:.1} ms (prepare {prep_ms:.1}: host save {:.1}, host restore {:.1}; snapshots {:.1})",
                               out.len(), if grammar.is_some() { "on" } else { "off" }, if samp { "sampled" } else { "greedy" },
                               self.cs.save_ms - save0, self.cs.restore_ms - rest0, self.cs.snap_ms - snap0); }
        let t = Timing { prompt_n: p - reused, cache_n: reused, prompt_ms, gen_n: out.len(), gen_ms, draft_n: dr, draft_acc: ac };
        self.rec.fin(p, &t, finish);
        Ok(GenOut { toks: out.clone(), text, finish, stop_word, probs, t })
    }

    fn dv_rebuild(&mut self, reason: &str) -> Result<()> {
        let Some(dv) = self.dv.as_mut() else { return Ok(()) };
        let t0 = Instant::now();
        let order = dv.rank_order();
        let rank_ms = t0.elapsed().as_secs_f64() * 1e3;
        let mut set: Vec<i32> = order.iter().map(|&x| x as i32).collect();
        set.sort_unstable();
        let t1 = Instant::now();
        if let Some(sp) = self.spec.as_mut() {
            if self.dv_prompt { self.m.draft_head_set_base(sp.dh.as_mut(), order); }
            self.m.draft_head_set(self.h, sp.dh.as_mut(), &set)?;
        }
        let ms = t1.elapsed().as_secs_f64() * 1e3;
        dv.install(set, ms, rank_ms);
        dv.rebuilds += 1;
        if self.log || reason != "periodic" {
            println!("draft vocab: rebuild #{}, {reason} (rank {rank_ms:.1} ms, upload {ms:.1} ms, fnv {:016x})",
                     dv.rebuilds, crate::adapt::set_hash(&dv.set));
        }
        Ok(())
    }

    fn dv_maintain(&mut self) {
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

    fn dv_admin(&mut self, kind: Kind, b: &Value) -> (u16, String) {
        if self.dv.is_none() { return (400, err_of(400, "the adaptive draft vocabulary is off (--draft-vocab N with --draft-adaptive on)")); }
        let r = (|| -> Result<()> {
            if kind == Kind::DvReload {
                let f = b.get("file").and_then(|v| v.as_str()).ok_or_else(|| bad("\"file\" (ranked u32 id list) is required"))?;
                let ids = crate::dvocab::load_ids(f).map_err(|e| bad(format!("{e:#}")))?;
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
        // tool-text protection (as the Qwen3.6 path): special-token strings inside tool results / assistant text / history
        // tool calls stay ordinary text (docs/QWEN4.md section 22)
        let ap = crate::chat4::apply_protected(b, &self.k, Some(&self.protect)).map_err(|x| bad(format!("{x:#}")))?;
        let prompt = self.protect.encode(self.tk, &ap.marked);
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
                    vram_limit: usize, nd: usize, log: bool, ac: AnchorCfg) -> Result<()> {
    // host prompt cache: large blocks always mmapped (no dynamic threshold), so a freed entry goes back to the OS and the
    // resident host memory follows the cache's own accounting (glibc M_MMAP_THRESHOLD = -3)
    extern "C" { fn mallopt(param: i32, value: i32) -> i32; }
    unsafe { mallopt(-3, 1 << 20); }
    let g = crate::q4cmd::open(a, path)?;
    let tk = Tokenizer::from_gguf(&g)?;
    let k = Toks4::from_tokenizer(&tk)?;
    let name = argv(a, &["-a", "--alias"]).or_else(|| std::env::var("LLAMA_ARG_ALIAS").ok().filter(|s| !s.is_empty())).unwrap_or_else(|| std::path::Path::new(path).file_name().unwrap().to_string_lossy().into_owned());
    // sampling defaults of requests that leave a field out (llama-server): flags > GGUF general.sampling.* > llama.cpp
    let defaults = sampling_defaults(a, &g);
    println!("sampling defaults: temperature {}, top_k {}, top_p {}, min_p {}, repeat_penalty {} (last {}), presence {}, frequency {}",
             defaults.temp, defaults.top_k, defaults.top_p, defaults.min_p, defaults.rep, defaults.last_n, defaults.pres, defaults.freq);
    let sh = Arc::new(Shared { tk: OnceLock::new(), model_name: name, ctx, info: Mutex::new(json!({})), state: AtomicU8::new(LOADING),
        queued: AtomicUsize::new(0), busy: AtomicBool::new(false), defaults, dv: Mutex::new(json!({"enabled": false})), prof: Mutex::new(json!({"running": false})),
        stats: stats::Stats::new() });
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
    let mut dec = Decoder::new(&m, &h, graphs)?;
    if last_dec_on() {
        let tw = Instant::now();
        let ndg = dec.warmup(&m, &h)?;
        if ndg > 0 { println!("decode: pre-captured {ndg} hipGraphs in {:.0} ms", tw.elapsed().as_secs_f64() * 1e3); }
    }
    let dv_prompt = crate::q4model::draft_prompt(a)?;
    let dvn: usize = match argv(a, &["--draft-vocab"]).or_else(|| std::env::var("XTX_ARG_DRAFT_VOCAB").ok().filter(|s| !s.is_empty())) {
        Some(v) => v.parse().context("--draft-vocab / XTX_ARG_DRAFT_VOCAB")?,
        None => crate::q4model::DRAFT_VOCAB_DEF,
    };
    let adaptive = match argv(a, &["--draft-adaptive"]).as_deref() { None | Some("on") => true, Some("off") => false, Some(x) => bail!("--draft-adaptive {x}: on|off") };
    let mut dv: Option<crate::adapt::Adapt> = None;
    let spec = if nd > 0 {
        let dh = if dvn > 0 && dvn < m.vocab() && adaptive {
            let fnum = |n: &str, d: f64| -> Result<f64> { Ok(argv(a, &[n]).map(|v| v.parse::<f64>()).transpose().with_context(|| n.to_string())?.unwrap_or(d)) };
            let d = crate::adapt::Cfg::default();
            let cfg = crate::adapt::Cfg {
                n: dvn, adaptive: true,
                halflife: fnum("--draft-halflife", d.halflife)?.max(1.0),
                rebuild_every: fnum("--draft-rebuild-every", d.rebuild_every)?.max(1.0),
                prompt_w: fnum("--draft-prompt-weight", d.prompt_w)?,
                prior: fnum("--draft-prior", d.prior)?,
                cov_drop: fnum("--draft-cov-drop", d.cov_drop)?,
                save_every: fnum("--draft-state-every", d.save_every)?.max(1.0),
                state: argv(a, &["--draft-vocab-state"]).or_else(|| std::env::var("XTX_ARG_DRAFT_VOCAB_STATE").ok().filter(|s| !s.is_empty())),
            };
            let seed = argv(a, &["--draft-vocab-file"]).map(|f| crate::dvocab::load_ids(&f).map(|v| (v, f))).transpose()?;
            let mut ad = crate::adapt::Adapt::new(cfg, m.vocab(), crate::adapt::builtin_prio(&tk, m.vocab()), seed.as_ref().map(|(v, f)| (&v[..], f.clone())));
            if let Some(sp_path) = ad.cfg.state.clone() {
                match ad.load(&sp_path) {
                    Ok(true) => println!("draft vocab: state loaded from {sp_path} ({} distinct ids, {:.0} counted tokens)", ad.distinct(), ad.clock),
                    Ok(false) => println!("draft vocab: no state at {sp_path} yet (cold start)"),
                    Err(e) => println!("draft vocab: state {sp_path} ignored: {e:#}"),
                }
            }
            let t0 = Instant::now();
            let order = ad.rank_order();
            let rank_ms = t0.elapsed().as_secs_f64() * 1e3;
            let mut set: Vec<i32> = order.iter().map(|&x| x as i32).collect();
            set.sort_unstable();
            let fs: usize = argv(a, &["--draft-full-steps"]).map(|v| v.parse()).transpose()?.unwrap_or(0);
            let dh = if dv_prompt { m.draft_head_mixed(&h, dvn, Some(&order), fs)? } else { m.draft_head(&h, dvn, Some(&order), fs)? };
            let bytes = dh.as_ref().map(|x| x.bytes).unwrap_or(0);
            ad.install(set, 0.0, rank_ms);
            println!("draft vocabulary: adaptive top {dvn} (prompt_mix={}, seed {}, {} priority ids), compact head {:.1} MB, half-life {} tokens, re-rank every {} gen tokens; load set fnv {:016x}",
                     dv_prompt as u8, ad.seed_name, ad.info()["priority_ids"], bytes as f64 / 1e6, ad.cfg.halflife, ad.cfg.rebuild_every, crate::adapt::set_hash(&ad.set));
            *sh.dv.lock().unwrap() = ad.info();
            dv = Some(ad);
            dh
        } else {
            let dh = m.draft_head_args(&h, a)?;
            if dvn > 0 { *sh.dv.lock().unwrap() = json!({"enabled": true, "adaptive": false, "n": dvn, "prompt_mix": dv_prompt, "ranked_file": argv(a, &["--draft-vocab-file"])}); }
            dh
        };
        let mut sp = Spec4::new(&m, &h, nd, graphs)?.with_draft(dh)?.with_policy(a, MTP_ADAPTIVE_DEFAULT)?.with_ngram(a)?.with_tool_depth(k.tc as i32, k.tce as i32);
        let tw = Instant::now();
        let ngr = sp.warmup(&m, &h)?;
        println!("mtp: {nd} drafts per round ({}), pre-captured {ngr} hipGraphs in {:.0} ms", sp.pol.describe(), tw.elapsed().as_secs_f64() * 1e3);
        Some(sp)
    } else { None };
    let snap_bytes: usize = m.state_regions().iter().map(|r| r.1).sum();
    let room = budget.saturating_sub(m.plan_mb) << 20;
    let nsnap = if nsnap * snap_bytes > room { let k = room / snap_bytes.max(1); println!("prompt cache: --snapshots {nsnap} does not fit --budget-mb {budget}: {k}"); k } else { nsnap };
    let mut snaps = vec![];
    for _ in 0..nsnap { snaps.push(Snap4 { pos: 0, valid: false, buf: h.alloc(snap_bytes)?, toks: vec![], used: 0, kind: SnapKind::End }); }
    let snap_mb = snap_bytes as f64 / 1048576.0;
    let kv_tok = m.kv_regions(1024).iter().map(|r| r.1).sum::<usize>() as f64 / 1024.0;
    println!("prompt cache: {nsnap} device snapshots x {snap_mb:.1} MB = {:.1} MB VRAM (GDN conv + state, PLE ring, MTP row); host RAM cache {cache_ram} MB \
              (KV + indexer caches {:.1} KB per token + {snap_mb:.1} MB state per entry); anchors {}", nsnap as f64 * snap_mb, kv_tok / 1024.0,
             if ac.on { "on" } else { "off" });
    // host prompt cache pages: at most --cache-ram MB minus 1/64 (the token lists: 4 B per token, < 1/64 of the >= 256 B
    // per token of the pages), so the allocated pages + the token lists stay <= --cache-ram MB (hard cap)
    let host_pages_max = if cache_ram > 0 && kv_tok >= 256.0 { ((cache_ram << 20) - ((cache_ram << 20) >> 6)) / HPAGE } else { 0 };
    let t = Instant::now();
    let hpages: Vec<DevBuf> = (0..host_pages_max).map(|_| h.host_pinned(HPAGE)).collect::<Result<_>>()?;
    if host_pages_max > 0 { println!("prompt cache: {} MB of pinned host RAM ({host_pages_max} pages) in {:.0} ms", host_pages_max * HPAGE >> 20, t.elapsed().as_secs_f64() * 1e3); }
    let used_load = total - h.mem_info()?.0;
    println!("VRAM after load: device used {} MB, xtx {} MB", used_load >> 20, (used_load - (total - free0)) >> 20);
    if vram_limit > 0 && (used_load >> 20) > vram_limit { bail!("device VRAM after load {} MB > --vram-limit-mb {vram_limit}", used_load >> 20); }
    let eog = tk.eog_ids();
    let gv = GVocab::new(tk.pieces(), &eog);
    *sh.info.lock().unwrap() = json!({"model": "qwen4", "vram_before_load_mb": (total - free0) >> 20, "vram_after_load_mb": used_load >> 20,
        "xtx_vram_after_load_mb": (used_load - (total - free0)) >> 20, "mtp": nd, "ctx": ctx, "ub": ub, "snapshots": nsnap,
        "snapshot_mb": (snap_mb * 10.0).round() / 10.0, "cache_ram_mb": cache_ram, "kv_kb_per_token": (kv_tok / 102.4).round() / 10.0,
        "draft_vocab": spec.as_ref().and_then(|s| s.dh.as_ref()).map(|d| d.n).unwrap_or(0), "draft_vocab_adaptive": dv.is_some(),
        "draft_vocab_prompt": dv_prompt, "mtp_adaptive": spec.as_ref().map(|s| s.pol.describe()),
        "kv": m.kv.describe(),
        "sampling": "llama.cpp chain (penalties, top_k, top_p, min_p, temperature); greedy path at temperature 0"});
    let protect = crate::chat::Protect::new(&tk, g.get_s("tokenizer.chat_template").unwrap_or(""));
    let mut e = Engine4 { m: &m, h: &h, tk: &tk, k, gv, spec, dec, ub, cur: vec![], snaps, clock: 0, eog, sh: sh.clone(), log, force_tc: false, protect,
        vram_base: total - free0, vram_peak: used_load, total, n_req: 0, n_fixups: 0, n_rollbacks: 0, n_cancel: 0, n_err: 0,
        host: vec![], host_budget: cache_ram << 20, hfree: (0..hpages.len()).rev().collect(), hpages, host_pages_max, im_start: tk.id("<|im_start|>"), ac, cs: CacheStats::default(), snap_mb, rss_base: 0,
        test_max_new: std::env::var("XTX_TEST_MAX_NEW").ok().and_then(|v| v.parse().ok()).unwrap_or(usize::MAX), rec: stats::GenRec::default(),
        dv, dv_prompt };
    e.rss_base = rss_anon_mb();
    sh.info.lock().unwrap()["rss_anon_after_load_mb"] = json!(e.rss_base);
    unsafe { signal(15, on_signal); signal(2, on_signal); }
    *sh.stats.cfg.lock().unwrap() = json!({"arch": "qwen4exp", "ctx": ctx, "ub": ub, "mtp": nd, "mtp_policy": e.spec.as_ref().map(|s| s.pol.describe()),
        "kv": m.kv.describe(), "cache_ram_mb": cache_ram, "snapshots": nsnap, "anchors": e.ac.on, "ngram": e.spec.as_ref().map(|s| s.ng.is_some()).unwrap_or(false),
        "ngram_desc": e.spec.as_ref().and_then(|s| s.ng.as_ref()).map(|n| n.describe()), "host_page_mb": HPAGE >> 20});
    sh.stats.loaded();
    sh.state.store(READY, Ordering::SeqCst);
    println!("xtx serve (Qwen4): ready (ctx {ctx}, ub {ub}, mtp {nd}, prompt cache: {nsnap} device snapshots)");
    loop {
        if STOP.load(Ordering::SeqCst) {
            if let Some(dv) = e.dv.as_mut() {
                if dv.cfg.state.is_some() {
                    match dv.save() { Ok(()) => println!("draft vocab: state saved"), Err(x) => println!("draft vocab: state not saved: {x:#}") }
                }
            }
            println!("xtx serve: stopping (signal)");
            std::process::exit(0);
        }
        let job = match jrx.recv_timeout(Duration::from_millis(250)) { Ok(j) => j, Err(RecvTimeoutError::Timeout) => continue, Err(RecvTimeoutError::Disconnected) => break };
        sh.queued.fetch_sub(1, Ordering::SeqCst);
        if job.kind == Kind::Prof {
            job.tx.send(Out::Done(501, err_of(501, "live /profile is not supported for Qwen4"))).ok();
            continue;
        }
        if matches!(job.kind, Kind::DvReload | Kind::DvReset) {
            let (code, body) = e.dv_admin(job.kind, &job.body);
            job.tx.send(Out::Done(code, body)).ok();
            continue;
        }
        let queue_ms = job.t_in.elapsed().as_secs_f64() * 1e3;
        if job.cancel.load(Ordering::SeqCst) {
            e.n_cancel += 1;
            sh.stats.push(stats::Rec::new(kind_name(job.kind), 200, true, queue_ms, queue_ms, "", stats::GenRec::default()));
            continue;
        }
        sh.busy.store(true, Ordering::SeqCst);
        e.n_req += 1;
        e.rec = stats::GenRec::default();
        let (hits0, mut status) = (e.cs.hits(), 200u16);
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
            status = code;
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
        sh.stats.push(stats::Rec::new(kind_name(job.kind), status, false, queue_ms, job.t_in.elapsed().as_secs_f64() * 1e3, e.cs.src_since(hits0), e.rec));
        e.dv_maintain();
        sh.busy.store(false, Ordering::SeqCst);
        let now = total - h.mem_info().map(|x| x.0).unwrap_or(0);
        e.vram_peak = e.vram_peak.max(now);
        let mut info = sh.info.lock().unwrap();
        info["vram_now_mb"] = json!(now >> 20);
        info["vram_peak_mb"] = json!(e.vram_peak >> 20);
        info["xtx_vram_now_mb"] = json!(now.saturating_sub(e.vram_base) >> 20);
        info["xtx_vram_peak_mb"] = json!(e.vram_peak.saturating_sub(e.vram_base) >> 20);
        info["host_cache_mb"] = json!(e.host_bytes() >> 20);
        let rss = rss_anon_mb();
        info["rss_anon_mb"] = json!(rss);
        info["rss_anon_growth_mb"] = json!(rss as i64 - e.rss_base as i64);
        info["prompt_cache"] = e.cache_info();
        info["requests"] = json!(e.n_req); info["cancelled"] = json!(e.n_cancel); info["errors"] = json!(e.n_err);
        info["grammar_fixups"] = json!(e.n_fixups); info["grammar_rollbacks"] = json!(e.n_rollbacks);
        if let Some(n) = e.spec.as_ref().and_then(|s| s.ng.as_ref()) {
            info["ngram"] = json!({"ng_rounds": n.tot[0], "mtp_rounds": n.tot[1], "ng_tokens": n.tot[2], "mtp_tokens": n.tot[3]});
        }
        drop(info);
        *sh.stats.eng.lock().unwrap() = json!({"ctx_used": e.cur.len(), "host_entries": e.host.len(), "host_evicted": e.cs.host_evicted,
            "host_pages_used": e.hpages.len() - e.hfree.len(), "host_pages_free": e.hfree.len(), "host_pages_max": e.host_pages_max});
    }
    Ok(())
}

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
use crate::core::serve::http::*;
use crate::core::serve::stats;
use crate::core::chat::grammar::{GVocab, ToolGrammar};
use crate::core::hip::{DevBuf, Hip};
use crate::core::engine::{BatchRound, BatchStep, Decode, DeviceSampling, SlotState, SpecDecode, SpecRound};
use crate::core::chat::ChatFormat;
use std::ffi::c_void;
use crate::core::tok::tokenizer::Tokenizer;
use crate::core::chat::toolparse::ToolsInfo;
use crate::{flag, opt};
use anyhow::{bail, Context, Result};
use serde_json::{json, Value};
use std::net::TcpListener;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicUsize, Ordering};
use std::sync::mpsc::{channel, Receiver, RecvTimeoutError, Sender};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};
use crate::models::qwen4::grammar::Toks4;
use crate::models::qwen4::model::{batch_mtp_nd, batch_mtp_on, BatchDecoder, BatchSlotReq, BatchSpec, BatchSpecReq, Decoder, Spec as Spec4, Q4};
use std::collections::VecDeque;

/// XTX_Q4_LAST_DEC (default on, =0 off): evaluate the single trailing prompt token (u = 1) with the captured
/// decode hipGraph + single-token MTP ingest (~6 ms) instead of the batched WMMA prefill path (~48 ms).
fn last_dec_on() -> bool {
    crate::models::qwen4::opts::opts().last_dec
}

/// XTX_Q4_ADMIT_GUARD (default on, =0 off): require estimated KV pool room before admitting a concurrent slot.
pub(crate) fn admit_guard_on() -> bool {
    crate::models::qwen4::opts::opts().admit_guard
}

/// XTX_Q4_DEC_PER_CHUNK (default 4, clamped 1..=32): decode steps executed between concurrent prefill chunks.
pub(crate) fn decode_per_chunk() -> usize {
    crate::models::qwen4::opts::opts().dec_per_chunk
}

fn admission_pick_index(
    pending_needs: &[usize],
    any_resident: bool,
    effective_avail: usize,
    head_skips: usize,
    max_head_skips: usize,
    guard_on: bool,
    raw_avail: usize,
) -> Option<(usize, bool)> {
    if pending_needs.is_empty() {
        return None;
    }
    if !any_resident {
        return Some((0, false));
    }
    if !guard_on {
        return if raw_avail >= 16 { Some((0, false)) } else { None };
    }
    const MARGIN_PAGES: usize = 4;
    if pending_needs[0].saturating_add(MARGIN_PAGES) <= effective_avail {
        return Some((0, false));
    }
    if head_skips < max_head_skips {
        for (i, &need) in pending_needs.iter().enumerate().skip(1) {
            if need.saturating_add(MARGIN_PAGES) <= effective_avail {
                return Some((i, true));
            }
        }
    }
    None
}

#[derive(Clone, Copy)]
struct SnapMeta<'a> {
    pos: usize,
    valid: bool,
    live: bool,
    toks: &'a [i32],
    used: u64,
    kind: SnapKind,
}

fn is_snap_dominated(snaps: &[SnapMeta<'_>], i: usize) -> bool {
    let s = &snaps[i];
    if !s.live { return false; }
    snaps.iter().enumerate().any(|(j, o)| j != i && o.live && o.pos > s.pos && o.toks[..s.pos] == s.toks[..])
}

fn branch_lcp<'a>(prompt: &[i32], candidates: impl IntoIterator<Item = &'a [i32]>) -> usize {
    let end = prompt.len().saturating_sub(1);
    if end == 0 { return 0; }
    let mut best = 0usize;
    for other in candidates {
        let l = lcp(prompt, other);
        if l < other.len() && l < end {
            best = best.max(l);
        }
    }
    best
}

fn find_superseded_end(snaps: &[SnapMeta<'_>], toks: &[i32]) -> Option<usize> {
    let pos = toks.len();
    snaps.iter().enumerate()
        .filter(|(_, s)| s.live && s.kind == SnapKind::End && s.pos > 0 && s.pos < pos && toks[..s.pos] == s.toks[..])
        .max_by_key(|(_, s)| (s.pos, s.used))
        .map(|(i, _)| i)
}

fn snap_slot_tier(snaps: &[SnapMeta<'_>], i: usize, over_anchor_cap: bool, small_end_min: usize) -> u8 {
    let s = &snaps[i];
    if !s.valid { return 0; }
    if !s.live { return if s.kind.anchor() { 2 } else { 1 }; }
    let dom = is_snap_dominated(snaps, i);
    match s.kind {
        SnapKind::Interval => if dom { 3 } else { 7 },
        SnapKind::End => if dom { 4 } else if s.pos < small_end_min { 6 } else { 8 },
        SnapKind::Head | SnapKind::Branch => if over_anchor_cap { 5 } else { 9 },
    }
}

fn pick_snap_slot(snaps: &[SnapMeta<'_>], incoming: SnapKind, small_end_min: usize) -> (usize, u8) {
    let n = snaps.len();
    let max_anchors = if n <= 4 { (n / 2).max(1) } else { (n * 3 / 8).max(2) };
    let n_anchor = snaps.iter().filter(|s| s.live && s.kind.anchor()).count();
    let over_anchor_cap = n_anchor + usize::from(incoming.anchor()) > max_anchors;
    let best = (0..n)
        .min_by_key(|&i| (snap_slot_tier(snaps, i, over_anchor_cap, small_end_min), snaps[i].used, snaps[i].pos))
        .unwrap();
    (best, snap_slot_tier(snaps, best, over_anchor_cap, small_end_min))
}

fn should_skip_small_end(kind: SnapKind, pos: usize, replaced_in_place: bool, victim_tier: u8, small_end_min: usize) -> bool {
    kind == SnapKind::End && !replaced_in_place && pos < small_end_min && victim_tier >= 7
}

struct HostMeta {
    used: u64,
    pages: usize,
    protected: bool,
    superseded: bool,
}

fn plan_host_eviction(entries: &[HostMeta], free_pages: usize, need: usize, incoming_used: u64, respect_lru: bool) -> Option<(Vec<usize>, Vec<usize>)> {
    let superseded_idxs: Vec<usize> = entries.iter().enumerate()
        .filter(|(_, e)| e.superseded && !e.protected)
        .map(|(i, _)| i)
        .collect();
    let mut avail = free_pages + superseded_idxs.iter().map(|&i| entries[i].pages).sum::<usize>();
    let mut evicted_idxs = Vec::new();
    if avail < need {
        let mut cands: Vec<usize> = entries.iter().enumerate()
            .filter(|(_, e)| !e.protected && !e.superseded && (!respect_lru || e.used <= incoming_used))
            .map(|(i, _)| i)
            .collect();
        cands.sort_by_key(|&i| (entries[i].used, i));
        for i in cands {
            evicted_idxs.push(i);
            avail += entries[i].pages;
            if avail >= need { break; }
        }
    }
    if avail >= need { Some((superseded_idxs, evicted_idxs)) } else { None }
}

/// a device snapshot slot (allocated once at load): the recurrent state (Q4::state_regions) after the prefix `toks`
/// (pos tokens), usable while the device caches hold that prefix (toks a prefix of `cur`: live). kind: Opt 10 reason
struct Snap4 { pos: usize, valid: bool, buf: DevBuf, tail_kv: Option<DevBuf>, toks: Vec<i32>, used: u64, kind: SnapKind }
/// a host-RAM prompt-cache entry (section 17): the prefix and, in its pinned pages (in order), the position-indexed
/// caches of [0, pos) (Q4::kv_regions bytes, kv of them) followed by its recurrent state (state_regions bytes)
struct HostE4 { toks: Vec<i32>, pages: Vec<usize>, kv: usize, state: usize, used: u64, kind: SnapKind }
/// page of the host prompt cache (section 17.1): pinned host memory, all allocated at load (pinning runs at ~0.6-1.8 GB/s,
/// too slow for the request path), never freed, reused after evictions; an entry is a list of pages (no fragmentation)
const HPAGE: usize = 16 << 20;

fn pa(ptr: *mut c_void, off: usize) -> *mut c_void { unsafe { (ptr as *mut u8).add(off) as *mut c_void } }

/// anonymous resident memory of this process (RssAnon of /proc/self/status, kB -> MB): the host prompt cache lives there
pub(crate) fn rss_anon_mb() -> u64 {
    std::fs::read_to_string("/proc/self/status").ok().and_then(|s| s.lines().find(|l| l.starts_with("RssAnon:"))
        .and_then(|l| l.split_whitespace().nth(1)).and_then(|v| v.parse::<u64>().ok())).unwrap_or(0) >> 10
}

fn fnv_bytes2(a: &[u8], b: &[u8]) -> u64 {
    let mut h: u64 = 14695981039346656037;
    for &x in a { h ^= x as u64; h = h.wrapping_mul(1099511628211); }
    h ^= 0xff;
    h = h.wrapping_mul(1099511628211);
    for &x in b { h ^= x as u64; h = h.wrapping_mul(1099511628211); }
    h
}

pub(crate) struct Q4PrepCtx {
    pub(crate) k: Toks4,
    pub(crate) gv: GVocab,
    pub(crate) protect: crate::core::chat::Protect,
    gbnf_cache: crate::models::qwen4::chat::GbnfCache,
    gram_cache: Mutex<VecDeque<(u64, String, String, ToolGrammar)>>,
}

impl Q4PrepCtx {
    pub(crate) fn new(k: Toks4, gv: GVocab, protect: crate::core::chat::Protect) -> Self {
        Self {
            k,
            gv,
            protect,
            gbnf_cache: Mutex::new(VecDeque::new()),
            gram_cache: Mutex::new(VecDeque::new()),
        }
    }
}

/// The Qwen4 chat format (core::chat::ChatFormat): chat.rs template + grammar.rs tool grammar + toolparse Qwen4 notation
impl crate::core::chat::ChatFormat for Q4PrepCtx {
    fn chat_setup(&self, tk: &Tokenizer, b: &Value) -> Result<(ChatSetup, bool)> {
        // test hook (partial models never emit <tool_call>): tool_choice required (the prompt does not depend on it) and
        // the first token forced to <tool_call> (generate)
        let forced;
        let mut ftc = false;
        let b = if b.get("xtx_test_grammar_active").and_then(|v| v.as_bool()).unwrap_or(false) && b.get("tools").is_some() {
            ftc = true;
            let mut c = b.clone(); c["tool_choice"] = json!("required"); forced = c; &forced
        } else { b };
        // tool-text protection (as the Qwen3.6 path): special-token strings inside tool results / assistant text / history
        // tool calls stay ordinary text
        let ap = crate::models::qwen4::chat::apply_protected_cached(b, &self.k, Some(&self.protect), &self.gbnf_cache).map_err(|x| bad(format!("{x:#}")))?;
        let prompt = self.protect.encode(tk, &ap.marked);
        let info = if ap.choice_none { None } else { ToolsInfo::from_request_q4(b).map(|i| i.retain(&ap.allowed)) };
        let grammar = match &ap.grammar {
            Some(gb) => {
                let h = fnv_bytes2(gb.as_bytes(), ap.gen_prompt.as_bytes());
                let hit = {
                    let mut guard = self.gram_cache.lock().unwrap();
                    if let Some(pos) = guard.iter().position(|e| e.0 == h && e.1 == *gb && e.2 == ap.gen_prompt) {
                        let entry = guard.remove(pos).unwrap();
                        let res = entry.3.clone();
                        guard.push_front(entry);
                        Some(res)
                    } else {
                        None
                    }
                };
                match hit {
                    Some(g) => Some(g),
                    None => {
                        let mut g = ToolGrammar::new(gb, -1).map_err(|x| bad(format!("{x:#}")))?;
                        g.awaiting = false;
                        for t in crate::models::qwen4::chat::prefill_tokens(tk, &ap.gen_prompt) { g.accept(&self.gv, t)?; }
                        let mut guard = self.gram_cache.lock().unwrap();
                        if !guard.iter().any(|e| e.0 == h && e.1 == *gb && e.2 == ap.gen_prompt) {
                            if guard.len() >= 16 { guard.pop_back(); }
                            guard.push_front((h, gb.clone(), ap.gen_prompt.clone(), g.clone()));
                        }
                        Some(g)
                    }
                }
            }
            None => None,
        };
        Ok((ChatSetup { prompt, thinking: true, info, grammar, q4_prefix: Some(ap.parse_prefix) }, ftc))
    }
}

pub(crate) struct Engine4<'a, 'g> {
    m: &'a Q4<'g>, h: &'a Hip, tk: &'a Tokenizer, k: Toks4, prep: Arc<Q4PrepCtx>, spec: Option<Spec4>, dec: Decoder, ub: usize,
    cur: Vec<i32>, snaps: Vec<Snap4>, clock: u64, eog: Vec<i32>, sh: Arc<Shared>, log: bool,
    vram_base: usize, vram_peak: usize, total: usize,
    force_tc: bool, n_req: u64, n_fixups: u64, n_rollbacks: u64, n_cancel: u64, n_err: u64,
    /// host-RAM prompt cache: entries, hard cap (bytes), the pinned pages (allocated <= host_pages_max) and the free ones
    host: Vec<HostE4>, host_budget: usize, hpages: Vec<DevBuf>, hfree: Vec<usize>, host_pages_max: usize,
    /// Opt 10 anchors (as Qwen3.6): policy, <|im_start|> id, counters, device MB per snapshot
    ac: AnchorCfg, im_start: Option<i32>, cs: CacheStats, snap_mb: f64, rss_base: u64, test_max_new: usize,
    /// this request's numbers for /stats (host integers, set by generate)
    rec: stats::GenRec,
    /// Opt 6: adaptive draft vocabulary (persisted to --draft-vocab-state / XTX_ARG_DRAFT_VOCAB_STATE)
    dv: Option<crate::core::spec::adapt::Adapt>,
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
    fn live(&self, i: usize) -> bool {
        let s = &self.snaps[i];
        if !s.valid { return false; }
        if self.m.paged.is_some() {
            s.pos > 0 && self.m.has_prefix(&s.toks[..(s.pos / 64) * 64])
        } else {
            s.pos <= self.cur.len() && s.toks[..] == self.cur[..s.pos]
        }
    }
    /// device state regions <-> snapshot slot i
    fn snap_copy_slot(&self, i: usize, slot: usize, save: bool) -> Result<()> {
        let mut off = 0;
        let b = &self.snaps[i].buf;
        for (ptr, len) in self.m.state_regions_slot(slot) {
            if off + len > b.bytes { bail!("snapshot buffer too small"); }
            if save { self.h.d2d_async(pa(b.ptr, off), ptr, len)?; } else { self.h.d2d_async(ptr, pa(b.ptr, off), len)?; }
            off += len;
        }
        self.h.sync()
    }
    fn snap_copy(&self, i: usize, save: bool) -> Result<()> { self.snap_copy_slot(i, 0, save) }
    fn snap_metas(&self) -> Vec<SnapMeta<'_>> {
        self.snaps.iter().enumerate().map(|(i, s)| SnapMeta {
            pos: s.pos, valid: s.valid, live: self.live(i), toks: &s.toks, used: s.used, kind: s.kind,
        }).collect()
    }
    /// the pool slot to overwrite (caps anchors to reserve End slots, avoids cross-conversation dominance)
    fn snap_slot_for(&self, incoming: SnapKind) -> usize {
        let metas = self.snap_metas();
        pick_snap_slot(&metas, incoming, self.ac.save_min).0
    }
    /// snapshot the recurrent state of `slot` after `toks` (`pos = toks.len()` tokens, all prefilled)
    fn take_snapshot_slot(&mut self, slot: usize, toks_src: &[i32], kind: SnapKind) -> Result<()> {
        if self.snaps.is_empty() { return Ok(()); }
        let pos = toks_src.len();
        self.clock += 1;
        if let Some(i) = (0..self.snaps.len()).find(|&i| self.snaps[i].pos == pos && self.snaps[i].toks[..] == *toks_src && self.live(i)) {
            if kind.rank() > self.snaps[i].kind.rank() { self.snaps[i].kind = kind; }
            self.snaps[i].used = self.clock;
            return Ok(());
        }
        let t0 = Instant::now();
        let Some((i, spill_victim, was_live)) = ({
            let metas = self.snap_metas();
            let (i, replaced_in_place, victim_tier) = if kind == SnapKind::End {
                if let Some(prev_i) = find_superseded_end(&metas, toks_src) {
                    (prev_i, true, 0u8)
                } else {
                    let (vi, vt) = pick_snap_slot(&metas, kind, self.ac.save_min);
                    (vi, false, vt)
                }
            } else {
                let (vi, vt) = pick_snap_slot(&metas, kind, self.ac.save_min);
                (vi, false, vt)
            };
            if should_skip_small_end(kind, pos, replaced_in_place, victim_tier, self.ac.save_min) {
                None
            } else {
                let spill = !replaced_in_place
                    && metas[i].live
                    && metas[i].kind == SnapKind::End
                    && metas[i].pos >= self.ac.save_min
                    && !is_snap_dominated(&metas, i);
                let live = !replaced_in_place && metas[i].live;
                Some((i, spill, live))
            }
        }) else {
            return Ok(());
        };
        if spill_victim { let _ = self.save_snap_to_host(i, None, true); }
        if was_live { self.cs.evicted_live += 1; }
        if self.m.paged.is_some() && pos > 0 {
            self.m.register_full_pages(slot, toks_src);
            if !pos.is_multiple_of(64) {
                let tail_pg = *self.m.slot_pages_snapshot(slot).get(pos / 64).context("missing snapshot tail page")?;
                let tb = self.snaps[i].tail_kv.as_ref().context("missing snapshot tail buffer")?.ptr;
                self.m.copy_page_buf(self.h, tail_pg, tb, true)?;
            }
        }
        self.snap_copy_slot(i, slot, true)?;
        let toks = toks_src.to_vec();
        let s = &mut self.snaps[i];
        s.pos = pos; s.valid = true; s.toks = toks; s.used = self.clock; s.kind = kind;
        if kind != SnapKind::End { self.cs.taken[kind.rank() as usize] += 1; }
        self.cs.snap_ms += t0.elapsed().as_secs_f64() * 1e3;
        Ok(())
    }
    fn take_snapshot(&mut self, pos: usize, kind: SnapKind) -> Result<()> {
        let toks = self.cur[..pos].to_vec();
        self.take_snapshot_slot(0, &toks, kind)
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
    /// the copy pieces of a host buffer backed by `pages`: device regions split at page boundaries -> (device, host, bytes)
    fn pages_pieces(&self, pages: &[usize], regions: &[(*mut c_void, usize)]) -> Result<Vec<(*mut c_void, *mut c_void, usize)>> {
        let mut v = vec![];
        let mut ho = 0usize;
        for &(dp, len) in regions {
            let mut d = 0;
            while d < len {
                let (pg, off) = ((ho + d) / HPAGE, (ho + d) % HPAGE);
                if pg >= pages.len() { bail!("host prompt cache: entry of {} pages too small", pages.len()); }
                let n = (len - d).min(HPAGE - off);
                v.push((pa(dp, d), pa(self.hpages[pages[pg]].ptr, off), n));
                d += n;
            }
            ho += len;
        }
        Ok(v)
    }
    /// the copy pieces of entry e: device regions (kv_regions(pos) then the state, laid out in that order) split at the
    /// page boundaries -> (device address, host address, bytes)
    fn entry_pieces(&self, e: &HostE4, regions: &[(*mut c_void, usize)]) -> Result<Vec<(*mut c_void, *mut c_void, usize)>> {
        self.pages_pieces(&e.pages, regions)
    }
    /// Pinned host pages currently free or reclaimable by evicting passive `self.host` prefix-cache entries.
    /// Never counts pinned pages held by active `SwappedOut` slots.
    fn reclaimable_host_pages(&self) -> usize {
        self.hfree.len() + self.host.iter().map(|e| e.pages.len()).sum::<usize>()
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
    /// keep a snapshot `si` (or longest live snapshot in `-np 1`) in host RAM within --cache-ram
    fn save_snap_to_host(&mut self, si: usize, protect_toks: Option<&[i32]>, respect_lru: bool) -> Result<()> {
        if self.host_pages_max == 0 { return Ok(()); }
        let pos = self.snaps[si].pos;
        if pos < 512 || !self.live(si) || self.host.iter().any(|e| e.toks.len() == pos && e.toks[..] == self.snaps[si].toks[..]) {
            return Ok(());
        }
        let mut regions = if self.m.paged.is_some() {
            let full = (pos / 64) * 64;
            let Some(fp) = self.m.lookup_prefix(&self.snaps[si].toks[..full]) else { return Ok(()); };
            let tail = if !pos.is_multiple_of(64) { self.snaps[si].tail_kv.as_ref().map(|b| b.ptr) } else { None };
            self.m.kv_regions_with_tail(&fp, tail)
        } else {
            self.m.kv_regions(pos)
        };
        let kv: usize = regions.iter().map(|r| r.1).sum();
        let (sb_ptr, sb_bytes) = (self.snaps[si].buf.ptr, self.snaps[si].buf.bytes);
        let need = (kv + sb_bytes).div_ceil(HPAGE);
        let (si_kind, si_used) = (self.snaps[si].kind, self.snaps[si].used);
        let hmetas: Vec<HostMeta> = self.host.iter().map(|e| HostMeta {
            used: e.used,
            pages: e.pages.len(),
            protected: protect_toks.map(|pt| e.toks.len() == pt.len() && e.toks[..] == *pt).unwrap_or(false),
            superseded: si_kind == SnapKind::End && e.kind == SnapKind::End && e.toks.len() < pos && self.snaps[si].toks[..e.toks.len()] == e.toks[..],
        }).collect();
        let Some((superseded_idxs, evicted_idxs)) = plan_host_eviction(&hmetas, self.hfree.len(), need, si_used, respect_lru) else {
            if self.log { println!("prompt cache: {pos} tokens need {} MB > reclaimable host RAM", need * HPAGE >> 20); }
            return Ok(());
        };
        let t0 = Instant::now();
        self.cs.host_evicted += evicted_idxs.len() as u64;
        let mut to_remove = superseded_idxs;
        to_remove.extend_from_slice(&evicted_idxs);
        to_remove.sort_unstable();
        to_remove.dedup();
        for idx in to_remove.into_iter().rev() {
            let e = self.host.remove(idx);
            self.hfree.extend(e.pages);
        }
        let pages = self.hfree.split_off(self.hfree.len() - need);
        regions.push((sb_ptr, sb_bytes));
        let e = HostE4 { toks: self.snaps[si].toks.clone(), pages, kv, state: sb_bytes, used: si_used, kind: si_kind };
        let r = (|| -> Result<()> {
            for (dp, hp, n) in self.entry_pieces(&e, &regions)? { self.h.d2h_async(hp, dp, n)?; }
            self.h.stream_sync()
        })();
        if let Err(x) = r { self.hfree.extend(e.pages); return Err(x); }
        self.host.push(e);
        self.cs.host_saves += 1; self.cs.save_ms += t0.elapsed().as_secs_f64() * 1e3;
        if self.log {
            println!("prompt cache: saved {pos} tokens to host RAM ({} MB; {} entries, {} MB of {} MB) in {:.1} ms",
                need * HPAGE >> 20, self.host.len(), self.host_bytes() >> 20, self.host_budget >> 20, t0.elapsed().as_secs_f64() * 1e3);
        }
        Ok(())
    }
    /// keep the device sequence in host RAM: the longest live snapshot (>= 512 tokens) with the caches of its prefix.
    /// LRU eviction keeps the total <= --cache-ram (allocated bytes; entries are allocated with exact capacity)
    fn save_to_host(&mut self, protect_toks: Option<&[i32]>) -> Result<()> {
        if self.host_pages_max == 0 { return Ok(()); }
        let Some(si) = (0..self.snaps.len()).filter(|&i| self.live(i)).max_by_key(|&i| self.snaps[i].pos) else { return Ok(()) };
        self.save_snap_to_host(si, protect_toks, false)
    }
    /// Paged multi-slot prepare for `slot` with `prompt`: restores longest live `Snap4` or `HostE4` prefix.
    /// Caller sets `l0` (longest common prefix with known sequences) and ensures `slot` is freshly reset.
    fn prepare_slot(&mut self, slot: usize, prompt: &[i32], l0: usize) -> Result<usize> {
        let p = prompt.len();
        self.clock += 1;
        for i in 0..self.snaps.len() {
            let sp = self.snaps[i].pos;
            if sp > 0 && sp < p && prompt[..sp] == self.snaps[i].toks[..] && self.live(i) {
                self.snaps[i].used = self.clock;
            }
        }
        let dev = (0..self.snaps.len())
            .filter(|&i| {
                let sp = self.snaps[i].pos;
                sp > 0 && sp < p && prompt[..sp] == self.snaps[i].toks[..] && self.live(i)
            })
            .max_by_key(|&i| self.snaps[i].pos)
            .map(|i| (i, self.snaps[i].pos));
        let dpos = dev.map(|d| d.1).unwrap_or(0);
        let hostc = self.host.iter().filter(|e| e.toks.len() < p && prompt[..e.toks.len()] == e.toks[..]).map(|e| e.toks.len()).max();
        let restore_hpos = hostc
            .filter(|&hp| hp > dpos + 256)
            .filter(|&hp| !self.snaps.is_empty() && self.m.available_pages() >= hp.div_ceil(64) + 1);
        if let Some(hp) = restore_hpos {
            if let Some(hi) = self.host.iter().position(|e| e.toks.len() == hp && prompt[..hp] == e.toks[..]) {
                self.host[hi].used = self.clock;
            }
        }
        if self.ac.on && self.host_pages_max > 0 {
            let need_kv_pages = if restore_hpos.is_some() { p.div_ceil(64) } else { p.saturating_sub(dpos).div_ceil(64) };
            let free_kv = self.m.paged_stats().map(|st| st.free_pages).unwrap_or(0);
            if free_kv < need_kv_pages || restore_hpos.is_some() {
                let mut cands: Vec<(u64, usize, usize)> = {
                    let metas = self.snap_metas();
                    (0..self.snaps.len())
                        .filter(|&i| {
                            let s = &self.snaps[i];
                            metas[i].live
                                && s.kind == SnapKind::End
                                && s.pos >= self.ac.save_min
                                && !is_snap_dominated(&metas, i)
                                && lcp(prompt, &s.toks) + self.ac.save_min <= s.pos
                                && !self.host.iter().any(|e| e.toks.len() == s.pos && e.toks[..] == s.toks[..])
                        })
                        .map(|i| (self.snaps[i].used, self.snaps[i].pos, i))
                        .collect()
                };
                cands.sort_by_key(|&(used, pos, _)| (std::cmp::Reverse(used), std::cmp::Reverse(pos)));
                let prot = restore_hpos.map(|hp| &prompt[..hp]);
                for (_, _, ci) in cands.into_iter().take(2) {
                    let _ = self.save_snap_to_host(ci, prot, true);
                }
            }
        }
        if let Some(hpos) = restore_hpos {
            if self.host.iter().any(|e| e.toks.len() == hpos && prompt[..hpos] == e.toks[..]) {
                let t0 = Instant::now();
                self.m.reset_slot(self.h, slot)?;
                self.m.ensure_pages(self.h, slot, hpos)?;
                let si = self.snap_slot_for(SnapKind::End);
                let (spill_si, was_live) = {
                    let metas = self.snap_metas();
                    (metas[si].live && metas[si].kind == SnapKind::End && !is_snap_dominated(&metas, si), metas[si].live)
                };
                if spill_si { let _ = self.save_snap_to_host(si, Some(&prompt[..hpos]), true); }
                if was_live { self.cs.evicted_live += 1; }
                if let Some(hi) = self.host.iter().position(|e| e.toks.len() == hpos && prompt[..hpos] == e.toks[..]) {
                    let e = &self.host[hi];
                    let mut regions = self.m.kv_regions_slot(slot, hpos);
                    let kvb: usize = regions.iter().map(|r| r.1).sum();
                    if kvb != e.kv || e.state != self.snaps[si].buf.bytes {
                        bail!("host entry {} + {} bytes != {kvb} + {}", e.kv, e.state, self.snaps[si].buf.bytes);
                    }
                    regions.push((self.snaps[si].buf.ptr, e.state));
                    for (dp, hp, n) in self.entry_pieces(e, &regions)? { self.h.h2d_async(dp, hp, n)?; }
                    self.h.stream_sync()?;
                    self.snap_copy_slot(si, slot, false)?;
                    self.m.register_full_pages(slot, &prompt[..hpos]);
                    if !hpos.is_multiple_of(64) {
                        let tail_pg = *self.m.slot_pages_snapshot(slot).get(hpos / 64).context("host restore missing tail page")?;
                        let tb = self.snaps[si].tail_kv.as_ref().context("missing snapshot tail buffer")?.ptr;
                        self.m.copy_page_buf(self.h, tail_pg, tb, true)?;
                    }
                    self.clock += 1;
                    self.host[hi].used = self.clock;
                    let s = &mut self.snaps[si];
                    s.pos = hpos; s.used = self.clock; s.valid = true; s.toks = prompt[..hpos].to_vec(); s.kind = SnapKind::End;
                    self.cs.hit_host += 1; self.cs.host_restores += 1; self.cs.restore_ms += t0.elapsed().as_secs_f64() * 1e3;
                    if self.log { println!("prompt cache: restored {hpos} tokens to slot {slot} from host RAM in {:.1} ms", t0.elapsed().as_secs_f64() * 1e3); }
                    return Ok(hpos);
                }
            }
        }
        if let Some((i, pos)) = dev {
            let full = (pos / 64) * 64;
            if full > 0 {
                let got = self.m.match_prefix(self.h, slot, &prompt[..full])?;
                if got != full {
                    self.m.reset_slot(self.h, slot)?;
                    self.cs.miss += 1;
                    return Ok(0);
                }
            }
            if !pos.is_multiple_of(64) {
                if self.m.available_pages() < 1 {
                    self.m.reset_slot(self.h, slot)?;
                    self.cs.miss += 1;
                    return Ok(0);
                }
                self.m.ensure_pages(self.h, slot, pos)?;
                let tail_pg = *self.m.slot_pages_snapshot(slot).get(pos / 64).context("snap restore missing tail page")?;
                let tb = self.snaps[i].tail_kv.as_ref().context("missing snapshot tail buffer")?.ptr;
                self.m.copy_page_buf(self.h, tail_pg, tb, false)?;
            }
            self.snap_copy_slot(i, slot, false)?;
            self.clock += 1;
            self.snaps[i].used = self.clock;
            if self.snaps[i].kind == SnapKind::End { self.cs.hit_end += 1; } else { self.cs.hit_anchor += 1; self.cs.anchor_tokens += pos as u64; }
            if self.log && self.snaps[i].kind != SnapKind::End {
                println!("prompt cache: slot {slot} resumed at a {} anchor, {pos} tokens (common prefix {l0})", self.snaps[i].kind.name());
            }
            return Ok(pos);
        }
        self.cs.miss += 1;
        Ok(0)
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
        let branch_l0 = branch_lcp(
            prompt,
            self.snaps.iter().filter(|s| s.valid).map(|s| s.toks.as_slice())
                .chain(self.host.iter().map(|e| e.toks.as_slice())),
        );
        self.clock += 1;
        for i in 0..self.snaps.len() { if self.snaps[i].pos <= l && self.live(i) { self.snaps[i].used = self.clock; } }
        let dev = (0..self.snaps.len()).filter(|&i| self.snaps[i].pos > 0 && self.snaps[i].pos <= l && self.live(i)).max_by_key(|&i| self.snaps[i].pos)
            .map(|i| (i, self.snaps[i].pos));
        let dpos = dev.map(|d| d.1).unwrap_or(0);
        if self.ac.on {
            let tip = (0..self.snaps.len()).filter(|&i| self.live(i)).map(|i| self.snaps[i].pos).max().unwrap_or(0);
            if tip > l && tip - l >= self.ac.save_min { self.save_to_host(None)?; }
        }
        let hostc = self.host.iter().filter(|e| e.toks.len() < p && prompt[..e.toks.len()] == e.toks[..]).map(|e| e.toks.len()).max();
        if let Some(hpos) = hostc.filter(|&hp| hp > dpos + 256) {
            if !self.snaps.is_empty() {
                self.save_to_host(Some(&prompt[..hpos]))?;
                let t0 = Instant::now();
                if let Some(hi) = self.host.iter().position(|e| e.toks.len() == hpos && prompt[..hpos] == e.toks[..]) {
                    self.m.reset(self.h)?;
                    for s in self.snaps.iter_mut() { s.valid = false; }
                    self.m.ensure_pages(self.h, 0, hpos)?;
                    self.cur = prompt[..hpos].to_vec();
                    // the recurrent state through a pool slot (no allocation), which then is a valid snapshot at hpos
                    let si = self.snap_slot_for(SnapKind::End);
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
                    return Ok((hpos, branch_l0));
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
            return Ok((pos, branch_l0));
        }
        if l < 512 { self.save_to_host(None)?; }
        self.m.reset(self.h)?;
        for s in self.snaps.iter_mut() { s.valid = false; }
        self.cur.clear();
        self.cs.miss += 1;
        Ok((0, branch_l0))
    }
    fn reset_all(&mut self) -> Result<()> { for s in self.snaps.iter_mut() { s.valid = false; } self.cur.clear(); self.m.reset(self.h) }
    /// the grammar's choice for a row whose own choice it rejects: greedy = masked argmax of the host row; sampled = the
    /// device chain on the masked row (dev: None = decode / prefill logits, Some(r) = verify row r; pos = the token's
    /// position, its RNG position)
    fn fix(&mut self, g: &ToolGrammar, samp: bool, row: &dyn Fn() -> Result<Vec<f32>>, dev: Option<usize>, pos: usize) -> Result<i32> {
        let bits = g.mask(&self.prep.gv);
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
        if crate::core::trace::on() { crate::core::trace::request(0); }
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
            if std::mem::take(&mut self.force_tc) && first != self.k.tc as i32 && g.allows(&self.prep.gv, self.k.tc as i32) {
                first = self.k.tc as i32;
                m.set_token(h, first)?;
                self.n_fixups += 1;
            }
            if !g.allows(&self.prep.gv, first) {
                if row0.is_none() && !samp { row0 = Some(m.logits(h)?); }
                let r0 = row0.clone();
                first = self.fix(g, samp, &|| Ok(r0.clone().unwrap()), None, p)?;
                m.set_token(h, first)?;
            }
            g.accept(&self.prep.gv, first)?;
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
                if r.q4text { crate::models::qwen4::chat::q4_push(self.tk, &self.k, t, &mut bytes); } else { bytes.extend(self.tk.token_bytes(t)); }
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
                        if g.allows(&self.prep.gv, em[k]) {
                            g.accept(&self.prep.gv, em[k])?;
                            new_emit.push(em[k]);
                            if g.g.finished() { committed = k + 1; done = true; break; }
                            continue;
                        }
                        // draft k rejected by the grammar: commit em[..k] (pending + k - 1 drafts), the masked choice
                        // of verify row k - 1 becomes the pending token
                        let t = if samp {
                            let bits = g.mask(&self.prep.gv);
                            self.n_fixups += 1;
                            if !bits.iter().any(|&b| b != 0) { bail!("tool-call grammar allows no token"); }
                            m.masked_sample(h, Some(k - 1), &bits, seq.len() + k)?
                        } else {
                            let rk = row(k - 1, &rows)?;
                            let bits = g.mask(&self.prep.gv);
                            self.n_fixups += 1;
                            masked_argmax(&rk, &bits).context("tool-call grammar allows no token")?
                        };
                        m.spec_fixup(h, nd, n, k - 1, t)?;
                        self.n_rollbacks += 1;
                        g.accept(&self.prep.gv, t)?;
                        new_emit.push(t);
                        committed = k; nx = t; done = true;
                        break;
                    }
                    if !done {
                        if !g.allows(&self.prep.gv, nx) {
                            let bits = g.mask(&self.prep.gv);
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
                        g.accept(&self.prep.gv, nx)?;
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
                    if !g.allows(&self.prep.gv, t) {
                        if row.is_none() && !samp { row = Some(m.logits(h)?); }
                        let r1 = row.clone();
                        t = self.fix(g, samp, &|| Ok(r1.clone().unwrap()), None, seq.len())?;
                        m.set_token(h, t)?;
                    }
                    g.accept(&self.prep.gv, t)?;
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
                     dv.rebuilds, crate::core::spec::adapt::set_hash(&dv.set));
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
    fn chat_setup_slot(&self, b: &Value) -> Result<(ChatSetup, bool)> {
        self.prep.chat_setup(self.tk, b)
    }
}

impl<'a, 'g> Eng<'a> for Engine4<'a, 'g> {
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

#[derive(Clone)]
enum ResumePhase {
    Prefilling { at: usize, cuts: Vec<(usize, SnapKind)>, cut_idx: usize },
    EvalLast,
    Decoding { pending: i32 },
}

impl ResumePhase {
    fn into_phase(self) -> SlotPhase {
        match self {
            ResumePhase::Prefilling { at, cuts, cut_idx } => SlotPhase::Prefilling { at, cuts, cut_idx },
            ResumePhase::EvalLast => SlotPhase::EvalLast,
            ResumePhase::Decoding { pending } => SlotPhase::Decoding { pending },
        }
    }
}

enum SwapBacking {
    HostRam { pages: Vec<usize>, kv_bytes: usize, state_bytes: usize, mtp_valid: bool },
    Recompute,
}

enum SlotPhase {
    Prefilling { at: usize, cuts: Vec<(usize, SnapKind)>, cut_idx: usize },
    EvalLast,
    Decoding { pending: i32 },
    Recomputing { at: usize, resume: Box<ResumePhase> },
    SwappedOut {
        backing: SwapBacking,
        resume: Box<ResumePhase>,
        min_resume_pages: usize,
        swapped_at: u64,
    },
}

struct ActiveSlot {
    kind: Kind,
    resp: SlotResponder,
    cancel: Arc<AtomicBool>,
    t_in: Instant,
    t_req: Instant,
    t_gen: Option<Instant>,
    prep_ms: f64,
    save0: f64,
    snap0: f64,
    rest0: f64,
    hits0: [u64; 4],
    prepared: bool,
    reused: usize,
    samp: bool,
    mtp_valid: bool,
    force_tc: bool,
    seq: Vec<i32>,
    out: Vec<i32>,
    bytes: Vec<u8>,
    probs: Vec<TokProb>,
    n_probs_sent: usize,
    utf8: Utf8Inc,
    stop_word: String,
    stop_cut: Option<usize>,
    rec: stats::GenRec,
    draft_n: u64,
    draft_acc: u64,
    phase: SlotPhase,
}

impl ActiveSlot {
    fn is_swapped(&self) -> bool {
        matches!(self.phase, SlotPhase::SwappedOut { .. })
    }
    fn swapped_mb(&self) -> usize {
        match &self.phase {
            SlotPhase::SwappedOut { backing: SwapBacking::HostRam { pages, .. }, .. } => (pages.len() * HPAGE) >> 20,
            _ => 0,
        }
    }
    fn take_swap_hpages(&mut self) -> Vec<usize> {
        match &mut self.phase {
            SlotPhase::SwappedOut { backing: SwapBacking::HostRam { pages, .. }, .. } => std::mem::take(pages),
            _ => vec![],
        }
    }
}

fn process_emitted(slot: &mut ActiveSlot, new_toks: &[i32], tk: &Tokenizer, k: &Toks4, eog: &[i32],
                   ctx: usize, test_max_new: usize, slot_id: usize) -> Option<&'static str> {
    let stops: &[i32] = if slot.resp.req.ignore_eos { &[] } else { eog };
    let max_new = slot.resp.req.max_new.min(test_max_new);
    let mut eog_hit = false;
    for &t in new_toks {
        if stops.contains(&t) { eog_hit = true; break; }
        slot.out.push(t);
        if slot.resp.req.q4text { crate::models::qwen4::chat::q4_push(tk, k, t, &mut slot.bytes); } else { slot.bytes.extend(tk.token_bytes(t)); }
        if slot.out.len() >= max_new { break; }
    }
    let old_len = slot.utf8.text.len();
    slot.utf8.feed(&slot.bytes);
    if eog_hit { return Some("stop"); }
    let text_now = slot.utf8.text.as_str();
    if let Some((cut, w)) = first_stop(text_now, old_len, &slot.resp.req.stops) {
        slot.stop_cut = Some(cut);
        slot.stop_word = w.clone();
        return Some("stop");
    }
    if slot.out.len() >= max_new { return Some("length"); }
    if slot.resp.grammar.as_ref().map(|g| g.g.finished()).unwrap_or(false) { return Some("stop"); }
    let hold = slot.resp.req.stops.iter().map(|s| partial_stop(text_now, s)).max().unwrap_or(0);
    let ok = slot.resp.on_step(tk, slot_id, Step {
        text: &text_now[..text_now.len() - hold],
        probs: &slot.probs[slot.n_probs_sent..],
        n_tokens: slot.out.len(),
    });
    slot.n_probs_sent = slot.probs.len();
    if !ok || slot.cancel.load(Ordering::SeqCst) { return Some("cancelled"); }
    if slot.seq.len() + 1 >= ctx { return Some("length"); }
    None
}

fn check_stop_sig(dv: &mut Option<crate::core::spec::adapt::Adapt>) {
    if STOP.load(Ordering::SeqCst) {
        if let Some(dv) = dv.as_mut() {
            if dv.cfg.state.is_some() {
                match dv.save() { Ok(()) => println!("draft vocab: state saved"), Err(x) => println!("draft vocab: state not saved: {x:#}") }
            }
        }
        println!("xtx serve: stopping (signal)");
        std::process::exit(0);
    }
}

fn publish_telemetry<'a, 'g>(e: &mut Engine4<'a, 'g>, slots: &[Option<ActiveSlot>], slot0_in_spec: bool,
                             swap_out_count: u64, swap_in_count: u64, recompute_count: u64, batch_hist: &[u64; 5]) {
    let active_cnt = slots.iter().filter(|s| s.is_some()).count();
    let swapped_cnt = slots.iter().filter(|s| s.as_ref().map(|sl| sl.is_swapped()).unwrap_or(false)).count();
    e.sh.active_slots.store(active_cnt, Ordering::SeqCst);
    e.sh.busy.store(active_cnt > 0, Ordering::SeqCst);
    let mut sl_arr = Vec::with_capacity(slots.len());
    let mut ctx_used = 0usize;
    let q = e.sh.queued.load(Ordering::SeqCst);
    for (s, sl_opt) in slots.iter().enumerate() {
        let (pv, ps) = e.m.slot_page_counts(s);
        if let Some(sl) = sl_opt {
            ctx_used = ctx_used.max(sl.seq.len());
            let tg_tps = sl.t_gen.map(|tg| {
                let dt = tg.elapsed().as_secs_f64();
                if dt > 0.0 && !sl.out.is_empty() { (10.0 * sl.out.len() as f64 / dt).round() / 10.0 } else { 0.0 }
            }).unwrap_or(0.0);
            let st_str = match &sl.phase {
                SlotPhase::Prefilling {..} | SlotPhase::EvalLast => "prefilling",
                SlotPhase::Recomputing {..} => "recomputing",
                SlotPhase::Decoding {..} => "decoding",
                SlotPhase::SwappedOut {..} => "swapped_out",
            };
            let is_sw = sl.is_swapped();
            sl_arr.push(json!({"id": s, "n_ctx": e.m.ctx, "state": st_str, "is_processing": !is_sw, "n_ctx_used": sl.seq.len(),
                "pages_vram": pv, "pages_shared": ps, "swapped_mb": sl.swapped_mb(), "tg_tps": tg_tps,
                "speculative": s == 0 && slot0_in_spec && !is_sw, "n_queued": if s == 0 { q } else { 0 }}));
        } else {
            sl_arr.push(json!({"id": s, "n_ctx": e.m.ctx, "state": "idle", "is_processing": false, "n_ctx_used": 0,
                "pages_vram": pv, "pages_shared": ps, "swapped_mb": 0, "tg_tps": 0.0,
                "speculative": false, "n_queued": if s == 0 { q } else { 0 }}));
        }
    }
    *e.sh.slots_info.lock().unwrap() = Value::Array(sl_arr);
    let now = e.total - e.h.mem_info().map(|x| x.0).unwrap_or(0);
    e.vram_peak = e.vram_peak.max(now);
    let mut info = e.sh.info.lock().unwrap();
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
    let mut eng_v = json!({"ctx_used": if active_cnt > 0 { ctx_used } else { e.cur.len() }, "host_entries": e.host.len(),
        "host_evicted": e.cs.host_evicted, "host_pages_used": e.hpages.len() - e.hfree.len(),
        "host_pages_free": e.hfree.len(), "host_pages_max": e.host_pages_max});
    if let Some(st) = e.m.paged_stats() {
        eng_v["kv_pool"] = json!({
            "total_pages": st.total_pages,
            "active_pages": st.active_pages,
            "used_pages": st.active_pages,
            "shared_pages": st.shared_pages,
            "cached_pages": st.cached_pages,
            "free_pages": st.free_pages,
            "page_tokens": crate::core::kvpool::PAGE_TOKENS,
            "active_slots": active_cnt,
            "swapped_slots": swapped_cnt,
            "max_slots": slots.len(),
            "swap_out_count": swap_out_count,
            "swap_in_count": swap_in_count,
            "recompute_count": recompute_count,
            "batch_hist": &batch_hist[1..=slots.len().min(4)],
        });
    }
    *e.sh.stats.eng.lock().unwrap() = eng_v;
}

impl<'a, 'g> Engine4<'a, 'g> {
    fn exit_slot0_spec(&mut self, slots: &mut [Option<ActiveSlot>], slot0_in_spec: &mut bool) -> Result<()> {
        if *slot0_in_spec {
            if let Some(s0) = slots[0].as_mut() {
                if let Ok((dr, ac)) = self.m.spec_stats(self.h) {
                    s0.draft_n += dr;
                    s0.draft_acc += ac;
                }
                s0.mtp_valid = self.m.has_mtp();
            }
            self.m.spec_end(self.h)?;
            *slot0_in_spec = false;
        }
        Ok(())
    }

    fn finish_slot(&mut self, slots: &mut [Option<ActiveSlot>], s: usize, finish: &'static str,
                   slot0_in_spec: &mut bool, bspec: Option<&mut BatchSpec>) -> Result<()> {
        if s == 0 && *slot0_in_spec {
            self.exit_slot0_spec(slots, slot0_in_spec)?;
        }
        if let Some(bs) = bspec {
            bs.reset_slot_par(s);
        }
        let Some(mut slot) = slots[s].take() else { return Ok(()); };
        let freed_hp = slot.take_swap_hpages();
        if !freed_hp.is_empty() {
            self.hfree.extend(freed_hp);
        }
        let queue_ms = slot.t_req.saturating_duration_since(slot.t_in).as_secs_f64() * 1e3;
        let total_ms = slot.t_in.elapsed().as_secs_f64() * 1e3;
        if finish == "cancelled" {
            self.n_cancel += 1;
            self.sh.stats.push(stats::Rec::new(kind_name(slot.kind), 200, true, queue_ms, total_ms, "", slot.rec));
        } else {
            let p = slot.resp.req.prompt.len();
            let gen_ms = slot.t_gen.map(|tg| tg.elapsed().as_secs_f64() * 1e3).unwrap_or(0.0);
            let mut text = String::from_utf8_lossy(&slot.bytes).into_owned();
            if let Some(c) = slot.stop_cut { text.truncate(c); }
            slot.probs.truncate(slot.out.len());
            if let Some(sp) = self.spec.as_mut() {
                if let Some(ng) = sp.ng.as_mut() { ng.record_response(&slot.out); }
            }
            if let Some(dv) = self.dv.as_mut() {
                dv.observe_prompt(&slot.resp.req.prompt[slot.reused..], slot.resp.req.learn);
                dv.observe_gen(&slot.out, slot.resp.req.learn);
            }
            if self.log {
                println!("request(slot {s}): prompt {p} tokens (reused {}), generated {} tokens, finish {finish}, drafted {} accepted {}, grammar {}, {}; \
                          prompt {:.1} ms (save {:.1}, restore {:.1}; snapshots {:.1})",
                         slot.reused, slot.out.len(), slot.draft_n, slot.draft_acc,
                         if slot.resp.grammar.is_some() { "on" } else { "off" },
                         if slot.samp { "sampled" } else { "greedy" },
                         slot.prep_ms, self.cs.save_ms - slot.save0, self.cs.restore_ms - slot.rest0, self.cs.snap_ms - slot.snap0);
            }
            let t = Timing { prompt_n: p - slot.reused, cache_n: slot.reused, prompt_ms: slot.prep_ms,
                gen_n: slot.out.len(), gen_ms, draft_n: slot.draft_n, draft_acc: slot.draft_acc };
            slot.rec.fin(p, &t, finish);
            slot.resp.on_finish(self.tk, s, &GenOut { toks: slot.out.clone(), text, finish, stop_word: slot.stop_word.clone(), t, probs: slot.probs.clone() });
            let src = if slot.prepared { self.cs.src_since(slot.hits0) } else { "" };
            self.sh.stats.push(stats::Rec::new(kind_name(slot.kind), 200, false, queue_ms, total_ms, src, slot.rec));
            if slot.seq.len() >= 64 { self.m.register_full_pages(s, &slot.seq); }
            if !slot.seq.is_empty() { self.cur = slot.seq; }
        }
        self.m.reset_slot(self.h, s)?;
        if !*slot0_in_spec && slots.iter().all(|x| x.is_none()) {
            self.dv_maintain();
        }
        Ok(())
    }

    fn live_shared_prefix_pages(&self, prompt: &[i32]) -> usize {
        let p = prompt.len();
        let best = (0..self.snaps.len())
            .filter(|&i| {
                let sp = self.snaps[i].pos;
                sp > 0 && sp < p && prompt[..sp] == self.snaps[i].toks[..] && self.live(i)
            })
            .map(|i| self.snaps[i].pos)
            .max()
            .unwrap_or(0);
        best / crate::core::kvpool::PAGE_TOKENS
    }

    fn prepare_active_slot(&mut self, slots: &mut [Option<ActiveSlot>], s: usize) -> Result<()> {
        if slots[s].as_ref().map(|sl| sl.prepared).unwrap_or(true) { return Ok(()); }
        let prompt = slots[s].as_ref().unwrap().resp.req.prompt.clone();
        let p = prompt.len();
        let l0 = branch_lcp(
            &prompt,
            slots.iter().enumerate()
                .filter(|&(oi, _)| oi != s)
                .filter_map(|(_, o)| o.as_ref().map(|os| os.resp.req.prompt.as_slice()))
                .chain(self.snaps.iter().filter(|sn| sn.valid).map(|sn| sn.toks.as_slice()))
                .chain(self.host.iter().map(|e| e.toks.as_slice())),
        );
        let hits0 = self.cs.hits();
        let (save0, snap0, rest0) = (self.cs.save_ms, self.cs.snap_ms, self.cs.restore_ms);
        if crate::core::trace::on() { crate::core::trace::request(s); }
        let t_req = Instant::now();
        let reused = self.prepare_slot(s, &prompt, l0)?;
        self.cs.requests += 1;
        self.cs.prompt_tokens += p as u64;
        self.cs.cache_tokens += reused as u64;
        self.cs.prefill_tokens += (p - reused) as u64;
        let samp_cfg = slots[s].as_ref().unwrap().resp.req.samp;
        let samp = self.m.set_sampling_slot(self.h, s, &samp_cfg)?;
        let cuts = if reused < p - 1 { self.anchor_cuts(&prompt, reused, l0) } else { vec![] };
        let sl = slots[s].as_mut().unwrap();
        sl.t_req = t_req;
        sl.hits0 = hits0;
        sl.save0 = save0;
        sl.snap0 = snap0;
        sl.rest0 = rest0;
        sl.reused = reused;
        sl.samp = samp;
        sl.seq = prompt[..reused].to_vec();
        sl.prepared = true;
        sl.phase = if reused < p - 1 {
            SlotPhase::Prefilling { at: reused, cuts, cut_idx: 0 }
        } else {
            SlotPhase::EvalLast
        };
        Ok(())
    }

    fn pick_victim_slot(&self, slots: &[Option<ActiveSlot>], exclude: Option<usize>) -> Option<usize> {
        let candidate = |require_reclaimable: bool| -> Option<usize> {
            (0..slots.len())
                .filter_map(|s| {
                    if Some(s) == exclude { return None; }
                    let sl = slots[s].as_ref()?;
                    if !sl.prepared || sl.is_swapped() { return None; }
                    let has_pages = if require_reclaimable {
                        self.m.slot_reclaimable_pages(s) > 0
                    } else {
                        self.m.slot_page_counts(s).0 > 0
                    };
                    if !has_pages { return None; }
                    let tier = match &sl.phase {
                        SlotPhase::Prefilling { .. } | SlotPhase::Recomputing { .. } => if s > 0 { 0u8 } else { 1 },
                        SlotPhase::EvalLast | SlotPhase::Decoding { .. } => {
                            if s > 0 && sl.out.len() >= 4 { 2 } else if s > 0 { 3 } else { 4 }
                        }
                        SlotPhase::SwappedOut { .. } => return None,
                    };
                    Some((tier, std::cmp::Reverse(s)))
                })
                .min()
                .map(|(_, std::cmp::Reverse(s))| s)
        };
        candidate(true).or_else(|| candidate(false))
    }

    fn restore_prefix_recompute(&mut self, slot: usize, seq: &[i32]) -> Result<usize> {
        self.clock += 1;
        let best = (0..self.snaps.len())
            .filter(|&i| {
                let sp = self.snaps[i].pos;
                sp > 0 && sp <= seq.len() && seq[..sp] == self.snaps[i].toks[..] && self.live(i)
            })
            .max_by_key(|&i| self.snaps[i].pos);
        let Some(i) = best else { return Ok(0); };
        let sp = self.snaps[i].pos;
        let full = (sp / crate::core::kvpool::PAGE_TOKENS) * crate::core::kvpool::PAGE_TOKENS;
        if !sp.is_multiple_of(crate::core::kvpool::PAGE_TOKENS) && self.m.available_pages() < 1 {
            return Ok(0);
        }
        if full > 0 {
            let got = self.m.match_prefix(self.h, slot, &seq[..full])?;
            if got != full {
                self.m.reset_slot(self.h, slot)?;
                return Ok(0);
            }
        }
        if !sp.is_multiple_of(crate::core::kvpool::PAGE_TOKENS) {
            self.m.ensure_pages(self.h, slot, sp)?;
            let tail_pg = *self.m.slot_pages_snapshot(slot).get(sp / crate::core::kvpool::PAGE_TOKENS).context("recompute snap missing tail page")?;
            let tb = self.snaps[i].tail_kv.as_ref().context("missing snapshot tail buffer")?.ptr;
            self.m.copy_page_buf(self.h, tail_pg, tb, false)?;
        }
        self.snap_copy_slot(i, slot, false)?;
        self.snaps[i].used = self.clock;
        Ok(sp)
    }

    fn swap_out_slot(&mut self, slots: &mut [Option<ActiveSlot>], v: usize, slot0_in_spec: &mut bool,
                     swap_out_count: &mut u64, recompute_count: &mut u64, bspec: Option<&mut BatchSpec>) -> Result<()> {
        if v == 0 && *slot0_in_spec {
            self.exit_slot0_spec(slots, slot0_in_spec)?;
        }
        if let Some(bs) = bspec {
            bs.sync_slot_bank0(self.m, self.h, v)?;
        }
        let (seq, prompt_len, prev_phase, was_mtp_valid) = match slots[v].as_mut() {
            Some(sl) if sl.prepared && !sl.is_swapped() => {
                let prev = std::mem::replace(&mut sl.phase, SlotPhase::EvalLast);
                (sl.seq.clone(), sl.resp.req.prompt.len(), prev, sl.mtp_valid)
            }
            _ => return Ok(()),
        };
        let (resume, is_recomputing, valid_vram_len) = match prev_phase {
            SlotPhase::Prefilling { at, cuts, cut_idx } => (ResumePhase::Prefilling { at, cuts, cut_idx }, false, seq.len()),
            SlotPhase::EvalLast => (ResumePhase::EvalLast, false, seq.len()),
            SlotPhase::Decoding { pending } => (ResumePhase::Decoding { pending }, false, seq.len()),
            SlotPhase::Recomputing { at, resume } => (*resume, true, at),
            SlotPhase::SwappedOut { .. } => unreachable!(),
        };
        let seq_len = seq.len();
        let min_resume_pages = prompt_len.max(seq_len + 1).min(self.m.ctx).div_ceil(crate::core::kvpool::PAGE_TOKENS);
        let kv_regions = if !is_recomputing && seq_len > 0 { self.m.kv_regions_slot(v, seq_len) } else { vec![] };
        let state_regions = if !is_recomputing && seq_len > 0 { self.m.state_regions_slot(v) } else { vec![] };
        let kv_bytes: usize = kv_regions.iter().map(|r| r.1).sum();
        let state_bytes: usize = state_regions.iter().map(|r| r.1).sum();
        let need_hpages = (kv_bytes + state_bytes).div_ceil(HPAGE);
        let use_host_ram = !is_recomputing && seq_len > 0 && need_hpages > 0 && need_hpages <= self.reclaimable_host_pages();
        if use_host_ram {
            let t0 = Instant::now();
            let pages = self.take_pages(need_hpages)?;
            let mut regions = kv_regions;
            regions.extend(state_regions);
            let copy_res = (|| -> Result<()> {
                for (dp, hp, n) in self.pages_pieces(&pages, &regions)? {
                    self.h.d2h_async(hp, dp, n)?;
                }
                self.h.stream_sync()
            })();
            if let Err(err) = copy_res {
                self.hfree.extend(pages);
                return Err(err);
            }
            self.m.register_full_pages(v, &seq);
            self.m.reset_slot(self.h, v)?;
            self.clock += 1;
            let sl = slots[v].as_mut().unwrap();
            sl.mtp_valid = false;
            sl.phase = SlotPhase::SwappedOut {
                backing: SwapBacking::HostRam { pages, kv_bytes, state_bytes, mtp_valid: was_mtp_valid },
                resume: Box::new(resume),
                min_resume_pages,
                swapped_at: self.clock,
            };
            *swap_out_count += 1;
            if self.log {
                println!("swap out(slot {v}): {seq_len} tokens -> host RAM ({} MB, {need_hpages} pages) in {:.1} ms",
                         need_hpages * HPAGE >> 20, t0.elapsed().as_secs_f64() * 1e3);
            }
        } else {
            if valid_vram_len >= crate::core::kvpool::PAGE_TOKENS {
                self.m.register_full_pages(v, &seq[..valid_vram_len]);
            }
            self.m.reset_slot(self.h, v)?;
            self.clock += 1;
            let sl = slots[v].as_mut().unwrap();
            sl.mtp_valid = false;
            sl.phase = SlotPhase::SwappedOut {
                backing: SwapBacking::Recompute,
                resume: Box::new(resume),
                min_resume_pages,
                swapped_at: self.clock,
            };
            *swap_out_count += 1;
            *recompute_count += 1;
            if self.log {
                println!("swap out(slot {v}): {seq_len} tokens -> recompute fallback");
            }
        }
        Ok(())
    }

    fn swap_in_slot(&mut self, slots: &mut [Option<ActiveSlot>], s: usize, swap_in_count: &mut u64) -> Result<()> {
        let (backing, resume, seq, samp_cfg) = match slots[s].as_mut() {
            Some(sl) if sl.is_swapped() => {
                let ph = std::mem::replace(&mut sl.phase, SlotPhase::EvalLast);
                match ph {
                    SlotPhase::SwappedOut { backing, resume, .. } => (backing, resume, sl.seq.clone(), sl.resp.req.samp),
                    _ => unreachable!(),
                }
            }
            _ => return Ok(()),
        };
        let seq_len = seq.len();
        match backing {
            SwapBacking::HostRam { pages, kv_bytes, state_bytes, mtp_valid } => {
                let t0 = Instant::now();
                let restore_res = (|| -> Result<()> {
                    self.m.reset_slot(self.h, s)?;
                    if seq_len > 0 {
                        self.m.ensure_pages(self.h, s, seq_len)?;
                    }
                    let mut regions = if seq_len > 0 { self.m.kv_regions_slot(s, seq_len) } else { vec![] };
                    let sregs = if seq_len > 0 { self.m.state_regions_slot(s) } else { vec![] };
                    let kvb: usize = regions.iter().map(|r| r.1).sum();
                    let stb: usize = sregs.iter().map(|r| r.1).sum();
                    if kvb != kv_bytes || stb != state_bytes {
                        bail!("swap in(slot {s}): mismatch {kvb} + {stb} != {kv_bytes} + {state_bytes}");
                    }
                    regions.extend(sregs);
                    for (dp, hp, n) in self.pages_pieces(&pages, &regions)? {
                        self.h.h2d_async(dp, hp, n)?;
                    }
                    self.h.stream_sync()
                })();
                self.hfree.extend(pages);
                restore_res?;
                if seq_len >= crate::core::kvpool::PAGE_TOKENS {
                    self.m.register_full_pages(s, &seq);
                }
                let samp_on = self.m.set_sampling_slot(self.h, s, &samp_cfg)?;
                if samp_on && matches!(*resume, ResumePhase::Decoding { .. }) {
                    self.m.set_hist_slot(self.h, s, &seq)?;
                }
                let sl = slots[s].as_mut().unwrap();
                sl.samp = samp_on;
                sl.mtp_valid = mtp_valid && self.m.has_mtp();
                sl.phase = resume.into_phase();
                *swap_in_count += 1;
                if self.log {
                    println!("swap in(slot {s}): restored {seq_len} tokens from host RAM in {:.1} ms", t0.elapsed().as_secs_f64() * 1e3);
                }
            }
            SwapBacking::Recompute => {
                self.m.reset_slot(self.h, s)?;
                let reused = if seq_len > 0 { self.restore_prefix_recompute(s, &seq)? } else { 0 };
                if reused >= seq_len {
                    let samp_on = self.m.set_sampling_slot(self.h, s, &samp_cfg)?;
                    if samp_on && matches!(*resume, ResumePhase::Decoding { .. }) {
                        self.m.set_hist_slot(self.h, s, &seq)?;
                    }
                    let sl = slots[s].as_mut().unwrap();
                    sl.samp = samp_on;
                    sl.mtp_valid = self.m.has_mtp();
                    sl.phase = resume.into_phase();
                } else {
                    let sl = slots[s].as_mut().unwrap();
                    sl.mtp_valid = false;
                    sl.phase = SlotPhase::Recomputing { at: reused, resume };
                }
                *swap_in_count += 1;
                if self.log {
                    println!("swap in(slot {s}): recompute from {reused}/{seq_len} tokens");
                }
            }
        }
        Ok(())
    }

    fn run_multi(&mut self, jrx: &Receiver<Job>, np: usize, prefill_chunk: usize, mut bdec: BatchDecoder, mut bspec: Option<BatchSpec>) -> Result<()> {
        let mut slots: Vec<Option<ActiveSlot>> = (0..np).map(|_| None).collect();
        let mut pending: VecDeque<Job> = VecDeque::new();
        let mut slot0_in_spec = false;
        let mut batch_hist = [0u64; 5];
        let (mut swap_out_count, mut swap_in_count, mut recompute_count) = (0u64, 0u64, 0u64);
        let mut head_skips: usize = 0;
        const MAX_HEAD_SKIPS: usize = 2;
        let mut dec_burst_rem: usize = 0;
        let dec_per_chunk = decode_per_chunk();
        let mut last_pub = Instant::now();
        publish_telemetry(self, &slots, slot0_in_spec, swap_out_count, swap_in_count, recompute_count, &batch_hist);

        loop {
            check_stop_sig(&mut self.dv);
            let idle = slots.iter().all(|s| s.is_none()) && pending.is_empty();
            if idle {
                match jrx.recv_timeout(Duration::from_millis(250)) {
                    Ok(j) => pending.push_back(j),
                    Err(RecvTimeoutError::Timeout) => continue,
                    Err(RecvTimeoutError::Disconnected) => break,
                }
            }
            while let Ok(j) = jrx.try_recv() {
                pending.push_back(j);
            }

            // Handle admin jobs & cancellations first
            let mut deferred = VecDeque::new();
            while let Some(job) = pending.pop_front() {
                if job.kind == Kind::Prof {
                    self.sh.queued.fetch_sub(1, Ordering::SeqCst);
                    job.tx.send(Out::Done(501, err_of(501, "live /profile is not supported for Qwen4"))).ok();
                    continue;
                }
                if matches!(job.kind, Kind::DvReload | Kind::DvReset) {
                    self.sh.queued.fetch_sub(1, Ordering::SeqCst);
                    if slot0_in_spec {
                        let _ = self.exit_slot0_spec(&mut slots, &mut slot0_in_spec);
                    }
                    let (code, body) = self.dv_admin(job.kind, &job.body);
                    job.tx.send(Out::Done(code, body)).ok();
                    continue;
                }
                if job.cancel.load(Ordering::SeqCst) {
                    self.sh.queued.fetch_sub(1, Ordering::SeqCst);
                    let queue_ms = job.t_in.elapsed().as_secs_f64() * 1e3;
                    self.n_cancel += 1;
                    self.sh.stats.push(stats::Rec::new(kind_name(job.kind), 200, true, queue_ms, queue_ms, "", stats::GenRec::default()));
                    continue;
                }
                deferred.push_back(job);
            }
            pending = deferred;

            // Check cancellations of active slots
            let mut state_changed = false;
            for s in 0..np {
                if slots[s].as_ref().map(|sl| sl.cancel.load(Ordering::SeqCst)).unwrap_or(false) {
                    self.finish_slot(&mut slots, s, "cancelled", &mut slot0_in_spec, bspec.as_mut())?;
                    state_changed = true;
                }
            }

            // Resume SwappedOut slots BEFORE admitting new pending jobs
            loop {
                let any_resident = slots.iter().any(|x| x.as_ref().map(|sl| !sl.is_swapped()).unwrap_or(false));
                let headroom = if any_resident { 4 } else { 0 };
                let next_swapped = (0..np).filter_map(|s| {
                    let sl = slots[s].as_ref()?;
                    match &sl.phase {
                        SlotPhase::SwappedOut { min_resume_pages, swapped_at, .. } => Some((*swapped_at, *min_resume_pages, s)),
                        _ => None,
                    }
                }).min();
                let Some((_, min_p, s)) = next_swapped else { break; };
                if self.m.available_pages() >= min_p + headroom {
                    if slot0_in_spec {
                        self.exit_slot0_spec(&mut slots, &mut slot0_in_spec)?;
                    }
                    self.swap_in_slot(&mut slots, s, &mut swap_in_count)?;
                    state_changed = true;
                } else {
                    break;
                }
            }

            // Admit pending jobs into lowest idle slot (do not admit while any slot is SwappedOut)
            let any_swapped = slots.iter().any(|x| x.as_ref().map(|sl| sl.is_swapped()).unwrap_or(false));
            if !any_swapped && (0..np).any(|i| slots[i].is_none()) && !pending.is_empty() {
                let mut i = 0usize;
                while i < pending.len() {
                    if pending[i].prepared.is_none() {
                        let job = &mut pending[i];
                        let mut slot_ftc = false;
                        let prep_res = SlotResponder::prepare(job.kind, &job.body, &self.sh, self.tk, job.tx.clone(), &mut |b| {
                            let (cs, ftc) = self.prep.chat_setup(self.tk, b)?;
                            slot_ftc = ftc;
                            Ok(cs)
                        });
                        match prep_res {
                            Ok(resp) => {
                                job.body = Value::Null;
                                job.prepared = Some(PreparedJob { resp, force_tc: slot_ftc });
                            }
                            Err(err) => {
                                let bad_job = pending.remove(i).unwrap();
                                self.sh.queued.fetch_sub(1, Ordering::SeqCst);
                                let (code, body) = error_response(&err);
                                bad_job.tx.send(Out::Done(code, body)).ok();
                                let ms = bad_job.t_in.elapsed().as_secs_f64() * 1e3;
                                self.sh.stats.push(stats::Rec::new(kind_name(bad_job.kind), code, false, ms, ms, "", stats::GenRec::default()));
                                continue;
                            }
                        }
                    }
                    let p = pending[i].prepared.as_ref().unwrap().resp.req.prompt.len();
                    let err_msg: Option<(u16, String)> = if p == 0 {
                        Some((400, err_of(400, "empty prompt")))
                    } else if p >= self.m.ctx {
                        let msg = format!("request ({p} tokens) exceeds the available context size ({} tokens), try increasing it", self.m.ctx);
                        let v = json!({"error": {"code": 400, "message": msg, "type": "exceed_context_size_error", "n_prompt_tokens": p, "n_ctx": self.m.ctx}});
                        Some((400, v.to_string()))
                    } else if let Some(&bad_id) = pending[i].prepared.as_ref().unwrap().resp.req.prompt.iter().find(|&&t| t < 0 || t as usize >= self.tk.n_vocab()) {
                        Some((400, err_of(400, &format!("invalid token id {bad_id} in prompt"))))
                    } else if (p + 1).div_ceil(crate::core::kvpool::PAGE_TOKENS) > self.m.total_pages() {
                        Some((503, err_of(503, "insufficient KV pool capacity")))
                    } else {
                        None
                    };
                    if let Some((code, body)) = err_msg {
                        let bad_job = pending.remove(i).unwrap();
                        self.sh.queued.fetch_sub(1, Ordering::SeqCst);
                        bad_job.tx.send(Out::Done(code, body)).ok();
                        let ms = bad_job.t_in.elapsed().as_secs_f64() * 1e3;
                        self.sh.stats.push(stats::Rec::new(kind_name(bad_job.kind), code, false, ms, ms, "", stats::GenRec::default()));
                        continue;
                    }
                    i += 1;
                }
            }
            while !any_swapped {
                let Some(s) = (0..np).find(|&i| slots[i].is_none()) else { break; };
                if pending.is_empty() { break; }
                let any_resident = slots.iter().any(|x| x.as_ref().map(|sl| !sl.is_swapped()).unwrap_or(false));
                let committed_future_pages: usize = slots.iter().enumerate().filter_map(|(i, opt)| {
                    let sl = opt.as_ref()?;
                    if sl.is_swapped() { return None; }
                    let held = self.m.slot_page_counts(i).0;
                    let target_toks = if !sl.prepared {
                        sl.resp.req.prompt.len()
                    } else {
                        match sl.phase {
                            SlotPhase::Prefilling { .. } | SlotPhase::EvalLast => sl.resp.req.prompt.len(),
                            SlotPhase::Recomputing { .. } => sl.seq.len().max(sl.resp.req.prompt.len()),
                            SlotPhase::Decoding { .. } => sl.seq.len() + 256,
                            SlotPhase::SwappedOut { .. } => return None,
                        }
                    };
                    let target_pages = target_toks.min(self.m.ctx).div_ceil(crate::core::kvpool::PAGE_TOKENS);
                    Some(target_pages.saturating_sub(held))
                }).sum();
                let raw_avail = self.m.available_pages();
                let effective_avail = raw_avail.saturating_sub(committed_future_pages);
                let pending_needs: Vec<usize> = pending.iter().map(|j| {
                    let prompt = &j.prepared.as_ref().unwrap().resp.req.prompt;
                    let p = prompt.len();
                    (p + 1).div_ceil(crate::core::kvpool::PAGE_TOKENS).saturating_sub(self.live_shared_prefix_pages(prompt))
                }).collect();
                let Some((pick_idx, skipped)) = admission_pick_index(
                    &pending_needs, any_resident, effective_avail, head_skips, MAX_HEAD_SKIPS, admit_guard_on(), raw_avail
                ) else { break; };
                let job = pending.remove(pick_idx).unwrap();
                self.sh.queued.fetch_sub(1, Ordering::SeqCst);
                if skipped { head_skips += 1; } else { head_skips = 0; }
                let pj = job.prepared.unwrap();
                let p = pj.resp.req.prompt.len();
                if s > 0 && slot0_in_spec {
                    self.exit_slot0_spec(&mut slots, &mut slot0_in_spec)?;
                }
                self.n_req += 1;
                slots[s] = Some(ActiveSlot {
                    kind: job.kind, resp: pj.resp, cancel: job.cancel, t_in: job.t_in, t_req: job.t_in, t_gen: None, prep_ms: 0.0,
                    save0: 0.0, snap0: 0.0, rest0: 0.0, hits0: [0; 4],
                    prepared: false, reused: 0, samp: false, mtp_valid: false, force_tc: pj.force_tc,
                    seq: Vec::with_capacity(p + 16), out: Vec::new(), bytes: Vec::new(), probs: Vec::new(),
                    n_probs_sent: 0, utf8: Utf8Inc::default(), stop_word: String::new(), stop_cut: None,
                    rec: stats::GenRec::default(), draft_n: 0, draft_acc: 0,
                    phase: SlotPhase::EvalLast,
                });
                state_changed = true;
            }

            if slots.iter().all(|s| s.is_none()) {
                if state_changed || last_pub.elapsed() >= Duration::from_millis(100) {
                    publish_telemetry(self, &slots, slot0_in_spec, swap_out_count, swap_in_count, recompute_count, &batch_hist);
                    last_pub = Instant::now();
                }
                continue;
            }

            let other_resident = slots[1..].iter().any(|x| x.as_ref().map(|sl| !sl.is_swapped()).unwrap_or(false));
            let solo_slot0 = slots[0].as_ref().map(|sl| !sl.is_swapped()).unwrap_or(false) && !other_resident;
            let mut fatal_step: Option<anyhow::Error> = None;

            let step_res = (|| -> Result<()> {
                if solo_slot0 {
                    dec_burst_rem = 0;
                    if let Some(bs) = bspec.as_mut() { bs.sync_slot_bank0(self.m, self.h, 0)?; }
                    if !slots[0].as_ref().unwrap().prepared {
                        self.prepare_active_slot(&mut slots, 0)?;
                        state_changed = true;
                    }
                    enum SoloAct { Prefill, Recompute, EvalLast, SpecDecode, PlainDecode }
                    let act = match &slots[0].as_ref().unwrap().phase {
                        SlotPhase::Prefilling {..} => SoloAct::Prefill,
                        SlotPhase::Recomputing {..} => SoloAct::Recompute,
                        SlotPhase::EvalLast => SoloAct::EvalLast,
                        SlotPhase::Decoding {..} => if self.spec.is_some() && slots[0].as_ref().unwrap().mtp_valid {
                            SoloAct::SpecDecode
                        } else {
                            SoloAct::PlainDecode
                        },
                        SlotPhase::SwappedOut {..} => unreachable!(),
                    };
                    match act {
                        SoloAct::Prefill => {
                            let (prompt, at, cuts, cut_idx) = {
                                let sl = slots[0].as_ref().unwrap();
                                match &sl.phase {
                                    SlotPhase::Prefilling { at, cuts, cut_idx } => (sl.resp.req.prompt.clone(), *at, cuts.clone(), *cut_idx),
                                    _ => unreachable!(),
                                }
                            };
                            let p = prompt.len();
                            let (target, kind_opt) = if cut_idx < cuts.len() { (cuts[cut_idx].0, Some(cuts[cut_idx].1)) } else { (p - 1, None) };
                            let end = (at + 4 * self.ub.max(1)).min(target);
                            self.m.prefill_b_slot(self.h, 0, at, &prompt[..at], &prompt[at..end], false, None, None)?;
                            {
                                let sl = slots[0].as_mut().unwrap();
                                sl.seq.extend_from_slice(&prompt[at..end]);
                                self.m.register_full_pages(0, &sl.seq);
                                let next_idx = if end == target && kind_opt.is_some() { cut_idx + 1 } else { cut_idx };
                                sl.phase = if end >= p - 1 {
                                    SlotPhase::EvalLast
                                } else {
                                    SlotPhase::Prefilling { at: end, cuts, cut_idx: next_idx }
                                };
                            }
                            if end == target {
                                let kind = kind_opt.unwrap_or(SnapKind::End);
                                self.take_snapshot_slot(0, &prompt[..end], kind)?;
                                self.cur = prompt[..end].to_vec();
                            }
                        }
                        SoloAct::Recompute => {
                            let (seq, at, resume) = {
                                let sl = slots[0].as_ref().unwrap();
                                match &sl.phase {
                                    SlotPhase::Recomputing { at, resume } => (sl.seq.clone(), *at, resume.clone()),
                                    _ => unreachable!(),
                                }
                            };
                            let target = seq.len();
                            let end = (at + 4 * self.ub.max(1)).min(target);
                            if end > at {
                                self.m.prefill_b_slot(self.h, 0, at, &seq[..at], &seq[at..end], false, None, None)?;
                                self.m.register_full_pages(0, &seq[..end]);
                            }
                            let samp_cfg = slots[0].as_ref().unwrap().resp.req.samp;
                            if end >= target {
                                let samp_on = self.m.set_sampling_slot(self.h, 0, &samp_cfg)?;
                                if samp_on && matches!(*resume, ResumePhase::Decoding { .. }) {
                                    self.m.set_hist_slot(self.h, 0, &seq)?;
                                }
                                let sl = slots[0].as_mut().unwrap();
                                sl.samp = samp_on;
                                sl.mtp_valid = false;
                                sl.phase = resume.into_phase();
                            } else {
                                slots[0].as_mut().unwrap().phase = SlotPhase::Recomputing { at: end, resume };
                            }
                        }
                        SoloAct::EvalLast => {
                            let prompt = slots[0].as_ref().unwrap().resp.req.prompt.clone();
                            let p = prompt.len();
                            let samp = slots[0].as_ref().unwrap().samp;
                            let n_probs = slots[0].as_ref().unwrap().resp.req.n_probs;
                            if last_dec_on() {
                                self.m.set_pos(self.h, p - 1)?;
                                self.m.set_token(self.h, prompt[p - 1])?;
                                self.dec.step(self.m, self.h, &prompt)?;
                                if self.m.has_mtp() { self.m.ingest_last_tok(self.h, prompt[p - 1], p - 1)?; } else { self.h.stream_sync()?; }
                            } else {
                                self.m.prefill_b_slot(self.h, 0, p - 1, &prompt[..p - 1], &prompt[p - 1..], true, None, None)?;
                            }
                            let mut first = if samp { self.m.sample_first_slot(self.h, 0, &prompt)? } else { self.m.read_i32(self.h, "tok")? };
                            let mut row0: Option<Vec<f32>> = if n_probs > 0 { Some(self.m.logits(self.h)?) } else { None };
                            {
                                let sl = slots[0].as_mut().unwrap();
                                sl.seq = prompt.clone();
                                self.m.register_full_pages(0, &sl.seq);
                                sl.prep_ms = sl.t_req.elapsed().as_secs_f64() * 1e3;
                                sl.t_gen = Some(Instant::now());
                                if std::mem::take(&mut sl.force_tc) {
                                    if let Some(g) = sl.resp.grammar.as_ref() {
                                        if first != self.k.tc as i32 && g.allows(&self.prep.gv, self.k.tc as i32) {
                                            first = self.k.tc as i32;
                                            self.m.set_token(self.h, first)?;
                                            self.n_fixups += 1;
                                        }
                                    }
                                }
                                if let Some(g) = sl.resp.grammar.as_mut() {
                                    if !g.allows(&self.prep.gv, first) {
                                        if row0.is_none() && !samp { row0 = Some(self.m.logits(self.h)?); }
                                        let r0 = row0.clone();
                                        let bits = g.mask(&self.prep.gv);
                                        self.n_fixups += 1;
                                        first = if samp {
                                            if !bits.iter().any(|&b| b != 0) { bail!("tool-call grammar allows no token"); }
                                            self.m.masked_sample_slot(self.h, 0, None, &bits, p)?
                                        } else {
                                            masked_argmax(r0.as_ref().unwrap(), &bits).context("tool-call grammar allows no token")?
                                        };
                                        self.m.set_token(self.h, first)?;
                                    }
                                    g.accept(&self.prep.gv, first)?;
                                }
                                if n_probs > 0 { sl.probs.push(row_probs(row0.as_ref().unwrap(), first, n_probs)); }
                            }
                            if self.dv_prompt {
                                if let Some(sp) = self.spec.as_mut() { self.m.draft_head_prompt(self.h, sp.dh.as_mut(), &prompt)?; }
                            }
                            self.cur = prompt;
                            let sl = slots[0].as_mut().unwrap();
                            let fin = process_emitted(sl, &[first], self.tk, &self.k, &self.eog, self.m.ctx, self.test_max_new, 0);
                            if let Some(f) = fin {
                                self.finish_slot(&mut slots, 0, f, &mut slot0_in_spec, bspec.as_mut())?;
                                state_changed = true;
                            } else {
                                sl.phase = SlotPhase::Decoding { pending: first };
                                sl.mtp_valid = self.spec.is_some();
                                state_changed = true;
                            }
                        }
                        SoloAct::SpecDecode => {
                            let (pending_tok, n_probs, seq_snap, delay_ms) = {
                                let sl = slots[0].as_ref().unwrap();
                                match sl.phase {
                                    SlotPhase::Decoding { pending } => (pending, sl.resp.req.n_probs, sl.seq.clone(), sl.resp.req.test_delay_ms),
                                    _ => unreachable!(),
                                }
                            };
                            if delay_ms > 0 { std::thread::sleep(Duration::from_millis(delay_ms)); }
                            if !slot0_in_spec {
                                self.m.set_token(self.h, pending_tok)?;
                                self.m.set_pos(self.h, seq_snap.len())?;
                                self.m.spec_start(self.h)?;
                                if let Some(sp) = self.spec.as_mut() {
                                    sp.reset();
                                    sp.pol.reset_stats();
                                    sp.gather_us.clear();
                                }
                                self.dec.clear();
                                slot0_in_spec = true;
                            }
                            let (em, mut nx, nd, last_ng) = {
                                let sp = self.spec.as_mut().unwrap();
                                let (em, nx) = sp.round(self.m, self.h, &seq_snap, pending_tok, None)?;
                                (em, nx, sp.last_nd, sp.last_ng)
                            };
                            let n = em.len() - 1;
                            let mut new_emit = vec![];
                            let mut committed = em.len();
                            let mut rows: Vec<Vec<f32>> = vec![];
                            if n_probs > 0 { for k in 0..=n { rows.push(self.m.verify_logits(self.h, k)?); } }
                            let row = |k: usize, rows: &Vec<Vec<f32>>| -> Result<Vec<f32>> {
                                if k < rows.len() { Ok(rows[k].clone()) } else { self.m.verify_logits(self.h, k) }
                            };
                            let samp = slots[0].as_ref().unwrap().samp;
                            let mut fixups = 0u64;
                            let mut rollbacks = 0u64;
                            let mut fin = None;
                            {
                                let sl = slots[0].as_mut().unwrap();
                                sl.rec.sp.round(last_ng, nd, n);
                                let mut done_gram = false;
                                if let Some(g) = sl.resp.grammar.as_mut() {
                                    for k in 1..=n {
                                        if g.allows(&self.prep.gv, em[k]) {
                                            g.accept(&self.prep.gv, em[k])?;
                                            new_emit.push(em[k]);
                                            if g.g.finished() { committed = k + 1; done_gram = true; break; }
                                            continue;
                                        }
                                        let t = if samp {
                                            let bits = g.mask(&self.prep.gv);
                                            fixups += 1;
                                            if !bits.iter().any(|&b| b != 0) { bail!("tool-call grammar allows no token"); }
                                            self.m.masked_sample_slot(self.h, 0, Some(k - 1), &bits, sl.seq.len() + k)?
                                        } else {
                                            let rk = row(k - 1, &rows)?;
                                            let bits = g.mask(&self.prep.gv);
                                            fixups += 1;
                                            masked_argmax(&rk, &bits).context("tool-call grammar allows no token")?
                                        };
                                        self.m.spec_fixup(self.h, nd, n, k - 1, t)?;
                                        rollbacks += 1;
                                        g.accept(&self.prep.gv, t)?;
                                        new_emit.push(t);
                                        committed = k; nx = t; done_gram = true;
                                        break;
                                    }
                                    if !done_gram {
                                        if !g.allows(&self.prep.gv, nx) {
                                            let bits = g.mask(&self.prep.gv);
                                            fixups += 1;
                                            nx = if samp {
                                                if !bits.iter().any(|&b| b != 0) { bail!("tool-call grammar allows no token"); }
                                                self.m.masked_sample_slot(self.h, 0, Some(n), &bits, sl.seq.len() + n + 1)?
                                            } else {
                                                let rn = row(n, &rows)?;
                                                masked_argmax(&rn, &bits).context("tool-call grammar allows no token")?
                                            };
                                            self.m.spec_fixup(self.h, nd, n, n, nx)?;
                                        }
                                        g.accept(&self.prep.gv, nx)?;
                                        new_emit.push(nx);
                                    }
                                } else {
                                    new_emit.extend_from_slice(&em[1..]);
                                    new_emit.push(nx);
                                }
                                if n_probs > 0 {
                                    for (j, &t) in new_emit.iter().enumerate() { sl.probs.push(row_probs(&rows[j.min(n)], t, n_probs)); }
                                }
                                sl.seq.extend_from_slice(&em[..committed]);
                                self.m.register_full_pages(0, &sl.seq);
                                fin = process_emitted(sl, &new_emit, self.tk, &self.k, &self.eog, self.m.ctx, self.test_max_new, 0).or(fin);
                            }
                            self.n_fixups += fixups;
                            self.n_rollbacks += rollbacks;
                            if let Some(f) = fin {
                                self.finish_slot(&mut slots, 0, f, &mut slot0_in_spec, bspec.as_mut())?;
                                state_changed = true;
                            } else {
                                slots[0].as_mut().unwrap().phase = SlotPhase::Decoding { pending: nx };
                            }
                        }
                        SoloAct::PlainDecode => {
                            // Single slot whose MTP cache is invalid (returned from S>=2) -> step via BatchDecoder(B=1)
                            let mut req_tok = 0i32;
                            let mut req_pos = 0usize;
                            let mut req_samp = false;
                            {
                                let sl = slots[0].as_mut().unwrap();
                                if sl.resp.req.test_delay_ms > 0 { std::thread::sleep(Duration::from_millis(sl.resp.req.test_delay_ms)); }
                                if let SlotPhase::Decoding { pending } = sl.phase {
                                    sl.seq.push(pending);
                                    req_tok = pending;
                                    req_pos = sl.seq.len() - 1;
                                    req_samp = sl.samp;
                                }
                            }
                            let seq_ref = &slots[0].as_ref().unwrap().seq;
                            let mut nxt = bdec.step(self.m, self.h, &[BatchSlotReq { slot: 0, tok: req_tok, pos: req_pos, seq: seq_ref, sampled: req_samp }])?;
                            batch_hist[1] += 1;
                            let mut tok = nxt.pop().unwrap();
                            let n_probs = slots[0].as_ref().unwrap().resp.req.n_probs;
                            let row: Option<Vec<f32>> = if n_probs > 0 { Some(self.m.verify_logits(self.h, 0)?) } else { None };
                            let mut fixups = 0u64;
                            let fin = {
                                let sl = slots[0].as_mut().unwrap();
                                if sl.seq.len().is_multiple_of(64) { self.m.register_full_pages(0, &sl.seq); }
                                if let Some(g) = sl.resp.grammar.as_mut() {
                                    if !g.allows(&self.prep.gv, tok) {
                                        fixups += 1;
                                        tok = if req_samp {
                                            let bits = g.mask(&self.prep.gv);
                                            if !bits.iter().any(|&b| b != 0) { bail!("tool-call grammar allows no token"); }
                                            self.m.masked_sample_slot(self.h, 0, Some(0), &bits, sl.seq.len())?
                                        } else {
                                            let r1 = if let Some(ref rw) = row { rw.clone() } else { self.m.verify_logits(self.h, 0)? };
                                            let bits = g.mask(&self.prep.gv);
                                            masked_argmax(&r1, &bits).context("tool-call grammar allows no token")?
                                        };
                                    }
                                    g.accept(&self.prep.gv, tok)?;
                                }
                                if let Some(ref rw) = row { sl.probs.push(row_probs(rw, tok, n_probs)); }
                                process_emitted(sl, &[tok], self.tk, &self.k, &self.eog, self.m.ctx, self.test_max_new, 0)
                            };
                            self.n_fixups += fixups;
                            if let Some(f) = fin {
                                self.finish_slot(&mut slots, 0, f, &mut slot0_in_spec, bspec.as_mut())?;
                                state_changed = true;
                            } else {
                                slots[0].as_mut().unwrap().phase = SlotPhase::Decoding { pending: tok };
                            }
                        }
                    }
                } else {
                    // Multi-slot path
                    if slot0_in_spec {
                        self.exit_slot0_spec(&mut slots, &mut slot0_in_spec)?;
                    }
                    // 1) Pick Prefilling, Recomputing, or unprepared slot with smallest remaining tokens (SRPF)
                    let any_dec = slots.iter().flatten().any(|sl| {
                        sl.prepared && !sl.is_swapped() && matches!(sl.phase, SlotPhase::EvalLast | SlotPhase::Decoding {..})
                    });
                    if !any_dec {
                        dec_burst_rem = 0;
                    }
                    let mut ran_pf_gpu = false;
                    if dec_burst_rem == 0 {
                        let prefill_s = (0..np).filter_map(|s| {
                            let sl = slots[s].as_ref()?;
                            if sl.is_swapped() { return None; }
                            let rem = if !sl.prepared {
                                sl.resp.req.prompt.len()
                            } else {
                                match &sl.phase {
                                    SlotPhase::Prefilling { at, .. } => sl.resp.req.prompt.len().saturating_sub(1).saturating_sub(*at),
                                    SlotPhase::Recomputing { at, .. } => sl.seq.len().saturating_sub(*at),
                                    _ => return None,
                                }
                            };
                            Some((rem, s))
                        }).min().map(|x| x.1);

                        if let Some(ps) = prefill_s {
                            if !slots[ps].as_ref().unwrap().prepared {
                                let any_other_resident = (0..np).any(|i| i != ps && slots[i].as_ref().map(|sl| !sl.is_swapped()).unwrap_or(false));
                                if self.m.available_pages() < 16 && any_other_resident && !any_dec {
                                    while self.m.available_pages() < 16 {
                                        let Some(v) = self.pick_victim_slot(&slots, Some(ps)) else { break; };
                                        self.swap_out_slot(&mut slots, v, &mut slot0_in_spec, &mut swap_out_count, &mut recompute_count, bspec.as_mut())?;
                                        state_changed = true;
                                    }
                                }
                                if self.m.available_pages() >= 16 || !any_other_resident {
                                    self.prepare_active_slot(&mut slots, ps)?;
                                    state_changed = true;
                                }
                            }
                            if slots[ps].as_ref().map(|sl| sl.prepared && !sl.is_swapped()).unwrap_or(false) {
                                enum PfKind {
                                    Prefill { prompt: Vec<i32>, at: usize, cuts: Vec<(usize, SnapKind)>, cut_idx: usize },
                                    Recompute { seq: Vec<i32>, at: usize, resume: Box<ResumePhase> },
                                }
                                let work = match &slots[ps].as_ref().unwrap().phase {
                                    SlotPhase::Prefilling { at, cuts, cut_idx } => Some(PfKind::Prefill {
                                        prompt: slots[ps].as_ref().unwrap().resp.req.prompt.clone(),
                                        at: *at,
                                        cuts: cuts.clone(),
                                        cut_idx: *cut_idx,
                                    }),
                                    SlotPhase::Recomputing { at, resume } => Some(PfKind::Recompute {
                                        seq: slots[ps].as_ref().unwrap().seq.clone(),
                                        at: *at,
                                        resume: resume.clone(),
                                    }),
                                    _ => None,
                                };
                                if let Some(w) = work {
                                    let chunk = if any_dec { prefill_chunk } else { self.ub.max(1) };
                                    let (end, need) = match &w {
                                        PfKind::Prefill { prompt, at, cuts, cut_idx } => {
                                            let p = prompt.len();
                                            let target = if *cut_idx < cuts.len() { cuts[*cut_idx].0 } else { p - 1 };
                                            let end = (*at + chunk).min(target);
                                            let need = end.div_ceil(crate::core::kvpool::PAGE_TOKENS).saturating_sub(self.m.slot_page_counts(ps).0);
                                            (end, need)
                                        }
                                        PfKind::Recompute { seq, at, .. } => {
                                            let end = (*at + chunk).min(seq.len());
                                            let need = end.div_ceil(crate::core::kvpool::PAGE_TOKENS).saturating_sub(self.m.slot_page_counts(ps).0);
                                            (end, need)
                                        }
                                    };
                                    if need > self.m.available_pages() {
                                        let any_other_resident = (0..np).any(|i| i != ps && slots[i].as_ref().map(|sl| !sl.is_swapped()).unwrap_or(false));
                                        if self.m.slot_page_counts(ps).0 > 0 && any_other_resident {
                                            self.swap_out_slot(&mut slots, ps, &mut slot0_in_spec, &mut swap_out_count, &mut recompute_count, bspec.as_mut())?;
                                            state_changed = true;
                                        } else {
                                            while need > self.m.available_pages() {
                                                let Some(v) = self.pick_victim_slot(&slots, Some(ps)) else { break; };
                                                self.swap_out_slot(&mut slots, v, &mut slot0_in_spec, &mut swap_out_count, &mut recompute_count, bspec.as_mut())?;
                                                state_changed = true;
                                            }
                                        }
                                    }
                                    if slots[ps].as_ref().map(|sl| !sl.is_swapped()).unwrap_or(false) && need <= self.m.available_pages() {
                                        match w {
                                            PfKind::Prefill { prompt, at, cuts, cut_idx } => {
                                                let p = prompt.len();
                                                let (target, kind_opt) = if cut_idx < cuts.len() { (cuts[cut_idx].0, Some(cuts[cut_idx].1)) } else { (p - 1, None) };
                                                if end > at {
                                                    self.m.prefill_b_slot(self.h, ps, at, &prompt[..at], &prompt[at..end], false, None, None)?;
                                                    ran_pf_gpu = true;
                                                }
                                                {
                                                    let sl = slots[ps].as_mut().unwrap();
                                                    sl.seq.extend_from_slice(&prompt[at..end]);
                                                    self.m.register_full_pages(ps, &sl.seq);
                                                    let next_idx = if end == target && kind_opt.is_some() { cut_idx + 1 } else { cut_idx };
                                                    sl.phase = if end >= p - 1 {
                                                        SlotPhase::EvalLast
                                                    } else {
                                                        SlotPhase::Prefilling { at: end, cuts, cut_idx: next_idx }
                                                    };
                                                }
                                                if end == target {
                                                    let kind = kind_opt.unwrap_or(SnapKind::End);
                                                    self.take_snapshot_slot(ps, &prompt[..end], kind)?;
                                                    self.cur = prompt[..end].to_vec();
                                                }
                                            }
                                            PfKind::Recompute { seq, at, resume } => {
                                                let target = seq.len();
                                                if end > at {
                                                    self.m.prefill_b_slot(self.h, ps, at, &seq[..at], &seq[at..end], false, None, None)?;
                                                    self.m.register_full_pages(ps, &seq[..end]);
                                                    ran_pf_gpu = true;
                                                }
                                                if end >= target {
                                                    let samp_cfg = slots[ps].as_ref().unwrap().resp.req.samp;
                                                    let samp_on = self.m.set_sampling_slot(self.h, ps, &samp_cfg)?;
                                                    if samp_on && matches!(*resume, ResumePhase::Decoding { .. }) {
                                                        self.m.set_hist_slot(self.h, ps, &seq)?;
                                                    }
                                                    let sl = slots[ps].as_mut().unwrap();
                                                    sl.samp = samp_on;
                                                    sl.mtp_valid = self.m.has_mtp();
                                                    sl.phase = resume.into_phase();
                                                } else {
                                                    slots[ps].as_mut().unwrap().phase = SlotPhase::Recomputing { at: end, resume };
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                    if ran_pf_gpu && any_dec {
                        dec_burst_rem = dec_per_chunk;
                    }

                    // 2) Simultaneous batched decode / speculative verify across ALL prepared EvalLast + Decoding slots
                    let mut dec_slots: Vec<usize> = Vec::with_capacity(np);
                    for s in 0..np {
                        let Some(sl) = slots[s].as_ref() else { continue; };
                        if !sl.prepared || sl.is_swapped() { continue; }
                        if matches!(sl.phase, SlotPhase::EvalLast | SlotPhase::Decoding {..}) {
                            dec_slots.push(s);
                        }
                    }
                    let (mut spec_slots, plain_slots): (Vec<usize>, Vec<usize>) = dec_slots.iter().copied().partition(|&s| {
                        let sl = slots[s].as_ref().unwrap();
                        matches!(sl.phase, SlotPhase::Decoding { .. }) && sl.mtp_valid
                    });
                    let max_cli = self.spec.as_ref().map(|s| s.nd).unwrap_or(0).min(2);
                    let mut ran_bspec = false;
                    if bspec.is_some() && plain_slots.is_empty() && !spec_slots.is_empty() && max_cli >= 1 {
                        let max_bmax = (Spec4::BMAX / spec_slots.len()).saturating_sub(1).min(2);
                        let def_nd = if spec_slots.len() <= 2 { 2 } else { 1 };
                        let mut nd_batch = batch_mtp_nd().unwrap_or(def_nd).min(max_bmax).min(max_cli);
                        for &s in &spec_slots {
                            let avail = self.m.ctx.saturating_sub(slots[s].as_ref().unwrap().seq.len() + 1);
                            nd_batch = nd_batch.min(avail);
                        }
                        if nd_batch >= 1 {
                            let calc_spec_need = |ss: &[usize], sls: &[Option<ActiveSlot>], nd_v: usize| -> usize {
                                ss.iter().map(|&s| {
                                    let sl = sls[s].as_ref().unwrap();
                                    (sl.seq.len() + 1 + nd_v).div_ceil(crate::core::kvpool::PAGE_TOKENS)
                                        .saturating_sub(self.m.slot_page_counts(s).0)
                                }).sum()
                            };
                            while !spec_slots.is_empty() && calc_spec_need(&spec_slots, &slots, nd_batch) > self.m.available_pages() {
                                if nd_batch > 1 {
                                    nd_batch = 1;
                                    continue;
                                }
                                let Some(v) = self.pick_victim_slot(&slots, None) else { break; };
                                self.swap_out_slot(&mut slots, v, &mut slot0_in_spec, &mut swap_out_count, &mut recompute_count, bspec.as_mut())?;
                                spec_slots.retain(|&s| s != v);
                                dec_slots.retain(|&s| s != v);
                                state_changed = true;
                            }
                            if !spec_slots.is_empty() && calc_spec_need(&spec_slots, &slots, nd_batch) <= self.m.available_pages() {
                                let max_d = spec_slots.iter().map(|&s| slots[s].as_ref().unwrap().resp.req.test_delay_ms).max().unwrap_or(0);
                                if max_d > 0 { std::thread::sleep(Duration::from_millis(max_d)); }
                                let outs = {
                                    let spec_reqs: Vec<BatchSpecReq> = spec_slots.iter().map(|&s| {
                                        let sl = slots[s].as_ref().unwrap();
                                        let SlotPhase::Decoding { pending } = sl.phase else { unreachable!() };
                                        BatchSpecReq { slot: s, pending, pos: sl.seq.len(), hist: &sl.seq, sampled: sl.samp }
                                    }).collect();
                                    let dh = self.spec.as_ref().and_then(|s| s.dh.as_ref());
                                    bspec.as_mut().unwrap().round(self.m, self.h, &spec_reqs, nd_batch, dh)?
                                };
                                batch_hist[spec_slots.len().min(4)] += 1;
                                ran_bspec = true;
                                for (&s, out) in spec_slots.iter().zip(outs.into_iter()) {
                                    let n = out.nacc;
                                    let tok_off = out.tok_off;
                                    let mut nx = out.next;
                                    let (n_probs, samp) = {
                                        let sl = slots[s].as_ref().unwrap();
                                        (sl.resp.req.n_probs, sl.samp)
                                    };
                                    let mut rows: Vec<Vec<f32>> = Vec::new();
                                    if n_probs > 0 {
                                        for k in 0..=n { rows.push(self.m.verify_logits(self.h, tok_off + k)?); }
                                    }
                                    let row = |k: usize, rows: &Vec<Vec<f32>>| -> Result<Vec<f32>> {
                                        if k < rows.len() { Ok(rows[k].clone()) } else { self.m.verify_logits(self.h, tok_off + k) }
                                    };
                                    let mut new_emit = Vec::with_capacity(n + 1);
                                    let mut committed = out.emitted.len();
                                    let mut fixups = 0u64;
                                    let mut rollbacks = 0u64;
                                    let mut pending_fixup: Option<(usize, usize)> = None;
                                    let fin = {
                                        let sl = slots[s].as_mut().unwrap();
                                        sl.rec.sp.round(false, nd_batch, n);
                                        sl.draft_n += nd_batch as u64;
                                        sl.draft_acc += n as u64;
                                        let mut done_gram = false;
                                        if let Some(g) = sl.resp.grammar.as_mut() {
                                            for k in 1..=n {
                                                if g.allows(&self.prep.gv, out.emitted[k]) {
                                                    g.accept(&self.prep.gv, out.emitted[k])?;
                                                    new_emit.push(out.emitted[k]);
                                                    if g.g.finished() { committed = k + 1; done_gram = true; break; }
                                                    continue;
                                                }
                                                let t = if samp {
                                                    let bits = g.mask(&self.prep.gv);
                                                    fixups += 1;
                                                    if !bits.iter().any(|&b| b != 0) { bail!("tool-call grammar allows no token"); }
                                                    self.m.masked_sample_slot(self.h, s, Some(tok_off + k - 1), &bits, sl.seq.len() + k)?
                                                } else {
                                                    let rk = row(k - 1, &rows)?;
                                                    let bits = g.mask(&self.prep.gv);
                                                    fixups += 1;
                                                    masked_argmax(&rk, &bits).context("tool-call grammar allows no token")?
                                                };
                                                pending_fixup = Some((n, k - 1));
                                                rollbacks += 1;
                                                g.accept(&self.prep.gv, t)?;
                                                new_emit.push(t);
                                                committed = k;
                                                nx = t;
                                                done_gram = true;
                                                break;
                                            }
                                            if !done_gram {
                                                if !g.allows(&self.prep.gv, nx) {
                                                    let bits = g.mask(&self.prep.gv);
                                                    fixups += 1;
                                                    nx = if samp {
                                                        if !bits.iter().any(|&b| b != 0) { bail!("tool-call grammar allows no token"); }
                                                        self.m.masked_sample_slot(self.h, s, Some(tok_off + n), &bits, sl.seq.len() + n + 1)?
                                                    } else {
                                                        let rn = row(n, &rows)?;
                                                        masked_argmax(&rn, &bits).context("tool-call grammar allows no token")?
                                                    };
                                                }
                                                g.accept(&self.prep.gv, nx)?;
                                                new_emit.push(nx);
                                            }
                                        } else {
                                            new_emit.extend_from_slice(&out.emitted[1..]);
                                            new_emit.push(nx);
                                        }
                                        if n_probs > 0 {
                                            for (j, &t) in new_emit.iter().enumerate() {
                                                sl.probs.push(row_probs(&rows[j.min(n)], t, n_probs));
                                            }
                                        }
                                        sl.seq.extend_from_slice(&out.emitted[..committed]);
                                        self.m.register_full_pages(s, &sl.seq);
                                        process_emitted(sl, &new_emit, self.tk, &self.k, &self.eog, self.m.ctx, self.test_max_new, s)
                                    };
                                    self.n_fixups += fixups;
                                    self.n_rollbacks += rollbacks;
                                    if let Some((n_a, k_k)) = pending_fixup {
                                        bspec.as_mut().unwrap().fixup_slot(self.m, self.h, s, n_a, k_k, samp)?;
                                    }
                                    if let Some(f) = fin {
                                        self.finish_slot(&mut slots, s, f, &mut slot0_in_spec, bspec.as_mut())?;
                                        state_changed = true;
                                    } else {
                                        slots[s].as_mut().unwrap().phase = SlotPhase::Decoding { pending: nx };
                                    }
                                }
                            }
                        }
                    }
                    if !ran_bspec {
                        let calc_need = |ds: &[usize], sls: &[Option<ActiveSlot>]| -> usize {
                            ds.iter().map(|&s| {
                                let sl = sls[s].as_ref().unwrap();
                                let next_len = match sl.phase {
                                    SlotPhase::EvalLast => sl.resp.req.prompt.len(),
                                    SlotPhase::Decoding { .. } => sl.seq.len() + 1,
                                    _ => 0,
                                };
                                next_len.div_ceil(crate::core::kvpool::PAGE_TOKENS).saturating_sub(self.m.slot_page_counts(s).0)
                            }).sum()
                        };
                        while !dec_slots.is_empty() && calc_need(&dec_slots, &slots) > self.m.available_pages() {
                            let Some(v) = self.pick_victim_slot(&slots, None) else { break; };
                            self.swap_out_slot(&mut slots, v, &mut slot0_in_spec, &mut swap_out_count, &mut recompute_count, bspec.as_mut())?;
                            dec_slots.retain(|&s| s != v);
                            state_changed = true;
                        }
                        if let Some(bs) = bspec.as_mut() {
                            for &s in &dec_slots { bs.sync_slot_bank0(self.m, self.h, s)?; }
                        }
                        let mut was_eval: Vec<bool> = Vec::with_capacity(dec_slots.len());
                        for &s in &dec_slots {
                            let sl = slots[s].as_mut().unwrap();
                            match sl.phase {
                                SlotPhase::EvalLast => {
                                    let p = sl.resp.req.prompt.len();
                                    if sl.samp { self.m.set_hist_slot(self.h, s, &sl.resp.req.prompt[..p - 1])?; }
                                    sl.seq.push(sl.resp.req.prompt[p - 1]);
                                    was_eval.push(true);
                                }
                                SlotPhase::Decoding { pending } => {
                                    sl.seq.push(pending);
                                    was_eval.push(false);
                                }
                                _ => unreachable!(),
                            }
                        }
                        if !dec_slots.is_empty() {
                            let max_d = dec_slots.iter().map(|&s| slots[s].as_ref().unwrap().resp.req.test_delay_ms).max().unwrap_or(0);
                            if max_d > 0 { std::thread::sleep(Duration::from_millis(max_d)); }
                            let ingest_mtp = bspec.is_some();
                            let nxt = {
                                let reqs: Vec<BatchSlotReq> = dec_slots.iter().map(|&s| {
                                    let sl = slots[s].as_ref().unwrap();
                                    BatchSlotReq {
                                        slot: s,
                                        tok: *sl.seq.last().unwrap(),
                                        pos: sl.seq.len() - 1,
                                        seq: &sl.seq,
                                        sampled: sl.samp,
                                    }
                                }).collect();
                                bdec.step_opt(self.m, self.h, &reqs, ingest_mtp)?
                            };
                            batch_hist[dec_slots.len().min(4)] += 1;
                            for (row_idx, &s) in dec_slots.iter().enumerate() {
                                let is_ev = was_eval[row_idx];
                                let mut tok = nxt[row_idx];
                                let (n_probs, samp) = {
                                    let sl = slots[s].as_ref().unwrap();
                                    (sl.resp.req.n_probs, sl.samp)
                                };
                                let row: Option<Vec<f32>> = if n_probs > 0 { Some(self.m.verify_logits(self.h, row_idx)?) } else { None };
                                let mut fixups = 0u64;
                                let fin = {
                                    let sl = slots[s].as_mut().unwrap();
                                    sl.mtp_valid = ingest_mtp && (is_ev || sl.mtp_valid);
                                    if sl.seq.len().is_multiple_of(64) { self.m.register_full_pages(s, &sl.seq); }
                                    if is_ev {
                                        sl.prep_ms = sl.t_req.elapsed().as_secs_f64() * 1e3;
                                        sl.t_gen = Some(Instant::now());
                                        self.cur = sl.seq.clone();
                                        if std::mem::take(&mut sl.force_tc) {
                                            if let Some(g) = sl.resp.grammar.as_ref() {
                                                if tok != self.k.tc as i32 && g.allows(&self.prep.gv, self.k.tc as i32) {
                                                    tok = self.k.tc as i32;
                                                    fixups += 1;
                                                }
                                            }
                                        }
                                        state_changed = true;
                                    }
                                    if let Some(g) = sl.resp.grammar.as_mut() {
                                        if !g.allows(&self.prep.gv, tok) {
                                            fixups += 1;
                                            tok = if samp {
                                                let bits = g.mask(&self.prep.gv);
                                                if !bits.iter().any(|&b| b != 0) { bail!("tool-call grammar allows no token"); }
                                                self.m.masked_sample_slot(self.h, s, Some(row_idx), &bits, sl.seq.len())?
                                            } else {
                                                let rw = if let Some(ref r1) = row { r1.clone() } else { self.m.verify_logits(self.h, row_idx)? };
                                                let bits = g.mask(&self.prep.gv);
                                                masked_argmax(&rw, &bits).context("tool-call grammar allows no token")?
                                            };
                                        }
                                        g.accept(&self.prep.gv, tok)?;
                                    }
                                    if let Some(ref rw) = row { sl.probs.push(row_probs(rw, tok, n_probs)); }
                                    process_emitted(sl, &[tok], self.tk, &self.k, &self.eog, self.m.ctx, self.test_max_new, s)
                                };
                                self.n_fixups += fixups;
                                if let Some(f) = fin {
                                    self.finish_slot(&mut slots, s, f, &mut slot0_in_spec, bspec.as_mut())?;
                                    state_changed = true;
                                } else {
                                    slots[s].as_mut().unwrap().phase = SlotPhase::Decoding { pending: tok };
                                }
                            }
                        }
                    }
                    if ran_bspec || !dec_slots.is_empty() {
                        dec_burst_rem = dec_burst_rem.saturating_sub(1);
                    }
                }
                Ok(())
            })();

            if let Err(err) = step_res {
                fatal_step = Some(err);
            }
            if let Some(err) = fatal_step {
                self.n_err += 1;
                println!("request error (multi-slot): {err:#}");
                let body = err_of(500, &format!("{err:#}"));
                for sl_opt in &mut slots {
                    if let Some(mut sl) = sl_opt.take() {
                        let freed_hp = sl.take_swap_hpages();
                        if !freed_hp.is_empty() { self.hfree.extend(freed_hp); }
                        sl.resp.tx.send(Out::Done(500, body.clone())).ok();
                    }
                }
                self.sh.state.store(FATAL, Ordering::SeqCst);
                println!("xtx serve: GPU unusable after the error, exiting (restart the container)");
                std::thread::sleep(Duration::from_millis(500));
                std::process::exit(3);
            }

            if state_changed || slots.iter().all(|s| s.is_none()) || last_pub.elapsed() >= Duration::from_millis(100) {
                publish_telemetry(self, &slots, slot0_in_spec, swap_out_count, swap_in_count, recompute_count, &batch_hist);
                last_pub = Instant::now();
            }
        }
        bdec.destroy(self.h)?;
        if let Some(bs) = bspec { bs.destroy(self.h)?; }
        Ok(())
    }
}

/// `xtx serve` of the registry entry (core::engine::ModelEntry::serve)
pub(crate) fn serve_entry(a: &[String], c: &ServeCfg) -> Result<()> {
    serve(a, &c.path, c.host.clone(), c.port, c.ctx, c.ub, c.cache_ram, c.nsnap, c.budget, c.vram_limit, c.nd, c.log, c.ac, c.np, c.kv_pool, c.prefill_chunk)
}
#[allow(clippy::too_many_arguments)]
pub(crate) fn serve(a: &[String], path: &str, host: String, port: u16, ctx: usize, ub: usize, cache_ram: usize, nsnap: usize, budget: usize,
                    vram_limit: usize, nd: usize, log: bool, ac: AnchorCfg, np: usize, kv_pool: usize, prefill_chunk: usize) -> Result<()> {
    // host prompt cache: large blocks always mmapped (no dynamic threshold), so a freed entry goes back to the OS and the
    // resident host memory follows the cache's own accounting (glibc M_MMAP_THRESHOLD = -3)
    extern "C" { fn mallopt(param: i32, value: i32) -> i32; }
    unsafe { mallopt(-3, 1 << 20); }
    let g = crate::models::qwen4::cmd::open(a, path)?;
    let tk = Tokenizer::from_gguf(&g)?;
    let k = Toks4::from_tokenizer(&tk)?;
    let name = argv(a, &["-a", "--alias"]).or_else(|| std::env::var("LLAMA_ARG_ALIAS").ok().filter(|s| !s.is_empty())).unwrap_or_else(|| std::path::Path::new(path).file_name().unwrap().to_string_lossy().into_owned());
    // sampling defaults of requests that leave a field out (llama-server): flags > GGUF general.sampling.* > llama.cpp
    let defaults = sampling_defaults(a, &g);
    println!("sampling defaults: temperature {}, top_k {}, top_p {}, min_p {}, repeat_penalty {} (last {}), presence {}, frequency {}",
             defaults.temp, defaults.top_k, defaults.top_p, defaults.min_p, defaults.rep, defaults.last_n, defaults.pres, defaults.freq);
    let sh = Arc::new(Shared { tk: OnceLock::new(), chat: OnceLock::new(), model_name: name, ctx, np, info: Mutex::new(json!({})), state: AtomicU8::new(LOADING),
        queued: AtomicUsize::new(0), active_slots: AtomicUsize::new(0), busy: AtomicBool::new(false), defaults, slots_info: Mutex::new(json!([])),
        dv: Mutex::new(json!({"enabled": false})), prof: Mutex::new(json!({"running": false})), stats: stats::Stats::new(),
        flags: crate::models::qwen4::opts::effective_flags });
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
    let multi_mode = !(np == 1 && kv_pool == ctx);
    let m = if !multi_mode {
        Q4::new(&h, &g, path, layers, ctx, flag(a, "--stream"), budget, ub, crate::models::qwen4::cmd::ple_mode(a)?, nd > 0)?
    } else {
        Q4::new_with_slots(&h, &g, path, layers, ctx, flag(a, "--stream"), budget, ub, crate::models::qwen4::cmd::ple_mode(a)?, nd > 0, np, kv_pool)?
    };
    let graphs = !m.stream && !flag(a, "--no-graph");
    let mut dec = Decoder::new(&m, &h, graphs)?;
    if last_dec_on() {
        let tw = Instant::now();
        let ndg = dec.warmup(&m, &h)?;
        if ndg > 0 { println!("decode: pre-captured {ndg} hipGraphs in {:.0} ms", tw.elapsed().as_secs_f64() * 1e3); }
    }
    let bdec = if multi_mode {
        let mut bd = BatchDecoder::new(&m, &h, graphs)?;
        let tw = Instant::now();
        let nbg = bd.warmup(&m, &h)?;
        if nbg > 0 { println!("batch decode: pre-captured {nbg} hipGraphs (np={np}) in {:.0} ms", tw.elapsed().as_secs_f64() * 1e3); }
        Some(bd)
    } else { None };
    let dv_prompt = crate::models::qwen4::model::draft_prompt(a)?;
    let dvn: usize = match argv(a, &["--draft-vocab"]).or_else(|| std::env::var("XTX_ARG_DRAFT_VOCAB").ok().filter(|s| !s.is_empty())) {
        Some(v) => v.parse().context("--draft-vocab / XTX_ARG_DRAFT_VOCAB")?,
        None => crate::models::qwen4::model::DRAFT_VOCAB_DEF,
    };
    let adaptive = match argv(a, &["--draft-adaptive"]).as_deref() { None | Some("on") => true, Some("off") => false, Some(x) => bail!("--draft-adaptive {x}: on|off") };
    let mut dv: Option<crate::core::spec::adapt::Adapt> = None;
    let spec = if nd > 0 {
        let dh = if dvn > 0 && dvn < m.vocab() && adaptive {
            let fnum = |n: &str, d: f64| -> Result<f64> { Ok(argv(a, &[n]).map(|v| v.parse::<f64>()).transpose().with_context(|| n.to_string())?.unwrap_or(d)) };
            let d = crate::core::spec::adapt::Cfg::default();
            let cfg = crate::core::spec::adapt::Cfg {
                n: dvn, adaptive: true,
                halflife: fnum("--draft-halflife", d.halflife)?.max(1.0),
                rebuild_every: fnum("--draft-rebuild-every", d.rebuild_every)?.max(1.0),
                prompt_w: fnum("--draft-prompt-weight", d.prompt_w)?,
                prior: fnum("--draft-prior", d.prior)?,
                cov_drop: fnum("--draft-cov-drop", d.cov_drop)?,
                save_every: fnum("--draft-state-every", d.save_every)?.max(1.0),
                state: argv(a, &["--draft-vocab-state"]).or_else(|| std::env::var("XTX_ARG_DRAFT_VOCAB_STATE").ok().filter(|s| !s.is_empty())),
            };
            let seed = argv(a, &["--draft-vocab-file"]).map(|f| crate::core::spec::dvocab::load_ids(&f).map(|v| (v, f))).transpose()?;
            let mut ad = crate::core::spec::adapt::Adapt::new(cfg, m.vocab(), crate::core::spec::adapt::builtin_prio(&tk, m.vocab()), seed.as_ref().map(|(v, f)| (&v[..], f.clone())));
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
                     dv_prompt as u8, ad.seed_name, ad.info()["priority_ids"], bytes as f64 / 1e6, ad.cfg.halflife, ad.cfg.rebuild_every, crate::core::spec::adapt::set_hash(&ad.set));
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
    let bspec = if multi_mode && np >= 2 && nd > 0 && m.has_mtp() && batch_mtp_on() {
        let mut bs = BatchSpec::new(&m, &h, graphs)?;
        let tw = Instant::now();
        let nbsg = bs.warmup(&m, &h, spec.as_ref().and_then(|s| s.dh.as_ref()))?;
        if nbsg > 0 { println!("batch mtp: pre-captured {nbsg} hipGraphs (np={np}) in {:.0} ms", tw.elapsed().as_secs_f64() * 1e3); }
        Some(bs)
    } else { None };
    let page_b = m.page_bytes();
    let snap_bytes: usize = m.state_regions().iter().map(|r| r.1).sum();
    let snap_total_bytes = snap_bytes + page_b;
    let room = budget.saturating_sub(m.plan_mb) << 20;
    let nsnap = if nsnap * snap_total_bytes > room { let k = room / snap_total_bytes.max(1); println!("prompt cache: --snapshots {nsnap} does not fit --budget-mb {budget}: {k}"); k } else { nsnap };
    let mut snaps = vec![];
    for _ in 0..nsnap {
        let tail_kv = if page_b > 0 { Some(h.alloc(page_b)?) } else { None };
        snaps.push(Snap4 { pos: 0, valid: false, buf: h.alloc(snap_bytes)?, tail_kv, toks: vec![], used: 0, kind: SnapKind::End });
    }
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
        "xtx_vram_after_load_mb": (used_load - (total - free0)) >> 20, "mtp": nd, "ctx": ctx, "np": np, "kv_pool": kv_pool, "prefill_chunk": prefill_chunk, "ub": ub, "snapshots": nsnap,
        "snapshot_mb": (snap_mb * 10.0).round() / 10.0, "cache_ram_mb": cache_ram, "kv_kb_per_token": (kv_tok / 102.4).round() / 10.0,
        "draft_vocab": spec.as_ref().and_then(|s| s.dh.as_ref()).map(|d| d.n).unwrap_or(0), "draft_vocab_adaptive": dv.is_some(),
        "draft_vocab_prompt": dv_prompt, "mtp_adaptive": spec.as_ref().map(|s| s.pol.describe()),
        "kv": m.kv.describe(),
        "sampling": "llama.cpp chain (penalties, top_k, top_p, min_p, temperature); greedy path at temperature 0"});
    let protect = crate::core::chat::Protect::new(&tk, g.get_s("tokenizer.chat_template").unwrap_or(""));
    let prep = Arc::new(Q4PrepCtx::new(k, gv, protect));
    let _ = sh.chat.set(prep.clone());
    let mut e = Engine4 { m: &m, h: &h, tk: &tk, k, prep, spec, dec, ub, cur: vec![], snaps, clock: 0, eog, sh: sh.clone(), log, force_tc: false,
        vram_base: total - free0, vram_peak: used_load, total, n_req: 0, n_fixups: 0, n_rollbacks: 0, n_cancel: 0, n_err: 0,
        host: vec![], host_budget: cache_ram << 20, hfree: (0..hpages.len()).rev().collect(), hpages, host_pages_max, im_start: tk.id("<|im_start|>"), ac, cs: CacheStats::default(), snap_mb, rss_base: 0,
        test_max_new: crate::models::qwen4::opts::opts().test_max_new, rec: stats::GenRec::default(),
        dv, dv_prompt };
    e.rss_base = rss_anon_mb();
    sh.info.lock().unwrap()["rss_anon_after_load_mb"] = json!(e.rss_base);
    unsafe { signal(15, on_signal); signal(2, on_signal); }
    *sh.stats.cfg.lock().unwrap() = json!({"arch": "qwen4exp", "ctx": ctx, "np": np, "kv_pool": kv_pool, "prefill_chunk": prefill_chunk,
        "ub": ub, "mtp": nd, "mtp_policy": e.spec.as_ref().map(|s| s.pol.describe()),
        "kv": m.kv.describe(), "cache_ram_mb": cache_ram, "snapshots": nsnap, "anchors": e.ac.on, "ngram": e.spec.as_ref().map(|s| s.ng.is_some()).unwrap_or(false),
        "ngram_desc": e.spec.as_ref().and_then(|s| s.ng.as_ref()).map(|n| n.describe()), "host_page_mb": HPAGE >> 20});
    sh.stats.loaded();
    sh.state.store(READY, Ordering::SeqCst);
    println!("xtx serve (Qwen4): ready (ctx {ctx}, np {np}, kv_pool {kv_pool}, ub {ub}, chunk {prefill_chunk}, mtp {nd}, prompt cache: {nsnap} device snapshots)");
    if let Some(bd) = bdec {
        return e.run_multi(&jrx, np, prefill_chunk, bd, bspec);
    }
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
        sh.active_slots.store(1, Ordering::SeqCst);
        sh.busy.store(true, Ordering::SeqCst);
        e.n_req += 1;
        e.rec = stats::GenRec::default();
        let prepared = job.prepared;
        let (hits0, mut status) = (e.cs.hits(), 200u16);
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            if let Some(pj) = prepared {
                e.force_tc = pj.force_tc;
                run_prepared_job(&mut e as &mut dyn Eng, pj.resp, &job.cancel)
            } else {
                match job.kind {
                    Kind::Chat => chat_job(&mut e as &mut dyn Eng, &job.body, &job.tx, &job.cancel),
                    Kind::Native => completion_job(&mut e as &mut dyn Eng, &job.body, &job.tx, &job.cancel, false),
                    Kind::OaiText => completion_job(&mut e as &mut dyn Eng, &job.body, &job.tx, &job.cancel, true),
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
        sh.active_slots.store(0, Ordering::SeqCst);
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn admission_pick_index_respects_kv_capacity_and_starvation_cap() {
        assert_eq!(admission_pick_index(&[], false, 100, 0, 2, true, 100), None);
        assert_eq!(admission_pick_index(&[2000], false, 50, 2, 2, true, 50), Some((0, false)));
        assert_eq!(admission_pick_index(&[100, 200], true, 104, 0, 2, true, 200), Some((0, false)));
        assert_eq!(admission_pick_index(&[100, 200], true, 103, 0, 2, true, 200), None);
        // Giant head blocks queue: allow up to 2 smaller jobs to overtake
        assert_eq!(admission_pick_index(&[1500, 50, 600], true, 600, 0, 2, true, 2000), Some((1, true)));
        assert_eq!(admission_pick_index(&[1500, 600, 80], true, 600, 1, 2, true, 2000), Some((2, true)));
        // At max_head_skips (2), stop skipping so the giant request cannot starve forever
        assert_eq!(admission_pick_index(&[1500, 50], true, 600, 2, 2, true, 2000), None);
        // Guard disabled falls back to legacy raw_avail >= 16 check
        assert_eq!(admission_pick_index(&[1500], true, 0, 0, 2, false, 16), Some((0, false)));
        assert_eq!(admission_pick_index(&[1], true, 500, 0, 2, false, 15), None);
    }

    #[test]
    fn cached_gbnf_and_tool_grammar_match_fresh_build() {
        let k = Toks4 { tc: 0, tce: 1, think: 2, think_end: 3 };
        let body = json!({
            "messages": [{"role": "user", "content": "read file"}],
            "tools": [{
                "type": "function",
                "function": {
                    "name": "read_file",
                    "description": "Read a file",
                    "parameters": {
                        "type": "object",
                        "properties": {"path": {"type": "string"}},
                        "required": ["path"]
                    }
                }
            }]
        });
        let cache = crate::models::qwen4::chat::GbnfCache::default();
        let fresh = crate::models::qwen4::chat::apply_protected(&body, &k, None).unwrap();
        let hit1 = crate::models::qwen4::chat::apply_protected_cached(&body, &k, None, &cache).unwrap();
        let hit2 = crate::models::qwen4::chat::apply_protected_cached(&body, &k, None, &cache).unwrap();
        assert_eq!(hit1.grammar, fresh.grammar);
        assert_eq!(hit2.grammar, fresh.grammar);

        let gb = fresh.grammar.unwrap();
        let mut pieces: Vec<Vec<u8>> = vec![
            b"<tool_call>".to_vec(),
            b"</tool_call>".to_vec(),
            b"<think>".to_vec(),
            b"</think>".to_vec(),
            b"\n".to_vec(),
            b"<function=read_file>".to_vec(),
            b"<parameter=path>".to_vec(),
            b"hi".to_vec(),
            b"<|im_end|>".to_vec(),
        ];
        while pieces.len() < 32 {
            pieces.push(format!("t{}", pieces.len()).into_bytes());
        }
        let gv = GVocab::new(pieces, &[8]);
        let mut g_fresh = ToolGrammar::new(&gb, -1).unwrap();
        g_fresh.awaiting = false;
        for &tok in &[4, 0, 4] {
            if g_fresh.allows(&gv, tok) {
                g_fresh.accept(&gv, tok).unwrap();
            }
        }
        let g_cloned = g_fresh.clone();
        assert_eq!(g_fresh.mask(&gv), g_cloned.mask(&gv));
        for tok in 0..gv.n() as i32 {
            assert_eq!(g_fresh.allows(&gv, tok), g_cloned.allows(&gv, tok));
        }
    }

    #[test]
    fn snap_slot_caps_anchors_and_protects_multi_agent_ends() {
        let end_seqs: Vec<Vec<i32>> = vec![
            (1000..1032).collect(),
            (2000..2045).collect(),
            (3000..3060).collect(),
            (4000..4080).collect(),
            (5000..5102).collect(),
        ];
        let anch_seqs: Vec<Vec<i32>> = vec![
            (1000..1010).collect(),
            (2000..2012).collect(),
            (3000..3015).collect(),
        ];
        fn mk(toks: &[i32], valid: bool, live: bool, used: u64, kind: SnapKind) -> SnapMeta<'_> {
            SnapMeta { pos: toks.len(), valid, live, toks, used, kind }
        }
        // 8 slots: 3 anchors (slots 0..3) + 5 independent Ends of different lengths 32..102 (slots 3..8)
        let snaps = vec![
            mk(&anch_seqs[0], true, true, 10, SnapKind::Head),
            mk(&anch_seqs[1], true, true, 20, SnapKind::Branch),
            mk(&anch_seqs[2], true, true, 30, SnapKind::Branch),
            mk(&end_seqs[0], true, true, 40, SnapKind::End), // shortest End (32), must NOT be falsely dominated by 102
            mk(&end_seqs[1], true, true, 50, SnapKind::End),
            mk(&end_seqs[2], true, true, 15, SnapKind::End), // LRU End
            mk(&end_seqs[3], true, true, 60, SnapKind::End),
            mk(&end_seqs[4], true, true, 70, SnapKind::End),
        ];
        // A 4th anchor exceeds max_anchors=3 -> evicts oldest anchor (slot 0), not an End
        assert_eq!(pick_snap_slot(&snaps, SnapKind::Branch, 2048).0, 0);
        // A 6th End leaves anchors at 3 <= max_anchors -> evicts LRU End (slot 5)
        assert_eq!(pick_snap_slot(&snaps, SnapKind::End, 2048).0, 5);

        // Truly dominated End (strict prefix of another live End) is evicted before non-dominated Ends
        let prefix_of_4 = (5000..5050).collect::<Vec<i32>>();
        let mut dom_snaps = snaps.clone();
        dom_snaps[4] = mk(&prefix_of_4, true, true, 99, SnapKind::End);
        assert_eq!(pick_snap_slot(&dom_snaps, SnapKind::End, 2048).0, 4);

        // Dead (!live) slot always wins over live slots
        let mut dead_snaps = snaps;
        dead_snaps[6] = mk(&end_seqs[3], true, false, 999, SnapKind::End);
        assert_eq!(pick_snap_slot(&dead_snaps, SnapKind::End, 2048).0, 6);
    }

    #[test]
    fn branch_lcp_finds_cross_snap_and_host_branches_without_linear_false_positives() {
        // Agent A turned at 32k, then unrelated agent B replaced `cur`, then Agent A subagent #2 diverges at 28_266
        let prompt_a1: Vec<i32> = (0..31_400).collect();
        let prompt_b_host: Vec<i32> = (500_000..524_000).collect();
        let host_fork_base: Vec<i32> = (600_000..615_000).collect();
        let prompt_a2: Vec<i32> = (0..28_266).chain(100_000..104_000).collect();

        // Cross-snapshot divergence works even without matching `cur`
        assert_eq!(
            branch_lcp(&prompt_a2, [prompt_b_host.as_slice(), prompt_a1.as_slice()]),
            28_266
        );

        // Host entry divergence also creates branch cut
        let prompt_fork_host: Vec<i32> = (600_000..612_000).chain(700_000..703_000).collect();
        assert_eq!(
            branch_lcp(&prompt_fork_host, [prompt_a1.as_slice(), host_fork_base.as_slice()]),
            12_000
        );

        // Linear multi-turn continuation (prompt strictly extends snap: l == other.len()) must NOT create Branch
        let linear_next: Vec<i32> = (0..32_100).collect();
        assert_eq!(branch_lcp(&linear_next, [prompt_a1.as_slice()]), 0);

        // Exact-match prompt (l == prompt.len() - 1) must NOT create Branch
        let exact_p1: Vec<i32> = (0..31_401).collect();
        assert_eq!(branch_lcp(&exact_p1, [exact_p1.as_slice()]), 0);

        // Deepest true divergence wins across multiple candidates (e.g., snaps + host + active slot prompt)
        let active_peer: Vec<i32> = (0..30_000).chain(200_000..202_000).collect();
        assert_eq!(
            branch_lcp(&prompt_a2, [prompt_a1.as_slice(), active_peer.as_slice()]),
            28_266
        );
        let prompt_peer_fork: Vec<i32> = (0..30_000).chain(300_000..302_000).collect();
        assert_eq!(
            branch_lcp(&prompt_peer_fork, [prompt_a1.as_slice(), active_peer.as_slice()]),
            30_000
        );
    }

    #[test]
    fn small_end_snapshots_evict_before_large_and_skip_when_pool_full() {
        let anch0: Vec<i32> = (1000..1010).collect();
        let anch1: Vec<i32> = (2000..2012).collect();
        let anch2: Vec<i32> = (3000..3015).collect();
        let large0: Vec<i32> = (10_000..14_000).collect();
        let large1: Vec<i32> = (20_000..25_000).collect();
        let large2: Vec<i32> = (30_000..36_000).collect();
        let large3: Vec<i32> = (40_000..47_000).collect();
        let large4: Vec<i32> = (50_000..58_000).collect();
        let tiny_end: Vec<i32> = (90_000..91_031).collect();
        fn mk(toks: &[i32], used: u64, kind: SnapKind) -> SnapMeta<'_> {
            SnapMeta { pos: toks.len(), valid: true, live: true, toks, used, kind }
        }

        // 3 anchors + 4 large Ends + 1 newer tiny End (pos 1031)
        let pool_with_tiny = vec![
            mk(&anch0, 10, SnapKind::Head),
            mk(&anch1, 20, SnapKind::Branch),
            mk(&anch2, 30, SnapKind::Branch),
            mk(&large0, 1, SnapKind::End),
            mk(&large1, 2, SnapKind::End),
            mk(&large2, 3, SnapKind::End),
            mk(&large3, 4, SnapKind::End),
            mk(&tiny_end, 999, SnapKind::End),
        ];
        // Incoming End picks tiny End (tier 6, slot 7) over older large End (tier 8, slot 3)
        assert_eq!(pick_snap_slot(&pool_with_tiny, SnapKind::End, 2048), (7, 6));
        // Incoming 4th anchor still respects max_anchors=3 and evicts oldest anchor (tier 5, slot 0)
        assert_eq!(pick_snap_slot(&pool_with_tiny, SnapKind::Branch, 2048), (0, 5));

        // Full pool of 3 anchors + 5 large Ends (all >= 2048)
        let mut full_large_pool = pool_with_tiny;
        full_large_pool[7] = mk(&large4, 5, SnapKind::End);
        let (victim_idx, victim_tier) = pick_snap_slot(&full_large_pool, SnapKind::End, 2048);
        assert_eq!((victim_idx, victim_tier), (3, 8));
        assert!(should_skip_small_end(SnapKind::End, 1031, false, victim_tier, 2048));
        assert!(!should_skip_small_end(SnapKind::End, 1031, true, 0, 2048));
        assert!(!should_skip_small_end(SnapKind::End, 4096, false, victim_tier, 2048));
    }

    #[test]
    fn find_superseded_end_replaces_same_conversation_tip_only() {
        let head_p: Vec<i32> = (0..12).collect();
        let branch_p: Vec<i32> = (0..24).collect();
        let old_turn: Vec<i32> = (0..50).collect();
        let cur_turn: Vec<i32> = (0..84).collect();
        let other_conv: Vec<i32> = (9000..9070).collect();
        let next_turn: Vec<i32> = (0..99).collect();
        let metas = vec![
            SnapMeta { pos: head_p.len(), valid: true, live: true, toks: &head_p, used: 1, kind: SnapKind::Head },
            SnapMeta { pos: branch_p.len(), valid: true, live: true, toks: &branch_p, used: 2, kind: SnapKind::Branch },
            SnapMeta { pos: old_turn.len(), valid: true, live: true, toks: &old_turn, used: 3, kind: SnapKind::End },
            SnapMeta { pos: cur_turn.len(), valid: true, live: true, toks: &cur_turn, used: 4, kind: SnapKind::End },
            SnapMeta { pos: other_conv.len(), valid: true, live: true, toks: &other_conv, used: 5, kind: SnapKind::End },
        ];
        // Picks longest live End prefix of the same conversation (slot 3, len 84), never Head/Branch
        assert_eq!(find_superseded_end(&metas, &next_turn), Some(3));
        // A different conversation has no End prefix here
        let fresh_conv: Vec<i32> = (8000..8040).collect();
        assert_eq!(find_superseded_end(&metas, &fresh_conv), None);
        // Only Head/Branch prefix match -> returns None (anchors are never replaced as superseded Ends)
        let early_fork: Vec<i32> = (0..30).chain(777..785).collect();
        assert_eq!(find_superseded_end(&metas, &early_fork), None);
    }

    #[test]
    fn host_eviction_plan_reclaims_superseded_protects_target_and_respects_lru() {
        // Entry 0: old turn of incoming conversation (superseded, 80p)
        // Entry 1: agent B (protected restore target, 80p, used 20)
        // Entry 2: agent C (live cached, 60p, used 50)
        let entries = vec![
            HostMeta { used: 10, pages: 80, protected: false, superseded: true },
            HostMeta { used: 20, pages: 80, protected: true, superseded: false },
            HostMeta { used: 50, pages: 60, protected: false, superseded: false },
        ];
        // Reclaims only superseded entry 0, does not touch protected entry 1 or agent C
        assert_eq!(plan_host_eviction(&entries, 10, 85, 30, true), Some((vec![0], vec![])));
        // Target is protected and remaining free+superseded < need; with respect_lru=true cannot evict used=50 when incoming_used=30
        assert_eq!(plan_host_eviction(&entries, 10, 120, 30, true), None);
        // With newer incoming_used=60, can evict non-protected entry 2 cleanly while protected entry 1 remains untouched
        assert_eq!(plan_host_eviction(&entries, 10, 120, 60, true), Some((vec![0], vec![2])));
    }
}

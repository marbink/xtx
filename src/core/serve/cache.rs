//! The prompt cache of the server (section 17 of the engine notes): a device pool of recurrent-state snapshots taken where a
//! prompt prefill ends and at the anchor positions (end of the first message, the divergence point, every N tokens), and a
//! host-RAM cache of whole sequences (position-indexed caches of the prefix plus a snapshot) in pinned pages that are
//! allocated at load. A request whose prompt extends a live snapshot or a host entry resumes there. The cache is generic
//! over the model through `PromptKv`: the model gives its slot regions (`SlotState`), its paged KV pool and the page copies.
//! Every method here is the code of the old single-file engine; only the receiver changed (`m` and `h` are arguments).
use crate::core::engine::{Decode, SlotState};
use crate::core::hip::{DevBuf, Hip};
use crate::core::kvpool::{KvPoolStats, PAGE_TOKENS};
use crate::core::serve::hsnap::{full_tokens, HostSnaps};
use crate::core::serve::http::{lcp, AnchorCfg, CacheStats, SnapKind};
use crate::core::serve::policy::{branch_lcp, is_snap_dominated, pick_end_slot, pick_snap_slot, plan_host_eviction, should_skip_small_end, HostMeta, SnapMeta};
use anyhow::{bail, Context, Result};
use serde_json::{json, Value};
use std::ffi::c_void;
use std::time::Instant;

/// What the prompt cache needs from a model: the paged KV pool (when it has one) and the copies of its pages. Each method
/// is the model's own function, forwarded (`#[inline]`), so the calls compile to the same code as before. A model without
/// a paged pool returns `paged() == false` and the neutral values.
pub trait PromptKv: SlotState + Decode {
    /// the model uses the paged KV pool (the prefix cache then works on pages)
    fn paged(&self) -> bool;
    /// `slot` gets a sequence that starts with `prompt`: a model with image input sets the positions of the images
    fn set_layout(&self, _h: &Hip, _slot: usize, _prompt: &[i32]) -> Result<()> { Ok(()) }
    /// the K/V regions may lie in pinned host memory (`--kv-cold-tokens`)
    fn tiered(&self) -> bool { false }
    /// state of the K/V tiers for the request log
    fn tier_line(&self, _h: &Hip) -> Result<Option<String>> { Ok(None) }
    /// one short step of background work while there is no request (false: nothing to do)
    fn idle_work(&self, _h: &Hip) -> Result<bool> { Ok(false) }
    /// context length of one slot
    fn ctx(&self) -> usize;
    fn total_pages(&self) -> usize;
    /// (pages the slot holds, of them shared)
    fn slot_page_counts(&self, slot: usize) -> (usize, usize);
    fn slot_reclaimable_pages(&self, slot: usize) -> usize;
    /// zero the recurrent state, the caches and the positions of all slots
    fn reset_all(&self, h: &Hip) -> Result<()>;
    fn ensure_pages(&self, h: &Hip, slot: usize, up_to_tokens: usize) -> Result<()>;
    fn available_pages(&self) -> usize;
    fn paged_stats(&self) -> Option<KvPoolStats>;
    fn slot_pages_snapshot(&self, slot: usize) -> Vec<u32>;
    fn has_prefix(&self, tokens: &[i32]) -> bool;
    fn lookup_prefix(&self, tokens: &[i32]) -> Option<Vec<u32>>;
    fn active_prefix_pages(&self, tokens: &[i32]) -> usize;
    /// `n` new pages push pages of the cached prefix `tokens` out of the pool (`keep`: the prefix that stays for the request)
    fn loses_prefix(&self, _tokens: &[i32], _n: usize, _keep: &[i32]) -> bool { true }
    fn register_full_pages(&self, slot: usize, tokens: &[i32]);
    fn match_prefix(&self, h: &Hip, slot: usize, tokens: &[i32]) -> Result<usize>;
    /// the regions of page `pg`
    fn page_regions(&self, _pg: u32) -> Vec<(*mut c_void, usize)> { vec![] }
    /// copy the contents of page `pg` (all its regions) to or from `buf`
    fn copy_page_buf(&self, h: &Hip, pg: u32, buf: *mut c_void, save: bool) -> Result<()>;
    /// the regions of the full pages `full_pages` and, when given, of a partial tail page held in `tail_buf`
    fn kv_regions_with_tail(&self, full_pages: &[u32], tail_buf: Option<*mut c_void>) -> Vec<(*mut c_void, usize)>;
    /// regions of slot 0 (single-slot mode)
    #[inline]
    fn state_regions(&self) -> Vec<(*mut c_void, usize)> { self.state_regions_slot(0) }
    #[inline]
    fn kv_regions(&self, pos: usize) -> Vec<(*mut c_void, usize)> { self.kv_regions_slot(0, pos) }
}

/// a device snapshot slot (allocated once at load): the recurrent state (SlotState::state_regions_slot) after the prefix `toks`
/// (pos tokens), usable while the device caches hold that prefix (toks a prefix of `cur`: live). kind: why it was taken
pub(crate) struct Snap { pub(crate) pos: usize, pub(crate) valid: bool, pub(crate) buf: DevBuf, pub(crate) tail_kv: Option<DevBuf>, pub(crate) toks: Vec<i32>, pub(crate) used: u64, pub(crate) kind: SnapKind }
/// a host-RAM prompt-cache entry (section 17): the prefix and, in its pinned pages (in order), the position-indexed
/// caches of [0, pos) (SlotState::kv_regions_slot bytes, kv of them) followed by its recurrent state (state_regions bytes)
pub(crate) struct HostE { pub(crate) toks: Vec<i32>, pub(crate) pages: Vec<usize>, pub(crate) kv: usize, pub(crate) state: usize, pub(crate) used: u64, pub(crate) kind: SnapKind }
/// page of the host prompt cache (section 17.1): pinned host memory, all allocated at load (pinning runs at ~0.6-1.8 GB/s,
/// too slow for the request path), never freed, reused after evictions; an entry is a list of pages (no fragmentation)
pub(crate) const HPAGE: usize = 16 << 20;
/// room for answers when a request decides which idle conversations to copy to host RAM: 16384 tokens more than its prompt
const ANSWER_PAGES: usize = 16384 / PAGE_TOKENS;

pub(crate) fn pa(ptr: *mut c_void, off: usize) -> *mut c_void { unsafe { (ptr as *mut u8).add(off) as *mut c_void } }

/// All state of the snapshot pool and of the host-RAM cache, with the device sequence `cur` (single-slot mode).
pub(crate) struct PromptCache {
    pub(crate) cur: Vec<i32>,
    pub(crate) snaps: Vec<Snap>,
    pub(crate) clock: u64,
    /// host-RAM prompt cache: entries, hard cap (bytes), the pinned pages (allocated <= host_pages_max) and the free ones
    pub(crate) host: Vec<HostE>,
    pub(crate) host_budget: usize,
    pub(crate) hpages: Vec<DevBuf>,
    pub(crate) hfree: Vec<usize>,
    pub(crate) host_pages_max: usize,
    /// anchors: policy, id of the first-message marker token, counters, device MB per snapshot
    pub(crate) ac: AnchorCfg,
    pub(crate) im_start: Option<i32>,
    pub(crate) cs: CacheStats,
    pub(crate) snap_mb: f64,
    pub(crate) log: bool,
    /// several slots without a paged pool: each slot has its own caches, and held[s] = the tokens whose caches are in slot s (a
    /// finished request leaves them there). None: one slot (`cur`) or a paged pool
    pub(crate) held: Option<Vec<Vec<i32>>>,
    /// with `held`: device buffer to exchange the caches of two slots, and the slots that a request uses now
    pub(crate) xbuf: Option<DevBuf>,
    pub(crate) busy: Vec<bool>,
    /// snapshots in host RAM (--snapshots-host). When on, sequences with their K/V are not saved to `host`
    pub(crate) hs: HostSnaps,
    /// with `held`: the slot whose caches belong to snapshot i (else 0)
    owner: Vec<usize>,
}

impl PromptCache {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(snaps: Vec<Snap>, hpages: Vec<DevBuf>, host_pages_max: usize, host_budget: usize, ac: AnchorCfg, im_start: Option<i32>, snap_mb: f64, log: bool) -> Self {
        let owner = vec![0; snaps.len()];
        PromptCache { hs: HostSnaps::default(), held: None, xbuf: None, busy: vec![], owner, cur: vec![], snaps, clock: 0, host: vec![], host_budget, hfree: (0..hpages.len()).rev().collect(), hpages, host_pages_max, ac, im_start,
                      cs: CacheStats::default(), snap_mb, log }
    }
    pub(crate) fn live<M: PromptKv>(&self, m: &M, i: usize) -> bool {
        let s = &self.snaps[i];
        if !s.valid { return false; }
        if m.paged() {
            s.pos > 0 && m.has_prefix(&s.toks[..(s.pos / PAGE_TOKENS) * PAGE_TOKENS])
        } else if let Some(held) = &self.held {
            let t = &held[self.owner[i]];
            s.pos > 0 && s.pos <= t.len() && s.toks[..] == t[..s.pos]
        } else {
            s.pos <= self.cur.len() && s.toks[..] == self.cur[..s.pos]
        }
    }
    /// device state regions <-> snapshot slot i
    pub(crate) fn snap_copy_slot<M: PromptKv>(&self, m: &M, h: &Hip, i: usize, slot: usize, save: bool) -> Result<()> {
        let mut off = 0;
        let b = &self.snaps[i].buf;
        for (ptr, len) in m.state_regions_slot(slot) {
            if off + len > b.bytes { bail!("snapshot buffer too small"); }
            if save { h.d2d_async(pa(b.ptr, off), ptr, len)?; } else { h.d2d_async(ptr, pa(b.ptr, off), len)?; }
            off += len;
        }
        h.sync()
    }
    pub(crate) fn snap_copy<M: PromptKv>(&self, m: &M, h: &Hip, i: usize, save: bool) -> Result<()> { self.snap_copy_slot(m, h, i, 0, save) }
    pub(crate) fn snap_metas<M: PromptKv>(&self, m: &M) -> Vec<SnapMeta<'_>> {
        self.snaps.iter().enumerate().map(|(i, s)| SnapMeta {
            pos: s.pos, valid: s.valid, live: self.live(m, i), toks: &s.toks, used: s.used, kind: s.kind,
        }).collect()
    }
    /// the pool slot to overwrite (caps anchors to reserve End slots, avoids cross-conversation dominance)
    pub(crate) fn snap_slot_for<M: PromptKv>(&self, m: &M, incoming: SnapKind) -> usize {
        let metas = self.snap_metas(m);
        pick_snap_slot(&metas, incoming, self.ac.save_min).0
    }
    /// snapshot the recurrent state of `slot` after `toks` (`pos = toks.len()` tokens, all prefilled)
    pub(crate) fn take_snapshot_slot<M: PromptKv>(&mut self, m: &M, h: &Hip, slot: usize, toks_src: &[i32], kind: SnapKind) -> Result<()> {
        if let Some(held) = self.held.as_mut() { held[slot] = toks_src.to_vec(); }
        if self.snaps.is_empty() { return Ok(()); }
        let pos = toks_src.len();
        self.clock += 1;
        if let Some(i) = (0..self.snaps.len()).find(|&i| self.snaps[i].pos == pos && self.snaps[i].toks[..] == *toks_src && self.live(m, i)) {
            if kind.rank() > self.snaps[i].kind.rank() { self.snaps[i].kind = kind; }
            self.snaps[i].used = self.clock;
            return Ok(());
        }
        let t0 = Instant::now();
        let Some((i, spill_victim, was_live)) = ({
            let metas = self.snap_metas(m);
            let (i, replaced_in_place, victim_tier) = if kind == SnapKind::End {
                pick_end_slot(&metas, toks_src, self.ac.save_min, self.ac.save_min)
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
        if self.hs.on() { if was_live { self.snap_to_hs(m, h, i)?; } } else if spill_victim { let _ = self.save_snap_to_host(m, h, i, None, true); }
        if was_live { self.cs.evicted_live += 1; }
        if m.paged() && pos > 0 {
            m.register_full_pages(slot, toks_src);
            if !pos.is_multiple_of(PAGE_TOKENS) {
                let tail_pg = *m.slot_pages_snapshot(slot).get(pos / PAGE_TOKENS).context("missing snapshot tail page")?;
                let tb = self.snaps[i].tail_kv.as_ref().context("missing snapshot tail buffer")?.ptr;
                m.copy_page_buf(h, tail_pg, tb, true)?;
            }
        }
        self.snap_copy_slot(m, h, i, slot, true)?;
        if self.held.is_some() { self.owner[i] = slot; }
        let toks = toks_src.to_vec();
        let s = &mut self.snaps[i];
        s.pos = pos; s.valid = true; s.toks = toks; s.used = self.clock; s.kind = kind;
        if kind != SnapKind::End { self.cs.taken[kind.rank() as usize] += 1; }
        self.cs.snap_ms += t0.elapsed().as_secs_f64() * 1e3;
        Ok(())
    }
    pub(crate) fn take_snapshot<M: PromptKv>(&mut self, m: &M, h: &Hip, pos: usize, kind: SnapKind) -> Result<()> {
        let toks = self.cur[..pos].to_vec();
        self.take_snapshot_slot(m, h, 0, &toks, kind)
    }
    /// anchor positions inside the prefill of prompt[reused..p-1]
    pub(crate) fn anchor_cuts(&self, prompt: &[i32], reused: usize, l0: usize) -> Vec<(usize, SnapKind)> {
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
    pub(crate) fn host_bytes(&self) -> usize { (self.hpages.len() - self.hfree.len()) * HPAGE + self.host.iter().map(|e| 4 * e.toks.capacity()).sum::<usize>() }
    /// the copy pieces of a host buffer backed by `pages`: device regions split at page boundaries -> (device, host, bytes)
    pub(crate) fn pages_pieces(&self, pages: &[usize], regions: &[(*mut c_void, usize)]) -> Result<Vec<(*mut c_void, *mut c_void, usize)>> {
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
    pub(crate) fn entry_pieces(&self, e: &HostE, regions: &[(*mut c_void, usize)]) -> Result<Vec<(*mut c_void, *mut c_void, usize)>> {
        self.pages_pieces(&e.pages, regions)
    }
    /// Pinned host pages currently free or reclaimable by evicting passive `self.host` prefix-cache entries.
    /// Never counts pinned pages held by active `SwappedOut` slots.
    pub(crate) fn reclaimable_host_pages(&self) -> usize {
        self.hfree.len() + self.host.iter().map(|e| e.pages.len()).sum::<usize>()
    }
    /// n free pinned pages for a new entry (LRU evictions until there are n)
    pub(crate) fn take_pages(&mut self, n: usize) -> Result<Vec<usize>> {
        while self.hfree.len() < n {
            let i = (0..self.host.len()).min_by_key(|&i| self.host[i].used).context("host prompt cache: no entry to evict")?;
            let e = self.host.remove(i);
            self.hfree.extend(e.pages);
            self.cs.host_evicted += 1;
        }
        Ok(self.hfree.split_off(self.hfree.len() - n))
    }
    /// keep a snapshot `si` (or longest live snapshot in `-np 1`) in host RAM within --cache-ram
    pub(crate) fn save_snap_to_host<M: PromptKv>(&mut self, m: &M, h: &Hip, si: usize, protect_toks: Option<&[i32]>, respect_lru: bool) -> Result<()> {
        if self.host_pages_max == 0 || self.hs.on() { return Ok(()); }
        let pos = self.snaps[si].pos;
        if pos < 512 || !self.live(m, si) || self.host.iter().any(|e| e.toks.len() == pos && e.toks[..] == self.snaps[si].toks[..]) {
            return Ok(());
        }
        let mut regions = if m.paged() {
            let full = (pos / PAGE_TOKENS) * PAGE_TOKENS;
            let Some(fp) = m.lookup_prefix(&self.snaps[si].toks[..full]) else { return Ok(()); };
            let tail = if !pos.is_multiple_of(PAGE_TOKENS) { self.snaps[si].tail_kv.as_ref().map(|b| b.ptr) } else { None };
            m.kv_regions_with_tail(&fp, tail)
        } else {
            m.kv_regions_slot(self.owner[si], pos)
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
        let e = HostE { toks: self.snaps[si].toks.clone(), pages, kv, state: sb_bytes, used: si_used, kind: si_kind };
        let r = (|| -> Result<()> {
            for (dp, hp, n) in self.entry_pieces(&e, &regions)? { if m.tiered() { h.copy_auto_async(hp, dp, n)?; } else { h.d2h_async(hp, dp, n)?; } }
            h.stream_sync()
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
    pub(crate) fn save_to_host<M: PromptKv>(&mut self, m: &M, h: &Hip, protect_toks: Option<&[i32]>) -> Result<()> {
        if self.host_pages_max == 0 { return Ok(()); }
        let Some(si) = (0..self.snaps.len()).filter(|&i| self.live(m, i)).max_by_key(|&i| self.snaps[i].pos) else { return Ok(()) };
        self.save_snap_to_host(m, h, si, protect_toks, false)
    }
    /// Paged multi-slot prepare for `slot` with `prompt`: restores longest live `Snap` or `HostE` prefix.
    /// Caller sets `l0` (longest common prefix with known sequences) and ensures `slot` is freshly reset.
    pub(crate) fn prepare_slot<M: PromptKv>(&mut self, m: &M, h: &Hip, slot: usize, prompt: &[i32], l0: usize) -> Result<usize> {
        if self.held.is_some() { return self.prepare_fixed(m, h, slot, prompt); }
        let p = prompt.len();
        self.clock += 1;
        for i in 0..self.snaps.len() {
            let sp = self.snaps[i].pos;
            if sp > 0 && sp < p && prompt[..sp] == self.snaps[i].toks[..] && self.live(m, i) {
                self.snaps[i].used = self.clock;
            }
        }
        let dev = (0..self.snaps.len())
            .filter(|&i| {
                let sp = self.snaps[i].pos;
                sp > 0 && sp < p && prompt[..sp] == self.snaps[i].toks[..] && self.live(m, i)
            })
            .max_by_key(|&i| self.snaps[i].pos)
            .map(|i| (i, self.snaps[i].pos));
        let dpos = dev.map(|d| d.1).unwrap_or(0);
        if self.hs.on() { if let Some(pos) = self.resume_from_hs(m, h, slot, prompt, dpos)? { return Ok(pos); } }
        let hostc = self.host.iter().filter(|e| e.toks.len() < p && prompt[..e.toks.len()] == e.toks[..]).map(|e| e.toks.len()).max();
        let restore_hpos = hostc
            .filter(|&hp| hp > dpos + 256)
            .filter(|&hp| !self.snaps.is_empty() && m.available_pages() >= hp.div_ceil(PAGE_TOKENS) + 1);
        if let Some(hp) = restore_hpos {
            if let Some(hi) = self.host.iter().position(|e| e.toks.len() == hp && prompt[..hp] == e.toks[..]) {
                self.host[hi].used = self.clock;
            }
        }
        if self.ac.on && self.host_pages_max > 0 {
            let need_kv_pages = if restore_hpos.is_some() { p.div_ceil(PAGE_TOKENS) } else { p.saturating_sub(dpos).div_ceil(PAGE_TOKENS) };
            let free_kv = m.paged_stats().map(|st| st.free_pages).unwrap_or(0);
            if free_kv < need_kv_pages || restore_hpos.is_some() {
                // a restore from host RAM writes new pages also for the part that the pool has
                let keep = if restore_hpos.is_some() { &[][..] } else { &prompt[..full_tokens(dpos)] };
                let mut cands: Vec<(u64, usize, usize)> = {
                    let metas = self.snap_metas(m);
                    (0..self.snaps.len())
                        .filter(|&i| {
                            let s = &self.snaps[i];
                            metas[i].live
                                && s.kind == SnapKind::End
                                && s.pos >= self.ac.save_min
                                && !is_snap_dominated(&metas, i)
                                && lcp(prompt, &s.toks) + self.ac.save_min <= s.pos
                                && !self.host.iter().any(|e| e.toks.len() == s.pos && e.toks[..] == s.toks[..])
                                && m.loses_prefix(&s.toks[..full_tokens(s.pos)], need_kv_pages + ANSWER_PAGES, keep)
                        })
                        .map(|i| (self.snaps[i].used, self.snaps[i].pos, i))
                        .collect()
                };
                cands.sort_by_key(|&(used, pos, _)| (std::cmp::Reverse(used), std::cmp::Reverse(pos)));
                let prot = restore_hpos.map(|hp| &prompt[..hp]);
                for (_, _, ci) in cands.into_iter().take(2) {
                    let _ = self.save_snap_to_host(m, h, ci, prot, true);
                }
            }
        }
        if let Some(hpos) = restore_hpos {
            if self.host.iter().any(|e| e.toks.len() == hpos && prompt[..hpos] == e.toks[..]) {
                let t0 = Instant::now();
                m.reset_slot(h, slot)?;
                m.ensure_pages(h, slot, hpos)?;
                let si = self.snap_slot_for(m, SnapKind::End);
                let (spill_si, was_live) = {
                    let metas = self.snap_metas(m);
                    (metas[si].live && metas[si].kind == SnapKind::End && !is_snap_dominated(&metas, si), metas[si].live)
                };
                if spill_si { let _ = self.save_snap_to_host(m, h, si, Some(&prompt[..hpos]), true); }
                if was_live { self.cs.evicted_live += 1; }
                if let Some(hi) = self.host.iter().position(|e| e.toks.len() == hpos && prompt[..hpos] == e.toks[..]) {
                    let e = &self.host[hi];
                    let mut regions = m.kv_regions_slot(slot, hpos);
                    let kvb: usize = regions.iter().map(|r| r.1).sum();
                    if kvb != e.kv || e.state != self.snaps[si].buf.bytes {
                        bail!("host entry {} + {} bytes != {kvb} + {}", e.kv, e.state, self.snaps[si].buf.bytes);
                    }
                    regions.push((self.snaps[si].buf.ptr, e.state));
                    for (dp, hp, n) in self.entry_pieces(e, &regions)? { if m.tiered() { h.copy_auto_async(dp, hp, n)?; } else { h.h2d_async(dp, hp, n)?; } }
                    h.stream_sync()?;
                    self.snap_copy_slot(m, h, si, slot, false)?;
                    m.register_full_pages(slot, &prompt[..hpos]);
                    if !hpos.is_multiple_of(PAGE_TOKENS) {
                        let tail_pg = *m.slot_pages_snapshot(slot).get(hpos / PAGE_TOKENS).context("host restore missing tail page")?;
                        let tb = self.snaps[si].tail_kv.as_ref().context("missing snapshot tail buffer")?.ptr;
                        m.copy_page_buf(h, tail_pg, tb, true)?;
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
            let full = (pos / PAGE_TOKENS) * PAGE_TOKENS;
            if full > 0 {
                let got = m.match_prefix(h, slot, &prompt[..full])?;
                if got != full {
                    m.reset_slot(h, slot)?;
                    self.cs.miss += 1;
                    return Ok(0);
                }
            }
            if !pos.is_multiple_of(PAGE_TOKENS) {
                if m.available_pages() < 1 {
                    m.reset_slot(h, slot)?;
                    self.cs.miss += 1;
                    return Ok(0);
                }
                m.ensure_pages(h, slot, pos)?;
                let tail_pg = *m.slot_pages_snapshot(slot).get(pos / PAGE_TOKENS).context("snap restore missing tail page")?;
                let tb = self.snaps[i].tail_kv.as_ref().context("missing snapshot tail buffer")?.ptr;
                m.copy_page_buf(h, tail_pg, tb, false)?;
            }
            self.snap_copy_slot(m, h, i, slot, false)?;
            self.clock += 1;
            self.snaps[i].used = self.clock;
            if self.snaps[i].kind == SnapKind::End { self.cs.hit_end += 1; } else { self.cs.hit_anchor += 1; self.cs.anchor_tokens += pos as u64; }
            if self.log && self.snaps[i].kind != SnapKind::End {
                println!("prompt cache: slot {slot} resumed at a {} anchor, {pos} tokens (common prefix {l0})", self.snaps[i].kind.name());
            }
            return Ok(pos);
        }
        self.cs.miss += 1;
        if self.log && p >= 2048 {
            let (mut lo, mut hi) = (0, (p - 1) / PAGE_TOKENS);
            while lo < hi { let k = (lo + hi).div_ceil(2); if m.has_prefix(&prompt[..k * PAGE_TOKENS]) { lo = k } else { hi = k - 1 } }
            println!("prompt cache: slot {slot} found no snapshot for {p} tokens; K/V pages of the first {} are cached", lo * PAGE_TOKENS);
        }
        Ok(0)
    }
    /// Device snapshot `i`, whose pages are cached, is about to be overwritten: keep it in host RAM. Waits for the copy.
    fn snap_to_hs<M: PromptKv>(&mut self, m: &M, h: &Hip, i: usize) -> Result<()> {
        let s = &self.snaps[i];
        if s.kind == SnapKind::End && (s.pos < self.ac.save_min || is_snap_dominated(&self.snap_metas(m), i)) { return Ok(()); }
        let t0 = Instant::now();
        let device: Vec<&[i32]> = (0..self.snaps.len()).filter(|&j| j != i && self.live(m, j)).map(|j| self.snaps[j].toks.as_slice()).collect();
        let k = self.hs.victim(&s.toks, &device, |t| m.has_prefix(t));
        self.hs.begin(k);
        let s = &self.snaps[i];
        let dst = self.hs.get(k).buf.ptr;
        h.d2h_async(dst, s.buf.ptr, s.buf.bytes)?;
        if !s.pos.is_multiple_of(PAGE_TOKENS) {
            let t = s.tail_kv.as_ref().context("missing snapshot tail buffer")?;
            h.d2h_async(pa(dst, s.buf.bytes), t.ptr, t.bytes)?;
        }
        h.stream_sync()?;
        self.hs.commit(k, &s.toks, s.kind, s.used);
        let ms = t0.elapsed().as_secs_f64() * 1e3;
        self.hs.saves += 1; self.hs.save_ms += ms;
        if self.log { println!("prompt cache: snapshot of {} tokens to host RAM ({} of {} used) in {ms:.1} ms", s.pos, self.hs.in_use(), self.hs.len()); }
        Ok(())
    }
    /// Resume `slot` (freshly reset) from the longest host snapshot of a prefix of `prompt` that is longer than `dpos`, what the
    /// device pool has. None: there is none, the slot is empty again.
    fn resume_from_hs<M: PromptKv>(&mut self, m: &M, h: &Hip, slot: usize, prompt: &[i32], dpos: usize) -> Result<Option<usize>> {
        while let Some(k) = self.hs.find(prompt, dpos, |t| m.has_prefix(t)) {
            let t0 = Instant::now();
            let pos = self.hs.get(k).toks.len();
            let full = full_tokens(pos);
            let got = if full > 0 { m.match_prefix(h, slot, &prompt[..full])? } else { 0 };
            // the pages are cached but the active conversations leave no room for them now: the snapshot stays good
            if got < full && m.has_prefix(&prompt[..full]) { m.reset_slot(h, slot)?; return Ok(None); }
            if !self.hs.attached(k, got) { m.reset_slot(h, slot)?; continue; }
            if pos > full && m.available_pages() < 1 { m.reset_slot(h, slot)?; return Ok(None); }
            let mut regions = m.state_regions_slot(slot);
            let state: usize = regions.iter().map(|r| r.1).sum();
            if state != self.snaps[0].buf.bytes { bail!("host snapshot: {state} bytes of state != {}", self.snaps[0].buf.bytes); }
            if pos > full {
                m.ensure_pages(h, slot, pos)?;
                regions.extend(m.page_regions(*m.slot_pages_snapshot(slot).get(full / PAGE_TOKENS).context("host snapshot: missing tail page")?));
            }
            let src = self.hs.get(k).buf.ptr;
            let mut off = 0;
            for (ptr, len) in regions { h.copy_auto_async(ptr, pa(src, off), len)?; off += len; }
            h.stream_sync()?;
            self.clock += 1;
            self.hs.touch(k, self.clock);
            let ms = t0.elapsed().as_secs_f64() * 1e3;
            self.hs.hits += 1; self.hs.restore_ms += ms;
            if self.hs.get(k).kind == SnapKind::End { self.cs.hit_end += 1; } else { self.cs.hit_anchor += 1; self.cs.anchor_tokens += pos as u64; }
            if self.log { println!("prompt cache: slot {slot} resumed from a host snapshot ({}), {pos} tokens in {ms:.1} ms", self.hs.get(k).kind.name()); }
            return Ok(Some(pos));
        }
        Ok(None)
    }
    /// exchange the sequences of two slots (`held`): their caches on the device and the owner of their snapshots
    fn exchange<M: PromptKv>(&mut self, m: &M, h: &Hip, a: usize, b: usize) -> Result<()> {
        let held = self.held.as_mut().context("prompt cache: no slot list")?;
        let x = self.xbuf.as_ref().context("prompt cache: no exchange buffer")?;
        // (an error must not leave a wrong list)
        let (ta, tb) = (std::mem::take(&mut held[a]), std::mem::take(&mut held[b]));
        let n = ta.len().max(tb.len());
        for ((pa_, len), (pb, _)) in m.kv_regions_slot(a, n).into_iter().zip(m.kv_regions_slot(b, n)) {
            for o in (0..len).step_by(x.bytes) {
                let (ca, cb, k) = (pa(pa_, o), pa(pb, o), x.bytes.min(len - o));
                h.d2d_async(x.ptr, ca, k)?;
                h.d2d_async(ca, cb, k)?;
                h.d2d_async(cb, x.ptr, k)?;
            }
        }
        h.sync()?;
        let held = self.held.as_mut().unwrap();
        (held[a], held[b]) = (tb, ta);
        for o in self.owner.iter_mut() { if *o == a { *o = b } else if *o == b { *o = a } }
        Ok(())
    }
    /// `prepare_slot` for slots with their own caches (`held`): the longest prefix of `prompt` that a slot or the host RAM has. From
    /// another slot, the caches are copied on the device (that slot can be active: it only appends). When no request uses the other
    /// slot, the two slots exchange their sequences, so the next turns of some conversations can come in any order. A model with a state resumes at
    /// a snapshot, a model without one at each position. The sequence that `slot` had goes to the host RAM first when it is long
    fn prepare_fixed<M: PromptKv>(&mut self, m: &M, h: &Hip, slot: usize, prompt: &[i32]) -> Result<usize> {
        let p = prompt.len();
        self.clock += 1;
        let rewind = m.state_regions_slot(slot).is_empty();
        let held = self.held.as_ref().context("prompt cache: no slot list")?;
        // (length, snapshot, slot that has the caches); on a tie the slot itself
        let dev: Option<(usize, Option<usize>, usize)> = if rewind {
            (0..held.len()).map(|j| (lcp(prompt, &held[j]).min(p - 1), None, j)).filter(|x| x.0 > 0).max_by_key(|x| (x.0, x.2 == slot))
        } else {
            (0..self.snaps.len()).filter(|&i| self.snaps[i].pos < p && self.live(m, i) && prompt[..self.snaps[i].pos] == self.snaps[i].toks[..])
                .map(|i| (self.snaps[i].pos, Some(i), self.owner[i])).max_by_key(|x| (x.0, x.2 == slot))
        };
        if let Some((_, Some(i), _)) = dev { self.snaps[i].used = self.clock; }
        let dpos = dev.map(|d| d.0).unwrap_or(0);
        let hpos = self.host.iter().filter(|e| e.toks.len() < p && prompt[..e.toks.len()] == e.toks[..]).map(|e| e.toks.len()).max()
            .filter(|&x| x > dpos + 256 && !self.snaps.is_empty());
        let dev = match dev {
            Some((pos, snap, from)) if from != slot && hpos.is_none() && self.xbuf.is_some() && self.busy.get(from) == Some(&false) => {
                self.exchange(m, h, slot, from)?;
                if self.log { println!("prompt cache: slots {slot} and {from} exchanged their sequences"); }
                Some((pos, snap, slot))
            }
            d => d,
        };
        if self.ac.on && self.host_pages_max > 0 {
            let old = (0..self.snaps.len()).filter(|&i| self.owner[i] == slot && self.live(m, i)).max_by_key(|&i| self.snaps[i].pos);
            if let Some(i) = old.filter(|&i| self.snaps[i].pos >= lcp(prompt, &self.snaps[i].toks) + self.ac.save_min) {
                self.save_snap_to_host(m, h, i, hpos.map(|x| &prompt[..x]), true)?;
            }
        }
        if let Some(hi) = hpos.and_then(|x| self.host.iter().position(|e| e.toks.len() == x && prompt[..x] == e.toks[..])) {
            let t0 = Instant::now();
            let pos = self.host[hi].toks.len();
            m.reset_slot(h, slot)?;
            m.ensure_pages(h, slot, pos)?;
            self.held.as_mut().unwrap()[slot].clear();
            let si = self.snap_slot_for(m, SnapKind::End);
            if self.live(m, si) { self.cs.evicted_live += 1; }
            let e = &self.host[hi];
            let mut regions = m.kv_regions_slot(slot, pos);
            let kvb: usize = regions.iter().map(|r| r.1).sum();
            if kvb != e.kv || e.state != self.snaps[si].buf.bytes { bail!("host entry {} + {} bytes != {kvb} + {}", e.kv, e.state, self.snaps[si].buf.bytes); }
            regions.push((self.snaps[si].buf.ptr, e.state));
            for (dp, hp, n) in self.entry_pieces(e, &regions)? { h.h2d_async(dp, hp, n)?; }
            h.stream_sync()?;
            self.snap_copy_slot(m, h, si, slot, false)?;
            self.host[hi].used = self.clock;
            let toks = prompt[..pos].to_vec();
            self.owner[si] = slot;
            self.held.as_mut().unwrap()[slot] = toks.clone();
            let s = &mut self.snaps[si];
            s.pos = pos; s.used = self.clock; s.valid = true; s.toks = toks; s.kind = SnapKind::End;
            self.cs.hit_host += 1; self.cs.host_restores += 1; self.cs.restore_ms += t0.elapsed().as_secs_f64() * 1e3;
            if self.log { println!("prompt cache: restored {pos} tokens to slot {slot} from host RAM in {:.1} ms", t0.elapsed().as_secs_f64() * 1e3); }
            return Ok(pos);
        }
        m.reset_slot(h, slot)?;
        let Some((pos, snap, from)) = dev else {
            self.held.as_mut().unwrap()[slot].clear();
            self.cs.miss += 1;
            return Ok(0);
        };
        if from != slot {
            // slot loses its old sequence before the copy (an error must not leave a wrong list)
            self.held.as_mut().unwrap()[slot].clear();
            for ((d, n), (s, _)) in m.kv_regions_slot(slot, pos).into_iter().zip(m.kv_regions_slot(from, pos)) { h.d2d_async(d, s, n)?; }
        }
        if let Some(i) = snap { self.snap_copy_slot(m, h, i, slot, false)?; }
        h.sync()?;
        self.held.as_mut().unwrap()[slot] = prompt[..pos].to_vec();
        match snap.map(|i| self.snaps[i].kind) {
            Some(k) if k != SnapKind::End => { self.cs.hit_anchor += 1; self.cs.anchor_tokens += pos as u64; }
            _ => self.cs.hit_end += 1,
        }
        if self.log && from != slot { println!("prompt cache: slot {slot} got {pos} tokens from slot {from}"); }
        Ok(pos)
    }
    pub(crate) fn cache_info<M: PromptKv>(&self, m: &M) -> Value {
        let c = &self.cs;
        let pool: Vec<Value> = (0..self.snaps.len()).filter(|&i| self.snaps[i].valid)
            .map(|i| json!({"pos": self.snaps[i].pos, "kind": self.snaps[i].kind.name(), "live": self.live(m, i)})).collect();
        json!({"anchors": self.ac.on, "anchor_head_min": self.ac.head_min, "anchor_branch_min": self.ac.branch_min, "anchor_interval": self.ac.interval,
            "anchor_save_min": self.ac.save_min, "snapshots": self.snaps.len(), "snapshot_mb": (self.snap_mb * 10.0).round() / 10.0,
            "requests": c.requests, "prompt_tokens": c.prompt_tokens, "cache_tokens": c.cache_tokens, "prefill_tokens": c.prefill_tokens,
            "reuse_rate": if c.prompt_tokens > 0 { c.cache_tokens as f64 / c.prompt_tokens as f64 } else { 0.0 },
            "hits": {"end": c.hit_end, "anchor": c.hit_anchor, "host": c.hit_host, "miss": c.miss}, "anchor_hit_tokens": c.anchor_tokens,
            "anchors_taken": {"head": c.taken[3], "branch": c.taken[2], "interval": c.taken[1]},
            "host_snapshots": {"slots": self.hs.len(), "used": self.hs.in_use(), "pinned_mb": self.hs.bytes() >> 20, "saves": self.hs.saves, "hits": self.hs.hits,
                "save_ms": self.hs.save_ms.round(), "restore_ms": self.hs.restore_ms.round()},
            "host_saves": c.host_saves, "host_restores": c.host_restores, "host_entries": self.host.len(), "host_mb": self.host_bytes() >> 20,
            "host_budget_mb": self.host_budget >> 20, "host_pinned_mb": self.hpages.len() * HPAGE >> 20, "evicted_live": c.evicted_live, "snapshot_ms": (c.snap_ms * 10.0).round() / 10.0,
            "host_save_ms": c.save_ms.round(), "host_restore_ms": c.restore_ms.round(), "pool": pool})
    }
    /// bring the device to a state that holds a prefix of `prompt` (< prompt.len()): a host-RAM entry, a live device
    /// snapshot, or an empty sequence. Returns (the reused length, the common prefix
    /// with the previous device sequence)
    pub(crate) fn prepare<M: PromptKv>(&mut self, m: &M, h: &Hip, prompt: &[i32]) -> Result<(usize, usize)> {
        let p = prompt.len();
        let l = lcp(prompt, &self.cur).min(p - 1);
        let branch_l0 = branch_lcp(
            prompt,
            self.snaps.iter().filter(|s| s.valid).map(|s| s.toks.as_slice())
                .chain(self.host.iter().map(|e| e.toks.as_slice())),
        );
        self.clock += 1;
        for i in 0..self.snaps.len() { if self.snaps[i].pos <= l && self.live(m, i) { self.snaps[i].used = self.clock; } }
        let dev = (0..self.snaps.len()).filter(|&i| self.snaps[i].pos > 0 && self.snaps[i].pos <= l && self.live(m, i)).max_by_key(|&i| self.snaps[i].pos)
            .map(|i| (i, self.snaps[i].pos));
        // no recurrent state: the caches in place are valid at every position of the common prefix, not only at a snapshot
        let rewind = !m.paged() && m.state_regions().is_empty() && l > 0;
        let dpos = if rewind { l } else { dev.map(|d| d.1).unwrap_or(0) };
        if self.ac.on {
            let tip = (0..self.snaps.len()).filter(|&i| self.live(m, i)).map(|i| self.snaps[i].pos).max().unwrap_or(0);
            if tip > l && tip - l >= self.ac.save_min { self.save_to_host(m, h, None)?; }
        }
        let hostc = self.host.iter().filter(|e| e.toks.len() < p && prompt[..e.toks.len()] == e.toks[..]).map(|e| e.toks.len()).max();
        if let Some(hpos) = hostc.filter(|&hp| hp > dpos + 256) {
            if !self.snaps.is_empty() {
                self.save_to_host(m, h, Some(&prompt[..hpos]))?;
                let t0 = Instant::now();
                if let Some(hi) = self.host.iter().position(|e| e.toks.len() == hpos && prompt[..hpos] == e.toks[..]) {
                    m.reset_all(h)?;
                    for s in self.snaps.iter_mut() { s.valid = false; }
                    m.ensure_pages(h, 0, hpos)?;
                    self.cur = prompt[..hpos].to_vec();
                    // the recurrent state through a pool slot (no allocation), which then is a valid snapshot at hpos
                    let si = self.snap_slot_for(m, SnapKind::End);
                    let e = &self.host[hi];
                    let mut regions = m.kv_regions(hpos);
                    let kvb: usize = regions.iter().map(|r| r.1).sum();
                    if kvb != e.kv || e.state != self.snaps[si].buf.bytes { bail!("host entry {} + {} bytes != {kvb} + {}", e.kv, e.state, self.snaps[si].buf.bytes); }
                    regions.push((self.snaps[si].buf.ptr, e.state));
                    // pinned pages -> device (KV in place, the state into pool slot si), then the slot into the live state
                    for (dp, hp, n) in self.entry_pieces(e, &regions)? { if m.tiered() { h.copy_auto_async(dp, hp, n)?; } else { h.h2d_async(dp, hp, n)?; } }
                    h.stream_sync()?;
                    self.snap_copy(m, h, si, false)?;
                    m.set_pos(h, hpos)?;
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
        if rewind {
            m.set_pos(h, l)?;
            self.cs.hit_end += 1;
            self.cur.truncate(l);
            return Ok((l, branch_l0));
        }
        if let Some((i, pos)) = dev {
            self.snap_copy(m, h, i, false)?;
            m.set_pos(h, pos)?;
            self.clock += 1;
            self.snaps[i].used = self.clock;
            if self.snaps[i].kind == SnapKind::End { self.cs.hit_end += 1; } else { self.cs.hit_anchor += 1; self.cs.anchor_tokens += pos as u64; }
            if self.log && self.snaps[i].kind != SnapKind::End { println!("prompt cache: resumed at a {} anchor, {pos} tokens (common prefix {l})", self.snaps[i].kind.name()); }
            self.cur.truncate(pos);
            return Ok((pos, branch_l0));
        }
        if l < 512 { self.save_to_host(m, h, None)?; }
        m.reset_all(h)?;
        for s in self.snaps.iter_mut() { s.valid = false; }
        self.cur.clear();
        self.cs.miss += 1;
        Ok((0, branch_l0))
    }
    pub(crate) fn reset_all<M: PromptKv>(&mut self, m: &M, h: &Hip) -> Result<()> { for s in self.snaps.iter_mut() { s.valid = false; } self.cur.clear(); m.reset_all(h) }
    pub(crate) fn live_shared_prefix_pages<M: PromptKv>(&self, m: &M, prompt: &[i32]) -> usize {
        let p = prompt.len();
        let best = (0..self.snaps.len())
            .filter(|&i| {
                let sp = self.snaps[i].pos;
                sp > 0 && sp < p && prompt[..sp] == self.snaps[i].toks[..] && self.live(m, i)
            })
            .map(|i| self.snaps[i].pos)
            .chain(self.hs.token_lists().filter(|t| t.len() < p && prompt[..t.len()] == **t && m.has_prefix(&t[..full_tokens(t.len())])).map(|t| t.len()))
            .max()
            .unwrap_or(0);
        // only pages an active slot holds: cached pages without a holder are already in available_pages()
        m.active_prefix_pages(&prompt[..best / PAGE_TOKENS * PAGE_TOKENS])
    }

    pub(crate) fn restore_prefix_recompute<M: PromptKv>(&mut self, m: &M, h: &Hip, slot: usize, seq: &[i32]) -> Result<usize> {
        self.clock += 1;
        let best = (0..self.snaps.len())
            .filter(|&i| {
                let sp = self.snaps[i].pos;
                sp > 0 && sp <= seq.len() && seq[..sp] == self.snaps[i].toks[..] && self.live(m, i)
            })
            .max_by_key(|&i| self.snaps[i].pos);
        let Some(i) = best else { return Ok(0); };
        let sp = self.snaps[i].pos;
        let full = (sp / PAGE_TOKENS) * PAGE_TOKENS;
        if !sp.is_multiple_of(PAGE_TOKENS) && m.available_pages() < 1 {
            return Ok(0);
        }
        if full > 0 {
            let got = m.match_prefix(h, slot, &seq[..full])?;
            if got != full {
                m.reset_slot(h, slot)?;
                return Ok(0);
            }
        }
        if !sp.is_multiple_of(PAGE_TOKENS) {
            m.ensure_pages(h, slot, sp)?;
            let tail_pg = *m.slot_pages_snapshot(slot).get(sp / PAGE_TOKENS).context("recompute snap missing tail page")?;
            let tb = self.snaps[i].tail_kv.as_ref().context("missing snapshot tail buffer")?.ptr;
            m.copy_page_buf(h, tail_pg, tb, false)?;
        }
        self.snap_copy_slot(m, h, i, slot, false)?;
        self.snaps[i].used = self.clock;
        Ok(sp)
    }

}

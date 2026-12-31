//! Tiered page placement of `KvPool` (`--kv-cold-tokens`): ids `0..hot` are VRAM pages, `hot..num_pages` pinned host pages.
//! CPU only: every call returns a `TierPlan`; the caller must run its `moves` in order, before it writes any added page.
//!
//! Invariants
//! * the last `slot_area` hot ids are lent to normal pages until an ACTIVE slot holds a cold page (`reserved`); idle cold
//!   pages alone never take them. They stay reserved between the turns (the copies in them stay useful) until a slot without
//!   cold pages needs the room. `total` and `available` always leave them out, so a later reservation cannot overcommit.
//! * at most `num_pages - slot_area` pages are active, so each active page always has a place.
//! * a full page is never written again, so an idle VRAM page and its RAM copy (`copy`) stay equal until the VRAM page is
//!   given up. A copy is owned by its VRAM page: it is neither free nor cached, and it is given back whenever a cold page is
//!   needed (`free_cold`), so copies never cost a conversation its place.
//! * the first `head_keep` and last `tail_keep` pages of an active slot are never demoted: a cold page is not written again.
use super::*;
use std::cmp::Reverse;

/// `--kv-cold-tokens`, `--kv-cold-slots`, `--kv-cold-group`; set once before the model is built. tokens == 0: off
#[derive(Clone, Copy, Debug, Default)]
pub struct ColdCfg { pub tokens: usize, pub slots: usize, pub group: usize }
static CFG: std::sync::OnceLock<ColdCfg> = std::sync::OnceLock::new();
pub fn set_cfg(c: ColdCfg) { let _ = CFG.set(c); }
pub fn cfg() -> ColdCfg { CFG.get().copied().unwrap_or_default() }

use std::collections::HashSet;

const DEMOTE_BATCH: usize = 32;
const NONE: u32 = u32::MAX;

#[derive(Clone, Debug)]
pub(super) struct Tier {
    pub(super) hot: usize,
    pub(super) slot_area: usize,
    /// newest pages of a conversation that stay hot as long as possible
    pub(super) keep_new: usize,
    pub(super) head_keep: usize,
    pub(super) tail_keep: usize,
    pub(super) reserved: bool,
    /// an active slot holds a cold page (then `reserved` holds too)
    pub(super) cold_active: bool,
    pub(super) cold_free: Vec<u32>,
    /// per VRAM page: a cold page with the same content (`NONE`: no copy). Such a VRAM page goes cold without a transfer.
    pub(super) copy: Vec<u32>,
    pub(super) n_copies: usize,
    pub(super) logical: Vec<u32>,
    /// (time stamp, time) of the last releases, and how long a conversation is idle before active cold pages may displace it
    pub(super) released: Vec<(u64, std::time::Instant)>,
    pub(super) stale: std::time::Duration,
}

/// What the device must do after a pool call: copy `moves` (src page, dst page) in this order, then upload the page-table
/// entries `dirty` (slot, logical page) and forget cached VRAM copies of the cold ids `cold_new`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct TierPlan {
    pub added: std::ops::Range<usize>,
    pub moves: Vec<(u32, u32)>,
    pub dirty: Vec<(usize, usize)>,
    pub cold_new: Vec<u32>,
    /// the slot area was just taken: its copies are stale
    pub reset_slots: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TierStats { pub hot_free: usize, pub cold_free: usize, pub active_cold: usize, pub idle_cold: usize, pub copies: usize, pub reserved: bool }

/// Splits `moves` into steps whose copies do not touch each other's pages, so that one kernel can run a step in any order. A
/// move goes into the first step after every earlier move that wrote one of its pages or read its target.
pub fn independent_steps(moves: &[(u32, u32)]) -> Vec<Vec<(u32, u32)>> {
    let (mut read, mut written): (HashMap<u32, usize>, HashMap<u32, usize>) = (HashMap::new(), HashMap::new());
    let mut steps: Vec<Vec<(u32, u32)>> = vec![];
    for &(s, d) in moves {
        let k = [written.get(&s), written.get(&d), read.get(&d)].into_iter().flatten().map(|&x| x + 1).max().unwrap_or(0);
        if k == steps.len() { steps.push(vec![]); }
        steps[k].push((s, d));
        let r = read.entry(s).or_insert(k);
        *r = (*r).max(k);
        written.insert(d, k);
    }
    steps
}

impl KvPool {
    pub fn new_tiered(hot: usize, cold: usize, slot_area: usize, max_pages_per_slot: usize, max_slots: usize) -> Result<Self> {
        let mut p = Self::new_tiered_keep(hot, cold, slot_area, max_pages_per_slot, max_slots, 512, 33, 4)?;
        let env = |n: &str| std::env::var(n).ok().and_then(|v| v.parse::<u64>().ok());
        if let Some(s) = env("XTX_Q4_COLD_STALE") { p.tm().stale = std::time::Duration::from_secs(s); }
        Ok(p)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn new_tiered_keep(hot: usize, cold: usize, slot_area: usize, max_pages_per_slot: usize, max_slots: usize,
                                  keep_new: usize, head_keep: usize, tail_keep: usize) -> Result<Self> {
        if cold == 0 { bail!("KvPool: a tiered pool needs cold pages"); }
        if cold < slot_area { bail!("KvPool: {cold} cold pages < {slot_area} pages of the slot area"); }
        // half of the usable hot pages can be pinned (protected, or added by the current call); the rest must be movable
        let pinned = max_slots * (head_keep + tail_keep);
        if hot < slot_area + 2 * pinned.max(1) { bail!("KvPool: {hot} hot pages are too few (slot area {slot_area}, protected {pinned})"); }
        let mut p = KvPool::new(hot + cold, max_pages_per_slot, max_slots, false);
        p.free_pages = (0..hot as u32).rev().collect();
        p.tier = Some(Tier {
            hot, slot_area, keep_new: keep_new.min((hot - slot_area) / 4).max(tail_keep).max(1), head_keep, tail_keep, reserved: false, cold_active: false,
            cold_free: (hot as u32..(hot + cold) as u32).rev().collect(), copy: vec![NONE; hot], n_copies: 0, logical: vec![0; hot + cold], released: vec![], stale: std::time::Duration::from_secs(60),
        });
        Ok(p)
    }

    fn t(&self) -> &Tier { self.tier.as_ref().expect("tiered pool") }
    fn tm(&mut self) -> &mut Tier { self.tier.as_mut().expect("tiered pool") }
    fn is_cold(&self, pg: u32) -> bool { pg as usize >= self.t().hot }
    fn idle(&self, p: usize) -> bool { self.refcnt[p] == 0 && self.page_hash[p].is_some() }
    fn active_total(&self) -> usize { self.refcnt.iter().filter(|&&r| r > 0).count() }

    /// an active slot holds a cold page: the graphs need the promote step
    pub fn cold_active(&self) -> bool { self.tier.as_ref().is_some_and(|t| t.cold_active) }

    pub(super) fn tier_total(&self) -> usize { self.num_pages - self.t().slot_area }
    pub(super) fn tier_available(&self) -> usize { self.tier_total().saturating_sub(self.active_total()) }
    /// pages that can be handed out without losing a cached one
    pub(super) fn tier_free(&self) -> usize {
        let t = self.t();
        (self.free_pages.len() + t.cold_free.len() + t.n_copies).saturating_sub(if t.reserved { 0 } else { t.slot_area })
    }

    pub fn tier_stats(&self) -> TierStats {
        let hot = self.t().hot;
        TierStats {
            hot_free: self.free_pages.len(), cold_free: self.t().cold_free.len(), reserved: self.t().reserved, copies: self.t().n_copies,
            active_cold: (hot..self.num_pages).filter(|&p| self.refcnt[p] > 0).count(),
            idle_cold: (hot..self.num_pages).filter(|&p| self.idle(p)).count(),
        }
    }

    pub(super) fn tier_put_free(&mut self, pg: u32) {
        if self.is_cold(pg) { self.tm().cold_free.push(pg); return; }
        self.drop_copy(pg as usize);
        self.free_pages.push(pg);
    }

    /// the RAM copy of VRAM page `p`, which then no longer belongs to it
    fn take_copy(&mut self, p: usize) -> Option<u32> {
        let t = self.tm();
        let c = std::mem::replace(t.copy.get_mut(p)?, NONE);
        if c == NONE { return None; }
        t.n_copies -= 1;
        Some(c)
    }
    fn set_copy(&mut self, p: usize, c: u32) {
        let t = self.tm();
        debug_assert!(t.copy[p] == NONE && c as usize >= t.hot);
        t.copy[p] = c;
        t.n_copies += 1;
    }
    fn drop_copy(&mut self, p: usize) { if let Some(c) = self.take_copy(p) { self.tm().cold_free.push(c); } }

    /// A cold page that costs no cached one: a free page, else the copy of a VRAM page. The copies of active and of recently
    /// used pages go first: those pages are the last to leave VRAM.
    fn free_cold(&mut self) -> Option<u32> {
        if self.t().cold_free.is_empty() && self.t().n_copies > 0 {
            let mut v: Vec<(bool, u64, u32, usize)> = (0..self.t().hot).filter(|&p| self.t().copy[p] != NONE)
                .map(|p| (self.refcnt[p] > 0, self.page_last_used[p], self.t().logical[p], p)).collect();
            v.sort_unstable_by_key(|&x| Reverse(x));
            v.truncate(DEMOTE_BATCH);
            for (.., p) in v { self.drop_copy(p); }
        }
        self.tm().cold_free.pop()
    }

    fn drop_cached(&mut self, p: usize) {
        if let Some(h) = self.page_hash[p].take() { self.prefix_cache.remove(&h); }
        self.page_last_used[p] = 0;
        self.drop_copy(p);
    }

    /// The text of block `h` was computed again: the older cached copy keeps the entry (its numbers can differ in the last
    /// bits, so replacing it would change later answers), but it is as recent as the new conversation now.
    pub(super) fn touch_older_copy(&mut self, h: u64) {
        if let Some(&old) = self.prefix_cache.get(&h) {
            if self.refcnt[old as usize] == 0 { self.page_last_used[old as usize] = self.clock; }
        }
    }

    /// Drop the cached idle page `p`. An active slot that computed the same block itself passes its page on to the prefix
    /// cache, so that its conversation can still be resumed.
    fn evict(&mut self, p: usize) {
        let (l, h) = (self.t().logical[p] as usize, self.page_hash[p]);
        self.drop_cached(p);
        let Some(h) = h else { return };
        let heir = self.slots.iter().filter(|s| s.hashes.get(l) == Some(&Some(h))).map(|s| s.block_table[l]).find(|&g| self.page_hash[g as usize].is_none());
        if let Some(g) = heir { self.page_hash[g as usize] = Some(h); self.prefix_cache.insert(h, g); }
    }

    /// an active slot computed the block of the idle page `p` again: its own page can take the cache entry, nothing is lost
    fn redundant(&self, p: usize) -> bool {
        let l = self.t().logical[p] as usize;
        self.page_hash[p].is_some() && self.slots.iter().any(|s| s.hashes.get(l) == Some(&self.page_hash[p]))
    }

    /// Eviction order: redundant pages, then the least recently used conversation, and in it the newest page first (the prefix
    /// before it stays usable).
    fn evict_key(&self, p: usize) -> (bool, u64, Reverse<u32>) { (!self.redundant(p), self.page_last_used[p], Reverse(self.t().logical[p])) }

    fn oldest_idle_cold(&self) -> Option<usize> {
        (self.t().hot..self.num_pages).filter(|&p| self.idle(p)).min_by_key(|&p| self.evict_key(p))
    }

    /// a cold page: a free one or a copy, else an evicted idle one
    fn take_cold(&mut self) -> Option<u32> {
        if let Some(pg) = self.free_cold() { return Some(pg); }
        let p = self.oldest_idle_cold()?;
        self.evict(p);
        Some(p as u32)
    }

    /// Free one VRAM page for the idle VRAM page `p` and return it. While a RAM page costs nothing, `p` moves there. After that the
    /// idle page that is needed least leaves the pool, in VRAM or in RAM: a page that stays never costs a more recent one.
    fn vacate(&mut self, p: usize, plan: &mut TierPlan) -> u32 {
        if self.leave_for_copy(p as u32, plan) { return p as u32; }
        let d = match self.free_cold() {
            Some(d) => d,
            None => {
                let v = (0..self.num_pages).filter(|&v| self.idle(v)).min_by_key(|&v| self.evict_key(v)).unwrap_or(p);
                self.evict(v);
                if !self.is_cold(v as u32) { return v as u32; }
                v as u32
            }
        };
        self.move_page(p as u32, d, plan);
        p as u32
    }

    /// Move page `src` with its references, hash and prefix entry to `dst`. A VRAM `src` is then unowned and the caller places
    /// it; a cold `src` stays as the copy of its new VRAM page.
    fn move_page(&mut self, src: u32, dst: u32, plan: &mut TierPlan) {
        match (self.is_cold(src), self.is_cold(dst)) {
            (true, false) => self.set_copy(dst as usize, src),
            (false, false) => if let Some(c) = self.take_copy(src as usize) { self.set_copy(dst as usize, c); },
            _ => debug_assert!(self.is_cold(src) || self.t().copy[src as usize] == NONE, "a page with a copy needs no transfer"),
        }
        self.relabel(src, dst, plan);
        plan.moves.push((src, dst));
        if self.is_cold(dst) { plan.cold_new.push(dst); }
    }

    /// Page `p` leaves VRAM for its copy, without a transfer (true), if it has one. The caller places `p`.
    fn leave_for_copy(&mut self, p: u32, plan: &mut TierPlan) -> bool {
        let Some(c) = self.take_copy(p as usize) else { return false };
        self.relabel(p, c, plan);
        true
    }

    /// `dst` takes over the references, hash and prefix entry of `src`; both hold (or will hold) the same content
    fn relabel(&mut self, src: u32, dst: u32, plan: &mut TierPlan) {
        let (s, d) = (src as usize, dst as usize);
        debug_assert!(self.refcnt[d] == 0 && self.page_hash[d].is_none());
        let l = self.t().logical[s];
        self.tm().logical[d] = l;
        self.refcnt[d] = std::mem::take(&mut self.refcnt[s]);
        self.page_last_used[d] = std::mem::take(&mut self.page_last_used[s]);
        self.page_hash[d] = self.page_hash[s].take();
        if let Some(h) = self.page_hash[d] { self.prefix_cache.insert(h, dst); }
        if self.refcnt[d] > 0 {
            // a shared page is part of a common prefix: same logical index in every slot
            for (si, sp) in self.slots.iter_mut().enumerate() {
                if sp.block_table.get(l as usize) == Some(&src) { sp.block_table[l as usize] = dst; plan.dirty.push((si, l as usize)); }
            }
        }
    }

    /// time stamp of a release -> newest logical page of the idle pages with it
    fn newest_idle(&self) -> HashMap<u64, u32> {
        let mut newest: HashMap<u64, u32> = HashMap::new();
        for p in (0..self.num_pages).filter(|&p| self.idle(p)) {
            let e = newest.entry(self.page_last_used[p]).or_insert(0);
            *e = (*e).max(self.t().logical[p]);
        }
        newest
    }

    /// Free up to `DEMOTE_BATCH` hot pages held by idle conversations. Order: least recently used first, by logical age; the
    /// newest `keep_new` pages of each conversation go last (pages released together share one time stamp).
    /// Only pages last used before `limit`.
    fn free_idle_hot(&mut self, limit: u64, plan: &mut TierPlan) -> bool {
        let newest = self.newest_idle();
        let keep = self.t().keep_new as u32;
        let mut v: Vec<(bool, u64, u32, usize)> = (0..self.t().hot).filter(|&p| self.idle(p) && self.page_last_used[p] < limit).map(|p| {
            let (u, l) = (self.page_last_used[p], self.t().logical[p]);
            (l + keep > newest[&u], u, l, p)
        }).collect();
        v.sort_unstable();
        v.truncate(DEMOTE_BATCH);
        for &(_, _, _, p) in &v {
            // an earlier step can have evicted it
            if !self.idle(p) { continue; }
            let g = self.vacate(p, plan);
            self.free_pages.push(g);
        }
        !v.is_empty()
    }

    /// pages an active slot must keep in VRAM
    fn protected(&self) -> HashSet<u32> {
        let (a, b) = (self.t().head_keep, self.t().tail_keep);
        self.slots.iter().flat_map(|s| {
            let n = s.block_table.len();
            s.block_table.iter().enumerate().filter(move |&(i, _)| i < a || i + b >= n).map(|(_, &pg)| pg)
        }).collect()
    }

    /// Demote the oldest movable pages of the slot with the most hot pages.
    fn demote_active(&mut self, plan: &mut TierPlan) -> bool {
        let prot = self.protected();
        let movable = |s: &SlotPages| -> Vec<u32> { s.block_table.iter().copied().filter(|pg| !self.is_cold(*pg) && !prot.contains(pg)).collect() };
        let Some(v) = self.slots.iter().map(movable).max_by_key(|v| v.len()) else { return false };
        let mut any = false;
        for pg in v.into_iter().take(DEMOTE_BATCH) {
            if !self.leave_for_copy(pg, plan) {
                let Some(d) = self.take_cold() else { break };
                self.move_page(pg, d, plan);
            }
            self.free_pages.push(pg);
            any = true;
        }
        any
    }

    /// a hot page; `demote`: may push pages of active slots to the cold tier (needs the reservation)
    fn take_hot(&mut self, demote: bool, plan: &mut TierPlan) -> Option<u32> {
        loop {
            if let Some(pg) = self.free_pages.pop() { return Some(pg); }
            if self.free_idle_hot(u64::MAX, plan) { continue; }
            if !demote || !self.demote_active(plan) { return None; }
        }
    }

    /// Take the slot area back from normal pages. Needs `active <= tier_total()`.
    fn reserve(&mut self, plan: &mut TierPlan) -> Result<()> {
        if self.t().reserved { return Ok(()); }
        let (lo, hi) = (self.t().hot - self.t().slot_area, self.t().hot);
        self.tm().reserved = true;
        plan.reset_slots = true;
        self.free_pages.retain(|&p| (p as usize) < lo);
        // idle pages first: the active ones may need the room
        for p in lo..hi {
            while self.idle(p) {
                let g = self.vacate(p, plan);
                if (g as usize) < lo { self.move_page(p as u32, g, plan); }
            }
        }
        for p in lo..hi {
            if self.refcnt[p] == 0 { continue; }
            let d = self.take_hot_outside(lo, plan).context("KvPool: no room to clear the slot area")?;
            // the demotion above may have moved p itself
            if self.refcnt[p] == 0 { self.free_pages.push(d); continue; }
            self.move_page(p as u32, d, plan);
        }
        // a batch of `demote_active` can include pages of the area
        self.free_pages.retain(|&p| (p as usize) < lo);
        debug_assert!((lo..hi).all(|p| self.refcnt[p] == 0 && self.page_hash[p].is_none()));
        Ok(())
    }

    /// `take_hot` while the slot area is being cleared: pages of the area that a demotion freed must not come back
    fn take_hot_outside(&mut self, lo: usize, plan: &mut TierPlan) -> Option<u32> {
        loop {
            let pg = self.take_hot(true, plan)?;
            if (pg as usize) < lo { return Some(pg); }
        }
    }

    pub(super) fn note_release(&mut self, stamp: u64) {
        let r = &mut self.tm().released;
        if r.len() == 256 { r.remove(0); }
        r.push((stamp, std::time::Instant::now()));
    }

    /// Refresh `cold_active` after references changed.
    pub(super) fn tier_note(&mut self) {
        let a = (self.t().hot..self.num_pages).any(|p| self.refcnt[p] > 0);
        debug_assert!(!a || self.t().reserved);
        self.tm().cold_active = a;
    }

    /// Give the slot area back; only while no active slot holds a cold page.
    fn maybe_unreserve(&mut self) {
        self.tier_note();
        let (hot, area) = (self.t().hot, self.t().slot_area);
        if !self.t().reserved || self.t().cold_active { return; }
        self.tm().reserved = false;
        // at the bottom of the stack: used last
        self.free_pages.splice(0..0, ((hot - area) as u32..hot as u32).rev());
    }

    /// Tiered `ensure_slot_pages`: the newest `keep_new` added pages go to VRAM (older pages make room), the pages before
    /// them only where VRAM is free or idle, else straight to the cold tier.
    pub fn ensure_slot_pages_tiered(&mut self, slot: usize, up_to_tokens: usize) -> Result<TierPlan> {
        if slot >= self.slots.len() { bail!("KvPool: slot {slot} >= {}", self.slots.len()); }
        let need = up_to_tokens.div_ceil(PAGE_TOKENS);
        if need > self.max_pages_per_slot { bail!("KvPool: need {need} pages ({up_to_tokens} tokens) > max_pages_per_slot {}", self.max_pages_per_slot); }
        let old = self.slots[slot].block_table.len();
        let mut plan = TierPlan { added: old..old.max(need), ..Default::default() };
        if need <= old { return Ok(plan); }
        let count = need - old;
        if count > self.tier_available() {
            bail!("KvPool: out of physical KV pages ({} total, {} available, need {count} more)", self.tier_total(), self.tier_available());
        }
        if count > self.free_pages.len() { self.maybe_unreserve(); }
        let idle_hot = (0..self.t().hot).filter(|&p| self.idle(p)).count();
        if count > self.free_pages.len() + idle_hot { self.reserve(&mut plan)?; }
        let reserved = self.t().reserved;
        let first_new = need - count.min(self.t().keep_new);
        let mut got = vec![0u32; count];
        for l in (old..need).rev() {
            let pg = match self.take_hot(reserved && l >= first_new, &mut plan) {
                Some(p) => p,
                None if reserved => {
                    let c = self.take_cold().context("KvPool: page accounting (no cold page)")?;
                    plan.cold_new.push(c);
                    c
                }
                None => bail!("KvPool: page accounting (no hot page)"),
            };
            got[l - old] = pg;
        }
        self.clock += 1;
        for (l, pg) in (old..need).zip(got) {
            let p = pg as usize;
            self.refcnt[p] = 1;
            self.page_last_used[p] = self.clock;
            self.tm().logical[p] = l as u32;
            self.slots[slot].block_table.push(pg);
            self.slots[slot].hashes.push(None);
        }
        self.tier_note();
        Ok(plan)
    }

    /// Tiered `match_prefix`: attaches cached pages of both tiers. Stops early when the active pages would exceed the pool.
    /// When an attached page is cold, either all of them return to VRAM or the slot area is cleared. Returns the matched tokens.
    pub fn match_prefix_tiered(&mut self, slot: usize, tokens: &[i32]) -> Result<(usize, TierPlan)> {
        let mut plan = TierPlan::default();
        if slot >= self.slots.len() || !self.slots[slot].block_table.is_empty() { return Ok((0, plan)); }
        let mut room = self.tier_available();
        let n_full = (tokens.len() / PAGE_TOKENS).min(self.max_pages_per_slot);
        let mut h: u64 = 14695981039346656037;
        for b in 0..n_full {
            h = fnv_block(h, &tokens[b * PAGE_TOKENS..(b + 1) * PAGE_TOKENS]);
            let Some(&pg) = self.prefix_cache.get(&h) else { break };
            let p = pg as usize;
            if self.refcnt[p] == 0 {
                if room == 0 { break; }
                room -= 1;
            }
            self.refcnt[p] += 1;
            self.clock += 1;
            self.page_last_used[p] = self.clock;
            self.slots[slot].block_table.push(pg);
            self.slots[slot].hashes.push(Some(h));
        }
        let n = self.slots[slot].block_table.len();
        plan.added = 0..n;
        if self.slots[slot].block_table.iter().any(|&pg| self.is_cold(pg)) && !self.page_in_all(&mut plan)? { self.reserve(&mut plan)?; }
        self.tier_note();
        Ok((n * PAGE_TOKENS, plan))
    }

    /// Bring cold pages among the newest `keep_new` (and the protected tail) of `slot` back to VRAM, newest first. Only free
    /// and idle hot pages are used, except for the last `tail_keep` pages, which a following write needs hot.
    pub fn page_in_tail(&mut self, slot: usize) -> Result<TierPlan> {
        let mut plan = TierPlan::default();
        let n = self.slots.get(slot).map(|s| s.block_table.len()).unwrap_or(0);
        plan.added = n..n;
        for l in (n.saturating_sub(self.t().keep_new)..n).rev() {
            let must = l + self.t().tail_keep >= n;
            if !self.is_cold(self.slots[slot].block_table[l]) { continue; }
            let Some(d) = self.take_hot(must, &mut plan) else { break };
            let src = self.slots[slot].block_table[l];
            self.move_page(src, d, &mut plan);
        }
        self.tier_note();
        Ok(plan)
    }

    /// When every active page fits in VRAM, bring the cold ones back and end the reservation (true): a warm server then runs a set of
    /// conversations that fits like a fresh one. Displaces only conversations that are idle for `stale` (60 s), so
    /// conversations that take turns do not push each other out.
    fn page_in_all(&mut self, plan: &mut TierPlan) -> Result<bool> {
        const MOST: usize = 1024;
        let hot = self.t().hot;
        let need = (hot..self.num_pages).filter(|&p| self.refcnt[p] > 0).count();
        if need == 0 || need > MOST { return Ok(false); }
        let limit = self.t().released.iter().filter(|x| x.1.elapsed() >= self.t().stale).map(|x| x.0 + 1).max().unwrap_or(0);
        let displaceable = (0..hot).filter(|&p| self.idle(p) && self.page_last_used[p] < limit).count();
        let area = if self.t().reserved { self.t().slot_area } else { 0 };
        // leave room for the next prompt chunk
        if need + 64.min(hot / 8) > self.free_pages.len() + area + displaceable { return Ok(false); }
        if area > 0 {
            self.tm().reserved = false;
            self.free_pages.splice(0..0, ((hot - area) as u32..hot as u32).rev());
        }
        for p in hot..self.num_pages {
            if self.refcnt[p] == 0 { continue; }
            let d = loop {
                if let Some(d) = self.free_pages.pop() { break d; }
                if !self.free_idle_hot(limit, plan) { bail!("KvPool: page accounting (page in)"); }
            };
            self.move_page(p as u32, d, plan);
        }
        Ok(true)
    }

    /// Copy up to `max` idle VRAM pages to free cold pages, for a server without work: a later request then takes their place
    /// without waiting for the transfer. The pages that would leave first come first. Uses free cold pages only.
    pub fn copy_idle(&mut self, max: usize) -> TierPlan {
        let mut plan = TierPlan::default();
        let n = max.min(self.t().cold_free.len());
        if n == 0 || (0..self.t().hot).all(|p| !self.idle(p) || self.t().copy[p] != NONE) { return plan; }
        let newest = self.newest_idle();
        let (keep, area) = (self.t().keep_new as u32, if self.t().reserved { self.t().hot } else { self.t().hot - self.t().slot_area });
        let mut v: Vec<(bool, bool, u64, u32, usize)> = (0..self.t().hot).filter(|&p| self.idle(p) && self.t().copy[p] == NONE).map(|p| {
            let (u, l) = (self.page_last_used[p], self.t().logical[p]);
            (p < area, l + keep > newest[&u], u, l, p)
        }).collect();
        v.sort_unstable();
        for (.., p) in v.into_iter().take(n) {
            let Some(c) = self.tm().cold_free.pop() else { break };
            self.set_copy(p, c);
            plan.moves.push((p as u32, c));
            plan.cold_new.push(c);
        }
        plan
    }
}

#[cfg(test)]
mod tests;

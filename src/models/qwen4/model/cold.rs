//! Tiered K/V of the paged pool: the configuration, the promote step in front of the sparse attention, and the device side of a
//! `TierPlan` (page copies, page-table upload, stale slot copies). See kernels/models/qwen4/cold.hip.
use super::*;
pub use crate::core::kvpool::tier::cfg;
use crate::core::kvpool::tier::ColdCfg;
use crate::core::kvpool::{independent_steps, KvPool, TierPlan, PAGE_TOKENS};

/// most pages of the K/V tiers: `q4b_sel_union2` tracks 131072 pools
pub const TIER_MAX_TOKENS: usize = 524_288;
/// the tiers are mapped in units of 2 MiB of q8_0 values (4 MiB of f16 values)
pub const TIER_UNIT: usize = 8192;
/// most page copies of one launch (about 65 ms over the link)
const MOVE_BATCH: usize = 256;

pub struct Cold {
    _m: Module, mark: Kernel, claim: Kernel, copy: Kernel, rewrite: Kernel, forget: Kernel, mv: Kernel,
    map: DevBuf, tag: DevBuf, stamp: DevBuf, miss: DevBuf, dst: DevBuf, st: DevBuf, list: DevBuf, mvl: DevBuf,
    layers: usize, hot_pools: usize, cpools: usize, slots: usize, pub group: usize,
    promote: bool, promote_pf: bool, capture: Cell<bool>, age: i32, base: Cell<(u64, u64, u64)>,
    /// pages copied while the server had no work, per step (`XTX_Q4_COLD_IDLE`, 0 = off)
    idle_batch: usize,
    pub moved_pages: Cell<u64>, pub idle_pages: Cell<u64>,
}

impl Cold {
    pub fn new(h: &Hip, layers: usize, hot_pages: usize, cold_pages: usize, c: ColdCfg) -> Result<Self> {
        let m = h.load_module(&std::fs::read("kernels/cold.hsaco").context("kernels/cold.hsaco")?)?;
        let kk = |n: &str| h.kernel(&m, n);
        let (cpools, slots) = (cold_pages * 16, c.slots);
        let on = |n: &str| std::env::var(n).map(|v| v != "0").unwrap_or(true);
        let s = Cold {
            mark: kk("q4c_mark")?, claim: kk("q4c_claim")?, copy: kk("q4c_copy")?, rewrite: kk("q4c_rewrite")?, forget: kk("q4c_forget")?, mv: kk("q4c_move")?, _m: m,
            map: h.alloc(layers * cpools * 4)?, tag: h.alloc(layers * slots * 4)?, stamp: h.alloc(layers * slots * 4)?,
            miss: h.alloc(cpools * 4)?, dst: h.alloc(slots * 4)?, st: h.alloc(layers * 32)?, list: h.alloc(cold_pages * 4)?, mvl: h.alloc(MOVE_BATCH * 8)?,
            layers, hot_pools: hot_pages * 16, cpools, slots, group: c.group,
            promote: on("XTX_Q4_PROMOTE"), promote_pf: on("XTX_Q4_PROMOTE_PF"), moved_pages: Cell::new(0), idle_pages: Cell::new(0), capture: Cell::new(false),
            age: std::env::var("XTX_Q4_COLD_AGE").ok().and_then(|v| v.parse().ok()).unwrap_or(0), base: Cell::new((0, 0, 0)),
            idle_batch: std::env::var("XTX_Q4_COLD_IDLE").ok().and_then(|v| v.parse().ok()).unwrap_or(32),
        };
        h.memset(&s.st, 0)?;
        s.clear(h)?;
        Ok(s)
    }
    /// forget every slot copy; the counters go on
    fn clear(&self, h: &Hip) -> Result<()> {
        self.base.set(self.counters(h)?);
        h.memset(&self.map, 0xff)?; h.memset(&self.tag, 0xff)?; h.memset(&self.stamp, 0xff)?;
        h.memset(&self.st, 0)
    }
    /// (pools copied, pools read in place, most misses of one round) over all layers
    pub fn counters(&self, h: &Hip) -> Result<(u64, u64, u64)> {
        let mut b = vec![0u8; self.layers * 32];
        h.sync()?;
        h.d2h_ptr(&mut b, self.st.ptr)?;
        let g = |l: usize, i: usize| u32::from_le_bytes(b[l * 32 + i * 4..l * 32 + i * 4 + 4].try_into().unwrap()) as u64;
        Ok((0..self.layers).fold(self.base.get(), |a, l| (a.0 + g(l, 4), a.1 + g(l, 5), a.2.max(g(l, 6)))))
    }
}

impl Q4<'_> {
    /// an active slot holds a cold page: launches need the promote step (part of every graph key)
    pub fn cold_on(&self) -> bool { self.cold.as_ref().is_some_and(|c| c.capture.get()) || self.cold.is_some() && self.paged.as_ref().is_some_and(|pg| pg.pool.borrow().cold_active()) }
    /// Runs a graph warm-up a second time for the cold variants (nothing is launched), so that no graph is captured, and no
    /// VRAM taken for it, when the first page goes cold under load.
    pub fn cold_graphs(&self, warmup: impl FnOnce() -> Result<usize>) -> Result<usize> {
        let Some(c) = &self.cold else { return Ok(0) };
        c.capture.set(true);
        let n = warmup();
        c.capture.set(false);
        n
    }
    /// graph key component `n` with the cold flag
    pub(crate) fn gk(&self, n: usize) -> usize { n + if self.cold_on() { 1 << 16 } else { 0 } }

    /// Replace the cold pools in the `rows` lists at `sel` by VRAM copies. `kcl` / `vcl`: the caches of attention layer `kvl`.
    pub(crate) fn promote(&self, h: &Hip, sel: *mut c_void, rows: usize, kvl: usize, kcl: *mut c_void, vcl: *mut c_void, prefill: bool) -> Result<()> {
        if !self.cold_on() { return Ok(()); }
        let c = self.cold.as_ref().unwrap();
        if !(if prefill { c.promote_pf } else { c.promote }) { return Ok(()); }
        let _o = prof::op(|| Op::new("kv_promote").lt("qsa").tok(rows));
        let (map, tag, stamp, st) = (p(c.map.ptr, kvl * c.cpools * 4), p(c.tag.ptr, kvl * c.slots * 4), p(c.stamp.ptr, kvl * c.slots * 4), p(c.st.ptr, kvl * 32));
        let (hp, base) = (c.hot_pools as i32, (c.hot_pools - c.slots) as i32);
        let (r, stride) = (rows as u32, QSA_SEL_ROW as i32);
        self.run(h, &c.mark, (r, 1, 1), 256, &mut Args::new().ptr(sel).i32(stride).i32(rows as i32).i32(hp).ptr(map).ptr(stamp).buf(&c.miss).ptr(st))?;
        self.run(h, &c.claim, (1, 1, 1), 256, &mut Args::new().i32(c.slots as i32).i32(c.age).ptr(map).ptr(tag).ptr(stamp).buf(&c.miss).buf(&c.dst).ptr(st))?;
        self.run(h, &c.copy, (256, 1, 1), 256, &mut Args::new().ptr(kcl).ptr(vcl).i64(self.kv.hsk(self.kv_ctx) as i64).i64(self.kv.hsv(self.kv_ctx) as i64)
            .i64(self.kv_ctx as i64).i32(self.kv.kq8 as i32).i32(self.kv.vq8 as i32).i32(hp).i32(base).buf(&c.miss).buf(&c.dst).ptr(st))?;
        self.run(h, &c.rewrite, (r, 1, 1), 256, &mut Args::new().ptr(sel).i32(stride).i32(rows as i32).i32(hp).i32(base).ptr(map))
    }

    /// Run page copies with the result of the list order: steps of independent moves, each one launch or more. All launches
    /// share the list buffer, so each waits for the one before. A kernel instead of memcpy calls: a page has 99 regions, and
    /// scattered pages cost more in calls than in transfer (0.8 against 0.25 ms per page).
    fn move_pages(&self, h: &Hip, moves: &[(u32, u32)]) -> Result<()> {
        let (c, b) = (self.cold.as_ref().unwrap(), &self.b);
        for step in independent_steps(moves) {
            for v in step.chunks(MOVE_BATCH) {
                h.sync()?;
                h.h2d(&c.mvl, &v.iter().flat_map(|m| [m.0.to_le_bytes(), m.1.to_le_bytes()].concat()).collect::<Vec<u8>>())?;
                h.run(&c.mv, (v.len() as u32, c.layers as u32, 1), 256, &mut Args::new().buf(&b.kc).buf(&b.vc).buf(&b.idxp)
                    .i64(self.kv.hsk(self.kv_ctx) as i64).i64(self.kv.hsv(self.kv_ctx) as i64).i64(self.kv_ctx as i64).i32(self.kv.kq8 as i32).i32(self.kv.vq8 as i32).buf(&c.mvl))?;
            }
        }
        c.moved_pages.set(c.moved_pages.get() + moves.len() as u64);
        Ok(())
    }

    /// The device side of a pool call, in stream order: page copies, slot copies that became stale, page-table entries.
    pub(crate) fn apply_plan(&self, h: &Hip, slot: usize, pl: &TierPlan) -> Result<()> {
        let (pg, c) = (self.paged.as_ref().unwrap(), self.cold.as_ref().unwrap());
        if !pl.moves.is_empty() || !pl.cold_new.is_empty() || !pl.dirty.is_empty() || pl.reset_slots {
            // pending launches read the old pages, and pending uploads the staging copy of the page table
            h.sync()?;
            self.move_pages(h, &pl.moves)?;
            if pl.reset_slots { h.sync()?; c.clear(h)?; }
            else if !pl.cold_new.is_empty() {
                let hot = (c.hot_pools / 16) as u32;
                let mut v: Vec<u32> = pl.cold_new.iter().map(|&x| x - hot).collect();
                v.sort_unstable(); v.dedup();
                h.h2d(&c.list, &v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>())?;
                h.run(&c.forget, (v.len().div_ceil(16) as u32, 1, 1), 256, &mut Args::new().buf(&c.list).i32(v.len() as i32).buf(&c.map).i32(c.cpools as i32).i32(c.layers as i32))?;
            }
        }
        let mut e: Vec<(usize, usize)> = pl.dirty.clone();
        e.extend(pl.added.clone().map(|l| (slot, l)));
        e.sort_unstable(); e.dedup();
        pg.upload_entries(h, &e)
    }

    pub(crate) fn tier_ensure(&self, h: &Hip, slot: usize, up_to: usize) -> Result<()> {
        let pg = self.paged.as_ref().unwrap();
        let pl = pg.pool.borrow_mut().ensure_slot_pages_tiered(slot, up_to)?;
        self.apply_plan(h, slot, &pl)
    }
    pub(crate) fn tier_match(&self, h: &Hip, slot: usize, tokens: &[i32]) -> Result<usize> {
        let pg = self.paged.as_ref().unwrap();
        let (n, pl) = pg.pool.borrow_mut().match_prefix_tiered(slot, tokens)?;
        self.apply_plan(h, slot, &pl)?;
        if n > 0 {
            let pl = pg.pool.borrow_mut().page_in_tail(slot)?;
            self.apply_plan(h, slot, &pl)?;
        }
        Ok(n)
    }
    /// One step of work for a server without requests: RAM copies of idle VRAM pages. Waits for the copies, so a request that
    /// arrives meanwhile waits for at most one step. false: nothing to do.
    pub(crate) fn tier_idle(&self, h: &Hip) -> Result<bool> {
        let (Some(c), Some(pg)) = (&self.cold, &self.paged) else { return Ok(false) };
        if c.idle_batch == 0 { return Ok(false); }
        let pl = pg.pool.borrow_mut().copy_idle(c.idle_batch);
        if pl.moves.is_empty() { return Ok(false); }
        self.apply_plan(h, 0, &pl)?;
        c.idle_pages.set(c.idle_pages.get() + pl.moves.len() as u64);
        h.sync()?;
        Ok(true)
    }
    /// one log line for the request log
    pub fn cold_line(&self, h: &Hip) -> Result<Option<String>> {
        let g = self.ple.as_ref().map(|g| {
            let ((hit, miss), w) = (g.stats(), g.waited.swap(0, std::sync::atomic::Ordering::Relaxed));
            g.reset_stats();
            format!("PLE rows: {hit} from memory, {miss} read, waited {:.1} ms", w as f64 / 1e6)
        });
        Ok(match (self.tier_line(h)?, g) { (Some(a), Some(b)) => Some(format!("{a}; {b}")), (a, b) => a.or(b) })
    }
    fn tier_line(&self, h: &Hip) -> Result<Option<String>> {
        let (Some(c), Some(pg)) = (&self.cold, &self.paged) else { return Ok(None) };
        let (n, over, peak) = c.counters(h)?;
        let t = pg.pool.borrow().tier_stats();
        Ok(Some(format!("kv tiers: {t:?}, moved {} pages ({} while idle), promoted {:.1} MB, in place {over} pools, largest round {peak}, {}", c.moved_pages.get(), c.idle_pages.get(), (n as usize * self.hp.n_head_kv * (self.kv.hsk(4) + self.kv.hsv(4))) as f64 / 1e6, self.cold_ids(h)?)))
    }
    /// which pool ids (4 tokens) are cold in active slots, and which have a VRAM copy now
    fn cold_ids(&self, h: &Hip) -> Result<String> {
        let (c, pg) = (self.cold.as_ref().unwrap(), self.paged.as_ref().unwrap());
        let mut b = vec![0u8; c.layers * c.slots * 4];
        h.d2h_ptr(&mut b, c.tag.ptr)?;
        let mut t: Vec<usize> = b.chunks_exact(4).map(|x| i32::from_le_bytes(x.try_into().unwrap())).filter(|&x| x >= 0).map(|x| x as usize + c.hot_pools).collect();
        t.sort_unstable();
        let pool = pg.pool.borrow();
        let act: Vec<usize> = (0..crate::core::kvpool::MAX_SLOTS).flat_map(|s| pool.slot_pages(s).iter().map(|&x| x as usize * 16 + 15)).collect();
        // upper half of the cold ids
        let half = c.hot_pools + c.cpools / 2;
        let up = |v: &[usize]| (v.iter().filter(|&&x| x >= half).count(), v.iter().max().copied().unwrap_or(0));
        let ((an, am), (tn, tm)) = (up(&act), up(&t));
        Ok(format!("pool ids from {half}: {an} active pages (highest id {am}), {tn} of {} slot copies (highest id {tm})", t.len()))
    }
}

/// The (VRAM, host) parts of one K or V head area for `alloc_split`: q8_0 values and then scales, or f16 values
pub fn parts(q8: bool, hot: usize, cold: usize) -> Vec<(usize, usize)> {
    if q8 { vec![(hot * 256, cold * 256), (hot * 16, cold * 16)] } else { vec![(hot * 512, cold * 512)] }
}

/// checks of the flags; returns the pages of the slot area
pub fn check(c: ColdCfg, hot: usize, qsa: bool) -> Result<usize> {
    let t = hot + c.tokens;
    if !qsa { bail!("--kv-cold-tokens needs QSA attention"); }
    if hot % TIER_UNIT != 0 || c.tokens % TIER_UNIT != 0 { bail!("--kv-pool-tokens {hot} and --kv-cold-tokens {} must be multiples of {TIER_UNIT}", c.tokens); }
    if t > TIER_MAX_TOKENS { bail!("--kv-pool-tokens + --kv-cold-tokens = {t} > {TIER_MAX_TOKENS}"); }
    if c.slots == 0 || c.slots % 256 != 0 { bail!("--kv-cold-slots {} must be a multiple of 256", c.slots); }
    if c.group == 0 || c.group % 2 != 0 { bail!("--kv-cold-group {} must be even", c.group); }
    let _ = KvPool::new_tiered(hot / PAGE_TOKENS, c.tokens / PAGE_TOKENS, c.slots / 16, 1, crate::core::kvpool::MAX_SLOTS)?;
    Ok(c.slots / 16)
}

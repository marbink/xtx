//! Paged KV + QSA Indexer Pool (`XTX_Q4_PAGED_KV=1`, default off in M1).
//!
//! Uses `PAGE_TOKENS = 64`, matching both `4` x 16-key KV tiles and `16` x 4-key
//! QSA pools so no tile or pool crosses a physical page boundary.
use crate::core::hip::{DevBuf, Hip, Kernel, Module};
use anyhow::{bail, Context, Result};
use std::cell::RefCell;
use std::collections::HashMap;
use std::ffi::c_void;

pub(crate) mod tier;
#[allow(unused_imports)]
pub use tier::{independent_steps, TierPlan, TierStats};

pub const PAGE_TOKENS: usize = 64;
pub const MAX_SLOTS: usize = 4;

/// Opt-in paged KV + QSA indexer pool (M1 behind env flag until parity & bench gates pass).
pub fn paged_kv_on() -> bool {
    crate::core::opts::opts().paged_kv
}

/// Deterministic scrambled physical page allocator for non-contiguous parity testing (`XTX_Q4_PAGED_PERM=1`).
pub fn paged_perm_on() -> bool {
    crate::core::opts::opts().paged_perm
}

fn gcd(mut a: usize, mut b: usize) -> usize {
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a
}

fn fnv_block(mut h: u64, toks: &[i32]) -> u64 {
    const P: u64 = 1099511628211;
    for &t in toks {
        for b in t.to_le_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(P);
        }
    }
    h
}

#[derive(Clone, Debug, Default)]
struct SlotPages {
    block_table: Vec<u32>,
    hashes: Vec<Option<u64>>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KvPoolStats {
    pub total_pages: usize,
    pub active_pages: usize,
    pub shared_pages: usize,
    pub cached_pages: usize,
    pub free_pages: usize,
}

/// Pure-CPU page allocator supporting 64-token Copy-on-Write prefix sharing and LRU cached-page eviction.
pub struct KvPool {
    num_pages: usize,
    max_pages_per_slot: usize,
    free_pages: Vec<u32>,
    refcnt: Vec<u16>,
    page_hash: Vec<Option<u64>>,
    page_last_used: Vec<u64>,
    prefix_cache: HashMap<u64, u32>,
    slots: Vec<SlotPages>,
    clock: u64,
    /// `--kv-cold-tokens`: placement over VRAM and host pages (None = every page in VRAM, the code below unchanged)
    tier: Option<tier::Tier>,
}

impl KvPool {
    pub fn new(num_pages: usize, max_pages_per_slot: usize, max_slots: usize, permute: bool) -> Self {
        let mut order: Vec<u32> = if permute && num_pages > 1 {
            let stride = 7919usize;
            if gcd(stride, num_pages) == 1 {
                (0..num_pages).map(|i| ((i * stride + 13) % num_pages) as u32).collect()
            } else {
                (0..num_pages).map(|i| (num_pages - 1 - i) as u32).collect()
            }
        } else {
            (0..num_pages as u32).collect()
        };
        // Pop yields items in `order` sequence from index 0 upwards
        order.reverse();
        KvPool {
            num_pages,
            max_pages_per_slot,
            free_pages: order,
            refcnt: vec![0; num_pages],
            page_hash: vec![None; num_pages],
            page_last_used: vec![0; num_pages],
            prefix_cache: HashMap::new(),
            slots: vec![SlotPages::default(); max_slots],
            clock: 0,
            tier: None,
        }
    }

    pub fn num_pages(&self) -> usize {
        if self.tier.is_some() { return self.tier_total(); }
        self.num_pages
    }

    /// Pop a free physical page or evict the LRU unreferenced cached page (`refcnt == 0`).
    pub fn alloc_page(&mut self) -> Option<u32> {
        if let Some(pg) = self.free_pages.pop() {
            return Some(pg);
        }
        let victim = self
            .page_hash
            .iter()
            .enumerate()
            .filter(|&(pg, h)| h.is_some() && self.refcnt[pg] == 0)
            .min_by_key(|&(pg, _)| (self.page_last_used[pg], pg))
            .map(|(pg, _)| pg);
        let pg = victim?;
        if let Some(h) = self.page_hash[pg].take() {
            self.prefix_cache.remove(&h);
        }
        self.page_last_used[pg] = 0;
        Some(pg as u32)
    }

    /// Ensure `slot` holds enough pages to store positions `0..up_to_tokens`. Returns the newly added logical page range.
    pub fn ensure_slot_pages(&mut self, slot: usize, up_to_tokens: usize) -> Result<std::ops::Range<usize>> {
        if slot >= self.slots.len() {
            bail!("KvPool: slot {slot} >= {}", self.slots.len());
        }
        let need = up_to_tokens.div_ceil(PAGE_TOKENS);
        if need > self.max_pages_per_slot {
            bail!(
                "KvPool: need {need} pages ({up_to_tokens} tokens) > max_pages_per_slot {}",
                self.max_pages_per_slot
            );
        }
        let old = self.slots[slot].block_table.len();
        if need <= old {
            return Ok(old..old);
        }
        let count = need - old;
        let mut acquired = Vec::with_capacity(count);
        for _ in 0..count {
            match self.alloc_page() {
                Some(pg) => acquired.push(pg),
                None => {
                    while let Some(p) = acquired.pop() {
                        self.free_pages.push(p);
                    }
                    bail!("KvPool: out of physical KV pages ({} total, need {count} more)", self.num_pages);
                }
            }
        }
        self.clock += 1;
        let now = self.clock;
        for pg in acquired {
            let p = pg as usize;
            self.refcnt[p] = 1;
            self.page_last_used[p] = now;
            self.slots[slot].block_table.push(pg);
            self.slots[slot].hashes.push(None);
        }
        Ok(old..need)
    }

    /// Hash completed 64-token blocks of `slot` and record uncached blocks in the CoW prefix table.
    pub fn register_full_pages(&mut self, slot: usize, tokens: &[i32]) {
        if slot >= self.slots.len() {
            return;
        }
        let n_full = (tokens.len() / PAGE_TOKENS).min(self.slots[slot].block_table.len());
        let mut h: u64 = 14695981039346656037;
        for b in 0..n_full {
            h = fnv_block(h, &tokens[b * PAGE_TOKENS..(b + 1) * PAGE_TOKENS]);
            let pg = self.slots[slot].block_table[b] as usize;
            self.clock += 1;
            self.page_last_used[pg] = self.clock;
            if self.tier.is_none() { self.keep_one_copy(h, pg); }
            if self.slots[slot].hashes[b].is_none() {
                if self.tier.is_some() { self.touch_older_copy(h); }
                if !self.prefix_cache.contains_key(&h) && self.page_hash[pg].is_none() {
                    self.page_hash[pg] = Some(h);
                    self.prefix_cache.insert(h, pg as u32);
                }
                self.slots[slot].hashes[b] = Some(h);
            }
        }
    }

    /// Page `pg` of an active slot holds block `h`, which can also be in the cache on a different page: a prompt without a
    /// snapshot computes its cached prefix again. The new page replaces an old page that no slot holds. If the old page kept the
    /// block, it would be the first to leave the pool, and the conversation would lose its prefix although its pages are there.
    fn keep_one_copy(&mut self, h: u64, pg: usize) {
        if self.page_hash[pg].is_some() { return; }
        match self.prefix_cache.get(&h) {
            Some(&old) if self.refcnt[old as usize] == 0 => {
                self.page_hash[old as usize] = None;
                self.page_last_used[old as usize] = 0;
                self.free_pages.push(old);
            }
            Some(_) => return,
            None => {}
        }
        self.page_hash[pg] = Some(h);
        self.prefix_cache.insert(h, pg as u32);
    }

    /// Return `true` iff every complete 64-token block of `tokens` is present in the CoW prefix cache.
    pub fn has_prefix(&self, tokens: &[i32]) -> bool {
        let n_full = tokens.len() / PAGE_TOKENS;
        if n_full > self.max_pages_per_slot {
            return false;
        }
        let mut h: u64 = 14695981039346656037;
        for b in 0..n_full {
            h = fnv_block(h, &tokens[b * PAGE_TOKENS..(b + 1) * PAGE_TOKENS]);
            if !self.prefix_cache.contains_key(&h) {
                return false;
            }
        }
        true
    }

    /// Look up cached physical page IDs for every complete 64-token block of `tokens`.
    pub fn lookup_prefix(&self, tokens: &[i32]) -> Option<Vec<u32>> {
        let n_full = tokens.len() / PAGE_TOKENS;
        if n_full > self.max_pages_per_slot {
            return None;
        }
        let mut pages = Vec::with_capacity(n_full);
        let mut h: u64 = 14695981039346656037;
        for b in 0..n_full {
            h = fnv_block(h, &tokens[b * PAGE_TOKENS..(b + 1) * PAGE_TOKENS]);
            pages.push(*self.prefix_cache.get(&h)?);
        }
        Some(pages)
    }

    /// Pages of the cached prefix `tokens` that an active slot holds (`refcnt > 0`). The other cached pages count as
    /// available (`available_pages`), so admission must not also subtract them from the need of a request.
    pub fn active_prefix_pages(&self, tokens: &[i32]) -> usize {
        self.lookup_prefix(tokens).map(|v| v.iter().filter(|&&pg| self.refcnt[pg as usize] > 0).count()).unwrap_or(0)
    }

    /// The next `n` new pages (after the free pages, the cached pages that were not used for the longest time) take at least one page of
    /// the cached prefix `tokens`. `keep`: the prefix that the request takes from the cache first. With a tier: always true.
    pub fn loses_prefix(&self, tokens: &[i32], n: usize, keep: &[i32]) -> bool {
        if self.tier.is_some() { return true; }
        let Some(mine) = self.lookup_prefix(tokens) else { return true };
        let n = n.saturating_sub(self.free_pages.len());
        if n == 0 { return false; }
        let mut kept = vec![false; self.num_pages];
        for pg in self.lookup_prefix(keep).unwrap_or_default() { kept[pg as usize] = true; }
        let mut order: Vec<(u64, usize)> = (0..self.num_pages)
            .filter(|&p| self.refcnt[p] == 0 && self.page_hash[p].is_some() && !kept[p])
            .map(|p| (self.page_last_used[p], p))
            .collect();
        order.sort_unstable();
        let mut leaves = vec![false; self.num_pages];
        for &(_, p) in order.iter().take(n) { leaves[p] = true; }
        mine.iter().any(|&pg| leaves[pg as usize])
    }

    /// Attach complete 64-token cached pages matching `tokens` into empty `slot` via Copy-on-Write (`refcnt += 1`).
    pub fn match_prefix(&mut self, slot: usize, tokens: &[i32]) -> usize {
        if slot >= self.slots.len() || !self.slots[slot].block_table.is_empty() {
            return 0;
        }
        let n_full = (tokens.len() / PAGE_TOKENS).min(self.max_pages_per_slot);
        let mut h: u64 = 14695981039346656037;
        for b in 0..n_full {
            h = fnv_block(h, &tokens[b * PAGE_TOKENS..(b + 1) * PAGE_TOKENS]);
            let Some(&pg) = self.prefix_cache.get(&h) else { break };
            let p = pg as usize;
            self.refcnt[p] += 1;
            self.clock += 1;
            self.page_last_used[p] = self.clock;
            self.slots[slot].block_table.push(pg);
            self.slots[slot].hashes.push(Some(h));
        }
        self.slots[slot].block_table.len() * PAGE_TOKENS
    }

    /// Ensure the active write tail page of `slot` is exclusive (`refcnt == 1`), returning `Some((old_pg, new_pg))` on CoW split.
    #[cfg(test)]
    pub fn ensure_writable_tail(&mut self, slot: usize) -> Result<Option<(u32, u32)>> {
        if slot >= self.slots.len() {
            bail!("KvPool: slot {slot} >= {}", self.slots.len());
        }
        let Some(&old_pg) = self.slots[slot].block_table.last() else {
            return Ok(None);
        };
        let old = old_pg as usize;
        if self.refcnt[old] <= 1 {
            // Rewriting a single-owner page invalidates any stale prefix hash on that tail block
            if let Some(Some(old_h)) = self.slots[slot].hashes.last().copied() {
                if self.page_hash[old] == Some(old_h) {
                    self.page_hash[old] = None;
                    self.prefix_cache.remove(&old_h);
                }
                if let Some(slot_h) = self.slots[slot].hashes.last_mut() {
                    *slot_h = None;
                }
            }
            return Ok(None);
        }
        let new_pg = self.alloc_page().context("KvPool: out of pages for CoW tail copy")?;
        let new = new_pg as usize;
        self.refcnt[old] -= 1;
        self.refcnt[new] = 1;
        self.clock += 1;
        self.page_last_used[new] = self.clock;
        if let Some(last) = self.slots[slot].block_table.last_mut() {
            *last = new_pg;
        }
        if let Some(last_h) = self.slots[slot].hashes.last_mut() {
            *last_h = None;
        }
        Ok(Some((old_pg, new_pg)))
    }

    /// Release all pages held by `slot`, keeping hashed complete blocks cached at `refcnt == 0` until evicted.
    pub fn release_slot(&mut self, slot: usize) {
        if slot >= self.slots.len() {
            return;
        }
        self.clock += 1;
        let now = self.clock;
        let bt = std::mem::take(&mut self.slots[slot].block_table);
        let _hs = std::mem::take(&mut self.slots[slot].hashes);
        for pg in bt {
            let p = pg as usize;
            if self.refcnt[p] > 0 {
                self.refcnt[p] -= 1;
            }
            if self.refcnt[p] == 0 {
                self.page_last_used[p] = now;
                if self.page_hash[p].is_none() {
                    if self.tier.is_some() { self.tier_put_free(pg); } else { self.free_pages.push(pg); }
                }
            }
        }
        if self.tier.is_some() { self.note_release(now); self.tier_note(); }
    }

    pub fn slot_pages(&self, slot: usize) -> &[u32] {
        self.slots.get(slot).map(|s| s.block_table.as_slice()).unwrap_or(&[])
    }

    /// Coalesce contiguous runs of physical pages `(start_pg, count)` for batched DMA.
    pub fn coalesce_runs(pages: &[u32]) -> Vec<(u32, u32)> {
        let mut runs: Vec<(u32, u32)> = Vec::new();
        for &pg in pages {
            if let Some(last) = runs.last_mut() {
                if last.0 + last.1 == pg {
                    last.1 += 1;
                    continue;
                }
            }
            runs.push((pg, 1));
        }
        runs
    }

    pub fn slot_page_counts(&self, slot: usize) -> (usize, usize) {
        let Some(sp) = self.slots.get(slot) else { return (0, 0); };
        let total = sp.block_table.len();
        let shared = sp.block_table.iter().filter(|&&pg| self.refcnt[pg as usize] > 1).count();
        (total, shared)
    }

    /// Number of physical pages held exclusively by `slot` (`refcnt == 1`), immediately reclaimable by `release_slot(slot)`.
    pub fn slot_reclaimable_pages(&self, slot: usize) -> usize {
        let Some(sp) = self.slots.get(slot) else { return 0; };
        sp.block_table.iter().filter(|&&pg| self.refcnt[pg as usize] == 1).count()
    }

    pub fn available_pages(&self) -> usize {
        if self.tier.is_some() { return self.tier_available(); }
        let cached = (0..self.num_pages)
            .filter(|&p| self.refcnt[p] == 0 && self.page_hash[p].is_some())
            .count();
        self.free_pages.len() + cached
    }

    pub fn stats(&self) -> KvPoolStats {
        let active_pages = self.refcnt.iter().filter(|&&r| r > 0).count();
        let shared_pages = self.refcnt.iter().filter(|&&r| r > 1).count();
        let cached_pages = (0..self.num_pages)
            .filter(|&p| self.refcnt[p] == 0 && self.page_hash[p].is_some())
            .count();
        KvPoolStats {
            total_pages: self.num_pages(),
            active_pages,
            shared_pages,
            cached_pages,
            free_pages: if self.tier.is_some() { self.tier_free() } else { self.free_pages.len() },
        }
    }
}

pub struct PagedKernels {
    pub _m: Module,
    pub attn_prep_b: Kernel,
    pub q4b_idx_pool: Kernel,
    pub q4b_idx_raw: Kernel,
    pub q4b_idx_score_wmma1: Kernel,
    pub q4b_idx_score_wmma2: Kernel,
    pub q4_idx_select3: Kernel,
    pub q4v_idx_select3: Kernel,
    pub q4b_idx_sel_list: Kernel,
    pub q4_attn_idx_prep: Kernel,
    pub q4v_attn_idx_prep: Kernel,
    pub q4v_ingest_kv_idx_prep: Kernel,
    pub q4_idx_prep: Kernel,
    pub q4v_idx_prep: Kernel,
    pub q4v_idx_score_bn: Vec<Kernel>,
    pub q4v_idx_scsel: Vec<Kernel>,
    pub fattn: HashMap<&'static str, Kernel>,
    pub fattn_t: HashMap<&'static str, Kernel>,
    pub fattn_qsa: HashMap<&'static str, Kernel>,
    pub fattn_qsa_t: HashMap<&'static str, Kernel>,
    pub fdx: HashMap<&'static str, Kernel>,
    pub fdx_ms: HashMap<&'static str, Kernel>,
    pub q4_embed_ms: Kernel,
    pub q4_ple_deq_ms: Kernel,
    pub q4_ple_block_ms: Kernel,
    pub gdn_bw_q4_abv_ms: Kernel,
    pub gdn_replay_ms: Kernel,
    pub attn_prep_ms: Kernel,
    pub q4_idx_prep_ms: Kernel,
    pub q4_attn_idx_prep_ms: Kernel,
    pub q4_idx_score_ms: Kernel,
    pub q4_idx_select3_ms: Kernel,
    pub sample_b_ms: Kernel,
    pub q4_hist_push_ms: Kernel,
    pub q4_mtp_in_draft_ms: Kernel,
    pub q4_argmax_rows_map_ms: Kernel,
    pub q4_mtp_in_ingest_ms: Kernel,
    pub q4_ingest_kv_idx_prep_ms: Kernel,
    pub spec_accept_ms: Kernel,
    pub q4_hist_push_acc_ms: Kernel,
    pub q4_update_pend_ms: Kernel,
}

impl PagedKernels {
    /// `sp`: the indexer score kernels with packed wave sums
    pub fn load(h: &Hip, sp: bool) -> Result<Self> {
        let m = h.load_module(&std::fs::read("kernels/paged.hsaco").context("kernels/paged.hsaco (run ./build.sh)")?)?;
        let kk = |n: &str| h.kernel(&m, n);
        let mut fattn = HashMap::new();
        let mut fattn_t = HashMap::new();
        let mut fattn_qsa = HashMap::new();
        let mut fattn_qsa_t = HashMap::new();
        let mut fdx = HashMap::new();
        let mut fdx_ms = HashMap::new();
        for tag in ["hh", "hq", "qq", "qh"] {
            fattn.insert(tag, kk(&format!("fattn_paged_{tag}"))?);
            fattn_t.insert(tag, kk(&format!("fattn_paged_t_{tag}"))?);
            fattn_qsa.insert(tag, kk(&format!("fattn_qsa_paged_{tag}"))?);
            fattn_qsa_t.insert(tag, kk(&format!("fattn_qsa_paged_t_{tag}"))?);
            fdx.insert(tag, kk(&format!("fdx_paged_{tag}"))?);
            fdx_ms.insert(tag, kk(&format!("fdx_paged_ms_{tag}"))?);
        }
        Ok(PagedKernels {
            attn_prep_b: kk("attn_prep_b_paged")?,
            q4b_idx_pool: kk("q4b_idx_pool_paged")?,
            q4b_idx_raw: kk("q4b_idx_raw_paged")?,
            q4b_idx_score_wmma1: kk("q4b_idx_score_wmma1_paged")?,
            q4b_idx_score_wmma2: kk("q4b_idx_score_wmma2_paged")?,
            q4_idx_select3: kk("q4_idx_select3_paged")?,
            q4v_idx_select3: kk("q4v_idx_select3_paged")?,
            q4b_idx_sel_list: kk("q4b_idx_sel_list_paged")?,
            q4_attn_idx_prep: kk("q4_attn_idx_prep_paged")?,
            q4v_attn_idx_prep: kk("q4v_attn_idx_prep_paged")?,
            q4v_ingest_kv_idx_prep: kk("q4v_ingest_kv_idx_prep_paged")?,
            q4_idx_prep: kk("q4_idx_prep_paged")?,
            q4v_idx_prep: kk("q4v_idx_prep_paged")?,
            q4v_idx_score_bn: (1..=8).map(|b| kk(&format!("q4v_idx_score_{}{b}_paged", if sp { "p" } else { "b" }))).collect::<Result<Vec<_>>>()?,
            q4v_idx_scsel: (1..=5).map(|b| kk(&format!("q4v_idx_scsel_b{b}_paged"))).collect::<Result<Vec<_>>>()?,
            fattn,
            fattn_t,
            fattn_qsa,
            fattn_qsa_t,
            fdx,
            fdx_ms,
            q4_embed_ms: kk("q4_embed_ms")?,
            q4_ple_deq_ms: kk("q4_ple_deq_ms")?,
            q4_ple_block_ms: kk("q4_ple_block_ms")?,
            gdn_bw_q4_abv_ms: kk("gdn_bw_q4_abv_ms")?,
            gdn_replay_ms: kk("gdn_replay_ms")?,
            attn_prep_ms: kk("attn_prep_ms")?,
            q4_idx_prep_ms: kk("q4_idx_prep_ms")?,
            q4_attn_idx_prep_ms: kk("q4_attn_idx_prep_ms")?,
            q4_idx_score_ms: kk(if sp { "q4_idx_score_p_ms" } else { "q4_idx_score_ms" })?,
            q4_idx_select3_ms: kk("q4_idx_select3_ms")?,
            sample_b_ms: kk("sample_b_ms")?,
            q4_hist_push_ms: kk("q4_hist_push_ms")?,
            q4_mtp_in_draft_ms: kk("q4_mtp_in_draft_ms")?,
            q4_argmax_rows_map_ms: kk("q4_argmax_rows_map_ms")?,
            q4_mtp_in_ingest_ms: kk("q4_mtp_in_ingest_ms")?,
            q4_ingest_kv_idx_prep_ms: kk("q4_ingest_kv_idx_prep_ms")?,
            spec_accept_ms: kk("spec_accept_ms")?,
            q4_hist_push_acc_ms: kk("q4_hist_push_acc_ms")?,
            q4_update_pend_ms: kk("q4_update_pend_ms")?,
            _m: m,
        })
    }
}

/// The rope words of positions 0..ctx: `t | dy << 18 | dx << 25`. A text token has its text position; cell (row, col) of an image
/// that starts at text position p has (p, p + row, p + col), and the text after it goes on at p + max(nx, ny) (Qwen-VL).
fn rope_words(ctx: usize, images: &[(usize, i32)], grid: &dyn Fn(i32) -> Option<(usize, usize)>) -> Result<Vec<u32>> {
    let mut w = Vec::with_capacity(ctx);
    let mut next = 0u32;
    for &(at, id) in images {
        let (nx, ny) = grid(id).with_context(|| format!("image of token {id:#x} is not known"))?;
        if nx > 127 || ny > 127 || at < w.len() || at + nx * ny > ctx { bail!("image {nx} x {ny} at {at}: outside the rope table"); }
        while w.len() < at { w.push(next); next += 1; }
        for i in 0..nx * ny { w.push(next | ((i / nx) as u32) << 18 | ((i % nx) as u32) << 25); }
        next += nx.max(ny) as u32;
    }
    while w.len() < ctx { w.push(next); next += 1; }
    Ok(w)
}
#[cfg(test)]
mod rope_tests {
    use super::rope_words;
    #[test]
    fn words() {
        assert!(rope_words(8, &[], &|_| None).unwrap().iter().enumerate().all(|(i, &w)| w == i as u32));
        let w = rope_words(20, &[(3, 7)], &|_| Some((4, 3))).unwrap();
        let u = |x: u32| (x & 0x3ffff, x >> 18 & 127, x >> 25);
        assert_eq!((u(w[2]), u(w[3]), u(w[8]), u(w[14]), u(w[15]), u(w[16])), ((2, 0, 0), (3, 0, 0), (3, 1, 1), (3, 2, 3), (7, 0, 0), (8, 0, 0)));
        assert!(rope_words(10, &[(3, 7)], &|_| Some((4, 3))).is_err());
    }
}

pub struct PagedKv {
    pub k: PagedKernels,
    pub pool: RefCell<KvPool>,
    pub bt_dev: DevBuf,
    pub bt_pinned: DevBuf,
    pub max_pages: usize,
    /// table of slot s: rope words [ctx] (stored backwards: the word of position p is bt[-1 - p]), then the pages [max_pages]
    ctx_slot: usize,
    /// the images (first cell, id of the first cell) whose positions the rope words of a slot hold
    rope: RefCell<Vec<Vec<(usize, i32)>>>,
    pub ctx_phys: usize,
}

impl PagedKv {
    /// `tier`: (hot pages, slot-area pages) of a pool with a cold tier
    pub fn new(h: &Hip, ctx_slot: usize, ctx_pool_tokens: usize, tier: Option<(usize, usize)>, score_packed: bool) -> Result<Self> {
        if !ctx_slot.is_multiple_of(PAGE_TOKENS) || !ctx_pool_tokens.is_multiple_of(PAGE_TOKENS) {
            bail!("PagedKv: ctx {ctx_slot} and pool {ctx_pool_tokens} must be multiples of {PAGE_TOKENS}");
        }
        let max_pages = ctx_slot / PAGE_TOKENS;
        let num_pages = ctx_pool_tokens / PAGE_TOKENS;
        let k = PagedKernels::load(h, score_packed)?;
        let pool = RefCell::new(match tier {
            None => KvPool::new(num_pages, max_pages, MAX_SLOTS, paged_perm_on()),
            Some((hot, area)) => KvPool::new_tiered(hot, num_pages - hot, area, max_pages, MAX_SLOTS)?,
        });
        if ctx_slot > 1 << 18 { bail!("PagedKv: at most {} tokens per slot (18-bit rope words)", 1 << 18); }
        let bt_bytes = MAX_SLOTS * (max_pages + ctx_slot) * 4;
        let bt_dev = h.alloc(bt_bytes)?;
        h.memset(&bt_dev, 0)?;
        let bt_pinned = h.host_alloc(bt_bytes)?;
        unsafe { std::ptr::write_bytes(bt_pinned.ptr as *mut u8, 0, bt_bytes); }
        for s in 0..MAX_SLOTS {
            for p in 0..ctx_slot { unsafe { *(bt_pinned.ptr as *mut u32).add(s * (max_pages + ctx_slot) + ctx_slot - 1 - p) = p as u32; } }
        }
        h.h2d_async(bt_dev.ptr, bt_pinned.ptr, bt_bytes)?;
        h.sync()?;
        Ok(PagedKv {
            k,
            pool,
            bt_dev,
            bt_pinned,
            max_pages,
            ctx_slot,
            rope: RefCell::new(vec![vec![]; MAX_SLOTS]),
            ctx_phys: num_pages * PAGE_TOKENS,
        })
    }

    /// entries from the start of the buffer to the page table of `slot`
    fn bt_at(&self, slot: usize) -> usize { slot * self.bt_stride() + self.ctx_slot }
    /// entries between the page tables of two slots (the `max_pages` argument of the multi-slot kernels)
    pub fn bt_stride(&self) -> usize { self.max_pages + self.ctx_slot }
    pub fn bt_slot_ptr(&self, slot: usize) -> *mut c_void {
        unsafe { (self.bt_dev.ptr as *mut i32).add(self.bt_at(slot)) as *mut c_void }
    }

    /// Rotary positions of `slot` for a sequence that starts with `toks` (a whole prompt: generated tokens are text and continue
    /// after it). Uploads only when the images differ from those of the last call; `grid`: (nx, ny) of an image cell id.
    pub fn set_rope(&self, h: &Hip, slot: usize, toks: &[i32], grid: &dyn Fn(i32) -> Option<(usize, usize)>) -> Result<()> {
        let im = crate::core::serve::media::first_cells(toks);
        if self.rope.borrow()[slot] == im { return Ok(()); }
        h.sync()?;
        let w = rope_words(self.ctx_slot, &im, grid)?;
        let off = slot * self.bt_stride();
        unsafe {
            let dst = (self.bt_pinned.ptr as *mut u32).add(off);
            for (p, &x) in w.iter().enumerate() { *dst.add(self.ctx_slot - 1 - p) = x; }
            h.h2d_async((self.bt_dev.ptr as *mut u32).add(off) as _, dst as _, self.ctx_slot * 4)?;
        }
        h.sync()?;
        self.rope.borrow_mut()[slot] = im;
        Ok(())
    }

    /// Allocate any missing physical pages for `slot` up to `up_to_tokens` and queue an async H2D update.
    pub fn ensure_pages(&self, h: &Hip, slot: usize, up_to_tokens: usize) -> Result<()> {
        let range = self.pool.borrow_mut().ensure_slot_pages(slot, up_to_tokens)?;
        if range.is_empty() {
            return Ok(());
        }
        let lo = range.start;
        let hi = range.end;
        let base_idx = self.bt_at(slot);
        {
            let pool = self.pool.borrow();
            let pages = pool.slot_pages(slot);
            let host_i32 = self.bt_pinned.ptr as *mut i32;
            for i in lo..hi {
                unsafe { std::ptr::write_volatile(host_i32.add(base_idx + i), pages[i] as i32); }
            }
        }
        let off = (base_idx + lo) * 4;
        let dst = unsafe { (self.bt_dev.ptr as *mut u8).add(off) as *mut c_void };
        let src = unsafe { (self.bt_pinned.ptr as *mut u8).add(off) as *mut c_void };
        h.h2d_async(dst, src, (hi - lo) * 4)
    }

    /// write the entries `(slot, logical page)` (sorted) to the page table; the caller made sure that no upload of them is pending
    pub fn upload_entries(&self, h: &Hip, e: &[(usize, usize)]) -> Result<()> {
        let pool = self.pool.borrow();
        let mut i = 0;
        while i < e.len() {
            let (s, lo) = e[i];
            let mut n = 1;
            while i + n < e.len() && e[i + n] == (s, lo + n) { n += 1; }
            let off = (self.bt_at(s) + lo) * 4;
            for (k, &pg) in pool.slot_pages(s)[lo..lo + n].iter().enumerate() {
                unsafe { std::ptr::write_volatile(((self.bt_pinned.ptr as *mut u8).add(off) as *mut i32).add(k), pg as i32); }
            }
            unsafe { h.h2d_async((self.bt_dev.ptr as *mut u8).add(off) as _, (self.bt_pinned.ptr as *mut u8).add(off) as _, n * 4)?; }
            i += n;
        }
        Ok(())
    }

    pub fn reset_slot(&self, h: &Hip, slot: usize) -> Result<()> {
        h.sync()?;
        self.pool.borrow_mut().release_slot(slot);
        let len = self.max_pages * 4;
        let off = self.bt_at(slot) * 4;
        unsafe { std::ptr::write_bytes((self.bt_pinned.ptr as *mut u8).add(off), 0, len); }
        h.h2d_at(&self.bt_dev, off, &vec![0u8; len])
    }

    pub fn has_prefix(&self, tokens: &[i32]) -> bool {
        self.pool.borrow().has_prefix(tokens)
    }

    pub fn lookup_prefix(&self, tokens: &[i32]) -> Option<Vec<u32>> {
        self.pool.borrow().lookup_prefix(tokens)
    }

    pub fn active_prefix_pages(&self, tokens: &[i32]) -> usize {
        self.pool.borrow().active_prefix_pages(tokens)
    }

    pub fn loses_prefix(&self, tokens: &[i32], n: usize, keep: &[i32]) -> bool {
        self.pool.borrow().loses_prefix(tokens, n, keep)
    }

    pub fn register_full_pages(&self, slot: usize, tokens: &[i32]) {
        self.pool.borrow_mut().register_full_pages(slot, tokens);
    }

    pub fn match_prefix(&self, h: &Hip, slot: usize, tokens: &[i32]) -> Result<usize> {
        let matched = self.pool.borrow_mut().match_prefix(slot, tokens);
        if matched == 0 {
            return Ok(0);
        }
        let n_pages = matched / PAGE_TOKENS;
        let base_idx = self.bt_at(slot);
        {
            let pool = self.pool.borrow();
            let pages = pool.slot_pages(slot);
            let host_i32 = self.bt_pinned.ptr as *mut i32;
            for i in 0..n_pages {
                unsafe { std::ptr::write_volatile(host_i32.add(base_idx + i), pages[i] as i32); }
            }
        }
        let off = base_idx * 4;
        let dst = unsafe { (self.bt_dev.ptr as *mut u8).add(off) as *mut c_void };
        let src = unsafe { (self.bt_pinned.ptr as *mut u8).add(off) as *mut c_void };
        h.h2d_async(dst, src, n_pages * 4)?;
        Ok(matched)
    }

    pub fn stats(&self) -> KvPoolStats {
        self.pool.borrow().stats()
    }

    pub fn slot_page_counts(&self, slot: usize) -> (usize, usize) {
        self.pool.borrow().slot_page_counts(slot)
    }

    pub fn slot_reclaimable_pages(&self, slot: usize) -> usize {
        self.pool.borrow().slot_reclaimable_pages(slot)
    }

    pub fn total_pages(&self) -> usize {
        self.pool.borrow().num_pages()
    }

    pub fn available_pages(&self) -> usize {
        self.pool.borrow().available_pages()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn seq_tokens(start: i32, len: usize) -> Vec<i32> {
        (0..len).map(|i| start + i as i32).collect()
    }

    fn assert_invariants(pool: &KvPool) {
        let st = pool.stats();
        assert_eq!(st.active_pages + st.cached_pages + st.free_pages, st.total_pages);
        assert!(st.shared_pages <= st.active_pages);
    }

    #[test]
    fn active_prefix_pages_excludes_available_cached_pages() {
        let mut pool = KvPool::new(16, 16, 2, false);
        let toks = seq_tokens(1, 4 * PAGE_TOKENS);
        pool.ensure_slot_pages(0, toks.len()).unwrap();
        pool.register_full_pages(0, &toks);
        assert_eq!(pool.active_prefix_pages(&toks), 4);
        pool.release_slot(0);
        // cached, not held by a slot: part of available_pages, so no discount
        assert!(pool.has_prefix(&toks));
        assert_eq!((pool.available_pages(), pool.active_prefix_pages(&toks)), (16, 0));
        assert_eq!(pool.match_prefix(1, &toks), toks.len());
        assert_eq!((pool.available_pages(), pool.active_prefix_pages(&toks)), (12, 4));
    }

    #[test]
    fn test_perm_bijection_pow2_and_non_pow2() {
        for n in [64usize, 100, 2048, 7919] {
            let mut pool = KvPool::new(n, n, 1, true);
            let mut got = Vec::with_capacity(n);
            for _ in 0..n {
                got.push(pool.alloc_page().expect("page"));
            }
            assert!(pool.alloc_page().is_none());
            got.sort_unstable();
            got.dedup();
            assert_eq!(got.len(), n, "not a bijection for n={n}");
            assert_eq!(got[0], 0);
            assert_eq!(got[n - 1], (n - 1) as u32);
        }
    }

    #[test]
    fn test_ensure_slot_pages_incremental_and_coalesce() {
        let mut pool = KvPool::new(16, 16, 2, false);
        let r0 = pool.ensure_slot_pages(0, 1).unwrap();
        assert_eq!(r0, 0..1);
        let r1 = pool.ensure_slot_pages(0, 64).unwrap();
        assert_eq!(r1, 1..1);
        let r2 = pool.ensure_slot_pages(0, 193).unwrap();
        assert_eq!(r2, 1..4);
        assert_eq!(pool.slot_pages(0), &[0, 1, 2, 3]);
        assert_eq!(KvPool::coalesce_runs(pool.slot_pages(0)), vec![(0, 4)]);
        assert_eq!(KvPool::coalesce_runs(&[9, 10, 11, 4, 5, 12]), vec![(9, 3), (4, 2), (12, 1)]);
        assert_invariants(&pool);
    }

    #[test]
    fn test_prefix_sharing_across_three_slots_and_cow_tail() {
        let mut pool = KvPool::new(32, 16, 4, false);
        let p0 = seq_tokens(1000, 150); // 2 full pages + 22 partial tokens
        pool.ensure_slot_pages(0, p0.len()).unwrap();
        pool.register_full_pages(0, &p0);
        assert_eq!(pool.slot_pages(0).len(), 3);

        // Slots 1 and 2 match the 2 complete pages (128 tokens)
        assert_eq!(pool.match_prefix(1, &p0), 128);
        assert_eq!(pool.match_prefix(2, &p0), 128);
        assert_eq!(pool.slot_pages(1), &pool.slot_pages(0)[..2]);
        assert_eq!(pool.slot_pages(2), &pool.slot_pages(0)[..2]);
        let st = pool.stats();
        assert_eq!(st.active_pages, 3);
        assert_eq!(st.shared_pages, 2);
        assert_invariants(&pool);

        // Rewriting tail when slot 1 has shared tail (before extending) splits via CoW
        let old_shared_tail = *pool.slot_pages(1).last().unwrap();
        let cow = pool.ensure_writable_tail(1).unwrap();
        assert!(cow.is_some());
        let (o, n) = cow.unwrap();
        assert_eq!(o, old_shared_tail);
        assert_ne!(n, o);
        // No-op when slot 1 tail now has refcnt == 1
        assert_eq!(pool.ensure_writable_tail(1).unwrap(), None);

        pool.release_slot(0);
        pool.release_slot(1);
        pool.release_slot(2);
        let end = pool.stats();
        assert_eq!(end.active_pages, 0);
        assert_eq!(end.cached_pages, 2); // 2 hashed complete blocks remain cached at refcnt 0
        assert_invariants(&pool);
    }

    #[test]
    fn test_lru_eviction_and_zero_leak_cycles() {
        let mut pool = KvPool::new(4, 4, 2, false);
        let tok0 = seq_tokens(10, 128); // 2 full pages (pages 0, 1)
        pool.ensure_slot_pages(0, tok0.len()).unwrap();
        pool.register_full_pages(0, &tok0);
        pool.release_slot(0);

        let tok1 = seq_tokens(500, 128); // 2 full pages (pages 2, 3)
        pool.ensure_slot_pages(1, tok1.len()).unwrap();
        pool.register_full_pages(1, &tok1);
        pool.release_slot(1);

        // free_pages is now empty; all 4 pages sit in prefix_cache at refcnt 0
        let st = pool.stats();
        assert_eq!(st.free_pages, 0);
        assert_eq!(st.cached_pages, 4);
        assert_eq!(st.active_pages, 0);

        // Touch tok0 pages so they become MRU; tok1 pages (2, 3) stay LRU
        assert_eq!(pool.match_prefix(0, &tok0), 128);
        pool.release_slot(0);

        // Allocate 3 pages for slot 1: evicts pages 2, 3 first, then 0; page 1 stays cached
        pool.ensure_slot_pages(1, 192).unwrap();
        assert_invariants(&pool);
        assert_eq!(pool.stats().active_pages, 3);
        assert_eq!(pool.stats().cached_pages, 1);

        // Requesting 2 more pages fails atomically and leaves slot 0 untouched
        assert!(pool.ensure_slot_pages(0, 128).is_err());
        assert_eq!(pool.slot_pages(0).len(), 0);
        assert_eq!(pool.stats().active_pages, 3);

        pool.release_slot(1);
        assert_eq!(pool.stats().active_pages, 0);
        assert_invariants(&pool);
    }

    #[test]
    fn a_prefix_computed_again_has_one_copy_that_stays() {
        let t = |c: i32, n: usize| (0..(n * PAGE_TOKENS) as i32).map(|i| if i < 4 * PAGE_TOKENS as i32 { i } else { i + c }).collect::<Vec<i32>>();
        let mut p = KvPool::new(16, 16, 2, false);
        let run = |p: &mut KvPool, s: usize, x: &[i32]| { p.ensure_slot_pages(s, x.len()).unwrap(); p.register_full_pages(s, x); };
        // a (6 pages) is idle; b has the first 4 pages of a and computes them again
        let (a, b, c) = (t(10_000, 6), t(20_000, 8), t(30_000, 7));
        run(&mut p, 0, &a); p.release_slot(0);
        run(&mut p, 0, &b);
        assert_eq!((p.stats().free_pages, p.has_prefix(&a), p.has_prefix(&b)), (6, true, true));
        p.release_slot(0);
        // c (the same 4 pages, again computed) needs room: the rest of a goes, b stays
        run(&mut p, 0, &c); p.release_slot(0);
        assert!(p.has_prefix(&b) && p.has_prefix(&c));
        // two slots compute the same pages at the same time: after the first copy left, the second one is registered
        let mut p = KvPool::new(16, 16, 2, false);
        run(&mut p, 0, &a); run(&mut p, 1, &a);
        p.release_slot(0);
        p.register_full_pages(1, &a);
        assert_eq!(p.stats().free_pages, 10);
        p.release_slot(1);
        assert!(p.has_prefix(&a));
        assert_eq!(p.available_pages(), 16);
    }

    #[test]
    fn loses_prefix_names_the_pages_that_leave_first() {
        let mut p = KvPool::new(16, 16, 2, false);
        let t = |c: i32, n: usize| seq_tokens(c, n * PAGE_TOKENS);
        let (old, a, b) = (t(10_000, 4), t(20_000, 5), t(30_000, 5));
        for x in [&old, &a, &b] { p.ensure_slot_pages(0, x.len()).unwrap(); p.register_full_pages(0, x); p.release_slot(0); }
        // 2 free pages, then the 4 of old, then a
        assert_eq!((p.stats().free_pages, p.loses_prefix(&old, 2, &[]), p.loses_prefix(&old, 3, &[])), (2, false, true));
        assert_eq!((p.loses_prefix(&a, 6, &[]), p.loses_prefix(&a, 7, &[])), (false, true));
        // the request goes on with a: its pages stay, b is next after old
        assert_eq!((p.loses_prefix(&b, 6, &a), p.loses_prefix(&b, 7, &a), p.loses_prefix(&b, 7, &[])), (false, true, false));
        // the answer agrees with what the pool then does, also with the pages of a in a slot
        assert_eq!(p.match_prefix(0, &a), a.len());
        assert!(!p.loses_prefix(&b, 6, &a) && !p.loses_prefix(&a, 11, &[]));
        p.ensure_slot_pages(0, a.len() + 6 * PAGE_TOKENS).unwrap();
        assert!(p.has_prefix(&b) && !p.has_prefix(&old));
        assert!(p.loses_prefix(&b, 1, &[]));
        p.ensure_slot_pages(0, a.len() + 7 * PAGE_TOKENS).unwrap();
        assert!(!p.has_prefix(&b) && p.loses_prefix(&b, 0, &[]));
    }

    #[test]
    fn test_prefix_lookup_slot_counts_and_available_pages() {
        let mut pool = KvPool::new(4, 4, 2, false);
        assert_eq!(pool.available_pages(), 4);
        assert!(pool.has_prefix(&[]));
        assert_eq!(pool.lookup_prefix(&[]), Some(vec![]));

        let tok0 = seq_tokens(100, 150); // 2 full pages + 22 tail
        pool.ensure_slot_pages(0, tok0.len()).unwrap();
        pool.register_full_pages(0, &tok0);
        assert_eq!(pool.available_pages(), 1);
        assert_eq!(pool.slot_page_counts(0), (3, 0));
        assert!(pool.has_prefix(&tok0[..128]));
        assert_eq!(pool.lookup_prefix(&tok0[..128]).as_deref(), Some(&pool.slot_pages(0)[..2]));

        assert_eq!(pool.match_prefix(1, &tok0), 128);
        assert_eq!(pool.slot_page_counts(0), (3, 2));
        assert_eq!(pool.slot_page_counts(1), (2, 2));
        assert_eq!(pool.available_pages(), 1);

        pool.release_slot(0);
        pool.release_slot(1);
        assert_eq!(pool.stats().active_pages, 0);
        assert_eq!(pool.available_pages(), 4);
        assert!(pool.has_prefix(&tok0[..128]));

        // Evict one LRU cached page by reserving 3 new pages
        let tok1 = seq_tokens(900, 192);
        pool.ensure_slot_pages(0, tok1.len()).unwrap();
        assert_eq!(pool.available_pages(), 1);
        assert!(!pool.has_prefix(&tok0[..128]));
        pool.release_slot(0);
        assert_eq!(pool.available_pages(), 4);
        assert_invariants(&pool);
    }

    #[test]
    fn test_slot_reclaimable_pages_matches_release_gain() {
        let mut pool = KvPool::new(8, 8, 2, false);
        let tok0 = seq_tokens(1000, 256); // 4 full pages
        pool.ensure_slot_pages(0, tok0.len()).unwrap();
        pool.register_full_pages(0, &tok0);

        // Slot 1 shares 2 prefix pages (128 tokens) and allocates 2 exclusive tail pages
        assert_eq!(pool.match_prefix(1, &tok0[..128]), 128);
        pool.ensure_slot_pages(1, 256).unwrap();

        assert_eq!(pool.slot_reclaimable_pages(0), 2);
        assert_eq!(pool.slot_reclaimable_pages(1), 2);

        let avail0 = pool.available_pages();
        pool.release_slot(1);
        assert_eq!(pool.available_pages(), avail0 + 2);
        assert_eq!(pool.slot_reclaimable_pages(0), 4);

        pool.release_slot(0);
        assert_eq!(pool.available_pages(), pool.num_pages());
        assert_eq!(pool.stats().active_pages, 0);
        assert_invariants(&pool);
    }
}

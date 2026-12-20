//! Tier 0: paged-KV pool bookkeeping (kvpool.rs) under random request sequences (start with prefix match, extend,
//! release, pool pressure with LRU eviction) against a shadow model:
//!   - page counts: active + cached + free == total; per slot: distinct pages, shared / reclaimable counts equal the
//!     shadow reference counts; pool-wide active / shared counts;
//!   - content: a page attached by match_prefix holds exactly the KV of the requested token prefix (the shadow records
//!     what each page was written with), also after eviction and reuse of pages;
//!   - no leak: after releasing every slot, every page is free or cached.
use super::util::Rng;
use crate::core::kvpool::{KvPool, PAGE_TOKENS};
use std::collections::HashMap;

struct Shadow { slots: Vec<Vec<i32>>, written: HashMap<u32, Vec<i32>> }

fn check(pool: &KvPool, sh: &Shadow, nslots: usize) {
    let st = pool.stats();
    assert_eq!(st.active_pages + st.cached_pages + st.free_pages, st.total_pages, "page accounting");
    let mut cnt: HashMap<u32, usize> = HashMap::new();
    for s in 0..nslots {
        let pages = pool.slot_pages(s);
        assert_eq!(pages.len(), sh.slots[s].len().div_ceil(PAGE_TOKENS), "slot {s}: pages vs tokens");
        let mut u = pages.to_vec(); u.sort_unstable(); u.dedup();
        assert_eq!(u.len(), pages.len(), "slot {s} holds a page twice");
        for &p in pages { *cnt.entry(p).or_default() += 1; }
    }
    for s in 0..nslots {
        let pages = pool.slot_pages(s);
        let shared = pages.iter().filter(|p| cnt[p] > 1).count();
        let excl = pages.iter().filter(|p| cnt[p] == 1).count();
        assert_eq!(pool.slot_page_counts(s), (pages.len(), shared), "slot {s} shared count");
        assert_eq!(pool.slot_reclaimable_pages(s), excl, "slot {s} reclaimable count");
        // every page of a slot holds the slot's own tokens of that block
        for (b, p) in pages.iter().enumerate() {
            let end = ((b + 1) * PAGE_TOKENS).min(sh.slots[s].len());
            let w = sh.written.get(p).unwrap_or_else(|| panic!("slot {s} page {p} never written"));
            assert!(w.len() >= end && w[..end] == sh.slots[s][..end], "slot {s} block {b}: page {p} holds other tokens");
        }
    }
    assert_eq!(st.active_pages, cnt.len());
    assert_eq!(st.shared_pages, cnt.values().filter(|&&c| c > 1).count());
}

/// slot s now holds `toks`, positions from..toks.len() written (pages of those positions are exclusive)
fn write(pool: &KvPool, sh: &mut Shadow, s: usize, toks: &[i32], from: usize) {
    let pages = pool.slot_pages(s).to_vec();
    for b in from / PAGE_TOKENS..toks.len().div_ceil(PAGE_TOKENS) {
        let end = ((b + 1) * PAGE_TOKENS).min(toks.len());
        sh.written.insert(pages[b], toks[..end].to_vec());
    }
    sh.slots[s] = toks.to_vec();
}

#[test]
fn random_sequences_keep_pool_consistent() {
    for (seed, npages, nslots) in [(1u64, 24usize, 4usize), (2, 9, 3), (3, 64, 4), (4, 5, 2)] {
        let mut r = Rng::new(seed);
        let mut pool = KvPool::new(npages, npages, nslots, seed % 2 == 0);
        let mut sh = Shadow { slots: vec![vec![]; nslots], written: HashMap::new() };
        // three shared prompt prefixes (multi-agent style) + random tails
        let prefixes: Vec<Vec<i32>> = (0..3).map(|k| (0..300).map(|i| (k * 1000 + i) as i32).collect()).collect();
        let (mut hits, mut ooms) = (0, 0);
        for step in 0..3000 {
            let s = r.below(nslots);
            match r.below(10) {
                0..=3 if sh.slots[s].is_empty() => {
                    let p = &prefixes[r.below(3)];
                    let plen = r.below(p.len());
                    let mut toks = p[..plen].to_vec();
                    toks.extend((0..1 + r.below(100)).map(|_| 5000 + r.below(50) as i32));
                    let n = pool.match_prefix(s, &toks);
                    assert_eq!(n % PAGE_TOKENS, 0);
                    assert!(n <= toks.len() / PAGE_TOKENS * PAGE_TOKENS);
                    // attached pages hold exactly this prefix
                    for (b, pg) in pool.slot_pages(s).iter().enumerate() {
                        let end = (b + 1) * PAGE_TOKENS;
                        assert_eq!(sh.written.get(pg).map(|w| &w[..end]), Some(&toks[..end]), "seed {seed} step {step}: stale page {pg} for block {b}");
                    }
                    if n > 0 { hits += 1; }
                    sh.slots[s] = toks[..n].to_vec();
                    match pool.ensure_slot_pages(s, toks.len()) {
                        Ok(_) => { write(&pool, &mut sh, s, &toks, n); pool.register_full_pages(s, &toks); }
                        Err(_) => { ooms += 1; pool.release_slot(s); sh.slots[s].clear(); }
                    }
                }
                4..=7 if !sh.slots[s].is_empty() => {
                    let mut toks = sh.slots[s].clone();
                    let from = toks.len();
                    toks.extend((0..1 + r.below(80)).map(|_| 6000 + r.below(50) as i32));
                    if from % PAGE_TOKENS != 0 {
                        // the partial tail page is written again: must be exclusive (CoW split otherwise)
                        if let Some((old, new)) = pool.ensure_writable_tail(s).unwrap() {
                            let w = sh.written[&old].clone(); sh.written.insert(new, w);
                        }
                    }
                    match pool.ensure_slot_pages(s, toks.len()) {
                        Ok(_) => { write(&pool, &mut sh, s, &toks, from); pool.register_full_pages(s, &toks); }
                        Err(_) => { ooms += 1; pool.release_slot(s); sh.slots[s].clear(); }
                    }
                }
                8 | 9 => { pool.release_slot(s); sh.slots[s].clear(); }
                _ => {}
            }
            check(&pool, &sh, nslots);
        }
        for s in 0..nslots { pool.release_slot(s); sh.slots[s].clear(); }
        let st = pool.stats();
        assert_eq!((st.active_pages, st.cached_pages + st.free_pages), (0, npages), "seed {seed}: leak after releasing every slot");
        assert_eq!(pool.available_pages(), npages);
        eprintln!("seed {seed}: {hits} prefix hits, {ooms} out-of-pages events");
        assert!(hits > 10, "seed {seed}: prefix sharing not exercised");
    }
}

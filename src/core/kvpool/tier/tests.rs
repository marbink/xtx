use super::*;

const PT: usize = PAGE_TOKENS;
fn toks(conv: i32, pages: usize) -> Vec<i32> { (0..pages * PT).map(|i| conv * 1_000_000 + i as i32).collect() }

/// Pool plus a model of the memory: `mem[page]` = content id. Runs every plan like the device would.
/// The slot cache is modelled in whole pages: `map[cold page]` = page of the slot area that holds its copy.
struct Sim { p: KvPool, mem: Vec<u64>, dev: Vec<Vec<u32>>, want: Vec<Vec<u64>>, next: u64,
    map: Vec<Option<usize>>, hand: usize, rng: u64, copies: usize, moved: usize, lose: Lose }
/// signal of a plan that the model ignores, to prove that the checks see it
#[derive(Clone, Copy, PartialEq)]
enum Lose { Nothing, ColdNew, ResetSlots, IdleCopy }

impl Sim {
    fn new(hot: usize, cold: usize, area: usize, slots: usize, keep_new: usize) -> Sim {
        let p = KvPool::new_tiered_keep(hot, cold, area, 4096, slots, keep_new, 2, 2).unwrap();
        Sim { map: vec![None; cold], hand: 0, rng: 0x9E37_79B9, copies: 0, moved: 0, lose: Lose::Nothing, mem: vec![0; hot + cold], dev: vec![vec![]; slots], want: vec![vec![]; slots], next: 1, p }
    }
    fn run(&mut self, pl: &TierPlan) {
        // like the copy kernel: a step reads everything before it writes, and its last move comes first
        for step in independent_steps(&pl.moves) {
            let v: Vec<u64> = step.iter().map(|m| self.mem[m.0 as usize]).collect();
            for (&(_, d), x) in step.iter().zip(v).rev() { self.mem[d as usize] = x; }
        }
        self.moved += pl.moves.len();
        for &(s, l) in &pl.dirty { if l < self.dev[s].len() { self.dev[s][l] = self.p.slots[s].block_table[l]; } }
        // like `Q4::apply_plan`
        if pl.reset_slots && self.lose != Lose::ResetSlots { self.map.fill(None); }
        else if self.lose != Lose::ColdNew { for &c in &pl.cold_new { let i = c as usize - self.p.t().hot; self.map[i] = None; } }
    }
    /// Like the promote kernels: copy some cold pages of active slots into the slot area, FIFO.
    fn promote(&mut self) {
        let (hot, area) = (self.p.t().hot, self.p.t().slot_area);
        if area == 0 || !self.p.cold_active() { return; }
        let cold: Vec<usize> = (hot..self.p.num_pages).filter(|&c| self.p.refcnt[c] > 0).collect();
        for _ in 0..3 {
            self.rng ^= self.rng << 13; self.rng ^= self.rng >> 7; self.rng ^= self.rng << 17;
            let c = cold[(self.rng % cold.len() as u64) as usize];
            if self.map[c - hot].is_some() { continue; }
            let d = hot - area + self.hand;
            self.hand = (self.hand + 1) % area;
            for m in &mut self.map { if *m == Some(d) { *m = None; } }
            self.mem[d] = self.mem[c];
            self.map[c - hot] = Some(d);
            self.copies += 1;
        }
    }
    /// The attention reads a mapped cold page from its slot: the copy must be the page.
    fn check_slots(&self) {
        if !self.p.cold_active() { return; }
        let hot = self.p.t().hot;
        for (i, m) in self.map.iter().enumerate() {
            if let Some(d) = *m { assert_eq!(self.mem[d], self.mem[hot + i], "stale slot: cold page {} reads slot page {d}", hot + i); }
        }
    }
    /// grow like a prefill / decode step and write the added pages
    fn grow(&mut self, s: usize, pages: usize) -> Result<TierPlan> {
        let pl = self.p.ensure_slot_pages_tiered(s, pages * PT)?;
        self.run(&pl);
        for l in pl.added.clone() {
            let pg = self.p.slots[s].block_table[l];
            self.dev[s].push(pg);
            self.mem[pg as usize] = self.next;
            self.want[s].push(self.next);
            self.next += 1;
        }
        self.check();
        Ok(pl)
    }
    fn register(&mut self, s: usize, conv: i32) { let n = self.want[s].len(); self.p.register_full_pages(s, &toks(conv, n)); }
    fn release(&mut self, s: usize) -> Vec<u64> { self.p.release_slot(s); self.dev[s].clear(); let w = std::mem::take(&mut self.want[s]); self.check(); w }
    fn attach(&mut self, s: usize, conv: i32, content: &[u64]) -> usize {
        let (m, pl) = self.p.match_prefix_tiered(s, &toks(conv, content.len())).unwrap();
        self.run(&pl);
        self.dev[s] = self.p.slots[s].block_table.clone();
        self.want[s] = content[..m / PT].to_vec();
        self.check();
        m / PT
    }
    /// content, uploaded table, ownership, slot area, slot copies; then some new copies, as a forward pass makes them
    fn check(&mut self) {
        self.check_slots();
        self.check_pool();
        self.promote();
    }
    fn check_pool(&self) {
        let p = &self.p;
        let t = p.t();
        let mut refs = vec![0u16; p.num_pages];
        for (s, sp) in p.slots.iter().enumerate() {
            assert_eq!(self.dev[s], sp.block_table, "slot {s}: device table is stale");
            for (l, &pg) in sp.block_table.iter().enumerate() {
                refs[pg as usize] += 1;
                assert_eq!(self.mem[pg as usize], self.want[s][l], "slot {s} logical {l} page {pg}: wrong content");
                assert_eq!(t.logical[pg as usize] as usize, l);
            }
            let n = sp.block_table.len();
            for l in n.saturating_sub(t.tail_keep)..n { assert!(!p.is_cold(sp.block_table[l]) || sp.hashes[l].is_some(), "a writable page is cold"); }
        }
        assert_eq!(refs, p.refcnt);
        let mut own = vec![0; p.num_pages];
        for &f in p.free_pages.iter() { assert!(!p.is_cold(f)); own[f as usize] += 1; }
        for &f in &t.cold_free { assert!(p.is_cold(f)); own[f as usize] += 1; }
        for (h, &c) in t.copy.iter().enumerate().filter(|x| *x.1 != NONE) {
            assert!(p.is_cold(c) && p.refcnt[c as usize] == 0 && p.page_hash[c as usize].is_none());
            assert!(p.refcnt[h] > 0 || p.page_hash[h].is_some(), "copy of the free page {h}");
            assert_eq!(self.mem[h], self.mem[c as usize], "page {h}: its copy {c} differs");
            own[c as usize] += 1;
        }
        assert_eq!(t.n_copies, t.copy.iter().filter(|&&c| c != NONE).count());
        for i in 0..p.num_pages { if p.refcnt[i] > 0 || p.page_hash[i].is_some() { own[i] += 1; } }
        for (i, &o) in own.iter().enumerate() {
            let area = i >= t.hot - t.slot_area && i < t.hot;
            assert_eq!(o, usize::from(!(area && t.reserved)), "page {i}: lost or owned twice");
        }
        assert_eq!(p.cold_active(), (t.hot..p.num_pages).any(|i| p.refcnt[i] > 0));
        assert!(t.reserved || !p.cold_active(), "an active cold page needs the slot area");
        assert_eq!(p.prefix_cache.len(), p.page_hash.iter().flatten().count());
        for (h, &pg) in &p.prefix_cache { assert_eq!(p.page_hash[pg as usize], Some(*h)); }
        assert_eq!(p.available_pages(), p.num_pages() - p.stats().active_pages);
    }
}

#[test]
fn p2_restore_longer_than_vram_goes_straight_to_cold() {
    let mut s = Sim::new(64, 128, 16, 2, 8);
    let pl = s.grow(0, 150).unwrap();
    assert_eq!(pl.added, 0..150);
    let bt = s.p.slot_pages(0).to_vec();
    assert!(bt[142..].iter().all(|&g| g < 48), "the newest pages are hot, outside the slot area");
    assert_eq!(bt.iter().filter(|&&g| g >= 64).count(), 150 - 48);
    assert!(pl.moves.is_empty(), "nothing is copied for pages that are not written yet");
    assert_eq!(pl.cold_new.len(), 102);
}

#[test]
fn p3_idle_cold_pages_do_not_take_the_slot_area() {
    let mut s = Sim::new(64, 128, 16, 2, 8);
    s.grow(0, 60).unwrap();
    s.register(0, 1);
    s.release(0);
    // the warm conversation makes room; all 64 hot pages, slot area included, serve the active one
    s.grow(0, 64).unwrap();
    assert!(!s.p.cold_active());
    assert!(s.p.tier_stats().idle_cold > 0);
    assert!(s.p.slot_pages(0).iter().all(|&g| g < 64));
    // one page more needs the cold tier, and the release gives the area back
    s.grow(0, 65).unwrap();
    assert!(s.p.cold_active());
    s.release(0);
    assert!(!s.p.cold_active() && s.p.t().reserved, "the copies stay for the next turn");
    // a conversation that fits in VRAM gets the whole VRAM back
    s.grow(1, 64).unwrap();
    assert!(!s.p.cold_active() && !s.p.t().reserved);
    assert!(s.p.slot_pages(1).iter().all(|&g| g < 64));
}

#[test]
fn p4_idle_victims_are_the_oldest_logical_pages() {
    let mut s = Sim::new(64, 128, 16, 2, 8);
    s.grow(0, 60).unwrap();
    s.register(0, 1);
    let c = s.release(0);
    s.grow(1, 20).unwrap();
    assert_eq!(s.attach(0, 1, &c), 60);
    let bt = s.p.slot_pages(0).to_vec();
    let cold: Vec<usize> = (0..60).filter(|&l| bt[l] >= 64).collect();
    assert!(!cold.is_empty() && cold.iter().all(|&l| l < 52), "cold {cold:?}");
    assert_eq!(cold, (0..cold.len()).collect::<Vec<_>>());
}

#[test]
fn p9_full_cold_tier_evicts_the_lru_conversation_and_counts_free_pages() {
    let mut s = Sim::new(48, 48, 8, 2, 8);
    for conv in 1..=3 {
        s.grow(0, 40).unwrap();
        s.register(0, conv);
        s.release(0);
    }
    let st = s.p.stats();
    assert_eq!(st.free_pages, 0, "cache.rs must see that new pages cost cached ones");
    assert!(!s.p.has_prefix(&toks(1, 40)) && s.p.has_prefix(&toks(3, 40)));
    assert!(s.p.has_prefix(&toks(1, 4)), "the newest pages of the old conversation go first");
    s.grow(1, 88).unwrap();
    assert_eq!((s.p.available_pages(), s.p.num_pages()), (0, 88));
    assert!(s.grow(0, 1).is_err());
    s.check();
}

#[test]
fn p10_slot_area_is_never_counted() {
    let mut s = Sim::new(64, 128, 16, 2, 8);
    assert_eq!((s.p.num_pages(), s.p.available_pages(), s.p.stats().free_pages), (176, 176, 176));
    s.grow(0, 100).unwrap();
    assert_eq!((s.p.available_pages(), s.p.stats().free_pages), (76, 76));
    s.grow(1, 76).unwrap();
    assert_eq!(s.p.available_pages(), 0);
    assert!(s.grow(1, 77).is_err());
    s.release(0);
    assert_eq!(s.p.available_pages(), 100);
}

#[test]
fn shared_prefix_moves_once_and_updates_every_slot() {
    let mut s = Sim::new(64, 128, 16, 3, 8);
    s.grow(0, 40).unwrap();
    s.register(0, 1);
    let w = s.want[0].clone();
    assert_eq!(s.attach(1, 1, &w), 40);
    s.grow(1, 60).unwrap();
    let pl = s.grow(2, 60).unwrap();
    assert!(pl.moves.len() > 8);
    let both: HashSet<usize> = pl.dirty.iter().filter(|d| d.0 == 0).map(|d| d.1).collect();
    assert!(!both.is_empty() && both.iter().all(|l| pl.dirty.contains(&(1, *l))));
    s.release(0);
    s.release(1);
    // a branch that ends inside the demoted prefix
    assert_eq!(s.attach(0, 1, &w[..10]), 10);
}

#[test]
fn page_in_uses_idle_room_and_ends_the_reservation() {
    let mut s = Sim::new(64, 128, 16, 2, 8);
    s.grow(0, 60).unwrap();
    s.register(0, 1);
    let c = s.release(0);
    s.grow(1, 64).unwrap();
    s.release(1);
    assert_eq!(s.attach(0, 1, &c), 60);
    assert!(s.p.cold_active());
    let pl = s.p.page_in_tail(0).unwrap();
    s.run(&pl);
    s.check();
    assert!(s.p.slot_pages(0)[52..].iter().all(|&g| g < 64));
}

#[test]
fn recomputed_text_keeps_the_old_copy_until_it_is_evicted() {
    let mut s = Sim::new(64, 64, 16, 2, 8);
    s.grow(0, 50).unwrap();
    s.register(0, 1);
    let old = s.release(0);
    // the same text again, without a match (no snapshot to resume from)
    s.grow(0, 55).unwrap();
    s.register(0, 1);
    assert_eq!(s.attach(1, 1, &old), 50, "the first copy keeps the entries");
    s.release(1);
    // room for 40 pages costs old copies; the slot's own pages take over their entries
    s.grow(1, 40).unwrap();
    assert!(s.p.has_prefix(&toks(1, 55)));
    s.release(0);
    assert!(s.p.has_prefix(&toks(1, 55)));
}

#[test]
fn a_set_that_fits_becomes_resident_again_on_a_warm_server() {
    let mut s = Sim::new(64, 128, 16, 3, 8);
    s.p.tm().stale = std::time::Duration::ZERO;
    let mut c = vec![];
    for (conv, n) in [(1, 40), (2, 28), (3, 28)] {
        s.grow(0, n).unwrap();
        s.register(0, conv);
        c.push(s.release(0));
    }
    let back = |s: &mut Sim, slot: usize, conv: i32| {
        assert_eq!(s.attach(slot, conv, &c[conv as usize - 1]), c[conv as usize - 1].len());
        let pl = s.p.page_in_tail(slot).unwrap();
        s.run(&pl);
        s.check();
    };
    back(&mut s, 0, 2);
    back(&mut s, 1, 3);
    assert!(!s.p.cold_active(), "56 active pages fit in 64");
    s.grow(0, 32).unwrap();
    s.grow(1, 32).unwrap();
    assert!(!s.p.cold_active() && s.p.slot_pages(0).iter().chain(s.p.slot_pages(1)).all(|&g| g < 64));
}

#[test]
fn tiny_configurations_are_refused() {
    assert!(KvPool::new_tiered(600, 4096, 512, 4096, 4).is_err());
    assert!(KvPool::new_tiered(3968, 256, 512, 4096, 4).is_err());
    assert!(KvPool::new_tiered(3968, 0, 512, 4096, 4).is_err());
    let p = KvPool::new_tiered(3968, 4224, 512, 4096, 4).unwrap();
    assert_eq!(p.num_pages(), 7680);
}

/// random work of a server against the memory model (growth, restores, branches, cancels); `check` runs after each step
#[test]
fn random_ops_keep_every_page() { random_ops(Lose::Nothing); }

#[test]
#[should_panic(expected = "stale slot")]
fn random_ops_notice_a_lost_cold_new() { random_ops(Lose::ColdNew); }

#[test]
#[should_panic(expected = "stale slot")]
fn random_ops_notice_a_lost_reset_slots() { random_ops(Lose::ResetSlots); }

#[test]
#[should_panic(expected = "differs")]
fn random_ops_notice_a_lost_idle_copy() { random_ops(Lose::IdleCopy); }

fn random_ops(lose: Lose) {
    let (mut demoted, mut attached_cold, mut paged_in, mut copies, mut made) = (0, 0, 0, 0, 0);
    for seed in 1..=150u64 {
        let mut r = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15);
        let mut rnd = |n: usize| { r ^= r << 13; r ^= r >> 7; r ^= r << 17; (r % n as u64) as usize };
        let mut s = Sim::new(56 + rnd(40), 32 + rnd(100), rnd(24), 4, 1 + rnd(20));
        s.lose = lose;
        if seed % 2 == 0 { s.p.tm().stale = std::time::Duration::ZERO; }
        let mut tk: Vec<Vec<i32>> = vec![vec![]; 4];
        let mut saved: Vec<(Vec<i32>, Vec<u64>)> = vec![];
        for _ in 0..400 {
            let k = rnd(4);
            match rnd(11) {
                10 => {
                    let (used, cached) = (s.p.stats(), s.p.prefix_cache.len());
                    let pl = s.p.copy_idle(1 + rnd(40));
                    if lose != Lose::IdleCopy { s.run(&pl); }
                    s.check();
                    made += pl.moves.len();
                    assert_eq!((s.p.stats(), s.p.prefix_cache.len()), (used, cached), "a copy costs nothing");
                }
                0..=5 => {
                    let have = s.want[k].len();
                    let add = if rnd(8) == 0 { 1 + rnd(120) } else { 1 + rnd(6) };
                    let fits = add <= s.p.available_pages();
                    // new text: every added page has its own tokens
                    let first = s.next;
                    let res = s.grow(k, have + add);
                    assert_eq!(res.is_ok(), fits, "seed {seed}");
                    if let Ok(pl) = res {
                        demoted += pl.moves.len();
                        for i in 0..add as u64 { tk[k].extend(std::iter::repeat_n((first + i) as i32, PT)); }
                    }
                }
                6 | 7 => {
                    if s.want[k].is_empty() { continue; }
                    // else: cancelled before its new pages were registered
                    if rnd(4) != 0 { s.p.register_full_pages(k, &tk[k]); saved.push((tk[k].clone(), s.want[k].clone())); }
                    s.release(k);
                    tk[k].clear();
                }
                _ => {
                    if !s.want[k].is_empty() || saved.is_empty() { continue; }
                    let (t, w) = saved[rnd(saved.len())].clone();
                    let n = 1 + rnd(w.len());
                    let (m, pl) = s.p.match_prefix_tiered(k, &t[..n * PT]).unwrap();
                    s.run(&pl);
                    s.dev[k] = s.p.slots[k].block_table.clone();
                    s.want[k] = w[..m / PT].to_vec();
                    tk[k] = t[..m].to_vec();
                    s.check();
                    attached_cold += usize::from(s.p.cold_active());
                    let pl = s.p.page_in_tail(k).unwrap();
                    s.run(&pl);
                    paged_in += pl.moves.len();
                    s.check();
                }
            }
        }
        for k in 0..4 { s.release(k); }
        assert_eq!(s.p.available_pages(), s.p.num_pages(), "seed {seed}: leak");
        copies += s.copies;
    }
    assert!(demoted > 1000 && attached_cold > 100 && paged_in > 100 && copies > 1000 && made > 1000, "the test no longer covers the tiers: {demoted} {attached_cold} {paged_in} {copies} {made}");
}

#[test]
fn steps_keep_the_result_of_the_order() {
    let mut r = 0x9E37_79B9_7F4A_7C15u64;
    let mut rnd = |n: u64| { r ^= r << 13; r ^= r >> 7; r ^= r << 17; (r % n) as u32 };
    for _ in 0..300 {
        let moves: Vec<(u32, u32)> = (0..60).map(|_| (rnd(40), rnd(40))).filter(|m| m.0 != m.1).collect();
        let mut a: Vec<u32> = (0..40).collect();
        let mut b = a.clone();
        for &(s, d) in &moves { a[d as usize] = a[s as usize]; }
        for step in independent_steps(&moves) {
            let touched: Vec<u32> = step.iter().map(|m| m.1).collect();
            assert!(step.iter().all(|m| !touched.contains(&m.0)), "a step reads a page that it writes");
            assert_eq!(touched.iter().collect::<HashSet<_>>().len(), touched.len(), "a step writes a page twice");
            for &(s, d) in &step { b[d as usize] = b[s as usize]; }
        }
        assert_eq!(a, b);
    }
}

/// two conversations that do not fit together, with idle time between the turns
#[test]
fn copies_made_while_idle_replace_the_transfers_of_a_return() {
    let run = |idle: bool| {
        let mut s = Sim::new(64, 128, 16, 2, 8);
        let mut c = vec![];
        for conv in 1..=2 { s.grow(0, 56).unwrap(); s.register(0, conv); c.push(s.release(0)); }
        while idle {
            let pl = s.p.copy_idle(5);
            if pl.moves.is_empty() { break; }
            s.run(&pl);
            s.check();
        }
        let before = s.moved;
        assert_eq!(s.attach(0, 1, &c[0]), 56);
        let pl = s.p.page_in_tail(0).unwrap();
        s.run(&pl);
        s.check();
        let out = pl.moves.iter().filter(|m| m.1 >= 64).count();
        (s.moved - before, out, c, s)
    };
    let (n, _, _, _) = run(false);
    let (m, out, c, mut s) = run(true);
    assert_eq!(out, 0, "nothing is written to RAM");
    assert!(m <= 8 && n >= m + 16, "{n} pages without idle time, {m} with");
    // back again: the pages that came in kept their copies
    s.release(0);
    let before = s.moved;
    assert_eq!(s.attach(0, 2, &c[1]), 56);
    let pl = s.p.page_in_tail(0).unwrap();
    s.run(&pl);
    s.check();
    assert!(pl.moves.iter().all(|m| m.1 < 64) && s.moved - before <= 8);
}

#[test]
fn copies_give_way_to_pages_and_conversations() {
    let mut s = Sim::new(64, 64, 16, 2, 8);
    s.grow(0, 60).unwrap();
    s.register(0, 1);
    let c = s.release(0);
    let pl = s.p.copy_idle(1000);
    assert_eq!(pl.moves.len(), 60);
    s.run(&pl);
    s.check();
    assert_eq!((s.p.tier_stats().copies, s.p.stats().free_pages), (60, 112 - 60));
    assert!(s.p.copy_idle(1000).moves.is_empty());
    // the second conversation takes the VRAM, then the copies' room; the first stays cached as long as there is room at all
    s.grow(1, 52).unwrap();
    assert!(s.p.has_prefix(&toks(1, 60)));
    assert_eq!(s.p.available_pages(), 60);
    s.grow(1, 112).unwrap();
    assert_eq!((s.p.available_pages(), s.p.tier_stats().copies), (0, 0));
    s.release(1);
    let m = s.attach(0, 1, &c);
    assert!(m < 60);
}

/// Several long conversations, then two larger ones that fit the pool: how many prompts are read again from zero.
fn reread(hot: usize, cold: usize, area: usize, idle: usize, first: &[usize], then: &[usize], same: bool) -> usize {
    let mut p = KvPool::new_tiered(hot, cold, area, 4096, 3).unwrap();
    let mut lost = 0;
    let mut round = |p: &mut KvPool, base: i32, len: &[usize], turn: usize| {
        let n: Vec<usize> = len.iter().map(|l| l + 4 * turn).collect();
        let t: Vec<Vec<i32>> = n.iter().enumerate().map(|(i, &n)| toks(base + i as i32, n + 4)).collect();
        let mut from = vec![0; n.len()];
        for s in 0..n.len() {
            let old = if turn == 0 { 0 } else { n[s] - 4 };
            if old > 0 && p.has_prefix(&t[s][..old * PT]) { from[s] = p.match_prefix_tiered(s, &t[s][..old * PT]).unwrap().0 / PT; p.page_in_tail(s).unwrap(); }
            if turn > 0 && from[s] == 0 { lost += 1; }
        }
        for s in 0..n.len() {
            let mut k = from[s];
            while k < n[s] { k = (k + 8).min(n[s]); p.ensure_slot_pages_tiered(s, k * PT).unwrap(); if k % 256 == 0 { p.register_full_pages(s, &t[s][..k * PT]); } }
            p.register_full_pages(s, &t[s][..n[s] * PT]);
            for k in 1..=4 { p.ensure_slot_pages_tiered(s, (n[s] + k) * PT).unwrap(); }
            p.register_full_pages(s, &t[s]); p.release_slot(s);
        }
        for _ in 0..idle { p.copy_idle(32); }
    };
    for turn in 0..3 { if !first.is_empty() { round(&mut p, 1, first, turn); } }
    for turn in 0..4 { round(&mut p, if same { 1 } else { 11 }, then, turn); }
    lost
}
/// Two conversations that fit the pool are not read again because of older ones, also when they start with the same text.
#[test]
fn recent_conversations_stay() {
    for (hot, cold) in [(4096, 4096), (6400, 1792)] {
        for idle in [0, 5, 100] {
            assert_eq!(reread(hot, cold, 512, idle, &[], &[3650, 3650], false), 0);
            for same in [false, true] {
                let n = reread(hot, cold, 512, idle, &[1880, 1870, 1920], &[3650, 3650], same);
                println!("idle {idle} hot {hot} same {same}: read again {n}");
                assert!(n == 0 || std::env::var("SIM_ALL").is_ok(), "{n} prompts read again (hot {hot}, idle {idle}, same {same})");
            }
        }
    }
}

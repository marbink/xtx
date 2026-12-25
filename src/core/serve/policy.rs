//! Pure policies of the multi-slot server (no GPU, no model): admission order against the KV pool, snapshot dominance and
//! victim selection of the prompt cache, host-RAM eviction planning. They work on plain numbers and token lists, so the unit
//! tests below pin their decisions.
use crate::core::serve::http::{lcp, SnapKind};

pub(crate) fn admission_pick_index(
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
pub(crate) struct SnapMeta<'a> {
    pub(crate) pos: usize,
    pub(crate) valid: bool,
    pub(crate) live: bool,
    pub(crate) toks: &'a [i32],
    pub(crate) used: u64,
    pub(crate) kind: SnapKind,
}

pub(crate) fn is_snap_dominated(snaps: &[SnapMeta<'_>], i: usize) -> bool {
    let s = &snaps[i];
    if !s.live { return false; }
    snaps.iter().enumerate().any(|(j, o)| j != i && o.live && o.pos > s.pos && o.toks[..s.pos] == s.toks[..])
}

pub(crate) fn branch_lcp<'a>(prompt: &[i32], candidates: impl IntoIterator<Item = &'a [i32]>) -> usize {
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

pub(crate) fn find_superseded_end(snaps: &[SnapMeta<'_>], toks: &[i32]) -> Option<usize> {
    let pos = toks.len();
    snaps.iter().enumerate()
        .filter(|(_, s)| s.live && s.kind == SnapKind::End && s.pos > 0 && s.pos < pos && toks[..s.pos] == s.toks[..])
        .max_by_key(|(_, s)| (s.pos, s.used))
        .map(|(i, _)| i)
}

/// The pool slot for a new End snapshot of `toks`: (slot, replaced in place, victim tier). The previous End of the same
/// conversation is kept (a later prompt can diverge between the two) when it is at least `keep_gap` tokens after the
/// next shorter live snapshot of that prefix and a slot is free, dead or redundant (tier <= 4). If not, it is replaced
/// in place, so a kept End never costs another conversation its snapshot.
pub(crate) fn pick_end_slot(snaps: &[SnapMeta<'_>], toks: &[i32], keep_gap: usize, small_end_min: usize) -> (usize, bool, u8) {
    let (vi, vt) = pick_snap_slot(snaps, SnapKind::End, small_end_min);
    let Some(prev) = find_superseded_end(snaps, toks) else { return (vi, false, vt); };
    let ppos = snaps[prev].pos;
    let below = snaps.iter()
        .filter(|s| s.live && s.pos < ppos && s.toks[..] == toks[..s.pos])
        .map(|s| s.pos).max().unwrap_or(0);
    if ppos - below >= keep_gap && vt <= 4 { (vi, false, vt) } else { (prev, true, 0) }
}

pub(crate) fn snap_slot_tier(snaps: &[SnapMeta<'_>], i: usize, over_anchor_cap: bool, small_end_min: usize) -> u8 {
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

pub(crate) fn pick_snap_slot(snaps: &[SnapMeta<'_>], incoming: SnapKind, small_end_min: usize) -> (usize, u8) {
    let n = snaps.len();
    let max_anchors = if n <= 4 { (n / 2).max(1) } else { (n * 3 / 8).max(2) };
    let n_anchor = snaps.iter().filter(|s| s.live && s.kind.anchor()).count();
    let over_anchor_cap = n_anchor + usize::from(incoming.anchor()) > max_anchors;
    let best = (0..n)
        .min_by_key(|&i| (snap_slot_tier(snaps, i, over_anchor_cap, small_end_min), snaps[i].used, snaps[i].pos))
        .unwrap();
    (best, snap_slot_tier(snaps, best, over_anchor_cap, small_end_min))
}

pub(crate) fn should_skip_small_end(kind: SnapKind, pos: usize, replaced_in_place: bool, victim_tier: u8, small_end_min: usize) -> bool {
    kind == SnapKind::End && !replaced_in_place && pos < small_end_min && victim_tier >= 7
}

pub(crate) struct HostMeta {
    pub(crate) used: u64,
    pub(crate) pages: usize,
    pub(crate) protected: bool,
    pub(crate) superseded: bool,
}

pub(crate) fn plan_host_eviction(entries: &[HostMeta], free_pages: usize, need: usize, incoming_used: u64, respect_lru: bool) -> Option<(Vec<usize>, Vec<usize>)> {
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

#[cfg(test)]
mod tests {
    use super::*;
    /// the "small End snapshot" threshold of the tests (the server takes it from its anchor settings)
    const SMALL_END_MIN: usize = 2048;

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
        assert_eq!(pick_snap_slot(&snaps, SnapKind::Branch, SMALL_END_MIN).0, 0);
        // A 6th End leaves anchors at 3 <= max_anchors -> evicts LRU End (slot 5)
        assert_eq!(pick_snap_slot(&snaps, SnapKind::End, SMALL_END_MIN).0, 5);

        // Truly dominated End (strict prefix of another live End) is evicted before non-dominated Ends
        let prefix_of_4 = (5000..5050).collect::<Vec<i32>>();
        let mut dom_snaps = snaps.clone();
        dom_snaps[4] = mk(&prefix_of_4, true, true, 99, SnapKind::End);
        assert_eq!(pick_snap_slot(&dom_snaps, SnapKind::End, SMALL_END_MIN).0, 4);

        // Dead (!live) slot always wins over live slots
        let mut dead_snaps = snaps;
        dead_snaps[6] = mk(&end_seqs[3], true, false, 999, SnapKind::End);
        assert_eq!(pick_snap_slot(&dead_snaps, SnapKind::End, SMALL_END_MIN).0, 6);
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
        assert_eq!(pick_snap_slot(&pool_with_tiny, SnapKind::End, SMALL_END_MIN), (7, 6));
        // Incoming 4th anchor still respects max_anchors=3 and evicts oldest anchor (tier 5, slot 0)
        assert_eq!(pick_snap_slot(&pool_with_tiny, SnapKind::Branch, SMALL_END_MIN), (0, 5));

        // Full pool of 3 anchors + 5 large Ends (all >= SMALL_END_MIN)
        let mut full_large_pool = pool_with_tiny;
        full_large_pool[7] = mk(&large4, 5, SnapKind::End);
        let (victim_idx, victim_tier) = pick_snap_slot(&full_large_pool, SnapKind::End, SMALL_END_MIN);
        assert_eq!((victim_idx, victim_tier), (3, 8));
        assert!(should_skip_small_end(SnapKind::End, 1031, false, victim_tier, SMALL_END_MIN));
        assert!(!should_skip_small_end(SnapKind::End, 1031, true, 0, SMALL_END_MIN));
        assert!(!should_skip_small_end(SnapKind::End, 4096, false, victim_tier, SMALL_END_MIN));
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
    fn pick_end_slot_keeps_the_previous_end_only_on_redundant_slots() {
        let doc: Vec<i32> = (0..4095).collect();
        let next: Vec<i32> = (0..4200).collect();
        let near: Vec<i32> = (0..5000).collect();
        let next2: Vec<i32> = (0..5100).collect();
        let other: Vec<i32> = (90_000..96_000).collect();
        let none: Vec<i32> = vec![];
        fn mk(toks: &[i32], valid: bool, used: u64, kind: SnapKind) -> SnapMeta<'_> {
            SnapMeta { pos: toks.len(), valid, live: valid, toks, used, kind }
        }
        let free = mk(&none, false, 0, SnapKind::End);
        // document D, then D + question: D is kept, the new End goes to the free slot
        let one = [mk(&doc, true, 1, SnapKind::End), free];
        assert_eq!(pick_end_slot(&one, &next, SMALL_END_MIN, SMALL_END_MIN), (1, false, 0));
        // the previous End is only 905 tokens after D: replaced in place
        let two = [mk(&doc, true, 1, SnapKind::End), mk(&near, true, 2, SnapKind::End), free];
        assert_eq!(pick_end_slot(&two, &next2, SMALL_END_MIN, SMALL_END_MIN), (1, true, 0));
        // no redundant slot: the other conversation keeps its snapshot
        let full = [mk(&doc, true, 2, SnapKind::End), mk(&other, true, 1, SnapKind::End)];
        assert_eq!(pick_end_slot(&full, &next, SMALL_END_MIN, SMALL_END_MIN), (0, true, 0));
        // another conversation: the plain victim choice
        assert_eq!(pick_end_slot(&one, &other, SMALL_END_MIN, SMALL_END_MIN), (1, false, 0));
    }

    /// the Interval snapshots of one long prompt cost a full pool of live Ends one slot at most, and the last one stays with the End
    #[test]
    fn interval_snapshots_take_one_slot_of_a_full_pool() {
        let doc: Vec<i32> = (0..50000).collect();
        let ends: Vec<Vec<i32>> = (0..4).map(|k| vec![100_000 + k; 9000]).collect();
        let run = |mut pool: Vec<(Vec<i32>, SnapKind)>| {
            for (n, kind) in [(7000, SnapKind::Interval), (14000, SnapKind::Interval), (21000, SnapKind::Interval), (50000, SnapKind::End)] {
                let m: Vec<SnapMeta<'_>> = pool.iter().enumerate()
                    .map(|(i, (t, k))| SnapMeta { pos: t.len(), valid: !t.is_empty(), live: !t.is_empty(), toks: t, used: i as u64, kind: *k }).collect();
                let i = if kind == SnapKind::End { pick_end_slot(&m, &doc[..n], SMALL_END_MIN, SMALL_END_MIN).0 } else { pick_snap_slot(&m, kind, SMALL_END_MIN).0 };
                pool[i] = (doc[..n].to_vec(), kind);
            }
            let mut v: Vec<usize> = pool.iter().map(|(t, _)| t.len()).collect();
            v.sort();
            v
        };
        assert_eq!(run(ends.iter().map(|t| (t.clone(), SnapKind::End)).collect()), [9000, 9000, 9000, 50000]);
        assert_eq!(run(vec![(vec![], SnapKind::End); 2]), [21000, 50000]);
        assert_eq!(run(vec![(vec![], SnapKind::End); 4]), [7000, 14000, 21000, 50000]);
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

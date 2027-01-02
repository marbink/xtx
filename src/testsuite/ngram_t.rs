//! Tier 0: n-gram / suffix drafter (ngdraft.rs) against a brute-force reference on random token streams (small
//! alphabets, so matches are frequent), grown one token at a time and edited (rebuild path).
use super::util::Rng;
use crate::core::spec::ngdraft::{NgCost, NgDraft};

/// the plain prompt-lookup rule: for k = kmax..kmin, the most recent earlier occurrence of the last k tokens of ctx
/// (ending at most at len - 2); the proposal = up to d tokens after it
fn brute(ctx: &[i32], kmax: usize, kmin: usize, d: usize) -> Vec<i32> {
    let len = ctx.len();
    for k in (kmin..=kmax).rev() {
        if len < k + 1 { continue; }
        let q = &ctx[len - k..];
        for p in (k - 1..=len - 2).rev() {
            if &ctx[p + 1 - k..=p] == q { return ctx[p + 1..(p + 1 + d).min(len)].to_vec(); }
        }
    }
    vec![]
}

#[test]
fn plain_lookup_equals_brute_force() {
    for (seed, alpha, kmax, kmin, d) in [(1u64, 3usize, 4usize, 2usize, 4usize), (2, 5, 4, 2, 7), (3, 2, 3, 1, 3), (4, 8, 2, 2, 5), (5, 4, 4, 1, 1)] {
        let mut r = Rng::new(seed);
        let mut ng = NgDraft::with_kmin(d, kmax, kmin, NgCost::default()).with_suffix(false);
        let mut hist: Vec<i32> = vec![];
        for step in 0..600 {
            // mostly appends; sometimes an edit of the history (new request) that forces a rebuild
            if step % 97 == 96 && hist.len() > 10 { let cut = r.below(hist.len()); hist.truncate(cut); ng.reset(); }
            let pending = r.below(alpha) as i32;
            let got = ng.lookup(&hist, pending);
            let mut ctx = hist.clone(); ctx.push(pending);
            assert_eq!(got, brute(&ctx, kmax, kmin, d), "seed {seed} step {step} ctx len {}", ctx.len());
            hist.push(pending);
        }
    }
}

#[test]
fn suffix_proposals_are_real_continuations() {
    // SuffixDecoding mode: every proposal must follow an earlier occurrence (in the context or in a recorded response)
    // of at least the last kmin tokens, never exceed d, and stay <= 4 tokens unless the match is long
    let (d, kmax, kmin) = (7usize, 4usize, 2usize);
    let mut r = Rng::new(11);
    let mut ng = NgDraft::with_kmin(d, kmax, kmin, NgCost::default()).with_suffix(true);
    let resp: Vec<i32> = (0..200).map(|_| r.below(4) as i32).collect();
    ng.record_response(&resp);
    let mut hist: Vec<i32> = vec![];
    let mut n_prop = 0;
    for step in 0..800 {
        let pending = r.below(4) as i32;
        let p = ng.lookup(&hist, pending);
        let mut ctx = hist.clone(); ctx.push(pending);
        assert!(p.len() <= d, "step {step}: proposal longer than d");
        if !p.is_empty() {
            n_prop += 1;
            let q = &ctx[ctx.len() - kmin..];
            let follows = |src: &[i32], upto: usize| (kmin..=upto).any(|j| j + p.len() <= src.len() && &src[j - kmin..j] == q && src[j..j + p.len()] == p[..]);
            assert!(follows(&ctx, ctx.len() - 1) || follows(&resp, resp.len()), "step {step}: proposal {p:?} is not a continuation of the last {kmin} tokens");
        }
        hist.push(pending);
    }
    assert!(n_prop > 100, "too few proposals ({n_prop}): the test does not exercise the drafter");
}

#[test]
fn gate_and_observe_bookkeeping() {
    let mut ng = NgDraft::with_kmin(4, 4, 2, NgCost::default());
    assert!(!ng.worth(0));
    // a repeating stream: proposals are made, accepted, and counted
    let pat = [5, 6, 7, 8, 9];
    let mut hist: Vec<i32> = vec![];
    for i in 0..60 {
        let pending = pat[i % pat.len()];
        let prop = ng.propose(&hist, pending, 100);
        let after: Vec<i32> = (1..=3).map(|k| pat[(i + k) % pat.len()]).collect();
        if let Some(p) = &prop { assert!(p.iter().all(|t| (0..100).contains(t))); }
        ng.observe(&after, 2);
        hist.push(pending);
    }
    assert!(ng.ng_rounds > 0, "no n-gram round on a perfectly periodic stream");
    assert_eq!(ng.ng_rounds + ng.mtp_rounds, 60);
    // out-of-vocabulary ids cut the proposal
    let mut ng = NgDraft::with_kmin(4, 2, 2, NgCost::default());
    ng.always = true;
    let h = [1, 2, 500, 3, 1];
    let p = ng.propose(&h, 2, 100).unwrap_or_default();
    assert!(p.iter().all(|t| (0..100).contains(t)));
}

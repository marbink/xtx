//! Prompt-lookup (n-gram) drafting for the Qwen4 speculative driver (docs/QWEN4.md section 20, probe 2; idea N1).
//! Host-only: an index of the committed context (prompt + generated tokens) proposes up to D draft tokens, a gate decides
//! per round whether the proposal replaces the MTP drafts. The proposals are verified by the same exact batched verify
//! as the MTP drafts (the forced-draft path of `Spec::round`), so the emitted tokens never depend on this module; only
//! the speed does.
use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};

/// Fast non-cryptographic hasher for integer n-gram keys (`u128`), avoiding SipHash overhead on 100k+ prompts.
#[derive(Default)]
struct FxHasher(u64);
impl Hasher for FxHasher {
    #[inline]
    fn finish(&self) -> u64 { self.0 }
    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes { self.0 = (self.0.rotate_left(5) ^ b as u64).wrapping_mul(0x517cc1b727220a95); }
    }
    #[inline]
    fn write_u128(&mut self, i: u128) {
        let lo = i as u64;
        let hi = (i >> 64) as u64;
        self.0 = (self.0.rotate_left(5) ^ lo).wrapping_mul(0x517cc1b727220a95);
        self.0 = (self.0.rotate_left(5) ^ hi).wrapping_mul(0x517cc1b727220a95);
    }
}
type FxMap<K, V> = HashMap<K, V, BuildHasherDefault<FxHasher>>;

/// cost model (ms) of the gate: a plain 1-row step, each extra verify row, one MTP round (fitted to current Qwen4 7900 XTX)
#[derive(Clone, Copy, Debug)]
pub struct NgCost { pub plain: f64, pub row: f64, pub mtp_round: f64 }
impl Default for NgCost { fn default() -> Self { NgCost { plain: 5.65, row: 0.55, mtp_round: 7.50 } } }

/// SuffixDecoding switch (`XTX_Q4_SUFFIX`, default on; `0` = off): occurrence chains (up to 32-token
/// backward suffix extension) + persistent cross-turn assistant response ring (preserved across `reset()`).
pub fn suffix_on() -> bool {
    static B: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *B.get_or_init(|| std::env::var("XTX_Q4_SUFFIX").map(|v| v != "0").unwrap_or(true))
}

/// Minimum suffix match length required to propose deeper drafts (> 4, up to `self.d = 7`).
fn suffix_min_ext() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("XTX_Q4_SUFFIX_MINEXT").ok().and_then(|s| s.parse().ok()).unwrap_or(8))
}

const SUFFIX_MAX_CHAIN: usize = 32;
const SUFFIX_MAX_EXT: usize = 32;
const RESP_RING_CAP: usize = 65_536;

/// the most recent earlier occurrence of every k-gram (k <= 4, packed in a u128): continuation index = position after it
struct Idx { k: usize, map: FxMap<u128, u32>, prev: Vec<u32>, upto: usize, chain: bool }
fn key(g: &[i32]) -> u128 { g.iter().fold(0u128, |a, &t| (a << 32) | t as u32 as u128) }
impl Idx {
    fn new(k: usize, chain: bool) -> Self { Idx { k, map: FxMap::default(), prev: Vec::new(), upto: 0, chain } }
    /// index every k-gram that ends at a position <= len - 2 of ctx (the query gram ending at len - 1 is not its own match)
    fn advance(&mut self, ctx: &[i32]) {
        let len = ctx.len();
        let add = len.saturating_sub(self.upto + self.k);
        if add > 0 {
            self.map.reserve(add);
            if self.chain { self.prev.reserve(add); }
        }
        while self.upto + self.k + 1 <= len {
            let j = (self.upto + self.k) as u32;
            let old = self.map.insert(key(&ctx[self.upto..self.upto + self.k]), j).unwrap_or(0);
            if self.chain { self.prev.push(old); }
            self.upto += 1;
        }
    }
    /// index every valid k-gram in a cross-turn response buffer (skipping sentinel < 0 boundaries)
    fn advance_resp(&mut self, buf: &[i32]) {
        let len = buf.len();
        let add = len.saturating_sub(self.upto + self.k);
        if add > 0 {
            self.map.reserve(add);
            if self.chain { self.prev.reserve(add); }
        }
        while self.upto + self.k < len {
            let g = &buf[self.upto..self.upto + self.k];
            let next_tok = buf[self.upto + self.k];
            if next_tok >= 0 && g.iter().all(|&t| t >= 0) {
                let j = (self.upto + self.k) as u32;
                let old = self.map.insert(key(g), j).unwrap_or(0);
                if self.chain { self.prev.push(old); }
            } else if self.chain {
                self.prev.push(0);
            }
            self.upto += 1;
        }
    }
    fn query(&self, ctx: &[i32]) -> Option<usize> {
        let len = ctx.len();
        if len < self.k + 1 { return None; }
        self.map.get(&key(&ctx[len - self.k..])).map(|&j| j as usize)
    }
    /// Walk up to SUFFIX_MAX_CHAIN occurrences of the k-gram ending at `query` and pick the longest backward suffix match.
    /// Ties go to the most recent occurrence (chain walks newest -> oldest).
    fn query_best(&self, corpus: &[i32], query: &[i32]) -> Option<(usize, usize)> {
        let qlen = query.len();
        if qlen < self.k { return None; }
        let g = &query[qlen - self.k..];
        if g.iter().any(|&t| t < 0) { return None; }
        let mut cur = *self.map.get(&key(g))? as usize;
        if !self.chain {
            return (cur < corpus.len() && corpus[cur] >= 0).then_some((self.k, cur));
        }
        let mut best_len = 0usize;
        let mut best_j = 0usize;
        for _ in 0..SUFFIX_MAX_CHAIN {
            if cur == 0 || cur >= corpus.len() { break; }
            if corpus[cur] >= 0 {
                let mut m = self.k;
                while m < SUFFIX_MAX_EXT && m < cur && m < qlen {
                    let c = corpus[cur - 1 - m];
                    if c < 0 || c != query[qlen - 1 - m] { break; }
                    m += 1;
                }
                if m > best_len {
                    best_len = m;
                    best_j = cur;
                    if best_len == SUFFIX_MAX_EXT { break; }
                }
            }
            let p_idx = cur - self.k;
            if p_idx >= self.prev.len() { break; }
            let nxt = self.prev[p_idx] as usize;
            if nxt == 0 || nxt >= cur { break; }
            cur = nxt;
        }
        (best_len > 0).then_some((best_len, best_j))
    }
}

pub struct NgDraft {
    /// back-off orders, largest first (4, 3, 2)
    idx: Vec<Idx>,
    /// the context the index was built on (committed tokens + the pending one)
    ctx: Vec<i32>,
    /// force a full prefix comparison on the next `sync()` (set by `reset()` across requests so multi-turn
    /// prefix extensions reuse `idx` incrementally while edited/different prompts trigger a clean rebuild)
    check_full: bool,
    /// PEAK-4: persistent cross-turn assistant response ring & index (preserved across `reset()`)
    pub suffix: bool,
    resp_buf: Vec<i32>,
    resp_idx: Vec<Idx>,
    /// maximum proposal length
    pub d: usize,
    pub cost: NgCost,
    /// XTX_Q4_NGRAM_GATE=always: every proposal is used (identity / stress tests); default: the gate
    pub always: bool,
    /// EMA (0.3) of the accepted length of recent proposals, scored after the fact (also when MTP drafted)
    ema: f64,
    /// EMA of the tokens emitted per MTP round (the gate's MTP rate)
    mtp_tpr: f64,
    // statistics of this generation
    pub ng_rounds: u64, pub mtp_rounds: u64, pub ng_tokens: u64, pub mtp_tokens: u64,
    /// accepted draft count histogram of the n-gram rounds
    pub hist: [u64; 8],
    /// cumulative over generations: n-gram rounds, MTP rounds, tokens emitted by each (server info)
    pub tot: [u64; 4],
    pending_prop: Vec<i32>,
    used: bool,
    rng: u64,
}

fn ngsync_full() -> bool { static B: std::sync::OnceLock<bool> = std::sync::OnceLock::new(); *B.get_or_init(|| std::env::var("XTX_Q4_NGSYNC_FULL").map(|v| v == "1").unwrap_or(false)) }

impl NgDraft {
    #[cfg(test)]
    pub fn new(d: usize, kmax: usize, cost: NgCost) -> Self { Self::with_kmin(d, kmax, 2.min(kmax), cost) }
    pub fn with_kmin(d: usize, kmax: usize, kmin: usize, cost: NgCost) -> Self {
        let kmax = kmax.clamp(1, 4);
        let kmin = kmin.clamp(1, kmax);
        NgDraft { idx: (kmin..=kmax).rev().map(|k| Idx::new(k, false)).collect(), ctx: vec![], check_full: false,
                  suffix: false, resp_buf: vec![], resp_idx: (kmin..=kmax).rev().map(|k| Idx::new(k, true)).collect(),
                  d: d.clamp(1, 7), cost, always: false, ema: 1.0, mtp_tpr: 2.59,
                  ng_rounds: 0, mtp_rounds: 0, ng_tokens: 0, mtp_tokens: 0, hist: [0; 8], tot: [0; 4], pending_prop: vec![], used: false, rng: 1 }
    }
    pub fn with_suffix(mut self, on: bool) -> Self {
        self.suffix = on;
        for i in self.idx.iter_mut() { *i = Idx::new(i.k, on); }
        self.ctx.clear();
        self
    }
    /// Enabled by default (XTX_Q4_NGRAM=0 turns it off; --ngram forces it on); XTX_Q4_NGRAM_D (7 with SuffixDecoding, else 4),
    /// XTX_Q4_NGRAM_K (4, back-off down to 2), XTX_Q4_NGRAM_COST=plain,row,mtp_round (ms)
    pub fn from_env(a: &[String], max_d: usize) -> anyhow::Result<Option<Self>> {
        let on = crate::flag(a, "--ngram") || std::env::var("XTX_Q4_NGRAM").map(|v| v != "0" && !v.is_empty()).unwrap_or(true);
        if !on { return Ok(None); }
        let suf = suffix_on();
        let g = |f: &str, e: &str| crate::opt(a, f).map(|s| s.to_string()).or_else(|| std::env::var(e).ok());
        let def_d = if suf { 7 } else { 4 };
        let d: usize = g("--ngram-d", "XTX_Q4_NGRAM_D").map(|v| v.parse()).transpose()?.unwrap_or(def_d).min(max_d);
        let k: usize = g("--ngram-k", "XTX_Q4_NGRAM_K").map(|v| v.parse()).transpose()?.unwrap_or(4);
        let mut c = NgCost::default();
        if let Some(s) = g("--ngram-cost", "XTX_Q4_NGRAM_COST") {
            let v: Vec<f64> = s.split(',').map(|x| x.parse()).collect::<Result<_, _>>()?;
            if v.len() != 3 { anyhow::bail!("--ngram-cost plain,row,mtp_round (ms)"); }
            c = NgCost { plain: v[0], row: v[1], mtp_round: v[2] };
        }
        let kmin: usize = std::env::var("XTX_Q4_NGRAM_KMIN").ok().map(|v| v.parse()).transpose()?.unwrap_or(2);
        if d == 0 || !(2..=4).contains(&k) || !(1..=k).contains(&kmin) { anyhow::bail!("n-gram: D 1..{max_d}, K 2..4, KMIN 1..K"); }
        let mut n = Self::with_kmin(d, k, kmin, c).with_suffix(suf);
        n.always = std::env::var("XTX_Q4_NGRAM_GATE").map(|v| v == "always").unwrap_or(false);
        Ok(Some(n))
    }
    pub fn describe(&self) -> String {
        format!("n-gram drafting: D {}, k {}..{}, {}{} (plain {} ms, row {} ms, MTP round {} ms)", self.d, self.idx[0].k, self.idx.last().map(|i| i.k).unwrap_or(0),
                if self.always { "ALWAYS (gate off)" } else { "gated" }, if self.suffix { ", suffix+cross-turn" } else { "" }, self.cost.plain, self.cost.row, self.cost.mtp_round)
    }
    /// start of a generation: keep `idx`/`ctx` so multi-turn prefix extensions update incrementally in `sync()`
    /// (verified via full prefix compare on first `sync()`), and preserve cross-turn `resp_buf`/`resp_idx`
    pub fn reset(&mut self) {
        self.check_full = true;
        self.ema = 1.0; self.mtp_tpr = 2.59;
        self.ng_rounds = 0; self.mtp_rounds = 0; self.ng_tokens = 0; self.mtp_tokens = 0; self.hist = [0; 8];
        self.pending_prop.clear(); self.used = false;
    }
    /// PEAK-4: record generated assistant tokens into the persistent cross-turn response ring.
    pub fn record_response(&mut self, toks: &[i32]) {
        if !self.suffix || toks.is_empty() { return; }
        if !self.resp_buf.is_empty() { self.resp_buf.push(-1); }
        self.resp_buf.extend_from_slice(toks);
        if self.resp_buf.len() > RESP_RING_CAP {
            let keep = RESP_RING_CAP / 2;
            let drop_n = self.resp_buf.len() - keep;
            self.resp_buf.drain(..drop_n);
            for i in self.resp_idx.iter_mut() { *i = Idx::new(i.k, true); }
        }
        for i in self.resp_idx.iter_mut() { i.advance_resp(&self.resp_buf); }
    }
    /// the index follows hist + pending (hist = every committed token, pending = the next input token); anything but an
    /// append (new request, prompt cache change) rebuilds it
    fn sync(&mut self, hist: &[i32], pending: i32) {
        let n = hist.len() + 1;
        let m = self.ctx.len();
        // the index only holds grams that end before the last context token, so the previous last token (a pending token,
        // possibly replaced by a grammar fix-up) may differ; everything before it must be the same
        // W2 (roadmap section 17): within a generation hist only grows (reset() at every start), so the check compares the last
        // 64 tokens and every 1024th token instead of the whole prefix (O(1) per round; the full compare cost ~20-40 us at 128k).
        // XTX_Q4_NGSYNC_FULL=1: the full compare. The drafts are verified exactly either way (the output cannot change).
        let full = self.check_full || ngsync_full();
        self.check_full = false;
        let ok = m >= 1 && m <= n && if full { self.ctx[..m - 1] == hist[..m - 1] } else {
            let e = m - 1;
            let t = e.saturating_sub(64);
            self.ctx[t..e] == hist[t..e] && (0..t).step_by(1024).all(|i| self.ctx[i] == hist[i])
        };
        if !ok { let ch = self.suffix; for i in self.idx.iter_mut() { *i = Idx::new(i.k, ch); } self.ctx.clear(); }
        let have = self.ctx.len().saturating_sub(1);
        self.ctx.truncate(have);
        self.ctx.extend_from_slice(&hist[have..]);
        self.ctx.push(pending);
        for i in self.idx.iter_mut() { i.advance(&self.ctx); }
    }
    /// proposal after hist + pending: up to d tokens that followed the most recent earlier occurrence of the longest
    /// matching suffix (k = 4, 3, 2; with `suffix`, extends up to 32 tokens and checks persistent cross-turn responses)
    pub fn lookup(&mut self, hist: &[i32], pending: i32) -> Vec<i32> {
        self.sync(hist, pending);
        let len = self.ctx.len();
        if !self.suffix {
            for i in &self.idx {
                if let Some(j) = i.query(&self.ctx) {
                    let l = self.d.min(len - j);
                    if l > 0 { return self.ctx[j..j + l].to_vec(); }
                }
            }
            return vec![];
        }
        let mut ctx_best: Option<(usize, usize)> = None;
        for i in &self.idx {
            if let Some(m) = i.query_best(&self.ctx, &self.ctx) {
                ctx_best = Some(m);
                break;
            }
        }
        let mut resp_best: Option<(usize, usize)> = None;
        if !self.resp_buf.is_empty() {
            for i in &self.resp_idx {
                if let Some(m) = i.query_best(&self.resp_buf, &self.ctx) {
                    resp_best = Some(m);
                    break;
                }
            }
        }
        let c_len = ctx_best.map(|x| x.0).unwrap_or(0);
        let r_len = resp_best.map(|x| x.0).unwrap_or(0);
        // Propose deeper drafts (> 4, up to self.d = 7) only on strong suffix matches (>= suffix_min_ext, default 8 tokens),
        // keeping short 2..7-token matches capped at 4 rows so noisy continuations don't pay the heavier verify cost.
        let min_ext = suffix_min_ext();
        let lim_for = |mlen: usize| if mlen >= min_ext { self.d } else { self.d.min(4) };
        if r_len > c_len {
            let lim = lim_for(r_len);
            let j = resp_best.unwrap().1;
            let mut out = Vec::with_capacity(lim);
            for &t in &self.resp_buf[j..(j + lim).min(self.resp_buf.len())] {
                if t < 0 { break; }
                out.push(t);
            }
            if !out.is_empty() { return out; }
        }
        if let Some((mlen, j)) = ctx_best {
            let l = lim_for(mlen).min(len - j);
            if l > 0 { return self.ctx[j..j + l].to_vec(); }
        }
        vec![]
    }
    /// gate: is the proposal (length l) expected to emit more tokens per ms than an MTP round?
    /// Rows 1..=4 cost `cost.row` (~0.55 ms/row); rows 5..=7 cross the MoE expert-dedup saturation knee (~1.15 ms/row).
    pub fn worth(&self, l: usize) -> bool {
        if l == 0 { return false; }
        let lo = l.min(4) as f64;
        let hi = l.saturating_sub(4) as f64;
        let round_ms = self.cost.plain + self.cost.row * lo + (self.cost.row * 2.1) * hi;
        self.always || (self.ema + 1.0) / round_ms > self.mtp_tpr / self.cost.mtp_round
    }
    /// proposal for this round, or None (MTP drafts). Remember it to score it after the round.
    pub fn propose(&mut self, hist: &[i32], pending: i32, vocab: i32) -> Option<Vec<i32>> {
        let mut p = self.lookup(hist, pending);
        if self.always && p.is_empty() {
            // stress test: no match -> a pseudo-random slice of the context of varying length (mostly rejected drafts)
            self.rng = self.rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let len = self.ctx.len();
            let (a, l) = ((self.rng >> 33) as usize % len, 1 + (self.rng >> 20) as usize % self.d);
            p = self.ctx[a..(a + l).min(len)].to_vec();
        }
        // ids outside the vocabulary (test vocabularies) cut the proposal
        if let Some(i) = p.iter().position(|t| !(0..vocab).contains(t)) { p.truncate(i); }
        // If a long proposal (> 4) doesn't yet clear the gate (e.g. while EMA is ramping up), fall back to 4 rows if worth(4).
        if self.suffix && p.len() > 4 && !self.worth(p.len()) && self.worth(4) { p.truncate(4); }
        self.used = !p.is_empty() && self.worth(p.len());
        self.pending_prop = p.clone();
        if self.used { Some(p) } else { None }
    }
    /// after the round: emitted = the tokens known after pending (accepted drafts + the next pending token)
    pub fn observe(&mut self, after: &[i32]) {
        let p = std::mem::take(&mut self.pending_prop);
        if !p.is_empty() {
            let acc = p.iter().zip(after).take_while(|(a, b)| a == b).count();
            self.ema = 0.7 * self.ema + 0.3 * acc as f64;
            if self.used { self.ng_rounds += 1; self.ng_tokens += after.len() as u64; self.hist[acc.min(7)] += 1; self.tot[0] += 1; self.tot[2] += after.len() as u64; return; }
        }
        self.mtp_rounds += 1; self.mtp_tokens += after.len() as u64; self.tot[1] += 1; self.tot[3] += after.len() as u64;
        self.mtp_tpr = 0.9 * self.mtp_tpr + 0.1 * after.len() as f64;
    }
    pub fn stats(&self) -> String {
        let r = self.ng_rounds + self.mtp_rounds;
        format!("n-gram: {} of {} rounds ({:.1} %), {:.2} tokens per n-gram round, {:.2} per MTP round, accepted-length histogram {:?}",
                self.ng_rounds, r, 100.0 * self.ng_rounds as f64 / r.max(1) as f64, self.ng_tokens as f64 / self.ng_rounds.max(1) as f64,
                self.mtp_tokens as f64 / self.mtp_rounds.max(1) as f64, &self.hist[..self.d + 1])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn ng() -> NgDraft { NgDraft::new(4, 4, NgCost::default()) }
    #[test]
    fn finds_repeat_and_backs_off() {
        let mut n = ng();
        // ... 1 2 3 4 5 6 7 9 | context ends with 3 4 -> only the 2-gram "3 4" matches (no 4-gram, no 3-gram "x 3 4" with x = 8)
        let hist = [1, 2, 3, 4, 5, 6, 7, 9, 8, 3];
        assert_eq!(n.lookup(&hist, 4), vec![5, 6, 7, 9]);
        // the longest match wins: 8 3 4 was never seen, 9 8 3 4 neither
        let hist2 = [1, 2, 3, 4, 5, 6, 8, 3, 4, 7, 7, 8, 3];
        let mut n2 = ng();
        assert_eq!(n2.lookup(&hist2, 4), vec![7, 7, 8, 3]);   // most recent "3 4" (index 7..9) wins over index 2: continuation 7 7 8 3
    }
    #[test]
    fn longest_match_beats_recent_short() {
        let mut n = ng();
        // 4-gram [1 2 3 4] -> 9 9 9 9 early; later a 2-gram [3 4] -> 5; context ends 1 2 3 4: k=4 match first
        let hist = [1, 2, 3, 4, 9, 9, 9, 9, 3, 4, 5, 6, 1, 2, 3];
        assert_eq!(n.lookup(&hist, 4), vec![9, 9, 9, 9]);
    }
    #[test]
    fn no_self_match_and_clip() {
        let mut n = ng();
        assert!(n.lookup(&[1, 2, 3], 4).is_empty());
        // repeated token run: proposal clipped to the available context
        let mut n = ng();
        let p = n.lookup(&[7, 7, 7], 7);
        assert_eq!(p, vec![7]);
    }
    #[test]
    fn incremental_equals_rebuild() {
        let seq: Vec<i32> = (0..400).map(|i| ((i * i + i / 7) % 13) as i32).collect();
        let mut inc = ng();
        for len in 3..seq.len() {
            let a = inc.lookup(&seq[..len - 1], seq[len - 1]);
            let mut fresh = ng();
            let b = fresh.lookup(&seq[..len - 1], seq[len - 1]);
            assert_eq!(a, b, "len {len}");
        }
    }
    #[test]
    fn rebuilds_on_non_append() {
        let mut n = ng();
        let a: Vec<i32> = (0..50).map(|i| i % 5).collect();
        n.lookup(&a[..30], a[30]);
        let b: Vec<i32> = (0..50).map(|i| (i * 3) % 7).collect();
        let mut f = ng();
        assert_eq!(n.lookup(&b[..40], b[40]), f.lookup(&b[..40], b[40]));
        // pending replaced (grammar fixup) at the same length
        let mut c = b.clone(); c[40] = 99;
        let mut f = ng();
        assert_eq!(n.lookup(&c[..40], c[40]), f.lookup(&c[..40], c[40]));
    }
    #[test]
    fn gate() {
        let mut n = ng();
        // fresh EMA 1.0: (1 + 1) / (6.65 + 4 * 0.61) = 0.22 tokens/ms < MTP 2.59 / 8.9 = 0.29
        assert!(!n.worth(4));
        // long acceptances raise the EMA: (3.7 + 1) / 9.09 = 0.52
        for _ in 0..10 { n.pending_prop = vec![1, 2, 3, 4]; n.used = false; n.observe(&[1, 2, 3, 4, 5]); }
        assert!(n.worth(4));
        // rejections lower it again
        for _ in 0..10 { n.pending_prop = vec![1, 2, 3, 4]; n.used = true; n.observe(&[9, 9]); }
        assert!(!n.worth(4));
        assert!(!n.worth(0));
    }
    #[test]
    fn suffix_chain_picks_longer_earlier_match() {
        // Earlier occurrence has a 7-token suffix [10, 20, 30, 1, 2, 3, 4] -> [88, 89, 90, 91];
        // later occurrence has only the 4-gram [1, 2, 3, 4] -> [55, 56, 57, 58].
        // Standard n-gram picks the recent 4-gram; SuffixDecoding walks the chain and picks the 7-token match!
        let hist = [10, 20, 30, 1, 2, 3, 4, 88, 89, 90, 91, 99, 1, 2, 3, 4, 55, 56, 57, 58, 10, 20, 30, 1, 2, 3];
        let mut base = ng();
        assert_eq!(base.lookup(&hist, 4), vec![55, 56, 57, 58]);
        let mut suf = ng().with_suffix(true);
        assert_eq!(suf.lookup(&hist, 4), vec![88, 89, 90, 91]);
    }
    #[test]
    fn suffix_cross_turn_persists_across_reset_and_isolates_responses() {
        let mut suf = ng().with_suffix(true);
        suf.record_response(&[10, 20, 30, 40, 50, 60, 70, 80]);
        suf.record_response(&[100, 101, 102, 103, 104]);
        suf.reset();
        // New turn has no in-context match for [10, 20, 30, 40]: retrieves cross-turn continuation [50, 60, 70, 80]
        assert_eq!(suf.lookup(&[10, 20, 30], 40), vec![50, 60, 70, 80]);
        // Continuation near end of response 1 stops cleanly at sentinel (never bleeds into response 2's 100..104)
        assert_eq!(suf.lookup(&[40, 50, 60], 70), vec![80]);
        // In-context match of equal length (4) wins over cross-turn match of length 4; longer cross-turn (6) wins over shorter in-context (4)
        let h_tie = [10, 20, 30, 40, 9, 9, 9, 9, 10, 20, 30];
        assert_eq!(suf.lookup(&h_tie, 40), vec![9, 9, 9, 9]);
        suf.record_response(&[7, 8, 10, 20, 30, 40, 77, 78, 79, 80]);
        let h_longer = [10, 20, 30, 40, 9, 9, 9, 9, 7, 8, 10, 20, 30];
        assert_eq!(suf.lookup(&h_longer, 40), vec![77, 78, 79, 80]);
    }
    #[test]
    fn reset_reuses_index_on_append_and_rebuilds_on_edit() {
        let mut suf = ng().with_suffix(true);
        let turn1: Vec<i32> = (0..100).map(|i| (i * 7 + 3) % 29).collect();
        let _ = suf.lookup(&turn1[..99], turn1[99]);
        let prev_upto = suf.idx[0].upto;
        suf.reset();
        // Multi-turn append: exact prefix matches, so idx extends incrementally without losing prior entries
        let mut turn2 = turn1.clone();
        turn2.extend_from_slice(&[1, 2, 3, 4, 99, 98, 97, 96, 1, 2, 3]);
        let p_inc = suf.lookup(&turn2, 4);
        assert!(suf.idx[0].upto > prev_upto);
        let mut fresh = ng().with_suffix(true);
        assert_eq!(p_inc, fresh.lookup(&turn2, 4));
        // Edited middle token in a new request: full check catches the divergence and rebuilds cleanly
        suf.reset();
        let mut edited = turn2.clone();
        edited[10] ^= 12345;
        let p_ed = suf.lookup(&edited, 4);
        let mut fresh2 = ng().with_suffix(true);
        assert_eq!(p_ed, fresh2.lookup(&edited, 4));
    }
    #[test]
    fn suffix_deep_draft_only_on_long_match() {
        let mut suf = NgDraft::new(7, 4, NgCost::default()).with_suffix(true);
        // 4-token match -> capped at 4 drafts even with d = 7
        let short_h = [1, 2, 3, 4, 10, 11, 12, 13, 14, 15, 16, 99, 1, 2, 3];
        assert_eq!(suf.lookup(&short_h, 4), vec![10, 11, 12, 13]);
        // 8-token match -> proposes all 7 drafts
        let long_h = [5, 6, 7, 8, 1, 2, 3, 4, 10, 11, 12, 13, 14, 15, 16, 99, 5, 6, 7, 8, 1, 2, 3];
        assert_eq!(suf.lookup(&long_h, 4), vec![10, 11, 12, 13, 14, 15, 16]);
    }
}

//! Prompt-lookup (n-gram) drafting for the Qwen4 speculative driver (docs/QWEN4.md section 20, probe 2; idea N1).
//! Host-only: an index of the committed context (prompt + generated tokens) proposes up to D draft tokens, a gate decides
//! per round whether the proposal replaces the MTP drafts. The proposals are verified by the same exact batched verify
//! as the MTP drafts (the forced-draft path of `Spec::round`), so the emitted tokens never depend on this module; only
//! the speed does.
use std::collections::HashMap;

/// cost model (ms) of the gate: a plain 1-row step, each extra verify row, one MTP round (defaults: post-B1 full GPU)
#[derive(Clone, Copy, Debug)]
pub struct NgCost { pub plain: f64, pub row: f64, pub mtp_round: f64 }
impl Default for NgCost { fn default() -> Self { NgCost { plain: 6.65, row: 0.61, mtp_round: 8.9 } } }

/// the most recent earlier occurrence of every k-gram (k <= 4, packed in a u128): continuation index = position after it
struct Idx { k: usize, map: HashMap<u128, u32>, upto: usize }
fn key(g: &[i32]) -> u128 { g.iter().fold(0u128, |a, &t| (a << 32) | t as u32 as u128) }
impl Idx {
    fn new(k: usize) -> Self { Idx { k, map: HashMap::new(), upto: 0 } }
    /// index every k-gram that ends at a position <= len - 2 of ctx (the query gram ending at len - 1 is not its own match)
    fn advance(&mut self, ctx: &[i32]) {
        let len = ctx.len();
        while self.upto + self.k + 1 <= len {
            self.map.insert(key(&ctx[self.upto..self.upto + self.k]), (self.upto + self.k) as u32);
            self.upto += 1;
        }
    }
    fn query(&self, ctx: &[i32]) -> Option<usize> {
        let len = ctx.len();
        if len < self.k + 1 { return None; }
        self.map.get(&key(&ctx[len - self.k..])).map(|&j| j as usize)
    }
}

pub struct NgDraft {
    /// back-off orders, largest first (4, 3, 2)
    idx: Vec<Idx>,
    /// the context the index was built on (committed tokens + the pending one)
    ctx: Vec<i32>,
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
    pub fn new(d: usize, kmax: usize, cost: NgCost) -> Self { Self::with_kmin(d, kmax, 2.min(kmax), cost) }
    pub fn with_kmin(d: usize, kmax: usize, kmin: usize, cost: NgCost) -> Self {
        let kmax = kmax.clamp(1, 4);
        let kmin = kmin.clamp(1, kmax);
        NgDraft { idx: (kmin..=kmax).rev().map(Idx::new).collect(), ctx: vec![], d: d.clamp(1, 7), cost, always: false, ema: 1.0, mtp_tpr: 2.59,
                  ng_rounds: 0, mtp_rounds: 0, ng_tokens: 0, mtp_tokens: 0, hist: [0; 8], tot: [0; 4], pending_prop: vec![], used: false, rng: 1 }
    }
    /// Enabled by default (XTX_Q4_NGRAM=0 turns it off; --ngram forces it on); XTX_Q4_NGRAM_D (4), XTX_Q4_NGRAM_K (4, back-off down to 2),
    /// XTX_Q4_NGRAM_COST=plain,row,mtp_round (ms)
    pub fn from_env(a: &[String], max_d: usize) -> anyhow::Result<Option<Self>> {
        let on = crate::flag(a, "--ngram") || std::env::var("XTX_Q4_NGRAM").map(|v| v != "0" && !v.is_empty()).unwrap_or(true);
        if !on { return Ok(None); }
        let g = |f: &str, e: &str| crate::opt(a, f).map(|s| s.to_string()).or_else(|| std::env::var(e).ok());
        let d: usize = g("--ngram-d", "XTX_Q4_NGRAM_D").map(|v| v.parse()).transpose()?.unwrap_or(4).min(max_d);
        let k: usize = g("--ngram-k", "XTX_Q4_NGRAM_K").map(|v| v.parse()).transpose()?.unwrap_or(4);
        let mut c = NgCost::default();
        if let Some(s) = g("--ngram-cost", "XTX_Q4_NGRAM_COST") {
            let v: Vec<f64> = s.split(',').map(|x| x.parse()).collect::<Result<_, _>>()?;
            if v.len() != 3 { anyhow::bail!("--ngram-cost plain,row,mtp_round (ms)"); }
            c = NgCost { plain: v[0], row: v[1], mtp_round: v[2] };
        }
        let kmin: usize = std::env::var("XTX_Q4_NGRAM_KMIN").ok().map(|v| v.parse()).transpose()?.unwrap_or(2);
        if d == 0 || !(2..=4).contains(&k) || !(1..=k).contains(&kmin) { anyhow::bail!("n-gram: D 1..{max_d}, K 2..4, KMIN 1..K"); }
        let mut n = Self::with_kmin(d, k, kmin, c);
        n.always = std::env::var("XTX_Q4_NGRAM_GATE").map(|v| v == "always").unwrap_or(false);
        Ok(Some(n))
    }
    pub fn describe(&self) -> String {
        format!("n-gram drafting: D {}, k {}..{}, {} (plain {} ms, row {} ms, MTP round {} ms)", self.d, self.idx[0].k, self.idx.last().map(|i| i.k).unwrap_or(0), if self.always { "ALWAYS (gate off)" } else { "gated" }, self.cost.plain, self.cost.row, self.cost.mtp_round)
    }
    /// start of a generation
    pub fn reset(&mut self) {
        for i in self.idx.iter_mut() { *i = Idx::new(i.k); }
        self.ctx.clear();
        self.ema = 1.0; self.mtp_tpr = 2.59;
        self.ng_rounds = 0; self.mtp_rounds = 0; self.ng_tokens = 0; self.mtp_tokens = 0; self.hist = [0; 8];
        self.pending_prop.clear(); self.used = false;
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
        let ok = m >= 1 && m <= n && if ngsync_full() { self.ctx[..m - 1] == hist[..m - 1] } else {
            let e = m - 1;
            let t = e.saturating_sub(64);
            self.ctx[t..e] == hist[t..e] && (0..t).step_by(1024).all(|i| self.ctx[i] == hist[i])
        };
        if !ok { for i in self.idx.iter_mut() { *i = Idx::new(i.k); } self.ctx.clear(); }
        let have = self.ctx.len().saturating_sub(1);
        self.ctx.truncate(have);
        self.ctx.extend_from_slice(&hist[have..]);
        self.ctx.push(pending);
        for i in self.idx.iter_mut() { i.advance(&self.ctx); }
    }
    /// proposal after hist + pending: up to d tokens that followed the most recent earlier occurrence of the longest
    /// matching suffix (k = 4, 3, 2)
    pub fn lookup(&mut self, hist: &[i32], pending: i32) -> Vec<i32> {
        self.sync(hist, pending);
        let len = self.ctx.len();
        for i in &self.idx {
            if let Some(j) = i.query(&self.ctx) {
                let l = self.d.min(len - j);
                if l > 0 { return self.ctx[j..j + l].to_vec(); }
            }
        }
        vec![]
    }
    /// gate: is the proposal (length l) expected to emit more tokens per ms than an MTP round?
    pub fn worth(&self, l: usize) -> bool {
        l > 0 && (self.always || (self.ema + 1.0) / (self.cost.plain + self.cost.row * l as f64) > self.mtp_tpr / self.cost.mtp_round)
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
}

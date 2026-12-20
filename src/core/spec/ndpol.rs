//! Opt 7: draft count per speculative round from the acceptance history.
//! The verify is exact for every batch size, so the choice changes only speed (outputs are identical for every nd).
//! Deterministic: the state is a function of the (nd, accepted) history of the current generation only (reset at the
//! start of every generate / request), plain f64 arithmetic, no timing.
//!
//! Policy "ema" (default when on): a[i] = exponential moving average of the conditional acceptance of draft i
//! (P(draft i accepted | drafts < i accepted)), updated only when draft i was made with all drafts before it accepted.
//! Depths not drafted in a round relax toward the prior (so a cut-back depth is probed again). Next nd = argmax over
//! nd in [min, max] of expected tokens per round / modelled round cost:
//!     E(nd) = 1 + sum_{i=1..nd} prod_{j<=i} a[j],   T(nd) = c0 + cpos * pos/1024 + c1 * nd   (ms, ratios matter only)
//! Policy "step": +1 after a fully accepted round, -1 after a round with no accepted draft (clamped to [min, max]).
use anyhow::{bail, Result};

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Kind { Fixed, Ema, Step }

/// Round-cost model of a model for the adaptive policy: T(nd) = c0 + c1 * nd + cpos * pos / 1k ms (c1_full with the
/// full draft head, c1_compact with a reduced one), the EMA prior, and the minimum draft count `min` when the maximum
/// is at least `min_from`. Each model gives its own (SpecDecode::COST); `NdPolicy::for_model` applies it.
#[derive(Clone, Copy, Debug)]
pub struct CostModel { pub c0: f64, pub c1_full: f64, pub c1_compact: f64, pub cpos: f64, pub prior: f64, pub min: usize, pub min_from: usize }

#[derive(Clone, Debug)]
pub struct NdPolicy {
    pub kind: Kind,
    pub max: usize,
    pub min: usize,
    pub alpha: f64,
    pub relax: f64,
    pub prior: f64,
    pub c0: f64,
    pub c1: f64,
    pub cpos: f64,
    a: [f64; 8],
    cur: usize,
    /// rounds per chosen nd since the last reset_stats (for logs)
    pub hist: [u64; 8],
}

impl NdPolicy {
    pub fn fixed(max: usize) -> Self {
        NdPolicy { kind: Kind::Fixed, max, min: max, alpha: 0.15, relax: 0.05, prior: 0.8, c0: 5.0, c1: 0.9, cpos: 0.05,
                   a: [0.8; 8], cur: max, hist: [0; 8] }
    }
    /// --mtp-adaptive off|ema|step, --mtp-min N, --mtp-alpha A, --mtp-relax R, --mtp-prior P, --mtp-cost c0,c1,cpos
    /// (--mtp-cost-compact c0,c1,cpos: the model used when a reduced draft head is configured; default --mtp-cost)
    /// (env XTX_MTP_ADAPTIVE / XTX_MTP_COST override the defaults when the flag is absent). Default: `def`.
    pub fn from_args(a: &[String], max: usize, def: &str, compact_head: bool) -> Result<Self> {
        let get = |f: &str, e: &str| crate::opt(a, f).map(|s| s.to_string()).or_else(|| std::env::var(e).ok());
        let mut p = Self::fixed(max);
        p.kind = match get("--mtp-adaptive", "XTX_MTP_ADAPTIVE").as_deref().unwrap_or(def) {
            "off" | "0" => Kind::Fixed, "on" | "ema" => Kind::Ema, "step" => Kind::Step, x => bail!("--mtp-adaptive {x}: off|on|ema|step"),
        };
        // per-draft cost: the MTP block + draft LM head + one more verify token (full head ~1.3 ms, 32k compact ~0.85 ms
        // per draft at depth 0 on the full model; DESIGN.md Opt 7)
        p.c1 = if compact_head { 0.85 } else { 1.3 };
        let cost = if compact_head { get("--mtp-cost-compact", "XTX_MTP_COST_COMPACT").or_else(|| get("--mtp-cost", "XTX_MTP_COST")) } else { get("--mtp-cost", "XTX_MTP_COST") };
        if let Some(c) = cost {
            let v: Vec<f64> = c.split(',').map(|x| x.parse()).collect::<std::result::Result<_, _>>()?;
            if v.len() != 3 { bail!("--mtp-cost c0,c1,cpos"); }
            (p.c0, p.c1, p.cpos) = (v[0], v[1], v[2]);
        }
        let f = |n: &str, d: f64| -> Result<f64> { Ok(crate::opt(a, n).map(|s| s.parse()).transpose()?.unwrap_or(d)) };
        p.alpha = f("--mtp-alpha", p.alpha)?; p.relax = f("--mtp-relax", p.relax)?; p.prior = f("--mtp-prior", p.prior)?;
        p.min = crate::opt(a, "--mtp-min").map(|s| s.parse()).transpose()?.unwrap_or(if p.kind == Kind::Fixed { max } else { 1.min(max) });
        if p.min > max { bail!("--mtp-min {} > max drafts {max}", p.min); }
        if max > 7 { bail!("at most 7 drafts"); }
        p.reset();
        Ok(p)
    }
    /// `from_args` with the round-cost model of a model (`cm`) when no cost is given on the command line or in the
    /// environment, and the model's prior and minimum draft count for the EMA policy when not given
    pub fn for_model(a: &[String], max: usize, def: &str, compact_head: bool, cm: &CostModel) -> Result<Self> {
        let mut p = Self::from_args(a, max, def, compact_head)?;
        let given = |f: &str, e: &str| crate::opt(a, f).is_some() || std::env::var(e).is_ok();
        let custom = if compact_head { given("--mtp-cost-compact", "XTX_MTP_COST_COMPACT") || given("--mtp-cost", "XTX_MTP_COST") } else { given("--mtp-cost", "XTX_MTP_COST") };
        if !custom { (p.c0, p.c1, p.cpos) = (cm.c0, if compact_head { cm.c1_compact } else { cm.c1_full }, cm.cpos); }
        if p.kind == Kind::Ema {
            if crate::opt(a, "--mtp-prior").is_none() { p.prior = cm.prior; }
            if crate::opt(a, "--mtp-min").is_none() && max >= cm.min_from { p.min = cm.min; }
            p.reset();
        }
        Ok(p)
    }
    pub fn on(&self) -> bool { self.kind != Kind::Fixed }
    pub fn describe(&self) -> String {
        match self.kind {
            Kind::Fixed => format!("fixed {}", self.max),
            Kind::Ema => format!("ema nd {}..{} (alpha {}, relax {}, prior {}, cost {}+{}*nd+{}*pos/1k ms)", self.min, self.max, self.alpha, self.relax, self.prior, self.c0, self.c1, self.cpos),
            Kind::Step => format!("step nd {}..{}", self.min, self.max),
        }
    }
    /// start of a generation
    pub fn reset(&mut self) { self.a = [self.prior; 8]; self.cur = self.max; }
    /// draft count of the next round at sequence position `pos` (the caller still clamps to the context end)
    pub fn choose(&self, pos: usize) -> usize {
        match self.kind {
            Kind::Fixed => self.max,
            Kind::Step => self.cur,
            Kind::Ema => {
                let base = self.c0 + self.cpos * pos as f64 / 1024.0;
                let (mut best, mut bv) = (self.min, f64::MIN);
                let (mut e, mut pr) = (1.0, 1.0);
                for nd in 0..=self.max {
                    if nd > 0 { pr *= self.a[nd]; e += pr; }
                    if nd < self.min { continue; }
                    let v = e / (base + self.c1 * nd as f64);
                    if v > bv + 1e-12 { bv = v; best = nd; }
                }
                best
            }
        }
    }
    /// outcome of a round with `nd` drafts of which `na` were accepted
    pub fn observe(&mut self, nd: usize, na: usize) {
        self.hist[nd.min(7)] += 1;
        match self.kind {
            Kind::Fixed => {}
            Kind::Step => {
                if nd > 0 && na == nd { self.cur = (self.cur + 1).min(self.max); }
                else if na == 0 { self.cur = self.cur.saturating_sub(1).max(self.min); }
            }
            Kind::Ema => {
                for i in 1..=self.max {
                    if i <= nd && i <= na + 1 {
                        let x = if na >= i { 1.0 } else { 0.0 };
                        self.a[i] += self.alpha * (x - self.a[i]);
                    } else if i > nd {
                        self.a[i] += self.relax * (self.prior - self.a[i]);
                    }
                }
            }
        }
    }
    pub fn reset_stats(&mut self) { self.hist = [0; 8]; }
    pub fn hist_str(&self) -> String { (0..=self.max).map(|i| self.hist[i].to_string()).collect::<Vec<_>>().join("/") }
}

/// xtx mtp-sim --trace FILE [--variant full] [--mtp-max M] [--policies fixed3,fixed4,ema,step,...] [--mtp-cost c0,c1,cpos] [ema flags]
/// Offline replay of a spec-trace: per item, rounds start at p = 0, nd from the policy, accepted = min(L(p), nd),
/// p += accepted + 1, time += T(nd) (the policy's own cost model unless --sim-cost differs). Prints tokens per ms
/// relative to fixed 3 per item group and in total, the oracle (per round best nd knowing L) as the upper bound.
pub fn mtp_sim(a: &[String]) -> Result<()> {
    use anyhow::Context;
    let t: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(crate::opt(a, "--trace").context("--trace")?)?)?;
    let k = t["K"].as_u64().context("K")? as usize;
    let var = crate::opt(a, "--variant").unwrap_or("full");
    let compact = var != "full";
    // --mtp-max M: the adaptive policies draft at most M (<= K) per round
    let kmax: usize = crate::opt(a, "--mtp-max").map(|v| v.parse()).transpose()?.unwrap_or(k).min(k);
    let base = NdPolicy::from_args(a, kmax, "on", compact)?;
    // the cost the simulated rounds are charged (default = the policy's model)
    let sc: Vec<f64> = crate::opt(a, "--sim-cost").map(|c| c.split(',').map(|x| x.parse().unwrap()).collect()).unwrap_or(vec![base.c0, base.c1, base.cpos]);
    let cost = |nd: usize, pos: usize| sc[0] + sc[2] * pos as f64 / 1024.0 + sc[1] * nd as f64;
    let pols: Vec<String> = crate::opt(a, "--policies").unwrap_or("fixed1,fixed2,fixed3,fixed4,step,ema,oracle").split(',').map(|s| s.to_string()).collect();
    let groups: Vec<String> = crate::opt(a, "--groups").unwrap_or("replay,t0,k,c,p").split(',').map(|s| s.to_string()).collect();
    let items = t["items"].as_array().context("items")?;
    // per policy: per group (tokens, ms, rounds, drafted, accepted)
    let mut tot: Vec<Vec<[f64; 5]>> = vec![vec![[0.0; 5]; groups.len() + 1]; pols.len()];
    for it in items {
        let label = it["label"].as_str().unwrap_or("");
        let pl = it["prompt_len"].as_u64().unwrap_or(0) as usize;
        let l: Vec<usize> = it["L"][var].as_array().with_context(|| format!("no variant {var}"))?.iter().map(|x| x.as_u64().unwrap() as usize).collect();
        let g = groups.iter().position(|g| label.starts_with(g.as_str())).unwrap_or(groups.len());
        for (pi, pn) in pols.iter().enumerate() {
            let mut pol = base.clone();
            let mut oracle = false;
            match pn.as_str() {
                x if x.starts_with("fixed") => { pol.kind = Kind::Fixed; pol.max = x[5..].parse()?; pol.min = pol.max; }
                "ema" => pol.kind = Kind::Ema,
                "step" => pol.kind = Kind::Step,
                "oracle" => oracle = true,
                x => bail!("policy {x}"),
            }
            if pol.max > k { bail!("{pn}: trace has K = {k}"); }
            pol.reset();
            let mut p = 0;
            let s = &mut tot[pi][g];
            while p < l.len() {
                let nd = if oracle {
                    (0..=k).max_by(|&x, &y| ((l[p].min(x) + 1) as f64 / cost(x, pl + p)).partial_cmp(&((l[p].min(y) + 1) as f64 / cost(y, pl + p))).unwrap()).unwrap()
                } else { pol.choose(pl + p) };
                let na = l[p].min(nd);
                pol.observe(nd, na);
                s[0] += (na + 1) as f64; s[1] += cost(nd, pl + p); s[2] += 1.0; s[3] += nd as f64; s[4] += na as f64;
                p += na + 1;
            }
        }
    }
    println!("mtp-sim: trace K {k} (adaptive max {kmax}), variant {var}, {} items, policy model {}, charged cost {:?}", items.len(), base.describe(), sc);
    let mut gn: Vec<String> = groups.clone(); gn.push("other".into()); gn.push("ALL".into());
    for pi in 0..pols.len() { let s: [f64; 5] = (0..5).map(|j| tot[pi].iter().map(|x| x[j]).sum()).collect::<Vec<_>>().try_into().unwrap(); tot[pi].push(s); }
    let r3 = pols.iter().position(|p| p == "fixed3");
    for (gi, g) in gn.iter().enumerate() {
        if tot[0][gi][2] == 0.0 { continue; }
        let mut line = format!("{g:>7} ({:>5} tok):", tot[0][gi][0]);
        for (pi, pn) in pols.iter().enumerate() {
            let s = tot[pi][gi];
            let tpm = s[0] / s[1];
            let rel = r3.map(|r| tpm / (tot[r][gi][0] / tot[r][gi][1])).unwrap_or(1.0);
            line += &format!("  {pn} {:.1} tok/s x{rel:.3} ({:.2} tok/rd, acc {:.0}%)", 1000.0 * tpm, s[0] / s[2], 100.0 * s[4] / s[3].max(1.0));
        }
        println!("{line}");
    }
    Ok(())
}

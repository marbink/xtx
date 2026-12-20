//! Adaptive draft vocabulary for `xtx serve`. The server counts the token ids it emits (and, weighted, the new
//! prompt tokens of each request), keeps exponentially decayed counts on the host and periodically re-ranks the
//! vocabulary between requests; the compact draft head is then re-gathered on the device from the resident full LM head
//! (Model::regather_draft: same buffers, same captured round graphs, no VRAM growth). Verification always uses the full
//! head, so the emitted text never depends on the ranking.
//!
//! Ranking = priority ids (special/control tokens, digits, JSON punctuation, tool-call / template tokens) first, then
//! score = decayed count + prior(seed rank) (ties: lower id). The seed is the ranking of --draft-vocab-file if given,
//! else the id order (BPE merge order: a general-text prior); prior(r) = P / ((r + R0) * H) with H = sum over all ranks,
//! i.e. the seed weighs like P pseudo-tokens distributed Zipf-like over its ranks (P = --draft-prior).
//! The selected N ids are sorted by id, so argmax ties inside the compact head resolve like the full head (lower id).
//!
//! Persistence (--draft-vocab-state PATH): ONLY aggregate counts (u32 id -> f32 decayed count) and the token clock;
//! written atomically (tmp + rename). No text or token sequence is stored or logged.
//!
//! `xtx draft-vocab-sim`: offline simulation of the same code on token streams (convergence, defaults); see sim().
use crate::core::chat;
use crate::core::tok::tokenizer::Tokenizer;
use anyhow::{bail, Context, Result};
use serde_json::{json, Value};
use std::collections::VecDeque;
use std::time::Instant;

const R0: f64 = 16.0;
/// generated tokens kept for the window coverage (/draft-vocab "coverage_window")
pub const WIN: usize = 4096;
const MAGIC: &[u8; 8] = b"XTXDVC1\n";

#[derive(Clone, Debug)]
pub struct Cfg {
    pub n: usize,
    pub adaptive: bool,
    /// half-life of the counts in counted tokens (generated + prompt_w * new prompt tokens)
    pub halflife: f64,
    /// rebuild after this many generated tokens (checked between requests)
    pub rebuild_every: f64,
    /// weight of new (not cached) prompt tokens
    pub prompt_w: f64,
    /// seed prior mass in pseudo-tokens
    pub prior: f64,
    /// early rebuild when the coverage of the generated tokens since the last rebuild falls this much below the
    /// coverage the new set had on the window it was built from (0 = off); needs >= 128 tokens since the rebuild
    pub cov_drop: f64,
    /// save the state every this many counted tokens (and at shutdown)
    pub save_every: f64,
    pub state: Option<String>,
}
impl Default for Cfg {
    fn default() -> Self {
        Cfg { n: 32768, adaptive: true, halflife: 262144.0, rebuild_every: 1024.0, prompt_w: 0.25, prior: 4096.0, cov_drop: 0.0,
              save_every: 65536.0, state: None }
    }
}

pub struct Adapt {
    pub cfg: Cfg,
    pub vocab: usize,
    prio: Vec<u32>,
    is_prio: Vec<bool>,
    /// ids in seed order (whole vocabulary) and the prior per id
    seed: Vec<u32>,
    pub seed_name: String,
    prior: Vec<f32>,
    /// counts scaled by g (true decayed count = cnt / g)
    cnt: Vec<f64>,
    g: f64,
    pub clock: f64,
    pub gen_counted: u64,
    /// every generated token seen (learned or not), those inside the set in force, 3-token windows (within a request)
    /// and fully covered ones: cumulative, so per-pass coverage = difference of two /draft-vocab readings
    seen: u64, seen_hits: u64, seen_w3: u64, seen_h3: u64,
    pub prompt_counted: u64,
    pub in_set: Vec<bool>,
    pub set: Vec<i32>,
    since_rebuild: f64,
    since_save: f64,
    hits_since: u64,
    toks_since: u64,
    ref_cov: f64,
    win: VecDeque<(i32, bool)>,
    pub rebuilds: u64,
    pub last_ms: f64,
    pub max_ms: f64,
    pub last_rank_ms: f64,
    pub saves: u64,
    pub save_err: Option<String>,
}

/// strings whose tokens are always in the draft vocabulary (as Opt 5)
pub fn builtin_prio(tk: &Tokenizer, vocab: usize) -> Vec<u32> {
    let mut v: Vec<i32> = (0..vocab as i32).filter(|&i| tk.is_special(i)).collect();
    for s in crate::core::spec::dvocab::PRIO_TEXT { v.extend(tk.encode(s, true)); }
    // one tool-call conversation through the chat template (template / tool-call framing tokens)
    let body = json!({"messages": [
        {"role": "system", "content": "You are a helpful assistant."}, {"role": "user", "content": "List the files."},
        {"role": "assistant", "content": "", "reasoning_content": "I will run the command.", "tool_calls": [{"id": "c1", "type": "function",
            "function": {"name": "terminal", "arguments": "{\"command\": \"ls -la\", \"timeout\": 30}"}}]},
        {"role": "tool", "tool_call_id": "c1", "content": "{\"exit_code\": 0, \"output\": \"a.txt\"}"},
        {"role": "assistant", "content": "There is one file: a.txt."}],
        "tools": [{"type": "function", "function": {"name": "terminal", "description": "Run a shell command",
            "parameters": {"type": "object", "properties": {"command": {"type": "string"}, "timeout": {"type": "integer"}}, "required": ["command"]}}}]});
    if let Ok(s) = chat::render(&body, false) { v.extend(tk.encode(&s, true)); }
    let mut seen = vec![false; vocab];
    v.into_iter().filter(|&i| i >= 0 && (i as usize) < vocab).map(|i| i as u32).filter(|&i| !std::mem::replace(&mut seen[i as usize], true)).collect()
}

impl Adapt {
    pub fn new(cfg: Cfg, vocab: usize, prio: Vec<u32>, seed: Option<(&[u32], String)>) -> Adapt {
        let mut is_prio = vec![false; vocab];
        for &i in &prio { is_prio[i as usize] = true; }
        let mut a = Adapt { cfg, vocab, prio, is_prio, seed: vec![], seed_name: String::new(), prior: vec![0.0; vocab], cnt: vec![0.0; vocab],
            g: 1.0, clock: 0.0, gen_counted: 0, seen: 0, seen_hits: 0, seen_w3: 0, seen_h3: 0, prompt_counted: 0, in_set: vec![false; vocab], set: vec![], since_rebuild: 0.0, since_save: 0.0,
            hits_since: 0, toks_since: 0, ref_cov: 1.0, win: VecDeque::with_capacity(WIN), rebuilds: 0, last_ms: 0.0, max_ms: 0.0,
            last_rank_ms: 0.0, saves: 0, save_err: None };
        a.set_seed(seed);
        a
    }
    /// seed ranking: a ranked id list (missing ids follow in id order) or None = id order
    pub fn set_seed(&mut self, seed: Option<(&[u32], String)>) {
        let v = self.vocab;
        let mut seen = vec![false; v];
        let mut order: Vec<u32> = Vec::with_capacity(v);
        let name = match &seed { Some((_, n)) => n.clone(), None => "id-order".into() };
        for &i in seed.map(|s| s.0).unwrap_or(&[]).iter().chain(&(0..v as u32).collect::<Vec<u32>>()) {
            if (i as usize) < v && !std::mem::replace(&mut seen[i as usize], true) { order.push(i); }
        }
        let hsum: f64 = (0..v).map(|r| 1.0 / (r as f64 + R0)).sum();
        for (r, &i) in order.iter().enumerate() { self.prior[i as usize] = (self.cfg.prior / ((r as f64 + R0) * hsum)) as f32; }
        self.seed = order;
        self.seed_name = name;
    }
    pub fn reset_counts(&mut self) {
        self.cnt.iter_mut().for_each(|c| *c = 0.0);
        self.g = 1.0; self.clock = 0.0; self.gen_counted = 0; self.prompt_counted = 0;
    }
    fn add(&mut self, t: i32, w: f64) {
        if t < 0 || t as usize >= self.vocab || w <= 0.0 { return; }
        self.g *= (w * std::f64::consts::LN_2 / self.cfg.halflife).exp();
        if self.g > 1e200 { let s = 1.0 / self.g; self.cnt.iter_mut().for_each(|c| *c *= s); self.g = 1.0; }
        self.cnt[t as usize] += w * self.g;
        self.clock += w;
        self.since_save += w;
    }
    /// decayed count of id
    pub fn count(&self, i: usize) -> f64 { self.cnt[i] / self.g }
    /// generated (emitted) tokens of a request: coverage bookkeeping with the current set, then counting
    pub fn observe_gen(&mut self, ids: &[i32], learn: bool) {
        let inn = |t: i32| t >= 0 && (t as usize) < self.vocab && self.in_set[t as usize];
        let (w, h) = (ids.windows(3).count() as u64, ids.windows(3).filter(|x| x.iter().all(|&t| inn(t))).count() as u64);
        self.seen_w3 += w; self.seen_h3 += h;
        for &t in ids {
            let hit = t >= 0 && (t as usize) < self.vocab && self.in_set[t as usize];
            if self.win.len() == WIN { self.win.pop_front(); }
            self.win.push_back((t, hit));
            self.hits_since += hit as u64; self.toks_since += 1;
            self.seen += 1; self.seen_hits += hit as u64;
            if learn && self.cfg.adaptive { self.add(t, 1.0); self.since_rebuild += 1.0; self.gen_counted += 1; }
        }
    }
    /// new prompt tokens of a request (not reused from the prompt cache)
    pub fn observe_prompt(&mut self, ids: &[i32], learn: bool) {
        if !learn || !self.cfg.adaptive || self.cfg.prompt_w <= 0.0 { return; }
        let w = self.cfg.prompt_w;
        for &t in ids { self.add(t, w); }
        self.prompt_counted += ids.len() as u64;
    }
    pub fn want_rebuild(&self) -> bool {
        if !self.cfg.adaptive || self.set.is_empty() { return false; }
        if self.since_rebuild >= self.cfg.rebuild_every { return true; }
        self.cfg.cov_drop > 0.0 && self.toks_since >= 128 && self.since_rebuild > 0.0
            && (self.hits_since as f64 / self.toks_since as f64) < self.ref_cov - self.cfg.cov_drop
    }
    pub fn want_save(&self) -> bool { self.cfg.state.is_some() && self.since_save >= self.cfg.save_every }
    /// the top-N ids in descending score order: priority ids first, then highest (count + prior), ties lower id
    pub fn rank_order(&self) -> Vec<u32> {
        let n = self.cfg.n.min(self.vocab);
        let mut sel: Vec<u32> = self.prio.iter().take(n).copied().collect();
        let k = n - sel.len();
        if k > 0 {
            let mut cand: Vec<(f32, u32)> = Vec::with_capacity(n + 4096);
            let mut taken = 0usize;
            for &i in &self.seed {
                let iu = i as usize;
                if self.is_prio[iu] || self.cnt[iu] > 0.0 { continue; }
                cand.push((self.prior[iu], i)); taken += 1;
                if taken >= k { break; }
            }
            for i in 0..self.vocab { if self.cnt[i] > 0.0 && !self.is_prio[i] { cand.push(((self.cnt[i] / self.g) as f32 + self.prior[i], i as u32)); } }
            let cmp = |a: &(f32, u32), b: &(f32, u32)| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal).then(a.1.cmp(&b.1));
            if cand.len() > k { cand.select_nth_unstable_by(k - 1, cmp); cand.truncate(k); }
            cand.sort_unstable_by(cmp);
            sel.extend(cand.iter().map(|x| x.1));
        }
        sel
    }
    /// the top-N ids (sorted by id): priority ids, then by score (count + prior), ties lower id
    pub fn rank_top(&self) -> Vec<i32> {
        let mut sel: Vec<i32> = self.rank_order().into_iter().map(|i| i as i32).collect();
        sel.sort_unstable();
        sel
    }
    /// install a new set (after the device head was re-gathered): membership, reference coverage, counters
    pub fn install(&mut self, set: Vec<i32>, ms: f64, rank_ms: f64) {
        self.in_set.iter_mut().for_each(|b| *b = false);
        for &i in &set { self.in_set[i as usize] = true; }
        self.set = set;
        let w = self.win.len().max(1);
        self.ref_cov = self.win.iter().filter(|(t, _)| *t >= 0 && (*t as usize) < self.vocab && self.in_set[*t as usize]).count() as f64 / w as f64;
        if self.win.is_empty() { self.ref_cov = 1.0; }
        self.since_rebuild = 0.0; self.hits_since = 0; self.toks_since = 0;
        self.last_ms = ms; self.last_rank_ms = rank_ms; self.max_ms = self.max_ms.max(ms);
    }
    /// coverage of the last WIN generated tokens by the set in force when they were emitted, and of their 3-token windows
    pub fn window_cov(&self) -> (f64, f64, usize) {
        let n = self.win.len();
        if n == 0 { return (0.0, 0.0, 0); }
        let h = self.win.iter().filter(|x| x.1).count();
        let (mut w3, mut h3) = (0usize, 0usize);
        for i in 2..n { w3 += 1; h3 += (self.win[i].1 && self.win[i - 1].1 && self.win[i - 2].1) as usize; }
        (h as f64 / n as f64, if w3 > 0 { h3 as f64 / w3 as f64 } else { 0.0 }, n)
    }
    pub fn distinct(&self) -> usize { self.cnt.iter().filter(|&&c| c > 0.0).count() }

    /// aggregate counts only: MAGIC, u32 vocab, f64 clock, u32 entries, (u32 id, f32 count) * entries
    pub fn save(&mut self) -> Result<()> {
        let Some(path) = self.cfg.state.clone() else { return Ok(()) };
        let mut e: Vec<(u32, f32)> = vec![];
        for i in 0..self.vocab { let c = self.count(i); if c > 1e-6 { e.push((i as u32, c as f32)); } }
        let mut b = Vec::with_capacity(24 + e.len() * 8);
        b.extend_from_slice(MAGIC);
        b.extend((self.vocab as u32).to_le_bytes());
        b.extend(self.clock.to_le_bytes());
        b.extend((e.len() as u32).to_le_bytes());
        for (i, c) in &e { b.extend(i.to_le_bytes()); b.extend(c.to_le_bytes()); }
        let tmp = format!("{path}.tmp");
        let r = (|| -> Result<()> {
            use std::io::Write;
            if let Some(d) = std::path::Path::new(&path).parent() { if !d.as_os_str().is_empty() { std::fs::create_dir_all(d)?; } }
            let mut f = std::fs::File::create(&tmp).with_context(|| format!("create {tmp}"))?;
            f.write_all(&b)?; f.sync_all()?;
            std::fs::rename(&tmp, &path).with_context(|| format!("rename to {path}"))?;
            Ok(())
        })();
        self.since_save = 0.0;
        match r { Ok(()) => { self.saves += 1; self.save_err = None; Ok(()) } Err(err) => { self.save_err = Some(format!("{err:#}")); Err(err) } }
    }
    /// load a state file (counts replace the current ones); Ok(false) if the file does not exist
    pub fn load(&mut self, path: &str) -> Result<bool> {
        let b = match std::fs::read(path) { Ok(b) => b, Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(false), Err(e) => return Err(e.into()) };
        if b.len() < 24 || &b[..8] != MAGIC { bail!("{path}: not an xtx draft-vocab state file"); }
        let v = u32::from_le_bytes(b[8..12].try_into().unwrap()) as usize;
        if v != self.vocab { bail!("{path}: vocabulary {v} != model {}", self.vocab); }
        let clock = f64::from_le_bytes(b[12..20].try_into().unwrap());
        let ne = u32::from_le_bytes(b[20..24].try_into().unwrap()) as usize;
        if b.len() != 24 + ne * 8 { bail!("{path}: truncated"); }
        self.reset_counts();
        for k in 0..ne {
            let o = 24 + k * 8;
            let i = u32::from_le_bytes(b[o..o + 4].try_into().unwrap()) as usize;
            let c = f32::from_le_bytes(b[o + 4..o + 8].try_into().unwrap()) as f64;
            if i < v && c.is_finite() && c > 0.0 { self.cnt[i] = c; }
        }
        self.clock = clock;
        Ok(true)
    }
    pub fn info(&self) -> Value {
        let (c, c3, n) = self.window_cov();
        json!({"enabled": true, "n": self.cfg.n, "adaptive": self.cfg.adaptive, "seed": self.seed_name, "priority_ids": self.prio.len(),
               "coverage_window": c, "coverage3_window": c3, "window_tokens": n,
               "coverage_since_rebuild": if self.toks_since > 0 { self.hits_since as f64 / self.toks_since as f64 } else { 0.0 },
               "tokens_since_rebuild": self.toks_since, "rebuilds": self.rebuilds, "last_rebuild_ms": self.last_ms, "max_rebuild_ms": self.max_ms,
               "last_rank_ms": self.last_rank_ms, "halflife_tokens": self.cfg.halflife, "rebuild_every_tokens": self.cfg.rebuild_every,
               "prompt_weight": self.cfg.prompt_w, "prior_tokens": self.cfg.prior, "cov_drop": self.cfg.cov_drop,
               "counted_tokens": self.clock, "generated_counted": self.gen_counted, "prompt_counted": self.prompt_counted,
               "distinct_counted": self.distinct(), "state_file": self.cfg.state,
               "seen_tokens": self.seen, "seen_hits": self.seen_hits, "seen_windows3": self.seen_w3, "seen_hits3": self.seen_h3, "state_saves": self.saves, "state_error": self.save_err})
    }
}

/// FNV-1a of a top-N set (sorted ids): printed by the server at load and by draft-vocab-export, to match the two
pub fn set_hash(set: &[i32]) -> u64 { set.iter().fold(0xcbf29ce484222325u64, |h, &x| (h ^ x as u32 as u64).wrapping_mul(0x100000001b3)) }

/// `xtx draft-vocab-export <gguf> --state S [--draft-vocab N] [--draft-vocab-file SEED] [--draft-prior P] [--vocab-limit V]
/// --out IDS.bin`: the ranking a server started with this state (and the same seed / N / prior) installs, as a ranked
/// u32 id list for --draft-vocab-file (depth-bench, generate, static serve): first the server's top-N set (sorted by id,
/// exactly the rows and row order of the server's compact head), then every other id by score (count + prior; ties lower
/// id). CPU only (tokenizer for the priority ids); prints aggregates only.
pub fn export_cmd(a: &[String], path: &str) -> Result<()> {
    use crate::opt;
    let g = crate::core::gguf::Gguf::open(path)?;
    let tk = Tokenizer::from_gguf(&g)?;
    let mut vocab = g.tensor("output.weight")?.dims[1] as usize;
    if let Some(v) = opt(a, "--vocab-limit") { vocab = vocab.min(v.parse()?); }
    let d = Cfg::default();
    let n: usize = opt(a, "--draft-vocab").map(|v| v.parse()).transpose()?.unwrap_or(d.n);
    let prior: f64 = opt(a, "--draft-prior").map(|v| v.parse()).transpose()?.unwrap_or(d.prior);
    let state = opt(a, "--state").context("--state FILE")?;
    let out = opt(a, "--out").context("--out IDS.bin")?;
    let seed = opt(a, "--draft-vocab-file").map(|f| crate::core::spec::dvocab::load_ids(f).map(|v| (v, f.to_string()))).transpose()?;
    let cfg = Cfg { n, prior, ..d };
    let mut ad = Adapt::new(cfg, vocab, builtin_prio(&tk, vocab), seed.as_ref().map(|(v, f)| (&v[..], f.clone())));
    if !ad.load(state)? { bail!("{state}: no such state file"); }
    let set = ad.rank_top();
    let mut taken = vec![false; vocab];
    let mut ids: Vec<u32> = set.iter().map(|&i| { taken[i as usize] = true; i as u32 }).collect();
    let mut rest: Vec<(f64, u32)> = (0..vocab).filter(|&i| !taken[i]).map(|i| (ad.count(i) + ad.prior[i] as f64, i as u32)).collect();
    rest.sort_by(|x, y| y.0.partial_cmp(&x.0).unwrap_or(std::cmp::Ordering::Equal).then(x.1.cmp(&y.1)));
    ids.extend(rest.iter().map(|x| x.1));
    std::fs::write(out, ids.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>())?;
    let h = set_hash(&set);
    println!("draft-vocab-export: state {} distinct ids, {:.0} counted tokens; seed {}; top {} set (fnv {h:016x}) + {} ranked ids -> {out}",
             ad.distinct(), ad.clock, ad.seed_name, set.len(), ids.len() - set.len());
    Ok(())
}

// ------------------------------------------------------------------------------------------------ offline simulation
/// a request of a token stream: new prompt tokens, generated tokens
struct Req { prompt: Vec<i32>, gen: Vec<i32> }

fn src_reqs(tk: &Tokenizer, spec: &str, block: usize) -> Result<Vec<Req>> {
    let (kind, p) = spec.split_once(':').context("source kind:path")?;
    Ok(match kind {
        // xtx generate output: "prompt ids:" / "generated ids:" line pairs
        "gen" => {
            let t = std::fs::read_to_string(p)?;
            let mut out = vec![]; let mut pr: Vec<i32> = vec![];
            for l in t.lines() {
                let ids = |s: &str| s.split_whitespace().filter_map(|x| x.parse().ok()).collect::<Vec<i32>>();
                if let Some(s) = l.strip_prefix("prompt ids: ") { pr = ids(s); }
                if let Some(s) = l.strip_prefix("generated ids: ") { out.push(Req { prompt: std::mem::take(&mut pr), gen: ids(s) }); }
            }
            out
        }
        "json" => {
            let mut o = vec![];
            crate::core::spec::dvocab::ids_of_json(&serde_json::from_str(&std::fs::read_to_string(p)?)?, &mut o);
            o.into_iter().map(|g| Req { prompt: vec![], gen: g }).collect()
        }
        // chat cases: prompt = the rendered conversation before the target, gen = the assistant target
        "cases" => {
            let cases: Vec<Value> = serde_json::from_str(&std::fs::read_to_string(p)?)?;
            let tg = crate::core::spec::dvocab::case_targets(tk, p)?;
            cases.iter().zip(tg).map(|(c, g)| {
                let mut pre = c.clone();
                let m = c["messages"].as_array().unwrap();
                pre["messages"] = Value::Array(m[..m.len() - 1].to_vec());
                Ok(Req { prompt: tk.encode(&chat::render(&pre, true)?, true), gen: g })
            }).collect::<Result<_>>()?
        }
        // text files by path: blocks of `block` tokens, the last quarter = generation, the rest = prompt
        "text" => {
            let toks = crate::core::spec::dvocab::file_tokens(tk, &p.replace('+', ","))?;
            toks.chunks(block).filter(|b| b.len() == block).map(|b| Req { prompt: b[..block * 3 / 4].to_vec(), gen: b[block * 3 / 4..].to_vec() }).collect()
        }
        k => bail!("unknown source kind {k}"),
    })
}

/// xtx draft-vocab-sim <gguf> --src name=kind:path,.. [--seed-file F] [--variants V;V..] [--scenario mix|shift:a+b>c+d]
///   [--checkpoints 0,1000,..] [--block 4096]
/// Every source is split by request index: even = learn stream, odd = held-out evaluation. Learning stream: "mix" = the
/// learn requests of all sources interleaved proportionally; "shift:A+B>C+D" = sources A,B first, then C,D.
/// Variant = name:key=val/key=val..; keys: n, hl (half-life), every (rebuild interval), pw (prompt weight), prior,
/// drop (coverage-drop trigger), seed (file|none), adaptive (0|1). Prints aggregates only (coverage %), never ids.
pub fn sim(a: &[String], path: &str) -> Result<()> {
    use crate::opt;
    let g = crate::core::gguf::Gguf::open(path)?;
    let tk = Tokenizer::from_gguf(&g)?;
    let vocab = g.tensor("output.weight")?.dims[1] as usize;
    let block: usize = opt(a, "--block").map(|v| v.parse()).transpose()?.unwrap_or(4096);
    let mut srcs: Vec<(String, Vec<Req>, Vec<Req>)> = vec![];
    for s in opt(a, "--src").context("--src name=kind:path,..")?.split(',') {
        let (name, spec) = s.split_once('=').context("name=kind:path")?;
        let all = src_reqs(&tk, spec, block)?;
        let (mut l, mut e) = (vec![], vec![]);
        for (i, r) in all.into_iter().enumerate() { if i % 2 == 0 { l.push(r) } else { e.push(r) } }
        let gl: usize = l.iter().map(|r| r.gen.len()).sum(); let ge: usize = e.iter().map(|r| r.gen.len()).sum();
        let pl: usize = l.iter().map(|r| r.prompt.len()).sum();
        println!("source {name}: learn {} requests ({gl} generated, {pl} prompt tokens), eval {} requests ({ge} generated)", l.len(), e.len());
        srcs.push((name.to_string(), l, e));
    }
    let seed_ids = opt(a, "--seed-file").map(crate::core::spec::dvocab::load_ids).transpose()?;
    let prio = builtin_prio(&tk, vocab);
    println!("priority ids: {}", prio.len());
    // learning stream
    let scen = opt(a, "--scenario").unwrap_or("mix");
    let mut stream: Vec<(usize, usize)> = vec![];   // (source, request)
    let interleave = |idx: &[usize]| -> Vec<(usize, usize)> {
        let mut v: Vec<(f64, usize, usize)> = vec![];
        for &s in idx { let n = srcs[s].1.len(); for r in 0..n { v.push(((r as f64 + 0.5) / n as f64, s, r)); } }
        v.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap().then(a.1.cmp(&b.1)));
        v.into_iter().map(|x| (x.1, x.2)).collect()
    };
    let names: Vec<String> = srcs.iter().map(|s| s.0.clone()).collect();
    let pick = |l: &str| -> Result<Vec<usize>> { l.split('+').map(|n| names.iter().position(|x| x == n).with_context(|| format!("no source {n}"))).collect() };
    let mut shift_at = 0usize;
    if scen == "mix" { stream = interleave(&(0..srcs.len()).collect::<Vec<_>>()); } else if let Some(s) = scen.strip_prefix("shift:") {
        let (x, y) = s.split_once('>').context("shift:A+B>C+D")?;
        stream = interleave(&pick(x)?);
        shift_at = stream.iter().map(|&(s, r)| srcs[s].1[r].gen.len()).sum();
        stream.extend(interleave(&pick(y)?));
    } else { bail!("--scenario mix|shift:A>B"); }
    let total: usize = stream.iter().map(|&(s, r)| srcs[s].1[r].gen.len()).sum();
    println!("scenario {scen}: {} learn requests, {total} generated tokens{}", stream.len(),
             if shift_at > 0 { format!(", shift after {shift_at}") } else { String::new() });
    let cps: Vec<usize> = opt(a, "--checkpoints").unwrap_or("0,1000,4000,16000,64000,256000").split(',').map(|v| v.parse().unwrap()).collect();
    let variants = opt(a, "--variants").unwrap_or("cold:seed=none;seeded:seed=file;static_seed:seed=file/adaptive=0;first:seed=none/adaptive=0");
    println!("\ncoverage % of the held-out generated tokens [3-token windows] by the set in force, per source, after L learned generated tokens;");
    println!("online = coverage of each learn request by the set in force before it was learned (since the previous checkpoint)");
    for v in variants.split(';') {
        let (vn, kv) = v.split_once(':').unwrap_or((v, ""));
        let mut cfg = Cfg::default();
        let mut use_seed = false;
        for x in kv.split('/').filter(|x| !x.is_empty()) {
            let (k, val) = x.split_once('=').context("key=val")?;
            let f: f64 = val.parse().unwrap_or(0.0);
            match k { "n" => cfg.n = f as usize, "hl" => cfg.halflife = f, "every" => cfg.rebuild_every = f, "pw" => cfg.prompt_w = f,
                      "prior" => cfg.prior = f, "drop" => cfg.cov_drop = f, "adaptive" => cfg.adaptive = f != 0.0,
                      "seed" => use_seed = val == "file", _ => bail!("unknown variant key {k}") }
        }
        if use_seed && seed_ids.is_none() { bail!("variant {vn}: seed=file needs --seed-file"); }
        let mut ad = Adapt::new(cfg.clone(), vocab, prio.clone(), if use_seed { seed_ids.as_deref().map(|s| (s, "file".to_string())) } else { None });
        let t0 = Instant::now(); let s0 = ad.rank_top(); let rank_ms = t0.elapsed().as_secs_f64() * 1e3;
        ad.install(s0, 0.0, rank_ms);
        let eval = |ad: &Adapt| -> Vec<String> {
            srcs.iter().map(|(_, _, e)| {
                let (mut n, mut h, mut w, mut hw) = (0usize, 0usize, 0usize, 0usize);
                for r in e { for x in &r.gen { n += 1; h += ad.in_set[*x as usize] as usize; }
                             for x in r.gen.windows(3) { w += 1; hw += x.iter().all(|&t| ad.in_set[t as usize]) as usize; } }
                format!("{:.2} [{:.1}]", 100.0 * h as f64 / n.max(1) as f64, 100.0 * hw as f64 / w.max(1) as f64)
            }).collect()
        };
        println!("\nvariant {vn}: {cfg:?} seed {}", ad.seed_name);
        println!("  {:>8} {:>8} {}  {:>14} {:>9}", "learned", "rebuilds", names.iter().map(|n| format!("{n:>16}")).collect::<String>(), "online", "rank ms");
        let mut learned = 0usize; let mut ci = 0usize;
        let (mut on, mut oh) = (0usize, 0usize);
        let mut max_rank = rank_ms;
        let pr = |ad: &Adapt, l: usize, on: &mut usize, oh: &mut usize, mr: f64| {
            println!("  {:>8} {:>8} {}  {:>14} {:>9.2}", l, ad.rebuilds, eval(ad).iter().map(|s| format!("{s:>16}")).collect::<String>(),
                     if *on > 0 { format!("{:.2}", 100.0 * *oh as f64 / *on as f64) } else { "-".into() }, mr);
            *on = 0; *oh = 0;
        };
        for &(s, r) in &stream {
            while ci < cps.len() && learned >= cps[ci] { pr(&ad, learned, &mut on, &mut oh, max_rank); ci += 1; }
            let rq = &srcs[s].1[r];
            for &t in &rq.gen { on += 1; oh += ad.in_set[t as usize] as usize; }
            ad.observe_prompt(&rq.prompt, true);
            ad.observe_gen(&rq.gen, true);
            learned += rq.gen.len();
            if ad.want_rebuild() {
                let t0 = Instant::now(); let set = ad.rank_top(); let ms = t0.elapsed().as_secs_f64() * 1e3;
                max_rank = max_rank.max(ms);
                ad.install(set, ms, ms); ad.rebuilds += 1;
            }
        }
        pr(&ad, learned, &mut on, &mut oh, max_rank);
        println!("  distinct counted ids {}, counted tokens {:.0} (gen {}, prompt {})", ad.distinct(), ad.clock, ad.gen_counted, ad.prompt_counted);
    }
    Ok(())
}

/// The adaptive draft vocabulary of `xtx serve` from the command line and the environment: the settings
/// (--draft-halflife, --draft-rebuild-every, --draft-prompt-weight, --draft-prior, --draft-cov-drop, --draft-state-every,
/// --draft-vocab-state), the seed file (--draft-vocab-file), the saved state, and the first ranking. `n` is the size of
/// the reduced draft head. Returns the ranker, the ranked ids (for the first upload) and the ranking time in ms. The
/// caller uploads the head, then calls `Adapt::install`.
pub fn start_from_args(a: &[String], tk: &Tokenizer, vocab: usize, n: usize) -> Result<(Adapt, Vec<u32>, f64)> {
    use crate::core::serve::http::argv;
    let fnum = |name: &str, d: f64| -> Result<f64> { Ok(argv(a, &[name]).map(|v| v.parse::<f64>()).transpose().with_context(|| name.to_string())?.unwrap_or(d)) };
    let d = Cfg::default();
    let cfg = Cfg {
        n, adaptive: true,
        halflife: fnum("--draft-halflife", d.halflife)?.max(1.0),
        rebuild_every: fnum("--draft-rebuild-every", d.rebuild_every)?.max(1.0),
        prompt_w: fnum("--draft-prompt-weight", d.prompt_w)?,
        prior: fnum("--draft-prior", d.prior)?,
        cov_drop: fnum("--draft-cov-drop", d.cov_drop)?,
        save_every: fnum("--draft-state-every", d.save_every)?.max(1.0),
        state: argv(a, &["--draft-vocab-state"]).or_else(|| std::env::var("XTX_ARG_DRAFT_VOCAB_STATE").ok().filter(|s| !s.is_empty())),
    };
    let seed = argv(a, &["--draft-vocab-file"]).map(|f| crate::core::spec::dvocab::load_ids(&f).map(|v| (v, f))).transpose()?;
    let mut ad = Adapt::new(cfg, vocab, builtin_prio(tk, vocab), seed.as_ref().map(|(v, f)| (&v[..], f.clone())));
    if let Some(sp_path) = ad.cfg.state.clone() {
        match ad.load(&sp_path) {
            Ok(true) => println!("draft vocab: state loaded from {sp_path} ({} distinct ids, {:.0} counted tokens)", ad.distinct(), ad.clock),
            Ok(false) => println!("draft vocab: no state at {sp_path} yet (cold start)"),
            Err(e) => println!("draft vocab: state {sp_path} ignored: {e:#}"),
        }
    }
    let t0 = Instant::now();
    let order = ad.rank_order();
    let rank_ms = t0.elapsed().as_secs_f64() * 1e3;
    Ok((ad, order, rank_ms))
}

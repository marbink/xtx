//! User-facing commands: tokenize, chat-render, generate (greedy, prefill + decode), depth-bench (PP/TG vs depth).
use crate::chat;
use crate::gguf::Gguf;
use crate::hip::Hip;
use crate::model::Model;
use crate::model::spec::Sampling;
use crate::hip::Graph;
use crate::tokenizer::Tokenizer;
use crate::{flag, model_opts, opt};
use anyhow::{bail, Context, Result};
use serde_json::{json, Value};
use std::time::Instant;
use crate::ndpol::NdPolicy;

pub fn tokenize_cmd(a: &[String], path: &str) -> Result<()> {
    let g = Gguf::open(path)?;
    let t = Tokenizer::from_gguf(&g)?;
    if let Some(f) = opt(a, "--cases") {
        // JSON array of strings -> JSON array of id lists (parse_special = true), one per line
        let cases: Vec<String> = serde_json::from_str(&std::fs::read_to_string(f)?)?;
        for c in cases { println!("{}", serde_json::to_string(&t.encode(&c, true))?); }
        return Ok(());
    }
    let text = match (opt(a, "--text"), opt(a, "--file")) {
        (Some(s), _) => s.to_string(),
        (None, Some(f)) => std::fs::read_to_string(f)?,
        _ => bail!("--text or --file"),
    };
    let ids = t.encode(&text, !flag(a, "--no-special"));
    println!("{}", ids.iter().map(|i| i.to_string()).collect::<Vec<_>>().join(" "));
    Ok(())
}

pub fn chat_render_cmd(a: &[String], _path: &str) -> Result<()> {
    if let Some(f) = opt(a, "--cases") {
        // JSON array of request bodies -> JSON array of rendered prompts (or "ERROR: ..."), one per line
        let cases: Vec<Value> = serde_json::from_str(&std::fs::read_to_string(f)?)?;
        for c in cases {
            let add_gen = c.get("add_generation_prompt").and_then(|v| v.as_bool()).unwrap_or(true);
            let r = chat::render(&c, add_gen).unwrap_or_else(|e| format!("ERROR: {e}"));
            println!("{}", serde_json::to_string(&r)?);
        }
        return Ok(());
    }
    let body: Value = serde_json::from_str(&std::fs::read_to_string(opt(a, "--json").context("--json")?)?)?;
    let add_gen = body.get("add_generation_prompt").and_then(|v| v.as_bool()).unwrap_or(true);
    print!("{}", chat::render(&body, add_gen)?);
    Ok(())
}

fn eog(t: &Tokenizer) -> Vec<i32> {
    let mut v = vec![t.eos];
    for s in ["<|im_end|>", "<|endoftext|>"] { if let Some(i) = t.id(s) { if !v.contains(&i) { v.push(i); } } }
    v
}

/// top-1 / top-2 token, their logits and softmax probabilities
fn top2(lg: &[f32]) -> (usize, f32, usize, f32, f32, f32) {
    let (mut i1, mut i2) = (0usize, 1usize);
    if lg[1] > lg[0] { i1 = 1; i2 = 0; }
    for (i, &v) in lg.iter().enumerate().skip(2) {
        if v > lg[i1] { i2 = i1; i1 = i; } else if v > lg[i2] { i2 = i; }
    }
    let mx = lg[i1];
    let z: f64 = lg.iter().map(|&v| ((v - mx) as f64).exp()).sum();
    (i1, lg[i1], i2, lg[i2], (1.0 / z) as f32, (((lg[i2] - mx) as f64).exp() / z) as f32)
}

/// prompt tokens of one file. Mode: --json / *.json = request body (messages, tools, kwargs) through the chat template;
/// --chat / *.chat.* = file text as one user message (thinking on); --no-think / *.nothink.* = same with thinking off;
/// otherwise the raw text (special tokens parsed).
pub fn build_prompt(a: &[String], t: &Tokenizer, f: &str) -> Result<Vec<i32>> {
    let text = std::fs::read_to_string(f).with_context(|| format!("read {f}"))?;
    let nothink = flag(a, "--no-think") || f.contains(".nothink.");
    let prompt = if flag(a, "--json") || f.ends_with(".json") {
        let body: Value = serde_json::from_str(&text)?;
        chat::render(&body, true)?
    } else if flag(a, "--chat") || f.contains(".chat.") || nothink {
        chat::render(&json!({"messages": [{"role": "user", "content": text}],
                             "chat_template_kwargs": {"enable_thinking": !nothink}}), true)?
    } else { text };
    Ok(t.encode(&prompt, true))
}

/// greedy generation for one or more prompt files (comma separated), model loaded once
pub fn generate(a: &[String], path: &str) -> Result<()> {
    let g = Gguf::open(path)?;
    let tk = Tokenizer::from_gguf(&g)?;
    let files: Vec<String> = opt(a, "--prompt-file").context("--prompt-file required")?.split(',').map(|s| s.to_string()).collect();
    let prompts: Vec<Vec<i32>> = files.iter().map(|f| build_prompt(a, &tk, f)).collect::<Result<_>>()?;
    let n: usize = opt(a, "--n").map(|v| v.parse().unwrap()).unwrap_or(64);
    let (layers, ctx, budget) = model_opts(a);
    let maxp = prompts.iter().map(|p| p.len()).max().unwrap();
    let ub: usize = opt(a, "--ub").map(|v| v.parse().unwrap()).unwrap_or(2048).min(maxp.max(1));
    if maxp + n > ctx { bail!("prompt {maxp} + n {n} > ctx {ctx}"); }
    let h = Hip::new()?;
    let nd: Option<usize> = opt(a, "--mtp").map(|v| v.parse().unwrap());
    let m = Model::new_full(&h, &g, layers, ctx, flag(a, "--stream"), budget, ub, nd.map(|n| n + 1).unwrap_or(0), opt(a, "--vocab-limit").map(|v| v.parse().unwrap()))?;
    let margins = flag(a, "--margins");
    let stops = if flag(a, "--ignore-eos") { vec![] } else { eog(&tk) };
    // --profile F / XTX_PROFILE: every prompt runs twice, unprofiled then profiled; the generated ids must be identical
    let profiling = match crate::prof::path_from(a) { Some(pp) => { crate::prof::init(&h, &pp, a)?; true } None => false };
    let npass = if profiling { 2 } else { 1 };
    let mut ident = (0usize, 0usize);
    let mut passes: Vec<Value> = vec![];
    if let Some(nd) = nd {
        // speculative path (nd = 0: batched decode rounds without drafts)
        m.draft_vocab_args(&h, a)?;
        let mut sp = Spec::new(&m, &h, nd)?.with_policy(a, "off", m.dhead.borrow().is_some() || m.draft_vocab.get() > 0)?;
        if sp.pol.on() { println!("mtp policy: {}", sp.pol.describe()); }
        for (f, toks) in files.iter().zip(&prompts) {
          let mut outs: Vec<Vec<i32>> = vec![];
          for pass in 0..npass {
            if pass == 1 { crate::prof::enable(true); crate::prof::gap_label("generate"); println!("(profiled pass)"); }
            m.reset(&h)?;
            println!("=== prompt {f}: {} tokens", toks.len());
            println!("prompt ids: {}", toks.iter().map(|i| i.to_string()).collect::<Vec<_>>().join(" "));
            let t0 = Instant::now();
            m.prefill(&h, toks, None)?;
            m.set_sampling(&h, &Sampling::default())?;
            let first = m.spec_start(&h, toks)?;
            let pp_s = t0.elapsed().as_secs_f64();
            m.reset_stats(&h)?;
            let t1 = Instant::now();
            sp.pol.reset_stats();
            let (out, rounds) = sp.run(&m, &h, first, n, &stops)?;
            let tg_s = t1.elapsed().as_secs_f64();
            let (dr, ac) = m.spec_stats(&h)?;
            println!("generated ids: {}", out.iter().map(|i| i.to_string()).collect::<Vec<_>>().join(" "));
            println!("generated text: {:?}", tk.decode(&out));
            println!("prefill: {} tokens in {:.3} s = {:.1} tok/s (ub {ub}, includes the first token)", toks.len(), pp_s, toks.len() as f64 / pp_s);
            println!("decode: {} tokens after the first in {:.3} s = {:.1} tok/s ({} rounds, mtp {nd}: drafted {dr} accepted {ac} = {:.1}%{}{})",
                     out.len() - 1, tg_s, (out.len() - 1) as f64 / tg_s, rounds, 100.0 * ac as f64 / dr.max(1) as f64,
                     if sp.graphs { ", hipGraph" } else { "" }, if sp.pol.on() { format!(", rounds per nd {}", sp.pol.hist_str()) } else { String::new() });
            if profiling {
                if pass == 0 && !sp.pol.on() { crate::prof::seg_ref(&m.round_label(nd), 1e3 * tg_s / rounds.max(1) as f64, "generate: unprofiled decode wall per round (incl. host)"); }
                passes.push(json!({"prompt": f, "pass": if pass == 0 { "unprofiled" } else { "profiled" }, "prompt_tokens": toks.len(), "pp_s": pp_s, "tg_s": tg_s, "rounds": rounds, "gen": out.len()}));
                if pass == 1 { crate::prof::harvest(&h)?; crate::prof::enable(false); }
            }
            outs.push(out);
          }
          if outs.len() == 2 { ident.1 += 1; if outs[0] == outs[1] { ident.0 += 1; } else { println!("PROFILER IDENTITY FAILURE: profiled ids differ for {f}"); } }
        }
        if profiling { gen_prof_finish(&h, ident, passes)?; }
        return Ok(());
    }
    let graph0 = if m.stream { None } else { h.begin_capture()?; m.step(&h, None)?; Some(h.end_capture()?) };
    let mut graph_p: Option<Graph> = None;
    for (f, toks) in files.iter().zip(&prompts) {
      let mut outs: Vec<Vec<i32>> = vec![];
      for pass in 0..npass {
        if pass == 1 {
            crate::prof::enable(true); crate::prof::gap_label("generate"); println!("(profiled pass)");
            if graph_p.is_none() && !m.stream { graph_p = Some({ h.begin_capture()?; m.step(&h, None)?; h.end_capture()? }); }
        }
        let graph = if pass == 1 { &graph_p } else { &graph0 };
        m.reset(&h)?;
        println!("=== prompt {f}: {} tokens", toks.len());
        println!("prompt ids: {}", toks.iter().map(|i| i.to_string()).collect::<Vec<_>>().join(" "));
        let t0 = Instant::now();
        m.prefill(&h, toks, None)?;
        h.sync()?;
        let pp_s = t0.elapsed().as_secs_f64();
        let mut out = vec![];
        let mut margin_lines = vec![];
        let t1 = Instant::now();
        let mut steps = 0usize;
        for i in 0..n {
            let tok = m.read_i32(&h, "tok")?;
            if margins {
                let lg = m.logits(&h)?;
                let (i1, l1, i2, l2, p1, p2) = top2(&lg);
                margin_lines.push(format!("step {i}: top1 {i1} ({l1:.3}, p {p1:.3}) top2 {i2} ({l2:.3}, p {p2:.3}) gap {:.3}", l1 - l2));
            }
            out.push(tok);
            if stops.contains(&tok) || i + 1 == n { break; }
            match &graph { Some(gr) => h.graph_launch(gr)?, None => m.step(&h, None)? }
            steps += 1;
        }
        h.sync()?;
        let tg_s = t1.elapsed().as_secs_f64();
        for l in &margin_lines { println!("{l}"); }
        println!("generated ids: {}", out.iter().map(|i| i.to_string()).collect::<Vec<_>>().join(" "));
        println!("generated text: {:?}", tk.decode(&out));
        println!("prefill: {} tokens in {:.3} s = {:.1} tok/s (ub {ub}, includes LM head of the last token)", toks.len(), pp_s, toks.len() as f64 / pp_s);
        if steps > 0 {
            println!("decode: {steps} steps in {:.3} s = {:.1} tok/s (greedy, per-token host readback{}{})", tg_s, steps as f64 / tg_s,
                     if margins { ", logits readback: not a speed measurement" } else { "" }, if graph.is_some() { ", hipGraph" } else { "" });
        }
        if profiling {
            if pass == 0 && steps > 0 { crate::prof::seg_ref("decode step", 1e3 * tg_s / steps as f64, "generate: unprofiled decode wall per step (incl. readback)"); }
            passes.push(json!({"prompt": f, "pass": if pass == 0 { "unprofiled" } else { "profiled" }, "prompt_tokens": toks.len(), "pp_s": pp_s, "tg_s": tg_s, "steps": steps}));
            if pass == 1 { crate::prof::harvest(&h)?; crate::prof::enable(false); }
        }
        outs.push(out);
      }
      if outs.len() == 2 { ident.1 += 1; if outs[0] == outs[1] { ident.0 += 1; } else { println!("PROFILER IDENTITY FAILURE: profiled ids differ for {f}"); } }
    }
    if profiling { gen_prof_finish(&h, ident, passes)?; }
    Ok(())
}

/// generate --profile: identity of the profiled pass, per-pass wall times (prefill / decode, unprofiled vs profiled)
fn gen_prof_finish(h: &Hip, ident: (usize, usize), passes: Vec<Value>) -> Result<()> {
    println!("profiler identity: generated ids identical with the profiler on/off for {}/{} prompts", ident.0, ident.1);
    let tot = |p: &str, k: &str| passes.iter().filter(|x| x["pass"] == p).map(|x| x[k].as_f64().unwrap_or(0.0)).sum::<f64>();
    let (pu, pp, tu, tp) = (tot("unprofiled", "pp_s"), tot("profiled", "pp_s"), tot("unprofiled", "tg_s"), tot("profiled", "tg_s"));
    println!("profiler wall: prefill {pu:.3} -> {pp:.3} s (x{:.3}), decode {tu:.3} -> {tp:.3} s (x{:.3}) (unprofiled -> profiled)", pp / pu.max(1e-9), tp / tu.max(1e-9));
    crate::prof::note("identity_profiled_vs_unprofiled", json!({"identical": ident.0, "prompts": ident.1}));
    crate::prof::note("wall_unprofiled_vs_profiled", json!({"prefill_s": [pu, pp], "decode_s": [tu, tp], "passes": passes}));
    crate::prof::finish(h)?;
    Ok(())
}

/// speculative generation driver: round graphs (one per draft count, captured on first use), stop handling.
/// The graph cache is keyed by Model::round_key (draft count + draft-vocabulary configuration + forced buffer): a key
/// change (another nd, set_draft_vocab, swap_draft, set_forced) captures a new graph instead of replaying a stale one;
/// a graph superseded for the same nd is destroyed.
/// Opt 7: `pol` chooses the draft count of each round (default fixed = nd; nd is the maximum).
pub struct Spec { pub nd: usize, cache: Vec<(crate::model::spec::RoundKey, Graph)>, pub graphs: bool, pub captures: usize, pub pol: NdPolicy }
impl Spec {
    pub fn new(m: &Model, h: &Hip, nd: usize) -> Result<Self> {
        let _ = h;
        let graphs = !m.stream;
        Ok(Spec { nd, cache: vec![], graphs: graphs && std::env::var("XTX_NO_GRAPH").is_err(), captures: 0, pol: NdPolicy::fixed(nd) })
    }
    /// Opt 7 policy from --mtp-adaptive / --mtp-* flags (default `def`); compact = a reduced draft head is configured
    pub fn with_policy(mut self, a: &[String], def: &str, compact: bool) -> Result<Self> {
        self.pol = NdPolicy::from_args(a, self.nd, def, compact)?;
        Ok(self)
    }
    /// draft count of the next round at position pos (policy, clamped to the context end); None = context full
    pub fn next_nd(&self, pos: usize, ctx: usize) -> Option<usize> {
        let nd = self.pol.choose(pos).min(self.nd);
        if pos + nd + 1 <= ctx { Some(nd) } else if pos < ctx { Some(0) } else { None }
    }
    /// one round with `nd` drafts (graph replay when possible); returns (n accepted, emitted tokens)
    pub fn round(&mut self, m: &Model, h: &Hip, nd: usize) -> Result<(usize, Vec<i32>)> {
        if self.graphs {
            let key = m.round_key(nd);
            let i = match self.cache.iter().position(|(k, _)| *k == key) {
                Some(i) => i,
                None => {
                    if let Some(j) = self.cache.iter().position(|(k, _)| k.nd == nd) {
                        h.sync()?;
                        let (_, g) = self.cache.swap_remove(j);
                        h.graph_destroy(g)?;
                    }
                    self.cache.push((key, m.capture_round(h, nd)?));
                    self.captures += 1;
                    self.cache.len() - 1
                }
            };
            if crate::prof::on() {
                let t0 = Instant::now();
                h.graph_launch(&self.cache[i].1)?;
                let t1 = Instant::now();
                let r = m.round_result(h, nd)?;
                crate::prof::host_ms("round: graph launch call", (t1 - t0).as_secs_f64() * 1e3);
                crate::prof::host_ms("round: result wait + read", t1.elapsed().as_secs_f64() * 1e3);
                crate::prof::maybe_harvest(h)?;
                return Ok(r);
            }
            h.graph_launch(&self.cache[i].1)?;
        } else { m.spec_round(h, nd)?; }
        m.round_result(h, nd)
    }
    /// generate up to n tokens (including `first`, already sampled); stops after a token in `stops`
    pub fn run(&mut self, m: &Model, h: &Hip, first: i32, n: usize, stops: &[i32]) -> Result<(Vec<i32>, usize)> {
        let mut out = vec![first];
        let mut rounds = 0;
        let mut pos = m.pos(h)?;
        self.pol.reset();
        while out.len() < n && !stops.contains(out.last().unwrap()) {
            let Some(nd) = self.next_nd(pos, m.ctx) else { break };
            let (na, em) = self.round(m, h, nd)?;
            self.pol.observe(nd, na);
            rounds += 1;
            pos += na + 1;
            for t in em { if out.len() < n && !stops.contains(out.last().unwrap()) { out.push(t); } }
        }
        Ok((out, rounds))
    }
}

/// real-text filler: the files (comma separated) concatenated, tokenised in chunks of 400000 characters without special
/// tokens like llama-server's /tokenize with add_special false
pub fn text_tokens(files: &str, tk: &Tokenizer, need: usize) -> Result<Vec<i32>> {
    let mut v = vec![];
    for f in files.split(',') {
        let b = std::fs::read(f).with_context(|| format!("read {f}"))?;
        let text = String::from_utf8_lossy(&b);
        let chars: Vec<char> = text.chars().collect();
        for c in chars.chunks(400_000) { v.extend(tk.encode(&c.iter().collect::<String>(), true)); }
        if v.len() >= need { break; }
    }
    if v.len() < need { bail!("filler text has {} tokens < {need} needed", v.len()); }
    Ok(v)
}

/// synthetic filler: deterministic pseudo-random ordinary token ids (no special tokens)
fn filler(n: usize, tk: &Tokenizer) -> Vec<i32> {
    let mut s = 0x9E3779B97F4A7C15u64;
    let mut v = Vec::with_capacity(n);
    while v.len() < n {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let id = 200 + ((s >> 33) % 150_000) as i32;
        if !tk.is_special(id) { v.push(id); }
    }
    v
}

fn med(v: &mut [f64]) -> (f64, f64, f64) {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    (v[v.len() / 2], v[0], v[v.len() - 1])
}

/// Same protocol as tools/llama_depth.py: per depth D, fill D filler tokens (timed separately), then
/// WARMUP + REPS rounds of: rewind to D (KV prefix kept, recurrent state restored from a snapshot), prefill a different
/// CHUNK of new tokens (PP at depth D), decode GEN tokens greedily (TG = (GEN-1) tokens after the first / time).
/// --filler-text F1[,F2]: real text (tokenised like llama-server /tokenize), else synthetic ids; --mtp N: speculative decode
/// (acceptance reported); --dump-ids FILE: the token ids used (one JSON array) for tools/llama_depth.py --ids.
pub fn depth_bench(a: &[String], path: &str) -> Result<()> {
    let g = Gguf::open(path)?;
    let tk = Tokenizer::from_gguf(&g)?;
    let depths: Vec<usize> = opt(a, "--depths").unwrap_or("0,65536,126976").split(',').map(|s| s.parse().unwrap()).collect();
    let chunk: usize = opt(a, "--chunk").map(|v| v.parse().unwrap()).unwrap_or(2048);
    let gen: usize = opt(a, "--gen").map(|v| v.parse().unwrap()).unwrap_or(128);
    let reps: usize = opt(a, "--reps").map(|v| v.parse().unwrap()).unwrap_or(5);
    let warmup: usize = opt(a, "--warmup").map(|v| v.parse().unwrap()).unwrap_or(1);
    let ub: usize = opt(a, "--ub").map(|v| v.parse().unwrap()).unwrap_or(2048);
    let nd: Option<usize> = opt(a, "--mtp").map(|v| v.parse().unwrap());
    let (layers, _, budget) = model_opts(a);
    let ctx: usize = opt(a, "--ctx").map(|v| v.parse().unwrap()).unwrap_or(131072);
    let maxd = *depths.iter().max().unwrap();
    if maxd + chunk + gen + 8 > ctx { bail!("depth {maxd} + chunk {chunk} + gen {gen} > ctx {ctx}"); }
    let need = maxd + (reps + warmup + 2) * chunk;
    let toks = match opt(a, "--filler-text") { Some(f) => text_tokens(f, &tk, need)?, None => filler(need, &tk) };
    if let Some(f) = opt(a, "--dump-ids") { std::fs::write(f, serde_json::to_string(&toks[..need])?)?; }
    let h = Hip::new()?;
    let (free0, total) = h.mem_info()?;
    let stream = flag(a, "--stream");
    let m = Model::new_full(&h, &g, layers, ctx, stream, budget, ub, nd.map(|n| n + 1).unwrap_or(0), opt(a, "--vocab-limit").map(|v| v.parse().unwrap()))?;
    let partial = opt(a, "--layers").is_some() || stream;
    // Opt 5: draft-vocabulary variants (N[@K], prefix f = the first N ids instead of the ranked file), each with its own
    // configuration and round graphs; without --draft-variants one variant from --draft-vocab/-file/--draft-full-steps
    let dfile = opt(a, "--draft-vocab-file").map(crate::dvocab::load_ids).transpose()?;
    let mut vars: Vec<(String, crate::model::DraftCfg, Option<Spec>)> = vec![];
    let vspecs: Vec<String> = match opt(a, "--draft-variants") {
        Some(v) => v.split(',').map(|x| x.to_string()).collect(),
        None => vec![format!("{}@{}", opt(a, "--draft-vocab").unwrap_or("0"), opt(a, "--draft-full-steps").unwrap_or("0"))],
    };
    for vs in &vspecs {
        let (first, rest) = match vs.strip_prefix('f') { Some(r) => (true, r), None => (false, vs.as_str()) };
        let (n, k) = match rest.split_once('@') { Some((n, k)) => (n.parse::<usize>()?, k.parse::<usize>()?), None => (rest.parse::<usize>()?, 0) };
        let bytes = m.set_draft_vocab(&h, n, if first { None } else { dfile.as_deref() }, k)?;
        let name = if n == 0 { "full".to_string() } else { format!("{}{}k{}", if first || dfile.is_none() { "first" } else { "" }, n / 1024,
                                                                       if k > 0 { format!("@{k}") } else { String::new() }) };
        if n > 0 { println!("draft variant {name}: N {n}, full-head draft steps {k}, compact head {:.1} MB", bytes as f64 / 1e6); }
        vars.push((name, m.swap_draft(Default::default()), match nd { Some(x) => Some(Spec::new(&m, &h, x)?.with_policy(a, "off", n > 0)?), None => None }));
    }
    let multi = vars.len() > 1;
    let graph = if stream || nd.is_some() { None } else { h.begin_capture()?; m.step(&h, None)?; Some(h.end_capture()?) };
    // --profile F / XTX_PROFILE: after the timed reps of each depth, one more rep per variant runs profiled (segments
    // suffixed " @d<bucket>"; the unprofiled medians of the same depth are the reference)
    let profiling = match crate::prof::path_from(a) { Some(pp) => { crate::prof::init(&h, &pp, a)?; true } None => false };
    let mut graph_p: Option<Graph> = None;
    let mut prof_runs: Vec<Value> = vec![];
    // --forced-gen FILE: the generated tokens of another engine per depth and rep ({"<depth>": [[ids], ..]}, warmup rep
    // first, as tools/llama_depth.py --save-gen); the MTP drafts are scored against that text ("forced acceptance")
    let forced: Option<Value> = match opt(a, "--forced-gen") { Some(f) => Some(serde_json::from_str(&std::fs::read_to_string(f)?)?), None => None };
    if forced.is_some() { for v in vars.iter_mut() { if let Some(spx) = v.2.as_mut() { spx.graphs = false; } } }
    // --save-gen FILE: this run's generated tokens (first variant) in the --forced-gen format
    let mut saved = serde_json::Map::new();
    let mut peak = total - h.mem_info()?.0;
    println!("filler: {} ids [0..5]: {:?}", if opt(a, "--filler-text").is_some() { "real text" } else { "synthetic" }, &toks[..5]);
    println!("depth-bench: chunk {chunk}, gen {gen}, reps {reps} (+{warmup} warmup), ub {ub}, ctx {ctx}, mtp {}{}{}",
             nd.map(|n| n.to_string()).unwrap_or("off".into()), if multi { format!(", draft variants {}", vars.iter().map(|v| v.0.as_str()).collect::<Vec<_>>().join(" ")) } else { String::new() },
             if partial { "  [PARTIAL/STREAMED MODEL: not model speeds]" } else { "" });
    for v in &vars { if let Some(sp) = &v.2 { if sp.pol.on() { println!("mtp policy [{}]: {}", v.0, sp.pol.describe()); } } }
    for &d in &depths {
        m.reset(&h)?;
        let mut fill_s = 0.0;
        if d > 0 {
            let t0 = Instant::now();
            m.prefill(&h, &toks[..d], None)?;
            h.sync()?;
            fill_s = t0.elapsed().as_secs_f64();
            println!("  depth {d}: fill {d} tokens in {fill_s:.2} s = {:.0} tok/s", d as f64 / fill_s);
        }
        let snap = m.snapshot(&h)?;
        let pend = if m.has_mtp() { Some(m.read_pend(&h)?) } else { None };
        let nv = vars.len();
        let (mut pps, mut tgs, mut accs, mut rms) = (vec![vec![]; nv], vec![vec![]; nv], vec![vec![]; nv], vec![vec![]; nv]);
        let mut gens: Vec<Vec<i32>> = vec![];
        let mut ndiff = vec![0usize; nv];
        for i in 0..warmup + reps {
          for (vi, var) in vars.iter_mut().enumerate() {
            let cfg = std::mem::take(&mut var.1);
            var.1 = m.swap_draft(cfg);   // the model's (empty) configuration is parked in var.1 meanwhile
            m.restore(&h, &snap)?;
            if let Some(pd) = &pend { m.write_pend(&h, pd)?; }
            if m.pos(&h)? != d { bail!("restore failed"); }
            let off = d + (i + 1) * chunk;
            let t0 = Instant::now();
            m.prefill(&h, &toks[off..off + chunk], None)?;
            let mut acc = None;
            let mut rinfo = None;
            let (pp, tg) = if let Some(spx) = var.2.as_mut() {
                m.set_sampling(&h, &Sampling::default())?;
                let mut first = m.spec_start(&h, &toks[..off + chunk])?;
                let pp = chunk as f64 / t0.elapsed().as_secs_f64();
                let fgen: Option<Vec<i32>> = forced.as_ref().and_then(|f| f.get(d.to_string())).and_then(|v| v.get(i))
                    .and_then(|v| v.as_array()).map(|v| v.iter().map(|x| x.as_i64().unwrap() as i32).collect());
                if forced.is_some() {
                    let fg = fgen.as_ref().with_context(|| format!("--forced-gen has no tokens for depth {d} rep {i}"))?;
                    let base = m.pos(&h)?;
                    m.set_forced(&h, Some((fg, base)))?;
                    first = fg[0];
                    m.set_pending(&h, first)?;
                }
                m.reset_stats(&h)?;
                spx.pol.reset_stats();
                let t1 = Instant::now();
                let glen = fgen.as_ref().map(|f| f.len()).unwrap_or(gen).min(gen);
                let (out, rounds) = spx.run(&m, &h, first, glen, &[])?;
                h.sync()?;
                let tg_s = t1.elapsed().as_secs_f64();
                if forced.is_some() {
                    m.set_forced(&h, None)?;
                    let same = out.iter().zip(fgen.as_ref().unwrap()).take_while(|(x, y)| x == y).count();
                    if same < out.len() { bail!("forced run diverged from the forced tokens at {same}"); }
                }
                let tg = (out.len() - 1) as f64 / tg_s;
                let (dr, ac) = m.spec_stats(&h)?;
                acc = Some(ac as f64 / dr.max(1) as f64);
                rinfo = Some((rounds, 1e3 * tg_s / rounds.max(1) as f64, (out.len() - 1) as f64 / rounds.max(1) as f64, if spx.pol.on() { format!(", rounds per nd {}", spx.pol.hist_str()) } else { String::new() }));
                if vi == 0 {
                    saved.entry(d.to_string()).or_insert_with(|| json!([])).as_array_mut().unwrap().push(json!(out));
                    gens.push(out);
                } else if gens.get(i) != Some(&out) { ndiff[vi] += 1; }
                (pp, tg)
            } else {
                h.sync()?;
                let pp = chunk as f64 / t0.elapsed().as_secs_f64();
                let t1 = Instant::now();
                for _ in 0..gen - 1 { match &graph { Some(gr) => h.graph_launch(gr)?, None => m.step(&h, None)? } }
                h.sync()?;
                (pp, (gen - 1) as f64 / t1.elapsed().as_secs_f64())
            };
            let cfg = std::mem::take(&mut var.1);
            var.1 = m.swap_draft(cfg);
            peak = peak.max(total - h.mem_info()?.0);
            let endpos = m.pos(&h)?;
            let lab = if multi { format!(" [{}]", var.0) } else { String::new() };
            println!("  d={d} rep {i}{lab}{}: pp {pp:.0} tok/s, tg {tg:.1} tok/s{} (pos after {endpos}){}", if i < warmup { " (warmup)" } else { "" },
                     acc.map(|x| format!(", {}draft acceptance {:.1}%", if forced.is_some() { "forced-text " } else { "" }, 100.0 * x)).unwrap_or_default(),
                     rinfo.as_ref().map(|(r, ms, tpr, nh)| format!(", {r} rounds, {ms:.3} ms/round, {tpr:.2} tok/round{nh}")).unwrap_or_default());
            if i >= warmup { pps[vi].push(pp); tgs[vi].push(tg); if let Some(x) = acc { accs[vi].push(x); } if let Some(r) = &rinfo { rms[vi].push(r.1); } }
          }
        }
        if profiling {
            crate::prof::set_suffix(&format!(" @d{}", crate::prof::depth_bucket(d)));
            for (vi, var) in vars.iter_mut().enumerate() {
                let cfg = std::mem::take(&mut var.1);
                var.1 = m.swap_draft(cfg);
                m.restore(&h, &snap)?;
                if let Some(pd) = &pend { m.write_pend(&h, pd)?; }
                let off = d + (warmup + reps + 1) * chunk;
                if graph.is_some() && graph_p.is_none() {
                    crate::prof::enable(true);
                    graph_p = Some({ h.begin_capture()?; m.step(&h, None)?; h.end_capture()? });
                    crate::prof::enable(false);
                }
                h.sync()?;
                crate::prof::enable(true);
                crate::prof::gap_label("depth-bench");
                let t0 = Instant::now();
                m.prefill(&h, &toks[off..off + chunk], None)?;
                let (pp, tg, rounds) = if let Some(spx) = var.2.as_mut() {
                    m.set_sampling(&h, &Sampling::default())?;
                    let first = m.spec_start(&h, &toks[..off + chunk])?;
                    let pp = chunk as f64 / t0.elapsed().as_secs_f64();
                    m.reset_stats(&h)?;
                    let t1 = Instant::now();
                    let (out, rounds) = spx.run(&m, &h, first, gen, &[])?;
                    h.sync()?;
                    (pp, (out.len() - 1) as f64 / t1.elapsed().as_secs_f64(), rounds)
                } else {
                    h.sync()?;
                    let pp = chunk as f64 / t0.elapsed().as_secs_f64();
                    let t1 = Instant::now();
                    for _ in 0..gen - 1 { match &graph_p { Some(gr) => h.graph_launch(gr)?, None => m.step(&h, None)? } }
                    h.sync()?;
                    (pp, (gen - 1) as f64 / t1.elapsed().as_secs_f64(), gen - 1)
                };
                crate::prof::harvest(&h)?;
                crate::prof::enable(false);
                let (ppm, tgm) = (med(&mut pps[vi].clone()).0, med(&mut tgs[vi].clone()).0);
                if chunk <= ub { crate::prof::seg_ref(&format!("prefill ub {chunk} d{}", crate::prof::depth_bucket(d)), 1e3 * chunk as f64 / ppm,
                                                      "depth-bench median PP of the timed reps (wall: incl. MTP KV, last-token head, first sample)"); }
                match var.2.as_ref() {
                    Some(spx) if !spx.pol.on() => { let rm = med(&mut rms[vi].clone()).0; crate::prof::seg_ref(&m.round_label(spx.nd), rm, "depth-bench median ms/round of the timed reps (wall incl. host)"); }
                    None => crate::prof::seg_ref("decode step", 1e3 / tgm, "depth-bench median TG of the timed reps (graph, wall)"),
                    _ => {}
                }
                println!("  d={d} [{}] (profiled): pp {pp:.0} tok/s (unprofiled median {ppm:.0}), tg {tg:.1} tok/s (unprofiled median {tgm:.1}), {rounds} rounds", var.0);
                prof_runs.push(json!({"depth": d, "variant": var.0, "pp_prof": pp, "pp_unprof_median": ppm, "tg_prof": tg, "tg_unprof_median": tgm, "rounds": rounds}));
                let cfg = std::mem::take(&mut var.1);
                var.1 = m.swap_draft(cfg);
            }
            crate::prof::set_suffix("");
        }
        h.sync()?; h.free(snap.0)?; h.free(snap.1)?;   // the per-depth snapshot (DevBuf has no Drop)
        for vi in 0..nv {
            let (pm, pmin, pmax) = med(&mut pps[vi]);
            let (tm, tmin, tmax) = med(&mut tgs[vi]);
            let accs_s = if accs[vi].is_empty() { String::new() } else { let (am, amin, amax) = med(&mut accs[vi]); format!(", acceptance {:.1}% (min {:.1} max {:.1})", 100.0 * am, 100.0 * amin, 100.0 * amax) };
            let extra = if multi {
                let rm = if rms[vi].is_empty() { String::new() } else { format!(", round {:.3} ms", med(&mut rms[vi]).0) };
                format!("{rm}, text identical to [{}]: {}/{}", vars[0].0, warmup + reps - ndiff[vi], warmup + reps)
            } else { String::new() };
            let lab = if multi { format!(" [{}]", vars[vi].0) } else { String::new() };
            println!("RESULT depth {d}{lab}: PP {pm:.0} tok/s (min {pmin:.0} max {pmax:.0}), TG {tm:.1} tok/s (min {tmin:.1} max {tmax:.1}){accs_s}, fill {:.0} tok/s{extra}{}",
                     if d > 0 { d as f64 / fill_s } else { 0.0 }, if partial { "  [PARTIAL MODEL]" } else { "" });
        }
    }
    if let Some(f) = opt(a, "--save-gen") { std::fs::write(f, serde_json::to_string(&Value::Object(saved))?)?; }
    if profiling { crate::prof::note("depth_bench_profiled_reps", json!(prof_runs)); crate::prof::finish(&h)?; }
    println!("VRAM: device used before load {} MB, peak during bench {} MB (all processes, hipMemGetInfo); xtx share ~{} MB",
             (total - free0) >> 20, peak >> 20, (peak - (total - free0)) >> 20);
    Ok(())
}

/// KV-cache / decode-path quality check against a saved reference (M6).
/// xtx kv-eval <gguf> --prompt-file F1,F2,.. --n N (--save DIR | --compare DIR) [--ctx C] [--ub U] [--stream] [--layers ..]
/// --save: per prompt the logits rows of the prompt end and of N-1 greedy steps (f32) and the greedy token ids -> DIR.
/// --compare: the same prompts; rows of the same positions with the reference's greedy tokens forced as input (teacher
/// forcing): logit relL2, KL(ref || this) of the softmax, top-1 agreement; then a free greedy run of N tokens from the
/// prompt end (restored snapshot): length of the prefix identical to the reference. The KV format and the decode
/// attention kernel of each run come from its own command line / env (--kv-type, -ctk/-ctv, --kv-rot, XTX_DEC_ATTN).
pub fn kv_eval(a: &[String], path: &str) -> Result<()> {
    let g = Gguf::open(path)?;
    let tk = Tokenizer::from_gguf(&g)?;
    let files: Vec<String> = opt(a, "--prompt-file").context("--prompt-file required")?.split(',').map(|s| s.to_string()).collect();
    let prompts: Vec<Vec<i32>> = files.iter().map(|f| build_prompt(a, &tk, f)).collect::<Result<_>>()?;
    let n: usize = opt(a, "--n").map(|v| v.parse().unwrap()).unwrap_or(16).max(1);
    let (layers, ctx, budget) = model_opts(a);
    let maxp = prompts.iter().map(|p| p.len()).max().unwrap();
    let ub: usize = opt(a, "--ub").map(|v| v.parse().unwrap()).unwrap_or(2048).min(maxp.max(1));
    if maxp + n > ctx { bail!("prompt {maxp} + n {n} > ctx {ctx}"); }
    let (save, cmp) = (opt(a, "--save").map(|s| s.to_string()), opt(a, "--compare").map(|s| s.to_string()));
    if save.is_some() == cmp.is_some() { bail!("exactly one of --save DIR / --compare DIR"); }
    let h = Hip::new()?;
    let m = Model::new_full(&h, &g, layers, ctx, flag(a, "--stream"), budget, ub, 0, opt(a, "--vocab-limit").map(|v| v.parse().unwrap()))?;
    println!("kv-eval: KV {}, decode attention {}, {} prompts, n {n}", m.kv.describe(), m.pk.dec_attn, prompts.len());
    let graph = if m.stream { None } else { h.begin_capture()?; m.step(&h, None)?; Some(h.end_capture()?) };
    let step = |m: &Model| -> Result<()> { match &graph { Some(gr) => h.graph_launch(gr), None => m.step(&h, None) } };
    let vocab = m.c.vocab;
    let to_bytes = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
    // summary accumulators: (prompt-end relL2, KL, top1), all rows (relL2 sum, KL sum, top1 count, rows), greedy prefix
    let (mut e_rel, mut e_kl, mut e_top) = (vec![], vec![], 0usize);
    let (mut a_rel, mut a_kl, mut a_top, mut a_rows) = (0f64, 0f64, 0usize, 0usize);
    let (mut max_kl, mut same_all, mut pref_sum) = (0f64, 0usize, 0usize);
    for (pi, (f, toks)) in files.iter().zip(&prompts).enumerate() {
        m.reset(&h)?;
        m.prefill(&h, toks, None)?;
        h.sync()?;
        if let Some(dir) = &save {
            std::fs::create_dir_all(dir)?;
            let mut rows = Vec::with_capacity(n * vocab * 4);
            let mut gen = vec![];
            for k in 0..n {
                if k > 0 { step(&m)?; h.sync()?; }
                rows.extend(to_bytes(&m.logits(&h)?));
                gen.push(m.read_i32(&h, "tok")?);
            }
            std::fs::write(format!("{dir}/p{pi}.f32"), &rows)?;
            std::fs::write(format!("{dir}/p{pi}.json"), serde_json::to_string(&json!({"file": f, "prompt_len": toks.len(), "greedy": gen}))?)?;
            println!("saved {f}: {} prompt tokens, {n} rows, greedy {:?}", toks.len(), &gen[..gen.len().min(8)]);
            continue;
        }
        let dir = cmp.as_ref().unwrap();
        let meta: Value = serde_json::from_str(&std::fs::read_to_string(format!("{dir}/p{pi}.json"))?)?;
        if meta["prompt_len"].as_u64() != Some(toks.len() as u64) { bail!("reference prompt {pi} has a different length"); }
        let rgen: Vec<i32> = meta["greedy"].as_array().context("greedy")?.iter().map(|v| v.as_i64().unwrap() as i32).collect();
        let rb = std::fs::read(format!("{dir}/p{pi}.f32"))?;
        let rn = (rb.len() / (vocab * 4)).min(n).min(rgen.len());
        let snap = m.snapshot(&h)?;
        let mut rel = vec![]; let mut kls = vec![]; let mut tops = 0usize; let mut top0 = false; let mut first = 0i32;
        for k in 0..rn {
            if k > 0 { m.set_token(&h, rgen[k - 1])?; step(&m)?; h.sync()?; }
            let t = m.logits(&h)?;
            let r: Vec<f32> = rb[k * vocab * 4..(k + 1) * vocab * 4].chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
            let (mut d2, mut r2) = (0f64, 0f64);
            for (x, y) in t.iter().zip(&r) { d2 += ((x - y) as f64).powi(2); r2 += (*y as f64).powi(2); }
            let lse = |v: &[f32]| -> f64 { let mx = v.iter().cloned().fold(f32::NEG_INFINITY, f32::max) as f64; mx + v.iter().map(|&x| (x as f64 - mx).exp()).sum::<f64>().ln() };
            let (lr, lt) = (lse(&r), lse(&t));
            let kl: f64 = r.iter().zip(&t).map(|(&y, &x)| { let pr = (y as f64 - lr).exp(); if pr > 0.0 { pr * ((y as f64 - lr) - (x as f64 - lt)) } else { 0.0 } }).sum();
            let am = |v: &[f32]| v.iter().enumerate().fold((0usize, f32::NEG_INFINITY), |b, (i, &x)| if x > b.1 { (i, x) } else { b }).0;
            let top = am(&t) == am(&r);
            if k == 0 { top0 = top; first = am(&t) as i32; }
            rel.push((d2 / r2).sqrt()); kls.push(kl.max(0.0)); tops += top as usize;
        }
        // free greedy run from the prompt end
        m.restore(&h, &snap)?;
        h.sync()?; h.free(snap.0)?; h.free(snap.1)?;   // DevBuf has no Drop
        m.set_token(&h, first)?;
        let mut gen = vec![first];
        while gen.len() < rgen.len().min(n) { step(&m)?; h.sync()?; gen.push(m.read_i32(&h, "tok")?); }
        let pref = gen.iter().zip(&rgen).take_while(|(x, y)| x == y).count();
        let same = pref == gen.len();
        println!("{f}: {} prompt tokens | prompt end: relL2 {:.3e} KL {:.3e} top1 {} | {rn} rows: mean relL2 {:.3e} mean KL {:.3e} max KL {:.3e} top1 {}/{rn} | greedy identical prefix {pref}/{}{}",
                 toks.len(), rel[0], kls[0], if top0 { "same" } else { "DIFFERENT" },
                 rel.iter().sum::<f64>() / rn as f64, kls.iter().sum::<f64>() / rn as f64, kls.iter().cloned().fold(0.0, f64::max), tops, gen.len(),
                 if same { " (identical)" } else { "" });
        e_rel.push(rel[0]); e_kl.push(kls[0]); e_top += top0 as usize;
        a_rel += rel.iter().sum::<f64>(); a_kl += kls.iter().sum::<f64>(); a_top += tops; a_rows += rn;
        max_kl = max_kl.max(kls.iter().cloned().fold(0.0, f64::max));
        same_all += same as usize; pref_sum += pref;
    }
    if let Some(dir) = &cmp {
        let np = prompts.len();
        let med = |v: &mut Vec<f64>| { v.sort_by(|a, b| a.partial_cmp(b).unwrap()); v[v.len() / 2] };
        println!("SUMMARY vs {dir}: {np} prompts | prompt end: median relL2 {:.3e}, median KL {:.3e}, top-1 {e_top}/{np} | all {a_rows} rows: mean relL2 {:.3e}, mean KL {:.3e}, max KL {:.3e}, top-1 agreement {:.1}% | greedy: {same_all}/{np} prompts identical over n, mean identical prefix {:.1} tokens",
                 med(&mut e_rel), med(&mut e_kl), a_rel / a_rows as f64, a_kl / a_rows as f64, max_kl, 100.0 * a_top as f64 / a_rows as f64, pref_sum as f64 / np as f64);
    }
    Ok(())
}

/// Opt 7: per-position MTP draft acceptance trace (aggregates only: accepted-draft counts, no text or ids are written).
/// xtx spec-trace <gguf> (--prompt-file F1,.. | --replay SET.json --parity odd|even|all [--limit N]) --n N --mtp K
///                [--draft-variants 0,32768 --draft-vocab-file F] [--ignore-eos] [--stream] [--out FILE]
/// Greedy generation one token per round (nd = 0 rounds); before each round every draft variant runs K draft steps
/// from the current position (Model::draft_only). L(p) = leading drafts equal to the generated continuation
/// (0..K, truncated at the end of the text). The drafts made from p do not depend on how earlier rounds were cut
/// (draft step i reads only committed MTP KV and its own steps' entries), so L(p) gives the accepted count of a round
/// with nd drafts starting at p for every nd <= K: min(L(p), nd) - the input of an offline draft-count policy
/// simulation (xtx mtp-sim). Replay items are rendered like opt6_replay.py's request (tools, thinking off); read by path.
pub fn spec_trace(a: &[String], path: &str) -> Result<()> {
    let g = Gguf::open(path)?;
    let tk = Tokenizer::from_gguf(&g)?;
    let k: usize = opt(a, "--mtp").map(|v| v.parse().unwrap()).unwrap_or(4);
    let n: usize = opt(a, "--n").map(|v| v.parse().unwrap()).unwrap_or(128);
    let mut items: Vec<(String, Vec<i32>)> = vec![];
    if let Some(f) = opt(a, "--prompt-file") {
        for f in f.split(',') { items.push((f.rsplit('/').next().unwrap().to_string(), build_prompt(a, &tk, f)?)); }
    }
    if let Some(f) = opt(a, "--replay") {
        let d: Value = serde_json::from_str(&std::fs::read_to_string(f)?)?;
        let par = opt(a, "--parity").unwrap_or("odd");
        let lim: usize = opt(a, "--limit").map(|v| v.parse().unwrap()).unwrap_or(usize::MAX);
        let its = d["items"].as_array().context("items")?;
        for (i, it) in its.iter().enumerate() {
            if !(par == "all" || (i % 2 == 1) == (par == "odd")) { continue; }
            if items.iter().filter(|x| x.0.starts_with("replay")).count() >= lim { break; }
            let body = json!({"messages": it["messages"], "tools": d["tools"], "chat_template_kwargs": {"enable_thinking": false}});
            items.push((format!("replay{i}"), tk.encode(&chat::render(&body, true)?, true)));
        }
    }
    let (layers, ctx, budget) = model_opts(a);
    let maxp = items.iter().map(|p| p.1.len()).max().context("no prompts")?;
    let ub: usize = opt(a, "--ub").map(|v| v.parse().unwrap()).unwrap_or(2048).min(maxp);
    if maxp + n + k + 1 > ctx { bail!("prompt {maxp} + n {n} > ctx {ctx}"); }
    let h = Hip::new()?;
    let m = Model::new_full(&h, &g, layers, ctx, flag(a, "--stream"), budget, ub, k + 1, opt(a, "--vocab-limit").map(|v| v.parse().unwrap()))?;
    let dfile = opt(a, "--draft-vocab-file").map(crate::dvocab::load_ids).transpose()?;
    let mut vars: Vec<(String, crate::model::DraftCfg)> = vec![];
    for vs in opt(a, "--draft-variants").unwrap_or("0").split(',') {
        let nv: usize = vs.parse()?;
        m.set_draft_vocab(&h, nv, dfile.as_deref(), 0)?;
        vars.push((if nv == 0 { "full".into() } else { format!("{}k", nv / 1024) }, m.swap_draft(Default::default())));
    }
    let stops = if flag(a, "--ignore-eos") { vec![] } else { eog(&tk) };
    let mut res = vec![];
    for (label, toks) in &items {
        let t0 = Instant::now();
        m.reset(&h)?;
        m.prefill(&h, toks, None)?;
        m.set_sampling(&h, &Sampling::default())?;
        let mut out = vec![m.spec_start(&h, toks)?];
        let mut drafts: Vec<Vec<Vec<i32>>> = vec![vec![]; vars.len()];
        while out.len() < n && !stops.contains(out.last().unwrap()) {
            for (vi, v) in vars.iter_mut().enumerate() {
                let cfg = std::mem::take(&mut v.1);
                v.1 = m.swap_draft(cfg);
                let d = m.draft_only(&h, k);
                let cfg = std::mem::take(&mut v.1);
                v.1 = m.swap_draft(cfg);
                drafts[vi].push(d?);
            }
            m.spec_round(&h, 0)?;
            let (_, em) = m.round_result(&h, 0)?;
            out.extend(em);
        }
        let mut ls = serde_json::Map::new();
        let mut summ = vec![];
        for (vi, v) in vars.iter().enumerate() {
            let l: Vec<usize> = drafts[vi].iter().enumerate().map(|(p, d)| d.iter().zip(&out[p + 1..]).take_while(|(x, y)| x == y).count()).collect();
            let mut hist = vec![0usize; k + 1];
            for &x in &l { hist[x] += 1; }
            summ.push(format!("{} L-hist {:?}", v.0, hist));
            ls.insert(v.0.clone(), json!(l));
        }
        println!("trace {label}: prompt {} tokens, generated {} in {:.0} s; {}", toks.len(), out.len(), t0.elapsed().as_secs_f64(), summ.join("; "));
        res.push(json!({"label": label, "prompt_len": toks.len(), "gen": out.len(), "eog": stops.contains(out.last().unwrap()), "L": ls}));
        if let Some(f) = opt(a, "--out") { std::fs::write(f, serde_json::to_string(&json!({"K": k, "variants": vars.iter().map(|v| v.0.clone()).collect::<Vec<_>>(), "items": res}))?)?; }
    }
    Ok(())
}

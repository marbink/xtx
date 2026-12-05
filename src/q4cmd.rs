//! Qwen4 (qwen4exp) commands: `q4-forward` (oracle comparison dumps), and the Qwen4 paths of `decode-bench` and
//! `generate` (dispatched from main.rs / gen.rs on the GGUF architecture). Options shared by all:
//!   --ple on|off|auto (default auto = on if the PLE table is present), --ple-file SHARD (PLE-only GGUF shard, as
//!   llama.cpp --ple), --layers, --stream, --ctx, --budget-mb (main.rs model_opts).
use crate::gguf::Gguf;
use crate::hip::Hip;
use crate::q4model::{Decoder, Q4, HD};
use crate::tokenizer::Tokenizer;
use crate::{flag, opt, prof};
use anyhow::{bail, Context, Result};
use std::collections::BTreeMap;
use std::time::Instant;

pub fn is_q4(path: &str) -> bool {
    Gguf::open(path).map(|g| g.get_s("general.architecture") == Some("qwen4exp")).unwrap_or(false)
}

pub fn open(a: &[String], path: &str) -> Result<Gguf> {
    let shards: Vec<String> = opt(a, "--ple-file").map(|s| s.split(',').map(String::from).collect()).unwrap_or_default();
    Gguf::open_with(path, &shards)
}
/// --ple on|off|auto -> Some(true) / Some(false) / None
pub fn ple_mode(a: &[String]) -> Result<Option<bool>> {
    match opt(a, "--ple").unwrap_or("auto") { "on" => Ok(Some(true)), "off" => Ok(Some(false)), "auto" => Ok(None), v => bail!("--ple {v}: on|off|auto") }
}

/// `xtx q4-forward <gguf> --tokens ids | --tokens-file F [--decode] [--dump DIR] [--names a,b] [--layers ..] [--stream]
/// [--ple on|off] [--ub N] [--last N]` (--tokens-file: whitespace-separated ids; --ub: prefill chunk; --last N: logits
/// and dumps of the last N positions only, for long prompts):
/// prefill (batched; XTX_Q4_PREFILL=layer: layer-major decode kernels; --decode: token-by-token decode steps) with the logits of every position -> DIR/logits.f32
/// [T, vocab] and per-token checkpoints -> DIR/<name>.f32 (token-major, llama.cpp names: l_last-<il>, hc_mixed-<il>,
/// linear_attn_out-<il>, attn_output-<il>, ple_*, hc_init, result_norm; --names restricts them, prefixes without the
/// layer suffix allowed). Prints the top-1 of every position.
pub fn forward(a: &[String], path: &str) -> Result<()> {
    let g = open(a, path)?;
    let mut toks = crate::tokens_arg(a, "--tokens");
    if let Some(f) = opt(a, "--tokens-file") {
        toks = std::fs::read_to_string(f).with_context(|| format!("read {f}"))?.split_whitespace().map(|v| v.parse::<i32>()).collect::<Result<_, _>>()?;
    }
    if toks.is_empty() { bail!("--tokens or --tokens-file required"); }
    let (layers, ctx, budget) = crate::model_opts(a);
    let h = Hip::new()?;
    let ub: usize = opt(a, "--ub").map(|v| v.parse().unwrap()).unwrap_or(toks.len()).min(toks.len());
    let m = Q4::new(&h, &g, path, layers, ctx, flag(a, "--stream"), budget, ub, ple_mode(a)?)?;
    let last: usize = opt(a, "--last").map(|v| v.parse().unwrap()).unwrap_or(toks.len()).min(toks.len());
    let from = toks.len() - last;
    m.logits_from.set(from);
    let dir = opt(a, "--dump").map(String::from);
    let names: Option<Vec<String>> = opt(a, "--names").map(|v| v.split(',').map(String::from).collect());
    let want = |n: &str| -> bool {
        dir.is_some() && names.as_ref().map(|v| v.iter().any(|x| x == n || n.rsplit_once('-').map(|(b, _)| b == x).unwrap_or(false))).unwrap_or(true)
    };
    let mut store: BTreeMap<String, Vec<Vec<f32>>> = BTreeMap::new();
    let mut logits: Vec<Vec<f32>> = vec![];
    let t0 = Instant::now();
    {
        let mut dumpf = |name: &str, i: usize, ptr: *mut std::ffi::c_void, n: usize| -> Result<()> {
            if !want(name) || i < from { return Ok(()); }
            let i = i - from;
            h.sync()?;
            let mut v = vec![0u8; n * 4];
            h.d2h_ptr(&mut v, ptr)?;
            let e = store.entry(name.to_string()).or_default();
            if e.len() <= i { e.resize(i + 1, vec![]); }
            e[i] = v.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
            Ok(())
        };
        if flag(a, "--decode") {
            let mut seq = vec![];
            for (i, &t) in toks.iter().enumerate() {
                seq.push(t);
                m.set_token(&h, t)?;
                m.set_short_for(i);
                m.ple_rows(&seq)?;
                let mut d1 = |name: &str, ptr: *mut std::ffi::c_void, n: usize| dumpf(name, i, ptr, n);
                m.step(&h, Some(&mut d1))?;
                h.sync()?;
                logits.push(m.logits(&h)?);
            }
        } else {
            let mut onl = |_i: usize, l: &[f32]| -> Result<()> { logits.push(l.to_vec()); Ok(()) };
            let dumping = dir.is_some();
            m.prefill(&h, &[], &toks, if dumping { Some(&mut dumpf) } else { None }, Some(&mut onl))?;
        }
    }
    h.sync()?;
    println!("q4-forward: {} tokens in {:.2} s ({})", toks.len(), t0.elapsed().as_secs_f64(), if flag(a, "--decode") { "decode steps" } else if crate::q4model::layer_prefill() { "layer-major prefill" } else { "batched prefill" });
    for (i, l) in logits.iter().enumerate() {
        let (b1, v1) = l.iter().enumerate().fold((0, f32::NEG_INFINITY), |acc, (j, &v)| if v > acc.1 { (j, v) } else { acc });
        let mx = v1 as f64;
        let z: f64 = l.iter().map(|&v| (v as f64 - mx).exp()).sum();
        println!("pos {} id {} -> top1 {b1} (p {:.3})", from + i, toks[from + i], 1.0 / z);
    }
    if let Some(d) = &dir {
        std::fs::create_dir_all(d)?;
        let flat: Vec<f32> = logits.iter().flatten().copied().collect();
        std::fs::write(format!("{d}/logits.f32"), crate::as_bytes(&flat))?;
        for (n, rows) in &store {
            let flat: Vec<f32> = rows.iter().flatten().copied().collect();
            std::fs::write(format!("{d}/{n}.f32"), crate::as_bytes(&flat))?;
        }
        println!("wrote {} tensors + logits to {d}", store.len());
    }
    if let Some(gt) = &m.ple { let (hi, mi) = gt.stats(); println!("PLE gather: {hi} rows from the page cache, {mi} read"); }
    Ok(())
}

fn pct(v: &[f64], q: f64) -> f64 {
    if v.is_empty() { return 0.0; }
    let mut s = v.to_vec();
    s.sort_by(|a, b| a.partial_cmp(b).unwrap());
    s[((s.len() - 1) as f64 * q).round() as usize]
}

/// Qwen4 decode-bench: prompt (layer-major prefill), then n greedy decode steps; PLE off: graph replays back to back
/// (GPU-event timing, as the Qwen3.6 decode-bench) and with a per-token readback; PLE on: per token graph A, host row
/// gather, graph B, readback (the host needs every token for the next gather). --ple-evict: drop the PLE table from
/// the page cache before each run (cold gathers).
pub fn decode_bench(a: &[String], path: &str) -> Result<()> {
    let g = open(a, path)?;
    let (layers, ctx, budget) = crate::model_opts(a);
    let partial = layers.is_some();
    let mut prompt = { let p = crate::tokens_arg(a, "--prompt"); if p.is_empty() { vec![760] } else { p } };
    if let Some(f) = opt(a, "--tokens-file") {
        prompt = std::fs::read_to_string(f).with_context(|| format!("read {f}"))?.split_whitespace().map(|v| v.parse::<i32>()).collect::<Result<_, _>>()?;
        if let Some(np) = opt(a, "--prompt-len") { prompt.truncate(np.parse()?); }
    }
    let n: usize = opt(a, "--n").map(|v| v.parse().unwrap()).unwrap_or(64);
    // --fill-depth D: after the prompt, a synthetic context of D cells (Q4::fill_depth) for depth timing
    let fill: usize = opt(a, "--fill-depth").map(|v| v.parse().unwrap()).unwrap_or(0);
    if prompt.len().max(fill) + n + 8 > ctx { bail!("ctx too small"); }
    let ub: usize = opt(a, "--ub").map(|v| v.parse().unwrap()).unwrap_or(prompt.len()).min(prompt.len());
    let h = Hip::new()?;
    let (free0, total) = h.mem_info()?;
    let m = Q4::new(&h, &g, path, layers, ctx, flag(a, "--stream"), budget, ub, ple_mode(a)?)?;
    let profiling = match prof::path_from(a) { Some(pp) => { prof::init(&h, &pp, a)?; true } None => false };
    let evict = flag(a, "--ple-evict");
    let t_pf = Instant::now();
    let use_graph = !flag(a, "--no-graph") && !flag(a, "--stream");
    let tag = if partial { "  [PARTIAL MODEL: --layers subset, timings are not model tok/s]" } else { "" };
    let feed = |m: &Q4| -> Result<Vec<i32>> {
        m.reset(&h)?;
        m.prefill(&h, &[], &prompt, None, None)?;
        h.sync()?;
        if fill > 0 { m.fill_depth(&h, fill)?; }
        let mut seq = prompt.clone();
        seq.push(m.read_i32(&h, "tok")?);
        Ok(seq)
    };
    m.launches.set(0);
    let mut seq = feed(&m)?;
    println!("prefill: {} tokens in {:.2} s ({:.1} tok/s, {}, ub {ub}){}", prompt.len(), t_pf.elapsed().as_secs_f64(),
             prompt.len() as f64 / t_pf.elapsed().as_secs_f64(),
             if crate::q4model::layer_prefill() { "layer-major decode kernels" } else { "batched GEMM prefill" }, if fill > 0 { format!(", then a synthetic context of {fill} cells") } else { String::new() });
    m.launches.set(0);
    let mut dec = Decoder::new(&m, &h, use_graph)?;
    m.launches.set(0);
    m.ple_rows(&seq)?;
    m.set_short_for(seq.len() - 1);
    m.step(&h, None)?;
    h.sync()?;
    println!("launches per decode step: {}{tag}", m.launches.get());
    let (free1, _) = h.mem_info()?;
    println!("VRAM: {} MB used by this process (device free {} -> {} MB of {} MB; planned ~{} MB)", (free0 - free1) >> 20, free0 >> 20, free1 >> 20,
             total >> 20, m.plan_mb);
    // greedy run with readback: the generated ids (and, with --check, eager == graph)
    let run_readback = |m: &Q4, dec: &mut Decoder, seq: &mut Vec<i32>, steps: usize| -> Result<f64> {
        let t0 = Instant::now();
        for _ in 0..steps {
            dec.step(m, &h, seq)?;
            h.stream_sync()?;
            seq.push(m.host_tok());
        }
        Ok(t0.elapsed().as_secs_f64() * 1e3)
    };
    if flag(a, "--check") {
        let mut outs = vec![];
        for mode in 0..2 {
            let mut s = feed(&m)?;
            let mut eager = Decoder::new(&m, &h, false)?;
            let d: &mut Decoder = if mode == 0 { &mut eager } else { &mut dec };
            run_readback(&m, d, &mut s, n)?;
            outs.push(s);
        }
        println!("eager tokens: {:?}", &outs[0][prompt.len()..]);
        println!("{} tokens: {:?}", if use_graph { "graph" } else { "eager" }, &outs[1][prompt.len()..]);
        println!("check: {}", if outs[0] == outs[1] { "IDENTICAL" } else { "DIFFERENT" });
    }
    let (e0, e1) = (h.event()?, h.event()?);
    let mut res = vec![];
    let mut gather_all: Vec<f64> = vec![];
    let (mut hidden_all, mut a_all): (Vec<bool>, Vec<f64>) = (vec![], vec![]);
    for _ in 0..3 {
        seq = feed(&m)?;
        if let Some(gt) = &m.ple { if evict { gt.evict()?; } gt.reset_stats(); }
        dec.clear();
        let mut gpu_ms = f64::NAN;
        if !m.ple_on() {
            // back-to-back graph replays (no host involvement), then the same with a readback per token
            for _ in 0..4.min(n) { dec.step(&m, &h, &seq)?; }
            h.sync()?;
            h.record(&e0)?;
            for _ in 0..n { dec.step(&m, &h, &seq)?; }
            h.record(&e1)?;
            gpu_ms = h.elapsed(&e0, &e1)? as f64;
            seq = feed(&m)?;
        }
        let wall = run_readback(&m, &mut dec, &mut seq, n)?;
        gather_all.extend_from_slice(&dec.gather_us);
        hidden_all.extend_from_slice(&dec.hidden);
        a_all.extend_from_slice(&dec.a_ms);
        res.push((wall, gpu_ms));
    }
    res.sort_by(|x, y| x.0.partial_cmp(&y.0).unwrap());
    let (wall, gpu) = res[1];
    println!("generated: {:?}", &seq[prompt.len()..(prompt.len() + 16).min(seq.len())]);
    if !m.ple_on() {
        let mut gs: Vec<f64> = res.iter().map(|r| r.1).collect();
        gs.sort_by(|x, y| x.partial_cmp(y).unwrap());
        println!("decode {n} tokens after a {}-token prompt (PLE off, {}): median of 3 runs {:.3} ms/token GPU-event back-to-back -> {:.1} tok/s{tag}",
                 prompt.len(), if use_graph { "hipGraph" } else { "eager" }, gs[1] / n as f64, 1000.0 * n as f64 / gs[1]);
    }
    let _ = gpu;
    println!("decode {n} tokens after a {}-token prompt (PLE {}{}, readback per token): median of 3 runs {:.3} ms/token wall -> {:.1} tok/s{tag}",
             prompt.len(), if m.ple_on() { "on" } else { "off" }, if m.ple_on() { if evict { ", page cache evicted before each run" } else { ", page cache as is" } } else { "" },
             wall / n as f64, 1000.0 * n as f64 / wall);
    if let Some(gt) = &m.ple {
        let (hi, mi) = gt.stats();
        println!("PLE host gather per token (all runs, {} tokens): mean {:.1} us, p50 {:.1}, p90 {:.1}, p99 {:.1}, max {:.1}; last run: {hi} rows cached, {mi} read",
                 gather_all.len(), gather_all.iter().sum::<f64>() / gather_all.len().max(1) as f64, pct(&gather_all, 0.5), pct(&gather_all, 0.9),
                 pct(&gather_all, 0.99), pct(&gather_all, 1.0));
        println!("PLE overlap: gather finished while part A (embedding + layer 0) was still running on the GPU in {}/{} steps; part A GPU time mean {:.3} ms",
                 hidden_all.iter().filter(|&&x| x).count(), hidden_all.len(), a_all.iter().sum::<f64>() / a_all.len().max(1) as f64);
    }
    if profiling {
        seq = feed(&m)?;
        if let Some(gt) = &m.ple { if evict { gt.evict()?; } }
        prof::enable(true);
        let mut dp = Decoder::new(&m, &h, use_graph)?;
        for _ in 0..4.min(n) { dp.step(&m, &h, &seq)?; h.stream_sync()?; seq.push(m.host_tok()); }
        prof::discard(&h)?;
        let t0 = Instant::now();
        h.record(&e0)?;
        for _ in 0..n { dp.step(&m, &h, &seq)?; h.stream_sync()?; seq.push(m.host_tok()); }
        h.record(&e1)?;
        let pms = h.elapsed(&e0, &e1)? as f64 / n as f64;
        let pwall = t0.elapsed().as_secs_f64() * 1e3 / n as f64;
        prof::harvest(&h)?;
        prof::enable(false);
        // PLE on: the step is split in two graphs around the host gather; only the whole-step wall is comparable
        if !m.ple_on() { prof::seg_ref("decode step", wall / n as f64, "q4 decode-bench median wall per token (readback), no profiler"); }
        println!("decode (profiled): {pms:.3} ms/token GPU-event, {pwall:.3} ms/token wall (unprofiled wall {:.3})", wall / n as f64);
        dp.destroy(&h)?;
        prof::finish(&h)?;
    }
    dec.destroy(&h)?;
    Ok(())
}

/// minimal Qwen4 chat rendering of one user message (docs/QWEN4.md 2.8; the full template is phase 3)
fn chat_q4(text: &str, nothink: bool) -> String {
    let effort = if nothink { "off" } else { "high" };
    format!("<|im_start|>system\nReasoning effort is set to {effort}.<|im_end|>\n<|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n<think>{}",
            if nothink { "</think>" } else { "" })
}

/// Qwen4 generate: --prompt-file F[,F2] (raw text; --chat / --no-think: one user turn in the Qwen4 template) or
/// --tokens ids; layer-major prefill, greedy decode of --n tokens (stops at EOG unless --ignore-eos).
pub fn generate(a: &[String], path: &str) -> Result<()> {
    let g = open(a, path)?;
    let tk = Tokenizer::from_gguf(&g)?;
    let mut prompts: Vec<(String, Vec<i32>)> = vec![];
    if let Some(fs) = opt(a, "--prompt-file") {
        for f in fs.split(',') {
            let text = std::fs::read_to_string(f).with_context(|| format!("read {f}"))?;
            let nothink = flag(a, "--no-think");
            let t = if flag(a, "--chat") || nothink { chat_q4(&text, nothink) } else { text };
            prompts.push((f.to_string(), tk.encode(&t, true)));
        }
    }
    let ids = crate::tokens_arg(a, "--tokens");
    if !ids.is_empty() { prompts.push(("--tokens".into(), ids)); }
    if prompts.is_empty() { bail!("--prompt-file or --tokens required"); }
    let n: usize = opt(a, "--n").map(|v| v.parse().unwrap()).unwrap_or(64);
    let (layers, ctx, budget) = crate::model_opts(a);
    let maxp = prompts.iter().map(|p| p.1.len()).max().unwrap();
    let ub: usize = opt(a, "--ub").map(|v| v.parse().unwrap()).unwrap_or(512).min(maxp.max(1));
    if maxp + n > ctx { bail!("prompt {maxp} + n {n} > ctx {ctx}"); }
    let h = Hip::new()?;
    let m = Q4::new(&h, &g, path, layers, ctx, flag(a, "--stream"), budget, ub, ple_mode(a)?)?;
    let stops: Vec<i32> = if flag(a, "--ignore-eos") { vec![] } else {
        let mut v = vec![tk.eos];
        for s in ["<|im_end|>", "<|endoftext|>"] { if let Some(i) = tk.id(s) { if !v.contains(&i) { v.push(i); } } }
        v
    };
    let profiling = match prof::path_from(a) { Some(pp) => { prof::init(&h, &pp, a)?; true } None => false };
    let mut dec = Decoder::new(&m, &h, !m.stream)?;
    let mut ident = (0, 0);
    for (f, toks) in &prompts {
        let mut outs = vec![];
        for pass in 0..(1 + profiling as usize) {
            if pass == 1 { prof::enable(true); prof::gap_label("generate"); println!("(profiled pass)"); }
            m.reset(&h)?;
            if let Some(gt) = &m.ple { gt.reset_stats(); }
            dec.clear();
            println!("=== prompt {f}: {} tokens", toks.len());
            println!("prompt ids: {}", toks.iter().map(|i| i.to_string()).collect::<Vec<_>>().join(" "));
            let t0 = Instant::now();
            m.prefill(&h, &[], toks, None, None)?;
            h.sync()?;
            let pp_s = t0.elapsed().as_secs_f64();
            let mut seq = toks.clone();
            let first = m.read_i32(&h, "tok")?;
            seq.push(first);
            let mut out = vec![first];
            let t1 = Instant::now();
            while out.len() < n && !stops.contains(out.last().unwrap()) {
                dec.step(&m, &h, &seq)?;
                h.stream_sync()?;
                let t = m.host_tok();
                seq.push(t);
                out.push(t);
            }
            let tg_s = t1.elapsed().as_secs_f64();
            println!("generated ids: {}", out.iter().map(|i| i.to_string()).collect::<Vec<_>>().join(" "));
            println!("generated text: {:?}", tk.decode(&out));
            println!("prefill: {} tokens in {:.3} s = {:.1} tok/s (layer-major, ub {ub}, includes the first token)", toks.len(), pp_s, toks.len() as f64 / pp_s);
            println!("decode: {} tokens after the first in {:.3} s = {:.1} tok/s (PLE {})", out.len() - 1, tg_s, (out.len() - 1) as f64 / tg_s.max(1e-9),
                     if m.ple_on() { "on" } else { "off" });
            if let Some(gt) = &m.ple {
                let (hi, mi) = gt.stats();
                let g = &dec.gather_us;
                println!("PLE gather (decode): mean {:.1} us, p50 {:.1}, p99 {:.1}; rows cached {hi}, read {mi} (prefill included)",
                         g.iter().sum::<f64>() / g.len().max(1) as f64, pct(g, 0.5), pct(g, 0.99));
            }
            if pass == 1 { prof::harvest(&h)?; prof::enable(false); }
            outs.push(out);
        }
        if outs.len() == 2 { ident.1 += 1; if outs[0] == outs[1] { ident.0 += 1; } else { println!("PROFILER IDENTITY FAILURE: {f}"); } }
    }
    if profiling { println!("profiler identity: {}/{} prompts", ident.0, ident.1); prof::finish(&h)?; }
    let _ = HD;
    dec.destroy(&h)
}

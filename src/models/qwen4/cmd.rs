//! Qwen4 (qwen4exp) commands: `q4-forward` (oracle comparison dumps), and the Qwen4 paths of `decode-bench` and
//! `generate` (dispatched from main.rs / gen.rs on the GGUF architecture). Options shared by all:
//!   --ple on|off|auto (default auto = on if the PLE table is present), --ple-file SHARD (PLE-only GGUF shard, as
//!   llama.cpp --ple), --layers, --stream, --ctx, --budget-mb (main.rs model_opts).
use crate::core::gguf::Gguf;
use crate::core::hip::Hip;
use crate::core::engine::{BatchRound, BatchStep, Decode, DeviceSampling, SlotState, SpecDecode, SpecRound};
use crate::models::qwen4::model::{Decoder, Q4, HD};
use crate::core::tok::tokenizer::Tokenizer;
use crate::{flag, opt};
use crate::core::prof;
use anyhow::{bail, Context, Result};
use std::collections::BTreeMap;
use std::time::Instant;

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
/// prefill (batched; --decode: token-by-token decode steps) with the logits of every position -> DIR/logits.f32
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
    let m = Q4::new(&h, &g, path, layers, ctx, flag(a, "--stream"), budget, ub, ple_mode(a)?, mtp_n(a) > 0)?;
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
                if i >= from { logits.push(m.logits(&h)?); }   // --last N: the last N positions only (as the prefill)
            }
        } else {
            let dumping = dir.is_some();
            // --pieces N: one prefill call per N tokens with the hint for the next one, as the server does for a long prompt
            // (only the logits are dumped)
            let piece: usize = opt(a, "--pieces").map(|v| v.parse()).transpose()?.unwrap_or(0);
            if piece > 0 {
                let mut at = 0;
                while at < toks.len() {
                    let end = (at + piece).min(toks.len());
                    m.logits_from.set(from.saturating_sub(at));
                    let mut onl = |i: usize, l: &[f32]| -> Result<()> { if at + i >= from { logits.push(l.to_vec()); } Ok(()) };
                    m.prefill_ahead(&toks, end, toks.len());
                    m.prefill(&h, &toks[..at], &toks[at..end], None, Some(&mut onl))?;
                    at = end;
                }
                println!("pieces of {piece} tokens: {} started with PLE rows gathered ahead", m.ahead_hits());
            } else {
                let mut onl = |_i: usize, l: &[f32]| -> Result<()> { logits.push(l.to_vec()); Ok(()) };
                m.prefill(&h, &[], &toks, if dumping { Some(&mut dumpf) } else { None }, Some(&mut onl))?;
            }
        }
    }
    h.sync()?;
    println!("q4-forward: {} tokens in {:.2} s ({})", toks.len(), t0.elapsed().as_secs_f64(), if flag(a, "--decode") { "decode steps" } else { "batched prefill" });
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

/// next-token NLL of token files (quality comparison of two GGUF files of the model): `--files a,b,..` (ids), `--from P` first
/// scored position; `--out F`: one line per file with the NLL of each scored position
pub fn nll(a: &[String], path: &str) -> Result<()> {
    let g = open(a, path)?;
    let (layers, ctx, budget) = crate::model_opts(a);
    let h = Hip::new()?;
    let m = Q4::new(&h, &g, path, layers, ctx, false, budget, 2048, ple_mode(a)?, false)?;
    let from: usize = opt(a, "--from").map(|v| v.parse()).transpose()?.unwrap_or(256);
    let mut out = String::new();
    for f in opt(a, "--files").context("--files a,b,..")?.split(',') {
        let toks: Vec<i32> = std::fs::read_to_string(f)?.split_whitespace().map(|v| v.parse()).collect::<Result<_, _>>()?;
        m.reset(&h)?;
        m.logits_from.set(from);
        let (mut sum, mut hit, mut n, mut at) = (0f64, 0usize, 0usize, from);
        out += f;
        let mut onl = |_i: usize, l: &[f32]| -> Result<()> {
            if let Some(&t) = toks.get(at + 1) {
                let mx = l.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let z: f64 = l.iter().map(|&v| ((v - mx) as f64).exp()).sum();
                let x = z.ln() - (l[t as usize] - mx) as f64;
                sum += x; n += 1; hit += (l[t as usize] == mx) as usize;
                out += &format!(" {x:.5}");
            }
            at += 1;
            Ok(())
        };
        m.prefill(&h, &[], &toks, None, Some(&mut onl))?;
        h.sync()?;
        out += "\n";
        println!("{f}: {n} positions, NLL {:.5}, top-1 {:.3} %", sum / n as f64, 100.0 * hit as f64 / n as f64);
    }
    if let Some(o) = opt(a, "--out") { std::fs::write(o, out)?; }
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
    // --profile-nd L: draft counts (0..4; 0 = verify of the pending token alone) whose rounds are profiled (default: the
    // largest fixed --mtp count); docs/QWEN4.md 20 (probe 1: cost per extra verify row)
    let prof_nd: Option<Vec<usize>> = opt(a, "--profile-nd").map(|v| v.split(',').map(|x| {
        let n: usize = x.parse().with_context(|| format!("--profile-nd {x}"))?;
        if n > 4 { bail!("--profile-nd {x}: 0..4 drafts"); }
        Ok(n) }).collect::<Result<_>>()).transpose()?;
    let m = Q4::new(&h, &g, path, layers, ctx, flag(a, "--stream"), budget, ub, ple_mode(a)?, mtp_n(a) > 0 || prof_nd.is_some())?;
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
             "batched GEMM prefill", if fill > 0 { format!(", then a synthetic context of {fill} cells") } else { String::new() });
    // --pp-reps R: R more prefills of the same prompt (warm: weights, PLE page cache, kernels), median / min / max
    // (the first prefill above also pays the first-use costs and varies with the page cache)
    let reps: usize = opt(a, "--pp-reps").map(|v| v.parse()).transpose()?.unwrap_or(0);
    if reps > 0 {
        let mut ts = vec![];
        for _ in 0..reps {
            m.reset(&h)?;
            h.sync()?;
            let t0 = Instant::now();
            m.prefill(&h, &[], &prompt, None, None)?;
            h.sync()?;
            ts.push(prompt.len() as f64 / t0.elapsed().as_secs_f64());
        }
        ts.sort_by(|x, y| x.partial_cmp(y).unwrap());
        println!("prefill reps: {} tokens, {reps} warm runs: median {:.1} tok/s (min {:.1}, max {:.1}){tag}", prompt.len(), ts[ts.len() / 2], ts[0], ts[ts.len() - 1]);
        // --profile: one more prefill, profiled (segment "prefill <N>")
        if profiling {
            m.reset(&h)?;
            h.sync()?;
            prof::enable(true);
            prof::gap_label("prefill");
            prof::seg(&h, &format!("prefill {}", prompt.len()));
            m.prefill(&h, &[], &prompt, None, None)?;
            h.sync()?;
            prof::harvest(&h)?;
            prof::enable(false);
            prof::seg_ref(&format!("prefill {}", prompt.len()), 1e3 * prompt.len() as f64 / ts[ts.len() / 2], "decode-bench --pp-reps median (unprofiled)");
        }
        seq = feed(&m)?;
    }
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
    // --runs R: timed runs per configuration (median; default 3)
    let nruns: usize = opt(a, "--runs").map(|v| v.parse().unwrap()).unwrap_or(3).max(1);
    for _ in 0..nruns {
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
    let (wall, gpu) = res[res.len() / 2];
    println!("generated: {:?}", &seq[prompt.len()..(prompt.len() + 16).min(seq.len())]);
    if !m.ple_on() {
        let mut gs: Vec<f64> = res.iter().map(|r| r.1).collect();
        gs.sort_by(|x, y| x.partial_cmp(y).unwrap());
        let g = gs[gs.len() / 2];
        println!("decode {n} tokens after a {}-token prompt (PLE off, {}): median of {nruns} runs {:.3} ms/token GPU-event back-to-back -> {:.1} tok/s{tag}",
                 prompt.len(), if use_graph { "hipGraph" } else { "eager" }, g / n as f64, 1000.0 * n as f64 / g);
    }
    let _ = gpu;
    println!("decode {n} tokens after a {}-token prompt (PLE {}{}, readback per token): median of {nruns} runs {:.3} ms/token wall -> {:.1} tok/s{tag}",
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
    // --mtp N: speculative decoding with the MTP block (N drafts per round), same prompt / depth, n tokens, median of 3;
    // the emitted tokens must equal the plain greedy ones above
    // --mtp L: comma list of draft counts N (fixed) or aN (adaptive, at most N drafts), each measured below
    let mtps = mtp_list(a)?;
    // --draft-variants V1,V2,..: V = N[@K] (draft vocabulary N, 0 = full head; K full-head draft steps), each measured
    // with its own Spec (compact head + round graphs) on the same prompt; default: one variant from the DRAFT flags
    let dfile = opt(a, "--draft-vocab-file").map(crate::core::spec::dvocab::load_ids).transpose()?;
    // V = [p]N[@K]: p = prompt-mixed head (13.6); without --draft-variants: --draft-vocab-prompt (default on)
    let variants: Vec<(bool, usize, usize)> = match opt(a, "--draft-variants") {
        Some(v) => v.split(',').map(|x| {
            let (pm, x) = match x.strip_prefix('p') { Some(r) => (true, r), None => (false, x) };
            let (n, k) = x.split_once('@').unwrap_or((x, "0")); Ok((pm, n.parse()?, k.parse()?)) }).collect::<Result<_>>()?,
        None => vec![(crate::models::qwen4::model::draft_prompt(a)?, opt(a, "--draft-vocab").map(|v| v.parse()).transpose()?.unwrap_or(crate::models::qwen4::model::DRAFT_VOCAB_DEF),
                      opt(a, "--draft-full-steps").map(|v| v.parse()).transpose()?.unwrap_or(0))],
    };
    let cfgs: Vec<((usize, bool), (bool, usize, usize))> = mtps.iter().flat_map(|&x| variants.iter().map(move |&v| (x, v))).collect();
    for &((nd, adaptive), (dvp, dvn, dvk)) in &cfgs {
        let plain: Vec<i32> = seq[prompt.len()..].to_vec();
        let mut dh = if dvp { m.draft_head_mixed(&h, dvn, dfile.as_deref(), dvk)? } else { m.draft_head(&h, dvn, dfile.as_deref(), dvk)? };
        m.draft_head_prompt(&h, dh.as_mut(), &prompt)?;
        let mut vtag = match &dh { Some(d) => format!(" [draft head {} @{}, {:.1} MB]", d.label, d.full_steps, d.bytes as f64 / 1e6), None => String::new() };
        let mut sp = crate::models::qwen4::model::Spec::new(&m, &h, nd, use_graph)?.with_draft(dh)?.with_policy(a, if adaptive { "on" } else { "off" })?;
        if sp.pol.on() { vtag += &format!(" [adaptive: {}]", sp.pol.describe()); }
        let lab = if adaptive { format!("MTPa{nd}") } else { format!("MTP{nd}") };
        let mut runs = vec![];
        let mut last = (vec![], 0usize, 0u64, 0u64);
        for _ in 0..nruns {
            let s = feed(&m)?;
            let mut hist = s[..s.len() - 1].to_vec();
            let mut pending = *s.last().unwrap();
            let mut out = vec![];
            let mut rounds = 0;
            m.spec_start(&h)?;
            sp.reset();
            sp.pol.reset_stats();
            let t0 = Instant::now();
            while out.len() < n {
                let (em, nx) = sp.round(&m, &h, &hist, pending, None)?;
                rounds += 1;
                hist.extend_from_slice(&em);
                out.extend_from_slice(&em);
                pending = nx;
            }
            let wall = t0.elapsed().as_secs_f64() * 1e3;
            let (dr, ac) = m.spec_stats(&h)?;
            m.spec_end(&h)?;
            // tokens emitted per wall time (the last round may emit past n: counted, it was computed)
            runs.push((wall / out.len() as f64, out.len()));
            last = (out, rounds, dr, ac);
        }
        runs.sort_by(|x, y| x.0.partial_cmp(&y.0).unwrap());
        let med = runs[runs.len() / 2].0;
        let (out, rounds, dr, ac) = last;
        let k = plain.len().min(out.len());
        let same = out[..k] == plain[..k];
        if sp.pol.on() { vtag += &format!(" [rounds per nd {}]", sp.pol.hist_str()); }
        println!("{lab} tokens: {:?}", &out[..16.min(out.len())]);
        println!("{lab} identity vs plain greedy ({k} tokens): {}{vtag}", if same { "IDENTICAL" } else { "DIFFERENT" });
        println!("{lab} decode {n} tokens after a {}-token prompt{} (PLE {}, readback per round): median of {nruns} runs {:.3} ms/token wall -> {:.1} tok/s; \
                  acceptance {ac}/{dr} = {:.1} %, {:.2} tokens per round ({rounds} rounds, last run){tag}{vtag}",
                 prompt.len(), if fill > 0 { format!(" + synthetic depth {fill}") } else { String::new() }, if m.ple_on() { "on" } else { "off" },
                 med, 1000.0 / med, 100.0 * ac as f64 / dr.max(1) as f64, (out.len() - 1) as f64 / rounds.max(1) as f64);
        if !sp.gather_us.is_empty() {
            let g = &sp.gather_us;
            println!("MTP PLE host gather per round: mean {:.1} us, p99 {:.1}", g.iter().sum::<f64>() / g.len() as f64, pct(g, 0.99));
        }
        sp.destroy(&h)?;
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
        // --mtp N: the speculative rounds too (segment "q4 mtpN round": drafts, verify, ingest, replay / finish), with the
        // largest fixed draft count of the list
        let nd_max = mtps.iter().filter(|x| !x.1).map(|x| x.0).max().unwrap_or(0);
        let nds = prof_nd.clone().unwrap_or(if nd_max > 0 { vec![nd_max] } else { vec![] });
        for nd in nds {
            let s = feed(&m)?;
            let mut dhp = m.draft_head_args(&h, a)?;
            m.draft_head_prompt(&h, dhp.as_mut(), &prompt)?;
            let mut sp = crate::models::qwen4::model::Spec::new(&m, &h, nd, use_graph)?.with_draft(dhp)?;
            let (mut hist, mut pending) = (s[..s.len() - 1].to_vec(), *s.last().unwrap());
            m.spec_start(&h)?;
            prof::enable(true);
            let (mut out, mut rounds) = (0usize, 0usize);
            while out < n + 16 {
                if rounds == 4 { prof::discard(&h)?; }
                let (em, nx) = sp.round(&m, &h, &hist, pending, None)?;
                rounds += 1;
                out += em.len();
                hist.extend_from_slice(&em);
                pending = nx;
            }
            prof::harvest(&h)?;
            prof::enable(false);
            let (dr, ac) = m.spec_stats(&h)?;
            m.spec_end(&h)?;
            println!("MTP{nd} (profiled): {rounds} rounds, {out} tokens, accepted {ac}/{dr}");
            sp.destroy(&h)?;
        }
        prof::finish(&h)?;
    }
    dec.destroy(&h)?;
    Ok(())
}

/// --mtp N: N MTP drafts per round (0 = plain decode); decode-bench: a list (see mtp_list), the largest count here
fn mtp_n(a: &[String]) -> usize { mtp_list(a).map(|v| v.iter().map(|x| x.0).max().unwrap_or(0)).unwrap_or(0) }
/// --mtp L: comma list of N (fixed N drafts) or aN (adaptive draft count, at most N), N in 1..=4
fn mtp_list(a: &[String]) -> Result<Vec<(usize, bool)>> {
    let Some(v) = opt(a, "--mtp") else { return Ok(vec![]) };
    v.split(',').filter(|x| !x.is_empty() && *x != "0").map(|x| {
        let (ad, n) = match x.strip_prefix('a') { Some(r) => (true, r), None => (false, x) };
        let n: usize = n.parse().with_context(|| format!("--mtp {x}"))?;
        if n == 0 || n > 4 { bail!("--mtp {x}: 1..4 drafts"); }
        Ok((n, ad))
    }).collect()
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
            // --auto-chat: per file by name (*.chat.txt: one chat turn, *.nothink.txt: chat with reasoning off, else raw text)
            let (chat, nothink) = if flag(a, "--auto-chat") { (f.ends_with(".chat.txt"), f.ends_with(".nothink.txt")) } else { (flag(a, "--chat"), flag(a, "--no-think")) };
            let t = if chat || nothink { chat_q4(&text, nothink) } else { text };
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
    let m = Q4::new(&h, &g, path, layers, ctx, flag(a, "--stream"), budget, ub, ple_mode(a)?, mtp_n(a) > 0)?;
    let stops: Vec<i32> = if flag(a, "--ignore-eos") { vec![] } else {
        let mut v = vec![tk.eos];
        for s in ["<|im_end|>", "<|endoftext|>"] { if let Some(i) = tk.id(s) { if !v.contains(&i) { v.push(i); } } }
        v
    };
    let profiling = match prof::path_from(a) { Some(pp) => { prof::init(&h, &pp, a)?; true } None => false };
    let mut dec = Decoder::new(&m, &h, !m.stream)?;
    let nd = mtp_n(a);
    let mut spec = if nd > 0 {
        let dh = m.draft_head_args(&h, a)?;
        if let Some(d) = &dh { println!("draft head: {} ids, full head in draft steps < {}, {:.1} MB", d.label, d.full_steps, d.bytes as f64 / 1e6); }
        let sp = crate::models::qwen4::model::Spec::new(&m, &h, nd, !m.stream && !flag(a, "--no-graph"))?.with_draft(dh)?.with_policy(a, "off")?.with_ngram(a)?;
        if sp.pol.on() { println!("mtp policy: {}", sp.pol.describe()); }
        Some(sp)
    } else { None };
    let mut ident = (0, 0);
    for (f, toks) in &prompts {
        // --mtp-force: the plain greedy output first (reference continuation for the forced drafts)
        // (and the logits of every decode step: the verify rows of the accepted tokens must equal them bit for bit)
        let mut plain_lg: Vec<Vec<f32>> = vec![];
        let plain_ref: Option<Vec<i32>> = if spec.is_some() && flag(a, "--mtp-force") {
            m.reset(&h)?;
            m.prefill(&h, &[], toks, None, None)?;
            let mut seq = toks.clone();
            let mut out = vec![m.read_i32(&h, "tok")?];
            seq.push(out[0]);
            while out.len() < n + 8 {
                dec.step(&m, &h, &seq)?;
                h.stream_sync()?;
                let t = m.host_tok();
                seq.push(t);
                out.push(t);
                plain_lg.push(m.logits(&h)?);
            }
            println!("plain ids: {}", out[..n].iter().map(|i| i.to_string()).collect::<Vec<_>>().join(" "));
            Some(out)
        } else { None };
        let mut outs = vec![];
        for pass in 0..(1 + profiling as usize) {
            if pass == 1 { prof::enable(true); prof::gap_label("generate"); println!("(profiled pass)"); }
            m.reset(&h)?;
            if let Some(gt) = &m.ple { gt.reset_stats(); }
            dec.clear();
            // prompt-mixed draft head (13.6): its set follows the prompt (outside the timed region)
            if let Some(sp) = spec.as_mut() { m.draft_head_prompt(&h, sp.dh.as_mut(), toks)?; }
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
            let mut rounds = 0;
            if let Some(sp) = spec.as_mut() {
                // MTP rounds (forced: --mtp-force = the drafts are the plain greedy continuation with every 3rd one
                // replaced, a rollback test whose output must still be the plain greedy one)
                m.spec_start(&h)?;
                sp.reset();
                sp.pol.reset_stats();
                let mut rows_cmp = (0usize, 0usize);
                let mut pending = first;
                seq.pop();
                out.pop();
                while out.len() < n && !out.iter().any(|t| stops.contains(t)) {
                    let fd: Option<Vec<i32>> = plain_ref.as_ref().map(|r| (0..sp.nd).map(|i| {
                        let j = out.len() + 1 + i;
                        let t = *r.get(j).unwrap_or(&0);
                        if (rounds + i) % 3 == 2 { (t + 1) % 1000 } else { t }
                    }).collect());
                    let (em, nx) = sp.round(&m, &h, &seq, pending, fd.as_deref())?;
                    // verify row t consumed the token at output index out.len() + t = plain decode step out.len() + t
                    for t in 0..em.len() {
                        if let Some(r) = plain_lg.get(out.len() + t) {
                            let v = m.verify_logits(&h, t)?;
                            rows_cmp.0 += 1;
                            if v.iter().zip(r).any(|(x, y)| x.to_bits() != y.to_bits()) { rows_cmp.1 += 1; }
                        }
                    }
                    rounds += 1;
                    seq.extend_from_slice(&em);
                    out.extend_from_slice(&em);
                    pending = nx;
                }
                if out.len() < n && !out.iter().any(|t| stops.contains(t)) { out.push(pending); }
                if let Some(k) = out.iter().position(|t| stops.contains(t)) { out.truncate(k + 1); }
                out.truncate(n);
                m.spec_end(&h)?;
                if !plain_lg.is_empty() { println!("verify logits rows vs decode steps: {} compared, {} differing", rows_cmp.0, rows_cmp.1); }
            } else {
                while out.len() < n && !stops.contains(out.last().unwrap()) {
                    dec.step(&m, &h, &seq)?;
                    h.stream_sync()?;
                    let t = m.host_tok();
                    seq.push(t);
                    out.push(t);
                }
            }
            let tg_s = t1.elapsed().as_secs_f64();
            if spec.is_some() {
                let (dr, ac) = m.spec_stats(&h)?;
                let pol = spec.as_ref().filter(|s| s.pol.on()).map(|s| format!(", rounds per nd {}", s.pol.hist_str())).unwrap_or_default();
                println!("MTP: {rounds} rounds, drafted {dr}, accepted {ac} ({:.1} %), {:.2} tokens per round{pol}",
                         100.0 * ac as f64 / dr.max(1) as f64, (out.len() - 1) as f64 / rounds.max(1) as f64);
                if let Some(n) = spec.as_ref().and_then(|s| s.ng.as_ref()) { println!("{}", n.stats()); }
            }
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
    if let Some(sp) = spec { sp.destroy(&h)?; }
    dec.destroy(&h)
}

/// host model of the device sampler chain (kernels/core/sample.hip sample_b): the probability of every candidate token for a
/// logits row with the penalty window `win` (llama.cpp order: penalties -> top_k (<= 1024) -> top_p -> min_p ->
/// temperature -> dist). f64 arithmetic: only boundary cases can differ from the device's f32 (statistically invisible)
pub fn chain_probs(row: &[f32], s: &crate::core::shared::spec::Sampling, win: &[i32]) -> Vec<(i32, f64)> {
    let mut x = row.to_vec();
    let n = x.len();
    if (s.rep != 1.0 || s.freq != 0.0 || s.pres != 0.0) && s.last_n != 0 {
        let mut cnt: BTreeMap<i32, u32> = BTreeMap::new();
        for &t in win { if t >= 0 && (t as usize) < n { *cnt.entry(t).or_insert(0) += 1; } }
        for (&t, &c) in &cnt {
            let mut l = x[t as usize];
            if s.rep != 1.0 { l = if l <= 0.0 { l * s.rep } else { l / s.rep }; }
            l -= c as f32 * s.freq + s.pres;
            x[t as usize] = l;
        }
    }
    let k = if s.top_k > 0 { (s.top_k as usize).min(1024) } else { 1024 }.min(n);
    let mut idx: Vec<usize> = (0..n).collect();
    idx.sort_by(|&a, &b| x[b].partial_cmp(&x[a]).unwrap_or(std::cmp::Ordering::Equal).then(a.cmp(&b)));
    idx.truncate(k);
    if s.greedy() { return vec![(idx[0] as i32, 1.0)]; }
    let cv: Vec<f64> = idx.iter().map(|&i| x[i] as f64).collect();
    let mut m = cv.len();
    if s.top_p < 1.0 {
        let z: f64 = cv.iter().map(|v| (v - cv[0]).exp()).sum();
        let mut c = 0.0;
        let mut keep = m;
        for (i, v) in cv.iter().enumerate() { c += (v - cv[0]).exp() / z; if c >= s.top_p as f64 { keep = i + 1; break; } }
        m = keep.max(1);
    }
    if s.min_p > 0.0 {
        let thr = cv[0] + (s.min_p as f64).ln();
        let keep = cv[..m].iter().take_while(|&&v| v >= thr).count();
        m = keep.max(1);
    }
    let it = if s.temp > 0.0 { 1.0 / s.temp as f64 } else { 1.0 };
    let w: Vec<f64> = cv[..m].iter().map(|v| ((v - cv[0]) * it).exp()).collect();
    let z: f64 = w.iter().sum();
    idx[..m].iter().zip(w).map(|(&i, wi)| (i as i32, wi / z)).collect()
}

/// chi-square goodness of fit of observed counts against probabilities (bins with expected >= 5, the rest pooled):
/// (chi2, df, z of the Wilson-Hilferty approximation (> 3.7 ~ p < 1e-4), total variation distance, samples on
/// tokens of probability 0)
pub fn gof(obs: &BTreeMap<i32, usize>, exp: &[(i32, f64)]) -> (f64, usize, f64, f64, usize) {
    let n: usize = obs.values().sum();
    let nf = n as f64;
    let pm: BTreeMap<i32, f64> = exp.iter().cloned().collect();
    let impossible: usize = obs.iter().filter(|(t, _)| !pm.contains_key(t)).map(|(_, &c)| c).sum();
    let (mut chi, mut bins, mut po, mut pe) = (0.0, 0usize, 0.0, 0.0);
    let mut tvd = 0.0;
    for (&t, &p) in &pm {
        let o = *obs.get(&t).unwrap_or(&0) as f64;
        tvd += (o / nf - p).abs();
        let e = p * nf;
        if e >= 5.0 { chi += (o - e) * (o - e) / e; bins += 1; } else { po += o; pe += e; }
    }
    tvd += impossible as f64 / nf;
    if pe >= 5.0 { chi += (po - pe) * (po - pe) / pe; bins += 1; }
    let df = bins.saturating_sub(1).max(1);
    let d = df as f64;
    let z = ((chi / d).powf(1.0 / 3.0) - (1.0 - 2.0 / (9.0 * d))) / (2.0 / (9.0 * d)).sqrt();
    (chi, df, z, tvd / 2.0, impossible)
}

/// `xtx q4-sample-test <gguf> [--tokens ids | --prompt-file F] [--samples N] [--mtp N] [--temp T --top-k K --top-p P
/// --min-p M --repeat-penalty R --presence-penalty X --frequency-penalty Y --repeat-last-n L] [model opts]`
/// Sampled-serving check (docs/QWEN4.md section 16) on one prompt state: N seeded generations of --len tokens (default
/// 8; t1 from the
/// prefill logits, t2, t3), each in two modes, plain decode steps and MTP rounds with real drafts. Checks: (1) per seed
/// the plain and MTP triples are identical (RNG = f(seed, position)) and a repeated seed gives the same triple; (2) the
/// frequencies of t1 against the host chain distribution of the prefill logits; (3) the frequencies of t2 after each
/// of the most frequent t1 values, plain and MTP separately, against the chain distribution of the verify row that
/// follows t1 (a forced round from the same state); different seeds differ (t1 is not constant).
pub fn sample_test(a: &[String], path: &str) -> Result<()> {
    let g = open(a, path)?;
    let tk = Tokenizer::from_gguf(&g)?;
    let toks: Vec<i32> = match opt(a, "--prompt-file") {
        Some(f) => tk.encode(&std::fs::read_to_string(f)?, true),
        None => { let t = crate::tokens_arg(a, "--tokens"); if t.is_empty() { tk.encode("The old lighthouse keeper looked at the sea and said", true) } else { t } }
    };
    let p = toks.len();
    if p < 2 { bail!("prompt of at least 2 tokens"); }
    let ns: usize = opt(a, "--samples").map(|v| v.parse()).transpose()?.unwrap_or(2000);
    let nd: usize = opt(a, "--mtp").map(|v| v.parse()).transpose()?.unwrap_or(2);
    let len: usize = opt(a, "--len").map(|v| v.parse()).transpose()?.unwrap_or(8).max(2);
    let acc = std::cell::Cell::new((0u64, 0u64));
    if nd == 0 { bail!("--mtp N >= 1 (the test compares plain decode with MTP rounds)"); }
    let fl = |k: &str, d: f32| -> Result<f32> { Ok(opt(a, k).map(|v| v.parse()).transpose()?.unwrap_or(d)) };
    let s = crate::core::shared::spec::Sampling { temp: fl("--temp", 1.0)?, top_k: fl("--top-k", 40.0)? as i32, top_p: fl("--top-p", 0.95)?, min_p: fl("--min-p", 0.05)?,
        rep: fl("--repeat-penalty", 1.0)?, freq: fl("--frequency-penalty", 0.0)?, pres: fl("--presence-penalty", 0.0)?, last_n: fl("--repeat-last-n", 64.0)? as i32, seed: 0 };
    let (layers, ctx, budget) = crate::model_opts(a);
    if p + 8 > ctx { bail!("prompt {p} too long for ctx {ctx}"); }
    let h = Hip::new()?;
    let m = Q4::new(&h, &g, path, layers, ctx, flag(a, "--stream"), budget, p.min(512), ple_mode(a)?, true)?;
    let mut dec = Decoder::new(&m, &h, !m.stream)?;
    let dh = m.draft_head_args(&h, a)?;
    let mut sp = crate::models::qwen4::model::Spec::new(&m, &h, nd, !m.stream && !flag(a, "--no-graph"))?.with_draft(dh)?.with_policy(a, "off")?;
    m.draft_head_prompt(&h, sp.dh.as_mut(), &toks)?;
    println!("q4-sample-test: prompt {p} tokens, {ns} samples per mode, MTP {nd}; temperature {} top_k {} top_p {} min_p {} repeat {} presence {} frequency {} last_n {}",
             s.temp, s.top_k, s.top_p, s.min_p, s.rep, s.pres, s.freq, s.last_n);
    // the state after the prompt minus its last token (as a prompt-cache snapshot), restored before every sample
    m.reset(&h)?;
    m.prefill(&h, &[], &toks[..p - 1], None, None)?;
    h.sync()?;
    let regions = m.state_regions();
    let snap = h.alloc(regions.iter().map(|r| r.1).sum())?;
    let copy = |save: bool| -> Result<()> {
        let mut off = 0;
        for &(ptr, len) in &regions {
            let sp_ = unsafe { (snap.ptr as *mut u8).add(off) } as *mut std::ffi::c_void;
            if save { h.d2d_raw(sp_, ptr, len)?; } else { h.d2d_raw(ptr, sp_, len)?; }
            off += len;
        }
        h.sync()
    };
    copy(true)?;
    let win_of = |seq: &[i32]| -> Vec<i32> {
        let w = if s.last_n < 0 { seq.len() } else { (s.last_n as usize).min(seq.len()) };
        seq[seq.len() - w..].to_vec()
    };
    // one seeded generation of 3 tokens from the snapshot (mtp: MTP rounds, else plain decode steps)
    // force: Some(reference continuation) = MTP rounds whose drafts are that continuation with every 3rd draft replaced
    // (accepted and rejected drafts under sampling, as --mtp-force of generate); the output must equal the reference
    let gen = |seed: u64, mtp: bool, sp: &mut crate::models::qwen4::model::Spec, dec: &mut Decoder, rows: Option<&mut Vec<f32>>, force: Option<&[i32]>| -> Result<Vec<i32>> {
        copy(false)?;
        m.set_pos(&h, p - 1)?;
        let mut ss = s; ss.seed = seed;
        let on = m.set_sampling(&h, &ss)?;
        m.prefill(&h, &toks[..p - 1], &toks[p - 1..], None, None)?;
        if let Some(r) = rows { *r = m.logits(&h)?; }
        let t1 = if on { m.sample_first(&h, &toks)? } else { m.read_i32(&h, "tok")? };
        let mut seq = toks.clone();
        let mut out = vec![t1];
        if mtp {
            m.spec_start(&h)?;
            sp.reset();
            let mut pending = t1;
            out.clear();
            while out.len() < len {
                let fd: Option<Vec<i32>> = force.map(|r| (0..nd).map(|i| {
                    let j = out.len() + 1 + i;
                    let t = *r.get(j).unwrap_or(&0);
                    if (seq.len() + i) % 3 == 2 { (t + 1) % 1000 } else { t }
                }).collect());
                let (em, nx) = sp.round(&m, &h, &seq, pending, fd.as_deref())?;
                seq.extend_from_slice(&em);
                out.extend_from_slice(&em);
                pending = nx;
            }
            let (d, c) = m.spec_stats(&h)?;
            let x = acc.get(); acc.set((x.0 + d, x.1 + c));
            m.spec_end(&h)?;
        } else {
            seq.push(t1);
            while out.len() < len {
                if on { m.sample_pre(&h)?; }
                dec.step(&m, &h, &seq)?;
                if on { m.sample_tok(&h)?; }
                h.stream_sync()?;
                let t = m.host_tok();
                seq.push(t);
                out.push(t);
            }
        }
        out.truncate(len);
        Ok(out)
    };
    let mut row1: Vec<f32> = vec![];
    let t0 = Instant::now();
    let mut plain = vec![];
    for i in 0..ns { plain.push(gen(1000 + i as u64, false, &mut sp, &mut dec, if i == 0 { Some(&mut row1) } else { None }, None)?); }
    let tp = t0.elapsed().as_secs_f64();
    let mut mt = vec![];
    for i in 0..ns { mt.push(gen(1000 + i as u64, true, &mut sp, &mut dec, None, None)?); }
    let tm = t0.elapsed().as_secs_f64() - tp;
    let (dr, ac) = acc.get();
    acc.set((0, 0));
    let nf = ns.min(500);
    let mut fsame = 0;
    for i in 0..nf { if gen(1000 + i as u64, true, &mut sp, &mut dec, None, Some(&plain[i]))? == plain[i] { fsame += 1; } }
    let (fdr, fac) = acc.get();
    let same = plain.iter().zip(&mt).filter(|(x, y)| x == y).count();
    let rep: Vec<Vec<i32>> = (0..20.min(ns)).map(|i| gen(1000 + i as u64, i % 2 == 1, &mut sp, &mut dec, None, None)).collect::<Result<_>>()?;
    let rep_ok = rep.iter().enumerate().filter(|(i, r)| **r == plain[*i]).count();
    let mut fails = 0;
    println!("(1) seeded identity: plain vs MTP {same}/{ns} sequences of {len} tokens identical; repeated seeds {rep_ok}/{} identical; {:.1} s plain, {:.1} s MTP (MTP drafted {dr}, accepted {ac})",
             rep.len(), tp, tm);
    println!("(1b) forced drafts (the plain continuation, every 3rd replaced): {fsame}/{nf} sequences identical to plain (drafted {fdr}, accepted {fac})");
    if same != ns || rep_ok != rep.len() || fsame != nf { fails += 1; }
    // (2) t1 against the chain distribution of the prefill logits (window = the prompt)
    let e1 = chain_probs(&row1, &s, &win_of(&toks));
    for (name, set) in [("plain", &plain), ("MTP", &mt)] {
        let mut o: BTreeMap<i32, usize> = BTreeMap::new();
        for x in set.iter() { *o.entry(x[0]).or_insert(0) += 1; }
        let (chi, df, z, tvd, imp) = gof(&o, &e1);
        let ok = z < 3.7 && imp == 0;
        if !ok { fails += 1; }
        println!("(2) t1 {name}: {} distinct of {} candidates, chi2 {chi:.1} df {df} z {z:.2}, TVD {tvd:.4}, impossible {imp}: {}", o.len(), e1.len(), if ok { "PASS" } else { "FAIL" });
    }
    if e1.len() < 2 { println!("WARNING: the chain keeps one candidate (raise --temp / --top-k): the distribution checks are trivial"); }
    let distinct = plain.iter().map(|x| x[0]).collect::<std::collections::BTreeSet<_>>().len();
    println!("different seeds differ: {distinct} distinct first tokens over {ns} seeds: {}", if distinct > 1 { "PASS" } else { "FAIL" });
    if distinct < 2 { fails += 1; }
    // (3) t2 after the most frequent t1 values: expected = chain of the verify row 0 of a forced round with pending t1
    let mut c1: BTreeMap<i32, usize> = BTreeMap::new();
    for x in &plain { *c1.entry(x[0]).or_insert(0) += 1; }
    let mut top: Vec<(i32, usize)> = c1.into_iter().collect();
    top.sort_by(|a, b| b.1.cmp(&a.1));
    let mut greedy = s; greedy.temp = 0.0; greedy.top_k = 1; greedy.rep = 1.0; greedy.freq = 0.0; greedy.pres = 0.0;
    for &(t1, c) in top.iter().take(4).filter(|x| x.1 >= 200) {
        copy(false)?;
        m.set_pos(&h, p - 1)?;
        m.set_sampling(&h, &greedy)?;
        m.prefill(&h, &toks[..p - 1], &toks[p - 1..], None, None)?;
        m.spec_start(&h)?;
        m.set_pending(&h, t1)?;
        let forced = vec![0i32; nd];
        sp.round(&m, &h, &toks, t1, Some(&forced))?;
        let vrow = m.verify_logits(&h, 0)?;
        m.spec_end(&h)?;
        let mut seq = toks.clone(); seq.push(t1);
        let e2 = chain_probs(&vrow, &s, &win_of(&seq));
        for (name, set) in [("plain", &plain), ("MTP", &mt)] {
            let mut o: BTreeMap<i32, usize> = BTreeMap::new();
            for x in set.iter().filter(|x| x[0] == t1) { *o.entry(x[1]).or_insert(0) += 1; }
            let (chi, df, z, tvd, imp) = gof(&o, &e2);
            let ok = z < 3.7 && imp == 0;
            if !ok { fails += 1; }
            println!("(3) t2 | t1={t1} ({c} samples) {name}: {} distinct of {} candidates, chi2 {chi:.1} df {df} z {z:.2}, TVD {tvd:.4}, impossible {imp}: {}",
                     o.len(), e2.len(), if ok { "PASS" } else { "FAIL" });
        }
    }
    m.check_err(&h, "q4-sample-test")?;
    println!("q4-sample-test: {}", if fails == 0 { "PASS" } else { "FAIL" });
    sp.destroy(&h)?;
    dec.destroy(&h)?;
    if fails > 0 { bail!("q4-sample-test: {fails} checks failed"); }
    Ok(())
}

/// 64-bit FNV-1a over i32 values (spec-tf: compact fingerprints of accept / argmax sequences for A/B identity checks)
fn fnv(v: impl IntoIterator<Item = i32>) -> u64 {
    let mut x = 0xcbf2_9ce4_8422_2325u64;
    for t in v { for b in t.to_le_bytes() { x ^= b as u64; x = x.wrapping_mul(0x100_0000_01b3); } }
    x
}

/// spec-tf: teacher-forced speculative-decoding benchmark on a FIXED text (docs: `xtx` usage). Per depth D of --depths
/// (or --prompt-len): prefill the first D tokens of --tokens-file, then over the next --n tokens of the same file
///  (1) plain decode, teacher-forced: each step decodes the file token (the model's own argmax is only recorded);
///  (2) per --mtp configuration, speculative rounds teacher-forced: the drafter (MTP block, n-gram drafts if configured)
///      drafts as usual and the verify runs for real on the B = nd + 1 tokens, but the verify targets are replaced by the
///      file's tokens on the device (Spec::with_teacher) before accept / finish: accept length = leading drafts equal to
///      the text, the next pending token and position follow the text.
/// The text is the same for every binary / env switch, so A/B runs compare speed (ms per round, ms per plain step) and
/// drafter quality (accept histogram) on identical text. Runs: the first is a warmup (graph capture) when --runs > 1;
/// the state after the prefill is snapshotted once per depth and restored before every run.
pub fn spec_tf(a: &[String], path: &str) -> Result<()> {
    use crate::models::qwen4::model::Spec;
    use serde_json::json;
    let bm = Spec::BMAX;
    let g = open(a, path)?;
    let f = opt(a, "--tokens-file").context("spec-tf: --tokens-file F (whitespace-separated token ids) is required")?;
    let file: Vec<i32> = std::fs::read_to_string(f).with_context(|| format!("read {f}"))?.split_whitespace().map(|v| v.parse::<i32>()).collect::<Result<_, _>>()?;
    let depths: Vec<usize> = opt(a, "--depths").or(opt(a, "--prompt-len")).context("spec-tf: --depths D1,D2,.. or --prompt-len P")?
        .split(',').filter(|x| !x.is_empty()).map(|x| x.parse::<usize>().with_context(|| format!("depth {x}"))).collect::<Result<_>>()?;
    if depths.is_empty() || depths.contains(&0) { bail!("spec-tf: depths must be >= 1"); }
    let n: usize = opt(a, "--n").map(|v| v.parse()).transpose()?.unwrap_or(256);
    if n == 0 { bail!("spec-tf: --n >= 1"); }
    let nruns: usize = opt(a, "--runs").map(|v| v.parse()).transpose()?.unwrap_or(3).max(1);
    let warm = usize::from(nruns > 1);
    let mut mtps = mtp_list(a)?;
    if mtps.is_empty() { mtps.push((2, false)); }
    let no_plain = flag(a, "--no-plain");
    let maxd = *depths.iter().max().unwrap();
    if file.len() < maxd { bail!("spec-tf: the file has {} tokens, depth {maxd} needed", file.len()); }
    if opt(a, "--make-text").is_none() && file.len() < maxd + n + bm + 1 { bail!("spec-tf: the file has {} tokens, depth {maxd} + n {n} + {} needed", file.len(), bm + 1); }
    let (layers, _, budget) = crate::model_opts(a);
    let ctx: usize = match opt(a, "--ctx") { Some(v) => v.parse()?, None => (maxd + n + 64).div_ceil(4096) * 4096 };
    if maxd + n + 2 * bm > ctx { bail!("spec-tf: ctx {ctx} too small for depth {maxd} + n {n}"); }
    let ub: usize = opt(a, "--ub").map(|v| v.parse()).transpose()?.unwrap_or(2048).min(maxd);
    let use_graph = !flag(a, "--no-graph") && !flag(a, "--stream");
    let h = Hip::new()?;
    let m = Q4::new(&h, &g, path, layers.clone(), ctx, flag(a, "--stream"), budget, ub, ple_mode(a)?, true)?;
    let tag = if layers.is_some() { "  [PARTIAL MODEL]" } else { "" };
    let envs: Vec<String> = { let mut v: Vec<String> = std::env::vars().filter(|(k, _)| k.starts_with("XTX_")).map(|(k, v)| format!("{k}={v}")).collect(); v.sort(); v };
    println!("spec-tf: {} tokens in the file, depths {depths:?}, n {n}, runs {nruns} ({warm} warmup), mtp {:?}, ctx {ctx}, ub {ub}, PLE {}, {}; env: {}{tag}",
             file.len(), mtps, if m.ple_on() { "on" } else { "off" }, if use_graph { "hipGraph" } else { "eager" },
             if envs.is_empty() { "(none)".into() } else { envs.join(" ") });
    let tfbuf = h.host_alloc(64)?;
    // <tool_call> / </tool_call> ids for XTX_Q4_TCDEPTH (as the server)
    let tcids = Tokenizer::from_gguf(&g).ok().and_then(|tk| crate::models::qwen4::grammar::Toks4::from_tokenizer(&tk).ok()).map(|k| (k.tc as i32, k.tce as i32));
    let regions = m.state_regions();
    let mut dec = crate::models::qwen4::model::Decoder::new(&m, &h, use_graph)?;
    let (e0, e1) = (h.event()?, h.event()?);
    let mut jres = vec![];
    let med = |v: &[f64]| -> f64 { pct(v, 0.5) };
    for &d in &depths {
        m.reset(&h)?;
        h.sync()?;
        let t0 = Instant::now();
        m.prefill(&h, &[], &file[..d], None, None)?;
        h.sync()?;
        let pf_s = t0.elapsed().as_secs_f64();
        println!("\n== depth {d}: prefill {d} tokens in {pf_s:.2} s ({:.0} tok/s, cold, includes first-use costs)", d as f64 / pf_s);
        // --make-text OUT (one depth): the first D file tokens + this build's own greedy continuation of n + BMAX + 1
        // tokens -> OUT (the format of --tokens-file); a fixed text that the reference build itself generated
        if let Some(out) = opt(a, "--make-text") {
            if depths.len() != 1 { bail!("spec-tf --make-text: one depth only"); }
            let mut seq = file[..d].to_vec();
            seq.push(m.read_i32(&h, "tok")?);
            for _ in 0..n + bm {
                dec.step(&m, &h, &seq)?;
                h.stream_sync()?;
                seq.push(m.host_tok());
            }
            std::fs::write(out, seq.iter().map(|t| t.to_string()).collect::<Vec<_>>().join(" ") + "\n")?;
            println!("wrote {out}: {d} file tokens + {} greedy tokens; use it as --tokens-file with --prompt-len {d} --n {n}", seq.len() - d);
            dec.destroy(&h)?;
            return Ok(());
        }
        let snap = h.alloc(regions.iter().map(|r| r.1).sum())?;
        let copy = |save: bool| -> Result<()> {
            let mut off = 0;
            for &(ptr, len) in &regions {
                let sp_ = unsafe { (snap.ptr as *mut u8).add(off) } as *mut std::ffi::c_void;
                if save { h.d2d_raw(sp_, ptr, len)?; } else { h.d2d_raw(ptr, sp_, len)?; }
                off += len;
            }
            h.sync()
        };
        copy(true)?;
        // the state after the prefill with the file token at position d pending
        let restore = || -> Result<()> { copy(false)?; m.set_pos(&h, d)?; m.set_token(&h, file[d]) };
        let truth = &file[d + 1..];
        // (1) plain decode, teacher-forced
        let mut plain_am: Vec<i32> = vec![];
        let mut plain_ms = (f64::NAN, f64::NAN);
        if !no_plain {
            let (mut walls, mut gpus) = (vec![], vec![]);
            let mut ams: Vec<Vec<i32>> = vec![];
            for r in 0..nruns {
                restore()?;
                dec.clear();
                let mut seq = file[..d + 1].to_vec();
                let mut am = Vec::with_capacity(n);
                let (mut wall, mut gpu) = (0.0f64, 0.0f64);
                for i in 0..n {
                    let ts = Instant::now();
                    h.record(&e0)?;
                    dec.step(&m, &h, &seq)?;
                    h.record(&e1)?;
                    h.stream_sync()?;
                    wall += ts.elapsed().as_secs_f64() * 1e3;
                    gpu += h.elapsed(&e0, &e1)? as f64;
                    am.push(m.host_tok());
                    seq.push(truth[i]);
                    m.set_token(&h, truth[i])?;
                }
                if r >= warm { walls.push(wall / n as f64); gpus.push(gpu / n as f64); }
                ams.push(am);
            }
            let same = ams.iter().all(|x| *x == ams[0]);
            plain_am = ams.swap_remove(0);
            let agree = plain_am.iter().zip(truth).filter(|(x, y)| x == y).count();
            plain_ms = (med(&walls), med(&gpus));
            println!("plain-tf d={d}: {n} steps, median of {} runs {:.3} ms/token wall (launch -> readback) -> {:.1} tok/s, {:.3} ms/token GPU-event; \
                      argmax == text {agree}/{n} = {:.1} %; argmax hash {:016x}; runs identical: {}{tag}",
                     walls.len(), plain_ms.0, 1e3 / plain_ms.0, plain_ms.1, 100.0 * agree as f64 / n as f64, fnv(plain_am.iter().copied()), if same { "yes" } else { "NO" });
            jres.push(json!({"depth": d, "mode": "plain", "n": n, "ms_tok_wall": plain_ms.0, "ms_tok_gpu": plain_ms.1, "argmax_agree": agree,
                             "argmax_hash": format!("{:016x}", fnv(plain_am.iter().copied())), "runs_identical": same, "prefill_s": pf_s}));
        }
        // (2) speculative rounds, teacher-forced
        for &(nd, adaptive) in &mtps {
            let mut dh = m.draft_head_args(&h, a)?;
            m.draft_head_prompt(&h, dh.as_mut(), &file[..d])?;
            let dlab = match &dh { Some(x) => format!("draft head {} @{}", x.label, x.full_steps), None => "full draft head".into() };
            let mut sp = Spec::new(&m, &h, nd, use_graph)?.with_draft(dh)?.with_policy(a, if adaptive { "on" } else { "off" })?.with_ngram(a)?.with_teacher(&tfbuf)?;
            if let Some((tc, tce)) = tcids { sp = sp.with_tool_depth(tc, tce); }
            let lab = if adaptive { format!("MTPa{nd}") } else { format!("MTP{nd}") };
            // per run: wall ms, emitted tokens, per round (verified drafts, accepted, n-gram round, ms), verify argmax rows, device (drafted, accepted)
            type Run = (f64, usize, Vec<(usize, usize, bool, f64)>, Vec<i32>, (u64, u64));
            let mut runs: Vec<Run> = vec![];
            for _ in 0..nruns {
                restore()?;
                m.spec_start(&h)?;
                sp.reset();
                sp.pol.reset_stats();
                sp.gather_us.clear();
                let mut pos = d;
                let mut recs = vec![];
                let mut am = vec![];
                let t0 = Instant::now();
                while pos - d < n {
                    sp.set_truth(&file[pos + 1..pos + 1 + bm])?;
                    let tr = Instant::now();
                    let (em, nx) = sp.round(&m, &h, &file[..pos], file[pos], None)?;
                    let ms = tr.elapsed().as_secs_f64() * 1e3;
                    let k = em.len() - 1;
                    if em[..] != file[pos..pos + k + 1] || nx != file[pos + k + 1] {
                        bail!("spec-tf: teacher forcing failed at position {pos}: emitted {em:?} next {nx}, text {:?}", &file[pos..pos + k + 2]);
                    }
                    am.extend(sp.tf_argmax(k + 1));
                    recs.push((sp.last_nd, k, sp.last_ng, ms));
                    pos += k + 1;
                }
                let wall = t0.elapsed().as_secs_f64() * 1e3;
                let st = m.spec_stats(&h)?;
                m.spec_end(&h)?;
                runs.push((wall, pos - d, recs, am, st));
            }
            let key = |r: &Run| r.2.iter().map(|x| (x.0, x.1, x.2)).collect::<Vec<_>>();
            let same = runs.iter().all(|r| key(r) == key(&runs[0]) && r.3 == runs[0].3);
            let timed = &runs[warm..];
            // median run by wall time; its rounds give the per-round costs
            let mut order: Vec<usize> = (0..timed.len()).collect();
            order.sort_by(|&x, &y| timed[x].0.partial_cmp(&timed[y].0).unwrap());
            let r = &timed[order[order.len() / 2]];
            let (wall, emitted, recs, am, (ddr, dac)) = (r.0, r.1, &r.2, &r.3, r.4);
            let rounds = recs.len();
            let drafted: usize = recs.iter().map(|x| x.0).sum();
            let accepted: usize = recs.iter().map(|x| x.1).sum();
            let rms: Vec<f64> = recs.iter().map(|x| x.3).collect();
            let mut hist = vec![0usize; bm];
            for x in recs { hist[x.1] += 1; }
            let agree = am.iter().zip(truth).filter(|(x, y)| x == y).count();
            let k = am.len().min(plain_am.len());
            let same_pl = am[..k].iter().zip(&plain_am[..k]).filter(|(x, y)| x == y).count();
            let ahash = fnv(recs.iter().flat_map(|x| [x.0 as i32, x.1 as i32, x.2 as i32]));
            let tps = 1e3 * emitted as f64 / wall;
            println!("spec-tf d={d} {lab} [{dlab}]: {emitted} tokens in {rounds} rounds, median of {} runs {:.1} ms wall -> {tps:.1} tok/s ({:.3} ms/token); \
                      round {:.3} ms mean (p50 {:.3}, p90 {:.3}); {:.3} accepted drafts per round, {:.3} tokens per round; acceptance {accepted}/{drafted} = {:.1} % \
                      (device counters {dac}/{ddr}); accept histogram n=0..{}: {:?}; runs identical: {}{tag}",
                     timed.len(), wall, wall / emitted as f64, rms.iter().sum::<f64>() / rounds as f64, pct(&rms, 0.5), pct(&rms, 0.9),
                     accepted as f64 / rounds as f64, emitted as f64 / rounds as f64, 100.0 * accepted as f64 / drafted.max(1) as f64, bm - 1, hist,
                     if same { "yes" } else { "NO" });
            // per verified draft count (adaptive policy, n-gram rounds, margin mode, context end): rounds, cost, acceptance
            let mut per: BTreeMap<(bool, usize), (usize, usize, f64, Vec<usize>)> = BTreeMap::new();
            for x in recs {
                let e = per.entry((x.2, x.0)).or_insert((0, 0, 0.0, vec![0; bm]));
                e.0 += 1; e.1 += x.1; e.2 += x.3; e.3[x.1] += 1;
            }
            for ((ng, k2), (c, acc, ms, hh)) in &per {
                println!("  {} nd={k2}: {c} rounds, {:.3} ms/round mean, {:.3} accepted per round, histogram {:?}", if *ng { "n-gram" } else { "mtp   " }, ms / *c as f64, *acc as f64 / *c as f64, hh);
            }
            println!("  verify argmax == text {agree}/{} = {:.1} %; == plain-tf argmax {}; accept-seq hash {ahash:016x}, argmax hash {:016x}",
                     am.len(), 100.0 * agree as f64 / am.len().max(1) as f64,
                     if plain_am.is_empty() { "n/a".to_string() } else { format!("{same_pl}/{k}") }, fnv(am.iter().copied()));
            if !plain_ms.0.is_nan() {
                println!("  vs plain-tf: {:.3} ms/token -> speedup x{:.3} (wall per token)", plain_ms.0, plain_ms.0 / (wall / emitted as f64));
            }
            if !sp.gather_us.is_empty() { let gu = &sp.gather_us; println!("  PLE host gather per round: mean {:.1} us (all runs)", gu.iter().sum::<f64>() / gu.len() as f64); }
            jres.push(json!({"depth": d, "mode": lab, "n": n, "emitted": emitted, "rounds": rounds, "wall_ms": wall, "tok_s": tps, "ms_round_mean": rms.iter().sum::<f64>() / rounds as f64,
                             "ms_round_p50": pct(&rms, 0.5), "ms_round_p90": pct(&rms, 0.9), "drafted": drafted, "accepted": accepted, "accept_hist": hist,
                             "per_nd": per.iter().map(|((ng, k2), (c, acc, ms, hh))| json!({"ngram": ng, "nd": k2, "rounds": c, "accepted": acc, "ms_round_mean": ms / *c as f64, "hist": hh})).collect::<Vec<_>>(),
                             "argmax_agree": agree, "argmax_same_as_plain": same_pl, "accept_hash": format!("{ahash:016x}"), "argmax_hash": format!("{:016x}", fnv(am.iter().copied())),
                             "runs_identical": same, "draft_head": dlab}));
            sp.destroy(&h)?;
        }
        h.sync()?;
        h.free(snap)?;
    }
    if let Some(jf) = opt(a, "--json") {
        std::fs::write(jf, serde_json::to_string_pretty(&json!({"tokens_file_len": file.len(), "n": n, "runs": nruns, "ctx": ctx, "ub": ub, "env": envs, "results": jres}))?)?;
        println!("wrote {jf}");
    }
    dec.destroy(&h)?;
    Ok(())
}

/// Multi-slot batched decode concurrency & parity gate (M2).
pub fn batch_test(a: &[String], path: &str) -> Result<()> {
    use crate::models::qwen4::model::{BatchDecoder, BatchSlotReq, BatchSpec, BatchSpecReq};
    use std::time::Instant;
    let np: usize = opt(a, "--np").or_else(|| opt(a, "-np")).map(|v| v.parse().unwrap()).unwrap_or(3);
    if np == 0 || np > 4 { bail!("--np must be in 1..=4, got {np}"); }
    let n: usize = opt(a, "--n").map(|v| v.parse().unwrap()).unwrap_or(32);
    if n < 2 { bail!("--n must be >= 2"); }
    let mtp_nd: usize = opt(a, "--mtp").map(|v| v.parse().unwrap()).unwrap_or(0);
    if mtp_nd > 2 { bail!("--mtp for batch-test must be in 0..=2, got {mtp_nd}"); }
    let mut depths: Vec<usize> = opt(a, "--depths")
        .map(|v| v.split(',').filter(|s| !s.is_empty()).map(|s| s.parse().unwrap()).collect())
        .unwrap_or_else(|| vec![256, 32768, 65536]);
    if depths.is_empty() { depths.push(256); }
    while depths.len() < np { depths.push(*depths.last().unwrap()); }
    depths.truncate(np);
    let max_depth = *depths.iter().max().unwrap();

    let (layers, mut ctx, budget) = crate::model_opts(a);
    if opt(a, "--ctx").is_none() { ctx = 131072.max(max_depth + n + 64); }
    if max_depth + n > ctx { bail!("max depth ({max_depth}) + n ({n}) exceeds ctx ({ctx})"); }
    let sum_depths: usize = depths.iter().sum();
    let min_pool = (sum_depths + np * (n + 64)).div_ceil(64) * 64;
    let kv_pool: usize = opt(a, "--kv-pool-tokens").map(|v| v.parse().unwrap()).unwrap_or_else(|| ctx.max(min_pool));
    if kv_pool < min_pool { bail!("--kv-pool-tokens {kv_pool} < required minimum {min_pool}"); }
    let ub: usize = opt(a, "--ub").map(|v| v.parse().unwrap()).unwrap_or(2048);
    let use_graph = !flag(a, "--no-graph");
    let run_sampled = !flag(a, "--no-sampled");

    let file_ids: Option<Vec<i32>> = if let Some(tf) = opt(a, "--tokens-file") {
        let raw = std::fs::read_to_string(tf).with_context(|| format!("read {tf}"))?;
        let ids: Vec<i32> = raw.split(|c: char| c.is_whitespace() || c == ',')
            .filter(|s| !s.is_empty())
            .map(|s| s.parse::<i32>().with_context(|| format!("bad token id `{s}` in {tf}")))
            .collect::<Result<Vec<_>>>()?;
        if ids.is_empty() { bail!("{tf} contains no token IDs"); }
        Some(ids)
    } else {
        None
    };

    let mut prompts: Vec<Vec<i32>> = Vec::with_capacity(np);
    if let Some(ref ids) = file_ids {
        if sum_depths <= ids.len() {
            let mut off = 0usize;
            for &d in &depths {
                prompts.push(ids[off..off + d].to_vec());
                off += d;
            }
        } else {
            for (s, &d) in depths.iter().enumerate() {
                let start = (s * 7919) % ids.len();
                prompts.push((0..d).map(|i| ids[(start + i) % ids.len()]).collect());
            }
        }
    } else {
        for (s, &d) in depths.iter().enumerate() {
            prompts.push((0..d).map(|i| ((i * 131 + s * 997 + 100) % 50000 + 100) as i32).collect());
        }
    }

    let h = Hip::new()?;
    let g = open(a, path)?;
    let (_, vram_total) = h.mem_info()?;
    let m = Q4::new_with_slots(&h, &g, path, layers, ctx, flag(a, "--stream"), budget, ub, ple_mode(a)?, mtp_nd > 0, np, kv_pool)?;
    let (vram_free, _) = h.mem_info()?;
    let vram_used_mb = (vram_total.saturating_sub(vram_free)) >> 20;
    println!("batch-test: np={np} depths={depths:?} n={n} ctx={ctx} kv_pool={kv_pool} ub={ub} graphs={use_graph} vram_used={vram_used_mb} MB");

    let mut dec = Decoder::new(&m, &h, use_graph)?;
    let run_single_ref = |s: usize, cfg: Option<crate::core::shared::spec::Sampling>, dec: &mut Decoder| -> Result<(Vec<i32>, f64)> {
        m.reset(&h)?;
        let on = if let Some(c) = cfg { m.set_sampling_slot(&h, 0, &c)? } else { m.set_sampling_slot(&h, 0, &crate::core::shared::spec::Sampling::default())? };
        let g0 = m.prefill_b_slot(&h, 0, 0, &[], &prompts[s], true, None, None)?
            .with_context(|| format!("ref prefill slot {s} returned None"))?;
        let t0 = if on { m.sample_first_slot(&h, 0, &prompts[s])? } else { g0 };
        let mut out = Vec::with_capacity(n);
        out.push(t0);
        let mut seq = prompts[s].clone();
        seq.push(t0);
        h.sync()?;
        let t_start = Instant::now();
        for _ in 0..(n - 1) {
            if on { m.sample_pre(&h)?; }
            dec.step(&m, &h, &seq)?;
            if on { m.sample_tok(&h)?; }
            h.stream_sync()?;
            let tok = m.host_tok();
            out.push(tok);
            seq.push(tok);
        }
        let elapsed = t_start.elapsed().as_secs_f64();
        Ok((out, elapsed))
    };

    let mut ref_greedy = Vec::with_capacity(np);
    let mut ref_tps = Vec::with_capacity(np);
    for s in 0..np {
        let (seq, dt) = run_single_ref(s, None, &mut dec)?;
        let tps = (n - 1) as f64 / dt;
        println!("  ref -np 1 slot={s} depth={}: {:.1} tok/s (first 4: {:?})", depths[s], tps, &seq[..seq.len().min(4)]);
        ref_greedy.push(seq);
        ref_tps.push(tps);
    }

    let mixed_cfgs = [
        crate::core::shared::spec::Sampling::default(),
        crate::core::shared::spec::Sampling { temp: 0.8, top_k: 40, top_p: 0.95, min_p: 0.05, rep: 1.0, freq: 0.0, pres: 0.0, last_n: 64, seed: 1001 },
        crate::core::shared::spec::Sampling { temp: 0.7, top_k: 50, top_p: 0.90, min_p: 0.0, rep: 1.15, freq: 0.1, pres: 0.1, last_n: 64, seed: 2002 },
        crate::core::shared::spec::Sampling { temp: 0.0, top_k: 0, top_p: 1.0, min_p: 0.0, rep: 1.1, freq: 0.0, pres: 0.0, last_n: 64, seed: 3003 },
    ];
    let mut ref_mixed = Vec::new();
    if run_sampled {
        for s in 0..np {
            let (seq, _) = run_single_ref(s, Some(mixed_cfgs[s]), &mut dec)?;
            ref_mixed.push(seq);
        }
    }
    dec.destroy(&h)?;

    let mut bdec = BatchDecoder::new(&m, &h, use_graph)?;
    let ngraphs = bdec.warmup(&m, &h)?;
    println!("  BatchDecoder warmed up {ngraphs} graphs (max_slots={np})");

    // Test A: Pure Greedy B = np
    {
        m.reset(&h)?;
        let mut seqs: Vec<Vec<i32>> = Vec::with_capacity(np);
        let mut got: Vec<Vec<i32>> = Vec::with_capacity(np);
        let mut cur = vec![0i32; np];
        let mut pos = vec![0usize; np];
        for s in 0..np {
            m.set_sampling_slot(&h, s, &crate::core::shared::spec::Sampling::default())?;
            let t0 = m.prefill_b_slot(&h, s, 0, &[], &prompts[s], true, None, None)?
                .with_context(|| format!("Test A prefill slot {s} returned None"))?;
            cur[s] = t0;
            pos[s] = prompts[s].len();
            let mut hseq = prompts[s].clone();
            hseq.push(t0);
            seqs.push(hseq);
            got.push(vec![t0]);
        }
        h.sync()?;
        let t_start = Instant::now();
        for _ in 0..(n - 1) {
            let reqs: Vec<BatchSlotReq> = (0..np).map(|s| BatchSlotReq {
                slot: s, tok: cur[s], pos: pos[s], seq: &seqs[s], sampled: false,
            }).collect();
            let nxt = bdec.step(&m, &h, &reqs)?;
            for s in 0..np {
                cur[s] = nxt[s];
                pos[s] += 1;
                seqs[s].push(nxt[s]);
                got[s].push(nxt[s]);
            }
        }
        let dt = t_start.elapsed().as_secs_f64();
        let agg_tps = ((n - 1) * np) as f64 / dt;
        let stream_tps = (n - 1) as f64 / dt;
        for s in 0..np {
            if got[s] != ref_greedy[s] {
                let mm = got[s].iter().zip(ref_greedy[s].iter()).position(|(a, b)| a != b).unwrap();
                bail!("Test A (greedy) MISMATCH slot {s} at step {mm}: got {} != ref {} (got={:?} ref={:?})",
                    got[s][mm], ref_greedy[s][mm], &got[s][..got[s].len().min(8)], &ref_greedy[s][..ref_greedy[s].len().min(8)]);
            }
        }
        println!("  [PASS] Test A (pure greedy B={np}): ALL BIT-EXACT | {:.1} tok/s/stream | {:.1} agg tok/s | VRAM={vram_used_mb} MB",
            stream_tps, agg_tps);
    }

    // Test B: Mixed Greedy + Seeded Sampled + Penalties B = np
    if run_sampled {
        m.reset(&h)?;
        let mut on = vec![false; np];
        let mut seqs: Vec<Vec<i32>> = Vec::with_capacity(np);
        let mut got: Vec<Vec<i32>> = Vec::with_capacity(np);
        let mut cur = vec![0i32; np];
        let mut pos = vec![0usize; np];
        for s in 0..np {
            on[s] = m.set_sampling_slot(&h, s, &mixed_cfgs[s])?;
            let g0 = m.prefill_b_slot(&h, s, 0, &[], &prompts[s], true, None, None)?
                .with_context(|| format!("Test B prefill slot {s} returned None"))?;
            let t0 = if on[s] { m.sample_first_slot(&h, s, &prompts[s])? } else { g0 };
            cur[s] = t0;
            pos[s] = prompts[s].len();
            let mut hseq = prompts[s].clone();
            hseq.push(t0);
            seqs.push(hseq);
            got.push(vec![t0]);
        }
        h.sync()?;
        let t_start = Instant::now();
        for _ in 0..(n - 1) {
            let reqs: Vec<BatchSlotReq> = (0..np).map(|s| BatchSlotReq {
                slot: s, tok: cur[s], pos: pos[s], seq: &seqs[s], sampled: on[s],
            }).collect();
            let nxt = bdec.step(&m, &h, &reqs)?;
            for s in 0..np {
                cur[s] = nxt[s];
                pos[s] += 1;
                seqs[s].push(nxt[s]);
                got[s].push(nxt[s]);
            }
        }
        let dt = t_start.elapsed().as_secs_f64();
        let agg_tps = ((n - 1) * np) as f64 / dt;
        for s in 0..np {
            if got[s] != ref_mixed[s] {
                let mm = got[s].iter().zip(ref_mixed[s].iter()).position(|(a, b)| a != b).unwrap();
                bail!("Test B (mixed sampled) MISMATCH slot {s} (sampled={}) at step {mm}: got {} != ref {}",
                    on[s], got[s][mm], ref_mixed[s][mm]);
            }
        }
        println!("  [PASS] Test B (mixed greedy+sampled+penalties B={np}): ALL BIT-EXACT | {:.1} agg tok/s", agg_tps);
    }

    // Test C: Dynamic Shrink B = np -> drop slot 1 -> single tail slot
    if np >= 2 {
        m.reset(&h)?;
        let mut seqs: Vec<Vec<i32>> = Vec::with_capacity(np);
        let mut got: Vec<Vec<i32>> = Vec::with_capacity(np);
        let mut cur = vec![0i32; np];
        let mut pos = vec![0usize; np];
        for s in 0..np {
            m.set_sampling_slot(&h, s, &crate::core::shared::spec::Sampling::default())?;
            let t0 = m.prefill_b_slot(&h, s, 0, &[], &prompts[s], true, None, None)?
                .with_context(|| format!("Test C prefill slot {s} returned None"))?;
            cur[s] = t0;
            pos[s] = prompts[s].len();
            let mut hseq = prompts[s].clone();
            hseq.push(t0);
            seqs.push(hseq);
            got.push(vec![t0]);
        }
        let s1 = (n - 1) / 3;
        let s2 = (n - 1) / 3;
        let s3 = (n - 1) - s1 - s2;
        let mut run_active = |active: &[usize], steps: usize| -> Result<()> {
            for _ in 0..steps {
                let reqs: Vec<BatchSlotReq> = active.iter().map(|&s| BatchSlotReq {
                    slot: s, tok: cur[s], pos: pos[s], seq: &seqs[s], sampled: false,
                }).collect();
                let nxt = bdec.step(&m, &h, &reqs)?;
                for (&s, &tok) in active.iter().zip(nxt.iter()) {
                    cur[s] = tok;
                    pos[s] += 1;
                    seqs[s].push(tok);
                    got[s].push(tok);
                }
            }
            Ok(())
        };
        let all_slots: Vec<usize> = (0..np).collect();
        run_active(&all_slots, s1)?;
        m.reset_slot(&h, 1)?;
        let mid_slots: Vec<usize> = (0..np).filter(|&s| s != 1).collect();
        run_active(&mid_slots, s2)?;
        if np >= 3 {
            for s in 0..(np - 1) {
                if s != 1 { m.reset_slot(&h, s)?; }
            }
            let tail = [np - 1];
            run_active(&tail, s3)?;
            let tail_s = np - 1;
            if got[tail_s] != ref_greedy[tail_s] {
                let mm = got[tail_s].iter().zip(ref_greedy[tail_s].iter()).position(|(a, b)| a != b).unwrap();
                bail!("Test C (shrink) MISMATCH slot {tail_s} at step {mm}: got {} != ref {}", got[tail_s][mm], ref_greedy[tail_s][mm]);
            }
            for &s in &mid_slots {
                let expected = &ref_greedy[s][..got[s].len()];
                if got[s].as_slice() != expected {
                    bail!("Test C (shrink) mid-slot {s} diverged before reset");
                }
            }
        } else {
            run_active(&mid_slots, s3)?;
            if got[0] != ref_greedy[0] {
                bail!("Test C (shrink B=2) MISMATCH slot 0");
            }
        }
        println!("  [PASS] Test C (dynamic shrink {:?} -> {:?} -> [{}]): BIT-EXACT",
            all_slots, mid_slots, np - 1);
    }

    if mtp_nd > 0 && np >= 2 {
        let mut bspec = BatchSpec::new(&m, &h, use_graph)?;
        let nmg = bspec.warmup(&m, &h, None)?;
        println!("  BatchSpec warmed up {nmg} graphs (max_slots={np}, mtp_nd={mtp_nd})");

        let mut run_spec_test = |label: &str, cfgs: &[crate::core::shared::spec::Sampling], refs: &[Vec<i32>]| -> Result<()> {
            m.reset(&h)?;
            for s in 0..np { bspec.reset_slot_par(s); }
            let mut on = vec![false; np];
            let mut hist: Vec<Vec<i32>> = Vec::with_capacity(np);
            let mut got: Vec<Vec<i32>> = Vec::with_capacity(np);
            let mut cur = vec![0i32; np];
            for s in 0..np {
                on[s] = m.set_sampling_slot(&h, s, &cfgs[s])?;
                let g0 = m.prefill_b_slot(&h, s, 0, &[], &prompts[s], true, None, None)?
                    .with_context(|| format!("{label} prefill slot {s} returned None"))?;
                let t0 = if on[s] { m.sample_first_slot(&h, s, &prompts[s])? } else { g0 };
                cur[s] = t0;
                hist.push(prompts[s].clone());
                got.push(vec![t0]);
            }
            h.sync()?;
            let mut drafted = 0usize;
            let mut accepted = 0usize;
            let mut active: Vec<usize> = (0..np).collect();
            let mut tail_pushed = vec![false; np];
            let t_start = Instant::now();
            while !active.is_empty() {
                if active.len() >= 2 {
                    let nd_cur = mtp_nd.min((crate::models::qwen4::model::Spec::BMAX / active.len()).saturating_sub(1)).min(2);
                    let reqs: Vec<BatchSpecReq> = active.iter().map(|&s| BatchSpecReq {
                        slot: s, pending: cur[s], pos: hist[s].len(), hist: &hist[s], sampled: on[s],
                    }).collect();
                    let outs = bspec.round(&m, &h, &reqs, nd_cur, None)?;
                    for (&s, out) in active.iter().zip(outs.into_iter()) {
                        drafted += nd_cur;
                        accepted += out.nacc;
                        hist[s].extend_from_slice(&out.emitted);
                        got[s].extend_from_slice(&out.emitted[1..]);
                        got[s].push(out.next);
                        cur[s] = out.next;
                    }
                } else {
                    let s = active[0];
                    bspec.sync_slot_bank0(&m, &h, s)?;
                    if !tail_pushed[s] {
                        hist[s].push(cur[s]);
                        tail_pushed[s] = true;
                    }
                    let req = [BatchSlotReq {
                        slot: s, tok: cur[s], pos: hist[s].len() - 1, seq: &hist[s], sampled: on[s],
                    }];
                    let nxt = bdec.step(&m, &h, &req)?;
                    cur[s] = nxt[0];
                    hist[s].push(nxt[0]);
                    got[s].push(nxt[0]);
                }
                active.retain(|&s| got[s].len() < n);
            }
            let dt = t_start.elapsed().as_secs_f64();
            let gen_toks: usize = got.iter().map(|g| g.len().saturating_sub(1)).sum();
            let agg_tps = gen_toks as f64 / dt;
            let acc_pct = if drafted > 0 { 100.0 * accepted as f64 / drafted as f64 } else { 0.0 };
            for s in 0..np {
                if got[s][..n] != refs[s][..n] {
                    let mm = got[s][..n].iter().zip(refs[s][..n].iter()).position(|(a, b)| a != b).unwrap();
                    bail!("{label} MISMATCH slot {s} (sampled={}) at step {mm}: got {} != ref {} (got={:?} ref={:?})",
                        on[s], got[s][mm], refs[s][mm], &got[s][..got[s].len().min(8)], &refs[s][..refs[s].len().min(8)]);
                }
            }
            println!("  [PASS] {label} (B={np}, mtp_nd={mtp_nd}): ALL BIT-EXACT | {:.1} agg tok/s | accept {accepted}/{drafted} ({acc_pct:.1}%)", agg_tps);
            Ok(())
        };

        let greedy_cfgs = vec![crate::core::shared::spec::Sampling::default(); np];
        run_spec_test("Test D (BatchSpec greedy)", &greedy_cfgs, &ref_greedy)?;
        if run_sampled {
            run_spec_test("Test E (BatchSpec mixed sampled+penalties)", &mixed_cfgs[..np], &ref_mixed)?;
        }

        let mut run_solo_spec = |label: &str, solo_s: usize, cfg: &crate::core::shared::spec::Sampling, expected: &[i32]| -> Result<()> {
            m.reset(&h)?;
            bspec.reset_slot_par(solo_s);
            let on_s = m.set_sampling_slot(&h, solo_s, cfg)?;
            let g0 = m.prefill_b_slot(&h, solo_s, 0, &[], &prompts[solo_s], true, None, None)?
                .with_context(|| format!("{label} prefill slot {solo_s} returned None"))?;
            let t0 = if on_s { m.sample_first_slot(&h, solo_s, &prompts[solo_s])? } else { g0 };
            let mut cur_s = t0;
            let mut hist_s = prompts[solo_s].clone();
            let mut got_s = vec![t0];
            h.sync()?;
            let mut drafted = 0usize;
            let mut accepted = 0usize;
            let nd_cur = mtp_nd.min(2);
            let t_start = Instant::now();
            while got_s.len() < n {
                let req = [BatchSpecReq {
                    slot: solo_s, pending: cur_s, pos: hist_s.len(), hist: &hist_s, sampled: on_s,
                }];
                let outs = bspec.round(&m, &h, &req, nd_cur, None)?;
                let out = outs.into_iter().next().unwrap();
                drafted += nd_cur;
                accepted += out.nacc;
                hist_s.extend_from_slice(&out.emitted);
                got_s.extend_from_slice(&out.emitted[1..]);
                got_s.push(out.next);
                cur_s = out.next;
            }
            let dt = t_start.elapsed().as_secs_f64();
            let solo_tps = got_s.len().saturating_sub(1) as f64 / dt;
            let acc_pct = if drafted > 0 { 100.0 * accepted as f64 / drafted as f64 } else { 0.0 };
            if got_s[..n] != expected[..n] {
                let mm = got_s[..n].iter().zip(expected[..n].iter()).position(|(a, b)| a != b).unwrap();
                bail!("{label} MISMATCH slot {solo_s} (sampled={on_s}) at step {mm}: got {} != ref {}", got_s[mm], expected[mm]);
            }
            println!("  [PASS] {label} (slot={solo_s}, nd={nd_cur}): BIT-EXACT | {solo_tps:.1} tok/s | accept {accepted}/{drafted} ({acc_pct:.1}%)");
            Ok(())
        };
        let solo_s = np - 1;
        run_solo_spec("Test F (BatchSpec solo non-zero slot greedy)", solo_s, &greedy_cfgs[solo_s], &ref_greedy[solo_s])?;
        if run_sampled {
            run_solo_spec("Test F (BatchSpec solo non-zero slot sampled)", solo_s, &mixed_cfgs[solo_s], &ref_mixed[solo_s])?;
        }
        bspec.destroy(&h)?;
    }

    bdec.destroy(&h)?;
    Ok(())
}

//! Commands of the dense family: `dense-check` (no GPU: hyper-parameters, tensor map, weight plan), `dense-chat` (no GPU:
//! the chat format, prompt text and tokens of request bodies), `dense-forward`, `generate`, `decode-bench`.
use super::hparams::Hp;
use super::weights::{layout_hash, plan};
use crate::core::gguf::Gguf;
use crate::core::rope::theta_scale;
use crate::{flag, opt};
use anyhow::{bail, Result};

/// xtx dense-check <gguf> [--layout]
pub fn check(a: &[String], path: &str) -> Result<()> {
    if path.is_empty() { bail!("usage: xtx dense-check <gguf> [--layout]"); }
    let g = Gguf::open(path)?;
    let hp = Hp::from_gguf(&g)?;
    let kv = match hp.n_head_kv() { Some(n) => n.to_string(), None => format!("{:?}", hp.layers.iter().map(|l| l.n_head_kv).collect::<Vec<_>>()) };
    let windows = hp.layers.iter().filter(|l| l.window.is_some()).count();
    println!("{} (dense): {} layers ({} with a window), n_embd {}, ffn {}, vocab {}, ctx_train {}", hp.arch, hp.n_layer, windows, hp.n_embd, hp.n_ff, hp.n_vocab, hp.n_ctx_train);
    println!("  attention: {} heads / {} KV heads, head dim {} (V {}), rope {} dims base {} (angle step {:.6}) factors {}, eps {:e}, LM head {}",
             hp.n_head, kv, hp.head_dim, hp.head_dim_v, hp.n_rot, hp.rope_base, theta_scale(hp.rope_base, hp.n_rot), hp.rope_kind(), hp.eps,
             if hp.tied { "tied (token_embd)" } else { "output.weight" });
    super::muse::hparams::describe(&hp); // @model muse
    let bad = hp.check(&g);
    println!("tensor map: {} expected, {} present, {} problems", hp.expected().len(), g.tensors.len(), bad.len());
    for b in &bad { println!("  {b}"); }
    let p = plan(&g, &hp)?;
    let lines = p.lines(&g);
    println!("weight plan: {} blocks, {:.1} MiB, layout hash {:016x}", p.blocks.len(), p.total_bytes() as f64 / 1048576.0, layout_hash(&lines));
    if flag(a, "--layout") { for l in &lines { println!("{l}"); } }
    if !bad.is_empty() { bail!("{} tensor map problems", bad.len()); }
    Ok(())
}

/// xtx dense-chat <gguf> (--body B.json | --cases F.json): --body: the prompt tokens of the server path (ChatFormat);
/// --cases (a JSON array of bodies): one JSON line per body {prompt, generation_prompt, prompt_tokens, prefill} or {error}
pub fn chat(a: &[String], path: &str) -> Result<()> {
    use crate::core::chat::ChatFormat;
    if path.is_empty() { bail!("usage: xtx dense-chat <gguf> (--body B.json | --cases F.json)"); }
    let g = Gguf::open(path)?;
    let tk = crate::core::tok::tokenizer::Tokenizer::from_gguf(&g)?;
    // the chat format of the architecture (models/dense/chat.rs FORMATS)
    let cf = super::chat::format_of(g.get_s("general.architecture").unwrap_or(""))?;
    let (fmt, render, day): (&dyn ChatFormat, _, String) = (cf.fmt, cf.render, (cf.date)());
    let read = |f: &str| -> Result<serde_json::Value> { Ok(serde_json::from_str(&std::fs::read_to_string(f)?)?) };
    match (opt(a, "--body"), opt(a, "--cases")) {
        (Some(f), _) => {
            let (cs, _) = fmt.chat_setup(&tk, &read(f)?)?;
            println!("{}", cs.prompt.iter().map(|i| i.to_string()).collect::<Vec<_>>().join(" "));
        }
        (None, Some(f)) => {
            for b in read(f)?.as_array().map(|v| v.to_vec()).unwrap_or_default() {
                let line = match render(&b, &day) {
                    Ok(r) => serde_json::json!({"prompt": r.prompt, "generation_prompt": r.gen_prompt, "prompt_tokens": tk.encode_prompt(&r.prompt),
                                                "prefill": tk.encode(&r.gen_prompt, true)}),
                    Err(e) => serde_json::json!({"error": format!("{e:#}")}),
                };
                println!("{line}");
            }
        }
        _ => bail!("dense-chat: give --body B.json or --cases F.json"),
    }
    Ok(())
}

/// fake block base addresses for the layout dump without a GPU (1 TiB apart, 256-byte aligned like hipMalloc)
fn fake_bases(n: usize) -> Vec<usize> { (0..n).map(|i| (i + 1) << 40).collect() }

/// the engine layout (Bind::lines from the addresses of the forward pass) against the plan lines; writes FILE when given
fn layout_compare(g: &Gguf, hp: &Hp, p: &super::weights::Plan, w: &super::model::Bind, out: Option<&str>, what: &str) -> Result<()> {
    let (pl, el) = (p.lines(g), w.lines(g, hp)?);
    let (ph, eh) = (layout_hash(&pl), layout_hash(&el));
    if let Some(f) = out { std::fs::write(f, el.join("\n") + "\n")?; }
    if pl != el {
        let i = pl.iter().zip(&el).position(|(a, b)| a != b).unwrap_or(pl.len().min(el.len()));
        bail!("engine layout ({what}) {eh:016x} differs from the plan {ph:016x}: line {i}: plan {:?}, engine {:?}", pl.get(i), el.get(i));
    }
    println!("engine layout ({what}): {} lines, hash {eh:016x} = plan hash: IDENTICAL", el.len());
    Ok(())
}

/// `xtx dense-forward <gguf> [--tokens ids | --tokens-file F] [--last N] [--dump DIR] [--ctx C] [--ub U] [--no-ring] [--layout-out FILE]`
/// (--ub U: the batched prefill in chunks of U tokens instead of the decode steps; --no-ring: the window layers get ctx
/// KV slots instead of a ring, for the ring check of the Muse-Glimmer model file, section 11.10; --verify T: the last N positions
/// in the verify batches of speculative decoding, T tokens each, after a prefill of the positions before them):
/// without tokens: the engine layout with fake addresses against the plan (no GPU). With tokens: load (upload and upload
/// check), the engine layout with the real addresses, then one eager decode step per token (teacher-forced) with the
/// logits of the last N positions -> DIR/logits.f32 [N, vocab] (tools/kl_compare.py --vocab). The guard zones of all
/// buffers are checked after the first step and at the end.
pub fn forward(a: &[String], path: &str) -> Result<()> {
    use super::model::{kv_check, Bind, DenseModel};
    if path.is_empty() { bail!("usage: xtx dense-forward <gguf> [--tokens ids | --tokens-file F] [--last N] [--dump DIR] [--ctx C] [--ub U] [--no-ring] [--layout-out FILE]"); }
    let kv8 = kv_check(a)?;
    let g = Gguf::open(path)?;
    let mut hp = Hp::from_gguf(&g)?;
    (hp.kq8, hp.vq8) = kv8;
    let hp = hp;
    let mut toks = crate::tokens_arg(a, "--tokens");
    if let Some(f) = opt(a, "--tokens-file") {
        toks = std::fs::read_to_string(f)?.split_whitespace().map(|v| v.parse::<i32>()).collect::<Result<_, _>>()?;
    }
    if let Some(t) = toks.iter().find(|&&t| t < 0 || t as usize >= hp.n_vocab) { bail!("token {t} out of range (vocabulary {})", hp.n_vocab); }
    let lay_out = opt(a, "--layout-out");
    if toks.is_empty() {
        DenseModel::supported(&g, &hp)?;
        let p = plan(&g, &hp)?;
        let w = Bind::new(&g, &hp, &p, &fake_bases(p.blocks.len()))?;
        return layout_compare(&g, &hp, &p, &w, lay_out, "fake addresses, no GPU");
    }
    let ctx: usize = match opt(a, "--ctx") { Some(v) => v.parse()?, None => toks.len().div_ceil(256).max(1) * 256 };
    if toks.len() > ctx { bail!("{} tokens > ctx {ctx}", toks.len()); }
    let ub: usize = opt(a, "--ub").map(|v| v.parse()).transpose()?.unwrap_or(0);
    let ring = !flag(a, "--no-ring");
    // the checks without the GPU first (a refused model allocates nothing)
    DenseModel::supported(&g, &hp)?;
    let h = crate::core::hip::Hip::new()?;
    let (free, _) = h.mem_info()?;
    let need = super::model::need_bytes(&hp, plan(&g, &hp)?.total_bytes(), ctx, ub, ring);
    println!("dense-forward: ctx {ctx}, ub {ub}, ring {ring}: about {} MiB of device memory needed, {} MiB free", need >> 20, free >> 20);
    if free < need { bail!("GPU busy: {} MiB free, about {} MiB needed", free >> 20, need >> 20); }
    let mut m = DenseModel::load_ring(&h, &g, &hp, ctx, ub, ring)?;
    let vt: usize = opt(a, "--verify").map(|v| v.parse()).transpose()?.unwrap_or(0);
    if vt > 0 { super::muse::spec::setup(&mut m, &h, None, true, false)?; }
    let m = m;
    let bases: Vec<usize> = m.w.blocks.iter().map(|b| b.1).collect();
    layout_compare(&g, &hp, &m.plan, &Bind::new(&g, &hp, &m.plan, &bases)?, lay_out, "device addresses")?;
    m.arena.check(&h)?;
    let last: usize = opt(a, "--last").map(|v| v.parse()).transpose()?.unwrap_or(toks.len()).min(toks.len());
    let from = toks.len() - last;
    let mut logits: Vec<Vec<f32>> = vec![];
    let t0 = std::time::Instant::now();
    if vt > 0 {
        if ub == 0 || from == 0 { bail!("--verify: --ub and --last are necessary"); }
        m.prefill(&h, &toks[..from], from, |_, _| Ok(()))?;
        logits = super::muse::spec::verify_all(&m, &h, &toks, from, vt)?;
        if logits.iter().flatten().any(|v| !v.is_finite()) { bail!("--verify: a logit is not finite"); }
    } else if ub > 0 {
        let mut bad: Option<String> = None;
        m.prefill(&h, &toks, from, |i, l| {
            if bad.is_none() { if let Some(j) = l.iter().position(|v| !v.is_finite()) { bad = Some(format!("position {i}: logit {j} is {}", l[j])); } }
            logits.push(l.to_vec());
            Ok(())
        })?;
        if let Some(b) = bad { bail!("{b}"); }
    }
    for (i, &t) in toks.iter().enumerate().filter(|_| ub == 0) {
        m.put_token(&h, t)?;
        m.put_pos(&h, i)?;
        m.record(&h)?;
        h.sync()?;
        if i == 0 { m.arena.check(&h)?; }
        if i >= from {
            let l = m.read_logits(&h)?;
            if let Some(j) = l.iter().position(|v| !v.is_finite()) { bail!("position {i}: logit {j} is {}", l[j]); }
            logits.push(l);
        }
    }
    m.arena.check(&h)?;
    println!("dense-forward: {} tokens in {:.2} s ({}), guard zones unchanged", toks.len(), t0.elapsed().as_secs_f64(),
             if vt > 0 { format!("batched prefill, then verify batches of {vt}") } else if ub > 0 { format!("batched prefill, ub {}", m.pre.as_ref().unwrap().ub) } else { "eager decode steps".into() });
    // the text of the input and top-1 tokens when the tokenizer loads (a check by eye of the output)
    let tk = crate::core::tok::tokenizer::Tokenizer::from_gguf(&g).ok();
    let txt = |id: usize| tk.as_ref().map(|t| format!(" {:?}", t.decode(&[id as i32]))).unwrap_or_default();
    for (i, l) in logits.iter().enumerate() {
        let (b1, v1) = l.iter().enumerate().fold((0, f32::NEG_INFINITY), |acc, (j, &v)| if v > acc.1 { (j, v) } else { acc });
        let z: f64 = l.iter().map(|&v| (v as f64 - v1 as f64).exp()).sum();
        let id = toks[from + i];
        println!("pos {} id {id}{} -> top1 {b1}{} (logit {v1:.3}, p {:.3})", from + i, txt(id as usize), txt(b1), 1.0 / z);
    }
    if let Some(d) = opt(a, "--dump") {
        std::fs::create_dir_all(d)?;
        let flat: Vec<f32> = logits.iter().flatten().copied().collect();
        std::fs::write(format!("{d}/logits.f32"), crate::as_bytes(&flat))?;
        println!("wrote {} rows of {} logits to {d}/logits.f32", logits.len(), hp.n_vocab);
    }
    Ok(())
}

/// the prompt: the batched prefill when the model has its buffers (--ub U), else (stage 2a) one decode step per prompt
/// token through the Decoder (graph replay); returns the first generated token. The device position starts at 0 and the argmax of each step advances it.
/// generate --last-dec 1: the prompt in the order of the server (see `prefill`)
static LAST_DEC: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

fn prefill(m: &super::model::DenseModel, h: &crate::core::hip::Hip, dec: &mut crate::core::engine::Decoder, toks: &[i32]) -> Result<i32> {
    use crate::core::engine::Decode;
    if m.pre.is_some() && LAST_DEC.load(std::sync::atomic::Ordering::Relaxed) {
        // the order of `xtx serve`: batched prefill of all but the last token, the last token by the decode graph
        let p = toks.len();
        if p > 1 { m.prefill(h, &toks[..p - 1], p - 1, |_, _| Ok(()))?; } else { m.set_pos(h, 0)?; }
        m.set_token(h, toks[p - 1])?;
        dec.step(m, h, toks)?;
        h.stream_sync()?;
        return Ok(m.host_tok());
    }
    if m.pre.is_some() { return m.prefill(h, toks, toks.len(), |_, _| Ok(())); }
    m.set_pos(h, 0)?;
    for i in 0..toks.len() {
        m.set_token(h, toks[i])?;
        dec.step(m, h, &toks[..=i])?;
    }
    h.stream_sync()?;
    Ok(m.host_tok())
}

/// FNV-1a 64 of the logit bits
fn lhash(l: &[f32]) -> u64 { l.iter().fold(0xcbf29ce484222325u64, |h, v| v.to_bits().to_le_bytes().iter().fold(h, |h, &b| (h ^ b as u64).wrapping_mul(0x100000001b3))) }

/// generate n tokens greedily after `toks` (stops at a token of `stops`); with `hashes`, the hash of the logits of every
/// step (prefill end included). Returns (tokens, prefill seconds, decode seconds).
fn gen_one(m: &super::model::DenseModel, h: &crate::core::hip::Hip, dec: &mut crate::core::engine::Decoder, toks: &[i32], n: usize, stops: &[i32],
           mut hashes: Option<&mut Vec<u64>>) -> Result<(Vec<i32>, f64, f64)> {
    use crate::core::engine::Decode;
    let t0 = std::time::Instant::now();
    let first = prefill(m, h, dec, toks)?;
    let pf = t0.elapsed().as_secs_f64();
    // (the batched prefill writes its logits to its own buffer: the decode logits are compared from the first step on)
    if m.pre.is_none() { if let Some(v) = hashes.as_deref_mut() { v.push(lhash(&m.logits(h)?)); } }
    let mut seq = toks.to_vec();
    let mut out = vec![first];
    seq.push(first);
    let t1 = std::time::Instant::now();
    while out.len() < n && !stops.contains(out.last().unwrap()) {
        dec.step(m, h, &seq)?;
        h.stream_sync()?;
        let t = m.host_tok();
        if t < 0 || t as usize >= m.hp.n_vocab { bail!("step {}: token {t} out of range", out.len()); }
        if let Some(v) = hashes.as_deref_mut() { v.push(lhash(&m.logits(h)?)); }
        seq.push(t);
        out.push(t);
    }
    Ok((out, pf, t1.elapsed().as_secs_f64()))
}

/// load for generate / decode-bench: ctx from --ctx or the need, rounded up to 256
fn load_for(a: &[String], g: &Gguf, hp: &Hp, need: usize) -> Result<(crate::core::hip::Hip, super::model::DenseModel)> {
    let mut hp = hp.clone();
    (hp.kq8, hp.vq8) = super::model::kv_check(a)?;
    let hp = &hp;
    let ctx: usize = match opt(a, "--ctx") { Some(v) => v.parse()?, None => need.div_ceil(256).max(1) * 256 };
    if need > ctx { bail!("{need} positions needed > ctx {ctx}"); }
    let h = crate::core::hip::Hip::new()?;
    let ub: usize = opt(a, "--ub").map(|v| v.parse()).transpose()?.unwrap_or(0);
    let (free, _) = h.mem_info()?;
    let est = super::model::need_bytes(hp, super::weights::plan(g, hp)?.total_bytes(), ctx, ub, true);
    if free < est { bail!("GPU busy: {} MiB free, about {} MiB needed", free >> 20, est >> 20); }
    let m = super::model::DenseModel::load(&h, g, hp, ctx, ub)?;
    Ok((h, m))
}

/// `xtx generate <gguf> (--tokens ids | --tokens-file F[,F..] | --prompt-file F [--chat [--date D]] | --greedy-ref FILE) [--last-dec 1] [--out-json F] [--n 64]
/// [--ctx C] [--no-graph] [--check-eager] [--ignore-eos]` (dense model; --check-eager: graph = eager check of every prompt): greedy decode through the core Decoder (hipGraph replay; --no-graph: eager launches),
/// prefill = one decode step per prompt token (stage 2a). --greedy-ref (tools/ref/<model>/greedy_ref.json): every prompt
/// of the file with its n, no stop token; the tokens must equal the reference up to the first step whose top-1 / top-2 gap
/// is below 0.1 (docs/REFACTOR_PLAN.md 10.10), and a second run with eager launches must give the same tokens and
/// bit-identical logits at every step (graph = eager).
pub fn generate(a: &[String], path: &str) -> Result<()> {
    use crate::core::engine::Decoder;
    let g = Gguf::open(path)?;
    let hp = Hp::from_gguf(&g)?;
    let tk = crate::core::tok::tokenizer::Tokenizer::from_gguf(&g)?;
    let n: usize = opt(a, "--n").map(|v| v.parse()).transpose()?.unwrap_or(64);
    // (name, prompt tokens, reference: tokens and gaps)
    let mut prompts: Vec<(String, Vec<i32>, Option<(Vec<i32>, Vec<f64>)>)> = vec![];
    let gref = opt(a, "--greedy-ref");
    if let Some(f) = gref {
        let j: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(f)?)?;
        let ints = |v: &serde_json::Value| -> Vec<i32> { v.as_array().map(|x| x.iter().filter_map(|y| y.as_i64()).map(|y| y as i32).collect()).unwrap_or_default() };
        for p in j["prompts"].as_array().map(|v| v.to_vec()).unwrap_or_default() {
            let gaps: Vec<f64> = p["gaps"].as_array().map(|x| x.iter().filter_map(|y| y.as_f64()).collect()).unwrap_or_default();
            prompts.push((p["name"].as_str().unwrap_or("?").to_string(), ints(&p["prompt_ids"]), Some((ints(&p["ids"]), gaps))));
        }
        if prompts.is_empty() { bail!("{f}: no prompts"); }
    }
    if let Some(fs) = opt(a, "--prompt-file") {
        for f in fs.split(',') {
            let text = std::fs::read_to_string(f)?;
            let toks = if flag(a, "--chat") {
                // the chat format of the architecture (models/dense/chat.rs FORMATS), the date in its format
                let body = serde_json::json!({"messages": [{"role": "user", "content": text}]});
                let cf = super::chat::format_of(&hp.arch)?;
                let date = opt(a, "--date").map(|d| d.to_string()).unwrap_or_else(cf.date);
                let prompt = (cf.render)(&body, &date)?.prompt;
                tk.encode_prompt(&prompt)
            } else { tk.encode_prompt(&text) };
            prompts.push((f.to_string(), toks, None));
        }
    }
    let ids = crate::tokens_arg(a, "--tokens");
    if !ids.is_empty() { prompts.push(("--tokens".into(), ids, None)); }
    if let Some(fs) = opt(a, "--tokens-file") {
        for f in fs.split(',') {
            let ids: Vec<i32> = std::fs::read_to_string(f)?.split_whitespace().map(|v| v.parse::<i32>()).collect::<Result<_, _>>()?;
            prompts.push((f.to_string(), ids, None));
        }
    }
    if prompts.is_empty() { bail!("usage: xtx generate <gguf> (--tokens ids | --tokens-file F[,F..] | --prompt-file F [--chat [--date D]] | --greedy-ref FILE) [--last-dec 1] [--out-json F] [--n 64] [--ctx C] [--no-graph] [--check-eager] [--ignore-eos]"); }
    for (name, p, r) in &prompts {
        if p.is_empty() { bail!("{name}: empty prompt"); }
        if let Some(t) = p.iter().find(|&&t| t < 0 || t as usize >= hp.n_vocab) { bail!("{name}: token {t} out of range"); }
        if let Some((ids, gaps)) = r { if ids.len() != gaps.len() { bail!("{name}: {} reference tokens, {} gaps", ids.len(), gaps.len()); } }
    }
    let nmax = prompts.iter().map(|p| p.2.as_ref().map(|r| r.0.len()).unwrap_or(n)).max().unwrap();
    let need = prompts.iter().map(|p| p.1.len()).max().unwrap() + nmax + 1;
    let (h, mut m) = load_for(a, &g, &hp, need)?;
    let graphs = !flag(a, "--no-graph");
    if opt(a, "--draft").is_some() { return super::muse::spec::generate(a, &h, &mut m, &tk, &prompts.iter().map(|p| (p.0.clone(), p.1.clone())).collect::<Vec<_>>(), n, graphs); } // @model muse
    let mut dec = Decoder::new(&m, &h, graphs)?;
    println!("decoder: {} graph(s) captured at warm-up ({})", dec.warmup(&m, &h)?, if graphs { "hipGraph replay" } else { "eager launches" });
    // --check-eager: every prompt also with eager launches (tokens and logits must be bit-identical); always with --greedy-ref
    let mut eager = if gref.is_some() || flag(a, "--check-eager") { Some(Decoder::new(&m, &h, false)?) } else { None };
    let stops: Vec<i32> = if flag(a, "--ignore-eos") || gref.is_some() { vec![] } else { tk.eog_ids() };
    LAST_DEC.store(opt(a, "--last-dec") == Some("1"), std::sync::atomic::Ordering::Relaxed);
    let mut js = vec![];
    let mut bad = 0;
    for (name, toks, r) in &prompts {
        let nn = r.as_ref().map(|x| x.0.len()).unwrap_or(n);
        let mut hg = vec![];
        let (out, pf, tg) = gen_one(&m, &h, &mut dec, toks, nn, &stops, eager.is_some().then_some(&mut hg))?;
        m.arena.check(&h)?;
        println!("=== prompt {name}: {} prompt tokens", toks.len());
        println!("generated ids: {}", out.iter().map(|t| t.to_string()).collect::<Vec<_>>().join(","));
        println!("generated text: {:?}", tk.decode(&out));
        // content: the text that `xtx serve` sends for these ids (no final end-of-generation token, control tokens not
        // rendered: llama-server semantics); text: every token rendered
        let cut = if out.last().map(|t| stops.contains(t)).unwrap_or(false) { out.len() - 1 } else { out.len() };
        js.push(serde_json::json!({"name": name, "prompt_ids": toks, "ids": out, "text": tk.decode(&out), "content": super::serve::server_text(&tk, &out[..cut])}));
        println!("prefill: {} tokens in {pf:.3} s = {:.1} tok/s ({}, includes the first token)", toks.len(), toks.len() as f64 / pf, if m.pre.is_some() { "batched" } else { "decode steps" });
        println!("decode: {} tokens after the first in {tg:.3} s = {:.1} tok/s ({})", out.len() - 1, (out.len() - 1) as f64 / tg.max(1e-9),
                 if graphs { "graph replay, readback per token" } else { "eager" });
        if let Some((rid, gaps)) = r {
            let upto = gaps.iter().position(|&x| x < 0.1).unwrap_or(gaps.len());
            let same = out.iter().zip(rid).take_while(|(x, y)| x == y).count();
            let ok = same >= upto;
            if !ok { bad += 1; }
            println!("greedy {name}: {} (compared {upto} steps, up to the first gap < 0.1; equal prefix {same} of {})", if ok { "MATCH" } else { "MISMATCH" }, rid.len());
        }
        if let Some(e) = eager.as_mut() {
            let mut he = vec![];
            let (oe, _, _) = gen_one(&m, &h, e, toks, nn, &stops, Some(&mut he))?;
            let ident = oe == out && he == hg;
            if !ident { bad += 1; }
            println!("graph vs eager {name}: {} ({} tokens, {} logit rows bit-identical)", if ident { "IDENTICAL" } else { "DIFFERENT" },
                     oe.iter().zip(&out).take_while(|(x, y)| x == y).count(), he.iter().zip(&hg).take_while(|(x, y)| x == y).count());
        }
    }
    m.arena.check(&h)?;
    if let Some(f) = opt(a, "--out-json") { std::fs::write(f, serde_json::to_string_pretty(&js)?)?; }
    let checked_eager = eager.is_some();
    if let Some(e) = eager { e.destroy(&h)?; }
    dec.destroy(&h)?;
    if gref.is_some() {
        if bad > 0 { bail!("greedy check: {bad} failures"); }
        println!("GREEDY CHECK PASS: {} prompts match the reference up to the first gap < 0.1, graph = eager", prompts.len());
    } else if checked_eager {
        if bad > 0 { bail!("graph vs eager: {bad} prompts differ"); }
        println!("GRAPH = EAGER: {} prompts, tokens and logits bit-identical", prompts.len());
    }
    Ok(())
}

fn median(v: &mut [f64]) -> f64 { v.sort_by(|a, b| a.partial_cmp(b).unwrap()); v[v.len() / 2] }

/// `xtx decode-bench <gguf> [--prompt ids | --tokens-file F | --depth D] [--n 128] [--runs 3] [--ctx C]` (dense model):
/// per run: the prefill (decode steps through the graph), then n greedy steps as graph replays back to back (GPU-event
/// time), then n steps with a readback per token (wall time). Prints the medians. --draft FILE|none (Muse): also the time of a
/// verify batch of 1 to 16 tokens and of a draft pass (the tables VERIFY_MS and DRAFT_MS of muse/spec.rs).
pub fn decode_bench(a: &[String], path: &str) -> Result<()> {
    use crate::core::engine::{Decode, Decoder};
    let g = Gguf::open(path)?;
    let hp = Hp::from_gguf(&g)?;
    let mut prompt = crate::tokens_arg(a, "--prompt");
    if let Some(f) = opt(a, "--tokens-file") { prompt = std::fs::read_to_string(f)?.split_whitespace().map(|v| v.parse::<i32>()).collect::<Result<_, _>>()?; }
    if prompt.is_empty() {
        let d: usize = opt(a, "--depth").map(|v| v.parse()).transpose()?.unwrap_or(128).max(1);
        // BOS of the model (128000 for Llama 3) then synthetic ids
        let bos = g.get_u("tokenizer.ggml.bos_token_id").map(|b| b as i32).unwrap_or(128000).min(hp.n_vocab as i32 - 1);
        prompt = std::iter::once(bos).chain((1..d).map(|i| (1000 + (i * 7919) % 30000) as i32)).collect();
    }
    if let Some(l) = opt(a, "--prompt-len") {
        let l: usize = l.parse()?;
        if l == 0 || l > prompt.len() { bail!("--prompt-len {l}: the prompt has {} tokens", prompt.len()); }
        prompt.truncate(l);
    }
    if let Some(t) = prompt.iter().find(|&&t| t < 0 || t as usize >= hp.n_vocab) { bail!("token {t} out of range"); }
    let n: usize = opt(a, "--n").map(|v| v.parse()).transpose()?.unwrap_or(128).max(1);
    let runs: usize = opt(a, "--runs").map(|v| v.parse()).transpose()?.unwrap_or(3).max(1);
    use crate::core::prof;
    let prof_path = prof::path_from(a);
    // (--profile F.json: one more pass of n steps plus 4 warm-up steps after the runs)
    let need = prompt.len() + 2 * n + 2 + if prof_path.is_some() { n + 8 } else { 0 };
    let (h, mut m) = load_for(a, &g, &hp, need + 32)?;
    // --draft FILE|none: also the time of the verify batches, and of a pass of the drafter
    let draft = opt(a, "--draft");
    if let Some(f) = draft { super::muse::spec::setup(&mut m, &h, (f != "none").then_some(f), true, true)?; } // @model muse
    let m = m;
    if let Some(pp) = &prof_path { prof::init(&h, pp, a)?; }
    let mut dec = Decoder::new(&m, &h, !flag(a, "--no-graph"))?;
    dec.warmup(&m, &h)?;
    let seq: Vec<i32> = vec![0; need];
    let (mut pp, mut ev, mut wall) = (vec![], vec![], vec![]);
    let mut cold_s = 0.0;
    let mut first_ids = vec![];
    for r in 0..runs {
        let t0 = std::time::Instant::now();
        let first = prefill(&m, &h, &mut dec, &prompt)?;
        let ps = t0.elapsed().as_secs_f64();
        if r == 0 { cold_s = ps; }
        pp.push(prompt.len() as f64 / ps);
        let mut l = prompt.len() + 1;
        // back to back: the token stays on the device, no host work between the replays
        let ms = h.timed(|| { for i in 0..n { dec.step(&m, &h, &seq[..l + i])?; } Ok(()) })?;
        l += n;
        ev.push(ms as f64 / n as f64);
        let t1 = std::time::Instant::now();
        let mut ids = vec![first];
        for i in 0..n {
            dec.step(&m, &h, &seq[..l + i])?;
            h.stream_sync()?;
            ids.push(m.host_tok());
        }
        wall.push(t1.elapsed().as_secs_f64() * 1e3 / n as f64);
        if r == 0 { first_ids = ids; }
    }
    if prof_path.is_some() {
        // the profiled pass: the prompt again (segments "prefill ub U dD"), then a new decoder captured with the stamps, 4 warm-up
        // steps (discarded) and n back-to-back steps (segment "decode step")
        prof::enable(true);
        prefill(&m, &h, &mut dec, &prompt)?;
        prof::harvest(&h)?;
        let mut l = prompt.len() + 1;
        prof::enable(true);
        let mut dp = Decoder::new(&m, &h, !flag(a, "--no-graph"))?;
        for i in 0..4 { dp.step(&m, &h, &seq[..l + i])?; }
        h.stream_sync()?;
        l += 4;
        prof::discard(&h)?;
        let ms = h.timed(|| { for i in 0..n { dp.step(&m, &h, &seq[..l + i])?; } Ok(()) })?;
        prof::harvest(&h)?;
        if draft.is_some() { super::muse::spec::bench(&m, &h, prompt.len(), true)?; } // @model muse
        prof::enable(false);
        let unprof = median(&mut ev.clone());
        prof::seg_ref("decode step", unprof, "dense decode-bench median GPU-event per token (graph replay back to back), no profiler");
        println!("decode (profiled): {:.3} ms/token GPU-event at depth {} to {} (unprofiled {unprof:.3})", ms as f64 / n as f64, l, l + n);
        dp.destroy(&h)?;
        prof::finish(&h)?;
    }
    if draft.is_some() { super::muse::spec::bench(&m, &h, prompt.len(), false)?; } // @model muse
    m.arena.check(&h)?;
    dec.destroy(&h)?;
    let pp_cold = pp[0];
    let mut warm: Vec<f64> = pp[1..].to_vec();
    let (mp, me, mw) = (median(&mut pp), median(&mut ev), median(&mut wall));
    println!("dense decode-bench: prompt {} tokens, n {n}, {runs} runs, ctx {}", prompt.len(), m.ctx);
    println!("prefill ({}): median {mp:.1} tok/s", if m.pre.is_some() { "batched, stage 2b" } else { "decode steps, stage 2a" });
    println!("decode {n} tokens (graph replay back to back): median {me:.3} ms/token GPU-event -> {:.1} tok/s", 1e3 / me);
    println!("decode {n} tokens (readback per token): median {mw:.3} ms/token wall -> {:.1} tok/s", 1e3 / mw);
    println!("first tokens of run 1: {:?}", &first_ids[..first_ids.len().min(8)]);
    // the lines that tools/perf_gate.py parses (the format of the other decode-bench)
    println!("prefill: {} tokens in {cold_s:.3} s ({pp_cold:.1} tok/s, cold: the first prefill of the process)", prompt.len());
    if !warm.is_empty() { println!("prefill reps: {} warm runs, median {:.1} tok/s", warm.len(), median(&mut warm)); }
    println!("decode {n} tokens after the first (readback per token): {mw:.3} ms/token wall -> {:.1} tok/s", 1e3 / mw);
    println!("generated: {}", first_ids.iter().map(|t| t.to_string()).collect::<Vec<_>>().join(" "));
    Ok(())
}

//! Commands of the dense family (no GPU): `dense-check` (hyper-parameters, tensor map, weight plan) and `dense-chat` (the
//! Llama 3 chat format: prompt text and tokens of request bodies).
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
    use super::chat::{render, today, LlamaChat};
    if path.is_empty() { bail!("usage: xtx dense-chat <gguf> (--body B.json | --cases F.json)"); }
    let tk = crate::core::tok::tokenizer::Tokenizer::from_gguf(&Gguf::open(path)?)?;
    let read = |f: &str| -> Result<serde_json::Value> { Ok(serde_json::from_str(&std::fs::read_to_string(f)?)?) };
    match (opt(a, "--body"), opt(a, "--cases")) {
        (Some(f), _) => {
            let (cs, _) = LlamaChat.chat_setup(&tk, &read(f)?)?;
            println!("{}", cs.prompt.iter().map(|i| i.to_string()).collect::<Vec<_>>().join(" "));
        }
        (None, Some(f)) => {
            let day = today();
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

/// `xtx dense-forward <gguf> [--tokens ids | --tokens-file F] [--last N] [--dump DIR] [--ctx C] [--layout-out FILE]`:
/// without tokens: the engine layout with fake addresses against the plan (no GPU). With tokens: load (upload and upload
/// check), the engine layout with the real addresses, then one eager decode step per token (teacher-forced) with the
/// logits of the last N positions -> DIR/logits.f32 [N, vocab] (tools/kl_compare.py --vocab). The guard zones of all
/// buffers are checked after the first step and at the end.
pub fn forward(a: &[String], path: &str) -> Result<()> {
    use super::model::{kv_check, Bind, DenseModel};
    if path.is_empty() { bail!("usage: xtx dense-forward <gguf> [--tokens ids | --tokens-file F] [--last N] [--dump DIR] [--ctx C] [--layout-out FILE]"); }
    kv_check(a)?;
    let g = Gguf::open(path)?;
    let hp = Hp::from_gguf(&g)?;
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
    let h = crate::core::hip::Hip::new()?;
    let (free, _) = h.mem_info()?;
    let need = plan(&g, &hp)?.total_bytes() + (512 << 20);
    if free < need { bail!("GPU busy: {} MiB free, about {} MiB needed", free >> 20, need >> 20); }
    let m = DenseModel::load(&h, &g, &hp, ctx)?;
    let bases: Vec<usize> = m.w.blocks.iter().map(|b| b.1).collect();
    layout_compare(&g, &hp, &m.plan, &Bind::new(&g, &hp, &m.plan, &bases)?, lay_out, "device addresses")?;
    m.arena.check(&h)?;
    let last: usize = opt(a, "--last").map(|v| v.parse()).transpose()?.unwrap_or(toks.len()).min(toks.len());
    let from = toks.len() - last;
    let mut logits: Vec<Vec<f32>> = vec![];
    let t0 = std::time::Instant::now();
    for (i, &t) in toks.iter().enumerate() {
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
    println!("dense-forward: {} tokens in {:.2} s (eager decode steps), guard zones unchanged", toks.len(), t0.elapsed().as_secs_f64());
    for (i, l) in logits.iter().enumerate() {
        let (b1, v1) = l.iter().enumerate().fold((0, f32::NEG_INFINITY), |acc, (j, &v)| if v > acc.1 { (j, v) } else { acc });
        let z: f64 = l.iter().map(|&v| (v as f64 - v1 as f64).exp()).sum();
        println!("pos {} id {} -> top1 {b1} (p {:.3})", from + i, toks[from + i], 1.0 / z);
    }
    if let Some(d) = opt(a, "--dump") {
        std::fs::create_dir_all(d)?;
        let flat: Vec<f32> = logits.iter().flatten().copied().collect();
        std::fs::write(format!("{d}/logits.f32"), crate::as_bytes(&flat))?;
        println!("wrote {} rows of {} logits to {d}/logits.f32", logits.len(), hp.n_vocab);
    }
    Ok(())
}

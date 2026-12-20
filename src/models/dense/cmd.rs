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

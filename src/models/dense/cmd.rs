//! Commands of the dense family: `dense-check` (hyper-parameters, tensor map, weight plan; no GPU).
use super::hparams::Hp;
use super::weights::{layout_hash, plan};
use crate::core::gguf::Gguf;
use crate::core::rope::theta_scale;
use crate::flag;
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

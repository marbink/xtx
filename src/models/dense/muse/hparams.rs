//! The Muse-Glimmer hyper-parameter variant (llama.cpp src/models/muse-glimmer.cpp): an RMSNorm of the embeddings,
//! QK-norm, a sigmoid gate on the attention output, post-attention and post-FFN norms, 3 window layers then 1 global
//! layer without RoPE, a logit scale and a tanh soft cap.
use super::super::hparams::{Hp, Variant};
use crate::core::gguf::{Gguf, Val};
use anyhow::{bail, Context, Result};

#[derive(Clone, Debug, PartialEq)]
pub struct MuseHp {
    /// logits = logit_scale * (LM head output), then softcap * tanh(logits / softcap) when softcap is set
    pub logit_scale: f32,
    pub softcap: Option<f32>,
    /// eps of the post-attention and post-FFN RMSNorms (the other norms use Hp::eps)
    pub post_norm_eps: f32,
}

/// eps of the Muse-Glimmer post norms (llama.cpp src/models/muse-glimmer.cpp: post_norm_eps = 1e-8f)
pub const MUSE_POST_NORM_EPS: f32 = 1e-8;
/// window pattern of muse-glimmer when the GGUF has no attention.sliding_window_pattern (llama.cpp load_swa_pattern(ml, 4))
pub const MUSE_SWA_PERIOD: usize = 4;

/// The muse-glimmer options (llama_model_muse_glimmer::load_arch_hparams): window and pattern, RoPE only on the window
/// layers (rope_pattern = is_swa; rope.freq_base_swa, when present, must equal rope.freq_base: one base per model here),
/// logit scale (required), soft cap (optional, 0 = none). The LM head is output.weight (required, never tied).
pub fn apply(mut hp: Hp, g: &Gguf) -> Result<Hp> {
    let k = |s: &str| format!("{}.{s}", hp.arch);
    let window = g.get_u(&k("attention.sliding_window")).with_context(|| format!("missing {}", k("attention.sliding_window")))? as usize;
    if window == 0 { bail!("{}: 0", k("attention.sliding_window")); }
    let pk = k("attention.sliding_window_pattern");
    let swa: Vec<bool> = match g.kv.get(&pk) {
        Some(Val::Arr(_)) => {
            let v = g.get_arr_u(&pk).with_context(|| format!("{pk}: not a bool array"))?;
            if v.len() != hp.n_layer { bail!("{pk}: {} values, expected {} (one per layer)", v.len(), hp.n_layer); }
            v.iter().map(|&x| x != 0).collect()
        }
        // llama_hparams::set_swa_pattern(n): layer il has a window when il % n < n - 1 (n = 0 or 1: no window)
        other => {
            let n = match other { Some(_) => g.get_u(&pk).with_context(|| format!("{pk}: not an integer"))? as usize, None => MUSE_SWA_PERIOD };
            (0..hp.n_layer).map(|i| n > 1 && i % n < n - 1).collect()
        }
    };
    if let Some(b) = g.get_f(&k("rope.freq_base_swa")) {
        if b as f32 != hp.rope_base { bail!("rope.freq_base_swa {b} != rope.freq_base {} (one RoPE base per model in this build)", hp.rope_base); }
    }
    for (l, &w) in hp.layers.iter_mut().zip(&swa) { l.window = w.then_some(window); l.rope = w; }
    let logit_scale = g.get_f(&k("logit_scale")).with_context(|| format!("missing {}", k("logit_scale")))? as f32;
    let softcap = g.get_f(&k("final_logit_softcapping")).map(|v| v as f32).filter(|&v| v != 0.0);
    if hp.head_dim != hp.head_dim_v { bail!("head dim of K {} != head dim of V {}", hp.head_dim, hp.head_dim_v); }
    if hp.rope_factors.is_some() { bail!("rope_freqs.weight: not used by muse-glimmer"); }
    hp.tied = false;
    hp.variant = Variant::Muse(MuseHp { logit_scale, softcap, post_norm_eps: MUSE_POST_NORM_EPS });
    Ok(hp)
}

/// the muse-glimmer line of `dense-check` (nothing for the other architectures)
pub fn describe(hp: &Hp) {
    if let Some(m) = hp.muse_hp() {
        let windows = hp.layers.iter().filter(|l| l.window.is_some()).count();
        let global: Vec<usize> = hp.layers.iter().enumerate().filter(|(_, l)| l.window.is_none()).map(|(i, _)| i).collect();
        let w = hp.layers.iter().find_map(|l| l.window).unwrap_or(0);
        println!("  muse-glimmer: window {w} with RoPE on {windows} layers, {} global layers without RoPE {global:?}; embedding RMSNorm, QK-norm, attention gate, post norms (eps {:e}); logit scale {}, soft cap {:?}",
                 global.len(), m.post_norm_eps, m.logit_scale, m.softcap);
    }
}

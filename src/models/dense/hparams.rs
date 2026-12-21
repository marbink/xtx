//! Dense decoder hyper-parameters and the expected tensor map (docs/REFACTOR_PLAN.md sections 10 and 11). One `LayerHp`
//! per layer holds the per-layer options (window attention, RoPE, KV heads per layer); Llama 3 has the same values in every
//! layer. `Variant` holds the graph options of an architecture: `llama` has none; `muse-glimmer` (llama.cpp
//! src/models/muse-glimmer.cpp) has an RMSNorm of the embeddings, QK-norm, a sigmoid gate on the attention output,
//! post-attention and post-FFN norms, 3 window layers then 1 global layer without RoPE, a logit scale and a tanh soft cap.
use crate::core::gguf::{Gguf, QType, Val};
use crate::core::quant::gemv::QUANT_TYPES;
use crate::core::rope::{llama3_freq_factors, Llama3Scaling};
use anyhow::{bail, Context, Result};

/// the GGUF architectures of the dense family
pub const ARCHS: [&str; 2] = ["llama", "muse-glimmer"];

/// options of one layer
#[derive(Clone, Debug, PartialEq)]
pub struct LayerHp {
    pub n_head_kv: usize,
    /// sliding-window attention: the window in tokens (None = global attention). A query at position p sees the keys at
    /// p - window + 1 ..= p (llama.cpp LLAMA_SWA_TYPE_STANDARD: masked when p - k >= window)
    pub window: Option<usize>,
    /// RoPE on Q and K of this layer (false: no position encoding)
    pub rope: bool,
}

/// the graph options of an architecture (everything that is not a per-layer value)
#[derive(Clone, Debug, PartialEq)]
pub enum Variant {
    /// llama: the plain dense decoder
    Llama,
    /// muse-glimmer (eps of the post norms: 1e-8, fixed in llama.cpp's graph)
    Muse(MuseHp),
}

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

#[derive(Clone, Debug, PartialEq)]
pub struct Hp {
    pub arch: String,
    pub n_layer: usize,
    pub n_embd: usize,
    pub n_ff: usize,
    pub n_head: usize,
    /// head dims of K (and Q) and of V
    pub head_dim: usize,
    pub head_dim_v: usize,
    /// rotated dims per head (RoPE type "norm": adjacent pairs)
    pub n_rot: usize,
    pub rope_base: f32,
    /// per rotation pair, from the tensor rope_freqs.weight (None: no factors)
    pub rope_factors: Option<Vec<f32>>,
    pub eps: f32,
    pub n_vocab: usize,
    pub n_ctx_train: usize,
    /// no output.weight: the LM head is token_embd.weight
    pub tied: bool,
    pub layers: Vec<LayerHp>,
    pub variant: Variant,
}

/// the shape without trailing 1s (some GGUF writers store 4 dims for every tensor; llama.cpp ignores the trailing 1s)
pub fn dims(d: &[u64]) -> &[u64] {
    let n = d.iter().rposition(|&x| x != 1).map(|i| i + 1).unwrap_or(1).min(d.len());
    &d[..n]
}

/// per-layer value of a key that is a number or an array with one value per layer (llama.cpp accepts both)
fn per_layer(g: &Gguf, key: &str, n: usize) -> Result<Option<Vec<usize>>> {
    Ok(match g.kv.get(key) {
        None => None,
        Some(Val::Arr(_)) => {
            let v = g.get_arr_u(key).with_context(|| format!("{key}: not an integer array"))?;
            if v.len() != n { bail!("{key}: {} values, expected {n} (one per layer)", v.len()); }
            Some(v.iter().map(|&x| x as usize).collect())
        }
        Some(_) => Some(vec![g.get_u(key).with_context(|| format!("{key}: not an integer"))? as usize; n]),
    })
}

impl Hp {
    pub fn from_gguf(g: &Gguf) -> Result<Self> {
        let arch = g.get_s("general.architecture").unwrap_or("?").to_string();
        if !ARCHS.contains(&arch.as_str()) { bail!("architecture {arch}: not a dense model of this build ({})", ARCHS.join(", ")); }
        let k = |s: &str| format!("{arch}.{s}");
        let u = |s: &str| g.get_u(&k(s)).with_context(|| format!("missing {}", k(s))).map(|v| v as usize);
        let n_layer = u("block_count")?;
        let n_embd = u("embedding_length")?;
        let n_head = u("attention.head_count")?;
        if n_layer == 0 || n_head == 0 || n_embd % n_head != 0 { bail!("bad shape: {n_layer} layers, {n_embd} dims, {n_head} heads"); }
        let head_dim = g.get_u(&k("attention.key_length")).map(|v| v as usize).unwrap_or(n_embd / n_head);
        let head_dim_v = g.get_u(&k("attention.value_length")).map(|v| v as usize).unwrap_or(head_dim);
        let kv = per_layer(g, &k("attention.head_count_kv"), n_layer)?.unwrap_or(vec![n_head; n_layer]);
        let n_vocab = match g.get_u(&k("vocab_size")) {
            Some(v) => v as usize,
            None => g.get_arr_u("tokenizer.ggml.token_type").map(|v| v.len()).context("no vocab_size and no tokenizer.ggml.token_type")?,
        };
        let rope_factors = match g.tensor("rope_freqs.weight") {
            Ok(t) if t.qtype == QType::F32 => Some(g.bytes(t).chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect::<Vec<f32>>()),
            Ok(t) => bail!("rope_freqs.weight: type {:?}, expected F32", t.qtype),
            Err(_) => None,
        };
        let hp = Hp {
            n_layer, n_embd, n_head, head_dim, head_dim_v,
            n_ff: u("feed_forward_length")?,
            n_rot: g.get_u(&k("rope.dimension_count")).map(|v| v as usize).unwrap_or(head_dim),
            rope_base: g.get_f(&k("rope.freq_base")).unwrap_or(10000.0) as f32,
            rope_factors,
            eps: g.get_f(&k("attention.layer_norm_rms_epsilon")).context("missing attention.layer_norm_rms_epsilon")? as f32,
            n_vocab,
            n_ctx_train: u("context_length")?,
            tied: g.tensor("output.weight").is_err(),
            layers: kv.iter().map(|&n_head_kv| LayerHp { n_head_kv, window: None, rope: true }).collect(),
            variant: Variant::Llama,
            arch,
        };
        let hp = if hp.arch == "muse-glimmer" { hp.muse(g)? } else { hp };
        // the checks of llama.cpp's loader that the kernels rely on
        for (i, l) in hp.layers.iter().enumerate() {
            if l.n_head_kv == 0 || hp.n_head % l.n_head_kv != 0 { bail!("layer {i}: {} query heads are not a multiple of {} KV heads", hp.n_head, l.n_head_kv); }
        }
        if hp.n_rot == 0 || hp.n_rot % 2 != 0 || hp.n_rot > hp.head_dim { bail!("rope.dimension_count {} (head dim {})", hp.n_rot, hp.head_dim); }
        if let Some(f) = &hp.rope_factors { if f.len() != hp.n_rot / 2 { bail!("rope_freqs.weight: {} values, expected {}", f.len(), hp.n_rot / 2); } }
        Ok(hp)
    }

    /// The muse-glimmer options (llama_model_muse_glimmer::load_arch_hparams): window and pattern, RoPE only on the window
    /// layers (rope_pattern = is_swa; rope.freq_base_swa, when present, must equal rope.freq_base: one base per model here),
    /// logit scale (required), soft cap (optional, 0 = none). The LM head is output.weight (required, never tied).
    fn muse(mut self, g: &Gguf) -> Result<Self> {
        let k = |s: &str| format!("{}.{s}", self.arch);
        let window = g.get_u(&k("attention.sliding_window")).with_context(|| format!("missing {}", k("attention.sliding_window")))? as usize;
        if window == 0 { bail!("{}: 0", k("attention.sliding_window")); }
        let pk = k("attention.sliding_window_pattern");
        let swa: Vec<bool> = match g.kv.get(&pk) {
            Some(Val::Arr(_)) => {
                let v = g.get_arr_u(&pk).with_context(|| format!("{pk}: not a bool array"))?;
                if v.len() != self.n_layer { bail!("{pk}: {} values, expected {} (one per layer)", v.len(), self.n_layer); }
                v.iter().map(|&x| x != 0).collect()
            }
            // llama_hparams::set_swa_pattern(n): layer il has a window when il % n < n - 1 (n = 0 or 1: no window)
            other => {
                let n = match other { Some(_) => g.get_u(&pk).with_context(|| format!("{pk}: not an integer"))? as usize, None => MUSE_SWA_PERIOD };
                (0..self.n_layer).map(|i| n > 1 && i % n < n - 1).collect()
            }
        };
        if let Some(b) = g.get_f(&k("rope.freq_base_swa")) {
            if b as f32 != self.rope_base { bail!("rope.freq_base_swa {b} != rope.freq_base {} (one RoPE base per model in this build)", self.rope_base); }
        }
        for (l, &w) in self.layers.iter_mut().zip(&swa) { l.window = w.then_some(window); l.rope = w; }
        let logit_scale = g.get_f(&k("logit_scale")).with_context(|| format!("missing {}", k("logit_scale")))? as f32;
        let softcap = g.get_f(&k("final_logit_softcapping")).map(|v| v as f32).filter(|&v| v != 0.0);
        if self.head_dim != self.head_dim_v { bail!("head dim of K {} != head dim of V {}", self.head_dim, self.head_dim_v); }
        if self.rope_factors.is_some() { bail!("rope_freqs.weight: not used by muse-glimmer"); }
        self.tied = false;
        self.variant = Variant::Muse(MuseHp { logit_scale, softcap, post_norm_eps: MUSE_POST_NORM_EPS });
        Ok(self)
    }

    /// the muse-glimmer options (None for llama)
    pub fn muse_hp(&self) -> Option<&MuseHp> { match &self.variant { Variant::Muse(m) => Some(m), Variant::Llama => None } }

    /// the KV heads of all layers when they are the same (None: per-layer counts)
    pub fn n_head_kv(&self) -> Option<usize> {
        let n = self.layers[0].n_head_kv;
        self.layers.iter().all(|l| l.n_head_kv == n).then_some(n)
    }

    /// Expected tensors in plan order: (name, dims as stored in the GGUF, role). Roles: "norm" (F32 vector), "mat"
    /// (a matrix of a GEMV), "rope" (F32 factors). Per layer in the order of the forward pass; muse-glimmer adds the
    /// QK-norm weights and the attention gate after V, the post-attention norm after O and the post-FFN norm after down.
    pub fn expected(&self) -> Vec<(String, Vec<u64>, &'static str)> {
        let (e, ff, v) = (self.n_embd as u64, self.n_ff as u64, self.n_vocab as u64);
        let (q, vd) = ((self.n_head * self.head_dim) as u64, (self.n_head * self.head_dim_v) as u64);
        let muse = self.muse_hp().is_some();
        let mut out = vec![];
        for (i, l) in self.layers.iter().enumerate() {
            let (kd, vkd) = ((l.n_head_kv * self.head_dim) as u64, (l.n_head_kv * self.head_dim_v) as u64);
            let mut add = |n: &str, d: &[u64], r: &'static str| out.push((format!("blk.{i}.{n}.weight"), d.to_vec(), r));
            add("attn_norm", &[e], "norm");
            add("attn_q", &[e, q], "mat");
            add("attn_k", &[e, kd], "mat");
            add("attn_v", &[e, vkd], "mat");
            if muse {
                add("attn_q_norm", &[self.head_dim as u64], "norm");
                add("attn_k_norm", &[self.head_dim as u64], "norm");
                add("attn_gate", &[e, q], "mat");
            }
            add("attn_output", &[vd, e], "mat");
            if muse { add("post_attention_norm", &[e], "norm"); }
            add("ffn_norm", &[e], "norm");
            add("ffn_gate", &[e, ff], "mat");
            add("ffn_up", &[e, ff], "mat");
            add("ffn_down", &[ff, e], "mat");
            if muse { add("post_ffw_norm", &[e], "norm"); }
        }
        out.push(("output_norm.weight".into(), vec![e], "norm"));
        if !self.tied { out.push(("output.weight".into(), vec![e, v], "mat")); }
        out.push(("token_embd.weight".into(), vec![e, v], "mat"));
        if self.rope_factors.is_some() { out.push(("rope_freqs.weight".into(), vec![(self.n_rot / 2) as u64], "rope")); }
        out
    }

    /// The tensor map check: every expected tensor present with its shape and a supported type (F32 for norms and
    /// factors, a type with GEMV kernels for matrices), no unexpected tensor. Returns the problems (empty = loadable).
    pub fn check(&self, g: &Gguf) -> Vec<String> {
        let exp = self.expected();
        let mut bad = vec![];
        for (n, d, role) in &exp {
            match g.tensor(n) {
                Err(_) => bad.push(format!("missing {n}")),
                Ok(t) => {
                    if dims(&t.dims) != d.as_slice() { bad.push(format!("{n}: shape {:?}, expected {d:?}", dims(&t.dims))); }
                    let ok = match *role { "mat" => QUANT_TYPES.contains(&t.qtype), _ => t.qtype == QType::F32 };
                    if !ok { bad.push(format!("{n}: type {:?} not supported for a {role} tensor", t.qtype)); }
                }
            }
        }
        let names: std::collections::HashSet<&str> = exp.iter().map(|(n, _, _)| n.as_str()).collect();
        for t in &g.tensors { if !names.contains(t.name.as_str()) { bad.push(format!("unexpected {}", t.name)); } }
        bad
    }

    /// the RoPE factor kind: "none", "llama3 (factor F)" when the factors equal llama3_freq_factors with llama.cpp's
    /// converter defaults (low 1, high 4, original context 8192) and the factor of the last pair, else "custom"
    pub fn rope_kind(&self) -> String {
        let Some(f) = &self.rope_factors else { return "none".into() };
        let factor = *f.last().unwrap();
        let s = Llama3Scaling { factor, low_freq_factor: 1.0, high_freq_factor: 4.0, original_ctx: 8192.0 };
        let l3 = llama3_freq_factors(self.rope_base, self.n_rot, &s);
        if l3.iter().zip(f).all(|(a, b)| (a - b).abs() <= 2e-6 * b.abs()) { format!("llama3 (factor {factor})") } else { "custom".into() }
    }
}

//! RoPE frequency helpers (host side, no GPU): the angle step of ggml_rope and the llama3 frequency factors.
//!
//! The angle of the rotation pair `i` (dimensions 2i, 2i + 1 for the "norm" type, i and i + n_rot / 2 for "neox") at
//! position `p` is `p * theta_scale^i / freq_factor[i]`, with `theta_scale = base^(-2 / n_rot)` (ggml_rope_ext;
//! freq_factor = 1 without factors). A llama3 model stores its factors as the F32 tensor `rope_freqs.weight`
//! (llama.cpp's converter writes it); `llama3_freq_factors` computes them from the Hugging Face `rope_scaling` values,
//! for a GGUF without that tensor and as a check of the tensor.

/// `base^(-2 / n_rot)`: the ratio of the angles of two neighbouring rotation pairs (ggml_rope theta_scale)
pub fn theta_scale(base: f32, n_rot: usize) -> f32 { base.powf(-2.0 / n_rot as f32) }

/// Hugging Face `rope_scaling` of type llama3: factor, low_freq_factor, high_freq_factor, original_max_position_embeddings
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Llama3Scaling { pub factor: f32, pub low_freq_factor: f32, pub high_freq_factor: f32, pub original_ctx: f32 }

/// One factor per rotation pair (`head_dim / 2` values): 1 for the short wavelengths, `factor` for the long ones and a
/// smooth step between them. The arithmetic is f32, in the order of llama.cpp's converter (conversion/llama.py
/// generate_extra_tensors, torch float32): freq = 1 / base^(2i / dim), wavelen = 2 pi / freq.
pub fn llama3_freq_factors(base: f32, head_dim: usize, s: &Llama3Scaling) -> Vec<f32> {
    let low_wavelen = s.original_ctx / s.low_freq_factor;
    let high_wavelen = s.original_ctx / s.high_freq_factor;
    (0..head_dim / 2).map(|i| {
        let freq = 1.0f32 / base.powf((2 * i) as f32 / head_dim as f32);
        let wavelen = 2.0 * std::f32::consts::PI / freq;
        if wavelen < high_wavelen { 1.0 }
        else if wavelen > low_wavelen { s.factor }
        else {
            let smooth = (s.original_ctx / wavelen - s.low_freq_factor) / (s.high_freq_factor - s.low_freq_factor);
            1.0 / ((1.0 - smooth) / s.factor + smooth)
        }
    }).collect()
}

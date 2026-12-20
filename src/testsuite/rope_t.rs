//! Tier 0: RoPE frequency helpers (core/rope.rs): the llama3 factors against the rope_freqs.weight tensor of
//! Llama-3.2-1B-Instruct (a constant here, and the real tensor when the model GGUF exists), limits, the angle step.
use crate::core::rope::{llama3_freq_factors, theta_scale, Llama3Scaling};

/// llama.cpp's converter defaults (conversion/llama.py)
const HF_DEFAULT: Llama3Scaling = Llama3Scaling { factor: 8.0, low_freq_factor: 1.0, high_freq_factor: 4.0, original_ctx: 8192.0 };
/// Llama 3.2: factor 32
const LLAMA32: Llama3Scaling = Llama3Scaling { factor: 32.0, ..HF_DEFAULT };

/// rope_freqs.weight of Llama-3.2-1B-Instruct (GGUF, written by llama.cpp's converter from rope_theta 500000 and head dim 64)
const LLAMA32_1B: [f32; 32] = [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.6513293, 3.2922628, 9.666731,
                               32.0, 32.0, 32.0, 32.0, 32.0, 32.0, 32.0, 32.0, 32.0, 32.0, 32.0, 32.0, 32.0, 32.0];

fn close(a: &[f32], b: &[f32]) -> Result<(), String> {
    if a.len() != b.len() { return Err(format!("length {} vs {}", a.len(), b.len())); }
    for (i, (&x, &y)) in a.iter().zip(b).enumerate() { if (x - y).abs() > 2e-6 * y.abs() { return Err(format!("pair {i}: {x} vs {y}")); } }
    Ok(())
}

#[test]
fn llama3_factors_match_the_gguf_tensor() {
    let f = llama3_freq_factors(500000.0, 64, &LLAMA32);
    close(&f, &LLAMA32_1B).unwrap();
    // the three smooth-step values are monotonic and inside (1, factor)
    assert!(f[15] > 1.0 && f[15] < f[16] && f[16] < f[17] && f[17] < 32.0);
}

#[test]
fn llama3_factors_of_the_real_gguf() {
    let Some(p) = super::tok_t::dense_model_path() else { return };
    let g = crate::core::gguf::Gguf::open(&p).unwrap();
    let t = g.tensor("rope_freqs.weight").unwrap();
    let want: Vec<f32> = g.bytes(t).chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
    close(&want, &LLAMA32_1B).unwrap();
    close(&llama3_freq_factors(g.get_f("llama.rope.freq_base").unwrap() as f32, 64, &LLAMA32), &want).unwrap();
}

#[test]
fn llama3_factors_limits() {
    // factor 1: no scaling at any wavelength
    let one = llama3_freq_factors(500000.0, 128, &Llama3Scaling { factor: 1.0, ..HF_DEFAULT });
    assert!(one.iter().all(|&x| (x - 1.0).abs() < 1e-6));
    // non-decreasing in the pair index (the wavelength grows with i)
    let f = llama3_freq_factors(10000.0, 128, &HF_DEFAULT);
    assert!(f.windows(2).all(|w| w[0] <= w[1]));
    assert_eq!(f[0], 1.0);
    assert_eq!(*f.last().unwrap(), 8.0);
}

#[test]
fn theta_scale_is_the_pair_ratio() {
    let t = theta_scale(500000.0, 64);
    assert!((t.powi(32) - 1.0 / 500000.0).abs() < 1e-9);
    assert!((theta_scale(10000.0, 128) - 10000f32.powf(-1.0 / 64.0)).abs() < 1e-7);
}

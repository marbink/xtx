//! Tier 0: RoPE frequency helpers (core/rope.rs): the llama3 scaling factors against a rope_freqs.weight tensor written by
//! llama.cpp's converter (a constant here; the real tensor: src/testsuite/llama32/), limits, the angle step.
use crate::core::rope::{llama3_freq_factors, theta_scale, Llama3Scaling};

/// llama.cpp's converter defaults (conversion/llama.py)
const HF_DEFAULT: Llama3Scaling = Llama3Scaling { factor: 8.0, low_freq_factor: 1.0, high_freq_factor: 4.0, original_ctx: 8192.0 };
/// factor 32 (the scaling of the converter constant below)
pub const SCALE_F32: Llama3Scaling = Llama3Scaling { factor: 32.0, ..HF_DEFAULT };

/// a rope_freqs.weight tensor written by llama.cpp's converter (rope_theta 500000, head dim 64, factor 32)
pub const FACTORS_500K_D64: [f32; 32] = [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.6513293, 3.2922628, 9.666731,
                               32.0, 32.0, 32.0, 32.0, 32.0, 32.0, 32.0, 32.0, 32.0, 32.0, 32.0, 32.0, 32.0, 32.0];

pub fn close(a: &[f32], b: &[f32]) -> Result<(), String> {
    if a.len() != b.len() { return Err(format!("length {} vs {}", a.len(), b.len())); }
    for (i, (&x, &y)) in a.iter().zip(b).enumerate() { if (x - y).abs() > 2e-6 * y.abs() { return Err(format!("pair {i}: {x} vs {y}")); } }
    Ok(())
}

#[test]
fn llama3_factors_match_the_gguf_tensor() {
    let f = llama3_freq_factors(500000.0, 64, &SCALE_F32);
    close(&f, &FACTORS_500K_D64).unwrap();
    // the three smooth-step values are monotonic and inside (1, factor)
    assert!(f[15] > 1.0 && f[15] < f[16] && f[16] < f[17] && f[17] < 32.0);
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

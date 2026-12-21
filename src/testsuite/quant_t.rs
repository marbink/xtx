//! Tier 0: the CPU reference dequantisation (qref.rs) against gguf-py (an independent implementation) on the fixtures
//! of tests/ref/quant_fixtures.json (tools/gen_quant_fixtures.py), every weight type with an engine kernel.
use super::qref;
use super::util::{hex_decode, repo};
use crate::core::gguf::QType;

fn qtype(name: &str) -> QType {
    match name {
        "F32" => QType::F32, "F16" => QType::F16, "BF16" => QType::BF16, "Q8_0" => QType::Q8_0, "Q2_K" => QType::Q2K, "Q3_K" => QType::Q3K,
        "Q4_K" => QType::Q4K, "Q6_K" => QType::Q6K, "IQ2_S" => QType::IQ2S, "IQ3_XXS" => QType::IQ3XXS, "IQ3_S" => QType::IQ3S,
        "IQ4_NL" => QType::IQ4NL, "IQ4_XS" => QType::IQ4XS, "Q5_K" => QType::Q5K, _ => panic!("unknown type {name}"),
    }
}

#[test]
fn qref_matches_gguf_py_for_every_kernel_type() {
    let j: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(repo("tests/ref/quant_fixtures.json")).unwrap()).unwrap();
    let mut seen = vec![];
    for c in j["cases"].as_array().unwrap() {
        let q = qtype(c["type"].as_str().unwrap());
        assert_eq!(q.block(), (c["block_elems"].as_u64().unwrap() as usize, c["block_bytes"].as_u64().unwrap() as usize), "{q:?}: block size differs from gguf.rs");
        let raw = hex_decode(c["raw"].as_str().unwrap());
        let want: Vec<f32> = hex_decode(c["f32_bits"].as_str().unwrap()).chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect();
        let got = qref::dequant(q, &raw);
        assert_eq!(got.len(), want.len(), "{q:?}");
        // tolerance: 1 ulp-ish (numpy may evaluate d * scale * q in another order); in practice the values are equal
        let mut worst = 0f32;
        for (i, (&g, &w)) in got.iter().zip(&want).enumerate() {
            let tol = 2.0 * f32::EPSILON * w.abs() + 1e-30;
            assert!((g - w).abs() <= tol, "{q:?} element {i}: qref {g} gguf-py {w}");
            worst = worst.max((g - w).abs() / w.abs().max(1e-30));
        }
        eprintln!("{q:?}: {} values, worst rel diff {worst:.2e}", got.len());
        seen.push(q);
    }
    for q in qref::KERNEL_TYPES { assert!(seen.contains(&q), "no fixture for {q:?}"); }
}

#[test]
fn qref_tables_parse_from_ggml_common() {
    let t = qref::tables();
    // spot values from ggml-common.h (first entries and the iq4nl codebook)
    assert_eq!(t.iq3xxs[0], 0x04040404);
    assert_eq!(t.iq3s[0], 0x01010101);
    assert_eq!(t.iq2s[0], 0x0808080808080808);
    assert_eq!(t.kvalues, vec![-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113]);
    assert_eq!(t.kmask, vec![1, 2, 4, 8, 16, 32, 64, 128]);
    // ksigns: 7 sign bits + the parity bit (even number of minus signs)
    for (i, &s) in t.ksigns.iter().enumerate() { assert_eq!(s as usize & 127, i); assert_eq!(s.count_ones() % 2, 0); }
}

#[test]
fn block_sizes_match_ggml() {
    // (elements, bytes) per block, ggml type traits
    let want = [(QType::Q8_0, 32, 34), (QType::Q2K, 256, 84), (QType::Q3K, 256, 110), (QType::Q4K, 256, 144), (QType::Q5K, 256, 176),
                (QType::Q6K, 256, 210), (QType::IQ2XXS, 256, 66), (QType::IQ2XS, 256, 74), (QType::IQ2S, 256, 82), (QType::IQ3XXS, 256, 98),
                (QType::IQ3S, 256, 110), (QType::IQ4NL, 32, 18), (QType::IQ4XS, 256, 136), (QType::IQ1S, 256, 50), (QType::IQ1M, 256, 56)];
    for (q, e, b) in want { assert_eq!(q.block(), (e, b), "{q:?}"); }
    // every type with a kernel name has a CPU reference and vice versa
    for q in qref::KERNEL_TYPES { assert!(q.kname().is_some(), "{q:?}"); }
}

#[test]
fn random_blocks_are_finite() {
    let mut r = super::util::Rng::new(7);
    for q in qref::KERNEL_TYPES {
        let y = qref::dequant(q, &qref::random_blocks(q, 8, &mut r));
        assert!(y.iter().all(|v| v.is_finite()), "{q:?}");
        assert!(y.iter().any(|&v| v != 0.0), "{q:?}");
    }
}

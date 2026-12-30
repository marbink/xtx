//! Straightforward CPU reference dequantisation for every weight type that has an engine kernel (a direct port of
//! ggml's dequantize_row_* in ggml-quants.c, written for clarity, not speed). The lookup tables are parsed at run time
//! from vendor/ggml-common.h, the same file the HIP kernels include, so no table is copied by hand.
//! Checked against gguf-py (tests/ref/quant_fixtures.json) in quant_t.rs; used as the reference of the GPU tests.
use super::util::{bf16_to_f32, f16_to_f32};
use crate::core::gguf::QType;
use std::sync::OnceLock;

pub struct Tables { pub iq2s: Vec<u64>, pub iq3xxs: Vec<u32>, pub iq3s: Vec<u32>, pub ksigns: Vec<u8>, pub kmask: Vec<u8>, pub kvalues: Vec<i8> }

fn parse_table(src: &str, name: &str) -> Vec<i64> {
    let start = src.find(&format!(", {name}, ")).unwrap_or_else(|| panic!("table {name} not in ggml-common.h"));
    let body = &src[start..];
    let open = body.find(")\n").unwrap() + 2;
    let end = body.find("GGML_TABLE_END").unwrap();
    body[open..end].split(|c: char| c == ',' || c.is_whitespace()).filter(|t| !t.is_empty()).map(|t| {
        if let Some(h) = t.strip_prefix("0x") { u64::from_str_radix(h, 16).unwrap() as i64 } else { t.parse::<i64>().unwrap() }
    }).collect()
}

pub fn tables() -> &'static Tables {
    static T: OnceLock<Tables> = OnceLock::new();
    T.get_or_init(|| {
        let src = include_str!("../../vendor/ggml-common.h");
        let t = Tables {
            iq2s: parse_table(src, "iq2s_grid").into_iter().map(|v| v as u64).collect(),
            iq3xxs: parse_table(src, "iq3xxs_grid").into_iter().map(|v| v as u32).collect(),
            iq3s: parse_table(src, "iq3s_grid").into_iter().map(|v| v as u32).collect(),
            ksigns: parse_table(src, "ksigns_iq2xs").into_iter().map(|v| v as u8).collect(),
            kmask: parse_table(src, "kmask_iq2xs").into_iter().map(|v| v as u8).collect(),
            kvalues: parse_table(src, "kvalues_iq4nl").into_iter().map(|v| v as i8).collect(),
        };
        assert_eq!((t.iq2s.len(), t.iq3xxs.len(), t.iq3s.len(), t.ksigns.len(), t.kmask.len(), t.kvalues.len()), (1024, 256, 512, 128, 8, 16));
        t
    })
}

fn h(b: &[u8], o: usize) -> f32 { f16_to_f32(u16::from_le_bytes([b[o], b[o + 1]])) }

/// dequantise whole blocks of `q` (data.len() a multiple of the block size) to f32
pub fn dequant(q: QType, data: &[u8]) -> Vec<f32> {
    let (be, bb) = q.block();
    assert_eq!(data.len() % bb, 0, "{q:?}: {} bytes is not a whole number of blocks", data.len());
    let mut y = Vec::with_capacity(data.len() / bb * be);
    for b in data.chunks_exact(bb) { block(q, b, &mut y); }
    y
}

fn block(q: QType, b: &[u8], y: &mut Vec<f32>) {
    let t = tables();
    match q {
        QType::F32 => y.push(f32::from_le_bytes(b.try_into().unwrap())),
        QType::F16 => y.push(h(b, 0)),
        QType::BF16 => y.push(bf16_to_f32(u16::from_le_bytes([b[0], b[1]]))),
        QType::Q8_0 => { let d = h(b, 0); for j in 0..32 { y.push(d * (b[2 + j] as i8) as f32); } }
        QType::IQ4NL => {
            let d = h(b, 0);
            let qs = &b[2..18];
            let mut o = [0f32; 32];
            for j in 0..16 { o[j] = d * t.kvalues[(qs[j] & 0xf) as usize] as f32; o[j + 16] = d * t.kvalues[(qs[j] >> 4) as usize] as f32; }
            y.extend_from_slice(&o);
        }
        QType::Q2K => {
            let (scales, qs, d, dmin) = (&b[0..16], &b[16..80], h(b, 80), h(b, 82));
            let mut is = 0;
            for n in 0..2 {
                let q = &qs[32 * n..];
                let mut shift = 0;
                for _ in 0..4 {
                    for half in 0..2 {
                        let sc = scales[is]; is += 1;
                        let (dl, ml) = (d * (sc & 0xf) as f32, dmin * (sc >> 4) as f32);
                        for l in 0..16 { y.push(dl * ((q[l + 16 * half] >> shift) & 3) as f32 - ml); }
                    }
                    shift += 2;
                }
            }
        }
        QType::Q3K => {
            let (hm, qs, sc_raw, d) = (&b[0..32], &b[32..96], &b[96..108], h(b, 108));
            let mut aux = [0u32; 4];
            for i in 0..3 { aux[i] = u32::from_le_bytes(sc_raw[4 * i..4 * i + 4].try_into().unwrap()); }
            let (km1, km2) = (0x0303_0303u32, 0x0f0f_0f0fu32);
            let tmp = aux[2];
            aux[2] = ((aux[0] >> 4) & km2) | (((tmp >> 4) & km1) << 4);
            aux[3] = ((aux[1] >> 4) & km2) | (((tmp >> 6) & km1) << 4);
            aux[0] = (aux[0] & km2) | ((tmp & km1) << 4);
            aux[1] = (aux[1] & km2) | (((tmp >> 2) & km1) << 4);
            let scales: Vec<i8> = aux.iter().flat_map(|a| a.to_le_bytes()).map(|x| x as i8).collect();
            let (mut is, mut m) = (0, 1u8);
            for n in 0..2 {
                let q = &qs[32 * n..];
                let mut shift = 0;
                for _ in 0..4 {
                    for half in 0..2 {
                        let dl = d * (scales[is] as i32 - 32) as f32; is += 1;
                        for l in 0..16 {
                            let i = l + 16 * half;
                            y.push(dl * (((q[i] >> shift) & 3) as i32 - if hm[i] & m != 0 { 0 } else { 4 }) as f32);
                        }
                    }
                    shift += 2; m <<= 1;
                }
            }
        }
        QType::Q4K => {
            let (d, dmin, sc, qs) = (h(b, 0), h(b, 2), &b[4..16], &b[16..144]);
            let get = |j: usize| -> (u8, u8) {
                if j < 4 { (sc[j] & 63, sc[j + 4] & 63) } else { ((sc[j + 4] & 0xf) | ((sc[j - 4] >> 6) << 4), (sc[j + 4] >> 4) | ((sc[j] >> 6) << 4)) }
            };
            for j in 0..4 {
                let q = &qs[32 * j..32 * j + 32];
                let (s1, m1) = get(2 * j); let (s2, m2) = get(2 * j + 1);
                let (d1, mm1, d2, mm2) = (d * s1 as f32, dmin * m1 as f32, d * s2 as f32, dmin * m2 as f32);
                for l in 0..32 { y.push(d1 * (q[l] & 0xf) as f32 - mm1); }
                for l in 0..32 { y.push(d2 * (q[l] >> 4) as f32 - mm2); }
            }
        }
        QType::Q5K => {
            // ggml dequantize_row_q5_K: as Q4_K, plus bit (2 j) / (2 j + 1) of qh[l] as bit 4 of the value
            let (d, dmin, sc, qh, qs) = (h(b, 0), h(b, 2), &b[4..16], &b[16..48], &b[48..176]);
            let get = |j: usize| -> (u8, u8) {
                if j < 4 { (sc[j] & 63, sc[j + 4] & 63) } else { ((sc[j + 4] & 0xf) | ((sc[j - 4] >> 6) << 4), (sc[j + 4] >> 4) | ((sc[j] >> 6) << 4)) }
            };
            for j in 0..4 {
                let q = &qs[32 * j..32 * j + 32];
                let (s1, m1) = get(2 * j); let (s2, m2) = get(2 * j + 1);
                let (d1, mm1, d2, mm2) = (d * s1 as f32, dmin * m1 as f32, d * s2 as f32, dmin * m2 as f32);
                for l in 0..32 { y.push(d1 * ((q[l] & 0xf) + 16 * ((qh[l] >> (2 * j)) & 1)) as f32 - mm1); }
                for l in 0..32 { y.push(d2 * ((q[l] >> 4) + 16 * ((qh[l] >> (2 * j + 1)) & 1)) as f32 - mm2); }
            }
        }
        QType::Q6K => {
            let (ql, qh, sc, d) = (&b[0..128], &b[128..192], &b[192..208], h(b, 208));
            for n in 0..2 {
                let (ql, qh, sc) = (&ql[64 * n..], &qh[32 * n..], &sc[8 * n..]);
                let mut o = [0f32; 128];
                for l in 0..32 {
                    let is = l / 16;
                    let q1 = ((ql[l] & 0xf) | ((qh[l] & 3) << 4)) as i32 - 32;
                    let q2 = ((ql[l + 32] & 0xf) | (((qh[l] >> 2) & 3) << 4)) as i32 - 32;
                    let q3 = ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) as i32 - 32;
                    let q4 = ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) as i32 - 32;
                    o[l] = d * (sc[is] as i8) as f32 * q1 as f32;
                    o[l + 32] = d * (sc[is + 2] as i8) as f32 * q2 as f32;
                    o[l + 64] = d * (sc[is + 4] as i8) as f32 * q3 as f32;
                    o[l + 96] = d * (sc[is + 6] as i8) as f32 * q4 as f32;
                }
                y.extend_from_slice(&o);
            }
        }
        QType::IQ2S => {
            let d = h(b, 0);
            let (qs, qh, scales) = (&b[2..66], &b[66..74], &b[74..82]);
            let signs = &qs[32..];
            for ib in 0..8 {
                let db = [d * (0.5 + (scales[ib] & 0xf) as f32) * 0.25, d * (0.5 + (scales[ib] >> 4) as f32) * 0.25];
                for l in 0..4 {
                    let dl = db[l / 2];
                    let gi = qs[4 * ib + l] as usize | (((qh[ib] as usize) << (8 - 2 * l)) & 0x300);
                    let g = t.iq2s[gi].to_le_bytes();
                    let s = signs[4 * ib + l];
                    for j in 0..8 { y.push(dl * g[j] as f32 * if s & t.kmask[j] != 0 { -1.0 } else { 1.0 }); }
                }
            }
        }
        QType::IQ3XXS => {
            let d = h(b, 0);
            let qs = &b[2..66];
            let ss = &b[66..98];
            for ib in 0..8 {
                let aux = u32::from_le_bytes(ss[4 * ib..4 * ib + 4].try_into().unwrap());
                let db = d * (0.5 + (aux >> 28) as f32) * 0.5;
                for l in 0..4 {
                    let signs = t.ksigns[((aux >> (7 * l)) & 127) as usize];
                    let g1 = t.iq3xxs[qs[8 * ib + 2 * l] as usize].to_le_bytes();
                    let g2 = t.iq3xxs[qs[8 * ib + 2 * l + 1] as usize].to_le_bytes();
                    let sg = |j: usize| if signs & t.kmask[j] != 0 { -1.0f32 } else { 1.0 };
                    let mut o = [0f32; 8];
                    for j in 0..4 { o[j] = db * g1[j] as f32 * sg(j); o[j + 4] = db * g2[j] as f32 * sg(j + 4); }
                    y.extend_from_slice(&o);
                }
            }
        }
        QType::IQ3S => {
            let d = h(b, 0);
            let (qs, qh, signs, scales) = (&b[2..66], &b[66..74], &b[74..106], &b[106..110]);
            for ib2 in 0..4 {
                let db = [d * (1 + 2 * (scales[ib2] & 0xf) as i32) as f32, d * (1 + 2 * (scales[ib2] >> 4) as i32) as f32];
                for half in 0..2 {
                    let ib = 2 * ib2 + half;
                    let (q, s, hb) = (&qs[8 * ib..], &signs[4 * ib..], qh[ib] as usize);
                    for l in 0..4 {
                        let g1 = t.iq3s[q[2 * l] as usize | ((hb << (8 - 2 * l)) & 256)].to_le_bytes();
                        let g2 = t.iq3s[q[2 * l + 1] as usize | ((hb << (7 - 2 * l)) & 256)].to_le_bytes();
                        let sg = |j: usize| if s[l] & t.kmask[j] != 0 { -1.0f32 } else { 1.0 };
                        let mut o = [0f32; 8];
                        for j in 0..4 { o[j] = db[half] * g1[j] as f32 * sg(j); o[j + 4] = db[half] * g2[j] as f32 * sg(j + 4); }
                        y.extend_from_slice(&o);
                    }
                }
            }
        }
        QType::IQ4XS => {
            let d = h(b, 0);
            let sh = u16::from_le_bytes([b[2], b[3]]);
            let (sl, qs) = (&b[4..8], &b[8..136]);
            for ib in 0..8 {
                let ls = ((sl[ib / 2] >> (4 * (ib % 2))) & 0xf) as i32 | ((((sh >> (2 * ib)) & 3) as i32) << 4);
                let dl = d * (ls - 32) as f32;
                let q = &qs[16 * ib..];
                let mut o = [0f32; 32];
                for j in 0..16 { o[j] = dl * t.kvalues[(q[j] & 0xf) as usize] as f32; o[j + 16] = dl * t.kvalues[(q[j] >> 4) as usize] as f32; }
                y.extend_from_slice(&o);
            }
        }
        _ => panic!("qref: no reference for {q:?}"),
    }
}

/// types with an engine dequant kernel (QKernels::load: QUANT_TYPES + FLOAT_TYPES)
pub const KERNEL_TYPES: [QType; 14] = [QType::F32, QType::F16, QType::BF16, QType::Q8_0, QType::Q2K, QType::Q3K, QType::Q4K, QType::Q6K,
                                       QType::IQ2S, QType::IQ3XXS, QType::IQ3S, QType::IQ4NL, QType::IQ4XS, QType::Q5K];
/// types present in the Qwen4-35B-A3B UD-IQ3_XXS GGUF (xtx info)
pub const MODEL_TYPES: [QType; 11] = [QType::F32, QType::F16, QType::BF16, QType::Q8_0, QType::Q4K, QType::Q5K, QType::Q6K, QType::IQ3XXS, QType::IQ3S, QType::IQ4NL, QType::IQ4XS];

/// offsets of the f16 scale fields in a block (random blocks get finite scales there)
pub fn f16_fields(q: QType) -> &'static [usize] {
    match q {
        QType::Q4K | QType::Q5K => &[0, 2],
        QType::Q8_0 | QType::IQ2S | QType::IQ3XXS | QType::IQ3S | QType::IQ4NL | QType::IQ4XS => &[0],
        QType::Q2K => &[80, 82], QType::Q3K => &[108], QType::Q6K => &[208],
        _ => &[],
    }
}

/// `nblocks` random but valid blocks (finite scales of moderate size; every other byte random)
pub fn random_blocks(q: QType, nblocks: usize, r: &mut super::util::Rng) -> Vec<u8> {
    let (_, bb) = q.block();
    match q {
        QType::F32 => (0..nblocks).flat_map(|_| r.f32().to_le_bytes()).collect(),
        QType::F16 => (0..nblocks).flat_map(|_| super::util::f32_to_f16(r.f32()).to_le_bytes()).collect(),
        QType::BF16 => (0..nblocks).flat_map(|_| ((r.f32().to_bits() >> 16) as u16).to_le_bytes()).collect(),
        _ => {
            let mut v = r.bytes(nblocks * bb);
            for blk in v.chunks_exact_mut(bb) {
                for &o in f16_fields(q) {
                    // scales ~ 2^-8 .. 2^-4: dequantised weights of the size of real ones
                    let s = super::util::f32_to_f16(r.f32() * 2f32.powi(-4 - r.below(5) as i32));
                    blk[o..o + 2].copy_from_slice(&s.to_le_bytes());
                }
            }
            v
        }
    }
}

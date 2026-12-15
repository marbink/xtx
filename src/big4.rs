//! Big-4 RDNA3 (`gfx1100`) optimization suite for Qwen4-35B-A3B:
//!   - Block 1 (`XTX_Q4_HC_F16`):      FP16 Hyper-Connection residual stream `R` in prefill
//!   - Block 2 (`XTX_Q4_REPACK`):      Load-time Wave32/WMMA-native weight repacking (SoA 32xQK micro-tiles, 0 MB extra VRAM)
//!   - Block 3 (`XTX_Q4_MOE_PERSIST`): Adaptive multi-BM (128/64/32) LPT persistent work-stealing MoE WMMA
//!   - Block 4 (`XTX_Q4_MEGA`):        96-CU persistent decode megakernel with monotonic generation barriers

use crate::gguf::QType;
use crate::hip::{Args, Hip, Kernel, Module};
use anyhow::{bail, Context, Result};
use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::OnceLock;

/// Block 1 switch (default on, `0` = off): store prefill Hyper-Connection residual stream `pb.r` in `_Float16` (33.55 MB instead of 67.1 MB).
pub fn hc_f16_on() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| std::env::var("XTX_Q4_HC_F16").map(|v| v != "0").unwrap_or(true))
}

/// Block 2 switch: load-time Wave32/WMMA-native weight repacking (bitmask or "all"/"dense"/"moe"):
///   bit 0 (1):  Q8_0
///   bit 1 (2):  Q6_K
///   bit 2 (4):  IQ3_XXS
///   bit 3 (8):  IQ3_S
///   bit 4 (16): IQ4_XS
///   bit 5 (32): Q4_K
///   "prefill" / "pf": repack Q8_0 + Q6_K dense matrices into a separate prefill-only buffer (`rp_off`), leaving
///   raw decode weights untouched so decode stays 100% on `QKernels` (`gemv_moe_shared_act` / `mega`).
pub fn repack_prefill_only() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| matches!(std::env::var("XTX_Q4_REPACK").unwrap_or_default().trim(), "prefill" | "pf"))
}

pub fn repack_mask() -> u32 {
    static V: OnceLock<u32> = OnceLock::new();
    *V.get_or_init(|| match std::env::var("XTX_Q4_REPACK").unwrap_or_default().trim() {
        "" | "0" => 0,
        "all" | "1" => 63,
        "dense" | "prefill" | "pf" => 3,
        "moe" => 60,
        v => v.parse::<u32>().unwrap_or(0) & 63,
    })
}

pub fn qtype_bit(q: QType) -> u32 {
    match q {
        QType::Q8_0 => 1,
        QType::Q6K => 2,
        QType::IQ3XXS => 4,
        QType::IQ3S => 8,
        QType::IQ4XS => 16,
        QType::Q4K => 32,
        _ => 0,
    }
}

pub fn qtype_id(q: QType) -> Option<i32> {
    match q {
        QType::Q8_0 => Some(0),
        QType::Q6K => Some(1),
        QType::IQ3XXS => Some(2),
        QType::IQ3S => Some(3),
        QType::IQ4XS => Some(4),
        QType::Q4K => Some(5),
        _ => None,
    }
}

pub fn repack_enabled_for(q: QType) -> bool {
    repack_mask() & qtype_bit(q) != 0
}

/// Block 3 switch (default on, `0` = off): adaptive 2-bucket (128/64) LPT persistent work-stealing MoE WMMA in prefill.
pub fn moe_persist_on() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| std::env::var("XTX_Q4_MOE_PERSIST").map(|v| v != "0").unwrap_or(true))
}

/// Persistent workgroup count for Block 3 (default 192 = 2x 96 CUs for BM=128/64, 288 = 3x 96 CUs for BM=32).
pub fn moe_persist_wgs(bm: u32) -> u32 {
    static V: OnceLock<Option<u32>> = OnceLock::new();
    if let Some(n) = *V.get_or_init(|| std::env::var("XTX_Q4_MOE_WGS").ok().and_then(|v| v.parse().ok())) {
        return n.clamp(32, 768);
    }
    if bm == 32 { 288 } else { 192 }
}

/// Block 4 switch: 96-CU persistent decode megakernel:
///   0 = off (default)
///   1 = 1 persistent launch per GDN layer
///   2 = multi-layer persistent launch across consecutive GDN layers (up to 3 layers per launch!)
pub fn mega_mode() -> u32 {
    static V: OnceLock<u32> = OnceLock::new();
    *V.get_or_init(|| std::env::var("XTX_Q4_MEGA").ok().and_then(|v| v.parse().ok()).unwrap_or(0))
}

/// Workgroup count for Block 4 persistent megakernel (`XTX_Q4_MEGA_WGS`, default 192 = 2 WGs/CU, clamped to 96..=384).
pub fn mega_wgs() -> u32 {
    static V: OnceLock<u32> = OnceLock::new();
    *V.get_or_init(|| std::env::var("XTX_Q4_MEGA_WGS").ok().and_then(|v| v.parse().ok()).unwrap_or(192).clamp(96, 384))
}

/// WMMA FP16 prefill indexer score (`XTX_Q4_IDX_WMMA`, default 1 = on):
///   0 = off (legacy VALU q4b_idx_score5), 1 = 1-pass FP16 WMMA (default, 1.985x faster, bit-identical), 2 = 2-pass (q_hi + q_lo) WMMA.
pub fn idx_wmma_mode() -> u32 {
    static V: OnceLock<u32> = OnceLock::new();
    *V.get_or_init(|| std::env::var("XTX_Q4_IDX_WMMA").ok().and_then(|v| v.parse::<u32>().ok()).unwrap_or(1).min(2))
}

/// Fused sparse prefill attention (`XTX_Q4_FDXFUSE`, default 1 = on): single-pass 1-token/WG (no po/pml, no attn_merge_bs; `0` = legacy).
pub fn fdxfuse_on() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| std::env::var("XTX_Q4_FDXFUSE").map(|v| v != "0").unwrap_or(true))
}

/// Balanced 8-token/WG FP16 GDN pre-conv + L2-norm (`XTX_Q4_GDN_PRE8H`, default 1 = on; `0` = legacy `gdn_pre_b_h`).
pub fn gdn_pre8h_on() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| std::env::var("XTX_Q4_GDN_PRE8H").map(|v| v != "0").unwrap_or(true))
}

/// LPT descending-size tile ordering in persistent MoE scan (`XTX_Q4_MOE_LPT`, default 1 = on; `0` = `moe_scan_adapt`).
pub fn moe_lpt_on() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| std::env::var("XTX_Q4_MOE_LPT").map(|v| v != "0").unwrap_or(true))
}

/// Persistent MoE split threshold (`XTX_Q4_MOE_SPLIT`, default 64): remainder > split_th goes to BM=128, else BM=64.
pub fn moe_split_th() -> i32 {
    static V: OnceLock<i32> = OnceLock::new();
    *V.get_or_init(|| std::env::var("XTX_Q4_MOE_SPLIT").ok().and_then(|v| v.parse::<i32>().ok()).unwrap_or(64).clamp(64, 127))
}

// ============================================================================
// Block 2: Multi-threaded Host Weight Repacker -> (32 rows x QK) SoA micro-tiles
// ============================================================================

fn repack_expert_slice(q: QType, nrows: usize, k: usize, src: &[u8], dst: &mut [u8]) {
    let (qk, bsz) = q.block();
    let nkb = k / qk;
    let row_bytes = nkb * bsz;
    let tile_bytes = 32 * bsz;
    let ntiles = nrows / 32;
    for tn in 0..ntiles {
        for kb in 0..nkb {
            let td = &mut dst[(tn * nkb + kb) * tile_bytes..(tn * nkb + kb + 1) * tile_bytes];
            match q {
                QType::Q8_0 => {
                    for r in 0..32 {
                        let b = &src[(tn * 32 + r) * row_bytes + kb * 34..];
                        td[2 * r..2 * r + 2].copy_from_slice(&b[0..2]);
                        td[64 + 16 * r..64 + 16 * r + 16].copy_from_slice(&b[2..18]);
                        td[576 + 16 * r..576 + 16 * r + 16].copy_from_slice(&b[18..34]);
                    }
                }
                QType::Q6K => {
                    for r in 0..32 {
                        let b = &src[(tn * 32 + r) * row_bytes + kb * 210..];
                        td[2 * r..2 * r + 2].copy_from_slice(&b[208..210]);
                        for c in 0..8 {
                            let ip = c / 4;
                            let kk = c % 4;
                            let ls = if kk & 2 != 0 { 4 } else { 0 };
                            let hs = 2 * kk;
                            td[64 + 64 * c + 2 * r] = b[192 + 8 * ip + 2 * kk];
                            td[64 + 64 * c + 2 * r + 1] = b[192 + 8 * ip + 2 * kk + 1];
                            let mut lo4 = [0u8; 32];
                            let mut hi2 = [0u8; 32];
                            for e in 0..32 {
                                lo4[e] = (b[64 * ip + 32 * (kk & 1) + e] >> ls) & 0xF;
                                hi2[e] = (b[128 + 32 * ip + e] >> hs) & 0x3;
                            }
                            let ql_off = 576 + 512 * c + 16 * r;
                            for dw in 0..4 {
                                for bi in 0..4 {
                                    td[ql_off + dw * 4 + bi] = lo4[dw * 8 + bi] | (lo4[dw * 8 + 4 + bi] << 4);
                                }
                            }
                            let qh_off = 4672 + 256 * c + 8 * r;
                            for dw in 0..2 {
                                for bi in 0..4 {
                                    td[qh_off + dw * 4 + bi] = hi2[dw * 16 + bi]
                                        | (hi2[dw * 16 + 4 + bi] << 2)
                                        | (hi2[dw * 16 + 8 + bi] << 4)
                                        | (hi2[dw * 16 + 12 + bi] << 6);
                                }
                            }
                        }
                    }
                }
                QType::IQ3XXS => {
                    for r in 0..32 {
                        let b = &src[(tn * 32 + r) * row_bytes + kb * 98..];
                        td[2 * r..2 * r + 2].copy_from_slice(&b[0..2]);
                        for ib in 0..8 {
                            td[64 + 256 * ib + 8 * r..64 + 256 * ib + 8 * r + 8].copy_from_slice(&b[2 + 8 * ib..10 + 8 * ib]);
                            td[2112 + 128 * ib + 4 * r..2112 + 128 * ib + 4 * r + 4].copy_from_slice(&b[66 + 4 * ib..70 + 4 * ib]);
                        }
                    }
                }
                QType::IQ4XS => {
                    for r in 0..32 {
                        let b = &src[(tn * 32 + r) * row_bytes + kb * 136..];
                        td[8 * r..8 * r + 8].copy_from_slice(&b[0..8]);
                        for ib in 0..8 {
                            td[256 + 512 * ib + 16 * r..256 + 512 * ib + 16 * r + 16].copy_from_slice(&b[8 + 16 * ib..24 + 16 * ib]);
                        }
                    }
                }
                QType::Q4K => {
                    for r in 0..32 {
                        let b = &src[(tn * 32 + r) * row_bytes + kb * 144..];
                        td[16 * r..16 * r + 16].copy_from_slice(&b[0..16]);
                        for c in 0..8 {
                            let j = c / 2;
                            let hs = 4 * (c % 2);
                            let mut lo4 = [0u8; 32];
                            for e in 0..32 {
                                lo4[e] = (b[16 + 32 * j + e] >> hs) & 0xF;
                            }
                            let q_off = 512 + 512 * c + 16 * r;
                            for dw in 0..4 {
                                for bi in 0..4 {
                                    td[q_off + dw * 4 + bi] = lo4[dw * 8 + bi] | (lo4[dw * 8 + 4 + bi] << 4);
                                }
                            }
                        }
                    }
                }
                QType::IQ3S => {
                    for r in 0..32 {
                        let b = &src[(tn * 32 + r) * row_bytes + kb * 110..];
                        td[2 * r..2 * r + 2].copy_from_slice(&b[0..2]);
                        td[64 + 4 * r..64 + 4 * r + 4].copy_from_slice(&b[106..110]);
                        for ib in 0..8 {
                            td[192 + 256 * ib + 8 * r..192 + 256 * ib + 8 * r + 8].copy_from_slice(&b[2 + 8 * ib..10 + 8 * ib]);
                            td[2240 + 128 * ib + 4 * r..2240 + 128 * ib + 4 * r + 4].copy_from_slice(&b[74 + 4 * ib..78 + 4 * ib]);
                            td[3264 + 32 * ib + r] = b[66 + ib];
                        }
                    }
                }
                _ => unreachable!("unsupported repack qtype"),
            }
        }
    }
}

/// Repack a dense 2D matrix (ne = 1) or stacked MoE 3D expert tensor (ne = 256) in parallel across CPU cores.
/// Output has the EXACT same byte length as `src` (0 extra VRAM).
pub fn repack_matrix(q: QType, nrows: usize, k: usize, ne: usize, src: &[u8]) -> Result<Vec<u8>> {
    if qtype_bit(q) == 0 { bail!("repack_matrix: unsupported qtype {q:?}"); }
    let (qk, bsz) = q.block();
    if nrows % 32 != 0 || k % qk != 0 {
        bail!("repack_matrix: shape ({nrows}, {k}) not aligned to (32, {qk}) for {q:?}");
    }
    let exp_bytes = nrows * (k / qk) * bsz;
    if src.len() != ne * exp_bytes {
        bail!("repack_matrix: src len {} != ne({ne}) * exp_bytes({exp_bytes})", src.len());
    }
    let mut dst = vec![0u8; src.len()];
    let nthr = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).min(16);
    if ne >= 4 {
        let chunk_e = ne.div_ceil(nthr);
        std::thread::scope(|s| {
            for (ci, dchunk) in dst.chunks_mut(chunk_e * exp_bytes).enumerate() {
                let e0 = ci * chunk_e;
                let ne_c = dchunk.len() / exp_bytes;
                let schunk = &src[e0 * exp_bytes..(e0 + ne_c) * exp_bytes];
                s.spawn(move || {
                    for e in 0..ne_c {
                        repack_expert_slice(q, nrows, k, &schunk[e * exp_bytes..(e + 1) * exp_bytes], &mut dchunk[e * exp_bytes..(e + 1) * exp_bytes]);
                    }
                });
            }
        });
    } else {
        // Parallelize across row-tiles (groups of 32 rows) for dense matrices
        let ntiles = nrows / 32;
        let tile_row_bytes = 32 * (k / qk) * bsz;
        let chunk_t = ntiles.div_ceil(nthr).max(1);
        for e in 0..ne {
            let s_e = &src[e * exp_bytes..(e + 1) * exp_bytes];
            let d_e = &mut dst[e * exp_bytes..(e + 1) * exp_bytes];
            std::thread::scope(|s| {
                for (ci, dchunk) in d_e.chunks_mut(chunk_t * tile_row_bytes).enumerate() {
                    let t0 = ci * chunk_t;
                    let nt_c = dchunk.len() / tile_row_bytes;
                    let schunk = &s_e[t0 * tile_row_bytes..(t0 + nt_c) * tile_row_bytes];
                    s.spawn(move || {
                        repack_expert_slice(q, nt_c * 32, k, schunk, dchunk);
                    });
                }
            });
        }
    }
    Ok(dst)
}

// ============================================================================
// Block 4: Persistent Megakernel Descriptors (exact #[repr(C)] match with big4.hip)
// ============================================================================

#[repr(C)]
#[derive(Clone, Copy)]
pub struct MegaGdnDesc {
    pub mix_a_down: *const u8,
    pub mix_a_up: *const u8,
    pub mix_a_norm: *const f32,
    pub qkvz: *const u8,
    pub ab: *const u8,
    pub convw: *const f32,
    pub dt_bias: *const f32,
    pub ssm_a: *const f32,
    pub ssm_norm: *const f32,
    pub ssm_out: *const u8,
    pub conv: *mut f32,
    pub state: *mut f32,
    pub mix_f_down: *const u8,
    pub mix_f_up: *const u8,
    pub mix_f_norm: *const f32,
    pub router: *const u8,
    pub gu: *const u8,
    pub down: *const u8,
    pub gu_sh: *const u8,
    pub down_sh: *const u8,
    pub es_gu: i64,
    pub es_down: i64,
    pub ssm_out_pf16: i64,
    pub mix_a_down_nrows: i32,
    pub mix_f_down_nrows: i32,
    pub na_entry: i32,
    pub q_qkvz: i32,
    pub q_ssm_out: i32,
    pub q_gu: i32,
    pub q_down: i32,
    pub q_gu_sh: i32,
    pub q_down_sh: i32,
    pub router_bf16: i32,
    pub rp_mask: i32,
    pub _pad: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct MegaBufs {
    pub r: *mut f32,
    pub y: *mut f32,
    pub wts: *mut f32,
    pub li_a: *mut f32,
    pub li_f: *mut f32,
    pub xnq: *mut i8,
    pub xnd: *mut f32,
    pub part: *mut f32,
    pub mf: *mut f32,
    pub mq: *mut i8,
    pub md: *mut f32,
    pub proj: *mut f32,
    pub ab: *mut f32,
    pub of: *mut f32,
    pub oq: *mut i8,
    pub od: *mut f32,
    pub router: *mut f32,
    pub ids: *mut i32,
    pub gu: *mut f32,
    pub gus: *mut f32,
    pub aq: *mut i8,
    pub ad: *mut f32,
    pub pos: *const i32,
    pub zero: *const i32,
    pub ctr: *mut u32,
    pub err: *mut u32,
    pub slot_stride: i64,
    pub eps: f32,
    pub _pad: i32,
}

pub fn as_bytes<T>(s: &[T]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(s.as_ptr() as *const u8, std::mem::size_of_val(s)) }
}

// ============================================================================
// Loaded Kernels for all 4 Blocks
// ============================================================================

const TYPES: &[(QType, &str)] = &[
    (QType::Q8_0, "q8_0"),
    (QType::Q6K, "q6_k"),
    (QType::IQ3XXS, "iq3_xxs"),
    (QType::IQ3S, "iq3_s"),
    (QType::IQ4XS, "iq4_xs"),
    (QType::Q4K, "q4_k"),
];

pub struct Big4K {
    pub _m: Module,
    pub _m_nt: Module,
    // Block 1: FP16 HC residual stream
    pub b_embed_rh: Kernel,
    pub b_h2f: Kernel,
    pub b_hc_pre_rh: Kernel,
    pub b_hc_pre4w_rh: Kernel,
    pub b_hc_pre4w_rh_h: Kernel,
    pub b_mix4_rh: Kernel,
    pub b_mix4_rh_h: Kernel,
    pub b_ple_a_rh: Kernel,
    pub b_ple_conv_rh: Kernel,
    pub b_mtp_in_rh: Kernel,
    // Block 2: Repacked GEMMs (key: (qtype, bm, mode: 0=plain f32, 1=plain f16, 2=sw f16))
    pub gemm_rp: HashMap<(QType, u32, u8), Kernel>,
    // Block 2: Repacked Decode GEMVs (key: (qtype, nb 1..=5, nt: bool))
    pub gemv_rp: HashMap<(QType, usize, bool), Kernel>,
    // Block 3: Adaptive multi-BM Persistent MoE WMMA
    pub moe_scan_adapt: Kernel,
    // key: (repacked: bool, qtype, bm 32/64/128, mode: 0=plain f32, 1=plain f16, 2=sw f16)
    pub moe_persist: HashMap<(bool, QType, u32, u8), Kernel>,
    // Block 4: 96-CU Persistent Decode Megakernel (cached + NT variants)
    pub mega_gdn_b1: Kernel,
    pub mega_gdn_b1_nt: Kernel,
    // WMMA FP16 Split-Score Prefill Indexer (1-pass & 2-pass)
    pub b_idx_score_wmma1: Kernel,
    pub b_idx_score_wmma2: Kernel,
    // Fused 1-token sparse prefill attention (no po/pml, no attn_merge_bs)
    pub b_fdxs_sel1_fused_hh: Kernel,
    // Balanced 8-token/WG FP16 GDN pre-conv + L2-norm
    pub b_gdn_pre8_rh: Kernel,
    // LPT descending-size persistent MoE scan
    pub moe_scan_lpt: Kernel,
}

impl Big4K {
    pub fn load(h: &Hip) -> Result<Self> {
        let raw_b = std::fs::read("kernels/big4.hsaco").context("kernels/big4.hsaco (run ./build_big4.sh)")?;
        let m = h.load_module(&raw_b)?;
        let m_nt = match std::fs::read("kernels/big4_nt.hsaco") {
            Ok(b) => h.load_module(&b)?,
            Err(_) => h.load_module(&raw_b)?,
        };
        let kk = |n: &str| h.kernel(&m, n);
        let kk_nt = |n: &str| h.kernel(&m_nt, n);

        let mut gemm_rp = HashMap::new();
        let mut gemv_rp = HashMap::new();
        let mut moe_persist = HashMap::new();

        for &(qt, name) in TYPES {
            for &bm in &[64u32, 128] {
                gemm_rp.insert((qt, bm, 0), kk(&format!("gemm_rp_{name}_m{bm}"))?);
                gemm_rp.insert((qt, bm, 1), kk(&format!("gemm_rp_{name}_m{bm}_h"))?);
                gemm_rp.insert((qt, bm, 2), kk(&format!("gemm_rp_{name}_m{bm}_sw"))?);
            }
            for nb in 1..=5 {
                let kn = format!("gemv_rp{nb}_{name}");
                gemv_rp.insert((qt, nb, false), kk(&kn)?);
                gemv_rp.insert((qt, nb, true), kk_nt(&kn)?);
            }
            for &(rp, pref) in &[(false, "raw"), (true, "rp")] {
                for &bm in &[32u32, 64, 128] {
                    moe_persist.insert((rp, qt, bm, 0), kk(&format!("mp_{pref}_{name}_m{bm}"))?);
                    moe_persist.insert((rp, qt, bm, 1), kk(&format!("mp_{pref}_{name}_m{bm}_h"))?);
                    moe_persist.insert((rp, qt, bm, 2), kk(&format!("mp_{pref}_{name}_m{bm}_sw"))?);
                }
            }
        }

        Ok(Self {
            b_embed_rh: kk("q4b_embed_rh")?,
            b_h2f: kk("q4b_h2f")?,
            b_hc_pre_rh: kk("q4b_hc_pre_rh")?,
            b_hc_pre4w_rh: kk("q4b_hc_pre4w_rh")?,
            b_hc_pre4w_rh_h: kk("q4b_hc_pre4w_rh_h")?,
            b_mix4_rh: kk("q4b_mix4_rh")?,
            b_mix4_rh_h: kk("q4b_mix4_rh_h")?,
            b_ple_a_rh: kk("q4b_ple_a_rh")?,
            b_ple_conv_rh: kk("q4b_ple_conv_rh")?,
            b_mtp_in_rh: kk("q4b_mtp_in_rh")?,
            gemm_rp,
            gemv_rp,
            moe_scan_adapt: kk("moe_scan_adapt")?,
            moe_persist,
            mega_gdn_b1: kk("q4_mega_gdn_b1")?,
            mega_gdn_b1_nt: kk_nt("q4_mega_gdn_b1")?,
            b_idx_score_wmma1: kk("q4b_idx_score_wmma1")?,
            b_idx_score_wmma2: kk("q4b_idx_score_wmma2")?,
            b_fdxs_sel1_fused_hh: kk("q4b_fdxs_sel1_fused_hh")?,
            b_gdn_pre8_rh: kk("q4b_gdn_pre8_rh")?,
            moe_scan_lpt: kk("moe_scan_lpt")?,
            _m: m,
            _m_nt: m_nt,
        })
    }

    /// Launch repacked prefill GEMM (mode: 0=plain f32, 1=plain f16, 2=SwiGLU f16)
    #[allow(clippy::too_many_arguments)]
    pub fn run_gemm_rp(&self, h: &Hip, q: QType, w: *mut c_void, estride: usize, k: usize, nrows: usize,
                       x: *mut c_void, ldx: usize, xrows: *mut c_void, y: *mut c_void, ldy: usize, m: usize,
                       tiles: *mut c_void, ntiles: *mut c_void, max_tiles: usize, bm: u32, mode: u8) -> Result<()> {
        let kern = self.gemm_rp.get(&(q, bm, mode)).with_context(|| format!("gemm_rp missing ({q:?}, bm={bm}, mode={mode})"))?;
        let gx = if !tiles.is_null() { max_tiles as u32 } else { m.div_ceil(bm as usize) as u32 };
        let gy = (nrows / 128) as u32;
        h.run(kern, (gx, gy, 1), 256, &mut Args::new()
            .ptr(w).i64(estride as i64).i32(k as i32).ptr(x).i32(ldx as i32).ptr(xrows)
            .ptr(y).i32(ldy as i32).i32(m as i32).ptr(tiles).ptr(ntiles))
    }

    /// Launch repacked decode GEMV / GEMVB / MoE GEMV (B = 1..=5)
    #[allow(clippy::too_many_arguments)]
    pub fn run_gemv_rp(&self, h: &Hip, q: QType, w: *mut c_void, estride: usize, k: usize, nrows: usize,
                       ids: *mut c_void, nslots: usize, x_stride: usize,
                       xq: *mut c_void, xd: *mut c_void, xtok: usize,
                       y: *mut c_void, ytok: usize, y_slot_stride: usize, nb: usize, nt: bool) -> Result<()> {
        let kern = self.gemv_rp.get(&(q, nb, nt)).with_context(|| format!("gemv_rp missing ({q:?}, nb={nb})"))?;
        let gx = (nrows / 32) as u32;
        let gy = nslots as u32;
        h.run(kern, (gx, gy, 1), 128, &mut Args::new()
            .ptr(w).i64(estride as i64).i32(k as i32).i32(nrows as i32)
            .ptr(ids).i32(nslots as i32).i32(x_stride as i32)
            .ptr(xq).ptr(xd).i32(xtok as i32)
            .ptr(y).i32(ytok as i32).i32(y_slot_stride as i32))
    }

    /// Launch Block 3 adaptive 2-bucket (128 -> 64) persistent work-stealing MoE WMMA
    /// mode: 0 = plain f32, 1 = plain f16, 2 = SwiGLU f16; ctr_base = 4 (for gate/up) or 8 (for down)
    #[allow(clippy::too_many_arguments)]
    pub fn run_moe_persist(&self, h: &Hip, repacked: bool, q: QType, w: *mut c_void, estride: usize, k: usize, nrows: usize,
                           x: *mut c_void, ldx: usize, xrows: *mut c_void, y: *mut c_void, ldy: usize,
                           tiles: *mut c_void, ntiles: *mut c_void, mode: u8, ctr_base: i32) -> Result<()> {
        let nby = (nrows / 128) as i32;
        for (bkt, &bm) in [128u32, 64].iter().enumerate() {
            let kern = self.moe_persist.get(&(repacked, q, bm, mode))
                .with_context(|| format!("moe_persist missing (rp={repacked}, {q:?}, bm={bm}, mode={mode})"))?;
            let g = moe_persist_wgs(bm);
            h.run(kern, (g, 1, 1), 256, &mut Args::new()
                .ptr(w).i64(estride as i64).i32(k as i32).i32(nby)
                .ptr(x).i32(ldx as i32).ptr(xrows).ptr(y).i32(ldy as i32)
                .ptr(tiles).ptr(ntiles).i32(bkt as i32).i32(ctr_base + bkt as i32))?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_repack_all_6_types_roundtrip_exact() {
        // Deterministic pseudo-random raw GGUF blocks for 64 rows x 512 K across all 6 types
        let mut seed = 0x1234_5678_9abc_def0u64;
        let mut next_u8 = || -> u8 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 56) as u8
        };
        for &(qt, _) in TYPES {
            let (qk, bsz) = qt.block();
            let (nrows, k, ne) = (64usize, 512usize, 2usize);
            let nkb = k / qk;
            let rb = nkb * bsz;
            let eb = nrows * rb;
            let mut src = vec![0u8; ne * eb];
            for b in &mut src { *b = next_u8(); }
            let dst = repack_matrix(qt, nrows, k, ne, &src).unwrap();
            assert_eq!(dst.len(), src.len(), "size mismatch for {qt:?}");
            // Verify every block's exact bits for Q8_0, Q6_K, IQ3_XXS, IQ4_XS, Q4_K, IQ3_S
            let tile_bytes = 32 * bsz;
            for e in 0..ne {
                let se = &src[e * eb..(e + 1) * eb];
                let de = &dst[e * eb..(e + 1) * eb];
                for tn in 0..(nrows / 32) {
                    for kb in 0..nkb {
                        let td = &de[(tn * nkb + kb) * tile_bytes..(tn * nkb + kb + 1) * tile_bytes];
                        for r in 0..32 {
                            let sb = &se[(tn * 32 + r) * rb + kb * bsz..];
                            match qt {
                                QType::Q8_0 => {
                                    assert_eq!(&td[2 * r..2 * r + 2], &sb[0..2]);
                                    assert_eq!(&td[64 + 16 * r..64 + 16 * r + 16], &sb[2..18]);
                                    assert_eq!(&td[576 + 16 * r..576 + 16 * r + 16], &sb[18..34]);
                                }
                                QType::Q6K => {
                                    assert_eq!(&td[2 * r..2 * r + 2], &sb[208..210]);
                                    for c in 0..8 {
                                        let ip = c / 4;
                                        let kk = c % 4;
                                        let ls = if kk & 2 != 0 { 4 } else { 0 };
                                        let hs = 2 * kk;
                                        assert_eq!(td[64 + 64 * c + 2 * r], sb[192 + 8 * ip + 2 * kk]);
                                        assert_eq!(td[64 + 64 * c + 2 * r + 1], sb[192 + 8 * ip + 2 * kk + 1]);
                                        let ql_p = &td[576 + 512 * c + 16 * r..576 + 512 * c + 16 * r + 16];
                                        let qh_p = &td[4672 + 256 * c + 8 * r..4672 + 256 * c + 8 * r + 8];
                                        for j in 0..8 {
                                            let w = u32::from_le_bytes(ql_p[(j >> 1) * 4..(j >> 1) * 4 + 4].try_into().unwrap());
                                            let h = u32::from_le_bytes(qh_p[(j >> 2) * 4..(j >> 2) * 4 + 4].try_into().unwrap());
                                            let q = ((w >> (if j & 1 != 0 { 4 } else { 0 })) & 0x0F0F_0F0F)
                                                | (((h >> (2 * (j & 3))) & 0x0303_0303) << 4);
                                            for bi in 0..4 {
                                                let idx = j * 4 + bi;
                                                let got = ((q >> (8 * bi)) & 0xFF) as u8;
                                                let exp = ((sb[64 * ip + 32 * (kk & 1) + idx] >> ls) & 0xF)
                                                    | (((sb[128 + 32 * ip + idx] >> hs) & 0x3) << 4);
                                                assert_eq!(got, exp, "Q6K mismatch c={c} idx={idx}");
                                            }
                                        }
                                    }
                                }
                                QType::Q4K => {
                                    assert_eq!(&td[16 * r..16 * r + 16], &sb[0..16]);
                                    for c in 0..8 {
                                        let j = c / 2;
                                        let hs = 4 * (c % 2);
                                        let qp = &td[512 + 512 * c + 16 * r..512 + 512 * c + 16 * r + 16];
                                        for t in 0..8 {
                                            let w = u32::from_le_bytes(qp[(t >> 1) * 4..(t >> 1) * 4 + 4].try_into().unwrap());
                                            let nibs = (w >> (if t & 1 != 0 { 4 } else { 0 })) & 0x0F0F_0F0F;
                                            for bi in 0..4 {
                                                let idx = t * 4 + bi;
                                                let got = ((nibs >> (8 * bi)) & 0xFF) as u8;
                                                let exp = (sb[16 + 32 * j + idx] >> hs) & 0xF;
                                                assert_eq!(got, exp, "Q4K mismatch c={c} idx={idx}");
                                            }
                                        }
                                    }
                                }
                                QType::IQ3XXS => {
                                    assert_eq!(&td[2 * r..2 * r + 2], &sb[0..2]);
                                    for ib in 0..8 {
                                        assert_eq!(&td[64 + 256 * ib + 8 * r..64 + 256 * ib + 8 * r + 8], &sb[2 + 8 * ib..10 + 8 * ib]);
                                        assert_eq!(&td[2112 + 128 * ib + 4 * r..2112 + 128 * ib + 4 * r + 4], &sb[66 + 4 * ib..70 + 4 * ib]);
                                    }
                                }
                                QType::IQ4XS => {
                                    assert_eq!(&td[8 * r..8 * r + 8], &sb[0..8]);
                                    for ib in 0..8 {
                                        assert_eq!(&td[256 + 512 * ib + 16 * r..256 + 512 * ib + 16 * r + 16], &sb[8 + 16 * ib..24 + 16 * ib]);
                                    }
                                }
                                QType::IQ3S => {
                                    assert_eq!(&td[2 * r..2 * r + 2], &sb[0..2]);
                                    assert_eq!(&td[64 + 4 * r..64 + 4 * r + 4], &sb[106..110]);
                                    for ib in 0..8 {
                                        assert_eq!(&td[192 + 256 * ib + 8 * r..192 + 256 * ib + 8 * r + 8], &sb[2 + 8 * ib..10 + 8 * ib]);
                                        assert_eq!(&td[2240 + 128 * ib + 4 * r..2240 + 128 * ib + 4 * r + 4], &sb[74 + 4 * ib..78 + 4 * ib]);
                                        assert_eq!(td[3264 + 32 * ib + r], sb[66 + ib]);
                                    }
                                }
                                _ => unreachable!(),
                            }
                        }
                    }
                }
            }
        }
    }
}

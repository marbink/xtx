//! RDNA3 (`gfx1100`) optimization kernels for Qwen4-35B-A3B:
//!   - `XTX_Q4_HC_F16`:      FP16 Hyper-Connection residual stream `R` in prefill
//!   - `XTX_Q4_MOE_PERSIST`: Adaptive 2-bucket (128/64) LPT persistent work-stealing MoE WMMA
//!   - `XTX_Q4_IDX_WMMA`:    WMMA FP16 Split-Score Prefill Indexer
//!   - `XTX_Q4_FDXFUSE`:     Fused single-pass sparse prefill attention
//!   - `XTX_Q4_GDN_PRE8H`:   Balanced 8-token/WG FP16 GDN pre-conv + L2-norm
//!   - `XTX_Q4_MOE_LPT`:     LPT descending-size persistent MoE tile scan

use crate::core::gguf::QType;
use crate::core::hip::{Args, Hip, Kernel, Module};
use anyhow::{Context, Result};
use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::OnceLock;

/// Store prefill Hyper-Connection residual stream `pb.r` in `_Float16` (default on, `0` = off).
pub fn hc_f16_on() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| std::env::var("XTX_Q4_HC_F16").map(|v| v != "0").unwrap_or(true))
}

/// Adaptive 2-bucket (128/64) persistent work-stealing MoE WMMA in prefill (default on, `0` = off).
pub fn moe_persist_on() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| std::env::var("XTX_Q4_MOE_PERSIST").map(|v| v != "0").unwrap_or(true))
}

/// Persistent workgroup count for MoE WMMA (default 192 = 2x 96 CUs).
pub fn moe_persist_wgs() -> u32 {
    static V: OnceLock<u32> = OnceLock::new();
    *V.get_or_init(|| {
        std::env::var("XTX_Q4_MOE_WGS").ok().and_then(|v| v.parse().ok()).unwrap_or(192).clamp(32, 768)
    })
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

/// Two-stage parallel WY GDN prefill scan (`XTX_Q4_GDN_WY`, default 1 = on; `0` = legacy `gdn_scan_c`).
pub fn gdn_wy_on() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| std::env::var("XTX_Q4_GDN_WY").map(|v| v != "0").unwrap_or(true))
}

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
    // FP16 HC residual stream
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
    // Adaptive 2-bucket (128/64) Persistent MoE WMMA
    pub moe_scan_adapt: Kernel,
    // key: (qtype, bm 64/128, mode: 0=plain f32, 1=plain f16, 2=sw f16)
    pub moe_persist: HashMap<(QType, u32, u8), Kernel>,
    // WMMA FP16 Split-Score Prefill Indexer (1-pass & 2-pass)
    pub b_idx_score_wmma1: Kernel,
    pub b_idx_score_wmma2: Kernel,
    // Fused 1-token sparse prefill attention (no po/pml, no attn_merge_bs) for hh / hq / qq
    pub b_fdxs_sel1_fused_hh: Kernel,
    pub b_fdxs_sel1_fused_hq: Kernel,
    pub b_fdxs_sel1_fused_qq: Kernel,
    // Balanced 8-token/WG FP16 GDN pre-conv + L2-norm
    pub b_gdn_pre8_rh: Kernel,
    // LPT descending-size persistent MoE scan
    pub moe_scan_lpt: Kernel,
    // Two-stage parallel WY GDN prefill scan
    pub gdn_wy_prep: Kernel,
    pub gdn_scan_wy: Kernel,
}

impl Big4K {
    pub fn load(h: &Hip) -> Result<Self> {
        let raw_b = std::fs::read("kernels/big4.hsaco").context("kernels/big4.hsaco (run ./build.sh)")?;
        let m = h.load_module(&raw_b)?;
        let kk = |n: &str| h.kernel(&m, n);

        let mut moe_persist = HashMap::new();
        for &(qt, name) in TYPES {
            for &bm in &[64u32, 128] {
                moe_persist.insert((qt, bm, 0), kk(&format!("mp_raw_{name}_m{bm}"))?);
                moe_persist.insert((qt, bm, 1), kk(&format!("mp_raw_{name}_m{bm}_h"))?);
                moe_persist.insert((qt, bm, 2), kk(&format!("mp_raw_{name}_m{bm}_sw"))?);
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
            moe_scan_adapt: kk("moe_scan_adapt")?,
            moe_persist,
            b_idx_score_wmma1: kk("q4b_idx_score_wmma1")?,
            b_idx_score_wmma2: kk("q4b_idx_score_wmma2")?,
            b_fdxs_sel1_fused_hh: kk("q4b_fdxs_sel1_fused_hh")?,
            b_fdxs_sel1_fused_hq: kk("q4b_fdxs_sel1_fused_hq")?,
            b_fdxs_sel1_fused_qq: kk("q4b_fdxs_sel1_fused_qq")?,
            b_gdn_pre8_rh: kk("q4b_gdn_pre8_rh")?,
            moe_scan_lpt: kk("moe_scan_lpt")?,
            gdn_wy_prep: kk("gdn_wy_prep")?,
            gdn_scan_wy: kk("gdn_scan_wy")?,
            _m: m,
        })
    }

    /// true when persistent MoE WMMA kernels exist for both buckets (BM 128 and 64) of `(q, mode)`
    pub fn has_moe_persist(&self, q: Option<QType>, mode: u8) -> bool {
        q.is_some_and(|qt| self.moe_persist.contains_key(&(qt, 128, mode)) && self.moe_persist.contains_key(&(qt, 64, mode)))
    }

    /// Launch adaptive 2-bucket (128 -> 64) persistent work-stealing MoE WMMA
    /// mode: 0 = plain f32, 1 = plain f16, 2 = SwiGLU f16; ctr_base = 4 (for gate/up) or 8 (for down)
    #[allow(clippy::too_many_arguments)]
    pub fn run_moe_persist(&self, h: &Hip, q: QType, w: *mut c_void, estride: usize, k: usize, nrows: usize,
                           x: *mut c_void, ldx: usize, xrows: *mut c_void, y: *mut c_void, ldy: usize,
                           tiles: *mut c_void, ntiles: *mut c_void, mode: u8, ctr_base: i32) -> Result<()> {
        let nby = (nrows / 128) as i32;
        let g = moe_persist_wgs();
        for (bkt, &bm) in [128u32, 64].iter().enumerate() {
            let kern = self.moe_persist.get(&(q, bm, mode))
                .with_context(|| format!("moe_persist missing ({q:?}, bm={bm}, mode={mode})"))?;
            h.run(kern, (g, 1, 1), 256, &mut Args::new()
                .ptr(w).i64(estride as i64).i32(k as i32).i32(nby)
                .ptr(x).i32(ldx as i32).ptr(xrows).ptr(y).i32(ldy as i32)
                .ptr(tiles).ptr(ntiles).i32(bkt as i32).i32(ctr_base + bkt as i32))?;
        }
        Ok(())
    }
}

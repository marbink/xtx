//! Qwen4-35B-A3B compile-time shapes (docs/REFACTOR_PLAN.md step 2.2): the one definition of each constant that the host
//! code, the buffers and the kernels are built for. The kernels hard-code the same values (`#define` / `constexpr` in
//! kernels/models/qwen4/*.hip). `check` ties each value to the GGUF hyper-parameters at load.
use crate::models::qwen4::hparams::Hp;
use anyhow::{bail, Result};

/// hidden size (n_embd)
pub const D: usize = 2048;
/// hyper-connection streams
pub const HC: usize = 4;
/// the HC residual: HC streams x hidden size
pub const HD: usize = HC * D;
/// hyper-connection low rank
pub const HC_RANK: usize = 256;
/// HC down (+ inject) rows (HC_RANK + HC = 260) as the prefill GEMM computes them: padded to a multiple of 128
pub const HC_DOWN_PAD: usize = (HC_RANK + HC).div_ceil(128) * 128;

/// attention heads, KV heads and head dim (key_length == value_length)
pub const N_HEAD: usize = 16;
pub const N_HEAD_KV: usize = 2;
pub const HEAD_DIM: usize = 256;
/// attention output width: N_HEAD x HEAD_DIM
pub const ATT_DIM: usize = N_HEAD * HEAD_DIM;
/// input width of attn_output and ssm_out (ATT_DIM == GDN_INNER): the attention and GDN outputs share these buffers
pub const OUT_DIM: usize = ATT_DIM;
/// rows of the fused attention projection attn_q (query + gate) | attn_k | attn_v
pub const QKV_ROWS: usize = 2 * ATT_DIM + 2 * N_HEAD_KV * HEAD_DIM;

/// MoE experts, experts per token, expert and shared-expert FF width
pub const N_EXPERT: usize = 256;
pub const N_EXPERT_USED: usize = 8;
pub const N_FF: usize = 512;
/// rows of the router + shared-expert gate matrix: N_EXPERT + 1
pub const ROUTER_ROWS: usize = N_EXPERT + 1;

/// Gated DeltaNet: heads (ssm_dt_rank), state size, groups, inner width (ssm_inner), conv taps
pub const GDN_HEADS: usize = 32;
pub const GDN_S: usize = 128;
pub const GDN_GROUPS: usize = 16;
pub const GDN_INNER: usize = 4096;
pub const GDN_CONV: usize = 4;
/// GDN conv channels: q and k (GDN_GROUPS x GDN_S each) and v (GDN_INNER)
pub const GDN_CONV_CH: usize = 2 * GDN_GROUPS * GDN_S + GDN_INNER;
/// rows of attn_qkv_gate: the conv channels + z (GDN_INNER)
pub const GDN_QKVZ_ROWS: usize = GDN_CONV_CH + GDN_INNER;
/// GDN state floats per layer
pub const GSTATE: usize = GDN_HEADS * GDN_S * GDN_S;
/// GDN conv ring (positions mod 16; 3 taps + BMAX=8 verify tokens disjoint)
pub const RING: usize = 16;

/// QSA lightning indexer: heads, head dim, top-k cells, pool size (cells per pool)
pub const IDX_HEADS: usize = 4;
pub const IDX_DIM: usize = 128;
pub const IDX_TOP_K: usize = 2048;
pub const KPOOL: usize = 4;
/// rows of the indexer query projection: IDX_HEADS x IDX_DIM
pub const IDX_Q_ROWS: usize = IDX_HEADS * IDX_DIM;
/// rows of the indexer projection k_proj | q_proj: IDX_DIM + IDX_Q_ROWS
pub const IDX_PROJ_ROWS: usize = IDX_DIM + IDX_Q_ROWS;
/// QSA selection row stride (ints) of the prefill and the batched verify: [n, pos, up to topk + 1 groups] with
/// topk = IDX_TOP_K / KPOOL = 512, so 512 + 8
pub const QSA_SEL_ROW: usize = IDX_TOP_K / KPOOL + 8;
/// row stride (ints) of the union lists of two tokens (q4b_sel_union2)
pub const QSA_UNION_ROW: usize = 2 * QSA_SEL_ROW;
/// raw indexer key ring: 16 slots per attention layer (3 prior tail cells + up to BMAX=8 verify tokens are disjoint mod 16)
pub const IDXR_RING: usize = 16;
/// last position at which every complete pool is selected (n_vis = (pos + 1) / 4 <= 512)
pub const QSA_SHORT_MAX: usize = 2050;
/// compact K / V scratch of the QSA attention: 512 pools x 4 + 3 tail cells, rounded up to the 256-cell split unit
pub const QSA_SCR: usize = 2304;

/// PLE conv history ring (positions mod 16; taps at p-3, p-6, p-9)
pub const PRING: usize = 16;
/// PLE table row: IQ4_NL row of 128
pub const PLE_ROW: usize = 72;

/// largest verify batch (the verify kernels exist as b1..b8 variants)
pub const BMAX: usize = 8;
const _: () = assert!(BMAX <= crate::core::prefill::DEC_ATT_MAX_ROWS, "the verify batch is larger than the decode attention launch");
/// gdn_bw saved operands per token per layer (floats)
pub const SAV: usize = 32 * 258;
/// default MTP draft head: the first 32768 rows of the LM head (--draft-vocab N, 0 = the full head; --draft-vocab-file
/// takes the top N of a ranked id list instead). Window 2026-12-05: fastest head at 2k / 32k / 128k for MTP1/2/3 and
/// adaptive; outputs never change (the verify uses the full head). On Qwen4's own outputs the first 32768 ids cover
/// the same share of tokens as the Opt 5 corpus ranking (89.3 vs 89.1 %, 21 prompts), so no id file is needed.
pub const DRAFT_VOCAB_DEF: usize = 32768;

/// device argmax / activation scratch (bytes) and the offsets of its two ticket counters
pub const AMX_BYTES: usize = 2048 + 64 + 41 * 16 * 4;
pub const AMX_CNT_ARGMAX: usize = 2048;
pub const AMX_CNT_ACT: usize = 2112;

/// The shape check of the load: every constant above that comes from the model must equal the GGUF value.
pub fn check(hp: &Hp) -> Result<()> {
    let ok = hp.n_embd == D && hp.hc == HC && hp.hc_rank == HC_RANK && hp.n_head == N_HEAD && hp.n_head_kv == N_HEAD_KV
        && hp.head_dim == HEAD_DIM && hp.n_expert == N_EXPERT && hp.n_expert_used == N_EXPERT_USED && hp.n_ff_exp == N_FF
        && hp.n_ff_shexp == N_FF && hp.ssm_state == GDN_S && hp.ssm_groups == GDN_GROUPS && hp.ssm_dt_rank == GDN_HEADS
        && hp.ssm_inner == GDN_INNER && hp.ssm_conv == GDN_CONV;
    if !ok { bail!("unexpected qwen4exp shape (kernels are specialised for Qwen4-35B-A3B)"); }
    Ok(())
}

/// The QSA part of the shape check (only when QSA is on, as before).
pub fn check_qsa(hp: &Hp) -> Result<()> {
    if hp.kpool != KPOOL || hp.idx_dim != IDX_DIM || hp.idx_heads != IDX_HEADS || hp.idx_top_k != IDX_TOP_K {
        bail!("QSA kernels expect 4-cell pools, 4 x 128 indexer heads, top-k 2048");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    /// the derived constants keep the literal values that the kernels and the launch trace use
    #[test]
    fn qwen4_consts_keep_their_values() {
        assert_eq!((D, HC, HD, HC_RANK + HC, HC_DOWN_PAD), (2048, 4, 8192, 260, 384));
        assert_eq!((ATT_DIM, OUT_DIM, QKV_ROWS, ROUTER_ROWS), (4096, GDN_INNER, 9216, 257));
        assert_eq!((GDN_CONV_CH, GDN_QKVZ_ROWS, GDN_INNER, GSTATE), (8192, 12288, 4096, 32 * 128 * 128));
        assert_eq!((IDX_Q_ROWS, IDX_PROJ_ROWS, QSA_SEL_ROW), (512, 640, 520));
    }
}

//! Qwen4-35B-A3B (GGUF arch `qwen4exp`) forward pass, phase 2 (docs/QWEN4.md Q2/Q3): trunk with the 4-stream
//! hyper-connection residual and its mixers, Gated DeltaNet (sigmoid output gate), dense attention (exact up to the QSA
//! top-k of 2048 cells: QSA itself is Q4), MoE, the final mixer + LM head, and the layer-1 PLE block with a host-side row
//! gather. Batch-1 decode (one token per step, hipGraph replay); a batched prefill (phase 3b: WMMA GEMMs over ubatches,
//! grouped MoE, batched GDN scan, QSA-masked flash attention; prefill-vs-decode tolerance). (The phase-2 layer-major prefill
//! with the decode kernels, XTX_Q4_PREFILL=layer, was removed in P1.)
//!
//! Weights stay in the GGUF layout; a layer block holds: hc mixers (down_inject Q8_0 [8192 -> 260], up Q8_0 [256 ->
//! 8192], F32 norms), GDN (attn_qkv_gate Q5_K 12288 rows, ssm_beta_alpha Q8_0 64 rows, conv / dt / A / norm, ssm_out) or
//! attention (attn_q, then attn_k|v, 9216 rows, q/k norms, attn_output), MoE (router + shared gate F32 257 rows,
//! routed gate/up interleaved per expert, down, shared gate|up, shared down) and in layer 1 the PLE weights (ple_key |
//! ple_value BF16 10240 rows, norms, F16 conv).
use crate::core::gguf::{Gguf, QType, PLE_TABLE};
use crate::core::hip::{Args, DevBuf, Graph, Hip, Kernel, Module};
use crate::core::prefill::{fb, KvFmt, PK};
use crate::core::prof::{self, Op};
use crate::core::engine::{Decode, SlotState, SpecDecode};
use crate::core::quant::gemv::{GemvArgs, QKernels};
use crate::models::qwen4::hparams::Hp;
use anyhow::{bail, Context, Result};
use std::cell::{Cell, RefCell};
use std::ffi::c_void;

pub use crate::models::qwen4::consts::*;
use crate::models::qwen4::opts::opts;

fn p(base: *mut c_void, off: usize) -> *mut c_void { unsafe { (base as *mut u8).add(off) as *mut c_void } }
fn null() -> *mut c_void { std::ptr::null_mut() }
fn sz(n: usize) -> usize { n * 4 }

#[derive(Clone, Copy, Default)]
pub struct Mat { off: usize, q: Option<QType>, k: usize, nrows: usize, estride: usize }


/// XTX_Q4_MIXV=0: the fused mixer kernel q4_mixer; default: q4_mixer_v (8-lane up rows, fewer routing comparisons;
/// bit-identical, kernels/models/qwen4/q4.hip)
/// XTX_Q4_GDNPF=N: N extra workgroups of the GDN launch read the layer's ssm_out weights while the scan runs (they are then
/// in the Infinity Cache for the gdn_out GEMV); 0 = off. Default 96. Outputs unchanged (the extra workgroups write nothing).
pub fn gdnpf() -> u32 { opts().gdnpf }
/// (pointer, 16-byte units) of a matrix's weights for gdn_pf: the whole matrix, rounded down to 16 bytes
pub fn pf_range(base: *mut c_void, m: &Mat) -> (*mut c_void, i64) {
    let (be, bb) = m.q.map(|q| q.block()).unwrap_or((1, 4));
    (p(base, m.off), (m.nrows * (m.k / be) * bb / 16) as i64)
}
/// XTX_Q4_ATTPF=N: about N extra workgroups of the decode / verify attention launch read the layer's attn_output weights
/// (Infinity Cache prefetch for the attn_out GEMV, as XTX_Q4_GDNPF); 0 = off. Outputs unchanged.
pub fn attpf() -> u32 { opts().attpf }
/// the attention prefetch of matrix m for a grid of nsplit splits (2 kv heads): whole extra workgroup columns
pub fn att_pf(base: *mut c_void, m: &Mat, nsplit: usize) -> crate::core::prefill::Pf {
    let n = attpf();
    if n == 0 { return crate::core::prefill::PF_NONE; }
    let (ptr, n16) = pf_range(base, m);
    (ptr, n16, (n as usize).div_ceil(2 * nsplit.max(1)) as u32)
}
/// XTX_Q4_SELATT_DEC=0: plain decode and the MTP draft steps gather the selected cells (q4_kv_gather) and attend over the scratch
/// (fdx_hh); default: fdxs_sel_hh reads the layer caches through the selection list (as the verify does), no gather launch
/// XTX_Q4_SCSEL=1: QSA indexer pool score + top-k select in one launch (q4v_idx_scsel_b<B>, decode, draft step and verify; the
/// selection of q4_idx_score + q4_idx_select3 / q4v_idx_score_b<B> + q4v_idx_select3, bit for bit; roadmap section 15 #3).
/// XTX_Q4_SCSEL_G: workgroups of that launch (1024 threads each; default 48 = one per WGP at 169 VGPRs)
pub(crate) fn scsel_on() -> bool { opts().scsel }
pub(crate) fn scsel_g() -> u32 { opts().scsel_g }
/// byte offset of the 2 ticket counters in Bufs::gh (after 5 x 2048 histogram bins)
pub(crate) const SCSEL_CNT: usize = 5 * 2048 * 4;
/// XTX_Q4_COPYFOLD (default on; 0 = the separate launches): the 4-byte host copies after the decode argmax (q4_copy_i32) and after the
/// round's q4_spec_finish (q4_copy_n) are done by those kernels (q4_argmax_mb_h, q4_spec_finish_h); one launch boundary less per step /
/// round (roadmap section 17 W8), the same values
pub(crate) fn copyfold_on() -> bool { opts().copyfold }
/// byte offset of the 2 counters of gdn_bw_q4_abo / gdn_bw_q4_abvo in Bufs::gh
pub(crate) const GDNO_CNT: usize = SCSEL_CNT + 32;
/// XTX_Q4_GDNOUT_FUSE=1: the ssm_out GEMV (Q8_0 [4096 -> 2048]) runs in the GDN launch, on the XTX_Q4_GDNPF workgroups after their
/// prefetch (gdn_bw_q4_abo decode, gdn_bw_q4_abvo verify; bit-identical to the separate GEMV; one launch boundary less per GDN layer).
/// Needs XTX_Q4_GDNPF >= 1.
pub(crate) fn gdnout_fuse_on() -> bool { opts().gdnout_fuse }
/// the ssm_out matrix the fused GDN kernels can compute (Q8_0, K = 4096, an even row count)
pub(crate) fn gdnout_ok(m: &Mat) -> bool { gdnout_fuse_on() && gdnpf() > 0 && m.q == Some(QType::Q8_0) && m.k == GDN_INNER && m.nrows % 2 == 0 }
fn selatt_dec() -> bool { opts().selatt_dec }
/// XTX_Q4_QSAFUSE=0: attn_prep and idx_prep as two launches (default 1: one launch, q4_attn_idx_prep; bit-identical)
/// XTX_Q4_SEL2=0: q4_idx_select / q4v_idx_select in place of q4_idx_select2 / q4v_idx_select2 (12-bit histogram + candidates up to 8192
/// pools = 32k context, the same selection; default 1, OPT-06)
/// XTX_Q4_SEL3 (default on; needs SEL2): 3-pass 11 / 11 / 10-bit radix select for the rows above 8192 pools (OPT-06)
pub(crate) fn sel_name(v: bool) -> &'static str {
    let sel3 = opts().sel3;
    match (sel2_on(), sel3, v) { (false, _, false) => "q4_idx_select", (false, _, true) => "q4v_idx_select", (true, false, false) => "q4_idx_select2", (true, false, true) => "q4v_idx_select2", (true, true, false) => "q4_idx_select3", (true, true, true) => "q4v_idx_select3" }
}
pub(crate) fn sel2_on() -> bool { opts().sel2 }
pub(crate) fn qsafuse_on() -> bool { opts().qsafuse }
/// Fused mixer kernel for `nb` tokens in one launch. From 4 tokens q4_mixer_vs: its router phase loads the weights one group at a time (72 instead of
/// 138 VGPR), so 384 instead of 240 workgroups fit at once, and the 64 of a token wait for each other. Up to 3 tokens q4_mixer_v is faster. Bit-identical.
fn mixer_name(nb: usize) -> &'static str {
    match (mixv_on(), nb >= 4, router_bf16_on()) {
        (false, _, false) => "q4_mixer", (false, _, true) => "q4_mixer_rb",
        (true, false, false) => "q4_mixer_v", (true, false, true) => "q4_mixer_v_rb",
        (true, true, false) => "q4_mixer_vs", (true, true, true) => "q4_mixer_vs_rb",
    }
}
/// OPT-14a: the 40 MoE routers (ffn_gate_inp + shared gate, 257 x 2048) are stored as BF16 instead of F32 when every value is exactly
/// representable in BF16 (the case of the Qwen4 GGUF: 0 of 526336 values change, so the result is bit-identical and the router
/// reads half the bytes). XTX_Q4_ROUTER_BF16=0 turns it off, =1 forces the rounding even if values change (not bit-exact).
static ROUTER_BF16: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
pub(crate) fn router_bf16_on() -> bool { ROUTER_BF16.get().copied().unwrap_or(false) }
fn router_bf16_init(g: &Gguf) {
    ROUTER_BF16.get_or_init(|| {
        match opts().router_bf16 { Some(false) => return false, Some(true) => return true, None => {} }
        router_bf16_auto(g)
    });
}
/// the default of XTX_Q4_ROUTER_BF16: every router tensor is F32 with values that BF16 holds exactly (low 16 bits zero)
fn router_bf16_auto(g: &Gguf) -> bool {
    let mut any = false;
    for t in &g.tensors {
        if !(t.name.ends_with(".ffn_gate_inp.weight") || t.name.ends_with(".ffn_gate_inp_shexp.weight")) { continue; }
        if t.qtype != QType::F32 { return false; }
        any = true;
        if g.bytes(t).chunks_exact(4).any(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]) & 0xffff != 0) { return false; }
    }
    any
}
/// the router is in a type the fused kernels read (F32, or BF16 with XTX_Q4_ROUTER_BF16)
pub(crate) fn router_fusable(m: &Mat) -> bool { m.q == Some(QType::F32) || (router_bf16_on() && m.q == Some(QType::BF16)) }
fn mixv_on() -> bool { opts().mixv }

/// one hyper-connection mixer: grouped norm [4][2048] F32, down (+ inject) [8192 -> 256 (+4)], up [256 -> 8192]
#[derive(Clone, Copy, Default)]
struct Mixer { norm: usize, down: Mat, up: Mat }

#[derive(Default)]
struct Ple { kv: Mat, nk: usize, nq: usize, nc: usize, cw: usize }

struct Layer {
    attn: bool,
    mix_a: Mixer, mix_f: Mixer,
    // GDN
    qkvz: Mat, ab: Mat, ab_pf: Mat, convw: usize, dt: usize, ssm_a: usize, ssm_norm: usize, ssm_out: Mat,
    // attention (+ QSA lightning indexer: k_proj | q_proj BF16 [2048 -> 128 + 512], k_norm, q_norm)
    // kv: the K | V rows (the last rows of the projection) when their type differs from Q (Dynamic v3.5); qkv.nrows counts them
    qkv: Mat, kv: Option<Mat>, qn: usize, kn: usize, wo: Mat, idx: Mat, ikn: usize, iqn: usize,
    // MoE
    router: Mat, gu: Mat, down: Mat, gu_sh: Mat, down_sh: Mat,
    ple: Option<Ple>,
    kv_idx: usize, gdn_idx: usize,
}
impl Layer {
    /// the Q | K | V projection as its launches: one matrix, or Q and [K | V] when the types differ
    fn qkv_parts(&self) -> (Mat, Option<Mat>) { (Mat { nrows: self.qkv.nrows - self.kv.map_or(0, |m| m.nrows), ..self.qkv }, self.kv) }
}

struct K {
    embed: Kernel, hc_norm: Kernel, hc_lo: Kernel, hc_mix: Kernel, ple_deq: Kernel, ple_block: Kernel, gdn: Kernel,
    copy_i32: Kernel, route: Kernel, act: Kernel, argmax_mb: Kernel, argmax_mbm: Kernel,
    // phase 3a fused kernels (bit-identical to the unfused sequence)
    hc_pre: Kernel, hc_down: Kernel, hc_pre_down: Kernel, mixer: Kernel, mixer_n: Kernel, up_mix: Kernel, router: Kernel, gdn_ab: Kernel,
    // QSA
    idx_prep: Kernel, attn_idx_prep: Kernel, idx_score: Kernel, idx_score_b1: Kernel, idx_select: Kernel, kv_gather: Kernel,
    /// XTX_Q4_SCSEL: indexer score + select in one launch, q4v_idx_scsel_b1..b5 (decode / draft step: b1)
    scsel: Vec<Kernel>,
    /// XTX_Q4_GDNOUT_FUSE: gdn_bw_q4_ab with the ssm_out GEMV in the same launch
    gdn_abo: Kernel,
    /// XTX_Q4_COPYFOLD: argmax_mb with the host-mapped token copy
    argmax_mb_h: Kernel,
    // batched prefill (phase 3b)
    b_embed: Kernel, b_hc_pre: Kernel, b_lo: Kernel, b_ple_deq: Kernel, b_ple_a: Kernel, b_ple_conv: Kernel,
    b_ple_ring: Kernel, b_gdn_out: Kernel, b_idx_raw: Kernel, b_idx_pool: Kernel, b_idx_score3: Kernel, b_idx_select: Kernel, b_idx_sel_list: Kernel,
    // prefill hc mixers, combine of a MoE output token-major (docs/QWEN4.md 21; bit-identical to b_hc_pre)
    b_hc_pre4w: Kernel, b_mix4: Kernel,
    // prefill non-GEMM pass 2026-12-14 (bit-identical): mode-1 hc_pre without the R store, mode-9 hc_pre with a pending mode-1 add
    // (o per group / o once in LDS), 16-byte mix with the pending add, indexer score with the query in SGPRs
    b_hc_pre1n: Kernel, b_hc_pre4d: Kernel, b_hc_pre4o: Kernel, b_mix4v: Kernel, b_idx_score5: Kernel, b_gdn_pre8: Kernel,
    gather_rows: Kernel,
}

struct Bufs {
    r: DevBuf, xnf: DevBuf, xnq: DevBuf, xnd: DevBuf, li_a: DevBuf, li_f: DevBuf, lq: DevBuf, ld: DevBuf, lf: DevBuf, gate: DevBuf,
    mf: DevBuf, mq: DevBuf, md: DevBuf, proj: DevBuf, ab: DevBuf, of: DevBuf, oq: DevBuf, od: DevBuf, y: DevBuf,
    router: DevBuf, ids: DevBuf, wts: DevBuf, gu: DevBuf, gus: DevBuf, aq: DevBuf, ad: DevBuf,
    q16: DevBuf, po: DevBuf, pml: DevBuf, logits: DevBuf, tok: DevBuf, pos: DevBuf, zero: DevBuf, amx: DevBuf,
    /// device guard flags (bit 0: a token id outside the vocabulary was clamped, see q4_tok in kernels/models/qwen4/q4.hip)
    err: DevBuf,
    conv: DevBuf, state: DevBuf, kc: DevBuf, vc: DevBuf,
    // PLE: dequantised embedding, [key | value] projections, conv history ring, debug outputs
    e: DevBuf, pkv: DevBuf, pring: DevBuf, pdbg: DevBuf,
    /// host-mapped (pinned, coherent): the 16 gathered PLE rows of the current token (1152 bytes) and the sampled token
    hrows: DevBuf, htok: DevBuf,
    /// ticket counters of the fused multi-workgroup kernels (reset to 0 by their last workgroup)
    cnt: DevBuf,
    /// grid barrier counters of q4_hc_pre_down (2 per token, zero between launches)
    bar: DevBuf,
    /// per-wave sums of squares of the residual streams (q4_hc_pre -> q4_hc_down / q4_up_mix), 256 floats
    part: DevBuf,
    /// QSA: indexer raw key cache f16 [attn layer][ctx][128], pooled key cache f16 [attn layer][ctx / 4][128], indexer
    /// projection [k 128 | q 512] f32, roped indexer query f32 [512], pool scores [ctx / 4], selection [n, pos, groups..],
    /// compact K / V scratch (QSA_SCR cells, 2 kv heads, tiled f16)
    idxr: DevBuf, idxp: DevBuf, iproj: DevBuf, qidx: DevBuf, scores: DevBuf, sel: DevBuf, ks: DevBuf, vs: DevBuf,
    /// XTX_Q4_SCSEL: per-token pass-1 histograms [5][2048] u32 + 2 ticket counters at SCSEL_CNT; XTX_Q4_GDNOUT_FUSE: 2 counters at
    /// GDNO_CNT (all zero between launches)
    gh: DevBuf,
}

/// prefill buffers (layer-major): per token residual streams, token ids and positions; x: the batched path's scratch
struct PBufs {
    r: DevBuf, tok: DevBuf, pos: DevBuf, rows: DevBuf,
    hrows: Option<[DevBuf; 2]>, rows_ev: [crate::core::hip::Event; 2],
    n: usize, x: Option<PX>,
    /// image rows of the current chunk (pinned: f32 [n][D], then the token indices [n]); None without an image encoder
    img: RefCell<Option<DevBuf>>,
    /// PLE look-ahead across prefill calls: the tokens after the next prefill call (`prefill_ahead`), and the rows gathered for them
    hint: RefCell<Vec<i32>>, ahead: RefCell<Option<PleAhead>>, ahead_hits: Cell<usize>,
}

/// PLE rows gathered for a later prefill call: they are in hrows[slot], for `toks` after the history `tail` (its last tokens)
struct PleAhead { slot: usize, tail: Vec<i32>, toks: Vec<i32> }
impl PleAhead {
    /// the rows of a token depend on the token and its n-gram history only: usable when `chunk` starts the gathered tokens
    fn fits(&self, tail: &[i32], chunk: &[i32]) -> bool { self.tail == tail && self.toks.starts_with(chunk) }
}


/// batched prefill scratch sizing flags (derived from active defaults so unused f32 / unfused regions aren't allocated)
#[derive(Clone, Copy)]
struct PxCfg { f16_gate: bool, f16_gdn: bool, f16_moe: bool, swiglu_epi: bool }

/// batched prefill scratch (pointers into a few allocations; regions shared where the lifetimes do not overlap)
struct PX {
    _bufs: Vec<DevBuf>,
    sb: usize,
    y: *mut c_void, yd: *mut c_void, pos_of: *mut c_void, wts: *mut c_void, ysh: *mut c_void, scs: *mut c_void, xn16: *mut c_void,
    li_a: *mut c_void, li_f: *mut c_void, lo16: *mut c_void, gate: *mut c_void, mf: *mut c_void, m16: *mut c_void, proj: *mut c_void,
    ab: *mut c_void, qn: *mut c_void, kn: *mut c_void, kq: *mut c_void, v: *mut c_void, eg: *mut c_void, beta: *mut c_void, o: *mut c_void,
    o16: *mut c_void, q16: *mut c_void, po: *mut c_void, pml: *mut c_void, rl: *mut c_void, ids: *mut c_void, counts: *mut c_void,
    cursor: *mut c_void, tiles: *mut c_void, ntiles: *mut c_void, sorted: *mut c_void, gu: *mut c_void, gsh: *mut c_void, a16: *mut c_void,
    ash16: *mut c_void, e: *mut c_void, pkv: *mut c_void, xs: *mut c_void, iproj: *mut c_void, qidx: *mut c_void, scores: *mut c_void,
    mask: *mut c_void, mtp_x16: *mut c_void, mtp_rr: *mut c_void,
    /// bytes of the MoE / PLE / MTP scratch that starts at mtp_x16
    moe_b: usize,
    /// XTX_Q4_Q8I8: int8 activation [u][<= 8192] + f32 scales [u][<= 256] of the current Q8_0 GEMM input (null when off)
    xq: *mut c_void, xd: *mut c_void,
}
/// QSA prefill: tokens per indexer score / select sub-batch
const PX_SB: usize = 256;
impl PX {
    /// bytes of the three regions for u tokens and context ctx: (persistent, token-mixer scratch, MoE / PLE / MTP scratch)
    fn sizes(u: usize, ctx: usize, cfg: PxCfg) -> (usize, usize, usize) {
        let a = |n: usize| n.div_ceil(256) * 256;
        let gate_b = u * HD * if cfg.f16_gate { 2 } else { 4 };
        let proj_b = if cfg.f16_gdn { (u * QKV_ROWS * 4).max(u * GDN_QKVZ_ROWS * 2) } else { u * GDN_QKVZ_ROWS * 4 };
        let mask_b = (u * ctx / 32).max(QSA_SEL_ROW * 4);
        let pers = a(u * D * 4) * 3 + a(u * 8 * 4) + a(u * 9 * 4) + a(u * 16) + a(u * HD * 2) + a(u * HC_DOWN_PAD * 4) * 2 + a(u * 256 * 2)
            + a(gate_b) + a(u * D * 2) + a(proj_b) + a(u * 128 * 4) + a(u * OUT_DIM * 2) + a(u * ROUTER_ROWS * 4) + a(u * 8 * 4) * 2
            + a(1024) * 2 + a((u * 8 / 64 + 260) * 12) + 256 + a(mask_b);
        let tm = (a(u * D * 4) * 2 + a(u * 64) + a(u * GDN_INNER * 4) + a(u * 128) * 2 + a(u * GDN_INNER * 4))
            .max(a(u * 16 * 256 * 2) + a(u * 16 * 256 * 4) + a(u * 16 * 3 * 4) + a(u * IDX_PROJ_ROWS * 4) + a(u * IDX_Q_ROWS * 4) + a(PX_SB.min(u) * ctx))
            .max(a(u * HD * 4));
        let gu_b = if cfg.swiglu_epi { 0 } else { a(u * 8 * 1024 * 4) + a(u * 1024 * 4) };
        let yd_b = a(u * 8 * D * if cfg.f16_moe { 2 } else { 4 });
        let moe = (gu_b + a(u * 8 * 512 * 2) + a(u * 512 * 2) + yd_b)
            .max(a(u * D * 4) + a(u * (HD + D) * 4))
            .max(a(u * HC * 2 * D * 2));
        (pers, tm, moe)
    }
    fn new(h: &Hip, u: usize, ctx: usize, cfg: PxCfg) -> Result<Self> {
        let (sp, st, sm) = Self::sizes(u, ctx, cfg);
        let (bp, bt, bm) = (h.alloc(sp)?, h.alloc(st)?, h.alloc(sm)?);
        h.memset(&bp, 0)?;
        struct C { base: *mut c_void, off: usize }
        impl C { fn take(&mut self, n: usize) -> *mut c_void { let o = self.off; self.off += n.div_ceil(256) * 256; p(self.base, o) } }
        let gate_b = u * HD * if cfg.f16_gate { 2 } else { 4 };
        let proj_b = if cfg.f16_gdn { (u * QKV_ROWS * 4).max(u * GDN_QKVZ_ROWS * 2) } else { u * GDN_QKVZ_ROWS * 4 };
        let mut c = C { base: bp.ptr, off: 0 };
        let (y, ysh, mf) = (c.take(u * D * 4), c.take(u * D * 4), c.take(u * D * 4));
        let (pos_of, wts, scs, xn16) = (c.take(u * 8 * 4), c.take(u * 9 * 4), c.take(u * 16), c.take(u * HD * 2));
        let (li_a, li_f, lo16, gate, m16) = (c.take(u * HC_DOWN_PAD * 4), c.take(u * HC_DOWN_PAD * 4), c.take(u * 256 * 2), c.take(gate_b), c.take(u * D * 2));
        let (proj, ab, o16, rl) = (c.take(proj_b), c.take(u * 128 * 4), c.take(u * OUT_DIM * 2), c.take(u * ROUTER_ROWS * 4));
        let (ids, sorted, counts, cursor) = (c.take(u * 8 * 4), c.take(u * 8 * 4), c.take(1024), c.take(1024));
        let mask_b = (u * ctx / 32).max(QSA_SEL_ROW * 4);
        let (tiles, ntiles, mask) = (c.take((u * 8 / 64 + 260) * 12), c.take(256), c.take(mask_b));
        let mut t = C { base: bt.ptr, off: 0 };
        let (qn, kn, kq, v, eg, beta, o) = (t.take(u * D * 4), t.take(u * D * 4), t.take(u * 64), t.take(u * GDN_INNER * 4), t.take(u * 128), t.take(u * 128), t.take(u * GDN_INNER * 4));
        let mut t = C { base: bt.ptr, off: 0 };
        let (q16, po, pml, iproj, qidx, scores) = (t.take(u * 16 * 256 * 2), t.take(u * 16 * 256 * 4), t.take(u * 16 * 3 * 4), t.take(u * IDX_PROJ_ROWS * 4),
                                                   t.take(u * IDX_Q_ROWS * 4), t.take(PX_SB.min(u) * ctx));
        // PLE xs and MTP ingest_prefill rr do not overlap with token-mixer (bt): place both at bt offset 0
        let (xs, mtp_rr) = (bt.ptr, bt.ptr);
        let mut m = C { base: bm.ptr, off: 0 };
        let (gu, gsh) = if cfg.swiglu_epi { (null(), null()) } else { (m.take(u * 8 * 1024 * 4), m.take(u * 1024 * 4)) };
        let (a16, ash16, yd) = (m.take(u * 8 * 512 * 2), m.take(u * 512 * 2), m.take(u * 8 * D * if cfg.f16_moe { 2 } else { 4 }));
        let mut m = C { base: bm.ptr, off: 0 };
        let (e, pkv) = (m.take(u * D * 4), m.take(u * (HD + D) * 4));
        let mtp_x16 = bm.ptr;
        let mut bufs = vec![bp, bt, bm];
        let (xq, xd) = if crate::core::prefill::q8i8_mask() != 0 {
            let b = h.alloc(u * HD + u * (HD / 32) * 4)?;
            let r = (b.ptr, p(b.ptr, u * HD));
            bufs.push(b);
            r
        } else { (null(), null()) };
        Ok(PX { _bufs: bufs, xq, xd, sb: PX_SB.min(u), y, yd, pos_of, wts, ysh, scs, xn16, li_a, li_f, lo16, gate, mf, m16, proj, ab, qn, kn, kq,
                v, eg, beta, o, o16, q16, po, pml, rl, ids, counts, cursor, tiles, ntiles, sorted, gu, gsh, a16, ash16, e, pkv, xs, iproj, qidx,
                scores, mask, mtp_x16, mtp_rr, moe_b: sm })
    }
}

pub type Dump<'a> = Option<&'a mut dyn FnMut(&str, *mut c_void, usize) -> Result<()>>;

pub struct Q4<'g> {
    pub g: &'g Gguf,
    pub hp: Hp,
    pub ks: QKernels,
    pub pk: PK,
    pub b4: crate::models::qwen4::big4::Big4K,
    k: K,
    _m: (Module, Module),
    layers: Vec<Layer>,
    pub run_layers: Vec<usize>,
    plans: Vec<Plan>,      // 0..n_layer layers, n_layer: head (output mixer + output.weight), n_layer + 1: token_embd
    blocks: Vec<Option<DevBuf>>,
    staging: Option<DevBuf>,
    staged: Cell<usize>,
    head: Mat, head_mix: Mixer, embd: Mat,
    b: Bufs,
    pb: Option<PBufs>,
    /// the image encoder (`--mmproj`) and the kernels that put its rows into the residual streams
    vit: RefCell<Option<crate::models::qwen4::vision::vit::Vit>>, img_k: Option<(crate::core::hip::Module, [Kernel; 2])>,
    pub max_slots: usize,
    /// `--kv-cold-tokens`: the cold tier (None: off)
    pub cold: Option<cold::Cold>,
    /// physical KV pool capacity in tokens (>= ctx when --kv-pool-tokens > ctx; == ctx otherwise)
    pub kv_ctx: usize,
    pub ctx: usize,
    pub nsplit: usize,
    pub kv: KvFmt,
    pub stream: bool,
    pub launches: Cell<usize>,
    pub n_gdn: usize,
    pub n_attn: usize,
    pub plan_mb: usize,
    /// PLE: on (table present and not --ple off), the host gather
    pub ple: Option<crate::models::qwen4::ple::Gather>,
    ple_layer: usize,
    eps: f32,
    /// prefill hc mixers (always: MoE combine token-major, down GEMM in 64-row tiles, up GEMM + token-major mix):
    /// the fused up GEMM + mix (XTX_Q4_HCPF_UPMIX=fused) instead of up GEMM + q4b_mix4
    pub hcpf_fused: bool,
    /// QSA sparse attention (on when ctx > top-k cells + tail; XTX_Q4_QSA=0 forces dense attention)
    pub qsa: bool,
    /// prefill: head + logits callback only for prompt tokens with index >= logits_from (long-prompt checks)
    pub logits_from: Cell<usize>,
    /// QSA short-context fast path for the next launches (host-known position <= QSA_SHORT_MAX: every pool is selected,
    /// so the indexer score / select / gather are skipped and the attention reads the cache directly; bit-identical)
    pub qsa_short: Cell<bool>,
    /// device position minus the host token index (non-zero only after fill_depth's synthetic context)
    pub pos_shift: Cell<usize>,
    /// GDN state floats per layer: one slot, or two with MTP (verify reads slot par, writes 1 - par)
    gstride: usize,
    /// MTP block (blk.n_layer: layers[n_layer], weights in plans[n_layer + 2]) and the speculative buffers
    mtp: Option<MtpW>,
    vb: Option<spec::VBufs>,
    /// sampled serving: the sampler buffers and whether the current request samples (a captured round graph is keyed by it)
    pub smp: Smp,
    pub smp_on: Cell<bool>,
    pub(crate) paged: Option<crate::core::kvpool::PagedKv>,
}

/// Sampled serving (docs/QWEN4.md section 16): the Qwen3.6 device sampler chain (kernels/core/sample.hip sample_b: penalties ->
/// top_k -> top_p -> min_p -> temperature -> dist, RNG = f(seed, position of the sampled token)) on the decode / prefill
/// logits and on the verify rows of an MTP round. Greedy requests without penalties never touch it (the argmax kernels
/// run as before, bit-identical). Buffers: sp / spfix (16 floats: the parameters; spfix = no penalties, RNG stream 1,
/// for the grammar resample of a row whose penalties sample_b already applied in place), the penalty-history ring hist
/// (ring = ctx rounded up to a power of two, + the count), per-row occurrence counters pcnt (zero between calls),
/// multi-workgroup partials gpart / gcnt, grammar mask bits, fix-up position / result, vt1 (the input token of a
/// decode step / the last prompt token).
pub struct Smp {
    sample_b: Kernel, mask: Kernel, push: Kernel,
    sp: DevBuf, spfix: DevBuf, hist: DevBuf, pub hmask: usize, pcnt: DevBuf, gpart: DevBuf, gcnt: DevBuf,
    mbits: DevBuf, fpos: DevBuf, fout: DevBuf, vt1: DevBuf, g: u32,
}

/// MTP-only weights: eh_proj Q4_K [4096 -> 2048], enorm [2048], hnorm [8192], the MTP head mixer
struct MtpW { eh: Mat, enorm: usize, hnorm: usize, head_mix: Mixer }

/// XTX_Q4_IC: apply the XTX_IC cache policy (non-temporal weight GEMVs) to the Qwen4 decode / MTP paths. Default ON since the
/// 2026-12-13 window (decode-bench plain +0.5..1 % at 4k / 35k, replay TG +0.3 %, TTFT -1.4 %, same text); XTX_Q4_IC=0: off
pub(crate) fn q4_ic() -> bool { opts().ic }

/// M tile rows of the grouped MoE GEMMs: 128 for ubatches of >= 2048 rows (one weight dequantisation per expert instead of
/// two for the ~76 rows an expert gets; +0.7 % at 2k .. +4.5 % at 32k prompt tokens, -0.4 % at 1k), else 64. Same results
/// (bit-identical logits). XTX_Q4_MOEBM=64|128 forces a size.
fn moebm(u: usize) -> u32 {
    match opts().moebm {
        Some(v) => v,
        None => if u >= 2048 { 128 } else { 64 },
    }
}
/// XTX_Q4_MOE_TIGHT=1 (default off): grouped MoE GEMM grid of rows / bm + 256 tiles instead of rows / 64 + 256 (same tiles, same results)
fn moe_tight() -> bool { opts().moe_tight }
/// XTX_Q4_SWIGLU_EPI (default on, =0: the gate/up GEMMs to f32 + swiglu_b launches): prefill routed + shared gate/up GEMMs
/// write f16(silu(g) * u) from their epilogue (gemm_*_sw; same WMMA chains and swiglu_b expression: bit-identical)
fn swiglu_epi_on() -> bool { opts().swiglu_epi }
/// XTX_Q4_PLE_BATCH (default on, =0 off): the verify's ple_kv projection of the B tokens in one batched launch
pub fn ple_batch_on() -> bool { opts().ple_batch }
/// OPT-09 XTX_Q4_WMMAF: bf16 WMMA for the prefill f32 projections. 0 scalar GEMM; 1 router + idx_proj with two bf16 terms
/// of X, ple_kv with one; 2 (default since 2026-12-14) all two terms; 3 all one term. Window 2026-12-14: warm pp +2.4..5.0 %, decode speed and draft
/// acceptance unchanged on fixed text (xtx spec-tf), KL 0.005..0.0075, NLL never worse. Returns the number of X terms for projection `kind` (0 router, 1 ple_kv, 2 idx_proj)
fn wmmaf_split(kind: usize) -> Option<i32> {
    // XTX_Q4_WMMAF_MASK (default 7): bit 0 router, bit 1 ple_kv, bit 2 idx_proj; a cleared bit keeps the scalar f32 GEMM for that projection
    if opts().wmmaf_mask >> kind & 1 == 0 { return None; }
    match opts().wmmaf {
        1 => Some(if kind == 1 { 1 } else { 2 }), 2 => Some(2), 3 => Some(1), _ => None,
    }
}
/// XTX_Q4_HCPF_UPMIX=fused: up GEMM + mix in one kernel (q4b_up_mix); default split: up GEMM + q4b_mix4
fn hcpf_fused() -> bool { opts().hcpf_upmix_fused }
// ---- prefill non-GEMM switches (2026-12-14; every one bit-identical by construction, `xtx pfx-test` compares old vs new kernels)
/// XTX_Q4_HCDEFER (default off: measured slower or equal in the prefill A/B, needs the split up + mix): the FFN mixer's hc_pre (mode 1) does not store R; its mix
/// and the next mode-9 hc_pre add the token-mixer output (x.y, inject of x.li_a) themselves (-34 MB of DRAM traffic per layer and ubatch of 2048)
pub fn hcdefer_on() -> bool { opts().hcdefer }
/// XTX_Q4_HCPRE_LDS (default off: measured slower or equal in the prefill A/B): the mode-9 hc_pre forms the MoE combine o once per token into LDS (q4b_hc_pre4o) instead of once per stream group
pub fn hcpre_lds_on() -> bool { opts().hcpre_lds }
/// XTX_Q4_MIX4V (default off: measured slower or equal in the prefill A/B): the prefill hc mix with 16-byte loads (q4b_mix4v); always used with XTX_Q4_HCDEFER
pub fn mix4v_on() -> bool { opts().mix4v }
/// XTX_Q4_IDXS5 (default on): prefill indexer score with the query in scalar registers (q4b_idx_score5) instead of q4b_idx_score4
pub fn idxs5_on() -> bool { opts().idxs5 }
/// XTX_Q4_GDNPRE8 (default off: measured slower or equal in the prefill A/B): GDN prefill conv + norms over 8 tokens per workgroup (q4b_gdn_pre8) instead of gdn_pre_b
pub fn gdnpre8_on() -> bool { opts().gdnpre8 }

pub mod cold;
mod spec;
pub use spec::{draft_prompt, DHead, Spec};
mod batch;
/// the weight plan (pure: GGUF + hyperparameters + configuration -> block layouts and matrix descriptors, no GPU)
mod weights;
use weights::{layout_dump_path, Plan};
#[allow(unused_imports)]
pub use batch::{batch_mtp_nd, batch_mtp_on, BatchDecoder, BatchMeta, BatchMetaHost, BatchSlotReq, BatchSpec, BatchSpecOut, BatchSpecReq};
/// splits of the QSA decode / verify attention (default QSA_SCR / 256 = 9; XTX_Q4_QSASPLIT=18|36: more, shorter workgroups,
/// 18 workgroups of one 96-CU GPU is a low fill; the merge order changes, so results differ at rounding level)
pub(crate) fn qsa_nsp() -> usize { opts().qsasplit }

impl<'g> Q4<'g> {
    /// `ple`: Some(true) = require the table, Some(false) = off, None = auto (on if the table is present)
    #[allow(clippy::too_many_arguments)]
    pub fn new(h: &Hip, g: &'g Gguf, path: &str, run_layers: Option<Vec<usize>>, ctx: usize, stream: bool, budget_mb: usize,
               ub: usize, ple: Option<bool>, mtp: bool) -> Result<Self> {
        Self::new_with_slots(h, g, path, run_layers, ctx, stream, budget_mb, ub, ple, mtp, 1, ctx)
    }
    /// Multi-slot constructor supporting up to `max_slots` (`1..=MAX_SLOTS`) concurrent slots in a shared
    /// `kv_pool_tokens`-capacity physical paged KV pool. When `max_slots == 1` and `kv_pool_tokens == ctx`,
    /// memory layout and behavior match `Q4::new` identically.
    #[allow(clippy::too_many_arguments)]
    pub fn new_with_slots(h: &Hip, g: &'g Gguf, path: &str, run_layers: Option<Vec<usize>>, ctx: usize, stream: bool, budget_mb: usize,
                          ub: usize, ple: Option<bool>, mtp: bool, max_slots: usize, kv_pool_tokens: usize) -> Result<Self> {
        if max_slots == 0 || max_slots > crate::core::kvpool::MAX_SLOTS {
            bail!("max_slots {max_slots} must be in 1..={}", crate::core::kvpool::MAX_SLOTS);
        }
        // the Qwen4 switches (models/qwen4/opts.rs) are read here, once, before any plan, buffer or kernel choice
        opts();
        let hp = Hp::from_gguf(g)?;
        let nl = hp.n_layer();
        crate::models::qwen4::consts::check(&hp)?;
        if ctx % 256 != 0 || ctx == 0 { bail!("--ctx must be a positive multiple of 256"); }
        let max_dense = hp.idx_top_k + hp.kpool.saturating_sub(1);
        let qsa = ctx > max_dense && opts().qsa;
        if ctx > max_dense && !qsa { println!("q4: WARNING ctx {ctx} > {max_dense} with XTX_Q4_QSA=0: dense attention, tokens beyond {max_dense} of context differ from the reference model"); }
        if qsa && ctx / 4 > 65536 { bail!("QSA: ctx {ctx} > 262144 (q4_idx_select holds at most 64 pools per thread)"); }
        if qsa { crate::models::qwen4::consts::check_qsa(&hp)?; }
        let nsplit = (ctx / 256).clamp(1, 256);
        let run_layers = run_layers.unwrap_or_else(|| (0..nl).collect());
        if run_layers.iter().any(|&l| l >= nl) { bail!("layer index out of range"); }
        let has_table = g.tensor(PLE_TABLE).is_ok();
        let ple_on = match ple { Some(true) => { if !has_table { bail!("--ple on: the PLE table (second split or a --ple-file shard) is missing"); } true }
                                 Some(false) => false, None => has_table } && !hp.ple_layers.is_empty();
        let ple_layer = hp.ple_layers.first().copied().unwrap_or(usize::MAX);
        router_bf16_init(g);
        let ks = QKernels::load(h)?;
        let pk = PK::load(h)?;
        let b4 = crate::models::qwen4::big4::Big4K::load(h)?;
        let m = h.load_module(&std::fs::read("kernels/q4.hsaco").context("kernels/q4.hsaco (run ./build.sh)")?)?;
        // kernels/sample.hsaco (core/sample.hip): argmax, sampler, grammar mask, penalty history
        let ms = h.load_module(&std::fs::read("kernels/sample.hsaco").context("kernels/sample.hsaco (run ./build.sh)")?)?;
        let ks_ = |n: &str| h.kernel(&ms, n);
        let kk = |n: &str| h.kernel(&m, n);
        let k = K {
            embed: kk("q4_embed")?, hc_norm: kk("q4_hc_norm")?, hc_lo: kk("q4_hc_lo")?, hc_mix: kk("q4_hc_mix")?, ple_deq: kk("q4_ple_deq")?,
            ple_block: kk("q4_ple_block")?, gdn: kk("gdn_bw_q4")?, copy_i32: kk("q4_copy_i32")?, route: kk("moe_route")?, act: kk("moe_act")?,
            argmax_mb: ks_("argmax_mb")?, argmax_mbm: ks_("argmax_mb_m")?,
            idx_prep: kk("q4_idx_prep")?, attn_idx_prep: kk("q4_attn_idx_prep")?, idx_score: kk("q4_idx_score")?, idx_score_b1: kk("q4v_idx_score_b1")?, idx_select: kk(sel_name(false))?, kv_gather: kk("q4_kv_gather")?,
            scsel: (1..=5).map(|b| kk(&format!("q4v_idx_scsel_b{b}"))).collect::<Result<Vec<_>>>()?, gdn_abo: kk("gdn_bw_q4_abo")?, argmax_mb_h: ks_("q4_argmax_mb_h")?,
            b_embed: kk("q4b_embed")?, b_hc_pre: kk("q4b_hc_pre")?, b_lo: kk("q4b_lo")?, b_ple_deq: kk("q4b_ple_deq")?,
            b_ple_a: kk("q4b_ple_a")?, b_ple_conv: kk("q4b_ple_conv")?, b_ple_ring: kk("q4b_ple_ring")?, b_gdn_out: kk("q4b_gdn_out")?,
            b_idx_raw: kk("q4b_idx_raw")?, b_idx_pool: kk("q4b_idx_pool")?, b_idx_score3: kk("q4b_idx_score4")?, b_idx_select: kk("q4b_idx_select")?, b_idx_sel_list: kk("q4b_idx_sel_list")?,
            b_hc_pre4w: kk("q4b_hc_pre4w")?, b_mix4: kk("q4b_mix4")?,
            b_hc_pre1n: kk("q4b_hc_pre1n")?, b_hc_pre4d: kk("q4b_hc_pre4d")?, b_hc_pre4o: kk("q4b_hc_pre4o")?, b_mix4v: kk("q4b_mix4v")?, b_idx_score5: kk("q4b_idx_score5")?, b_gdn_pre8: kk("q4b_gdn_pre8")?,
            hc_pre: kk("q4_hc_pre")?, hc_down: kk("q4_hc_down")?, hc_pre_down: kk("q4_hc_pre_down")?, mixer: kk(mixer_name(1))?,
            mixer_n: kk(mixer_name(4))?, up_mix: kk("q4_up_mix")?, router: kk(if router_bf16_on() { "q4_router_rb" } else { "q4_router" })?, gdn_ab: kk("gdn_bw_q4_ab")?,
            gather_rows: kk("gather_rows")?,
        };
        let weights::WeightPlan { plans, layers, mtpw, head_mix, head, embd, n_attn: nkv, n_gdn: ngdn } = weights::plan(g, &hp, &weights::PlanCfg {
            run_layers: &run_layers, qsa, ub, ple_on, mtp, mtp_q8: opts().mtp_q8, router_bf16: router_bf16_on(), dump: layout_dump_path().is_some() })?;
        if let Some(path) = layout_dump_path() {
            let lines = weights::layout_lines(g, &plans, nl);
            std::fs::write(path, format!("# xtx weight layout dump v1 (tools/layout_hash.py cmp-dump)\n{}\n", lines.join("\n")))
                .with_context(|| format!("XTX_LAYOUT_DUMP={path}"))?;
            println!("q4: weight layout dump: {} blocks, {} lines -> {path}", plans.len(), lines.len());
        }
        let (n_gdn, n_attn) = (ngdn, nkv);
        // VRAM plan
        let used: Vec<usize> = run_layers.iter().copied().chain([nl, nl + 1]).chain(if mtp { Some(nl + 2) } else { None }).collect();
        // streamed + MTP: the token embedding stays resident (the MTP input reads it while the MTP block is staged; with a
        // single staging buffer a pointer into the embedding plan would alias the MTP weights)
        let pin_embd = stream && mtp;
        let weights = if stream {
            used.iter().filter(|&&i| !(pin_embd && i == nl + 1)).map(|&i| plans[i].bytes).max().unwrap() + if pin_embd { plans[nl + 1].bytes } else { 0 }
        } else { used.iter().map(|&i| plans[i].bytes).sum() };
        let kv = crate::core::prefill::kv_fmt();
        let kv_pool = if kv_pool_tokens == 0 { ctx } else { kv_pool_tokens };
        let paged_on = crate::core::kvpool::paged_kv_on() || max_slots > 1 || kv_pool != ctx;
        if paged_on {
            if !ctx.is_multiple_of(crate::core::kvpool::PAGE_TOKENS) { bail!("XTX_Q4_PAGED_KV: ctx {ctx} must be a multiple of {}", crate::core::kvpool::PAGE_TOKENS); }
            if !kv_pool.is_multiple_of(crate::core::kvpool::PAGE_TOKENS) { bail!("kv_pool_tokens {kv_pool} must be a multiple of {}", crate::core::kvpool::PAGE_TOKENS); }
            if kv.vq4 { bail!("XTX_Q4_PAGED_KV does not support q4 V cache"); }
            if qsa && crate::models::qwen4::big4::idx_wmma_mode() == 0 { bail!("XTX_Q4_PAGED_KV with QSA requires XTX_Q4_IDX_WMMA=1 or 2"); }
            if qsa && !(selatt_dec() && spec::selatt_enabled()) {
                bail!("XTX_Q4_PAGED_KV with QSA requires direct selection attention (XTX_Q4_SELATT_DEC / XTX_Q4_SELATT not 0)");
            }
        }
        let cc = cold::cfg();
        let tier_area = if cc.tokens > 0 { if !paged_on { bail!("--kv-cold-tokens needs the paged K/V pool"); } cold::check(cc, kv_pool, qsa)? } else { 0 };
        // kv_ctx: the pages of both tiers (strides, page ids); the K/V in VRAM is only kv_pool of them
        let kv_ctx = if paged_on { kv_pool + cc.tokens } else { ctx };
        let kv_vram = if cc.tokens > 0 { kv_pool } else { kv_ctx };
        let kv_bytes = n_attn * hp.n_head_kv * (kv.hsk(kv_vram) + kv.hsv(kv_vram));
        if qsa && (kv.kq8 || kv.vq8 || kv.vq4) && !(selatt_dec() && spec::selatt_enabled()) { bail!("QSA sparse attention with a q8_0 KV cache needs the direct selection attention (XTX_Q4_SELATT_DEC / XTX_Q4_SELATT not 0)"); }
        let need_dec_scr = qsa && !selatt_dec();
        let idx_bytes = if qsa { n_attn * (max_slots * IDXR_RING * 256 + kv_ctx / 4 * 256) + ctx + if need_dec_scr { 2 * (kv.hsk(QSA_SCR) + kv.hsv(QSA_SCR)) } else { 0 } } else { 0 };
        let gstride = if mtp { 2 * GSTATE } else { GSTATE };
        let state_b = max_slots * (n_gdn * (RING * GDN_CONV_CH * 4 + gstride * 4) + PRING * HD * 4) + kv_bytes + idx_bytes;
        let hcpf_f = hcpf_fused();
        let defer = !hcpf_f && hcdefer_on();
        let fe = crate::core::prefill::f16epi_mask();
        let has_h_both = |q: Option<QType>| pk.has_h(q, 64) && pk.has_h(q, 128);
        let px_cfg = PxCfg {
            f16_gate: fe & crate::core::prefill::F16_GATE != 0 && !hcpf_f && !defer && !mix4v_on()
                && run_layers.iter().all(|&il| has_h_both(layers[il].mix_a.up.q) && has_h_both(layers[il].mix_f.up.q))
                && (!mtp || has_h_both(layers[nl].mix_a.up.q)),
            f16_gdn: fe & crate::core::prefill::F16_GDN != 0 && !gdnpre8_on() && run_layers.iter().all(|&il| layers[il].attn || has_h_both(layers[il].qkvz.q)),
            f16_moe: fe & crate::core::prefill::F16_MOE != 0 && !defer && !hcpre_lds_on()
                && run_layers.iter().all(|&il| has_h_both(layers[il].down.q) && has_h_both(layers[il].down_sh.q)),
            swiglu_epi: swiglu_epi_on(),
        };
        let r_f16 = crate::models::qwen4::big4::hc_f16_on() && !hcpf_f && !defer && !hcpre_lds_on() && !mix4v_on();
        let r_row_b = HD * if r_f16 { 2 } else { 4 };
        let pbytes = if ub > 0 { ub * (r_row_b + 8 + 16 * PLE_ROW) + { let (a, b2, c2) = PX::sizes(ub, ctx, px_cfg); a + b2 + c2 } } else { 0 };
        let extra_b = if max_slots > 1 && !mtp { 16 << 20 } else { 0 } + (max_slots - 1) * (ctx.next_power_of_two() + 1) * 4;
        let total_mb = (weights + state_b + pbytes + (12 << 20) + nsplit * 16 * 258 * 4 + hp.n_vocab * 4 + extra_b) >> 20;
        let (free, _) = h.mem_info()?;
        println!("q4: KV cache {}, {} MB ({} attention layers, ctx {ctx}, pool {kv_ctx}, slots {max_slots}, {})", kv.describe(), kv_bytes >> 20, n_attn,
                 if qsa { format!("QSA sparse attention, indexer cache {} MB", idx_bytes >> 20) } else { "dense attention".into() });
        println!("q4: {} layers run ({}), weights {} MB, state+KV {} MB, prefill buffers {} MB (ub {ub}), total ~{total_mb} MB; VRAM free {} MB, budget {budget_mb} MB; PLE {}",
                 run_layers.len(), if stream { "streamed" } else { "resident" }, weights >> 20, state_b >> 20, pbytes >> 20, free >> 20,
                 if ple_on { "on" } else if has_table { "off (--ple off)" } else { "off (no table)" });
        if total_mb > budget_mb { bail!("needs ~{total_mb} MB > budget {budget_mb} MB (use --stream, fewer --layers, or --budget-mb)"); }
        let mut blocks: Vec<Option<DevBuf>> = (0..plans.len()).map(|_| None).collect();
        let mut staging = None;
        let mut gather = None;
        let (files, rbuf) = (g.open_files(path)?, RefCell::new(vec![0u8; 16 << 20]));
        let upload = |pl: &Plan, base: *mut c_void| -> Result<()> {
            let mut buf = rbuf.borrow_mut();
            for &(dst, ti, so, len) in &pl.copies {
                let mut o = 0;
                while o < len {
                    let n = (len - o).min(buf.len());
                    g.read_tensor(&files, &g.tensors[ti], so + o, &mut buf[..n])?;
                    h.h2d_ptr(p(base, dst + o), &buf[..n])?;
                    o += n;
                }
            }
            for (dst, v) in &pl.host { h.h2d_ptr(p(base, *dst), v)?; }
            Ok(())
        };
        if stream {
            let pin = if pin_embd { plans[nl + 1].bytes } else { 0 };
            staging = Some(h.alloc(weights - pin)?);
            if pin_embd { let bb = h.alloc(pin)?; upload(&plans[nl + 1], bb.ptr)?; blocks[nl + 1] = Some(bb); }
        } else {
            let t0 = std::time::Instant::now();
            let mut pieces = vec![];
            for &i in &used {
                let bb = h.alloc(plans[i].bytes)?;
                pieces.extend(plans[i].copies.iter().map(|&(dst, tensor, from, len)| crate::core::upload::Piece { dst: p(bb.ptr, dst) as usize, tensor, from, len }));
                blocks[i] = Some(bb);
            }
            // the PLE table comes from the disk at the same time
            gather = std::thread::scope(|s| -> Result<_> {
                let t = ple_on.then(|| s.spawn(|| crate::models::qwen4::ple::Gather::new(g, path, &hp)));
                crate::core::upload::upload(h, g, &files, &pieces)?;
                println!("q4: weights on the device after {:.1} s", t0.elapsed().as_secs_f64());
                t.map(|t| t.join().unwrap()).transpose()
            })?;
            if std::env::var("XTX_VERIFY_LOAD").is_ok_and(|v| v == "1") {
                println!("q4: weights verified: {} bytes on the device equal the file", crate::core::upload::verify(h, g, &files, &pieces)?);
            }
            for &i in &used { for (dst, v) in &plans[i].host { h.h2d_ptr(p(blocks[i].as_ref().unwrap().ptr, *dst), v)?; } }
        }
        drop((files, rbuf));
        let a = |n: usize| h.alloc(n);
        let b = Bufs {
            r: a(sz(HD))?, xnf: a(sz(HD))?, xnq: a(HD)?, xnd: a(sz(HD / 32))?, li_a: a(sz(264))?, li_f: a(sz(264))?, lq: a(256)?, ld: a(sz(8))?,
            lf: a(sz(256))?, gate: a(sz(HD))?, mf: a(sz(D))?, mq: a(D)?, md: a(sz(D / 32))?, proj: a(sz(GDN_QKVZ_ROWS))?, ab: a(sz(64))?,
            of: a(sz(OUT_DIM))?, oq: a(OUT_DIM)?, od: a(sz(128))?, y: a(sz(9 * D))?, router: a(sz(ROUTER_ROWS))?, ids: a(4 * 8)?, wts: a(sz(9))?,
            gu: a(sz(8 * 1024))?, gus: a(sz(1024))?, aq: a(9 * 512)?, ad: a(sz(9 * 16))?,
            q16: a(16 * 256 * 2)?, po: a(sz(16 * nsplit.max(qsa_nsp()) * 256))?, pml: a(sz(16 * nsplit.max(qsa_nsp()) * 2))?,
            logits: a(sz(hp.n_vocab))?,
            tok: a(4)?, pos: a(4)?, zero: a(4)?, amx: a(AMX_BYTES)?, err: a(16)?,
            conv: a(max_slots * n_gdn.max(1) * sz(RING * GDN_CONV_CH))?, state: a(max_slots * n_gdn.max(1) * sz(gstride))?,
            kc: if cc.tokens > 0 { h.alloc_split(n_attn.max(1) * hp.n_head_kv, &cold::parts(kv.kq8, kv_pool, cc.tokens))? } else { a(n_attn.max(1) * hp.n_head_kv * kv.hsk(kv_ctx))? },
            vc: if cc.tokens > 0 { h.alloc_split(n_attn.max(1) * hp.n_head_kv, &cold::parts(kv.vq8, kv_pool, cc.tokens))? } else { a(n_attn.max(1) * hp.n_head_kv * kv.hsv(kv_ctx))? },
            e: a(sz(D))?, pkv: a(sz(HD + D))?, pring: a(max_slots * sz(PRING * HD))?, pdbg: a(sz(4 + 2 * HD))?,
            hrows: h.host_alloc(16 * PLE_ROW)?, htok: h.host_alloc(64)?, cnt: a(64)?, bar: a(128)?, part: a(sz(256))?,
            idxr: a(if qsa { max_slots * n_attn * IDXR_RING * 256 } else { 4 })?, idxp: a(if qsa { n_attn * kv_ctx / 4 * 256 } else { 4 })?, iproj: a(sz(IDX_PROJ_ROWS))?,
            qidx: a(sz(IDX_Q_ROWS))?, scores: a(sz(ctx / 4))?, sel: a(4 * QSA_SEL_ROW)?, gh: a(SCSEL_CNT + 64)?,
            ks: a(if need_dec_scr { 2 * kv.hsk(QSA_SCR) } else { 4 })?, vs: a(if need_dec_scr { 2 * kv.hsv(QSA_SCR) } else { 4 })?,
        };
        let pb = if ub > 0 { Some(PBufs {
            r: a(ub * r_row_b)?, tok: a(ub * 4)?, pos: a(ub * 4)?, rows: a(ub * 16 * PLE_ROW)?,
            hrows: if ple_on { Some([h.host_alloc(ub * 16 * PLE_ROW)?, h.host_alloc(ub * 16 * PLE_ROW)?]) } else { None },
            rows_ev: [h.event()?, h.event()?],
            n: ub,
            x: Some(PX::new(h, ub, ctx, px_cfg)?),
            img: RefCell::new(None), hint: RefCell::new(vec![]), ahead: RefCell::new(None), ahead_hits: Cell::new(0),
        }) } else { None };
        if ple_on && gather.is_none() { gather = Some(crate::models::qwen4::ple::Gather::new(g, path, &hp)?); }
        let vb = if mtp || max_slots > 1 {
            Some(spec::VBufs::new(h, &m, &ms, n_gdn, hp.n_vocab, ctx, mtp, max_slots, nsplit, qsa.then(|| (kv.hsk(QSA_SCR), kv.hsv(QSA_SCR))))?)
        } else { None };
        let smp = {
            // bounds: sample_b reads / writes rows r < rows of `vocab` floats (logits: vb.logits holds BMAX x n_vocab, b.logits
            // n_vocab; vocab = head.nrows <= n_vocab), pcnt r * vocab + tok (tok < vocab checked in the kernel), gpart
            // r * G * (2 * 1024 + 1) floats, gcnt[r]; hist entries & hmask, count at hmask + 1
            let rows = BMAX;
            let g = crate::core::shared::spec::sample_wgs(head.nrows);
            let ring = ctx.next_power_of_two();
            let z = |n: usize| -> Result<DevBuf> { let x = h.alloc(n)?; h.memset(&x, 0)?; Ok(x) };
            Smp { sample_b: ks_("sample_b")?, mask: ks_("mask_logits")?, push: ks_("q4_hist_push")?,
                  sp: z(max_slots * 64)?, spfix: z(max_slots * 64)?, hist: z(max_slots * (ring + 1) * 4)?, hmask: ring - 1, pcnt: z(rows * hp.n_vocab * 4)?,
                  gpart: z(rows * g as usize * (2 * 1024 + 1) * 4)?, gcnt: z(rows * 4)?, mbits: z(hp.n_vocab.div_ceil(32) * 4)?,
                  fpos: z(16)?, fout: z(16)?, vt1: z(64)?, g }
        };
        println!("q4-opt: hc_f16={} moe_persist={} moe_lpt={} idx_wmma={} fdxfuse={} pfsel={} gdn_pre8h={} suffix={}",
                 crate::models::qwen4::big4::hc_f16_on() as u8, crate::models::qwen4::big4::moe_persist_on() as u8, crate::models::qwen4::big4::moe_lpt_on() as u8,
                 crate::models::qwen4::big4::idx_wmma_mode(), crate::models::qwen4::big4::fdxfuse_on() as u8, pfsel_min(),
                 crate::models::qwen4::big4::gdn_pre8h_on() as u8, crate::core::spec::ngdraft::suffix_on() as u8);
        let cold = if cc.tokens > 0 {
            let pt = crate::core::kvpool::PAGE_TOKENS;
            println!("q4: K/V tiers: {kv_pool} tokens in VRAM + {} in pinned host RAM ({} MB), {} slots per layer, prompt groups of {}",
                     cc.tokens, n_attn * hp.n_head_kv * (kv.hsk(cc.tokens) + kv.hsv(cc.tokens)) >> 20, cc.slots, cc.group);
            Some(cold::Cold::new(h, n_attn, kv_pool / pt, cc.tokens / pt, cc)?)
        } else { None };
        let paged = if paged_on {
            let pg = crate::core::kvpool::PagedKv::new(h, ctx, kv_ctx, (cc.tokens > 0).then(|| (kv_pool / crate::core::kvpool::PAGE_TOKENS, tier_area)), crate::models::qwen4::opts::opts().scorep)?;
            println!("q4: paged KV pool active ({} pages x {} tok, slots={max_slots}, perm={})", pg.ctx_phys / crate::core::kvpool::PAGE_TOKENS, crate::core::kvpool::PAGE_TOKENS, crate::core::kvpool::paged_perm_on() as u8);
            Some(pg)
        } else { None };
        let md = Q4 { g, eps: hp.eps as f32, hp, ks, pk, b4, k, _m: (m, ms), layers, run_layers, plans, blocks, staging, staged: Cell::new(usize::MAX),
                      head, head_mix, embd, b, pb, vit: RefCell::new(None), img_k: None, max_slots, kv_ctx, ctx, nsplit, kv, stream, launches: Cell::new(0), n_gdn, n_attn, plan_mb: total_mb,
                      ple: gather, ple_layer, hcpf_fused: hcpf_fused(), qsa,
                      logits_from: Cell::new(0), qsa_short: Cell::new(false), pos_shift: Cell::new(0), gstride, mtp: mtpw, vb,
                      smp, smp_on: Cell::new(false), paged, cold };
        h.memset(&md.b.err, 0)?;
        md.reset(h)?;
        Ok(md)
    }

    pub fn ple_on(&self) -> bool { self.ple.is_some() }
    /// LM-head rows = logits per token (the vocabulary, or XTX_Q4_TEST_VOCAB)
    pub fn vocab(&self) -> usize { self.head.nrows }

    pub(crate) fn conv_slot_floats(&self) -> usize { self.n_gdn.max(1) * RING * GDN_CONV_CH }
    pub(crate) fn state_slot_floats(&self) -> usize { self.n_gdn.max(1) * self.gstride }
    pub(crate) fn idxr_slot_elems(&self) -> usize { self.n_attn * IDXR_RING * 128 }
    pub(crate) fn hist_slot_i32s(&self) -> usize { self.smp.hmask + 2 }
    pub(crate) fn slot_conv(&self, slot: usize, gi: usize) -> *mut c_void { p(self.b.conv.ptr, (slot * self.n_gdn.max(1) + gi) * sz(RING * GDN_CONV_CH)) }
    pub(crate) fn slot_state(&self, slot: usize, gi: usize) -> *mut c_void { p(self.b.state.ptr, (slot * self.n_gdn.max(1) + gi) * sz(self.gstride)) }
    pub(crate) fn slot_pring(&self, slot: usize) -> *mut c_void { p(self.b.pring.ptr, slot * sz(PRING * HD)) }
    pub(crate) fn slot_idxr(&self, slot: usize, kvl: usize) -> *mut c_void { p(self.b.idxr.ptr, (slot * self.n_attn + kvl) * IDXR_RING * 256) }
    pub(crate) fn slot_pend(&self, slot: usize) -> *mut c_void { p(self.vb().pend.ptr, slot * sz(HD)) }

    fn init_default_sp_slot(&self, h: &Hip, slot: usize) -> Result<()> {
        let mut v = [0f32; 16];
        v[0] = 1.0; // greedy
        v[5] = 1.0; // rep = 1.0 (disabled)
        let bytes: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
        h.h2d_at(&self.smp.sp, slot * 64, &bytes)?;
        let mut vf = v;
        vf[11] = f32::from_bits(1);
        let fbytes: Vec<u8> = vf.iter().flat_map(|x| x.to_le_bytes()).collect();
        h.h2d_at(&self.smp.spfix, slot * 64, &fbytes)
    }

    /// zero the recurrent state, KV cache, PLE history and position (new sequence across all slots)
    pub fn reset(&self, h: &Hip) -> Result<()> {
        h.sync()?;
        let b = &self.b;
        for bf in [&b.conv, &b.state, &b.kc, &b.vc, &b.pos, &b.tok, &b.zero, &b.amx, &b.pring, &b.e, &b.cnt, &b.bar, &b.idxr, &b.idxp, &b.ks, &b.vs, &b.sel, &b.gh] { h.memset(bf, 0)?; }
        h.memset(&self.smp.hist, 0)?;
        if let Some(vb) = &self.vb { h.memset(&vb.pend, 0)?; h.memset(&vb.par, 0)?; }
        if let Some(pg) = &self.paged {
            for sl in 0..self.max_slots { pg.reset_slot(h, sl)?; }
        }
        for sl in 0..self.max_slots { self.init_default_sp_slot(h, sl)?; }
        self.smp_on.set(false);
        self.pos_shift.set(0);
        h.sync()
    }
    pub fn ensure_pages(&self, h: &Hip, slot: usize, up_to_tokens: usize) -> Result<()> {
        if self.cold.is_some() { return self.tier_ensure(h, slot, up_to_tokens); }
        if let Some(pg) = &self.paged { pg.ensure_pages(h, slot, up_to_tokens)?; }
        Ok(())
    }
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn attn_prep_slot(&self, h: &Hip, qkv: *mut c_void, ld: usize, qn: *mut c_void, kn: *mut c_void, kc: *mut c_void, vc: *mut c_void,
                                   posp: *mut c_void, t: usize, q16: *mut c_void, qscale: f32, theta_scale: f32, slot: usize) -> Result<()> {
        if let Some(pg) = &self.paged {
            return h.run(&pg.k.attn_prep_b, (18, t as u32, 1), 256, &mut Args::new().ptr(qkv).i32(ld as i32).ptr(qn).ptr(kn).ptr(kc).ptr(vc).ptr(posp)
                .i32(self.kv_ctx as i32).ptr(q16).i64(fb(qscale)).i64(fb(self.eps)).i64(fb(theta_scale)).i32(self.hp.n_rot as i32)
                .i64(self.kv.hsk(self.kv_ctx) as i64).i64(self.kv.hsv(self.kv_ctx) as i64)
                .i32(self.kv.kq8 as i32).i32(self.kv.vq8 as i32).i32(self.kv.krot as i32).i32(self.kv.vrot as i32).ptr(pg.bt_slot_ptr(slot)));
        }
        self.pk.prep(h, self.kv, qkv, ld, qn, kn, kc, vc, posp, self.kv_ctx, t, q16, qscale, self.eps, theta_scale, self.hp.n_rot)
    }
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn attn_prep(&self, h: &Hip, qkv: *mut c_void, ld: usize, qn: *mut c_void, kn: *mut c_void, kc: *mut c_void, vc: *mut c_void,
                              posp: *mut c_void, t: usize, q16: *mut c_void, qscale: f32, theta_scale: f32) -> Result<()> {
        self.attn_prep_slot(h, qkv, ld, qn, kn, kc, vc, posp, t, q16, qscale, theta_scale, 0)
    }
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn fdq_pf_paged(&self, h: &Hip, q16: *mut c_void, kc: *mut c_void, vc: *mut c_void, ctx: usize, nt: usize, posp: *mut c_void,
                                 nsplit: usize, po: *mut c_void, pml: *mut c_void, pf: crate::core::prefill::Pf) -> Result<()> {
        if let Some(pg) = &self.paged {
            if nt == 0 || nt > BMAX { bail!("decode attention: 1..={} tokens, not {nt}", BMAX); }
            return h.run(&pg.k.fdx[self.kv.tag()], (nt as u32 + pf.2, 2, nsplit as u32), 128, &mut Args::new().ptr(q16)
                .ptr(kc).ptr(vc).i64(self.kv.hsk(ctx) as i64).i64(self.kv.hsv(ctx) as i64).i32(ctx as i32).i32(nt as i32).ptr(posp)
                .i32(nsplit as i32).ptr(po).ptr(pml).ptr(pf.0).i64(pf.1).ptr(pg.bt_slot_ptr(0)));
        }
        self.pk.fdq_pf(h, self.kv, q16, kc, vc, ctx, nt, posp, nsplit, po, pml, pf)
    }
    #[allow(clippy::too_many_arguments)]
    fn fattn_paged_or_slot(&self, h: &Hip, slot: usize, q16: *mut c_void, kc: *mut c_void, vc: *mut c_void, u: usize, posp: *mut c_void, nsplit: usize,
                           po: *mut c_void, pml: *mut c_void) -> Result<()> {
        if let Some(pg) = &self.paged {
            let tag = self.kv.tag();
            let nct = u.div_ceil(2);
            let cw: usize = if nsplit >= 4 { 1 } else { 4 };
            let (gx, gz) = if cw == 4 { (nct.div_ceil(4), nsplit) } else { (nct, nsplit.div_ceil(4)) };
            let plh = unsafe { (pml as *mut f32).add(nsplit * u * 16 * 2) } as *mut c_void;
            let bt = pg.bt_slot_ptr(slot);
            for k in [&pg.k.fattn[tag], &pg.k.fattn_t[tag]] {
                h.run(k, (gx as u32, 2, gz as u32), 128, &mut Args::new().ptr(q16).ptr(kc).ptr(vc).i64(self.kv.hsk(self.kv_ctx) as i64)
                    .i64(self.kv.hsv(self.kv_ctx) as i64).i32(self.kv_ctx as i32).i32(u as i32).ptr(posp).i32(cw as i32).i32(nsplit as i32).ptr(po).ptr(pml)
                    .i32(0).i32(i32::MAX).i32(0).ptr(plh).ptr(bt))?;
            }
            return Ok(());
        }
        self.pk.fattn(h, self.kv, q16, kc, vc, self.kv_ctx, u, posp, nsplit, po, pml)
    }
    #[allow(clippy::too_many_arguments)]
    fn fattn_qsa_paged_or_slot(&self, h: &Hip, slot: usize, q16: *mut c_void, kc: *mut c_void, vc: *mut c_void, u: usize, posp: *mut c_void,
                               po: *mut c_void, pml: *mut c_void, qmask: *mut c_void, qnw: usize) -> Result<()> {
        if let Some(pg) = &self.paged {
            let tag = self.kv.tag();
            let nct = u.div_ceil(2);
            let plh = unsafe { (pml as *mut f32).add(u * 16 * 2) } as *mut c_void;
            let bt = pg.bt_slot_ptr(slot);
            for k in [&pg.k.fattn_qsa[tag], &pg.k.fattn_qsa_t[tag]] {
                h.run(k, (nct.div_ceil(4) as u32, 2, 1), 128, &mut Args::new().ptr(q16).ptr(kc).ptr(vc).i64(self.kv.hsk(self.kv_ctx) as i64)
                    .i64(self.kv.hsv(self.kv_ctx) as i64).i32(self.kv_ctx as i32).i32(u as i32).ptr(posp).i32(4).i32(1).ptr(po).ptr(pml)
                    .i32(0).i32(i32::MAX).i32(0).ptr(plh).ptr(qmask).i32(qnw as i32).ptr(bt))?;
            }
            return Ok(());
        }
        self.pk.fattn_qsa(h, self.kv, q16, kc, vc, self.kv.hsk(self.kv_ctx), self.kv.hsv(self.kv_ctx), self.kv_ctx, u, posp, po, pml, qmask, qnw)
    }
    #[allow(clippy::too_many_arguments)]
    fn b_idx_score_run_slot(&self, h: &Hip, slot: usize, pool: *mut c_void, qidx: *mut c_void, t0: usize, nt: usize, npool: usize, lds: usize, scores: *mut c_void) -> Result<()> {
        let _o = prof::op(|| Op::new("idx_score").lt("qsa").tok(nt));
        if let Some(pg) = &self.paged {
            let ks = if crate::models::qwen4::big4::idx_wmma_mode() == 2 { &pg.k.q4b_idx_score_wmma2 } else { &pg.k.q4b_idx_score_wmma1 };
            return self.run(h, ks, (npool.div_ceil(128) as u32, nt.div_ceil(32) as u32, 1), 256, &mut Args::new().ptr(pool)
                .ptr(qidx).i32(t0 as i32).i32(nt as i32).i32(npool as i32).i32(lds as i32).ptr(scores).ptr(pg.bt_slot_ptr(slot)));
        }
        let (ks, gx, gy) = match crate::models::qwen4::big4::idx_wmma_mode() {
            1 => (&self.b4.b_idx_score_wmma1, npool.div_ceil(128), nt.div_ceil(32)),
            2 => (&self.b4.b_idx_score_wmma2, npool.div_ceil(128), nt.div_ceil(32)),
            _ => (if idxs5_on() { &self.k.b_idx_score5 } else { &self.k.b_idx_score3 }, npool.div_ceil(96), nt.div_ceil(32)),
        };
        self.run(h, ks, (gx as u32, gy as u32, 1), 256, &mut Args::new().ptr(pool)
            .ptr(qidx).i32(t0 as i32).i32(nt as i32).i32(npool as i32).i32(lds as i32).ptr(scores))
    }
    pub fn sync_slot_gdn_bank0(&self, h: &Hip, slot: usize) -> Result<()> {
        if self.gstride <= GSTATE || self.n_gdn == 0 { return Ok(()); }
        for gi in 0..self.n_gdn {
            let bank0 = self.slot_state(slot, gi);
            let bank1 = p(bank0, sz(GSTATE));
            h.d2d_async(bank0, bank1, sz(GSTATE))?;
        }
        Ok(())
    }
    pub fn state_regions(&self) -> Vec<(*mut c_void, usize)> { self.state_regions_slot(0) }
    pub fn page_bytes(&self) -> usize {
        if self.paged.is_none() { return 0; }
        let k_ph = if self.kv.kq8 { 64 * 256 + 64 * 16 } else { 64 * 512 };
        let v_ph = if self.kv.vq8 { 64 * 256 + 64 * 16 } else { 64 * 512 };
        let idx_pl = if self.qsa { 16 * 256 } else { 0 };
        self.n_attn * (self.hp.n_head_kv * (k_ph + v_ph) + idx_pl)
    }
    pub fn page_regions(&self, pg: u32) -> Vec<(*mut c_void, usize)> {
        let mut v = vec![];
        if self.paged.is_none() { return v; }
        let b = &self.b;
        let (hk, hv) = (self.kv.hsk(self.kv_ctx), self.kv.hsv(self.kv_ctx));
        let pg = pg as usize;
        for l in 0..self.n_attn {
            for kv in 0..self.hp.n_head_kv {
                let kh = p(b.kc.ptr, (l * self.hp.n_head_kv + kv) * hk);
                let vh = p(b.vc.ptr, (l * self.hp.n_head_kv + kv) * hv);
                if self.kv.kq8 {
                    v.push((p(kh, pg * 64 * 256), 64 * 256));
                    v.push((p(p(kh, self.kv_ctx * 256), pg * 64 * 16), 64 * 16));
                } else {
                    v.push((p(kh, pg * 64 * 512), 64 * 512));
                }
                if self.kv.vq8 {
                    v.push((p(vh, pg * 64 * 256), 64 * 256));
                    v.push((p(p(vh, self.kv_ctx * 256), pg * 64 * 16), 64 * 16));
                } else {
                    v.push((p(vh, pg * 64 * 512), 64 * 512));
                }
            }
            if self.qsa {
                v.push((p(p(b.idxp.ptr, l * self.kv_ctx / 4 * 256), pg * 16 * 256), 16 * 256));
            }
        }
        v
    }
    pub fn copy_page_buf(&self, h: &Hip, pg: u32, buf: *mut c_void, save: bool) -> Result<()> {
        let mut off = 0usize;
        for (dp, len) in self.page_regions(pg) {
            if save { h.d2d_async(p(buf, off), dp, len)?; } else { h.d2d_async(dp, p(buf, off), len)?; }
            off += len;
        }
        h.stream_sync()
    }
    pub fn kv_regions_with_tail(&self, full_pages: &[u32], tail_buf: Option<*mut c_void>) -> Vec<(*mut c_void, usize)> {
        let mut v = vec![];
        if self.paged.is_none() { return v; }
        let b = &self.b;
        let (hk, hv) = (self.kv.hsk(self.kv_ctx), self.kv.hsv(self.kv_ctx));
        let runs = crate::core::kvpool::KvPool::coalesce_runs(full_pages);
        let mut tail_off = 0usize;
        let mut push_sub = |base: *mut c_void, per_page: usize| {
            for &(sp, np) in &runs {
                v.push((p(base, sp as usize * per_page), np as usize * per_page));
            }
            if let Some(tb) = tail_buf {
                v.push((p(tb, tail_off), per_page));
                tail_off += per_page;
            }
        };
        for l in 0..self.n_attn {
            for kv in 0..self.hp.n_head_kv {
                let kh = p(b.kc.ptr, (l * self.hp.n_head_kv + kv) * hk);
                let vh = p(b.vc.ptr, (l * self.hp.n_head_kv + kv) * hv);
                if self.kv.kq8 {
                    push_sub(kh, 64 * 256);
                    push_sub(p(kh, self.kv_ctx * 256), 64 * 16);
                } else {
                    push_sub(kh, 64 * 512);
                }
                if self.kv.vq8 {
                    push_sub(vh, 64 * 256);
                    push_sub(p(vh, self.kv_ctx * 256), 64 * 16);
                } else {
                    push_sub(vh, 64 * 512);
                }
            }
            if self.qsa {
                push_sub(p(b.idxp.ptr, l * self.kv_ctx / 4 * 256), 16 * 256);
            }
        }
        v
    }
    pub fn paged_stats(&self) -> Option<crate::core::kvpool::KvPoolStats> {
        self.paged.as_ref().map(|pg| pg.stats())
    }
    pub fn slot_page_counts(&self, slot: usize) -> (usize, usize) {
        self.paged.as_ref().map(|pg| pg.slot_page_counts(slot)).unwrap_or((0, 0))
    }
    pub fn slot_pages_snapshot(&self, slot: usize) -> Vec<u32> {
        self.paged.as_ref().map(|pg| pg.pool.borrow().slot_pages(slot).to_vec()).unwrap_or_default()
    }
    pub fn has_prefix(&self, tokens: &[i32]) -> bool {
        self.paged.as_ref().map(|pg| pg.has_prefix(tokens)).unwrap_or(false)
    }
    pub fn lookup_prefix(&self, tokens: &[i32]) -> Option<Vec<u32>> {
        self.paged.as_ref().and_then(|pg| pg.lookup_prefix(tokens))
    }
    pub fn active_prefix_pages(&self, tokens: &[i32]) -> usize {
        self.paged.as_ref().map(|pg| pg.active_prefix_pages(tokens)).unwrap_or(0)
    }
    pub fn loses_prefix(&self, tokens: &[i32], n: usize, keep: &[i32]) -> bool {
        self.paged.as_ref().map(|pg| pg.loses_prefix(tokens, n, keep)).unwrap_or(true)
    }
    pub fn register_full_pages(&self, slot: usize, tokens: &[i32]) {
        if let Some(pg) = &self.paged { pg.register_full_pages(slot, tokens); }
    }
    pub fn match_prefix(&self, h: &Hip, slot: usize, tokens: &[i32]) -> Result<usize> {
        if self.cold.is_some() { return self.tier_match(h, slot, tokens); }
        match &self.paged { Some(pg) => pg.match_prefix(h, slot, tokens), None => Ok(0) }
    }
    pub fn available_pages(&self) -> usize {
        self.paged.as_ref().map(|pg| pg.available_pages()).unwrap_or(0)
    }
    pub fn slot_reclaimable_pages(&self, slot: usize) -> usize {
        self.paged.as_ref().map(|pg| pg.slot_reclaimable_pages(slot)).unwrap_or(0)
    }
    pub fn total_pages(&self) -> usize {
        self.paged.as_ref().map(|pg| pg.total_pages()).unwrap_or(0)
    }
    pub fn read_i32(&self, h: &Hip, which: &str) -> Result<i32> {
        let mut v = [0u8; 4];
        h.d2h(&mut v, if which == "pos" { &self.b.pos } else { &self.b.tok })?;
        Ok(i32::from_le_bytes(v))
    }

    fn block(&self, h: &Hip, i: usize) -> Result<*mut c_void> {
        if let Some(b) = &self.blocks[i] { return Ok(b.ptr); }
        let st = self.staging.as_ref().context("block not resident")?;
        if self.staged.get() != i {
            h.sync()?;
            for &(dst, ti, so, len) in &self.plans[i].copies { h.h2d_ptr(p(st.ptr, dst), &self.g.bytes(&self.g.tensors[ti])[so..so + len])?; }
            for (dst, v) in &self.plans[i].host { h.h2d_ptr(p(st.ptr, *dst), v)?; }
            self.staged.set(i);
        }
        Ok(st.ptr)
    }
    /// device guard flags (kernels/models/qwen4/q4.hip q4_tok): error if any guard fired since the model was built
    pub fn check_err(&self, h: &Hip, at: &str) -> Result<()> {
        h.sync()?;
        let mut v = [0u8; 4];
        h.d2h(&mut v, &self.b.err)?;
        let e = u32::from_le_bytes(v);
        if e != 0 { bail!("device guard fired ({at}): flags {e:#x} (bit 0: token id outside the vocabulary, clamped to 0)"); }
        Ok(())
    }
    /// plan / block index of layer il (the MTP block, il = n_layer, is plans[n_layer + 2])
    fn lblock(&self, il: usize) -> usize { if il == self.hp.n_layer() { il + 2 } else { il } }
    fn run(&self, h: &Hip, k: &Kernel, grid: (u32, u32, u32), block: u32, a: &mut Args) -> Result<()> {
        self.launches.set(self.launches.get() + 1);
        h.run(k, grid, block, a)
    }
    #[allow(clippy::too_many_arguments)]
    fn gemv(&self, h: &Hip, base: *mut c_void, m: &Mat, xq: *mut c_void, xd: *mut c_void, y: *mut c_void) -> Result<()> {
        self.launches.set(self.launches.get() + 1);
        let q = m.q.unwrap();
        let ga = GemvArgs { w: p(base, m.off), k: m.k, nrows: m.nrows, expert_stride: 0, ids: null(), nslots: 1, x_stride: 0 };
        self.ks.gemv_raw(h, q, QKernels::default_cfg(q, m.k), &ga, xq, xd, y)
    }
    fn gemv_f32(&self, h: &Hip, base: *mut c_void, m: &Mat, x: *mut c_void, y: *mut c_void) -> Result<()> {
        self.launches.set(self.launches.get() + 1);
        let ga = GemvArgs { w: p(base, m.off), k: m.k, nrows: m.nrows, expert_stride: 0, ids: null(), nslots: 1, x_stride: 0 };
        self.ks.gemv_f32x_raw(h, m.q.unwrap(), &ga, x, y)
    }
    #[allow(clippy::too_many_arguments)]
    fn moe_shared(&self, h: &Hip, base: *mut c_void, m: &Mat, xq: *mut c_void, xd: *mut c_void, y: *mut c_void, xs: usize,
                  ms: &Mat, xqs: *mut c_void, xds: *mut c_void, ys: *mut c_void) -> Result<()> {
        let ga = GemvArgs { w: p(base, m.off), k: m.k, nrows: m.nrows, expert_stride: m.estride, ids: self.b.ids.ptr, nslots: 8, x_stride: xs };
        let n = self.ks.gemv_moe_shared(h, m.q.unwrap(), &ga, xq, xd, y, 0, ms.q.unwrap(), p(base, ms.off), ms.k, ms.nrows, xqs, xds, ys, 1, ms.k, ms.nrows)?;
        self.launches.set(self.launches.get() + n);
        Ok(())
    }

    /// hc_combine of the pending block output (na rows of b.y, weights wts, scatter weights from li; na = 0: none) +
    /// grouped norm of R with the norm at base+norm -> b.xnf / xnq / xnd
    #[allow(clippy::too_many_arguments)]
    fn hc_norm(&self, h: &Hip, r: *mut c_void, na: i32, wts: *mut c_void, li: *mut c_void, nw: *mut c_void) -> Result<()> {
        let b = &self.b;
        self.run(h, &self.k.hc_norm, (HC as u32, 1, 1), 256, &mut Args::new().ptr(r).buf(&b.y).ptr(wts).i32(na).ptr(li).ptr(nw)
            .buf(&b.xnf).buf(&b.xnq).buf(&b.xnd).i64(fb(self.eps)))
    }
    /// the rest of a mixer after hc_norm: down(+inject) GEMV -> li, silu -> up GEMV -> sigmoid-gated stream mean -> b.mf/mq/md
    fn mix_rest(&self, h: &Hip, base: *mut c_void, mx: &Mixer, li: &DevBuf) -> Result<()> {
        let b = &self.b;
        {
            let _o = prof::op(|| wop("hc_down", &mx.down).lt("hc"));
            self.gemv(h, base, &mx.down, b.xnq.ptr, b.xnd.ptr, li.ptr)?;
        }
        let _o = prof::op(|| Op::new("hc_lo").lt("hc"));
        self.run(h, &self.k.hc_lo, (1, 1, 1), 256, &mut Args::new().buf(li).buf(&b.lq).buf(&b.ld).buf(&b.lf))?;
        let _o = prof::op(|| wop("hc_up", &mx.up).lt("hc"));
        self.gemv(h, base, &mx.up, b.lq.ptr, b.ld.ptr, b.gate.ptr)?;
        let _o = prof::op(|| Op::new("hc_mix").lt("hc"));
        self.run(h, &self.k.hc_mix, (1, 1, 1), 256, &mut Args::new().buf(&b.xnf).buf(&b.gate).buf(&b.mf).buf(&b.mq).buf(&b.md))
    }

    /// XTX_Q4_HCFUSE: 0 = q4_hc_pre, q4_hc_down, q4_up_mix as three launches; 1 = q4_hc_pre_down + q4_up_mix; 2 (default) =
    /// q4_mixer, one launch with two grid barriers; 3 (default) = q4_mixer + the router as its fourth phase (FFN mixers)
    fn hcfuse(mx: &Mixer) -> u8 {
        let l = opts().hcfuse;
        if mx.down.nrows.div_ceil(4) < HD / 128 { return 0; }
        if l >= 2 && mx.down.nrows > 512 { 1 } else { l.min(3) }
    }
    fn fusable(mx: &Mixer) -> bool {
        mx.down.q == Some(QType::Q8_0) && mx.up.q == Some(QType::Q8_0) && mx.down.k == HD && mx.up.k == 256 && mx.up.nrows == HD
    }
    /// a whole mixer: hc_combine of the pending output (na rows of b.y, weights wts, scatter weights from li_prev) + grouped
    /// norm + down(+inject) -> li, then lo / up / sigmoid-gated mean -> b.mf / mq / md. Fused: 2 launches, else 5.
    #[allow(clippy::too_many_arguments)]
    fn mixer(&self, h: &Hip, base: *mut c_void, mx: &Mixer, li: &DevBuf, r: *mut c_void, na: i32, wts: *mut c_void, li_prev: *mut c_void, rt: Option<&Layer>) -> Result<bool> {
        // the fused kernels are Q8_0-only (trunk); the MTP block's Q4_K mixers take the 5-launch sequence
        if !Self::fusable(mx) {
            {
                let _o = prof::op(|| Op::new("hc_norm").lt("hc"));
                self.hc_norm(h, r, na, wts, li_prev, p(base, mx.norm))?;
            }
            self.mix_rest(h, base, mx, li)?;
            return Ok(false);
        }
        let b = &self.b;
        let lvl = Self::hcfuse(mx);
        if lvl >= 2 {
            // level 3: the FFN mixer also runs the router (rt = the layer); the caller skips its router launch
            let rtl = rt.filter(|ly| lvl >= 3 && router_fusable(&ly.router));
            let (wr, cnt) = match rtl { Some(ly) => (p(base, ly.router.off), b.cnt.ptr), None => (null(), null()) };
            let _o = prof::op(|| wop("hc_mixer", &mx.down).lt("hc"));
            self.run(h, &self.k.mixer, (64, 1, 1), 256, &mut Args::new().ptr(p(base, mx.down.off)).i32(mx.down.nrows as i32).ptr(r).buf(&b.y)
                .ptr(p(b.y.ptr, sz(8 * D))).i32(0).ptr(wts).i32(na).ptr(li_prev).ptr(p(base, mx.norm)).buf(&b.xnq).buf(&b.xnd).buf(&b.part)
                .i64(fb(self.eps)).buf(li).ptr(p(base, mx.up.off)).buf(&b.mf).buf(&b.mq).buf(&b.md).buf(&b.bar).buf(&b.err)
                .ptr(wr).buf(&b.router).buf(&b.ids).buf(&b.wts).ptr(cnt))?;
            return Ok(rtl.is_some());
        }
        if lvl == 1 {
            let _o = prof::op(|| wop("hc_pre_down", &mx.down).lt("hc"));
            let g = mx.down.nrows.div_ceil(4) as u32;
            self.run(h, &self.k.hc_pre_down, (g, 1, 1), 128, &mut Args::new().ptr(p(base, mx.down.off)).i32(mx.down.nrows as i32).ptr(r).buf(&b.y)
                .ptr(p(b.y.ptr, sz(8 * D))).i32(0).ptr(wts).i32(na).ptr(li_prev).ptr(p(base, mx.norm)).buf(&b.xnq).buf(&b.xnd).buf(&b.part)
                .i64(fb(self.eps)).buf(li).buf(&b.bar).buf(&b.err))?;
        } else {
            self.hc_pre(h, r, na, wts, li_prev, p(base, mx.norm))?;
            let _o = prof::op(|| wop("hc_down", &mx.down).lt("hc"));
            let g = mx.down.nrows.div_ceil(4) as u32;
            self.run(h, &self.k.hc_down, (g, 1, 1), 128, &mut Args::new().ptr(p(base, mx.down.off)).i32(mx.down.nrows as i32).buf(&b.xnq)
                .buf(&b.xnd).buf(&b.part).i64(fb(self.eps)).buf(li))?;
        }
        let _o = prof::op(|| wop("hc_up", &mx.up).lt("hc"));
        self.run(h, &self.k.up_mix, ((D / 32) as u32, 1, 1), 256, &mut Args::new().buf(li).ptr(p(base, mx.up.off)).ptr(r).ptr(p(base, mx.norm))
            .buf(&b.part).i64(fb(self.eps)).buf(&b.mf).buf(&b.mq).buf(&b.md))?;
        Ok(false)
    }

    /// the decode attention reads the layer caches through the selection list (no gather launch): f16 KV only
    fn selatt_direct(&self) -> bool { selatt_dec() }

    /// QSA for the token at `pos` of attention layer ly (K / V of the token already stored): indexer projections, raw /
    /// pooled indexer keys + roped query, pool scores, top-k selection -> b.sel, gather of the selected groups -> b.ks / b.vs
    #[allow(clippy::too_many_arguments)]
    fn qsa_select(&self, h: &Hip, base: *mut c_void, ly: &Layer, pos: *mut c_void, theta_scale: f32, kcl: *mut c_void, vcl: *mut c_void,
                  mf: *mut c_void, pre: bool) -> Result<()> {
        let b = &self.b;
        let (ctx, kvl) = (self.kv_ctx, ly.kv_idx);
        let (raw, pool) = (p(b.idxr.ptr, kvl * IDXR_RING * 256), p(b.idxp.ptr, kvl * ctx / 4 * 256));
        // pre: the indexer projection and idx_prep already ran (q4_attn_idx_prep, fused with attn_prep)
        if !pre {
            {
                let _o = prof::op(|| wop("idx_proj", &ly.idx).lt("qsa"));
                self.gemv_f32(h, base, &ly.idx, mf, b.iproj.ptr)?;
            }
            let _o = prof::op(|| Op::new("idx_prep").lt("qsa"));
            if let Some(pg) = &self.paged {
                self.run(h, &pg.k.q4_idx_prep, (1, 1, 1), 512, &mut Args::new().buf(&b.iproj).ptr(p(base, ly.ikn)).ptr(p(base, ly.iqn)).ptr(raw).ptr(pool)
                    .ptr(pos).buf(&b.qidx).i64(fb(self.eps)).i64(fb(theta_scale)).i32(self.hp.n_rot as i32).ptr(pg.bt_slot_ptr(0)))?;
            } else {
                self.run(h, &self.k.idx_prep, (1, 1, 1), 512, &mut Args::new().buf(&b.iproj).ptr(p(base, ly.ikn)).ptr(p(base, ly.iqn)).ptr(raw).ptr(pool)
                    .ptr(pos).buf(&b.qidx).i64(fb(self.eps)).i64(fb(theta_scale)).i32(self.hp.n_rot as i32))?;
            }
        }
        // short context: the indexer caches are maintained, the selection (every pool + the tail) is the whole prefix
        if self.qsa_short.get() { return Ok(()); }
        let topk = self.hp.idx_top_k / self.hp.kpool;
        if scsel_on() {
            let _o = prof::op(|| Op::new("idx_scsel").lt("qsa").bytes(256 * 64));
            if let Some(pg) = &self.paged {
                self.run(h, &pg.k.q4v_idx_scsel[0], (scsel_g(), 1, 1), 1024, &mut Args::new().ptr(pool).buf(&b.qidx).ptr(pos).buf(&b.scores).i32(0).i32(topk as i32)
                    .buf(&b.sel).i32(0).buf(&b.gh).ptr(p(b.gh.ptr, SCSEL_CNT)).buf(&b.err).ptr(pg.bt_slot_ptr(0)))?;
            } else {
                self.run(h, &self.k.scsel[0], (scsel_g(), 1, 1), 1024, &mut Args::new().ptr(pool).buf(&b.qidx).ptr(pos).buf(&b.scores).i32(0).i32(topk as i32)
                    .buf(&b.sel).i32(0).buf(&b.gh).ptr(p(b.gh.ptr, SCSEL_CNT)).buf(&b.err))?;
            }
        } else {
            let _o = prof::op(|| Op::new("idx_score").lt("qsa").bytes(256 * 64));
            if let Some(pg) = &self.paged {
                self.run(h, &pg.k.q4v_idx_score_bn[0], (spec::vscore_g(), 1, 1), 256, &mut Args::new().ptr(pool).buf(&b.qidx).ptr(pos).buf(&b.scores)
                    .i32(0).i32(1).ptr(pg.bt_slot_ptr(0)))?;
            } else if spec::vscore_enabled() {
                self.run(h, &self.k.idx_score_b1, (spec::vscore_g(), 1, 1), 256, &mut Args::new().ptr(pool).buf(&b.qidx).ptr(pos).buf(&b.scores).i32(0).i32(1))?;
            } else {
                self.run(h, &self.k.idx_score, ((ctx / 4).div_ceil(8) as u32, 1, 1), 256, &mut Args::new().ptr(pool).buf(&b.qidx).ptr(pos).buf(&b.scores))?;
            }
            let _o = prof::op(|| Op::new("idx_select").lt("qsa"));
            if let Some(pg) = &self.paged {
                self.run(h, &pg.k.q4_idx_select3, (1, 1, 1), 1024, &mut Args::new().buf(&b.scores).ptr(pos).i32(topk as i32)
                    .buf(&b.sel).ptr(pg.bt_slot_ptr(0)))?;
            } else {
                self.run(h, &self.k.idx_select, (1, 1, 1), 1024, &mut Args::new().buf(&b.scores).ptr(pos).i32(topk as i32).buf(&b.sel))?;
            }
        }
        self.promote(h, p(b.sel.ptr, 0), 1, kvl, kcl, vcl, false)?;
        if self.selatt_direct() { return Ok(()); }
        let _o = prof::op(|| Op::new("kv_gather").lt("qsa"));
        self.run(h, &self.k.kv_gather, ((topk + 1) as u32, 2, 1), 64, &mut Args::new().ptr(kcl).ptr(vcl).i64(self.kv.hsk(ctx) as i64)
            .i64(self.kv.hsv(ctx) as i64).buf(&b.sel).buf(&b.ks).buf(&b.vs).i64(self.kv.hsk(QSA_SCR) as i64).i64(self.kv.hsv(QSA_SCR) as i64))
    }

    /// attention of one token after its K / V are stored (decode, and per token in the MTP verify): QSA selection (or the
    /// cache itself), split attention, merge with the output gate -> of / oq / od (mf: the token's mixed input, q16: its
    /// roped query, proj: its q / gate projection row)
    #[allow(clippy::too_many_arguments)]
    fn attn_tok(&self, h: &Hip, base: *mut c_void, ly: &Layer, pos: *mut c_void, theta_scale: f32, kcl: *mut c_void, vcl: *mut c_void,
                mf: *mut c_void, q16: *mut c_void, proj: *mut c_void, of: *mut c_void, oq: *mut c_void, od: *mut c_void, pre: bool) -> Result<()> {
        let b = &self.b;
        let per_key = (self.hp.n_head_kv * (self.kv.hsk(1) + self.kv.hsv(1))) as u64;
        // QSA: indexer, top-k pools + tail -> compact K / V scratch; the decode attention runs over the scratch with the
        // selection's last cell as its position (dense attention: the cache itself, the token position)
        // short-context fast path: the same keys in the same order (the scratch would be a prefix copy of the cache),
        // the same split count as the scratch, the token position = the selection's last cell: bit-identical
        let (akc, avc, actx, apos, ansplit) = if self.qsa {
            self.qsa_select(h, base, ly, pos, theta_scale, kcl, vcl, mf, pre)?;
            if self.qsa_short.get() { (kcl, vcl, self.kv_ctx, pos, qsa_nsp()) } else { (b.ks.ptr, b.vs.ptr, QSA_SCR, p(b.sel.ptr, 4), qsa_nsp()) }
        } else { (kcl, vcl, self.kv_ctx, pos, self.nsplit) };
        let _o = prof::op(|| Op::new("attn").kv(per_key, 1, crate::core::shared::ATT_FPK, apos));
        self.launches.set(self.launches.get() + 1);
        if self.qsa && !self.qsa_short.get() && self.selatt_direct() {
            self.pk.fdxs_sel(h, self.kv, q16, kcl, vcl, self.kv.hsk(self.kv_ctx), self.kv.hsv(self.kv_ctx), self.kv_ctx, 1, apos, 0, b.sel.ptr, 0, ansplit, b.po.ptr, b.pml.ptr,
                             att_pf(base, &ly.wo, ansplit))?;
        } else {
            self.fdq_pf_paged(h, q16, akc, avc, actx, 1, apos, ansplit, b.po.ptr, b.pml.ptr, att_pf(base, &ly.wo, ansplit))?;
        }
        let _o = prof::op(|| Op::new("attn_merge"));
        self.run(h, &self.pk.merge, (16, 1, 1), 256, &mut Args::new().buf(&b.po).buf(&b.pml).i32(ansplit as i32).i32(1).ptr(apos)
            .ptr(proj).i32(0).ptr(of).ptr(null()).ptr(oq).ptr(od).i32(self.kv.vrot as i32))
    }

    /// combine of the pending output into R (na rows of b.y; na = 0: none) + q8 of R * norm + per-wave sums of squares
    fn hc_pre(&self, h: &Hip, r: *mut c_void, na: i32, wts: *mut c_void, li_prev: *mut c_void, nw: *mut c_void) -> Result<()> {
        let b = &self.b;
        let _o = prof::op(|| Op::new("hc_pre").lt("hc"));
        self.run(h, &self.k.hc_pre, ((HD / 256) as u32, 1, 1), 256, &mut Args::new().ptr(r).buf(&b.y).ptr(p(b.y.ptr, sz(8 * D))).i32(0).ptr(wts).i32(na).ptr(li_prev).ptr(nw)
            .buf(&b.xnq).buf(&b.xnd).buf(&b.part))
    }

    /// PLE rows (16 x 72 bytes at `rows`: host-mapped or device) -> e, [key | value] projection, the PLE block on R
    fn ple_block(&self, h: &Hip, base: *mut c_void, pl: &Ple, r: *mut c_void, pos: *mut c_void, rows: *mut c_void, dbg: bool) -> Result<()> {
        let b = &self.b;
        let _o = prof::op(|| Op::new("ple_deq").lt("ple"));
        self.run(h, &self.k.ple_deq, (1, 1, 1), 64, &mut Args::new().ptr(rows).buf(&b.e))?;
        let _o = prof::op(|| wop("ple_kv", &pl.kv).lt("ple"));
        self.gemv_f32(h, base, &pl.kv, b.e.ptr, b.pkv.ptr)?;
        self.ple_core(h, base, pl, r, pos, b.pkv.ptr, dbg)
    }
    /// ple_deq of one token's PLE row into the f32 embedding vector `e` (D floats)
    fn ple_deq_to(&self, h: &Hip, rows: *mut c_void, e: *mut c_void) -> Result<()> {
        let _o = prof::op(|| Op::new("ple_deq").lt("ple"));
        self.run(h, &self.k.ple_deq, (1, 1, 1), 64, &mut Args::new().ptr(rows).ptr(e))
    }
    /// the PLE block proper, with the token's projection pkv (HD + D floats) already computed
    fn ple_core(&self, h: &Hip, base: *mut c_void, pl: &Ple, r: *mut c_void, pos: *mut c_void, pkv: *mut c_void, dbg: bool) -> Result<()> {
        let b = &self.b;
        let _o = prof::op(|| Op::new("ple_block").lt("ple"));
        self.run(h, &self.k.ple_block, (HC as u32, 1, 1), 256, &mut Args::new().ptr(r).ptr(pkv).ptr(p(base, pl.nk)).ptr(p(base, pl.nq))
            .ptr(p(base, pl.nc)).ptr(p(base, pl.cw)).buf(&b.pring).ptr(pos).i64(fb(self.eps)).ptr(if dbg { b.pdbg.ptr } else { null() }))
    }

    /// one trunk layer for the token whose residual is at r (position at pos). On entry b.y / `pend` hold the previous
    /// layer's MoE output (na = 9) not yet combined into R (pend = None: R is complete, e.g. after the embedding).
    /// Leaves its own MoE output pending in b.y (combined by the next layer's / the head's hc_norm with b.li_f).
    #[allow(clippy::too_many_arguments)]
    fn layer(&self, h: &Hip, il: usize, r: *mut c_void, pos: *mut c_void, prev: Option<usize>, rows: *mut c_void, ple_dbg: bool, d: &mut dyn FnMut(String, *mut c_void, usize) -> Result<()>) -> Result<()> {
        let (b, ly) = (&self.b, &self.layers[il]);
        let base = self.block(h, self.lblock(il))?;
        let _l = prof::layer(il as i32, if ly.attn { "attn" } else { "gdn" });
        let na = if prev.is_some() { 9 } else { 0 };
        // PLE (before the attention mixer): complete R first, then the PLE block, then the mixer norm alone
        if let Some(pl) = &ly.ple {
            self.hc_pre(h, r, na, b.wts.ptr, b.li_f.ptr, p(base, ly.mix_a.norm))?;
            if let Some(pl) = prev { d(format!("l_last-{pl}"), r, HD)?; }
            self.ple_block(h, base, pl, r, pos, rows, ple_dbg)?;
            d("ple_embd".into(), b.e.ptr, D)?;
            d(format!("ple_gate-{il}"), b.pdbg.ptr, 4)?;
            d(format!("ple_gated_value-{il}"), p(b.pdbg.ptr, 16), HD)?;
            d(format!("ple_conv_out-{il}"), p(b.pdbg.ptr, 16 + HD * 4), HD)?;
            d(format!("ple_out-{il}"), r, HD)?;
            self.mixer(h, base, &ly.mix_a, &b.li_a, r, 0, null(), null(), None)?;
        } else {
            self.mixer(h, base, &ly.mix_a, &b.li_a, r, na, b.wts.ptr, b.li_f.ptr, None)?;
            if let Some(pl) = prev { d(format!("l_last-{pl}"), r, HD)?; }
        }
        d(format!("hc_mixed_attn-{il}"), b.mf.ptr, D)?;
        if ly.attn {
            let _o = prof::op(|| wop("attn_qkv", &ly.qkv));
            self.proj_qkv(h, base, ly, b.mq.ptr, b.md.ptr, b.proj.ptr, 1)?;
            let kvl = ly.kv_idx;
            let (kcl, vcl) = (p(b.kc.ptr, kvl * self.hp.n_head_kv * self.kv.hsk(self.kv_ctx)), p(b.vc.ptr, kvl * self.hp.n_head_kv * self.kv.hsv(self.kv_ctx)));
            let theta_scale = (self.hp.rope_base as f32).powf(-2.0 / self.hp.n_rot as f32);
            let fused = self.qsa && qsafuse_on() && !self.kv.vq4;
            if fused {
                // indexer projection, then attn_prep + idx_prep in one launch (independent buffers: bit-identical)
                {
                    let _o = prof::op(|| wop("idx_proj", &ly.idx).lt("qsa"));
                    self.gemv_f32(h, base, &ly.idx, b.mf.ptr, b.iproj.ptr)?;
                }
                let (raw, pool) = (p(b.idxr.ptr, ly.kv_idx * IDXR_RING * 256), p(b.idxp.ptr, ly.kv_idx * self.kv_ctx / 4 * 256));
                let _o = prof::op(|| Op::new("attn_prep"));
                self.launches.set(self.launches.get() + 1);
                if let Some(pg) = &self.paged {
                    self.run(h, &pg.k.q4_attn_idx_prep, (19, 1, 1), 512, &mut Args::new().buf(&b.proj).i32(QKV_ROWS as i32).ptr(p(base, ly.qn)).ptr(p(base, ly.kn)).ptr(kcl).ptr(vcl)
                        .ptr(pos).buf(&b.q16).i64(fb(1.0 / (self.hp.head_dim as f32).sqrt())).i64(fb(self.eps)).i64(fb(theta_scale)).i32(self.hp.n_rot as i32)
                        .i64(self.kv.hsk(self.kv_ctx) as i64).i64(self.kv.hsv(self.kv_ctx) as i64).buf(&b.iproj).ptr(p(base, ly.ikn)).ptr(p(base, ly.iqn)).ptr(raw).ptr(pool)
                        .ptr(pos).buf(&b.qidx)
                        .i32(self.kv_ctx as i32).i32(self.kv.kq8 as i32).i32(self.kv.vq8 as i32).i32(self.kv.krot as i32).i32(self.kv.vrot as i32).ptr(pg.bt_slot_ptr(0)))?;
                } else {
                    self.run(h, &self.k.attn_idx_prep, (19, 1, 1), 512, &mut Args::new().buf(&b.proj).i32(QKV_ROWS as i32).ptr(p(base, ly.qn)).ptr(p(base, ly.kn)).ptr(kcl).ptr(vcl)
                        .ptr(pos).buf(&b.q16).i64(fb(1.0 / (self.hp.head_dim as f32).sqrt())).i64(fb(self.eps)).i64(fb(theta_scale)).i32(self.hp.n_rot as i32)
                        .i64(self.kv.hsk(self.kv_ctx) as i64).i64(self.kv.hsv(self.kv_ctx) as i64).buf(&b.iproj).ptr(p(base, ly.ikn)).ptr(p(base, ly.iqn)).ptr(raw).ptr(pool)
                        .ptr(pos).buf(&b.qidx)
                        .i32(self.kv_ctx as i32).i32(self.kv.kq8 as i32).i32(self.kv.vq8 as i32).i32(self.kv.krot as i32).i32(self.kv.vrot as i32))?;
                }
            } else {
                let _o = prof::op(|| Op::new("attn_prep"));
                self.launches.set(self.launches.get() + 1);
                self.attn_prep(h, b.proj.ptr, QKV_ROWS, p(base, ly.qn), p(base, ly.kn), kcl, vcl, pos, 1, b.q16.ptr,
                               1.0 / (self.hp.head_dim as f32).sqrt(), theta_scale)?;
            }
            self.attn_tok(h, base, ly, pos, theta_scale, kcl, vcl, b.mf.ptr, b.q16.ptr, b.proj.ptr, b.of.ptr, b.oq.ptr, b.od.ptr, fused)?;
            let _o = prof::op(|| wop("attn_out", &ly.wo));
            self.gemv(h, base, &ly.wo, b.oq.ptr, b.od.ptr, b.y.ptr)?;
            d(format!("attn_output-{il}"), b.y.ptr, D)?;
        } else {
            let _o = prof::op(|| wop("gdn_qkvz", &ly.qkvz));
            self.gemv(h, base, &ly.qkvz, b.mq.ptr, b.md.ptr, b.proj.ptr)?;
            let gi = ly.gdn_idx;
            let mut gdn_out_done = false;
            if ly.ab.q == Some(QType::Q8_0) && ly.ab.k == D && ly.ab.nrows == 64 {
                let npf = gdnpf();
                let (pfp, pf16) = if npf > 0 { pf_range(base, &ly.ssm_out) } else { (null(), 0) };
                let mut args = Args::new().buf(&b.proj).ptr(p(base, ly.ab.off)).buf(&b.mq).buf(&b.md)
                    .ptr(p(base, ly.convw)).ptr(p(base, ly.dt)).ptr(p(base, ly.ssm_a)).ptr(p(base, ly.ssm_norm))
                    .ptr(p(b.conv.ptr, gi * sz(RING * GDN_CONV_CH))).ptr(p(b.state.ptr, gi * sz(self.gstride))).buf(&b.zero).i64(GSTATE as i64).ptr(pos)
                    .ptr(null()).buf(&b.oq).buf(&b.od).i64(fb(self.eps)).ptr(pfp).i64(pf16);
                if gdnout_ok(&ly.ssm_out) {
                    // GDN scan + ssm_out GEMV in one launch (bit-identical)
                    let _o = prof::op(|| { let o = wop("gdn_out", &ly.ssm_out); o.bytes(o.bytes + GDN_STATE_BYTES + wbytes(&ly.ab)) });
                    self.run(h, &self.k.gdn_abo, (32 + npf, 1, 1), 1024, &mut args.ptr(p(base, ly.ssm_out.off)).buf(&b.y).i32(ly.ssm_out.k as i32)
                        .i32(ly.ssm_out.nrows as i32).ptr(p(b.gh.ptr, GDNO_CNT)).buf(&b.err))?;
                    gdn_out_done = true;
                } else {
                    let _o = prof::op(|| Op::new("gdn").bytes(GDN_STATE_BYTES + wbytes(&ly.ab)));
                    self.run(h, &self.k.gdn_ab, (32 + npf, 1, 1), 1024, &mut args)?;
                }
            } else {
                let _o = prof::op(|| wop("gdn_ab", &ly.ab));
                self.gemv(h, base, &ly.ab, b.mq.ptr, b.md.ptr, b.ab.ptr)?;
                let _o = prof::op(|| Op::new("gdn").bytes(GDN_STATE_BYTES));
                self.run(h, &self.k.gdn, (32, 1, 1), 1024, &mut Args::new().buf(&b.proj).buf(&b.ab).ptr(p(base, ly.convw)).ptr(p(base, ly.dt))
                    .ptr(p(base, ly.ssm_a)).ptr(p(base, ly.ssm_norm)).ptr(p(b.conv.ptr, gi * sz(RING * GDN_CONV_CH))).ptr(p(b.state.ptr, gi * sz(self.gstride)))
                    .buf(&b.zero).i64(GSTATE as i64).ptr(pos).i32(1).ptr(null()).buf(&b.oq).buf(&b.od).ptr(null()).i64(fb(self.eps)).i32(1))?;
            }
            if !gdn_out_done {
                let _o = prof::op(|| wop("gdn_out", &ly.ssm_out));
                self.gemv(h, base, &ly.ssm_out, b.oq.ptr, b.od.ptr, b.y.ptr)?;
            }
            d(format!("linear_attn_out-{il}"), b.y.ptr, D)?;
        }
        // FFN mixer: combine the token-mixer output (scatter weights of the attention mixer), norm, mix
        let routed = self.mixer(h, base, &ly.mix_f, &b.li_f, r, 1, null(), b.li_a.ptr, Some(ly))?;
        d(format!("hc_attn_res-{il}"), r, HD)?;
        d(format!("hc_mixed-{il}"), b.mf.ptr, D)?;
        // MoE: router (+ shared gate) on the f32 mixed input, routing, gate/up (+ swiglu), down; combined later
        if routed {
        } else if router_fusable(&ly.router) {
            let _o = prof::op(|| wop("router", &ly.router).lt("moe"));
            self.run(h, &self.k.router, (257usize.div_ceil(4) as u32, 1, 1), 128, &mut Args::new().ptr(p(base, ly.router.off)).buf(&b.mf)
                .buf(&b.router).buf(&b.ids).buf(&b.wts).buf(&b.cnt))?;
        } else {
            let _o = prof::op(|| wop("router", &ly.router).lt("moe"));
            self.gemv_f32(h, base, &ly.router, b.mf.ptr, b.router.ptr)?;
            let _o = prof::op(|| Op::new("moe_route").lt("moe"));
            self.run(h, &self.k.route, (1, 1, 1), 32, &mut Args::new().buf(&b.router).buf(&b.ids).buf(&b.wts))?;
        }
        let _o = prof::op(|| eop("moe_gate_up", &ly.gu, b.ids.ptr, &ly.gu_sh));
        let ga = GemvArgs { w: p(base, ly.gu.off), k: ly.gu.k, nrows: ly.gu.nrows, expert_stride: ly.gu.estride, ids: b.ids.ptr, nslots: 8, x_stride: 0 };
        let ms = &ly.gu_sh;
        let fused = self.ks.gemv_moe_shared_act(h, ly.gu.q.unwrap(), &ga, b.mq.ptr, b.md.ptr, b.gu.ptr, 0, ms.q.unwrap(), p(base, ms.off), ms.k,
            ms.nrows, b.mq.ptr, b.md.ptr, b.gus.ptr, 1, ms.k, ms.nrows, b.aq.ptr, b.ad.ptr, p(b.aq.ptr, 8 * 512), p(b.ad.ptr, 8 * 16 * 4),
            p(b.amx.ptr, AMX_CNT_ACT))?;
        if let Some(n) = fused { self.launches.set(self.launches.get() + n); } else {
            self.moe_shared(h, base, &ly.gu, b.mq.ptr, b.md.ptr, b.gu.ptr, 0, &ly.gu_sh, b.mq.ptr, b.md.ptr, b.gus.ptr)?;
            let _o = prof::op(|| Op::new("moe_act").lt("moe"));
            self.run(h, &self.k.act, (9, 2, 1), 256, &mut Args::new().buf(&b.gu).buf(&b.gus).buf(&b.aq).buf(&b.ad).ptr(null()))?;
        }
        let _o = prof::op(|| eop("moe_down", &ly.down, b.ids.ptr, &ly.down_sh));
        self.moe_shared(h, base, &ly.down, b.aq.ptr, b.ad.ptr, b.y.ptr, 512, &ly.down_sh, p(b.aq.ptr, 8 * 512), p(b.ad.ptr, 8 * 16 * 4),
                        p(b.y.ptr, 8 * D * 4))?;
        d(format!("ffn_moe_rows-{il}"), b.y.ptr, 9 * D)?;
        d(format!("ffn_wts-{il}"), b.wts.ptr, 9)?;
        Ok(())
    }

    /// final mixer (combines the last layer's pending MoE output) + LM head -> b.logits
    fn head(&self, h: &Hip, r: *mut c_void, pend: bool, d: &mut dyn FnMut(String, *mut c_void, usize) -> Result<()>) -> Result<()> {
        let b = &self.b;
        let nl = self.hp.n_layer();
        let base = self.block(h, nl)?;
        let _ph = prof::phase("lm-head");
        self.mixer(h, base, &self.head_mix, &b.li_a, r, if pend { 9 } else { 0 }, b.wts.ptr, b.li_f.ptr, None)?;
        if let Some(&last) = self.run_layers.last() { d(format!("l_last-{last}"), r, HD)?; }
        d("result_norm".into(), b.mf.ptr, D)?;
        let _o = prof::op(|| wop("lm_head", &self.head).lt("head"));
        let _nr = crate::core::shared::NtRole::new(&self.ks.ntrole, "head");
        self.gemv(h, base, &self.head, b.mq.ptr, b.md.ptr, b.logits.ptr)
    }

    /// argmax of the logits -> b.tok, b.pos += 1, copy of the token to host-mapped memory
    fn sample(&self, h: &Hip) -> Result<()> {
        let b = &self.b;
        let _o = prof::op(|| Op::new("argmax").lt("head"));
        let n = self.vocab();
        let g = n.div_ceil(1024).clamp(1, 256) as u32;
        if copyfold_on() {
            return self.run(h, &self.k.argmax_mb_h, (g, 1, 1), 256, &mut Args::new().buf(&b.logits).i32(n as i32).buf(&b.tok).buf(&b.pos)
                .buf(&b.amx).ptr(p(b.amx.ptr, AMX_CNT_ARGMAX)).ptr(null()).ptr(null()).buf(&b.htok));
        }
        self.run(h, &self.k.argmax_mb, (g, 1, 1), 256, &mut Args::new().buf(&b.logits).i32(n as i32).buf(&b.tok).buf(&b.pos)
            .buf(&b.amx).ptr(p(b.amx.ptr, AMX_CNT_ARGMAX)).ptr(null()).ptr(null()))?;
        self.run(h, &self.k.copy_i32, (1, 1, 1), 32, &mut Args::new().buf(&b.tok).buf(&b.htok))
    }

    /// decode step part: 0 = everything, 1 = embedding + the layers before the PLE layer, 2 = the PLE layer onwards
    /// (PLE on: the host writes the token's rows into b.hrows between part 1 and part 2). Token from b.tok, position
    /// b.pos; ends with argmax -> b.tok, pos += 1.
    pub fn step_part(&self, h: &Hip, part: u32, mut dump: Dump) -> Result<()> {
        let b = &self.b;
        let has_dump = dump.is_some();
        let mut d = |name: String, ptr: *mut c_void, n: usize| -> Result<()> { if let Some(f) = dump.as_mut() { f(&name, ptr, n) } else { Ok(()) } };
        let split = if self.ple.is_some() { self.run_layers.iter().position(|&l| l >= self.ple_layer).unwrap_or(self.run_layers.len()) } else { self.run_layers.len() };
        let _ph = prof::phase("decode");
        if part != 2 {
            prof::seg(h, if part == 0 { "decode step" } else { "decode step A" });
            let base = self.block(h, self.hp.n_layer() + 1)?;
            let _o = prof::op(|| Op::new("embed"));
            self.run(h, &self.k.embed, (1, 1, 1), 64, &mut Args::new().ptr(p(base, self.embd.off)).buf(&b.tok).buf(&b.r).i32(self.hp.n_vocab as i32).buf(&b.err))?;
            d("hc_init".into(), b.r.ptr, HD)?;
        } else { prof::seg(h, "decode step B"); }
        // Opt Q4-5 (opt-in, XTX_Q4_IC=1): the Qwen3.6 Infinity Cache policy (XTX_IC groups, default "w,..."): the layer
        // weights stream non-temporally (no IC allocation), the LM head keeps the default policy; same values
        let _nt = crate::core::shared::NtOn::new(&self.ks.nt);
        let _nr = q4_ic().then(|| crate::core::shared::NtRole::new(&self.ks.ntrole, "w"));
        let range = match part { 1 => 0..split, 2 => split..self.run_layers.len(), _ => 0..self.run_layers.len() };
        for ri in range {
            let il = self.run_layers[ri];
            self.layer(h, il, b.r.ptr, b.pos.ptr, if ri > 0 { Some(self.run_layers[ri - 1]) } else { None }, b.hrows.ptr, has_dump, &mut d)?;
        }
        if part != 1 {
            self.head(h, b.r.ptr, !self.run_layers.is_empty(), &mut d)?;
            self.sample(h)?;
        }
        Ok(())
    }
    pub fn step(&self, h: &Hip, dump: Dump) -> Result<()> { self.step_part(h, 0, dump) }

    /// Prefill of `toks` at the current position (b.pos): the batched prefill (`prefill_b`); needs the prefill buffers
    /// (ub > 0). on_logits(i, logits): logits of the tokens that need them; dump: per-token checkpoints.
    pub fn prefill(&self, h: &Hip, hist: &[i32], toks: &[i32], dump: Option<&mut dyn FnMut(&str, usize, *mut c_void, usize) -> Result<()>>,
                   on_logits: Option<&mut dyn FnMut(usize, &[f32]) -> Result<()>>) -> Result<()> {
        self.pb.as_ref().context("model built without prefill buffers (ub = 0)")?;
        self.prefill_b(h, hist, toks, dump, on_logits)
    }

    /// PLE look-ahead across prefill calls: toks[at..end] follow after the next prefill call; its last ubatch gathers the PLE rows of
    /// the first ubatch of them while the GPU works
    pub fn prefill_ahead(&self, toks: &[i32], at: usize, end: usize) {
        let Some(pb) = &self.pb else { return };
        let end = end.min(at + pb.n).min(toks.len());
        *pb.hint.borrow_mut() = if at < end { toks[at..end].to_vec() } else { vec![] };
    }

    /// prefill calls that started with rows gathered by the call before
    pub fn ahead_hits(&self) -> usize { self.pb.as_ref().map(|p| p.ahead_hits.get()).unwrap_or(0) }

    /// Batched (GEMM) prefill of `toks` at the current position, chunked by the ubatch size (docs/QWEN4.md Q5): per
    /// layer the hyper-connection mixers (down(+inject) GEMM with the 260 rows run as 384, silu, up GEMM, sigmoid mix),
    /// the PLE block, GDN (GEMM projections + the shared conv / scan kernels, sigmoid gate) or attention (GEMM
    /// projections, flash prefill attention; QSA beyond the short context: batched indexer scores, per-token top-k pool
    /// bitmasks, the flash kernel with the exact per-token pool mask), MoE (router, grouped expert GEMMs). The head runs
    /// with the decode kernels on the tokens that need logits. Same interface as `prefill`.
    pub fn prefill_b(&self, h: &Hip, hist: &[i32], toks: &[i32], dump: Option<&mut dyn FnMut(&str, usize, *mut c_void, usize) -> Result<()>>,
                     on_logits: Option<&mut dyn FnMut(usize, &[f32]) -> Result<()>>) -> Result<()> {
        let pos0 = self.pos(h)?;
        self.prefill_b_slot(h, 0, pos0, hist, toks, true, dump, on_logits)?;
        Ok(())
    }
    /// Attach the image encoder. Needs the paged K/V pool (its page table carries the 2D positions) and the batched prefill.
    pub fn set_vision(&mut self, h: &Hip, mmproj: &str, max_tokens: u32) -> Result<()> {
        use crate::models::qwen4::vision::vit::Vit;
        if self.paged.is_none() { bail!("--mmproj needs the paged K/V pool (-np 2 or more)"); }
        let regions = self.lent_scratch()?.map(|r| r.1);
        if !Vit::fits(max_tokens, &regions) { bail!("--image-max-tokens {max_tokens}: the prefill scratch ({regions:?} bytes) is too small"); }
        let pb = self.pb.as_ref().context("--mmproj needs the batched prefill")?;
        *pb.img.borrow_mut() = Some(h.host_alloc(pb.n * (D * 4 + 4))?);
        let m = h.load_module(&std::fs::read("kernels/img.hsaco").context("kernels/img.hsaco (run ./build.sh)")?)?;
        let k = [h.kernel(&m, "q4_img_rows")?, h.kernel(&m, "q4_img_rows_h")?];
        self.img_k = Some((m, k));
        *self.vit.borrow_mut() = Some(Vit::load(h, mmproj, max_tokens)?);
        Ok(())
    }
    /// the prefill scratch that holds nothing between two chunks: the token-mixer and the MoE region
    fn lent_scratch(&self) -> Result<[(*mut c_void, usize); 2]> {
        let x = self.pb.as_ref().and_then(|pb| pb.x.as_ref()).context("batched prefill buffers missing")?;
        Ok([(x._bufs[1].ptr, x._bufs[1].bytes), (x._bufs[2].ptr, x._bufs[2].bytes)])
    }
    /// The encoder rows of the image cells of `chunk` -> the pinned buffer; images without rows are encoded first. The GPU must be
    /// idle. Returns the number of cells.
    fn image_rows(&self, h: &Hip, chunk: &[i32]) -> Result<usize> {
        use crate::core::serve::media::{image_of, index_of, is_cell};
        if !chunk.iter().any(|&t| is_cell(t)) { return Ok(0); }
        let pb = self.pb.as_ref().unwrap();
        let im = pb.img.borrow();
        let dst = im.as_ref().context("image tokens without an image encoder")?.ptr;
        let (mut n, mut cur): (usize, Option<(usize, std::sync::Arc<Vec<f32>>)>) = (0, None);
        for (i, &t) in chunk.iter().enumerate().filter(|(_, &t)| is_cell(t)) {
            if cur.as_ref().map(|c| c.0) != Some(image_of(t)) {
                let vit = self.vit.borrow();
                let vit = vit.as_ref().context("no image encoder")?;
                let rows = crate::models::qwen4::vision::store::rows(image_of(t), |px| vit.encode(h, px, &self.lent_scratch()?))?;
                cur = Some((image_of(t), rows));
            }
            let src = cur.as_ref().unwrap().1.get(index_of(t) * D..(index_of(t) + 1) * D).context("image cell without a row")?;
            unsafe {
                std::ptr::copy_nonoverlapping(src.as_ptr(), (dst as *mut f32).add(n * D), D);
                *(p(dst, pb.n * D * 4) as *mut i32).add(n) = i as i32;
            }
            n += 1;
        }
        h.sync()?;
        Ok(n)
    }
    /// Slot-targeted batched (GEMM) prefill of `toks` starting at logical `pos0` into KV/state slot `slot`.
    #[allow(clippy::too_many_arguments)]
    pub fn prefill_b_slot(&self, h: &Hip, slot: usize, mut pos0: usize, hist: &[i32], toks: &[i32], want_last_logits: bool,
                          mut dump: Option<&mut dyn FnMut(&str, usize, *mut c_void, usize) -> Result<()>>,
                          mut on_logits: Option<&mut dyn FnMut(usize, &[f32]) -> Result<()>>) -> Result<Option<i32>> {
        if slot >= self.max_slots { bail!("prefill_b_slot: slot {slot} >= {}", self.max_slots); }
        let pb = self.pb.as_ref().context("model built without prefill buffers (ub = 0)")?;
        let x = pb.x.as_ref().context("batched prefill buffers missing")?;
        if toks.is_empty() { bail!("empty prompt"); }
        let b = &self.b;
        if pos0 + toks.len() > self.ctx { bail!("prompt of {} tokens at position {pos0} exceeds ctx {}", toks.len(), self.ctx); }
        let _ph = prof::phase("prefill");
        let mut seq: Vec<i32> = hist.to_vec();
        let nl = self.hp.n_layer();
        let pk = &self.pk;
        let theta_scale = (self.hp.rope_base as f32).powf(-2.0 / self.hp.n_rot as f32);
        let mut done = 0;
        let ple_pf = self.ple.is_some() && crate::models::qwen4::ple::ple_pf_on();
        let chunks: Vec<&[i32]> = toks.chunks(pb.n).collect();
        // PLE rows of the next chunk are gathered on the host while the GPU runs the current one
        let gather_into = |seq: &[i32], start: usize, n: usize, dst: &mut [u8]| -> Result<()> {
            if let Some(gt) = &self.ple {
                let t0 = std::time::Instant::now();
                gt.gather_many_fast(&self.hp, seq, start, n, dst)?;
                prof::host_ms("ple_gather_prefill", t0.elapsed().as_secs_f64() * 1e3);
            }
            Ok(())
        };
        let gather = |seq: &[i32], start: usize, n: usize| -> Result<Vec<u8>> {
            let mut rows = vec![0u8; n * 16 * PLE_ROW];
            gather_into(seq, start, n, &mut rows)?;
            Ok(rows)
        };
        let np_ple = self.hp.ple_ngram.saturating_sub(1);
        let mut next_rows: Option<Vec<u8>> = None;
        let mut next_pinned = false;
        let mut pinned_used = [false; 2];
        // PLE look-ahead: rows that the previous call gathered for the first chunk (first_slot: the pinned buffer they are in)
        let hint = std::mem::take(&mut *pb.hint.borrow_mut());
        let mut first_slot = 0;
        if let Some(a) = pb.ahead.borrow_mut().take() {
            if ple_pf && pb.hrows.is_some() && a.fits(&seq[seq.len().saturating_sub(np_ple)..], chunks[0]) {
                first_slot = a.slot;
                next_pinned = true;
                pb.ahead_hits.set(pb.ahead_hits.get() + 1);
            }
        }
        for (ci, chunk) in chunks.iter().enumerate() {
            let u = chunk.len();
            if prof::seg_on() { prof::seg(h, &format!("prefill ub {} d{}", u, prof::depth_bucket(pos0))); }
            self.ensure_pages(h, slot, pos0 + u)?;
            let start = seq.len();
            seq.extend_from_slice(chunk);
            let ple_slot = (ci + first_slot) & 1;
            let use_pinned_ple = ple_pf && pb.hrows.is_some();
            if !use_pinned_ple {
                let rows = match next_rows.take() { Some(r) => r, None => gather(&seq, start, u)? };
                h.sync()?;
                h.h2d(&pb.tok, &chunk.iter().flat_map(|&t| crate::models::qwen4::vision::plain(t).to_le_bytes()).collect::<Vec<u8>>())?;
                h.h2d(&pb.pos, &(0..u).flat_map(|i| ((pos0 + i) as i32).to_le_bytes()).collect::<Vec<u8>>())?;
                if self.ple.is_some() { h.h2d(&pb.rows, &rows)?; }
            } else {
                h.sync()?;
                h.h2d(&pb.tok, &chunk.iter().flat_map(|&t| crate::models::qwen4::vision::plain(t).to_le_bytes()).collect::<Vec<u8>>())?;
                h.h2d(&pb.pos, &(0..u).flat_map(|i| ((pos0 + i) as i32).to_le_bytes()).collect::<Vec<u8>>())?;
            }
            // the GPU is idle here and the scratch of the last chunk is dead: the encoder may use it
            let n_img = self.image_rows(h, chunk)?;
            let has_dump = dump.is_some();
            let mut d = |name: &str, ptr: *mut c_void, n: usize| -> Result<()> {
                if let Some(f) = dump.as_mut() { h.sync()?; for i in 0..u { f(name, done + i, p(ptr, i * n * 4), n)?; } }
                Ok(())
            };
            let posp = pb.pos.ptr;
            let bm = if u >= 512 { 128 } else { 64 };
            let gemm = |base: *mut c_void, m: &Mat, nrows: usize, xin: *mut c_void, ldx: usize, y: *mut c_void, ldy: usize| -> Result<()> {
                self.launches.set(self.launches.get() + 1);
                pk.gemm(h, m.q.unwrap(), p(base, m.off), 0, m.k, nrows, xin, ldx, null(), y, ldy, u, null(), null(), 0, bm)
            };
            // XTX_Q4_Q8I8: site s of a Q8_0 weight on the int8 GEMM; q8x: quantise the f16 input (k columns, row stride ldx) into x.xq / x.xd;
            // gemm8: the int8 GEMM over x.xq / x.xd (sw: swiglu epilogue, y f16)
            let i8m = crate::core::prefill::q8i8_mask();
            let i8on = |s: u32, m: &Mat| -> bool { i8m & s != 0 && m.q == Some(QType::Q8_0) };
            let q8x = |xin: *mut c_void, ldx: usize, k: usize| -> Result<()> {
                self.launches.set(self.launches.get() + 1);
                let _o = prof::op(|| Op::new("q8x_quant").tok(u));
                pk.q8x_quant(h, xin, ldx, k, u, x.xq, x.xd)
            };
            let gemm8 = |base: *mut c_void, m: &Mat, nrows: usize, y: *mut c_void, ldy: usize, bmv: u32, sw: bool| -> Result<()> {
                self.launches.set(self.launches.get() + 1);
                pk.gemm_i8(h, p(base, m.off), m.k, nrows, x.xq, x.xd, y, ldy, u, bmv, sw)
            };
            // kind 0 router, 1 ple_kv, 2 idx_proj: scalar f32 GEMM, or (XTX_Q4_WMMAF) the bf16 WMMA GEMM
            let gemmf = |kind: usize, base: *mut c_void, m: &Mat, xin: *mut c_void, ldx: usize, y: *mut c_void, ldy: usize| -> Result<()> {
                self.launches.set(self.launches.get() + 1);
                match wmmaf_split(kind) {
                    Some(sp) if m.k % 64 == 0 => pk.gemmw(h, m.q.unwrap(), p(base, m.off), m.k, m.nrows, xin, ldx, y, ldy, u, sp),
                    _ => pk.gemmf(h, m.q.unwrap(), p(base, m.off), m.k, m.nrows, xin, ldx, y, ldy, u),
                }
            };
            // XTX_Q4_HCDEFER: every mode-1 mixer (the FFN mixer of a layer, on pb.r) is followed in the same chunk by a mode-9 hc_pre on pb.r
            // (next layer, PLE layer or head) before anything else reads R: that one applies the pending token-mixer add
            let defer = !self.hcpf_fused && hcdefer_on();
            // XTX_Q4_F16EPI: f16 GEMM outputs for DRAM-bound consumers, per site only with the default consumer kernels (else f32).
            // f16g: hc gate -> q4b_mix4_h; f16y: MoE yd + shared ysh -> q4b_hc_pre4w_h (fixed for the chunk: the writer is one
            // layer's MoE, the consumer the next mode-9 hc_pre); f16p (per GDN layer below): qkvz -> gdn_pre_b_h / gdn_ring_b_h / q4b_gdn_out_h
            let fe = crate::core::prefill::f16epi_mask();
            let hc_f16 = crate::models::qwen4::big4::hc_f16_on() && !self.hcpf_fused && !defer && !hcpre_lds_on() && !mix4v_on() && !has_dump;
            let _dump_r = if !hc_f16 && pb.r.bytes < u * sz(HD) { Some(h.alloc(u * sz(HD))?) } else { None };
            let r_buf = _dump_r.as_ref().unwrap_or(&pb.r);
            let f16g = fe & crate::core::prefill::F16_GATE != 0 && !self.hcpf_fused && !defer && !mix4v_on();
            let f16y = fe & crate::core::prefill::F16_MOE != 0 && !defer && !hcpre_lds_on()
                && self.run_layers.iter().all(|&il| pk.has_h(self.layers[il].down.q, moebm(u)) && pk.has_h(self.layers[il].down_sh.q, bm));
            // combine of the pending block output (mode 0 none / 1 token mixer y / 9 MoE) + RMS -> scs (+ xn16 if nw given)
            let hc_pre_r = |r: *mut c_void, mode: i32, li_prev: *mut c_void, nw: *mut c_void, xn: bool| -> Result<()> {
                let _o = prof::op(|| Op::new("hc_pre").lt("hc").tok(u));
                // mode 9 (MoE output) token-major; modes 0 / 1 are DRAM-bound either way and keep q4b_hc_pre
                let xnp = if xn { x.xn16 } else { null() };
                if hc_f16 && r == r_buf.ptr {
                    let (kp, gy, nt) = if mode == 9 {
                        (if f16y { &self.b4.b_hc_pre4w_rh_h } else { &self.b4.b_hc_pre4w_rh }, 1, 1024)
                    } else { (&self.b4.b_hc_pre_rh, HC as u32, 256) };
                    return self.run(h, kp, (u as u32, gy, 1), nt, &mut Args::new().ptr(r).i32(mode).ptr(x.y).ptr(x.yd)
                        .ptr(x.pos_of).ptr(x.wts).ptr(x.ysh).ptr(li_prev).ptr(nw).ptr(x.scs).ptr(xnp).i64(fb(self.eps)));
                }
                // XTX_Q4_HCDEFER: a mode-1 hc_pre leaves R as is (q4b_hc_pre1n); the next hc_pre (always mode 9, same chunk) adds it first
                if defer && mode == 1 {
                    return self.run(h, &self.k.b_hc_pre1n, (u as u32, HC as u32, 1), 256, &mut Args::new().ptr(r).i32(mode).ptr(x.y)
                        .ptr(li_prev).ptr(nw).ptr(x.scs).ptr(xnp).i64(fb(self.eps)));
                }
                if mode == 9 && (defer || hcpre_lds_on()) {
                    let kp = if hcpre_lds_on() { &self.k.b_hc_pre4o } else { &self.k.b_hc_pre4d };
                    let (ya1, li1) = if defer { (x.y, x.li_a) } else { (null(), null()) };
                    return self.run(h, kp, (u as u32, 1, 1), 1024, &mut Args::new().ptr(r).ptr(x.yd).ptr(x.pos_of).ptr(x.wts).ptr(x.ysh)
                        .ptr(li_prev).ptr(nw).ptr(x.scs).ptr(xnp).i64(fb(self.eps)).ptr(ya1).ptr(li1));
                }
                let (kp, gy, nt) = if mode == 9 { (if f16y { &pk.hc_pre4w_h } else { &self.k.b_hc_pre4w }, 1, 1024) } else { (&self.k.b_hc_pre, HC as u32, 256) };
                self.run(h, kp, (u as u32, gy, 1), nt, &mut Args::new().ptr(r).i32(mode).ptr(x.y).ptr(x.yd)
                    .ptr(x.pos_of).ptr(x.wts).ptr(x.ysh).ptr(li_prev).ptr(nw).ptr(x.scs).ptr(xnp).i64(fb(self.eps)))
            };
            let hc_pre = |mode: i32, li_prev: *mut c_void, nw: *mut c_void, xn: bool| -> Result<()> { hc_pre_r(r_buf.ptr, mode, li_prev, nw, xn) };
            let mixer_r = |r: *mut c_void, base: *mut c_void, mx: &Mixer, li: *mut c_void, mode: i32, li_prev: *mut c_void| -> Result<()> {
                hc_pre_r(r, mode, li_prev, p(base, mx.norm), true)?;
                let nr = mx.down.nrows.div_ceil(128) * 128;
                if nr > HC_DOWN_PAD { bail!("mixer down rows {} > 384", mx.down.nrows); }
                let _o = prof::op(|| wop("hc_down", &mx.down).lt("hc").tok(u));
                if i8on(crate::core::prefill::I8_HC_DOWN, &mx.down) {
                    q8x(x.xn16, HD, mx.down.k)?;
                    gemm8(base, &mx.down, nr, li, HC_DOWN_PAD, 64, false)?;
                } else {
                    // 260 rows: 2 full N tiles + the 4 gate rows; else 384 rows in 64-row M tiles (the same per-output WMMA chain)
                    self.launches.set(self.launches.get() + 1);
                    if !pk.gemm_tail(h, mx.down.q.unwrap(), p(base, mx.down.off), mx.down.k, mx.down.nrows, x.xn16, HD, li, HC_DOWN_PAD, u)? {
                        pk.gemm(h, mx.down.q.unwrap(), p(base, mx.down.off), 0, mx.down.k, nr, x.xn16, HD, null(), li, HC_DOWN_PAD, u, null(), null(), 0, 64)?;
                    }
                }
                let _o = prof::op(|| Op::new("hc_lo").lt("hc").tok(u));
                self.run(h, &self.k.b_lo, (u as u32, 1, 1), 256, &mut Args::new().ptr(li).ptr(x.lo16))?;
                if self.hcpf_fused && mx.up.q == Some(QType::Q8_0) && mx.up.k == 256 && mx.up.nrows == HD {
                    // up GEMM + mix in one kernel, the gates stay in LDS (bit-identical to the two launches below)
                    let _o = prof::op(|| wop("hc_up", &mx.up).lt("hc").tok(u));
                    return self.run(h, &pk.q4_up_mix, (u.div_ceil(64) as u32, (D / 32) as u32, 1), 256, &mut Args::new().ptr(p(base, mx.up.off))
                        .ptr(x.lo16).ptr(r).ptr(x.scs).ptr(p(base, mx.norm)).ptr(x.mf).ptr(x.m16).i32(u as i32));
                }
                let _o = prof::op(|| wop("hc_up", &mx.up).lt("hc").tok(u));
                if f16g && pk.has_h(mx.up.q, bm) {
                    self.launches.set(self.launches.get() + 1);
                    pk.gemm_h(h, mx.up.q.unwrap(), p(base, mx.up.off), 0, mx.up.k, HD, x.lo16, 256, null(), x.gate, HD, u, null(), null(), 0, bm)?;
                    let _o = prof::op(|| Op::new("hc_mix").lt("hc").tok(u));
                    let km = if hc_f16 && r == r_buf.ptr { &self.b4.b_mix4_rh_h } else { &pk.mix4_h };
                    return self.run(h, km, (u as u32, 1, 1), 256, &mut Args::new().ptr(r).ptr(x.scs).ptr(p(base, mx.norm))
                        .ptr(x.gate).ptr(x.mf).ptr(x.m16));
                }
                gemm(base, &mx.up, HD, x.lo16, 256, x.gate, HD)?;
                let _o = prof::op(|| Op::new("hc_mix").lt("hc").tok(u));
                if hc_f16 && r == r_buf.ptr {
                    return self.run(h, &self.b4.b_mix4_rh, (u as u32, 1, 1), 256, &mut Args::new().ptr(r).ptr(x.scs).ptr(p(base, mx.norm))
                        .ptr(x.gate).ptr(x.mf).ptr(x.m16));
                }
                if defer || mix4v_on() {
                    let (ya1, li1) = if defer && mode == 1 { (x.y, li_prev) } else { (null(), null()) };
                    return self.run(h, &self.k.b_mix4v, (u as u32, 1, 1), 256, &mut Args::new().ptr(r).ptr(x.scs).ptr(p(base, mx.norm))
                        .ptr(x.gate).ptr(x.mf).ptr(x.m16).ptr(ya1).ptr(li1));
                }
                self.run(h, &self.k.b_mix4, (u as u32, 1, 1), 256, &mut Args::new().ptr(r).ptr(x.scs).ptr(p(base, mx.norm))
                    .ptr(x.gate).ptr(x.mf).ptr(x.m16))
            };
            let mixer = |base: *mut c_void, mx: &Mixer, li: *mut c_void, mode: i32, li_prev: *mut c_void| -> Result<()> { mixer_r(r_buf.ptr, base, mx, li, mode, li_prev) };
            {
                let base = self.block(h, nl + 1)?;
                let _o = prof::op(|| Op::new("embed").tok(u));
                let ke = if hc_f16 { &self.b4.b_embed_rh } else { &self.k.b_embed };
                self.run(h, ke, (u as u32, 1, 1), 64, &mut Args::new().ptr(p(base, self.embd.off)).buf(&pb.tok).buf(r_buf).i32(self.hp.n_vocab as i32).buf(&b.err))?;
                if n_img > 0 {
                    let im = pb.img.borrow();
                    let rows = im.as_ref().unwrap().ptr;
                    let (_, k) = self.img_k.as_ref().context("image kernels")?;
                    self.run(h, &k[hc_f16 as usize], (n_img as u32, 1, 1), 64, &mut Args::new().ptr(rows).ptr(p(rows, pb.n * D * 4)).buf(r_buf))?;
                }
                d("hc_init", r_buf.ptr, HD)?;
            }
            for (ri, &il) in self.run_layers.iter().enumerate() {
                let ly = &self.layers[il];
                let base = self.block(h, il)?;
                let _l = prof::layer(il as i32, if ly.attn { "attn" } else { "gdn" });
                let mut mode = if ri > 0 { 9 } else { 0 };
                if let Some(pl) = &ly.ple {
                    hc_pre(mode, x.li_f, p(base, ly.mix_a.norm), false)?;
                    if ri > 0 { d(&format!("l_last-{}", self.run_layers[ri - 1]), r_buf.ptr, HD)?; }
                    if use_pinned_ple {
                        let hr = &pb.hrows.as_ref().unwrap()[ple_slot];
                        let nbytes = u * 16 * PLE_ROW;
                        if !next_pinned {
                            // Chunk 0: gather PLE rows now while embed + layer 0 execute on the GPU
                            let dst = unsafe { std::slice::from_raw_parts_mut(hr.ptr as *mut u8, nbytes) };
                            gather_into(&seq, start, u, dst)?;
                        }
                        next_pinned = false;
                        h.h2d_async(pb.rows.ptr, hr.ptr, nbytes)?;
                        h.record(&pb.rows_ev[ple_slot])?;
                        pinned_used[ple_slot] = true;
                    }
                    let _o = prof::op(|| Op::new("ple_deq").lt("ple").tok(u));
                    self.run(h, &self.k.b_ple_deq, (u as u32, 1, 1), 64, &mut Args::new().buf(&pb.rows).ptr(x.e))?;
                    let _o = prof::op(|| wop("ple_kv", &pl.kv).lt("ple").tok(u));
                    gemmf(1, base, &pl.kv, x.e, D, x.pkv, HD + D)?;
                    let _o = prof::op(|| Op::new("ple_block").lt("ple").tok(u));
                    let kpa = if hc_f16 { &self.b4.b_ple_a_rh } else { &self.k.b_ple_a };
                    let kpc = if hc_f16 { &self.b4.b_ple_conv_rh } else { &self.k.b_ple_conv };
                    let s_pring = self.slot_pring(slot);
                    self.run(h, kpa, (u as u32, HC as u32, 1), 256, &mut Args::new().buf(r_buf).ptr(x.pkv).ptr(p(base, pl.nk))
                        .ptr(p(base, pl.nq)).ptr(p(base, pl.nc)).ptr(x.xs).i64(fb(self.eps)))?;
                    self.run(h, kpc, (u as u32, (HD / 256) as u32, 1), 256, &mut Args::new().buf(r_buf).ptr(x.xs).ptr(s_pring)
                        .ptr(p(base, pl.cw)).ptr(posp))?;
                    self.run(h, &self.k.b_ple_ring, ((HD / 256) as u32, 1, 1), 256, &mut Args::new().ptr(x.xs).ptr(s_pring).ptr(posp).i32(u as i32))?;
                    d(&format!("ple_out-{il}"), r_buf.ptr, HD)?;
                    mode = 0;
                    mixer(base, &ly.mix_a, x.li_a, 0, null())?;
                } else {
                    mixer(base, &ly.mix_a, x.li_a, mode, x.li_f)?;
                    if ri > 0 { d(&format!("l_last-{}", self.run_layers[ri - 1]), r_buf.ptr, HD)?; }
                }
                let _ = mode;
                d(&format!("hc_mixed_attn-{il}"), x.mf, D)?;
                if ly.attn {
                    let _o = prof::op(|| wop("attn_qkv", &ly.qkv).tok(u));
                    let (mq, kv) = ly.qkv_parts();
                    gemm(base, &mq, mq.nrows, x.m16, D, x.proj, ly.qkv.nrows)?;
                    if let Some(kv) = kv { gemm(base, &kv, kv.nrows, x.m16, D, p(x.proj, sz(mq.nrows)), ly.qkv.nrows)?; }
                    let kvl = ly.kv_idx;
                    let (kcl, vcl) = (p(b.kc.ptr, kvl * self.hp.n_head_kv * self.kv.hsk(self.kv_ctx)), p(b.vc.ptr, kvl * self.hp.n_head_kv * self.kv.hsv(self.kv_ctx)));
                    let _o = prof::op(|| Op::new("attn_prep").tok(u));
                    self.launches.set(self.launches.get() + 1);
                    self.attn_prep_slot(h, x.proj, ly.qkv.nrows, p(base, ly.qn), p(base, ly.kn), kcl, vcl, posp, u, x.q16,
                                        1.0 / (self.hp.head_dim as f32).sqrt(), theta_scale, slot)?;
                    let mut masked = false;
                    let mut sel_att = false;
                    if self.qsa {
                        let (raw, pool) = (self.slot_idxr(slot, kvl), p(b.idxp.ptr, kvl * self.kv_ctx / 4 * 256));
                        let _o = prof::op(|| wop("idx_proj", &ly.idx).lt("qsa").tok(u));
                        gemmf(2, base, &ly.idx, x.mf, D, x.iproj, IDX_PROJ_ROWS)?;
                        let _o = prof::op(|| Op::new("idx_prep").lt("qsa").tok(u));
                        if let Some(pg) = &self.paged {
                            self.run(h, &pg.k.q4b_idx_pool, (u as u32, 1, 1), 128, &mut Args::new().ptr(x.iproj).i32(IDX_PROJ_ROWS as i32).ptr(p(base, ly.ikn)).ptr(raw).ptr(pool)
                                .ptr(posp).i64(fb(self.eps)).i64(fb(theta_scale)).i32(self.hp.n_rot as i32).ptr(pg.bt_slot_ptr(slot)))?;
                        } else {
                            self.run(h, &self.k.b_idx_pool, (u as u32, 1, 1), 128, &mut Args::new().ptr(x.iproj).i32(IDX_PROJ_ROWS as i32).ptr(p(base, ly.ikn)).ptr(raw).ptr(pool)
                                .ptr(posp).i64(fb(self.eps)).i64(fb(theta_scale)).i32(self.hp.n_rot as i32))?;
                        }
                        if let Some(pg) = &self.paged {
                            self.run(h, &pg.k.q4b_idx_raw, (u as u32, 1, 1), 512, &mut Args::new().ptr(x.iproj).i32(IDX_PROJ_ROWS as i32).ptr(p(base, ly.iqn)).ptr(raw)
                            .ptr(posp).ptr(x.qidx).i64(fb(self.eps)).i64(fb(theta_scale)).i32(self.hp.n_rot as i32).ptr(pg.bt_slot_ptr(slot)))?;
                        } else {
                            self.run(h, &self.k.b_idx_raw, (u as u32, 1, 1), 512, &mut Args::new().ptr(x.iproj).i32(IDX_PROJ_ROWS as i32).ptr(p(base, ly.iqn)).ptr(raw)
                            .ptr(posp).ptr(x.qidx).i64(fb(self.eps)).i64(fb(theta_scale)).i32(self.hp.n_rot as i32))?;
                        }
                        if (pos0 + u - 1 > QSA_SHORT_MAX || no_short()) && pos0 >= pfsel_min() {
                            sel_att = true;
                            let topk = self.hp.idx_top_k / self.hp.kpool;
                            let lds = self.ctx / 4;
                            let cap = (u * self.ctx / 32) / (QSA_SEL_ROW * 4);          // the sel rows live in the (unused) mask buffer
                            let sbx = x.sb.min(cap).max(1);
                            // fused attention (XTX_Q4_FDXFUSE): one launch per ubatch, two tokens per workgroup. The lists of all the tokens, then
                            // the unions of the pairs, go to the MoE scratch, which is dead between the hc_pre of this layer and its MoE (as for
                            // the GDN scan)
                            let pair_k = match (self.kv.kq8, self.kv.vq8) {
                                _ if !crate::models::qwen4::big4::fdxfuse_on() || self.kv.vq4 => None,
                                (false, false) => Some(&self.b4.b_fdxs_sel2_fused[0]),
                                (false, true) => Some(&self.b4.b_fdxs_sel2_fused[1]),
                                (true, true) => Some(&self.b4.b_fdxs_sel2_fused[2]),
                                _ => None,
                            };
                            let row_b = QSA_SEL_ROW * 4;
                            let sbx = if pair_k.is_some() { x.sb } else { sbx };
                            let pf_grp = if self.cold_on() { self.cold.as_ref().unwrap().group } else { usize::MAX };
                            let sbx = if pair_k.is_none() { sbx.min(pf_grp) } else { sbx };
                            if pair_k.is_some() && u * row_b + u.div_ceil(2) * QSA_UNION_ROW * 4 > x.moe_b {
                                bail!("QSA prefill: the selection rows of {u} tokens do not fit in the MoE scratch ({} bytes)", x.moe_b);
                            }
                            let mut t0 = 0;
                            while t0 < u {
                                let nt = (u - t0).min(sbx);
                                let npool = (pos0 + t0 + nt) >> 2;
                                if pos0 + t0 + nt - 1 > QSA_SHORT_MAX {
                                    self.b_idx_score_run_slot(h, slot, pool, x.qidx, t0, nt, npool, lds, x.scores)?;
                                }
                                let selrows = if pair_k.is_some() { p(x.mtp_x16, t0 * row_b) } else { x.mask };
                                {
                                    let _o = prof::op(|| Op::new("idx_select").lt("qsa").tok(nt));
                                    if let Some(pg) = &self.paged {
                                        self.run(h, &pg.k.q4b_idx_sel_list, (nt as u32, 1, 1), 1024, &mut Args::new().ptr(x.scores).i32(lds as i32).ptr(posp)
                                            .i32(t0 as i32).i32(topk as i32).ptr(selrows).i32(QSA_SEL_ROW as i32).ptr(pg.bt_slot_ptr(slot)))?;
                                    } else {
                                        self.run(h, &self.k.b_idx_sel_list, (nt as u32, 1, 1), 1024, &mut Args::new().ptr(x.scores).i32(lds as i32).ptr(posp)
                                            .i32(t0 as i32).i32(topk as i32).ptr(selrows).i32(QSA_SEL_ROW as i32))?;
                                    }
                                }
                                let selp = p(x.mask, 4);
                                if pair_k.is_none() {
                                    self.promote(h, selrows, nt, ly.kv_idx, kcl, vcl, true)?;
                                    let nsp = (u / nt).clamp(1, 8);
                                    {
                                        let _o = prof::op(|| Op::new("attn").kv_sep(256 * 2 * (self.kv.hsk(1) + self.kv.hsv(1)) as u64, nt, crate::core::shared::ATT_FPK, selp));
                                        self.launches.set(self.launches.get() + 1);
                                        pk.fdxs_sel(h, self.kv, p(x.q16, t0 * 16 * 256 * 2), kcl, vcl, self.kv.hsk(self.kv_ctx), self.kv.hsv(self.kv_ctx), self.kv_ctx, nt, selp, QSA_SEL_ROW, x.mask, QSA_SEL_ROW, nsp,
                                                    x.po, x.pml, crate::core::prefill::PF_NONE)?;
                                    }
                                    let _o = prof::op(|| Op::new("attn_merge").tok(nt));
                                    self.run(h, &pk.merge_bs, (16, nt as u32, 1), 256, &mut Args::new().ptr(x.po).ptr(x.pml).i32(nsp as i32).ptr(selp).i32(QSA_SEL_ROW as i32)
                                        .ptr(p(x.proj, t0 * ly.qkv.nrows * 4)).i32(ly.qkv.nrows as i32).ptr(null()).ptr(p(x.o16, t0 * OUT_DIM * 2)).ptr(null()).ptr(null()).i32(self.kv.vrot as i32))?;
                                }
                                t0 += nt;
                            }
                            if let Some(k2) = pair_k {
                                let un = p(x.mtp_x16, u * row_b);
                                // cold tier: groups of rows, so that the pools of one group fit in the slots; else one launch
                                let mut g0 = 0;
                                while g0 < u {
                                    let ng = (u - g0).min(pf_grp);
                                    let np = ng.div_ceil(2) as u32;
                                    let rows = p(x.mtp_x16, g0 * row_b);
                                    self.promote(h, rows, ng, ly.kv_idx, kcl, vcl, true)?;
                                    {
                                        let _o = prof::op(|| Op::new("sel_union").lt("qsa").tok(ng));
                                        self.run(h, &self.b4.b_sel_union2, (np, 1, 1), 256, &mut Args::new().ptr(rows).i32(QSA_SEL_ROW as i32)
                                            .i32(ng as i32).i32((self.kv_ctx / 4) as i32).ptr(un).i32(QSA_UNION_ROW as i32))?;
                                    }
                                    let _o = prof::op(|| Op::new("attn").tok(ng));
                                    self.run(h, k2, (np, 2, 1), 128, &mut Args::new().ptr(p(x.q16, g0 * 16 * 256 * 2)).ptr(kcl).ptr(vcl)
                                        .i64(self.kv.hsk(self.kv_ctx) as i64).i64(self.kv.hsv(self.kv_ctx) as i64)
                                        .i32(self.kv_ctx as i32).i32(ng as i32).ptr(un).i32(QSA_UNION_ROW as i32)
                                        .ptr(p(x.proj, g0 * ly.qkv.nrows * 4)).i32(ly.qkv.nrows as i32).i32(self.kv.vrot as i32).ptr(p(x.o16, g0 * OUT_DIM * 2)))?;
                                    g0 += ng;
                                }
                            }
                        } else if pos0 + u - 1 > QSA_SHORT_MAX || no_short() {
                            masked = true;
                            let topk = self.hp.idx_top_k / self.hp.kpool;
                            let nw = self.ctx / 128;
                            let lds = self.ctx / 4;
                            let mut t0 = 0;
                            while t0 < u {
                                let nt = (u - t0).min(x.sb);
                                let npool = (pos0 + t0 + nt) >> 2;
                                if pos0 + t0 + nt - 1 > QSA_SHORT_MAX {
                                    self.b_idx_score_run_slot(h, slot, pool, x.qidx, t0, nt, npool, lds, x.scores)?;
                                }
                                let _o = prof::op(|| Op::new("idx_select").lt("qsa").tok(nt));
                                self.run(h, &self.k.b_idx_select, (nt as u32, 1, 1), 1024, &mut Args::new().ptr(x.scores).i32(lds as i32).ptr(posp)
                                    .i32(t0 as i32).i32(topk as i32).ptr(x.mask).i32(nw as i32))?;
                                if opts().maskstat {
                                    // debug: kept 16-key tiles per token pair (the work of fattn_qsa) against the keys one token keeps (<= 2048 + tail)
                                    static CALL: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
                                    let c = CALL.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                                    if c % 40 == 7 {
                                        h.stream_sync()?;
                                        let mut buf = vec![0u8; nt * nw * 4];
                                        h.d2h_ptr(&mut buf, unsafe { (x.mask as *mut u32).add(t0 * nw) } as *mut c_void)?;
                                        let w = |r: usize, i: usize| u32::from_le_bytes(buf[(r * nw + i) * 4..(r * nw + i) * 4 + 4].try_into().unwrap());
                                        let (mut tiles, mut pools1, mut npair, mut union_pools) = (0usize, 0usize, 0usize, 0usize);
                                        let mut r = 0;
                                        while r + 1 < nt {
                                            let pos = pos0 + t0 + r; let np = (pos + 1) >> 2;
                                            let mut kept = vec![false; np + 1];
                                            for i in 0..nw { let (a, b) = (w(r, i), w(r + 1, i)); pools1 += (a.count_ones() + b.count_ones()) as usize; union_pools += (a | b).count_ones() as usize;
                                                for bit in 0..32 { if (a | b) >> bit & 1 != 0 && i * 32 + bit <= np { kept[i * 32 + bit] = true; } } }
                                            for g in np.saturating_sub(4)..=np { if g < kept.len() { kept[g] = true; } }
                                            tiles += kept.chunks(4).filter(|c| c.iter().any(|&b| b)).count();
                                            npair += 1; r += 2;
                                        }
                                        if npair > 0 { eprintln!("maskstat pos {} pairs {} tiles/pair {:.0} (keys {:.0}) pools/token {:.0} union/pair {:.0} waste x{:.2}", pos0 + t0, npair, tiles as f64 / npair as f64, 16.0 * tiles as f64 / npair as f64,
                                            pools1 as f64 / (2 * npair) as f64, union_pools as f64 / npair as f64, 16.0 * tiles as f64 / npair as f64 / 2051.0); }
                                    }
                                }
                                t0 += nt;
                            }
                        }
                    }
                    let _o = prof::op(|| Op::new("attn").kv((self.hp.n_head_kv * (self.kv.hsk(1) + self.kv.hsv(1))) as u64, u, crate::core::shared::ATT_FPK, posp));
                    self.launches.set(self.launches.get() + 2);
                    if sel_att {
                    } else if masked {
                        self.fattn_qsa_paged_or_slot(h, slot, x.q16, kcl, vcl, u, posp, x.po, x.pml, x.mask, self.ctx / 128)?;
                    } else {
                        self.fattn_paged_or_slot(h, slot, x.q16, kcl, vcl, u, posp, 1, x.po, x.pml)?;
                    }
                    if !sel_att {
                    let _o = prof::op(|| Op::new("attn_merge").tok(u));
                    self.run(h, &pk.merge, (16, u as u32, 1), 256, &mut Args::new().ptr(x.po).ptr(x.pml).i32(1).i32(u as i32).ptr(posp)
                        .ptr(x.proj).i32(ly.qkv.nrows as i32).ptr(null()).ptr(x.o16).ptr(null()).ptr(null()).i32(self.kv.vrot as i32))?;
                    }
                    let _o = prof::op(|| wop("attn_out", &ly.wo).tok(u));
                    gemm(base, &ly.wo, ly.wo.nrows, x.o16, ly.wo.k, x.y, D)?;
                    d(&format!("attn_output-{il}"), x.y, D)?;
                } else {
                    let _o = prof::op(|| wop("gdn_qkvz", &ly.qkvz).tok(u));
                    let f16p = fe & crate::core::prefill::F16_GDN != 0 && !gdnpre8_on() && pk.has_h(ly.qkvz.q, bm);
                    if f16p {
                        self.launches.set(self.launches.get() + 1);
                        pk.gemm_h(h, ly.qkvz.q.unwrap(), p(base, ly.qkvz.off), 0, ly.qkvz.k, ly.qkvz.nrows, x.m16, D, null(), x.proj, GDN_QKVZ_ROWS, u, null(), null(), 0, bm)?;
                    } else { gemm(base, &ly.qkvz, ly.qkvz.nrows, x.m16, D, x.proj, GDN_QKVZ_ROWS)?; }
                    let _o = prof::op(|| wop("gdn_ab", &ly.ab).tok(u));
                    gemm(base, &ly.ab_pf, 128, x.m16, D, x.ab, 128)?;
                    let gi = ly.gdn_idx;
                    let ring = self.slot_conv(slot, gi);
                    let gdn_state = self.slot_state(slot, gi);
                    let _o = prof::op(|| Op::new("gdn_pre").tok(u));
                    // XTX_Q4_GDNPRE8: q4b_gdn_pre8 (f32); XTX_Q4_GDN_PRE8H: q4b_gdn_pre8_rh (balanced 8-tok/WG on f16 qkvz)
                    let use_pre8h = f16p && crate::models::qwen4::big4::gdn_pre8h_on();
                    let (kg, gx, nth) = if use_pre8h { (&self.b4.b_gdn_pre8_rh, u.div_ceil(8) as u32, 1024) }
                        else if gdnpre8_on() { (&self.k.b_gdn_pre8, u.div_ceil(8) as u32, 1024) }
                        else { (if f16p { &pk.gpre_h } else { &pk.gpre }, u as u32, 640) };
                    let ga = Args::new().ptr(x.proj).i32(GDN_QKVZ_ROWS as i32).ptr(ring).ptr(p(base, ly.convw))
                        .ptr(posp).ptr(x.ab).i32(128).ptr(p(base, ly.dt)).ptr(p(base, ly.ssm_a)).ptr(x.qn).ptr(x.kn).ptr(x.kq)
                        .ptr(x.v).ptr(x.eg).ptr(x.beta).i64(fb(self.eps));
                    self.run(h, kg, (gx, 1, 1), nth, &mut if use_pre8h || gdnpre8_on() { ga.i32(u as i32) } else { ga })?;
                    let _o = prof::op(|| Op::new("gdn_ring").tok(u));
                    self.run(h, if f16p { &pk.ring_h } else { &pk.ring }, (32, 1, 1), 256, &mut Args::new().ptr(x.proj).i32(GDN_QKVZ_ROWS as i32).ptr(ring).ptr(posp).i32(u as i32))?;
                    let _o = prof::op(|| Op::new("gdn").bytes(GDN_STATE_BYTES).tok(u));
                    if u >= pk.gdn_chunk_min.max(32) && crate::models::qwen4::big4::gdn_wy_on() {
                        // Reuse dead MoE scratch (x.mtp_x16 = bm, >= 49152*u bytes > nc*598016 bytes for all u >= 32)
                        let nc = u.div_ceil(32);
                        let wy_w = x.mtp_x16;
                        let wy_u = p(wy_w, nc * 32 * 4096 * 2);
                        let wy_m = p(wy_u, nc * 32 * 4096 * 2);
                        let wy_sc = p(wy_m, nc * 32 * 1024 * 2);
                        self.run(h, &self.b4.gdn_wy_prep, (nc as u32, 32, 1), 256, &mut Args::new().ptr(x.qn).ptr(x.kn).ptr(x.kq).ptr(x.v)
                            .ptr(x.eg).ptr(x.beta).i32(u as i32).ptr(wy_w).ptr(wy_u).ptr(wy_m).ptr(wy_sc))?;
                        self.run(h, &self.b4.gdn_scan_wy, (32, 4, 1), 256, &mut Args::new().ptr(x.qn).ptr(x.kn).ptr(wy_w).ptr(wy_u).ptr(wy_m)
                            .ptr(wy_sc).ptr(gdn_state).buf(&b.zero).i64(GSTATE as i64).i32(u as i32).ptr(x.o))?;
                    } else {
                        self.run(h, if u >= pk.gdn_chunk_min { &pk.gscan_c } else { &pk.gscan }, (32, 4, 1), 256, &mut Args::new().ptr(x.qn).ptr(x.kn).ptr(x.kq).ptr(x.v).ptr(x.eg)
                            .ptr(x.beta).ptr(gdn_state).buf(&b.zero).i64(GSTATE as i64).i32(u as i32).ptr(x.o))?;
                    }
                    let _o = prof::op(|| Op::new("gdn_norm").tok(u));
                    self.run(h, if f16p { &pk.gdn_out_h } else { &self.k.b_gdn_out }, ((u * 32).div_ceil(8) as u32, 1, 1), 256, &mut Args::new().ptr(x.o).ptr(x.proj).i32(GDN_QKVZ_ROWS as i32)
                        .ptr(p(base, ly.ssm_norm)).ptr(x.o16).i64(fb(self.eps)).i32(u as i32))?;
                    let _o = prof::op(|| wop("gdn_out", &ly.ssm_out).tok(u));
                    if i8on(crate::core::prefill::I8_SSM_OUT, &ly.ssm_out) {
                        q8x(x.o16, ly.ssm_out.k, ly.ssm_out.k)?;
                        gemm8(base, &ly.ssm_out, ly.ssm_out.nrows, x.y, D, bm, false)?;
                    } else { gemm(base, &ly.ssm_out, ly.ssm_out.nrows, x.o16, ly.ssm_out.k, x.y, D)?; }
                    d(&format!("linear_attn_out-{il}"), x.y, D)?;
                }
                // FFN mixer (combines the token-mixer output with the attention mixer's scatter weights)
                mixer(base, &ly.mix_f, x.li_f, 1, x.li_a)?;
                d(&format!("hc_mixed-{il}"), x.mf, D)?;
                // MoE: router -> top-8 -> grouping -> grouped gate/up GEMM -> swiglu -> grouped down; shared expert dense
                let _o = prof::op(|| wop("router", &ly.router).lt("moe").tok(u));
                gemmf(0, base, &ly.router, x.mf, D, x.rl, ROUTER_ROWS)?;
                let _o = prof::op(|| Op::new("moe_route").lt("moe").tok(u));
                self.run(h, &pk.route, (u.div_ceil(8) as u32, 1, 1), 256, &mut Args::new().ptr(x.rl).i32(ROUTER_ROWS as i32).ptr(x.ids).ptr(x.wts).i32(u as i32))?;
                let np = (u * 8) as i32;
                let moe_pers = crate::models::qwen4::big4::moe_persist_on() && swiglu_epi_on()
                    && self.b4.has_moe_persist(ly.gu.q, 2) && self.b4.has_moe_persist(ly.down.q, if f16y { 1 } else { 0 });
                self.run(h, &pk.count, ((u * 8).div_ceil(256) as u32, 1, 1), 256, &mut Args::new().ptr(x.ids).i32(np).ptr(x.counts))?;
                if moe_pers {
                    if crate::models::qwen4::big4::moe_lpt_on() {
                        self.run(h, &self.b4.moe_scan_lpt, (1, 1, 1), 256, &mut Args::new().ptr(x.counts).ptr(x.cursor).ptr(x.tiles).ptr(x.ntiles).i32(crate::models::qwen4::big4::moe_split_th()))?;
                    } else {
                        self.run(h, &self.b4.moe_scan_adapt, (1, 1, 1), 256, &mut Args::new().ptr(x.counts).ptr(x.cursor).ptr(x.tiles).ptr(x.ntiles))?;
                    }
                } else {
                    self.run(h, &pk.scan, (1, 1, 1), 256, &mut Args::new().ptr(x.counts).ptr(x.cursor).ptr(x.tiles).ptr(x.ntiles).i32(moebm(u) as i32))?;
                }
                self.run(h, &pk.scatter, ((u * 8).div_ceil(256) as u32, 1, 1), 256, &mut Args::new().ptr(x.ids).i32(np).ptr(x.cursor)
                    .ptr(x.sorted).ptr(x.pos_of))?;
                // grid bound of the grouped GEMMs: tiles <= rows / bm + 256 (one partial tile per expert); XTX_Q4_MOE_TIGHT=1 uses
                // the launch's bm (BM 128: 3/4 of the workgroups of the bm 64 bound, the others only read ntiles and exit)
                let max_tiles = (u * 8).div_ceil(if moe_tight() { moebm(u) as usize } else { 64 }) + 256;
                self.launches.set(self.launches.get() + 4);
                // profiler: experts with rows from the cursor (x.cursor: 256 ints), routed FLOPs of the u * 8 rows
                let _o = prof::op(|| Op::new("moe_gate_up").lt("moe").q(qname(&ly.gu)).cursor(ly.gu.estride as u64, x.cursor)
                    .flops(2.0 * (8 * u * ly.gu.nrows * ly.gu.k) as f64).tok(u));
                if swiglu_epi_on() {
                    // gate/up GEMMs with the swiglu epilogue: a16 / ash16 directly, no f32 gu / gsh, no swiglu_b launches
                    if moe_pers {
                        self.b4.run_moe_persist(h, ly.gu.q.unwrap(), p(base, ly.gu.off), ly.gu.estride, ly.gu.k, ly.gu.nrows,
                                                x.m16, D, x.sorted, x.a16, 512, x.tiles, x.ntiles, 2, 4)?;
                    } else {
                        pk.gemm_sw(h, ly.gu.q.unwrap(), p(base, ly.gu.off), ly.gu.estride, ly.gu.k, ly.gu.nrows, x.m16, D, x.sorted,
                                   x.a16, 512, u * 8, x.tiles, x.ntiles, max_tiles, moebm(u))?;
                    }
                    let _o = prof::op(|| wop("shexp_gate_up", &ly.gu_sh).lt("shexp").tok(u));
                    if i8on(crate::core::prefill::I8_SH_GU, &ly.gu_sh) {
                        q8x(x.m16, D, ly.gu_sh.k)?;
                        gemm8(base, &ly.gu_sh, ly.gu_sh.nrows, x.ash16, 512, bm, true)?;
                    } else {
                        self.launches.set(self.launches.get() + 1);
                        pk.gemm_sw(h, ly.gu_sh.q.unwrap(), p(base, ly.gu_sh.off), 0, ly.gu_sh.k, ly.gu_sh.nrows, x.m16, D, null(),
                                   x.ash16, 512, u, null(), null(), 0, bm)?;
                    }
                } else {
                    pk.gemm(h, ly.gu.q.unwrap(), p(base, ly.gu.off), ly.gu.estride, ly.gu.k, ly.gu.nrows, x.m16, D, x.sorted,
                            x.gu, 1024, u * 8, x.tiles, x.ntiles, max_tiles, moebm(u))?;
                    let _o = prof::op(|| wop("shexp_gate_up", &ly.gu_sh).lt("shexp").tok(u));
                    if i8on(crate::core::prefill::I8_SH_GU, &ly.gu_sh) {
                        q8x(x.m16, D, ly.gu_sh.k)?;
                        gemm8(base, &ly.gu_sh, ly.gu_sh.nrows, x.gsh, 1024, bm, false)?;
                    } else { gemm(base, &ly.gu_sh, ly.gu_sh.nrows, x.m16, D, x.gsh, 1024)?; }
                    let _o = prof::op(|| Op::new("moe_act").lt("moe").tok(u));
                    self.run(h, &pk.swiglu, ((u * 8) as u32, 2, 1), 256, &mut Args::new().ptr(x.gu).ptr(x.a16))?;
                    self.run(h, &pk.swiglu, (u as u32, 2, 1), 256, &mut Args::new().ptr(x.gsh).ptr(x.ash16))?;
                }
                let _o = prof::op(|| Op::new("moe_down").lt("moe").q(qname(&ly.down)).cursor(ly.down.estride as u64, x.cursor)
                    .flops(2.0 * (8 * u * ly.down.nrows * ly.down.k) as f64).tok(u));
                if moe_pers {
                    self.b4.run_moe_persist(h, ly.down.q.unwrap(), p(base, ly.down.off), ly.down.estride, ly.down.k, ly.down.nrows,
                                            x.a16, 512, null(), x.yd, D, x.tiles, x.ntiles, if f16y { 1 } else { 0 }, 8)?;
                } else if f16y {
                    pk.gemm_h(h, ly.down.q.unwrap(), p(base, ly.down.off), ly.down.estride, ly.down.k, ly.down.nrows, x.a16, 512, null(),
                              x.yd, D, u * 8, x.tiles, x.ntiles, max_tiles, moebm(u))?;
                } else {
                    pk.gemm(h, ly.down.q.unwrap(), p(base, ly.down.off), ly.down.estride, ly.down.k, ly.down.nrows, x.a16, 512, null(),
                            x.yd, D, u * 8, x.tiles, x.ntiles, max_tiles, moebm(u))?;
                }
                let _o = prof::op(|| wop("shexp_down", &ly.down_sh).lt("shexp").tok(u));
                if f16y {
                    // XTX_Q4_F16EPI bit 4 takes precedence over XTX_Q4_Q8I8 bit 16 (the int8 GEMM has no f16 output)
                    self.launches.set(self.launches.get() + 1);
                    pk.gemm_h(h, ly.down_sh.q.unwrap(), p(base, ly.down_sh.off), 0, ly.down_sh.k, ly.down_sh.nrows, x.ash16, 512, null(), x.ysh, D, u, null(), null(), 0, bm)?;
                } else if i8on(crate::core::prefill::I8_SH_DOWN, &ly.down_sh) {
                    q8x(x.ash16, 512, ly.down_sh.k)?;
                    gemm8(base, &ly.down_sh, ly.down_sh.nrows, x.ysh, D, bm, false)?;
                } else { gemm(base, &ly.down_sh, ly.down_sh.nrows, x.ash16, 512, x.ysh, D)?; }
            }
            // complete R (the last layer's MoE output); then the head on the tokens that need logits (decode kernels)
            let pend = !self.run_layers.is_empty();
            let hb = self.block(h, nl)?;
            if pend { hc_pre(9, x.li_f, p(hb, self.head_mix.norm), false)?; }
            if let Some(&last) = self.run_layers.last() { d(&format!("l_last-{last}"), r_buf.ptr, HD)?; }
            // overlap: gather the next chunk's PLE rows while the GPU works on this one
            let later = ci + 1 == chunks.len() && !hint.is_empty() && use_pinned_ple;       // look-ahead for the next call
            if (ci + 1 < chunks.len() || later) && self.ple.is_some() {
                let nxt = if later { &hint[..] } else { chunks[ci + 1] };
                let tail = &seq[seq.len().saturating_sub(np_ple)..];
                let mut s2 = Vec::with_capacity(tail.len() + nxt.len());
                s2.extend_from_slice(tail);
                s2.extend_from_slice(nxt);
                if use_pinned_ple {
                    let nslot = ple_slot ^ 1;
                    if pinned_used[nslot] { h.event_sync(&pb.rows_ev[nslot])?; }
                    let hr = &pb.hrows.as_ref().unwrap()[nslot];
                    let dst = unsafe { std::slice::from_raw_parts_mut(hr.ptr as *mut u8, nxt.len() * 16 * PLE_ROW) };
                    gather_into(&s2, tail.len(), nxt.len(), dst)?;
                    next_pinned = true;
                    if later { *pb.ahead.borrow_mut() = Some(PleAhead { slot: nslot, tail: tail.to_vec(), toks: hint.clone() }); }
                } else {
                    next_rows = Some(gather(&s2, tail.len(), nxt.len())?);
                }
            }
            for i in 0..u {
                let lastt = done + i + 1 == toks.len();
                if lastt {
                    if !want_last_logits && on_logits.is_none() && dump.is_none() { continue; }
                } else if (on_logits.is_none() && dump.is_none()) || done + i < self.logits_from.get() {
                    continue;
                }
                if hc_f16 {
                    self.run(h, &self.b4.b_h2f, ((HD / 2048) as u32, 1, 1), 256, &mut Args::new().ptr(p(r_buf.ptr, i * HD * 2)).buf(&b.r).i32(HD as i32))?;
                } else {
                    h.d2d_async(b.r.ptr, p(r_buf.ptr, i * sz(HD)), sz(HD))?;
                }
                let mut dd = |name: String, ptr: *mut c_void, n: usize| -> Result<()> { if let Some(f) = dump.as_mut() { h.sync()?; f(&name, done + i, ptr, n) } else { Ok(()) } };
                // the head's own dumps: only result_norm (l_last is dumped above for every token)
                let mut dh = |name: String, ptr: *mut c_void, n: usize| -> Result<()> { if name == "result_norm" { dd(name, ptr, n) } else { Ok(()) } };
                self.head(h, b.r.ptr, false, &mut dh)?;
                if let Some(f) = on_logits.as_mut() { h.sync()?; f(done + i, &self.logits(h)?)?; }
                if lastt && want_last_logits {
                    h.sync()?;
                    h.h2d(&b.pos, &((pos0 + i) as i32).to_le_bytes())?;
                    self.sample(h)?;
                }
            }
            // MTP: the MTP block's K / V + indexer keys of the chunk (its h rows: pend, then the chunk's residual rows)
            if self.mtp.is_some() {
                let mx = |r: *mut c_void, base: *mut c_void, mxr: &Mixer| -> Result<()> { mixer_r(r, base, mxr, x.li_a, 0, null()) };
                self.ingest_prefill_slot(h, slot, u, r_buf, x.mtp_x16, x.mtp_rr, &mx, x.mf, x.m16, x.proj, x.q16, x.iproj, x.qidx, hc_f16)?;
            }
            pos0 += u;
            done += u;
        }
        h.sync()?;
        if want_last_logits { Ok(Some(self.host_tok())) } else { Ok(None) }
    }

    pub fn pos(&self, h: &Hip) -> Result<usize> { h.sync()?; Ok(self.read_i32(h, "pos")? as usize) }

    /// Benchmark helper (decode-bench --fill-depth): SYNTHETIC context of d cells for depth timing: the attention K / V
    /// and QSA indexer cache cells [0, p0) of a real prefill (p0 = current position, a multiple of 16) are replicated over
    /// [p0, d) and the position set to d. The GDN states and the PLE history stay those of the prompt. Not a model of any
    /// real text: only the amount of cache the decode reads is right.
    pub fn fill_depth(&self, h: &Hip, d: usize) -> Result<()> {
        let p0 = self.pos(h)?;
        if p0 == 0 || p0 % 16 != 0 { bail!("--fill-depth: prompt length must be a positive multiple of 16 (is {p0})"); }
        if d > self.ctx || d < p0 { bail!("--fill-depth {d}: must be within [prompt, ctx]"); }
        if self.kv.kq8 || self.kv.v_quant() { bail!("--fill-depth: f16 KV only"); }
        let b = &self.b;
        let (hk, hv) = (self.kv.hsk(self.kv_ctx), self.kv.hsv(self.kv_ctx));
        if let Some(pg) = &self.paged {
            if p0 % crate::core::kvpool::PAGE_TOKENS != 0 {
                bail!("--fill-depth with XTX_Q4_PAGED_KV: prompt length must be a multiple of {} (is {p0})", crate::core::kvpool::PAGE_TOKENS);
            }
            self.ensure_pages(h, 0, d)?;
            h.sync()?;
            let src_pages = p0 / crate::core::kvpool::PAGE_TOKENS;
            let dst_pages = d.div_ceil(crate::core::kvpool::PAGE_TOKENS);
            let pages: Vec<u32> = pg.pool.borrow().slot_pages(0).to_vec();
            for lp in src_pages..dst_pages {
                let (sp, dp) = (pages[lp % src_pages] as usize, pages[lp] as usize);
                for l in 0..self.n_attn {
                    for kv in 0..self.hp.n_head_kv {
                        let kb = p(b.kc.ptr, (l * self.hp.n_head_kv + kv) * hk);
                        let vb = p(b.vc.ptr, (l * self.hp.n_head_kv + kv) * hv);
                        h.d2d_raw(p(kb, dp * 32768), p(kb, sp * 32768), 32768)?;
                        h.d2d_raw(p(vb, dp * 32768), p(vb, sp * 32768), 32768)?;
                    }
                    if self.qsa {
                        let pool = p(b.idxp.ptr, l * self.kv_ctx / 4 * 256);
                        h.d2d_raw(p(pool, dp * 4096), p(pool, sp * 4096), 4096)?;
                    }
                }
            }
        } else {
            for l in 0..self.n_attn {
                let mut c = p0;
                while c < d {
                    let n = p0.min(d - c) / 16 * 16;
                    if n == 0 { break; }
                    for kv in 0..self.hp.n_head_kv {
                        let kb = p(b.kc.ptr, (l * self.hp.n_head_kv + kv) * hk);
                        let vb = p(b.vc.ptr, (l * self.hp.n_head_kv + kv) * hv);
                        // 16-cell tiles are contiguous 8 KB blocks (16 dim chunks x 16 cells x f16) in both layouts
                        h.d2d_raw(p(kb, c / 16 * 8192), kb, n / 16 * 8192)?;
                        h.d2d_raw(p(vb, c / 16 * 8192), vb, n / 16 * 8192)?;
                    }
                    if self.qsa {
                        let pool = p(b.idxp.ptr, l * self.kv_ctx / 4 * 256);
                        h.d2d_raw(p(pool, c / 4 * 256), pool, n / 4 * 256)?;
                    }
                    c += n;
                }
            }
        }
        h.sync()?;
        self.pos_shift.set(d - p0);
        h.h2d(&b.pos, &(d as i32).to_le_bytes())
    }

    /// host side of a PLE decode step: rows of the token `seq.last()` (history = seq) into the host-mapped buffer
    /// select the QSA fast path for a decode step of the token at host index `i` (device position i + pos_shift)
    pub fn set_short_for(&self, i: usize) -> bool {
        let v = self.qsa && i + self.pos_shift.get() <= QSA_SHORT_MAX && !no_short();
        self.qsa_short.set(v);
        v
    }
    pub fn ple_rows(&self, seq: &[i32]) -> Result<()> {
        let Some(gt) = &self.ple else { return Ok(()) };
        let dst = unsafe { std::slice::from_raw_parts_mut(self.b.hrows.ptr as *mut u8, 16 * PLE_ROW) };
        gt.gather(&self.hp, seq, dst)
    }
}

/// XTX_Q4_PFSEL=P (default 2048; "off" = the exact mask path everywhere): a prefill batch whose first position is >= P attends through per-token selection lists (single-pass fused
/// q4b_fdxs_sel2_fused_* with XTX_Q4_FDXFUSE=1, or fdxs_sel + attn_merge_bs), no mask and no pair union; not bit-identical to the mask path
pub fn pfsel_min() -> usize { opts().pfsel }
/// XTX_Q4_SHORT=0 disables the QSA short-context fast path (A/B and identity checks)
pub fn no_short() -> bool { opts().no_short }

/// profiler: weight bytes of a matrix (one expert slot for expert tensors)
fn wbytes(m: &Mat) -> u64 {
    if m.estride > 0 { return m.estride as u64; }
    m.q.map(|q| { let (be, bb) = q.block(); (m.nrows * (m.k / be) * bb) as u64 }).unwrap_or(0)
}
fn qname(m: &Mat) -> &'static str { m.q.and_then(|q| q.kname()).unwrap_or("?") }
fn wop(role: &'static str, m: &Mat) -> Op { Op::new(role).q(qname(m)).bytes(wbytes(m)).flops(2.0 * (m.nrows * m.k) as f64).tok(1) }
fn eop(role: &'static str, m: &Mat, ids: *mut c_void, sh: &Mat) -> Op {
    Op::new(role).lt("moe").q(qname(m)).experts(m.estride as u64, ids, 8).bytes(wbytes(sh)).flops(2.0 * (8 * m.nrows * m.k + sh.nrows * sh.k) as f64).tok(1)
}
/// GDN state read + written per layer (in place) + conv ring
const GDN_STATE_BYTES: u64 = (8 * GSTATE + 4 * 8192 * 4) as u64;

/// The decode driver is the generic core driver (src/core/engine.rs); Qwen4 implements `Model` and `Decode` in
/// model/engine.rs.
pub use crate::core::engine::Decoder;
mod engine;

/// Per-slot state of snapshots and host swap (core::engine::SlotState)
impl SlotState for Q4<'_> {
    /// zero ONLY `slot`'s private recurrent state, sampling state, and paged KV pages without touching other slots
    fn reset_slot(&self, h: &Hip, slot: usize) -> Result<()> {
        if slot >= self.max_slots { bail!("reset_slot: slot {slot} >= {}", self.max_slots); }
        h.sync()?;
        let b = &self.b;
        h.memset_ptr(self.slot_conv(slot, 0), 0, self.conv_slot_floats() * 4)?;
        h.memset_ptr(self.slot_state(slot, 0), 0, self.state_slot_floats() * 4)?;
        h.memset_ptr(self.slot_pring(slot), 0, PRING * HD * 4)?;
        if self.qsa { h.memset_ptr(self.slot_idxr(slot, 0), 0, self.idxr_slot_elems() * 2)?; }
        if self.mtp.is_some() { h.memset_ptr(self.slot_pend(slot), 0, sz(HD))?; }
        let hbytes = self.hist_slot_i32s() * 4;
        h.memset_ptr(p(self.smp.hist.ptr, slot * hbytes), 0, hbytes)?;
        self.init_default_sp_slot(h, slot)?;
        if let Some(pg) = &self.paged { pg.reset_slot(h, slot)?; }
        if slot == 0 {
            for bf in [&b.pos, &b.tok, &b.zero, &b.e] { h.memset(bf, 0)?; }
            if let Some(vb) = &self.vb { h.memset(&vb.par, 0)?; }
            self.smp_on.set(false);
            self.pos_shift.set(0);
        }
        h.sync()
    }
    /// device regions of the per-sequence state that is not position-indexed: GDN conv rings, the delta-rule states (slot
    /// 0 only), the PLE conv history ring and, with MTP, the pending hidden row. Saved after a prefill and restored with
    /// the position, they resume the sequence exactly (KV, MTP KV, indexer and pooled-key caches are position-indexed).
    /// Slot 0 only: outside speculative decoding the live state is in slot 0 (prefill and decode use it, spec_end moves
    /// it back); slot 1 (MTP) is written by a verify before it is read (spec_start sets par = 0), so it is not state.
    /// Full model with MTP: 68 MB instead of 128 MB per snapshot.
    fn state_regions_slot(&self, slot: usize) -> Vec<(*mut c_void, usize)> {
        let mut v = vec![(self.slot_conv(slot, 0), self.conv_slot_floats() * 4)];
        if self.gstride == GSTATE { v.push((self.slot_state(slot, 0), self.state_slot_floats() * 4)); }
        else { for gi in 0..self.n_gdn.max(1) { v.push((self.slot_state(slot, gi), sz(GSTATE))); } }
        v.push((self.slot_pring(slot), PRING * HD * 4));
        if self.qsa { v.push((self.slot_idxr(slot, 0), self.idxr_slot_elems() * 2)); }
        if self.mtp.is_some() { v.push((self.slot_pend(slot), sz(HD))); }
        v
    }
    /// host prompt cache (docs/QWEN4.md section 17): the position-indexed caches of positions [0, pos) as device regions
    /// (address, bytes): per KV layer (trunk attention layers + the MTP layer) and kv head the K and V prefixes (16-key
    /// tiles, contiguous per head; f16: 512 bytes per key, q8_0: values + scales), with QSA the pooled indexer keys of the
    /// first ceil(pos / 4) pools (the 8-slot raw tail ring is saved in state_regions). Together with state_regions they are
    /// the whole per-sequence state of a prefix.
    /// Bounds: tiles <= ctx (pos <= ctx, ctx a multiple of 256), pools <= ctx / 4.
    fn kv_regions_slot(&self, slot: usize, pos: usize) -> Vec<(*mut c_void, usize)> {
        let b = &self.b;
        let pos = pos.min(self.ctx);
        let tiles = (pos.div_ceil(16) * 16).min(self.ctx);
        let (hk, hv) = (self.kv.hsk(self.kv_ctx), self.kv.hsv(self.kv_ctx));
        let mut v = vec![];
        if let Some(pg) = &self.paged {
            let pages_n = pos.div_ceil(crate::core::kvpool::PAGE_TOKENS).min(self.ctx / crate::core::kvpool::PAGE_TOKENS);
            let runs = {
                let pool = pg.pool.borrow();
                let pages = pool.slot_pages(slot);
                if pages.len() >= pages_n {
                    crate::core::kvpool::KvPool::coalesce_runs(&pages[..pages_n])
                } else if pages_n > 0 {
                    // Startup telemetry probes `kv_regions(1024)` before slot 0 has any allocated pages.
                    vec![(0u32, pages_n as u32)]
                } else {
                    vec![]
                }
            };
            let push_runs = |v: &mut Vec<(*mut c_void, usize)>, base: *mut c_void, per_page: usize| {
                for &(sp, np) in &runs {
                    v.push((p(base, sp as usize * per_page), np as usize * per_page));
                }
            };
            for l in 0..self.n_attn {
                for kv in 0..self.hp.n_head_kv {
                    let kh = p(b.kc.ptr, (l * self.hp.n_head_kv + kv) * hk);
                    let vh = p(b.vc.ptr, (l * self.hp.n_head_kv + kv) * hv);
                    if self.kv.kq8 {
                        push_runs(&mut v, kh, 64 * 256);
                        push_runs(&mut v, p(kh, self.kv_ctx * 256), 64 * 16);
                    } else {
                        push_runs(&mut v, kh, 64 * 512);
                    }
                    if self.kv.vq8 {
                        push_runs(&mut v, vh, 64 * 256);
                        push_runs(&mut v, p(vh, self.kv_ctx * 256), 64 * 16);
                    } else {
                        push_runs(&mut v, vh, 64 * 512);
                    }
                }
                if self.qsa {
                    push_runs(&mut v, p(b.idxp.ptr, l * self.kv_ctx / 4 * 256), 16 * 256);
                }
            }
            return v;
        }
        for l in 0..self.n_attn {
            for kv in 0..self.hp.n_head_kv {
                let kh = p(b.kc.ptr, (l * self.hp.n_head_kv + kv) * hk);
                let vh = p(b.vc.ptr, (l * self.hp.n_head_kv + kv) * hv);
                if self.kv.kq8 { v.push((kh, tiles * 256)); v.push((p(kh, self.kv_ctx * 256), tiles * 16)); } else { v.push((kh, tiles * 512)); }
                if self.kv.vq4 {
                    v.push((vh, tiles * 128));
                    for blk in 0..8 { v.push((p(vh, self.kv_ctx * 128 + blk * self.kv_ctx * 2), tiles * 2)); }
                } else if self.kv.vq8 {
                    v.push((vh, tiles * 256));
                    v.push((p(vh, self.kv_ctx * 256), tiles * 16));
                } else { v.push((vh, tiles * 512)); }
            }
            if self.qsa {
                v.push((p(b.idxp.ptr, l * self.kv_ctx / 4 * 256), pos.div_ceil(4).min(self.ctx / 4) * 256));
            }
        }
        v
    }
}


#[cfg(test)]
mod ahead_tests {
    use super::PleAhead;
    /// the rows gathered ahead are used only for the same tokens after the same history (a shorter ubatch is a prefix)
    #[test]
    fn ple_ahead_fits() {
        let a = PleAhead { slot: 1, tail: vec![7, 8], toks: vec![1, 2, 3, 4] };
        assert!(a.fits(&[7, 8], &[1, 2, 3, 4]) && a.fits(&[7, 8], &[1, 2]));
        assert!(!a.fits(&[7, 9], &[1, 2]), "another history");
        assert!(!a.fits(&[8], &[1, 2]), "a shorter history");
        assert!(!a.fits(&[7, 8], &[1, 3]), "other tokens");
        assert!(!a.fits(&[7, 8], &[1, 2, 3, 4, 5]), "more tokens than gathered");
    }
}

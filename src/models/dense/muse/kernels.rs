//! The Muse-Glimmer kernels (code object `dense_muse`, kernels/models/dense/muse/muse.hip) and their launch code: the Q4_K
//! embedding, the LM head scale and soft cap, the QK-norm of the batched prefill, the attention (decode and batched prefill). Tier 1 tests: src/testsuite/muse/gpu_t.rs.
use super::super::kernels::AttnArgs;
use super::super::model::Mat;
use crate::core::gguf::QType;
use crate::core::hip::{Args, Hip, Kernel, Module};
use crate::core::quant::gemv::QKernels;
use anyhow::{bail, Context, Result};
use std::ffi::c_void;

fn fbits(v: f32) -> i64 { v.to_bits() as i64 }
type P = *mut c_void;

/// waves (= query tokens) of a workgroup of dn_mattn_pre_d128_g16
pub(super) const PRE_NW: usize = 8;
/// row length of dn_mrmsnorm_6656 (the embedding length)
pub const NORM_N: usize = 6656;

pub struct MuseKernels { _m: Module, embed_q4_k: Kernel, softcap: Kernel, rmsnorm_heads: Kernel,
                         mnext: Kernel, attn_tree: Kernel, attn_pre: Kernel, merge_pre: Kernel, attn_dec: Kernel, merge_dec: Kernel, rmsnorm: Kernel, rmsnorm_h: Kernel,
                         _m2: Module, gemv2: Vec<(QType, QType, Kernel)>, q4: Vec<Kernel> }

impl MuseKernels {
    pub fn load(h: &Hip) -> Result<Self> {
        let m = h.load_module(&std::fs::read("kernels/dense_muse.hsaco").context("kernels/dense_muse.hsaco (run ./build.sh)")?)?;
        let k = |n: &str| h.kernel(&m, n);
        let m2 = h.load_module(&std::fs::read("kernels/dense_muse_gemv2.hsaco").context("kernels/dense_muse_gemv2.hsaco (run ./build.sh)")?)?;
        let mut gemv2 = vec![];
        for a in [QType::Q4K, QType::Q5K] { for b in [QType::IQ3XXS, QType::IQ3S] {
            gemv2.push((a, b, h.kernel(&m2, &format!("dn_gemv2_{}_{}", a.kname().unwrap(), b.kname().unwrap()))?));
        } }
        let q4 = (1..=8).map(|n| h.kernel(&m2, &format!("dn_gemv_q4_k_t32_b{n}"))).collect::<Result<_>>()?;
        Ok(MuseKernels { q4, _m2: m2, gemv2, embed_q4_k: k("dn_embed_q4_k")?, softcap: k("dn_softcap")?, rmsnorm_heads: k("dn_rmsnorm_heads")?,
                         mnext: k("dn_mnext_6656")?, attn_tree: k("dn_mattn_tree_d128_g16")?, attn_pre: k("dn_mattn_pre_d128_g16")?, merge_pre: k("dn_mattn_merge_pre_d128_gate")?,
                         attn_dec: k("dn_mattn_dec_d128_g16")?, merge_dec: k("dn_mattn_merge_d128_gate")?, rmsnorm: k("dn_mrmsnorm_6656")?, rmsnorm_h: k("dn_mrmsnorm_h_6656")?, _m: m })
    }

    /// rows tok[0..t) of the Q4_K table w ([n_vocab][n], n % 256 == 0) -> y [t][n] f32
    pub fn embed_q4_k(&self, h: &Hip, w: P, tok: P, y: P, n: usize, n_vocab: usize, t: usize) -> Result<()> {
        if n % 256 != 0 { bail!("dn_embed_q4_k: n {n} is not a multiple of 256"); }
        h.run(&self.embed_q4_k, (n.div_ceil(256) as u32, t as u32, 1), 256, &mut Args::new().ptr(w).ptr(tok).ptr(y).i32(n as i32).i32(n_vocab as i32))
    }
    /// n logits: y = cap * tanh(x * scale / cap), or x * scale when cap is None (y may be x)
    pub fn softcap(&self, h: &Hip, x: P, y: P, n: usize, scale: f32, cap: Option<f32>) -> Result<()> {
        let c = cap.unwrap_or(0.0);
        if cap.is_some_and(|c| !(c > 0.0 && c.is_finite())) { bail!("dn_softcap: cap {c} must be finite and > 0"); }
        let inv = if c > 0.0 { 1.0 / c } else { 0.0 };
        h.run(&self.softcap, (n.div_ceil(256) as u32, 1, 1), 256, &mut Args::new().ptr(x).ptr(y).i32(n as i32).i64(fbits(scale)).i64(fbits(inv)).i64(fbits(c)))
    }
    /// QK-norm of t tokens in place: per token z (row x + z * stride) the n_q Q heads at offset 0 and the n_k K heads at
    /// offset koff (floats), d values each; weights wq / wk [d]
    #[allow(clippy::too_many_arguments)]
    pub fn rmsnorm_heads(&self, h: &Hip, x: P, stride: usize, koff: usize, wq: P, wk: P, n_q: usize, n_k: usize, d: usize, t: usize, eps: f32) -> Result<()> {
        h.run(&self.rmsnorm_heads, ((n_q + n_k) as u32, t as u32, 1), 256, &mut Args::new().ptr(x).i32(stride as i32).i32(koff as i32).ptr(wq).ptr(wk)
            .i32(n_q as i32).i32(d as i32).i64(fbits(eps)))
    }
    /// prefill attention of t tokens, head dim 128 and 16 query heads per KV head (causal, from the device position), gated:
    /// arguments, partials and output as DnKernels::attn_pre. slot: the device int with the sequence of the tokens, or null (the first one)
    pub fn attn_pre(&self, h: &Hip, a: &AttnArgs, q_stride: usize, t: usize, slot: P) -> Result<()> { self.attn_rows(h, a, q_stride, t, slot, None) }
    /// tree: the rows are a tree of drafts, stored at the positions from a.pos[0]: (the position of each row in the text, the bit mask of the rows it sees)
    pub fn attn_rows(&self, h: &Hip, a: &AttnArgs, q_stride: usize, t: usize, slot: P, tree: Option<(P, P)>) -> Result<()> {
        if a.ns == 0 || t == 0 || a.gate.is_null() || a.kv_ctx < 64 || q_stride % 4 != 0 {
            bail!("dn_mattn_pre: {} splits, {t} tokens, kv_ctx {}, q stride {q_stride}, gate {:?}", a.ns, a.kv_ctx, a.gate);
        }
        let mut args = Args::new().ptr(a.q).i32(q_stride as i32)
            .ptr(a.kc).ptr(a.vc).i32(a.kv_ctx as i32).i32(a.win as i32).ptr(a.pos).i64(fbits(a.scale)).ptr(a.op).ptr(a.ml).i32(t as i32).ptr(slot);
        if let Some((tpos, anc)) = tree { args = args.ptr(tpos).ptr(anc); }
        h.run(if tree.is_some() { &self.attn_tree } else { &self.attn_pre }, (a.n_kv as u32, a.ns as u32, t.div_ceil(PRE_NW) as u32), PRE_NW as u32 * 32, &mut args)?;
        h.run(&self.merge_pre, ((a.n_kv * 16) as u32, t as u32, 1), 128, &mut Args::new().ptr(a.op).ptr(a.ml).ptr(a.gate).ptr(a.out).i32(a.ns as i32))
    }
    /// decode attention of one token, head dim 128 and 16 query heads per KV head, gated: arguments, partials and output as
    /// DnKernels::attn_dec
    pub fn attn_dec(&self, h: &Hip, a: &AttnArgs) -> Result<()> {
        if a.ns == 0 || a.gate.is_null() { bail!("dn_mattn_dec: {} splits, gate {:?}", a.ns, a.gate); }
        h.run(&self.attn_dec, (a.n_kv as u32, a.ns as u32, 1), 128, &mut Args::new().ptr(a.q).ptr(a.kc).ptr(a.vc).i32(a.kv_ctx as i32)
            .i32(a.win as i32).ptr(a.pos).i64(fbits(a.scale)).ptr(a.op).ptr(a.ml))?;
        h.run(&self.merge_dec, ((a.n_kv * 16) as u32, 1, 1), 128, &mut Args::new().ptr(a.op).ptr(a.ml).ptr(a.gate).ptr(a.out).i32(a.ns as i32))
    }
    /// the end of a block of the prefill: rmsnorm(t, w1), x += t, rmsnorm_h(x, w2) -> y16 (the same bits), for `rows` rows of NORM_N values
    #[allow(clippy::too_many_arguments)]
    pub fn next(&self, h: &Hip, x: P, t: P, w1: P, w2: P, y16: P, rows: usize, eps1: f32, eps2: f32) -> Result<()> {
        h.run(&self.mnext, (rows as u32, 1, 1), 256, &mut Args::new().ptr(x).ptr(t).ptr(w1).ptr(w2).ptr(y16).i64(fbits(eps1)).i64(fbits(eps2)))
    }
    /// `rows` rows of NORM_N values: DnKernels::rmsnorm, bit-exact and faster (y may be x)
    pub fn rmsnorm(&self, h: &Hip, x: P, w: P, y: P, n: usize, rows: usize, eps: f32) -> Result<()> {
        if n != NORM_N { bail!("dn_mrmsnorm: n {n} (instantiated: {NORM_N})"); }
        h.run(&self.rmsnorm, (rows as u32, 1, 1), 256, &mut Args::new().ptr(x).ptr(w).ptr(y).i64(fbits(eps)))
    }
    /// the same with f16 results (the verify batch). Not bit-exact equal to DnKernels::rmsnorm_h, which the prefill keeps: no gain there
    pub fn rmsnorm_h(&self, h: &Hip, x: P, w: P, y16: P, n: usize, rows: usize, eps: f32) -> Result<()> {
        if n != NORM_N { bail!("dn_mrmsnorm_h: n {n} (instantiated: {NORM_N})"); }
        h.run(&self.rmsnorm_h, (rows as u32, 1, 1), 256, &mut Args::new().ptr(x).ptr(w).ptr(y16).i64(fbits(eps)))
    }
    /// y [t][ytok] = the GEMVs of the t q8 rows xq [t][K] (t <= 8 for Q4_K) with the matrix m: Q4_K with 32 lanes for each row, the other types with the
    /// kernels of the core. A token has the same bits for each t
    #[allow(clippy::too_many_arguments)]
    pub fn gemv(&self, h: &Hip, qk: &QKernels, m: &Mat, xq: P, xd: P, y: P, ytok: usize, t: usize) -> Result<()> {
        if m.q != QType::Q4K || t > self.q4.len() { return qk.gemvb_raw(h, m.q, m.w, m.k, m.rows, xq, xd, y, t, m.k, ytok).map(|_| ()); }
        h.run(&self.q4[t - 1], (m.rows.div_ceil(4) as u32, 1, 1), 128, &mut Args::new().ptr(m.w).ptr(xq).ptr(xd).ptr(y).i32(m.k as i32).i32(m.rows as i32)
            .i32(m.k as i32).i32(ytok as i32))
    }
    /// ya = the GEMV of the q8 row xq with matrix a, yb with matrix b, in one launch: the same bits as the two GEMVs of the core. false
    /// (nothing launched): no kernel for the two types
    #[allow(clippy::too_many_arguments)]
    pub fn gemv2(&self, h: &Hip, a: &Mat, b: &Mat, xq: P, xd: P, ya: P, yb: P) -> Result<bool> {
        let Some(k) = self.gemv2.iter().find(|k| (k.0, k.1) == (a.q, b.q)).filter(|_| a.k == b.k && a.k >= 2048 && a.rows % 8 == 0 && b.rows % 8 == 0) else { return Ok(false) };
        let ga = a.rows / 4; // 32 lanes for each row
        h.run(&k.2, ((ga + b.rows / 8) as u32, 1, 1), 128, &mut Args::new().ptr(a.w).ptr(b.w).ptr(xq).ptr(xd).ptr(ya).ptr(yb).i32(a.k as i32)
            .i32(a.rows as i32).i32(b.rows as i32))?;
        Ok(true)
    }
}

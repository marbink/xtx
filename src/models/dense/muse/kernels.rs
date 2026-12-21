//! The Muse-Glimmer kernels (code object `dense_muse`, kernels/models/dense/muse/muse.hip) and their launch code: the Q4_K
//! embedding, the LM head scale and soft cap, the QK-norm of the batched prefill, the fused small kernels of the decode step. Tier 1 tests: src/testsuite/muse/gpu_t.rs.
use super::super::kernels::RopeArgs;
use crate::core::hip::{Args, Hip, Kernel, Module};
use anyhow::{bail, Context, Result};
use std::ffi::c_void;

fn fbits(v: f32) -> i64 { v.to_bits() as i64 }
type P = *mut c_void;

pub struct MuseKernels { _m: Module, embed_q4_k: Kernel, softcap: Kernel, rmsnorm_heads: Kernel, norm_add_norm_q8: Kernel,
                         swiglu_q8: Kernel, qk_norm_rope_kv: Kernel }

impl MuseKernels {
    pub fn load(h: &Hip) -> Result<Self> {
        let m = h.load_module(&std::fs::read("kernels/dense_muse.hsaco").context("kernels/dense_muse.hsaco (run ./build.sh)")?)?;
        let k = |n: &str| h.kernel(&m, n);
        Ok(MuseKernels { embed_q4_k: k("dn_embed_q4_k")?, softcap: k("dn_softcap")?, rmsnorm_heads: k("dn_rmsnorm_heads")?,
                      norm_add_norm_q8: k("dn_norm_add_norm_q8")?, swiglu_q8: k("dn_swiglu_q8")?,
                      qk_norm_rope_kv: k("dn_qk_norm_rope_kv_d128")?, _m: m })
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
    /// one row of n values (n % 256 == 0, n <= 8192): tn = rmsnorm(t, wt, eps_t); x = add ? x + tn : tn (t may be x when
    /// add is false); y = rmsnorm(x, wn, eps); y quantised to q8 (xq [n] int8, xd [n / 32] f32). The values of dn_rmsnorm,
    /// dn_add, dn_rmsnorm and quantize_q8 bit for bit
    #[allow(clippy::too_many_arguments)]
    pub fn norm_add_norm_q8(&self, h: &Hip, t: P, wt: P, eps_t: f32, x: P, add: bool, wn: P, eps: f32, xq: P, xd: P, n: usize) -> Result<()> {
        if n % 256 != 0 || n > 8192 { bail!("dn_norm_add_norm_q8: n {n} must be a multiple of 256 and <= 8192"); }
        h.run(&self.norm_add_norm_q8, (1, 1, 1), 256, &mut Args::new().ptr(t).ptr(wt).i64(fbits(eps_t)).ptr(x).i32(add as i32).ptr(wn).i64(fbits(eps))
            .ptr(xq).ptr(xd).i32(n as i32))
    }
    /// n values (n % 256 == 0): y = silu(g) * u quantised to q8 (xq [n] int8, xd [n / 32] f32); the values of dn_swiglu and
    /// quantize_q8 bit for bit
    pub fn swiglu_q8(&self, h: &Hip, g: P, u: P, xq: P, xd: P, n: usize) -> Result<()> {
        if n % 256 != 0 { bail!("dn_swiglu_q8: n {n} is not a multiple of 256"); }
        h.run(&self.swiglu_q8, ((n / 256) as u32, 1, 1), 256, &mut Args::new().ptr(g).ptr(u).ptr(xq).ptr(xd))
    }
    /// one decode token (a.t 1, head dim d 128): the QK-norm of the n_head Q heads at a.q and the n_kv K heads at a.k
    /// (weights wq / wk [d], in place), then RoPE and the KV store of a (DnKernels::rope_kv); the values of
    /// dn_rmsnorm_heads + dn_rope_kv_d128 bit for bit
    pub fn qk_norm_rope_kv(&self, h: &Hip, d: usize, a: &RopeArgs, wq: P, wk: P, eps: f32) -> Result<()> {
        if d != 128 || a.t != 1 { bail!("dn_qk_norm_rope_kv: head dim {d} and {} tokens (instantiated for d 128, one token)", a.t); }
        if a.n_rot > d || a.n_rot % 2 != 0 { bail!("dn_qk_norm_rope_kv: n_rot {} for head dim {d}", a.n_rot); }
        h.run(&self.qk_norm_rope_kv, ((a.n_head + a.n_kv) as u32, 1, 1), d as u32, &mut Args::new().ptr(a.q).ptr(a.k).ptr(a.v).ptr(wq).ptr(wk)
            .i64(fbits(eps)).ptr(a.kc).ptr(a.vc).i32(a.kv_ctx as i32).ptr(a.pos).ptr(a.ff).i64(fbits(a.theta_scale)).i32(a.n_rot as i32)
            .i32(a.n_head as i32))
    }
}

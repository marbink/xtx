//! The Muse-Glimmer kernels (code object `dense_muse`, kernels/models/dense/muse/muse.hip) and their launch code: the Q4_K
//! embedding, the LM head scale and soft cap, the QK-norm of the batched prefill. Tier 1 tests: src/testsuite/muse/gpu_t.rs.
use crate::core::hip::{Args, Hip, Kernel, Module};
use anyhow::{bail, Context, Result};
use std::ffi::c_void;

fn fbits(v: f32) -> i64 { v.to_bits() as i64 }
type P = *mut c_void;

pub struct MuseKernels { _m: Module, embed_q4_k: Kernel, softcap: Kernel, rmsnorm_heads: Kernel }

impl MuseKernels {
    pub fn load(h: &Hip) -> Result<Self> {
        let m = h.load_module(&std::fs::read("kernels/dense_muse.hsaco").context("kernels/dense_muse.hsaco (run ./build.sh)")?)?;
        let k = |n: &str| h.kernel(&m, n);
        Ok(MuseKernels { embed_q4_k: k("dn_embed_q4_k")?, softcap: k("dn_softcap")?, rmsnorm_heads: k("dn_rmsnorm_heads")?, _m: m })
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
}

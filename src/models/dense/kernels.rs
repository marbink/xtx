//! The kernels of the dense code object (kernels/models/dense/common/dense.hip) and their launch code. The forward pass and the
//! Tier 1 tests (src/testsuite/dense/gpu_t.rs) use the same launch functions. The kernel shapes (head dim D, group size
//! G) are compile-time instantiations: `rope_kv` and `attn_dec` select the instantiation and refuse other shapes.
use crate::core::hip::{Args, Hip, Kernel, Module};
use anyhow::{bail, Context, Result};
use std::ffi::c_void;

/// threads of a decode-attention workgroup (dn::ATT_NT in attn_dense.h)
pub const ATT_NT: u32 = 256;
/// the (head dim, group size) pairs of dn_attn_dec_d{D}_g{G}
pub const ATTN_SHAPES: [(usize, usize); 2] = [(64, 4), (128, 16)];

fn fbits(v: f32) -> i64 { v.to_bits() as i64 }
type P = *mut c_void;

pub struct DnKernels {
    _m: Module,
    embed: Kernel, embed_q4_k: Kernel, softcap: Kernel, rmsnorm: Kernel, rmsnorm_heads: Kernel, rmsnorm_h: Kernel, swiglu: Kernel, add: Kernel,
    rope: [Kernel; 2],
    dec: [Kernel; 2],
    merge: [Kernel; 2], merge_gate: Kernel,
    pre: [Kernel; 2], merge_pre: [Kernel; 2], merge_pre_gate: Kernel,
}

/// arguments of dn_rope_kv_d{D}: T tokens from the position in `pos` (device int)
pub struct RopeArgs {
    pub q: P, pub q_stride: usize, pub k: P, pub v: P, pub kv_stride: usize,
    /// the layer's K and V caches ([n_kv][kv_ctx][D] f16)
    pub kc: P, pub vc: P, pub kv_ctx: usize,
    pub pos: P,
    /// frequency factors [n_rot / 2] (f32) or null
    pub ff: P,
    pub theta_scale: f32, pub n_rot: usize, pub n_head: usize, pub n_kv: usize, pub t: usize,
}

/// arguments of dn_attn_dec_d{D}_g{G} and the merge
pub struct AttnArgs {
    /// q [n_kv * G][D] f32; out [n_kv * G][D] f32
    pub q: P, pub kc: P, pub vc: P, pub kv_ctx: usize,
    /// window in tokens, 0 = global
    pub win: usize,
    pub pos: P, pub scale: f32,
    /// split partials: op [n_head][ns][D] f32, ml [n_head][ns][2] f32
    pub op: P, pub ml: P, pub ns: usize,
    pub n_kv: usize,
    /// element-wise sigmoid gate [n_head][D] (f32) or null (no gate)
    pub gate: P,
    pub out: P,
}

fn shape_idx(d: usize, g: Option<usize>) -> Result<usize> {
    match (d, g) {
        (64, None) | (64, Some(4)) => Ok(0),
        (128, None) | (128, Some(16)) => Ok(1),
        _ => bail!("dense kernels: no instantiation for head dim {d}{} (instantiated: {ATTN_SHAPES:?})", g.map(|g| format!(", group {g}")).unwrap_or_default()),
    }
}

impl DnKernels {
    pub fn load(h: &Hip) -> Result<Self> {
        let m = h.load_module(&std::fs::read("kernels/dense.hsaco").context("kernels/dense.hsaco (run ./build.sh)")?)?;
        let k = |n: &str| h.kernel(&m, n);
        Ok(DnKernels {
            embed: k("dn_embed_q8_0")?, embed_q4_k: k("dn_embed_q4_k")?, softcap: k("dn_softcap")?, rmsnorm_heads: k("dn_rmsnorm_heads")?, rmsnorm: k("dn_rmsnorm")?, rmsnorm_h: k("dn_rmsnorm_h")?, swiglu: k("dn_swiglu")?, add: k("dn_add")?,
            rope: [k("dn_rope_kv_d64")?, k("dn_rope_kv_d128")?],
            dec: [k("dn_attn_dec_d64_g4")?, k("dn_attn_dec_d128_g16")?],
            merge: [k("dn_attn_merge_d64")?, k("dn_attn_merge_d128")?], merge_gate: k("dn_attn_merge_d128_gate")?,
            pre: [k("dn_attn_pre_d64_g4")?, k("dn_attn_pre_d128_g16")?], merge_pre: [k("dn_attn_merge_pre_d64")?, k("dn_attn_merge_pre_d128")?],
            merge_pre_gate: k("dn_attn_merge_pre_d128_gate")?,
            _m: m,
        })
    }

    /// rows tok[0..t) of the Q8_0 table w ([n_vocab][n]) -> y [t][n] f32
    pub fn embed_q8_0(&self, h: &Hip, w: P, tok: P, y: P, n: usize, n_vocab: usize, t: usize) -> Result<()> {
        if n % 32 != 0 { bail!("dn_embed_q8_0: n {n} is not a multiple of 32"); }
        h.run(&self.embed, (n.div_ceil(256) as u32, t as u32, 1), 256, &mut Args::new().ptr(w).ptr(tok).ptr(y).i32(n as i32).i32(n_vocab as i32))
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
    /// `rows` rows of n values: y = rmsnorm(x) * w (y may be x)
    pub fn rmsnorm(&self, h: &Hip, x: P, w: P, y: P, n: usize, rows: usize, eps: f32) -> Result<()> {
        h.run(&self.rmsnorm, (rows as u32, 1, 1), 256, &mut Args::new().ptr(x).ptr(w).ptr(y).i32(n as i32).i64(fbits(eps)))
    }
    /// QK-norm of t tokens in place: per token z (row x + z * stride) the n_q Q heads at offset 0 and the n_k K heads at
    /// offset koff (floats), d values each; weights wq / wk [d]
    #[allow(clippy::too_many_arguments)]
    pub fn rmsnorm_heads(&self, h: &Hip, x: P, stride: usize, koff: usize, wq: P, wk: P, n_q: usize, n_k: usize, d: usize, t: usize, eps: f32) -> Result<()> {
        h.run(&self.rmsnorm_heads, ((n_q + n_k) as u32, t as u32, 1), 256, &mut Args::new().ptr(x).i32(stride as i32).i32(koff as i32).ptr(wq).ptr(wk)
            .i32(n_q as i32).i32(d as i32).i64(fbits(eps)))
    }
    /// rmsnorm with an f16 output y16 [rows][n]
    pub fn rmsnorm_h(&self, h: &Hip, x: P, w: P, y16: P, n: usize, rows: usize, eps: f32) -> Result<()> {
        h.run(&self.rmsnorm_h, (rows as u32, 1, 1), 256, &mut Args::new().ptr(x).ptr(w).ptr(y16).i32(n as i32).i64(fbits(eps)))
    }
    pub fn swiglu(&self, h: &Hip, g: P, u: P, y: P, n: usize) -> Result<()> {
        h.run(&self.swiglu, (n.div_ceil(256) as u32, 1, 1), 256, &mut Args::new().ptr(g).ptr(u).ptr(y).i32(n as i32))
    }
    pub fn add(&self, h: &Hip, a: P, b: P, y: P, n: usize) -> Result<()> {
        h.run(&self.add, (n.div_ceil(256) as u32, 1, 1), 256, &mut Args::new().ptr(a).ptr(b).ptr(y).i32(n as i32))
    }
    /// RoPE on Q and K, K and V stored in the layer cache (head dim d)
    pub fn rope_kv(&self, h: &Hip, d: usize, a: &RopeArgs) -> Result<()> {
        let k = &self.rope[shape_idx(d, None)?];
        if a.n_rot > d || a.n_rot % 2 != 0 { bail!("dn_rope_kv: n_rot {} for head dim {d}", a.n_rot); }
        h.run(k, ((a.n_head + a.n_kv) as u32, a.t as u32, 1), (d / 2) as u32, &mut Args::new().ptr(a.q).i32(a.q_stride as i32).ptr(a.k).ptr(a.v)
            .i32(a.kv_stride as i32).ptr(a.kc).ptr(a.vc).i32(a.kv_ctx as i32).ptr(a.pos).ptr(a.ff).i64(fbits(a.theta_scale)).i32(a.n_rot as i32)
            .i32(a.n_head as i32))
    }
    /// decode attention of one token (head dim d, group size g): the splits, then the merge (gated when a.gate is not null)
    pub fn attn_dec(&self, h: &Hip, d: usize, g: usize, a: &AttnArgs) -> Result<()> {
        let i = shape_idx(d, Some(g))?;
        if a.ns == 0 { bail!("dn_attn_dec: 0 splits"); }
        h.run(&self.dec[i], (a.n_kv as u32, a.ns as u32, 1), ATT_NT, &mut Args::new().ptr(a.q).ptr(a.kc).ptr(a.vc).i32(a.kv_ctx as i32)
            .i32(a.win as i32).ptr(a.pos).i64(fbits(a.scale)).ptr(a.op).ptr(a.ml))?;
        let m = if a.gate.is_null() { &self.merge[i] } else if i == 1 { &self.merge_gate } else { bail!("dn_attn_merge: no gated instantiation for head dim {d}") };
        h.run(m, ((a.n_kv * g) as u32, 1, 1), d as u32, &mut Args::new().ptr(a.op).ptr(a.ml).ptr(a.gate).ptr(a.out).i32(a.ns as i32))
    }
    /// prefill attention of t tokens (causal, from the device position): q rows at a.q + z * q_stride, output f16
    /// [t][n_head][d] at a.out; partials a.op [t][n_head][ns][d], a.ml [t][n_head][ns][2]; a.gate: null, or (head dim 128
    /// only) the element-wise sigmoid gate [t][n_head][d] f32
    pub fn attn_pre(&self, h: &Hip, d: usize, g: usize, a: &AttnArgs, q_stride: usize, t: usize) -> Result<()> {
        let i = shape_idx(d, Some(g))?;
        if a.ns == 0 || t == 0 { bail!("dn_attn_pre: {} splits, {t} tokens", a.ns); }
        if !a.gate.is_null() && i != 1 { bail!("dn_attn_merge_pre: no gated instantiation for head dim {d}"); }
        h.run(&self.pre[i], (a.n_kv as u32, a.ns as u32, t as u32), ATT_NT, &mut Args::new().ptr(a.q).i32(q_stride as i32).ptr(a.kc).ptr(a.vc)
            .i32(a.kv_ctx as i32).i32(a.win as i32).ptr(a.pos).i64(fbits(a.scale)).ptr(a.op).ptr(a.ml))?;
        if a.gate.is_null() {
            h.run(&self.merge_pre[i], ((a.n_kv * g) as u32, t as u32, 1), d as u32, &mut Args::new().ptr(a.op).ptr(a.ml).ptr(a.out).i32(a.ns as i32))
        } else {
            h.run(&self.merge_pre_gate, ((a.n_kv * g) as u32, t as u32, 1), d as u32, &mut Args::new().ptr(a.op).ptr(a.ml).ptr(a.gate).ptr(a.out).i32(a.ns as i32))
        }
    }
}

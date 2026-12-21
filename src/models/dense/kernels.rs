//! The kernels of the dense code object (kernels/models/dense/dense.hip) and their launch code. The forward pass and the
//! Tier 1 tests (src/testsuite/dense_gpu_t.rs) use the same launch functions. The kernel shapes (head dim D, group size
//! G) are compile-time instantiations: `rope_kv` selects the instantiation and refuses other shapes.
use crate::core::hip::{Args, Hip, Kernel, Module};
use anyhow::{bail, Context, Result};
use std::ffi::c_void;

fn fbits(v: f32) -> i64 { v.to_bits() as i64 }
type P = *mut c_void;

pub struct DnKernels {
    _m: Module,
    embed: Kernel, rmsnorm: Kernel, swiglu: Kernel, add: Kernel,
    rope: [Kernel; 2],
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

fn shape_idx(d: usize) -> Result<usize> {
    match d {
        64 => Ok(0),
        128 => Ok(1),
        _ => bail!("dense kernels: no instantiation for head dim {d} (instantiated: 64, 128)"),
    }
}

impl DnKernels {
    pub fn load(h: &Hip) -> Result<Self> {
        let m = h.load_module(&std::fs::read("kernels/dense.hsaco").context("kernels/dense.hsaco (run ./build.sh)")?)?;
        let k = |n: &str| h.kernel(&m, n);
        Ok(DnKernels {
            embed: k("dn_embed_q8_0")?, rmsnorm: k("dn_rmsnorm")?, swiglu: k("dn_swiglu")?, add: k("dn_add")?,
            rope: [k("dn_rope_kv_d64")?, k("dn_rope_kv_d128")?],
            _m: m,
        })
    }

    /// rows tok[0..t) of the Q8_0 table w ([n_vocab][n]) -> y [t][n] f32
    pub fn embed_q8_0(&self, h: &Hip, w: P, tok: P, y: P, n: usize, n_vocab: usize, t: usize) -> Result<()> {
        if n % 32 != 0 { bail!("dn_embed_q8_0: n {n} is not a multiple of 32"); }
        h.run(&self.embed, (n.div_ceil(256) as u32, t as u32, 1), 256, &mut Args::new().ptr(w).ptr(tok).ptr(y).i32(n as i32).i32(n_vocab as i32))
    }
    /// `rows` rows of n values: y = rmsnorm(x) * w (y may be x)
    pub fn rmsnorm(&self, h: &Hip, x: P, w: P, y: P, n: usize, rows: usize, eps: f32) -> Result<()> {
        h.run(&self.rmsnorm, (rows as u32, 1, 1), 256, &mut Args::new().ptr(x).ptr(w).ptr(y).i32(n as i32).i64(fbits(eps)))
    }
    pub fn swiglu(&self, h: &Hip, g: P, u: P, y: P, n: usize) -> Result<()> {
        h.run(&self.swiglu, (n.div_ceil(256) as u32, 1, 1), 256, &mut Args::new().ptr(g).ptr(u).ptr(y).i32(n as i32))
    }
    pub fn add(&self, h: &Hip, a: P, b: P, y: P, n: usize) -> Result<()> {
        h.run(&self.add, (n.div_ceil(256) as u32, 1, 1), 256, &mut Args::new().ptr(a).ptr(b).ptr(y).i32(n as i32))
    }
    /// RoPE on Q and K, K and V stored in the layer cache (head dim d)
    pub fn rope_kv(&self, h: &Hip, d: usize, a: &RopeArgs) -> Result<()> {
        let k = &self.rope[shape_idx(d)?];
        if a.n_rot > d || a.n_rot % 2 != 0 { bail!("dn_rope_kv: n_rot {} for head dim {d}", a.n_rot); }
        h.run(k, ((a.n_head + a.n_kv) as u32, a.t as u32, 1), (d / 2) as u32, &mut Args::new().ptr(a.q).i32(a.q_stride as i32).ptr(a.k).ptr(a.v)
            .i32(a.kv_stride as i32).ptr(a.kc).ptr(a.vc).i32(a.kv_ctx as i32).ptr(a.pos).ptr(a.ff).i64(fbits(a.theta_scale)).i32(a.n_rot as i32)
            .i32(a.n_head as i32))
    }
}

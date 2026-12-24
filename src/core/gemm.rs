//! The quantised-weight WMMA GEMM of kernels/gemm.hsaco without the other prefill objects. `PK` (core/prefill.rs) also
//! loads the attention and elementwise objects of the first model; a model that has its own attention (the dense family) loads only
//! this. The kernel of each (type, tile rows) is the one `PK::load_cfg` selects in its default configuration (the same
//! switches of core/opts.rs: deq_fast, gemm_pipe, gemm_pipe_types, gemm_pf; no probe kernels), and the launch is the one of
//! `PK::gemm` / `PK::gemm_sw` for a dense call (no tile list, BM 64 or 128; here also 256).
use crate::core::gguf::QType;
use crate::core::hip::{Args, Hip, Kernel, Module};
use crate::core::opts::opts;
use crate::core::prefill::{deq_fast, gemm_pipe, gemm_pipe_type, FD_TYPES, GEMM_TYPES, PL_TYPES};
use anyhow::{bail, Context, Result};
use std::collections::HashMap;
use std::ffi::c_void;

/// the kernel names (plain, swiglu epilogue) of type q at tile rows bm in the default configuration of PK::load_cfg
pub fn gemm_names(q: QType, bm: u32) -> (String, String) {
    let pfm = opts().gemm_pf.as_str();
    let pf = if pfm == "all" || (pfm == "q6" && q == QType::Q6K) { "p" } else { "" };
    let fds = if FD_TYPES.contains(&q) && deq_fast(q) { "_fd" } else { "" };
    let pl = if !fds.is_empty() && PL_TYPES.contains(&q) && gemm_pipe_type(q) { gemm_pipe() } else { None };
    let kn = q.kname().unwrap();
    match pl {
        Some(v) => (format!("gemm_{kn}_m{bm}_fd_pl{v}"), format!("gemm_{kn}_m{bm}_sw_fd_pl{v}")),
        None => (format!("gemm_{kn}_m{bm}{pf}{fds}"), format!("gemm_{kn}_m{bm}{pf}_sw{fds}")),
    }
}

pub struct Gemm { _m: Module, k: HashMap<(QType, u32), (Kernel, Kernel)> }

impl Gemm {
    pub fn load(h: &Hip) -> Result<Self> {
        let m = h.load_module(&std::fs::read("kernels/gemm.hsaco").context("kernels/gemm.hsaco (run ./build.sh)")?)?;
        let mut k = HashMap::new();
        for q in GEMM_TYPES {
            for bm in [64u32, 128] {
                let (g, s) = gemm_names(q, bm);
                k.insert((q, bm), (h.kernel(&m, &g)?, h.kernel(&m, &s)?));
            }
            // the 256-row tile (bit-exact): each weight is prepared one time for 256 rows. Most kernels take the same
            // time, but they need less power, so the GPU clock is higher in all the kernels: use it for all the types together
            if gemm_names(q, 128).0.ends_with("_fd_pl1") { let (g, s) = gemm_names(q, 256); k.insert((q, 256), (h.kernel(&m, &g)?, h.kernel(&m, &s)?)); }
        }
        Ok(Gemm { _m: m, k })
    }
    /// tile rows for m tokens of type q: 64 up to 64 tokens, 256 when the type has it and the last tile is more than half full, else 128
    fn bm_for(&self, q: QType, m: usize) -> u32 {
        if m <= 64 { 64 } else if self.k.contains_key(&(q, 256)) && (m % 256 == 0 || m % 256 > 128) { 256 } else { 128 }
    }
    fn kern(&self, q: QType, k: usize, nrows: usize, bm: u32, sw: bool) -> Result<&Kernel> {
        if nrows % 128 != 0 || k % 64 != 0 { bail!("gemm: nrows {nrows} % 128 or K {k} % 64 != 0"); }
        let p = self.k.get(&(q, bm)).with_context(|| format!("no gemm kernel for {q:?} bm {bm}"))?;
        Ok(if sw { &p.1 } else { &p.0 })
    }
    /// y[r][n] (f32, row stride ldy) = sum_k x[r][k] w[n][k], x f16 (row stride ldx halves), rows 0..m, n < nrows
    #[allow(clippy::too_many_arguments)]
    pub fn gemm(&self, h: &Hip, q: QType, w: *mut c_void, k: usize, nrows: usize, x: *mut c_void, ldx: usize, y: *mut c_void, ldy: usize, m: usize) -> Result<()> {
        let bm = self.bm_for(q, m);
        let kern = self.kern(q, k, nrows, bm, false)?;
        if m == 0 { return Ok(()); }
        h.run(kern, (m.div_ceil(bm as usize) as u32, (nrows / 128) as u32, 1), 256, &mut Args::new().ptr(w).i64(0).i32(k as i32)
            .ptr(x).i32(ldx as i32).ptr(std::ptr::null_mut()).ptr(y).i32(ldy as i32).i32(m as i32).ptr(std::ptr::null_mut()).ptr(std::ptr::null_mut()))
    }
    /// gate/up with the swiglu epilogue: w = [gate H rows | up H rows] (nrows = 2H), y16[r][d] = f16(silu(g) * u) (row
    /// stride ldy halves)
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_sw(&self, h: &Hip, q: QType, w: *mut c_void, k: usize, nrows: usize, x: *mut c_void, ldx: usize, y: *mut c_void, ldy: usize, m: usize) -> Result<()> {
        let bm = self.bm_for(q, m);
        let kern = self.kern(q, k, nrows, bm, true)?;
        if ldy < nrows / 2 { bail!("gemm_sw: ldy {ldy} < nrows / 2"); }
        if m == 0 { return Ok(()); }
        h.run(kern, (m.div_ceil(bm as usize) as u32, (nrows / 128) as u32, 1), 256, &mut Args::new().ptr(w).i64(0).i32(k as i32)
            .ptr(x).i32(ldx as i32).ptr(std::ptr::null_mut()).ptr(y).i32(ldy as i32).i32(m as i32).ptr(std::ptr::null_mut()).ptr(std::ptr::null_mut()))
    }
}

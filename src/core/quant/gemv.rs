//! Quantised-weight kernels: dequant-to-f32, x -> q8 activation quantisation, batch-1 GEMV (dense and MoE expert slots).
use crate::core::gguf::QType;
use crate::core::hip::{Args, DevBuf, Hip, Kernel, Module};
use anyhow::{Context, Result};
use std::cell::RefCell;
use std::collections::HashMap;
use std::ffi::c_void;
use std::ptr::null_mut;

// GEMV kernel selection: (lanes per row, waves per workgroup, variant). variant = base + 100*wide:
//   base 1|2|4 = direct kernel (gemv_*) with that unroll of the unit loop, 11|13 = LDS-staged software-pipelined kernel
//   (gemvp_*) with prefetch distance 1|3, 99 = load-only probe (gemvraw_*, wrong results, calibration only);
//   wide 0 = 32-weight units, 1 = 128-weight units (*_x4), 2 = 64-weight units (*_x2, IQ2_S/IQ3_S only).
// Not every combination is compiled (see kernels/core/gemv.hip); a missing one is reported as an error.
pub const TPRS: [u32; 4] = [4, 8, 16, 32];
pub const NWS: [u32; 2] = [2, 4];
pub const UNRS: [u32; 15] = [1, 2, 4, 11, 13, 101, 102, 111, 201, 202, 211, 99, 199, 299, 113];

pub struct QKernels {
    _mods: Vec<Module>,
    gemv_mod: Module,
    /// Anomaly 5 (XTX_IC groups): kernels/gemv_nt.hsaco (non-temporal weight loads) and the switch that selects
    /// it for the quantised GEMVs launched while it is on (the main model's layers and LM head, see Model::nt_scope)
    nt_mod: Option<Module>, gemv_nt: RefCell<HashMap<String, Option<Kernel>>>, pub nt: std::cell::Cell<bool>,
    /// Infinity Cache study: the role of the GEMV being issued is non-temporal (XTX_IC groups; NtRole guard in model.rs);
    /// initial value false (set per call site by NtRole)
    pub ntrole: std::cell::Cell<bool>,
    pub quantize: Kernel,
    deq: HashMap<QType, Kernel>,
    gemv: RefCell<HashMap<String, Option<Kernel>>>,
    gemvf: HashMap<QType, Kernel>,
    /// cap on the number of workgroups of the LDS-staged kernel (each walks several row groups)
    pub lds_wgs: usize,
}

pub const QUANT_TYPES: [QType; 11] = [QType::Q8_0, QType::Q2K, QType::Q3K, QType::Q6K, QType::IQ2S, QType::IQ3S, QType::IQ4XS,
                                      QType::IQ3XXS, QType::Q4K, QType::IQ4NL, QType::Q5K];
pub const FLOAT_TYPES: [QType; 3] = [QType::F32, QType::BF16, QType::F16];
/// weights read through the f32-activation path only (no int8 kernels)
pub fn is_float(q: QType) -> bool { FLOAT_TYPES.contains(&q) }

/// Device buffers of the q8 activations: int8 values + one f32 scale per 32 values.
pub struct Xq { pub q: DevBuf, pub d: DevBuf, pub n: usize }

/// One GEMV launch description. `w` points to the weight tensor (expert 0 for 3-D tensors).
pub struct GemvArgs {
    pub w: *mut c_void,
    pub k: usize,
    pub nrows: usize,
    pub expert_stride: usize, // bytes between experts
    pub ids: *mut c_void,      // device int32[nslots] or null (then expert 0, one slot)
    pub nslots: usize,
    pub x_stride: usize,       // elements between the x vectors of consecutive slots (0 = shared x)
}

impl QKernels {
    pub fn load(h: &Hip) -> Result<Self> {
        let md = h.load_module(&std::fs::read("kernels/dequant.hsaco").context("kernels/dequant.hsaco (run ./build.sh)")?)?;
        let mg = h.load_module(&std::fs::read("kernels/gemv.hsaco").context("kernels/gemv.hsaco (run ./build.sh)")?)?;
        let mut deq = HashMap::new();
        let mut gemvf = HashMap::new();
        for q in QUANT_TYPES.iter().chain(FLOAT_TYPES.iter()) {
            let n = q.kname().unwrap();
            deq.insert(*q, h.kernel(&md, &format!("dequant_{n}"))?);
            gemvf.insert(*q, h.kernel(&mg, &format!("gemvf_{n}_t16"))?);
        }
        let quantize = h.kernel(&mg, "quantize_q8")?;
        let nt_mod = if ["w", "wproj", "wout", "wexp", "head"].iter().any(|g| crate::core::shared::ic_nt(g)) {
            println!("qk: non-temporal weight loads for (some of) the main model's GEMVs (XTX_IC groups, kernels/gemv_nt.hsaco)");
            Some(h.load_module(&std::fs::read("kernels/gemv_nt.hsaco").context("kernels/gemv_nt.hsaco (run ./build.sh)")?)?)
        } else { None };
        Ok(Self { _mods: vec![md], gemv_mod: mg, nt_mod, gemv_nt: RefCell::new(HashMap::new()), nt: std::cell::Cell::new(false),
                  ntrole: std::cell::Cell::new(false), quantize, deq, gemv: RefCell::new(HashMap::new()), gemvf, lds_wgs: 1536 })
    }

    /// Dequantise `ngroups` groups of 32 elements starting at `w` into `y` (f32).
    pub fn dequant(&self, h: &Hip, q: QType, w: *mut c_void, y: &DevBuf, ngroups: usize) -> Result<()> {
        let k = self.deq.get(&q).with_context(|| format!("no dequant kernel for {q:?}"))?;
        h.run(k, (ngroups.div_ceil(256) as u32, 1, 1), 256, &mut Args::new().ptr(w).buf(y).i64(ngroups as i64))
    }

    pub fn alloc_xq(&self, h: &Hip, n: usize) -> Result<Xq> {
        Ok(Xq { q: h.alloc(n)?, d: h.alloc(n / 32 * 4)?, n })
    }
    pub fn quantize(&self, h: &Hip, x: &DevBuf, xq: &Xq) -> Result<()> {
        h.run(&self.quantize, (xq.n.div_ceil(256) as u32, 1, 1), 256, &mut Args::new().buf(x).buf(&xq.q).buf(&xq.d).i32(xq.n as i32))
    }

    /// Default (lanes per row, waves per workgroup, variant) per type and row length, picked from the bench-gemv sweeps
    /// of 2026-12-02 (8-expert MoE calls for the expert types, whole matrix for the dense ones; see DESIGN.md M1).
    pub fn default_cfg(q: QType, k: usize) -> (u32, u32, u32) {
        match (q, k) {
            (QType::IQ2S, _) | (QType::IQ3S, 2048..) => (16, 4, 201), // 64-weight units
            (QType::IQ3S, _) => (8, 4, 201),
            (QType::IQ4XS, _) => (16, 4, 2),
            (QType::Q2K, _) => (16, 4, 101),                           // 128-weight units
            (QType::Q3K, ..=1024) => (4, 4, 101),
            (QType::Q3K, _) => (16, 4, 101),
            (QType::Q6K, 4096..) => (16, 4, 1),
            // K <= 1024 (shared-expert down, K = 512: 16 units per row): 16 lanes. Bit-identical to the former 32-lane
            // choice there (lanes 16..31 held 0, the first butterfly step added exact zeros), 4.70 -> 4.40 us for B = 4.
            (QType::Q6K, ..=1024) => (16, 4, 1),
            (QType::Q6K, _) => (32, 4, 2),
            (QType::Q8_0, 4096..) | (QType::Q8_0, ..=1024) => (16, 2, 1),
            // Qwen4 types (Q0, untuned: correctness first; the verify batch kernels exist for exactly these)
            (QType::IQ3XXS, _) => (16, 4, 201),                       // 64-weight units, as IQ3_S K=2048
            (QType::Q4K, ..=1024) => (4, 4, 101),                      // 128-weight units
            (QType::Q4K, _) => (16, 4, 101),
            (QType::Q5K, _) => (32, 4, 1), // 17 % (1 token) and 21 % (3 tokens) faster than (32, 4, 2)
            (QType::IQ4NL, ..=1024) => (16, 4, 2),
            (QType::IQ4NL, _) => (32, 4, 2),
            _ => {
                let (qk, _) = q.block();
                let units = k / qk * if qk == 256 { 8 } else { 1 };
                (if units >= 64 { 32 } else if units >= 16 { 16 } else { 8 }, 4, 2)
            }
        }
    }

    /// Config of the shared-expert part of a fused routed + shared launch. XTX_Q4_MOEFUSE=1 (default off): a Q8_0 shared
    /// expert whose stand-alone config has another workgroup size than the routed part (Qwen4 down, (16, 2, 1)) runs with
    /// the routed part's NW; TPR and UNR are unchanged, so every row is computed as in the stand-alone kernel.
    fn fused_cfg_b(qb: QType, cb: (u32, u32, u32), ca: (u32, u32, u32)) -> (u32, u32, u32) {
        if qb == QType::Q8_0 && cb.1 != ca.1 && moefuse() { (cb.0, ca.1, cb.2) } else { cb }
    }

    /// rows covered by one workgroup
    pub fn rows_per_wg((tpr, nw, v): (u32, u32, u32)) -> usize {
        if v % 100 == 99 { return 16; }
        (nw * (32 / tpr)) as usize
    }
    fn kernel_name(q: QType, (tpr, nw, v): (u32, u32, u32)) -> String {
        let t = q.kname().unwrap();
        let w = match v / 100 { 1 => "_x4", 2 => "_x2", _ => "" };
        match v % 100 {
            99 => format!("gemvraw_{t}{w}_t8"),
            b @ 11..=19 => format!("gemvp_{t}{w}_t{tpr}_w{nw}_p{}", b - 10),
            b => format!("gemv_{t}{w}_t{tpr}_w{nw}_u{b}"),
        }
    }
    fn gemv_kernel(&self, h: &Hip, name: &str) -> Option<Kernel> {
        if let (true, true, Some(m)) = (self.nt.get(), self.ntrole.get(), self.nt_mod.as_ref()) {
            return *self.gemv_nt.borrow_mut().entry(name.to_string()).or_insert_with(|| h.kernel(m, name).ok());
        }
        *self.gemv.borrow_mut().entry(name.to_string()).or_insert_with(|| h.kernel(&self.gemv_mod, name).ok())
    }
    /// weights per work unit of a variant
    fn unit_elems(q: QType, v: u32) -> usize {
        let (qk, _) = q.block();
        let base = if qk == 256 { 32 } else { qk };
        base * match v / 100 { 1 => 4, 2 => 2, _ => 1 }
    }

    pub fn gemv(&self, h: &Hip, q: QType, cfg: (u32, u32, u32), a: &GemvArgs, xq: &Xq, y: &DevBuf) -> Result<()> {
        self.gemv_raw(h, q, cfg, a, xq.q.ptr, xq.d.ptr, y.ptr)
    }
    /// same with raw device pointers: q8 values, per-32 scales (both of slot 0), output
    pub fn gemv_raw(&self, h: &Hip, q: QType, cfg: (u32, u32, u32), a: &GemvArgs, xq: *mut c_void, xd: *mut c_void, y: *mut c_void) -> Result<()> {
        self.gemv_raw_sh(h, q, cfg, a, xq, xd, y, 0)
    }
    /// x of slot s at xq + (s >> xsh) * x_stride (xsh = 3: one x per token for 8 expert slots per token)
    #[allow(clippy::too_many_arguments)]
    pub fn gemv_raw_sh(&self, h: &Hip, q: QType, cfg: (u32, u32, u32), a: &GemvArgs, xq: *mut c_void, xd: *mut c_void, y: *mut c_void, xsh: u32) -> Result<()> {
        let (tpr, nw, unr) = cfg;
        let name = Self::kernel_name(q, cfg);
        let k = self.gemv_kernel(h, &name).with_context(|| format!("kernel {name} not compiled"))?;
        let k = &k;
        let rows_per_wg = Self::rows_per_wg(cfg);
        let (tpr, nw) = if unr % 100 == 99 { (8, 4) } else { (tpr, nw) };
        let ngroups = a.nrows.div_ceil(rows_per_wg);
        if (11..=19).contains(&(unr % 100)) {
            let units = a.k / Self::unit_elems(q, unr);
            if units % tpr as usize != 0 || !(units / tpr as usize).is_power_of_two() {
                anyhow::bail!("pipelined gemv needs tpr dividing the {units} units per row");
            }
            let total = ngroups * a.nslots;
            let per = total.div_ceil(self.lds_wgs.max(1));
            let tab = match q { QType::IQ2S => 8192, QType::IQ3S => 2048, QType::IQ3XXS => 1024, _ => 0 };  // = T::TAB_BYTES (kernels/lib/qtypes.h)
            let nx = if a.x_stride != 0 { a.nslots } else { 1 };
            let shm = (tab + nx * (a.k + a.k / 32 * 4)) as u32;
            if shm > 64 * 1024 { anyhow::bail!("pipelined gemv: {shm} bytes of LDS needed"); }
            return h.run_shm(k, (total.div_ceil(per) as u32, 1, 1), nw * 32, shm, &mut Args::new().ptr(a.w).ptr(xq).ptr(xd).ptr(y)
                .i32(a.k as i32).i32(a.nrows as i32).i64(a.expert_stride as i64).ptr(a.ids).i32(a.x_stride as i32)
                .i32(a.nslots as i32).i32(per as i32));
        }
        let grid = (ngroups as u32, a.nslots as u32, 1);
        h.run(k, grid, nw * 32, &mut Args::new().ptr(a.w).ptr(xq).ptr(xd).ptr(y).i32(a.k as i32).i32(a.nrows as i32)
            .i64(a.expert_stride as i64).ptr(a.ids).i32(a.x_stride as i32).i32(xsh as i32))
    }

    /// Dense GEMV over `nb` tokens (MTP verify) with the default configuration of (q, k): token b reads xq + b*xtok
    /// (and its scales), writes y + b*ytok. nb = 1 uses the batch-1 kernel; nb > 5 is split into groups of <= 5 (5: Opt 7).
    /// Every token's result is bit-identical to the batch-1 kernel (same lane mapping and accumulation order).
    #[allow(clippy::too_many_arguments)]
    pub fn gemvb_raw(&self, h: &Hip, q: QType, w: *mut c_void, k: usize, nrows: usize, xq: *mut c_void, xd: *mut c_void,
                     y: *mut c_void, nb: usize, xtok: usize, ytok: usize) -> Result<usize> {
        self.gemvb_raw_cfg(h, q, Self::default_cfg(q, k), w, k, nrows, xq, xd, y, nb, xtok, ytok)
    }
    /// same with an explicit (tpr, nw, variant) configuration (benchmarks / tests)
    #[allow(clippy::too_many_arguments)]
    pub fn gemvb_raw_cfg(&self, h: &Hip, q: QType, cfg: (u32, u32, u32), w: *mut c_void, k: usize, nrows: usize, xq: *mut c_void,
                         xd: *mut c_void, y: *mut c_void, nb: usize, xtok: usize, ytok: usize) -> Result<usize> {
        let mut launches = 0;
        let mut b0 = 0;
        let base = Self::kernel_name(q, cfg);
        let (pre, rest) = base.split_once('_').unwrap();
        while b0 < nb {
            let mut n = (nb - b0).min(8);
            if n > 5 && self.gemv_kernel(h, &format!("{pre}b{n}_{rest}")).is_none() { n = 5; }
            let off = |p: *mut c_void, bytes: usize| unsafe { (p as *mut u8).add(bytes) as *mut c_void };
            let (xq_b, xd_b, y_b) = (off(xq, b0 * xtok), off(xd, b0 * xtok / 32 * 4), off(y, b0 * ytok * 4));
            if n == 1 {
                let ga = GemvArgs { w, k, nrows, expert_stride: 0, ids: null(), nslots: 1, x_stride: 0 };
                self.gemv_raw(h, q, cfg, &ga, xq_b, xd_b, y_b)?;
            } else {
                let name = format!("{pre}b{n}_{rest}");
                let kern = self.gemv_kernel(h, &name).with_context(|| format!("batched kernel {name} not compiled"))?;
                let nw = cfg.1;
                let rows_per_wg = Self::rows_per_wg(cfg);
                h.run(&kern, (nrows.div_ceil(rows_per_wg) as u32, 1, 1), nw * 32, &mut Args::new().ptr(w).ptr(xq_b).ptr(xd_b).ptr(y_b)
                    .i32(k as i32).i32(nrows as i32).i32(xtok as i32).i32(ytok as i32))?;
            }
            launches += 1;
            b0 += n;
        }
        Ok(launches)
    }
    /// Two dense matrices (`a` then `b`: type, weights, rows) with the same K and input over `nb` tokens; the rows of `b` follow those of
    /// `a` in the output. One launch when a kernel exists for the pair (kernels/core/gemv.hip gemv2b*) and nb <= 8, else one for each
    /// matrix; bit-identical either way. Returns the number of launches.
    #[allow(clippy::too_many_arguments)]
    pub fn gemvb2_raw(&self, h: &Hip, a: (QType, *mut c_void, usize), b: (QType, *mut c_void, usize), k: usize, xq: *mut c_void, xd: *mut c_void,
                      y: *mut c_void, nb: usize, xtok: usize, ytok: usize) -> Result<usize> {
        let (ca, cb) = (Self::default_cfg(a.0, k), Self::default_cfg(b.0, k));
        let (ra, rb) = (Self::rows_per_wg(ca), Self::rows_per_wg(cb));
        if nb <= 8 && ca.1 == cb.1 && a.2 % ra == 0 {
            let name = format!("gemv2b{nb}_{}__{}", a.0.kname().unwrap(), b.0.kname().unwrap());
            if let Some(kern) = self.gemv_kernel(h, &name) {
                h.run(&kern, ((a.2 / ra + b.2.div_ceil(rb)) as u32, 1, 1), ca.1 * 32, &mut Args::new().ptr(a.1).ptr(b.1).ptr(xq).ptr(xd).ptr(y)
                    .i32(k as i32).i32(a.2 as i32).i32(b.2 as i32).i32(xtok as i32).i32(ytok as i32))?;
                return Ok(1);
            }
        }
        let yb = unsafe { (y as *mut u8).add(a.2 * 4) as *mut c_void };
        Ok(self.gemvb_raw(h, a.0, a.1, k, a.2, xq, xd, y, nb, xtok, ytok)? + self.gemvb_raw(h, b.0, b.1, k, b.2, xq, xd, yb, nb, xtok, ytok)?)
    }
    /// Routed-expert GEMV (expert slots, `a.ids`) and the shared-expert dense GEMV over `nb` tokens (`qb`, wb: kb x nrowsb,
    /// token b: xqb + b*xtok, yb + b*ytok) in ONE launch when a fused kernel exists for the pair of default configurations
    /// (kernels/core/gemv.hip gemvfu*), else two launches; bit-identical either way.
    /// Returns the number of launches.
    #[allow(clippy::too_many_arguments)]
    pub fn gemv_moe_shared(&self, h: &Hip, qa: QType, a: &GemvArgs, xqa: *mut c_void, xda: *mut c_void, ya: *mut c_void, xsha: u32,
                           qb: QType, wb: *mut c_void, kb: usize, nrowsb: usize, xqb: *mut c_void, xdb: *mut c_void, yb: *mut c_void,
                           nb: usize, xtok: usize, ytok: usize) -> Result<usize> {
        let ca = Self::default_cfg(qa, a.k);
        let cb = Self::fused_cfg_b(qb, Self::default_cfg(qb, kb), ca);
        // Opt 4: routed experts deduplicated across the nb tokens (verify batches; slots = 8 per token)
        let dd = nb >= 2 && a.nslots == 8 * nb && !a.ids.is_null();
        let fusable = nb <= 8 && (qb != QType::Q8_0 || moefuse()) && ca.1 == cb.1 && ca.2 % 100 < 10 && cb.2 % 100 < 10;
        let name = format!("gemvf{}{nb}_{}__{}", if dd { "d" } else { "u" }, Self::kernel_name(qa, ca).trim_start_matches("gemv_"),
                           Self::kernel_name(qb, cb).trim_start_matches("gemv_"));
        let kern = if fusable { self.gemv_kernel(h, &name) } else { None };
        let Some(kern) = kern else {
            if dd {
                self.gemv_dedup(h, qa, ca, a, xqa, xda, ya, xsha, nb)?;
            } else {
                self.gemv_raw_sh(h, qa, ca, a, xqa, xda, ya, xsha)?;
            }
            return Ok(1 + self.gemvb_raw(h, qb, wb, kb, nrowsb, xqb, xdb, yb, nb, xtok, ytok)?);
        };
        let ga = a.nrows.div_ceil(Self::rows_per_wg(ca));
        let gb = nrowsb.div_ceil(Self::rows_per_wg(cb));
        let grid = (ga as u32, (a.nslots + gb.div_ceil(ga)) as u32, 1);
        h.run(&kern, grid, ca.1 * 32, &mut Args::new().ptr(a.w).ptr(xqa).ptr(xda).ptr(ya).i32(a.k as i32).i32(a.nrows as i32)
            .i64(a.expert_stride as i64).ptr(a.ids).i32(a.x_stride as i32).i32(xsha as i32).i32(a.nslots as i32)
            .ptr(wb).ptr(xqb).ptr(xdb).ptr(yb).i32(kb as i32).i32(nrowsb as i32).i32(xtok as i32).i32(ytok as i32))?;
        Ok(1)
    }

    /// Opt 9: gemv_moe_shared for the gate/up projections with the swiglu + q8 of moe_act(_b) as a ticket epilogue
    /// (kernels/core/gemv.hip gemvfa*): routed slot s -> aq/ad + s*512, shared token t -> aqs/ads + t*512; cnt: nslots + 1
    /// zeroed counters. None (nothing launched) when no fused kernel exists for the configuration.
    #[allow(clippy::too_many_arguments)]
    pub fn gemv_moe_shared_act(&self, h: &Hip, qa: QType, a: &GemvArgs, xqa: *mut c_void, xda: *mut c_void, ya: *mut c_void, xsha: u32,
                               qb: QType, wb: *mut c_void, kb: usize, nrowsb: usize, xqb: *mut c_void, xdb: *mut c_void, yb: *mut c_void,
                               nb: usize, xtok: usize, ytok: usize, aq: *mut c_void, ad: *mut c_void, aqs: *mut c_void, ads: *mut c_void,
                               cnt: *mut c_void) -> Result<Option<usize>> {   // cnt: (nslots + 1) x 16 zeroed counters
        let ca = Self::default_cfg(qa, a.k);
        let cb = Self::fused_cfg_b(qb, Self::default_cfg(qb, kb), ca);
        let dd = nb >= 2 && a.nslots == 8 * nb && !a.ids.is_null();
        let fusable = nb <= 8 && (qb != QType::Q8_0 || moefuse()) && ca.1 == cb.1 && ca.2 % 100 < 10 && cb.2 % 100 < 10 && a.nrows == 1024 && nrowsb == 1024
            && ytok == 1024 && a.nslots <= 64 && !a.ids.is_null();
        if !fusable { return Ok(None); }
        let name = format!("gemvfa{}{nb}_{}__{}", if dd { "d" } else { "u" }, Self::kernel_name(qa, ca).trim_start_matches("gemv_"),
                           Self::kernel_name(qb, cb).trim_start_matches("gemv_"));
        let Some(kern) = self.gemv_kernel(h, &name) else { return Ok(None) };
        let ga = a.nrows.div_ceil(Self::rows_per_wg(ca));
        let gb = nrowsb.div_ceil(Self::rows_per_wg(cb));
        let grid = (ga as u32, (a.nslots + gb.div_ceil(ga)) as u32, 1);
        h.run(&kern, grid, ca.1 * 32, &mut Args::new().ptr(a.w).ptr(xqa).ptr(xda).ptr(ya).i32(a.k as i32).i32(a.nrows as i32)
            .i64(a.expert_stride as i64).ptr(a.ids).i32(a.x_stride as i32).i32(xsha as i32).i32(a.nslots as i32)
            .ptr(wb).ptr(xqb).ptr(xdb).ptr(yb).i32(kb as i32).i32(nrowsb as i32).i32(xtok as i32).i32(ytok as i32)
            .ptr(aq).ptr(ad).ptr(aqs).ptr(ads).ptr(cnt))?;
        Ok(Some(1))
    }

    /// Routed-expert GEMV over the 8*nb slots of nb tokens, slots of the same expert paired so that one workgroup reads the
    /// weights for two tokens (Opt 4, gemvd_* kernels; per slot bit-identical to gemv_raw_sh)
    #[allow(clippy::too_many_arguments)]
    pub fn gemv_dedup(&self, h: &Hip, q: QType, cfg: (u32, u32, u32), a: &GemvArgs, xq: *mut c_void, xd: *mut c_void, y: *mut c_void,
                      xsh: u32, nb: usize) -> Result<()> {
        let _ = nb;
        let name = format!("gemvd_{}", Self::kernel_name(q, cfg).trim_start_matches("gemv_"));
        let k = self.gemv_kernel(h, &name).with_context(|| format!("kernel {name} not compiled"))?;
        let grid = (a.nrows.div_ceil(Self::rows_per_wg(cfg)) as u32, a.nslots as u32, 1);
        h.run(&k, grid, cfg.1 * 32, &mut Args::new().ptr(a.w).ptr(xq).ptr(xd).ptr(y).i32(a.k as i32).i32(a.nrows as i32)
            .i64(a.expert_stride as i64).ptr(a.ids).i32(a.x_stride as i32).i32(xsh as i32).i32(a.nslots as i32))
    }

    /// f32-activation GEMV (F32/BF16 weights) over `nb` tokens: x + b*xtok, y + b*ytok (floats)
    #[allow(clippy::too_many_arguments)]
    pub fn gemvfb_raw(&self, h: &Hip, q: QType, w: *mut c_void, k: usize, nrows: usize, x: *mut c_void, y: *mut c_void,
                      nb: usize, xtok: usize, ytok: usize) -> Result<usize> {
        let mut launches = 0;
        let mut b0 = 0;
        while b0 < nb {
            let n = (nb - b0).min(8);
            let off = |p: *mut c_void, fl: usize| unsafe { (p as *mut u8).add(fl * 4) as *mut c_void };
            if n == 1 {
                let ga = GemvArgs { w, k, nrows, expert_stride: 0, ids: null(), nslots: 1, x_stride: 0 };
                self.gemv_f32x_raw(h, q, &ga, off(x, b0 * xtok), off(y, b0 * ytok))?;
            } else {
                let name = format!("gemvfb{n}_{}", q.kname().unwrap());
                let kern = self.gemv_kernel(h, &name).with_context(|| format!("kernel {name} not compiled"))?;
                h.run(&kern, ((nrows as u32).div_ceil(8), 1, 1), 128, &mut Args::new().ptr(w).ptr(off(x, b0 * xtok)).ptr(off(y, b0 * ytok))
                    .i32(k as i32).i32(nrows as i32).i32(xtok as i32).i32(ytok as i32))?;
            }
            launches += 1;
            b0 += n;
        }
        Ok(launches)
    }

    /// f32-activation path (all types incl. F32/BF16 weights), 16 lanes per row.
    pub fn gemv_f32x(&self, h: &Hip, q: QType, a: &GemvArgs, x: &DevBuf, y: &DevBuf) -> Result<()> {
        self.gemv_f32x_raw(h, q, a, x.ptr, y.ptr)
    }
    pub fn gemv_f32x_raw(&self, h: &Hip, q: QType, a: &GemvArgs, x: *mut c_void, y: *mut c_void) -> Result<()> {
        let k = self.gemvf.get(&q).with_context(|| format!("no f32 gemv kernel for {q:?}"))?;
        let grid = ((a.nrows as u32).div_ceil(8), a.nslots as u32, 1);
        h.run(k, grid, 128, &mut Args::new().ptr(a.w).ptr(x).ptr(y).i32(a.k as i32).i32(a.nrows as i32)
            .i64(a.expert_stride as i64).ptr(a.ids).i32(a.x_stride as i32))
    }
}

pub fn null() -> *mut c_void { null_mut() }
/// Qwen4 routed + shared-expert (Q8_0) gate/up + swiglu and down in one launch each (default on; XTX_Q4_MOEFUSE=0: separate launches)
pub fn moefuse() -> bool { crate::core::opts::opts().moefuse }

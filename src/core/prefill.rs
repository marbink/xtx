//! Batched kernels in three code objects: kernels/gemm.hsaco (core/gemm.hip: WMMA GEMM for quantised weights, f32 GEMM for
//! F32/BF16 weights, int8 GEMM), kernels/attn_q4.hsaco (models/qwen4/attn_q4.hip: flash attention, prefill + decode) and
//! kernels/prefill_q4.hsaco (models/qwen4/prefill_q4.hip: batched elementwise, MoE grouping, Gated DeltaNet, hc mixer).
use crate::core::opts::opts;
use crate::core::gguf::QType;
use crate::core::hip::{Args, Hip, Kernel, Module};
use anyhow::{bail, Context, Result};
use std::collections::HashMap;
use std::ffi::c_void;

/// weight prefetch by extra attention workgroups: (pointer, 16-byte units, extra workgroup columns of the grid)
pub type Pf = (*mut c_void, i64, u32);
pub const PF_NONE: Pf = (std::ptr::null_mut(), 0, 0);

pub struct PK {
    /// the code objects (gemm, attn_q4, prefill_q4); they must stay loaded while the kernels are used
    _m: (Module, Module, Module),
    gemm: HashMap<(QType, u32), Kernel>,
    /// gemm_*_sw: gate/up GEMM + swiglu epilogue (XTX_Q4_SWIGLU_EPI)
    gemm_sw: HashMap<(QType, u32), Kernel>,
    /// gemm_q8_0_m{32,64,96}_tail (PK::gemm_tail); empty: not the default pipelined kernels
    gemm_q8_tail: Vec<Kernel>,
    gemmf: HashMap<QType, Kernel>,
    gemmw: HashMap<QType, Kernel>,
    /// prefill flash attention per KV format (key: KvFmt::tag), decode/verify attention per (format, tokens 1..=5)
    fattn: HashMap<&'static str, Kernel>,
    /// Opt 10: the masked tail pass of each fattn kernel
    fattn_t: HashMap<&'static str, Kernel>,
    fdq: HashMap<(&'static str, usize), Kernel>,
    fdw: HashMap<&'static str, Kernel>,
    fdx: HashMap<&'static str, Kernel>,
    /// Qwen4 QSA prefill attention (f16 caches, per-token pool bitmask): hot pass, masked tail pass
    fattn_qsa: HashMap<&'static str, (Kernel, Kernel)>,
    /// Qwen4 prefill hc mixer: up GEMM (Q8_0) + sigmoid mix in one kernel (docs/QWEN4.md 21)
    pub q4_up_mix: Kernel,
    /// decode / verify attention kernel: "fdx" WMMA, 4 waves per (token, split) (Opt 9, default), "fdw" WMMA one wave per
    /// split (Opt 8 and before; same results), "fdq" dot2 (the M3-M5 fdec arithmetic); env XTX_DEC_ATTN
    pub dec_attn: String,
    pub merge: Kernel,
    /// Qwen4 MTP verify over per-token QSA scratch caches (docs/QWEN4.md 22): fdx_hh with token strides, merge by key count
    pub fdxs: Kernel,
    /// fdxs_sel_hh: the same over the layer's caches through the per-token selection lists (no gather launch)
    pub fdxs_sel: HashMap<&'static str, Kernel>,
    pub merge_bs: Kernel,
    pub prep_b: Kernel,
    pub swiglu: Kernel,
    pub route: Kernel,
    pub count: Kernel,
    pub scan: Kernel,
    pub scatter: Kernel,
    pub ring: Kernel,
    pub gpre: Kernel,
    pub gscan: Kernel,
    /// chunked WMMA gated delta rule (XTX_GDN_CHUNK, default on, 0 = the exact sequential scan; not bit-identical) and the smallest batch it is used for
    pub gscan_c: Kernel, pub gdn_chunk_min: usize,
    /// XTX_Q4_Q8I8 (opt-in, not bit-identical): activation quantisation (q8x_quant), int8 WMMA Q8_0 GEMMs keyed (bm, swiglu
    /// epilogue)
    pub q8x_quant: Kernel,
    gemm_i8: HashMap<(u32, bool), Kernel>,
    /// XTX_Q4_F16EPI (opt-in, not bit-identical): the default (pipelined, PL 1) GEMMs with an f16 output, keyed (type, bm), and the
    /// f16-reading copies of their consumers (GDN qkvz: gdn_pre_b_h / gdn_ring_b_h / q4b_gdn_out_h; hc gate: q4b_mix4_h; MoE yd / ysh: q4b_hc_pre4w_h)
    gemm_h: HashMap<(QType, u32), Kernel>,
    pub gpre_h: Kernel, pub ring_h: Kernel, pub gdn_out_h: Kernel, pub mix4_h: Kernel, pub hc_pre4w_h: Kernel,
}

/// most query tokens of one decode-attention launch (fdq / fdq_pf: one decode step or one verify batch); the models'
/// verify batch must not be larger (each model checks its verify batch size against it at compile time)
pub const DEC_ATT_MAX_ROWS: usize = 8;

/// head dim of the KV cache layout of the attention templates in kernels/lib/attn.h (a literal there; KvFmt::hsk / hsv)
pub const ATTN_LIB_D: usize = 256;

/// KV cache format: K / V each f16 or q8_0 (llama.cpp block semantics, see kernels/lib/attn.h), plus the Hadamard
/// rotations llama.cpp applies to quantised caches (K and Q by H_256 when K is q8_0, V by H_64 when V is q8_0)
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KvFmt { pub kq8: bool, pub vq8: bool, pub krot: bool, pub vrot: bool, pub vq4: bool }
impl Default for KvFmt { fn default() -> Self { KvFmt { kq8: false, vq8: true, krot: false, vrot: true, vq4: false } } }
impl KvFmt {
    pub fn new(kq8: bool, vq8: bool, rot: bool) -> Self { KvFmt { kq8, vq8, krot: kq8 && rot, vrot: vq8 && rot, vq4: false } }
    /// V cache in q4 (OPT-14b: 4-bit values, 32-dim f16 scales; K f16 or q8_0): data ctx * 128 + scales ctx * 16 bytes per head
    pub fn with_v_q4(mut self, rot: bool) -> Self { self.vq8 = false; self.vq4 = true; self.vrot = rot; self }
    pub fn v_quant(&self) -> bool { self.vq8 || self.vq4 }
    /// bytes per kv head of one layer at head dim `d`: f16 ctx*d*2; q8_0 ctx*d int8 + ctx*d/32 f16 scales
    pub fn head_bytes_d(q8: bool, ctx: usize, d: usize) -> usize { if q8 { ctx * (d + d / 16) } else { ctx * d * 2 } }
    /// K / V bytes per kv head of one layer at head dim `d` (V q4: ctx*d/2 data + ctx*d/16 scales)
    pub fn hsk_d(&self, ctx: usize, d: usize) -> usize { Self::head_bytes_d(self.kq8, ctx, d) }
    pub fn hsv_d(&self, ctx: usize, d: usize) -> usize { if self.vq4 { ctx * (d / 2 + d / 16) } else { Self::head_bytes_d(self.vq8, ctx, d) } }
    /// the forms above at the head dim of the kernels/lib/attn.h layout (ATTN_LIB_D): f16 ctx*512; q8_0 ctx*272; V q4 ctx*144
    pub fn hsk(&self, ctx: usize) -> usize { self.hsk_d(ctx, ATTN_LIB_D) }
    pub fn hsv(&self, ctx: usize) -> usize { self.hsv_d(ctx, ATTN_LIB_D) }
    pub fn tag(&self) -> &'static str { if self.vq4 { return if self.kq8 { "qp" } else { "hp" }; } match (self.kq8, self.vq8) { (false, false) => "hh", (true, false) => "qh", (false, true) => "hq", (true, true) => "qq" } }
    pub fn name(q8: bool) -> &'static str { if q8 { "q8_0" } else { "f16" } }
    pub fn describe(&self) -> String {
        format!("K {} V {}{}", Self::name(self.kq8), if self.vq4 { "q4" } else { Self::name(self.vq8) },
                if self.krot || self.vrot { format!(" (Hadamard rotation{}{})", if self.krot { " K/Q H256" } else { "" }, if self.vrot { " V H64" } else { "" }) } else { String::new() })
    }
    /// --kv-type f16|q8_0 (both), -ctk/--cache-type-k (default f16), -ctv/--cache-type-v (default q8_0), --kv-rot on|off
    /// (default on, as llama.cpp; env LLAMA_ATTN_ROT_DISABLE=1 also disables it)
    pub fn from_args(a: &[String]) -> anyhow::Result<Self> { Self::from_args_def(a, false, true) }
    /// C4 (docs/REFACTOR_PLAN.md 10.5): the same options with the default K / V types of a model (`kq8`, `vq8`: q8_0 when
    /// the option is absent). `from_args` is the process default (K f16, V q8_0), a tuning of the first model.
    pub fn from_args_def(a: &[String], kq8: bool, vq8: bool) -> anyhow::Result<Self> {
        let get = |names: &[&str]| -> Option<String> { a.iter().position(|x| names.contains(&x.as_str())).and_then(|i| a.get(i + 1)).cloned() };
        let parse = |v: &str| -> anyhow::Result<bool> { match v { "f16" => Ok(false), "q8_0" | "q8" => Ok(true), _ => anyhow::bail!("KV cache type {v}: only f16 and q8_0 are supported") } };
        let both = get(&["--kv-type"]).map(|v| parse(&v)).transpose()?;
        let k = get(&["-ctk", "--cache-type-k"]).map(|v| parse(&v)).transpose()?.or(both).unwrap_or(kq8);
        let vq4 = matches!(get(&["-ctv", "--cache-type-v"]).as_deref(), Some("q4_0") | Some("q4"));
        let v = if vq4 { false } else { get(&["-ctv", "--cache-type-v"]).map(|v| parse(&v)).transpose()?.or(both).unwrap_or(vq8) };
        let env_off = std::env::var("LLAMA_ATTN_ROT_DISABLE").ok().and_then(|x| x.parse::<i32>().ok()).unwrap_or(0) != 0;
        let rot = match get(&["--kv-rot"]).as_deref() { Some("on") | Some("1") => true, Some("off") | Some("0") => false, Some(x) => anyhow::bail!("--kv-rot {x}: on|off"), None => !env_off };
        let f = Self::new(k, v, rot);
        Ok(if vq4 { f.with_v_q4(rot) } else { f })
    }
}

static KV_FMT: std::sync::OnceLock<KvFmt> = std::sync::OnceLock::new();
/// process-wide KV cache format (set once from the command line by main; default K f16 + V q8_0)
pub fn set_kv_fmt(k: KvFmt) { let _ = KV_FMT.set(k); }
pub fn kv_fmt() -> KvFmt { KV_FMT.get().copied().unwrap_or_default() }

pub const GEMM_TYPES: [QType; 11] = [QType::Q8_0, QType::Q2K, QType::Q3K, QType::Q6K, QType::IQ2S, QType::IQ3S, QType::IQ4XS,
                                     QType::IQ3XXS, QType::Q4K, QType::IQ4NL, QType::Q5K];

/// types with fast-dequantisation GEMM kernels (gemm_*_fd, kernels/lib/gemm.h FDQ): bit-identical outputs, less VALU work
pub const FD_TYPES: [QType; 8] = [QType::Q8_0, QType::Q6K, QType::IQ3XXS, QType::IQ3S, QType::IQ4XS, QType::Q4K, QType::IQ2S, QType::Q5K];
/// XTX_Q4_DEQ_FAST: the quantised-weight GEMMs of the types in FD_TYPES use the _fd kernels. Unset / "1" = all of them,
/// "0" = the old kernels, or a comma-separated list of type names (e.g. "q6_k,q8_0") = only those
pub fn deq_fast(q: QType) -> bool {
    let v = &opts().deq_fast;
    FD_TYPES.contains(&q) && match v.trim() {
        "0" => false,
        "1" | "" => true,
        l => l.split(',').any(|t| Some(t.trim()) == q.kname()),
    }
}

/// types with the experimental pipelined / probe GEMM kernels (gemm_*_fd_pl*, gemm_*_m128_fd_x*, kernels/lib/gemm.h gemm_pl_impl)
pub const PL_TYPES: [QType; 8] = [QType::Q8_0, QType::Q6K, QType::IQ3XXS, QType::IQ3S, QType::IQ4XS, QType::Q4K, QType::IQ2S, QType::Q5K];
/// XTX_Q4_GEMM_PIPE (default 1 = software pipelining, 0 = off): the _fd GEMMs of PL_TYPES use gemm_pl_impl; value = bit mask, 1 = software pipelining
/// (the next K step's global loads overlap the WMMA), 2 = conflict-free LDS stores (other thread roles for the tile fill),
/// 4 = LDS fragment prefetch; kernels for 1, 3, 4, 5, 7; "split" = the same kernel without
/// either (mask 0, baseline of the experiments). Bit-identical outputs. Returns None when off.
pub fn gemm_pipe() -> Option<u32> {
    opts().gemm_pipe
}
/// XTX_GEMM_PROBE = a..e: timing probes (WRONG outputs) for the BM 128 plain GEMM of PL_TYPES (gemm_*_m128_fd_x*):
/// a no global loads in the K loop, b no WMMA, c fragments of the first sub-step only, d fragments of two sub-steps read up
/// front, e no barrier before the LDS store
pub fn gemm_probe() -> Option<char> {
    opts().gemm_probe
}

/// XTX_Q4_GEMM_PIPE_TYPES: the PL_TYPES that use XTX_Q4_GEMM_PIPE in the engine (default all _fd types; the measured
/// ones; "all" = every PL_TYPES entry, else a comma list of kernel type names). The forced modes (PK::load_cfg with Some)
/// cover all PL_TYPES.
pub fn gemm_pipe_type(q: QType) -> bool {
    let l = &opts().gemm_pipe_types;
    PL_TYPES.contains(&q) && (l.trim() == "all" || l.split(',').any(|t| Some(t.trim()) == q.kname()))
}

/// XTX_Q4_GEMM_BM256=1 (default off): the dense plain GEMMs that use BM 128 run the BM 256 pipelined kernel (8 waves as
/// 4 x 2 of 64 x 64 outputs: half the weight dequantisation and fragment reads per WMMA; LDS 55-60 KB = 4 waves / SIMD)
/// when XTX_Q4_GEMM_PIPE is 1, 3 or 11 for the type. Bit-identical.
pub fn gemm_bm256() -> bool {
    opts().gemm_bm256
}

/// XTX_Q4_Q8I8 (default off; NOT bit-identical): prefill Q8_0 GEMMs on the int8 WMMA (v_wmma_i32_16x16x16_iu8) with the
/// activation quantised per (token, 32-block) by q8x_quant (Q8_1-like, f32 scale). Value: "all" or a bit mask of sites:
/// 4 ssm_out, 8 shared expert gate/up, 16 shared expert down, 32 hc down / inject (K 8192).
/// Unset or 0 = off. Only Q8_0 weights are affected (other types keep the f16 path).
pub fn q8i8_mask() -> u32 {
    opts().q8i8
}
/// XTX_Q4_Q8I8 site bits
pub const I8_SSM_OUT: u32 = 4;
pub const I8_SH_GU: u32 = 8;
pub const I8_SH_DOWN: u32 = 16;
pub const I8_HC_DOWN: u32 = 32;

/// XTX_Q4_F16EPI (default all = 7, 0 = off; NOT bit-identical, one f16 rounding of each stored value): GEMM outputs stored as f16 for DRAM-bound
/// consumers. Value: "all" or a bit mask: 1 GDN qkvz projection (100 MB f32 per ubatch of 2048 -> gdn_pre / ring / gdn_out),
/// 2 hc gate (hc up GEMM, 67 MB -> q4b_mix4), 4 MoE down rows yd (134 MB) + shared down ysh (17 MB) -> mode-9 hc_pre. A site
/// falls back to f32 when its writer GEMM has no f16 kernel (XTX_Q4_DEQ_FAST / XTX_Q4_GEMM_PIPE not default) or a non-default
/// consumer variant is selected (XTX_Q4_GDNPRE8, XTX_Q4_HCPF_UPMIX=fused, XTX_Q4_HCDEFER, XTX_Q4_MIX4V, XTX_Q4_HCPRE_LDS).
pub fn f16epi_mask() -> u32 {
    opts().f16epi
}
pub const F16_GDN: u32 = 1;
pub const F16_GATE: u32 = 2;
pub const F16_MOE: u32 = 4;

/// f32 bits as a kernel argument
pub fn fb(v: f32) -> i64 { v.to_bits() as i64 }

impl PK {
    pub fn load(h: &Hip) -> Result<Self> { Self::load_fd(h, None) }
    /// fd: Some(true) / Some(false) = fast / old dequantisation GEMM kernels for every type of FD_TYPES (A/B tests),
    /// None = per type from XTX_Q4_DEQ_FAST (deq_fast)
    pub fn load_fd(h: &Hip, fd: Option<bool>) -> Result<Self> { Self::load_cfg(h, fd, None) }
    /// as load_fd; pipe: Some(m) = gemm_pl_impl kernels with mask m (m = 0: the split baseline) for PL_TYPES, Some(u32::MAX) =
    /// none, None = from XTX_Q4_GEMM_PIPE / XTX_GEMM_PROBE
    pub fn load_cfg(h: &Hip, fd: Option<bool>, pipe: Option<u32>) -> Result<Self> {
        let load = |stem: &str| -> Result<Module> {
            let path = format!("kernels/{stem}.hsaco");
            h.load_module(&std::fs::read(&path).with_context(|| format!("{path} (run ./build.sh)"))?)
        };
        let (mg, ma, mp) = (load("gemm")?, load("attn_q4")?, load("prefill_q4")?);
        let (mut gemm, mut gemm_sw, mut gemm_h) = (HashMap::new(), HashMap::new(), HashMap::new());
        // XTX_GEMM_PF: the quantised-weight GEMM issues the loads and the dequantisation of the next K step before the WMMA of the
        // current one (registers double buffered); same arithmetic, same results
        // XTX_GEMM_PF = q6 (default: Q6_K only), 0 off, all (the other types gain nothing or lose 1-11 %, see docs/QWEN4.md 33)
        let pfm = opts().gemm_pf.as_str();
        for q in GEMM_TYPES {
            let pf = if pfm == "all" || (pfm == "q6" && q == QType::Q6K) { "p" } else { "" };
            let fds = if FD_TYPES.contains(&q) && fd.unwrap_or_else(|| deq_fast(q)) { "_fd" } else { "" };
            let pl = if !fds.is_empty() && PL_TYPES.contains(&q) {
                match pipe { Some(u32::MAX) => None, Some(v) => Some(v), None => if gemm_pipe_type(q) { gemm_pipe() } else { None } }
            } else { None };
            let probe = if !fds.is_empty() && PL_TYPES.contains(&q) && pipe.is_none() { gemm_probe() } else { None };
            for bm in [64u32, 128] {
                let kn = q.kname().unwrap();
                let (g, gs) = match pl {
                    Some(v) => (format!("gemm_{kn}_m{bm}_fd_pl{v}"), format!("gemm_{kn}_m{bm}_sw_fd_pl{v}")),
                    None => (format!("gemm_{kn}_m{bm}{pf}{fds}"), format!("gemm_{kn}_m{bm}{pf}_sw{fds}")),
                };
                let g = match probe { Some(c) if bm == 128 => format!("gemm_{kn}_m128_fd_x{c}"), _ => g };
                gemm.insert((q, bm), h.kernel(&mg, &g)?);
                gemm_sw.insert((q, bm), h.kernel(&mg, &gs)?);
            }
            // XTX_Q4_F16EPI: f16-output kernels exist for the default configuration (fast dequantisation + pipelining mask 1)
            if pl == Some(1) && probe.is_none() {
                for bm in [64u32, 128] { gemm_h.insert((q, bm), h.kernel(&mg, &format!("gemm_{}_m{bm}_fd_pl1_h", q.kname().unwrap()))?); }
            }
            // the 256-row tile with 64 x 64 wave tiles (plain GEMM; masks 1, 3, 11): used by PK::gemm, see gemm_bm256
            if let Some(v @ (1 | 3 | 11)) = pl { gemm.insert((q, 256), h.kernel(&mg, &format!("gemm_{}_m256_fd_pl{v}", q.kname().unwrap()))?); }
        }
        let tails: &[u32] = if gemm_h.contains_key(&(QType::Q8_0, 64)) { &[32, 64, 96] } else { &[] };
        let gemm_q8_tail = tails.iter().map(|bm| h.kernel(&mg, &format!("gemm_q8_0_m{bm}_tail"))).collect::<Result<Vec<_>>>()?;
        let mut gemmf = HashMap::new();
        gemmf.insert(QType::F32, h.kernel(&mg, "gemmf_f32")?);
        gemmf.insert(QType::BF16, h.kernel(&mg, "gemmf_bf16")?);
        gemmf.insert(QType::F16, h.kernel(&mg, "gemmf_f16")?);
        let mut gemmw = HashMap::new();
        gemmw.insert(QType::F32, h.kernel(&mg, "gemmw_f32")?);
        gemmw.insert(QType::BF16, h.kernel(&mg, "gemmw_bf16")?);
        let ka = |n: &str| h.kernel(&ma, n);
        let kp = |n: &str| h.kernel(&mp, n);
        let kg = |n: &str| h.kernel(&mg, n);
        let (mut fattn, mut fattn_t, mut fdq, mut fdw, mut fdx) = (HashMap::new(), HashMap::new(), HashMap::new(), HashMap::new(), HashMap::new());
        for tag in ["hh", "qh", "hq", "qq"] {
            fattn.insert(tag, ka(&format!("fattn_{tag}"))?);
            fattn_t.insert(tag, ka(&format!("fattn_{tag}_t"))?);
            if tag == "hh" { fattn.insert("chunk", ka("fattn_chunk")?); fattn_t.insert("chunk", ka("fattn_chunk_t")?); }
            fdw.insert(tag, ka(&format!("fdw_{tag}"))?);
            fdx.insert(tag, ka(&format!("fdx_{tag}"))?);
            for nt in 1..=5 { fdq.insert((tag, nt), ka(&format!("fdq_{tag}_{nt}"))?); }
        }
        // q4 V caches (OPT-14b): prefill, QSA and the default decode attention (fdx) only; no fdq / fdw variants
        for tag in ["hp", "qp"] {
            fattn.insert(tag, ka(&format!("fattn_{tag}"))?);
            fattn_t.insert(tag, ka(&format!("fattn_{tag}_t"))?);
            fdx.insert(tag, ka(&format!("fdx_{tag}"))?);
        }
        let mut fattn_qsa = HashMap::new();
        let mut fdxs_sel = HashMap::new();
        for tag in ["hh", "qh", "hq", "qq", "hp", "qp"] {
            let sfx = if tag == "hh" { String::new() } else { format!("_{tag}") };
            // XTX_Q4_FATTN_PT: hot pass variant of the f16 kernel (0 original, 1 tile-outer QK (default), 2 full-row fragment
            // loads, 3 both); same results bit for bit
            let hot = match (tag, opts().fattn_pt.as_deref()) {
                ("hh", Some("0")) => "fattn_qsa".to_string(), ("hh", Some("2")) => "fattn_qsa_fr".to_string(),
                ("hh", Some("3")) => "fattn_qsa_ptfr".to_string(), ("hh", _) => "fattn_qsa_pt".to_string(),
                _ => format!("fattn_qsa{sfx}"),
            };
            fattn_qsa.insert(tag, (ka(&hot)?, ka(&format!("fattn_qsa_t{sfx}"))?));
            fdxs_sel.insert(tag, ka(&format!("fdxs_sel_{tag}"))?);
        }
        Ok(Self {
            fattn_qsa, fdxs_sel,
            gemm, gemm_sw, gemm_q8_tail, gemmf, gemmw, fattn, fattn_t, fdq, fdw, fdx, dec_attn: opts().dec_attn.clone(), merge: ka("attn_merge2")?, fdxs: ka("fdxs_hh")?, merge_bs: ka("attn_merge_bs")?, prep_b: ka("attn_prep_b")?,
            swiglu: kp("swiglu_b")?, q4_up_mix: kp("q4b_up_mix")?, route: kp("moe_route_b")?, count: kp("moe_count")?,
            scan: kp("moe_scan")?, scatter: kp("moe_scatter")?, ring: kp("gdn_ring_b")?, gpre: kp("gdn_pre_b")?,
            gscan: kp("gdn_scan_b")?, gscan_c: kp("gdn_scan_c")?,
            gdn_chunk_min: if opts().gdn_chunk { opts().gdn_chunk_min } else { usize::MAX },
            q8x_quant: kg("q8x_quant")?,
            gemm_i8: [((64, false), "gemm_q8_0_m64_i8"), ((128, false), "gemm_q8_0_m128_i8"), ((64, true), "gemm_q8_0_m64_sw_i8"), ((128, true), "gemm_q8_0_m128_sw_i8")]
                .iter().map(|(key, n)| Ok((*key, kg(n)?))).collect::<Result<HashMap<_, _>>>()?,
            gemm_h, gpre_h: kp("gdn_pre_b_h")?, ring_h: kp("gdn_ring_b_h")?, gdn_out_h: kp("q4b_gdn_out_h")?, mix4_h: kp("q4b_mix4_h")?,
            hc_pre4w_h: kp("q4b_hc_pre4w_h")?,
            _m: (mg, ma, mp),
        })
    }

    /// Y[r][n] = sum_k X[r][k] W[n][k] for a quantised W (n < nrows, multiple of 128), X f16 (row stride ldx halves).
    /// Dense: rows 0..m. Grouped (tiles != null): up to `max_tiles` tiles read from the device tile list.
    #[allow(clippy::too_many_arguments)]
    pub fn gemm(&self, h: &Hip, q: QType, w: *mut c_void, estride: usize, k: usize, nrows: usize, x: *mut c_void, ldx: usize,
                xrows: *mut c_void, y: *mut c_void, ldy: usize, m: usize, tiles: *mut c_void, ntiles: *mut c_void, max_tiles: usize,
                bm: u32) -> Result<()> {
        if crate::core::quant::gemv::is_float(q) { bail!("gemm: use gemmf for {q:?}"); }
        if nrows % 128 != 0 || k % 64 != 0 { bail!("gemm: nrows {nrows} % 128 or K {k} % 64 != 0"); }
        // BM 256 (gemm_*_m256_fd_pl*): dense calls only; bm 128 -> 256 with XTX_Q4_GEMM_BM256; bm 256 without such a kernel -> 128
        // (auto: only grids of >= 384 BM 256 workgroups = 4 rounds of the 96 resident ones, 2 per WGP: small grids lose to the tail)
        let big = m.div_ceil(256) * (nrows / 128) >= 384;
        let bm = if tiles.is_null() && ((bm == 128 && gemm_bm256() && big) || bm == 256) && self.gemm.contains_key(&(q, 256)) { 256 }
                 else if bm == 256 { 128 } else { bm };
        let kern = self.gemm.get(&(q, bm)).with_context(|| format!("no gemm kernel for {q:?} bm {bm}"))?;
        let gx = if tiles.is_null() { m.div_ceil(bm as usize) } else { max_tiles };
        if gx == 0 { return Ok(()); }
        h.run(kern, (gx as u32, (nrows / 128) as u32, 1), 256, &mut Args::new().ptr(w).i64(estride as i64).i32(k as i32)
            .ptr(x).i32(ldx as i32).ptr(xrows).ptr(y).i32(ldy as i32).i32(m as i32).ptr(tiles).ptr(ntiles))
    }
    /// Dense Q8_0 GEMM of nw weight rows, 0 < nw % 128 <= 16, without the padding rows that PK::gemm computes: the same bits in the
    /// columns < nw, the others are not written. X rows per workgroup: the smallest of 32, 64, 96 with at most one full workgroup
    /// per WGP (48), because a second round on a part of the WGPs costs as much as a full one. Ok(false): not available, use PK::gemm.
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_tail(&self, h: &Hip, q: QType, w: *mut c_void, k: usize, nw: usize, x: *mut c_void, ldx: usize, y: *mut c_void,
                     ldy: usize, m: usize) -> Result<bool> {
        if q != QType::Q8_0 || self.gemm_q8_tail.is_empty() || !(1..=16).contains(&(nw % 128)) || k % 128 != 0 || m == 0 { return Ok(false); }
        let i = [32, 64].iter().position(|&bm| m.div_ceil(bm) * (nw / 128) <= 48).unwrap_or(2);
        h.run(&self.gemm_q8_tail[i], (m.div_ceil([32, 64, 96][i]) as u32, nw.div_ceil(128) as u32, 1), 256, &mut Args::new().ptr(w).i32(k as i32)
            .ptr(x).i32(ldx as i32).ptr(y).i32(ldy as i32).i32(m as i32).i32(nw as i32))?;
        Ok(true)
    }
    /// XTX_Q4_F16EPI: an f16-output kernel exists for type q (None: not a quantised GEMM type) and tile rows bm
    pub fn has_h(&self, q: Option<QType>, bm: u32) -> bool { q.map(|q| self.gemm_h.contains_key(&(q, bm))).unwrap_or(false) }
    /// PK::gemm with an f16 output y (row stride ldy halves), XTX_Q4_F16EPI; bm 64 or 128 (no BM 256 variant)
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_h(&self, h: &Hip, q: QType, w: *mut c_void, estride: usize, k: usize, nrows: usize, x: *mut c_void, ldx: usize,
                  xrows: *mut c_void, y: *mut c_void, ldy: usize, m: usize, tiles: *mut c_void, ntiles: *mut c_void, max_tiles: usize,
                  bm: u32) -> Result<()> {
        if nrows % 128 != 0 || k % 64 != 0 { bail!("gemm_h: nrows {nrows} % 128 or K {k} % 64 != 0"); }
        let kern = self.gemm_h.get(&(q, bm)).with_context(|| format!("no f16-output gemm kernel for {q:?} bm {bm}"))?;
        let gx = if tiles.is_null() { m.div_ceil(bm as usize) } else { max_tiles };
        if gx == 0 { return Ok(()); }
        h.run(kern, (gx as u32, (nrows / 128) as u32, 1), 256, &mut Args::new().ptr(w).i64(estride as i64).i32(k as i32)
            .ptr(x).i32(ldx as i32).ptr(xrows).ptr(y).i32(ldy as i32).i32(m as i32).ptr(tiles).ptr(ntiles))
    }
    /// XTX_Q4_Q8I8: x f16 [m][ldx] (k columns, k % 64 == 0) -> xq int8 [m][k] + xd f32 [m][k / 32] (per 32-block scale amax / 127)
    #[allow(clippy::too_many_arguments)]
    pub fn q8x_quant(&self, h: &Hip, x: *mut c_void, ldx: usize, k: usize, m: usize, xq: *mut c_void, xd: *mut c_void) -> Result<()> {
        if k % 64 != 0 { bail!("q8x_quant: K {k} % 64 != 0"); }
        let n = m * k / 32;
        if n == 0 { return Ok(()); }
        h.run(&self.q8x_quant, (n.div_ceil(256) as u32, 1, 1), 256, &mut Args::new().ptr(x).i32(ldx as i32).i32(k as i32).i32(m as i32).ptr(xq).ptr(xd))
    }
    /// XTX_Q4_Q8I8: dense Q8_0 GEMM on the int8 WMMA: y[r][n] = sum_b dw dx sum_k qw qx (xq / xd from q8x_quant over the same k);
    /// sw: gate/up with the swiglu epilogue (W = [gate H | up H], y = f16 [m][ldy] halves, as gemm_sw)
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_i8(&self, h: &Hip, w: *mut c_void, k: usize, nrows: usize, xq: *mut c_void, xd: *mut c_void, y: *mut c_void, ldy: usize,
                   m: usize, bm: u32, sw: bool) -> Result<()> {
        if nrows % 128 != 0 || k % 64 != 0 { bail!("gemm_i8: nrows {nrows} % 128 or K {k} % 64 != 0"); }
        let bm = if bm >= 128 { 128 } else { 64 };
        if m == 0 { return Ok(()); }
        h.run(&self.gemm_i8[&(bm, sw)], (m.div_ceil(bm as usize) as u32, (nrows / 128) as u32, 1), 256, &mut Args::new().ptr(w).i32(k as i32)
            .ptr(xq).ptr(xd).ptr(y).i32(ldy as i32).i32(m as i32))
    }
    /// gate/up GEMM with the swiglu epilogue (gemm_*_sw, XTX_Q4_SWIGLU_EPI): W = [gate H rows | up H rows] (nrows = 2H),
    /// y16[r][d] = f16(silu(g) * u) (row stride ldy halves), bit for bit the gemm + swiglu_b pair; same tiles and arguments as gemm
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_sw(&self, h: &Hip, q: QType, w: *mut c_void, estride: usize, k: usize, nrows: usize, x: *mut c_void, ldx: usize,
                   xrows: *mut c_void, y16: *mut c_void, ldy: usize, m: usize, tiles: *mut c_void, ntiles: *mut c_void, max_tiles: usize,
                   bm: u32) -> Result<()> {
        if crate::core::quant::gemv::is_float(q) { bail!("gemm_sw: no kernel for {q:?}"); }
        if nrows % 128 != 0 || k % 64 != 0 || ldy < nrows / 2 { bail!("gemm_sw: nrows {nrows} % 128, K {k} % 64 or ldy {ldy} < nrows / 2"); }
        let kern = self.gemm_sw.get(&(q, bm)).with_context(|| format!("no gemm_sw kernel for {q:?} bm {bm}"))?;
        let gx = if tiles.is_null() { m.div_ceil(bm as usize) } else { max_tiles };
        if gx == 0 { return Ok(()); }
        h.run(kern, (gx as u32, (nrows / 128) as u32, 1), 256, &mut Args::new().ptr(w).i64(estride as i64).i32(k as i32)
            .ptr(x).i32(ldx as i32).ptr(xrows).ptr(y16).i32(ldy as i32).i32(m as i32).ptr(tiles).ptr(ntiles))
    }
    /// OPT-09: bf16 WMMA GEMM for F32 (exactly bf16 values) / BF16 weights, f32 activations; split 2 = two bf16 terms of X, 1 = one
    #[allow(clippy::too_many_arguments)]
    pub fn gemmw(&self, h: &Hip, q: QType, w: *mut c_void, k: usize, n: usize, x: *mut c_void, ldx: usize, y: *mut c_void, ldy: usize, m: usize, split: i32) -> Result<()> {
        let kern = self.gemmw.get(&q).with_context(|| format!("no gemmw kernel for {q:?}"))?;
        h.run(kern, (m.div_ceil(64) as u32, n.div_ceil(64) as u32, 1), 128, &mut Args::new().ptr(w).i32(k as i32).i32(n as i32)
            .ptr(x).i32(ldx as i32).ptr(y).i32(ldy as i32).i32(m as i32).i32(split))
    }
    /// f32-activation GEMM for F32/BF16 weights
    #[allow(clippy::too_many_arguments)]
    pub fn gemmf(&self, h: &Hip, q: QType, w: *mut c_void, k: usize, n: usize, x: *mut c_void, ldx: usize, y: *mut c_void, ldy: usize, m: usize) -> Result<()> {
        let kern = self.gemmf.get(&q).with_context(|| format!("no gemmf kernel for {q:?}"))?;
        h.run(kern, (m.div_ceil(64) as u32, n.div_ceil(64) as u32, 1), 256, &mut Args::new().ptr(w).i32(k as i32).i32(n as i32)
            .ptr(x).i32(ldx as i32).ptr(y).i32(ldy as i32).i32(m as i32))
    }
    /// prefill flash attention over `t` query tokens at positions pos0.. (pos0 read from posp), `nsplit` key splits.
    /// q16 [t][16][256] f16 (scaled), kc/vc: K and V caches of one layer (format kv, head strides from ctx).
    #[allow(clippy::too_many_arguments)]
    pub fn fattn(&self, h: &Hip, kv: KvFmt, q16: *mut c_void, kc: *mut c_void, vc: *mut c_void, ctx: usize, t: usize, posp: *mut c_void,
                 nsplit: usize, po: *mut c_void, pml: *mut c_void) -> Result<()> {
        self.fattn_x(h, kv.tag(), q16, kc, vc, kv.hsk(ctx), kv.hsv(ctx), ctx, t, posp, nsplit, po, pml, 0, i32::MAX as usize, false)
    }
    /// fattn with explicit head strides, key range [jlo, jhi) and continuation of the previous chunk's online softmax
    #[allow(clippy::too_many_arguments)]
    pub fn fattn_x(&self, h: &Hip, tag: &str, q16: *mut c_void, kc: *mut c_void, vc: *mut c_void, hsk: usize, hsv: usize, ctx: usize, t: usize,
                   posp: *mut c_void, nsplit: usize, po: *mut c_void, pml: *mut c_void, jlo: usize, jhi: usize, cont: bool) -> Result<()> {
        let nct = t.div_ceil(2);
        let cw: usize = if nsplit >= 4 { 1 } else { 4 };
        let (gx, gz) = if cw == 4 { (nct.div_ceil(4), nsplit) } else { (nct, nsplit.div_ceil(4)) };
        // Opt 10: hot pass then masked tail pass (exact per-token masking); the hot pass leaves the hi-half sums l after
        // the (max, sum) pairs: pml holds nsplit * t * 16 * 3 floats (PML_PER_ROW)
        let plh = unsafe { (pml as *mut f32).add(nsplit * t * 16 * 2) } as *mut c_void;
        for k in [&self.fattn[tag], &self.fattn_t[tag]] {
            h.run(k, (gx as u32, 2, gz as u32), 128, &mut Args::new().ptr(q16).ptr(kc).ptr(vc).i64(hsk as i64)
                .i64(hsv as i64).i32(ctx as i32).i32(t as i32).ptr(posp).i32(cw as i32).i32(nsplit as i32).ptr(po).ptr(pml)
                .i32(jlo.min(i32::MAX as usize) as i32).i32(jhi.min(i32::MAX as usize) as i32).i32(cont as i32).ptr(plh))?;
        }
        Ok(())
    }
    /// Qwen4 QSA prefill attention (f16 caches, nsplit 1): as fattn, plus the exact per-token key mask of the selected
    /// pools (qmask: [t][qnw] u32 bitmask rows over the pools; incomplete-pool tail keys always kept)
    #[allow(clippy::too_many_arguments)]
    pub fn fattn_qsa(&self, h: &Hip, kv: KvFmt, q16: *mut c_void, kc: *mut c_void, vc: *mut c_void, hsk: usize, hsv: usize, ctx: usize, t: usize,
                     posp: *mut c_void, po: *mut c_void, pml: *mut c_void, qmask: *mut c_void, qnw: usize) -> Result<()> {
        let nct = t.div_ceil(2);
        let plh = unsafe { (pml as *mut f32).add(t * 16 * 2) } as *mut c_void;
        let qk = &self.fattn_qsa[kv.tag()];
        for k in [&qk.0, &qk.1] {
            h.run(k, (nct.div_ceil(4) as u32, 2, 1), 128, &mut Args::new().ptr(q16).ptr(kc).ptr(vc).i64(hsk as i64)
                .i64(hsv as i64).i32(ctx as i32).i32(t as i32).ptr(posp).i32(4).i32(1).ptr(po).ptr(pml)
                .i32(0).i32(i32::MAX).i32(0).ptr(plh).ptr(qmask).i32(qnw as i32))?;
        }
        Ok(())
    }
    /// fdq with a weight prefetch (fdx path only): pf = (pointer, 16-byte units, extra workgroup columns); see fdx_pf
    #[allow(clippy::too_many_arguments)]
    pub fn fdq_pf(&self, h: &Hip, kv: KvFmt, q16: *mut c_void, kc: *mut c_void, vc: *mut c_void, ctx: usize, nt: usize, posp: *mut c_void,
               nsplit: usize, po: *mut c_void, pml: *mut c_void, pf: Pf) -> Result<()> {
        if nt == 0 || nt > DEC_ATT_MAX_ROWS { bail!("decode attention: 1..={} tokens, not {nt}", DEC_ATT_MAX_ROWS); }
        if self.dec_attn == "fdx" {
            return h.run(&self.fdx[kv.tag()], (nt as u32 + pf.2, 2, nsplit as u32), 128, &mut Args::new().ptr(q16)
                .ptr(kc).ptr(vc).i64(kv.hsk(ctx) as i64).i64(kv.hsv(ctx) as i64).i32(ctx as i32).i32(nt as i32).ptr(posp)
                .i32(nsplit as i32).ptr(po).ptr(pml).ptr(pf.0).i64(pf.1));
        }
        if self.dec_attn == "fdw" {
            let cw = match nt { 1 => 1, 2 => 2, _ => 4 };
            return h.run(&self.fdw[kv.tag()], (nt.div_ceil(cw) as u32, 2, (nsplit * cw).div_ceil(4) as u32), 128, &mut Args::new().ptr(q16)
                .ptr(kc).ptr(vc).i64(kv.hsk(ctx) as i64).i64(kv.hsv(ctx) as i64).i32(ctx as i32).i32(nt as i32).ptr(posp).i32(cw as i32)
                .i32(nsplit as i32).ptr(po).ptr(pml));
        }
        let k = self.fdq.get(&(kv.tag(), nt)).with_context(|| format!("no fdq kernel for {nt} tokens"))?;
        h.run(k, (nsplit as u32, 2, 1), 256, &mut Args::new().ptr(q16).ptr(kc).ptr(vc).i64(kv.hsk(ctx) as i64).i64(kv.hsv(ctx) as i64)
            .i32(ctx as i32).ptr(posp).i32(nsplit as i32).ptr(po).ptr(pml))
    }
    /// fdx_hh over nt (1..=5) tokens with per-token f16 caches (kc + t kts, vc + t vts bytes, head strides hsk / hsv, ctx
    /// cells each) at positions posp[t pst] (MTP verify over the per-token QSA scratch)
    #[allow(clippy::too_many_arguments)]
    pub fn fdxs(&self, h: &Hip, q16: *mut c_void, kc: *mut c_void, vc: *mut c_void, hsk: usize, hsv: usize, ctx: usize, nt: usize,
                posp: *mut c_void, pst: usize, kts: usize, vts: usize, nsplit: usize, po: *mut c_void, pml: *mut c_void, pf: Pf) -> Result<()> {
        if nt == 0 || nt > DEC_ATT_MAX_ROWS { bail!("decode attention: 1..={} tokens, not {nt}", DEC_ATT_MAX_ROWS); }
        h.run(&self.fdxs, (nt as u32 + pf.2, 2, nsplit as u32), 128, &mut Args::new().ptr(q16).ptr(kc).ptr(vc).i64(hsk as i64).i64(hsv as i64)
            .i32(ctx as i32).i32(nt as i32).ptr(posp).i32(pst as i32).i64(kts as i64).i64(vts as i64).i32(nsplit as i32).ptr(po).ptr(pml)
            .ptr(pf.0).i64(pf.1))
    }
    /// fdxs_sel_hh over nt tokens (the verify: 1..=5; the prefill XTX_Q4_PFSEL: up to a sub-batch): caches kc / vc of the layer (head strides hsk / hsv), token t's compact keys through
    /// the list sel + t sels (positions posp[t pst])
    #[allow(clippy::too_many_arguments)]
    pub fn fdxs_sel(&self, h: &Hip, kv: KvFmt, q16: *mut c_void, kc: *mut c_void, vc: *mut c_void, hsk: usize, hsv: usize, ctx: usize, nt: usize,
                posp: *mut c_void, pst: usize, sel: *mut c_void, sels: usize, nsplit: usize, po: *mut c_void, pml: *mut c_void, pf: Pf) -> Result<()> {
        if nt == 0 { bail!("decode attention: no tokens"); }
        h.run(&self.fdxs_sel[kv.tag()], (nt as u32 + pf.2, 2, nsplit as u32), 128, &mut Args::new().ptr(q16).ptr(kc).ptr(vc).i64(hsk as i64).i64(hsv as i64)
            .i32(ctx as i32).i32(nt as i32).ptr(posp).i32(pst as i32).ptr(sel).i32(sels as i32).i32(nsplit as i32).ptr(po).ptr(pml)
            .ptr(pf.0).i64(pf.1))
    }
    /// attn_prep_b launch: Q/K norm + RoPE (+ rotation) for t tokens; K/V stored at pos0.. into the caches of one layer
    #[allow(clippy::too_many_arguments)]
    pub fn prep(&self, h: &Hip, kv: KvFmt, qkv: *mut c_void, ld: usize, qn: *mut c_void, kn: *mut c_void, kc: *mut c_void, vc: *mut c_void,
                posp: *mut c_void, ctx: usize, t: usize, q16: *mut c_void, qscale: f32, eps: f32, theta_scale: f32, n_rot: usize) -> Result<()> {
        h.run(&self.prep_b, (18, t as u32, 1), 256, &mut Args::new().ptr(qkv).i32(ld as i32).ptr(qn).ptr(kn).ptr(kc).ptr(vc).ptr(posp)
            .i32(ctx as i32).ptr(q16).i64(fb(qscale)).i64(fb(eps)).i64(fb(theta_scale)).i32(n_rot as i32).i64(kv.hsk(ctx) as i64)
            .i64(kv.hsv(ctx) as i64).i32(kv.kq8 as i32).i32(if kv.vq4 { 2 } else { kv.vq8 as i32 }).i32(kv.krot as i32).i32(kv.vrot as i32))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn args(s: &[&str]) -> Vec<String> { s.iter().map(|x| x.to_string()).collect() }

    #[test]
    fn kv_fmt_model_default_keeps_process_default() {
        let cases: &[&[&str]] = &[&["xtx", "serve"], &["xtx", "serve", "--kv-type", "f16"], &["xtx", "serve", "--kv-type", "q8_0"],
            &["xtx", "serve", "-ctk", "q8_0"], &["xtx", "serve", "-ctv", "f16"], &["xtx", "serve", "-ctv", "q4_0"], &["xtx", "serve", "--kv-rot", "off"],
            &["xtx", "serve", "-ctk", "q8_0", "-ctv", "q8_0", "--kv-rot", "on"], &["xtx", "serve", "--cache-type-k", "q8", "--cache-type-v", "q4"]];
        for c in cases {
            let a = args(c);
            assert_eq!(format!("{:?}", KvFmt::from_args(&a).unwrap()), format!("{:?}", KvFmt::from_args_def(&a, false, true).unwrap()), "{c:?}");
        }
        let d = KvFmt::from_args_def(&args(&["xtx", "generate"]), false, false).unwrap();
        assert_eq!((d.tag(), d.krot, d.vrot), ("hh", false, false));
        let q = KvFmt::from_args_def(&args(&["xtx", "generate", "-ctv", "q8_0"]), false, false).unwrap();
        assert_eq!(q.tag(), "hq");
    }
    #[test]
    fn kv_fmt_defaults_to_hybrid_hq() {
        let f = KvFmt::from_args(&args(&["xtx", "serve"])).unwrap();
        assert_eq!(f.tag(), "hq");
        assert!(!f.kq8 && f.vq8 && !f.krot && f.vrot);
        let f16 = KvFmt::from_args(&args(&["xtx", "serve", "--kv-type", "f16"])).unwrap();
        assert_eq!(f16.tag(), "hh");
        let qq = KvFmt::from_args(&args(&["xtx", "serve", "--kv-type", "q8_0"])).unwrap();
        assert_eq!(qq.tag(), "qq");
        assert!(qq.kq8 && qq.vq8 && qq.krot && qq.vrot);
    }
}

//! Qwen3.6-35B-A3B (qwen35moe) batch-1 decode: weights, state, and the per-token launch sequence.
//! Graph semantics: llama.cpp src/models/qwen35moe.cpp (see kernels/model.hip and DESIGN.md M2).
use crate::gguf::{Gguf, QType};
use crate::hip::{Args, DevBuf, Hip, Kernel, Module};
use crate::qk::{GemvArgs, QKernels};
use crate::prefill::{fb, KvFmt, PK};
use crate::prof::{self, Op};
use anyhow::{bail, Context, Result};
use std::cell::Cell;
use std::ffi::c_void;

#[path = "spec.rs"]
pub mod spec;

pub struct Cfg {
    pub n_layer: usize, pub d: usize, pub n_head: usize, pub n_kv: usize, pub hd: usize, pub n_rot: usize,
    pub rope_base: f32, pub eps: f32, pub n_exp: usize, pub n_used: usize, pub ff: usize, pub vocab: usize,
    pub interval: usize,
}

impl Cfg {
    pub fn from(g: &Gguf) -> Result<Self> {
        let a = g.get_s("general.architecture").unwrap_or("?").to_string();
        if a != "qwen35moe" { bail!("arch {a} not supported (qwen35moe only)"); }
        let u = |k: &str| g.get_u(&format!("{a}.{k}")).with_context(|| format!("missing {a}.{k}")).map(|v| v as usize);
        let f = |k: &str| match g.kv.get(&format!("{a}.{k}")) { Some(crate::gguf::Val::F(x)) => Ok(*x as f32), _ => bail!("missing {a}.{k}") };
        let nextn = u("nextn_predict_layers").unwrap_or(0);
        let c = Cfg {
            n_layer: u("block_count")? - nextn, d: u("embedding_length")?, n_head: u("attention.head_count")?,
            n_kv: u("attention.head_count_kv")?, hd: u("attention.key_length")?, n_rot: u("rope.dimension_count")?,
            rope_base: f("rope.freq_base")?, eps: f("attention.layer_norm_rms_epsilon")?, n_exp: u("expert_count")?,
            n_used: u("expert_used_count")?, ff: u("expert_feed_forward_length")?,
            vocab: g.tensor("output.weight")?.dims[1] as usize, interval: u("full_attention_interval").unwrap_or(4),
        };
        // the kernels hard-code these shapes (kernels/model.hip)
        let ok = c.d == 2048 && c.n_head == 16 && c.n_kv == 2 && c.hd == 256 && c.n_exp == 256 && c.n_used == 8 && c.ff == 512
            && u("ssm.state_size")? == 128 && u("ssm.group_count")? == 16 && u("ssm.time_step_rank")? == 32
            && u("ssm.inner_size")? == 4096 && u("ssm.conv_kernel")? == 4 && u("expert_shared_feed_forward_length")? == 512;
        if !ok { bail!("unexpected qwen35moe shape (kernels are specialised for Qwen3.6-35B-A3B)"); }
        Ok(c)
    }
    pub fn is_attn(&self, il: usize) -> bool { (il + 1) % self.interval == 0 }
}

/// weight matrix inside a block buffer (offset), GEMV geometry
#[derive(Clone, Copy, Default)]
pub(crate) struct Mat { off: usize, q: Option<QType>, k: usize, nrows: usize, estride: usize }

/// list of host -> device copies that fills one block buffer
#[derive(Default)]
struct Plan { bytes: usize, copies: Vec<(usize, usize, usize)> } // (dst off, file off, len)

impl Plan {
    fn place(&mut self, len: usize) -> usize { let o = self.bytes.div_ceil(256) * 256; self.bytes = o + len; o }
    /// concatenate the rows of several 2-D tensors of the same type and row length
    fn rows(&mut self, g: &Gguf, names: &[String]) -> Result<Mat> {
        let ts: Vec<_> = names.iter().map(|n| g.tensor(n)).collect::<Result<_>>()?;
        let (q, k) = (ts[0].qtype, ts[0].dims[0] as usize);
        if ts.iter().any(|t| t.qtype != q || t.dims[0] as usize != k) { bail!("cannot concatenate {names:?}: type/shape differ"); }
        let total: usize = ts.iter().map(|t| t.n_bytes() as usize).sum();
        let off = self.place(total);
        let mut o = off;
        for t in &ts { self.copies.push((o, g.data_start + t.offset as usize, t.n_bytes() as usize)); o += t.n_bytes() as usize; }
        let nrows = ts.iter().map(|t| t.dims.get(1).copied().unwrap_or(1) as usize).sum();
        Ok(Mat { off, q: Some(q), k, nrows, estride: 0 })
    }
    /// 3-D expert tensors with the same shape: expert e of all tensors stored next to each other (rows concatenated)
    fn experts(&mut self, g: &Gguf, names: &[String]) -> Result<Mat> {
        let ts: Vec<_> = names.iter().map(|n| g.tensor(n)).collect::<Result<_>>()?;
        let t0 = ts[0];
        if ts.iter().any(|t| t.qtype != t0.qtype || t.dims != t0.dims) { bail!("cannot interleave {names:?}"); }
        let ne = t0.dims[2] as usize;
        let eb = t0.n_bytes() as usize / ne;
        let off = self.place(eb * ne * ts.len());
        for e in 0..ne {
            for (j, t) in ts.iter().enumerate() {
                self.copies.push((off + (e * ts.len() + j) * eb, g.data_start + t.offset as usize + e * eb, eb));
            }
        }
        Ok(Mat { off, q: Some(t0.qtype), k: t0.dims[0] as usize, nrows: t0.dims[1] as usize * ts.len(), estride: eb * ts.len() })
    }
    fn raw(&mut self, g: &Gguf, name: &str) -> Result<usize> { Ok(self.rows(g, &[name.to_string()])?.off) }
}

pub(crate) struct Layer {
    attn: bool,
    // GDN
    qkvz: Mat, ab: Mat, convw: usize, dt: usize, ssm_a: usize, ssm_norm: usize, ssm_out: Mat,
    // attention
    qkv: Mat, qn: usize, kn: usize, wo: Mat,
    // FFN
    router: Mat, gu: Mat, down: Mat, gu_sh: Mat, down_sh: Mat,
    kv_idx: usize, gdn_idx: usize,
}

struct K {
    embed: Kernel, resid_norm: Kernel, gdn: Kernel, gdn_bw: Kernel, attn_prep: Kernel, route: Kernel, act: Kernel, argmax: Kernel,
    argmax_mb: Kernel,
    /// Opt 6: compact draft head rebuild (rows of the full head by an id map)
    gather: Kernel,
    /// fused post-attention norm + router + routing: "<f32|bf16>_b<NB>_w<NW>" -> kernel
    nr: std::collections::HashMap<String, Kernel>,
    /// fused MoE combine + next norm + next GDN layer's ssm_alpha/beta GEMV (f32, bf16)
    n9ab: [Kernel; 2],
}

/// Opt 2 A/B switch: XTX_OPT2_OFF=argmax,router,... restores the previous kernel sequence of the named parts
/// (results are bit-identical either way)
pub(crate) fn opt2_off(what: &str) -> bool {
    std::env::var("XTX_OPT2_OFF").map(|v| v.split(',').any(|x| x == what || x == "all")).unwrap_or(false)
}

/// Opt 3 same-binary A/B: XTX_OPT3_OFF=gdnb (verify GDN: gdn_b instead of gdn_bw) [,...] or all
pub(crate) fn opt3_off(what: &str) -> bool {
    std::env::var("XTX_OPT3_OFF").map(|v| v.split(',').any(|x| x == what || x == "all")).unwrap_or(false)
}

/// Infinity Cache study: XTX_IC=g1,g2,.. selects groups of main-model loads made non-temporal (no allocation in the L2
/// / Infinity Cache; default IC_DEFAULT, XTX_IC=none = off):
/// w (the main model's GEMV weights incl. the LM head = XTX_NT=1), router (F32 router weights of norm_router), ab (F32
/// ssm_alpha/beta weights of norm9_ab), state (GDN state loads + stores of gdn_b / gdn_bw), replay (the same in
/// gdn_replay), kv (K/V cache loads of the fdx attention, all phases), head (the main LM head; wproj / wout / wexp:
/// subsets of w, see role_nt). The MTP block and the draft head keep cached loads. Same values (kernels/model_ic.hsaco,
/// kernels/prefill_ic.hsaco, kernels/gemv_nt.hsaco).
pub(crate) fn ic_nt(group: &str) -> bool {
    static V: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    let v = V.get_or_init(ic_groups);
    v.split(',').any(|x| x == group || x == "all")
}
/// default XTX_IC groups (kept after the IC study: rounds -5%, plain TG +7-8%, bit-identical); XTX_IC=none = the
/// 302c8e7 cache policy (everything allocates)
pub(crate) const IC_DEFAULT: &str = "w,router,ab,state,replay";
pub(crate) fn ic_groups() -> String {
    match std::env::var("XTX_IC") { Ok(v) if v == "none" || v == "0" => String::new(), Ok(v) => v, Err(_) => IC_DEFAULT.to_string() }
}
/// Anomaly 5 experiment: XTX_NT=1 = every main-model GEMV (layers + LM head) non-temporal
pub(crate) fn nt_legacy() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("XTX_NT").map(|v| v == "1").unwrap_or(false))
}
/// XTX_IC GEMV groups: wproj (attn_qkv, gdn_qkvz), wout (attn_out, gdn_out), wexp (routed + shared experts), w = the
/// three, head (the main LM head)
pub(crate) fn role_nt(group: &str) -> bool { nt_legacy() || ic_nt(group) || (group != "head" && ic_nt("w")) }
/// sets QKernels::ntrole for one GEMV call site (effective only inside an NtOn region = the main model), restores it
pub(crate) struct NtRole<'a>(&'a std::cell::Cell<bool>, bool);
impl<'a> NtRole<'a> {
    pub fn new(c: &'a std::cell::Cell<bool>, group: &str) -> Self { let prev = c.get(); c.set(role_nt(group)); Self(c, prev) }
}
impl Drop for NtRole<'_> { fn drop(&mut self) { self.0.set(self.1); } }
/// kernels/model_ic.hsaco if any XTX_IC group of model.hip kernels is on
pub(crate) fn ic_module(h: &Hip) -> Result<Option<Module>> {
    if !["router", "ab", "state", "replay"].iter().any(|g| ic_nt(g)) { return Ok(None); }
    Ok(Some(h.load_module(&std::fs::read("kernels/model_ic.hsaco").context("kernels/model_ic.hsaco (run ./build.sh)")?)?))
}

/// Opt 9 same-binary A/B: XTX_OPT9_OFF=act (moe_act(_b) as its own launch) [,...] or all; results identical
pub(crate) fn opt9_off(what: &str) -> bool {
    std::env::var("XTX_OPT9_OFF").map(|v| v.split(',').any(|x| x == what || x == "all")).unwrap_or(false)
}

fn sz(n: usize) -> usize { n * 4 }

/// profiler: weight bytes of a matrix (one expert slot for 3-D expert tensors) and its quantisation
pub(crate) fn wbytes(m: &Mat) -> u64 {
    if m.estride > 0 { return m.estride as u64; }
    m.q.map(|q| { let (be, bb) = q.block(); (m.nrows * (m.k / be) * bb) as u64 }).unwrap_or(0)
}
pub(crate) fn qname(m: &Mat) -> &'static str { m.q.and_then(|q| q.kname()).unwrap_or("?") }
/// profiler op of a dense weight GEMV / GEMM over nt tokens
pub(crate) fn wop(role: &'static str, m: &Mat, nt: usize) -> Op {
    Op::new(role).q(qname(m)).bytes(wbytes(m)).flops(2.0 * (m.nrows * m.k * nt) as f64).tok(nt)
}
/// profiler op of a routed-expert launch (ids: nslots device ints) + an optional shared expert over nt tokens
pub(crate) fn eop(role: &'static str, m: &Mat, ids: *mut c_void, nslots: usize, sh: Option<&Mat>, nt: usize) -> Op {
    Op::new(role).lt("moe").q(qname(m)).experts(m.estride as u64, ids, nslots).bytes(sh.map(wbytes).unwrap_or(0))
        .flops(2.0 * (nslots * m.nrows * m.k + sh.map(|x| x.nrows * x.k * nt).unwrap_or(0)) as f64).tok(nt)
}
/// profiler: bytes of one GDN layer's recurrent state update (delta-rule state read + written, conv ring)
pub(crate) const GDN_STATE_BYTES: u64 = (8 * GSTATE + 4 * 8192 * 4) as u64;
/// attention FLOPs per (query token, key): QK and PV over 16 heads x 256 dims
pub(crate) const ATT_FPK: f64 = 4.0 * 16.0 * 256.0;

/// dev statistics (Opt 4): XTX_ROUTE_DUMP=FILE appends the expert ids of every routed batch (eager runs only: verify
/// layers and prefill ubatches) as little-endian i32 records [kind (0 verify, 1 prefill), layer, ntok, ids[ntok*8]]
pub(crate) fn route_dump(h: &Hip, kind: i32, layer: usize, ids: *mut c_void, ntok: usize) -> Result<()> {
    use std::io::Write;
    let Ok(path) = std::env::var("XTX_ROUTE_DUMP") else { return Ok(()) };
    h.sync()?;
    let mut v = vec![0u8; ntok * 8 * 4];
    h.d2h_ptr(&mut v, ids)?;
    let mut f = std::fs::OpenOptions::new().create(true).append(true).open(path)?;
    for x in [kind, layer as i32, ntok as i32] { f.write_all(&x.to_le_bytes())?; }
    f.write_all(&v)?;
    Ok(())
}

/// Scratch + state buffers
struct Bufs {
    x: DevBuf, hf: DevBuf, hq: DevBuf, hd: DevBuf, proj: DevBuf, ab: DevBuf, oq: DevBuf, od: DevBuf, of: DevBuf,
    y: DevBuf, router: DevBuf, ids: DevBuf, wts: DevBuf, gu: DevBuf, gus: DevBuf, aq: DevBuf, ad: DevBuf, af: DevBuf,
    qrot: DevBuf, q16: DevBuf, po: DevBuf, pml: DevBuf, logits: DevBuf, tok: DevBuf, pos: DevBuf,
    conv: DevBuf, state: DevBuf, kc: DevBuf, vc: DevBuf, smalls: DevBuf,
    /// multi-workgroup reductions (argmax_mb, fused router): per-workgroup partials + ticket counters (zeroed at reset,
    /// every kernel resets its counter when done)
    amx: DevBuf,
    /// current GDN state slot (0/1) of every layer, see gdn_b / gdn_replay
    par: DevBuf,
}

/// conv ring slots per GDN layer (positions mod RING), floats per GDN state slot, floats per GDN layer (2 slots)
pub const RING: usize = 8;
/// b.amx: [0, 2048) argmax partials (256 values + 256 indices), [2048, 2048+64) ticket counters, [2112, 2112 + 2624) the
/// per-group counters of the Opt 9 gate/up + swiglu kernels (gemvfa*: (40 slots + shared) x 16 groups)
const AMX_BYTES: usize = 2048 + 64 + 41 * 16 * 4;
pub(crate) const AMX_CNT_ACT: usize = 2112;
const AMX_CNT_ARGMAX: usize = 2048;
const AMX_CNT_ROUTER: usize = 2052;
const AMX_CNT_AB: usize = 2072;   // 5 counters (one per token)
pub const GSTATE: usize = 32 * 128 * 128;

/// the MTP (nextn) block: an attention decoder block with MoE + the nextn input projection; norms live in smalls
pub(crate) struct Mtp {
    ly: Layer, eh: Mat, enorm: usize, hnorm: usize, head_norm: usize, attn_norm: usize, post_norm: usize,
}


pub struct Model<'g> {
    g: &'g Gguf,
    pub c: Cfg,
    pub ks: QKernels,
    pub pk: PK,
    k: K,
    _m: Module,
    layers: Vec<Layer>,
    pub run_layers: Vec<usize>,
    plans: Vec<Plan>,          // 0..n_layer: layers, n_layer: head (output.weight), n_layer+1: token_embd
    blocks: Vec<Option<DevBuf>>,
    staging: Option<DevBuf>,
    staged: Cell<usize>,
    head: Mat, embd: Mat,
    norm_attn: Vec<usize>, norm_post: Vec<usize>, norm_out: usize,
    b: Bufs,
    pub ctx: usize,
    pub launches: Cell<usize>,
    pub stream: bool,
    /// decode attention splits (fdec), prefill ubatch size and buffers
    pub nsplit: usize,
    pub ub: usize,
    pb: Option<PBufs>,
    first_layer: usize,
    pub(crate) mtp: Option<Mtp>,
    /// batched verify / draft buffers (MTP), sized for `bmax` tokens
    pub(crate) sb: Option<spec::SBufs>,
    pub bmax: usize,
    pub n_gdn: usize,
    pub n_attn: usize,
    /// MTP drafts over the first `draft_vocab` rows of the LM head only (0 = full vocabulary); set before capture
    pub draft_vocab: Cell<usize>,
    /// Opt 5: reduced draft vocabulary from a ranked id list (set_draft_vocab): compact copy of the LM head rows of the
    /// first N ids + the id map; draft steps >= draft_full_steps use it (set before capture)
    pub(crate) dhead: std::cell::RefCell<Option<DraftHead>>,
    pub draft_full_steps: Cell<usize>,
    /// KV cache format (f16 / q8_0 per K and V, rotation), see kernels/prefill.hip
    pub kv: KvFmt,
    /// q8_0 prefill: f16 scratch for K and V of PCHUNK keys (both kv heads) + partial-result buffers (po2, pml2); the
    /// attention runs chunk by chunk
    pscr: Option<(DevBuf, DevBuf, DevBuf, DevBuf)>,
    /// Opt 9 C (experimental, default off): Infinity Cache prefetch of the next layer's input projection on a side stream
    pf: Option<Pf>,
    /// planned device bytes of the model (MB, the --budget-mb check); the server adds its snapshot pool to it
    pub plan_mb: usize,
}

/// Opt 9 C: XTX_PREFETCH=G (workgroups, 0/unset = off): after a layer's input projection GEMV (qkvz / qkv) is issued, a
/// read of the NEXT run layer's input projection (xtx_prefetch, G workgroups) is forked onto a side stream, so it runs
/// while this layer's latency-bound kernels leave DRAM idle; it is joined right before that projection GEMV. Only reads:
/// results are unchanged. In a graph capture the fork/join become graph edges (two-branch graph).
pub(crate) struct Pf { side: *mut c_void, ev: Vec<(crate::hip::Event, crate::hip::Event)>, k: Kernel, wgs: u32, out: DevBuf, _m: Module }

/// Opt 5 reduced draft head: LM-head rows of `ids` gathered into a compact matrix (same quantisation, row r = token
/// ids[r]), `map` = the ids on the device (argmax row -> token id)
pub(crate) struct DraftHead { pub w: DevBuf, pub map: DevBuf, pub mat: Mat, pub n: usize }
/// a complete draft-vocabulary setting (see Model::swap_draft)
#[derive(Default)]
pub(crate) struct DraftCfg { pub first_n: usize, pub head: Option<DraftHead>, pub full_steps: usize }

/// keys per chunk of the q8_0 prefill attention (f16 scratch: 2 heads x PCHUNK x 512 bytes each for K and V = 64 MB)
pub const PCHUNK: usize = 32768;

/// prefill (batch) buffers, sized for `ub` tokens
struct PBufs {
    tok: DevBuf, x: DevBuf, hf: DevBuf, h16: DevBuf, proj: DevBuf, ab: DevBuf, conv: DevBuf, qn: DevBuf, kn: DevBuf,
    kq: DevBuf, eg: DevBuf, beta: DevBuf, o: DevBuf, o16: DevBuf, q16: DevBuf, po: DevBuf, pml: DevBuf, y: DevBuf,
    rl: DevBuf, ids: DevBuf, wts: DevBuf, counts: DevBuf, cursor: DevBuf, tiles: DevBuf, ntiles: DevBuf, sorted: DevBuf,
    pos_of: DevBuf, gu: DevBuf, a16: DevBuf, yd: DevBuf, gsh: DevBuf, ash16: DevBuf, ysh: DevBuf,
}
impl PBufs {
    fn bytes(u: usize) -> usize {
        let f = 4; let hh = 2;
        u * (4 + 2048 * f * 3 + 2048 * hh + 12288 * f + 64 * f + 8192 * f + 2 * 2048 * f + 16 * f + 2 * 32 * f + 4096 * f
             + 4096 * hh + 4096 * hh + 4096 * f + 32 * f + 257 * f + 8 * 4 + 9 * f + 3 * 8 * 4 + 8 * 1024 * f + 8 * 512 * hh
             + 8 * 2048 * f + 1024 * f + 512 * hh) + (u * 8 / 64 + 257) * 12 + 2048 + 8
    }
    fn new(h: &Hip, u: usize) -> Result<Self> {
        let a = |n: usize| h.alloc(n);
        Ok(Self {
            tok: a(u * 4)?, x: a(u * 2048 * 4)?, hf: a(u * 2048 * 4)?, h16: a(u * 2048 * 2)?, proj: a(u * 12288 * 4)?,
            ab: a(u * 64 * 4)?, conv: a(u * 8192 * 4)?, qn: a(u * 2048 * 4)?, kn: a(u * 2048 * 4)?, kq: a(u * 16 * 4)?,
            eg: a(u * 32 * 4)?, beta: a(u * 32 * 4)?, o: a(u * 4096 * 4)?, o16: a(u * 4096 * 2)?, q16: a(u * 4096 * 2)?,
            po: a(u * 4096 * 4)?, pml: a(u * 48 * 4)?, y: a(u * 2048 * 4)?, rl: a(u * 257 * 4)?, ids: a(u * 8 * 4)?,
            wts: a(u * 9 * 4)?, counts: a(256 * 4)?, cursor: a(256 * 4)?, tiles: a((u * 8 / 64 + 257) * 12)?, ntiles: a(4)?,
            sorted: a(u * 8 * 4)?, pos_of: a(u * 8 * 4)?, gu: a(u * 8 * 1024 * 4)?, a16: a(u * 8 * 512 * 2)?,
            yd: a(u * 8 * 2048 * 4)?, gsh: a(u * 1024 * 4)?, ash16: a(u * 512 * 2)?, ysh: a(u * 2048 * 4)?,
        })
    }
}

fn p(base: *mut c_void, off: usize) -> *mut c_void { unsafe { (base as *mut u8).add(off) as *mut c_void } }

impl<'g> Model<'g> {
    /// stream = true: one staging buffer, every block is uploaded right before use (slow; lets the full model run in
    /// well under 1 GiB of VRAM). Otherwise every block of `run_layers` (+ embedding and head) stays resident.
    pub fn new(h: &Hip, g: &'g Gguf, run_layers: Option<Vec<usize>>, ctx: usize, stream: bool, budget_mb: usize) -> Result<Self> {
        Self::new_ub(h, g, run_layers, ctx, stream, budget_mb, 0)
    }
    /// `ub` > 0: also allocate the prefill buffers for ubatches of up to `ub` tokens
    #[allow(clippy::too_many_arguments)]
    pub fn new_ub(h: &Hip, g: &'g Gguf, run_layers: Option<Vec<usize>>, ctx: usize, stream: bool, budget_mb: usize, ub: usize) -> Result<Self> {
        Self::new_full(h, g, run_layers, ctx, stream, budget_mb, ub, 0, None)
    }
    /// `bmax` > 0: load the MTP block and allocate the batched verify buffers for up to `bmax` tokens (drafts + 1).
    /// `vocab_limit`: test mode, only the first V rows of the LM head (and of token_embd) are uploaded and used.
    #[allow(clippy::too_many_arguments)]
    pub fn new_full(h: &Hip, g: &'g Gguf, run_layers: Option<Vec<usize>>, ctx: usize, stream: bool, budget_mb: usize, ub: usize,
                    bmax: usize, vocab_limit: Option<usize>) -> Result<Self> {
        let mut c = Cfg::from(g)?;
        if bmax > 5 { bail!("at most 4 draft tokens (verify batch <= 5: conv ring of 8)"); }
        if let Some(v) = vocab_limit { c.vocab = v.min(c.vocab); }
        if ctx % 256 != 0 || ctx == 0 { bail!("--ctx must be a positive multiple of 256"); }
        let nsplit = (ctx / 256).clamp(1, 256);
        let run_layers = run_layers.unwrap_or_else(|| (0..c.n_layer).collect());
        if run_layers.iter().any(|&l| l >= c.n_layer) { bail!("layer index out of range"); }
        let ks = QKernels::load(h)?;
        let pk = PK::load(h)?;
        let m = h.load_module(&std::fs::read("kernels/model.hsaco").context("kernels/model.hsaco (run ./build.sh)")?)?;
        let embd_t = g.tensor("token_embd.weight")?;
        let k = K {
            embed: h.kernel(&m, match embd_t.qtype { QType::Q6K => "embed_q6_k", QType::Q8_0 => "embed_q8_0", q => bail!("token_embd type {q:?}") })?,
            resid_norm: h.kernel(&m, "resid_norm")?, gdn: h.kernel(&m, "gdn_step")?, gdn_bw: h.kernel(&m, "gdn_bw")?, attn_prep: h.kernel(&m, "attn_prep")?,
            route: h.kernel(&m, "moe_route")?,
            act: h.kernel(&m, "moe_act")?, argmax: h.kernel(&m, "argmax_step")?, argmax_mb: h.kernel(&m, "argmax_mb")?,
            gather: h.kernel(&m, "gather_rows")?,
            nr: {
                let mut nr = std::collections::HashMap::new();
                for t in ["f32", "bf16"] { for nb in 1..=5 { for nw in [4, 8] {
                    let n = format!("{t}_b{nb}_w{nw}");
                    nr.insert(n.clone(), h.kernel(&m, &format!("norm_router_{n}"))?);
                } } }
                nr
            },
            n9ab: [h.kernel(&m, "norm9_ab_f32")?, h.kernel(&m, "norm9_ab_bf16")?],
        };
        let mut k = k;
        let icm = ic_module(h)?;
        if let Some(im) = &icm {
            if ic_nt("router") { for (n, kk) in k.nr.iter_mut() { if n.starts_with("f32") { *kk = h.kernel(im, &format!("norm_router_{n}"))?; } } }
            if ic_nt("ab") { k.n9ab[0] = h.kernel(im, "norm9_ab_f32")?; }
            if ic_nt("state") { k.gdn_bw = h.kernel(im, "gdn_bw")?; }
            println!("model: Infinity Cache policy XTX_IC={} (non-temporal main-model loads; XTX_IC=none = all cached)", ic_groups());
        }
        // smalls: norms that are needed across block boundaries (resident in every mode)
        let mut sp = Plan::default();
        let mut norm_attn = vec![]; let mut norm_post = vec![];
        for il in 0..c.n_layer {
            norm_attn.push(sp.raw(g, &format!("blk.{il}.attn_norm.weight"))?);
            norm_post.push(sp.raw(g, &format!("blk.{il}.post_attention_norm.weight"))?);
        }
        let norm_out = sp.raw(g, "output_norm.weight")?;
        // the MTP block is needed only when drafts are made (bmax > 1); bmax 1 = batched rounds without drafts
        let mtp_norms = if bmax > 1 {
            let n = |s: &str| format!("blk.{}.{s}", c.n_layer);
            if g.tensor(&n("nextn.eh_proj.weight")).is_err() { bail!("--mtp needs the nextn (MTP) block blk.{}.*", c.n_layer); }
            Some([sp.raw(g, &n("nextn.enorm.weight"))?, sp.raw(g, &n("nextn.hnorm.weight"))?,
                  sp.raw(g, &n("nextn.shared_head_norm.weight")).or_else(|_| sp.raw(g, "output_norm.weight"))?,
                  sp.raw(g, &n("attn_norm.weight"))?, sp.raw(g, &n("post_attention_norm.weight"))?])
        } else { None };
        let mut plans = vec![];
        let mut layers = vec![];
        // KV / GDN state slots only for the layers that run (partial models: less VRAM; full model: unchanged)
        let (mut nkv, mut ngdn) = (0, 0);
        for il in 0..c.n_layer {
            let n = |s: &str| format!("blk.{il}.{s}");
            let mut pl = Plan::default();
            let attn = c.is_attn(il);
            let mut ly = Layer { attn, qkvz: Mat::default(), ab: Mat::default(), convw: 0, dt: 0, ssm_a: 0, ssm_norm: 0, ssm_out: Mat::default(),
                qkv: Mat::default(), qn: 0, kn: 0, wo: Mat::default(), router: Mat::default(), gu: Mat::default(), down: Mat::default(),
                gu_sh: Mat::default(), down_sh: Mat::default(), kv_idx: nkv, gdn_idx: ngdn };
            if attn {
                ly.qkv = pl.rows(g, &[n("attn_q.weight"), n("attn_k.weight"), n("attn_v.weight")])?;
                ly.qn = pl.raw(g, &n("attn_q_norm.weight"))?;
                ly.kn = pl.raw(g, &n("attn_k_norm.weight"))?;
                ly.wo = pl.rows(g, &[n("attn_output.weight")])?;
                nkv += run_layers.contains(&il) as usize;
            } else {
                ly.qkvz = pl.rows(g, &[n("attn_qkv.weight"), n("attn_gate.weight")])?;
                ly.ab = pl.rows(g, &[n("ssm_alpha.weight"), n("ssm_beta.weight")])?;
                ly.convw = pl.raw(g, &n("ssm_conv1d.weight"))?;
                ly.dt = pl.raw(g, &n("ssm_dt.bias"))?;
                ly.ssm_a = pl.raw(g, &n("ssm_a"))?;
                ly.ssm_norm = pl.raw(g, &n("ssm_norm.weight"))?;
                ly.ssm_out = pl.rows(g, &[n("ssm_out.weight")])?;
                ngdn += run_layers.contains(&il) as usize;
            }
            ly.router = pl.rows(g, &[n("ffn_gate_inp.weight"), n("ffn_gate_inp_shexp.weight")])?;
            ly.gu = pl.experts(g, &[n("ffn_gate_exps.weight"), n("ffn_up_exps.weight")])?;
            ly.down = pl.experts(g, &[n("ffn_down_exps.weight")])?;
            ly.gu_sh = pl.rows(g, &[n("ffn_gate_shexp.weight"), n("ffn_up_shexp.weight")])?;
            ly.down_sh = pl.rows(g, &[n("ffn_down_shexp.weight")])?;
            plans.push(pl);
            layers.push(ly);
        }
        let mut hp = Plan::default();
        let mut head = hp.rows(g, &["output.weight".to_string()])?;
        let mut ep = Plan::default();
        let embd = ep.rows(g, &["token_embd.weight".to_string()])?;
        if c.vocab < head.nrows {
            // test mode: keep only the first `vocab` rows (row-major blocks, rows are contiguous)
            let keep = |pl: &mut Plan, row_bytes: usize| { let n = c.vocab * row_bytes; pl.copies[0].2 = n; pl.bytes = pl.copies[0].0 + n; };
            let rb = |m: &Mat| { let (be, bb) = m.q.unwrap().block(); m.k / be * bb };
            keep(&mut hp, rb(&head));
            // token_embd stays complete (prompts use any id) unless XTX_EMBD_LIMIT=1 (dev runs whose prompt ids are all
            // below the limit, e.g. spec-check with 2 resident layers + MTP inside 1.2 GiB; larger ids read garbage)
            if std::env::var("XTX_EMBD_LIMIT").map(|v| v == "1").unwrap_or(false) { keep(&mut ep, rb(&embd)); }
            head.nrows = c.vocab;
        }
        plans.push(hp);
        plans.push(ep);
        let mtp = if let Some(nm) = mtp_norms {
            let il = c.n_layer;
            let n = |s: &str| format!("blk.{il}.{s}");
            let mut pl = Plan::default();
            let mut ly = Layer { attn: true, qkvz: Mat::default(), ab: Mat::default(), convw: 0, dt: 0, ssm_a: 0, ssm_norm: 0, ssm_out: Mat::default(),
                qkv: Mat::default(), qn: 0, kn: 0, wo: Mat::default(), router: Mat::default(), gu: Mat::default(), down: Mat::default(),
                gu_sh: Mat::default(), down_sh: Mat::default(), kv_idx: nkv, gdn_idx: 0 };
            ly.qkv = pl.rows(g, &[n("attn_q.weight"), n("attn_k.weight"), n("attn_v.weight")])?;
            ly.qn = pl.raw(g, &n("attn_q_norm.weight"))?;
            ly.kn = pl.raw(g, &n("attn_k_norm.weight"))?;
            ly.wo = pl.rows(g, &[n("attn_output.weight")])?;
            ly.router = pl.rows(g, &[n("ffn_gate_inp.weight"), n("ffn_gate_inp_shexp.weight")])?;
            ly.gu = pl.experts(g, &[n("ffn_gate_exps.weight"), n("ffn_up_exps.weight")])?;
            ly.down = pl.experts(g, &[n("ffn_down_exps.weight")])?;
            ly.gu_sh = pl.rows(g, &[n("ffn_gate_shexp.weight"), n("ffn_up_shexp.weight")])?;
            ly.down_sh = pl.rows(g, &[n("ffn_down_shexp.weight")])?;
            let eh = pl.rows(g, &[n("nextn.eh_proj.weight")])?;
            plans.push(pl);
            Some(Mtp { ly, eh, enorm: nm[0], hnorm: nm[1], head_norm: nm[2], attn_norm: nm[3], post_norm: nm[4] })
        } else { None };
        let n_kv_layers = nkv + mtp.is_some() as usize;

        // VRAM plan
        let used: Vec<usize> = run_layers.iter().copied().chain([c.n_layer, c.n_layer + 1]).chain(if mtp.is_some() { Some(c.n_layer + 2) } else { None }).collect();
        let weights = if stream { used.iter().map(|&i| plans[i].bytes).max().unwrap() } else { used.iter().map(|&i| plans[i].bytes).sum() };
        let n_gdn = ngdn; let n_attn = nkv;
        let kv = crate::prefill::kv_fmt();
        if kv.vq4 { bail!("V cache q4: Qwen4 (QSA) models only"); }
        let kv_bytes = n_kv_layers * c.n_kv * (kv.hsk(ctx) + kv.hsv(ctx));
        let state_b = n_gdn * (RING * 8192 * 4 + 2 * GSTATE * 4) + kv_bytes;
        let pchunk = PCHUNK.min(ctx);
        let scr_bytes = if ub > 0 && (kv.kq8 || kv.vq8) { 2 * 2 * pchunk * 512 + ub * 16 * 258 * 4 } else { 0 };
        let pbytes = if ub > 0 { PBufs::bytes(ub) + scr_bytes } else { 0 };
        let sbytes = if bmax > 0 { spec::SBufs::bytes(bmax, nsplit, c.vocab, n_gdn, ctx) } else { 0 };
        let total_mb = (weights + state_b + sp.bytes + pbytes + sbytes + (8 << 20) + nsplit * 16 * 258 * 4) >> 20;
        let (free, _) = h.mem_info()?;
        println!("model: KV cache {}, {} MB ({} KV layers, ctx {ctx})", kv.describe(), kv_bytes >> 20, n_kv_layers);
        println!("model: {} layers run ({} resident){}, weights {} MB ({}), state+KV {} MB (ctx {ctx}), prefill buffers {} MB (ub {ub}), verify buffers {} MB (bmax {bmax}), total ~{total_mb} MB; VRAM free {} MB, budget {budget_mb} MB",
                 run_layers.len(), if stream { 0 } else { run_layers.len() }, if mtp.is_some() { " + MTP block" } else { "" }, weights >> 20,
                 if stream { "staging" } else { "resident" }, state_b >> 20, pbytes >> 20, sbytes >> 20, free >> 20);
        if total_mb > budget_mb { bail!("needs ~{total_mb} MB > budget {budget_mb} MB (use --stream, fewer --layers, or --budget-mb)"); }

        let upload = |pl: &Plan, base: *mut c_void| -> Result<()> {
            for &(dst, src, len) in &pl.copies { h.h2d_ptr(p(base, dst), &g.mmap[src..src + len])?; }
            Ok(())
        };
        let smalls = h.alloc(sp.bytes)?; upload(&sp, smalls.ptr)?;
        let mut blocks: Vec<Option<DevBuf>> = (0..plans.len()).map(|_| None).collect();
        let mut staging = None;
        if stream { staging = Some(h.alloc(weights)?); } else {
            for &i in &used { let bb = h.alloc(plans[i].bytes)?; upload(&plans[i], bb.ptr)?; blocks[i] = Some(bb); }
        }
        let a = |n: usize| h.alloc(n);
        let b = Bufs {
            x: a(sz(2048))?, hf: a(sz(2048))?, hq: a(2048)?, hd: a(sz(64))?, proj: a(sz(12288))?, ab: a(sz(64))?,
            oq: a(4096)?, od: a(sz(128))?, of: a(sz(4096))?, y: a(sz(9 * 2048))?, router: a(sz(257))?, ids: a(4 * 8)?,
            wts: a(sz(9))?, gu: a(sz(8 * 1024))?, gus: a(sz(1024))?, aq: a(9 * 512)?, ad: a(sz(9 * 16))?, af: a(sz(9 * 512))?,
            qrot: a(sz(16 * 256))?, q16: a(16 * 256 * 2)?, po: a(sz(16 * nsplit * 256))?, pml: a(sz(16 * nsplit * 2))?,
            logits: a(sz(c.vocab))?, tok: a(4)?, pos: a(4)?,
            conv: a(n_gdn.max(1) * sz(RING * 8192))?, state: a(n_gdn.max(1) * sz(2 * GSTATE))?,
            kc: a(n_kv_layers.max(1) * c.n_kv * kv.hsk(ctx))?, vc: a(n_kv_layers.max(1) * c.n_kv * kv.hsv(ctx))?, smalls,
            par: a(4)?, amx: a(AMX_BYTES)?,
        };
        let sb = if bmax > 0 { Some(spec::SBufs::new(h, bmax, nsplit, c.vocab, n_gdn, ctx)?) } else { None };
        let pb = if ub > 0 { let x = PBufs::new(h, ub)?; h.memset(&x.counts, 0)?; Some(x) } else { None };
        let pscr = if scr_bytes > 0 { Some((h.alloc(2 * pchunk * 512)?, h.alloc(2 * pchunk * 512)?, h.alloc(ub * 16 * 256 * 4)?, h.alloc(ub * 16 * 3 * 4)?)) } else { None };
        let first_layer = run_layers[0];
        let md = Model { g, c, ks, pk, k, _m: m, layers, run_layers, plans, blocks, staging, staged: Cell::new(usize::MAX), head, embd,
                         norm_attn, norm_post, norm_out, b, ctx, launches: Cell::new(0), stream, nsplit, ub, pb, first_layer,
                         mtp, sb, bmax, n_gdn, n_attn, draft_vocab: Cell::new(0), dhead: Default::default(),
                         draft_full_steps: Cell::new(0), kv, pscr, pf: None, plan_mb: total_mb };
        let mut md = md;
        let wgs: u32 = std::env::var("XTX_PREFETCH").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
        if wgs > 0 && !md.stream {
            let gm = h.load_module(&std::fs::read("kernels/gemv.hsaco")?)?;
            let k = h.kernel(&gm, "xtx_prefetch")?;
            let ev = (0..md.run_layers.len()).map(|_| Ok((h.event()?, h.event()?))).collect::<Result<_>>()?;
            md.pf = Some(Pf { side: h.new_stream()?, ev, k, wgs, out: h.alloc(64)?, _m: gm });
            println!("model: Opt 9 prefetch of the next layer's input projection on a side stream, {wgs} workgroups (XTX_PREFETCH)");
        }
        md.reset(h)?;
        Ok(md)
    }

    /// Opt 9 C: fork the prefetch of the input projection of the run layer after position ri (if any)
    pub(crate) fn pf_fork(&self, h: &Hip, ri: usize) -> Result<()> {
        let Some(pf) = &self.pf else { return Ok(()) };
        let Some(&il) = self.run_layers.get(ri + 1) else { return Ok(()) };
        let ly = &self.layers[il];
        let m = if ly.attn { &ly.qkv } else { &ly.qkvz };
        let (be, bb) = m.q.context("projection type")?.block();
        let bytes = m.nrows * (m.k / be) * bb;
        let base = self.block(h, il)?;
        let (e0, e1) = &pf.ev[ri];
        h.record(e0)?; h.wait_on(pf.side, e0)?;
        h.run_on(pf.side, &pf.k, (pf.wgs, 1, 1), 256, &mut Args::new().ptr(p(base, m.off)).i64((bytes / 16) as i64).buf(&pf.out))?;
        self.launches.set(self.launches.get() + 1);
        h.record_on(e1, pf.side)
    }
    /// join the prefetch forked by layer position ri - 1 (before the projection GEMV of position ri)
    pub(crate) fn pf_join(&self, h: &Hip, ri: usize) -> Result<()> {
        let Some(pf) = &self.pf else { return Ok(()) };
        if ri == 0 { return Ok(()); }
        h.wait_on(h.stream, &pf.ev[ri - 1].1)
    }

    /// zero the recurrent state, KV cache and position (new sequence)
    pub fn reset(&self, h: &Hip) -> Result<()> {
        h.sync()?;
        for bf in [&self.b.conv, &self.b.state, &self.b.kc, &self.b.vc, &self.b.pos, &self.b.tok, &self.b.par, &self.b.amx] { h.memset(bf, 0)?; }
        if let Some(sb) = &self.sb { sb.reset(h)?; }
        h.sync()
    }
    pub fn set_token(&self, h: &Hip, t: i32) -> Result<()> { h.sync()?; h.h2d(&self.b.tok, &t.to_le_bytes()) }
    pub fn read_i32(&self, h: &Hip, which: &str) -> Result<i32> {
        let mut v = [0u8; 4];
        h.d2h(&mut v, if which == "pos" { &self.b.pos } else { &self.b.tok })?;
        Ok(i32::from_le_bytes(v))
    }
    pub fn logits(&self, h: &Hip) -> Result<Vec<f32>> {
        let mut v = vec![0u8; self.c.vocab * 4];
        h.d2h(&mut v, &self.b.logits)?;
        Ok(v.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect())
    }

    /// base address of block i (uploads it into the staging buffer in stream mode)
    fn block(&self, h: &Hip, i: usize) -> Result<*mut c_void> {
        if let Some(b) = &self.blocks[i] { return Ok(b.ptr); }
        let st = self.staging.as_ref().context("block not resident")?;
        if self.staged.get() != i {
            h.sync()?;
            for &(dst, src, len) in &self.plans[i].copies { h.h2d_ptr(p(st.ptr, dst), &self.g.mmap[src..src + len])?; }
            self.staged.set(i);
        }
        Ok(st.ptr)
    }

    /// KV bytes per key position (all kv heads, K + V)
    pub(crate) fn kv_per_key(&self) -> u64 { (self.c.n_kv * (self.kv.hsk(1) + self.kv.hsv(1))) as u64 }
    fn run(&self, h: &Hip, k: &Kernel, grid: (u32, u32, u32), block: u32, a: &mut Args) -> Result<()> {
        self.launches.set(self.launches.get() + 1);
        h.run(k, grid, block, a)
    }
    fn gemv(&self, h: &Hip, base: *mut c_void, m: &Mat, xq: *mut c_void, xd: *mut c_void, y: *mut c_void, ids: *mut c_void, nslots: usize, xs: usize) -> Result<()> {
        self.launches.set(self.launches.get() + 1);
        let q = m.q.unwrap();
        let ga = GemvArgs { w: p(base, m.off), k: m.k, nrows: m.nrows, expert_stride: m.estride, ids, nslots, x_stride: xs };
        self.ks.gemv_raw(h, q, QKernels::default_cfg(q, m.k), &ga, xq, xd, y)
    }
    /// routed experts (8 slots of b.ids, x stride xs) + shared expert (batch 1) in one launch where possible
    #[allow(clippy::too_many_arguments)]
    fn moe_shared(&self, h: &Hip, base: *mut c_void, m: &Mat, xq: *mut c_void, xd: *mut c_void, y: *mut c_void, xs: usize,
                  ms: &Mat, xqs: *mut c_void, xds: *mut c_void, ys: *mut c_void) -> Result<()> {
        let ga = GemvArgs { w: p(base, m.off), k: m.k, nrows: m.nrows, expert_stride: m.estride, ids: self.b.ids.ptr, nslots: 8, x_stride: xs };
        let n = self.ks.gemv_moe_shared(h, m.q.unwrap(), &ga, xq, xd, y, 0, ms.q.unwrap(), p(base, ms.off), ms.k, ms.nrows, xqs, xds, ys, 1, ms.k, ms.nrows)?;
        self.launches.set(self.launches.get() + n);
        Ok(())
    }
    fn gemv_f32(&self, h: &Hip, base: *mut c_void, m: &Mat, x: *mut c_void, y: *mut c_void) -> Result<()> {
        self.launches.set(self.launches.get() + 1);
        let ga = GemvArgs { w: p(base, m.off), k: m.k, nrows: m.nrows, expert_stride: 0, ids: crate::qk::null(), nslots: 1, x_stride: 0 };
        self.ks.gemv_f32x_raw(h, m.q.unwrap(), &ga, x, y)
    }
    /// greedy argmax of n logits at x (ties -> lower index) -> *tok, *pos += 1
    /// flip: GDN slot parity to toggle with pos (decode step with out-of-place GDN layers), or null
    pub(crate) fn argmax(&self, h: &Hip, x: *mut c_void, n: usize, tok: *mut c_void, pos: *mut c_void, flip: *mut c_void) -> Result<()> {
        self.argmax_map(h, x, n, tok, pos, flip, crate::qk::null())
    }
    /// same, the winning index mapped through map[] (device i32 array; null = identity)
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn argmax_map(&self, h: &Hip, x: *mut c_void, n: usize, tok: *mut c_void, pos: *mut c_void, flip: *mut c_void,
                             map: *mut c_void) -> Result<()> {
        if opt2_off("argmax") {
            if !flip.is_null() || !map.is_null() { bail!("argmax_step cannot flip the GDN slot parity or map ids"); }
            return self.run(h, &self.k.argmax, (1, 1, 1), 1024, &mut Args::new().ptr(x).i32(n as i32).ptr(tok).ptr(pos));
        }
        let g = n.div_ceil(1024).clamp(1, 256) as u32;
        self.run(h, &self.k.argmax_mb, (g, 1, 1), 256, &mut Args::new().ptr(x).i32(n as i32).ptr(tok).ptr(pos)
            .buf(&self.b.amx).ptr(p(self.b.amx.ptr, AMX_CNT_ARGMAX)).ptr(flip).ptr(map))
    }
    /// Opt 2: x += ya (nb rows), RMSNorm with the weights at smalls+nw_off -> hf/hq/hd, router logits (257 per row) ->
    /// logits, routing -> ids (8 per row) / wts (9 per row), in one launch (kernels/model.hip norm_router_*).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn norm_router(&self, h: &Hip, nb: usize, x: *mut c_void, ya: *mut c_void, nw_off: usize, hf: *mut c_void,
                              hq: *mut c_void, hd: *mut c_void, base: *mut c_void, router: &Mat, logits: *mut c_void,
                              ids: *mut c_void, wts: *mut c_void) -> Result<()> {
        let t = match router.q { Some(QType::F32) => "f32", Some(QType::BF16) => "bf16", q => bail!("router type {q:?}") };
        let nw: u32 = std::env::var("XTX_NR_NW").ok().and_then(|v| v.parse().ok()).unwrap_or(8);   // 8 measured faster than 4
        let k = self.k.nr.get(&format!("{t}_b{nb}_w{nw}")).with_context(|| format!("no norm_router kernel for {t} nb {nb} nw {nw}"))?;
        if router.nrows != 257 || router.k != 2048 { bail!("router shape {}x{} (kernel: 257x2048)", router.nrows, router.k); }
        self.run(h, k, ((257u32).div_ceil(2 * nw), 1, 1), nw * 32, &mut Args::new().ptr(x).ptr(ya).ptr(p(self.b.smalls.ptr, nw_off))
            .ptr(hf).ptr(hq).ptr(hd).i64(self.c.eps.to_bits() as i64).ptr(p(base, router.off)).ptr(logits).ptr(ids).ptr(wts)
            .ptr(p(self.b.amx.ptr, AMX_CNT_ROUTER)))
    }
    /// Opt 2: x += sum_k wts[k] * y_k (8 routed rows ya + (t*8+k)*D, shared row ysh + t*D), RMSNorm (smalls+nw_off) ->
    /// hf/hq/hd, and the next GDN layer's ssm_alpha/beta GEMV (`ab` at abase, 64 rows) -> out (64 per row), nb rows, one launch
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn norm9_ab(&self, h: &Hip, nb: usize, x: *mut c_void, ya: *mut c_void, ysh: *mut c_void, wts: *mut c_void, nw_off: usize,
                           hf: *mut c_void, hq: *mut c_void, hd: *mut c_void, abase: *mut c_void, ab: &Mat, out: *mut c_void) -> Result<()> {
        let k = match ab.q { Some(QType::F32) => &self.k.n9ab[0], Some(QType::BF16) => &self.k.n9ab[1], q => bail!("ssm_alpha/beta type {q:?}") };
        if ab.nrows != 64 || ab.k != 2048 { bail!("ssm_alpha/beta shape {}x{} (kernel: 64x2048)", ab.nrows, ab.k); }
        self.run(h, k, (4, nb as u32, 1), 256, &mut Args::new().ptr(x).ptr(ya).ptr(ysh).ptr(wts).ptr(p(self.b.smalls.ptr, nw_off))
            .ptr(hf).ptr(hq).ptr(hd).i64(self.c.eps.to_bits() as i64).ptr(p(abase, ab.off)).ptr(out).ptr(p(self.b.amx.ptr, AMX_CNT_AB)))
    }
    /// the next run layer after position ri if it is a GDN layer and the ab fusion applies (resident weights)
    pub(crate) fn next_gdn(&self, h: &Hip, ri: usize) -> Result<Option<(*mut c_void, &Layer)>> {
        if self.stream || opt2_off("ab") { return Ok(None); }
        match self.run_layers.get(ri + 1) {
            Some(&il) if !self.layers[il].attn => Ok(Some((self.block(h, il)?, &self.layers[il]))),
            _ => Ok(None),
        }
    }
    fn resid_norm(&self, h: &Hip, ya: *mut c_void, wts: *mut c_void, na: i32, nw_off: usize) -> Result<()> {
        let b = &self.b;
        self.run(h, &self.k.resid_norm, (1, 1, 1), 256, &mut Args::new().buf(&b.x).ptr(ya).ptr(wts).i32(na)
            .ptr(p(b.smalls.ptr, nw_off)).buf(&b.hf).buf(&b.hq).buf(&b.hd).i64(self.c.eps.to_bits() as i64))
    }

    /// One decode step for the token in b.tok at position b.pos: logits -> b.logits, argmax -> b.tok, pos += 1.
    /// `dump(name, device ptr, n_f32)` is called at the llama.cpp-named checkpoints (forces a sync) if given.
    pub fn step(&self, h: &Hip, mut dump: Option<&mut dyn FnMut(&str, *mut c_void, usize) -> Result<()>>) -> Result<()> {
        let (b, c) = (&self.b, &self.c);
        let nl = c.n_layer;
        let dumping = dump.is_some();
        let mut d = |name: String, ptr: *mut c_void, n: usize| -> Result<()> { if let Some(f) = dump.as_mut() { f(&name, ptr, n) } else { Ok(()) } };
        let base = self.block(h, nl + 1)?;
        prof::seg(h, "decode step");
        let _ph = prof::phase("decode");
        let _o = prof::op(|| Op::new("embed"));
        self.run(h, &self.k.embed, (1, 1, 1), 64, &mut Args::new().ptr(p(base, self.embd.off)).buf(&b.tok).buf(&b.x))?;
        d("model.input_embed".into(), b.x.ptr, 2048)?;
        let _o = prof::op(|| Op::new("norm"));
        self.resid_norm(h, crate::qk::null(), crate::qk::null(), 0, self.norm_attn[self.run_layers[0]])?;
        let null = crate::qk::null();
        let fbits = |v: f32| v.to_bits() as i64;
        let mut ab_done = false;   // ssm_alpha/beta of this layer already computed by the previous layer's norm9_ab
        // Opt 3: GDN layers out of place with gdn_bw (B = 1), slot parity toggled by argmax_mb (XTX_OPT3_OFF=dec: gdn_step)
        let dec_bw = !opt2_off("argmax") && !opt3_off("dec");
        let _nt = NtOn::new(&self.ks.nt);
        for (ri, &il) in self.run_layers.iter().enumerate() {
            let ly = &self.layers[il];
            let base = self.block(h, il)?;
            let _l = prof::layer(il as i32, if ly.attn { "attn" } else { "gdn" });
            d(format!("attn_norm-{il}"), b.hf.ptr, 2048)?;
            self.pf_join(h, ri)?;
            if ly.attn {
                let _o = prof::op(|| wop("attn_qkv", &ly.qkv, 1));
                let _nr = NtRole::new(&self.ks.ntrole, "wproj");
                self.gemv(h, base, &ly.qkv, b.hq.ptr, b.hd.ptr, b.proj.ptr, null, 1, 0)?;
                self.pf_fork(h, ri)?;
                d(format!("Qcur_full-{il}"), b.proj.ptr, 8192)?;
                let (kcl, vcl) = self.kv_layer(ly.kv_idx);
                let theta_scale = c.rope_base.powf(-2.0 / c.n_rot as f32);
                let _o = prof::op(|| Op::new("attn_prep"));
                if self.kv == KvFmt::default() {
                    self.run(h, &self.k.attn_prep, (18, 1, 1), 256, &mut Args::new().buf(&b.proj).ptr(p(base, ly.qn)).ptr(p(base, ly.kn))
                        .ptr(kcl).ptr(vcl).buf(&b.pos).i32(self.ctx as i32).buf(&b.qrot).buf(&b.q16)
                        .i64(fb(1.0 / (c.hd as f32).sqrt())).i64(fbits(c.eps)).i64(fbits(theta_scale)).i32(c.n_rot as i32))?;
                    d(format!("Qcur-{il}"), b.qrot.ptr, 4096)?;
                } else {
                    self.launches.set(self.launches.get() + 1);
                    self.pk.prep(h, self.kv, b.proj.ptr, 9216, p(base, ly.qn), p(base, ly.kn), kcl, vcl, b.pos.ptr, self.ctx, 1, b.q16.ptr,
                                 1.0 / (c.hd as f32).sqrt(), c.eps, theta_scale, c.n_rot)?;
                }
                self.launches.set(self.launches.get() + 2);
                let _o = prof::op(|| Op::new("attn").kv(self.kv_per_key(), 1, ATT_FPK, b.pos.ptr));
                self.pk.fdq(h, self.kv, b.q16.ptr, kcl, vcl, self.ctx, 1, b.pos.ptr, self.nsplit, b.po.ptr, b.pml.ptr)?;
                let _o = prof::op(|| Op::new("attn_merge"));
                h.run(&self.pk.merge, (16, 1, 1), 256, &mut Args::new().buf(&b.po).buf(&b.pml).i32(self.nsplit as i32).i32(1).buf(&b.pos)
                    .buf(&b.proj).i32(0).buf(&b.of).ptr(crate::qk::null()).buf(&b.oq).buf(&b.od).i32(self.kv.vrot as i32))?;
                d(format!("attn_gated-{il}"), b.of.ptr, 4096)?;
                let _o = prof::op(|| wop("attn_out", &ly.wo, 1));
                let _nr = NtRole::new(&self.ks.ntrole, "wout");
                self.gemv(h, base, &ly.wo, b.oq.ptr, b.od.ptr, b.y.ptr, null, 1, 0)?;
                d(format!("attn_output-{il}"), b.y.ptr, 2048)?;
            } else {
                let _o = prof::op(|| wop("gdn_qkvz", &ly.qkvz, 1));
                let _nr = NtRole::new(&self.ks.ntrole, "wproj");
                self.gemv(h, base, &ly.qkvz, b.hq.ptr, b.hd.ptr, b.proj.ptr, null, 1, 0)?;
                self.pf_fork(h, ri)?;
                let _o = prof::op(|| wop("gdn_ab", &ly.ab, 1));
                if !ab_done { self.gemv_f32(h, base, &ly.ab, b.hf.ptr, b.ab.ptr)?; }
                d(format!("linear_attn_qkv_mixed-{il}"), b.proj.ptr, 8192)?;
                d(format!("z-{il}"), p(b.proj.ptr, 8192 * 4), 4096)?;
                let gi = ly.gdn_idx;
                let args = Args::new().buf(&b.proj).buf(&b.ab).ptr(p(base, ly.convw))
                    .ptr(p(base, ly.dt)).ptr(p(base, ly.ssm_a)).ptr(p(base, ly.ssm_norm))
                    .ptr(p(b.conv.ptr, gi * sz(RING * 8192))).ptr(p(b.state.ptr, gi * sz(2 * GSTATE))).buf(&b.par).i64(GSTATE as i64).buf(&b.pos);
                let _o = prof::op(|| Op::new("gdn").bytes(GDN_STATE_BYTES));
                if dec_bw {
                    // Opt 3: out-of-place (slot par -> 1-par, parity toggled by the final argmax), bit-identical values
                    self.run(h, &self.k.gdn_bw, (32, 1, 1), 1024, &mut args.i32(1).buf(&b.of).buf(&b.oq).buf(&b.od).ptr(null).i64(fbits(c.eps)).i32(0))?;
                } else {
                    self.run(h, &self.k.gdn, (32, 1, 1), 256, &mut args.buf(&b.of).buf(&b.oq).buf(&b.od).i64(fbits(c.eps)))?;
                }
                d(format!("gdn_gated_out-{il}"), b.of.ptr, 4096)?;
                let _o = prof::op(|| wop("gdn_out", &ly.ssm_out, 1));
                let _nr = NtRole::new(&self.ks.ntrole, "wout");
                self.gemv(h, base, &ly.ssm_out, b.oq.ptr, b.od.ptr, b.y.ptr, null, 1, 0)?;
                d(format!("linear_attn_out-{il}"), b.y.ptr, 2048)?;
            }
            // residual + post-attention norm; MoE: router (+ shared gate row) -> top-8 -> gate/up (8 slots + shared) ->
            // swiglu -> down -> combine
            let _o = prof::op(|| wop("router", &ly.router, 1).lt("moe"));
            if opt2_off("router") {
                self.resid_norm(h, b.y.ptr, null, 1, self.norm_post[il])?;
                self.gemv_f32(h, base, &ly.router, b.hf.ptr, b.router.ptr)?;
                self.run(h, &self.k.route, (1, 1, 1), 32, &mut Args::new().buf(&b.router).buf(&b.ids).buf(&b.wts))?;
            } else {
                self.norm_router(h, 1, b.x.ptr, b.y.ptr, self.norm_post[il], b.hf.ptr, b.hq.ptr, b.hd.ptr, base, &ly.router,
                                 b.router.ptr, b.ids.ptr, b.wts.ptr)?;
            }
            d(format!("attn_residual-{il}"), b.x.ptr, 2048)?;
            d(format!("attn_post_norm-{il}"), b.hf.ptr, 2048)?;
            d(format!("ffn_moe_logits-{il}"), b.router.ptr, 256)?;
            d(format!("ffn_moe_topk-{il}"), b.ids.ptr, 8)?;
            d(format!("ffn_moe_weights_norm-{il}"), b.wts.ptr, 8)?;
            d(format!("shared_expert_gate_sigmoid-{il}"), p(b.wts.ptr, 32), 1)?;
            // Opt 9: swiglu + q8 as the epilogue of the gate/up launch (not while dumping: moe_act also writes the f32 af)
            let _o = prof::op(|| eop("moe_gate_up", &ly.gu, b.ids.ptr, 8, Some(&ly.gu_sh), 1));
            let _nr = NtRole::new(&self.ks.ntrole, "wexp");
            let fused = if dumping || opt9_off("act") { None } else {
                let ga = GemvArgs { w: p(base, ly.gu.off), k: ly.gu.k, nrows: ly.gu.nrows, expert_stride: ly.gu.estride, ids: b.ids.ptr, nslots: 8, x_stride: 0 };
                let ms = &ly.gu_sh;
                self.ks.gemv_moe_shared_act(h, ly.gu.q.unwrap(), &ga, b.hq.ptr, b.hd.ptr, b.gu.ptr, 0, ms.q.unwrap(), p(base, ms.off), ms.k,
                    ms.nrows, b.hq.ptr, b.hd.ptr, b.gus.ptr, 1, ms.k, ms.nrows, b.aq.ptr, b.ad.ptr, p(b.aq.ptr, 8 * 512),
                    p(b.ad.ptr, 8 * 16 * 4), p(b.amx.ptr, AMX_CNT_ACT))?
            };
            if let Some(n) = fused { self.launches.set(self.launches.get() + n); } else {
                self.moe_shared(h, base, &ly.gu, b.hq.ptr, b.hd.ptr, b.gu.ptr, 0, &ly.gu_sh, b.hq.ptr, b.hd.ptr, b.gus.ptr)?;
                let _o = prof::op(|| Op::new("moe_act").lt("moe"));
                self.run(h, &self.k.act, (9, 2, 1), 256, &mut Args::new().buf(&b.gu).buf(&b.gus).buf(&b.aq).buf(&b.ad)
                    .ptr(if dumping { b.af.ptr } else { null }))?;
            }
            d(format!("ffn_moe_swiglu-{il}"), b.af.ptr, 8 * 512)?;
            let _o = prof::op(|| eop("moe_down", &ly.down, b.ids.ptr, 8, Some(&ly.down_sh), 1));
            let _nr = NtRole::new(&self.ks.ntrole, "wexp");
            self.moe_shared(h, base, &ly.down, b.aq.ptr, b.ad.ptr, b.y.ptr, 512, &ly.down_sh, p(b.aq.ptr, 8 * 512), p(b.ad.ptr, 8 * 16 * 4), p(b.y.ptr, 8 * 2048 * 4))?;
            d(format!("ffn_moe_down-{il}"), b.y.ptr, 8 * 2048)?;
            let next = if ri + 1 < self.run_layers.len() { self.norm_attn[self.run_layers[ri + 1]] } else { self.norm_out };
            ab_done = false;
            let _o = prof::op(|| Op::new("combine_norm").lt("moe"));
            if let Some((nbase, nly)) = self.next_gdn(h, ri)? {
                let _o = prof::op(|| wop("combine_norm_ab", &nly.ab, 1).lt("moe"));
                self.norm9_ab(h, 1, b.x.ptr, b.y.ptr, p(b.y.ptr, 8 * 2048 * 4), b.wts.ptr, next, b.hf.ptr, b.hq.ptr, b.hd.ptr, nbase, &nly.ab, b.ab.ptr)?;
                ab_done = true;
            } else {
                self.resid_norm(h, b.y.ptr, b.wts.ptr, 9, next)?;
            }
            d(format!("l_out-{il}"), b.x.ptr, 2048)?;
        }
        d("result_norm".into(), b.hf.ptr, 2048)?;
        let base = self.block(h, nl)?;
        let _ph = prof::phase("lm-head");
        let _o = prof::op(|| wop("lm_head", &self.head, 1).lt("head"));
        let _nr = NtRole::new(&self.ks.ntrole, "head");
        self.gemv(h, base, &self.head, b.hq.ptr, b.hd.ptr, b.logits.ptr, null, 1, 0)?;
        let _o = prof::op(|| Op::new("argmax").lt("head"));
        self.argmax(h, b.logits.ptr, c.vocab, b.tok.ptr, b.pos.ptr, if dec_bw && self.n_gdn > 0 { b.par.ptr } else { crate::qk::null() })?;
        Ok(())
    }

    /// K and V cache base addresses of KV layer i (incl. the MTP layer at index n_attn)
    pub(crate) fn kv_layer(&self, i: usize) -> (*mut c_void, *mut c_void) {
        (p(self.b.kc.ptr, i * self.c.n_kv * self.kv.hsk(self.ctx)), p(self.b.vc.ptr, i * self.c.n_kv * self.kv.hsv(self.ctx)))
    }
    /// device regions holding the KV of positions [0, pos) of every KV layer (incl. MTP) and kv head: (address, bytes).
    /// Values in 16-key tiles (contiguous per head), q8_0 scales K [key][8], V [dim/32][key]. Used by the host prompt cache.
    pub fn kv_regions(&self, pos: usize) -> Vec<(*mut c_void, usize)> {
        let nl = self.n_attn + self.mtp.is_some() as usize;
        let tiles = pos.div_ceil(16) * 16;
        let mut v = vec![];
        for l in 0..nl {
            let (kl, vl) = self.kv_layer(l);
            for kv in 0..self.c.n_kv {
                let kh = p(kl, kv * self.kv.hsk(self.ctx));
                let vh = p(vl, kv * self.kv.hsv(self.ctx));
                if self.kv.kq8 { v.push((kh, tiles * 256)); v.push((p(kh, self.ctx * 256), tiles * 16)); } else { v.push((kh, tiles * 512)); }
                if self.kv.vq8 {
                    v.push((vh, tiles * 256));
                    for blk in 0..8 { v.push((p(vh, self.ctx * 256 + blk * self.ctx * 2), tiles * 2)); }
                } else { v.push((vh, tiles * 512)); }
            }
        }
        v
    }
    pub fn pos(&self, h: &Hip) -> Result<usize> { h.sync()?; Ok(self.read_i32(h, "pos")? as usize) }

    /// Opt 5: the vocabulary of the MTP draft steps (verification always uses the full head, so outputs never change).
    /// n = 0 (or >= vocab): full head. ids = None: the first n LM-head rows (pre-Opt-5 `--draft-vocab`, no copy).
    /// ids = Some(ranked ids, e.g. a --draft-vocab-file): the head rows of the first n distinct ids < vocab (topped up
    /// with the lowest unused ids if the list is shorter) are gathered into a compact matrix of the same quantisation
    /// (copied from the GGUF mapping, n x 1680 bytes for Q6_K) and the draft argmax is mapped back to token ids.
    /// full_steps: draft steps 0..full_steps still use the full head (hybrid). Call before capturing round graphs.
    /// Returns the device bytes of the compact head.
    pub fn set_draft_vocab(&self, h: &Hip, n: usize, ids: Option<&[u32]>, full_steps: usize) -> Result<usize> {
        h.sync()?;
        if let Some(d) = self.dhead.borrow_mut().take() { h.free(d.w)?; h.free(d.map)?; }
        self.draft_full_steps.set(full_steps);
        self.draft_vocab.set(0);
        let v = self.c.vocab;
        if n == 0 || n >= v { return Ok(0); }
        let Some(ids) = ids else { self.draft_vocab.set(n); return Ok(0) };
        let mut seen = vec![false; v];
        let mut sel: Vec<i32> = Vec::with_capacity(n);
        for &i in ids.iter().chain(&(0..v as u32).collect::<Vec<u32>>()) {
            let i = i as usize;
            if i < v && !seen[i] { seen[i] = true; sel.push(i as i32); if sel.len() == n { break; } }
        }
        let t = self.g.tensor("output.weight")?;
        let (be, bb) = self.head.q.context("head type")?.block();
        let rb = self.head.k / be * bb;
        let src = &self.g.mmap[self.g.data_start + t.offset as usize..];
        let mut buf = Vec::with_capacity(n * rb);
        for &i in &sel { let i = i as usize; buf.extend_from_slice(&src[i * rb..(i + 1) * rb]); }
        let w = h.alloc(buf.len())?;
        h.h2d(&w, &buf)?;
        let map = h.alloc(n * 4)?;
        h.h2d(&map, &sel.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>())?;
        let mat = Mat { off: 0, q: self.head.q, k: self.head.k, nrows: n, estride: 0 };
        *self.dhead.borrow_mut() = Some(DraftHead { w, map, mat, n });
        Ok(buf.len() + n * 4)
    }
    /// Opt 6: replace the ids of the compact draft head in place (same buffers, so captured round graphs stay valid and
    /// VRAM does not change): upload the new map (ids, any order; exactly the head's N) and gather the rows from the
    /// resident full LM head on the device. Synchronises before (the head must not be in use) and after.
    pub fn regather_draft(&self, h: &Hip, ids: &[i32]) -> Result<()> {
        let dh = self.dhead.borrow();
        let dh = dh.as_ref().context("no compact draft head (set_draft_vocab with an id list first)")?;
        if ids.len() != dh.n { bail!("regather_draft: {} ids for a head of {} rows", ids.len(), dh.n); }
        if ids.iter().any(|&i| i < 0 || i as usize >= self.c.vocab) { bail!("regather_draft: id out of range"); }
        let (be, bb) = self.head.q.context("head type")?.block();
        let rb = self.head.k / be * bb;
        if rb % 4 != 0 { bail!("head row of {rb} bytes is not a multiple of 4"); }
        h.sync()?;
        h.h2d(&dh.map, &ids.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>())?;
        let base = self.block(h, self.c.n_layer)?;
        self.run(h, &self.k.gather, (dh.n as u32, 1, 1), 128, &mut Args::new().ptr(p(base, self.head.off)).buf(&dh.w).buf(&dh.map).i32((rb / 4) as i32))?;
        h.sync()
    }
    /// exchange the whole draft-vocabulary configuration (benchmarks keep one per variant: the captured round graphs of
    /// a variant reference its own compact head, which therefore stays allocated while swapped out)
    pub(crate) fn swap_draft(&self, c: DraftCfg) -> DraftCfg {
        DraftCfg { first_n: self.draft_vocab.replace(c.first_n), head: self.dhead.replace(c.head), full_steps: self.draft_full_steps.replace(c.full_steps) }
    }
    /// --draft-vocab N [--draft-vocab-file F] [--draft-full-steps K] (generate, depth-bench, spec-check, serve)
    pub fn draft_vocab_args(&self, h: &Hip, a: &[String]) -> Result<()> {
        let n: usize = crate::opt(a, "--draft-vocab").map(|v| v.parse()).transpose()?.unwrap_or(0);
        let k: usize = crate::opt(a, "--draft-full-steps").map(|v| v.parse()).transpose()?.unwrap_or(0);
        let ids = crate::opt(a, "--draft-vocab-file").map(crate::dvocab::load_ids).transpose()?;
        let bytes = self.set_draft_vocab(h, n, ids.as_deref(), k)?;
        if n > 0 {
            println!("draft vocabulary: {} {n} ids{}, compact head {:.1} MB, full head in draft steps < {k}",
                     if ids.is_some() { "top" } else { "first" }, if ids.is_some() { " of the ranked file" } else { "" }, bytes as f64 / 1e6);
        }
        Ok(())
    }
    pub fn set_pos(&self, h: &Hip, pos: usize) -> Result<()> { h.sync()?; h.h2d(&self.b.pos, &(pos as i32).to_le_bytes()) }
    /// copy of the recurrent state (GDN conv ring + delta-rule state) and the position; the KV cache before the
    /// position is left untouched by later tokens, so restoring this rewinds the sequence to that position
    pub fn snapshot(&self, h: &Hip) -> Result<(DevBuf, DevBuf, usize)> {
        let c = h.alloc(self.b.conv.bytes)?; let s = h.alloc(self.n_gdn.max(1) * sz(GSTATE))?;
        self.snapshot_into(h, &c, &s)?;
        Ok((c, s, self.pos(h)?))
    }
    /// copy the conv rings and the current slot of every GDN state into (c, s) (s: n_gdn x GSTATE floats)
    pub fn snapshot_into(&self, h: &Hip, c: &DevBuf, s: &DevBuf) -> Result<()> {
        h.sync()?;
        let par = self.read_par(h)? as usize;
        h.d2d(c, &self.b.conv, c.bytes)?;
        for l in 0..self.n_gdn { h.d2d_raw(p(s.ptr, l * sz(GSTATE)), p(self.b.state.ptr, (2 * l + par) * sz(GSTATE)), sz(GSTATE))?; }
        Ok(())
    }
    pub fn read_par(&self, h: &Hip) -> Result<i32> { let mut v = [0u8; 4]; h.d2h(&mut v, &self.b.par)?; Ok(i32::from_le_bytes(v)) }
    pub fn restore(&self, h: &Hip, snap: &(DevBuf, DevBuf, usize)) -> Result<()> {
        self.restore_from(h, &snap.0, &snap.1)?;
        self.set_pos(h, snap.2)
    }
    /// restore the conv rings and GDN states into slot 0 (par = 0)
    pub fn restore_from(&self, h: &Hip, c: &DevBuf, s: &DevBuf) -> Result<()> {
        h.sync()?;
        h.d2d(&self.b.conv, c, c.bytes)?;
        for l in 0..self.n_gdn { h.d2d_raw(p(self.b.state.ptr, 2 * l * sz(GSTATE)), p(s.ptr, l * sz(GSTATE)), sz(GSTATE))?; }
        h.h2d(&self.b.par, &0i32.to_le_bytes())
    }

    /// Prefill `toks` at the current position in ubatches of up to `self.ub` tokens, then compute the logits of the
    /// last token (b.logits), its argmax (b.tok) and advance pos past the prompt, like a decode step would.
    /// `dump(name, ptr, n)`: called for the last token's row at llama.cpp-named checkpoints (forces a sync).
    pub fn prefill(&self, h: &Hip, toks: &[i32], mut dump: Option<&mut dyn FnMut(&str, *mut c_void, usize) -> Result<()>>) -> Result<()> {
        let pb = self.pb.as_ref().context("model built without prefill buffers (ub = 0)")?;
        if toks.is_empty() { bail!("empty prompt"); }
        let mut pos0 = self.pos(h)?;
        if pos0 + toks.len() > self.ctx { bail!("prompt of {} tokens at position {pos0} exceeds ctx {}", toks.len(), self.ctx); }
        let (b, c, pk) = (&self.b, &self.c, &self.pk);
        let null = crate::qk::null();
        let nl = c.n_layer;
        let theta_scale = c.rope_base.powf(-2.0 / c.n_rot as f32);
        // XTX_DUMP_POS=P (debug): dump the row of the token at absolute position P (in whichever chunk holds it)
        let dump_pos: Option<usize> = if dump.is_some() { std::env::var("XTX_DUMP_POS").ok().and_then(|v| v.parse().ok()) } else { None };
        let _ph = prof::phase("prefill");
        for chunk in toks.chunks(self.ub) {
            let u = chunk.len();
            let last = chunk.as_ptr() == toks.chunks(self.ub).last().unwrap().as_ptr();
            let row = match dump_pos { Some(dp) => if dp >= pos0 && dp < pos0 + u { Some(dp - pos0) } else { None }, None => if last { Some(u - 1) } else { None } };
            let mut d = |name: String, ptr: *mut c_void, row_len: usize| -> Result<()> {
                match (dump.as_mut(), row) { (Some(f), Some(r)) => f(&name, p(ptr, r * row_len * 4), row_len), _ => Ok(()) }
            };
            h.sync()?;
            h.h2d(&pb.tok, &chunk.iter().flat_map(|t| t.to_le_bytes()).collect::<Vec<u8>>())?;
            if prof::on() { prof::seg(h, &format!("prefill ub {} d{}", u, prof::depth_bucket(pos0))); }
            let bm = if u >= 512 { 128 } else { 64 };
            let gemm = |base: *mut c_void, m: &Mat, x: &DevBuf, y: &DevBuf| -> Result<()> {
                self.launches.set(self.launches.get() + 1);
                pk.gemm(h, m.q.unwrap(), p(base, m.off), 0, m.k, m.nrows, x.ptr, m.k, null, y.ptr, m.nrows, u, null, null, 0, bm)
            };
            let gemmf = |base: *mut c_void, m: &Mat, y: &DevBuf| -> Result<()> {
                self.launches.set(self.launches.get() + 1);
                pk.gemmf(h, m.q.unwrap(), p(base, m.off), m.k, m.nrows, pb.hf.ptr, 2048, y.ptr, m.nrows, u)
            };
            let rn = |ya: *mut c_void, yd: bool, nw: usize| -> Result<()> {
                self.run(h, &pk.rn_b, (u as u32, 1, 1), 256, &mut Args::new().buf(&pb.x).ptr(ya)
                    .ptr(if yd { pb.yd.ptr } else { null }).ptr(if yd { pb.pos_of.ptr } else { null }).ptr(if yd { pb.wts.ptr } else { null })
                    .ptr(if yd { pb.ysh.ptr } else { null }).ptr(p(b.smalls.ptr, nw)).buf(&pb.hf).buf(&pb.h16).i64(fb(c.eps)))
            };
            let base = self.block(h, nl + 1)?;
            let ek = if self.g.tensor("token_embd.weight")?.qtype == QType::Q6K { &pk.embed_q6 } else { &pk.embed_q8 };
            let _o = prof::op(|| Op::new("embed").tok(u));
            self.run(h, ek, (u as u32, 1, 1), 64, &mut Args::new().ptr(p(base, self.embd.off)).buf(&pb.tok).buf(&pb.x))?;
            d("model.input_embed".into(), pb.x.ptr, 2048)?;
            let _o = prof::op(|| Op::new("norm").tok(u));
            rn(null, false, self.norm_attn[self.first_layer])?;
            for (ri, &il) in self.run_layers.iter().enumerate() {
                let ly = &self.layers[il];
                let base = self.block(h, il)?;
                let _l = prof::layer(il as i32, if ly.attn { "attn" } else { "gdn" });
                d(format!("attn_norm-{il}"), pb.hf.ptr, 2048)?;
                if ly.attn {
                    let _o = prof::op(|| wop("attn_qkv", &ly.qkv, u));
                    let _nr = NtRole::new(&self.ks.ntrole, "wproj");
                    gemm(base, &ly.qkv, &pb.h16, &pb.proj)?;
                    let (kcl, vcl) = self.kv_layer(ly.kv_idx);
                    self.launches.set(self.launches.get() + 4);
                    let _o = prof::op(|| Op::new("attn_prep").tok(u));
                    pk.prep(h, self.kv, pb.proj.ptr, 9216, p(base, ly.qn), p(base, ly.kn), kcl, vcl, b.pos.ptr, self.ctx, u, pb.q16.ptr,
                            1.0 / (c.hd as f32).sqrt(), c.eps, theta_scale, c.n_rot)?;
                    let _o = prof::op(|| Op::new("attn").kv(self.kv_per_key(), u, ATT_FPK, b.pos.ptr));
                    match &self.pscr {
                        Some((ks, vs, po2, pml2)) => {
                            let n = pk.fattn_q8(h, self.kv, pb.q16.ptr, kcl, vcl, self.ctx, u, b.pos.ptr, pos0 + u, pb.po.ptr, pb.pml.ptr, ks.ptr, vs.ptr, PCHUNK.min(self.ctx),
                                                po2.ptr, pml2.ptr)?;
                            self.launches.set(self.launches.get() + n - 1);
                        }
                        None => pk.fattn(h, self.kv, pb.q16.ptr, kcl, vcl, self.ctx, u, b.pos.ptr, 1, pb.po.ptr, pb.pml.ptr)?,
                    }
                    let _o = prof::op(|| Op::new("attn_merge").tok(u));
                    h.run(&pk.merge, (16, u as u32, 1), 256, &mut Args::new().buf(&pb.po).buf(&pb.pml).i32(1).i32(u as i32).buf(&b.pos)
                        .buf(&pb.proj).i32(9216).ptr(null).buf(&pb.o16).ptr(null).ptr(null).i32(self.kv.vrot as i32))?;
                    let _o = prof::op(|| wop("attn_out", &ly.wo, u));
                    let _nr = NtRole::new(&self.ks.ntrole, "wout");
                    gemm(base, &ly.wo, &pb.o16, &pb.y)?;
                    d(format!("attn_output-{il}"), pb.y.ptr, 2048)?;
                } else {
                    let _o = prof::op(|| wop("gdn_qkvz", &ly.qkvz, u));
                    let _nr = NtRole::new(&self.ks.ntrole, "wproj");
                    gemm(base, &ly.qkvz, &pb.h16, &pb.proj)?;
                    let _o = prof::op(|| wop("gdn_ab", &ly.ab, u));
                    gemmf(base, &ly.ab, &pb.ab)?;
                    let gi = ly.gdn_idx;
                    let ring = p(b.conv.ptr, gi * sz(RING * 8192));
                    // conv + L2 norm + gates (reads the ring), then store the last inputs into the ring
                    let _o = prof::op(|| Op::new("gdn_pre").tok(u));
                    self.run(h, &pk.gpre, (u as u32, 1, 1), 640, &mut Args::new().buf(&pb.proj).i32(12288).ptr(ring).ptr(p(base, ly.convw))
                        .buf(&b.pos).buf(&pb.ab).i32(64).ptr(p(base, ly.dt)).ptr(p(base, ly.ssm_a)).buf(&pb.qn).buf(&pb.kn).buf(&pb.kq)
                        .buf(&pb.conv).buf(&pb.eg).buf(&pb.beta).i64(fb(c.eps)))?;
                    let _o = prof::op(|| Op::new("gdn_ring").tok(u));
                    self.run(h, &pk.ring, (32, 1, 1), 256, &mut Args::new().buf(&pb.proj).i32(12288).ptr(ring).buf(&b.pos).i32(u as i32))?;
                    let _o = prof::op(|| Op::new("gdn").bytes(GDN_STATE_BYTES).tok(u).flops(4.0 * (32 * 128 * 128 * u) as f64));
                    self.run(h, if u >= pk.gdn_chunk_min { &pk.gscan_c } else { &pk.gscan }, (32, 4, 1), 256, &mut Args::new().buf(&pb.qn).buf(&pb.kn).buf(&pb.kq).buf(&pb.conv).buf(&pb.eg)
                        .buf(&pb.beta).ptr(p(b.state.ptr, gi * sz(2 * GSTATE))).buf(&b.par).i64(GSTATE as i64).i32(u as i32).buf(&pb.o))?;
                    let _o = prof::op(|| Op::new("gdn_norm").tok(u));
                    self.run(h, &pk.gout, ((u * 32).div_ceil(8) as u32, 1, 1), 256, &mut Args::new().buf(&pb.o).buf(&pb.proj).i32(12288)
                        .ptr(p(base, ly.ssm_norm)).buf(&pb.o16).i64(fb(c.eps)).i32(u as i32))?;
                    let _o = prof::op(|| wop("gdn_out", &ly.ssm_out, u));
                    let _nr = NtRole::new(&self.ks.ntrole, "wout");
                    gemm(base, &ly.ssm_out, &pb.o16, &pb.y)?;
                    d(format!("linear_attn_out-{il}"), pb.y.ptr, 2048)?;
                }
                let _o = prof::op(|| Op::new("resid_norm").tok(u));
                rn(pb.y.ptr, false, self.norm_post[il])?;
                d(format!("attn_residual-{il}"), pb.x.ptr, 2048)?;
                // MoE: router -> top-8 -> group the (token, slot) pairs by expert -> grouped gate/up GEMM -> swiglu ->
                // grouped down GEMM; shared expert dense; weighted combine + residual + next norm in rn_b
                let _o = prof::op(|| wop("router", &ly.router, u).lt("moe"));
                gemmf(base, &ly.router, &pb.rl)?;
                let _o = prof::op(|| Op::new("moe_route").lt("moe").tok(u));
                self.run(h, &pk.route, (u.div_ceil(8) as u32, 1, 1), 256, &mut Args::new().buf(&pb.rl).i32(257).buf(&pb.ids).buf(&pb.wts).i32(u as i32))?;
                route_dump(h, 1, il, pb.ids.ptr, u)?;
                let np = (u * 8) as i32;
                self.run(h, &pk.count, ((u * 8).div_ceil(256) as u32, 1, 1), 256, &mut Args::new().buf(&pb.ids).i32(np).buf(&pb.counts))?;
                self.run(h, &pk.scan, (1, 1, 1), 256, &mut Args::new().buf(&pb.counts).buf(&pb.cursor).buf(&pb.tiles).buf(&pb.ntiles).i32(64))?;
                self.run(h, &pk.scatter, ((u * 8).div_ceil(256) as u32, 1, 1), 256, &mut Args::new().buf(&pb.ids).i32(np).buf(&pb.cursor)
                    .buf(&pb.sorted).buf(&pb.pos_of))?;
                let max_tiles = (u * 8).div_ceil(64) + 256;
                self.launches.set(self.launches.get() + 2);
                let _o = prof::op(|| Op::new("moe_gate_up").lt("moe").q(qname(&ly.gu)).cursor(ly.gu.estride as u64, pb.cursor.ptr).tok(u)
                    .flops(2.0 * (u * 8 * ly.gu.nrows * ly.gu.k) as f64));
                pk.gemm(h, ly.gu.q.unwrap(), p(base, ly.gu.off), ly.gu.estride, ly.gu.k, ly.gu.nrows, pb.h16.ptr, 2048, pb.sorted.ptr,
                        pb.gu.ptr, 1024, u * 8, pb.tiles.ptr, pb.ntiles.ptr, max_tiles, 64)?;
                let _o = prof::op(|| wop("shexp_gate_up", &ly.gu_sh, u).lt("shexp"));
                gemm(base, &ly.gu_sh, &pb.h16, &pb.gsh)?;
                let _o = prof::op(|| Op::new("moe_act").lt("moe").tok(u));
                self.run(h, &pk.swiglu, ((u * 8) as u32, 2, 1), 256, &mut Args::new().buf(&pb.gu).buf(&pb.a16))?;
                let _o = prof::op(|| Op::new("shexp_act").lt("shexp").tok(u));
                self.run(h, &pk.swiglu, (u as u32, 2, 1), 256, &mut Args::new().buf(&pb.gsh).buf(&pb.ash16))?;
                let _o = prof::op(|| Op::new("moe_down").lt("moe").q(qname(&ly.down)).cursor(ly.down.estride as u64, pb.cursor.ptr).tok(u)
                    .flops(2.0 * (u * 8 * ly.down.nrows * ly.down.k) as f64));
                pk.gemm(h, ly.down.q.unwrap(), p(base, ly.down.off), ly.down.estride, ly.down.k, ly.down.nrows, pb.a16.ptr, 512, null,
                        pb.yd.ptr, 2048, u * 8, pb.tiles.ptr, pb.ntiles.ptr, max_tiles, 64)?;
                let _o = prof::op(|| wop("shexp_down", &ly.down_sh, u).lt("shexp"));
                gemm(base, &ly.down_sh, &pb.ash16, &pb.ysh)?;
                let next = if ri + 1 < self.run_layers.len() { self.norm_attn[self.run_layers[ri + 1]] } else { self.norm_out };
                let _o = prof::op(|| Op::new("combine_norm").lt("moe").tok(u));
                rn(null, true, next)?;
                d(format!("l_out-{il}"), pb.x.ptr, 2048)?;
            }
            if self.mtp.is_some() && self.sb.is_some() { self.mtp_prefill_chunk(h, u)?; }
            pos0 += u;
            // positions: the batch kernels read pos0 from b.pos
            let _o = prof::op(|| Op::new("copy_row"));
            self.run(h, &pk.copy_row, (1, 1, 1), 256, &mut Args::new().ptr(p(pb.x.ptr, (u - 1) * 2048 * 4)).buf(&b.x).i32(2048)
                .buf(&b.pos).i32(pos0 as i32))?;
        }
        // last token: final norm, LM head, argmax (argmax_step advances pos by one, so step back first)
        self.set_pos(h, pos0 - 1)?;
        let _ph = prof::phase("lm-head");
        let _o = prof::op(|| Op::new("norm").lt("head"));
        self.resid_norm(h, null, null, 0, self.norm_out)?;
        let base = self.block(h, nl)?;
        let _o = prof::op(|| wop("lm_head", &self.head, 1).lt("head"));
        let _nr = NtRole::new(&self.ks.ntrole, "head");
        self.gemv(h, base, &self.head, b.hq.ptr, b.hd.ptr, b.logits.ptr, null, 1, 0)?;
        let _o = prof::op(|| Op::new("argmax").lt("head"));
        self.argmax(h, b.logits.ptr, c.vocab, b.tok.ptr, b.pos.ptr, crate::qk::null())?;
        Ok(())
    }
}

/// Anomaly 5: turns the non-temporal GEMV switch (QKernels::nt, effective only with XTX_NT=1) on for the main model's
/// layers and LM head of a decode step / verify; off again when dropped (MTP drafts and ingest keep cached loads)
pub(crate) struct NtOn<'a>(&'a std::cell::Cell<bool>);
impl<'a> NtOn<'a> { pub fn new(c: &'a std::cell::Cell<bool>) -> Self { c.set(true); Self(c) } }
impl Drop for NtOn<'_> { fn drop(&mut self) { self.0.set(false); } }

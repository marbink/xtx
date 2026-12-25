//! Speculative decoding of Muse-Glimmer: the verify batch (`record_verify`: the decode step for 2 to 16 tokens), the round
//! driver of the server and of `generate --draft`, and the speculative traits of core::engine for the dense model.
//! The drafts come from the DFlash2 drafter (dflash.rs) or from the text (`Lookup`: the tokens that followed the same words
//! before, core::spec::ngdraft), whichever gives more expected tokens per ms. A verify batch
//! of 3 tokens or less is bit-exact equal to the decode steps of the same tokens (the GEMVs over several tokens and the
//! attention compute each token as the one-token kernels). A larger batch uses the 16-token products (Mm16, f16 activations as
//! in the prefill): at a near tie of two tokens the output can be different. XTX_DENSE_VERIFY=exact: batches of 8 tokens or less,
//! all bit-exact. Sampled requests: the device sampler samples the verify rows one after the other
//! (its random numbers depend on the position), up to the first token that is not the draft.
//! The host drives a round: drafts -> verify graph -> accept -> the features of the verified tokens into the drafter's cache.
use super::super::kernels::{AttnArgs, RopeArgs};
use super::super::model::{Arena, DenseModel, Mat};
use super::dflash::Drafter;
use super::forward::{fused, MuseRt};
use crate::core::engine::{BatchRound, BatchStep, SlotReq, SpecDecode, SpecOut, SpecReq, SpecRound};
use crate::core::hip::{Args, DevBuf, Graph, Hip, Kernel, Module};
use crate::core::quant::gemv::Xq;
use crate::core::serve::engine::ServeSpec;
use crate::core::spec::ngdraft::{NgCost, NgDraft};
use anyhow::{bail, Context, Result};
use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::ffi::c_void;
use std::time::Instant;

pub(super) type P = *mut c_void;
pub(super) fn off(p: P, b: usize) -> P { unsafe { (p as *mut u8).add(b) as P } }
/// most tokens of a verify batch: the pending token and 15 drafts
pub const BMAX: usize = 16;
/// most tokens of a verify batch with the core GEMVs (bit-exact equal to the decode steps); larger batches use Mm16
const GEMV_MAX: usize = 3;
/// the same limit in the exact mode (XTX_DENSE_VERIFY=exact): no Mm16
const EXACT_MAX: usize = 8;
/// splits of the verify attention: as the decode step (the partial sums must be the same)
const NS: usize = super::forward::DEC_SPLITS;
/// values per workgroup of the top-k kernels
const TOPK_CHUNK: usize = 8192;

pub struct SpecKernels { _m: Module, ver: Kernel, blk: Kernel, merge_gate: Kernel, merge: Kernel, merge_gate_h: Kernel, swiglu: Kernel, swiglu_h: Kernel, tap_h: Kernel,
                         top1: Kernel, top16: Kernel, conv: Kernel, rope: Kernel, rope_neox: Kernel, kv_move: Kernel }
/// arguments of the attention over t rows (q rows of q_stride floats); pos and slot: per row the position and the sequence
pub struct AttnT { pub q: P, pub q_stride: usize, pub kc: P, pub vc: P, pub kv_ctx: usize, pub win: usize, pub pos: P, pub slot: P, pub scale: f32, pub op: P, pub ml: P, pub ns: usize,
                   pub n_kv: usize, pub gate: P, pub out: P, pub t: usize }
fn fbits(v: f32) -> i64 { v.to_bits() as i64 }
impl SpecKernels {
    pub fn load(h: &Hip) -> Result<Self> {
        let m = h.load_module(&std::fs::read("kernels/dense_muse_spec.hsaco").context("kernels/dense_muse_spec.hsaco (run ./build.sh)")?)?;
        let k = |n: &str| h.kernel(&m, n);
        Ok(SpecKernels { ver: k("dn_mattn_ver_d128_g16")?, blk: k("dn_mattn_blk_d128_g4")?, merge_gate: k("dn_sp_merge_gate")?, merge: k("dn_sp_merge")?,
            merge_gate_h: k("dn_sp_merge_gate_h")?, swiglu: k("dn_sp_swiglu")?, swiglu_h: k("dn_sp_swiglu_h")?, tap_h: k("dn_sp_tap_h")?, top1: k("dn_sp_top1")?, top16: k("dn_sp_top16")?,
            conv: k("dn_df_conv")?, rope: k("dn_sp_rope_kv")?, rope_neox: k("dn_df_rope_kv")?, kv_move: k("dn_sp_kv_move")?, _m: m })
    }
    /// attention of t rows with the merge: `block` 0 = causal, 16 heads per KV head, gated (the target); else blocks of `block`
    /// tokens without a causal limit, 4 heads per KV head (the drafter). f16_out: `out` is f16
    /// (the target only)
    pub fn attn(&self, h: &Hip, a: &AttnT, blk: usize, f16_out: bool) -> Result<()> {
        let block = blk > 0;
        if a.t == 0 || a.ns == 0 || a.gate.is_null() != block || (block && (a.win == 0 || f16_out || blk % 4 != 0 || a.t % blk != 0)) { bail!("speculative attention: {} tokens, {} splits, window {}", a.t, a.ns, a.win); }
        let (k, z, nh) = if block { (&self.blk, a.t / 4, a.n_kv * 4) } else { (&self.ver, a.t, a.n_kv * 16) };
        h.run(k, (a.n_kv as u32, a.ns as u32, z as u32), 128, &mut Args::new().ptr(a.q).i32(a.q_stride as i32).ptr(a.kc).ptr(a.vc).i32(a.kv_ctx as i32)
            .i32(a.win as i32).ptr(a.pos).i64(fbits(a.scale)).ptr(a.op).ptr(a.ml).ptr(a.slot).i32(blk as i32))?;
        h.run(if block { &self.merge } else if f16_out { &self.merge_gate_h } else { &self.merge_gate }, (nh as u32, a.t as u32, 1), 128,
              &mut Args::new().ptr(a.op).ptr(a.ml).ptr(a.gate).ptr(a.out).i32(a.ns as i32))
    }
    /// gu [t][2 ff] (gate, up) -> y [t][ff]
    pub fn swiglu(&self, h: &Hip, gu: P, y: P, ff: usize, t: usize) -> Result<()> {
        h.run(&self.swiglu, (ff.div_ceil(256) as u32, t as u32, 1), 256, &mut Args::new().ptr(gu).ptr(y).i32(ff as i32))
    }
    pub fn swiglu_h(&self, h: &Hip, gu: P, y16: P, ff: usize, t: usize) -> Result<()> {
        h.run(&self.swiglu_h, (ff.div_ceil(256) as u32, t as u32, 1), 256, &mut Args::new().ptr(gu).ptr(y16).i32(ff as i32))
    }
    /// t rows of n values to f16
    pub fn to_f16(&self, h: &Hip, x: P, y16: P, n: usize, t: usize) -> Result<()> { self.tap_h(h, x, y16, n, 1, 0, 1.0, t) }
    /// x [t][n] * s -> place k of the feature rows y [t][nk * n] (f16)
    #[allow(clippy::too_many_arguments)]
    pub fn tap_h(&self, h: &Hip, x: P, y16: P, n: usize, nk: usize, k: usize, s: f32, t: usize) -> Result<()> {
        h.run(&self.tap_h, (n.div_ceil(256) as u32, t as u32, 1), 256, &mut Args::new().ptr(x).ptr(y16).i32(n as i32).i32(nk as i32).i32(k as i32).i64(fbits(s)))
    }
    /// the 1 or 16 largest values of each row x [t][n], as partials (host-visible `out`; read them with `topk_rows`)
    pub fn topk(&self, h: &Hip, x: P, out: P, n: usize, k16: bool, t: usize) -> Result<()> {
        h.run(if k16 { &self.top16 } else { &self.top1 }, (n.div_ceil(TOPK_CHUNK) as u32, t as u32, 1), 256, &mut Args::new().ptr(x).ptr(out).i32(n as i32))
    }
    #[allow(clippy::too_many_arguments)]
    pub fn conv(&self, h: &Hip, x: P, dynamic: P, base: P, y: P, n: usize, side: i32, t: usize, b: usize) -> Result<()> {
        h.run(&self.conv, (n.div_ceil(256) as u32, t as u32, 1), 256, &mut Args::new().ptr(x).ptr(dynamic).ptr(base).ptr(y).i32(n as i32).i32(side).i32(b as i32))
    }
    /// RoPE and the KV store (head dim 128): the fields of RopeArgs; n_head 0 = K and V only. slots: per row the sequence (and `pos` has
    /// the position of each row), or null: positions from pos[0] of one sequence. store: per row the position in the cache, or null (its position)
    pub fn rope(&self, h: &Hip, a: &RopeArgs, neox: bool, slots: P, store: P) -> Result<()> {
        if a.n_rot > 128 || !a.ff.is_null() { bail!("dn_df_rope_kv: n_rot {}", a.n_rot); }
        h.run(if neox { &self.rope_neox } else { &self.rope }, ((a.n_head + a.n_kv) as u32, a.t as u32, 1), 64, &mut Args::new().ptr(a.q).i32(a.q_stride as i32).ptr(a.k).ptr(a.v)
            .i32(a.kv_stride as i32).ptr(a.kc).ptr(a.vc).i32(a.kv_ctx as i32).ptr(a.pos).i64(fbits(a.theta_scale)).i32(a.n_rot as i32).i32(a.n_head as i32).ptr(slots).ptr(store))
    }
    /// K and V of n positions of sequence `slot` from position `from` to position `to` (to < from), in the nl layers of the table tab (kc, vc, kv_ctx).
    /// q8: the global layers have a q8_0 V cache
    #[allow(clippy::too_many_arguments)]
    pub fn kv_move(&self, h: &Hip, q8: Option<&super::kvq8::KvQ8>, tab: P, nl: usize, n_kv: usize, slot: usize, from: usize, to: usize, n: usize) -> Result<()> {
        h.run(q8.map_or(&self.kv_move, |q| &q.mv), (2 * nl as u32, n_kv as u32, 1), 64, &mut Args::new().ptr(tab).i32(slot as i32).i32(from as i32).i32(to as i32).i32(n as i32))
    }
}
/// matrix products for 1 to 16 tokens (kernels/models/dense/muse/mm16.hip): f16 activations, the same bits per token in each batch
pub struct Mm16 { _m: Module, k: Vec<(crate::core::gguf::QType, Kernel)>, k2: Vec<(crate::core::gguf::QType, crate::core::gguf::QType, Kernel)> }
impl Mm16 {
    pub fn load(h: &Hip) -> Result<Self> {
        use crate::core::gguf::QType::*;
        let m = h.load_module(&std::fs::read("kernels/dense_muse_mm.hsaco").context("kernels/dense_muse_mm.hsaco (run ./build.sh)")?)?;
        let k = [Q4K, IQ3S, IQ3XXS, IQ2S, Q5K].into_iter().map(|q| Ok((q, h.kernel(&m, &format!("dn_mm16_{}", q.kname().unwrap()))?))).collect::<Result<_>>()?;
        let mut k2 = vec![];
        for a in [Q4K, Q5K] { for b in [IQ3XXS, IQ3S] { k2.push((a, b, h.kernel(&m, &format!("dn_mm16x2_{}_{}", a.kname().unwrap(), b.kname().unwrap()))?)); } }
        Ok(Mm16 { _m: m, k, k2 })
    }
    /// y [t][ldy] f32 = the products of the f16 rows x [t][ldx] with the rows of m
    #[allow(clippy::too_many_arguments)]
    pub fn run(&self, h: &Hip, m: &Mat, x: P, ldx: usize, y: P, ldy: usize, t: usize) -> Result<()> {
        if !(1..=16).contains(&t) || m.rows % 16 != 0 || m.k % 256 != 0 { bail!("mm16: {t} tokens, matrix {} x {}", m.rows, m.k); }
        let k = &self.k.iter().find(|x| x.0 == m.q).with_context(|| format!("mm16: no kernel for {:?}", m.q))?.1;
        h.run(k, ((m.rows / 16) as u32, 1, 1), 256, &mut Args::new().ptr(m.w).i32(m.k as i32).ptr(x).i32(ldx as i32).ptr(y).i32(ldy as i32).i32(t as i32))
    }
}
impl Mm16 {
    /// `run` for the matrices a and b with the same input x [t][K], in one launch (the same bits); false: no kernel for the two types
    #[allow(clippy::too_many_arguments)]
    pub fn run2(&self, h: &Hip, a: &Mat, b: &Mat, x: P, ya: P, lda: usize, yb: P, ldb: usize, t: usize) -> Result<bool> {
        let Some(k) = self.k2.iter().find(|k| (k.0, k.1) == (a.q, b.q)) else { return Ok(false) };
        if !(1..=16).contains(&t) || a.rows % 16 != 0 || b.rows % 16 != 0 || a.k != b.k || a.k % 256 != 0 { bail!("mm16: {t} tokens, matrices {} x {}, {} x {}", a.rows, a.k, b.rows, b.k); }
        h.run(&k.2, (((a.rows + b.rows) / 16) as u32, 1, 1), 256, &mut Args::new().ptr(a.w).ptr(b.w).i32(a.k as i32).ptr(x).ptr(ya).ptr(yb).i32((a.rows / 16) as i32)
            .i32(lda as i32).i32(ldb as i32).i32(t as i32))?;
        Ok(true)
    }
}
/// bytes of the partials of `topk` for t rows of n values
pub fn topk_bytes(n: usize, k: usize, t: usize) -> usize { n.div_ceil(TOPK_CHUNK) * k * 8 * t }
/// the k largest (index, value) of row t from the partials (decreasing; ties: the lower index first)
pub fn topk_row(out: P, n: usize, k: usize, t: usize) -> Vec<(i32, f32)> {
    let g = n.div_ceil(TOPK_CHUNK) * k;
    let s = unsafe { std::slice::from_raw_parts((out as *const [f32; 2]).add(t * g), g) };
    let mut v: Vec<(i32, f32)> = s.iter().map(|x| (x[1].to_bits() as i32, x[0])).filter(|x| x.0 >= 0).collect();
    v.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    v.truncate(k);
    v
}

/// small values for the device (tokens, positions) that a round writes: a pinned host copy and its device buffer. A round
/// waits for the GPU before the next one, so the host copy is free when it is written again
pub struct Feed { host: DevBuf, pub dev: P, n: usize }
impl Feed {
    pub fn new(h: &Hip, ar: &mut Arena, n: usize, name: &str) -> Result<Self> { Ok(Feed { host: h.host_alloc(n * 4)?, dev: ar.alloc(h, n * 4, name)?, n }) }
    pub fn put(&self, h: &Hip, v: &[i32]) -> Result<()> {
        if v.len() > self.n { bail!("feed: {} values > {}", v.len(), self.n); }
        unsafe { std::ptr::copy_nonoverlapping(v.as_ptr(), self.host.ptr as *mut i32, v.len()); }
        h.h2d_async(self.dev, self.host.ptr, v.len() * 4)
    }
}

/// the buffers of the verify batch (rows of BMAX tokens) and the drafter
pub struct SpecRt {
    pub k: SpecKernels, pub mm: Mm16,
    /// XTX_DENSE_VERIFY=exact: only batches that are bit-exact equal to the decode steps
    pub exact: bool,
    /// rows of a verify batch: token, position, sequence, and position + 1 (the RNG position of the sampler)
    pub tok: Feed, pub pos: Feed, pub slot: Feed, pub next: Feed,
    /// a tree of drafts: per row its position in the cache and the bit mask of the rows it sees; the table of the KV caches (SpecKernels::kv_move);
    /// the rows of the accepted path (empty: the first rows)
    store: Feed, anc: Feed, kvtab: P, path: RefCell<Vec<usize>>, pub tree: bool,
    x: P, xn: P, qkv: P, g: P, op: P, ml: P, att: P, t: P, gu: P, act: P, pub logits: P,
    xqe: (P, P), xqa: (P, P), xqf: (P, P),
    top: DevBuf,
    /// the token that the sampler gives for a verify row
    stok: P, hstok: DevBuf,
    pub drafter: Option<Drafter>,
    /// per sequence: the request samples; the penalty history has tokens that a grammar correction removed
    pub samp: Vec<Cell<bool>>, hist_dirty: Vec<Cell<bool>>,
    /// speculative decoding is on (false: the verify batch is only the decode step of several sequences)
    pub on: bool,
    graphs: RefCell<Graphs>,
    drafted: Cell<u64>, accepted: Cell<u64>,
}

impl SpecRt {
    fn ms(&self) -> &'static [f64] { if self.exact { &EXACT_MS } else { &VERIFY_MS } }
    /// a batch of t rows uses the 16-token products
    fn mm_batch(&self, t: usize) -> bool { t > if self.exact { EXACT_MAX } else { GEMV_MAX } }
    /// the key of a verify graph; one: the rows are consecutive tokens of one sequence (another attention kernel for a batch with Mm16)
    fn ver_key(&self, t: usize, one: bool, tree: bool) -> usize { if tree { t + 200 } else if one && self.mm_batch(t) { t + 100 } else { t } }
}
pub fn xq(b: (P, P), n: usize) -> Xq { Xq { q: DevBuf { ptr: b.0, bytes: n }, d: DevBuf { ptr: b.1, bytes: n / 8 }, n } }

/// the buffers of speculative decoding (before the decode graph is captured: with a drafter the decode step keeps the features)
pub fn setup(m: &mut DenseModel, h: &Hip, draft: Option<&str>, on: bool, graphs: bool) -> Result<()> {
    let hp = m.hp.clone();
    if m.mz.is_none() { bail!("speculative decoding: architecture {} has no verify batch", hp.arch); }
    let (e, ff, nv, qd) = (hp.n_embd, hp.n_ff, hp.n_vocab, hp.n_head * hp.head_dim);
    let qkvn = qd + 2 * hp.layers[0].n_head_kv * hp.head_dim;
    let (k, mm) = (SpecKernels::load(h)?, Mm16::load(h)?);
    let exact = std::env::var("XTX_DENSE_VERIFY").as_deref() == Ok("exact");
    let drafter = match draft { Some(f) => Some(Drafter::load(m, h, f)?), None => None };
    let ar = &mut m.arena;
    let mut feed = |name: &str| Feed::new(h, ar, BMAX, name);
    let (tok, pos, slot, next, store, anc) = (feed("ver_tok")?, feed("ver_pos")?, feed("ver_slot")?, feed("ver_next")?, feed("ver_store")?, feed("ver_anc")?);
    let mut f = |n: usize, name: &str| ar.alloc(h, BMAX * n * 4, name);
    let (x, xn, qkv, g) = (f(e, "ver_x")?, f(e, "ver_xn")?, f(qkvn, "ver_qkv")?, f(qd, "ver_gate")?);
    let (op, ml) = (f(hp.n_head * NS * hp.head_dim, "ver_op")?, f(hp.n_head * NS * 2, "ver_ml")?);
    let (att, t, gu, act, logits) = (f(qd, "ver_att")?, f(e, "ver_t")?, f(2 * ff, "ver_gu")?, f(ff, "ver_act")?, f(nv, "ver_logits")?);
    let mut xq2 = |n: usize, name: &str| -> Result<(P, P)> { Ok((ar.alloc(h, BMAX * n, &format!("{name}_q"))?, ar.alloc(h, BMAX * n / 8, &format!("{name}_d"))?)) };
    let (xqe, xqa, xqf) = (xq2(e, "ver_xqe")?, xq2(qd, "ver_xqa")?, xq2(ff, "ver_xqf")?);
    let stok = ar.alloc(h, 4, "ver_stok")?;
    let kvtab = ar.alloc(h, hp.n_layer * 24, "ver_kvtab")?;
    h.h2d_ptr(kvtab, &m.kv.iter().zip(&m.kvc).zip(&hp.layers).flat_map(|((k, &c), l)| [k.0 as u64, k.1 as u64, c as u64 | if l.window.is_none() { super::kvq8::tab_bits(&hp) } else { 0 }]).flat_map(u64::to_le_bytes).collect::<Vec<u8>>())?;
    let tree = !exact && drafter.is_some() && std::env::var("XTX_DENSE_TREE").as_deref() != Ok("off");
    m.sp = Some(SpecRt { k, mm, exact, on, graphs: RefCell::new(Graphs { on: graphs, ..Default::default() }), tok, pos, slot, next, store, anc, kvtab, path: RefCell::new(vec![]), tree, x, xn, qkv, g, op, ml, att, t, gu, act, logits, xqe, xqa, xqf, top: h.host_alloc(topk_bytes(nv, 1, BMAX))?,
        stok, hstok: h.host_alloc(64)?, drafter, samp: vec![Cell::new(false); m.np], hist_dirty: vec![Cell::new(false); m.np], drafted: Cell::new(0), accepted: Cell::new(0) });
    Ok(())
}

impl DenseModel {
    pub(super) fn sp(&self) -> Result<&SpecRt> { self.sp.as_ref().context("speculative decoding is not set up") }
    /// GEMV of t rows (q8 activations in b, rows of m.k values) -> y [t][ytok]
    pub(super) fn mvb(&self, h: &Hip, m: &Mat, b: (P, P), y: P, ytok: usize, t: usize) -> Result<()> {
        self.mz.as_ref().context("muse")?.k.gemv(h, &self.qk, m, b.0, b.1, y, ytok, t)
    }
    pub(super) fn quant_t(&self, h: &Hip, x: P, b: (P, P), n: usize) -> Result<()> { self.qk.quantize(h, &DevBuf { ptr: x, bytes: 4 * n }, &xq(b, n)) }

    /// The decode step (record_muse) for t rows (sp.tok at the positions sp.pos of the sequences sp.slot): the same operations per row.
    /// Results: the capped logits of each row, the largest one of each row (host), the features for the drafter.
    /// Up to GEMV_MAX tokens the matrices use the core GEMVs with q8 activations: bit-exact equal to the decode steps. Larger
    /// batches use Mm16 with f16 activations (as the prefill): the rounding is different, so a near tie can give another token.
    /// one: the rows are consecutive tokens of one sequence, so a batch with Mm16 uses the prefill attention (its tokens share the K and V reads)
    /// tree: the rows are a tree of drafts of one sequence (sp.store, sp.anc)
    pub fn record_verify(&self, h: &Hip, t: usize, one: bool, tree: bool) -> Result<()> {
        let (s, mz): (&SpecRt, &MuseRt) = (self.sp()?, self.mz.as_ref().context("muse")?);
        let mm = s.mm_batch(t);
        if tree && !mm { bail!("a tree of drafts with {t} rows"); }
        let hp = &self.hp;
        let (e, d, ff, nv, nkv) = (hp.n_embd, hp.head_dim, hp.n_ff, hp.n_vocab, hp.layers[0].n_head_kv);
        let (qd, kd) = (hp.n_head * d, nkv * d);
        let w = qd + 2 * kd;
        // the norm before a group of products and its activations; the products of these activations
        let norm = |x: P, wt: P| -> Result<()> {
            if mm { return mz.k.rmsnorm_h(h, x, wt, s.xn, e, t, hp.eps); }
            mz.k.rmsnorm(h, x, wt, s.xn, e, t, hp.eps)?;
            self.quant_t(h, s.xn, s.xqe, t * e)
        };
        let mul = |m: &Mat, x: P, q: (P, P), y: P, ldy: usize| if mm { s.mm.run(h, m, x, m.k, y, ldy, t) } else { self.mvb(h, m, q, y, ldy, t) };
        self.embed(h, mz, s.tok.dev, s.x, t)?;
        mz.k.rmsnorm(h, s.x, mz.ones, s.x, e, t, hp.eps)?;
        for (l, lw) in self.w.layers.iter().enumerate() {
            let mw = lw.mx.as_ref().context("muse layer without its tensors")?;
            let lh = &hp.layers[l];
            let ((kc, vc), kv_ctx) = (self.kv[l], self.kvc[l]);
            if let Some(df) = &s.drafter { df.tap(h, &s.k, l, s.x, t)?; }
            norm(s.x, lw.attn_norm)?;
            let (kp, vp) = (off(s.qkv, qd * 4), off(s.qkv, (qd + kd) * 4));
            let qkv = fused(&[&lw.q, &lw.k, &lw.v]);
            // Q|K|V and the gate in one launch (the same bits)
            let both = match &qkv {
                Some(m) if mm => s.mm.run2(h, m, &mw.gate, s.xn, s.qkv, w, s.g, qd, t)?,
                Some(m) if t == 1 => mz.k.gemv2(h, m, &mw.gate, s.xqe.0, s.xqe.1, s.qkv, s.g)?,
                _ => false,
            };
            if !both {
                match qkv {
                    Some(m) => mul(&m, s.xn, s.xqe, s.qkv, w)?,
                    None => for (m, y) in [(&lw.q, s.qkv), (&lw.k, kp), (&lw.v, vp)] { mul(m, s.xn, s.xqe, y, w)?; },
                }
                mul(&mw.gate, s.xn, s.xqe, s.g, qd)?;
            }
            mz.k.rmsnorm_heads(h, s.qkv, w, qd, mw.q_norm, mw.k_norm, hp.n_head, nkv, d, t, hp.eps)?;
            let (q8, to) = (mz.q8_of(lh), if tree { s.store.dev } else { std::ptr::null_mut() });
            if let Some(q) = q8 { q.store(h, &super::kvq8::Store { q: s.qkv, q_stride: w, n_head: hp.n_head, k: kp, v: vp, stride: w, kc, vc, kv_ctx, pos: s.pos.dev, slots: s.slot.dev, to, n_kv: nkv, t })?; }
            else { s.k.rope(h, &RopeArgs { q: s.qkv, q_stride: w, k: kp, v: vp, kv_stride: w, kc, vc, kv_ctx, pos: s.pos.dev, ff: std::ptr::null_mut(),
                theta_scale: self.ts, n_rot: if lh.rope { hp.n_rot } else { 0 }, n_head: hp.n_head, n_kv: nkv, t }, false, s.slot.dev, to)?; }
            if mm && one {
                let (a, tr) = (AttnArgs { q: s.qkv, kc, vc, kv_ctx, win: lh.window.unwrap_or(0), pos: if tree { s.store.dev } else { s.pos.dev }, scale: self.scale, op: s.op, ml: s.ml,
                    ns: NS / t.div_ceil(super::kernels::PRE_NW), n_kv: nkv, gate: s.g, out: s.att }, tree.then_some((s.pos.dev, s.anc.dev)));
                match q8 { Some(q) => q.attn_rows(h, &a, w, t, s.slot.dev, tr)?, None => mz.k.attn_rows(h, &a, w, t, s.slot.dev, tr)? }
            } else {
                let a = AttnT { q: s.qkv, q_stride: w, kc, vc, kv_ctx, win: lh.window.unwrap_or(0), pos: s.pos.dev, slot: s.slot.dev, scale: self.scale, op: s.op, ml: s.ml,
                    ns: NS, n_kv: nkv, gate: s.g, out: s.att, t };
                match q8 { Some(q) => q.attn_ver(h, &a, mm)?, None => s.k.attn(h, &a, 0, mm)? }
            }
            if !mm { self.quant_t(h, s.att, s.xqa, t * qd)?; }
            mul(&lw.o, s.att, s.xqa, s.t, e)?;
            mz.k.rmsnorm(h, s.t, mw.post_attn, s.t, e, t, mz.post_eps)?;
            self.k.add(h, s.x, s.t, s.x, t * e)?;
            norm(s.x, lw.ffn_norm)?;
            match fused(&[&lw.gate, &lw.up]) {
                Some(m) => mul(&m, s.xn, s.xqe, s.gu, 2 * ff)?,
                None => for (m, o) in [(&lw.gate, 0), (&lw.up, ff)] { mul(m, s.xn, s.xqe, off(s.gu, o * 4), 2 * ff)?; },
            }
            if mm { s.k.swiglu_h(h, s.gu, s.act, ff, t)?; } else { s.k.swiglu(h, s.gu, s.act, ff, t)?; self.quant_t(h, s.act, s.xqf, t * ff)?; }
            mul(&lw.down, s.act, s.xqf, s.t, e)?;
            mz.k.rmsnorm(h, s.t, mw.post_ffn, s.t, e, t, mz.post_eps)?;
            self.k.add(h, s.x, s.t, s.x, t * e)?;
        }
        norm(s.x, self.w.out_norm)?;
        mul(&self.w.lm_head, s.xn, s.xqe, s.logits, nv)?;
        mz.k.softcap(h, s.logits, s.logits, t * nv, mz.logit_scale, mz.softcap)?;
        s.k.topk(h, s.logits, s.top.ptr, nv, false, t)
    }
    pub(in crate::models::dense) fn set_samp(&self, slot: usize, on: bool) { if let Some(s) = &self.sp { s.samp[slot].set(on); s.hist_dirty[slot].set(false); } }
    pub(in crate::models::dense) fn verify_row(&self, r: usize) -> Result<P> {
        if r >= BMAX { bail!("verify row {r} >= {BMAX}"); }
        let r = self.sp()?.path.borrow().get(r).copied().unwrap_or(r);
        Ok(off(self.sp()?.logits, r * self.hp.n_vocab * 4))
    }
    /// the KV cache of the drafter for the prompt cache, sequence `slot`: the full rings (`ring`), or the first pos tokens of ctx slots
    pub(in crate::models::dense) fn draft_kv(&self, slot: usize, ring: bool, pos: usize) -> Vec<(P, usize)> {
        let Some(d) = self.sp.as_ref().and_then(|s| s.drafter.as_ref()) else { return vec![] };
        let is_ring = d.kv_ctx != self.ctx;
        if ring != is_ring { return vec![]; }
        let row = self.hp.head_dim * 2;
        let kv: Vec<P> = d.kv().into_iter().map(|p| off(p, slot * d.n_kv() * d.kv_ctx * row)).collect();
        if ring { return kv.into_iter().map(|p| (p, d.n_kv() * d.kv_ctx * row)).collect(); }
        kv.into_iter().flat_map(|p| (0..d.n_kv()).map(move |i| (off(p, i * d.kv_ctx * row), pos.min(d.kv_ctx) * row))).collect()
    }
    /// after the decode step (first sequence) of the last prompt token at position pos: its features into the drafter's cache
    pub fn ingest_last(&self, h: &Hip, pos: usize) -> Result<()> {
        match &self.sp()?.drafter { Some(d) => { d.ipos.put(h, &[pos as i32])?; d.islot.put(h, &[0])?; d.record_inject(self, h, 1) } None => Ok(()) }
    }
}

/// time of a verify batch of 1 to BMAX tokens and of the drafter (ms, graph replay at depth 4k): only the choice of the number
/// of drafts uses it, so a wrong value costs speed and never changes the output
const VERIFY_MS: [f64; BMAX] = [19.4, 20.6, 22.4, 25.9, 26.3, 26.6, 27.0, 27.3, 27.8, 28.2, 28.5, 28.9, 29.3, 29.6, 29.9, 30.2];
const EXACT_MS: [f64; EXACT_MAX] = [19.4, 20.4, 22.2, 27.9, 30.0, 41.7, 44.5, 48.9];
const DRAFT_MS: f64 = 5.1;
/// how many of the drafts with these probabilities to verify, and the expected tokens per ms of this choice (the largest)
pub fn choose(p: &[f64], fixed_ms: f64, ms: &[f64]) -> (usize, f64) {
    let (mut best, mut rate) = (0, 1.0 / (fixed_ms + ms[0]));
    let (mut run, mut exp) = (1.0, 1.0);
    for (i, x) in p.iter().enumerate().take(ms.len() - 1) {
        run *= x;
        exp += run;
        let r = exp / (fixed_ms + ms[i + 1]);
        if r > rate { (best, rate) = (i + 1, r); }
    }
    (best, rate)
}

/// Drafts copied from the text (prompt, generated text, earlier answers). `p`: the probability that a copied token is
/// accepted after an accepted one, for short and for long matches (moving averages, also of the proposals that were not used).
/// `other`: the tokens per ms of the rounds without a copy (moving average). The choice depends on the tokens only, not on
/// measured times, so a request gives the same rounds each time.
pub struct Lookup { ng: NgDraft, p: [f64; 2], other: f64, prop: Vec<i32>, used: bool }
const P0: [f64; 2] = [0.6, 0.9];
impl Lookup {
    pub fn new(nd: usize) -> Self {
        let ng = NgDraft::with_kmin(nd, 4, 2, NgCost::default()).with_suffix(true);
        Lookup { ng, p: P0, other: 0.0, prop: vec![], used: false }
    }
    fn begin(&mut self) { self.ng.reset(); self.p = P0; self.other = 0.0; }
    fn prob(&self) -> f64 { self.p[self.class()] }
    fn class(&self) -> usize { (self.prop.len() > 4) as usize }
    /// the copied drafts for this round, when they are expected to be better than the other drafts
    pub fn propose(&mut self, hist: &[i32], pending: i32, room: usize, ms: &[f64]) -> Option<Vec<i32>> {
        self.prop = self.ng.lookup(hist, pending);
        self.prop.truncate(room);
        let (l, rate) = choose(&vec![self.p[self.class()]; self.prop.len()], 0.0, ms);
        self.used = l > 0 && rate > self.other;
        self.used.then(|| self.prop[..l].to_vec())
    }
    /// after the round: the tokens after the pending one (accepted drafts, next pending token); ms: the modelled time
    pub fn observe(&mut self, after: &[i32], ms: f64) {
        let c = self.class();
        for (a, b) in self.prop.iter().zip(after) {
            self.p[c] += 0.1 * ((a == b) as u8 as f64 - self.p[c]);
            if a != b { break; }
        }
        let n = &mut self.ng;
        let k = after.len() as u64;
        if self.used { n.ng_rounds += 1; n.ng_tokens += k; n.tot[0] += 1; n.tot[2] += k; n.hist[(after.len() - 1).min(7)] += 1; }
        else {
            n.mtp_rounds += 1; n.mtp_tokens += k; n.tot[1] += 1; n.tot[3] += k;
            let r = after.len() as f64 / ms;
            self.other = if self.other == 0.0 { r } else { self.other + 0.1 * (r - self.other) };
        }
    }
}

/// The drafter is too sure of itself: per range of its probability, how frequently the target accepts a draft (after accepted
/// ones). Moving averages that start from CAL0 (12 prompts, 2026-12-23) at each request
pub struct Calib { pub acc: [f64; BINS], pub n: [(u32, u32); BINS] }
const BINS: usize = 10;
const EDGE: [f64; BINS - 1] = [0.2, 0.35, 0.5, 0.65, 0.8, 0.9, 0.96, 0.99, 0.998];
const CAL0: [f64; BINS] = [0.09, 0.21, 0.41, 0.52, 0.65, 0.71, 0.80, 0.89, 0.972, 0.995];
impl Calib {
    fn new() -> Self { Calib { acc: CAL0, n: [(0, 0); BINS] } }
    fn bin(p: f64) -> usize { EDGE.iter().filter(|&&e| p >= e).count() }
    fn map(&self, p: &[f64]) -> Vec<f64> { p.iter().map(|&x| self.acc[Self::bin(x)]).collect() }
    /// the first n of the verified drafts with the probabilities p were accepted
    fn observe(&mut self, p: &[f64], n: usize) {
        for (i, &x) in p.iter().enumerate().take(n + 1) {
            let (b, ok) = (Self::bin(x), i < n);
            self.acc[b] += 0.02 * (ok as u8 as f64 - self.acc[b]);
            self.n[b].0 += 1; self.n[b].1 += ok as u32;
        }
    }
}

/// the captured graphs of the speculative parts, by size (one set for the drivers of one and of several sequences)
#[derive(Default)]
struct Graphs { on: bool, ver: HashMap<usize, Graph>, inj: HashMap<usize, Graph>, dra: HashMap<usize, Graph> }
fn capture(h: &Hip, f: impl FnOnce() -> Result<()>) -> Result<Graph> {
    h.begin_capture()?;
    let r = f();
    let g = h.end_capture()?;
    if let Err(e) = r { let _ = h.graph_destroy(g); return Err(e); }
    Ok(g)
}
/// run a part: the graph of size n (captured on first use), or the launches
fn launch(h: &Hip, on: bool, gs: &mut HashMap<usize, Graph>, n: usize, f: impl FnOnce() -> Result<()>) -> Result<()> {
    if !on { return f(); }
    if let std::collections::hash_map::Entry::Vacant(e) = gs.entry(n) { e.insert(capture(h, f)?); }
    h.graph_launch(&gs[&n])
}

/// How many drafts of each sequence to verify in one batch (`p`: the probabilities of its drafts): the drafts with the largest
/// probability to be reached and accepted, as many as give the most expected tokens per ms
pub fn allocate(p: &[Vec<f64>], fixed_ms: f64, ms: &[f64]) -> Vec<usize> {
    let mut c: Vec<(f64, usize)> = p.iter().enumerate().flat_map(|(i, v)| v.iter().scan(1.0, |r, x| { *r *= x; Some(*r) }).map(move |r| (r, i))).collect();
    c.sort_by(|a, b| b.0.total_cmp(&a.0)); // stable: the drafts of a sequence stay in their order
    let n = p.len();
    let (mut best, mut rate, mut exp) = (0, n as f64 / (fixed_ms + ms[n - 1]), n as f64);
    for (k, x) in c.iter().enumerate().take(ms.len() - n) {
        exp += x.0;
        let r = exp / (fixed_ms + ms[n + k]);
        if r > rate { (best, rate) = (k + 1, r); }
    }
    let mut out = vec![0; n];
    for x in &c[..best] { out[x.1] += 1; }
    out
}

/// A tree of drafts: the first chain of the drafter, and at uncertain places its second and third candidates with the chains after them.
/// At the first wrong draft of a chain, the second candidate is the right token in 40 % of the cases, the third in 14 % (12 prompts, 2026-12-24).
pub struct Tree { rows: Vec<Row>, main: usize }
/// a row of the verify batch: its token (None: the pending token), its parent row, its depth and the bit mask of its ancestors and itself
#[derive(Clone)]
struct Row { tok: Option<i32>, parent: usize, depth: usize, anc: i32 }
/// the probability of the second and of the third candidate after a right chain (logistic: 1, its logit, the logit of the first candidate, position / 5)
const ALT: [[f64; 4]; 2] = [[-0.281, 0.929, 0.213, -0.066], [-0.380, 0.922, 0.100, 0.072]];
impl Tree {
    #[allow(clippy::too_many_arguments)]
    /// ids, raw: the first chain and its probabilities; p: the corrected ones. None: a chain (or no draft) is expected to be as good
    fn choose(df: &Drafter, cal: &Calib, pending: i32, ids: &[i32], raw: &[f64], p: &[f64], fixed_ms: f64, ms: &[f64]) -> Option<Tree> {
        let lg = |x: f64, lo: f64, hi: f64| { let x = x.clamp(1e-9, 1.0 - 1e-9); (x / (1.0 - x)).ln().clamp(lo, hi) };
        // the parts of the tree that can grow: (probability to reach and accept it, branch (its place, candidate; None: first chain), index in the
        // chain, token)
        let mut open: Vec<(f64, Option<(usize, usize)>, usize, i32)> = vec![(p[0], None, 0, ids[0])];
        let branches = |open: &mut Vec<_>, i: usize, reach: f64| {
            let c = df.after(i + 1, if i == 0 { pending } else { ids[i - 1] });
            for (k, (a, &(tok, q))) in ALT.iter().zip(&c[1..]).enumerate() {
                let z = a[0] + a[1] * lg(q, -9.0, 6.0) + a[2] * lg(raw[i], -6.0, 12.0) + a[3] * i as f64 / 5.0;
                open.push((reach * (1.0 / (1.0 + (-z).exp())).min(1.0 - p[i]), Some((i, k)), 0, tok));
            }
        };
        branches(&mut open, 0, 1.0);
        let (mut order, mut exp, mut best, mut rate) = (vec![], 1.0, 0, 1.0 / (fixed_ms + ms[0]));
        while order.len() + 1 < ms.len() && !open.is_empty() {
            let k = (0..open.len()).max_by(|&a, &b| open[a].0.total_cmp(&open[b].0)).unwrap();
            let x = open.swap_remove(k);
            exp += x.0;
            order.push(x);
            let r = exp / (fixed_ms + ms[order.len()]);
            if r > rate { (best, rate) = (order.len(), r); }
            match x.1 {
                None if x.2 + 1 < ids.len() => {
                    open.push((x.0 * p[x.2 + 1], None, x.2 + 1, ids[x.2 + 1]));
                    branches(&mut open, x.2 + 1, x.0);
                }
                Some((i, _)) if i + x.2 + 1 < ids.len() => {
                    let (tok, q) = df.after(i + x.2 + 2, x.3)[0];
                    open.push((x.0 * cal.acc[Calib::bin(q)], x.1, x.2 + 1, tok));
                }
                _ => {}
            }
        }
        order.truncate(best);
        if order.len() < GEMV_MAX || order.iter().all(|x| x.1.is_none()) { return None; }
        let main = order.iter().filter(|x| x.1.is_none()).count();
        order.sort_by_key(|x| (x.1, x.2)); // the first chain, then each branch
        let mut rows = vec![Row { tok: None, parent: 0, depth: 0, anc: 1 }];
        for x in order {
            let parent = match x { (_, Some((i, _)), 0, _) => i, (_, None, 0, _) => 0, _ => rows.len() - 1 };
            let (depth, anc) = (rows[parent].depth + 1, rows[parent].anc | 1 << rows.len());
            rows.push(Row { tok: Some(x.3), parent, depth, anc });
        }
        Some(Tree { rows, main })
    }
}

/// one sequence of a round
pub struct Req<'a> { pub slot: usize, pub pending: i32, pub hist: &'a [i32] }
/// its result: the pending token and the accepted drafts, the next pending token, the number of drafts, copied from the text or not,
/// the first row in the verify batch
pub struct Res { pub row: Vec<i32>, pub next: i32, pub nd: usize, pub copy: bool, pub row0: usize }

/// the rounds of one or more sequences (one verify batch for all)
pub struct Driver {
    nd: usize, exact: bool,
    /// per sequence: the corrected probabilities; drafts from the text (None: XTX_DENSE_LOOKUP=off)
    pub calib: Vec<Calib>, pub lookup: Vec<Option<Lookup>>,
    /// rounds and time (ms) per verify batch size, and of the drafts (tools: `generate --draft`)
    pub t_ver: [(u64, f64); BMAX + 1], pub t_dra: (u64, f64),
}
impl Driver {
    fn new(m: &DenseModel, nd: usize) -> Result<Self> {
        let look = nd > 0 && std::env::var("XTX_DENSE_LOOKUP").as_deref() != Ok("off");
        Ok(Driver { nd: nd.min(BMAX - 1), exact: m.sp()?.exact, calib: (0..m.np).map(|_| Calib::new()).collect(),
            lookup: (0..m.np).map(|_| look.then(|| Lookup::new(nd.min(7)))).collect(), t_ver: [(0, 0.0); BMAX + 1], t_dra: (0, 0.0) })
    }
    /// A new request in `slot`. The size of a verify batch can change the text at a near tie (not in the exact mode). So the rounds
    /// of a request alone on the server depend on this request only: the averages start again, and earlier answers are a source of
    /// drafts in the exact mode only
    fn begin(&mut self, slot: usize) { self.calib[slot].acc = CAL0; if let Some(l) = self.lookup[slot].as_mut() { l.begin(); } }
    /// verify rows (slot, token, position): the graph, then wait. Then the features go into the drafter's cache, also those of
    /// rejected drafts: later tokens at these positions replace them before a read
    /// tree: the rows of the ancestors of each row and itself (bits), when the rows are a tree of drafts
    fn verify(&mut self, m: &DenseModel, h: &Hip, rows: &[(usize, i32, usize)], tree: Option<&[i32]>) -> Result<()> {
        let s = m.sp()?;
        s.path.borrow_mut().clear();
        if let Some(a) = tree {
            s.anc.put(h, a)?;
            s.store.put(h, &(0..rows.len()).map(|i| (rows[0].2 + i) as i32).collect::<Vec<_>>())?;
        }
        let col = |f: fn(&(usize, i32, usize)) -> i32| rows.iter().map(f).collect::<Vec<i32>>();
        s.tok.put(h, &col(|r| r.1))?;
        s.pos.put(h, &col(|r| r.2 as i32))?;
        s.slot.put(h, &col(|r| r.0 as i32))?;
        if rows.iter().any(|r| s.samp[r.0].get()) { s.next.put(h, &col(|r| r.2 as i32 + 1))?; }
        let g = &mut *s.graphs.borrow_mut();
        let one = tree.is_some() || rows.windows(2).all(|r| r[1].0 == r[0].0 && r[1].2 == r[0].2 + 1);
        launch(h, g.on, &mut g.ver, s.ver_key(rows.len(), one, tree.is_some()), || m.record_verify(h, rows.len(), one, tree.is_some()))?;
        h.stream_sync()
    }
    fn inject(&mut self, m: &DenseModel, h: &Hip, rows: &[(usize, i32, usize)]) -> Result<()> {
        let s = m.sp()?;
        let Some(d) = &s.drafter else { return Ok(()) };
        d.ipos.put(h, &rows.iter().map(|r| r.2 as i32).collect::<Vec<_>>())?;
        d.islot.put(h, &rows.iter().map(|r| r.0 as i32).collect::<Vec<_>>())?;
        let g = &mut *s.graphs.borrow_mut();
        launch(h, g.on, &mut g.inj, rows.len(), || d.record_inject(m, h, rows.len()))
    }
    /// the token after verify row `row` (row r of its sequence)
    fn token(m: &DenseModel, h: &Hip, slot: usize, hist: &[i32], row: usize, r: usize) -> Result<i32> {
        let s = m.sp()?;
        if s.samp[slot].get() { return m.sample_row(h, s, slot, hist, row, r); }
        Ok(topk_row(s.top.ptr, m.hp.n_vocab, 1, row).first().context("verify batch: no finite logit")?.0)
    }
    /// one decode step of each sequence (its token at the end of `hist`)
    fn step(&mut self, m: &DenseModel, h: &Hip, reqs: &[SlotReq]) -> Result<Vec<i32>> {
        let rows: Vec<_> = reqs.iter().map(|r| (r.slot, r.tok, r.pos)).collect();
        self.verify(m, h, &rows, None)?;
        let out = reqs.iter().enumerate().map(|(i, r)| Self::token(m, h, r.slot, &r.seq[..r.pos], i, 0)).collect::<Result<_>>()?;
        self.inject(m, h, &rows)?;
        Ok(out)
    }
    fn round(&mut self, m: &DenseModel, h: &Hip, reqs: &[Req], forced: Option<&[i32]>) -> Result<Vec<Res>> {
        let s = m.sp()?;
        let ms = s.ms();
        let lim = ms.len().min(self.nd + reqs.len());
        let ms = &ms[..lim];
        // the drafts of each sequence and their probabilities: from the text, or from the drafter
        let mut d: Vec<(Vec<i32>, Vec<f64>, Vec<f64>, bool)> = vec![];
        let mut ask = vec![];
        for (i, r) in reqs.iter().enumerate() {
            let pos = r.hist.len();
            if pos >= m.ctx { bail!("speculative round at position {pos} (ctx {})", m.ctx); }
            let room = (m.ctx - pos - 1).min(lim - reqs.len());
            let copy = if forced.is_none() { self.lookup[r.slot].as_mut().and_then(|l| l.propose(r.hist, r.pending, room, ms).map(|c| (l.prob(), c))) } else { None };
            d.push(match (copy, forced) {
                (Some((p, c)), _) => { let p = vec![p; c.len()]; (c, p, vec![], true) }
                (None, Some(f)) => (f[..f.len().min(room)].to_vec(), vec![1.0; f.len().min(room)], vec![], false),
                (None, None) => { if room > 0 { ask.push(i); } (vec![], vec![], vec![], false) }
            });
        }
        let mut fixed = 0.0;
        if let (Some(df), false) = (&s.drafter, ask.is_empty()) {
            let b = super::dflash::block_of(ask.len());
            ask.retain(|&i| reqs[i].hist.len() + b <= m.ctx);
            if !ask.is_empty() {
                let q: Vec<_> = ask.iter().map(|&i| (reqs[i].slot, reqs[i].pending, reqs[i].hist.len())).collect();
                let t0 = Instant::now();
                df.start(h, &q, b)?;
                {
                    let g = &mut *s.graphs.borrow_mut();
                    launch(h, g.on, &mut g.dra, q.len() * 100 + b, || df.record_draft(m, h, q.len(), b))?;
                }
                for (&i, (ids, p)) in ask.iter().zip(df.finish(h, &q, b)?) {
                    d[i].1 = self.calib[reqs[i].slot].map(&p);
                    (d[i].0, d[i].2) = (ids, p);
                }
                self.t_dra.0 += 1; self.t_dra.1 += t0.elapsed().as_secs_f64() * 1e3;
                fixed = DRAFT_MS;
            }
        }
        // one sequence with drafts of the drafter: a tree, when it is expected to be better than the chain
        if let (true, [r], true) = (s.tree && fixed > 0.0, reqs, d[0].0.len() > 1) {
            let ms = &ms[..ms.len().min(m.ctx - r.hist.len())];
            if let Some(t) = Tree::choose(s.drafter.as_ref().context("drafter")?, &self.calib[r.slot], r.pending, &d[0].0, &d[0].2, &d[0].1, fixed, ms) { return self.round_tree(m, h, r, t, &d[0].2, fixed).map(|x| vec![x]); }
        }
        if forced.is_none() {
            let p: Vec<Vec<f64>> = d.iter().zip(reqs).map(|(x, r)| x.1[..x.1.len().min(m.ctx - r.hist.len() - 1)].to_vec()).collect();
            for (x, n) in d.iter_mut().zip(allocate(&p, fixed, ms)) { x.0.truncate(n); x.2.truncate(n); }
        }
        let t0 = Instant::now();
        let mut rows = vec![];
        let row0: Vec<usize> = reqs.iter().zip(&d).map(|(r, x)| {
            let o = rows.len();
            rows.extend(std::iter::once(r.pending).chain(x.0.iter().copied()).enumerate().map(|(i, t)| (r.slot, t, r.hist.len() + i)));
            o
        }).collect();
        self.verify(m, h, &rows, None)?;
        let mut out = vec![];
        for ((r, x), &row0) in reqs.iter().zip(&d).zip(&row0) {
            let mut n = 0;
            let next = loop {
                let t = Self::token(m, h, r.slot, r.hist, row0 + n, n)?;
                if n < x.0.len() && t == x.0[n] { n += 1; } else { break t; }
            };
            self.calib[r.slot].observe(&x.2, n);
            let mut row = vec![r.pending];
            row.extend_from_slice(&x.0[..n]);
            if let (Some(l), None) = (self.lookup[r.slot].as_mut(), forced) {
                let mut after = row[1..].to_vec();
                after.push(next);
                l.observe(&after, (fixed + ms[rows.len() - 1]) / reqs.len() as f64);
            }
            s.drafted.set(s.drafted.get() + x.0.len() as u64);
            s.accepted.set(s.accepted.get() + n as u64);
            out.push(Res { row, next, nd: x.0.len(), copy: x.3, row0 });
        }
        self.inject(m, h, &rows)?;
        self.t_ver[rows.len()].0 += 1; self.t_ver[rows.len()].1 += t0.elapsed().as_secs_f64() * 1e3;
        Ok(out)
    }
    /// the rest of a round of one sequence with a tree of drafts; p: the probabilities (drafter) of its first chain
    fn round_tree(&mut self, m: &DenseModel, h: &Hip, r: &Req, t: Tree, p: &[f64], fixed: f64) -> Result<Res> {
        let s = m.sp()?;
        let (t0, pos) = (Instant::now(), r.hist.len());
        let rows: Vec<_> = t.rows.iter().map(|x| (r.slot, x.tok.unwrap_or(r.pending), pos + x.depth)).collect();
        self.verify(m, h, &rows, Some(&t.rows.iter().map(|x| x.anc).collect::<Vec<_>>()))?;
        // from the root: the row after the current one that has the token of the target
        let mut path = vec![0];
        let next = loop {
            let at = *path.last().unwrap();
            let tk = Self::token(m, h, r.slot, r.hist, at, path.len() - 1)?;
            match t.rows.iter().position(|x| x.tok == Some(tk) && x.parent == at) { Some(i) => path.push(i), None => break tk }
        };
        // the accepted rows follow each other in the cache: only a branch moves
        let k = path.iter().enumerate().take_while(|(i, x)| i == *x).count();
        if k < path.len() { s.k.kv_move(h, m.mz.as_ref().and_then(|z| z.q8.as_ref()), s.kvtab, m.hp.n_layer, m.hp.layers[0].n_head_kv, r.slot, pos + path[k], pos + k, path.len() - k)?; }
        self.calib[r.slot].observe(&p[..t.main], k - 1);
        // the features of the other rows go to later positions, where the next tokens replace them
        let mut at: Vec<_> = rows.clone();
        let mut free = pos + path.len();
        for (i, x) in at.iter_mut().enumerate() { x.2 = path.iter().position(|&j| j == i).map(|j| pos + j).unwrap_or_else(|| { free += 1; free - 1 }); }
        let row: Vec<i32> = path.iter().map(|&i| rows[i].1).collect();
        if let Some(l) = self.lookup[r.slot].as_mut() {
            let mut after = row[1..].to_vec();
            after.push(next);
            l.observe(&after, fixed + s.ms()[rows.len() - 1]);
        }
        s.drafted.set(s.drafted.get() + rows.len() as u64 - 1);
        s.accepted.set(s.accepted.get() + path.len() as u64 - 1);
        self.inject(m, h, &at)?;
        *s.path.borrow_mut() = path;
        self.t_ver[rows.len()].0 += 1; self.t_ver[rows.len()].1 += t0.elapsed().as_secs_f64() * 1e3;
        Ok(Res { row, next, nd: rows.len() - 1, copy: false, row0: 0 })
    }
}
/// capture the graphs of the verify batches of up to `t` rows, of the drafter for up to `np` sequences, and of its cache
fn warm(m: &DenseModel, h: &Hip, t: usize, np: usize) -> Result<usize> {
    let s = m.sp()?;
    let g = &mut *s.graphs.borrow_mut();
    if !g.on { return Ok(0); }
    let n0 = g.ver.len() + g.inj.len() + g.dra.len();
    for t in 1..=t.min(s.ms().len()) {
        for one in [true, false] {
            if !one && (np == 1 || !s.mm_batch(t)) { continue; }
            if let std::collections::hash_map::Entry::Vacant(e) = g.ver.entry(s.ver_key(t, one, false)) { e.insert(capture(h, || m.record_verify(h, t, one, false))?); }
        }
        if s.tree && s.on && s.mm_batch(t) {
            if let std::collections::hash_map::Entry::Vacant(e) = g.ver.entry(s.ver_key(t, true, true)) { e.insert(capture(h, || m.record_verify(h, t, true, true))?); }
        }
        if let (Some(d), std::collections::hash_map::Entry::Vacant(e)) = (&s.drafter, g.inj.entry(t)) { e.insert(capture(h, || d.record_inject(m, h, t))?); }
    }
    if let (Some(d), true) = (&s.drafter, s.on) {
        for n in 1..=np {
            let b = super::dflash::block_of(n);
            if let std::collections::hash_map::Entry::Vacant(e) = g.dra.entry(n * 100 + b) { e.insert(capture(h, || d.record_draft(m, h, n, b))?); }
        }
    }
    Ok(g.ver.len() + g.inj.len() + g.dra.len() - n0)
}

/// the round driver of the first sequence
pub struct MuseSpec { pub d: Driver, last_nd: usize, last_ng: bool }
impl SpecRound<DenseModel> for MuseSpec {
    fn new(m: &DenseModel, _h: &Hip, nd: usize, _graphs: bool) -> Result<Self> { Ok(MuseSpec { d: Driver::new(m, nd)?, last_nd: 0, last_ng: false }) }
    fn warmup(&mut self, m: &DenseModel, h: &Hip) -> Result<usize> { warm(m, h, self.d.nd + 1, 1) }
    fn round(&mut self, m: &DenseModel, h: &Hip, hist: &[i32], pending: i32, forced: Option<&[i32]>) -> Result<(Vec<i32>, i32)> {
        let r = self.d.round(m, h, &[Req { slot: 0, pending, hist }], forced)?.pop().unwrap();
        (self.last_nd, self.last_ng) = (r.nd, r.copy);
        Ok((r.row, r.next))
    }
    fn destroy(self, _h: &Hip) -> Result<()> { Ok(()) }
}
/// the decode step of several sequences (server slots)
pub struct MuseBatch { d: Driver, np: usize }
impl BatchStep<DenseModel> for MuseBatch {
    fn new(m: &DenseModel, _h: &Hip, _graphs: bool) -> Result<Self> { Ok(MuseBatch { d: Driver::new(m, 0)?, np: m.np }) }
    fn warmup(&mut self, m: &DenseModel, h: &Hip) -> Result<usize> { warm(m, h, self.np, 1) }
    fn step_opt(&mut self, m: &DenseModel, h: &Hip, reqs: &[SlotReq], _ingest_spec: bool) -> Result<Vec<i32>> { self.d.step(m, h, reqs) }
    fn destroy(self, _h: &Hip) -> Result<()> { Ok(()) }
}
/// the speculative round of several sequences: the driver chooses the number of drafts of each one (the scheduler's `nd` is not used)
pub struct MuseBatchSpec { d: Driver, np: usize, fresh: Vec<bool> }
impl BatchRound<DenseModel> for MuseBatchSpec {
    fn new(m: &DenseModel, _h: &Hip, _graphs: bool) -> Result<Self> { Ok(MuseBatchSpec { d: Driver::new(m, BMAX - 1)?, np: m.np, fresh: vec![true; m.np] }) }
    fn warmup(&mut self, m: &DenseModel, h: &Hip, _dh: Option<&()>) -> Result<usize> { warm(m, h, BMAX, self.np) }
    fn round(&mut self, m: &DenseModel, h: &Hip, reqs: &[SpecReq], _nd: usize, _dh: Option<&()>) -> Result<Vec<SpecOut>> {
        for r in reqs { if std::mem::take(&mut self.fresh[r.slot]) { self.d.begin(r.slot); } }
        let q: Vec<Req> = reqs.iter().map(|r| Req { slot: r.slot, pending: r.pending, hist: r.hist }).collect();
        Ok(self.d.round(m, h, &q, None)?.into_iter().map(|r| SpecOut { nd: r.nd, nacc: r.row.len() - 1, emitted: r.row, next: r.next, tok_off: r.row0 }).collect())
    }
    /// (as SpecDecode::spec_fixup: the scheduler gives the history to each round)
    fn fixup_slot(&mut self, m: &DenseModel, _h: &Hip, slot: usize, n_acc: usize, k_keep: usize, _sampled: bool) -> Result<()> {
        if k_keep < n_acc { m.sp()?.hist_dirty[slot].set(true); }
        Ok(())
    }
    fn sync_slot_bank0(&mut self, _m: &DenseModel, _h: &Hip, _slot: usize) -> Result<()> { Ok(()) }
    fn reset_slot_par(&mut self, slot: usize) { self.fresh[slot] = true; }
    fn destroy(self, _h: &Hip) -> Result<()> { Ok(()) }
}
impl DenseModel {
    /// the sampler of `slot` on row `row` of the verify batch, row r of its sequence (penalty window: the tokens before the row and its input token)
    fn sample_row(&self, h: &Hip, s: &SpecRt, slot: usize, hist: &[i32], row: usize, r: usize) -> Result<i32> {
        let smp = self.smp.get(slot).context("the device sampler is not set up")?;
        if r == 0 && s.hist_dirty[slot].replace(false) { smp.set_hist(h, hist)?; }
        smp.pre(h, off(s.tok.dev, row * 4))?;
        smp.sample(h, self.verify_row(row)?, off(s.next.dev, row * 4), s.stok, s.hstok.ptr)?;
        h.stream_sync()?;
        let t = unsafe { *(s.hstok.ptr as *const i32) };
        if t < 0 || t as usize >= self.hp.n_vocab { bail!("sampled token {t} outside the vocabulary"); }
        Ok(t)
    }
}

impl SpecDecode for DenseModel {
    type Round = MuseSpec;
    type Draft = ();
    const COST: crate::core::spec::ndpol::CostModel = crate::core::spec::nospec::NO_SPEC_COST; // the driver has its own (VERIFY_MS)
    fn has_mtp(&self) -> bool { self.sp.as_ref().is_some_and(|s| s.on) }
    fn spec_start(&self, _h: &Hip) -> Result<()> { let s = self.sp()?; s.drafted.set(0); s.accepted.set(0); Ok(()) }
    fn spec_end(&self, _h: &Hip) -> Result<()> { Ok(()) }
    /// The host gives the history and the pending token to each round, so only the penalty history of the sampler changes
    fn spec_fixup(&self, _h: &Hip, _nd: usize, n: usize, k: usize, _tok: i32) -> Result<()> {
        let s = self.sp()?;
        if k < n { s.hist_dirty[0].set(true); s.accepted.set(s.accepted.get() - (n - k) as u64); }
        Ok(())
    }
    fn verify_logits(&self, h: &Hip, row: usize) -> Result<Vec<f32>> {
        let mut v = vec![0u8; self.hp.n_vocab * 4];
        h.sync()?;
        h.d2h_ptr(&mut v, self.verify_row(row)?)?;
        Ok(v.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect())
    }
    fn spec_stats(&self, _h: &Hip) -> Result<(u64, u64)> { let s = self.sp()?; Ok((s.drafted.get(), s.accepted.get())) }
}
impl crate::core::spec::dvocab::DraftVocab for DenseModel {
    fn draft_prompt(&self, _h: &Hip, _d: Option<&mut ()>, _prompt: &[i32]) -> Result<()> { Ok(()) }
    fn draft_set(&self, _h: &Hip, _d: Option<&mut ()>, _ids: &[i32]) -> Result<()> { Ok(()) }
    fn draft_set_base(&self, _d: Option<&mut ()>, _base: Vec<u32>) {}
}
impl ServeSpec<DenseModel> for MuseSpec {
    fn last_nd(&self) -> usize { self.last_nd }
    fn last_ng(&self) -> bool { self.last_ng }
    fn begin_request(&mut self) { self.d.begin(0); }
    fn record_response(&mut self, out: &[i32]) { if let (Some(l), true) = (self.d.lookup[0].as_mut(), self.d.exact) { l.ng.record_response(out); } }
    fn ngram_stats(&self) -> Option<String> { self.d.lookup[0].as_ref().map(|l| l.ng.stats()) }
    fn ngram_tot(&self) -> Option<[u64; 4]> { self.d.lookup[0].as_ref().map(|l| l.ng.tot) }
    fn draft_mut(&mut self) -> Option<&mut ()> { None }
    fn draft(&self) -> Option<&()> { None }
    const BMAX: usize = BMAX;
    fn max_draft(&self) -> usize { self.d.nd }
}

/// `decode-bench --draft`: GPU time (graph replay, no readback) of the verify batches at position `pos`, of the update of the
/// drafter's cache and of a draft pass. profiled: 20 replays of the largest batch and of the drafter with the profiler stamps
pub fn bench(m: &DenseModel, h: &Hip, pos: usize, profiled: bool) -> Result<()> {
    use crate::core::prof;
    let s = m.sp()?;
    let time = |name: &str, f: &dyn Fn() -> Result<()>| -> Result<()> {
        let g = capture(h, || { if prof::seg_on() { prof::seg(h, name); } f() })?;
        for _ in 0..3 { h.graph_launch(&g)?; }
        if profiled { prof::discard(h)?; }
        let mut v = vec![];
        for _ in 0..5 { v.push(h.timed(|| { for _ in 0..4 { h.graph_launch(&g)?; } Ok(()) })? as f64 / 4.0); }
        if profiled { prof::harvest(h)?; }
        v.sort_by(f64::total_cmp);
        println!("{name}{}: {:.2} ms", if profiled { " (profiled)" } else { "" }, v[2]);
        h.graph_destroy(g)
    };
    let rows: Vec<i32> = (0..BMAX as i32).collect();
    s.tok.put(h, &rows.iter().map(|i| 1000 + 37 * i).collect::<Vec<_>>())?;
    s.pos.put(h, &rows.iter().map(|i| pos as i32 + i).collect::<Vec<_>>())?;
    s.slot.put(h, &[0; BMAX])?;
    let lim = s.ms().len();
    for t in if profiled { lim..=lim } else { 1..=lim } { time(&format!("verify {t}"), &|| m.record_verify(h, t, true, false))?; }
    if let Some(d) = &s.drafter {
        d.ipos.put(h, &rows.iter().map(|i| pos as i32 + i).collect::<Vec<_>>())?;
        d.islot.put(h, &[0; BMAX])?;
        time(&format!("inject {lim}"), &|| d.record_inject(m, h, lim))?;
        let b = super::dflash::block_of(1);
        d.start(h, &[(0, 1000, pos)], b)?;
        time("draft", &|| d.record_draft(m, h, 1, b))?;
    }
    Ok(())
}
/// the logits after each token of toks[from..], in verify batches of t tokens (`dense-forward --verify`)
pub fn verify_all(m: &DenseModel, h: &Hip, toks: &[i32], from: usize, t: usize) -> Result<Vec<Vec<f32>>> {
    let mut d = Driver::new(m, 0)?;
    let mut out = vec![];
    for (i, c) in toks[from..].chunks(t).enumerate() {
        let rows: Vec<_> = c.iter().enumerate().map(|(j, &x)| (0, x, from + i * t + j)).collect();
        d.verify(m, h, &rows, None)?;
        for r in 0..c.len() { out.push(m.verify_logits(h, r)?); }
    }
    Ok(out)
}
/// `xtx generate .. --draft GGUF|none [--draft-n N]`: each prompt with the decode steps and then with speculative rounds; the
/// tokens must be equal. `none`: no drafter; with XTX_DENSE_LOOKUP=off
/// then random drafts from the plain text (a test of the verify batch)
pub fn generate(a: &[String], h: &Hip, m: &mut DenseModel, tk: &crate::core::tok::tokenizer::Tokenizer, prompts: &[(String, Vec<i32>)], n: usize, graphs: bool) -> Result<()> {
    use crate::core::engine::{Decode, Decoder};
    let file = crate::opt(a, "--draft").context("--draft")?;
    let nd: usize = crate::opt(a, "--draft-n").map(|v| v.parse()).transpose()?.unwrap_or(BMAX - 1);
    setup(m, h, (file != "none").then_some(file), true, graphs)?;
    let m = &*m;
    let mut dec = Decoder::new(m, h, graphs)?;
    let mut sp = MuseSpec::new(m, h, nd, graphs)?;
    println!("speculative decoding: {} graph(s)", dec.warmup(m, h)? + sp.warmup(m, h)?);
    m.arena.check(h)?;
    let (mut bad, mut js, mut tot) = (0, vec![], [0f64; 5]);
    for (name, toks) in prompts {
        let start = |dec: &mut Decoder| -> Result<i32> {
            let p = toks.len();
            m.put_pos(h, 0)?;
            if p > 1 { m.prefill_at(h, 0, &toks[..p - 1], p - 1, |_, _| Ok(()))?; }
            m.set_token(h, toks[p - 1])?;
            m.set_pos(h, p - 1)?;
            dec.step(m, h, toks)?;
            m.ingest_last(h, p - 1)?;
            h.stream_sync()?;
            Ok(m.host_tok())
        };
        let (mut seq, mut plain) = (toks.clone(), vec![start(&mut dec)?]);
        let t0 = Instant::now();
        // --gaps 1: also the difference of the two largest logits of each decode step
        let (want_gaps, mut gaps) = (crate::opt(a, "--gaps") == Some("1"), vec![f32::NAN]);
        while plain.len() < n {
            seq.push(*plain.last().unwrap());
            dec.step(m, h, &seq)?;
            h.stream_sync()?;
            plain.push(m.host_tok());
            if want_gaps {
                let (mut x, mut y) = (f32::MIN, f32::MIN);
                for v in m.logits(h)? { if v > x { (x, y) = (v, x); } else if v > y { y = v; } }
                gaps.push(x - y);
            }
        }
        let ms0 = t0.elapsed().as_secs_f64() * 1e3;
        let (mut hist, mut pending) = (toks.clone(), start(&mut dec)?);
        let mut out = vec![pending];
        m.spec_start(h)?;
        sp.begin_request();
        let (mut rounds, mut r) = (0usize, 1u64);
        let t1 = Instant::now();
        while out.len() < n {
            // without a drafter: 0 to nd drafts, of which some at the end are wrong
            let forced = (m.sp()?.drafter.is_none() && sp.d.lookup[0].is_none()).then(|| {
                r = r.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let (l, wrong) = ((r >> 40) as usize % (nd + 1), (r >> 50) as usize % 3);
                let mut v: Vec<i32> = plain.iter().skip(out.len()).take(l).copied().collect();
                let k = v.len().saturating_sub(wrong);
                for x in &mut v[k..] { *x = (*x + 1) % m.hp.n_vocab as i32; }
                v
            });
            let (em, nx) = sp.round(m, h, &hist, pending, forced.as_deref())?;
            hist.extend_from_slice(&em);
            out.extend_from_slice(&em[1..]);
            out.push(nx);
            pending = nx;
            rounds += 1;
        }
        let ms1 = t1.elapsed().as_secs_f64() * 1e3;
        let (dr, ac) = m.spec_stats(h)?;
        let got = out.len();
        out.truncate(n);
        let same = out.iter().zip(&plain).take_while(|(a, b)| a == b).count();
        if same != n { bad += 1; }
        println!("{name}: {} | plain {:.1} tok/s, speculative {:.1} tok/s, {:.2} tokens per round, {ac} of {dr} drafts accepted", if same == n { "IDENTICAL".into() } else { format!("DIFFERENT at token {same}{}", gaps.get(same).map(|g| format!(" (gap {g:.3}; smaller gaps before it: {})", gaps[1..same].iter().filter(|x| *x < g).count())).unwrap_or_default()) },
                 (n - 1) as f64 / ms0 * 1e3, (got - 1) as f64 / ms1 * 1e3, (got - 1) as f64 / rounds as f64);
        for (t, x) in tot.iter_mut().zip([(n - 1) as f64, ms0, (got - 1) as f64, ms1, rounds as f64]) { *t += x; }
        js.push(serde_json::json!({"name": name, "prompt_ids": toks, "ids": out, "text": tk.decode(&out)}));
        m.arena.check(h)?;
    }
    for (t, (c, ms)) in sp.d.t_ver.iter().enumerate().filter(|x| x.1.0 > 0) { println!("verify {t} tokens: {c} rounds, {:.2} ms", ms / *c as f64); }
    if sp.d.t_dra.0 > 0 { println!("acceptance by probability of the drafter {EDGE:?}: {}", sp.d.calib[0].n.iter().zip(&sp.d.calib[0].acc).map(|(n, a)| format!("{}/{} = {:.3} ({a:.3})", n.1, n.0, n.1 as f64 / n.0.max(1) as f64)).collect::<Vec<_>>().join(", ")); }
    if sp.d.t_dra.0 > 0 { println!("draft: {} passes, {:.2} ms", sp.d.t_dra.0, sp.d.t_dra.1 / sp.d.t_dra.0 as f64); }
    println!("TOTAL: plain {:.1} tok/s, speculative {:.1} tok/s, {:.2} tokens per round", tot[0] / tot[1] * 1e3, tot[2] / tot[3] * 1e3, tot[2] / tot[4]);
    if let Some(f) = crate::opt(a, "--out-json") { std::fs::write(f, serde_json::to_string_pretty(&js)?)?; }
    sp.destroy(h)?;
    dec.destroy(h)?;
    if bad > 0 && !m.sp()?.exact { println!("SPECULATIVE: {bad} of {} prompts differ from the decode steps (XTX_DENSE_VERIFY=exact: no difference)", prompts.len()); return Ok(()); }
    if bad > 0 { bail!("speculative decoding: {bad} of {} prompts differ from the decode steps", prompts.len()); }
    println!("SPECULATIVE = PLAIN: {} prompts", prompts.len());
    Ok(())
}

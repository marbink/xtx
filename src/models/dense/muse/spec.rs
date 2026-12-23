//! Speculative decoding of Muse-Glimmer: the verify batch (`record_verify`: the decode step for 2 to 16 tokens), the round
//! driver of the server and of `generate --draft`, and the speculative traits of core::engine for the dense model.
//! The drafts come from the DFlash2 drafter (dflash.rs) or from the text (`Lookup`: the tokens that followed the same words
//! before, core::spec::ngdraft), whichever gives more expected tokens per ms. A verify batch
//! of 4 tokens or less is bit-exact equal to the decode steps of the same tokens (the GEMVs over several tokens and the
//! attention compute each token as the one-token kernels). A larger batch uses the 16-token products (Mm16, f16 activations as
//! in the prefill): at a near tie of two tokens the output can be different. XTX_DENSE_VERIFY=exact: batches of 8 tokens or less,
//! all bit-exact. Sampled requests: the device sampler samples the verify rows one after the other
//! (its random numbers depend on the position), up to the first token that is not the draft.
//! The host drives a round: drafts -> verify graph -> accept -> the features of the verified tokens into the drafter's cache.
use super::super::kernels::RopeArgs;
use super::super::model::{Arena, DenseModel, Mat};
use super::dflash::Drafter;
use super::forward::{fused, MuseRt};
use crate::core::engine::{SpecDecode, SpecRound};
use crate::core::hip::{Args, DevBuf, Graph, Hip, Kernel, Module};
use crate::core::quant::gemv::Xq;
use crate::core::serve::engine::ServeSpec;
use crate::core::spec::ngdraft::{NgCost, NgDraft};
use anyhow::{bail, Context, Result};
use std::cell::Cell;
use std::ffi::c_void;
use std::time::Instant;

pub(super) type P = *mut c_void;
pub(super) fn off(p: P, b: usize) -> P { unsafe { (p as *mut u8).add(b) as P } }
/// most tokens of a verify batch: the pending token and 15 drafts
pub const BMAX: usize = 16;
/// most tokens of a verify batch with the core GEMVs (bit-exact equal to the decode steps); larger batches use Mm16
const GEMV_MAX: usize = 4;
/// the same limit in the exact mode (XTX_DENSE_VERIFY=exact): no Mm16
const EXACT_MAX: usize = 8;
/// splits of the verify attention: as the decode step (the partial sums must be the same)
const NS: usize = super::forward::DEC_SPLITS;
/// values per workgroup of the top-k kernels
const TOPK_CHUNK: usize = 8192;

pub struct SpecKernels { _m: Module, ver: Kernel, blk: Kernel, merge_gate: Kernel, merge: Kernel, merge_gate_h: Kernel, swiglu: Kernel, swiglu_h: Kernel, tap_h: Kernel,
                         top1: Kernel, top16: Kernel, conv: Kernel, rope: Kernel }
/// arguments of the attention over t tokens (q rows of q_stride floats)
pub struct AttnT { pub q: P, pub q_stride: usize, pub kc: P, pub vc: P, pub kv_ctx: usize, pub win: usize, pub pos: P, pub scale: f32, pub op: P, pub ml: P, pub ns: usize,
                   pub n_kv: usize, pub gate: P, pub out: P, pub t: usize }
fn fbits(v: f32) -> i64 { v.to_bits() as i64 }
impl SpecKernels {
    pub fn load(h: &Hip) -> Result<Self> {
        let m = h.load_module(&std::fs::read("kernels/dense_muse_spec.hsaco").context("kernels/dense_muse_spec.hsaco (run ./build.sh)")?)?;
        let k = |n: &str| h.kernel(&m, n);
        Ok(SpecKernels { ver: k("dn_mattn_ver_d128_g16")?, blk: k("dn_mattn_blk_d128_g4")?, merge_gate: k("dn_sp_merge_gate")?, merge: k("dn_sp_merge")?,
            merge_gate_h: k("dn_sp_merge_gate_h")?, swiglu: k("dn_sp_swiglu")?, swiglu_h: k("dn_sp_swiglu_h")?, tap_h: k("dn_sp_tap_h")?, top1: k("dn_sp_top1")?, top16: k("dn_sp_top16")?,
            conv: k("dn_df_conv")?, rope: k("dn_df_rope_kv_d128")?, _m: m })
    }
    /// attention of t tokens with the gated merge: `block` false = causal, 16 heads per KV head (the target); true = a block
    /// without a causal limit, 4 heads per KV head (the drafter; op and ml have room for t rounded up to 4). f16_out: `out` is f16
    /// (the target only)
    pub fn attn(&self, h: &Hip, a: &AttnT, block: bool, f16_out: bool) -> Result<()> {
        if a.t == 0 || a.ns == 0 || a.gate.is_null() != block || (block && (a.win == 0 || f16_out)) { bail!("speculative attention: {} tokens, {} splits, window {}", a.t, a.ns, a.win); }
        let (k, z, nh) = if block { (&self.blk, a.t.div_ceil(4), a.n_kv * 4) } else { (&self.ver, a.t, a.n_kv * 16) };
        h.run(k, (a.n_kv as u32, a.ns as u32, z as u32), 128, &mut Args::new().ptr(a.q).i32(a.q_stride as i32).ptr(a.kc).ptr(a.vc).i32(a.kv_ctx as i32)
            .i32(a.win as i32).ptr(a.pos).i64(fbits(a.scale)).ptr(a.op).ptr(a.ml).i32(a.t as i32))?;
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
    pub fn conv(&self, h: &Hip, x: P, dynamic: P, base: P, y: P, n: usize, side: i32, t: usize) -> Result<()> {
        h.run(&self.conv, (n.div_ceil(256) as u32, t as u32, 1), 256, &mut Args::new().ptr(x).ptr(dynamic).ptr(base).ptr(y).i32(n as i32).i32(side))
    }
    /// RoPE "neox" and the KV store (head dim 128): the fields of RopeArgs; n_head 0 = K and V only
    pub fn rope(&self, h: &Hip, a: &RopeArgs) -> Result<()> {
        if a.n_rot != 128 || !a.ff.is_null() { bail!("dn_df_rope_kv: n_rot {}", a.n_rot); }
        h.run(&self.rope, ((a.n_head + a.n_kv) as u32, a.t as u32, 1), 64, &mut Args::new().ptr(a.q).i32(a.q_stride as i32).ptr(a.k).ptr(a.v)
            .i32(a.kv_stride as i32).ptr(a.kc).ptr(a.vc).i32(a.kv_ctx as i32).ptr(a.pos).i64(fbits(a.theta_scale)).i32(a.n_head as i32))
    }
}
/// matrix products for 1 to 16 tokens (kernels/models/dense/muse/mm16.hip): f16 activations, the same bits per token in each batch
pub struct Mm16 { _m: Module, k: Vec<(crate::core::gguf::QType, Kernel)> }
impl Mm16 {
    pub fn load(h: &Hip) -> Result<Self> {
        use crate::core::gguf::QType::*;
        let m = h.load_module(&std::fs::read("kernels/dense_muse_mm.hsaco").context("kernels/dense_muse_mm.hsaco (run ./build.sh)")?)?;
        let k = [Q4K, IQ3S, IQ3XXS, IQ2S, Q5K].into_iter().map(|q| Ok((q, h.kernel(&m, &format!("dn_mm16_{}", q.kname().unwrap()))?))).collect::<Result<_>>()?;
        Ok(Mm16 { _m: m, k })
    }
    /// y [t][ldy] f32 = the products of the f16 rows x [t][ldx] with the rows of m
    #[allow(clippy::too_many_arguments)]
    pub fn run(&self, h: &Hip, m: &Mat, x: P, ldx: usize, y: P, ldy: usize, t: usize) -> Result<()> {
        if !(1..=16).contains(&t) || m.rows % 16 != 0 || m.k % 256 != 0 { bail!("mm16: {t} tokens, matrix {} x {}", m.rows, m.k); }
        let k = &self.k.iter().find(|x| x.0 == m.q).with_context(|| format!("mm16: no kernel for {:?}", m.q))?.1;
        h.run(k, ((m.rows / 16) as u32, 1, 1), 256, &mut Args::new().ptr(m.w).i32(m.k as i32).ptr(x).i32(ldx as i32).ptr(y).i32(ldy as i32).i32(t as i32))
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
    pub tok: Feed, pub pos: Feed,
    /// positions pos + 1 .. pos + BMAX (the RNG positions of the sampler)
    pub next: Feed,
    x: P, xn: P, qkv: P, g: P, op: P, ml: P, att: P, t: P, gu: P, act: P, pub logits: P,
    xqe: (P, P), xqa: (P, P), xqf: (P, P),
    top: DevBuf,
    /// the token that the sampler gives for a verify row
    stok: P, hstok: DevBuf,
    pub drafter: Option<Drafter>,
    /// the request samples; the penalty history has tokens that a grammar correction removed
    pub samp: Cell<bool>, hist_dirty: Cell<bool>,
    drafted: Cell<u64>, accepted: Cell<u64>,
}

impl SpecRt { fn ms(&self) -> &'static [f64] { if self.exact { &EXACT_MS } else { &VERIFY_MS } } }
pub fn xq(b: (P, P), n: usize) -> Xq { Xq { q: DevBuf { ptr: b.0, bytes: n }, d: DevBuf { ptr: b.1, bytes: n / 8 }, n } }

/// the buffers of speculative decoding (before the decode graph is captured: with a drafter the decode step keeps the features)
pub fn setup(m: &mut DenseModel, h: &Hip, draft: Option<&str>) -> Result<()> {
    let hp = m.hp.clone();
    if m.mz.is_none() { bail!("speculative decoding: architecture {} has no verify batch", hp.arch); }
    let (e, ff, nv, qd) = (hp.n_embd, hp.n_ff, hp.n_vocab, hp.n_head * hp.head_dim);
    let qkvn = qd + 2 * hp.layers[0].n_head_kv * hp.head_dim;
    let (k, mm) = (SpecKernels::load(h)?, Mm16::load(h)?);
    let exact = std::env::var("XTX_DENSE_VERIFY").as_deref() == Ok("exact");
    let drafter = match draft { Some(f) => Some(Drafter::load(m, h, f)?), None => None };
    let ar = &mut m.arena;
    let (tok, pos, next) = (Feed::new(h, ar, BMAX, "ver_tok")?, Feed::new(h, ar, 1, "ver_pos")?, Feed::new(h, ar, BMAX, "ver_next")?);
    let mut f = |n: usize, name: &str| ar.alloc(h, BMAX * n * 4, name);
    let (x, xn, qkv, g) = (f(e, "ver_x")?, f(e, "ver_xn")?, f(qkvn, "ver_qkv")?, f(qd, "ver_gate")?);
    let (op, ml) = (f(hp.n_head * NS * hp.head_dim, "ver_op")?, f(hp.n_head * NS * 2, "ver_ml")?);
    let (att, t, gu, act, logits) = (f(qd, "ver_att")?, f(e, "ver_t")?, f(2 * ff, "ver_gu")?, f(ff, "ver_act")?, f(nv, "ver_logits")?);
    let mut xq2 = |n: usize, name: &str| -> Result<(P, P)> { Ok((ar.alloc(h, BMAX * n, &format!("{name}_q"))?, ar.alloc(h, BMAX * n / 8, &format!("{name}_d"))?)) };
    let (xqe, xqa, xqf) = (xq2(e, "ver_xqe")?, xq2(qd, "ver_xqa")?, xq2(ff, "ver_xqf")?);
    let stok = ar.alloc(h, 4, "ver_stok")?;
    m.sp = Some(SpecRt { k, mm, exact, tok, pos, next, x, xn, qkv, g, op, ml, att, t, gu, act, logits, xqe, xqa, xqf, top: h.host_alloc(topk_bytes(nv, 1, BMAX))?,
        stok, hstok: h.host_alloc(64)?, drafter, samp: Cell::new(false), hist_dirty: Cell::new(false), drafted: Cell::new(0), accepted: Cell::new(0) });
    Ok(())
}

impl DenseModel {
    pub(super) fn sp(&self) -> Result<&SpecRt> { self.sp.as_ref().context("speculative decoding is not set up") }
    /// GEMV of t rows (q8 activations in b, rows of m.k values) -> y [t][ytok]
    pub(super) fn mvb(&self, h: &Hip, m: &Mat, b: (P, P), y: P, ytok: usize, t: usize) -> Result<()> {
        self.qk.gemvb_raw(h, m.q, m.w, m.k, m.rows, b.0, b.1, y, t, m.k, ytok).map(|_| ())
    }
    pub(super) fn quant_t(&self, h: &Hip, x: P, b: (P, P), n: usize) -> Result<()> { self.qk.quantize(h, &DevBuf { ptr: x, bytes: 4 * n }, &xq(b, n)) }

    /// The decode step (record_muse) for the t tokens of sp.tok at the positions sp.pos ..: the same operations per token.
    /// Results: the capped logits of each row, the largest one of each row (host), the features for the drafter.
    /// Up to GEMV_MAX tokens the matrices use the core GEMVs with q8 activations: bit-exact equal to the decode steps. Larger
    /// batches use Mm16 with f16 activations (as the prefill): the rounding is different, so a near tie can give another token
    pub fn record_verify(&self, h: &Hip, t: usize) -> Result<()> {
        let (s, mz): (&SpecRt, &MuseRt) = (self.sp()?, self.mz.as_ref().context("muse")?);
        let mm = t > if s.exact { EXACT_MAX } else { GEMV_MAX };
        let hp = &self.hp;
        let (e, d, ff, nv, nkv) = (hp.n_embd, hp.head_dim, hp.n_ff, hp.n_vocab, hp.layers[0].n_head_kv);
        let (qd, kd) = (hp.n_head * d, nkv * d);
        let w = qd + 2 * kd;
        // the norm before a group of products and its activations; the products of these activations
        let norm = |x: P, wt: P| -> Result<()> {
            if mm { return self.k.rmsnorm_h(h, x, wt, s.xn, e, t, hp.eps); }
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
            match fused(&[&lw.q, &lw.k, &lw.v]) {
                Some(m) => mul(&m, s.xn, s.xqe, s.qkv, w)?,
                None => for (m, y) in [(&lw.q, s.qkv), (&lw.k, kp), (&lw.v, vp)] { mul(m, s.xn, s.xqe, y, w)?; },
            }
            mul(&mw.gate, s.xn, s.xqe, s.g, qd)?;
            mz.k.rmsnorm_heads(h, s.qkv, w, qd, mw.q_norm, mw.k_norm, hp.n_head, nkv, d, t, hp.eps)?;
            self.k.rope_kv(h, d, &RopeArgs { q: s.qkv, q_stride: w, k: kp, v: vp, kv_stride: w, kc, vc, kv_ctx, pos: s.pos.dev, ff: std::ptr::null_mut(),
                theta_scale: self.ts, n_rot: if lh.rope { hp.n_rot } else { 0 }, n_head: hp.n_head, n_kv: nkv, t })?;
            s.k.attn(h, &AttnT { q: s.qkv, q_stride: w, kc, vc, kv_ctx, win: lh.window.unwrap_or(0), pos: s.pos.dev, scale: self.scale, op: s.op, ml: s.ml,
                ns: NS, n_kv: nkv, gate: s.g, out: s.att, t }, false, mm)?;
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
    pub(in crate::models::dense) fn set_samp(&self, on: bool) { if let Some(s) = &self.sp { s.samp.set(on); s.hist_dirty.set(false); } }
    pub(in crate::models::dense) fn verify_row(&self, r: usize) -> Result<P> {
        if r >= BMAX { bail!("verify row {r} >= {BMAX}"); }
        Ok(off(self.sp()?.logits, r * self.hp.n_vocab * 4))
    }
    /// the KV cache of the drafter for the prompt cache: the full rings (`ring`), or the first pos tokens of ctx slots
    pub(in crate::models::dense) fn draft_kv(&self, ring: bool, pos: usize) -> Vec<(P, usize)> {
        let Some(d) = self.sp.as_ref().and_then(|s| s.drafter.as_ref()) else { return vec![] };
        let is_ring = d.kv_ctx != self.ctx;
        if ring != is_ring { return vec![]; }
        let row = self.hp.head_dim * 2;
        if ring { return d.kv().into_iter().map(|p| (p, d.n_kv() * d.kv_ctx * row)).collect(); }
        d.kv().into_iter().flat_map(|p| (0..d.n_kv()).map(move |i| (off(p, i * d.kv_ctx * row), pos.min(d.kv_ctx) * row))).collect()
    }
    /// after the decode step of the last prompt token at position pos: its features into the drafter's cache
    pub fn ingest_last(&self, h: &Hip, pos: usize) -> Result<()> {
        match &self.sp()?.drafter { Some(d) => { d.ipos.put(h, &[pos as i32])?; d.record_inject(self, h, 1) } None => Ok(()) }
    }
}

/// time of a verify batch of 1 to BMAX tokens and of the drafter (ms, graph replay at depth 4k): only the choice of the number
/// of drafts uses it, so a wrong value costs speed and never changes the output
const VERIFY_MS: [f64; BMAX] = [19.7, 20.8, 22.5, 27.0, 30.7, 31.0, 31.3, 31.6, 31.9, 32.3, 32.6, 32.9, 33.3, 33.7, 34.0, 34.3];
const EXACT_MS: [f64; EXACT_MAX] = [19.7, 20.8, 22.5, 27.0, 32.1, 40.0, 42.3, 47.4];
const DRAFT_MS: f64 = 5.9;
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

/// the round driver
pub struct MuseSpec {
    pub calib: Calib, exact: bool,
    nd: usize, graphs: bool,
    ver: Vec<Option<Graph>>, inj: Vec<Option<Graph>>, dra: Option<Graph>,
    last_nd: usize, last_ng: bool,
    /// drafts from the text (None: XTX_DENSE_LOOKUP=off)
    pub lookup: Option<Lookup>,
    /// rounds and time (ms) per verify batch size, and of the drafts (tools: `generate --draft`)
    pub t_ver: [(u64, f64); BMAX + 1], pub t_dra: (u64, f64),
}
impl MuseSpec {
    fn capture(h: &Hip, f: impl FnOnce() -> Result<()>) -> Result<Graph> {
        h.begin_capture()?;
        let r = f();
        let g = h.end_capture()?;
        if let Err(e) = r { let _ = h.graph_destroy(g); return Err(e); }
        Ok(g)
    }
    fn verify(&mut self, m: &DenseModel, h: &Hip, t: usize) -> Result<()> {
        if !self.graphs { return m.record_verify(h, t); }
        if self.ver[t].is_none() { self.ver[t] = Some(Self::capture(h, || m.record_verify(h, t))?); }
        h.graph_launch(self.ver[t].as_ref().unwrap())
    }
    fn inject(&mut self, m: &DenseModel, h: &Hip, d: &Drafter, t: usize) -> Result<()> {
        if !self.graphs { return d.record_inject(m, h, t); }
        if self.inj[t].is_none() { self.inj[t] = Some(Self::capture(h, || d.record_inject(m, h, t))?); }
        h.graph_launch(self.inj[t].as_ref().unwrap())
    }
    /// the drafts after `pending` at position pos and their probabilities
    fn draft(&mut self, m: &DenseModel, h: &Hip, d: &Drafter, pending: i32, pos: usize) -> Result<(Vec<i32>, Vec<f64>)> {
        let t0 = Instant::now();
        d.start(h, pending, pos)?;
        if self.graphs {
            if self.dra.is_none() { self.dra = Some(Self::capture(h, || d.record_draft(m, h))?); }
            h.graph_launch(self.dra.as_ref().unwrap())?;
        } else { d.record_draft(m, h)?; }
        let r = d.finish(h, pending)?;
        self.t_dra.0 += 1; self.t_dra.1 += t0.elapsed().as_secs_f64() * 1e3;
        Ok(r)
    }
}
impl SpecRound<DenseModel> for MuseSpec {
    fn new(m: &DenseModel, _h: &Hip, nd: usize, graphs: bool) -> Result<Self> {
        m.sp()?;
        let none = || (0..=BMAX).map(|_| None).collect::<Vec<Option<Graph>>>();
        Ok(MuseSpec { calib: Calib::new(), exact: m.sp()?.exact, nd: nd.min(BMAX - 1), graphs, ver: none(), inj: none(), dra: None, last_nd: 0, last_ng: false,
            lookup: (nd > 0 && std::env::var("XTX_DENSE_LOOKUP").as_deref() != Ok("off")).then(|| Lookup::new(nd.min(7))), t_ver: [(0, 0.0); BMAX + 1], t_dra: (0, 0.0) })
    }
    fn warmup(&mut self, m: &DenseModel, h: &Hip) -> Result<usize> {
        if !self.graphs { return Ok(0); }
        let d = m.sp()?.drafter.as_ref();
        for t in 1..=(self.nd + 1).min(m.sp()?.ms().len()) {
            self.ver[t] = Some(Self::capture(h, || m.record_verify(h, t))?);
            if let Some(d) = d { self.inj[t] = Some(Self::capture(h, || d.record_inject(m, h, t))?); }
        }
        if let Some(d) = d { self.dra = Some(Self::capture(h, || d.record_draft(m, h))?); }
        Ok((self.nd + 1).min(m.sp()?.ms().len()) * (1 + d.is_some() as usize) + d.is_some() as usize)
    }
    fn round(&mut self, m: &DenseModel, h: &Hip, hist: &[i32], pending: i32, forced: Option<&[i32]>) -> Result<(Vec<i32>, i32)> {
        let s = m.sp()?;
        let pos = hist.len();
        if pos >= m.ctx { bail!("speculative round at position {pos} (ctx {})", m.ctx); }
        let room = (m.ctx - pos - 1).min(self.nd).min(s.ms().len() - 1);
        let copy = if forced.is_none() { self.lookup.as_mut().and_then(|l| l.propose(hist, pending, room, s.ms())) } else { None };
        self.last_ng = copy.is_some();
        let mut model_ms = 0.0;
        let mut probs = vec![];
        let drafts: Vec<i32> = match (copy.as_deref().or(forced), &s.drafter) {
            (Some(f), _) => f[..f.len().min(room)].to_vec(),
            (None, Some(d)) if room > 0 && pos + super::dflash::BLOCK <= m.ctx => {
                let (mut ids, p) = self.draft(m, h, d, pending, pos)?;
                ids.truncate(choose(&self.calib.map(&p[..p.len().min(room)]), DRAFT_MS, s.ms()).0);
                probs = p[..ids.len()].to_vec();
                model_ms = DRAFT_MS;
                ids
            }
            _ => vec![],
        };
        let t = drafts.len() + 1;
        let t0 = Instant::now();
        let mut row = vec![pending];
        row.extend_from_slice(&drafts);
        s.tok.put(h, &row)?;
        s.pos.put(h, &[pos as i32])?;
        if s.samp.get() { s.next.put(h, &(1..=t as i32).map(|i| pos as i32 + i).collect::<Vec<_>>())?; }
        self.verify(m, h, t)?;
        h.stream_sync()?;
        let mut n = 0;
        let next = loop {
            let tk = if s.samp.get() { m.sample_row(h, s, hist, n)? } else {
                topk_row(s.top.ptr, m.hp.n_vocab, 1, n).first().context("verify batch: no finite logit")?.0
            };
            if n < drafts.len() && tk == drafts[n] { n += 1; } else { break tk; }
        };
        if let Some(d) = &s.drafter { d.ipos.put(h, &[pos as i32])?; self.inject(m, h, d, t)?; }
        self.t_ver[t].0 += 1; self.t_ver[t].1 += t0.elapsed().as_secs_f64() * 1e3;
        s.drafted.set(s.drafted.get() + drafts.len() as u64);
        s.accepted.set(s.accepted.get() + n as u64);
        self.last_nd = drafts.len();
        self.calib.observe(&probs, n);
        row.truncate(n + 1);
        if let (Some(l), None) = (self.lookup.as_mut(), forced) {
            let mut after = row[1..].to_vec();
            after.push(next);
            l.observe(&after, model_ms + s.ms()[t - 1]);
        }
        Ok((row, next))
    }
    fn destroy(self, h: &Hip) -> Result<()> {
        for g in self.ver.into_iter().chain(self.inj).chain([self.dra]).flatten() { h.graph_destroy(g)?; }
        Ok(())
    }
}
impl DenseModel {
    /// the sampler on verify row r (penalty window: the tokens before the row and its input token)
    fn sample_row(&self, h: &Hip, s: &SpecRt, hist: &[i32], r: usize) -> Result<i32> {
        let smp = self.smp.as_ref().context("the device sampler is not set up")?;
        if r == 0 && s.hist_dirty.replace(false) { smp.set_hist(h, hist)?; }
        smp.pre(h, off(s.tok.dev, r * 4))?;
        smp.sample(h, self.verify_row(r)?, off(s.next.dev, r * 4), s.stok, s.hstok.ptr)?;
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
    fn has_mtp(&self) -> bool { self.sp.is_some() }
    fn spec_start(&self, _h: &Hip) -> Result<()> { let s = self.sp()?; s.drafted.set(0); s.accepted.set(0); Ok(()) }
    fn spec_end(&self, _h: &Hip) -> Result<()> { Ok(()) }
    /// The host gives the history and the pending token to each round, so only the penalty history of the sampler changes
    fn spec_fixup(&self, _h: &Hip, _nd: usize, n: usize, k: usize, _tok: i32) -> Result<()> {
        let s = self.sp()?;
        if k < n { s.hist_dirty.set(true); s.accepted.set(s.accepted.get() - (n - k) as u64); }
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
    /// The size of a verify batch can change the text at a near tie (not in the exact mode). So the rounds of a request depend on
    /// this request only: the averages start again, and earlier answers are a source of drafts in the exact mode only
    fn begin_request(&mut self) { self.calib.acc = CAL0; if let Some(l) = self.lookup.as_mut() { l.begin(); } }
    fn record_response(&mut self, out: &[i32]) { if let (Some(l), true) = (self.lookup.as_mut(), self.exact) { l.ng.record_response(out); } }
    fn ngram_stats(&self) -> Option<String> { self.lookup.as_ref().map(|l| l.ng.stats()) }
    fn ngram_tot(&self) -> Option<[u64; 4]> { self.lookup.as_ref().map(|l| l.ng.tot) }
    fn draft_mut(&mut self) -> Option<&mut ()> { None }
    fn draft(&self) -> Option<&()> { None }
    const BMAX: usize = BMAX;
    fn max_draft(&self) -> usize { self.nd }
}

/// `xtx generate .. --draft GGUF|none [--draft-n N]`: each prompt with the decode steps and then with speculative rounds; the
/// tokens must be equal. `none`: no drafter; with XTX_DENSE_LOOKUP=off
/// then random drafts from the plain text (a test of the verify batch)
pub fn generate(a: &[String], h: &Hip, m: &mut DenseModel, tk: &crate::core::tok::tokenizer::Tokenizer, prompts: &[(String, Vec<i32>)], n: usize, graphs: bool) -> Result<()> {
    use crate::core::engine::{Decode, Decoder};
    let file = crate::opt(a, "--draft").context("--draft")?;
    let nd: usize = crate::opt(a, "--draft-n").map(|v| v.parse()).transpose()?.unwrap_or(BMAX - 1);
    setup(m, h, (file != "none").then_some(file))?;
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
            let forced = (m.sp()?.drafter.is_none() && sp.lookup.is_none()).then(|| {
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
    for (t, (c, ms)) in sp.t_ver.iter().enumerate().filter(|x| x.1.0 > 0) { println!("verify {t} tokens: {c} rounds, {:.2} ms", ms / *c as f64); }
    if sp.t_dra.0 > 0 { println!("acceptance by probability of the drafter {EDGE:?}: {}", sp.calib.n.iter().zip(&sp.calib.acc).map(|(n, a)| format!("{}/{} = {:.3} ({a:.3})", n.1, n.0, n.1 as f64 / n.0.max(1) as f64)).collect::<Vec<_>>().join(", ")); }
    if sp.t_dra.0 > 0 { println!("draft: {} passes, {:.2} ms", sp.t_dra.0, sp.t_dra.1 / sp.t_dra.0 as f64); }
    println!("TOTAL: plain {:.1} tok/s, speculative {:.1} tok/s, {:.2} tokens per round", tot[0] / tot[1] * 1e3, tot[2] / tot[3] * 1e3, tot[2] / tot[4]);
    if let Some(f) = crate::opt(a, "--out-json") { std::fs::write(f, serde_json::to_string_pretty(&js)?)?; }
    sp.destroy(h)?;
    dec.destroy(h)?;
    if bad > 0 && !m.sp()?.exact { println!("SPECULATIVE: {bad} of {} prompts differ from the decode steps (XTX_DENSE_VERIFY=exact: no difference)", prompts.len()); return Ok(()); }
    if bad > 0 { bail!("speculative decoding: {bad} of {} prompts differ from the decode steps", prompts.len()); }
    println!("SPECULATIVE = PLAIN: {} prompts", prompts.len());
    Ok(())
}

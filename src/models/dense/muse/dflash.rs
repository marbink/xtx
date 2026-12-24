//! The DFlash2 drafter of Muse-Glimmer (GGUF arch `dflash`; reference: llama.cpp 63cce87, src/models/dflash.cpp and
//! dflash2.cpp). A block model with 5 layers that uses the embedding table and the LM head of the target. Its KV cache (window
//! 2048) holds the target's features: for each token, the inputs of 5 target layers go through `fc` and a norm to K and V of
//! each layer (`record_inject`, `inject_prefill`). A draft (`record_draft`) is one pass over the block [pending token, mask,
//! mask, ..] without a causal limit, with a convolution along the block around the attention and the FFN. The selector then
//! walks over the block: 16 candidates per position, score = logit + successor . (predecessor * gate). The walk runs on
//! the host (one row of 16 products per position); its tables (2 x 103 MB) are in host RAM.
use super::super::kernels::RopeArgs;
use super::super::model::{kv_slots, DenseModel, Mat, Pre};
use super::spec::{off, topk_bytes, topk_row, AttnT, Feed, SpecKernels, P};
use crate::core::gemm::Gemm;
use crate::core::gguf::{Gguf, QType};
use crate::core::hip::{DevBuf, Hip};
use crate::core::rope::theta_scale;
use anyhow::{bail, Context, Result};

/// tokens of a draft pass (blocks of a pending token and masks). One sequence: one block of 16, as in the training
pub const BLOCK: usize = 16;
/// tokens of the block of each sequence when n sequences share a draft pass (a multiple of 4: the kernel dn_mattn_blk)
pub fn block_of(n: usize) -> usize { match n { 1 => 16, 2 => 8, _ => 4 } }
const TOP_K: usize = 16;
const NS: usize = 16;
const D: usize = 128;
/// scale of the f16 features of the prefill (large values of the residual stream must fit in f16; the norm after `fc` removes it)
const TAP_SCALE: f32 = 1.0 / 64.0;

struct Layer { attn_norm: P, q_norm: P, k_norm: P, ffn_norm: P, qkv: Mat, kv: Mat, o: Mat, gu: Mat, down: Mat,
               attn_base: P, attn_proj: Mat, ffn_base: P, ffn_proj: Mat, kc: P, vc: P }

pub struct Drafter {
    taps: Vec<usize>,
    fc: Mat, enc_norm: P, out_norm: P, sel_hidden: Mat,
    layers: Vec<Layer>,
    n_head: usize, n_kv: usize, ff: usize, eps: f32, ts: f32, mask: i32, win: usize, rank: usize,
    pub kv_ctx: usize,
    /// features of a verify batch [BLOCK][taps * n_embd] and of a prefill chunk [ub][taps * n_embd], f16
    feat: P, feat16: P,
    /// f16 activations of a product [BLOCK][n_ff]
    h16: P,
    x: P, xn: P, xc: P, dynamic: P, qkv: P, att: P, op: P, ml: P, t: P, gu: P, logits: P, gate: P,
    /// rows of a draft pass: token, position, sequence
    tok: Feed, dpos: Feed, dslot: Feed,
    /// rows of an inject: position, sequence
    pub ipos: Feed, pub islot: Feed,
    top: DevBuf, hgate: DevBuf,
    /// selector tables (BF16, rows of `rank` values)
    pred: Vec<u8>, succ: Vec<u8>,
}

fn key(g: &Gguf, k: &str) -> Result<usize> { g.get_u(&format!("dflash.{k}")).map(|x| x as usize).with_context(|| format!("dflash.{k} missing")) }
fn keyf(g: &Gguf, k: &str) -> Result<f32> { g.get_f(&format!("dflash.{k}")).map(|x| x as f32).with_context(|| format!("dflash.{k} missing")) }

fn bf16_row(t: &[u8], id: i32, n: usize) -> impl Iterator<Item = f32> + '_ {
    t[id as usize * n * 2..][..n * 2].chunks_exact(2).map(|b| f32::from_bits((u16::from_le_bytes([b[0], b[1]]) as u32) << 16))
}

/// device bytes that a drafter needs (weights without the selector tables, KV cache, buffers of a chunk of ub tokens)
pub fn need_bytes(file: &str, ctx: usize, ub: usize, ring: bool) -> Result<usize> {
    let g = Gguf::open(file)?;
    let w: u64 = g.tensors.iter().filter(|t| !t.name.starts_with("selector_pre") && !t.name.starts_with("selector_suc")).map(|t| t.n_bytes()).sum();
    let (e, nl) = (key(&g, "embedding_length")?, key(&g, "block_count")?);
    let kv = nl * 2 * key(&g, "attention.head_count_kv")? * D * 2 * kv_slots(Some(2048), ctx, ub, ring);
    Ok(w as usize + kv + ub * 5 * e * 2 + (64 << 20))
}

/// the sequences of t rows: a device list, or one sequence for all (and consecutive positions)
#[derive(Clone, Copy)]
enum Rows { Of(P), One(usize) }

impl Drafter {
    pub fn load(m: &mut DenseModel, h: &Hip, file: &str) -> Result<Self> {
        let g = Gguf::open(file)?;
        let arch = g.get_s("general.architecture").unwrap_or("?");
        if arch != "dflash" { bail!("{file}: architecture {arch} (a dflash drafter is necessary)"); }
        let u = |k: &str| key(&g, k);
        let (e, ff, n_head, n_kv, nl) = (u("embedding_length")?, u("feed_forward_length")?, u("attention.head_count")?, u("attention.head_count_kv")?, u("block_count")?);
        let (rank, win) = (u("selector_rank")?, u("attention.sliding_window")?);
        let taps: Vec<usize> = g.get_arr_u("dflash.target_layers").context("dflash.target_layers missing")?.into_iter().map(|x| x as usize).collect();
        let hp = &m.hp;
        let ok = e == hp.n_embd && n_head == 4 * n_kv && u("attention.key_length")? == D && u("selector_top_k")? == TOP_K && u("conv_kernel_size")? == 2
            && u("conv_group_size")? == 16 && u("block_size")? >= BLOCK && win == 2048 && taps.iter().all(|&t| t < hp.n_layer) && taps.windows(2).all(|w| w[0] < w[1]);
        if !ok { bail!("{file}: this drafter does not fit the target or the kernels (n_embd {e}, heads {n_head}/{n_kv}, window {win}, target layers {taps:?})"); }
        let nv = hp.n_vocab;
        if g.tensor("selector_predecessor.weight")?.dims != [rank as u64, nv as u64] { bail!("{file}: another vocabulary than the target"); }
        let (ctx, nt) = (m.ctx, taps.len());
        // the drafter's cache has the ring size of the target's window layers (ctx slots without rings)
        let kv_ctx = m.kvc.iter().zip(&hp.layers).find(|(_, l)| l.window.is_some()).map(|x| *x.0).unwrap_or(ctx);
        let np = m.np;
        let ub = m.pre.as_ref().map(|p| p.ub).unwrap_or(0);
        let ar = &mut m.arena;
        // tensors that follow each other in memory: one matrix
        let mut group = |names: &[String]| -> Result<Vec<P>> {
            let ts = names.iter().map(|n| g.tensor(n)).collect::<Result<Vec<_>>>()?;
            let base = ar.alloc(h, ts.iter().map(|t| t.n_bytes() as usize).sum(), &format!("draft_{}", names[0]))?;
            let mut o = 0;
            ts.iter().map(|t| { let p = off(base, o); o += t.n_bytes() as usize; h.h2d_ptr(p, g.bytes(t))?; Ok(p) }).collect()
        };
        let mat = |w: P, n: &str| -> Result<Mat> { let t = g.tensor(n)?; Ok(Mat { w, q: t.qtype, k: t.dims[0] as usize, rows: t.dims[1] as usize }) };
        let mut layers = vec![];
        for i in 0..nl {
            let n = |s: &str| format!("blk.{i}.{s}");
            let mut one = |s: &str| -> Result<P> { Ok(group(&[n(s)])?[0]) };
            let (attn_norm, q_norm, k_norm, ffn_norm) = (one("attn_norm.weight")?, one("attn_q_norm.weight")?, one("attn_k_norm.weight")?, one("ffn_norm.weight")?);
            let (attn_base, ffn_base) = (one("attn_conv_base")?, one("ffn_conv_base")?);
            let (ap, fp) = (one("attn_conv_proj.weight")?, one("ffn_conv_proj.weight")?);
            let (op, dp) = (one("attn_output.weight")?, one("ffn_down.weight")?);
            let qkv = group(&["attn_q.weight", "attn_k.weight", "attn_v.weight"].map(&n))?;
            let gu = group(&["ffn_gate.weight", "ffn_up.weight"].map(&n))?;
            let (q, k, v) = (mat(qkv[0], &n("attn_q.weight"))?, mat(qkv[1], &n("attn_k.weight"))?, mat(qkv[2], &n("attn_v.weight"))?);
            let (ga, up) = (mat(gu[0], &n("ffn_gate.weight"))?, mat(gu[1], &n("ffn_up.weight"))?);
            if [q.q, k.q, v.q] != [q.q; 3] || ga.q != up.q { bail!("{file}: layer {i}: Q, K, V or gate, up have different types"); }
            layers.push(Layer { attn_norm, q_norm, k_norm, ffn_norm, qkv: Mat { rows: q.rows + k.rows + v.rows, ..q }, kv: Mat { rows: k.rows + v.rows, ..k },
                o: mat(op, &n("attn_output.weight"))?, gu: Mat { rows: 2 * ff, ..ga }, down: mat(dp, &n("ffn_down.weight"))?, attn_base, attn_proj: mat(ap, &n("attn_conv_proj.weight"))?,
                ffn_base, ffn_proj: mat(fp, &n("ffn_conv_proj.weight"))?, kc: std::ptr::null_mut(), vc: std::ptr::null_mut() });
        }
        let (fc, enc_norm, out_norm, sh) = (group(&["fc.weight".into()])?[0], group(&["enc.output_norm.weight".into()])?[0], group(&["output_norm.weight".into()])?[0], group(&["selector_hidden.weight".into()])?[0]);
        let (fc, sel_hidden) = (mat(fc, "fc.weight")?, mat(sh, "selector_hidden.weight")?);
        if fc.k != nt * e || layers.iter().any(|l| l.attn_proj.q != QType::BF16 || l.ffn_proj.q != QType::BF16) || sel_hidden.q != QType::BF16 { bail!("{file}: unexpected shape of fc or type of a projection"); }
        for l in layers.iter_mut() {
            let b = np * n_kv * kv_ctx * D * 2;
            (l.kc, l.vc) = (ar.alloc(h, b, "draft_k_cache")?, ar.alloc(h, b, "draft_v_cache")?);
            h.memset_ptr(l.kc, 0, b)?; h.memset_ptr(l.vc, 0, b)?;
        }
        let (b, qd, kd) = (BLOCK, n_head * D, n_kv * D);
        let mut f = |n: usize, name: &str| ar.alloc(h, b * n * 4, name);
        let (feat, x, xn, xc, dynamic) = (f(nt * e, "draft_feat")?, f(e, "draft_x")?, f(e, "draft_xn")?, f(e, "draft_xc")?, f(e / 4, "draft_dyn")?);
        let (qkv, att, op, ml, t) = (f(qd + 2 * kd, "draft_qkv")?, f(qd, "draft_att")?, f(n_head * NS * D, "draft_op")?, f(n_head * NS * 2, "draft_ml")?, f(e, "draft_t")?);
        let (gu, logits, gate) = (f(2 * ff, "draft_gu")?, f(nv, "draft_logits")?, f(rank, "draft_gate")?);
        let h16 = ar.alloc(h, b * ff.max(e) * 2, "draft_h16")?;
        let feat16 = ar.alloc(h, (ub * nt * e * 2).max(4), "draft_feat16")?;
        let (tok, dpos, dslot) = (Feed::new(h, ar, b, "draft_tok")?, Feed::new(h, ar, b, "draft_pos")?, Feed::new(h, ar, b, "draft_slot")?);
        let (ipos, islot) = (Feed::new(h, ar, b, "draft_ipos")?, Feed::new(h, ar, b, "draft_islot")?);
        h.sync()?;
        let table = |n: &str| -> Result<Vec<u8>> {
            let t = g.tensor(n)?;
            if t.qtype != QType::BF16 || t.dims != [rank as u64, nv as u64] { bail!("{file}: {n}: {:?} {:?}", t.qtype, t.dims); }
            Ok(g.bytes(t).to_vec())
        };
        let (pred, succ) = (table("selector_predecessor.weight")?, table("selector_successor.weight")?);
        let mask = g.get_u("tokenizer.ggml.mask_token_id").context("mask token of the drafter")? as i32;
        println!("drafter: {file}: {nl} layers, target layers {taps:?}, block {BLOCK}, KV cache of {kv_ctx} slots");
        Ok(Drafter { taps, fc, enc_norm, out_norm, sel_hidden, layers, n_head, n_kv, ff, eps: keyf(&g, "attention.layer_norm_rms_epsilon")?,
            ts: theta_scale(keyf(&g, "rope.freq_base")?, D), mask, win, rank, kv_ctx, feat, feat16, h16, x, xn, xc, dynamic, qkv, att, op, ml, t,
            gu, logits, gate, tok, dpos, dslot, ipos, islot, top: h.host_alloc(topk_bytes(nv, TOP_K, b))?, hgate: h.host_alloc(b * rank * 4)?, pred, succ })
    }
    /// the KV cache regions: (address, bytes of one KV head and token = 256)
    pub fn kv(&self) -> Vec<P> { self.layers.iter().flat_map(|l| [l.kc, l.vc]).collect() }
    pub fn n_kv(&self) -> usize { self.n_kv }

    /// keep the input x [t][n_embd] of target layer l when the drafter reads it
    pub fn tap(&self, h: &Hip, k: &SpecKernels, l: usize, x: P, t: usize) -> Result<()> {
        match self.taps.iter().position(|&i| i == l) { Some(i) => k.tap_h(h, x, self.feat, self.fc.k / self.taps.len(), self.taps.len(), i, TAP_SCALE, t), None => Ok(()) }
    }
    pub fn tap_prefill(&self, h: &Hip, k: &SpecKernels, l: usize, x: P, t: usize) -> Result<()> {
        match self.taps.iter().position(|&i| i == l) { Some(i) => k.tap_h(h, x, self.feat16, self.fc.k / self.taps.len(), self.taps.len(), i, TAP_SCALE, t), None => Ok(()) }
    }
    fn store(&self, h: &Hip, k: &SpecKernels, m: &DenseModel, l: &Layer, kv: P, stride: usize, pos: P, rows: Rows, t: usize) -> Result<()> {
        let mz = m.mz.as_ref().context("muse")?;
        let kd = self.n_kv * D;
        let (o, slots) = match rows { Rows::Of(p) => (0, p), Rows::One(s) => (s * self.n_kv * self.kv_ctx * D * 2, std::ptr::null_mut()) };
        mz.k.rmsnorm_heads(h, kv, stride, 0, l.q_norm, l.k_norm, 0, self.n_kv, D, t, self.eps)?;
        k.rope(h, &RopeArgs { q: std::ptr::null_mut(), q_stride: 0, k: kv, v: off(kv, kd * 4), kv_stride: stride, kc: off(l.kc, o), vc: off(l.vc, o), kv_ctx: self.kv_ctx, pos,
            ff: std::ptr::null_mut(), theta_scale: self.ts, n_rot: D, n_head: 0, n_kv: self.n_kv, t }, true, slots, std::ptr::null_mut())
    }
    /// the features of the last verify batch (t rows, positions in ipos, sequences in islot) -> K and V of each layer
    pub fn record_inject(&self, m: &DenseModel, h: &Hip, t: usize) -> Result<()> {
        let s = m.sp()?;
        let e = m.hp.n_embd;
        s.mm.run(h, &self.fc, self.feat, self.fc.k, self.xn, e, t)?;
        m.k.rmsnorm_h(h, self.xn, self.enc_norm, self.h16, e, t, self.eps)?;
        for l in &self.layers {
            s.mm.run(h, &l.kv, self.h16, e, self.qkv, l.kv.rows, t)?;
            self.store(h, &s.k, m, l, self.qkv, l.kv.rows, self.ipos.dev, Rows::Of(self.islot.dev), t)?;
        }
        Ok(())
    }
    /// the same for a prefill chunk (t rows of feat16 of sequence `slot`, first position in the device int `pos`), with GEMMs and the prefill buffers
    pub fn inject_prefill(&self, m: &DenseModel, h: &Hip, pr: &Pre, gm: &Gemm, k: &SpecKernels, pos: P, slot: usize, t: usize) -> Result<()> {
        let e = m.hp.n_embd;
        gm.gemm(h, self.fc.q, self.fc.w, self.fc.k, e, self.feat16, self.fc.k, pr.tb, e, t)?;
        m.k.rmsnorm_h(h, pr.tb, self.enc_norm, pr.xh, e, t, self.eps)?;
        for l in &self.layers {
            gm.gemm(h, l.kv.q, l.kv.w, e, l.kv.rows, pr.xh, e, pr.qkv, pr.qkvw, t)?;
            self.store(h, k, m, l, pr.qkv, pr.qkvw, pos, Rows::One(slot), t)?;
        }
        Ok(())
    }

    /// the input of a draft pass: per sequence (slot, pending token, its position), blocks of `b` tokens
    pub fn start(&self, h: &Hip, reqs: &[(usize, i32, usize)], b: usize) -> Result<()> {
        let row = |f: &dyn Fn(&(usize, i32, usize), usize) -> i32| -> Vec<i32> { reqs.iter().flat_map(|r| (0..b).map(move |i| (r, i))).map(|(r, i)| f(r, i)).collect() };
        self.tok.put(h, &row(&|r, i| if i == 0 { r.1 } else { self.mask }))?;
        self.dpos.put(h, &row(&|r, i| (r.2 + i) as i32))?;
        self.dslot.put(h, &row(&|r, _| r.0 as i32))
    }
    /// one draft pass over n blocks of b tokens: the candidates (host) and the selector gates of each row
    pub fn record_draft(&self, m: &DenseModel, h: &Hip, n: usize, b: usize) -> Result<()> {
        if n * b > BLOCK { bail!("draft pass of {n} blocks of {b} tokens"); }
        let (s, mz) = (m.sp()?, m.mz.as_ref().context("muse")?);
        let k = &s.k;
        let (e, t, qd, kd) = (m.hp.n_embd, n * b, self.n_head * D, self.n_kv * D);
        let w = qd + 2 * kd;
        // the f16 activations of a product, then the product
        let mul = |a: &Mat, x: P, y: P, ldy: usize| -> Result<()> { k.to_f16(h, x, self.h16, a.k, t)?; s.mm.run(h, a, self.h16, a.k, y, ldy, t) };
        let fmat = |a: &Mat, x: P, y: P| m.qk.gemvfb_raw(h, a.q, a.w, a.k, a.rows, x, y, t, a.k, a.rows).map(|_| ());
        m.embed(h, mz, self.tok.dev, self.x, t)?;
        for l in &self.layers {
            mz.k.rmsnorm(h, self.x, l.attn_norm, self.xn, e, t, self.eps)?;
            fmat(&l.attn_proj, self.xn, self.dynamic)?;
            k.conv(h, self.xn, self.dynamic, l.attn_base, self.xc, e, 0, t, b)?;
            mul(&l.qkv, self.xc, self.qkv, w)?;
            mz.k.rmsnorm_heads(h, self.qkv, w, qd, l.q_norm, l.k_norm, self.n_head, self.n_kv, D, t, self.eps)?;
            k.rope(h, &RopeArgs { q: self.qkv, q_stride: w, k: off(self.qkv, qd * 4), v: off(self.qkv, (qd + kd) * 4), kv_stride: w, kc: l.kc, vc: l.vc,
                kv_ctx: self.kv_ctx, pos: self.dpos.dev, ff: std::ptr::null_mut(), theta_scale: self.ts, n_rot: D, n_head: self.n_head, n_kv: self.n_kv, t }, true, self.dslot.dev, std::ptr::null_mut())?;
            k.attn(h, &AttnT { q: self.qkv, q_stride: w, kc: l.kc, vc: l.vc, kv_ctx: self.kv_ctx, win: self.win, pos: self.dpos.dev, slot: self.dslot.dev, scale: 1.0 / (D as f32).sqrt(),
                op: self.op, ml: self.ml, ns: NS, n_kv: self.n_kv, gate: std::ptr::null_mut(), out: self.att, t }, b, false)?;
            mul(&l.o, self.att, self.t, e)?;
            k.conv(h, self.t, self.dynamic, l.attn_base, self.xc, e, 1, t, b)?;
            m.k.add(h, self.x, self.xc, self.x, t * e)?;
            mz.k.rmsnorm(h, self.x, l.ffn_norm, self.xn, e, t, self.eps)?;
            fmat(&l.ffn_proj, self.xn, self.dynamic)?;
            k.conv(h, self.xn, self.dynamic, l.ffn_base, self.xc, e, 0, t, b)?;
            mul(&l.gu, self.xc, self.gu, 2 * self.ff)?;
            k.swiglu_h(h, self.gu, self.h16, self.ff, t)?;
            s.mm.run(h, &l.down, self.h16, self.ff, self.t, e, t)?;
            k.conv(h, self.t, self.dynamic, l.ffn_base, self.xc, e, 1, t, b)?;
            m.k.add(h, self.x, self.xc, self.x, t * e)?;
        }
        mz.k.rmsnorm(h, self.x, self.out_norm, self.xn, e, t, self.eps)?;
        fmat(&self.sel_hidden, self.xn, self.gate)?;
        // no scale and no cap on the logits, as in llama.cpp (the row of a pending token has no draft)
        mul(&m.w.lm_head, self.xn, self.logits, m.hp.n_vocab)?;
        k.topk(h, self.logits, self.top.ptr, m.hp.n_vocab, true, t)
    }
    /// the candidates of row i of the last draft pass after the token prev: (token, probability), the most probable one first
    pub fn after(&self, i: usize, prev: i32) -> Vec<(i32, f64)> {
        let nv = self.pred.len() / 2 / self.rank;
        let gates = unsafe { std::slice::from_raw_parts(self.hgate.ptr as *const f32, BLOCK * self.rank) };
        let cond: Vec<f32> = bf16_row(&self.pred, prev, self.rank).zip(&gates[i * self.rank..]).map(|(a, b)| a * b).collect();
        let mut v: Vec<(i32, f64)> = topk_row(self.top.ptr, nv, TOP_K, i).iter()
            .map(|&(id, u)| (id, (u + bf16_row(&self.succ, id, self.rank).zip(&cond).map(|(a, b)| a * b).sum::<f32>()) as f64)).collect();
        let m = v.iter().map(|x| x.1).fold(f64::MIN, f64::max);
        let z: f64 = v.iter().map(|x| (x.1 - m).exp()).sum();
        for x in &mut v { x.1 = (x.1 - m).exp() / z; }
        v.sort_by(|a, b| b.1.total_cmp(&a.1));
        v
    }
    /// wait for the draft pass and walk over each block: the drafts and the softmax of each selected score over its 16 candidates
    pub fn finish(&self, h: &Hip, reqs: &[(usize, i32, usize)], b: usize) -> Result<Vec<(Vec<i32>, Vec<f64>)>> {
        h.d2h_async(self.hgate.ptr, self.gate, reqs.len() * b * self.rank * 4)?;
        h.stream_sync()?;
        let gates = unsafe { std::slice::from_raw_parts(self.hgate.ptr as *const f32, BLOCK * self.rank) };
        let nv = self.pred.len() / 2 / self.rank;
        reqs.iter().enumerate().map(|(q, r)| {
            let (mut prev, mut ids, mut ps) = (r.1, vec![], vec![]);
            for i in q * b + 1..(q + 1) * b {
                let cand = topk_row(self.top.ptr, nv, TOP_K, i);
                let cond: Vec<f32> = bf16_row(&self.pred, prev, self.rank).zip(&gates[i * self.rank..]).map(|(a, b)| a * b).collect();
                let score: Vec<f32> = cand.iter().map(|&(id, u)| u + bf16_row(&self.succ, id, self.rank).zip(&cond).map(|(a, b)| a * b).sum::<f32>()).collect();
                let best = (0..score.len()).max_by(|&a, &b| score[a].total_cmp(&score[b])).context("drafter: no finite logit")?;
                let z: f64 = score.iter().map(|&x| ((x - score[best]) as f64).exp()).sum();
                prev = cand[best].0;
                ids.push(prev);
                ps.push(1.0 / z);
            }
            Ok((ids, ps))
        }).collect()
    }
}

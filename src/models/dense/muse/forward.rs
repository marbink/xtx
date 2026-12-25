//! The Muse-Glimmer forward pass on the shared dense engine (models/dense/model.rs): the extra tensors of a layer, the
//! run-time buffers and constants, the decode step (`record_muse`) and the batched prefill (`prefill_muse`). The shared
//! engine calls them through the lines marked `@model muse`.
use super::super::kernels::{AttnArgs, RopeArgs};
use super::super::model::{mat_bytes, Arena, DenseModel, LayerW, Mat, Pre, PRE_SPLITS};
use super::super::hparams::Hp;
use super::kernels::MuseKernels;
use crate::core::gguf::QType;
use crate::core::gemm::Gemm;
use crate::core::hip::{Args, Hip};
use crate::core::prof;
use super::kvq8::Store;
use anyhow::{bail, Context, Result};
use std::ffi::c_void;

type P = *mut c_void;
fn off(p: P, b: usize) -> P { unsafe { (p as *mut u8).add(b) as P } }
fn null() -> P { std::ptr::null_mut() }

/// the extra tensors of a Muse-Glimmer layer: QK-norm weights ([head dim]), the attention gate matrix, the post norms
#[derive(Clone, Copy, Debug)]
pub struct MuseW { pub q_norm: P, pub k_norm: P, pub gate: Mat, pub post_attn: P, pub post_ffn: P }

/// the Muse-Glimmer run-time part: attention gate values [n_head * head_dim] f32, a vector of ones [n_embd] (the
/// weight of the embedding RMSNorm, which has none: x * 1.0 is exact), the LM head scale and cap, the eps of the post norms
/// and the kernels of the code object dense_muse; the outputs of the fused decode GEMVs: qkv [(n_head + 2 n_kv) * d] f32
/// (Q, K, V of one token) and gu [2 * n_ff] f32 (gate, up)
pub struct MuseRt { pub g: P, pub ones: P, pub logit_scale: f32, pub softcap: Option<f32>, pub post_eps: f32, pub k: MuseKernels, /** the kernels of the q8_0 V cache (global layers), when it is on */ pub q8: Option<super::kvq8::KvQ8>,
                    pub qkv: P, pub gu: P,
                    /// partials of the decode attention: [n_head][DEC_SPLITS][head dim] and [n_head][DEC_SPLITS][2] f32
                    pub op: P, pub ml: P }

impl MuseRt {
    /// the kernels for a layer with a q8_0 V cache; None: f16
    pub(super) fn q8_of(&self, l: &super::super::hparams::LayerHp) -> Option<&super::kvq8::KvQ8> { self.q8.as_ref().filter(|_| l.window.is_none()) }
}

/// splits (workgroups per KV head) of the decode attention: 2 KV heads * 48 = 96 workgroups, one for each CU (32 and 64 are slower at 128k tokens)
pub(super) const DEC_SPLITS: usize = 48;

/// Q|K|V (and gate|up) of a layer as one matrix: the matrices follow each other in memory and have one type and one row
/// length (the weight plan places them so); None: separate GEMVs
pub(super) fn fused(ms: &[&Mat]) -> Option<Mat> {
    let m0 = ms[0];
    let mut end = m0.w as usize + mat_bytes(m0);
    for m in &ms[1..] {
        if m.w as usize != end || m.q != m0.q || m.k != m0.k { return None; }
        end += mat_bytes(m);
    }
    Some(Mat { w: m0.w, q: m0.q, k: m0.k, rows: ms.iter().map(|m| m.rows).sum() })
}

/// the extra tensors of layer i (Bind::new): tn = tensor address by short name, m = matrix of the layer block by role
pub fn bind_layer(tn: &dyn Fn(&str) -> Result<P>, m: &dyn Fn(&str) -> Result<Mat>) -> Result<MuseW> {
    Ok(MuseW { q_norm: tn("attn_q_norm")?, k_norm: tn("attn_k_norm")?, gate: m("attn_gate")?, post_attn: tn("post_attention_norm")?,
               post_ffn: tn("post_ffw_norm")? })
}

/// the copies of a Muse-Glimmer layer in the order of the plan (Hp::expected), for Bind::lines
pub fn layout_copies(l: &LayerW, x: &MuseW) -> Vec<(&'static str, P)> {
    vec![("attn_norm", l.attn_norm), ("attn_q", l.q.w), ("attn_k", l.k.w), ("attn_v", l.v.w), ("attn_q_norm", x.q_norm),
         ("attn_k_norm", x.k_norm), ("attn_gate", x.gate.w), ("attn_output", l.o.w), ("post_attention_norm", x.post_attn),
         ("ffn_norm", l.ffn_norm), ("ffn_gate", l.gate.w), ("ffn_up", l.up.w), ("ffn_down", l.down.w), ("post_ffw_norm", x.post_ffn)]
}

/// the shape checks of the Muse-Glimmer forward pass (DenseModel::supported)
pub fn supported(hp: &Hp) -> Result<()> {
    // the gated merge is instantiated for head dim 128 only
    if hp.muse_hp().is_some() && hp.head_dim != 128 { bail!("muse-glimmer: head dim {} (the gated attention merge is instantiated for 128)", hp.head_dim); }
    // the attention kernels (dn_mattn_*_d128_g16) have 16 query heads per KV head
    if hp.muse_hp().is_some() && hp.n_head != 16 * hp.layers[0].n_head_kv { bail!("muse-glimmer: {} heads for {} KV heads (the attention needs 16 per KV head)", hp.n_head, hp.layers[0].n_head_kv); }
    if hp.muse_hp().is_some() && hp.n_embd != super::kernels::NORM_N { bail!("muse-glimmer: embedding length {} (the norm is instantiated for {})", hp.n_embd, super::kernels::NORM_N); }
    Ok(())
}

/// the run-time buffers (DenseModel::load_ring; None for the other architectures)
pub fn runtime(h: &Hip, ar: &mut Arena, hp: &Hp) -> Result<Option<MuseRt>> {
    let (e, qd) = (hp.n_embd, hp.n_head * hp.head_dim);
    let qkvn = qd + 2 * hp.layers[0].n_head_kv * hp.head_dim;
    Ok(match hp.muse_hp() {
        None => None,
        Some(mh) => {
            let (gb, ones) = (ar.alloc(h, qd * 4, "attn_gate")?, ar.alloc(h, e * 4, "ones")?);
            h.memset_ptr(gb, 0, qd * 4)?;
            h.h2d_ptr(ones, &vec![1f32; e].iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>())?;
            let (qkv, gu) = (ar.alloc(h, qkvn * 4, "muse_qkv")?, ar.alloc(h, 2 * hp.n_ff * 4, "muse_gate_up")?);
            h.memset_ptr(qkv, 0, qkvn * 4)?; h.memset_ptr(gu, 0, 2 * hp.n_ff * 4)?;
            let (op, ml) = (ar.alloc(h, hp.n_head * DEC_SPLITS * hp.head_dim * 4, "muse_att_op")?, ar.alloc(h, hp.n_head * DEC_SPLITS * 8, "muse_att_ml")?);
            Some(MuseRt { g: gb, ones, logit_scale: mh.logit_scale, softcap: mh.softcap, post_eps: mh.post_norm_eps, k: MuseKernels::load(h)?, q8: if hp.vq8 { Some(super::kvq8::KvQ8::load(h, hp.kq8)?) } else { None }, qkv, gu, op, ml })
        }
    })
}

impl DenseModel {
    /// the embedding rows of `t` token ids at tok -> y [t][n_embd] f32 (the kernel of the table type)
    pub(super) fn embed(&self, h: &Hip, mz: &MuseRt, tok: P, y: P, t: usize) -> Result<()> {
        let (e, nv) = (self.hp.n_embd, self.hp.n_vocab);
        match self.w.embd.q {
            QType::Q4K => mz.k.embed_q4_k(h, self.w.embd.w, tok, y, e, nv, t),
            _ => self.k.embed_q8_0(h, self.w.embd.w, tok, y, e, nv, t),
        }
    }

    /// GEMV of one token with the q8 activations xq
    fn mv_muse(&self, h: &Hip, mz: &MuseRt, m: &Mat, xq: &crate::core::quant::gemv::Xq, y: P) -> Result<()> { mz.k.gemv(h, &self.qk, m, xq.q.ptr, xq.d.ptr, y, 0, 1) }
    fn drafter(&self) -> Option<(&super::spec::SpecRt, &super::dflash::Drafter)> { self.sp.as_ref().and_then(|s| s.drafter.as_ref().map(|d| (s, d))) }

    /// One Muse-Glimmer decode step (docs/models/muse-glimmer.md 11.3, the order of llama.cpp src/models/muse-glimmer.cpp):
    /// embedding and its RMSNorm (no weight); per layer: attn_norm, Q / K / V (one GEMV when the three matrices are one in
    /// memory) and the gate projection, QK-norm per head (Q and K in one launch),
    /// RoPE on the window layers only (n_rot 0 on a global layer: K and V are only stored), the attention (window or
    /// global) with the sigmoid gate in the merge, O, the post-attention norm (eps 1e-8), the residual add, ffn_norm,
    /// SwiGLU FFN (gate and up as one GEMV when they are one matrix), the post-FFN norm, the residual add; then the final norm, the LM head, the logit scale and soft cap
    /// (the logits that leave the GPU are the capped ones) and the argmax. Fixed arguments only (graph capture).
    pub(in crate::models::dense) fn record_muse(&self, h: &Hip, mz: &MuseRt) -> Result<()> {
        let hp = &self.hp;
        let (e, d) = (hp.n_embd, hp.head_dim);
        let nkv = hp.layers[0].n_head_kv;
        let qd = hp.n_head * hp.head_dim;
        // profiler tags (src/core/prof.rs; inert without --profile): role, layer kind, quant type and weight bytes
        let wop = |role: &'static str, m: &Mat| prof::Op::new(role).q(m.q.kname().unwrap_or("?")).bytes(mat_bytes(m) as u64).flops(2.0 * (m.rows * m.k) as f64);
        let eop = |role: &'static str, bytes: usize| prof::Op::new(role).bytes(bytes as u64);
        if prof::seg_on() { prof::seg(h, "decode step"); }
        {
            let _o = prof::op(|| eop("embed", e * 144 / 256 + 4 * e));
            self.embed(h, mz, self.tok, self.x, 1)?;
        }
        {
            let _o = prof::op(|| eop("norm", 8 * e));
            mz.k.rmsnorm(h, self.x, mz.ones, self.x, e, 1, hp.eps)?;
        }
        for (l, lw) in self.w.layers.iter().enumerate() {
            let mw = lw.mx.as_ref().context("muse layer without its tensors")?;
            let lh = &hp.layers[l];
            let _ly = prof::layer(l as i32, if lh.window.is_some() { "local" } else { "global" });
            let ((kc, vc), kv_ctx) = (self.kv[l], self.kvc[l]);
            let q8 = mz.q8_of(lh);
            if let Some((s, d)) = self.drafter() { d.tap(h, &s.k, l, self.x, 1)?; }
            { let _o = prof::op(|| eop("norm", 12 * e)); mz.k.rmsnorm(h, self.x, lw.attn_norm, self.xn, e, 1, hp.eps)?; }
            { let _o = prof::op(|| eop("quant", 4 * e + e * 9 / 8)); self.quant(h, self.xn, &self.xq_e)?; }
            // Q, K, V: one GEMV over the three matrices (one matrix in memory) into mz.qkv, else three GEMVs into the same
            // places; every row is computed as in a separate GEMV (same config: default_cfg depends on the type and K only)
            let (qp, kp, vp) = (mz.qkv, off(mz.qkv, qd * 4), off(mz.qkv, (qd + nkv * d) * 4));
            let qkv = fused(&[&lw.q, &lw.k, &lw.v]);
            // and the gate projection in the same launch (the same bits)
            let both = match &qkv {
                Some(m) => {
                    let _o = prof::op(|| wop("attn_qkv_gate", m).bytes((mat_bytes(m) + mat_bytes(&mw.gate)) as u64));
                    mz.k.gemv2(h, m, &mw.gate, self.xq_e.q.ptr, self.xq_e.d.ptr, qp, mz.g)?
                }
                None => false,
            };
            if !both {
                match qkv {
                    Some(m) => { let _o = prof::op(|| wop("attn_qkv", &m)); self.mv_muse(h, mz, &m, &self.xq_e, qp)?; }
                    None => {
                        { let _o = prof::op(|| wop("attn_q", &lw.q)); self.mv_muse(h, mz, &lw.q, &self.xq_e, qp)?; }
                        { let _o = prof::op(|| wop("attn_k", &lw.k)); self.mv_muse(h, mz, &lw.k, &self.xq_e, kp)?; }
                        { let _o = prof::op(|| wop("attn_v", &lw.v)); self.mv_muse(h, mz, &lw.v, &self.xq_e, vp)?; }
                    }
                }
                let _o = prof::op(|| wop("attn_gate", &mw.gate));
                self.mv_muse(h, mz, &mw.gate, &self.xq_e, mz.g)?;
            }
            // QK-norm: one RMSNorm per head of d values, in place, Q and K heads in one launch (the arithmetic of dn_rmsnorm)
            {
                let _o = prof::op(|| eop("qk_norm", 8 * (hp.n_head + nkv) * d));
                mz.k.rmsnorm_heads(h, qp, qd + 2 * nkv * d, qd, mw.q_norm, mw.k_norm, hp.n_head, nkv, d, 1, hp.eps)?;
            }
            {
                let _o = prof::op(|| eop("rope_kv", 8 * hp.n_head * d + 12 * nkv * d));
                if let Some(q) = q8 { q.store(h, &Store { q: qp, q_stride: hp.n_head * d, n_head: hp.n_head, k: kp, v: vp, stride: nkv * d, kc, vc, kv_ctx, pos: self.pos, slots: null(), to: null(), n_kv: nkv, t: 1 })?; }
                else { self.k.rope_kv(h, d, &RopeArgs { q: qp, q_stride: hp.n_head * d, k: kp, v: vp, kv_stride: nkv * d, kc, vc, kv_ctx,
                    pos: self.pos, ff: null(), theta_scale: self.ts, n_rot: if lh.rope { hp.n_rot } else { 0 }, n_head: hp.n_head, n_kv: nkv, t: 1 })?; }
            }
            {
                // (the KV bytes depend on the depth and the window: the report computes them, tools/prof_dense.py)
                let _o = prof::op(|| prof::Op::new(if lh.window.is_some() { "attn_local" } else { "attn_global" }));
                let a = AttnArgs { q: qp, kc, vc, kv_ctx, win: lh.window.unwrap_or(0), pos: self.pos, scale: self.scale, op: mz.op,
                    ml: mz.ml, ns: DEC_SPLITS, n_kv: nkv, gate: mz.g, out: self.att };
                match q8 { Some(q) => q.attn_dec(h, &a)?, None => mz.k.attn_dec(h, &a)? }
            }
            { let _o = prof::op(|| eop("quant", 4 * hp.n_head * d + hp.n_head * d * 9 / 8)); self.quant(h, self.att, &self.xq_a)?; }
            { let _o = prof::op(|| wop("attn_out", &lw.o)); self.mv_muse(h, mz, &lw.o, &self.xq_a, self.t)?; }
            { let _o = prof::op(|| eop("norm", 12 * e)); mz.k.rmsnorm(h, self.t, mw.post_attn, self.t, e, 1, mz.post_eps)?; }
            { let _o = prof::op(|| eop("add", 12 * e)); self.k.add(h, self.x, self.t, self.x, e)?; }
            { let _o = prof::op(|| eop("norm", 12 * e)); mz.k.rmsnorm(h, self.x, lw.ffn_norm, self.xn, e, 1, hp.eps)?; }
            { let _o = prof::op(|| eop("quant", 4 * e + e * 9 / 8)); self.quant(h, self.xn, &self.xq_e)?; }
            // gate and up: one GEMV over the two matrices into mz.gu (gate rows, then up rows), else two GEMVs
            let (gp, up) = (mz.gu, off(mz.gu, hp.n_ff * 4));
            match fused(&[&lw.gate, &lw.up]) {
                Some(m) => { let _o = prof::op(|| wop("ffn_gate_up", &m)); self.mv_muse(h, mz, &m, &self.xq_e, gp)?; }
                None => {
                    { let _o = prof::op(|| wop("ffn_gate", &lw.gate)); self.mv_muse(h, mz, &lw.gate, &self.xq_e, gp)?; }
                    { let _o = prof::op(|| wop("ffn_up", &lw.up)); self.mv_muse(h, mz, &lw.up, &self.xq_e, up)?; }
                }
            }
            { let _o = prof::op(|| eop("swiglu", 12 * hp.n_ff)); self.k.swiglu(h, gp, up, self.act, hp.n_ff)?; }
            { let _o = prof::op(|| eop("quant", 4 * hp.n_ff + hp.n_ff * 9 / 8)); self.quant(h, self.act, &self.xq_f)?; }
            { let _o = prof::op(|| wop("ffn_down", &lw.down)); self.mv_muse(h, mz, &lw.down, &self.xq_f, self.t)?; }
            { let _o = prof::op(|| eop("norm", 12 * e)); mz.k.rmsnorm(h, self.t, mw.post_ffn, self.t, e, 1, mz.post_eps)?; }
            { let _o = prof::op(|| eop("add", 12 * e)); self.k.add(h, self.x, self.t, self.x, e)?; }
        }
        let n = hp.n_vocab;
        { let _o = prof::op(|| eop("norm", 12 * e)); mz.k.rmsnorm(h, self.x, self.w.out_norm, self.xn, e, 1, hp.eps)?; }
        { let _o = prof::op(|| eop("quant", 4 * e + e * 9 / 8)); self.quant(h, self.xn, &self.xq_e)?; }
        { let _o = prof::op(|| wop("lm_head", &self.w.lm_head)); self.mv_muse(h, mz, &self.w.lm_head, &self.xq_e, self.logits)?; }
        { let _o = prof::op(|| eop("softcap", 8 * n)); mz.k.softcap(h, self.logits, self.logits, n, mz.logit_scale, mz.softcap)?; }
        let _o = prof::op(|| eop("argmax", 4 * n));
        let gr = n.div_ceil(1024).clamp(1, 256) as u32;
        h.run(&self.argmax, (gr, 1, 1), 256, &mut Args::new().ptr(self.logits).i32(n as i32).ptr(self.tok).ptr(self.pos).ptr(self.part).ptr(self.cnt)
            .ptr(null()).ptr(null()).ptr(self.htok.ptr))
    }

    /// The batched prefill of Muse-Glimmer (the order of record_muse for a chunk of t tokens): embedding and its norm, per
    /// layer the f16-input GEMMs (Q, K, V as one GEMM when they are one matrix, the gate projection), the QK-norm per head,
    /// RoPE (window layers) and the KV store of the chunk in the layer's slots (ring), the causal prefill attention with
    /// the window and the gated f16 merge, O, the post norms and residual adds, the SwiGLU FFN. The logits of the positions
    /// >= from come from the decode LM head (RMSNorm, q8 GEMV, scale and soft cap) row by row (the vocabulary 202048 is
    /// not a multiple of the GEMM tile); the argmax of the last row gives the first token and the position len.
    #[allow(clippy::too_many_arguments)]
    pub(in crate::models::dense) fn prefill_muse(&self, h: &Hip, pr: &Pre, gm: &Gemm, mz: &MuseRt, pos0: usize, toks: &[i32], from: usize,
                    mut rows: impl FnMut(usize, &[f32]) -> Result<()>) -> Result<i32> {
        let hp = &self.hp;
        if toks.is_empty() || pos0 + toks.len() > self.ctx { bail!("prefill of {} tokens at position {pos0} (ctx {})", toks.len(), self.ctx); }
        if let Some(t) = toks.iter().find(|&&t| t < 0 || t as usize >= hp.n_vocab) { bail!("token {t} out of range"); }
        let (e, d, ff, nv) = (hp.n_embd, hp.head_dim, hp.n_ff, hp.n_vocab);
        let nkv = hp.layers[0].n_head_kv;
        let (qd, kd) = (hp.n_head * d, nkv * d);
        let from = from.min(toks.len() - 1);
        let mut p0 = 0;
        for ch in toks.chunks(pr.ub) {
            let t = ch.len();
            h.sync()?;
            if prof::seg_on() { prof::seg(h, &format!("prefill ub {} d{}", pr.ub, prof::depth_bucket(pos0 + p0))); }
            h.h2d_ptr(pr.tokb, &ch.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>())?;
            self.put_pos(h, pos0 + p0)?;
            self.embed(h, mz, pr.tokb, pr.xb, t)?;
            mz.k.rmsnorm(h, pr.xb, mz.ones, pr.xb, e, t, hp.eps)?;
            for (l, lw) in self.w.layers.iter().enumerate() {
                let mw = lw.mx.as_ref().context("muse layer without its tensors")?;
                let lh = &hp.layers[l];
                let ((kc, vc), kv_ctx) = (self.kv_at(l, self.pslot.get()), self.kvc[l]);
                let q8 = mz.q8_of(lh);
                if let Some((s, d)) = self.drafter() { d.tap_prefill(h, &s.k, l, pr.xb, t)?; }
                if l == 0 { self.k.rmsnorm_h(h, pr.xb, lw.attn_norm, pr.xh, e, t, hp.eps)?; }
                if pr.qkv_fused {
                    gm.gemm(h, lw.q.q, lw.q.w, e, pr.qkvw, pr.xh, e, pr.qkv, pr.qkvw, t)?;
                } else {
                    for (m, o) in [(&lw.q, 0), (&lw.k, qd), (&lw.v, qd + kd)] { gm.gemm(h, m.q, m.w, e, m.rows, pr.xh, e, off(pr.qkv, o * 4), pr.qkvw, t)?; }
                }
                gm.gemm(h, mw.gate.q, mw.gate.w, e, qd, pr.xh, e, pr.gq, qd, t)?;
                mz.k.rmsnorm_heads(h, pr.qkv, pr.qkvw, qd, mw.q_norm, mw.k_norm, hp.n_head, nkv, d, t, hp.eps)?;
                if let Some(q) = q8 {
                    q.store(h, &Store { q: pr.qkv, q_stride: pr.qkvw, n_head: hp.n_head, k: off(pr.qkv, qd * 4), v: off(pr.qkv, (qd + kd) * 4), stride: pr.qkvw, kc, vc, kv_ctx, pos: self.pos, slots: null(), to: null(), n_kv: nkv, t })?;
                } else { self.k.rope_kv(h, d, &RopeArgs { q: pr.qkv, q_stride: pr.qkvw, k: off(pr.qkv, qd * 4), v: off(pr.qkv, (qd + kd) * 4), kv_stride: pr.qkvw,
                    kc, vc, kv_ctx, pos: self.pos, ff: null(), theta_scale: self.ts, n_rot: if lh.rope { hp.n_rot } else { 0 }, n_head: hp.n_head, n_kv: nkv, t })?; }
                let aa = AttnArgs { q: pr.qkv, kc, vc, kv_ctx, win: lh.window.unwrap_or(0), pos: self.pos, scale: self.scale, op: pr.op,
                    ml: pr.ml, ns: PRE_SPLITS, n_kv: nkv, gate: pr.gq, out: pr.att16 };
                match q8 { Some(q) => q.attn_rows(h, &aa, pr.qkvw, t, null(), None)?, None => mz.k.attn_pre(h, &aa, pr.qkvw, t, null())? }
                gm.gemm(h, lw.o.q, lw.o.w, qd, e, pr.att16, qd, pr.tb, e, t)?;
                mz.k.next(h, pr.xb, pr.tb, mw.post_attn, lw.ffn_norm, pr.xh, t, mz.post_eps, hp.eps)?;
                gm.gemm_sw(h, lw.gate.q, lw.gate.w, e, 2 * ff, pr.xh, e, pr.act16, ff, t)?;
                gm.gemm(h, lw.down.q, lw.down.w, ff, e, pr.act16, ff, pr.tb, e, t)?;
                match self.w.layers.get(l + 1) {
                    Some(n) => mz.k.next(h, pr.xb, pr.tb, mw.post_ffn, n.attn_norm, pr.xh, t, mz.post_eps, hp.eps)?,
                    None => {
                        mz.k.rmsnorm(h, pr.tb, mw.post_ffn, pr.tb, e, t, mz.post_eps)?;
                        self.k.add(h, pr.xb, pr.tb, pr.xb, t * e)?;
                    }
                }
            }
            if let Some((s, d)) = self.drafter() { d.inject_prefill(self, h, pr, gm, &s.k, self.pos, self.pslot.get(), t)?; }
            // logits of the chunk's positions >= from: the decode LM head per row
            for r in from.saturating_sub(p0).min(t)..t {
                mz.k.rmsnorm(h, off(pr.xb, r * e * 4), self.w.out_norm, self.xn, e, 1, hp.eps)?;
                self.quant(h, self.xn, &self.xq_e)?;
                self.mv_muse(h, mz, &self.w.lm_head, &self.xq_e, self.logits)?;
                mz.k.softcap(h, self.logits, self.logits, nv, mz.logit_scale, mz.softcap)?;
                let l = self.read_logits(h)?;
                rows(p0 + r, &l)?;
                if p0 + r + 1 == toks.len() {
                    // the first generated token: argmax of the last row; the argmax advances the position to len
                    self.put_pos(h, pos0 + toks.len() - 1)?;
                    let gr = nv.div_ceil(1024).clamp(1, 256) as u32;
                    h.run(&self.argmax, (gr, 1, 1), 256, &mut Args::new().ptr(self.logits).i32(nv as i32).ptr(self.tok).ptr(self.pos)
                        .ptr(self.part).ptr(self.cnt).ptr(null()).ptr(null()).ptr(self.htok.ptr))?;
                }
            }
            p0 += t;
        }
        h.stream_sync()?;
        Ok(unsafe { *(self.htok.ptr as *const i32) })
    }
}

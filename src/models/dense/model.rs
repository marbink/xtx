//! The dense model on the GPU (docs/REFACTOR_PLAN.md 10.3, stage 2): the weights in device blocks as the weight plan says,
//! the activation buffers, the f16 KV cache (linear [n_kv][ctx][D] per layer, 10.6), and the forward pass of one decode
//! step (`record`: embedding, the layers, final norm, LM head, argmax). Every device buffer (weights included) has a guard
//! zone before and after it (`Arena`); `Arena::check` finds a write outside a buffer.
//! `Bind` holds the device pointers that the forward pass uses. It is computed from the plan and the block base
//! addresses only, so the layout dump of the engine (`Bind::lines`) can be made with fake addresses and no GPU; it must
//! equal the plan's layout lines (hash e198ce1fd37219c4 for Llama-3.2-1B-Instruct-Q8_0).
use super::hparams::Hp;
use super::kernels::{AttnArgs, DnKernels, RopeArgs, ATTN_SHAPES};
use super::weights::{plan, Plan};
use crate::core::gemm::Gemm;
use crate::core::prof;
use crate::core::gguf::{Gguf, QType};
use crate::core::hip::{Args, DevBuf, Hip, Kernel, Module};
use crate::core::quant::gemv::{GemvArgs, QKernels, Xq};
use crate::core::rope::theta_scale;
use anyhow::{bail, Context, Result};
use std::collections::HashMap;
use std::ffi::c_void;

type P = *mut c_void;
/// guard zone before and after each device buffer, and its fill byte
pub const GUARD: usize = 4096;
pub const SENT: u8 = 0xA5;
/// splits of the decode attention (one captured graph serves every position: the visible tokens are divided over them)
pub const ATT_SPLITS: usize = 16;
/// splits of the prefill attention (T * n_kv workgroups give the parallelism)
pub const PRE_SPLITS: usize = 2;
/// logits rows of one LM head GEMM in the batched prefill
pub const LROWS: usize = 64;

fn off(p: P, b: usize) -> P { unsafe { (p as *mut u8).add(b) as P } }
fn null() -> P { std::ptr::null_mut() }

/// device buffers with guard zones (filled with SENT) before and after each
#[derive(Default)]
pub struct Arena { bufs: Vec<(DevBuf, usize, String)> }
impl Arena {
    /// n usable bytes; returns the address after the front guard zone
    pub fn alloc(&mut self, h: &Hip, n: usize, name: &str) -> Result<P> {
        let d = h.alloc(n + 2 * GUARD).with_context(|| format!("hipMalloc {name} ({} MiB): GPU busy?", n >> 20))?;
        h.memset_ptr(d.ptr, SENT, GUARD)?;
        h.memset_ptr(off(d.ptr, GUARD + n), SENT, GUARD)?;
        let p = off(d.ptr, GUARD);
        self.bufs.push((d, n, name.to_string()));
        Ok(p)
    }
    pub fn bytes(&self) -> usize { self.bufs.iter().map(|b| b.1).sum() }
    /// error when a guard zone changed (a kernel wrote outside a buffer)
    pub fn check(&self, h: &Hip) -> Result<()> {
        h.sync()?;
        let mut g = vec![0u8; GUARD];
        for (d, n, name) in &self.bufs {
            for (side, o) in [("front", 0), ("back", GUARD + n)] {
                h.d2h_ptr(&mut g, off(d.ptr, o))?;
                if let Some(i) = g.iter().position(|&x| x != SENT) { bail!("guard zone ({side}) of buffer {name} changed at byte {i}: a kernel wrote outside the buffer"); }
            }
        }
        Ok(())
    }
}

/// one matrix of a GEMV
#[derive(Clone, Copy, Debug)]
pub struct Mat { pub w: P, pub q: QType, pub k: usize, pub rows: usize }
pub struct LayerW { pub attn_norm: P, pub q: Mat, pub k: Mat, pub v: Mat, pub o: Mat, pub ffn_norm: P, pub gate: Mat, pub up: Mat, pub down: Mat }
/// the device addresses of all weights (from the plan and the block base addresses)
pub struct Bind {
    /// per plan block: label, base address, bytes
    pub blocks: Vec<(String, usize, usize)>,
    pub layers: Vec<LayerW>,
    pub out_norm: P, pub lm_head: Mat, pub embd: Mat,
    /// rope_freqs (F32 [n_rot / 2]) or null
    pub ff: P,
    /// the untied LM head tensor (output.weight) or null
    pub output: P,
}

impl Bind {
    pub fn new(g: &Gguf, hp: &Hp, p: &Plan, bases: &[usize]) -> Result<Bind> {
        if bases.len() != p.blocks.len() { bail!("bind: {} base addresses for {} blocks", bases.len(), p.blocks.len()); }
        let mut at: HashMap<&str, P> = HashMap::new();
        let mut mats: HashMap<(String, &str), Mat> = HashMap::new();
        for (b, &base) in p.blocks.iter().zip(bases) {
            for c in &b.copies { at.insert(g.tensors[c.tensor].name.as_str(), (base + c.dst) as P); }
            for m in &b.mats { mats.insert((b.label.clone(), m.role), Mat { w: (base + m.off) as P, q: m.qtype, k: m.k, rows: m.rows }); }
        }
        let t = |n: &str| at.get(n).copied().with_context(|| format!("bind: {n} not in the plan"));
        let m = |blk: &str, r: &str| mats.get(&(blk.to_string(), r)).copied().with_context(|| format!("bind: matrix {r} not in block {blk}"));
        let mut layers = vec![];
        for i in 0..hp.n_layer {
            let l = format!("layer_{i}");
            layers.push(LayerW {
                attn_norm: t(&format!("blk.{i}.attn_norm.weight"))?, ffn_norm: t(&format!("blk.{i}.ffn_norm.weight"))?,
                q: m(&l, "q")?, k: m(&l, "k")?, v: m(&l, "v")?, o: m(&l, "o")?, gate: m(&l, "gate")?, up: m(&l, "up")?, down: m(&l, "down")?,
            });
        }
        Ok(Bind {
            blocks: p.blocks.iter().zip(bases).map(|(b, &base)| (b.label.clone(), base, b.bytes)).collect(),
            layers,
            out_norm: t("output_norm.weight")?,
            lm_head: if hp.tied { m("token_embd", "lm_head")? } else { m("head", "lm_head")? },
            embd: m("token_embd", "token_embd")?,
            ff: at.get("rope_freqs.weight").copied().unwrap_or(null()),
            output: at.get("output.weight").copied().unwrap_or(null()),
        })
    }

    /// The layout lines of the engine, made from the addresses that the forward pass uses (the format of
    /// weights::Plan::lines): per block `B`, its copies `C` (offset = address - block base) and its matrices `M`.
    pub fn lines(&self, g: &Gguf, hp: &Hp) -> Result<Vec<String>> {
        let mut out = vec![];
        let len = |n: &str| -> Result<u64> { Ok(g.tensor(n)?.n_bytes()) };
        let ty = |m: &Mat| m.q.kname().unwrap_or("?");
        for (bi, (label, base, bytes)) in self.blocks.iter().enumerate() {
            out.push(format!("B {bi} {label} {bytes}"));
            let o = |p: P| (p as usize).wrapping_sub(*base);
            let mut c = |n: String, p: P| -> Result<()> { out.push(format!("C {} {n} 0 {}", o(p), len(&n)?)); Ok(()) };
            let mut ms: Vec<(&str, Mat)> = vec![];
            if let Some(i) = label.strip_prefix("layer_") {
                let i: usize = i.parse()?;
                let l = &self.layers[i];
                for (n, p) in [("attn_norm", l.attn_norm), ("attn_q", l.q.w), ("attn_k", l.k.w), ("attn_v", l.v.w), ("attn_output", l.o.w),
                               ("ffn_norm", l.ffn_norm), ("ffn_gate", l.gate.w), ("ffn_up", l.up.w), ("ffn_down", l.down.w)] {
                    c(format!("blk.{i}.{n}.weight"), p)?;
                }
                ms = vec![("q", l.q), ("k", l.k), ("v", l.v), ("o", l.o), ("gate", l.gate), ("up", l.up), ("down", l.down)];
            } else if label == "head" {
                c("output_norm.weight".into(), self.out_norm)?;
                if !hp.tied { c("output.weight".into(), self.output)?; ms.push(("lm_head", self.lm_head)); }
            } else if label == "token_embd" {
                c("token_embd.weight".into(), self.embd.w)?;
                ms.push(("token_embd", self.embd));
                if hp.tied { ms.push(("lm_head", self.lm_head)); }
            } else if label == "globals" {
                if !self.ff.is_null() { c("rope_freqs.weight".into(), self.ff)?; }
            } else {
                bail!("engine layout: unknown block {label}");
            }
            for (r, m) in ms { out.push(format!("M {r} {} {} {} {} 0", o(m.w), ty(&m), m.k, m.rows)); }
        }
        Ok(out)
    }
}

/// buffers of the batched prefill (stage 2b): ub tokens per chunk
pub struct Pre {
    pub ub: usize,
    tokb: P, xb: P, xh: P, qkv: P, qkvw: usize, att16: P, tb: P, act16: P, op: P, ml: P, lg: P,
    /// Q, K, V of every layer are one matrix in memory (one GEMM)
    qkv_fused: bool,
}

fn mat_bytes(m: &Mat) -> usize { let (be, bb) = m.q.block(); m.rows * (m.k / be * bb) }

/// the dense model on the device
pub struct DenseModel {
    pub hp: Hp,
    pub ctx: usize,
    pub plan: Plan,
    pub arena: Arena,
    pub w: Bind,
    k: DnKernels,
    qk: QKernels,
    _sm: Module,
    argmax: Kernel,
    // activations (f32) and the q8 activations of the three GEMV input sizes
    x: P, xn: P, q: P, kx: P, vx: P, att: P, t: P, gt: P, up: P, act: P, pub logits: P,
    xq_e: Xq, xq_a: Xq, xq_f: Xq,
    op: P, ml: P,
    /// input token, position (device int); argmax partials and counter; host-mapped copy of the sampled token
    pub tok: P, pub pos: P, part: P, cnt: P, pub htok: DevBuf,
    /// per layer: K and V cache
    pub(super) kv: Vec<(P, P)>,
    scale: f32, ts: f32,
    /// the device sampler of the server (None outside `xtx serve`: the other commands use the argmax only)
    pub smp: Option<crate::core::sampler::DevSampler>,
    /// batched prefill (None: ub 0, prefill as decode steps only)
    pub pre: Option<Pre>, gm: Option<Gemm>,
}

/// the KV format of a dense model (C4): the model default is K f16 + V f16; another type is refused (--kv-rot has no
/// effect on an f16 cache, as for every model)
pub fn kv_check(a: &[String]) -> Result<()> {
    // the model default of the KV format (C4): K f16, V f16, no rotation; the dense kernels support only this format
    let f = crate::core::prefill::KvFmt::from_args_def(a, false, false)?;
    if f.tag() != "hh" || f.krot || f.vrot {
        bail!("dense model: KV cache {} is not supported (the dense kernels use an f16 K and V cache; the default of this model)", f.describe());
    }
    Ok(())
}

impl DenseModel {
    /// the model shape checks of the forward pass (stage 2: what the kernels support)
    pub fn supported(g: &Gguf, hp: &Hp) -> Result<()> {
        if hp.muse_hp().is_some() { bail!("{}: the forward pass is not written yet (docs/REFACTOR_PLAN.md section 11)", hp.arch); }
        let bad = hp.check(g);
        if !bad.is_empty() { bail!("tensor map: {}", bad.join("; ")); }
        let Some(nkv) = hp.n_head_kv() else { bail!("per-layer KV head counts are not supported yet") };
        if hp.layers.iter().any(|l| l.window.is_some()) { bail!("window layers are not supported yet"); }
        if hp.head_dim_v != hp.head_dim { bail!("head dim of V {} != head dim of K {}", hp.head_dim_v, hp.head_dim); }
        if !ATTN_SHAPES.contains(&(hp.head_dim, hp.n_head / nkv)) { bail!("attention shape: head dim {}, group {} (instantiated: {ATTN_SHAPES:?})", hp.head_dim, hp.n_head / nkv); }
        let e = g.tensor("token_embd.weight")?;
        if e.qtype != QType::Q8_0 { bail!("token_embd type {:?}: the embedding kernel is Q8_0 only", e.qtype); }
        for n in [hp.n_embd, hp.n_ff, hp.n_head * hp.head_dim] { if n % 32 != 0 { bail!("size {n} is not a multiple of 32 (q8 activations)"); } }
        Ok(())
    }

    /// allocate everything, upload the weights as the plan says and check the upload (first and last bytes of each copy)
    /// ub: tokens per chunk of the batched prefill (0: no batched prefill buffers)
    pub fn load(h: &Hip, g: &Gguf, hp: &Hp, ctx: usize, ub: usize) -> Result<Self> {
        Self::supported(g, hp)?;
        if ctx == 0 || ctx > hp.n_ctx_train { bail!("ctx {ctx}: 1 to {} (training context)", hp.n_ctx_train); }
        let p = plan(g, hp)?;
        let mut ar = Arena::default();
        let t0 = std::time::Instant::now();
        let mut bases = vec![];
        for b in &p.blocks {
            let base = ar.alloc(h, b.bytes, &b.label)?;
            for c in &b.copies { h.h2d_ptr(off(base, c.dst), g.bytes(&g.tensors[c.tensor]))?; }
            bases.push(base as usize);
        }
        h.sync()?;
        let up_s = t0.elapsed().as_secs_f64();
        // the upload check: the first and the last (up to) 256 bytes of every copy
        let mut nchk = 0;
        for (b, &base) in p.blocks.iter().zip(&bases) {
            for c in &b.copies {
                let src = g.bytes(&g.tensors[c.tensor]);
                let n = src.len().min(256);
                for o in [0, src.len() - n] {
                    let mut v = vec![0u8; n];
                    h.d2h_ptr(&mut v, off(base as P, c.dst + o))?;
                    if v != src[o..o + n] { bail!("upload check: {} differs at offset {o}", g.tensors[c.tensor].name); }
                    nchk += 1;
                }
            }
        }
        println!("dense: {} blocks, {:.1} MiB uploaded in {up_s:.2} s, {nchk} upload checks ok", p.blocks.len(), p.total_bytes() as f64 / 1048576.0);
        let w = Bind::new(g, hp, &p, &bases)?;
        let nkv = hp.n_head_kv().unwrap();
        let (e, ff, qd, kd) = (hp.n_embd, hp.n_ff, hp.n_head * hp.head_dim, nkv * hp.head_dim);
        let mut f = |n: usize, name: &str| ar.alloc(h, n * 4, name);
        let (x, xn, q, kx, vx, att, t) = (f(e, "x")?, f(e, "xn")?, f(qd, "q")?, f(kd, "k")?, f(kd, "v")?, f(qd, "att")?, f(e, "t")?);
        let (gt, up, act, logits) = (f(ff, "gate")?, f(ff, "up")?, f(ff, "act")?, f(hp.n_vocab, "logits")?);
        let (op, ml) = (f(hp.n_head * ATT_SPLITS * hp.head_dim, "att_op")?, f(hp.n_head * ATT_SPLITS * 2, "att_ml")?);
        let (tok, pos, part, cnt) = (f(1, "tok")?, f(1, "pos")?, f(512, "amax_part")?, f(16, "amax_cnt")?);
        let mut xq = |n: usize, name: &str| -> Result<Xq> {
            Ok(Xq { q: DevBuf { ptr: ar.alloc(h, n, &format!("{name}_q"))?, bytes: n }, d: DevBuf { ptr: ar.alloc(h, n / 32 * 4, &format!("{name}_d"))?, bytes: n / 32 * 4 }, n })
        };
        let (xq_e, xq_a, xq_f) = (xq(e, "xq_e")?, xq(qd, "xq_a")?, xq(ff, "xq_f")?);
        let kvb = nkv * ctx * hp.head_dim * 2;
        let mut kv = vec![];
        for l in 0..hp.n_layer {
            let (kc, vc) = (ar.alloc(h, kvb, &format!("k_cache_{l}"))?, ar.alloc(h, kvb, &format!("v_cache_{l}"))?);
            h.memset_ptr(kc, 0, kvb)?; h.memset_ptr(vc, 0, kvb)?;
            kv.push((kc, vc));
        }
        for (pp, n) in [(tok, 4), (pos, 4), (cnt, 64), (part, 2048)] { h.memset_ptr(pp, 0, n)?; }
        let pre = if ub == 0 { None } else {
            let ub = ub.min(ctx);
            let l0 = &w.layers[0];
            for (i, l) in w.layers.iter().enumerate() {
                for m in [&l.q, &l.k, &l.v, &l.o, &l.gate, &l.up, &l.down] {
                    if !crate::core::prefill::GEMM_TYPES.contains(&m.q) || m.rows % 128 != 0 || m.k % 64 != 0 { bail!("batched prefill: layer {i}: matrix {:?} {}x{} has no GEMM", m.q, m.rows, m.k); }
                }
                if l.up.w as usize != l.gate.w as usize + mat_bytes(&l.gate) || l.up.q != l.gate.q { bail!("batched prefill: layer {i}: ffn_gate and ffn_up are not one matrix in memory (swiglu GEMM)"); }
            }
            if w.lm_head.rows % 128 != 0 || !crate::core::prefill::GEMM_TYPES.contains(&w.lm_head.q) { bail!("batched prefill: LM head has no GEMM"); }
            let qkv_fused = w.layers.iter().all(|l| l.k.w as usize == l.q.w as usize + mat_bytes(&l.q) && l.v.w as usize == l.k.w as usize + mat_bytes(&l.k)
                && l.q.q == l.k.q && l.k.q == l.v.q);
            let qkvw = l0.q.rows + l0.k.rows + l0.v.rows;
            let ns = PRE_SPLITS;
            Some(Pre {
                ub, qkvw, qkv_fused,
                tokb: ar.alloc(h, ub * 4, "pre_tok")?, xb: ar.alloc(h, ub * e * 4, "pre_x")?, xh: ar.alloc(h, ub * e.max(qd) * 2, "pre_xh")?,
                qkv: ar.alloc(h, ub * qkvw * 4, "pre_qkv")?, att16: ar.alloc(h, ub * qd * 2, "pre_att16")?, tb: ar.alloc(h, ub * e * 4, "pre_t")?,
                act16: ar.alloc(h, ub * ff * 2, "pre_act16")?, op: ar.alloc(h, ub * hp.n_head * ns * hp.head_dim * 4, "pre_op")?,
                ml: ar.alloc(h, ub * hp.n_head * ns * 2 * 4, "pre_ml")?, lg: ar.alloc(h, LROWS * hp.n_vocab * 4, "pre_logits")?,
            })
        };
        let gm = if pre.is_some() { Some(Gemm::load(h)?) } else { None };
        let htok = h.host_alloc(64)?;
        unsafe { std::ptr::write_bytes(htok.ptr as *mut u8, 0, 64); }
        let sm = h.load_module(&std::fs::read("kernels/sample.hsaco").context("kernels/sample.hsaco (run ./build.sh)")?)?;
        let argmax = h.kernel(&sm, "q4_argmax_mb_h")?;
        println!("dense: ctx {ctx}, KV cache {:.1} MiB (f16), device memory {:.1} MiB", (2 * kvb * hp.n_layer) as f64 / 1048576.0, ar.bytes() as f64 / 1048576.0);
        Ok(DenseModel {
            k: DnKernels::load(h)?, qk: QKernels::load(h)?, _sm: sm, argmax,
            x, xn, q, kx, vx, att, t, gt, up, act, logits, xq_e, xq_a, xq_f, op, ml, tok, pos, part, cnt, htok, kv,
            scale: 1.0 / (hp.head_dim as f32).sqrt(), ts: theta_scale(hp.rope_base, hp.n_rot),
            hp: hp.clone(), ctx, plan: p, arena: ar, w, pre, gm, smp: None,
        })
    }

    fn mv(&self, h: &Hip, m: &Mat, xq: &Xq, y: P) -> Result<()> {
        let a = GemvArgs { w: m.w, k: m.k, nrows: m.rows, expert_stride: 0, ids: null(), nslots: 1, x_stride: 0 };
        self.qk.gemv_raw(h, m.q, QKernels::default_cfg(m.q, m.k), &a, xq.q.ptr, xq.d.ptr, y)
    }
    fn quant(&self, h: &Hip, x: P, xq: &Xq) -> Result<()> { self.qk.quantize(h, &DevBuf { ptr: x, bytes: xq.n * 4 }, xq) }

    /// all launches of one decode step: token from `tok`, position from `pos`; ends with the argmax -> tok (and htok),
    /// pos += 1. Eager or inside a graph capture (fixed arguments only).
    pub fn record(&self, h: &Hip) -> Result<()> {
        let hp = &self.hp;
        let (e, d) = (hp.n_embd, hp.head_dim);
        let nkv = hp.layers[0].n_head_kv;
        let g = hp.n_head / nkv;
        if prof::seg_on() { prof::seg(h, "decode step"); }
        self.k.embed_q8_0(h, self.w.embd.w, self.tok, self.x, e, hp.n_vocab, 1)?;
        for (l, lw) in self.w.layers.iter().enumerate() {
            let (kc, vc) = self.kv[l];
            self.k.rmsnorm(h, self.x, lw.attn_norm, self.xn, e, 1, hp.eps)?;
            self.quant(h, self.xn, &self.xq_e)?;
            self.mv(h, &lw.q, &self.xq_e, self.q)?;
            self.mv(h, &lw.k, &self.xq_e, self.kx)?;
            self.mv(h, &lw.v, &self.xq_e, self.vx)?;
            self.k.rope_kv(h, d, &RopeArgs { q: self.q, q_stride: hp.n_head * d, k: self.kx, v: self.vx, kv_stride: nkv * d, kc, vc, kv_ctx: self.ctx,
                pos: self.pos, ff: self.w.ff, theta_scale: self.ts, n_rot: hp.n_rot, n_head: hp.n_head, n_kv: nkv, t: 1 })?;
            self.k.attn_dec(h, d, g, &AttnArgs { q: self.q, kc, vc, kv_ctx: self.ctx, win: 0, pos: self.pos, scale: self.scale, op: self.op, ml: self.ml,
                ns: ATT_SPLITS, n_kv: nkv, gate: null(), out: self.att })?;
            self.quant(h, self.att, &self.xq_a)?;
            self.mv(h, &lw.o, &self.xq_a, self.t)?;
            self.k.add(h, self.x, self.t, self.x, e)?;
            self.k.rmsnorm(h, self.x, lw.ffn_norm, self.xn, e, 1, hp.eps)?;
            self.quant(h, self.xn, &self.xq_e)?;
            self.mv(h, &lw.gate, &self.xq_e, self.gt)?;
            self.mv(h, &lw.up, &self.xq_e, self.up)?;
            self.k.swiglu(h, self.gt, self.up, self.act, hp.n_ff)?;
            self.quant(h, self.act, &self.xq_f)?;
            self.mv(h, &lw.down, &self.xq_f, self.t)?;
            self.k.add(h, self.x, self.t, self.x, e)?;
        }
        self.k.rmsnorm(h, self.x, self.w.out_norm, self.xn, e, 1, hp.eps)?;
        self.quant(h, self.xn, &self.xq_e)?;
        self.mv(h, &self.w.lm_head, &self.xq_e, self.logits)?;
        let n = hp.n_vocab;
        let gr = n.div_ceil(1024).clamp(1, 256) as u32;
        h.run(&self.argmax, (gr, 1, 1), 256, &mut Args::new().ptr(self.logits).i32(n as i32).ptr(self.tok).ptr(self.pos).ptr(self.part).ptr(self.cnt)
            .ptr(null()).ptr(null()).ptr(self.htok.ptr))
    }

    /// Batched prefill (stage 2b, eager) of `toks` at positions 0..len: chunks of ub tokens (embedding, per layer the
    /// f16-input GEMMs, RoPE + KV store of the chunk, causal prefill attention, residual adds), then the final norm and the
    /// LM head GEMM for the positions >= `from` (and always the last one). Afterwards the device holds the first generated
    /// token (argmax of the last row) in `tok` / `htok` and the position len, as after the decode-step prefill.
    /// `rows`: called with (position, logits) for each position >= from, in order.
    pub fn prefill(&self, h: &Hip, toks: &[i32], from: usize, rows: impl FnMut(usize, &[f32]) -> Result<()>) -> Result<i32> {
        self.prefill_at(h, 0, toks, from, rows)
    }
    /// `prefill` of `toks` at positions pos0.. (the KV of 0..pos0 is already there: the server's prompt pieces); `from`
    /// and the index given to `rows` count from the first token of `toks`
    pub fn prefill_at(&self, h: &Hip, pos0: usize, toks: &[i32], from: usize, mut rows: impl FnMut(usize, &[f32]) -> Result<()>) -> Result<i32> {
        let (Some(pr), Some(gm)) = (&self.pre, &self.gm) else { bail!("batched prefill: the model was loaded with ub 0") };
        let hp = &self.hp;
        if toks.is_empty() || pos0 + toks.len() > self.ctx { bail!("prefill of {} tokens at position {pos0} (ctx {})", toks.len(), self.ctx); }
        if let Some(t) = toks.iter().find(|&&t| t < 0 || t as usize >= hp.n_vocab) { bail!("token {t} out of range"); }
        let (e, d, ff, nv) = (hp.n_embd, hp.head_dim, hp.n_ff, hp.n_vocab);
        let nkv = hp.layers[0].n_head_kv;
        let (g, qd, kd) = (hp.n_head / nkv, hp.n_head * d, nkv * d);
        let from = from.min(toks.len() - 1);
        let mut row = vec![0u8; nv * 4];
        let mut p0 = 0;
        for ch in toks.chunks(pr.ub) {
            let t = ch.len();
            h.sync()?;
            if prof::seg_on() { prof::seg(h, &format!("prefill ub {} d{}", pr.ub, prof::depth_bucket(pos0 + p0))); }
            h.h2d_ptr(pr.tokb, &ch.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>())?;
            self.put_pos(h, pos0 + p0)?;
            self.k.embed_q8_0(h, self.w.embd.w, pr.tokb, pr.xb, e, nv, t)?;
            for (l, lw) in self.w.layers.iter().enumerate() {
                let (kc, vc) = self.kv[l];
                self.k.rmsnorm_h(h, pr.xb, lw.attn_norm, pr.xh, e, t, hp.eps)?;
                if pr.qkv_fused {
                    gm.gemm(h, lw.q.q, lw.q.w, e, pr.qkvw, pr.xh, e, pr.qkv, pr.qkvw, t)?;
                } else {
                    for (m, o) in [(&lw.q, 0), (&lw.k, qd), (&lw.v, qd + kd)] { gm.gemm(h, m.q, m.w, e, m.rows, pr.xh, e, off(pr.qkv, o * 4), pr.qkvw, t)?; }
                }
                self.k.rope_kv(h, d, &RopeArgs { q: pr.qkv, q_stride: pr.qkvw, k: off(pr.qkv, qd * 4), v: off(pr.qkv, (qd + kd) * 4), kv_stride: pr.qkvw,
                    kc, vc, kv_ctx: self.ctx, pos: self.pos, ff: self.w.ff, theta_scale: self.ts, n_rot: hp.n_rot, n_head: hp.n_head, n_kv: nkv, t })?;
                self.k.attn_pre(h, d, g, &AttnArgs { q: pr.qkv, kc, vc, kv_ctx: self.ctx, win: 0, pos: self.pos, scale: self.scale, op: pr.op, ml: pr.ml,
                    ns: PRE_SPLITS, n_kv: nkv, gate: null(), out: pr.att16 }, pr.qkvw, t)?;
                gm.gemm(h, lw.o.q, lw.o.w, qd, e, pr.att16, qd, pr.tb, e, t)?;
                self.k.add(h, pr.xb, pr.tb, pr.xb, t * e)?;
                self.k.rmsnorm_h(h, pr.xb, lw.ffn_norm, pr.xh, e, t, hp.eps)?;
                gm.gemm_sw(h, lw.gate.q, lw.gate.w, e, 2 * ff, pr.xh, e, pr.act16, ff, t)?;
                gm.gemm(h, lw.down.q, lw.down.w, ff, e, pr.act16, ff, pr.tb, e, t)?;
                self.k.add(h, pr.xb, pr.tb, pr.xb, t * e)?;
            }
            // logits of the chunk's positions >= from, LROWS rows per LM head GEMM
            let mut r0 = from.saturating_sub(p0).min(t);
            while r0 < t {
                let nr = (t - r0).min(LROWS);
                self.k.rmsnorm_h(h, off(pr.xb, r0 * e * 4), self.w.out_norm, pr.xh, e, nr, hp.eps)?;
                gm.gemm(h, self.w.lm_head.q, self.w.lm_head.w, e, self.w.lm_head.rows, pr.xh, e, pr.lg, nv, nr)?;
                h.sync()?;
                for i in 0..nr {
                    h.d2h_ptr(&mut row, off(pr.lg, i * nv * 4))?;
                    let v: Vec<f32> = row.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
                    rows(p0 + r0 + i, &v)?;
                }
                if p0 + r0 + nr == toks.len() {
                    // the first generated token: argmax of the last row; the argmax advances the position to len
                    self.put_pos(h, pos0 + toks.len() - 1)?;
                    let gr = nv.div_ceil(1024).clamp(1, 256) as u32;
                    h.run(&self.argmax, (gr, 1, 1), 256, &mut Args::new().ptr(off(pr.lg, (nr - 1) * nv * 4)).i32(nv as i32).ptr(self.tok).ptr(self.pos)
                        .ptr(self.part).ptr(self.cnt).ptr(null()).ptr(null()).ptr(self.htok.ptr))?;
                }
                r0 += nr;
            }
            p0 += t;
        }
        h.stream_sync()?;
        Ok(unsafe { *(self.htok.ptr as *const i32) })
    }

    /// input token and position of the next step (synchronous host -> device copies)
    pub fn put_token(&self, h: &Hip, t: i32) -> Result<()> {
        if t < 0 || t as usize >= self.hp.n_vocab { bail!("token {t} out of range (vocabulary {})", self.hp.n_vocab); }
        h.sync()?;
        h.h2d_ptr(self.tok, &t.to_le_bytes())
    }
    pub fn put_pos(&self, h: &Hip, pos: usize) -> Result<()> {
        if pos >= self.ctx { bail!("position {pos} >= ctx {}", self.ctx); }
        h.sync()?;
        h.h2d_ptr(self.pos, &(pos as i32).to_le_bytes())
    }
    pub fn read_logits(&self, h: &Hip) -> Result<Vec<f32>> {
        h.sync()?;
        let mut v = vec![0u8; self.hp.n_vocab * 4];
        h.d2h_ptr(&mut v, self.logits)?;
        Ok(v.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect())
    }
}

// The core traits (src/core/engine.rs). One graph per step (no host hook, one variant); the position advances on the
// device (the argmax increments it), the token of the next step is the argmax output (device-chained), so the core
// Decoder replays the same graph for every step.
impl crate::core::engine::Model for DenseModel {
    fn graphs_ok(&self) -> bool { true }
}
// no draft head: the speculative part of the server traits is the core stub (C6)
crate::no_spec!(DenseModel);

impl crate::core::engine::Decode for DenseModel {
    const VARIANTS: usize = 1;
    fn step_plan(&self) -> crate::core::engine::StepPlan { crate::core::engine::StepPlan { a: 0, hook: None } }
    fn warmup_variants(&self) -> &'static [usize] { &[0] }
    fn variant(&self) -> usize { 0 }
    fn set_variant(&self, _v: usize) {}
    /// the step of the token seq.last() at position seq.len() - 1 (the device position must already be there)
    fn begin_step(&self, _h: &Hip, seq: &[i32]) -> Result<usize> {
        if seq.is_empty() || seq.len() > self.ctx { bail!("decode step at position {} (ctx {})", seq.len() as i64 - 1, self.ctx); }
        Ok(0)
    }
    fn record(&self, h: &Hip, _part: u32) -> Result<()> { DenseModel::record(self, h) }
    fn host_hook(&self, _h: &Hip, _hook: u32, _seq: &[i32]) -> Result<()> { Ok(()) }
    fn hook_name(&self, _hook: u32) -> &'static str { "none" }
    fn set_token(&self, h: &Hip, t: i32) -> Result<()> { self.put_token(h, t) }
    fn set_pos(&self, h: &Hip, pos: usize) -> Result<()> { self.put_pos(h, pos) }
    fn logits(&self, h: &Hip) -> Result<Vec<f32>> { self.read_logits(h) }
    fn host_tok(&self) -> i32 { unsafe { *(self.htok.ptr as *const i32) } }
}

//! The dense model on the GPU (docs/REFACTOR_PLAN.md 10.3, stage 2): the weights in device blocks as the weight plan says,
//! the activation buffers, the f16 KV cache (linear [n_kv][ctx][D] per layer, 10.6), and the forward pass of one decode
//! step (`record`: embedding, the layers, final norm, LM head, argmax). Every device buffer (weights included) has a guard
//! zone before and after it (`Arena`); `Arena::check` finds a write outside a buffer.
//! `Bind` holds the device pointers that the forward pass uses. It is computed from the plan and the block base
//! addresses only, so the layout dump of the engine (`Bind::lines`) can be made with fake addresses and no GPU; it must
//! equal the plan's layout lines (hash e198ce1fd37219c4 for Llama-3.2-1B-Instruct-Q8_0, 8edfff4c9406fbb6 for
//! Muse-Glimmer-1.5-30B UD-IQ3_XXS).
//! Muse-Glimmer (docs/REFACTOR_PLAN.md 11.3) has its own decode step (`record_muse`): the Llama step is not changed. Its
//! window layers keep their K and V in a ring of `kv_ctx` slots (11.7); the global layers have ctx slots.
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
pub struct LayerW { pub attn_norm: P, pub q: Mat, pub k: Mat, pub v: Mat, pub o: Mat, pub ffn_norm: P, pub gate: Mat, pub up: Mat, pub down: Mat,
                    /// the Muse-Glimmer tensors of the layer (None for llama)
                    pub mx: Option<MuseW> }
/// the extra tensors of a Muse-Glimmer layer: QK-norm weights ([head dim]), the attention gate matrix, the post norms
#[derive(Clone, Copy, Debug)]
pub struct MuseW { pub q_norm: P, pub k_norm: P, pub gate: Mat, pub post_attn: P, pub post_ffn: P }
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
        let muse = hp.muse_hp().is_some();
        for i in 0..hp.n_layer {
            let l = format!("layer_{i}");
            let tn = |n: &str| t(&format!("blk.{i}.{n}.weight"));
            let mx = if muse {
                Some(MuseW { q_norm: tn("attn_q_norm")?, k_norm: tn("attn_k_norm")?, gate: m(&l, "attn_gate")?, post_attn: tn("post_attention_norm")?,
                             post_ffn: tn("post_ffw_norm")? })
            } else { None };
            layers.push(LayerW {
                attn_norm: tn("attn_norm")?, ffn_norm: tn("ffn_norm")?,
                q: m(&l, "q")?, k: m(&l, "k")?, v: m(&l, "v")?, o: m(&l, "o")?, gate: m(&l, "gate")?, up: m(&l, "up")?, down: m(&l, "down")?, mx,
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
                // the copies and matrices in the order of the plan (Hp::expected)
                let cs: Vec<(&str, P)> = match &l.mx {
                    None => vec![("attn_norm", l.attn_norm), ("attn_q", l.q.w), ("attn_k", l.k.w), ("attn_v", l.v.w), ("attn_output", l.o.w),
                                 ("ffn_norm", l.ffn_norm), ("ffn_gate", l.gate.w), ("ffn_up", l.up.w), ("ffn_down", l.down.w)],
                    Some(x) => vec![("attn_norm", l.attn_norm), ("attn_q", l.q.w), ("attn_k", l.k.w), ("attn_v", l.v.w), ("attn_q_norm", x.q_norm),
                                    ("attn_k_norm", x.k_norm), ("attn_gate", x.gate.w), ("attn_output", l.o.w), ("post_attention_norm", x.post_attn),
                                    ("ffn_norm", l.ffn_norm), ("ffn_gate", l.gate.w), ("ffn_up", l.up.w), ("ffn_down", l.down.w), ("post_ffw_norm", x.post_ffn)],
                };
                for (n, p) in cs { c(format!("blk.{i}.{n}.weight"), p)?; }
                ms = vec![("q", l.q), ("k", l.k), ("v", l.v)];
                if let Some(x) = &l.mx { ms.push(("attn_gate", x.gate)); }
                ms.extend([("o", l.o), ("gate", l.gate), ("up", l.up), ("down", l.down)]);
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
    /// Muse-Glimmer: the attention gate values of the chunk [ub][n_head * head_dim] f32 (null for llama)
    gq: P,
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
    /// per layer: K and V cache and its slots (kv_ctx: ctx, or the ring of a window layer)
    pub(super) kv: Vec<(P, P)>,
    pub kvc: Vec<usize>,
    /// Muse-Glimmer only: the device buffers and constants of record_muse
    mz: Option<MuseRt>,
    scale: f32, ts: f32,
    /// the device sampler of the server (None outside `xtx serve`: the other commands use the argmax only)
    pub smp: Option<crate::core::sampler::DevSampler>,
    /// batched prefill (None: ub 0, prefill as decode steps only)
    pub pre: Option<Pre>, gm: Option<Gemm>,
}

/// the Muse-Glimmer run-time part: attention gate values [n_head * head_dim] f32, a vector of ones [n_embd] (the
/// weight of the embedding RMSNorm, which has none: x * 1.0 is exact), the LM head scale and cap, the eps of the post norms
struct MuseRt { g: P, ones: P, logit_scale: f32, softcap: Option<f32>, post_eps: f32 }

/// slots of the KV cache of a layer: a window layer with `ring` keeps a ring of window + ub slots, rounded up to 256 (a
/// chunk of ub tokens stores its keys before its attention; docs/REFACTOR_PLAN.md 11.7), at most ctx; else ctx
pub fn kv_slots(window: Option<usize>, ctx: usize, ub: usize, ring: bool) -> usize {
    match window { Some(w) if ring => ((w + ub).div_ceil(256) * 256).min(ctx), _ => ctx }
}

/// The device memory a load needs (bytes): the weights of the plan, the KV caches, the activations (also of the batched
/// prefill when ub > 0), the guard zones and 512 MiB for the HIP context, the code objects and a margin
pub fn need_bytes(hp: &Hp, plan_bytes: usize, ctx: usize, ub: usize, ring: bool) -> usize {
    let nkv = hp.layers[0].n_head_kv;
    let (e, d, ff, nv) = (hp.n_embd, hp.head_dim, hp.n_ff, hp.n_vocab);
    let (qd, kd) = (hp.n_head * d, nkv * d);
    let kv: usize = hp.layers.iter().map(|l| 2 * l.n_head_kv * kv_slots(l.window, ctx, ub, ring) * d * 2).sum();
    let act = 4 * (4 * e + 3 * qd + 2 * kd + 3 * ff + nv + hp.n_head * ATT_SPLITS * (d + 2) + 2600) + (e + qd + ff) * 9 / 8;
    let pre = if ub == 0 { 0 } else {
        let qkvw = qd + 2 * kd;
        ub * (8 * e + 2 * e.max(qd) + 4 * qkvw + 6 * qd + 2 * ff + 4 * hp.n_head * PRE_SPLITS * (d + 2) + 4) + LROWS * nv * 4
    };
    plan_bytes + kv + act + pre + (4 * hp.n_layer + 64) * 2 * GUARD + (512 << 20)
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
        let muse = hp.muse_hp().is_some();
        let bad = hp.check(g);
        if !bad.is_empty() { bail!("tensor map: {}", bad.join("; ")); }
        let Some(nkv) = hp.n_head_kv() else { bail!("per-layer KV head counts are not supported yet") };
        if !muse && hp.layers.iter().any(|l| l.window.is_some()) { bail!("window layers are not supported yet"); }
        if hp.head_dim_v != hp.head_dim { bail!("head dim of V {} != head dim of K {}", hp.head_dim_v, hp.head_dim); }
        if !ATTN_SHAPES.contains(&(hp.head_dim, hp.n_head / nkv)) { bail!("attention shape: head dim {}, group {} (instantiated: {ATTN_SHAPES:?})", hp.head_dim, hp.n_head / nkv); }
        // the gated merge is instantiated for head dim 128 only
        if muse && hp.head_dim != 128 { bail!("muse-glimmer: head dim {} (the gated attention merge is instantiated for 128)", hp.head_dim); }
        let e = g.tensor("token_embd.weight")?;
        match e.qtype {
            QType::Q8_0 => {}
            QType::Q4K if hp.n_embd % 256 == 0 => {}
            q => bail!("token_embd type {q:?} (n_embd {}): the embedding kernels are Q8_0 and Q4_K (n_embd % 256 == 0)", hp.n_embd),
        }
        for n in [hp.n_embd, hp.n_ff, hp.n_head * hp.head_dim] { if n % 32 != 0 { bail!("size {n} is not a multiple of 32 (q8 activations)"); } }
        Ok(())
    }

    /// allocate everything, upload the weights as the plan says and check the upload (first and last bytes of each copy)
    /// ub: tokens per chunk of the batched prefill (0: no batched prefill buffers)
    pub fn load(h: &Hip, g: &Gguf, hp: &Hp, ctx: usize, ub: usize) -> Result<Self> { Self::load_ring(h, g, hp, ctx, ub, true) }
    /// `load`; ring false: the window layers get ctx slots as the global layers (the ring check of 11.10)
    pub fn load_ring(h: &Hip, g: &Gguf, hp: &Hp, ctx: usize, ub: usize, ring: bool) -> Result<Self> {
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
        let kvc: Vec<usize> = hp.layers.iter().map(|l| kv_slots(l.window, ctx, ub, ring)).collect();
        let mut kv = vec![];
        let mut kv_bytes = 0;
        for (l, &slots) in kvc.iter().enumerate() {
            let kvb = nkv * slots * hp.head_dim * 2;
            let (kc, vc) = (ar.alloc(h, kvb, &format!("k_cache_{l}"))?, ar.alloc(h, kvb, &format!("v_cache_{l}"))?);
            h.memset_ptr(kc, 0, kvb)?; h.memset_ptr(vc, 0, kvb)?;
            kv.push((kc, vc));
            kv_bytes += 2 * kvb;
        }
        let mz = match hp.muse_hp() {
            None => None,
            Some(mh) => {
                let (gb, ones) = (ar.alloc(h, qd * 4, "attn_gate")?, ar.alloc(h, e * 4, "ones")?);
                h.memset_ptr(gb, 0, qd * 4)?;
                h.h2d_ptr(ones, &vec![1f32; e].iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>())?;
                Some(MuseRt { g: gb, ones, logit_scale: mh.logit_scale, softcap: mh.softcap, post_eps: mh.post_norm_eps })
            }
        };
        for (pp, n) in [(tok, 4), (pos, 4), (cnt, 64), (part, 2048)] { h.memset_ptr(pp, 0, n)?; }
        let pre = if ub == 0 { None } else {
            let ub = ub.min(ctx);
            let l0 = &w.layers[0];
            for (i, l) in w.layers.iter().enumerate() {
                let mg = l.mx.as_ref().map(|x| x.gate);
                for m in [&l.q, &l.k, &l.v, &l.o, &l.gate, &l.up, &l.down].into_iter().chain(mg.as_ref()) {
                    if !crate::core::prefill::GEMM_TYPES.contains(&m.q) || m.rows % 128 != 0 || m.k % 64 != 0 { bail!("batched prefill: layer {i}: matrix {:?} {}x{} has no GEMM", m.q, m.rows, m.k); }
                }
                if l.up.w as usize != l.gate.w as usize + mat_bytes(&l.gate) || l.up.q != l.gate.q { bail!("batched prefill: layer {i}: ffn_gate and ffn_up are not one matrix in memory (swiglu GEMM)"); }
            }
            // (muse-glimmer: the logits rows of the prefill use the decode LM head GEMV, any row count)
            if hp.muse_hp().is_none() && (w.lm_head.rows % 128 != 0 || !crate::core::prefill::GEMM_TYPES.contains(&w.lm_head.q)) { bail!("batched prefill: LM head has no GEMM"); }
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
                gq: if hp.muse_hp().is_some() { ar.alloc(h, ub * qd * 4, "pre_gate")? } else { null() },
            })
        };
        let gm = if pre.is_some() { Some(Gemm::load(h)?) } else { None };
        let htok = h.host_alloc(64)?;
        unsafe { std::ptr::write_bytes(htok.ptr as *mut u8, 0, 64); }
        let sm = h.load_module(&std::fs::read("kernels/sample.hsaco").context("kernels/sample.hsaco (run ./build.sh)")?)?;
        let argmax = h.kernel(&sm, "q4_argmax_mb_h")?;
        let rings = kvc.iter().filter(|&&c| c != ctx).count();
        println!("dense: ctx {ctx}, KV cache {:.1} MiB (f16{}), device memory {:.1} MiB", kv_bytes as f64 / 1048576.0,
                 if rings > 0 { format!(", {rings} window layers with a ring of {} slots", kvc.iter().min().unwrap()) } else { String::new() }, ar.bytes() as f64 / 1048576.0);
        Ok(DenseModel {
            k: DnKernels::load(h)?, qk: QKernels::load(h)?, _sm: sm, argmax,
            x, xn, q, kx, vx, att, t, gt, up, act, logits, xq_e, xq_a, xq_f, op, ml, tok, pos, part, cnt, htok, kv, kvc, mz,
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
        if let Some(mz) = &self.mz { return self.record_muse(h, mz); }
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

    /// the embedding rows of `t` token ids at tok -> y [t][n_embd] f32 (the kernel of the table type)
    fn embed(&self, h: &Hip, tok: P, y: P, t: usize) -> Result<()> {
        let (e, nv) = (self.hp.n_embd, self.hp.n_vocab);
        match self.w.embd.q {
            QType::Q4K => self.k.embed_q4_k(h, self.w.embd.w, tok, y, e, nv, t),
            _ => self.k.embed_q8_0(h, self.w.embd.w, tok, y, e, nv, t),
        }
    }

    /// One Muse-Glimmer decode step (docs/REFACTOR_PLAN.md 11.3, the order of llama.cpp src/models/muse-glimmer.cpp):
    /// embedding and its RMSNorm (no weight); per layer: attn_norm, Q / K / V and the gate projection, QK-norm per head,
    /// RoPE on the window layers only (n_rot 0 on a global layer: K and V are only stored), the attention (window or
    /// global) with the sigmoid gate in the merge, O, the post-attention norm (eps 1e-8), the residual add, ffn_norm,
    /// SwiGLU FFN, the post-FFN norm, the residual add; then the final norm, the LM head, the logit scale and soft cap
    /// (the logits that leave the GPU are the capped ones) and the argmax. Fixed arguments only (graph capture).
    fn record_muse(&self, h: &Hip, mz: &MuseRt) -> Result<()> {
        let hp = &self.hp;
        let (e, d) = (hp.n_embd, hp.head_dim);
        let nkv = hp.layers[0].n_head_kv;
        let g = hp.n_head / nkv;
        // profiler tags (src/core/prof.rs; inert without --profile): role, layer kind, quant type and weight bytes
        let wop = |role: &'static str, m: &Mat| prof::Op::new(role).q(m.q.kname().unwrap_or("?")).bytes(mat_bytes(m) as u64).flops(2.0 * (m.rows * m.k) as f64);
        let eop = |role: &'static str, bytes: usize| prof::Op::new(role).bytes(bytes as u64);
        if prof::seg_on() { prof::seg(h, "decode step"); }
        {
            let _o = prof::op(|| eop("embed", e * 144 / 256 + 4 * e));
            self.embed(h, self.tok, self.x, 1)?;
        }
        {
            let _o = prof::op(|| eop("norm", 8 * e));
            self.k.rmsnorm(h, self.x, mz.ones, self.x, e, 1, hp.eps)?;
        }
        for (l, lw) in self.w.layers.iter().enumerate() {
            let mw = lw.mx.as_ref().context("muse layer without its tensors")?;
            let lh = &hp.layers[l];
            let _ly = prof::layer(l as i32, if lh.window.is_some() { "local" } else { "global" });
            let ((kc, vc), kv_ctx) = (self.kv[l], self.kvc[l]);
            { let _o = prof::op(|| eop("norm", 12 * e)); self.k.rmsnorm(h, self.x, lw.attn_norm, self.xn, e, 1, hp.eps)?; }
            { let _o = prof::op(|| eop("quant", 4 * e + e * 9 / 8)); self.quant(h, self.xn, &self.xq_e)?; }
            { let _o = prof::op(|| wop("attn_q", &lw.q)); self.mv(h, &lw.q, &self.xq_e, self.q)?; }
            { let _o = prof::op(|| wop("attn_k", &lw.k)); self.mv(h, &lw.k, &self.xq_e, self.kx)?; }
            { let _o = prof::op(|| wop("attn_v", &lw.v)); self.mv(h, &lw.v, &self.xq_e, self.vx)?; }
            { let _o = prof::op(|| wop("attn_gate", &mw.gate)); self.mv(h, &mw.gate, &self.xq_e, mz.g)?; }
            // QK-norm: one RMSNorm per head of d values, in place
            {
                let _o = prof::op(|| eop("qk_norm", 8 * (hp.n_head + nkv) * d));
                self.k.rmsnorm(h, self.q, mw.q_norm, self.q, d, hp.n_head, hp.eps)?;
                self.k.rmsnorm(h, self.kx, mw.k_norm, self.kx, d, nkv, hp.eps)?;
            }
            {
                let _o = prof::op(|| eop("rope_kv", 8 * hp.n_head * d + 12 * nkv * d));
                self.k.rope_kv(h, d, &RopeArgs { q: self.q, q_stride: hp.n_head * d, k: self.kx, v: self.vx, kv_stride: nkv * d, kc, vc, kv_ctx,
                    pos: self.pos, ff: null(), theta_scale: self.ts, n_rot: if lh.rope { hp.n_rot } else { 0 }, n_head: hp.n_head, n_kv: nkv, t: 1 })?;
            }
            {
                // (the KV bytes depend on the depth and the window: the report computes them, tools/prof_dense.py)
                let _o = prof::op(|| prof::Op::new(if lh.window.is_some() { "attn_local" } else { "attn_global" }));
                self.k.attn_dec(h, d, g, &AttnArgs { q: self.q, kc, vc, kv_ctx, win: lh.window.unwrap_or(0), pos: self.pos, scale: self.scale, op: self.op,
                    ml: self.ml, ns: ATT_SPLITS, n_kv: nkv, gate: mz.g, out: self.att })?;
            }
            { let _o = prof::op(|| eop("quant", 4 * hp.n_head * d + hp.n_head * d * 9 / 8)); self.quant(h, self.att, &self.xq_a)?; }
            { let _o = prof::op(|| wop("attn_out", &lw.o)); self.mv(h, &lw.o, &self.xq_a, self.t)?; }
            { let _o = prof::op(|| eop("norm", 12 * e)); self.k.rmsnorm(h, self.t, mw.post_attn, self.t, e, 1, mz.post_eps)?; }
            { let _o = prof::op(|| eop("add", 12 * e)); self.k.add(h, self.x, self.t, self.x, e)?; }
            { let _o = prof::op(|| eop("norm", 12 * e)); self.k.rmsnorm(h, self.x, lw.ffn_norm, self.xn, e, 1, hp.eps)?; }
            { let _o = prof::op(|| eop("quant", 4 * e + e * 9 / 8)); self.quant(h, self.xn, &self.xq_e)?; }
            { let _o = prof::op(|| wop("ffn_gate", &lw.gate)); self.mv(h, &lw.gate, &self.xq_e, self.gt)?; }
            { let _o = prof::op(|| wop("ffn_up", &lw.up)); self.mv(h, &lw.up, &self.xq_e, self.up)?; }
            { let _o = prof::op(|| eop("swiglu", 12 * hp.n_ff)); self.k.swiglu(h, self.gt, self.up, self.act, hp.n_ff)?; }
            { let _o = prof::op(|| eop("quant", 4 * hp.n_ff + hp.n_ff * 9 / 8)); self.quant(h, self.act, &self.xq_f)?; }
            { let _o = prof::op(|| wop("ffn_down", &lw.down)); self.mv(h, &lw.down, &self.xq_f, self.t)?; }
            { let _o = prof::op(|| eop("norm", 12 * e)); self.k.rmsnorm(h, self.t, mw.post_ffn, self.t, e, 1, mz.post_eps)?; }
            { let _o = prof::op(|| eop("add", 12 * e)); self.k.add(h, self.x, self.t, self.x, e)?; }
        }
        let n = hp.n_vocab;
        { let _o = prof::op(|| eop("norm", 12 * e)); self.k.rmsnorm(h, self.x, self.w.out_norm, self.xn, e, 1, hp.eps)?; }
        { let _o = prof::op(|| eop("quant", 4 * e + e * 9 / 8)); self.quant(h, self.xn, &self.xq_e)?; }
        { let _o = prof::op(|| wop("lm_head", &self.w.lm_head)); self.mv(h, &self.w.lm_head, &self.xq_e, self.logits)?; }
        { let _o = prof::op(|| eop("softcap", 8 * n)); self.k.softcap(h, self.logits, self.logits, n, mz.logit_scale, mz.softcap)?; }
        let _o = prof::op(|| eop("argmax", 4 * n));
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
        if let Some(mz) = &self.mz { return self.prefill_muse(h, pr, gm, mz, pos0, toks, from, rows); }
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

    /// The batched prefill of Muse-Glimmer (the order of record_muse for a chunk of t tokens): embedding and its norm, per
    /// layer the f16-input GEMMs (Q, K, V as one GEMM when they are one matrix, the gate projection), the QK-norm per head,
    /// RoPE (window layers) and the KV store of the chunk in the layer's slots (ring), the causal prefill attention with
    /// the window and the gated f16 merge, O, the post norms and residual adds, the SwiGLU FFN. The logits of the positions
    /// >= from come from the decode LM head (RMSNorm, q8 GEMV, scale and soft cap) row by row (the vocabulary 202048 is
    /// not a multiple of the GEMM tile); the argmax of the last row gives the first token and the position len.
    #[allow(clippy::too_many_arguments)]
    fn prefill_muse(&self, h: &Hip, pr: &Pre, gm: &Gemm, mz: &MuseRt, pos0: usize, toks: &[i32], from: usize,
                    mut rows: impl FnMut(usize, &[f32]) -> Result<()>) -> Result<i32> {
        let hp = &self.hp;
        if toks.is_empty() || pos0 + toks.len() > self.ctx { bail!("prefill of {} tokens at position {pos0} (ctx {})", toks.len(), self.ctx); }
        if let Some(t) = toks.iter().find(|&&t| t < 0 || t as usize >= hp.n_vocab) { bail!("token {t} out of range"); }
        let (e, d, ff, nv) = (hp.n_embd, hp.head_dim, hp.n_ff, hp.n_vocab);
        let nkv = hp.layers[0].n_head_kv;
        let (g, qd, kd) = (hp.n_head / nkv, hp.n_head * d, nkv * d);
        let from = from.min(toks.len() - 1);
        let mut p0 = 0;
        for ch in toks.chunks(pr.ub) {
            let t = ch.len();
            h.sync()?;
            if prof::seg_on() { prof::seg(h, &format!("prefill ub {} d{}", pr.ub, prof::depth_bucket(pos0 + p0))); }
            h.h2d_ptr(pr.tokb, &ch.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>())?;
            self.put_pos(h, pos0 + p0)?;
            self.embed(h, pr.tokb, pr.xb, t)?;
            self.k.rmsnorm(h, pr.xb, mz.ones, pr.xb, e, t, hp.eps)?;
            for (l, lw) in self.w.layers.iter().enumerate() {
                let mw = lw.mx.as_ref().context("muse layer without its tensors")?;
                let lh = &hp.layers[l];
                let ((kc, vc), kv_ctx) = (self.kv[l], self.kvc[l]);
                self.k.rmsnorm_h(h, pr.xb, lw.attn_norm, pr.xh, e, t, hp.eps)?;
                if pr.qkv_fused {
                    gm.gemm(h, lw.q.q, lw.q.w, e, pr.qkvw, pr.xh, e, pr.qkv, pr.qkvw, t)?;
                } else {
                    for (m, o) in [(&lw.q, 0), (&lw.k, qd), (&lw.v, qd + kd)] { gm.gemm(h, m.q, m.w, e, m.rows, pr.xh, e, off(pr.qkv, o * 4), pr.qkvw, t)?; }
                }
                gm.gemm(h, mw.gate.q, mw.gate.w, e, qd, pr.xh, e, pr.gq, qd, t)?;
                self.k.rmsnorm_heads(h, pr.qkv, pr.qkvw, qd, mw.q_norm, mw.k_norm, hp.n_head, nkv, d, t, hp.eps)?;
                self.k.rope_kv(h, d, &RopeArgs { q: pr.qkv, q_stride: pr.qkvw, k: off(pr.qkv, qd * 4), v: off(pr.qkv, (qd + kd) * 4), kv_stride: pr.qkvw,
                    kc, vc, kv_ctx, pos: self.pos, ff: null(), theta_scale: self.ts, n_rot: if lh.rope { hp.n_rot } else { 0 }, n_head: hp.n_head, n_kv: nkv, t })?;
                self.k.attn_pre(h, d, g, &AttnArgs { q: pr.qkv, kc, vc, kv_ctx, win: lh.window.unwrap_or(0), pos: self.pos, scale: self.scale, op: pr.op,
                    ml: pr.ml, ns: PRE_SPLITS, n_kv: nkv, gate: pr.gq, out: pr.att16 }, pr.qkvw, t)?;
                gm.gemm(h, lw.o.q, lw.o.w, qd, e, pr.att16, qd, pr.tb, e, t)?;
                self.k.rmsnorm(h, pr.tb, mw.post_attn, pr.tb, e, t, mz.post_eps)?;
                self.k.add(h, pr.xb, pr.tb, pr.xb, t * e)?;
                self.k.rmsnorm_h(h, pr.xb, lw.ffn_norm, pr.xh, e, t, hp.eps)?;
                gm.gemm_sw(h, lw.gate.q, lw.gate.w, e, 2 * ff, pr.xh, e, pr.act16, ff, t)?;
                gm.gemm(h, lw.down.q, lw.down.w, ff, e, pr.act16, ff, pr.tb, e, t)?;
                self.k.rmsnorm(h, pr.tb, mw.post_ffn, pr.tb, e, t, mz.post_eps)?;
                self.k.add(h, pr.xb, pr.tb, pr.xb, t * e)?;
            }
            // logits of the chunk's positions >= from: the decode LM head per row
            for r in from.saturating_sub(p0).min(t)..t {
                self.k.rmsnorm(h, off(pr.xb, r * e * 4), self.w.out_norm, self.xn, e, 1, hp.eps)?;
                self.quant(h, self.xn, &self.xq_e)?;
                self.mv(h, &self.w.lm_head, &self.xq_e, self.logits)?;
                self.k.softcap(h, self.logits, self.logits, nv, mz.logit_scale, mz.softcap)?;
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

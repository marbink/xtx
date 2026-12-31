//! The vision tower on the GPU: an image -> the 2048-wide rows that the language model takes in place of token embeddings.
//! Graph as llama.cpp `tools/mtmd/models/qwen3vl.cpp`; kernels in kernels/models/qwen4/vit.hip (f16 operands, f32 sums).
//!
//! Memory: the weights (0.9 GB, f16) stay in pinned host memory and each matrix is copied to the card right before its product;
//! `keep_on_card` can hold the first matrices on the card instead. The scratch is lent by the caller for each call, in one or
//! more device regions (beside the language model: the prefill scratch). Where it has room for two sets of weights, a second
//! stream uploads the next matrices during the products. Permanent device memory: the LayerNorm weights, the
//! biases and the RoPE table (< 2 MB). The wide products run in slices of patches.
use super::prep::{patch_yx, rope_2d, Config, Pixels, PosTable};
use crate::core::gguf::{Gguf, QType};
use crate::core::hip::{Args, DevBuf, Event, Hip, Kernel, Module, Side};
use anyhow::{bail, ensure, Context, Result};
use std::ffi::c_void;

const W: usize = 1152;
/// 4304 padded to whole GEMM tiles (outputs in 128, k in 64)
const FF: usize = 4352;
const PX: usize = 768;
const MRG: usize = 4 * W;
const PROJ: usize = 2048;
const ALIGN: usize = 4096;
/// patches per slice of the qkv and FFN products
const SLICE: usize = 1024;

/// one f16 weight matrix [n][k] (padded with zeros) at `off` of the host block; `card`: its place on the card
struct Mat { off: usize, n: usize, k: usize, card: Option<usize> }
impl Mat { fn bytes(&self) -> usize { self.n * self.k * 2 } }

struct Block { ln1: usize, ln2: usize, bqkv: usize, bout: usize, bup: usize, bdown: usize, qkv: usize, out: usize, up: usize, down: usize }

pub struct Vit {
    pub cfg: Config,
    pub max_tokens: u32,
    mats: Vec<Mat>,
    blocks: Vec<Block>,
    patch: usize, mm0: usize, mm2: usize,
    post_ln: usize, b0: usize, b2: usize, bzero: usize,
    /// weights (host, pinned), parameters f32 (device), RoPE table (device), input / output staging (host, pinned)
    host: DevBuf, par: DevBuf, rope: DevBuf, io: DevBuf, card: Option<DevBuf>,
    pos_table: Vec<f32>, patch_bias: Vec<f32>,
    /// upload stream and its events: 4 per block, 4 for the merger
    side: Side, ev: Vec<Event>,
    k_gemm: Kernel, k_ln: Kernel, k_qkv: Kernel, k_attn: Kernel,
    _m: Module,
}

/// the sub-buffers of one call: residual f32, activations f16, attention operands + weights, slice output, FFN weights (only when
/// the uploads overlap the products)
struct Lay { x: *mut c_void, x16: *mut c_void, bw: *mut c_void, tmp: *mut c_void, fw: Option<*mut c_void> }

fn at(b: *mut c_void, off: usize) -> *mut c_void { unsafe { (b as *mut u8).add(off) as *mut c_void } }
fn pad64(n: usize) -> usize { n.next_multiple_of(64) }

fn f32_to_f16(f: f32) -> u16 {
    let x = f.to_bits();
    let (s, a) = ((x >> 16 & 0x8000) as u16, x & 0x7fff_ffff);
    if a >= 0x4780_0000 { return s | 0x7bff; }                     // saturated (no such weight or pixel in practice)
    if a < 0x3880_0000 {                                           // subnormal: round(|f| * 2^24), ties to even
        return s | (f32::from_bits(a) * 16_777_216.0).round_ties_even() as u16;
    }
    let r = a - 0x3800_0000;
    let (q, m) = (r >> 13, r & 0x1fff);
    s | (q + (m > 0x1000 || (m == 0x1000 && q & 1 == 1)) as u32).min(0x7bff) as u16
}

/// a tensor as f32 (F32 or BF16)
fn floats(g: &Gguf, name: &str, want: usize) -> Result<Vec<f32>> {
    let t = g.tensor(name).with_context(|| format!("mmproj: {name}"))?;
    let b = g.bytes(t);
    let v: Vec<f32> = match t.qtype {
        QType::F32 => b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect(),
        QType::BF16 => b.chunks_exact(2).map(|c| f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16)).collect(),
        q => bail!("mmproj: {name}: type {q:?} is not supported (BF16 or F32)"),
    };
    ensure!(v.len() == want, "mmproj: {name}: {} values, expected {want}", v.len());
    Ok(v)
}

/// sizes of the sub-buffers for `np` patches; `ahead`: with room to upload the next weights during the products
fn sizes(np: usize, ahead: bool) -> [usize; 5] {
    let n = pad64(np);
    let s = n.min(SLICE);
    let ops = (n * 48 * 160).next_multiple_of(ALIGN);
    [(n * W * 4).max(n / 4 * PROJ * 4), n * W * 2,
     (ops + (3 + ahead as usize) * W * W * 2).max((2 * FF * W * 2).max(MRG * MRG * 2)),
     (s * 3 * W * 4).max(s * FF * 2).max(n / 4 * MRG * 2),
     if ahead { 2 * FF * W * 2 } else { 0 }].map(|b| b.next_multiple_of(ALIGN))
}

/// first-fit of the sub-buffers (largest first) into the regions: (region, offset) of each
fn place(np: usize, ahead: bool, regions: &[usize]) -> Option<[(usize, usize); 5]> {
    let sz = sizes(np, ahead);
    let mut used = vec![0usize; regions.len()];
    let mut out = [(0, 0); 5];
    let mut ord = [0, 1, 2, 3, 4];
    ord.sort_by_key(|&i| std::cmp::Reverse(sz[i]));
    for i in ord {
        let r = (0..regions.len()).find(|&r| used[r] + sz[i] <= regions[r])?;
        out[i] = (r, used[r]);
        used[r] += sz[i];
    }
    Some(out)
}

impl Vit {
    /// Loads the tower for images of up to `max_tokens` embeddings; the weights go to pinned host memory.
    pub fn load(h: &Hip, path: &str, max_tokens: u32) -> Result<Vit> {
        let g = Gguf::open(path)?;
        let cfg = Config::from_gguf(&g)?;
        ensure!((1..=4096).contains(&max_tokens), "image tokens: 1 to 4096");
        // plan: (tensor, rows, k of the file; padded rows, k)
        let mut names: Vec<(String, usize, usize)> = vec![];
        let mut mats: Vec<Mat> = vec![];
        let mut off = 0;
        let mut mat = |name: String, n: usize, k: usize, np: usize, kp: usize| {
            mats.push(Mat { off, n: np, k: kp, card: None });
            names.push((name, n, k));
            off += (np * kp * 2).next_multiple_of(ALIGN);
            mats.len() - 1
        };
        let mut par: Vec<f32> = vec![];
        let mut vecs = |ts: &[(String, usize)], pad: usize| -> Result<usize> {
            let o = par.len();
            for (t, n) in ts { par.extend(floats(&g, t, *n)?); }
            par.resize(o + pad, 0.0);
            Ok(o)
        };
        let patch = mat("v.patch_embd.weight".into(), W, PX, W, PX);
        let mut blocks = vec![];
        for il in 0..cfg.layers {
            let t = |s: &str| format!("v.blk.{il}.{s}");
            let ln = |s: &str| [(t(&format!("{s}.weight")), W), (t(&format!("{s}.bias")), W)];
            blocks.push(Block {
                ln1: vecs(&ln("ln1"), 2 * W)?, ln2: vecs(&ln("ln2"), 2 * W)?,
                bqkv: vecs(&[(t("attn_qkv.bias"), 3 * W)], 3 * W)?, bout: vecs(&[(t("attn_out.bias"), W)], W)?,
                bup: vecs(&[(t("ffn_up.bias"), cfg.ff)], FF)?, bdown: vecs(&[(t("ffn_down.bias"), W)], W)?,
                qkv: mat(t("attn_qkv.weight"), 3 * W, W, 3 * W, W), out: mat(t("attn_out.weight"), W, W, W, W),
                up: mat(t("ffn_up.weight"), cfg.ff, W, FF, W), down: mat(t("ffn_down.weight"), W, cfg.ff, W, FF),
            });
        }
        let (mm0, mm2) = (mat("mm.0.weight".into(), MRG, MRG, MRG, MRG), mat("mm.2.weight".into(), PROJ, MRG, PROJ, MRG));
        let post_ln = vecs(&[("v.post_ln.weight".into(), W), ("v.post_ln.bias".into(), W)], 2 * W)?;
        let (b0, b2) = (vecs(&[("mm.0.bias".into(), MRG)], MRG)?, vecs(&[("mm.2.bias".into(), PROJ)], PROJ)?);
        let bzero = vecs(&[], W)?;
        // weights to f16, in parallel over the matrices
        let host = h.host_pinned(off)?;
        let base = host.ptr as usize;
        let next = std::sync::atomic::AtomicUsize::new(0);
        let nt = std::thread::available_parallelism().map_or(4, |n| n.get()).min(8);
        std::thread::scope(|s| -> Result<()> {
            let hs: Vec<_> = (0..nt).map(|_| s.spawn(|| -> Result<()> {
                loop {
                    let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if i >= mats.len() { return Ok(()); }
                    let (m, (name, n, k)) = (&mats[i], &names[i]);
                    let mut v = floats(&g, name, n * k)?;
                    if i == patch {                                // a still image is the same frame twice: the sum of both temporal kernels
                        for (a, b) in v.iter_mut().zip(floats(&g, "v.patch_embd.weight.1", n * k)?) { *a += b; }
                    }
                    // the ranges of the matrices do not overlap, and each index is taken by one thread
                    let dst = unsafe { std::slice::from_raw_parts_mut((base + m.off) as *mut u16, m.n * m.k) };
                    dst.fill(0);
                    for (d, r) in dst.chunks_exact_mut(m.k).zip(v.chunks_exact(*k)) {
                        for (d, r) in d.iter_mut().zip(r) { *d = f32_to_f16(*r); }
                    }
                }
            })).collect();
            for t in hs { t.join().map_err(|_| anyhow::anyhow!("mmproj: a loader thread failed"))??; }
            Ok(())
        })?;
        let bytes = |v: &[f32]| unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) }.to_vec();
        let pb = h.alloc(par.len() * 4)?;
        h.h2d(&pb, &bytes(&par))?;
        let cs: Vec<f32> = (0..256).flat_map(|p| rope_2d(p, 0, W / cfg.heads / 2).into_iter().take(18).flat_map(|(c, s)| [c, s])).collect();
        let rope = h.alloc(cs.len() * 4)?;
        h.h2d(&rope, &bytes(&cs))?;
        let np = pad64(4 * max_tokens as usize);
        let io = h.host_pinned((np * W * 4 + np * PX * 2).max(np / 4 * PROJ * 4))?;
        let m = h.load_module(&std::fs::read("kernels/vit.hsaco").context("kernels/vit.hsaco")?)?;
        let k = |n: &str| h.kernel(&m, n);
        Ok(Vit { k_gemm: k("vit_gemm")?, k_ln: k("vit_ln")?, k_qkv: k("vit_qkv")?, k_attn: k("vit_attn")?, _m: m,
            side: h.side()?, ev: (0..4 * (cfg.layers + 1)).map(|_| h.event()).collect::<Result<_>>()?,
            pos_table: floats(&g, "v.position_embd.weight", cfg.pos_side * cfg.pos_side * W)?, patch_bias: floats(&g, "v.patch_embd.bias", W)?,
            cfg, max_tokens, mats, blocks, patch, mm0, mm2, post_ln, b0, b2, bzero, host, par: pb, rope, io, card: None })
    }

    /// true when an image of `max_tokens` embeddings can be encoded with scratch regions of these sizes
    pub fn fits(max_tokens: u32, regions: &[usize]) -> bool { place(4 * max_tokens as usize, false, regions).is_some() }

    /// Bytes held: (device, pinned host).
    pub fn bytes(&self) -> (usize, usize) {
        (self.par.bytes + self.rope.bytes + self.card.as_ref().map_or(0, |c| c.bytes), self.host.bytes + self.io.bytes)
    }

    /// Optional: keeps as many matrices on the card as fit into `budget` bytes (in tower order); returns the bytes used.
    pub fn keep_on_card(&mut self, h: &Hip, budget: usize) -> Result<usize> {
        ensure!(self.card.is_none(), "keep_on_card: already done");
        let mut off = 0;
        let mut pick = vec![None; self.mats.len()];
        for (p, m) in pick.iter_mut().zip(&self.mats) {
            let b = m.bytes().next_multiple_of(ALIGN);
            if off + b <= budget { *p = Some(off); off += b; }
        }
        if off == 0 { return Ok(0); }
        let c = h.alloc(off)?;
        for (m, p) in self.mats.iter_mut().zip(pick) {
            if let Some(o) = p { h.h2d_async(at(c.ptr, o), at(self.host.ptr, m.off), m.bytes())?; }
            m.card = p;
        }
        h.stream_sync()?;
        self.card = Some(c);
        Ok(off)
    }

    /// the weights of matrix `i` on the card: in place, or copied to `slot`
    fn weights(&self, h: &Hip, i: usize, slot: *mut c_void) -> Result<*mut c_void> {
        let m = &self.mats[i];
        if let (Some(c), Some(o)) = (&self.card, m.card) { return Ok(at(c.ptr, o)); }
        h.h2d_async(slot, at(self.host.ptr, m.off), m.bytes())?;
        Ok(slot)
    }
    /// Queues the upload of the matrices `ms`, one after the other, to `slot` on the second stream, behind all the work that the
    /// main stream holds now (`e`); before their first use the main stream must wait for it (`hand_over`).
    fn upload_ahead(&self, h: &Hip, ms: &[usize], slot: *mut c_void, e: &Event) -> Result<Vec<*mut c_void>> {
        h.hand_over(None, Some(&self.side), e)?;
        let mut to = slot;
        ms.iter().map(|&i| {
            let m = &self.mats[i];
            if let (Some(c), Some(o)) = (&self.card, m.card) { return Ok(at(c.ptr, o)); }
            let at_ = to;
            h.side_h2d(&self.side, at_, at(self.host.ptr, m.off), m.bytes())?;
            to = at(to, m.bytes());
            Ok(at_)
        }).collect()
    }
    fn p(&self, o: usize) -> *mut c_void { at(self.par.ptr, 4 * o) }

    /// mode 0: store f32, 1: add to the f32 of `y`, 2: GELU, store f16
    #[allow(clippy::too_many_arguments)]
    fn gemm(&self, h: &Hip, i: usize, w: *mut c_void, x: *mut c_void, m: usize, bias: usize, y: *mut c_void, mode: i32) -> Result<()> {
        let t = &self.mats[i];
        h.run(&self.k_gemm, (m.div_ceil(128) as u32, (t.n / 128) as u32, 1), 256, &mut Args::new().ptr(w).ptr(x).i32(t.k as i32)
            .i32(t.k as i32).i32(m as i32).ptr(self.p(bias)).ptr(y).i32(t.n as i32).i32(mode))
    }
    fn ln(&self, h: &Hip, x: *mut c_void, p: usize, o: *mut c_void, n: usize) -> Result<()> {
        h.run(&self.k_ln, (n as u32, 1, 1), 128, &mut Args::new().ptr(x).ptr(self.p(p)).ptr(self.p(p + W)).ptr(o).i32(self.cfg.eps.to_bits() as i32))
    }

    /// The embeddings of one image: `nx * ny` rows of 2048 f32, row-major. `scratch`: device regions (address, bytes) that hold
    /// nothing of value; the call returns when the GPU no longer uses them.
    pub fn encode(&self, h: &Hip, px: &Pixels, scratch: &[(*mut c_void, usize)]) -> Result<Vec<f32>> {
        let cells = px.grid.tokens() as usize;
        ensure!(cells > 0 && cells <= self.max_tokens as usize, "image of {cells} tokens, the limit is {}", self.max_tokens);
        ensure!(px.w == px.grid.nx as usize * 32 && px.h == px.grid.ny as usize * 32 && px.data.len() == px.w * px.h * 3, "image size");
        ensure!(px.w / 16 <= 256 && px.h / 16 <= 256, "image side over 256 patches");
        let n = 4 * cells;
        let sz: Vec<usize> = scratch.iter().map(|r| r.1 - (r.0.align_offset(ALIGN)).min(r.1)).collect();
        let (pl, ahead) = match (place(n, true, &sz), place(n, false, &sz)) {
            (Some(p), _) if std::env::var("XTX_VIT_NOAHEAD").is_err() => (p, true),
            (_, Some(p)) => (p, false),
            _ => bail!("image of {cells} tokens: the scratch ({sz:?} bytes) is too small for {:?}", sizes(n, false)),
        };
        let q = |i: usize| { let r = scratch[pl[i].0].0; at(r, r.align_offset(ALIGN) + pl[i].1) };
        let l = Lay { x: q(0), x16: q(1), bw: q(2), tmp: q(3), fw: ahead.then(|| q(4)) };
        let r = self.run(h, px, n, &l);
        // also after an error: nothing may still use the scratch or the staging memory
        let s = (h.side_sync(&self.side), h.stream_sync());
        r?;
        s.0?;
        s.1?;
        Ok(unsafe { std::slice::from_raw_parts(self.io.ptr as *const f32, cells * PROJ) }.to_vec())
    }

    /// patches (f16, [c][ky][kx]) and bias + position rows (f32) of the image into the staging memory
    fn stage(&self, px: &Pixels, n: usize) {
        let (pw, ph) = (px.w / 16, px.h / 16);
        let pos = PosTable { table: &self.pos_table, side: self.cfg.pos_side, d: W, pw, ph };
        let x = unsafe { std::slice::from_raw_parts_mut(self.io.ptr as *mut f32, n * W) };
        let p = unsafe { std::slice::from_raw_parts_mut(at(self.io.ptr, n * W * 4) as *mut u16, n * PX) };
        let (c, bias) = (n.div_ceil(8), &self.patch_bias[..]);
        std::thread::scope(|s| for (i, (x, p)) in x.chunks_mut(c * W).zip(p.chunks_mut(c * PX)).enumerate() {
            let pos = &pos;
            s.spawn(move || for (j, (x, p)) in x.chunks_exact_mut(W).zip(p.chunks_exact_mut(PX)).enumerate() {
                let (py, pxx) = patch_yx(i * c + j, pw);
                x.copy_from_slice(bias);
                pos.add(py, pxx, x);
                for ky in 0..16 { for kx in 0..16 {
                    let s = &px.data[((py * 16 + ky) * px.w + pxx * 16 + kx) * 3..][..3];
                    for ch in 0..3 { p[(ch * 16 + ky) * 16 + kx] = f32_to_f16(s[ch]); }
                } }
            });
        });
    }

    fn run(&self, h: &Hip, px: &Pixels, n: usize, l: &Lay) -> Result<()> {
        let (np, pw) = (pad64(n), px.w / 16);
        self.stage(px, n);
        // x = bias + positions + W . patches
        h.h2d_async(l.x, self.io.ptr, n * W * 4)?;
        h.h2d_async(l.x16, at(self.io.ptr, n * W * 4), n * PX * 2)?;
        let w = self.weights(h, self.patch, l.bw)?;
        self.gemm(h, self.patch, w, l.x16, n, self.bzero, l.x, 1)?;
        let qw = at(l.bw, (np * 48 * 160).next_multiple_of(ALIGN));   // behind the attention operands
        // with `fw`: qkv and out of a block arrive during the FFN before it, its FFN matrices during its attention
        let mut next = match l.fw { Some(_) => self.upload_ahead(h, &[self.blocks[0].qkv, self.blocks[0].out], qw, &self.ev[0])?, None => vec![] };
        for (i, b) in self.blocks.iter().enumerate() {
            let e = &self.ev[4 * i..][..4];
            self.ln(h, l.x, b.ln1, l.x16, n)?;
            let mut ffn = vec![];
            let w = match l.fw {
                Some(fw) => {
                    h.hand_over(Some(&self.side), None, &e[1])?;
                    ffn = self.upload_ahead(h, &[b.up, b.down], fw, &e[2])?;
                    next[0]
                }
                None => self.weights(h, b.qkv, qw)?,
            };
            for t0 in (0..np).step_by(SLICE) {
                let m = SLICE.min(np - t0);
                if t0 < n { self.gemm(h, b.qkv, w, at(l.x16, t0 * W * 2), m.min(n - t0), b.bqkv, l.tmp, 0)?; }
                h.run(&self.k_qkv, (m as u32, 1, 1), 256, &mut Args::new().ptr(l.tmp).buf(&self.rope).ptr(l.bw).i32(t0 as i32).i32(n as i32).i32(np as i32).i32(pw as i32))?;
            }
            h.run(&self.k_attn, (n.div_ceil(128) as u32, 16, 1), 256, &mut Args::new().ptr(l.bw).ptr(l.x16).i32(n as i32).i32(np as i32))?;
            let w = if l.fw.is_some() { next[1] } else { self.weights(h, b.out, qw)? };
            self.gemm(h, b.out, w, l.x16, n, b.bout, l.x, 1)?;
            self.ln(h, l.x, b.ln2, l.x16, n)?;
            if l.fw.is_some() {
                h.hand_over(Some(&self.side), None, &e[3])?;
                next = match self.blocks.get(i + 1) {
                    Some(c) => self.upload_ahead(h, &[c.qkv, c.out], qw, &self.ev[4 * (i + 1)])?,
                    None => self.upload_ahead(h, &[self.mm0], l.bw, &self.ev[4 * (i + 1)])?,
                };
            } else {
                ffn = vec![self.weights(h, b.up, l.bw)?, self.weights(h, b.down, at(l.bw, FF * W * 2))?];
            }
            for t0 in (0..n).step_by(SLICE) {
                let m = SLICE.min(n - t0);
                self.gemm(h, b.up, ffn[0], at(l.x16, t0 * W * 2), m, b.bup, l.tmp, 2)?;
                self.gemm(h, b.down, ffn[1], l.tmp, m, b.bdown, at(l.x, t0 * W * 4), 1)?;
            }
        }
        // merger: four consecutive patches are one row
        self.ln(h, l.x, self.post_ln, l.x16, n)?;
        let w = match l.fw {
            Some(fw) => {
                let k = &self.ev[4 * self.blocks.len() + 1..];
                h.hand_over(Some(&self.side), None, &k[0])?;
                next.extend(self.upload_ahead(h, &[self.mm2], fw, &k[1])?);
                next[0]
            }
            None => self.weights(h, self.mm0, l.bw)?,
        };
        self.gemm(h, self.mm0, w, l.x16, n / 4, self.b0, l.tmp, 2)?;
        let w = if l.fw.is_some() { h.hand_over(Some(&self.side), None, &self.ev[4 * self.blocks.len() + 3])?; next[1] } else { self.weights(h, self.mm2, l.bw)? };
        self.gemm(h, self.mm2, w, l.tmp, n / 4, self.b2, l.x, 0)?;
        h.d2h_async(self.io.ptr, l.x, n / 4 * PROJ * 4)
    }
}

/// xtx vit-test --mmproj F --image I[,I2,..] --out PREFIX [--max-tokens 1024] [--card-mb 0] [--runs 3] [--regions BYTES,BYTES]: encodes each image; writes PREFIX<i>.rows (f32),
/// PREFIX<i>.rgb (the decoded image) and prints one line "i w h nx ny ms.." each
pub fn test_cmd(a: &[String]) -> Result<()> {
    let o = |k: &str| crate::opt(a, k);
    let num = |k: &str, d: usize| -> Result<usize> { Ok(match o(k) { Some(v) => v.parse()?, None => d }) };
    let (f, img, out) = (o("--mmproj").context("--mmproj")?, o("--image").context("--image")?, o("--out").context("--out")?);
    let max = num("--max-tokens", super::prep::MAX_TOKENS as usize)? as u32;
    let h = Hip::new()?;
    let free0 = h.mem_info()?.0;
    let t = std::time::Instant::now();
    let mut v = Vit::load(&h, f, max)?;
    let card = v.keep_on_card(&h, num("--card-mb", 0)? << 20)?;
    let used = free0 - h.mem_info()?.0;
    println!("tower loaded in {:.2} s, {:?} bytes (device, host), {card} of weights on the card, device memory used {:.1} MB", t.elapsed().as_secs_f64(), v.bytes(), used as f64 / 1e6);
    // the two regions of the language model's prefill scratch (default: ub 1024, ctx 262144)
    let reg: Vec<usize> = o("--regions").unwrap_or("97200000,50300000").split(',').map(|x| x.parse()).collect::<Result<_, _>>()?;
    println!("sub-buffers {:?}, fits {:?}: {}, with uploads ahead: {}", sizes(4 * max as usize, true), reg, Vit::fits(max, &reg), place(4 * max as usize, true, &reg).is_some());
    let bufs: Vec<DevBuf> = reg.iter().map(|&b| h.alloc(b)).collect::<Result<_>>()?;
    let sc: Vec<_> = bufs.iter().map(|b| (b.ptr, b.bytes)).collect();
    for (i, p) in img.split(',').enumerate() {
        let td = std::time::Instant::now();
        let (rgb, w, hh) = super::prep::decode(&std::fs::read(p)?)?;
        let px = super::prep::preprocess(&v.cfg, &rgb, w, hh, max)?;
        let tp = td.elapsed().as_secs_f64() * 1e3;
        let mut ms = vec![];
        let mut rows = vec![];
        for r in 0..num("--runs", 3)? {
            let t = std::time::Instant::now();
            let y = v.encode(&h, &px, &sc)?;
            ms.push(format!("{:.0}", t.elapsed().as_secs_f64() * 1e3));
            if r > 0 && y != rows { println!("image {i}: run {r} differs from run 0"); }
            rows = y;
        }
        std::fs::write(format!("{out}{i}.rows"), unsafe { std::slice::from_raw_parts(rows.as_ptr() as *const u8, rows.len() * 4) })?;
        std::fs::write(format!("{out}{i}.rgb"), &rgb)?;
        println!("image {i} {w} {hh} grid {} {} tokens {} decode+resize {tp:.0} ms, encode {} ms  {p}", px.grid.nx, px.grid.ny, px.grid.tokens(), ms.join(" "));
    }
    println!("device memory used with the scratch {:.1} MB", (free0 - h.mem_info()?.0) as f64 / 1e6);
    Ok(())
}

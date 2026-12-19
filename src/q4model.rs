//! Qwen4-35B-A3B (GGUF arch `qwen4exp`) forward pass, phase 2 (docs/QWEN4.md Q2/Q3): trunk with the 4-stream
//! hyper-connection residual and its mixers, Gated DeltaNet (sigmoid output gate), dense attention (exact up to the QSA
//! top-k of 2048 cells: QSA itself is Q4), MoE, the final mixer + LM head, and the layer-1 PLE block with a host-side row
//! gather. Batch-1 decode (one token per step, hipGraph replay); a batched prefill (phase 3b: WMMA GEMMs over ubatches,
//! grouped MoE, batched GDN scan, QSA-masked flash attention; prefill-vs-decode tolerance) and the phase-2 layer-major
//! prefill with the decode kernels (XTX_Q4_PREFILL=layer, bit-identical to decode; with --stream every block is uploaded
//! once per prompt).
//!
//! Weights stay in the GGUF layout; a layer block holds: hc mixers (down_inject Q8_0 [8192 -> 260], up Q8_0 [256 ->
//! 8192], F32 norms), GDN (attn_qkv_gate Q6_K 12288 rows, ssm_beta_alpha Q8_0 64 rows, conv / dt / A / norm, ssm_out) or
//! attention (attn_q|k|v concatenated, 9216 rows, q/k norms, attn_output), MoE (router + shared gate F32 257 rows,
//! routed gate/up interleaved per expert, down, shared gate|up, shared down) and in layer 1 the PLE weights (ple_key |
//! ple_value BF16 10240 rows, norms, F16 conv).
use crate::gguf::{Gguf, QType, PLE_TABLE};
use crate::hip::{Args, DevBuf, Graph, Hip, Kernel, Module};
use crate::prefill::{fb, KvFmt, PK};
use crate::prof::{self, Op};
use crate::qk::{GemvArgs, QKernels};
use crate::qwen4::Hp;
use anyhow::{bail, Context, Result};
use std::cell::Cell;
use std::ffi::c_void;

pub const D: usize = 2048;
pub const HC: usize = 4;
pub const HD: usize = HC * D;
const RING: usize = 16;                   // GDN conv ring (positions mod 16; 3 taps + BMAX=8 verify tokens disjoint)
const PRING: usize = 16;                  // PLE conv history ring (positions mod 16; taps at p-3, p-6, p-9)
const GSTATE: usize = 32 * 128 * 128;     // GDN state floats per layer
const AMX_BYTES: usize = 2048 + 64 + 41 * 16 * 4;
const AMX_CNT_ARGMAX: usize = 2048;
const AMX_CNT_ACT: usize = 2112;
const PLE_ROW: usize = 72;                // IQ4_NL row of 128

fn p(base: *mut c_void, off: usize) -> *mut c_void { unsafe { (base as *mut u8).add(off) as *mut c_void } }
fn null() -> *mut c_void { std::ptr::null_mut() }
fn sz(n: usize) -> usize { n * 4 }

#[derive(Clone, Copy, Default)]
pub struct Mat { off: usize, q: Option<QType>, k: usize, nrows: usize, estride: usize }

/// host -> device copies of one block: (dst offset, tensor index, byte offset in the tensor, length); host: converted
/// tensors (dst offset, bytes); dump: the weight-layout dump lines (XTX_LAYOUT_DUMP; None = off, the default): the H and M
/// lines, each with the number of copies recorded before it
#[derive(Default)]
struct Plan { bytes: usize, copies: Vec<(usize, usize, usize, usize)>, host: Vec<(usize, Vec<u8>)>, dump: Option<Vec<(usize, String)>> }

/// XTX_LAYOUT_DUMP=FILE (docs/TESTING.md "Weight layout"): Q4::new_with_slots writes the weight plan to FILE in the line
/// format of tools/layout_hash.py (cmp-dump compares it). Off by default; it runs once at load time, before any weight is
/// allocated or uploaded, and it does not change the plan, the uploads or the GPU work.
fn layout_dump_path() -> Option<&'static str> {
    static P: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();
    P.get_or_init(|| std::env::var("XTX_LAYOUT_DUMP").ok().filter(|v| !v.is_empty())).as_deref()
}

/// the layout lines of tools/layout_hash.py for the plans in block order (layers 0..nl, LM head, token embedding, MTP
/// block): `B index label bytes`, then the block's lines in plan order: `C offset tensor offset_in_tensor length` (from the
/// copies that the upload uses), `H offset conversion tensors length`, `M role offset type row_length rows expert_stride`.
/// Offsets are inside the block; the GGUF file positions are not used.
fn layout_lines(g: &Gguf, plans: &[Plan], nl: usize) -> Vec<String> {
    let mut out = vec![];
    for (i, pl) in plans.iter().enumerate() {
        let label = if i < nl { format!("layer_{i}") } else if i == nl { "head".into() } else if i == nl + 1 { "token_embd".into() } else { format!("mtp_{nl}") };
        out.push(format!("B {i} {label} {}", pl.bytes));
        let notes = pl.dump.as_deref().unwrap_or(&[]);
        let mut k = 0;
        for j in 0..=pl.copies.len() {
            while k < notes.len() && notes[k].0 == j { out.push(notes[k].1.clone()); k += 1; }
            if let Some(&(dst, ti, so, len)) = pl.copies.get(j) { out.push(format!("C {dst} {} {so} {len}", g.tensors[ti].name)); }
        }
    }
    out
}

fn f32_to_f16(x: f32) -> u16 {
    let b = x.to_bits();
    let s = ((b >> 16) & 0x8000) as u16;
    let e = ((b >> 23) & 0xff) as i32 - 127 + 15;
    let m = b & 0x7fffff;
    if e >= 31 { return s | 0x7c00; }
    if e <= 0 {
        if e < -10 { return s; }
        let m = m | 0x800000;
        let sh = (14 - e) as u32;
        let half = 1u32 << (sh - 1);
        let r = m >> sh; let rem = m & ((1 << sh) - 1);
        let r = if rem > half || (rem == half && r & 1 == 1) { r + 1 } else { r };
        return s | r as u16;
    }
    let r = m >> 13; let rem = m & 0x1fff;
    let mut v = ((e as u32) << 10) | r;
    if rem > 0x1000 || (rem == 0x1000 && r & 1 == 1) { v += 1; }
    s | v as u16
}

/// ggml dequantize_row_q4_K (blocks of 256: d, dmin f16, 12 bytes of 6-bit scales / mins, 128 bytes of nibbles)
fn deq_q4k(src: &[u8]) -> Vec<f32> {
    let f16 = |b: &[u8]| crate::qwen4::f16_to_f32(u16::from_le_bytes([b[0], b[1]]));
    let mut y = Vec::with_capacity(src.len() / 144 * 256);
    for blk in src.chunks_exact(144) {
        let (d, dmin, sc, qs) = (f16(&blk[0..2]), f16(&blk[2..4]), &blk[4..16], &blk[16..144]);
        let sm = |j: usize| -> (f32, f32) {
            if j < 4 { ((sc[j] & 63) as f32, (sc[j + 4] & 63) as f32) } else {
                (((sc[j + 4] & 0xF) | ((sc[j - 4] >> 6) << 4)) as f32, ((sc[j + 4] >> 4) | ((sc[j] >> 6) << 4)) as f32)
            }
        };
        for g in 0..4 {
            let ((s1, m1), (s2, m2)) = (sm(2 * g), sm(2 * g + 1));
            let (d1, mm1, d2, mm2) = (d * s1, dmin * m1, d * s2, dmin * m2);
            let q = &qs[32 * g..32 * g + 32];
            for &b in q { y.push(d1 * (b & 0xF) as f32 - mm1); }
            for &b in q { y.push(d2 * (b >> 4) as f32 - mm2); }
        }
    }
    y
}
/// ggml quantize_row_q8_0_ref (blocks of 32: f16 d = amax / 127, int8 round(x / d))
fn quant_q8_0(x: &[f32]) -> Vec<u8> {
    let mut o = Vec::with_capacity(x.len() / 32 * 34);
    for b in x.chunks_exact(32) {
        let amax = b.iter().fold(0f32, |m, v| m.max(v.abs()));
        let d = amax / 127.0;
        let id = if d != 0.0 { 1.0 / d } else { 0.0 };
        o.extend_from_slice(&f32_to_f16(d).to_le_bytes());
        for &v in b { o.push((v * id).round() as i8 as u8); }
    }
    o
}

impl Plan {
    /// an empty plan; it records the layout-dump lines when XTX_LAYOUT_DUMP is set
    fn new() -> Self { Plan { dump: layout_dump_path().map(|_| Vec::new()), ..Plan::default() } }
    /// layout dump only (off: nothing): an H or M line after the copies recorded so far
    fn note(&mut self, line: impl FnOnce() -> String) { if let Some(d) = self.dump.as_mut() { d.push((self.copies.len(), line())); } }
    fn note_mat(&mut self, role: &str, m: &Mat) {
        self.note(|| format!("M {role} {} {} {} {} {}", m.off, m.q.map(|q| format!("{q:?}")).unwrap_or_else(|| "-".into()), m.k, m.nrows, m.estride));
    }
    /// a Q4_K matrix requantised to Q8_0 on the host (dequantised exactly, then ggml's Q8_0 rounding), placed with room
    /// for `room` rows; returns the matrix and the max |Q8_0 - Q4_K| over the tensor relative to its max |value|
    fn rows_q8(&mut self, g: &Gguf, name: &str, room: usize) -> Result<(Mat, f32)> {
        let t = g.tensor(name)?;
        if t.qtype != QType::Q4K || t.dims.len() != 2 { bail!("{name}: 2-D Q4_K expected"); }
        let (k, n) = (t.dims[0] as usize, t.dims[1] as usize);
        let x = deq_q4k(g.bytes(t));
        if x.len() != k * n { bail!("{name}: dequantised {} values, expected {}", x.len(), k * n); }
        let q = quant_q8_0(&x);
        let back: Vec<f32> = q.chunks_exact(34).flat_map(|b| {
            let d = crate::qwen4::f16_to_f32(u16::from_le_bytes([b[0], b[1]]));
            b[2..].iter().map(move |&v| d * (v as i8) as f32)
        }).collect();
        let amax = x.iter().fold(0f32, |m, v| m.max(v.abs()));
        let err = x.iter().zip(&back).fold(0f32, |m, (a, b)| m.max((a - b).abs())) / amax.max(1e-30);
        let rb = k / 32 * 34;
        let off = self.place(rb * room.max(n));
        let qlen = q.len();
        self.host.push((off, q));
        self.note(|| format!("H {off} q4k_to_q8_0 {name} {qlen}"));
        let mat = Mat { off, q: Some(QType::Q8_0), k, nrows: n, estride: 0, ..Mat::default() };
        self.note_mat(&format!("{name}#q8"), &mat);
        Ok((mat, err))
    }

    /// F32 rows of several tensors rounded to BF16 (round to nearest even) on the host (XTX_Q4_ROUTER_BF16)
    fn rows_bf16(&mut self, g: &Gguf, names: &[String]) -> Result<Mat> {
        let ts: Vec<_> = names.iter().map(|n| g.tensor(n)).collect::<Result<_>>()?;
        let k = ts[0].dims[0] as usize;
        if ts.iter().any(|t| t.qtype != QType::F32 || t.dims[0] as usize != k) { bail!("{names:?}: F32 tensors of one row length expected"); }
        let mut out: Vec<u8> = Vec::new();
        let mut nrows = 0usize;
        let mut changed = 0usize;
        for t in &ts {
            for c in g.bytes(t).chunks_exact(4) {
                let u = u32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                let r = if (u & 0x7fff_ffff) > 0x7f80_0000 { (u >> 16) | 0x40 } else { (u + 0x7fff + ((u >> 16) & 1)) >> 16 };
                if (r << 16) != u { changed += 1; }
                out.extend_from_slice(&(r as u16).to_le_bytes());
            }
            nrows += t.dims.get(1).map(|v| *v as usize).unwrap_or(1);
        }
        if std::env::var("XTX_Q4_ROUTER_BF16_LOG").is_ok() { eprintln!("router BF16: {} of {} values change", changed, out.len() / 2); }
        let off = self.place(out.len());
        let len = out.len();
        self.host.push((off, out));
        self.note(|| format!("H {off} f32_to_bf16 {} {len}", names.join("+")));
        let mat = Mat { off, q: Some(QType::BF16), k, nrows, estride: 0, ..Mat::default() };
        self.note_mat(&format!("{}#bf16", names[0]), &mat);
        Ok(mat)
    }
    fn place(&mut self, len: usize) -> usize { let o = self.bytes.div_ceil(256) * 256; self.bytes = o + len; o }
    fn rows(&mut self, g: &Gguf, names: &[String]) -> Result<Mat> {
        let ts: Vec<_> = names.iter().map(|n| g.tensor(n)).collect::<Result<_>>()?;
        let (q, k) = (ts[0].qtype, ts[0].dims[0] as usize);
        if ts.iter().any(|t| t.qtype != q || t.dims[0] as usize != k) { bail!("cannot concatenate {names:?}: type/shape differ"); }
        let total: usize = ts.iter().map(|t| t.n_bytes() as usize).sum();
        let off = self.place(total);
        let mut o = off;
        for (t, n) in ts.iter().zip(names) {
            self.copies.push((o, g.index[n.as_str()], 0, t.n_bytes() as usize));
            o += t.n_bytes() as usize;
        }
        let nrows = ts.iter().map(|t| t.dims.get(1).copied().unwrap_or(1) as usize).sum();
        let mat = Mat { off, q: Some(q), k, nrows, estride: 0 };
        self.note_mat(&names[0], &mat);
        Ok(mat)
    }
    fn experts(&mut self, g: &Gguf, names: &[String]) -> Result<Mat> {
        let ts: Vec<_> = names.iter().map(|n| g.tensor(n)).collect::<Result<_>>()?;
        let t0 = ts[0];
        if ts.iter().any(|t| t.qtype != t0.qtype || t.dims != t0.dims) { bail!("cannot interleave {names:?}"); }
        let ne = t0.dims[2] as usize;
        let eb = t0.n_bytes() as usize / ne;
        let off = self.place(eb * ne * ts.len());
        for e in 0..ne {
            for (j, n) in names.iter().enumerate() { self.copies.push((off + (e * ts.len() + j) * eb, g.index[n.as_str()], e * eb, eb)); }
        }
        let mat = Mat { off, q: Some(t0.qtype), k: t0.dims[0] as usize, nrows: t0.dims[1] as usize * ts.len(), estride: eb * ts.len() };
        self.note_mat(&names[0], &mat);
        Ok(mat)
    }
    fn raw(&mut self, g: &Gguf, name: &str) -> Result<usize> { Ok(self.rows(g, &[name.to_string()])?.off) }
    /// the rows [half, n) then [0, half) of a 2-D tensor (beta | alpha -> alpha | beta), placed in room for `room` rows
    /// (the prefill GEMM reads whole 128-row tiles; rows past n are never used)
    fn rows_swapped(&mut self, g: &Gguf, name: &str, half: usize, room: usize) -> Result<Mat> {
        let t = g.tensor(name)?;
        let n = t.dims[1] as usize;
        let rb = t.n_bytes() as usize / n;
        let off = self.place(rb * room.max(n));
        let ti = g.index[name];
        self.copies.push((off, ti, half * rb, (n - half) * rb));
        self.copies.push((off + (n - half) * rb, ti, 0, half * rb));
        let mat = Mat { off, q: Some(t.qtype), k: t.dims[0] as usize, nrows: room, estride: 0, ..Mat::default() };
        self.note_mat(&format!("{name}#swapped"), &mat);
        Ok(mat)
    }
}

/// XTX_Q4_MIXV=0: the fused mixer kernel q4_mixer; default: q4_mixer_v (8-lane up rows, fewer routing comparisons;
/// bit-identical, kernels/q4.hip)
/// XTX_Q4_GDNPF=N: N extra workgroups of the GDN launch read the layer's ssm_out weights while the scan runs (they are then
/// in the Infinity Cache for the gdn_out GEMV); 0 = off. Default 96. Outputs unchanged (the extra workgroups write nothing).
pub fn gdnpf() -> u32 { static B: std::sync::OnceLock<u32> = std::sync::OnceLock::new(); *B.get_or_init(|| std::env::var("XTX_Q4_GDNPF").ok().and_then(|v| v.parse().ok()).unwrap_or(96)) }
/// (pointer, 16-byte units) of a matrix's weights for gdn_pf: the whole matrix, rounded down to 16 bytes
pub fn pf_range(base: *mut c_void, m: &Mat) -> (*mut c_void, i64) {
    let (be, bb) = m.q.map(|q| q.block()).unwrap_or((1, 4));
    (p(base, m.off), (m.nrows * (m.k / be) * bb / 16) as i64)
}
/// XTX_Q4_ATTPF=N: about N extra workgroups of the decode / verify attention launch read the layer's attn_output weights
/// (Infinity Cache prefetch for the attn_out GEMV, as XTX_Q4_GDNPF); 0 = off. Outputs unchanged.
pub fn attpf() -> u32 { static B: std::sync::OnceLock<u32> = std::sync::OnceLock::new(); *B.get_or_init(|| std::env::var("XTX_Q4_ATTPF").ok().and_then(|v| v.parse().ok()).unwrap_or(96)) }
/// the attention prefetch of matrix m for a grid of nsplit splits (2 kv heads): whole extra workgroup columns
pub fn att_pf(base: *mut c_void, m: &Mat, nsplit: usize) -> crate::prefill::Pf {
    let n = attpf();
    if n == 0 { return crate::prefill::PF_NONE; }
    let (ptr, n16) = pf_range(base, m);
    (ptr, n16, (n as usize).div_ceil(2 * nsplit.max(1)) as u32)
}
/// XTX_Q4_SELATT_DEC=0: plain decode and the MTP draft steps gather the selected cells (q4_kv_gather) and attend over the scratch
/// (fdx_hh); default: fdxs_sel_hh reads the layer caches through the selection list (as the verify does), no gather launch
/// XTX_Q4_SCSEL=1: QSA indexer pool score + top-k select in one launch (q4v_idx_scsel_b<B>, decode, draft step and verify; the
/// selection of q4_idx_score + q4_idx_select3 / q4v_idx_score_b<B> + q4v_idx_select3, bit for bit; roadmap section 15 #3).
/// XTX_Q4_SCSEL_G: workgroups of that launch (1024 threads each; default 48 = one per WGP at 169 VGPRs)
pub(crate) fn scsel_on() -> bool { static B: std::sync::OnceLock<bool> = std::sync::OnceLock::new(); *B.get_or_init(|| std::env::var("XTX_Q4_SCSEL").map(|v| v != "0").unwrap_or(false)) }
pub(crate) fn scsel_g() -> u32 { static B: std::sync::OnceLock<u32> = std::sync::OnceLock::new(); *B.get_or_init(|| std::env::var("XTX_Q4_SCSEL_G").ok().and_then(|v| v.parse().ok()).unwrap_or(48u32).max(5)) }
/// byte offset of the 2 ticket counters in Bufs::gh (after 5 x 2048 histogram bins)
pub(crate) const SCSEL_CNT: usize = 5 * 2048 * 4;
/// XTX_Q4_COPYFOLD (default on; 0 = the separate launches): the 4-byte host copies after the decode argmax (q4_copy_i32) and after the
/// round's q4_spec_finish (q4_copy_n) are done by those kernels (q4_argmax_mb_h, q4_spec_finish_h); one launch boundary less per step /
/// round (roadmap section 17 W8), the same values
pub(crate) fn copyfold_on() -> bool { static B: std::sync::OnceLock<bool> = std::sync::OnceLock::new(); *B.get_or_init(|| std::env::var("XTX_Q4_COPYFOLD").map(|v| v != "0").unwrap_or(true)) }
/// byte offset of the 2 counters of gdn_bw_q4_abo / gdn_bw_q4_abvo in Bufs::gh
pub(crate) const GDNO_CNT: usize = SCSEL_CNT + 32;
/// XTX_Q4_GDNOUT_FUSE=1: the ssm_out GEMV (Q8_0 [4096 -> 2048]) runs in the GDN launch, on the XTX_Q4_GDNPF workgroups after their
/// prefetch (gdn_bw_q4_abo decode, gdn_bw_q4_abvo verify; bit-identical to the separate GEMV; one launch boundary less per GDN layer).
/// Needs XTX_Q4_GDNPF >= 1.
pub(crate) fn gdnout_fuse_on() -> bool { static B: std::sync::OnceLock<bool> = std::sync::OnceLock::new(); *B.get_or_init(|| std::env::var("XTX_Q4_GDNOUT_FUSE").map(|v| v != "0").unwrap_or(false)) }
/// the ssm_out matrix the fused GDN kernels can compute (Q8_0, K = 4096, an even row count)
pub(crate) fn gdnout_ok(m: &Mat) -> bool { gdnout_fuse_on() && gdnpf() > 0 && m.q == Some(QType::Q8_0) && m.k == 4096 && m.nrows % 2 == 0 }
fn selatt_dec() -> bool { static B: std::sync::OnceLock<bool> = std::sync::OnceLock::new(); *B.get_or_init(|| std::env::var("XTX_Q4_SELATT_DEC").map(|v| v != "0").unwrap_or(true)) }
/// XTX_Q4_QSAFUSE=0: attn_prep and idx_prep as two launches (default 1: one launch, q4_attn_idx_prep; bit-identical)
/// XTX_Q4_SEL2=0: q4_idx_select / q4v_idx_select in place of q4_idx_select2 / q4v_idx_select2 (12-bit histogram + candidates up to 8192
/// pools = 32k context, the same selection; default 1, OPT-06)
/// XTX_Q4_SEL3 (default on; needs SEL2): 3-pass 11 / 11 / 10-bit radix select for the rows above 8192 pools (OPT-06)
pub(crate) fn sel_name(v: bool) -> &'static str {
    let sel3 = std::env::var("XTX_Q4_SEL3").map(|x| x != "0").unwrap_or(true);
    match (sel2_on(), sel3, v) { (false, _, false) => "q4_idx_select", (false, _, true) => "q4v_idx_select", (true, false, false) => "q4_idx_select2", (true, false, true) => "q4v_idx_select2", (true, true, false) => "q4_idx_select3", (true, true, true) => "q4v_idx_select3" }
}
pub(crate) fn sel2_on() -> bool { static B: std::sync::OnceLock<bool> = std::sync::OnceLock::new(); *B.get_or_init(|| std::env::var("XTX_Q4_SEL2").map(|v| v != "0").unwrap_or(true)) }
pub(crate) fn qsafuse_on() -> bool { static B: std::sync::OnceLock<bool> = std::sync::OnceLock::new(); *B.get_or_init(|| std::env::var("XTX_Q4_QSAFUSE").map(|v| v != "0").unwrap_or(true)) }
/// XTX_Q4_MIXV_VGPR=1: q4_mixer_vs, the router phase streams its F32 weights one group at a time (60 instead of 138 VGPR, 384 instead of
/// 240 co-resident workgroups; bit-identical; default off: no measurable gain with B <= 5, docs/OPTIMIZATION_ROADMAP.md OPT-03)
fn mixvs_on() -> bool { static B: std::sync::OnceLock<bool> = std::sync::OnceLock::new(); *B.get_or_init(|| std::env::var("XTX_Q4_MIXV_VGPR").map(|v| v != "0").unwrap_or(false)) }
/// OPT-14a: the 40 MoE routers (ffn_gate_inp + shared gate, 257 x 2048) are stored as BF16 instead of F32 when every value is exactly
/// representable in BF16 (the case of the Qwen4 GGUF: 0 of 526336 values change, so the result is bit-identical and the router
/// reads half the bytes). XTX_Q4_ROUTER_BF16=0 turns it off, =1 forces the rounding even if values change (not bit-exact).
static ROUTER_BF16: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
pub(crate) fn router_bf16_on() -> bool { ROUTER_BF16.get().copied().unwrap_or(false) }
fn router_bf16_init(g: &Gguf) {
    ROUTER_BF16.get_or_init(|| {
        match std::env::var("XTX_Q4_ROUTER_BF16").ok().as_deref() { Some("0") => return false, Some(_) => return true, None => {} }
        let mut any = false;
        for t in &g.tensors {
            if !(t.name.ends_with(".ffn_gate_inp.weight") || t.name.ends_with(".ffn_gate_inp_shexp.weight")) { continue; }
            if t.qtype != QType::F32 { return false; }
            any = true;
            if g.bytes(t).chunks_exact(4).any(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]) & 0xffff != 0) { return false; }
        }
        any
    });
}
/// the router is in a type the fused kernels read (F32, or BF16 with XTX_Q4_ROUTER_BF16)
pub(crate) fn router_fusable(m: &Mat) -> bool { m.q == Some(QType::F32) || (router_bf16_on() && m.q == Some(QType::BF16)) }
fn mixv_on() -> bool { static B: std::sync::OnceLock<bool> = std::sync::OnceLock::new(); *B.get_or_init(|| std::env::var("XTX_Q4_MIXV").map(|v| v != "0").unwrap_or(true)) }

/// one hyper-connection mixer: grouped norm [4][2048] F32, down (+ inject) [8192 -> 256 (+4)], up [256 -> 8192]
#[derive(Clone, Copy, Default)]
struct Mixer { norm: usize, down: Mat, up: Mat }

#[derive(Default)]
struct Ple { kv: Mat, nk: usize, nq: usize, nc: usize, cw: usize }

struct Layer {
    attn: bool,
    mix_a: Mixer, mix_f: Mixer,
    // GDN
    qkvz: Mat, ab: Mat, ab_pf: Mat, convw: usize, dt: usize, ssm_a: usize, ssm_norm: usize, ssm_out: Mat,
    // attention (+ QSA lightning indexer: k_proj | q_proj BF16 [2048 -> 128 + 512], k_norm, q_norm)
    qkv: Mat, qn: usize, kn: usize, wo: Mat, idx: Mat, ikn: usize, iqn: usize,
    // MoE
    router: Mat, gu: Mat, down: Mat, gu_sh: Mat, down_sh: Mat,
    ple: Option<Ple>,
    kv_idx: usize, gdn_idx: usize,
}

struct K {
    embed: Kernel, hc_norm: Kernel, hc_lo: Kernel, hc_mix: Kernel, ple_deq: Kernel, ple_block: Kernel, gdn: Kernel,
    copy_i32: Kernel, route: Kernel, act: Kernel, argmax_mb: Kernel, argmax_mbm: Kernel,
    // phase 3a fused kernels (bit-identical to the unfused sequence; XTX_Q4_FUSE=0 selects the old launches)
    hc_pre: Kernel, hc_down: Kernel, hc_pre_down: Kernel, mixer: Kernel, up_mix: Kernel, router: Kernel, gdn_ab: Kernel,
    // QSA
    idx_prep: Kernel, attn_idx_prep: Kernel, idx_score: Kernel, idx_score_b1: Kernel, idx_select: Kernel, kv_gather: Kernel,
    /// XTX_Q4_SCSEL: indexer score + select in one launch, q4v_idx_scsel_b1..b5 (decode / draft step: b1)
    scsel: Vec<Kernel>,
    /// XTX_Q4_GDNOUT_FUSE: gdn_bw_q4_ab with the ssm_out GEMV in the same launch
    gdn_abo: Kernel,
    /// XTX_Q4_COPYFOLD: argmax_mb with the host-mapped token copy
    argmax_mb_h: Kernel,
    // batched prefill (phase 3b)
    b_embed: Kernel, b_hc_pre: Kernel, b_lo: Kernel, b_mix: Kernel, b_ple_deq: Kernel, b_ple_a: Kernel, b_ple_conv: Kernel,
    b_ple_ring: Kernel, b_gdn_out: Kernel, b_idx_raw: Kernel, b_idx_pool: Kernel, b_idx_score: Kernel, b_idx_score3: Kernel, b_idx_select: Kernel, b_idx_sel_list: Kernel,
    // prefill hc mixers, combine of a MoE output token-major (docs/QWEN4.md 21; bit-identical to b_hc_pre)
    b_hc_pre4w: Kernel, b_mix4: Kernel,
    // prefill non-GEMM pass 2026-12-14 (bit-identical): mode-1 hc_pre without the R store, mode-9 hc_pre with a pending mode-1 add
    // (o per group / o once in LDS), 16-byte mix with the pending add, indexer score with the query in SGPRs
    b_hc_pre1n: Kernel, b_hc_pre4d: Kernel, b_hc_pre4o: Kernel, b_mix4v: Kernel, b_idx_score5: Kernel, b_gdn_pre8: Kernel,
    gather_rows: Kernel,
}

struct Bufs {
    r: DevBuf, xnf: DevBuf, xnq: DevBuf, xnd: DevBuf, li_a: DevBuf, li_f: DevBuf, lq: DevBuf, ld: DevBuf, lf: DevBuf, gate: DevBuf,
    mf: DevBuf, mq: DevBuf, md: DevBuf, proj: DevBuf, ab: DevBuf, of: DevBuf, oq: DevBuf, od: DevBuf, y: DevBuf,
    router: DevBuf, ids: DevBuf, wts: DevBuf, gu: DevBuf, gus: DevBuf, aq: DevBuf, ad: DevBuf,
    q16: DevBuf, po: DevBuf, pml: DevBuf, logits: DevBuf, tok: DevBuf, pos: DevBuf, zero: DevBuf, amx: DevBuf,
    /// device guard flags (bit 0: a token id outside the vocabulary was clamped, see q4_tok in kernels/q4.hip)
    err: DevBuf,
    conv: DevBuf, state: DevBuf, kc: DevBuf, vc: DevBuf,
    // PLE: dequantised embedding, [key | value] projections, conv history ring, debug outputs
    e: DevBuf, pkv: DevBuf, pring: DevBuf, pdbg: DevBuf,
    /// host-mapped (pinned, coherent): the 16 gathered PLE rows of the current token (1152 bytes) and the sampled token
    hrows: DevBuf, htok: DevBuf,
    /// ticket counters of the fused multi-workgroup kernels (reset to 0 by their last workgroup)
    cnt: DevBuf,
    /// grid barrier counters of q4_hc_pre_down (2 per token, zero between launches)
    bar: DevBuf,
    /// per-wave sums of squares of the residual streams (q4_hc_pre -> q4_hc_down / q4_up_mix), 256 floats
    part: DevBuf,
    /// QSA: indexer raw key cache f16 [attn layer][ctx][128], pooled key cache f16 [attn layer][ctx / 4][128], indexer
    /// projection [k 128 | q 512] f32, roped indexer query f32 [512], pool scores [ctx / 4], selection [n, pos, groups..],
    /// compact K / V scratch (QSA_SCR cells, 2 kv heads, tiled f16)
    idxr: DevBuf, idxp: DevBuf, iproj: DevBuf, qidx: DevBuf, scores: DevBuf, sel: DevBuf, ks: DevBuf, vs: DevBuf,
    /// XTX_Q4_SCSEL: per-token pass-1 histograms [5][2048] u32 + 2 ticket counters at SCSEL_CNT; XTX_Q4_GDNOUT_FUSE: 2 counters at
    /// GDNO_CNT (all zero between launches)
    gh: DevBuf,
}

/// prefill buffers (layer-major): per token residual streams, token ids and positions; x: the batched path's scratch
struct PBufs {
    r: DevBuf, tok: DevBuf, pos: DevBuf, rows: DevBuf,
    hrows: Option<[DevBuf; 2]>, rows_ev: [crate::hip::Event; 2],
    n: usize, x: Option<PX>,
}

/// raw indexer key ring: 16 slots per attention layer (3 prior tail cells + up to BMAX=8 verify tokens are disjoint mod 16)
pub(crate) const IDXR_RING: usize = 16;

/// batched prefill scratch sizing flags (derived from active defaults so unused f32 / unfused regions aren't allocated)
#[derive(Clone, Copy)]
struct PxCfg { f16_gate: bool, f16_gdn: bool, f16_moe: bool, swiglu_epi: bool }

/// batched prefill scratch (pointers into a few allocations; regions shared where the lifetimes do not overlap)
struct PX {
    _bufs: Vec<DevBuf>,
    sb: usize,
    y: *mut c_void, yd: *mut c_void, pos_of: *mut c_void, wts: *mut c_void, ysh: *mut c_void, scs: *mut c_void, xn16: *mut c_void,
    li_a: *mut c_void, li_f: *mut c_void, lo16: *mut c_void, gate: *mut c_void, mf: *mut c_void, m16: *mut c_void, proj: *mut c_void,
    ab: *mut c_void, qn: *mut c_void, kn: *mut c_void, kq: *mut c_void, v: *mut c_void, eg: *mut c_void, beta: *mut c_void, o: *mut c_void,
    o16: *mut c_void, q16: *mut c_void, po: *mut c_void, pml: *mut c_void, rl: *mut c_void, ids: *mut c_void, counts: *mut c_void,
    cursor: *mut c_void, tiles: *mut c_void, ntiles: *mut c_void, sorted: *mut c_void, gu: *mut c_void, gsh: *mut c_void, a16: *mut c_void,
    ash16: *mut c_void, e: *mut c_void, pkv: *mut c_void, xs: *mut c_void, iproj: *mut c_void, qidx: *mut c_void, scores: *mut c_void,
    mask: *mut c_void, mtp_x16: *mut c_void, mtp_rr: *mut c_void,
    /// XTX_Q4_Q8I8: int8 activation [u][<= 8192] + f32 scales [u][<= 256] of the current Q8_0 GEMM input (null when off)
    xq: *mut c_void, xd: *mut c_void,
}
/// QSA prefill: tokens per indexer score / select sub-batch
const PX_SB: usize = 256;
impl PX {
    /// bytes of the three regions for u tokens and context ctx: (persistent, token-mixer scratch, MoE / PLE / MTP scratch)
    fn sizes(u: usize, ctx: usize, cfg: PxCfg) -> (usize, usize, usize) {
        let a = |n: usize| n.div_ceil(256) * 256;
        let gate_b = u * HD * if cfg.f16_gate { 2 } else { 4 };
        let proj_b = if cfg.f16_gdn { (u * 9216 * 4).max(u * 12288 * 2) } else { u * 12288 * 4 };
        let mask_b = (u * ctx / 32).max(520 * 4);
        let pers = a(u * D * 4) * 3 + a(u * 8 * 4) + a(u * 9 * 4) + a(u * 16) + a(u * HD * 2) + a(u * 384 * 4) * 2 + a(u * 256 * 2)
            + a(gate_b) + a(u * D * 2) + a(proj_b) + a(u * 128 * 4) + a(u * 4096 * 2) + a(u * 257 * 4) + a(u * 8 * 4) * 2
            + a(1024) * 2 + a((u * 8 / 64 + 260) * 12) + 256 + a(mask_b);
        let tm = (a(u * D * 4) * 2 + a(u * 64) + a(u * 4096 * 4) + a(u * 128) * 2 + a(u * 4096 * 4))
            .max(a(u * 16 * 256 * 2) + a(u * 16 * 256 * 4) + a(u * 16 * 3 * 4) + a(u * 640 * 4) + a(u * 512 * 4) + a(PX_SB.min(u) * ctx))
            .max(a(u * HD * 4));
        let gu_b = if cfg.swiglu_epi { 0 } else { a(u * 8 * 1024 * 4) + a(u * 1024 * 4) };
        let yd_b = a(u * 8 * D * if cfg.f16_moe { 2 } else { 4 });
        let moe = (gu_b + a(u * 8 * 512 * 2) + a(u * 512 * 2) + yd_b)
            .max(a(u * D * 4) + a(u * (HD + D) * 4))
            .max(a(u * HC * 2 * D * 2));
        (pers, tm, moe)
    }
    fn new(h: &Hip, u: usize, ctx: usize, cfg: PxCfg) -> Result<Self> {
        let (sp, st, sm) = Self::sizes(u, ctx, cfg);
        let (bp, bt, bm) = (h.alloc(sp)?, h.alloc(st)?, h.alloc(sm)?);
        h.memset(&bp, 0)?;
        struct C { base: *mut c_void, off: usize }
        impl C { fn take(&mut self, n: usize) -> *mut c_void { let o = self.off; self.off += n.div_ceil(256) * 256; p(self.base, o) } }
        let gate_b = u * HD * if cfg.f16_gate { 2 } else { 4 };
        let proj_b = if cfg.f16_gdn { (u * 9216 * 4).max(u * 12288 * 2) } else { u * 12288 * 4 };
        let mut c = C { base: bp.ptr, off: 0 };
        let (y, ysh, mf) = (c.take(u * D * 4), c.take(u * D * 4), c.take(u * D * 4));
        let (pos_of, wts, scs, xn16) = (c.take(u * 8 * 4), c.take(u * 9 * 4), c.take(u * 16), c.take(u * HD * 2));
        let (li_a, li_f, lo16, gate, m16) = (c.take(u * 384 * 4), c.take(u * 384 * 4), c.take(u * 256 * 2), c.take(gate_b), c.take(u * D * 2));
        let (proj, ab, o16, rl) = (c.take(proj_b), c.take(u * 128 * 4), c.take(u * 4096 * 2), c.take(u * 257 * 4));
        let (ids, sorted, counts, cursor) = (c.take(u * 8 * 4), c.take(u * 8 * 4), c.take(1024), c.take(1024));
        let mask_b = (u * ctx / 32).max(520 * 4);
        let (tiles, ntiles, mask) = (c.take((u * 8 / 64 + 260) * 12), c.take(256), c.take(mask_b));
        let mut t = C { base: bt.ptr, off: 0 };
        let (qn, kn, kq, v, eg, beta, o) = (t.take(u * D * 4), t.take(u * D * 4), t.take(u * 64), t.take(u * 4096 * 4), t.take(u * 128), t.take(u * 128), t.take(u * 4096 * 4));
        let mut t = C { base: bt.ptr, off: 0 };
        let (q16, po, pml, iproj, qidx, scores) = (t.take(u * 16 * 256 * 2), t.take(u * 16 * 256 * 4), t.take(u * 16 * 3 * 4), t.take(u * 640 * 4),
                                                   t.take(u * 512 * 4), t.take(PX_SB.min(u) * ctx));
        // PLE xs and MTP ingest_prefill rr do not overlap with token-mixer (bt): place both at bt offset 0
        let (xs, mtp_rr) = (bt.ptr, bt.ptr);
        let mut m = C { base: bm.ptr, off: 0 };
        let (gu, gsh) = if cfg.swiglu_epi { (null(), null()) } else { (m.take(u * 8 * 1024 * 4), m.take(u * 1024 * 4)) };
        let (a16, ash16, yd) = (m.take(u * 8 * 512 * 2), m.take(u * 512 * 2), m.take(u * 8 * D * if cfg.f16_moe { 2 } else { 4 }));
        let mut m = C { base: bm.ptr, off: 0 };
        let (e, pkv) = (m.take(u * D * 4), m.take(u * (HD + D) * 4));
        let mtp_x16 = bm.ptr;
        let mut bufs = vec![bp, bt, bm];
        let (xq, xd) = if crate::prefill::q8i8_mask() != 0 {
            let b = h.alloc(u * HD + u * (HD / 32) * 4)?;
            let r = (b.ptr, p(b.ptr, u * HD));
            bufs.push(b);
            r
        } else { (null(), null()) };
        Ok(PX { _bufs: bufs, xq, xd, sb: PX_SB.min(u), y, yd, pos_of, wts, ysh, scs, xn16, li_a, li_f, lo16, gate, mf, m16, proj, ab, qn, kn, kq,
                v, eg, beta, o, o16, q16, po, pml, rl, ids, counts, cursor, tiles, ntiles, sorted, gu, gsh, a16, ash16, e, pkv, xs, iproj, qidx,
                scores, mask, mtp_x16, mtp_rr })
    }
}

/// XTX_Q4_PREFILL=layer: the phase-2 layer-major prefill with the decode kernels (bit-identical to decode steps)
pub fn layer_prefill() -> bool { std::env::var("XTX_Q4_PREFILL").map(|v| v == "layer").unwrap_or(false) }

pub type Dump<'a> = Option<&'a mut dyn FnMut(&str, *mut c_void, usize) -> Result<()>>;

pub struct Q4<'g> {
    pub g: &'g Gguf,
    pub hp: Hp,
    pub ks: QKernels,
    pub pk: PK,
    pub b4: crate::big4::Big4K,
    k: K,
    _m: Module,
    layers: Vec<Layer>,
    pub run_layers: Vec<usize>,
    plans: Vec<Plan>,      // 0..n_layer layers, n_layer: head (output mixer + output.weight), n_layer + 1: token_embd
    blocks: Vec<Option<DevBuf>>,
    staging: Option<DevBuf>,
    staged: Cell<usize>,
    head: Mat, head_mix: Mixer, embd: Mat,
    b: Bufs,
    pb: Option<PBufs>,
    pub max_slots: usize,
    /// physical KV pool capacity in tokens (>= ctx when --kv-pool-tokens > ctx; == ctx otherwise)
    pub kv_ctx: usize,
    pub ctx: usize,
    pub nsplit: usize,
    pub kv: KvFmt,
    pub stream: bool,
    pub launches: Cell<usize>,
    pub n_gdn: usize,
    pub n_attn: usize,
    pub plan_mb: usize,
    /// PLE: on (table present and not --ple off), the host gather
    pub ple: Option<crate::q4ple::Gather>,
    ple_layer: usize,
    eps: f32,
    /// phase 3a launch fusion (default on; XTX_Q4_FUSE=0: the phase-2 launch sequence)
    pub fuse: bool,
    /// prefill hc mixers: MoE combine token-major, down GEMM in 64-row tiles, up GEMM + token-major mix (default; XTX_Q4_HCPF=0: old kernels; same results)
    pub hcpf: bool,
    /// with hcpf: the fused up GEMM + mix (XTX_Q4_HCPF_UPMIX=fused) instead of up GEMM + q4b_mix4
    pub hcpf_fused: bool,
    /// QSA sparse attention (on when ctx > top-k cells + tail; XTX_Q4_QSA=0 forces dense attention)
    pub qsa: bool,
    /// prefill: head + logits callback only for prompt tokens with index >= logits_from (long-prompt checks)
    pub logits_from: Cell<usize>,
    /// QSA short-context fast path for the next launches (host-known position <= QSA_SHORT_MAX: every pool is selected,
    /// so the indexer score / select / gather are skipped and the attention reads the cache directly; bit-identical)
    pub qsa_short: Cell<bool>,
    /// device position minus the host token index (non-zero only after fill_depth's synthetic context)
    pub pos_shift: Cell<usize>,
    /// GDN state floats per layer: one slot, or two with MTP (verify reads slot par, writes 1 - par)
    gstride: usize,
    /// MTP block (blk.n_layer: layers[n_layer], weights in plans[n_layer + 2]) and the speculative buffers
    mtp: Option<MtpW>,
    vb: Option<q4spec::VBufs>,
    /// sampled serving: the sampler buffers and whether the current request samples (a captured round graph is keyed by it)
    pub smp: Smp,
    pub smp_on: Cell<bool>,
    pub(crate) paged: Option<crate::kvpool::PagedKv>,
}

/// Sampled serving (docs/QWEN4.md section 16): the Qwen3.6 device sampler chain (kernels/model.hip sample_b: penalties ->
/// top_k -> top_p -> min_p -> temperature -> dist, RNG = f(seed, position of the sampled token)) on the decode / prefill
/// logits and on the verify rows of an MTP round. Greedy requests without penalties never touch it (the argmax kernels
/// run as before, bit-identical). Buffers: sp / spfix (16 floats: the parameters; spfix = no penalties, RNG stream 1,
/// for the grammar resample of a row whose penalties sample_b already applied in place), the penalty-history ring hist
/// (ring = ctx rounded up to a power of two, + the count), per-row occurrence counters pcnt (zero between calls),
/// multi-workgroup partials gpart / gcnt, grammar mask bits, fix-up position / result, vt1 (the input token of a
/// decode step / the last prompt token).
pub struct Smp {
    sample_b: Kernel, mask: Kernel, push: Kernel,
    sp: DevBuf, spfix: DevBuf, hist: DevBuf, pub hmask: usize, pcnt: DevBuf, gpart: DevBuf, gcnt: DevBuf,
    mbits: DevBuf, fpos: DevBuf, fout: DevBuf, vt1: DevBuf, g: u32,
}

/// MTP-only weights: eh_proj Q4_K [4096 -> 2048], enorm [2048], hnorm [8192], the MTP head mixer
struct MtpW { eh: Mat, enorm: usize, hnorm: usize, head_mix: Mixer }

/// XTX_Q4_IC: apply the XTX_IC cache policy (non-temporal weight GEMVs) to the Qwen4 decode / MTP paths. Default ON since the
/// 2026-12-13 window (decode-bench plain +0.5..1 % at 4k / 35k, replay TG +0.3 %, TTFT -1.4 %, same text); XTX_Q4_IC=0: off
pub(crate) fn q4_ic() -> bool { static B: std::sync::OnceLock<bool> = std::sync::OnceLock::new(); *B.get_or_init(|| std::env::var("XTX_Q4_IC").map(|v| v != "0").unwrap_or(true)) }

fn fuse_on() -> bool { std::env::var("XTX_Q4_FUSE").map(|v| v != "0").unwrap_or(true) }
/// prefill hc mixers (docs/QWEN4.md 21; bit-identical; default on since the 2026-12-06 window, XTX_Q4_HCPF=0: old kernels)
/// XTX_Q4_IDXT=0 -> the 64 x 16 tile prefill indexer score kernel (bit-identical output, 2.4x slower)
fn idxt_on() -> bool { static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new(); *V.get_or_init(|| std::env::var("XTX_Q4_IDXT").map(|v| v != "0").unwrap_or(true)) }
/// M tile rows of the grouped MoE GEMMs: 128 for ubatches of >= 2048 rows (one weight dequantisation per expert instead of
/// two for the ~76 rows an expert gets; +0.7 % at 2k .. +4.5 % at 32k prompt tokens, -0.4 % at 1k), else 64. Same results
/// (bit-identical logits). XTX_Q4_MOEBM=64|128 forces a size.
fn moebm(u: usize) -> u32 {
    static V: std::sync::OnceLock<Option<u32>> = std::sync::OnceLock::new();
    match *V.get_or_init(|| std::env::var("XTX_Q4_MOEBM").ok().and_then(|v| v.parse().ok()).filter(|&v| v == 64 || v == 128)) {
        Some(v) => v,
        None => if u >= 2048 { 128 } else { 64 },
    }
}
/// XTX_Q4_MOE_TIGHT=1 (default off): grouped MoE GEMM grid of rows / bm + 256 tiles instead of rows / 64 + 256 (same tiles, same results)
fn moe_tight() -> bool { static B: std::sync::OnceLock<bool> = std::sync::OnceLock::new(); *B.get_or_init(|| std::env::var("XTX_Q4_MOE_TIGHT").map(|v| v == "1").unwrap_or(false)) }
/// XTX_Q4_SWIGLU_EPI (default on, =0: the gate/up GEMMs to f32 + swiglu_b launches): prefill routed + shared gate/up GEMMs
/// write f16(silu(g) * u) from their epilogue (gemm_*_sw; same WMMA chains and swiglu_b expression: bit-identical)
fn swiglu_epi_on() -> bool { static B: std::sync::OnceLock<bool> = std::sync::OnceLock::new(); *B.get_or_init(|| std::env::var("XTX_Q4_SWIGLU_EPI").map(|v| v != "0").unwrap_or(true)) }
/// XTX_Q4_PLE_BATCH (default on, =0 off): the verify's ple_kv projection of the B tokens in one batched launch
pub fn ple_batch_on() -> bool { static B: std::sync::OnceLock<bool> = std::sync::OnceLock::new(); *B.get_or_init(|| std::env::var("XTX_Q4_PLE_BATCH").map(|v| v != "0").unwrap_or(true)) }
/// OPT-09 XTX_Q4_WMMAF: bf16 WMMA for the prefill f32 projections. 0 scalar GEMM; 1 router + idx_proj with two bf16 terms
/// of X, ple_kv with one; 2 (default since 2026-12-14) all two terms; 3 all one term. Window 2026-12-14: warm pp +2.4..5.0 %, decode speed and draft
/// acceptance unchanged on fixed text (xtx spec-tf), KL 0.005..0.0075, NLL never worse. Returns the number of X terms for projection `kind` (0 router, 1 ple_kv, 2 idx_proj)
fn wmmaf_split(kind: usize) -> Option<i32> {
    static M: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    // XTX_Q4_WMMAF_MASK (default 7): bit 0 router, bit 1 ple_kv, bit 2 idx_proj; a cleared bit keeps the scalar f32 GEMM for that projection
    static MASK: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    if *MASK.get_or_init(|| std::env::var("XTX_Q4_WMMAF_MASK").ok().and_then(|v| v.parse().ok()).unwrap_or(7)) >> kind & 1 == 0 { return None; }
    match *M.get_or_init(|| std::env::var("XTX_Q4_WMMAF").ok().and_then(|v| v.parse().ok()).unwrap_or(2)) {
        1 => Some(if kind == 1 { 1 } else { 2 }), 2 => Some(2), 3 => Some(1), _ => None,
    }
}
fn hcpf_on() -> bool { std::env::var("XTX_Q4_HCPF").map(|v| v != "0").unwrap_or(true) }
/// with XTX_Q4_HCPF: XTX_Q4_HCPF_UPMIX=fused: up GEMM + mix in one kernel (q4b_up_mix); default split: up GEMM + q4b_mix4
fn hcpf_fused() -> bool { std::env::var("XTX_Q4_HCPF_UPMIX").map(|v| v == "fused").unwrap_or(false) }
// ---- prefill non-GEMM switches (2026-12-14; every one bit-identical by construction, `xtx pfx-test` compares old vs new kernels)
fn env_on(v: &'static std::sync::OnceLock<bool>, name: &str, dflt: bool) -> bool { *v.get_or_init(|| std::env::var(name).map(|x| x != "0").unwrap_or(dflt)) }
/// XTX_Q4_HCDEFER (default off: measured slower or equal in the prefill A/B, needs XTX_Q4_HCPF on and the split up + mix): the FFN mixer's hc_pre (mode 1) does not store R; its mix
/// and the next mode-9 hc_pre add the token-mixer output (x.y, inject of x.li_a) themselves (-34 MB of DRAM traffic per layer and ubatch of 2048)
pub fn hcdefer_on() -> bool { static B: std::sync::OnceLock<bool> = std::sync::OnceLock::new(); env_on(&B, "XTX_Q4_HCDEFER", false) }
/// XTX_Q4_HCPRE_LDS (default off: measured slower or equal in the prefill A/B): the mode-9 hc_pre forms the MoE combine o once per token into LDS (q4b_hc_pre4o) instead of once per stream group
pub fn hcpre_lds_on() -> bool { static B: std::sync::OnceLock<bool> = std::sync::OnceLock::new(); env_on(&B, "XTX_Q4_HCPRE_LDS", false) }
/// XTX_Q4_MIX4V (default off: measured slower or equal in the prefill A/B): the prefill hc mix with 16-byte loads (q4b_mix4v); always used with XTX_Q4_HCDEFER
pub fn mix4v_on() -> bool { static B: std::sync::OnceLock<bool> = std::sync::OnceLock::new(); env_on(&B, "XTX_Q4_MIX4V", false) }
/// XTX_Q4_IDXS5 (default on): prefill indexer score with the query in scalar registers (q4b_idx_score5) instead of q4b_idx_score4
pub fn idxs5_on() -> bool { static B: std::sync::OnceLock<bool> = std::sync::OnceLock::new(); env_on(&B, "XTX_Q4_IDXS5", true) }
/// XTX_Q4_GDNPRE8 (default off: measured slower or equal in the prefill A/B): GDN prefill conv + norms over 8 tokens per workgroup (q4b_gdn_pre8) instead of gdn_pre_b
pub fn gdnpre8_on() -> bool { static B: std::sync::OnceLock<bool> = std::sync::OnceLock::new(); env_on(&B, "XTX_Q4_GDNPRE8", false) }

#[path = "q4spec.rs"]
mod q4spec;
pub use q4spec::{draft_prompt, Spec};
#[path = "q4batch.rs"]
mod q4batch;
#[allow(unused_imports)]
pub use q4batch::{batch_mtp_nd, batch_mtp_on, BatchDecoder, BatchMeta, BatchMetaHost, BatchSlotReq, BatchSpec, BatchSpecOut, BatchSpecReq};
/// default MTP draft head: the first 32768 rows of the LM head (--draft-vocab N, 0 = the full head; --draft-vocab-file
/// takes the top N of a ranked id list instead). Window 2026-12-05: fastest head at 2k / 32k / 128k for MTP1/2/3 and
/// adaptive; outputs never change (the verify uses the full head). On Qwen4's own outputs the first 32768 ids cover
/// the same share of tokens as the Opt 5 corpus ranking (89.3 vs 89.1 %, 21 prompts), so no id file is needed.
pub const DRAFT_VOCAB_DEF: usize = 32768;

/// last position at which every complete pool is selected (n_vis = (pos + 1) / 4 <= 512)
pub const QSA_SHORT_MAX: usize = 2050;

/// compact K / V scratch of the QSA attention: 512 pools x 4 + 3 tail cells, rounded up to the 256-cell split unit
const QSA_SCR: usize = 2304;
/// splits of the QSA decode / verify attention (default QSA_SCR / 256 = 9; XTX_Q4_QSASPLIT=18|36: more, shorter workgroups,
/// 18 workgroups of one 96-CU GPU is a low fill; the merge order changes, so results differ at rounding level)
pub(crate) fn qsa_nsp() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("XTX_Q4_QSASPLIT").ok().and_then(|v| v.parse().ok()).filter(|&v| (1..=64).contains(&v)).unwrap_or(QSA_SCR / 256))
}

impl<'g> Q4<'g> {
    /// `ple`: Some(true) = require the table, Some(false) = off, None = auto (on if the table is present)
    #[allow(clippy::too_many_arguments)]
    pub fn new(h: &Hip, g: &'g Gguf, path: &str, run_layers: Option<Vec<usize>>, ctx: usize, stream: bool, budget_mb: usize,
               ub: usize, ple: Option<bool>, mtp: bool) -> Result<Self> {
        Self::new_with_slots(h, g, path, run_layers, ctx, stream, budget_mb, ub, ple, mtp, 1, ctx)
    }
    /// Multi-slot constructor supporting up to `max_slots` (`1..=MAX_SLOTS`) concurrent slots in a shared
    /// `kv_pool_tokens`-capacity physical paged KV pool. When `max_slots == 1` and `kv_pool_tokens == ctx`,
    /// memory layout and behavior match `Q4::new` identically.
    #[allow(clippy::too_many_arguments)]
    pub fn new_with_slots(h: &Hip, g: &'g Gguf, path: &str, run_layers: Option<Vec<usize>>, ctx: usize, stream: bool, budget_mb: usize,
                          ub: usize, ple: Option<bool>, mtp: bool, max_slots: usize, kv_pool_tokens: usize) -> Result<Self> {
        if max_slots == 0 || max_slots > crate::kvpool::MAX_SLOTS {
            bail!("max_slots {max_slots} must be in 1..={}", crate::kvpool::MAX_SLOTS);
        }
        let hp = Hp::from_gguf(g)?;
        let nl = hp.n_layer();
        let ok = hp.n_embd == D && hp.hc == HC && hp.hc_rank == 256 && hp.n_head == 16 && hp.n_head_kv == 2 && hp.head_dim == 256
            && hp.n_expert == 256 && hp.n_expert_used == 8 && hp.n_ff_exp == 512 && hp.n_ff_shexp == 512 && hp.ssm_state == 128
            && hp.ssm_groups == 16 && hp.ssm_dt_rank == 32 && hp.ssm_inner == 4096 && hp.ssm_conv == 4;
        if !ok { bail!("unexpected qwen4exp shape (kernels are specialised for Qwen4-35B-A3B)"); }
        if ctx % 256 != 0 || ctx == 0 { bail!("--ctx must be a positive multiple of 256"); }
        let max_dense = hp.idx_top_k + hp.kpool.saturating_sub(1);
        let qsa = ctx > max_dense && std::env::var("XTX_Q4_QSA").map(|v| v != "0").unwrap_or(true);
        if ctx > max_dense && !qsa { println!("q4: WARNING ctx {ctx} > {max_dense} with XTX_Q4_QSA=0: dense attention, tokens beyond {max_dense} of context differ from the reference model"); }
        if qsa && ctx / 4 > 65536 { bail!("QSA: ctx {ctx} > 262144 (q4_idx_select holds at most 64 pools per thread)"); }
        if qsa && (hp.kpool != 4 || hp.idx_dim != 128 || hp.idx_heads != 4 || hp.idx_top_k != 2048) { bail!("QSA kernels expect 4-cell pools, 4 x 128 indexer heads, top-k 2048"); }
        let nsplit = (ctx / 256).clamp(1, 256);
        let run_layers = run_layers.unwrap_or_else(|| (0..nl).collect());
        if run_layers.iter().any(|&l| l >= nl) { bail!("layer index out of range"); }
        let has_table = g.tensor(PLE_TABLE).is_ok();
        let ple_on = match ple { Some(true) => { if !has_table { bail!("--ple on: the PLE table (second split or a --ple-file shard) is missing"); } true }
                                 Some(false) => false, None => has_table } && !hp.ple_layers.is_empty();
        let ple_layer = hp.ple_layers.first().copied().unwrap_or(usize::MAX);
        router_bf16_init(g);
        let ks = QKernels::load(h)?;
        let pk = PK::load(h)?;
        let b4 = crate::big4::Big4K::load(h)?;
        let m = h.load_module(&std::fs::read("kernels/q4.hsaco").context("kernels/q4.hsaco (run ./build.sh)")?)?;
        let kk = |n: &str| h.kernel(&m, n);
        let k = K {
            embed: kk("q4_embed")?, hc_norm: kk("q4_hc_norm")?, hc_lo: kk("q4_hc_lo")?, hc_mix: kk("q4_hc_mix")?, ple_deq: kk("q4_ple_deq")?,
            ple_block: kk("q4_ple_block")?, gdn: kk("gdn_bw_q4")?, copy_i32: kk("q4_copy_i32")?, route: kk("moe_route")?, act: kk("moe_act")?,
            argmax_mb: kk("argmax_mb")?, argmax_mbm: kk("argmax_mb_m")?,
            idx_prep: kk("q4_idx_prep")?, attn_idx_prep: kk("q4_attn_idx_prep")?, idx_score: kk("q4_idx_score")?, idx_score_b1: kk("q4v_idx_score_b1")?, idx_select: kk(sel_name(false))?, kv_gather: kk("q4_kv_gather")?,
            scsel: (1..=5).map(|b| kk(&format!("q4v_idx_scsel_b{b}"))).collect::<Result<Vec<_>>>()?, gdn_abo: kk("gdn_bw_q4_abo")?, argmax_mb_h: kk("q4_argmax_mb_h")?,
            b_embed: kk("q4b_embed")?, b_hc_pre: kk("q4b_hc_pre")?, b_lo: kk("q4b_lo")?, b_mix: kk("q4b_mix")?, b_ple_deq: kk("q4b_ple_deq")?,
            b_ple_a: kk("q4b_ple_a")?, b_ple_conv: kk("q4b_ple_conv")?, b_ple_ring: kk("q4b_ple_ring")?, b_gdn_out: kk("q4b_gdn_out")?,
            b_idx_raw: kk("q4b_idx_raw")?, b_idx_pool: kk("q4b_idx_pool")?, b_idx_score: kk("q4b_idx_score")?, b_idx_score3: kk("q4b_idx_score4")?, b_idx_select: kk("q4b_idx_select")?, b_idx_sel_list: kk("q4b_idx_sel_list")?,
            b_hc_pre4w: kk("q4b_hc_pre4w")?, b_mix4: kk("q4b_mix4")?,
            b_hc_pre1n: kk("q4b_hc_pre1n")?, b_hc_pre4d: kk("q4b_hc_pre4d")?, b_hc_pre4o: kk("q4b_hc_pre4o")?, b_mix4v: kk("q4b_mix4v")?, b_idx_score5: kk("q4b_idx_score5")?, b_gdn_pre8: kk("q4b_gdn_pre8")?,
            hc_pre: kk("q4_hc_pre")?, hc_down: kk("q4_hc_down")?, hc_pre_down: kk("q4_hc_pre_down")?, mixer: kk(&format!("{}{}", if mixv_on() { if mixvs_on() { "q4_mixer_vs" } else { "q4_mixer_v" } } else { "q4_mixer" }, if router_bf16_on() { "_rb" } else { "" }))?, up_mix: kk("q4_up_mix")?, router: kk(if router_bf16_on() { "q4_router_rb" } else { "q4_router" })?, gdn_ab: kk("gdn_bw_q4_ab")?,
            gather_rows: kk("gather_rows")?,
        };
        if g.tensor("token_embd.weight")?.qtype != QType::IQ4NL { bail!("token_embd must be IQ4_NL"); }
        let mixer = |pl: &mut Plan, norm: &str, down: &[String], up: &str| -> Result<Mixer> {
            let (norm, dm) = (pl.raw(g, norm)?, pl.rows(g, down)?);
            // the prefill GEMM computes the down rows padded to a multiple of 128 (260 -> 384): reserve the padding rows
            // in the plan so those weight reads stay inside the block (their outputs are never used)
            let t0 = g.tensor(&down[0])?;
            let row_bytes = t0.n_bytes() as usize / t0.dims[1] as usize;
            pl.place((dm.nrows.div_ceil(128) * 128 - dm.nrows) * row_bytes);
            Ok(Mixer { norm, down: dm, up: pl.rows(g, &[up.to_string()])? })
        };
        // Opt Q4-2: the MTP block's hc mixers (Q4_K) requantised to Q8_0 at load, so the draft step / ingest use the fused
        // Q8_0 mixer kernels (3 launches instead of 5, token-batched). Changes only the drafts (the trunk is untouched);
        // XTX_Q4_MTP_Q8=0: the original Q4_K mixers
        let mtp_q8 = std::env::var("XTX_Q4_MTP_Q8").map(|v| v != "0").unwrap_or(true);
        let mixer_q8 = |pl: &mut Plan, norm: &str, down: &str, up: &str| -> Result<Mixer> {
            let norm = pl.raw(g, norm)?;
            let nd = g.tensor(down)?.dims[1] as usize;
            let (dm, e1) = pl.rows_q8(g, down, nd.div_ceil(128) * 128)?;
            let (um, e2) = pl.rows_q8(g, up, 0)?;
            if q4spec::xcheck() { println!("q4: MTP mixer {down} / {up} -> Q8_0, max |error| / max |w| = {e1:.2e} / {e2:.2e}"); }
            Ok(Mixer { norm, down: dm, up: um })
        };
        let (mut plans, mut layers) = (vec![], vec![]);
        let (mut nkv, mut ngdn) = (0, 0);
        let mut mtp_plan: Option<(Plan, MtpW)> = None;
        if mtp && hp.n_nextn != 1 { bail!("--mtp: the model has no MTP block (nextn_predict_layers = {})", hp.n_nextn); }
        for il in 0..nl + mtp as usize {
            let n = |s: &str| format!("blk.{il}.{s}");
            let mut pl = Plan::new();
            let attn = !hp.recurrent[il];
            let q8 = il == nl && mtp_q8;
            let mix_a = if q8 { mixer_q8(&mut pl, &n("hc_attn_norm.weight"), &n("hc_attn_down_inject.weight"), &n("hc_attn_up.weight"))? }
                        else { mixer(&mut pl, &n("hc_attn_norm.weight"), &[n("hc_attn_down_inject.weight")], &n("hc_attn_up.weight"))? };
            let mix_f = if q8 { mixer_q8(&mut pl, &n("hc_ffn_norm.weight"), &n("hc_ffn_down_inject.weight"), &n("hc_ffn_up.weight"))? }
                        else { mixer(&mut pl, &n("hc_ffn_norm.weight"), &[n("hc_ffn_down_inject.weight")], &n("hc_ffn_up.weight"))? };
            let mut ly = Layer { attn, mix_a, mix_f, qkvz: Mat::default(), ab: Mat::default(), ab_pf: Mat::default(), convw: 0, dt: 0, ssm_a: 0, ssm_norm: 0,
                ssm_out: Mat::default(), qkv: Mat::default(), qn: 0, kn: 0, wo: Mat::default(), idx: Mat::default(), ikn: 0, iqn: 0,
                router: Mat::default(), gu: Mat::default(),
                down: Mat::default(), gu_sh: Mat::default(), down_sh: Mat::default(), ple: None, kv_idx: nkv, gdn_idx: ngdn };
            if attn {
                ly.qkv = pl.rows(g, &[n("attn_q.weight"), n("attn_k.weight"), n("attn_v.weight")])?;
                ly.qn = pl.raw(g, &n("attn_q_norm.weight"))?;
                ly.kn = pl.raw(g, &n("attn_k_norm.weight"))?;
                ly.wo = pl.rows(g, &[n("attn_output.weight")])?;
                if qsa {
                    ly.idx = pl.rows(g, &[n("indexer.k_proj.weight"), n("indexer.q_proj.weight")])?;
                    ly.ikn = pl.raw(g, &n("indexer.k_norm.weight"))?;
                    ly.iqn = pl.raw(g, &n("indexer.q_norm.weight"))?;
                }
                nkv += (run_layers.contains(&il) || il == nl) as usize;
            } else {
                ly.qkvz = pl.rows(g, &[n("attn_qkv_gate.weight")])?;
                ly.ab = pl.rows(g, &[n("ssm_beta_alpha.weight")])?;
                if ub > 0 { ly.ab_pf = pl.rows_swapped(g, &n("ssm_beta_alpha.weight"), 32, 128)?; }
                ly.convw = pl.raw(g, &n("ssm_conv1d.weight"))?;
                ly.dt = pl.raw(g, &n("ssm_dt.bias"))?;
                ly.ssm_a = pl.raw(g, &n("ssm_a"))?;
                ly.ssm_norm = pl.raw(g, &n("ssm_norm.weight"))?;
                ly.ssm_out = pl.rows(g, &[n("ssm_out.weight")])?;
                ngdn += run_layers.contains(&il) as usize;
            }
            if ple_on && il == ple_layer {
                ly.ple = Some(Ple { kv: pl.rows(g, &[n("ple_key.weight"), n("ple_value.weight")])?, nk: pl.raw(g, &n("ple_norm_key.weight"))?,
                                    nq: pl.raw(g, &n("ple_norm_query.weight"))?, nc: pl.raw(g, &n("ple_norm_conv.weight"))?,
                                    cw: pl.raw(g, &n("ple_conv1d.weight"))? });
            }
            ly.router = if router_bf16_on() { pl.rows_bf16(g, &[n("ffn_gate_inp.weight"), n("ffn_gate_inp_shexp.weight")])? } else { pl.rows(g, &[n("ffn_gate_inp.weight"), n("ffn_gate_inp_shexp.weight")])? };
            ly.gu = pl.experts(g, &[n("ffn_gate_exps.weight"), n("ffn_up_exps.weight")])?;
            ly.down = pl.experts(g, &[n("ffn_down_exps.weight")])?;
            ly.gu_sh = pl.rows(g, &[n("ffn_gate_shexp.weight"), n("ffn_up_shexp.weight")])?;
            ly.down_sh = pl.rows(g, &[n("ffn_down_shexp.weight")])?;
            if ly.router.nrows != 257 { bail!("router + shared gate: {} rows", ly.router.nrows); }
            if il == nl {
                if !attn { bail!("MTP block: attention layer expected"); }
                let w = MtpW { eh: pl.rows(g, &[n("nextn.eh_proj.weight")])?, enorm: pl.raw(g, &n("nextn.enorm.weight"))?,
                               hnorm: pl.raw(g, &n("nextn.hnorm.weight"))?,
                               head_mix: if q8 { mixer_q8(&mut pl, &n("nextn.hc_head_norm.weight"), &n("nextn.hc_head_down.weight"), &n("nextn.hc_head_up.weight"))? }
                                         else { mixer(&mut pl, &n("nextn.hc_head_norm.weight"), &[n("nextn.hc_head_down.weight")], &n("nextn.hc_head_up.weight"))? } };
                mtp_plan = Some((pl, w));
            } else { plans.push(pl); }
            layers.push(ly);
        }
        let mut hpl = Plan::new();
        let head_mix = mixer(&mut hpl, "output_hc_norm.weight", &["output_hc_down.weight".to_string()], "output_hc_up.weight")?;
        let mut head = hpl.rows(g, &["output.weight".to_string()])?;
        // XTX_Q4_TEST_VOCAB=V (tests only): keep the first V LM-head rows (logits / argmax over V tokens), so that a
        // resident partial model with the MTP block fits a small VRAM share (graph-mode tests); not the real model
        if let Some(v) = std::env::var("XTX_Q4_TEST_VOCAB").ok().and_then(|v| v.parse::<usize>().ok()).filter(|&v| v > 0 && v < head.nrows) {
            let t = g.tensor("output.weight")?;
            let rb = t.n_bytes() as usize / head.nrows;
            hpl.copies.last_mut().unwrap().3 = v * rb;
            hpl.bytes = head.off + v * rb;
            head.nrows = v;
            println!("q4: XTX_Q4_TEST_VOCAB={v}: LM head truncated to the first {v} rows (TEST MODE, not the real model)");
        }
        let mut ep = Plan::new();
        let embd = ep.rows(g, &["token_embd.weight".to_string()])?;
        plans.push(hpl);
        plans.push(ep);
        let mtpw = match mtp_plan { Some((pl, w)) => { plans.push(pl); Some(w) } None => None };
        if let Some(path) = layout_dump_path() {
            let lines = layout_lines(g, &plans, nl);
            std::fs::write(path, format!("# xtx weight layout dump v1 (tools/layout_hash.py cmp-dump)\n{}\n", lines.join("\n")))
                .with_context(|| format!("XTX_LAYOUT_DUMP={path}"))?;
            println!("q4: weight layout dump: {} blocks, {} lines -> {path}", plans.len(), lines.len());
        }
        let (n_gdn, n_attn) = (ngdn, nkv);
        // VRAM plan
        let used: Vec<usize> = run_layers.iter().copied().chain([nl, nl + 1]).chain(if mtp { Some(nl + 2) } else { None }).collect();
        // streamed + MTP: the token embedding stays resident (the MTP input reads it while the MTP block is staged; with a
        // single staging buffer a pointer into the embedding plan would alias the MTP weights)
        let pin_embd = stream && mtp;
        let weights = if stream {
            used.iter().filter(|&&i| !(pin_embd && i == nl + 1)).map(|&i| plans[i].bytes).max().unwrap() + if pin_embd { plans[nl + 1].bytes } else { 0 }
        } else { used.iter().map(|&i| plans[i].bytes).sum() };
        let kv = crate::prefill::kv_fmt();
        let kv_pool = if kv_pool_tokens == 0 { ctx } else { kv_pool_tokens };
        let paged_on = crate::kvpool::paged_kv_on() || max_slots > 1 || kv_pool != ctx;
        if paged_on {
            if !ctx.is_multiple_of(crate::kvpool::PAGE_TOKENS) { bail!("XTX_Q4_PAGED_KV: ctx {ctx} must be a multiple of {}", crate::kvpool::PAGE_TOKENS); }
            if !kv_pool.is_multiple_of(crate::kvpool::PAGE_TOKENS) { bail!("kv_pool_tokens {kv_pool} must be a multiple of {}", crate::kvpool::PAGE_TOKENS); }
            if kv.vq4 { bail!("XTX_Q4_PAGED_KV does not support q4 V cache"); }
            if qsa && crate::big4::idx_wmma_mode() == 0 { bail!("XTX_Q4_PAGED_KV with QSA requires XTX_Q4_IDX_WMMA=1 or 2"); }
            if qsa && !(selatt_dec() && q4spec::selatt_enabled()) {
                bail!("XTX_Q4_PAGED_KV with QSA requires direct selection attention (XTX_Q4_SELATT_DEC / XTX_Q4_SELATT not 0)");
            }
        }
        let kv_ctx = if paged_on { kv_pool } else { ctx };
        let kv_bytes = n_attn * hp.n_head_kv * (kv.hsk(kv_ctx) + kv.hsv(kv_ctx));
        if qsa && (kv.kq8 || kv.vq8 || kv.vq4) && !(selatt_dec() && q4spec::selatt_enabled()) { bail!("QSA sparse attention with a q8_0 KV cache needs the direct selection attention (XTX_Q4_SELATT_DEC / XTX_Q4_SELATT not 0)"); }
        let need_dec_scr = qsa && !selatt_dec();
        let idx_bytes = if qsa { n_attn * (max_slots * IDXR_RING * 256 + kv_ctx / 4 * 256) + ctx + if need_dec_scr { 2 * (kv.hsk(QSA_SCR) + kv.hsv(QSA_SCR)) } else { 0 } } else { 0 };
        let gstride = if mtp { 2 * GSTATE } else { GSTATE };
        let state_b = max_slots * (n_gdn * (RING * 8192 * 4 + gstride * 4) + PRING * HD * 4) + kv_bytes + idx_bytes;
        let (hcpf, hcpf_f) = (hcpf_on(), hcpf_fused());
        let defer = hcpf && !hcpf_f && hcdefer_on();
        let fe = crate::prefill::f16epi_mask();
        let has_h_both = |q: Option<QType>| pk.has_h(q, 64) && pk.has_h(q, 128);
        let px_cfg = PxCfg {
            f16_gate: fe & crate::prefill::F16_GATE != 0 && hcpf && !hcpf_f && !defer && !mix4v_on()
                && run_layers.iter().all(|&il| has_h_both(layers[il].mix_a.up.q) && has_h_both(layers[il].mix_f.up.q))
                && (!mtp || has_h_both(layers[nl].mix_a.up.q)),
            f16_gdn: fe & crate::prefill::F16_GDN != 0 && !gdnpre8_on() && run_layers.iter().all(|&il| layers[il].attn || has_h_both(layers[il].qkvz.q)),
            f16_moe: fe & crate::prefill::F16_MOE != 0 && hcpf && !defer && !hcpre_lds_on()
                && run_layers.iter().all(|&il| has_h_both(layers[il].down.q) && has_h_both(layers[il].down_sh.q)),
            swiglu_epi: swiglu_epi_on(),
        };
        let r_f16 = crate::big4::hc_f16_on() && hcpf && !hcpf_f && !defer && !hcpre_lds_on() && !mix4v_on() && !layer_prefill();
        let r_row_b = HD * if r_f16 { 2 } else { 4 };
        let pbytes = if ub > 0 { ub * (r_row_b + 8 + 16 * PLE_ROW) + if layer_prefill() { 0 } else { let (a, b2, c2) = PX::sizes(ub, ctx, px_cfg); a + b2 + c2 } } else { 0 };
        let extra_b = if max_slots > 1 && !mtp { 16 << 20 } else { 0 } + (max_slots - 1) * (ctx.next_power_of_two() + 1) * 4;
        let total_mb = (weights + state_b + pbytes + (12 << 20) + nsplit * 16 * 258 * 4 + hp.n_vocab * 4 + extra_b) >> 20;
        let (free, _) = h.mem_info()?;
        println!("q4: KV cache {}, {} MB ({} attention layers, ctx {ctx}, pool {kv_ctx}, slots {max_slots}, {})", kv.describe(), kv_bytes >> 20, n_attn,
                 if qsa { format!("QSA sparse attention, indexer cache {} MB", idx_bytes >> 20) } else { "dense attention".into() });
        println!("q4: {} layers run ({}), weights {} MB, state+KV {} MB, prefill buffers {} MB (ub {ub}), total ~{total_mb} MB; VRAM free {} MB, budget {budget_mb} MB; PLE {}",
                 run_layers.len(), if stream { "streamed" } else { "resident" }, weights >> 20, state_b >> 20, pbytes >> 20, free >> 20,
                 if ple_on { "on" } else if has_table { "off (--ple off)" } else { "off (no table)" });
        if total_mb > budget_mb { bail!("needs ~{total_mb} MB > budget {budget_mb} MB (use --stream, fewer --layers, or --budget-mb)"); }
        let mut blocks: Vec<Option<DevBuf>> = (0..plans.len()).map(|_| None).collect();
        let mut staging = None;
        let upload = |pl: &Plan, base: *mut c_void| -> Result<()> {
            for &(dst, ti, so, len) in &pl.copies { h.h2d_ptr(p(base, dst), &g.bytes(&g.tensors[ti])[so..so + len])?; }
            for (dst, v) in &pl.host { h.h2d_ptr(p(base, *dst), v)?; }
            Ok(())
        };
        if stream {
            let pin = if pin_embd { plans[nl + 1].bytes } else { 0 };
            staging = Some(h.alloc(weights - pin)?);
            if pin_embd { let bb = h.alloc(pin)?; upload(&plans[nl + 1], bb.ptr)?; blocks[nl + 1] = Some(bb); }
        } else {
            for &i in &used { let bb = h.alloc(plans[i].bytes)?; upload(&plans[i], bb.ptr)?; blocks[i] = Some(bb); }
        }
        let a = |n: usize| h.alloc(n);
        let b = Bufs {
            r: a(sz(HD))?, xnf: a(sz(HD))?, xnq: a(HD)?, xnd: a(sz(HD / 32))?, li_a: a(sz(264))?, li_f: a(sz(264))?, lq: a(256)?, ld: a(sz(8))?,
            lf: a(sz(256))?, gate: a(sz(HD))?, mf: a(sz(D))?, mq: a(D)?, md: a(sz(D / 32))?, proj: a(sz(12288))?, ab: a(sz(64))?,
            of: a(sz(4096))?, oq: a(4096)?, od: a(sz(128))?, y: a(sz(9 * D))?, router: a(sz(257))?, ids: a(4 * 8)?, wts: a(sz(9))?,
            gu: a(sz(8 * 1024))?, gus: a(sz(1024))?, aq: a(9 * 512)?, ad: a(sz(9 * 16))?,
            q16: a(16 * 256 * 2)?, po: a(sz(16 * nsplit.max(qsa_nsp()) * 256))?, pml: a(sz(16 * nsplit.max(qsa_nsp()) * 2))?,
            logits: a(sz(hp.n_vocab))?,
            tok: a(4)?, pos: a(4)?, zero: a(4)?, amx: a(AMX_BYTES)?, err: a(16)?,
            conv: a(max_slots * n_gdn.max(1) * sz(RING * 8192))?, state: a(max_slots * n_gdn.max(1) * sz(gstride))?,
            kc: a(n_attn.max(1) * hp.n_head_kv * kv.hsk(kv_ctx))?, vc: a(n_attn.max(1) * hp.n_head_kv * kv.hsv(kv_ctx))?,
            e: a(sz(D))?, pkv: a(sz(HD + D))?, pring: a(max_slots * sz(PRING * HD))?, pdbg: a(sz(4 + 2 * HD))?,
            hrows: h.host_alloc(16 * PLE_ROW)?, htok: h.host_alloc(64)?, cnt: a(64)?, bar: a(128)?, part: a(sz(256))?,
            idxr: a(if qsa { max_slots * n_attn * IDXR_RING * 256 } else { 4 })?, idxp: a(if qsa { n_attn * kv_ctx / 4 * 256 } else { 4 })?, iproj: a(sz(640))?,
            qidx: a(sz(512))?, scores: a(sz(ctx / 4))?, sel: a(4 * 520)?, gh: a(SCSEL_CNT + 64)?,
            ks: a(if need_dec_scr { 2 * kv.hsk(QSA_SCR) } else { 4 })?, vs: a(if need_dec_scr { 2 * kv.hsv(QSA_SCR) } else { 4 })?,
        };
        let pb = if ub > 0 { Some(PBufs {
            r: a(ub * r_row_b)?, tok: a(ub * 4)?, pos: a(ub * 4)?, rows: a(ub * 16 * PLE_ROW)?,
            hrows: if ple_on { Some([h.host_alloc(ub * 16 * PLE_ROW)?, h.host_alloc(ub * 16 * PLE_ROW)?]) } else { None },
            rows_ev: [h.event()?, h.event()?],
            n: ub,
            x: if layer_prefill() { None } else { Some(PX::new(h, ub, ctx, px_cfg)?) },
        }) } else { None };
        let gather = if ple_on { Some(crate::q4ple::Gather::new(g, path, &hp)?) } else { None };
        let vb = if mtp || max_slots > 1 {
            if mtp && !fuse_on() { bail!("--mtp needs the fused kernels (XTX_Q4_FUSE=1)"); }
            Some(q4spec::VBufs::new(h, &m, n_gdn, hp.n_vocab, ctx, mtp, max_slots, nsplit, qsa.then(|| (kv.hsk(QSA_SCR), kv.hsv(QSA_SCR))))?)
        } else { None };
        let smp = {
            // bounds: sample_b reads / writes rows r < rows of `vocab` floats (logits: vb.logits holds BMAX x n_vocab, b.logits
            // n_vocab; vocab = head.nrows <= n_vocab), pcnt r * vocab + tok (tok < vocab checked in the kernel), gpart
            // r * G * (2 * 1024 + 1) floats, gcnt[r]; hist entries & hmask, count at hmask + 1
            let rows = q4spec::BMAX;
            let g = crate::model::spec::sample_wgs(head.nrows);
            let ring = ctx.next_power_of_two();
            let z = |n: usize| -> Result<DevBuf> { let x = h.alloc(n)?; h.memset(&x, 0)?; Ok(x) };
            Smp { sample_b: kk("sample_b")?, mask: kk("mask_logits")?, push: kk("q4_hist_push")?,
                  sp: z(max_slots * 64)?, spfix: z(max_slots * 64)?, hist: z(max_slots * (ring + 1) * 4)?, hmask: ring - 1, pcnt: z(rows * hp.n_vocab * 4)?,
                  gpart: z(rows * g as usize * (2 * 1024 + 1) * 4)?, gcnt: z(rows * 4)?, mbits: z(hp.n_vocab.div_ceil(32) * 4)?,
                  fpos: z(16)?, fout: z(16)?, vt1: z(64)?, g }
        };
        println!("q4-opt: hc_f16={} moe_persist={} moe_lpt={} idx_wmma={} fdxfuse={} pfsel={} gdn_pre8h={} suffix={}",
                 crate::big4::hc_f16_on() as u8, crate::big4::moe_persist_on() as u8, crate::big4::moe_lpt_on() as u8,
                 crate::big4::idx_wmma_mode(), crate::big4::fdxfuse_on() as u8, pfsel_min(),
                 crate::big4::gdn_pre8h_on() as u8, crate::ngdraft::suffix_on() as u8);
        let paged = if paged_on {
            let pg = crate::kvpool::PagedKv::new(h, ctx, kv_ctx)?;
            println!("q4: paged KV pool active ({} pages x {} tok, slots={max_slots}, perm={})", pg.ctx_phys / crate::kvpool::PAGE_TOKENS, crate::kvpool::PAGE_TOKENS, crate::kvpool::paged_perm_on() as u8);
            Some(pg)
        } else { None };
        let md = Q4 { g, eps: hp.eps as f32, hp, ks, pk, b4, k, _m: m, layers, run_layers, plans, blocks, staging, staged: Cell::new(usize::MAX),
                      head, head_mix, embd, b, pb, max_slots, kv_ctx, ctx, nsplit, kv, stream, launches: Cell::new(0), n_gdn, n_attn, plan_mb: total_mb,
                      ple: gather, ple_layer, fuse: fuse_on(), hcpf: hcpf_on(), hcpf_fused: hcpf_fused(), qsa,
                      logits_from: Cell::new(0), qsa_short: Cell::new(false), pos_shift: Cell::new(0), gstride, mtp: mtpw, vb,
                      smp, smp_on: Cell::new(false), paged };
        h.memset(&md.b.err, 0)?;
        md.reset(h)?;
        Ok(md)
    }

    pub fn ple_on(&self) -> bool { self.ple.is_some() }
    /// LM-head rows = logits per token (the vocabulary, or XTX_Q4_TEST_VOCAB)
    pub fn vocab(&self) -> usize { self.head.nrows }

    pub(crate) fn conv_slot_floats(&self) -> usize { self.n_gdn.max(1) * RING * 8192 }
    pub(crate) fn state_slot_floats(&self) -> usize { self.n_gdn.max(1) * self.gstride }
    pub(crate) fn idxr_slot_elems(&self) -> usize { self.n_attn * IDXR_RING * 128 }
    pub(crate) fn hist_slot_i32s(&self) -> usize { self.smp.hmask + 2 }
    pub(crate) fn slot_conv(&self, slot: usize, gi: usize) -> *mut c_void { p(self.b.conv.ptr, (slot * self.n_gdn.max(1) + gi) * sz(RING * 8192)) }
    pub(crate) fn slot_state(&self, slot: usize, gi: usize) -> *mut c_void { p(self.b.state.ptr, (slot * self.n_gdn.max(1) + gi) * sz(self.gstride)) }
    pub(crate) fn slot_pring(&self, slot: usize) -> *mut c_void { p(self.b.pring.ptr, slot * sz(PRING * HD)) }
    pub(crate) fn slot_idxr(&self, slot: usize, kvl: usize) -> *mut c_void { p(self.b.idxr.ptr, (slot * self.n_attn + kvl) * IDXR_RING * 256) }
    pub(crate) fn slot_pend(&self, slot: usize) -> *mut c_void { p(self.vb().pend.ptr, slot * sz(HD)) }

    fn init_default_sp_slot(&self, h: &Hip, slot: usize) -> Result<()> {
        let mut v = [0f32; 16];
        v[0] = 1.0; // greedy
        v[5] = 1.0; // rep = 1.0 (disabled)
        let bytes: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
        h.h2d_at(&self.smp.sp, slot * 64, &bytes)?;
        let mut vf = v;
        vf[11] = f32::from_bits(1);
        let fbytes: Vec<u8> = vf.iter().flat_map(|x| x.to_le_bytes()).collect();
        h.h2d_at(&self.smp.spfix, slot * 64, &fbytes)
    }

    /// zero the recurrent state, KV cache, PLE history and position (new sequence across all slots)
    pub fn reset(&self, h: &Hip) -> Result<()> {
        h.sync()?;
        let b = &self.b;
        for bf in [&b.conv, &b.state, &b.kc, &b.vc, &b.pos, &b.tok, &b.zero, &b.amx, &b.pring, &b.e, &b.cnt, &b.bar, &b.idxr, &b.idxp, &b.ks, &b.vs, &b.sel, &b.gh] { h.memset(bf, 0)?; }
        h.memset(&self.smp.hist, 0)?;
        if let Some(vb) = &self.vb { h.memset(&vb.pend, 0)?; h.memset(&vb.par, 0)?; }
        if let Some(pg) = &self.paged {
            for sl in 0..self.max_slots { pg.reset_slot(h, sl)?; }
        }
        for sl in 0..self.max_slots { self.init_default_sp_slot(h, sl)?; }
        self.smp_on.set(false);
        self.pos_shift.set(0);
        h.sync()
    }
    /// zero ONLY `slot`'s private recurrent state, sampling state, and paged KV pages without touching other slots
    pub fn reset_slot(&self, h: &Hip, slot: usize) -> Result<()> {
        if slot >= self.max_slots { bail!("reset_slot: slot {slot} >= {}", self.max_slots); }
        h.sync()?;
        let b = &self.b;
        h.memset_ptr(self.slot_conv(slot, 0), 0, self.conv_slot_floats() * 4)?;
        h.memset_ptr(self.slot_state(slot, 0), 0, self.state_slot_floats() * 4)?;
        h.memset_ptr(self.slot_pring(slot), 0, PRING * HD * 4)?;
        if self.qsa { h.memset_ptr(self.slot_idxr(slot, 0), 0, self.idxr_slot_elems() * 2)?; }
        if self.mtp.is_some() { h.memset_ptr(self.slot_pend(slot), 0, sz(HD))?; }
        let hbytes = self.hist_slot_i32s() * 4;
        h.memset_ptr(p(self.smp.hist.ptr, slot * hbytes), 0, hbytes)?;
        self.init_default_sp_slot(h, slot)?;
        if let Some(pg) = &self.paged { pg.reset_slot(h, slot)?; }
        if slot == 0 {
            for bf in [&b.pos, &b.tok, &b.zero, &b.e] { h.memset(bf, 0)?; }
            if let Some(vb) = &self.vb { h.memset(&vb.par, 0)?; }
            self.smp_on.set(false);
            self.pos_shift.set(0);
        }
        h.sync()
    }
    pub fn ensure_pages(&self, h: &Hip, slot: usize, up_to_tokens: usize) -> Result<()> {
        if let Some(pg) = &self.paged { pg.ensure_pages(h, slot, up_to_tokens)?; }
        Ok(())
    }
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn attn_prep_slot(&self, h: &Hip, qkv: *mut c_void, ld: usize, qn: *mut c_void, kn: *mut c_void, kc: *mut c_void, vc: *mut c_void,
                                   posp: *mut c_void, t: usize, q16: *mut c_void, qscale: f32, theta_scale: f32, slot: usize) -> Result<()> {
        if let Some(pg) = &self.paged {
            return h.run(&pg.k.attn_prep_b, (18, t as u32, 1), 256, &mut Args::new().ptr(qkv).i32(ld as i32).ptr(qn).ptr(kn).ptr(kc).ptr(vc).ptr(posp)
                .i32(self.kv_ctx as i32).ptr(q16).i64(fb(qscale)).i64(fb(self.eps)).i64(fb(theta_scale)).i32(self.hp.n_rot as i32)
                .i64(self.kv.hsk(self.kv_ctx) as i64).i64(self.kv.hsv(self.kv_ctx) as i64)
                .i32(self.kv.kq8 as i32).i32(self.kv.vq8 as i32).i32(self.kv.krot as i32).i32(self.kv.vrot as i32).ptr(pg.bt_slot_ptr(slot)));
        }
        self.pk.prep(h, self.kv, qkv, ld, qn, kn, kc, vc, posp, self.kv_ctx, t, q16, qscale, self.eps, theta_scale, self.hp.n_rot)
    }
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn attn_prep(&self, h: &Hip, qkv: *mut c_void, ld: usize, qn: *mut c_void, kn: *mut c_void, kc: *mut c_void, vc: *mut c_void,
                              posp: *mut c_void, t: usize, q16: *mut c_void, qscale: f32, theta_scale: f32) -> Result<()> {
        self.attn_prep_slot(h, qkv, ld, qn, kn, kc, vc, posp, t, q16, qscale, theta_scale, 0)
    }
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn fdq_pf_paged(&self, h: &Hip, q16: *mut c_void, kc: *mut c_void, vc: *mut c_void, ctx: usize, nt: usize, posp: *mut c_void,
                                 nsplit: usize, po: *mut c_void, pml: *mut c_void, pf: crate::prefill::Pf) -> Result<()> {
        if let Some(pg) = &self.paged {
            if nt == 0 || nt > q4spec::BMAX { bail!("decode attention: 1..={} tokens, not {nt}", q4spec::BMAX); }
            return h.run(&pg.k.fdx[self.kv.tag()], (nt as u32 + pf.2, 2, nsplit as u32), 128, &mut Args::new().ptr(q16)
                .ptr(kc).ptr(vc).i64(self.kv.hsk(ctx) as i64).i64(self.kv.hsv(ctx) as i64).i32(ctx as i32).i32(nt as i32).ptr(posp)
                .i32(nsplit as i32).ptr(po).ptr(pml).ptr(pf.0).i64(pf.1).ptr(pg.bt_slot_ptr(0)));
        }
        self.pk.fdq_pf(h, self.kv, q16, kc, vc, ctx, nt, posp, nsplit, po, pml, pf)
    }
    #[allow(clippy::too_many_arguments)]
    fn fattn_paged_or_slot(&self, h: &Hip, slot: usize, q16: *mut c_void, kc: *mut c_void, vc: *mut c_void, u: usize, posp: *mut c_void, nsplit: usize,
                           po: *mut c_void, pml: *mut c_void) -> Result<()> {
        if let Some(pg) = &self.paged {
            let tag = self.kv.tag();
            let nct = u.div_ceil(2);
            let cw: usize = if nsplit >= 4 { 1 } else { 4 };
            let (gx, gz) = if cw == 4 { (nct.div_ceil(4), nsplit) } else { (nct, nsplit.div_ceil(4)) };
            let plh = unsafe { (pml as *mut f32).add(nsplit * u * 16 * 2) } as *mut c_void;
            let bt = pg.bt_slot_ptr(slot);
            for k in [&pg.k.fattn[tag], &pg.k.fattn_t[tag]] {
                h.run(k, (gx as u32, 2, gz as u32), 128, &mut Args::new().ptr(q16).ptr(kc).ptr(vc).i64(self.kv.hsk(self.kv_ctx) as i64)
                    .i64(self.kv.hsv(self.kv_ctx) as i64).i32(self.kv_ctx as i32).i32(u as i32).ptr(posp).i32(cw as i32).i32(nsplit as i32).ptr(po).ptr(pml)
                    .i32(0).i32(i32::MAX).i32(0).ptr(plh).ptr(bt))?;
            }
            return Ok(());
        }
        self.pk.fattn(h, self.kv, q16, kc, vc, self.kv_ctx, u, posp, nsplit, po, pml)
    }
    #[allow(clippy::too_many_arguments)]
    fn fattn_qsa_paged_or_slot(&self, h: &Hip, slot: usize, q16: *mut c_void, kc: *mut c_void, vc: *mut c_void, u: usize, posp: *mut c_void,
                               po: *mut c_void, pml: *mut c_void, qmask: *mut c_void, qnw: usize) -> Result<()> {
        if let Some(pg) = &self.paged {
            let tag = self.kv.tag();
            let nct = u.div_ceil(2);
            let plh = unsafe { (pml as *mut f32).add(u * 16 * 2) } as *mut c_void;
            let bt = pg.bt_slot_ptr(slot);
            for k in [&pg.k.fattn_qsa[tag], &pg.k.fattn_qsa_t[tag]] {
                h.run(k, (nct.div_ceil(4) as u32, 2, 1), 128, &mut Args::new().ptr(q16).ptr(kc).ptr(vc).i64(self.kv.hsk(self.kv_ctx) as i64)
                    .i64(self.kv.hsv(self.kv_ctx) as i64).i32(self.kv_ctx as i32).i32(u as i32).ptr(posp).i32(4).i32(1).ptr(po).ptr(pml)
                    .i32(0).i32(i32::MAX).i32(0).ptr(plh).ptr(qmask).i32(qnw as i32).ptr(bt))?;
            }
            return Ok(());
        }
        self.pk.fattn_qsa(h, self.kv, q16, kc, vc, self.kv.hsk(self.kv_ctx), self.kv.hsv(self.kv_ctx), self.kv_ctx, u, posp, po, pml, qmask, qnw)
    }
    #[allow(clippy::too_many_arguments)]
    fn b_idx_score_run_slot(&self, h: &Hip, slot: usize, pool: *mut c_void, qidx: *mut c_void, t0: usize, nt: usize, npool: usize, lds: usize, scores: *mut c_void) -> Result<()> {
        let _o = prof::op(|| Op::new("idx_score").lt("qsa").tok(nt));
        if let Some(pg) = &self.paged {
            let ks = if crate::big4::idx_wmma_mode() == 2 { &pg.k.q4b_idx_score_wmma2 } else { &pg.k.q4b_idx_score_wmma1 };
            return self.run(h, ks, (npool.div_ceil(128) as u32, nt.div_ceil(32) as u32, 1), 256, &mut Args::new().ptr(pool)
                .ptr(qidx).i32(t0 as i32).i32(nt as i32).i32(npool as i32).i32(lds as i32).ptr(scores).ptr(pg.bt_slot_ptr(slot)));
        }
        let (ks, gx, gy) = match crate::big4::idx_wmma_mode() {
            1 => (&self.b4.b_idx_score_wmma1, npool.div_ceil(128), nt.div_ceil(32)),
            2 => (&self.b4.b_idx_score_wmma2, npool.div_ceil(128), nt.div_ceil(32)),
            _ if idxt_on() => (if idxs5_on() { &self.k.b_idx_score5 } else { &self.k.b_idx_score3 }, npool.div_ceil(96), nt.div_ceil(32)),
            _ => (&self.k.b_idx_score, npool.div_ceil(64), nt.div_ceil(16)),
        };
        self.run(h, ks, (gx as u32, gy as u32, 1), 256, &mut Args::new().ptr(pool)
            .ptr(qidx).i32(t0 as i32).i32(nt as i32).i32(npool as i32).i32(lds as i32).ptr(scores))
    }
    /// device regions of the per-sequence state that is not position-indexed: GDN conv rings, the delta-rule states (slot
    /// 0 only), the PLE conv history ring and, with MTP, the pending hidden row. Saved after a prefill and restored with
    /// the position, they resume the sequence exactly (KV, MTP KV, indexer and pooled-key caches are position-indexed).
    /// Slot 0 only: outside speculative decoding the live state is in slot 0 (prefill and decode use it, spec_end moves
    /// it back); slot 1 (MTP) is written by a verify before it is read (spec_start sets par = 0), so it is not state.
    /// Full model with MTP: 68 MB instead of 128 MB per snapshot.
    pub fn state_regions_slot(&self, slot: usize) -> Vec<(*mut c_void, usize)> {
        let mut v = vec![(self.slot_conv(slot, 0), self.conv_slot_floats() * 4)];
        if self.gstride == GSTATE { v.push((self.slot_state(slot, 0), self.state_slot_floats() * 4)); }
        else { for gi in 0..self.n_gdn.max(1) { v.push((self.slot_state(slot, gi), sz(GSTATE))); } }
        v.push((self.slot_pring(slot), PRING * HD * 4));
        if self.qsa { v.push((self.slot_idxr(slot, 0), self.idxr_slot_elems() * 2)); }
        if self.mtp.is_some() { v.push((self.slot_pend(slot), sz(HD))); }
        v
    }
    pub fn sync_slot_gdn_bank0(&self, h: &Hip, slot: usize) -> Result<()> {
        if self.gstride <= GSTATE || self.n_gdn == 0 { return Ok(()); }
        for gi in 0..self.n_gdn {
            let bank0 = self.slot_state(slot, gi);
            let bank1 = p(bank0, sz(GSTATE));
            h.d2d_async(bank0, bank1, sz(GSTATE))?;
        }
        Ok(())
    }
    pub fn state_regions(&self) -> Vec<(*mut c_void, usize)> { self.state_regions_slot(0) }
    /// host prompt cache (docs/QWEN4.md section 17): the position-indexed caches of positions [0, pos) as device regions
    /// (address, bytes): per KV layer (trunk attention layers + the MTP layer) and kv head the K and V prefixes (16-key
    /// tiles, contiguous per head; f16: 512 bytes per key, q8_0: values + scales), with QSA the pooled indexer keys of the
    /// first ceil(pos / 4) pools (the 8-slot raw tail ring is saved in state_regions). Together with state_regions they are
    /// the whole per-sequence state of a prefix.
    /// Bounds: tiles <= ctx (pos <= ctx, ctx a multiple of 256), pools <= ctx / 4.
    pub fn kv_regions_slot(&self, slot: usize, pos: usize) -> Vec<(*mut c_void, usize)> {
        let b = &self.b;
        let pos = pos.min(self.ctx);
        let tiles = (pos.div_ceil(16) * 16).min(self.ctx);
        let (hk, hv) = (self.kv.hsk(self.kv_ctx), self.kv.hsv(self.kv_ctx));
        let mut v = vec![];
        if let Some(pg) = &self.paged {
            let pages_n = pos.div_ceil(crate::kvpool::PAGE_TOKENS).min(self.ctx / crate::kvpool::PAGE_TOKENS);
            let runs = {
                let pool = pg.pool.borrow();
                let pages = pool.slot_pages(slot);
                if pages.len() >= pages_n {
                    crate::kvpool::KvPool::coalesce_runs(&pages[..pages_n])
                } else if pages_n > 0 {
                    // Startup telemetry probes `kv_regions(1024)` before slot 0 has any allocated pages.
                    vec![(0u32, pages_n as u32)]
                } else {
                    vec![]
                }
            };
            let push_runs = |v: &mut Vec<(*mut c_void, usize)>, base: *mut c_void, per_page: usize| {
                for &(sp, np) in &runs {
                    v.push((p(base, sp as usize * per_page), np as usize * per_page));
                }
            };
            for l in 0..self.n_attn {
                for kv in 0..self.hp.n_head_kv {
                    let kh = p(b.kc.ptr, (l * self.hp.n_head_kv + kv) * hk);
                    let vh = p(b.vc.ptr, (l * self.hp.n_head_kv + kv) * hv);
                    if self.kv.kq8 {
                        push_runs(&mut v, kh, 64 * 256);
                        push_runs(&mut v, p(kh, self.kv_ctx * 256), 64 * 16);
                    } else {
                        push_runs(&mut v, kh, 64 * 512);
                    }
                    if self.kv.vq8 {
                        push_runs(&mut v, vh, 64 * 256);
                        push_runs(&mut v, p(vh, self.kv_ctx * 256), 64 * 16);
                    } else {
                        push_runs(&mut v, vh, 64 * 512);
                    }
                }
                if self.qsa {
                    push_runs(&mut v, p(b.idxp.ptr, l * self.kv_ctx / 4 * 256), 16 * 256);
                }
            }
            return v;
        }
        for l in 0..self.n_attn {
            for kv in 0..self.hp.n_head_kv {
                let kh = p(b.kc.ptr, (l * self.hp.n_head_kv + kv) * hk);
                let vh = p(b.vc.ptr, (l * self.hp.n_head_kv + kv) * hv);
                if self.kv.kq8 { v.push((kh, tiles * 256)); v.push((p(kh, self.kv_ctx * 256), tiles * 16)); } else { v.push((kh, tiles * 512)); }
                if self.kv.vq4 {
                    v.push((vh, tiles * 128));
                    for blk in 0..8 { v.push((p(vh, self.kv_ctx * 128 + blk * self.kv_ctx * 2), tiles * 2)); }
                } else if self.kv.vq8 {
                    v.push((vh, tiles * 256));
                    v.push((p(vh, self.kv_ctx * 256), tiles * 16));
                } else { v.push((vh, tiles * 512)); }
            }
            if self.qsa {
                v.push((p(b.idxp.ptr, l * self.kv_ctx / 4 * 256), pos.div_ceil(4).min(self.ctx / 4) * 256));
            }
        }
        v
    }
    pub fn kv_regions(&self, pos: usize) -> Vec<(*mut c_void, usize)> { self.kv_regions_slot(0, pos) }
    pub fn page_bytes(&self) -> usize {
        if self.paged.is_none() { return 0; }
        let k_ph = if self.kv.kq8 { 64 * 256 + 64 * 16 } else { 64 * 512 };
        let v_ph = if self.kv.vq8 { 64 * 256 + 64 * 16 } else { 64 * 512 };
        let idx_pl = if self.qsa { 16 * 256 } else { 0 };
        self.n_attn * (self.hp.n_head_kv * (k_ph + v_ph) + idx_pl)
    }
    pub fn page_regions(&self, pg: u32) -> Vec<(*mut c_void, usize)> {
        let mut v = vec![];
        if self.paged.is_none() { return v; }
        let b = &self.b;
        let (hk, hv) = (self.kv.hsk(self.kv_ctx), self.kv.hsv(self.kv_ctx));
        let pg = pg as usize;
        for l in 0..self.n_attn {
            for kv in 0..self.hp.n_head_kv {
                let kh = p(b.kc.ptr, (l * self.hp.n_head_kv + kv) * hk);
                let vh = p(b.vc.ptr, (l * self.hp.n_head_kv + kv) * hv);
                if self.kv.kq8 {
                    v.push((p(kh, pg * 64 * 256), 64 * 256));
                    v.push((p(p(kh, self.kv_ctx * 256), pg * 64 * 16), 64 * 16));
                } else {
                    v.push((p(kh, pg * 64 * 512), 64 * 512));
                }
                if self.kv.vq8 {
                    v.push((p(vh, pg * 64 * 256), 64 * 256));
                    v.push((p(p(vh, self.kv_ctx * 256), pg * 64 * 16), 64 * 16));
                } else {
                    v.push((p(vh, pg * 64 * 512), 64 * 512));
                }
            }
            if self.qsa {
                v.push((p(p(b.idxp.ptr, l * self.kv_ctx / 4 * 256), pg * 16 * 256), 16 * 256));
            }
        }
        v
    }
    pub fn copy_page_buf(&self, h: &Hip, pg: u32, buf: *mut c_void, save: bool) -> Result<()> {
        let mut off = 0usize;
        for (dp, len) in self.page_regions(pg) {
            if save { h.d2d_async(p(buf, off), dp, len)?; } else { h.d2d_async(dp, p(buf, off), len)?; }
            off += len;
        }
        h.stream_sync()
    }
    pub fn kv_regions_with_tail(&self, full_pages: &[u32], tail_buf: Option<*mut c_void>) -> Vec<(*mut c_void, usize)> {
        let mut v = vec![];
        if self.paged.is_none() { return v; }
        let b = &self.b;
        let (hk, hv) = (self.kv.hsk(self.kv_ctx), self.kv.hsv(self.kv_ctx));
        let runs = crate::kvpool::KvPool::coalesce_runs(full_pages);
        let mut tail_off = 0usize;
        let mut push_sub = |base: *mut c_void, per_page: usize| {
            for &(sp, np) in &runs {
                v.push((p(base, sp as usize * per_page), np as usize * per_page));
            }
            if let Some(tb) = tail_buf {
                v.push((p(tb, tail_off), per_page));
                tail_off += per_page;
            }
        };
        for l in 0..self.n_attn {
            for kv in 0..self.hp.n_head_kv {
                let kh = p(b.kc.ptr, (l * self.hp.n_head_kv + kv) * hk);
                let vh = p(b.vc.ptr, (l * self.hp.n_head_kv + kv) * hv);
                if self.kv.kq8 {
                    push_sub(kh, 64 * 256);
                    push_sub(p(kh, self.kv_ctx * 256), 64 * 16);
                } else {
                    push_sub(kh, 64 * 512);
                }
                if self.kv.vq8 {
                    push_sub(vh, 64 * 256);
                    push_sub(p(vh, self.kv_ctx * 256), 64 * 16);
                } else {
                    push_sub(vh, 64 * 512);
                }
            }
            if self.qsa {
                push_sub(p(b.idxp.ptr, l * self.kv_ctx / 4 * 256), 16 * 256);
            }
        }
        v
    }
    pub fn paged_stats(&self) -> Option<crate::kvpool::KvPoolStats> {
        self.paged.as_ref().map(|pg| pg.stats())
    }
    pub fn slot_page_counts(&self, slot: usize) -> (usize, usize) {
        self.paged.as_ref().map(|pg| pg.slot_page_counts(slot)).unwrap_or((0, 0))
    }
    pub fn slot_pages_snapshot(&self, slot: usize) -> Vec<u32> {
        self.paged.as_ref().map(|pg| pg.pool.borrow().slot_pages(slot).to_vec()).unwrap_or_default()
    }
    pub fn has_prefix(&self, tokens: &[i32]) -> bool {
        self.paged.as_ref().map(|pg| pg.has_prefix(tokens)).unwrap_or(false)
    }
    pub fn lookup_prefix(&self, tokens: &[i32]) -> Option<Vec<u32>> {
        self.paged.as_ref().and_then(|pg| pg.lookup_prefix(tokens))
    }
    pub fn register_full_pages(&self, slot: usize, tokens: &[i32]) {
        if let Some(pg) = &self.paged { pg.register_full_pages(slot, tokens); }
    }
    pub fn match_prefix(&self, h: &Hip, slot: usize, tokens: &[i32]) -> Result<usize> {
        match &self.paged { Some(pg) => pg.match_prefix(h, slot, tokens), None => Ok(0) }
    }
    pub fn available_pages(&self) -> usize {
        self.paged.as_ref().map(|pg| pg.available_pages()).unwrap_or(0)
    }
    pub fn slot_reclaimable_pages(&self, slot: usize) -> usize {
        self.paged.as_ref().map(|pg| pg.slot_reclaimable_pages(slot)).unwrap_or(0)
    }
    pub fn total_pages(&self) -> usize {
        self.paged.as_ref().map(|pg| pg.total_pages()).unwrap_or(0)
    }
    pub fn set_token(&self, h: &Hip, t: i32) -> Result<()> { h.sync()?; h.h2d(&self.b.tok, &t.to_le_bytes()) }
    pub fn set_pos(&self, h: &Hip, pos: usize) -> Result<()> {
        self.ensure_pages(h, 0, (pos + 1).min(self.ctx))?;
        h.sync()?;
        h.h2d(&self.b.pos, &(pos as i32).to_le_bytes())
    }
    pub fn read_i32(&self, h: &Hip, which: &str) -> Result<i32> {
        let mut v = [0u8; 4];
        h.d2h(&mut v, if which == "pos" { &self.b.pos } else { &self.b.tok })?;
        Ok(i32::from_le_bytes(v))
    }
    /// the token written by the last decode step's tail (host-mapped copy; valid after a stream synchronisation)
    pub fn host_tok(&self) -> i32 { unsafe { *(self.b.htok.ptr as *const i32) } }
    pub fn logits(&self, h: &Hip) -> Result<Vec<f32>> {
        let mut v = vec![0u8; self.vocab() * 4];
        h.d2h(&mut v, &self.b.logits)?;
        Ok(v.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect())
    }

    fn block(&self, h: &Hip, i: usize) -> Result<*mut c_void> {
        if let Some(b) = &self.blocks[i] { return Ok(b.ptr); }
        let st = self.staging.as_ref().context("block not resident")?;
        if self.staged.get() != i {
            h.sync()?;
            for &(dst, ti, so, len) in &self.plans[i].copies { h.h2d_ptr(p(st.ptr, dst), &self.g.bytes(&self.g.tensors[ti])[so..so + len])?; }
            for (dst, v) in &self.plans[i].host { h.h2d_ptr(p(st.ptr, *dst), v)?; }
            self.staged.set(i);
        }
        Ok(st.ptr)
    }
    /// device guard flags (kernels/q4.hip q4_tok): error if any guard fired since the model was built
    pub fn check_err(&self, h: &Hip, at: &str) -> Result<()> {
        h.sync()?;
        let mut v = [0u8; 4];
        h.d2h(&mut v, &self.b.err)?;
        let e = u32::from_le_bytes(v);
        if e != 0 { bail!("device guard fired ({at}): flags {e:#x} (bit 0: token id outside the vocabulary, clamped to 0)"); }
        Ok(())
    }
    /// plan / block index of layer il (the MTP block, il = n_layer, is plans[n_layer + 2])
    fn lblock(&self, il: usize) -> usize { if il == self.hp.n_layer() { il + 2 } else { il } }
    fn run(&self, h: &Hip, k: &Kernel, grid: (u32, u32, u32), block: u32, a: &mut Args) -> Result<()> {
        self.launches.set(self.launches.get() + 1);
        h.run(k, grid, block, a)
    }
    #[allow(clippy::too_many_arguments)]
    fn gemv(&self, h: &Hip, base: *mut c_void, m: &Mat, xq: *mut c_void, xd: *mut c_void, y: *mut c_void) -> Result<()> {
        self.launches.set(self.launches.get() + 1);
        let q = m.q.unwrap();
        let ga = GemvArgs { w: p(base, m.off), k: m.k, nrows: m.nrows, expert_stride: 0, ids: null(), nslots: 1, x_stride: 0 };
        self.ks.gemv_raw(h, q, QKernels::default_cfg(q, m.k), &ga, xq, xd, y)
    }
    fn gemv_f32(&self, h: &Hip, base: *mut c_void, m: &Mat, x: *mut c_void, y: *mut c_void) -> Result<()> {
        self.launches.set(self.launches.get() + 1);
        let ga = GemvArgs { w: p(base, m.off), k: m.k, nrows: m.nrows, expert_stride: 0, ids: null(), nslots: 1, x_stride: 0 };
        self.ks.gemv_f32x_raw(h, m.q.unwrap(), &ga, x, y)
    }
    #[allow(clippy::too_many_arguments)]
    fn moe_shared(&self, h: &Hip, base: *mut c_void, m: &Mat, xq: *mut c_void, xd: *mut c_void, y: *mut c_void, xs: usize,
                  ms: &Mat, xqs: *mut c_void, xds: *mut c_void, ys: *mut c_void) -> Result<()> {
        let ga = GemvArgs { w: p(base, m.off), k: m.k, nrows: m.nrows, expert_stride: m.estride, ids: self.b.ids.ptr, nslots: 8, x_stride: xs };
        let n = self.ks.gemv_moe_shared(h, m.q.unwrap(), &ga, xq, xd, y, 0, ms.q.unwrap(), p(base, ms.off), ms.k, ms.nrows, xqs, xds, ys, 1, ms.k, ms.nrows)?;
        self.launches.set(self.launches.get() + n);
        Ok(())
    }

    /// hc_combine of the pending block output (na rows of b.y, weights wts, scatter weights from li; na = 0: none) +
    /// grouped norm of R with the norm at base+norm -> b.xnf / xnq / xnd
    #[allow(clippy::too_many_arguments)]
    fn hc_norm(&self, h: &Hip, r: *mut c_void, na: i32, wts: *mut c_void, li: *mut c_void, nw: *mut c_void) -> Result<()> {
        let b = &self.b;
        self.run(h, &self.k.hc_norm, (HC as u32, 1, 1), 256, &mut Args::new().ptr(r).buf(&b.y).ptr(wts).i32(na).ptr(li).ptr(nw)
            .buf(&b.xnf).buf(&b.xnq).buf(&b.xnd).i64(fb(self.eps)))
    }
    /// the rest of a mixer after hc_norm: down(+inject) GEMV -> li, silu -> up GEMV -> sigmoid-gated stream mean -> b.mf/mq/md
    fn mix_rest(&self, h: &Hip, base: *mut c_void, mx: &Mixer, li: &DevBuf) -> Result<()> {
        let b = &self.b;
        {
            let _o = prof::op(|| wop("hc_down", &mx.down).lt("hc"));
            self.gemv(h, base, &mx.down, b.xnq.ptr, b.xnd.ptr, li.ptr)?;
        }
        let _o = prof::op(|| Op::new("hc_lo").lt("hc"));
        self.run(h, &self.k.hc_lo, (1, 1, 1), 256, &mut Args::new().buf(li).buf(&b.lq).buf(&b.ld).buf(&b.lf))?;
        let _o = prof::op(|| wop("hc_up", &mx.up).lt("hc"));
        self.gemv(h, base, &mx.up, b.lq.ptr, b.ld.ptr, b.gate.ptr)?;
        let _o = prof::op(|| Op::new("hc_mix").lt("hc"));
        self.run(h, &self.k.hc_mix, (1, 1, 1), 256, &mut Args::new().buf(&b.xnf).buf(&b.gate).buf(&b.mf).buf(&b.mq).buf(&b.md))
    }

    /// XTX_Q4_HCFUSE: 0 = q4_hc_pre, q4_hc_down, q4_up_mix as three launches; 1 = q4_hc_pre_down + q4_up_mix; 2 (default) =
    /// q4_mixer, one launch with two grid barriers; 3 (default) = q4_mixer + the router as its fourth phase (FFN mixers)
    fn hcfuse(mx: &Mixer) -> u8 {
        static B: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
        let l = *B.get_or_init(|| std::env::var("XTX_Q4_HCFUSE").ok().and_then(|v| v.parse().ok()).unwrap_or(3));
        if mx.down.nrows.div_ceil(4) < HD / 128 { return 0; }
        if l >= 2 && mx.down.nrows > 512 { 1 } else { l.min(3) }
    }
    fn fusable(mx: &Mixer) -> bool {
        mx.down.q == Some(QType::Q8_0) && mx.up.q == Some(QType::Q8_0) && mx.down.k == HD && mx.up.k == 256 && mx.up.nrows == HD
    }
    /// a whole mixer: hc_combine of the pending output (na rows of b.y, weights wts, scatter weights from li_prev) + grouped
    /// norm + down(+inject) -> li, then lo / up / sigmoid-gated mean -> b.mf / mq / md. Fused: 2 launches, else 5.
    #[allow(clippy::too_many_arguments)]
    fn mixer(&self, h: &Hip, base: *mut c_void, mx: &Mixer, li: &DevBuf, r: *mut c_void, na: i32, wts: *mut c_void, li_prev: *mut c_void, rt: Option<&Layer>) -> Result<bool> {
        // the fused kernels are Q8_0-only (trunk); the MTP block's Q4_K mixers take the 5-launch sequence
        if !self.fuse || !Self::fusable(mx) {
            {
                let _o = prof::op(|| Op::new("hc_norm").lt("hc"));
                self.hc_norm(h, r, na, wts, li_prev, p(base, mx.norm))?;
            }
            self.mix_rest(h, base, mx, li)?;
            return Ok(false);
        }
        let b = &self.b;
        let lvl = Self::hcfuse(mx);
        if lvl >= 2 {
            // level 3: the FFN mixer also runs the router (rt = the layer); the caller skips its router launch
            let rtl = rt.filter(|ly| lvl >= 3 && router_fusable(&ly.router));
            let (wr, cnt) = match rtl { Some(ly) => (p(base, ly.router.off), b.cnt.ptr), None => (null(), null()) };
            let _o = prof::op(|| wop("hc_mixer", &mx.down).lt("hc"));
            self.run(h, &self.k.mixer, (64, 1, 1), 256, &mut Args::new().ptr(p(base, mx.down.off)).i32(mx.down.nrows as i32).ptr(r).buf(&b.y)
                .ptr(p(b.y.ptr, sz(8 * D))).i32(0).ptr(wts).i32(na).ptr(li_prev).ptr(p(base, mx.norm)).buf(&b.xnq).buf(&b.xnd).buf(&b.part)
                .i64(fb(self.eps)).buf(li).ptr(p(base, mx.up.off)).buf(&b.mf).buf(&b.mq).buf(&b.md).buf(&b.bar).buf(&b.err)
                .ptr(wr).buf(&b.router).buf(&b.ids).buf(&b.wts).ptr(cnt))?;
            return Ok(rtl.is_some());
        }
        if lvl == 1 {
            let _o = prof::op(|| wop("hc_pre_down", &mx.down).lt("hc"));
            let g = mx.down.nrows.div_ceil(4) as u32;
            self.run(h, &self.k.hc_pre_down, (g, 1, 1), 128, &mut Args::new().ptr(p(base, mx.down.off)).i32(mx.down.nrows as i32).ptr(r).buf(&b.y)
                .ptr(p(b.y.ptr, sz(8 * D))).i32(0).ptr(wts).i32(na).ptr(li_prev).ptr(p(base, mx.norm)).buf(&b.xnq).buf(&b.xnd).buf(&b.part)
                .i64(fb(self.eps)).buf(li).buf(&b.bar).buf(&b.err))?;
        } else {
            self.hc_pre(h, r, na, wts, li_prev, p(base, mx.norm))?;
            let _o = prof::op(|| wop("hc_down", &mx.down).lt("hc"));
            let g = mx.down.nrows.div_ceil(4) as u32;
            self.run(h, &self.k.hc_down, (g, 1, 1), 128, &mut Args::new().ptr(p(base, mx.down.off)).i32(mx.down.nrows as i32).buf(&b.xnq)
                .buf(&b.xnd).buf(&b.part).i64(fb(self.eps)).buf(li))?;
        }
        let _o = prof::op(|| wop("hc_up", &mx.up).lt("hc"));
        self.run(h, &self.k.up_mix, ((D / 32) as u32, 1, 1), 256, &mut Args::new().buf(li).ptr(p(base, mx.up.off)).ptr(r).ptr(p(base, mx.norm))
            .buf(&b.part).i64(fb(self.eps)).buf(&b.mf).buf(&b.mq).buf(&b.md))?;
        Ok(false)
    }

    /// the decode attention reads the layer caches through the selection list (no gather launch): f16 KV only
    fn selatt_direct(&self) -> bool { selatt_dec() }

    /// QSA for the token at `pos` of attention layer ly (K / V of the token already stored): indexer projections, raw /
    /// pooled indexer keys + roped query, pool scores, top-k selection -> b.sel, gather of the selected groups -> b.ks / b.vs
    #[allow(clippy::too_many_arguments)]
    fn qsa_select(&self, h: &Hip, base: *mut c_void, ly: &Layer, pos: *mut c_void, theta_scale: f32, kcl: *mut c_void, vcl: *mut c_void,
                  mf: *mut c_void, pre: bool) -> Result<()> {
        let b = &self.b;
        let (ctx, kvl) = (self.kv_ctx, ly.kv_idx);
        let (raw, pool) = (p(b.idxr.ptr, kvl * IDXR_RING * 256), p(b.idxp.ptr, kvl * ctx / 4 * 256));
        // pre: the indexer projection and idx_prep already ran (q4_attn_idx_prep, fused with attn_prep)
        if !pre {
            {
                let _o = prof::op(|| wop("idx_proj", &ly.idx).lt("qsa"));
                self.gemv_f32(h, base, &ly.idx, mf, b.iproj.ptr)?;
            }
            let _o = prof::op(|| Op::new("idx_prep").lt("qsa"));
            if let Some(pg) = &self.paged {
                self.run(h, &pg.k.q4_idx_prep, (1, 1, 1), 512, &mut Args::new().buf(&b.iproj).ptr(p(base, ly.ikn)).ptr(p(base, ly.iqn)).ptr(raw).ptr(pool)
                    .ptr(pos).buf(&b.qidx).i64(fb(self.eps)).i64(fb(theta_scale)).i32(self.hp.n_rot as i32).ptr(pg.bt_slot_ptr(0)))?;
            } else {
                self.run(h, &self.k.idx_prep, (1, 1, 1), 512, &mut Args::new().buf(&b.iproj).ptr(p(base, ly.ikn)).ptr(p(base, ly.iqn)).ptr(raw).ptr(pool)
                    .ptr(pos).buf(&b.qidx).i64(fb(self.eps)).i64(fb(theta_scale)).i32(self.hp.n_rot as i32))?;
            }
        }
        // short context: the indexer caches are maintained, the selection (every pool + the tail) is the whole prefix
        if self.qsa_short.get() { return Ok(()); }
        let topk = self.hp.idx_top_k / self.hp.kpool;
        if scsel_on() {
            let _o = prof::op(|| Op::new("idx_scsel").lt("qsa").bytes(256 * 64));
            if let Some(pg) = &self.paged {
                self.run(h, &pg.k.q4v_idx_scsel[0], (scsel_g(), 1, 1), 1024, &mut Args::new().ptr(pool).buf(&b.qidx).ptr(pos).buf(&b.scores).i32(0).i32(topk as i32)
                    .buf(&b.sel).i32(0).buf(&b.gh).ptr(p(b.gh.ptr, SCSEL_CNT)).buf(&b.err).ptr(pg.bt_slot_ptr(0)))?;
            } else {
                self.run(h, &self.k.scsel[0], (scsel_g(), 1, 1), 1024, &mut Args::new().ptr(pool).buf(&b.qidx).ptr(pos).buf(&b.scores).i32(0).i32(topk as i32)
                    .buf(&b.sel).i32(0).buf(&b.gh).ptr(p(b.gh.ptr, SCSEL_CNT)).buf(&b.err))?;
            }
        } else {
            let _o = prof::op(|| Op::new("idx_score").lt("qsa").bytes(256 * 64));
            if let Some(pg) = &self.paged {
                self.run(h, &pg.k.q4v_idx_score_bn[0], (q4spec::vscore_g(), 1, 1), 256, &mut Args::new().ptr(pool).buf(&b.qidx).ptr(pos).buf(&b.scores)
                    .i32(0).i32(1).ptr(pg.bt_slot_ptr(0)))?;
            } else if q4spec::vscore_enabled() {
                self.run(h, &self.k.idx_score_b1, (q4spec::vscore_g(), 1, 1), 256, &mut Args::new().ptr(pool).buf(&b.qidx).ptr(pos).buf(&b.scores).i32(0).i32(1))?;
            } else {
                self.run(h, &self.k.idx_score, ((ctx / 4).div_ceil(8) as u32, 1, 1), 256, &mut Args::new().ptr(pool).buf(&b.qidx).ptr(pos).buf(&b.scores))?;
            }
            let _o = prof::op(|| Op::new("idx_select").lt("qsa"));
            if let Some(pg) = &self.paged {
                self.run(h, &pg.k.q4_idx_select3, (1, 1, 1), 1024, &mut Args::new().buf(&b.scores).ptr(pos).i32(topk as i32)
                    .buf(&b.sel).ptr(pg.bt_slot_ptr(0)))?;
            } else {
                self.run(h, &self.k.idx_select, (1, 1, 1), 1024, &mut Args::new().buf(&b.scores).ptr(pos).i32(topk as i32).buf(&b.sel))?;
            }
        }
        if self.selatt_direct() { return Ok(()); }
        let _o = prof::op(|| Op::new("kv_gather").lt("qsa"));
        self.run(h, &self.k.kv_gather, ((topk + 1) as u32, 2, 1), 64, &mut Args::new().ptr(kcl).ptr(vcl).i64(self.kv.hsk(ctx) as i64)
            .i64(self.kv.hsv(ctx) as i64).buf(&b.sel).buf(&b.ks).buf(&b.vs).i64(self.kv.hsk(QSA_SCR) as i64).i64(self.kv.hsv(QSA_SCR) as i64))
    }

    /// attention of one token after its K / V are stored (decode, and per token in the MTP verify): QSA selection (or the
    /// cache itself), split attention, merge with the output gate -> of / oq / od (mf: the token's mixed input, q16: its
    /// roped query, proj: its q / gate projection row)
    #[allow(clippy::too_many_arguments)]
    fn attn_tok(&self, h: &Hip, base: *mut c_void, ly: &Layer, pos: *mut c_void, theta_scale: f32, kcl: *mut c_void, vcl: *mut c_void,
                mf: *mut c_void, q16: *mut c_void, proj: *mut c_void, of: *mut c_void, oq: *mut c_void, od: *mut c_void, pre: bool) -> Result<()> {
        let b = &self.b;
        let per_key = (self.hp.n_head_kv * (self.kv.hsk(1) + self.kv.hsv(1))) as u64;
        // QSA: indexer, top-k pools + tail -> compact K / V scratch; the decode attention runs over the scratch with the
        // selection's last cell as its position (dense attention: the cache itself, the token position)
        // short-context fast path: the same keys in the same order (the scratch would be a prefix copy of the cache),
        // the same split count as the scratch, the token position = the selection's last cell: bit-identical
        let (akc, avc, actx, apos, ansplit) = if self.qsa {
            self.qsa_select(h, base, ly, pos, theta_scale, kcl, vcl, mf, pre)?;
            if self.qsa_short.get() { (kcl, vcl, self.kv_ctx, pos, qsa_nsp()) } else { (b.ks.ptr, b.vs.ptr, QSA_SCR, p(b.sel.ptr, 4), qsa_nsp()) }
        } else { (kcl, vcl, self.kv_ctx, pos, self.nsplit) };
        let _o = prof::op(|| Op::new("attn").kv(per_key, 1, crate::model::ATT_FPK, apos));
        self.launches.set(self.launches.get() + 1);
        if self.qsa && !self.qsa_short.get() && self.selatt_direct() {
            self.pk.fdxs_sel(h, self.kv, q16, kcl, vcl, self.kv.hsk(self.kv_ctx), self.kv.hsv(self.kv_ctx), self.kv_ctx, 1, apos, 0, b.sel.ptr, 0, ansplit, b.po.ptr, b.pml.ptr,
                             att_pf(base, &ly.wo, ansplit))?;
        } else {
            self.fdq_pf_paged(h, q16, akc, avc, actx, 1, apos, ansplit, b.po.ptr, b.pml.ptr, att_pf(base, &ly.wo, ansplit))?;
        }
        let _o = prof::op(|| Op::new("attn_merge"));
        self.run(h, &self.pk.merge, (16, 1, 1), 256, &mut Args::new().buf(&b.po).buf(&b.pml).i32(ansplit as i32).i32(1).ptr(apos)
            .ptr(proj).i32(0).ptr(of).ptr(null()).ptr(oq).ptr(od).i32(self.kv.vrot as i32))
    }

    /// combine of the pending output into R (na rows of b.y; na = 0: none) + q8 of R * norm + per-wave sums of squares
    fn hc_pre(&self, h: &Hip, r: *mut c_void, na: i32, wts: *mut c_void, li_prev: *mut c_void, nw: *mut c_void) -> Result<()> {
        let b = &self.b;
        let _o = prof::op(|| Op::new("hc_pre").lt("hc"));
        self.run(h, &self.k.hc_pre, ((HD / 256) as u32, 1, 1), 256, &mut Args::new().ptr(r).buf(&b.y).ptr(p(b.y.ptr, sz(8 * D))).i32(0).ptr(wts).i32(na).ptr(li_prev).ptr(nw)
            .buf(&b.xnq).buf(&b.xnd).buf(&b.part))
    }

    /// PLE rows (16 x 72 bytes at `rows`: host-mapped or device) -> e, [key | value] projection, the PLE block on R
    fn ple_block(&self, h: &Hip, base: *mut c_void, pl: &Ple, r: *mut c_void, pos: *mut c_void, rows: *mut c_void, dbg: bool) -> Result<()> {
        let b = &self.b;
        let _o = prof::op(|| Op::new("ple_deq").lt("ple"));
        self.run(h, &self.k.ple_deq, (1, 1, 1), 64, &mut Args::new().ptr(rows).buf(&b.e))?;
        let _o = prof::op(|| wop("ple_kv", &pl.kv).lt("ple"));
        self.gemv_f32(h, base, &pl.kv, b.e.ptr, b.pkv.ptr)?;
        self.ple_core(h, base, pl, r, pos, b.pkv.ptr, dbg)
    }
    /// ple_deq of one token's PLE row into the f32 embedding vector `e` (D floats)
    fn ple_deq_to(&self, h: &Hip, rows: *mut c_void, e: *mut c_void) -> Result<()> {
        let _o = prof::op(|| Op::new("ple_deq").lt("ple"));
        self.run(h, &self.k.ple_deq, (1, 1, 1), 64, &mut Args::new().ptr(rows).ptr(e))
    }
    /// the PLE block proper, with the token's projection pkv (HD + D floats) already computed
    fn ple_core(&self, h: &Hip, base: *mut c_void, pl: &Ple, r: *mut c_void, pos: *mut c_void, pkv: *mut c_void, dbg: bool) -> Result<()> {
        let b = &self.b;
        let _o = prof::op(|| Op::new("ple_block").lt("ple"));
        self.run(h, &self.k.ple_block, (HC as u32, 1, 1), 256, &mut Args::new().ptr(r).ptr(pkv).ptr(p(base, pl.nk)).ptr(p(base, pl.nq))
            .ptr(p(base, pl.nc)).ptr(p(base, pl.cw)).buf(&b.pring).ptr(pos).i64(fb(self.eps)).ptr(if dbg { b.pdbg.ptr } else { null() }))
    }

    /// one trunk layer for the token whose residual is at r (position at pos). On entry b.y / `pend` hold the previous
    /// layer's MoE output (na = 9) not yet combined into R (pend = None: R is complete, e.g. after the embedding).
    /// Leaves its own MoE output pending in b.y (combined by the next layer's / the head's hc_norm with b.li_f).
    #[allow(clippy::too_many_arguments)]
    fn layer(&self, h: &Hip, il: usize, r: *mut c_void, pos: *mut c_void, prev: Option<usize>, rows: *mut c_void, ple_dbg: bool, d: &mut dyn FnMut(String, *mut c_void, usize) -> Result<()>) -> Result<()> {
        let (b, ly) = (&self.b, &self.layers[il]);
        let base = self.block(h, self.lblock(il))?;
        let _l = prof::layer(il as i32, if ly.attn { "attn" } else { "gdn" });
        let na = if prev.is_some() { 9 } else { 0 };
        // PLE (before the attention mixer): complete R first, then the PLE block, then the mixer norm alone
        if let Some(pl) = &ly.ple {
            if self.fuse { self.hc_pre(h, r, na, b.wts.ptr, b.li_f.ptr, p(base, ly.mix_a.norm))?; } else {
                let _o = prof::op(|| Op::new("hc_combine").lt("hc"));
                self.hc_norm(h, r, na, b.wts.ptr, b.li_f.ptr, p(base, ly.mix_a.norm))?;
            }
            if let Some(pl) = prev { d(format!("l_last-{pl}"), r, HD)?; }
            self.ple_block(h, base, pl, r, pos, rows, ple_dbg)?;
            d("ple_embd".into(), b.e.ptr, D)?;
            d(format!("ple_gate-{il}"), b.pdbg.ptr, 4)?;
            d(format!("ple_gated_value-{il}"), p(b.pdbg.ptr, 16), HD)?;
            d(format!("ple_conv_out-{il}"), p(b.pdbg.ptr, 16 + HD * 4), HD)?;
            d(format!("ple_out-{il}"), r, HD)?;
            self.mixer(h, base, &ly.mix_a, &b.li_a, r, 0, null(), null(), None)?;
        } else {
            self.mixer(h, base, &ly.mix_a, &b.li_a, r, na, b.wts.ptr, b.li_f.ptr, None)?;
            if let Some(pl) = prev { d(format!("l_last-{pl}"), r, HD)?; }
        }
        d(format!("hc_mixed_attn-{il}"), b.mf.ptr, D)?;
        if ly.attn {
            let _o = prof::op(|| wop("attn_qkv", &ly.qkv));
            self.gemv(h, base, &ly.qkv, b.mq.ptr, b.md.ptr, b.proj.ptr)?;
            let kvl = ly.kv_idx;
            let (kcl, vcl) = (p(b.kc.ptr, kvl * self.hp.n_head_kv * self.kv.hsk(self.kv_ctx)), p(b.vc.ptr, kvl * self.hp.n_head_kv * self.kv.hsv(self.kv_ctx)));
            let theta_scale = (self.hp.rope_base as f32).powf(-2.0 / self.hp.n_rot as f32);
            let fused = self.qsa && qsafuse_on() && !self.kv.vq4;
            if fused {
                // indexer projection, then attn_prep + idx_prep in one launch (independent buffers: bit-identical)
                {
                    let _o = prof::op(|| wop("idx_proj", &ly.idx).lt("qsa"));
                    self.gemv_f32(h, base, &ly.idx, b.mf.ptr, b.iproj.ptr)?;
                }
                let (raw, pool) = (p(b.idxr.ptr, ly.kv_idx * IDXR_RING * 256), p(b.idxp.ptr, ly.kv_idx * self.kv_ctx / 4 * 256));
                let _o = prof::op(|| Op::new("attn_prep"));
                self.launches.set(self.launches.get() + 1);
                if let Some(pg) = &self.paged {
                    self.run(h, &pg.k.q4_attn_idx_prep, (19, 1, 1), 512, &mut Args::new().buf(&b.proj).i32(9216).ptr(p(base, ly.qn)).ptr(p(base, ly.kn)).ptr(kcl).ptr(vcl)
                        .ptr(pos).buf(&b.q16).i64(fb(1.0 / (self.hp.head_dim as f32).sqrt())).i64(fb(self.eps)).i64(fb(theta_scale)).i32(self.hp.n_rot as i32)
                        .i64(self.kv.hsk(self.kv_ctx) as i64).i64(self.kv.hsv(self.kv_ctx) as i64).buf(&b.iproj).ptr(p(base, ly.ikn)).ptr(p(base, ly.iqn)).ptr(raw).ptr(pool)
                        .ptr(pos).buf(&b.qidx)
                        .i32(self.kv_ctx as i32).i32(self.kv.kq8 as i32).i32(self.kv.vq8 as i32).i32(self.kv.krot as i32).i32(self.kv.vrot as i32).ptr(pg.bt_slot_ptr(0)))?;
                } else {
                    self.run(h, &self.k.attn_idx_prep, (19, 1, 1), 512, &mut Args::new().buf(&b.proj).i32(9216).ptr(p(base, ly.qn)).ptr(p(base, ly.kn)).ptr(kcl).ptr(vcl)
                        .ptr(pos).buf(&b.q16).i64(fb(1.0 / (self.hp.head_dim as f32).sqrt())).i64(fb(self.eps)).i64(fb(theta_scale)).i32(self.hp.n_rot as i32)
                        .i64(self.kv.hsk(self.kv_ctx) as i64).i64(self.kv.hsv(self.kv_ctx) as i64).buf(&b.iproj).ptr(p(base, ly.ikn)).ptr(p(base, ly.iqn)).ptr(raw).ptr(pool)
                        .ptr(pos).buf(&b.qidx)
                        .i32(self.kv_ctx as i32).i32(self.kv.kq8 as i32).i32(self.kv.vq8 as i32).i32(self.kv.krot as i32).i32(self.kv.vrot as i32))?;
                }
            } else {
                let _o = prof::op(|| Op::new("attn_prep"));
                self.launches.set(self.launches.get() + 1);
                self.attn_prep(h, b.proj.ptr, 9216, p(base, ly.qn), p(base, ly.kn), kcl, vcl, pos, 1, b.q16.ptr,
                               1.0 / (self.hp.head_dim as f32).sqrt(), theta_scale)?;
            }
            self.attn_tok(h, base, ly, pos, theta_scale, kcl, vcl, b.mf.ptr, b.q16.ptr, b.proj.ptr, b.of.ptr, b.oq.ptr, b.od.ptr, fused)?;
            let _o = prof::op(|| wop("attn_out", &ly.wo));
            self.gemv(h, base, &ly.wo, b.oq.ptr, b.od.ptr, b.y.ptr)?;
            d(format!("attn_output-{il}"), b.y.ptr, D)?;
        } else {
            let _o = prof::op(|| wop("gdn_qkvz", &ly.qkvz));
            self.gemv(h, base, &ly.qkvz, b.mq.ptr, b.md.ptr, b.proj.ptr)?;
            let gi = ly.gdn_idx;
            let mut gdn_out_done = false;
            if self.fuse && ly.ab.q == Some(QType::Q8_0) && ly.ab.k == D && ly.ab.nrows == 64 {
                let npf = gdnpf();
                let (pfp, pf16) = if npf > 0 { pf_range(base, &ly.ssm_out) } else { (null(), 0) };
                let mut args = Args::new().buf(&b.proj).ptr(p(base, ly.ab.off)).buf(&b.mq).buf(&b.md)
                    .ptr(p(base, ly.convw)).ptr(p(base, ly.dt)).ptr(p(base, ly.ssm_a)).ptr(p(base, ly.ssm_norm))
                    .ptr(p(b.conv.ptr, gi * sz(RING * 8192))).ptr(p(b.state.ptr, gi * sz(self.gstride))).buf(&b.zero).i64(GSTATE as i64).ptr(pos)
                    .ptr(null()).buf(&b.oq).buf(&b.od).i64(fb(self.eps)).ptr(pfp).i64(pf16);
                if gdnout_ok(&ly.ssm_out) {
                    // GDN scan + ssm_out GEMV in one launch (bit-identical)
                    let _o = prof::op(|| { let o = wop("gdn_out", &ly.ssm_out); o.bytes(o.bytes + GDN_STATE_BYTES + wbytes(&ly.ab)) });
                    self.run(h, &self.k.gdn_abo, (32 + npf, 1, 1), 1024, &mut args.ptr(p(base, ly.ssm_out.off)).buf(&b.y).i32(ly.ssm_out.k as i32)
                        .i32(ly.ssm_out.nrows as i32).ptr(p(b.gh.ptr, GDNO_CNT)).buf(&b.err))?;
                    gdn_out_done = true;
                } else {
                    let _o = prof::op(|| Op::new("gdn").bytes(GDN_STATE_BYTES + wbytes(&ly.ab)));
                    self.run(h, &self.k.gdn_ab, (32 + npf, 1, 1), 1024, &mut args)?;
                }
            } else {
                let _o = prof::op(|| wop("gdn_ab", &ly.ab));
                self.gemv(h, base, &ly.ab, b.mq.ptr, b.md.ptr, b.ab.ptr)?;
                let _o = prof::op(|| Op::new("gdn").bytes(GDN_STATE_BYTES));
                self.run(h, &self.k.gdn, (32, 1, 1), 1024, &mut Args::new().buf(&b.proj).buf(&b.ab).ptr(p(base, ly.convw)).ptr(p(base, ly.dt))
                    .ptr(p(base, ly.ssm_a)).ptr(p(base, ly.ssm_norm)).ptr(p(b.conv.ptr, gi * sz(RING * 8192))).ptr(p(b.state.ptr, gi * sz(self.gstride)))
                    .buf(&b.zero).i64(GSTATE as i64).ptr(pos).i32(1).ptr(null()).buf(&b.oq).buf(&b.od).ptr(null()).i64(fb(self.eps)).i32(1))?;
            }
            if !gdn_out_done {
                let _o = prof::op(|| wop("gdn_out", &ly.ssm_out));
                self.gemv(h, base, &ly.ssm_out, b.oq.ptr, b.od.ptr, b.y.ptr)?;
            }
            d(format!("linear_attn_out-{il}"), b.y.ptr, D)?;
        }
        // FFN mixer: combine the token-mixer output (scatter weights of the attention mixer), norm, mix
        let routed = self.mixer(h, base, &ly.mix_f, &b.li_f, r, 1, null(), b.li_a.ptr, Some(ly))?;
        d(format!("hc_attn_res-{il}"), r, HD)?;
        d(format!("hc_mixed-{il}"), b.mf.ptr, D)?;
        // MoE: router (+ shared gate) on the f32 mixed input, routing, gate/up (+ swiglu), down; combined later
        if routed {
        } else if self.fuse && router_fusable(&ly.router) {
            let _o = prof::op(|| wop("router", &ly.router).lt("moe"));
            self.run(h, &self.k.router, (257usize.div_ceil(4) as u32, 1, 1), 128, &mut Args::new().ptr(p(base, ly.router.off)).buf(&b.mf)
                .buf(&b.router).buf(&b.ids).buf(&b.wts).buf(&b.cnt))?;
        } else {
            let _o = prof::op(|| wop("router", &ly.router).lt("moe"));
            self.gemv_f32(h, base, &ly.router, b.mf.ptr, b.router.ptr)?;
            let _o = prof::op(|| Op::new("moe_route").lt("moe"));
            self.run(h, &self.k.route, (1, 1, 1), 32, &mut Args::new().buf(&b.router).buf(&b.ids).buf(&b.wts))?;
        }
        let _o = prof::op(|| eop("moe_gate_up", &ly.gu, b.ids.ptr, &ly.gu_sh));
        let ga = GemvArgs { w: p(base, ly.gu.off), k: ly.gu.k, nrows: ly.gu.nrows, expert_stride: ly.gu.estride, ids: b.ids.ptr, nslots: 8, x_stride: 0 };
        let ms = &ly.gu_sh;
        let fused = self.ks.gemv_moe_shared_act(h, ly.gu.q.unwrap(), &ga, b.mq.ptr, b.md.ptr, b.gu.ptr, 0, ms.q.unwrap(), p(base, ms.off), ms.k,
            ms.nrows, b.mq.ptr, b.md.ptr, b.gus.ptr, 1, ms.k, ms.nrows, b.aq.ptr, b.ad.ptr, p(b.aq.ptr, 8 * 512), p(b.ad.ptr, 8 * 16 * 4),
            p(b.amx.ptr, AMX_CNT_ACT))?;
        if let Some(n) = fused { self.launches.set(self.launches.get() + n); } else {
            self.moe_shared(h, base, &ly.gu, b.mq.ptr, b.md.ptr, b.gu.ptr, 0, &ly.gu_sh, b.mq.ptr, b.md.ptr, b.gus.ptr)?;
            let _o = prof::op(|| Op::new("moe_act").lt("moe"));
            self.run(h, &self.k.act, (9, 2, 1), 256, &mut Args::new().buf(&b.gu).buf(&b.gus).buf(&b.aq).buf(&b.ad).ptr(null()))?;
        }
        let _o = prof::op(|| eop("moe_down", &ly.down, b.ids.ptr, &ly.down_sh));
        self.moe_shared(h, base, &ly.down, b.aq.ptr, b.ad.ptr, b.y.ptr, 512, &ly.down_sh, p(b.aq.ptr, 8 * 512), p(b.ad.ptr, 8 * 16 * 4),
                        p(b.y.ptr, 8 * D * 4))?;
        d(format!("ffn_moe_rows-{il}"), b.y.ptr, 9 * D)?;
        d(format!("ffn_wts-{il}"), b.wts.ptr, 9)?;
        Ok(())
    }

    /// final mixer (combines the last layer's pending MoE output) + LM head -> b.logits
    fn head(&self, h: &Hip, r: *mut c_void, pend: bool, d: &mut dyn FnMut(String, *mut c_void, usize) -> Result<()>) -> Result<()> {
        let b = &self.b;
        let nl = self.hp.n_layer();
        let base = self.block(h, nl)?;
        let _ph = prof::phase("lm-head");
        self.mixer(h, base, &self.head_mix, &b.li_a, r, if pend { 9 } else { 0 }, b.wts.ptr, b.li_f.ptr, None)?;
        if let Some(&last) = self.run_layers.last() { d(format!("l_last-{last}"), r, HD)?; }
        d("result_norm".into(), b.mf.ptr, D)?;
        let _o = prof::op(|| wop("lm_head", &self.head).lt("head"));
        let _nr = crate::model::NtRole::new(&self.ks.ntrole, "head");
        self.gemv(h, base, &self.head, b.mq.ptr, b.md.ptr, b.logits.ptr)
    }

    /// argmax of the logits -> b.tok, b.pos += 1, copy of the token to host-mapped memory
    fn sample(&self, h: &Hip) -> Result<()> {
        let b = &self.b;
        let _o = prof::op(|| Op::new("argmax").lt("head"));
        let n = self.vocab();
        let g = n.div_ceil(1024).clamp(1, 256) as u32;
        if copyfold_on() {
            return self.run(h, &self.k.argmax_mb_h, (g, 1, 1), 256, &mut Args::new().buf(&b.logits).i32(n as i32).buf(&b.tok).buf(&b.pos)
                .buf(&b.amx).ptr(p(b.amx.ptr, AMX_CNT_ARGMAX)).ptr(null()).ptr(null()).buf(&b.htok));
        }
        self.run(h, &self.k.argmax_mb, (g, 1, 1), 256, &mut Args::new().buf(&b.logits).i32(n as i32).buf(&b.tok).buf(&b.pos)
            .buf(&b.amx).ptr(p(b.amx.ptr, AMX_CNT_ARGMAX)).ptr(null()).ptr(null()))?;
        self.run(h, &self.k.copy_i32, (1, 1, 1), 32, &mut Args::new().buf(&b.tok).buf(&b.htok))
    }

    /// decode step part: 0 = everything, 1 = embedding + the layers before the PLE layer, 2 = the PLE layer onwards
    /// (PLE on: the host writes the token's rows into b.hrows between part 1 and part 2). Token from b.tok, position
    /// b.pos; ends with argmax -> b.tok, pos += 1.
    pub fn step_part(&self, h: &Hip, part: u32, mut dump: Dump) -> Result<()> {
        let b = &self.b;
        let has_dump = dump.is_some();
        let mut d = |name: String, ptr: *mut c_void, n: usize| -> Result<()> { if let Some(f) = dump.as_mut() { f(&name, ptr, n) } else { Ok(()) } };
        let split = if self.ple.is_some() { self.run_layers.iter().position(|&l| l >= self.ple_layer).unwrap_or(self.run_layers.len()) } else { self.run_layers.len() };
        let _ph = prof::phase("decode");
        if part != 2 {
            prof::seg(h, if part == 0 { "decode step" } else { "decode step A" });
            let base = self.block(h, self.hp.n_layer() + 1)?;
            let _o = prof::op(|| Op::new("embed"));
            self.run(h, &self.k.embed, (1, 1, 1), 64, &mut Args::new().ptr(p(base, self.embd.off)).buf(&b.tok).buf(&b.r).i32(self.hp.n_vocab as i32).buf(&b.err))?;
            d("hc_init".into(), b.r.ptr, HD)?;
        } else { prof::seg(h, "decode step B"); }
        // Opt Q4-5 (opt-in, XTX_Q4_IC=1): the Qwen3.6 Infinity Cache policy (XTX_IC groups, default "w,..."): the layer
        // weights stream non-temporally (no IC allocation), the LM head keeps the default policy; same values
        let _nt = crate::model::NtOn::new(&self.ks.nt);
        let _nr = q4_ic().then(|| crate::model::NtRole::new(&self.ks.ntrole, "w"));
        let range = match part { 1 => 0..split, 2 => split..self.run_layers.len(), _ => 0..self.run_layers.len() };
        for ri in range {
            let il = self.run_layers[ri];
            self.layer(h, il, b.r.ptr, b.pos.ptr, if ri > 0 { Some(self.run_layers[ri - 1]) } else { None }, b.hrows.ptr, has_dump, &mut d)?;
        }
        if part != 1 {
            self.head(h, b.r.ptr, !self.run_layers.is_empty(), &mut d)?;
            self.sample(h)?;
        }
        Ok(())
    }
    pub fn step(&self, h: &Hip, dump: Dump) -> Result<()> { self.step_part(h, 0, dump) }

    /// Layer-major prefill of `toks` at the current position (b.pos): every layer runs the per-token kernels over the
    /// ubatch (bit-identical to token-by-token decode), then the head on the last token (logits_all: on every token,
    /// passed to `on_logits(i, logits)`), argmax -> b.tok, pos = pos0 + n. PLE rows are gathered on the host for the
    /// whole ubatch. dump: per-token checkpoints, called once per (name, token).
    pub fn prefill(&self, h: &Hip, hist: &[i32], toks: &[i32], dump: Option<&mut dyn FnMut(&str, usize, *mut c_void, usize) -> Result<()>>,
                   on_logits: Option<&mut dyn FnMut(usize, &[f32]) -> Result<()>>) -> Result<()> {
        if self.pb.as_ref().map(|pb| pb.x.is_some()).unwrap_or(false) { return self.prefill_b(h, hist, toks, dump, on_logits); }
        self.prefill_layer(h, hist, toks, dump, on_logits)
    }
    /// the phase-2 layer-major prefill (decode kernels per token, bit-identical to decode steps; XTX_Q4_PREFILL=layer)
    pub fn prefill_layer(&self, h: &Hip, hist: &[i32], toks: &[i32], mut dump: Option<&mut dyn FnMut(&str, usize, *mut c_void, usize) -> Result<()>>,
                   mut on_logits: Option<&mut dyn FnMut(usize, &[f32]) -> Result<()>>) -> Result<()> {
        let pb = self.pb.as_ref().context("model built without prefill buffers (ub = 0)")?;
        if toks.is_empty() { bail!("empty prompt"); }
        if self.mtp.is_some() { bail!("--mtp needs the batched prefill (not XTX_Q4_PREFILL=layer)"); }
        let b = &self.b;
        let mut pos0 = self.pos(h)?;
        if pos0 + toks.len() > self.ctx { bail!("prompt of {} tokens at position {pos0} exceeds ctx {}", toks.len(), self.ctx); }
        let _ph = prof::phase("prefill");
        let mut seq: Vec<i32> = hist.to_vec();
        let nl = self.hp.n_layer();
        let mut done = 0;
        for chunk in toks.chunks(pb.n) {
            let u = chunk.len();
            if prof::seg_on() { prof::seg(h, &format!("prefill ub {} d{}", u, prof::depth_bucket(pos0))); }
            self.ensure_pages(h, 0, pos0 + u)?;
            h.sync()?;
            h.h2d(&pb.tok, &chunk.iter().flat_map(|t| t.to_le_bytes()).collect::<Vec<u8>>())?;
            h.h2d(&pb.pos, &(0..u).flat_map(|i| ((pos0 + i) as i32).to_le_bytes()).collect::<Vec<u8>>())?;
            let start = seq.len();
            seq.extend_from_slice(chunk);
            if let Some(gt) = &self.ple {
                let t0 = std::time::Instant::now();
                let mut rows = vec![0u8; u * 16 * PLE_ROW];
                for i in 0..u { gt.gather(&self.hp, &seq[..start + i + 1], &mut rows[i * 16 * PLE_ROW..(i + 1) * 16 * PLE_ROW])?; }
                prof::host_ms("ple_gather_prefill", t0.elapsed().as_secs_f64() * 1e3);
                h.h2d(&pb.rows, &rows)?;
            }
            let rt = |i: usize| p(pb.r.ptr, i * sz(HD));
            {
                let base = self.block(h, nl + 1)?;
                let _o = prof::op(|| Op::new("embed").tok(u));
                for i in 0..u {
                    self.run(h, &self.k.embed, (1, 1, 1), 64, &mut Args::new().ptr(p(base, self.embd.off)).ptr(p(pb.tok.ptr, i * 4)).ptr(rt(i)).i32(self.hp.n_vocab as i32).buf(&b.err))?;
                }
                if let Some(f) = dump.as_mut() { for i in 0..u { f("hc_init", done + i, rt(i), HD)?; } }
            }
            // the pending MoE output of each token lives in b.y only between two layers of the same token, so the
            // layer-major order keeps it per token: y / wts / li_f saved and restored around each token's layer call
            let ysz = 9 * D * 4 + 9 * 4 + 264 * 4;
            let ysave = h.alloc(u * ysz)?;
            for (ri, &il) in self.run_layers.iter().enumerate() {
                for i in 0..u {
                    self.qsa_short.set(self.qsa && pos0 + i <= QSA_SHORT_MAX && !no_short());
                    if ri > 0 { self.restore_pending(h, p(ysave.ptr, i * ysz))?; }
                    let ple_dbg = dump.is_some();
                    let mut dd = |name: String, ptr: *mut c_void, n: usize| -> Result<()> { if let Some(f) = dump.as_mut() { f(&name, done + i, ptr, n) } else { Ok(()) } };
                    self.layer(h, il, rt(i), p(pb.pos.ptr, i * 4), if ri > 0 { Some(self.run_layers[ri - 1]) } else { None }, p(pb.rows.ptr, i * 16 * PLE_ROW), ple_dbg, &mut dd)?;
                    self.save_pending(h, p(ysave.ptr, i * ysz))?;
                }
            }
            // head: last token always (decode continues from it); every token if logits are wanted
            let pend = !self.run_layers.is_empty();
            for i in 0..u {
                let last = done + i + 1 == toks.len();
                if !last && ((on_logits.is_none() && dump.is_none()) || done + i < self.logits_from.get()) { continue; }
                if pend { self.restore_pending(h, p(ysave.ptr, i * ysz))?; }
                let mut dd = |name: String, ptr: *mut c_void, n: usize| -> Result<()> { if let Some(f) = dump.as_mut() { f(&name, done + i, ptr, n) } else { Ok(()) } };
                self.head(h, rt(i), pend, &mut dd)?;
                if let Some(f) = on_logits.as_mut() { h.sync()?; f(done + i, &self.logits(h)?)?; }
                if last {
                    // decode continues from the last token's state; b.r = its residual (for dumps / debugging)
                    h.sync()?;
                    h.d2d_raw(b.r.ptr, rt(i), sz(HD))?;
                    h.h2d(&b.pos, &((pos0 + i) as i32).to_le_bytes())?;
                    self.sample(h)?;
                }
            }
            h.sync()?;
            h.free(ysave)?;
            pos0 += u;
            done += u;
        }
        Ok(())
    }

    /// Batched (GEMM) prefill of `toks` at the current position, chunked by the ubatch size (docs/QWEN4.md Q5): per
    /// layer the hyper-connection mixers (down(+inject) GEMM with the 260 rows run as 384, silu, up GEMM, sigmoid mix),
    /// the PLE block, GDN (GEMM projections + the shared conv / scan kernels, sigmoid gate) or attention (GEMM
    /// projections, flash prefill attention; QSA beyond the short context: batched indexer scores, per-token top-k pool
    /// bitmasks, the flash kernel with the exact per-token pool mask), MoE (router, grouped expert GEMMs). The head runs
    /// with the decode kernels on the tokens that need logits. Same interface as `prefill`.
    pub fn prefill_b(&self, h: &Hip, hist: &[i32], toks: &[i32], dump: Option<&mut dyn FnMut(&str, usize, *mut c_void, usize) -> Result<()>>,
                     on_logits: Option<&mut dyn FnMut(usize, &[f32]) -> Result<()>>) -> Result<()> {
        let pos0 = self.pos(h)?;
        self.prefill_b_slot(h, 0, pos0, hist, toks, true, dump, on_logits)?;
        Ok(())
    }
    /// Slot-targeted batched (GEMM) prefill of `toks` starting at logical `pos0` into KV/state slot `slot`.
    #[allow(clippy::too_many_arguments)]
    pub fn prefill_b_slot(&self, h: &Hip, slot: usize, mut pos0: usize, hist: &[i32], toks: &[i32], want_last_logits: bool,
                          mut dump: Option<&mut dyn FnMut(&str, usize, *mut c_void, usize) -> Result<()>>,
                          mut on_logits: Option<&mut dyn FnMut(usize, &[f32]) -> Result<()>>) -> Result<Option<i32>> {
        if slot >= self.max_slots { bail!("prefill_b_slot: slot {slot} >= {}", self.max_slots); }
        let pb = self.pb.as_ref().context("model built without prefill buffers (ub = 0)")?;
        let x = pb.x.as_ref().context("batched prefill buffers missing")?;
        if toks.is_empty() { bail!("empty prompt"); }
        let b = &self.b;
        if pos0 + toks.len() > self.ctx { bail!("prompt of {} tokens at position {pos0} exceeds ctx {}", toks.len(), self.ctx); }
        let _ph = prof::phase("prefill");
        let mut seq: Vec<i32> = hist.to_vec();
        let nl = self.hp.n_layer();
        let pk = &self.pk;
        let theta_scale = (self.hp.rope_base as f32).powf(-2.0 / self.hp.n_rot as f32);
        let mut done = 0;
        let ple_pf = self.ple.is_some() && crate::q4ple::ple_pf_on();
        let chunks: Vec<&[i32]> = toks.chunks(pb.n).collect();
        // PLE rows of the next chunk are gathered on the host while the GPU runs the current one
        let gather_into = |seq: &[i32], start: usize, n: usize, dst: &mut [u8]| -> Result<()> {
            if let Some(gt) = &self.ple {
                let t0 = std::time::Instant::now();
                gt.gather_many_fast(&self.hp, seq, start, n, dst)?;
                prof::host_ms("ple_gather_prefill", t0.elapsed().as_secs_f64() * 1e3);
            }
            Ok(())
        };
        let gather = |seq: &[i32], start: usize, n: usize| -> Result<Vec<u8>> {
            let mut rows = vec![0u8; n * 16 * PLE_ROW];
            gather_into(seq, start, n, &mut rows)?;
            Ok(rows)
        };
        let np_ple = self.hp.ple_ngram.saturating_sub(1);
        let mut next_rows: Option<Vec<u8>> = None;
        let mut next_pinned = false;
        let mut pinned_used = [false; 2];
        for (ci, chunk) in chunks.iter().enumerate() {
            let u = chunk.len();
            if prof::seg_on() { prof::seg(h, &format!("prefill ub {} d{}", u, prof::depth_bucket(pos0))); }
            self.ensure_pages(h, slot, pos0 + u)?;
            let start = seq.len();
            seq.extend_from_slice(chunk);
            let ple_slot = ci & 1;
            let use_pinned_ple = ple_pf && pb.hrows.is_some();
            if !use_pinned_ple {
                let rows = match next_rows.take() { Some(r) => r, None => gather(&seq, start, u)? };
                h.sync()?;
                h.h2d(&pb.tok, &chunk.iter().flat_map(|t| t.to_le_bytes()).collect::<Vec<u8>>())?;
                h.h2d(&pb.pos, &(0..u).flat_map(|i| ((pos0 + i) as i32).to_le_bytes()).collect::<Vec<u8>>())?;
                if self.ple.is_some() { h.h2d(&pb.rows, &rows)?; }
            } else {
                h.sync()?;
                h.h2d(&pb.tok, &chunk.iter().flat_map(|t| t.to_le_bytes()).collect::<Vec<u8>>())?;
                h.h2d(&pb.pos, &(0..u).flat_map(|i| ((pos0 + i) as i32).to_le_bytes()).collect::<Vec<u8>>())?;
            }
            let has_dump = dump.is_some();
            let mut d = |name: &str, ptr: *mut c_void, n: usize| -> Result<()> {
                if let Some(f) = dump.as_mut() { h.sync()?; for i in 0..u { f(name, done + i, p(ptr, i * n * 4), n)?; } }
                Ok(())
            };
            let posp = pb.pos.ptr;
            let bm = if u >= 512 { 128 } else { 64 };
            let gemm = |base: *mut c_void, m: &Mat, nrows: usize, xin: *mut c_void, ldx: usize, y: *mut c_void, ldy: usize| -> Result<()> {
                self.launches.set(self.launches.get() + 1);
                pk.gemm(h, m.q.unwrap(), p(base, m.off), 0, m.k, nrows, xin, ldx, null(), y, ldy, u, null(), null(), 0, bm)
            };
            // XTX_Q4_Q8I8: site s of a Q8_0 weight on the int8 GEMM; q8x: quantise the f16 input (k columns, row stride ldx) into x.xq / x.xd;
            // gemm8: the int8 GEMM over x.xq / x.xd (sw: swiglu epilogue, y f16)
            let i8m = crate::prefill::q8i8_mask();
            let i8on = |s: u32, m: &Mat| -> bool { i8m & s != 0 && m.q == Some(QType::Q8_0) };
            let q8x = |xin: *mut c_void, ldx: usize, k: usize| -> Result<()> {
                self.launches.set(self.launches.get() + 1);
                let _o = prof::op(|| Op::new("q8x_quant").tok(u));
                pk.q8x_quant(h, xin, ldx, k, u, x.xq, x.xd)
            };
            let gemm8 = |base: *mut c_void, m: &Mat, nrows: usize, y: *mut c_void, ldy: usize, bmv: u32, sw: bool| -> Result<()> {
                self.launches.set(self.launches.get() + 1);
                pk.gemm_i8(h, p(base, m.off), m.k, nrows, x.xq, x.xd, y, ldy, u, bmv, sw)
            };
            // kind 0 router, 1 ple_kv, 2 idx_proj: scalar f32 GEMM, or (XTX_Q4_WMMAF) the bf16 WMMA GEMM
            let gemmf = |kind: usize, base: *mut c_void, m: &Mat, xin: *mut c_void, ldx: usize, y: *mut c_void, ldy: usize| -> Result<()> {
                self.launches.set(self.launches.get() + 1);
                match wmmaf_split(kind) {
                    Some(sp) if m.k % 64 == 0 => pk.gemmw(h, m.q.unwrap(), p(base, m.off), m.k, m.nrows, xin, ldx, y, ldy, u, sp),
                    _ => pk.gemmf(h, m.q.unwrap(), p(base, m.off), m.k, m.nrows, xin, ldx, y, ldy, u),
                }
            };
            // XTX_Q4_HCDEFER: every mode-1 mixer (the FFN mixer of a layer, on pb.r) is followed in the same chunk by a mode-9 hc_pre on pb.r
            // (next layer, PLE layer or head) before anything else reads R: that one applies the pending token-mixer add
            let defer = self.hcpf && !self.hcpf_fused && hcdefer_on();
            // XTX_Q4_F16EPI: f16 GEMM outputs for DRAM-bound consumers, per site only with the default consumer kernels (else f32).
            // f16g: hc gate -> q4b_mix4_h; f16y: MoE yd + shared ysh -> q4b_hc_pre4w_h (fixed for the chunk: the writer is one
            // layer's MoE, the consumer the next mode-9 hc_pre); f16p (per GDN layer below): qkvz -> gdn_pre_b_h / gdn_ring_b_h / q4b_gdn_out_h
            let fe = crate::prefill::f16epi_mask();
            let hc_f16 = crate::big4::hc_f16_on() && self.hcpf && !self.hcpf_fused && !defer && !hcpre_lds_on() && !mix4v_on() && !has_dump;
            let _dump_r = if !hc_f16 && pb.r.bytes < u * sz(HD) { Some(h.alloc(u * sz(HD))?) } else { None };
            let r_buf = _dump_r.as_ref().unwrap_or(&pb.r);
            let f16g = fe & crate::prefill::F16_GATE != 0 && self.hcpf && !self.hcpf_fused && !defer && !mix4v_on();
            let f16y = fe & crate::prefill::F16_MOE != 0 && self.hcpf && !defer && !hcpre_lds_on()
                && self.run_layers.iter().all(|&il| pk.has_h(self.layers[il].down.q, moebm(u)) && pk.has_h(self.layers[il].down_sh.q, bm));
            // combine of the pending block output (mode 0 none / 1 token mixer y / 9 MoE) + RMS -> scs (+ xn16 if nw given)
            let hc_pre_r = |r: *mut c_void, mode: i32, li_prev: *mut c_void, nw: *mut c_void, xn: bool| -> Result<()> {
                let _o = prof::op(|| Op::new("hc_pre").lt("hc").tok(u));
                // XTX_Q4_HCPF: mode 9 (MoE output) token-major; modes 0 / 1 are DRAM-bound either way and keep q4b_hc_pre
                let xnp = if xn { x.xn16 } else { null() };
                if hc_f16 && r == r_buf.ptr {
                    let (kp, gy, nt) = if self.hcpf && mode == 9 {
                        (if f16y { &self.b4.b_hc_pre4w_rh_h } else { &self.b4.b_hc_pre4w_rh }, 1, 1024)
                    } else { (&self.b4.b_hc_pre_rh, HC as u32, 256) };
                    return self.run(h, kp, (u as u32, gy, 1), nt, &mut Args::new().ptr(r).i32(mode).ptr(x.y).ptr(x.yd)
                        .ptr(x.pos_of).ptr(x.wts).ptr(x.ysh).ptr(li_prev).ptr(nw).ptr(x.scs).ptr(xnp).i64(fb(self.eps)));
                }
                // XTX_Q4_HCDEFER: a mode-1 hc_pre leaves R as is (q4b_hc_pre1n); the next hc_pre (always mode 9, same chunk) adds it first
                if defer && mode == 1 {
                    return self.run(h, &self.k.b_hc_pre1n, (u as u32, HC as u32, 1), 256, &mut Args::new().ptr(r).i32(mode).ptr(x.y)
                        .ptr(li_prev).ptr(nw).ptr(x.scs).ptr(xnp).i64(fb(self.eps)));
                }
                if self.hcpf && mode == 9 && (defer || hcpre_lds_on()) {
                    let kp = if hcpre_lds_on() { &self.k.b_hc_pre4o } else { &self.k.b_hc_pre4d };
                    let (ya1, li1) = if defer { (x.y, x.li_a) } else { (null(), null()) };
                    return self.run(h, kp, (u as u32, 1, 1), 1024, &mut Args::new().ptr(r).ptr(x.yd).ptr(x.pos_of).ptr(x.wts).ptr(x.ysh)
                        .ptr(li_prev).ptr(nw).ptr(x.scs).ptr(xnp).i64(fb(self.eps)).ptr(ya1).ptr(li1));
                }
                let (kp, gy, nt) = if self.hcpf && mode == 9 { (if f16y { &pk.hc_pre4w_h } else { &self.k.b_hc_pre4w }, 1, 1024) } else { (&self.k.b_hc_pre, HC as u32, 256) };
                self.run(h, kp, (u as u32, gy, 1), nt, &mut Args::new().ptr(r).i32(mode).ptr(x.y).ptr(x.yd)
                    .ptr(x.pos_of).ptr(x.wts).ptr(x.ysh).ptr(li_prev).ptr(nw).ptr(x.scs).ptr(xnp).i64(fb(self.eps)))
            };
            let hc_pre = |mode: i32, li_prev: *mut c_void, nw: *mut c_void, xn: bool| -> Result<()> { hc_pre_r(r_buf.ptr, mode, li_prev, nw, xn) };
            let mixer_r = |r: *mut c_void, base: *mut c_void, mx: &Mixer, li: *mut c_void, mode: i32, li_prev: *mut c_void| -> Result<()> {
                hc_pre_r(r, mode, li_prev, p(base, mx.norm), true)?;
                let nr = mx.down.nrows.div_ceil(128) * 128;
                if nr > 384 { bail!("mixer down rows {} > 384", mx.down.nrows); }
                let _o = prof::op(|| wop("hc_down", &mx.down).lt("hc").tok(u));
                if i8on(crate::prefill::I8_HC_DOWN, &mx.down) {
                    q8x(x.xn16, HD, mx.down.k)?;
                    gemm8(base, &mx.down, nr, li, 384, if self.hcpf { 64 } else { bm }, false)?;
                } else if self.hcpf {
                    // 64-row M tiles (2x the workgroups of BM 128 for this K 8192 x 384 GEMM; same per-output WMMA chain)
                    self.launches.set(self.launches.get() + 1);
                    pk.gemm(h, mx.down.q.unwrap(), p(base, mx.down.off), 0, mx.down.k, nr, x.xn16, HD, null(), li, 384, u, null(), null(), 0, 64)?;
                } else { gemm(base, &mx.down, nr, x.xn16, HD, li, 384)?; }
                let _o = prof::op(|| Op::new("hc_lo").lt("hc").tok(u));
                self.run(h, &self.k.b_lo, (u as u32, 1, 1), 256, &mut Args::new().ptr(li).ptr(x.lo16))?;
                if self.hcpf && self.hcpf_fused && mx.up.q == Some(QType::Q8_0) && mx.up.k == 256 && mx.up.nrows == HD {
                    // up GEMM + mix in one kernel, the gates stay in LDS (bit-identical to the two launches below)
                    let _o = prof::op(|| wop("hc_up", &mx.up).lt("hc").tok(u));
                    return self.run(h, &pk.q4_up_mix, (u.div_ceil(64) as u32, (D / 32) as u32, 1), 256, &mut Args::new().ptr(p(base, mx.up.off))
                        .ptr(x.lo16).ptr(r).ptr(x.scs).ptr(p(base, mx.norm)).ptr(x.mf).ptr(x.m16).i32(u as i32));
                }
                let _o = prof::op(|| wop("hc_up", &mx.up).lt("hc").tok(u));
                if f16g && pk.has_h(mx.up.q, bm) {
                    self.launches.set(self.launches.get() + 1);
                    pk.gemm_h(h, mx.up.q.unwrap(), p(base, mx.up.off), 0, mx.up.k, HD, x.lo16, 256, null(), x.gate, HD, u, null(), null(), 0, bm)?;
                    let _o = prof::op(|| Op::new("hc_mix").lt("hc").tok(u));
                    let km = if hc_f16 && r == r_buf.ptr { &self.b4.b_mix4_rh_h } else { &pk.mix4_h };
                    return self.run(h, km, (u as u32, 1, 1), 256, &mut Args::new().ptr(r).ptr(x.scs).ptr(p(base, mx.norm))
                        .ptr(x.gate).ptr(x.mf).ptr(x.m16));
                }
                gemm(base, &mx.up, HD, x.lo16, 256, x.gate, HD)?;
                let _o = prof::op(|| Op::new("hc_mix").lt("hc").tok(u));
                if hc_f16 && r == r_buf.ptr {
                    return self.run(h, &self.b4.b_mix4_rh, (u as u32, 1, 1), 256, &mut Args::new().ptr(r).ptr(x.scs).ptr(p(base, mx.norm))
                        .ptr(x.gate).ptr(x.mf).ptr(x.m16));
                }
                if self.hcpf && (defer || mix4v_on()) {
                    let (ya1, li1) = if defer && mode == 1 { (x.y, li_prev) } else { (null(), null()) };
                    return self.run(h, &self.k.b_mix4v, (u as u32, 1, 1), 256, &mut Args::new().ptr(r).ptr(x.scs).ptr(p(base, mx.norm))
                        .ptr(x.gate).ptr(x.mf).ptr(x.m16).ptr(ya1).ptr(li1));
                }
                let (km, gy) = if self.hcpf { (&self.k.b_mix4, 1) } else { (&self.k.b_mix, (D / 256) as u32) };
                self.run(h, km, (u as u32, gy, 1), 256, &mut Args::new().ptr(r).ptr(x.scs).ptr(p(base, mx.norm))
                    .ptr(x.gate).ptr(x.mf).ptr(x.m16))
            };
            let mixer = |base: *mut c_void, mx: &Mixer, li: *mut c_void, mode: i32, li_prev: *mut c_void| -> Result<()> { mixer_r(r_buf.ptr, base, mx, li, mode, li_prev) };
            {
                let base = self.block(h, nl + 1)?;
                let _o = prof::op(|| Op::new("embed").tok(u));
                let ke = if hc_f16 { &self.b4.b_embed_rh } else { &self.k.b_embed };
                self.run(h, ke, (u as u32, 1, 1), 64, &mut Args::new().ptr(p(base, self.embd.off)).buf(&pb.tok).buf(r_buf).i32(self.hp.n_vocab as i32).buf(&b.err))?;
                d("hc_init", r_buf.ptr, HD)?;
            }
            for (ri, &il) in self.run_layers.iter().enumerate() {
                let ly = &self.layers[il];
                let base = self.block(h, il)?;
                let _l = prof::layer(il as i32, if ly.attn { "attn" } else { "gdn" });
                let mut mode = if ri > 0 { 9 } else { 0 };
                if let Some(pl) = &ly.ple {
                    hc_pre(mode, x.li_f, p(base, ly.mix_a.norm), false)?;
                    if ri > 0 { d(&format!("l_last-{}", self.run_layers[ri - 1]), r_buf.ptr, HD)?; }
                    if use_pinned_ple {
                        let hr = &pb.hrows.as_ref().unwrap()[ple_slot];
                        let nbytes = u * 16 * PLE_ROW;
                        if !next_pinned {
                            // Chunk 0: gather PLE rows now while embed + layer 0 execute on the GPU
                            let dst = unsafe { std::slice::from_raw_parts_mut(hr.ptr as *mut u8, nbytes) };
                            gather_into(&seq, start, u, dst)?;
                        }
                        next_pinned = false;
                        h.h2d_async(pb.rows.ptr, hr.ptr, nbytes)?;
                        h.record(&pb.rows_ev[ple_slot])?;
                        pinned_used[ple_slot] = true;
                    }
                    let _o = prof::op(|| Op::new("ple_deq").lt("ple").tok(u));
                    self.run(h, &self.k.b_ple_deq, (u as u32, 1, 1), 64, &mut Args::new().buf(&pb.rows).ptr(x.e))?;
                    let _o = prof::op(|| wop("ple_kv", &pl.kv).lt("ple").tok(u));
                    gemmf(1, base, &pl.kv, x.e, D, x.pkv, HD + D)?;
                    let _o = prof::op(|| Op::new("ple_block").lt("ple").tok(u));
                    let kpa = if hc_f16 { &self.b4.b_ple_a_rh } else { &self.k.b_ple_a };
                    let kpc = if hc_f16 { &self.b4.b_ple_conv_rh } else { &self.k.b_ple_conv };
                    let s_pring = self.slot_pring(slot);
                    self.run(h, kpa, (u as u32, HC as u32, 1), 256, &mut Args::new().buf(r_buf).ptr(x.pkv).ptr(p(base, pl.nk))
                        .ptr(p(base, pl.nq)).ptr(p(base, pl.nc)).ptr(x.xs).i64(fb(self.eps)))?;
                    self.run(h, kpc, (u as u32, (HD / 256) as u32, 1), 256, &mut Args::new().buf(r_buf).ptr(x.xs).ptr(s_pring)
                        .ptr(p(base, pl.cw)).ptr(posp))?;
                    self.run(h, &self.k.b_ple_ring, ((HD / 256) as u32, 1, 1), 256, &mut Args::new().ptr(x.xs).ptr(s_pring).ptr(posp).i32(u as i32))?;
                    d(&format!("ple_out-{il}"), r_buf.ptr, HD)?;
                    mode = 0;
                    mixer(base, &ly.mix_a, x.li_a, 0, null())?;
                } else {
                    mixer(base, &ly.mix_a, x.li_a, mode, x.li_f)?;
                    if ri > 0 { d(&format!("l_last-{}", self.run_layers[ri - 1]), r_buf.ptr, HD)?; }
                }
                let _ = mode;
                d(&format!("hc_mixed_attn-{il}"), x.mf, D)?;
                if ly.attn {
                    let _o = prof::op(|| wop("attn_qkv", &ly.qkv).tok(u));
                    if i8on(crate::prefill::I8_QKV, &ly.qkv) {
                        q8x(x.m16, D, ly.qkv.k)?;
                        gemm8(base, &ly.qkv, ly.qkv.nrows, x.proj, ly.qkv.nrows, bm, false)?;
                    } else { gemm(base, &ly.qkv, ly.qkv.nrows, x.m16, D, x.proj, ly.qkv.nrows)?; }
                    let kvl = ly.kv_idx;
                    let (kcl, vcl) = (p(b.kc.ptr, kvl * self.hp.n_head_kv * self.kv.hsk(self.kv_ctx)), p(b.vc.ptr, kvl * self.hp.n_head_kv * self.kv.hsv(self.kv_ctx)));
                    let _o = prof::op(|| Op::new("attn_prep").tok(u));
                    self.launches.set(self.launches.get() + 1);
                    self.attn_prep_slot(h, x.proj, ly.qkv.nrows, p(base, ly.qn), p(base, ly.kn), kcl, vcl, posp, u, x.q16,
                                        1.0 / (self.hp.head_dim as f32).sqrt(), theta_scale, slot)?;
                    let mut masked = false;
                    let mut sel_att = false;
                    if self.qsa {
                        let (raw, pool) = (self.slot_idxr(slot, kvl), p(b.idxp.ptr, kvl * self.kv_ctx / 4 * 256));
                        let _o = prof::op(|| wop("idx_proj", &ly.idx).lt("qsa").tok(u));
                        gemmf(2, base, &ly.idx, x.mf, D, x.iproj, 640)?;
                        let _o = prof::op(|| Op::new("idx_prep").lt("qsa").tok(u));
                        if let Some(pg) = &self.paged {
                            self.run(h, &pg.k.q4b_idx_pool, (u as u32, 1, 1), 128, &mut Args::new().ptr(x.iproj).i32(640).ptr(p(base, ly.ikn)).ptr(raw).ptr(pool)
                                .ptr(posp).i64(fb(self.eps)).i64(fb(theta_scale)).i32(self.hp.n_rot as i32).ptr(pg.bt_slot_ptr(slot)))?;
                        } else {
                            self.run(h, &self.k.b_idx_pool, (u as u32, 1, 1), 128, &mut Args::new().ptr(x.iproj).i32(640).ptr(p(base, ly.ikn)).ptr(raw).ptr(pool)
                                .ptr(posp).i64(fb(self.eps)).i64(fb(theta_scale)).i32(self.hp.n_rot as i32))?;
                        }
                        self.run(h, &self.k.b_idx_raw, (u as u32, 1, 1), 512, &mut Args::new().ptr(x.iproj).i32(640).ptr(p(base, ly.iqn)).ptr(raw)
                            .ptr(posp).ptr(x.qidx).i64(fb(self.eps)).i64(fb(theta_scale)).i32(self.hp.n_rot as i32))?;
                        if (pos0 + u - 1 > QSA_SHORT_MAX || no_short()) && pos0 >= pfsel_min() {
                            sel_att = true;
                            const SELS: usize = 520;
                            let topk = self.hp.idx_top_k / self.hp.kpool;
                            let lds = self.ctx / 4;
                            let cap = (u * self.ctx / 32) / (SELS * 4);          // the sel rows live in the (unused) mask buffer
                            let sbx = x.sb.min(cap).max(1);
                            let mut t0 = 0;
                            while t0 < u {
                                let nt = (u - t0).min(sbx);
                                let npool = (pos0 + t0 + nt) >> 2;
                                if pos0 + t0 + nt - 1 > QSA_SHORT_MAX {
                                    self.b_idx_score_run_slot(h, slot, pool, x.qidx, t0, nt, npool, lds, x.scores)?;
                                }
                                {
                                    let _o = prof::op(|| Op::new("idx_select").lt("qsa").tok(nt));
                                    if let Some(pg) = &self.paged {
                                        self.run(h, &pg.k.q4b_idx_sel_list, (nt as u32, 1, 1), 1024, &mut Args::new().ptr(x.scores).i32(lds as i32).ptr(posp)
                                            .i32(t0 as i32).i32(topk as i32).ptr(x.mask).i32(SELS as i32).ptr(pg.bt_slot_ptr(slot)))?;
                                    } else {
                                        self.run(h, &self.k.b_idx_sel_list, (nt as u32, 1, 1), 1024, &mut Args::new().ptr(x.scores).i32(lds as i32).ptr(posp)
                                            .i32(t0 as i32).i32(topk as i32).ptr(x.mask).i32(SELS as i32))?;
                                    }
                                }
                                let selp = p(x.mask, 4);
                                let fused_k = if crate::big4::fdxfuse_on() && !self.kv.vq4 {
                                    match (self.kv.kq8, self.kv.vq8) {
                                        (false, false) => Some(&self.b4.b_fdxs_sel1_fused_hh),
                                        (false, true) => Some(&self.b4.b_fdxs_sel1_fused_hq),
                                        (true, true) => Some(&self.b4.b_fdxs_sel1_fused_qq),
                                        _ => None,
                                    }
                                } else { None };
                                if let Some(fk) = fused_k {
                                    let _o = prof::op(|| Op::new("attn").kv_sep(256 * 2 * (self.kv.hsk(1) + self.kv.hsv(1)) as u64, nt, crate::model::ATT_FPK, selp));
                                    self.run(h, fk, (nt as u32, 2, 1), 128, &mut Args::new()
                                        .ptr(p(x.q16, t0 * 16 * 256 * 2)).ptr(kcl).ptr(vcl)
                                        .i64(self.kv.hsk(self.kv_ctx) as i64).i64(self.kv.hsv(self.kv_ctx) as i64)
                                        .i32(self.kv_ctx as i32).i32(nt as i32).ptr(x.mask).i32(SELS as i32)
                                        .ptr(p(x.proj, t0 * ly.qkv.nrows * 4)).i32(ly.qkv.nrows as i32)
                                        .i32(self.kv.vrot as i32).ptr(p(x.o16, t0 * 4096 * 2)))?;
                                } else {
                                    let nsp = (u / nt).clamp(1, 8);
                                    {
                                        let _o = prof::op(|| Op::new("attn").kv_sep(256 * 2 * (self.kv.hsk(1) + self.kv.hsv(1)) as u64, nt, crate::model::ATT_FPK, selp));
                                        self.launches.set(self.launches.get() + 1);
                                        pk.fdxs_sel(h, self.kv, p(x.q16, t0 * 16 * 256 * 2), kcl, vcl, self.kv.hsk(self.kv_ctx), self.kv.hsv(self.kv_ctx), self.kv_ctx, nt, selp, SELS, x.mask, SELS, nsp,
                                                    x.po, x.pml, crate::prefill::PF_NONE)?;
                                    }
                                    let _o = prof::op(|| Op::new("attn_merge").tok(nt));
                                    self.run(h, &pk.merge_bs, (16, nt as u32, 1), 256, &mut Args::new().ptr(x.po).ptr(x.pml).i32(nsp as i32).ptr(selp).i32(SELS as i32)
                                        .ptr(p(x.proj, t0 * ly.qkv.nrows * 4)).i32(ly.qkv.nrows as i32).ptr(null()).ptr(p(x.o16, t0 * 4096 * 2)).ptr(null()).ptr(null()).i32(self.kv.vrot as i32))?;
                                }
                                t0 += nt;
                            }
                        } else if pos0 + u - 1 > QSA_SHORT_MAX || no_short() {
                            masked = true;
                            let topk = self.hp.idx_top_k / self.hp.kpool;
                            let nw = self.ctx / 128;
                            let lds = self.ctx / 4;
                            let mut t0 = 0;
                            while t0 < u {
                                let nt = (u - t0).min(x.sb);
                                let npool = (pos0 + t0 + nt) >> 2;
                                if pos0 + t0 + nt - 1 > QSA_SHORT_MAX {
                                    self.b_idx_score_run_slot(h, slot, pool, x.qidx, t0, nt, npool, lds, x.scores)?;
                                }
                                let _o = prof::op(|| Op::new("idx_select").lt("qsa").tok(nt));
                                self.run(h, &self.k.b_idx_select, (nt as u32, 1, 1), 1024, &mut Args::new().ptr(x.scores).i32(lds as i32).ptr(posp)
                                    .i32(t0 as i32).i32(topk as i32).ptr(x.mask).i32(nw as i32))?;
                                if std::env::var("XTX_Q4_MASKSTAT").is_ok() {
                                    // debug: kept 16-key tiles per token pair (the work of fattn_qsa) against the keys one token keeps (<= 2048 + tail)
                                    static CALL: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
                                    let c = CALL.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                                    if c % 40 == 7 {
                                        h.stream_sync()?;
                                        let mut buf = vec![0u8; nt * nw * 4];
                                        h.d2h_ptr(&mut buf, unsafe { (x.mask as *mut u32).add(t0 * nw) } as *mut c_void)?;
                                        let w = |r: usize, i: usize| u32::from_le_bytes(buf[(r * nw + i) * 4..(r * nw + i) * 4 + 4].try_into().unwrap());
                                        let (mut tiles, mut pools1, mut npair, mut union_pools) = (0usize, 0usize, 0usize, 0usize);
                                        let mut r = 0;
                                        while r + 1 < nt {
                                            let pos = pos0 + t0 + r; let np = (pos + 1) >> 2;
                                            let mut kept = vec![false; np + 1];
                                            for i in 0..nw { let (a, b) = (w(r, i), w(r + 1, i)); pools1 += (a.count_ones() + b.count_ones()) as usize; union_pools += (a | b).count_ones() as usize;
                                                for bit in 0..32 { if (a | b) >> bit & 1 != 0 && i * 32 + bit <= np { kept[i * 32 + bit] = true; } } }
                                            for g in np.saturating_sub(4)..=np { if g < kept.len() { kept[g] = true; } }
                                            tiles += kept.chunks(4).filter(|c| c.iter().any(|&b| b)).count();
                                            npair += 1; r += 2;
                                        }
                                        if npair > 0 { eprintln!("maskstat pos {} pairs {} tiles/pair {:.0} (keys {:.0}) pools/token {:.0} union/pair {:.0} waste x{:.2}", pos0 + t0, npair, tiles as f64 / npair as f64, 16.0 * tiles as f64 / npair as f64,
                                            pools1 as f64 / (2 * npair) as f64, union_pools as f64 / npair as f64, 16.0 * tiles as f64 / npair as f64 / 2051.0); }
                                    }
                                }
                                t0 += nt;
                            }
                        }
                    }
                    let _o = prof::op(|| Op::new("attn").kv((self.hp.n_head_kv * (self.kv.hsk(1) + self.kv.hsv(1))) as u64, u, crate::model::ATT_FPK, posp));
                    self.launches.set(self.launches.get() + 2);
                    if sel_att {
                    } else if masked {
                        self.fattn_qsa_paged_or_slot(h, slot, x.q16, kcl, vcl, u, posp, x.po, x.pml, x.mask, self.ctx / 128)?;
                    } else {
                        self.fattn_paged_or_slot(h, slot, x.q16, kcl, vcl, u, posp, 1, x.po, x.pml)?;
                    }
                    if !sel_att {
                    let _o = prof::op(|| Op::new("attn_merge").tok(u));
                    self.run(h, &pk.merge, (16, u as u32, 1), 256, &mut Args::new().ptr(x.po).ptr(x.pml).i32(1).i32(u as i32).ptr(posp)
                        .ptr(x.proj).i32(ly.qkv.nrows as i32).ptr(null()).ptr(x.o16).ptr(null()).ptr(null()).i32(self.kv.vrot as i32))?;
                    }
                    let _o = prof::op(|| wop("attn_out", &ly.wo).tok(u));
                    if i8on(crate::prefill::I8_WO, &ly.wo) {
                        q8x(x.o16, ly.wo.k, ly.wo.k)?;
                        gemm8(base, &ly.wo, ly.wo.nrows, x.y, D, bm, false)?;
                    } else { gemm(base, &ly.wo, ly.wo.nrows, x.o16, ly.wo.k, x.y, D)?; }
                    d(&format!("attn_output-{il}"), x.y, D)?;
                } else {
                    let _o = prof::op(|| wop("gdn_qkvz", &ly.qkvz).tok(u));
                    let f16p = fe & crate::prefill::F16_GDN != 0 && !gdnpre8_on() && pk.has_h(ly.qkvz.q, bm);
                    if f16p {
                        self.launches.set(self.launches.get() + 1);
                        pk.gemm_h(h, ly.qkvz.q.unwrap(), p(base, ly.qkvz.off), 0, ly.qkvz.k, ly.qkvz.nrows, x.m16, D, null(), x.proj, 12288, u, null(), null(), 0, bm)?;
                    } else { gemm(base, &ly.qkvz, ly.qkvz.nrows, x.m16, D, x.proj, 12288)?; }
                    let _o = prof::op(|| wop("gdn_ab", &ly.ab).tok(u));
                    gemm(base, &ly.ab_pf, 128, x.m16, D, x.ab, 128)?;
                    let gi = ly.gdn_idx;
                    let ring = self.slot_conv(slot, gi);
                    let gdn_state = self.slot_state(slot, gi);
                    let _o = prof::op(|| Op::new("gdn_pre").tok(u));
                    // XTX_Q4_GDNPRE8: q4b_gdn_pre8 (f32); XTX_Q4_GDN_PRE8H: q4b_gdn_pre8_rh (balanced 8-tok/WG on f16 qkvz)
                    let use_pre8h = f16p && crate::big4::gdn_pre8h_on();
                    let (kg, gx, nth) = if use_pre8h { (&self.b4.b_gdn_pre8_rh, u.div_ceil(8) as u32, 1024) }
                        else if gdnpre8_on() { (&self.k.b_gdn_pre8, u.div_ceil(8) as u32, 1024) }
                        else { (if f16p { &pk.gpre_h } else { &pk.gpre }, u as u32, 640) };
                    let ga = Args::new().ptr(x.proj).i32(12288).ptr(ring).ptr(p(base, ly.convw))
                        .ptr(posp).ptr(x.ab).i32(128).ptr(p(base, ly.dt)).ptr(p(base, ly.ssm_a)).ptr(x.qn).ptr(x.kn).ptr(x.kq)
                        .ptr(x.v).ptr(x.eg).ptr(x.beta).i64(fb(self.eps));
                    self.run(h, kg, (gx, 1, 1), nth, &mut if use_pre8h || gdnpre8_on() { ga.i32(u as i32) } else { ga })?;
                    let _o = prof::op(|| Op::new("gdn_ring").tok(u));
                    self.run(h, if f16p { &pk.ring_h } else { &pk.ring }, (32, 1, 1), 256, &mut Args::new().ptr(x.proj).i32(12288).ptr(ring).ptr(posp).i32(u as i32))?;
                    let _o = prof::op(|| Op::new("gdn").bytes(GDN_STATE_BYTES).tok(u));
                    if u >= pk.gdn_chunk_min.max(32) && crate::big4::gdn_wy_on() {
                        // Reuse dead MoE scratch (x.mtp_x16 = bm, >= 49152*u bytes > nc*598016 bytes for all u >= 32)
                        let nc = u.div_ceil(32);
                        let wy_w = x.mtp_x16;
                        let wy_u = p(wy_w, nc * 32 * 4096 * 2);
                        let wy_m = p(wy_u, nc * 32 * 4096 * 2);
                        let wy_sc = p(wy_m, nc * 32 * 1024 * 2);
                        self.run(h, &self.b4.gdn_wy_prep, (nc as u32, 32, 1), 256, &mut Args::new().ptr(x.qn).ptr(x.kn).ptr(x.kq).ptr(x.v)
                            .ptr(x.eg).ptr(x.beta).i32(u as i32).ptr(wy_w).ptr(wy_u).ptr(wy_m).ptr(wy_sc))?;
                        self.run(h, &self.b4.gdn_scan_wy, (32, 4, 1), 256, &mut Args::new().ptr(x.qn).ptr(x.kn).ptr(wy_w).ptr(wy_u).ptr(wy_m)
                            .ptr(wy_sc).ptr(gdn_state).buf(&b.zero).i64(GSTATE as i64).i32(u as i32).ptr(x.o))?;
                    } else {
                        self.run(h, if u >= pk.gdn_chunk_min { &pk.gscan_c } else { &pk.gscan }, (32, 4, 1), 256, &mut Args::new().ptr(x.qn).ptr(x.kn).ptr(x.kq).ptr(x.v).ptr(x.eg)
                            .ptr(x.beta).ptr(gdn_state).buf(&b.zero).i64(GSTATE as i64).i32(u as i32).ptr(x.o))?;
                    }
                    let _o = prof::op(|| Op::new("gdn_norm").tok(u));
                    self.run(h, if f16p { &pk.gdn_out_h } else { &self.k.b_gdn_out }, ((u * 32).div_ceil(8) as u32, 1, 1), 256, &mut Args::new().ptr(x.o).ptr(x.proj).i32(12288)
                        .ptr(p(base, ly.ssm_norm)).ptr(x.o16).i64(fb(self.eps)).i32(u as i32))?;
                    let _o = prof::op(|| wop("gdn_out", &ly.ssm_out).tok(u));
                    if i8on(crate::prefill::I8_SSM_OUT, &ly.ssm_out) {
                        q8x(x.o16, ly.ssm_out.k, ly.ssm_out.k)?;
                        gemm8(base, &ly.ssm_out, ly.ssm_out.nrows, x.y, D, bm, false)?;
                    } else { gemm(base, &ly.ssm_out, ly.ssm_out.nrows, x.o16, ly.ssm_out.k, x.y, D)?; }
                    d(&format!("linear_attn_out-{il}"), x.y, D)?;
                }
                // FFN mixer (combines the token-mixer output with the attention mixer's scatter weights)
                mixer(base, &ly.mix_f, x.li_f, 1, x.li_a)?;
                d(&format!("hc_mixed-{il}"), x.mf, D)?;
                // MoE: router -> top-8 -> grouping -> grouped gate/up GEMM -> swiglu -> grouped down; shared expert dense
                let _o = prof::op(|| wop("router", &ly.router).lt("moe").tok(u));
                gemmf(0, base, &ly.router, x.mf, D, x.rl, 257)?;
                let _o = prof::op(|| Op::new("moe_route").lt("moe").tok(u));
                self.run(h, &pk.route, (u.div_ceil(8) as u32, 1, 1), 256, &mut Args::new().ptr(x.rl).i32(257).ptr(x.ids).ptr(x.wts).i32(u as i32))?;
                let np = (u * 8) as i32;
                let moe_pers = crate::big4::moe_persist_on() && swiglu_epi_on()
                    && self.b4.has_moe_persist(ly.gu.q, 2) && self.b4.has_moe_persist(ly.down.q, if f16y { 1 } else { 0 });
                self.run(h, &pk.count, ((u * 8).div_ceil(256) as u32, 1, 1), 256, &mut Args::new().ptr(x.ids).i32(np).ptr(x.counts))?;
                if moe_pers {
                    if crate::big4::moe_lpt_on() {
                        self.run(h, &self.b4.moe_scan_lpt, (1, 1, 1), 256, &mut Args::new().ptr(x.counts).ptr(x.cursor).ptr(x.tiles).ptr(x.ntiles).i32(crate::big4::moe_split_th()))?;
                    } else {
                        self.run(h, &self.b4.moe_scan_adapt, (1, 1, 1), 256, &mut Args::new().ptr(x.counts).ptr(x.cursor).ptr(x.tiles).ptr(x.ntiles))?;
                    }
                } else {
                    self.run(h, &pk.scan, (1, 1, 1), 256, &mut Args::new().ptr(x.counts).ptr(x.cursor).ptr(x.tiles).ptr(x.ntiles).i32(moebm(u) as i32))?;
                }
                self.run(h, &pk.scatter, ((u * 8).div_ceil(256) as u32, 1, 1), 256, &mut Args::new().ptr(x.ids).i32(np).ptr(x.cursor)
                    .ptr(x.sorted).ptr(x.pos_of))?;
                // grid bound of the grouped GEMMs: tiles <= rows / bm + 256 (one partial tile per expert); XTX_Q4_MOE_TIGHT=1 uses
                // the launch's bm (BM 128: 3/4 of the workgroups of the bm 64 bound, the others only read ntiles and exit)
                let max_tiles = (u * 8).div_ceil(if moe_tight() { moebm(u) as usize } else { 64 }) + 256;
                self.launches.set(self.launches.get() + 4);
                // profiler: experts with rows from the cursor (x.cursor: 256 ints), routed FLOPs of the u * 8 rows
                let _o = prof::op(|| Op::new("moe_gate_up").lt("moe").q(qname(&ly.gu)).cursor(ly.gu.estride as u64, x.cursor)
                    .flops(2.0 * (8 * u * ly.gu.nrows * ly.gu.k) as f64).tok(u));
                if swiglu_epi_on() {
                    // gate/up GEMMs with the swiglu epilogue: a16 / ash16 directly, no f32 gu / gsh, no swiglu_b launches
                    if moe_pers {
                        self.b4.run_moe_persist(h, ly.gu.q.unwrap(), p(base, ly.gu.off), ly.gu.estride, ly.gu.k, ly.gu.nrows,
                                                x.m16, D, x.sorted, x.a16, 512, x.tiles, x.ntiles, 2, 4)?;
                    } else {
                        pk.gemm_sw(h, ly.gu.q.unwrap(), p(base, ly.gu.off), ly.gu.estride, ly.gu.k, ly.gu.nrows, x.m16, D, x.sorted,
                                   x.a16, 512, u * 8, x.tiles, x.ntiles, max_tiles, moebm(u))?;
                    }
                    let _o = prof::op(|| wop("shexp_gate_up", &ly.gu_sh).lt("shexp").tok(u));
                    if i8on(crate::prefill::I8_SH_GU, &ly.gu_sh) {
                        q8x(x.m16, D, ly.gu_sh.k)?;
                        gemm8(base, &ly.gu_sh, ly.gu_sh.nrows, x.ash16, 512, bm, true)?;
                    } else {
                        self.launches.set(self.launches.get() + 1);
                        pk.gemm_sw(h, ly.gu_sh.q.unwrap(), p(base, ly.gu_sh.off), 0, ly.gu_sh.k, ly.gu_sh.nrows, x.m16, D, null(),
                                   x.ash16, 512, u, null(), null(), 0, bm)?;
                    }
                } else {
                    pk.gemm(h, ly.gu.q.unwrap(), p(base, ly.gu.off), ly.gu.estride, ly.gu.k, ly.gu.nrows, x.m16, D, x.sorted,
                            x.gu, 1024, u * 8, x.tiles, x.ntiles, max_tiles, moebm(u))?;
                    let _o = prof::op(|| wop("shexp_gate_up", &ly.gu_sh).lt("shexp").tok(u));
                    if i8on(crate::prefill::I8_SH_GU, &ly.gu_sh) {
                        q8x(x.m16, D, ly.gu_sh.k)?;
                        gemm8(base, &ly.gu_sh, ly.gu_sh.nrows, x.gsh, 1024, bm, false)?;
                    } else { gemm(base, &ly.gu_sh, ly.gu_sh.nrows, x.m16, D, x.gsh, 1024)?; }
                    let _o = prof::op(|| Op::new("moe_act").lt("moe").tok(u));
                    self.run(h, &pk.swiglu, ((u * 8) as u32, 2, 1), 256, &mut Args::new().ptr(x.gu).ptr(x.a16))?;
                    self.run(h, &pk.swiglu, (u as u32, 2, 1), 256, &mut Args::new().ptr(x.gsh).ptr(x.ash16))?;
                }
                let _o = prof::op(|| Op::new("moe_down").lt("moe").q(qname(&ly.down)).cursor(ly.down.estride as u64, x.cursor)
                    .flops(2.0 * (8 * u * ly.down.nrows * ly.down.k) as f64).tok(u));
                if moe_pers {
                    self.b4.run_moe_persist(h, ly.down.q.unwrap(), p(base, ly.down.off), ly.down.estride, ly.down.k, ly.down.nrows,
                                            x.a16, 512, null(), x.yd, D, x.tiles, x.ntiles, if f16y { 1 } else { 0 }, 8)?;
                } else if f16y {
                    pk.gemm_h(h, ly.down.q.unwrap(), p(base, ly.down.off), ly.down.estride, ly.down.k, ly.down.nrows, x.a16, 512, null(),
                              x.yd, D, u * 8, x.tiles, x.ntiles, max_tiles, moebm(u))?;
                } else {
                    pk.gemm(h, ly.down.q.unwrap(), p(base, ly.down.off), ly.down.estride, ly.down.k, ly.down.nrows, x.a16, 512, null(),
                            x.yd, D, u * 8, x.tiles, x.ntiles, max_tiles, moebm(u))?;
                }
                let _o = prof::op(|| wop("shexp_down", &ly.down_sh).lt("shexp").tok(u));
                if f16y {
                    // XTX_Q4_F16EPI bit 4 takes precedence over XTX_Q4_Q8I8 bit 16 (the int8 GEMM has no f16 output)
                    self.launches.set(self.launches.get() + 1);
                    pk.gemm_h(h, ly.down_sh.q.unwrap(), p(base, ly.down_sh.off), 0, ly.down_sh.k, ly.down_sh.nrows, x.ash16, 512, null(), x.ysh, D, u, null(), null(), 0, bm)?;
                } else if i8on(crate::prefill::I8_SH_DOWN, &ly.down_sh) {
                    q8x(x.ash16, 512, ly.down_sh.k)?;
                    gemm8(base, &ly.down_sh, ly.down_sh.nrows, x.ysh, D, bm, false)?;
                } else { gemm(base, &ly.down_sh, ly.down_sh.nrows, x.ash16, 512, x.ysh, D)?; }
            }
            // complete R (the last layer's MoE output); then the head on the tokens that need logits (decode kernels)
            let pend = !self.run_layers.is_empty();
            let hb = self.block(h, nl)?;
            if pend { hc_pre(9, x.li_f, p(hb, self.head_mix.norm), false)?; }
            if let Some(&last) = self.run_layers.last() { d(&format!("l_last-{last}"), r_buf.ptr, HD)?; }
            // overlap: gather the next chunk's PLE rows while the GPU works on this one
            if ci + 1 < chunks.len() && self.ple.is_some() {
                let nxt = chunks[ci + 1];
                let tail = &seq[seq.len().saturating_sub(np_ple)..];
                let mut s2 = Vec::with_capacity(tail.len() + nxt.len());
                s2.extend_from_slice(tail);
                s2.extend_from_slice(nxt);
                if use_pinned_ple {
                    let nslot = (ci + 1) & 1;
                    if pinned_used[nslot] { h.event_sync(&pb.rows_ev[nslot])?; }
                    let hr = &pb.hrows.as_ref().unwrap()[nslot];
                    let dst = unsafe { std::slice::from_raw_parts_mut(hr.ptr as *mut u8, nxt.len() * 16 * PLE_ROW) };
                    gather_into(&s2, tail.len(), nxt.len(), dst)?;
                    next_pinned = true;
                } else {
                    next_rows = Some(gather(&s2, tail.len(), nxt.len())?);
                }
            }
            for i in 0..u {
                let lastt = done + i + 1 == toks.len();
                if lastt {
                    if !want_last_logits && on_logits.is_none() && dump.is_none() { continue; }
                } else if (on_logits.is_none() && dump.is_none()) || done + i < self.logits_from.get() {
                    continue;
                }
                if hc_f16 {
                    self.run(h, &self.b4.b_h2f, ((HD / 2048) as u32, 1, 1), 256, &mut Args::new().ptr(p(r_buf.ptr, i * HD * 2)).buf(&b.r).i32(HD as i32))?;
                } else {
                    h.d2d_async(b.r.ptr, p(r_buf.ptr, i * sz(HD)), sz(HD))?;
                }
                let mut dd = |name: String, ptr: *mut c_void, n: usize| -> Result<()> { if let Some(f) = dump.as_mut() { h.sync()?; f(&name, done + i, ptr, n) } else { Ok(()) } };
                // the head's own dumps: only result_norm (l_last is dumped above for every token)
                let mut dh = |name: String, ptr: *mut c_void, n: usize| -> Result<()> { if name == "result_norm" { dd(name, ptr, n) } else { Ok(()) } };
                self.head(h, b.r.ptr, false, &mut dh)?;
                if let Some(f) = on_logits.as_mut() { h.sync()?; f(done + i, &self.logits(h)?)?; }
                if lastt && want_last_logits {
                    h.sync()?;
                    h.h2d(&b.pos, &((pos0 + i) as i32).to_le_bytes())?;
                    self.sample(h)?;
                }
            }
            // MTP: the MTP block's K / V + indexer keys of the chunk (its h rows: pend, then the chunk's residual rows)
            if self.mtp.is_some() {
                let mx = |r: *mut c_void, base: *mut c_void, mxr: &Mixer| -> Result<()> { mixer_r(r, base, mxr, x.li_a, 0, null()) };
                self.ingest_prefill_slot(h, slot, u, r_buf, x.mtp_x16, x.mtp_rr, &mx, x.mf, x.m16, x.proj, x.q16, x.iproj, x.qidx, hc_f16)?;
            }
            pos0 += u;
            done += u;
        }
        h.sync()?;
        if want_last_logits { Ok(Some(self.host_tok())) } else { Ok(None) }
    }

    fn save_pending(&self, h: &Hip, dst: *mut c_void) -> Result<()> {
        let b = &self.b;
        self.launches.set(self.launches.get() + 3);
        crate::q4model::d2d_async(h, dst, b.y.ptr, 9 * D * 4)?;
        crate::q4model::d2d_async(h, p(dst, 9 * D * 4), b.wts.ptr, 9 * 4)?;
        crate::q4model::d2d_async(h, p(dst, 9 * D * 4 + 36), b.li_f.ptr, 264 * 4)
    }
    fn restore_pending(&self, h: &Hip, src: *mut c_void) -> Result<()> {
        let b = &self.b;
        self.launches.set(self.launches.get() + 3);
        crate::q4model::d2d_async(h, b.y.ptr, src, 9 * D * 4)?;
        crate::q4model::d2d_async(h, b.wts.ptr, p(src, 9 * D * 4), 9 * 4)?;
        crate::q4model::d2d_async(h, b.li_f.ptr, p(src, 9 * D * 4 + 36), 264 * 4)
    }
    pub fn pos(&self, h: &Hip) -> Result<usize> { h.sync()?; Ok(self.read_i32(h, "pos")? as usize) }

    /// Benchmark helper (decode-bench --fill-depth): SYNTHETIC context of d cells for depth timing: the attention K / V
    /// and QSA indexer cache cells [0, p0) of a real prefill (p0 = current position, a multiple of 16) are replicated over
    /// [p0, d) and the position set to d. The GDN states and the PLE history stay those of the prompt. Not a model of any
    /// real text: only the amount of cache the decode reads is right.
    pub fn fill_depth(&self, h: &Hip, d: usize) -> Result<()> {
        let p0 = self.pos(h)?;
        if p0 == 0 || p0 % 16 != 0 { bail!("--fill-depth: prompt length must be a positive multiple of 16 (is {p0})"); }
        if d > self.ctx || d < p0 { bail!("--fill-depth {d}: must be within [prompt, ctx]"); }
        if self.kv.kq8 || self.kv.v_quant() { bail!("--fill-depth: f16 KV only"); }
        let b = &self.b;
        let (hk, hv) = (self.kv.hsk(self.kv_ctx), self.kv.hsv(self.kv_ctx));
        if let Some(pg) = &self.paged {
            if p0 % crate::kvpool::PAGE_TOKENS != 0 {
                bail!("--fill-depth with XTX_Q4_PAGED_KV: prompt length must be a multiple of {} (is {p0})", crate::kvpool::PAGE_TOKENS);
            }
            self.ensure_pages(h, 0, d)?;
            h.sync()?;
            let src_pages = p0 / crate::kvpool::PAGE_TOKENS;
            let dst_pages = d.div_ceil(crate::kvpool::PAGE_TOKENS);
            let pages: Vec<u32> = pg.pool.borrow().slot_pages(0).to_vec();
            for lp in src_pages..dst_pages {
                let (sp, dp) = (pages[lp % src_pages] as usize, pages[lp] as usize);
                for l in 0..self.n_attn {
                    for kv in 0..self.hp.n_head_kv {
                        let kb = p(b.kc.ptr, (l * self.hp.n_head_kv + kv) * hk);
                        let vb = p(b.vc.ptr, (l * self.hp.n_head_kv + kv) * hv);
                        h.d2d_raw(p(kb, dp * 32768), p(kb, sp * 32768), 32768)?;
                        h.d2d_raw(p(vb, dp * 32768), p(vb, sp * 32768), 32768)?;
                    }
                    if self.qsa {
                        let pool = p(b.idxp.ptr, l * self.kv_ctx / 4 * 256);
                        h.d2d_raw(p(pool, dp * 4096), p(pool, sp * 4096), 4096)?;
                    }
                }
            }
        } else {
            for l in 0..self.n_attn {
                let mut c = p0;
                while c < d {
                    let n = p0.min(d - c) / 16 * 16;
                    if n == 0 { break; }
                    for kv in 0..self.hp.n_head_kv {
                        let kb = p(b.kc.ptr, (l * self.hp.n_head_kv + kv) * hk);
                        let vb = p(b.vc.ptr, (l * self.hp.n_head_kv + kv) * hv);
                        // 16-cell tiles are contiguous 8 KB blocks (16 dim chunks x 16 cells x f16) in both layouts
                        h.d2d_raw(p(kb, c / 16 * 8192), kb, n / 16 * 8192)?;
                        h.d2d_raw(p(vb, c / 16 * 8192), vb, n / 16 * 8192)?;
                    }
                    if self.qsa {
                        let pool = p(b.idxp.ptr, l * self.kv_ctx / 4 * 256);
                        h.d2d_raw(p(pool, c / 4 * 256), pool, n / 4 * 256)?;
                    }
                    c += n;
                }
            }
        }
        h.sync()?;
        self.pos_shift.set(d - p0);
        h.h2d(&b.pos, &(d as i32).to_le_bytes())
    }

    /// host side of a PLE decode step: rows of the token `seq.last()` (history = seq) into the host-mapped buffer
    /// select the QSA fast path for a decode step of the token at host index `i` (device position i + pos_shift)
    pub fn set_short_for(&self, i: usize) -> bool {
        let v = self.qsa && i + self.pos_shift.get() <= QSA_SHORT_MAX && !no_short();
        self.qsa_short.set(v);
        v
    }
    pub fn ple_rows(&self, seq: &[i32]) -> Result<()> {
        let Some(gt) = &self.ple else { return Ok(()) };
        let dst = unsafe { std::slice::from_raw_parts_mut(self.b.hrows.ptr as *mut u8, 16 * PLE_ROW) };
        gt.gather(&self.hp, seq, dst)
    }
}

/// XTX_Q4_PFSEL=P (default 2048; "off" = the exact mask path everywhere): a prefill batch whose first position is >= P attends through per-token selection lists (single-pass fused
/// q4b_fdxs_sel1_fused_hh with XTX_Q4_FDXFUSE=1, or fdxs_sel + attn_merge_bs), no mask and no pair union; not bit-identical to the mask path
pub fn pfsel_min() -> usize { static B: std::sync::OnceLock<usize> = std::sync::OnceLock::new(); *B.get_or_init(|| std::env::var("XTX_Q4_PFSEL").map(|v| v.parse().unwrap_or(usize::MAX)).unwrap_or(2048)) }
/// XTX_Q4_SHORT=0 disables the QSA short-context fast path (A/B and identity checks)
pub fn no_short() -> bool { static B: std::sync::OnceLock<bool> = std::sync::OnceLock::new(); *B.get_or_init(|| std::env::var("XTX_Q4_SHORT").map(|v| v == "0").unwrap_or(false)) }

/// asynchronous device-to-device copy on the model stream (hipMemcpyAsync kind 3)
pub fn d2d_async(h: &Hip, dst: *mut c_void, src: *mut c_void, bytes: usize) -> Result<()> { h.d2d_async(dst, src, bytes) }

/// profiler: weight bytes of a matrix (one expert slot for expert tensors)
fn wbytes(m: &Mat) -> u64 {
    if m.estride > 0 { return m.estride as u64; }
    m.q.map(|q| { let (be, bb) = q.block(); (m.nrows * (m.k / be) * bb) as u64 }).unwrap_or(0)
}
fn qname(m: &Mat) -> &'static str { m.q.and_then(|q| q.kname()).unwrap_or("?") }
fn wop(role: &'static str, m: &Mat) -> Op { Op::new(role).q(qname(m)).bytes(wbytes(m)).flops(2.0 * (m.nrows * m.k) as f64).tok(1) }
fn eop(role: &'static str, m: &Mat, ids: *mut c_void, sh: &Mat) -> Op {
    Op::new(role).lt("moe").q(qname(m)).experts(m.estride as u64, ids, 8).bytes(wbytes(sh)).flops(2.0 * (8 * m.nrows * m.k + sh.nrows * sh.k) as f64).tok(1)
}
/// GDN state read + written per layer (in place) + conv ring
const GDN_STATE_BYTES: u64 = (8 * GSTATE + 4 * 8192 * 4) as u64;

/// Decode driver for generate / decode-bench: one token per step, hipGraph replay (PLE off: one graph per step; PLE on:
/// graph A = embedding + layer 0, host row gather overlapping it, graph B = the rest), greedy.
pub struct Decoder {
    /// graphs per QSA mode (index 0 = full QSA, 1 = short-context fast path), captured on first use
    ga: [Option<Graph>; 2], gb: [Option<Graph>; 2], graphs: bool,
    /// PLE on: host gather time per step (us); whether part A (embedding + layer 0) was still running on the GPU when the
    /// gather finished (= the gather was hidden behind it); part A GPU time per step (ms, events)
    pub gather_us: Vec<f64>, pub hidden: Vec<bool>, pub a_ms: Vec<f64>,
    ev: Option<(crate::hip::Event, crate::hip::Event)>, pending_ev: bool,
}
impl Decoder {
    pub fn new(m: &Q4, h: &Hip, graphs: bool) -> Result<Self> {
        let ev = if m.ple_on() { Some((h.event()?, h.event()?)) } else { None };
        let _ = h;
        Ok(Decoder { ga: [None, None], gb: [None, None], graphs: graphs && !m.stream, gather_us: vec![], hidden: vec![], a_ms: vec![], ev, pending_ev: false })
    }
    fn ensure(&mut self, m: &Q4, h: &Hip, mode: usize) -> Result<()> {
        if !self.graphs || self.ga[mode].is_some() { return Ok(()); }
        let cap = |part: u32| -> Result<Graph> {
            h.begin_capture()?;
            let r = m.step_part(h, part, None);
            let g = h.end_capture()?;
            if let Err(e) = r { let _ = h.graph_destroy(g); return Err(e); }
            Ok(g)
        };
        if m.ple_on() { self.ga[mode] = Some(cap(1)?); self.gb[mode] = Some(cap(2)?); } else { self.ga[mode] = Some(cap(0)?); }
        Ok(())
    }
    /// Pre-capture decode hipGraphs (short and full QSA modes) without executing them.
    pub fn warmup(&mut self, m: &Q4, h: &Hip) -> Result<usize> {
        if !self.graphs { return Ok(0); }
        let prev = m.qsa_short.get();
        let mut n = 0usize;
        let shorts: &[bool] = if m.qsa { &[false, true] } else { &[false] };
        for &short in shorts {
            let mode = short as usize;
            if self.ga[mode].is_none() {
                m.qsa_short.set(short);
                self.ensure(m, h, mode)?;
                n += if m.ple_on() { 2 } else { 1 };
            }
        }
        m.qsa_short.set(prev);
        Ok(n)
    }
    pub fn clear(&mut self) { self.gather_us.clear(); self.hidden.clear(); self.a_ms.clear(); self.pending_ev = false; }
    /// one decode step for the token in b.tok (= seq.last(), seq = the whole history incl. it); returns after the
    /// step's work is enqueued (PLE off) or with the host gather done and part B enqueued (PLE on). PLE on: the caller
    /// synchronises before the next step (the next gather needs the sampled token).
    pub fn step(&mut self, m: &Q4, h: &Hip, seq: &[i32]) -> Result<()> {
        m.ensure_pages(h, 0, (seq.len() + m.pos_shift.get()).min(m.ctx))?;
        let mode = m.set_short_for(seq.len().saturating_sub(1)) as usize;
        self.ensure(m, h, mode)?;
        if !m.ple_on() {
            return match &self.ga[mode] { Some(g) => h.graph_launch(g), None => m.step(h, None) };
        }
        let (e0, e1) = self.ev.as_ref().unwrap();
        if self.pending_ev { if let Ok(ms) = h.elapsed(e0, e1) { self.a_ms.push(ms as f64); } }
        h.record(e0)?;
        match &self.ga[mode] { Some(g) => h.graph_launch(g)?, None => m.step_part(h, 1, None)? }
        h.record(e1)?;
        let t0 = std::time::Instant::now();
        m.ple_rows(seq)?;
        let us = t0.elapsed().as_secs_f64() * 1e6;
        self.hidden.push(!h.event_done(e1)?);
        self.pending_ev = true;
        self.gather_us.push(us);
        if prof::on() { prof::host_ms("ple_gather", us / 1e3); }
        match &self.gb[mode] { Some(g) => h.graph_launch(g), None => m.step_part(h, 2, None) }
    }
    pub fn destroy(self, h: &Hip) -> Result<()> {
        for g in self.ga.into_iter().chain(self.gb).flatten() { h.graph_destroy(g)?; }
        Ok(())
    }
}

#[cfg(test)]
mod layout_dump_tests {
    use super::{layout_lines, Plan};
    use crate::gguf::Gguf;
    use crate::testsuite::util::{GgufWriter, TempDir};

    /// XTX_LAYOUT_DUMP lines of the plan methods (no GPU, synthetic GGUF). The expected lines are the output of the copy of
    /// the plan in tools/layout_hash.py (class Plan) for the same tensor table and the same calls, so `cmp-dump` accepts them.
    #[test]
    fn layout_dump_lines_match_layout_hash_py() {
        let d = TempDir::new("layout-dump");
        GgufWriter::new()
            .tensor("n.weight", &[5], 0, vec![0; 20])
            .tensor("a.weight", &[32, 3], 8, vec![0; 3 * 34]).tensor("b.weight", &[32, 2], 8, vec![0; 2 * 34])
            .tensor("g_exps.weight", &[32, 2, 3], 8, vec![0; 6 * 34]).tensor("u_exps.weight", &[32, 2, 3], 8, vec![0; 6 * 34])
            .tensor("q4k.weight", &[256, 2], 12, vec![0; 2 * 144])
            .tensor("r1.weight", &[32, 2], 0, vec![0; 64 * 4]).tensor("r2.weight", &[32], 0, vec![0; 32 * 4])
            .tensor("ba.weight", &[32, 64], 8, vec![0; 64 * 34])
            .write(&d.path("m.gguf"));
        let g = Gguf::open(&d.s("m.gguf")).unwrap();
        let s = |v: &[&str]| v.iter().map(|x| x.to_string()).collect::<Vec<_>>();
        let run = |dump: bool| -> (Plan, Vec<String>) {
            let mut p = Plan { dump: if dump { Some(vec![]) } else { None }, ..Plan::default() };
            p.raw(&g, "n.weight").unwrap();
            p.rows(&g, &s(&["a.weight", "b.weight"])).unwrap();
            p.experts(&g, &s(&["g_exps.weight", "u_exps.weight"])).unwrap();
            p.rows_q8(&g, "q4k.weight", 128).unwrap();
            p.rows_bf16(&g, &s(&["r1.weight", "r2.weight"])).unwrap();
            p.rows_swapped(&g, "ba.weight", 32, 128).unwrap();
            p.raw(&g, "n.weight").unwrap();
            let l = layout_lines(&g, std::slice::from_ref(&p), 1);
            (p, l)
        };
        let (on, lines) = run(true);
        let want = "B 0 layer_0 40468|C 0 n.weight 0 20|M n.weight 0 F32 5 1 0|C 256 a.weight 0 102|C 358 b.weight 0 68|\
            M a.weight 256 Q8_0 32 5 0|C 512 g_exps.weight 0 68|C 580 u_exps.weight 0 68|C 648 g_exps.weight 68 68|\
            C 716 u_exps.weight 68 68|C 784 g_exps.weight 136 68|C 852 u_exps.weight 136 68|M g_exps.weight 512 Q8_0 32 4 136|\
            H 1024 q4k_to_q8_0 q4k.weight 544|M q4k.weight#q8 1024 Q8_0 256 2 0|H 35840 f32_to_bf16 r1.weight+r2.weight 192|\
            M r1.weight#bf16 35840 BF16 32 3 0|C 36096 ba.weight 1088 1088|C 37184 ba.weight 0 1088|\
            M ba.weight#swapped 36096 Q8_0 32 128 0|C 40448 n.weight 0 20|M n.weight 40448 F32 5 1 0";
        assert_eq!(lines.join("|"), want);
        // the dump changes nothing in the plan: same size, copies and host conversions with the dump off
        let (off, lines_off) = run(false);
        assert!(off.dump.is_none());
        assert_eq!((off.bytes, &off.copies), (on.bytes, &on.copies));
        assert_eq!(off.host, on.host);
        // dump off: only the B and C lines (the copies), no H or M line
        assert!(lines_off.iter().all(|l| l.starts_with('B') || l.starts_with('C')));
    }
}

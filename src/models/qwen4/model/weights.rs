//! Qwen4 weight plan (docs/REFACTOR_PLAN.md step 2.5): where each GGUF tensor goes in the device weight blocks, with the
//! padding, the host conversions (Q4_K -> Q8_0 for the MTP mixers, F32 -> BF16 for the router) and the matrix descriptors
//! that the kernels get. `plan` is pure: it reads the GGUF tensor table (and the bytes of the converted tensors), the
//! hyperparameters and the load configuration; it uses no GPU. `Q4::new_with_slots` allocates and uploads the blocks.
//! tools/layout_hash.py holds a Python copy of these rules (docs/TESTING.md "Weight layout").
use super::{Layer, Mat, Mixer, MtpW, Ple, ROUTER_ROWS};
use crate::core::gguf::{Gguf, QType};
use crate::models::qwen4::hparams::Hp;
use crate::models::qwen4::opts::opts;
use anyhow::{bail, Result};

/// host -> device copies of one block: (dst offset, tensor index, byte offset in the tensor, length); host: converted
/// tensors (dst offset, bytes); dump: the weight-layout dump lines (XTX_LAYOUT_DUMP; None = off, the default): the H and M
/// lines, each with the number of copies recorded before it
#[derive(Default)]
pub(super) struct Plan {
    pub(super) bytes: usize,
    pub(super) copies: Vec<(usize, usize, usize, usize)>,
    pub(super) host: Vec<(usize, Vec<u8>)>,
    pub(super) dump: Option<Vec<(usize, String)>>,
}

/// XTX_LAYOUT_DUMP=FILE (docs/TESTING.md "Weight layout"): Q4::new_with_slots writes the weight plan to FILE in the line
/// format of tools/layout_hash.py (cmp-dump compares it). Off by default; it runs once at load time, before any weight is
/// allocated or uploaded, and it does not change the plan, the uploads or the GPU work.
pub(super) fn layout_dump_path() -> Option<&'static str> { opts().layout_dump.as_deref() }

/// the layout lines of tools/layout_hash.py for the plans in block order (layers 0..nl, LM head, token embedding, MTP
/// block): `B index label bytes`, then the block's lines in plan order: `C offset tensor offset_in_tensor length` (from the
/// copies that the upload uses), `H offset conversion tensors length`, `M role offset type row_length rows expert_stride`.
/// Offsets are inside the block; the GGUF file positions are not used.
pub(super) fn layout_lines(g: &Gguf, plans: &[Plan], nl: usize) -> Vec<String> {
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
    let f16 = |b: &[u8]| crate::models::qwen4::hparams::f16_to_f32(u16::from_le_bytes([b[0], b[1]]));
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
    /// an empty plan; dump: it also records the layout-dump lines (XTX_LAYOUT_DUMP)
    pub(super) fn new(dump: bool) -> Self { Plan { dump: dump.then(Vec::new), ..Plan::default() } }
    /// layout dump only (off: nothing): an H or M line after the copies recorded so far
    pub(super) fn note(&mut self, line: impl FnOnce() -> String) { if let Some(d) = self.dump.as_mut() { d.push((self.copies.len(), line())); } }
    pub(super) fn note_mat(&mut self, role: &str, m: &Mat) {
        self.note(|| format!("M {role} {} {} {} {} {}", m.off, m.q.map(|q| format!("{q:?}")).unwrap_or_else(|| "-".into()), m.k, m.nrows, m.estride));
    }
    /// a Q4_K matrix requantised to Q8_0 on the host (dequantised exactly, then ggml's Q8_0 rounding), placed with room
    /// for `room` rows; returns the matrix and the max |Q8_0 - Q4_K| over the tensor relative to its max |value|
    pub(super) fn rows_q8(&mut self, g: &Gguf, name: &str, room: usize) -> Result<(Mat, f32)> {
        let t = g.tensor(name)?;
        if t.qtype != QType::Q4K || t.dims.len() != 2 { bail!("{name}: 2-D Q4_K expected"); }
        let (k, n) = (t.dims[0] as usize, t.dims[1] as usize);
        let x = deq_q4k(g.bytes(t));
        if x.len() != k * n { bail!("{name}: dequantised {} values, expected {}", x.len(), k * n); }
        let q = quant_q8_0(&x);
        let back: Vec<f32> = q.chunks_exact(34).flat_map(|b| {
            let d = crate::models::qwen4::hparams::f16_to_f32(u16::from_le_bytes([b[0], b[1]]));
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
    pub(super) fn rows_bf16(&mut self, g: &Gguf, names: &[String]) -> Result<Mat> {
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
        if opts().router_bf16_log { eprintln!("router BF16: {} of {} values change", changed, out.len() / 2); }
        let off = self.place(out.len());
        let len = out.len();
        self.host.push((off, out));
        self.note(|| format!("H {off} f32_to_bf16 {} {len}", names.join("+")));
        let mat = Mat { off, q: Some(QType::BF16), k, nrows, estride: 0, ..Mat::default() };
        self.note_mat(&format!("{}#bf16", names[0]), &mat);
        Ok(mat)
    }
    pub(super) fn place(&mut self, len: usize) -> usize { let o = self.bytes.div_ceil(256) * 256; self.bytes = o + len; o }
    pub(super) fn rows(&mut self, g: &Gguf, names: &[String]) -> Result<Mat> {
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
    pub(super) fn experts(&mut self, g: &Gguf, names: &[String]) -> Result<Mat> {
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
    pub(super) fn raw(&mut self, g: &Gguf, name: &str) -> Result<usize> { Ok(self.rows(g, &[name.to_string()])?.off) }
    /// the rows [half, n) then [0, half) of a 2-D tensor (beta | alpha -> alpha | beta), placed in room for `room` rows
    /// (the prefill GEMM reads whole 128-row tiles; rows past n are never used)
    pub(super) fn rows_swapped(&mut self, g: &Gguf, name: &str, half: usize, room: usize) -> Result<Mat> {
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

/// load configuration of the plan: the layers that run, QSA (the indexer weights), the prefill ubatch (> 0: the swapped
/// ssm_beta_alpha copy for the prefill GEMM), PLE (on: the model has the table and PLE layers), the MTP block, the MTP
/// mixers in Q8_0, the BF16 router
pub(super) struct PlanCfg<'a> {
    pub(super) run_layers: &'a [usize],
    pub(super) qsa: bool,
    pub(super) ub: usize,
    pub(super) ple_on: bool,
    pub(super) mtp: bool,
    pub(super) mtp_q8: bool,
    pub(super) router_bf16: bool,
    /// record the layout-dump lines (H and M) in each block
    pub(super) dump: bool,
}

/// the plan: one block per layer 0..nl, the LM head (nl), the token embedding (nl + 1), the MTP block (nl + 2, with --mtp);
/// the layer / head / MTP descriptors; the attention (KV) and GDN layer counts of the layers that run
pub(super) struct WeightPlan {
    pub(super) plans: Vec<Plan>,
    pub(super) layers: Vec<Layer>,
    pub(super) mtpw: Option<MtpW>,
    pub(super) head_mix: Mixer,
    pub(super) head: Mat,
    pub(super) embd: Mat,
    pub(super) n_attn: usize,
    pub(super) n_gdn: usize,
}

pub(super) fn plan(g: &Gguf, hp: &Hp, cfg: &PlanCfg) -> Result<WeightPlan> {
    let nl = hp.n_layer();
    let ple_layer = hp.ple_layers.first().copied().unwrap_or(usize::MAX);
    if g.tensor("token_embd.weight")?.qtype != QType::Q5K { bail!("token_embd must be Q5_K (the Unsloth Dynamic v3.5 file)"); }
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
    let mtp_q8 = cfg.mtp_q8;
    let mixer_q8 = |pl: &mut Plan, norm: &str, down: &str, up: &str| -> Result<Mixer> {
        let norm = pl.raw(g, norm)?;
        let nd = g.tensor(down)?.dims[1] as usize;
        let (dm, e1) = pl.rows_q8(g, down, nd.div_ceil(128) * 128)?;
        let (um, e2) = pl.rows_q8(g, up, 0)?;
        if super::spec::xcheck() { println!("q4: MTP mixer {down} / {up} -> Q8_0, max |error| / max |w| = {e1:.2e} / {e2:.2e}"); }
        Ok(Mixer { norm, down: dm, up: um })
    };
    let (mut plans, mut layers) = (vec![], vec![]);
    let (mut nkv, mut ngdn) = (0, 0);
    let mut mtp_plan: Option<(Plan, MtpW)> = None;
    if cfg.mtp && hp.n_nextn != 1 { bail!("--mtp: the model has no MTP block (nextn_predict_layers = {})", hp.n_nextn); }
    for il in 0..nl + cfg.mtp as usize {
        let n = |s: &str| format!("blk.{il}.{s}");
        let mut pl = Plan::new(cfg.dump);
        let attn = !hp.recurrent[il];
        let q8 = il == nl && mtp_q8;
        let mix_a = if q8 { mixer_q8(&mut pl, &n("hc_attn_norm.weight"), &n("hc_attn_down_inject.weight"), &n("hc_attn_up.weight"))? }
                    else { mixer(&mut pl, &n("hc_attn_norm.weight"), &[n("hc_attn_down_inject.weight")], &n("hc_attn_up.weight"))? };
        let mix_f = if q8 { mixer_q8(&mut pl, &n("hc_ffn_norm.weight"), &n("hc_ffn_down_inject.weight"), &n("hc_ffn_up.weight"))? }
                    else { mixer(&mut pl, &n("hc_ffn_norm.weight"), &[n("hc_ffn_down_inject.weight")], &n("hc_ffn_up.weight"))? };
        let mut ly = Layer { attn, mix_a, mix_f, qkvz: Mat::default(), ab: Mat::default(), ab_pf: Mat::default(), convw: 0, dt: 0, ssm_a: 0, ssm_norm: 0,
            ssm_out: Mat::default(), qkv: Mat::default(), kv: None, qn: 0, kn: 0, wo: Mat::default(), idx: Mat::default(), ikn: 0, iqn: 0,
            router: Mat::default(), gu: Mat::default(),
            down: Mat::default(), gu_sh: Mat::default(), down_sh: Mat::default(), ple: None, kv_idx: nkv, gdn_idx: ngdn };
        if attn {
            if g.tensor(&n("attn_q.weight"))?.qtype == g.tensor(&n("attn_k.weight"))?.qtype {
                ly.qkv = pl.rows(g, &[n("attn_q.weight"), n("attn_k.weight"), n("attn_v.weight")])?;
            } else {
                // Dynamic v3.5: Q in Q6_K, K and V in Q8_0. qkv.nrows stays the row count of the whole projection
                ly.qkv = pl.rows(g, &[n("attn_q.weight")])?;
                let kv = pl.rows(g, &[n("attn_k.weight"), n("attn_v.weight")])?;
                ly.qkv.nrows += kv.nrows;
                ly.kv = Some(kv);
            }
            ly.qn = pl.raw(g, &n("attn_q_norm.weight"))?;
            ly.kn = pl.raw(g, &n("attn_k_norm.weight"))?;
            ly.wo = pl.rows(g, &[n("attn_output.weight")])?;
            if cfg.qsa {
                ly.idx = pl.rows(g, &[n("indexer.k_proj.weight"), n("indexer.q_proj.weight")])?;
                ly.ikn = pl.raw(g, &n("indexer.k_norm.weight"))?;
                ly.iqn = pl.raw(g, &n("indexer.q_norm.weight"))?;
            }
            nkv += (cfg.run_layers.contains(&il) || il == nl) as usize;
        } else {
            ly.qkvz = pl.rows(g, &[n("attn_qkv_gate.weight")])?;
            ly.ab = pl.rows(g, &[n("ssm_beta_alpha.weight")])?;
            if cfg.ub > 0 { ly.ab_pf = pl.rows_swapped(g, &n("ssm_beta_alpha.weight"), 32, 128)?; }
            ly.convw = pl.raw(g, &n("ssm_conv1d.weight"))?;
            ly.dt = pl.raw(g, &n("ssm_dt.bias"))?;
            ly.ssm_a = pl.raw(g, &n("ssm_a"))?;
            ly.ssm_norm = pl.raw(g, &n("ssm_norm.weight"))?;
            ly.ssm_out = pl.rows(g, &[n("ssm_out.weight")])?;
            ngdn += cfg.run_layers.contains(&il) as usize;
        }
        if cfg.ple_on && il == ple_layer {
            ly.ple = Some(Ple { kv: pl.rows(g, &[n("ple_key.weight"), n("ple_value.weight")])?, nk: pl.raw(g, &n("ple_norm_key.weight"))?,
                                nq: pl.raw(g, &n("ple_norm_query.weight"))?, nc: pl.raw(g, &n("ple_norm_conv.weight"))?,
                                cw: pl.raw(g, &n("ple_conv1d.weight"))? });
        }
        ly.router = if cfg.router_bf16 { pl.rows_bf16(g, &[n("ffn_gate_inp.weight"), n("ffn_gate_inp_shexp.weight")])? } else { pl.rows(g, &[n("ffn_gate_inp.weight"), n("ffn_gate_inp_shexp.weight")])? };
        ly.gu = pl.experts(g, &[n("ffn_gate_exps.weight"), n("ffn_up_exps.weight")])?;
        ly.down = pl.experts(g, &[n("ffn_down_exps.weight")])?;
        ly.gu_sh = pl.rows(g, &[n("ffn_gate_shexp.weight"), n("ffn_up_shexp.weight")])?;
        ly.down_sh = pl.rows(g, &[n("ffn_down_shexp.weight")])?;
        if ly.router.nrows != ROUTER_ROWS { bail!("router + shared gate: {} rows", ly.router.nrows); }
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
    let mut hpl = Plan::new(cfg.dump);
    let head_mix = mixer(&mut hpl, "output_hc_norm.weight", &["output_hc_down.weight".to_string()], "output_hc_up.weight")?;
    let mut head = hpl.rows(g, &["output.weight".to_string()])?;
    // XTX_Q4_TEST_VOCAB=V (tests only): keep the first V LM-head rows (logits / argmax over V tokens), so that a
    // resident partial model with the MTP block fits a small VRAM share (graph-mode tests); not the real model
    if let Some(v) = opts().test_vocab.filter(|&v| v > 0 && v < head.nrows) {
        let t = g.tensor("output.weight")?;
        let rb = t.n_bytes() as usize / head.nrows;
        hpl.copies.last_mut().unwrap().3 = v * rb;
        hpl.bytes = head.off + v * rb;
        head.nrows = v;
        println!("q4: XTX_Q4_TEST_VOCAB={v}: LM head truncated to the first {v} rows (TEST MODE, not the real model)");
    }
    let mut ep = Plan::new(cfg.dump);
    let embd = ep.rows(g, &["token_embd.weight".to_string()])?;
    plans.push(hpl);
    plans.push(ep);
    let mtpw = match mtp_plan { Some((pl, w)) => { plans.push(pl); Some(w) } None => None };
    Ok(WeightPlan { plans, layers, mtpw, head_mix, head, embd, n_attn: nkv, n_gdn: ngdn })
}

#[cfg(test)]
mod layout_dump_tests {
    use super::{layout_lines, Plan};
    use crate::core::gguf::Gguf;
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

#[cfg(test)]
mod model_tests {
    use super::{layout_lines, plan, PlanCfg};
    use crate::core::gguf::{Gguf, PLE_TABLE};
    use crate::models::qwen4::hparams::Hp;
    use crate::testsuite::util::{model_path, repo, TempDir};

    /// model-gated (no GPU; skipped without the GGUF): the pure plan of the real model, for each loader configuration of
    /// tools/layout_hash.py (VARIANTS), gives the same layout lines as the Python copy on the model fixture
    /// (`layout_hash.py cmp-dump`); that copy is pinned by tools/ref/weight_layout.json (`tools/test_all.sh --layout`)
    #[test]
    fn weight_plan_of_the_model_matches_layout_hash_py() {
        let Some(path) = model_path() else { return };
        let g = Gguf::open(&path).unwrap();
        let hp = Hp::from_gguf(&g).unwrap();
        let nl = hp.n_layer();
        let run_layers: Vec<usize> = (0..nl).collect();
        let has_ple = g.tensor(PLE_TABLE).is_ok() && !hp.ple_layers.is_empty();
        let rbf_auto = super::super::router_bf16_auto(&g);
        let d = TempDir::new("weight-plan");
        // name, mtp, qsa, ple, ub, router_bf16 (None: from the model), mtp_q8 (tools/layout_hash.py VARIANTS)
        let variants: [(&str, bool, bool, bool, bool, Option<bool>, bool); 7] = [
            ("main", true, true, true, true, None, true),
            ("router_f32", true, true, true, true, Some(false), true),
            ("no_mtp", false, true, true, true, None, true),
            ("mtp_q4k", true, true, true, true, None, false),
            ("no_qsa", true, false, true, true, None, true),
            ("no_ple", true, true, false, true, None, true),
            ("ub0", true, true, true, false, None, true),
        ];
        for (name, mtp, qsa, ple, ub, rbf, mtp_q8) in variants {
            let cfg = PlanCfg { run_layers: &run_layers, qsa, ub: if ub { 512 } else { 0 }, ple_on: ple && has_ple, mtp, mtp_q8,
                                router_bf16: rbf.unwrap_or(rbf_auto), dump: true };
            let w = plan(&g, &hp, &cfg).unwrap();
            let f = d.path(&format!("{name}.txt"));
            std::fs::write(&f, layout_lines(&g, &w.plans, nl).join("\n") + "\n").unwrap();
            let out = std::process::Command::new("python3").current_dir(repo(".")).arg("tools/layout_hash.py").arg("cmp-dump").arg(&f)
                .args(["--variant", name]).output().expect("python3");
            let msg = String::from_utf8_lossy(&out.stdout).to_string() + &String::from_utf8_lossy(&out.stderr);
            assert!(out.status.success() && msg.contains("WEIGHT LAYOUT DUMP IDENTICAL"), "variant {name}: {msg}");
            eprintln!("{name}: {}", msg.trim());
        }
    }
}

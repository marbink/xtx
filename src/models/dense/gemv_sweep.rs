//! `xtx dense-gemv-sweep`: a GEMV config sweep of the core GEMV kernels that only accepts configs with a verified output
//! (the Muse-Glimmer model file, section 11.15, phase B stage 2). The core `bench-gemv` times every config but does not check the
//! output, and its variant 99 / 199 / 299 are load-only probes (gemvraw_*, wrong results). This sweep:
//!   - takes one shape per argument: a tensor, or tensors joined with "+" (one matrix with the rows of all of them, as
//!     the fused Q|K|V and gate|up GEMVs of the Muse decode step: same type and row length);
//!   - computes y with the default config (QKernels::default_cfg) for a fixed x (q8 activations of the core
//!     quantize_q8) and checks it against an f64 CPU dot product of the dequantised weights (GPU dequant kernel) and the
//!     dequantised q8 x on 64 rows (rel. error to sum |w x| < 1e-3), else the shape FAILS;
//!   - runs every compiled config of TPRS x NWS x UNRS except the probes (variant % 100 == 99): "not compiled" is
//!     skipped; a launch error, a NaN / Inf or max |y - y_default| / max |y_default| > 1e-4 is REJECT; else OK-BITS (all
//!     rows bit-equal to the default) or OK-NUM (max relative difference given);
//!   - times the accepted configs cold (rotating copies of the weights, more than --cold-mb, default 512 MB, so the 96 MB
//!     Infinity Cache does not hold them), median of --reps (7) batches of about --ms (30) ms; GB/s of the weight bytes.
//! --batch 1: only the default config, over 1 to 8 tokens (see batch_cost).
//! --out F.json: per shape the configs, the default and the best OK-BITS and OK-NUM configs.
use crate::core::gguf::{Gguf, QType};
use crate::core::hip::{DevBuf, Hip};
use crate::core::quant::gemv::{self, GemvArgs, QKernels, Xq};
use crate::{opt, positional};
use anyhow::{bail, Context, Result};
use serde_json::{json, Value};

const REF_ROWS: usize = 32; // rows checked against the CPU at the start and at the end of the matrix
const TOL_CPU: f64 = 1e-3;
const TOL_CFG: f64 = 1e-4;

fn f32s(b: &[u8]) -> Vec<f32> { b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect() }
fn bytes_of(v: &[f32]) -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() }

struct Shape { name: String, q: QType, k: usize, rows: usize, data: Vec<u8> }

fn shape(g: &Gguf, arg: &str) -> Result<Shape> {
    let mut out: Option<Shape> = None;
    for n in arg.split('+') {
        let t = g.tensor(n)?;
        if t.dims.len() > 2 && t.dims[2] > 1 { bail!("{n}: 3-D tensor (expert weights) not supported"); }
        let (k, rows) = (t.dims[0] as usize, t.dims.get(1).copied().unwrap_or(1) as usize);
        match &mut out {
            None => out = Some(Shape { name: arg.to_string(), q: t.qtype, k, rows, data: g.bytes(t).to_vec() }),
            Some(s) => {
                if s.q != t.qtype || s.k != k { bail!("{arg}: {n} has type {:?} K {k}, the first tensor {:?} K {}", t.qtype, s.q, s.k); }
                s.rows += rows;
                s.data.extend_from_slice(g.bytes(t));
            }
        }
    }
    let s = out.context("empty shape")?;
    if gemv::is_float(s.q) { bail!("{}: float type {:?} (no q8 GEMV)", s.name, s.q); }
    Ok(s)
}

fn run(ks: &QKernels, h: &Hip, s: &Shape, cfg: (u32, u32, u32), w: *mut std::ffi::c_void, xq: &Xq, y: &DevBuf) -> Result<()> {
    let a = GemvArgs { w, k: s.k, nrows: s.rows, expert_stride: 0, ids: gemv::null(), nslots: 1, x_stride: 0 };
    ks.gemv(h, s.q, cfg, &a, xq, y)
}

/// xtx dense-gemv-sweep <gguf> SHAPE [SHAPE ...] [--out F.json] [--reps 7] [--ms 30] [--cold-mb 512]
pub fn sweep(a: &[String]) -> Result<()> {
    let pos = positional(a);
    if pos.len() < 4 { bail!("usage: xtx dense-gemv-sweep <gguf> TENSOR[+TENSOR..] [...] [--out F.json] [--reps 7] [--ms 30] [--cold-mb 512] [--batch 1]"); }
    let g = Gguf::open(pos[2])?;
    let reps: usize = opt(a, "--reps").map(|v| v.parse()).transpose()?.unwrap_or(7);
    let rep_ms: f64 = opt(a, "--ms").map(|v| v.parse()).transpose()?.unwrap_or(30.0);
    let cold: usize = opt(a, "--cold-mb").map(|v| v.parse::<usize>()).transpose()?.unwrap_or(512) << 20;
    let h = Hip::new()?;
    let ks = QKernels::load(&h)?;
    let (e0, e1) = (h.event()?, h.event()?);
    let mut report = vec![];
    let mut failed = 0;
    for arg in &pos[3..] {
        let s = shape(&g, arg)?;
        let (be, bb) = s.q.block();
        let row_bytes = s.k / be * bb;
        let tbytes = row_bytes * s.rows;
        if s.data.len() != tbytes { bail!("{arg}: {} bytes, expected {tbytes}", s.data.len()); }
        let copies = cold.div_ceil(tbytes).max(1);
        if copies * tbytes > (1300usize << 20) { bail!("{arg}: working set {} MB over the 1.3 GB budget", copies * tbytes >> 20); }
        let mut ws = vec![];
        let w0 = h.alloc(tbytes)?;
        h.h2d(&w0, &s.data)?;
        for _ in 1..copies { let b = h.alloc(tbytes)?; h.d2d(&b, &w0, tbytes)?; ws.push(b); }
        let wp = |c: usize| if c == 0 { w0.ptr } else { ws[c - 1].ptr };
        // a fixed x with a spread of magnitudes (as activations after a norm)
        let x: Vec<f32> = (0..s.k).map(|i| ((i * 7919 % 1000) as f32 / 500.0 - 1.0) * if i % 61 == 0 { 3.0 } else { 0.5 }).collect();
        let dx = h.alloc(s.k * 4)?; h.h2d(&dx, &bytes_of(&x))?;
        let xq = ks.alloc_xq(&h, s.k)?;
        ks.quantize(&h, &dx, &xq)?;
        let y = h.alloc(s.rows * 4)?;
        let read_y = || -> Result<Vec<f32>> { h.sync()?; let mut b = vec![0u8; s.rows * 4]; h.d2h(&mut b, &y)?; Ok(f32s(&b)) };
        // the dequantised q8 x
        let (mut qb, mut db) = (vec![0u8; s.k], vec![0u8; s.k / 32 * 4]);
        h.sync()?; h.d2h(&mut qb, &xq.q)?; h.d2h(&mut db, &xq.d)?;
        let xd: Vec<f64> = { let d = f32s(&db); (0..s.k).map(|i| (qb[i] as i8) as f64 * d[i / 32] as f64).collect() };
        // default config and its CPU check
        let def = QKernels::default_cfg(s.q, s.k);
        run(&ks, &h, &s, def, w0.ptr, &xq, &y).with_context(|| format!("{arg}: default config {def:?}"))?;
        let yd = read_y()?;
        let rows_chk: Vec<usize> = (0..REF_ROWS.min(s.rows)).chain(s.rows.saturating_sub(REF_ROWS)..s.rows).collect();
        let wf = h.alloc(s.k * 4)?;
        let mut worst_cpu = 0f64;
        for &r in &rows_chk {
            let wr = unsafe { (w0.ptr as *mut u8).add(r * row_bytes) as *mut std::ffi::c_void };
            ks.dequant(&h, s.q, wr, &wf, s.k / 32)?;
            let mut b = vec![0u8; s.k * 4]; h.sync()?; h.d2h(&mut b, &wf)?;
            let wv = f32s(&b);
            let (dot, mag) = wv.iter().zip(&xd).fold((0f64, 0f64), |(d, m), (&w, &x)| (d + w as f64 * x, m + (w as f64 * x).abs()));
            let e = (yd[r] as f64 - dot).abs() / mag.max(1e-30);
            if !yd[r].is_finite() { worst_cpu = f64::INFINITY; }
            worst_cpu = worst_cpu.max(e);
        }
        h.free(wf)?;
        let ymax = yd.iter().fold(0f64, |m, &v| m.max((v as f64).abs())).max(1e-30);
        println!("shape {arg}: {:?} K={} rows={} {:.2} MB, {} copies; default {def:?}: CPU check of {} rows: worst rel {worst_cpu:.2e} (limit {TOL_CPU:e})",
                 s.q, s.k, s.rows, tbytes as f64 / 1e6, copies, rows_chk.len());
        if !(worst_cpu < TOL_CPU) {
            println!("  FAIL {arg}: the default config does not match the CPU reference");
            failed += 1;
            report.push(json!({"shape": arg, "quant": format!("{:?}", s.q), "k": s.k, "rows": s.rows, "status": "FAIL default vs CPU", "cpu_rel": worst_cpu}));
            for b in ws { h.free(b)?; }
            h.free(w0)?; h.free(dx)?; h.free(y)?;
            continue;
        }
        if crate::flag(a, "--batch") {
            batch_cost(&ks, &h, &s, &|c| wp(c % copies), &x, (reps, rep_ms), (&e0, &e1))?;
            for b in ws { h.free(b)?; }
            h.free(w0)?; h.free(dx)?; h.free(y)?; h.free(xq.q)?; h.free(xq.d)?;
            continue;
        }
        let mut rows_out = vec![];
        let mut best: [Option<(f64, (u32, u32, u32))>; 2] = [None, None];
        let mut def_us = 0f64;
        let cfgs: Vec<(u32, u32, u32)> = std::iter::once(def).chain(gemv::TPRS.iter().flat_map(|&t| gemv::NWS.iter().flat_map(move |&w|
            gemv::UNRS.iter().filter(|&&u| u % 100 != 99).map(move |&u| (t, w, u))))).collect();
        let mut seen = std::collections::HashSet::new();
        for cfg in cfgs {
            if !seen.insert(cfg) { continue; }
            // launch once into a cleared y; "not compiled" is skipped
            h.h2d(&y, &vec![0xFFu8; s.rows * 4])?; // NaN pattern: a kernel that writes nothing is caught
            if let Err(e) = run(&ks, &h, &s, cfg, w0.ptr, &xq, &y) {
                let m = format!("{e:#}");
                if m.contains("not compiled") { continue; }
                println!("  {cfg:?}: REJECT launch: {m}");
                rows_out.push(json!({"cfg": [cfg.0, cfg.1, cfg.2], "status": "REJECT launch", "error": m}));
                continue;
            }
            let yc = match read_y() { Ok(v) => v, Err(e) => { println!("  {cfg:?}: REJECT launch: {e:#}"); rows_out.push(json!({"cfg": [cfg.0, cfg.1, cfg.2], "status": "REJECT launch"})); continue; } };
            let finite = yc.iter().all(|v| v.is_finite());
            let bits = yc.iter().zip(&yd).all(|(a, b)| a.to_bits() == b.to_bits());
            let maxrel = yc.iter().zip(&yd).fold(0f64, |m, (&a, &b)| m.max((a as f64 - b as f64).abs())) / ymax;
            if !finite || !(maxrel <= TOL_CFG) {
                println!("  {cfg:?}: REJECT output (finite {finite}, max rel {maxrel:.2e})");
                rows_out.push(json!({"cfg": [cfg.0, cfg.1, cfg.2], "status": "REJECT output", "finite": finite, "max_rel": if maxrel.is_finite() { json!(maxrel) } else { Value::Null }}));
                continue;
            }
            // timing: warm-up, estimate, then reps batches
            let mut i = 0usize;
            let mut call = || -> Result<()> { let c = i % copies; i += 1; run(&ks, &h, &s, cfg, wp(c), &xq, &y) };
            for _ in 0..copies.max(20) { call()?; }
            h.record(&e0)?; for _ in 0..20 { call()?; } h.record(&e1)?;
            let est = (h.elapsed(&e0, &e1)? as f64 / 20.0).max(1e-4);
            for _ in 0..((200.0 / est) as usize).min(100000) { call()?; }
            let iters = ((rep_ms / est) as usize).clamp(20, 20000);
            let mut us = vec![];
            for _ in 0..reps {
                h.record(&e0)?; for _ in 0..iters { call()?; } h.record(&e1)?;
                us.push(h.elapsed(&e0, &e1)? as f64 * 1000.0 / iters as f64);
            }
            us.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let med = us[us.len() / 2];
            let gbs = tbytes as f64 / med / 1e3;
            if cfg == def { def_us = med; }
            let st = if bits { "OK-BITS" } else { "OK-NUM" };
            let k = if bits { 0 } else { 1 };
            if best[k].is_none_or(|(b, _)| med < b) { best[k] = Some((med, cfg)); }
            println!("  {cfg:?}: {st:7} max rel {maxrel:.1e}  median {med:9.2} us {gbs:7.1} GB/s{}", if cfg == def { "  (default)" } else { "" });
            rows_out.push(json!({"cfg": [cfg.0, cfg.1, cfg.2], "status": st, "max_rel": maxrel, "us": med, "gbs": gbs, "default": cfg == def}));
        }
        let fmt = |b: &Option<(f64, (u32, u32, u32))>| b.map(|(us, c)| json!({"cfg": [c.0, c.1, c.2], "us": us, "gain_pct": 100.0 * (def_us - us) / def_us}));
        for (k, lab) in [(0, "OK-BITS"), (1, "OK-NUM")] {
            if let Some((us, c)) = best[k] { println!("  best {lab}: {c:?} {us:.2} us ({:+.1} % vs default {def_us:.2} us)", 100.0 * (def_us - us) / def_us); }
        }
        report.push(json!({"shape": arg, "quant": format!("{:?}", s.q), "kname": s.q.kname(), "k": s.k, "rows": s.rows, "bytes": tbytes, "cpu_rel": worst_cpu,
                           "default": {"cfg": [def.0, def.1, def.2], "us": def_us}, "best_bits": fmt(&best[0]), "best_num": fmt(&best[1]), "configs": rows_out}));
        for b in ws { h.free(b)?; }
        h.free(w0)?; h.free(dx)?; h.free(y)?;
        h.free(xq.q)?; h.free(xq.d)?;
    }
    if let Some(f) = opt(a, "--out") {
        std::fs::write(f, serde_json::to_string_pretty(&json!({"tool": "xtx dense-gemv-sweep", "model": pos[2], "shapes": report}))? + "\n")?;
        println!("wrote {f}");
    }
    if failed > 0 { bail!("{failed} shape(s): the default config does not match the CPU reference"); }
    Ok(())
}

/// f16 bits of a value in the normal range of f16 (rounded to zero; test data only)
fn f16_trunc(v: f32) -> u16 {
    let (b, e) = (v.to_bits(), (v.to_bits() >> 23 & 0xFF) as i32 - 112);
    if e <= 0 { 0 } else { ((b >> 16 & 0x8000) | (e as u32) << 10 | (b >> 13 & 0x3FF)) as u16 }
}
/// --batch 1: the time of the default GEMV over 1 to 8 tokens (gemvb_raw: the verify batch of speculative decoding) and the
/// check that each token's result is bit-exact equal to the one-token GEMV
fn batch_cost(ks: &QKernels, h: &Hip, s: &Shape, wp: &dyn Fn(usize) -> *mut std::ffi::c_void, x: &[f32], (reps, rep_ms): (usize, f64),
              (e0, e1): (&crate::core::hip::Event, &crate::core::hip::Event)) -> Result<()> {
    const NB: usize = 8;
    let xs: Vec<f32> = (0..NB).flat_map(|b| x.iter().enumerate().map(move |(i, v)| v * (1.0 + ((i + 3 * b) % 7) as f32 * 0.1))).collect();
    let dx = h.alloc(xs.len() * 4)?;
    h.h2d(&dx, &bytes_of(&xs))?;
    let xq = ks.alloc_xq(h, xs.len())?;
    ks.quantize(h, &dx, &xq)?;
    let y = h.alloc(NB * s.rows * 4)?;
    let o = |p: *mut std::ffi::c_void, n: usize| unsafe { (p as *mut u8).add(n) as *mut std::ffi::c_void };
    let call = |c: usize, nb: usize| ks.gemvb_raw(h, s.q, wp(c), s.k, s.rows, xq.q.ptr, xq.d.ptr, y.ptr, nb, s.k, s.rows);
    let read = || -> Result<Vec<u8>> { h.sync()?; let mut b = vec![0u8; NB * s.rows * 4]; h.d2h(&mut b, &y)?; Ok(b) };
    let mut want = vec![];
    for b in 0..NB {
        ks.gemvb_raw(h, s.q, wp(0), s.k, s.rows, o(xq.q.ptr, b * s.k), o(xq.d.ptr, b * s.k / 8), y.ptr, 1, s.k, s.rows)?;
        want.extend_from_slice(&read()?[..s.rows * 4]);
    }
    let mut one = 0.0;
    for nb in 1..=NB {
        h.h2d(&y, &vec![0xFFu8; NB * s.rows * 4])?;
        let launches = call(0, nb)?;
        let same = read()?[..nb * s.rows * 4] == want[..nb * s.rows * 4];
        let time = |n: usize| -> Result<f64> { h.record(e0)?; for i in 0..n { call(i, nb)?; } h.record(e1)?; Ok(h.elapsed(e0, e1)? as f64 * 1000.0 / n as f64) };
        time(20)?;
        let n = ((rep_ms * 1000.0 / time(20)?) as usize).clamp(20, 20000);
        let mut us: Vec<f64> = (0..reps).map(|_| time(n)).collect::<Result<_>>()?;
        us.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let med = us[us.len() / 2];
        if nb == 1 { one = med; }
        println!("  {nb} tokens: {med:9.2} us = {:.2}x one token, {launches} launches, {}", med / one, if same { "bit-exact" } else { "DIFFERENT" });
    }
    // @model muse begin
    // the 16-token products: against the prefill GEMM (the same f16 values, another order of the sum), and the same bits in each batch
    let mm = super::muse::spec::Mm16::load(h)?;
    let gm = crate::core::gemm::Gemm::load(h)?;
    const NM: usize = 16;
    let x16: Vec<u8> = (0..NM * s.k).flat_map(|i| f16_trunc(xs[i % xs.len()] * if i >= xs.len() { 0.7 } else { 1.0 }).to_le_bytes()).collect();
    let (dx16, y0, y1) = (h.alloc(x16.len())?, h.alloc(NM * s.rows * 4)?, h.alloc(NM * s.rows * 4)?);
    h.h2d(&dx16, &x16)?;
    let rd = |b: &DevBuf| -> Result<Vec<f32>> { h.sync()?; let mut v = vec![0u8; NM * s.rows * 4]; h.d2h(&mut v, b)?; Ok(f32s(&v)) };
    gm.gemm(h, s.q, wp(0), s.k, s.rows / 128 * 128, dx16.ptr, s.k, y0.ptr, s.rows, NM)?; // (the vocabulary is not a multiple of 128: the last rows are 0)
    let m = |c: usize| super::model::Mat { w: wp(c), q: s.q, k: s.k, rows: s.rows };
    mm.run(h, &m(0), dx16.ptr, s.k, y1.ptr, s.rows, NM)?;
    let (a0, a1) = (rd(&y0)?, rd(&y1)?);
    let top = a0.iter().fold(0f32, |m, v| m.max(v.abs()));
    let worst = a0.iter().zip(&a1).enumerate().filter(|(i, _)| i % s.rows < s.rows / 128 * 128).fold(0f32, |m, (_, (a, b))| m.max((a - b).abs())) / top;
    for t in [1usize, 2, 4, 8, 16] {
        h.memset(&y1, 0)?;
        mm.run(h, &m(0), dx16.ptr, s.k, y1.ptr, s.rows, t)?;
        let same = rd(&y1)?[..t * s.rows].iter().zip(&a1).all(|(a, b)| a.to_bits() == b.to_bits());
        let time = |n: usize| -> Result<f64> { h.record(e0)?; for i in 0..n { mm.run(h, &m(i), dx16.ptr, s.k, y1.ptr, s.rows, t)?; } h.record(e1)?; Ok(h.elapsed(e0, e1)? as f64 * 1000.0 / n as f64) };
        time(20)?;
        let n = ((rep_ms * 1000.0 / time(20)?) as usize).clamp(20, 20000);
        let mut us: Vec<f64> = (0..reps).map(|_| time(n)).collect::<Result<_>>()?;
        us.sort_by(|a, b| a.partial_cmp(b).unwrap());
        println!("  mm16 {t} tokens: {:9.2} us = {:.2}x one token, {}, {worst:.1e} from the GEMM", us[us.len() / 2], us[us.len() / 2] / one, if same { "same bits" } else { "DIFFERENT" });
    }
    for b in [dx16, y0, y1] { h.free(b)?; }
    // @model muse end
    h.free(dx)?; h.free(xq.q)?; h.free(xq.d)?; h.free(y)?;
    Ok(())
}

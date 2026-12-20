//! Tier 1: GPU kernel parity against CPU references on small random inputs (no model weights, no model load).
//! Every test is #[ignore] (Tier 0 stays GPU-free). Run: tools/test_all.sh --gpu, or inside the dev container
//!   cargo test --release -- --ignored --test-threads=1 gpu_
//! Guards (a GPU page fault can freeze the machine): small sizes; every host index array is range-checked before upload;
//! every output buffer has a 64 KiB guard zone filled with a sentinel that must be unchanged after the launch (catches
//! out-of-bounds writes inside the allocation); a hipMalloc failure means the GPU is busy (the test fails with a note,
//! it never retries in a loop). Tolerances are per kernel, see TOL_* and docs/TESTING.md; each test prints the measured
//! worst error so a drift is visible before it fails.
use super::qref;
use super::util::{f16_to_f32, f32_to_f16, Rng};
use crate::core::hip::{Args, DevBuf, Hip};
use crate::core::prefill::PK;
use crate::core::quant::gemv::{GemvArgs, QKernels};
use std::sync::Mutex;

// Tolerances: measured worst value on the first run (2026-12-18, RX 7900 XTX, ROCm 10.2) in brackets, limit about 10x above.
/// dequant: bit-exact [0 for all 13 types]
/// GEMV with q8 activations vs the exact dot of the GPU's own q8 activations: f32 summation order only [2.9e-8]
const TOL_GEMV_Q8: f64 = 3e-7;
/// GEMV (q8 activations) vs the dot with the unquantised f32 activations: the q8 rounding of x (<= 1/254 per value) [1.2e-3]
const TOL_GEMV_F32X: f64 = 1e-2;
/// f32-activation GEMV (F32 / F16 / BF16 weights) vs f64 [2.2e-8]
const TOL_GEMVF: f64 = 3e-7;
/// WMMA GEMM (f16 X, weights dequantised to f16 in the kernel) vs f64 with the f16-rounded weights: f32 accumulation [1.3e-6]
const TOL_GEMM: f64 = 1e-5;
/// GEMM with the f16 output (XTX_Q4_F16EPI) vs the f32-output GEMM rounded to f16: at most 1 f16 ulp
const TOL_GEMM_H_ULP: i32 = 1;
/// GDN sequential scan (gdn_scan_b, f32) vs f64; chunked WY scan (gdn_scan_c, f16 operands) vs f64; relative to max |o|
/// [1.4e-7 / 5.5e-4]
const TOL_GDN_SEQ: f64 = 2e-6;
const TOL_GDN_CHUNK: f64 = 5e-3;

const GUARD: usize = 64 << 10;
const SENT: u8 = 0xA5;
static GPU_LOCK: Mutex<()> = Mutex::new(());

struct G { h: Hip }
impl G {
    fn new() -> G {
        for f in ["kernels/dequant.hsaco", "kernels/gemv.hsaco", "kernels/gemm.hsaco", "kernels/attn_q4.hsaco", "kernels/prefill_q4.hsaco", "kernels/sample.hsaco", "kernels/q4.hsaco"] {
            assert!(std::path::Path::new(f).exists(), "{f} missing: build the kernels first (./build.sh)");
        }
        let h = Hip::new().expect("HIP init failed (no GPU / no ROCm runtime?)");
        let (free, _) = h.mem_info().unwrap();
        assert!(free > (256 << 20), "GPU busy: only {} MiB free (another process holds the VRAM); run when the GPU is free", free >> 20);
        G { h }
    }
    fn up(&self, b: &[u8]) -> DevBuf {
        let d = self.h.alloc(b.len().max(4)).unwrap_or_else(|e| panic!("hipMalloc {} bytes failed ({e}): GPU busy?", b.len()));
        if !b.is_empty() { self.h.h2d(&d, b).unwrap(); }
        d
    }
    /// output buffer of n bytes + guard zone, all filled with the sentinel
    fn out(&self, n: usize) -> DevBuf {
        let d = self.h.alloc(n + GUARD).unwrap_or_else(|e| panic!("hipMalloc failed ({e}): GPU busy?"));
        self.h.memset(&d, SENT).unwrap();
        d
    }
    /// read n bytes back and check the guard zone after them
    fn down(&self, d: &DevBuf, n: usize, what: &str) -> Vec<u8> {
        self.h.sync().unwrap();
        let mut b = vec![0u8; n + GUARD];
        self.h.d2h(&mut b, d).unwrap();
        assert!(b[n..].iter().all(|&x| x == SENT), "{what}: write beyond the output buffer (guard zone changed)");
        b.truncate(n);
        b
    }
    fn f32s(&self, d: &DevBuf, n: usize, what: &str) -> Vec<f32> { self.down(d, n * 4, what).chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect() }
    fn i32s(&self, d: &DevBuf, n: usize, what: &str) -> Vec<i32> { self.down(d, n * 4, what).chunks_exact(4).map(|c| i32::from_le_bytes(c.try_into().unwrap())).collect() }
}
fn fb(v: &[f32]) -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() }
fn ib(v: &[i32]) -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() }
fn hb(v: &[u16]) -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() }

#[test]
#[ignore = "GPU"]
fn gpu_dequant_matches_cpu_reference() {
    let _l = GPU_LOCK.lock().unwrap();
    let g = G::new();
    let ks = QKernels::load(&g.h).unwrap();
    let mut r = Rng::new(101);
    for q in qref::KERNEL_TYPES {
        let (be, _) = q.block();
        let n = 8192; // elements
        let raw = qref::random_blocks(q, n / be, &mut r);
        let want = qref::dequant(q, &raw);
        let w = g.up(&raw);
        let y = g.out(n * 4);
        ks.dequant(&g.h, q, w.ptr, &y, n / 32).unwrap();
        let got = g.f32s(&y, n, &format!("dequant {q:?}"));
        let mut worst = 0f64;
        for i in 0..n {
            let (a, b) = (got[i] as f64, want[i] as f64);
            let e = (a - b).abs() / b.abs().max(1e-30);
            assert!(got[i].to_bits() == want[i].to_bits() || (a == 0.0 && b == 0.0), "dequant {q:?} element {i}: gpu {a} cpu {b} (not bit-exact)");
            worst = worst.max(e);
        }
        eprintln!("dequant {q:?}: {n} values, worst rel {worst:.1e}");
    }
}

#[test]
#[ignore = "GPU"]
fn gpu_quantize_q8_activations() {
    let _l = GPU_LOCK.lock().unwrap();
    let g = G::new();
    let ks = QKernels::load(&g.h).unwrap();
    let mut r = Rng::new(7);
    let n = 4096;
    let mut x: Vec<f32> = (0..n).map(|_| r.f32() * 3.0).collect();
    x[64..96].iter_mut().for_each(|v| *v = 0.0); // an all-zero block
    let dx = g.up(&fb(&x));
    let xq = ks.alloc_xq(&g.h, n).unwrap();
    ks.quantize(&g.h, &dx, &xq).unwrap();
    g.h.sync().unwrap();
    let mut q = vec![0u8; n]; g.h.d2h(&mut q, &xq.q).unwrap();
    let mut d = vec![0u8; n / 8]; g.h.d2h(&mut d, &xq.d).unwrap();
    let d: Vec<f32> = d.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
    for b in 0..n / 32 {
        let amax = x[32 * b..32 * b + 32].iter().fold(0f32, |m, v| m.max(v.abs()));
        assert!((d[b] - amax / 127.0).abs() <= 1e-6 * amax, "block {b}: scale {} vs {}", d[b], amax / 127.0);
        for i in 32 * b..32 * b + 32 {
            let back = q[i] as i8 as f32 * d[b];
            assert!((back - x[i]).abs() <= 0.5 * d[b] * (1.0 + 1e-5) + 1e-30, "element {i}: {} -> {back}", x[i]);
        }
    }
}

/// rows r = 0..nrows of expert e: CPU dots (f64) with x; returns (dot, sum |w x|) per row
fn cpu_rows(w: &[f32], k: usize, nrows: usize, e: usize, x: &[f64]) -> Vec<(f64, f64)> {
    (0..nrows).map(|rr| {
        let row = &w[(e * nrows + rr) * k..(e * nrows + rr + 1) * k];
        row.iter().zip(x).fold((0.0, 0.0), |(s, a), (&wv, &xv)| (s + wv as f64 * xv, a + (wv as f64 * xv).abs()))
    }).collect()
}

#[test]
#[ignore = "GPU"]
fn gpu_gemv_matches_cpu_reference() {
    let _l = GPU_LOCK.lock().unwrap();
    let g = G::new();
    let ks = QKernels::load(&g.h).unwrap();
    let mut r = Rng::new(202);
    let nrows = 128;
    for q in qref::KERNEL_TYPES {
        for k in [512usize, 2048] {
            for (nexp, ids) in [(1usize, vec![]), (4, vec![3i32, 0, 2])] {
                let (be, bb) = q.block();
                let row_bytes = k / be * bb;
                let raw = qref::random_blocks(q, nexp * nrows * k / be, &mut r);
                let wf = qref::dequant(q, &raw);
                let nslots = ids.len().max(1);
                assert!(ids.iter().all(|&e| (e as usize) < nexp), "expert id out of range");
                // MoE: one x per slot (x_stride = k); dense: shared x
                let x: Vec<f32> = (0..k * nslots).map(|_| r.f32()).collect();
                let w = g.up(&raw);
                let dids = g.up(&ib(&ids));
                let dx = g.up(&fb(&x));
                let dy = g.out(nslots * nrows * 4);
                let ga = GemvArgs { w: w.ptr, k, nrows, expert_stride: row_bytes * nrows, ids: if ids.is_empty() { crate::core::quant::gemv::null() } else { dids.ptr },
                                    nslots, x_stride: if nslots > 1 { k } else { 0 } };
                let float = crate::core::quant::gemv::is_float(q);
                let xq_host: Option<(Vec<i8>, Vec<f32>)>;
                if float {
                    ks.gemv_f32x(&g.h, q, &ga, &dx, &dy).unwrap();
                    xq_host = None;
                } else {
                    let xq = ks.alloc_xq(&g.h, x.len()).unwrap();
                    ks.quantize(&g.h, &dx, &xq).unwrap();
                    ks.gemv(&g.h, q, QKernels::default_cfg(q, k), &ga, &xq, &dy).unwrap();
                    g.h.sync().unwrap();
                    let mut qb = vec![0u8; x.len()]; g.h.d2h(&mut qb, &xq.q).unwrap();
                    let mut db = vec![0u8; x.len() / 8]; g.h.d2h(&mut db, &xq.d).unwrap();
                    xq_host = Some((qb.iter().map(|&v| v as i8).collect(), db.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()));
                }
                let y = g.f32s(&dy, nslots * nrows, &format!("gemv {q:?}"));
                let (mut w_q8, mut w_f32) = (0f64, 0f64);
                for s in 0..nslots {
                    let e = if ids.is_empty() { 0 } else { ids[s] as usize };
                    let xs = &x[s * k..(s + 1) * k];
                    let xf: Vec<f64> = xs.iter().map(|&v| v as f64).collect();
                    let exact = cpu_rows(&wf, k, nrows, e, &xf);
                    let q8 = xq_host.as_ref().map(|(qv, dv)| {
                        let xd: Vec<f64> = (0..k).map(|i| qv[s * k + i] as f64 * dv[(s * k + i) / 32] as f64).collect();
                        cpu_rows(&wf, k, nrows, e, &xd)
                    });
                    for rr in 0..nrows {
                        let got = y[s * nrows + rr] as f64;
                        let (ex, mag) = exact[rr];
                        let ef = (got - ex).abs() / mag.max(1e-20);
                        w_f32 = w_f32.max(ef);
                        match &q8 {
                            Some(q8) => { let (d8, m8) = q8[rr]; let e8 = (got - d8).abs() / m8.max(1e-20); w_q8 = w_q8.max(e8);
                                          assert!(e8 <= TOL_GEMV_Q8, "gemv {q:?} K={k} slot {s} row {rr}: gpu {got} ref(q8 x) {d8} rel {e8:.2e}"); }
                            None => assert!(ef <= TOL_GEMVF, "gemvf {q:?} K={k} slot {s} row {rr}: gpu {got} ref {ex} rel {ef:.2e}"),
                        }
                        if q8.is_some() { assert!(ef <= TOL_GEMV_F32X, "gemv {q:?} K={k} row {rr}: rel {ef:.2e} vs f32 x"); }
                    }
                }
                eprintln!("gemv {q:?} K={k} experts={nexp} slots={nslots}: worst rel vs q8-x ref {w_q8:.1e}, vs f32-x ref {w_f32:.1e}");
            }
        }
    }
}

/// CPU GEMM reference: Y[r][n] = sum_k Xrow(r)[k] * f16(W[n][k]); returns (value, sum |.|)
fn cpu_gemm(wf: &[f32], k: usize, nrows: usize, x16: &[u16], xrow: impl Fn(usize) -> usize, m: usize) -> Vec<(f64, f64)> {
    let wh: Vec<f64> = wf.iter().map(|&v| f16_to_f32(f32_to_f16(v)) as f64).collect();
    let xf: Vec<f64> = x16.iter().map(|&v| f16_to_f32(v) as f64).collect();
    let mut out = vec![(0.0, 0.0); m * nrows];
    for rr in 0..m {
        let xr = &xf[xrow(rr) * k..(xrow(rr) + 1) * k];
        for n in 0..nrows {
            let w = &wh[n * k..(n + 1) * k];
            out[rr * nrows + n] = w.iter().zip(xr).fold((0.0, 0.0), |(s, a), (a1, b1)| (s + a1 * b1, a + (a1 * b1).abs()));
        }
    }
    out
}

#[test]
#[ignore = "GPU"]
fn gpu_gemm_matches_cpu_reference() {
    let _l = GPU_LOCK.lock().unwrap();
    let g = G::new();
    let pk = PK::load(&g.h).unwrap();
    let mut r = Rng::new(303);
    let (k, nrows) = (512usize, 256usize);
    for q in crate::core::prefill::GEMM_TYPES {
        let (be, bb) = q.block();
        let exp_bytes = nrows * k / be * bb;
        let raw = qref::random_blocks(q, 2 * nrows * k / be, &mut r); // 2 experts
        let wf = qref::dequant(q, &raw);
        let w = g.up(&raw);
        for (m, bm) in [(100usize, 64u32), (100, 128), (300, 256)] {
            let x16: Vec<u16> = (0..m * k).map(|_| f32_to_f16(r.f32())).collect();
            let dx = g.up(&hb(&x16));
            let dy = g.out(m * nrows * 4);
            pk.gemm(&g.h, q, w.ptr, 0, k, nrows, dx.ptr, k, std::ptr::null_mut(), dy.ptr, nrows, m, std::ptr::null_mut(), std::ptr::null_mut(), 0, bm).unwrap();
            let y = g.f32s(&dy, m * nrows, &format!("gemm {q:?}"));
            let refv = cpu_gemm(&wf[..nrows * k], k, nrows, &x16, |rr| rr, m);
            let mut worst = 0f64;
            for i in 0..m * nrows {
                let e = (y[i] as f64 - refv[i].0).abs() / refv[i].1.max(1e-20);
                worst = worst.max(e);
                assert!(e <= TOL_GEMM, "gemm {q:?} m={m} bm={bm} element {i}: gpu {} ref {} rel {e:.2e}", y[i], refv[i].0);
            }
            eprintln!("gemm {q:?} K={k} N={nrows} M={m} bm={bm}: worst rel {worst:.1e}");
            // f16 output (XTX_Q4_F16EPI): the f32 result rounded to f16, within 1 ulp
            if bm != 256 && pk.has_h(Some(q), bm) {
                let dh = g.out(m * nrows * 2);
                pk.gemm_h(&g.h, q, w.ptr, 0, k, nrows, dx.ptr, k, std::ptr::null_mut(), dh.ptr, nrows, m, std::ptr::null_mut(), std::ptr::null_mut(), 0, bm).unwrap();
                let yh: Vec<u16> = g.down(&dh, m * nrows * 2, "gemm_h").chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect();
                for i in 0..m * nrows {
                    let d = (yh[i] as i32 - f32_to_f16(y[i]) as i32).abs();
                    assert!(d <= TOL_GEMM_H_ULP, "gemm_h {q:?} bm={bm} element {i}: {:#06x} vs f16(f32 out) {:#06x}", yh[i], f32_to_f16(y[i]));
                }
            }
            if bm == 256 { continue; }
            // gate/up GEMM with the swiglu epilogue: y16[r][d] = f16(silu(g) * u), W = [gate rows 0..H | up rows H..2H]
            let hh = nrows / 2;
            let ds = g.out(m * hh * 2);
            pk.gemm_sw(&g.h, q, w.ptr, 0, k, nrows, dx.ptr, k, std::ptr::null_mut(), ds.ptr, hh, m, std::ptr::null_mut(), std::ptr::null_mut(), 0, bm).unwrap();
            let ys: Vec<u16> = g.down(&ds, m * hh * 2, "gemm_sw").chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect();
            for rr in 0..m {
                for d in 0..hh {
                    let (gt, up) = (y[rr * nrows + d], y[rr * nrows + hh + d]);
                    let want = f32_to_f16(gt / (1.0 + (-gt).exp()) * up);
                    assert!((ys[rr * hh + d] as i32 - want as i32).abs() <= 2, "gemm_sw {q:?} bm={bm} row {rr} col {d}: {:#06x} vs {want:#06x}", ys[rr * hh + d]);
                }
            }
            // grouped (MoE): rows gathered through xrows (reversed), two tiles lists on expert 1 via the expert stride
            let xrows: Vec<i32> = (0..m as i32).rev().collect();
            let split = 37.min(m);
            let mut tl: Vec<i32> = vec![];
            for (r0, len) in [(0usize, split), (split, m - split)] { let mut o = 0; while o < len { let c = (len - o).min(bm as usize); tl.extend([1, (r0 + o) as i32, c as i32]); o += c; } }
            assert!(tl.chunks(3).all(|t| t[0] < 2 && t[1] >= 0 && (t[1] + t[2]) as usize <= m), "tile list out of range");
            let nt = tl.len() / 3;
            let (dxr, dtl, dnt) = (g.up(&ib(&xrows)), g.up(&ib(&tl)), g.up(&ib(&[nt as i32])));
            let dg = g.out(m * nrows * 4);
            pk.gemm(&g.h, q, w.ptr, exp_bytes, k, nrows, dx.ptr, k, dxr.ptr, dg.ptr, nrows, m, dtl.ptr, dnt.ptr, nt + 3, bm).unwrap();
            let yg = g.f32s(&dg, m * nrows, "gemm grouped");
            let refg = cpu_gemm(&wf[nrows * k..], k, nrows, &x16, |rr| xrows[rr] as usize, m);
            let mut worst = 0f64;
            for i in 0..m * nrows {
                let e = (yg[i] as f64 - refg[i].0).abs() / refg[i].1.max(1e-20);
                worst = worst.max(e);
                assert!(e <= TOL_GEMM, "grouped gemm {q:?} bm={bm} element {i}: gpu {} ref {} rel {e:.2e}", yg[i], refg[i].0);
            }
            eprintln!("gemm {q:?} grouped (expert 1, gathered rows) bm={bm}: worst rel {worst:.1e}");
        }
    }
}

#[test]
#[ignore = "GPU"]
fn gpu_argmax_rows_ties_and_infinities() {
    let _l = GPU_LOCK.lock().unwrap();
    let g = G::new();
    let m = g.h.load_module(&std::fs::read("kernels/sample.hsaco").unwrap()).unwrap();
    let kern = g.h.kernel(&m, "q4_argmax_rows").unwrap();
    let mut r = Rng::new(9);
    let n = 248320; // the vocabulary size
    let rows = 6;
    let mut x: Vec<f32> = (0..rows * n).map(|_| r.f32()).collect();
    x[n + 5] = 2.0; x[n + 200000] = 2.0;                               // row 1: tie -> lower index
    x[2 * n..3 * n].iter_mut().for_each(|v| *v = f32::NEG_INFINITY); x[2 * n + 777] = -1e30; // row 2: all -inf but one
    x[3 * n..4 * n].iter_mut().for_each(|v| *v = 0.25);              // row 3: all equal -> 0
    x[4 * n + n - 1] = 9.0;                                           // row 4: the last element
    x[5 * n + 12345] = f32::INFINITY;                                 // row 5: +inf
    let want: Vec<i32> = (0..rows).map(|rr| {
        let row = &x[rr * n..(rr + 1) * n];
        let mut best = 0; for i in 1..n { if row[i] > row[best] { best = i; } } best as i32
    }).collect();
    assert_eq!(&want[1..], &[5, 777, 0, (n - 1) as i32, 12345]);
    let dx = g.up(&fb(&x));
    let out = g.out(rows * 4);
    g.h.run(&kern, (rows as u32, 1, 1), 1024, &mut Args::new().buf(&dx).i32(n as i32).buf(&out)).unwrap();
    assert_eq!(g.i32s(&out, rows, "argmax"), want);
}

#[test]
#[ignore = "GPU"]
fn gpu_moe_route_top8() {
    let _l = GPU_LOCK.lock().unwrap();
    let g = G::new();
    let pk = PK::load(&g.h).unwrap();
    let mut r = Rng::new(11);
    let (t, ld) = (37usize, 264usize);
    let mut lg: Vec<f32> = (0..t * ld).map(|_| r.f32() * 4.0).collect();
    for e in [3usize, 9, 17] { lg[ld + e] = 5.0; } // token 1: tied logits -> lower index first
    lg[2 * ld..2 * ld + 256].iter_mut().for_each(|v| *v = 0.0); // token 2: all equal
    let dl = g.up(&fb(&lg));
    let (di, dw) = (g.out(t * 8 * 4), g.out(t * 9 * 4));
    g.h.run(&pk.route, (t.div_ceil(8) as u32, 1, 1), 256, &mut Args::new().buf(&dl).i32(ld as i32).buf(&di).buf(&dw).i32(t as i32)).unwrap();
    let (ids, wts) = (g.i32s(&di, t * 8, "route ids"), g.f32s(&dw, t * 9, "route wts"));
    for tk in 0..t {
        let row = &lg[tk * ld..tk * ld + 256];
        let mx = row.iter().cloned().fold(f32::NEG_INFINITY, f32::max) as f64;
        let p: Vec<f64> = row.iter().map(|&v| (v as f64 - mx).exp()).collect();
        let z: f64 = p.iter().sum();
        let mut idx: Vec<usize> = (0..256).collect();
        idx.sort_by(|&a, &b| p[b].partial_cmp(&p[a]).unwrap().then(a.cmp(&b)));
        let top = &idx[..8];
        assert_eq!(ids[tk * 8..tk * 8 + 8].iter().map(|&v| v as usize).collect::<Vec<_>>(), top, "token {tk}: routed experts");
        let s: f64 = top.iter().map(|&e| p[e] / z).sum();
        for (j, &e) in top.iter().enumerate() {
            let want = p[e] / z / s.max(6.103515625e-5);
            assert!((wts[tk * 9 + j] as f64 - want).abs() <= 1e-5 * want.max(1e-3), "token {tk} weight {j}: {} vs {want}", wts[tk * 9 + j]);
        }
        let sg = 1.0 / (1.0 + (-(lg[tk * ld + 256] as f64)).exp());
        assert!((wts[tk * 9 + 8] as f64 - sg).abs() < 1e-6, "token {tk}: shared-expert gate");
    }
}

/// QSA indexer top-k selection (decode q4_idx_select, batched q4b_idx_select) against the selection rule: the topk largest
/// pool scores (ties to the lower index) in index order, plus the incomplete tail pool (port of the removed qsa-select-test)
#[test]
#[ignore = "GPU"]
fn gpu_qsa_topk_select() {
    let _l = GPU_LOCK.lock().unwrap();
    let g = G::new();
    let m = g.h.load_module(&std::fs::read("kernels/q4.hsaco").unwrap()).unwrap();
    let (ks, kb) = (g.h.kernel(&m, "q4_idx_select").unwrap(), g.h.kernel(&m, "q4b_idx_select").unwrap());
    let topk = 512usize;
    let ctx = 262144usize;
    let (lds, nw, nt) = (ctx / 4, ctx / 128, 4usize);
    let scores = g.out(nt * lds * 4);
    let sel = g.out(4 * 520);
    let mask = g.out(nt * nw * 4);
    let mut r = Rng::new(5);
    let mut checked = 0;
    for &nvis in &[300usize, 512, 513, 4097, 40000, 65535] {
        for dist in 0..5 {
            let rows: Vec<Vec<f32>> = (0..nt).map(|_| (0..lds).map(|_| {
                let x = (r.f32() + 1.0) * 0.5;
                match dist { 0 => x * 2.0, 1 => (x * 8.0).floor() * 0.25, 2 => if x < 0.5 { 0.0 } else { x }, 3 => 0.75, _ => (x * 40.0 - 20.0).exp2() }
            }).collect()).collect();
            g.h.h2d(&scores, &rows.iter().flat_map(|row| fb(row)).collect::<Vec<u8>>()).unwrap();
            let pos0 = 4 * (nvis - nt + 1) - 1 + 2;
            assert!((pos0 + nt + 1) / 4 <= lds, "position beyond the score rows");
            let refsel = |rr: usize| -> (Vec<usize>, usize) {
                let pos = pos0 + rr;
                let nv = (pos + 1) >> 2;
                let u: Vec<u32> = rows[rr][..nv].iter().map(|v| v.to_bits()).collect();
                let mut idx: Vec<usize> = (0..nv).collect();
                if nv > topk {
                    let mut s = u.clone(); s.sort_unstable_by(|x, y| y.cmp(x));
                    let th = s[topk - 1];
                    let mut take_eq = topk - u.iter().filter(|&&x| x > th).count();
                    idx = (0..nv).filter(|&i| u[i] > th || (u[i] == th && { let ok = take_eq > 0; if ok { take_eq -= 1; } ok })).collect();
                }
                (idx, (pos + 1) & 3)
            };
            let posb = g.up(&ib(&[pos0 as i32]));
            g.h.run(&ks, (1, 1, 1), 1024, &mut Args::new().buf(&scores).buf(&posb).i32(topk as i32).buf(&sel)).unwrap();
            let sv = g.i32s(&sel, 520, "q4_idx_select");
            let (ri, tail) = refsel(0);
            let mut want: Vec<i32> = ri.iter().map(|&i| i as i32).collect();
            if tail > 0 { want.push(((pos0 + 1) >> 2) as i32); }
            let n = sv[0] as usize;
            assert!(n == want.len() && sv[1] as usize == 4 * ri.len() + tail - 1 && sv[2..2 + n.min(518)] == want[..],
                    "q4_idx_select pools {nvis} dist {dist}: n {n} vs {}", want.len());
            g.h.run(&kb, (nt as u32, 1, 1), 1024, &mut Args::new().buf(&scores).i32(lds as i32).buf(&posb).i32(0).i32(topk as i32).buf(&mask).i32(nw as i32)).unwrap();
            let mb = g.down(&mask, nt * nw * 4, "q4b_idx_select");
            let mv: Vec<u32> = mb.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
            for rr in 0..nt {
                let (ri, _) = refsel(rr);
                let nv = (pos0 + rr + 1) >> 2;
                let mut want = vec![0u32; nw];
                if nv <= topk { want.iter_mut().for_each(|w| *w = 0xffff_ffff); } else { for &i in &ri { want[i >> 5] |= 1 << (i & 31); } }
                assert!(mv[rr * nw..(rr + 1) * nw] == want[..], "q4b_idx_select pools {nv} dist {dist} row {rr}");
            }
            checked += 1;
        }
    }
    eprintln!("qsa select: {checked} cases (decode + batched) match the CPU rule");
}

/// attention prep (attn_prep_b): per-head RMSNorm of q and k, NEOX RoPE on the first n_rot dims (partial rotary), the q
/// scale, the KV cache store (f16 K / f16 V "hh" and q8_0 V "hq", device layout k_off / v_off)
#[test]
#[ignore = "GPU"]
fn gpu_attn_prep_norm_rope_kv_store() {
    let _l = GPU_LOCK.lock().unwrap();
    let g = G::new();
    let pk = PK::load(&g.h).unwrap();
    let mut r = Rng::new(13);
    const D: usize = 256; const NH: usize = 16; const NKV: usize = 2;
    let (t, ld, ctx, pos0, n_rot) = (5usize, 9216usize, 256usize, 97usize, 64usize);
    let (eps, base, qscale) = (1e-6f32, 1e7f32, 0.0625f32);
    let theta_scale = base.powf(-2.0 / n_rot as f32);
    let qkv: Vec<f32> = (0..t * ld).map(|_| r.f32() * 2.0).collect();
    let qnw: Vec<f32> = (0..D).map(|_| 1.0 + 0.5 * r.f32()).collect();
    let knw: Vec<f32> = (0..D).map(|_| 1.0 + 0.5 * r.f32()).collect();
    let k_off = |j: usize, d: usize| ((j >> 2) << 10) + ((d >> 4) << 6) + ((j & 3) << 4) + (d & 15);
    let v_off = |j: usize, d: usize| ((j >> 2) << 10) + ((d >> 4) << 6) + ((d & 15) << 2) + (j & 3);
    let v_sc_off = |j: usize, d: usize| ((j >> 2) << 5) + ((d >> 5) << 2) + (j & 3);
    let norm_rope = |x: &[f32], w: &[f32], pos: usize| -> Vec<f64> {
        let ss: f64 = x.iter().map(|&v| v as f64 * v as f64).sum();
        let y: Vec<f64> = (0..D).map(|i| x[i] as f64 / (ss / D as f64 + eps as f64).sqrt() * w[i] as f64).collect();
        let half = n_rot / 2;
        (0..D).map(|i| if i >= n_rot { y[i] } else {
            let th = pos as f64 * (theta_scale as f64).powi((i % half) as i32);
            if i < half { y[i] * th.cos() - y[i + half] * th.sin() } else { y[i - half] * th.sin() + y[i] * th.cos() }
        }).collect()
    };
    for vq8 in [0, 1] {
        let hsk = ctx * 512;
        let hsv = if vq8 == 1 { ctx * 272 } else { ctx * 512 };
        let (dq, dqnw, dknw) = (g.up(&fb(&qkv)), g.up(&fb(&qnw)), g.up(&fb(&knw)));
        let (kc, vc, q16) = (g.out(NKV * hsk), g.out(NKV * hsv), g.out(t * NH * D * 2));
        let posb = g.up(&ib(&[pos0 as i32]));
        assert!(pos0 + t <= ctx);
        g.h.run(&pk.prep_b, ((NH + NKV) as u32, t as u32, 1), 256, &mut Args::new().buf(&dq).i32(ld as i32).buf(&dqnw).buf(&dknw).buf(&kc).buf(&vc).buf(&posb)
            .i32(ctx as i32).buf(&q16).i64(crate::core::prefill::fb(qscale)).i64(crate::core::prefill::fb(eps)).i64(crate::core::prefill::fb(theta_scale)).i32(n_rot as i32)
            .i64(hsk as i64).i64(hsv as i64).i32(0).i32(vq8).i32(0).i32(0)).unwrap();
        let qh: Vec<u16> = g.down(&q16, t * NH * D * 2, "q16").chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect();
        let kb = g.down(&kc, NKV * hsk, "k cache");
        let vb = g.down(&vc, NKV * hsv, "v cache");
        let h16 = |b: &[u8], i: usize| f16_to_f32(u16::from_le_bytes([b[2 * i], b[2 * i + 1]])) as f64;
        let mut worst = 0f64;
        for tk in 0..t {
            let pos = pos0 + tk;
            let row = &qkv[tk * ld..(tk + 1) * ld];
            for hd in 0..NH {
                let want = norm_rope(&row[hd * 2 * D..hd * 2 * D + D], &qnw, pos);
                for i in 0..D {
                    let (got, w) = (f16_to_f32(qh[(tk * NH + hd) * D + i]) as f64, want[i] * qscale as f64);
                    let e = (got - w).abs(); worst = worst.max(e / w.abs().max(1e-3));
                    assert!(e <= 2e-3 * w.abs() + 1e-4, "q16 tok {tk} head {hd} dim {i}: {got} vs {w}");
                }
            }
            for kv in 0..NKV {
                let kw = norm_rope(&row[NH * 2 * D + kv * D..NH * 2 * D + (kv + 1) * D], &knw, pos);
                let kh = &kb[kv * hsk..(kv + 1) * hsk];
                let vh = &vb[kv * hsv..(kv + 1) * hsv];
                let v = &row[NH * 2 * D + 2 * D + kv * D..NH * 2 * D + 2 * D + (kv + 1) * D];
                for i in 0..D {
                    let got = h16(kh, k_off(pos, i));
                    assert!((got - kw[i]).abs() <= 2e-3 * kw[i].abs() + 1e-4, "k tok {tk} kv {kv} dim {i}: {got} vs {}", kw[i]);
                    let gv = if vq8 == 1 {
                        let d = h16(&vh[ctx * 256..], v_sc_off(pos, i));
                        (vh[v_off(pos, i)] as i8) as f64 * d
                    } else { h16(vh, v_off(pos, i)) };
                    let amax = v[i / 32 * 32..i / 32 * 32 + 32].iter().fold(0f32, |a, b| a.max(b.abs())) as f64;
                    let tol = if vq8 == 1 { 0.51 * amax / 127.0 + 1e-3 * amax } else { 1e-3 * v[i].abs() as f64 };
                    assert!((gv - v[i] as f64).abs() <= tol, "v ({}) tok {tk} kv {kv} dim {i}: {gv} vs {}", if vq8 == 1 { "q8" } else { "f16" }, v[i]);
                }
            }
        }
        eprintln!("attn_prep V {}: q/k norm + partial RoPE (n_rot {n_rot} of {D}) worst rel {worst:.1e}", if vq8 == 1 { "q8_0" } else { "f16" });
    }
}

/// Gated DeltaNet prefill scan: gdn_scan_b (sequential, f32) and gdn_scan_c (chunked WY, f16 operands) against the f64
/// recurrence: S = g S + k delta^T with delta = beta (v - g S k), o = (g S q + delta (k.q)) / sqrt(128), per v head
/// (32 heads of 128, k head = h % 16), from a random initial state
#[test]
#[ignore = "GPU"]
fn gpu_gdn_scan_matches_recurrence() {
    let _l = GPU_LOCK.lock().unwrap();
    let g = G::new();
    let pk = PK::load(&g.h).unwrap();
    let mut r = Rng::new(17);
    let t = 70usize; // > 64: two full WY chunks + a tail
    let unit = |r: &mut Rng| { let v: Vec<f32> = (0..128).map(|_| r.f32()).collect(); let n = v.iter().map(|x| x * x).sum::<f32>().sqrt(); v.into_iter().map(|x| x / n).collect::<Vec<f32>>() };
    let qn: Vec<f32> = (0..t * 16).flat_map(|_| unit(&mut r)).collect();
    let kn: Vec<f32> = (0..t * 16).flat_map(|_| unit(&mut r)).collect();
    let kq: Vec<f32> = (0..t * 16).map(|i| (0..128).map(|j| kn[i * 128 + j] * qn[i * 128 + j]).sum()).collect();
    let v: Vec<f32> = (0..t * 4096).map(|_| r.f32()).collect();
    let eg: Vec<f32> = (0..t * 32).map(|_| 0.75 + 0.25 * (r.f32() + 1.0) * 0.5).collect();
    let beta: Vec<f32> = (0..t * 32).map(|_| (r.f32() + 1.0) * 0.5).collect();
    let s0: Vec<f32> = (0..32 * 128 * 128).map(|_| r.f32() * 0.1).collect();
    // f64 reference
    let mut s: Vec<f64> = s0.iter().map(|&x| x as f64).collect();
    let mut o_ref = vec![0f64; t * 32 * 128];
    for tk in 0..t {
        for h in 0..32 {
            let kh = h % 16;
            let k = &kn[(tk * 16 + kh) * 128..][..128];
            let q = &qn[(tk * 16 + kh) * 128..][..128];
            let (gg, b, kqv) = (eg[tk * 32 + h] as f64, beta[tk * 32 + h] as f64, kq[tk * 16 + kh] as f64);
            for j in 0..128 {
                let st = &mut s[(h * 128 + j) * 128..][..128];
                let dk: f64 = st.iter().zip(k).map(|(a, &b)| a * b as f64).sum();
                let dq: f64 = st.iter().zip(q).map(|(a, &b)| a * b as f64).sum();
                let delta = (v[tk * 4096 + h * 128 + j] as f64 - gg * dk) * b;
                for i in 0..128 { st[i] = gg * st[i] + k[i] as f64 * delta; }
                o_ref[(tk * 32 + h) * 128 + j] = (gg * dq + delta * kqv) / 128f64.sqrt();
            }
        }
    }
    let omax = o_ref.iter().fold(0f64, |a, b| a.max(b.abs()));
    let smax = s.iter().fold(0f64, |a, b| a.max(b.abs()));
    for (name, kern, tol) in [("gdn_scan_b", &pk.gscan, TOL_GDN_SEQ), ("gdn_scan_c", &pk.gscan_c, TOL_GDN_CHUNK)] {
        let (dq, dk, dkq, dv, de, db) = (g.up(&fb(&qn)), g.up(&fb(&kn)), g.up(&fb(&kq)), g.up(&fb(&v)), g.up(&fb(&eg)), g.up(&fb(&beta)));
        let st = g.out(s0.len() * 4);
        g.h.h2d(&st, &fb(&s0)).unwrap();
        let par = g.up(&ib(&[0]));
        let o = g.out(t * 32 * 128 * 4);
        g.h.run(kern, (32, 4, 1), 256, &mut Args::new().buf(&dq).buf(&dk).buf(&dkq).buf(&dv).buf(&de).buf(&db).buf(&st).buf(&par).i64(0).i32(t as i32).buf(&o)).unwrap();
        let og = g.f32s(&o, t * 32 * 128, name);
        let sg = g.f32s(&st, s0.len(), name);
        let eo = og.iter().zip(&o_ref).fold(0f64, |a, (&x, &y)| a.max((x as f64 - y).abs())) / omax;
        let es = sg.iter().zip(&s).fold(0f64, |a, (&x, &y)| a.max((x as f64 - y).abs())) / smax;
        eprintln!("{name}: T={t}, max |o - ref| / max|o| {eo:.1e}, final state {es:.1e} (tolerance {tol:.0e})");
        assert!(eo <= tol && es <= tol, "{name}: output error {eo:.2e}, state error {es:.2e} > {tol:.0e}");
    }
}

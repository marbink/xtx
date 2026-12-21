//! Tier 1 (GPU, #[ignore]): the dense kernels (kernels/models/dense/common/dense.hip) against CPU references, through the launch
//! code of the forward pass (models::dense::kernels). Run: `cargo test --release -- --ignored --test-threads=1 gpu_dense_`
//! (part of tools/test_all.sh --gpu).
//! Guards (a GPU page fault can freeze the machine): small sizes first; every buffer (inputs too) has a 64 KiB guard zone
//! BEFORE and AFTER it, filled with a sentinel that must be unchanged after the launch; the KV caches are filled with the
//! sentinel and only the slots that a launch must write may change; token ids and positions are range-checked on the
//! host; a hipMalloc failure means the GPU is busy (the test fails with a note, no retry).
use super::super::qref;
use super::super::util::{f16_to_f32, f32_to_f16, Rng};
use crate::core::gguf::QType;
use crate::core::hip::{DevBuf, Hip};
use crate::core::rope::{llama3_freq_factors, theta_scale, Llama3Scaling};
use crate::models::dense::kernels::{AttnArgs, DnKernels, RopeArgs};
use std::ffi::c_void;
use std::sync::Mutex;

// Tolerances: measured worst value of the first run (2026-12-21, RX 7900 XTX) in brackets, limit about 10x above
// (docs/TESTING.md).
/// RMSNorm vs f64: f32 sum of squares in another order, one rsqrt, two multiplications [1.3e-7]
const TOL_NORM: f64 = 2e-6;
/// RoPE vs the f32 angle of the CPU (same formula): the GPU powf / cosf / sinf differ by a few ulp of the angle (an angle
/// of 4000 rad has an ulp of 2.4e-4); relative to |x0| + |x1| of the pair. K also has the f16 rounding (4.9e-4).
/// [Q 1.0e-4 at position 4000, K 3.7e-4]
const TOL_ROPE_Q: f64 = 1e-3;
const TOL_ROPE_K: f64 = 3e-3;
/// SwiGLU vs f64 (expf), relative [1.6e-7]
const TOL_SWIGLU: f64 = 2e-6;
/// decode attention vs f64, relative to sum_j p_j |V_j| / sum_j p_j: f32 sums of up to 4096 terms (bound n * 2^-24 = 2.4e-4
/// for one split of 4096 tokens; the measured errors are far smaller) [5.9e-7]
const TOL_ATTN: f64 = 6e-6;
/// f16 output of the prefill attention: one f16 rounding (at most 2^-11 = 4.9e-4 relative) on top of the f32 error; relative to
/// |v| + 0.01 * mean p |V| (no 10x margin is possible over a rounding bound)
const TOL_F16: f64 = 6e-4;
/// LM head soft cap vs f64 tanh of the same f32 argument, relative to max(|y|, 1e-3 cap): tanhf (a few ulp) and one
/// product [1.7e-7]
const TOL_SOFTCAP: f64 = 2e-6;

/// the smallest normal f16 (2^-14): below it the f16 rounding error is absolute (at most 2^-25)
const F16_MIN_NORMAL: f64 = 6.103515625e-5;

const GUARD: usize = 64 << 10;
const SENT: u8 = 0xA5;
static LOCK: Mutex<()> = Mutex::new(());

/// a device buffer of n bytes with a guard zone before and after it
struct Gb { d: DevBuf, n: usize }
impl Gb { fn p(&self) -> *mut c_void { unsafe { (self.d.ptr as *mut u8).add(GUARD) as *mut c_void } } }

struct Dg { h: Hip }
impl Dg {
    fn new() -> Dg {
        assert!(std::path::Path::new("kernels/dense.hsaco").exists(), "kernels/dense.hsaco missing: build the kernels first (./build.sh)");
        let h = Hip::new().expect("HIP init failed (no GPU / no ROCm runtime?)");
        let (free, _) = h.mem_info().unwrap();
        assert!(free > (256 << 20), "GPU busy: only {} MiB free (another process holds the VRAM); run when the GPU is free", free >> 20);
        Dg { h }
    }
    fn buf(&self, n: usize) -> Gb {
        let d = self.h.alloc(n + 2 * GUARD).unwrap_or_else(|e| panic!("hipMalloc {} bytes failed ({e}): GPU busy?", n + 2 * GUARD));
        self.h.memset(&d, SENT).unwrap();
        Gb { d, n }
    }
    fn up(&self, b: &[u8]) -> Gb { let g = self.buf(b.len()); self.put(&g, b); g }
    fn put(&self, g: &Gb, b: &[u8]) { assert!(b.len() <= g.n); if !b.is_empty() { self.h.h2d_ptr(g.p(), b).unwrap(); } }
    /// all n bytes, after a check of both guard zones
    fn get(&self, g: &Gb, what: &str) -> Vec<u8> {
        self.h.sync().unwrap();
        let mut b = vec![0u8; g.n + 2 * GUARD];
        self.h.d2h(&mut b, &g.d).unwrap();
        assert!(b[..GUARD].iter().all(|&x| x == SENT), "{what}: write before the buffer (front guard zone changed)");
        assert!(b[GUARD + g.n..].iter().all(|&x| x == SENT), "{what}: write beyond the buffer (back guard zone changed)");
        b[GUARD..GUARD + g.n].to_vec()
    }
    fn f32s(&self, g: &Gb, what: &str) -> Vec<f32> { self.get(g, what).chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect() }
    fn free(&self, g: Gb) { self.h.free(g.d).unwrap(); }
}
fn fb(v: &[f32]) -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() }
fn ib(v: &[i32]) -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() }
fn hb(v: &[u16]) -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() }
fn null() -> *mut c_void { std::ptr::null_mut() }

#[test]
#[ignore = "GPU"]
fn gpu_dense_embed_q8_0() {
    let _l = LOCK.lock().unwrap();
    let g = Dg::new();
    let k = DnKernels::load(&g.h).unwrap();
    let mut r = Rng::new(61);
    for (n, n_vocab) in [(256usize, 7usize), (2048, 50)] {
        let raw = qref::random_blocks(QType::Q8_0, n_vocab * n / 32, &mut r);
        let table = qref::dequant(QType::Q8_0, &raw);
        let toks = [0i32, n_vocab as i32 - 1, 3, n_vocab as i32, -1]; // the last two are out of range: rows of zeros
        let (w, dt, y) = (g.up(&raw), g.up(&ib(&toks)), g.buf(toks.len() * n * 4));
        k.embed_q8_0(&g.h, w.p(), dt.p(), y.p(), n, n_vocab, toks.len()).unwrap();
        let got = g.f32s(&y, "dn_embed_q8_0");
        for (t, &id) in toks.iter().enumerate() {
            for i in 0..n {
                let want = if (0..n_vocab as i32).contains(&id) { table[id as usize * n + i] } else { 0.0 };
                assert!(got[t * n + i].to_bits() == want.to_bits(), "embed n={n} token {t} (id {id}) element {i}: gpu {} cpu {want}", got[t * n + i]);
            }
        }
        eprintln!("dn_embed_q8_0 n={n} vocab={n_vocab}: {} rows bit-exact (2 ids out of range -> zeros)", toks.len());
        for b in [w, dt, y] { g.free(b); }
    }
}

#[test]
#[ignore = "GPU"]
fn gpu_dense_embed_q4_k() {
    let _l = LOCK.lock().unwrap();
    let g = Dg::new();
    let k = DnKernels::load(&g.h).unwrap();
    let mut r = Rng::new(68);
    for (n, n_vocab) in [(256usize, 7usize), (6656, 9)] {
        let raw = qref::random_blocks(QType::Q4K, n_vocab * n / 256, &mut r);
        let table = qref::dequant(QType::Q4K, &raw);
        let toks = [0i32, n_vocab as i32 - 1, 3, 3, n_vocab as i32, -1, i32::MAX]; // the last three are out of range: rows of zeros
        let (w, dt, y) = (g.up(&raw), g.up(&ib(&toks)), g.buf(toks.len() * n * 4));
        k.embed_q4_k(&g.h, w.p(), dt.p(), y.p(), n, n_vocab, toks.len()).unwrap();
        let got = g.f32s(&y, "dn_embed_q4_k");
        for (t, &id) in toks.iter().enumerate() {
            for i in 0..n {
                let want = if (0..n_vocab as i32).contains(&id) { table[id as usize * n + i] } else { 0.0 };
                assert!(got[t * n + i].to_bits() == want.to_bits(), "embed q4_k n={n} token {t} (id {id}) element {i}: gpu {} cpu {want}", got[t * n + i]);
            }
        }
        eprintln!("dn_embed_q4_k n={n} vocab={n_vocab}: {} rows bit-exact (3 ids out of range -> zeros)", toks.len());
        for b in [w, dt, y] { g.free(b); }
    }
    assert!(k.embed_q4_k(&g.h, null(), null(), null(), 6656 + 32, 1, 1).is_err(), "n not a multiple of 256 must be refused");
}

#[test]
#[ignore = "GPU"]
fn gpu_dense_softcap() {
    let _l = LOCK.lock().unwrap();
    let g = Dg::new();
    let k = DnKernels::load(&g.h).unwrap();
    let mut r = Rng::new(69);
    let s = 0.19611613f32;
    for n in [37usize, 202048] {
        // logits of all sizes: small, around the cap, far in the saturation (|x s| up to 400)
        let x: Vec<f32> = (0..n).map(|i| r.f32() * [0.5f32, 30.0, 200.0, 2000.0][i % 4]).collect();
        for cap in [Some(20f32), None] {
            for inplace in [false, true] {
                let dx = g.up(&fb(&x));
                let dy = if inplace { None } else { Some(g.buf(n * 4)) };
                let yp = dy.as_ref().map(|b| b.p()).unwrap_or(dx.p());
                k.softcap(&g.h, dx.p(), yp, n, s, cap).unwrap();
                let y = g.f32s(dy.as_ref().unwrap_or(&dx), "dn_softcap");
                let mut worst = 0f64;
                for i in 0..n {
                    let a = x[i] * s;
                    match cap {
                        None => assert!(y[i].to_bits() == a.to_bits(), "softcap (no cap) element {i}: gpu {} cpu {a}", y[i]),
                        Some(c) => {
                            let want = c as f64 * ((a * (1.0 / c)) as f64).tanh();
                            let e = (y[i] as f64 - want).abs() / want.abs().max(1e-3 * c as f64);
                            worst = worst.max(e);
                            assert!(e <= TOL_SOFTCAP, "softcap element {i} (x {}): gpu {} cpu {want} rel {e:.2e}", x[i], y[i]);
                            assert!(y[i].abs() <= c, "softcap element {i}: |{}| above the cap", y[i]);
                        }
                    }
                }
                eprintln!("dn_softcap n={n} cap {cap:?} in-place {inplace}: worst rel {worst:.1e}");
                g.free(dx); if let Some(b) = dy { g.free(b); }
            }
        }
    }
    for bad in [0f32, -1.0, f32::INFINITY, f32::NAN] { assert!(k.softcap(&g.h, null(), null(), 1, s, Some(bad)).is_err(), "cap {bad} must be refused"); }
}

#[test]
#[ignore = "GPU"]
fn gpu_dense_rmsnorm() {
    let _l = LOCK.lock().unwrap();
    let g = Dg::new();
    let k = DnKernels::load(&g.h).unwrap();
    let mut r = Rng::new(62);
    let eps = 1e-5f32;
    for (n, rows) in [(64usize, 1usize), (2048, 3), (8192, 2)] {
        let x: Vec<f32> = (0..n * rows).map(|i| r.f32() * if i % 7 == 0 { 8.0 } else { 1.0 }).collect();
        let w: Vec<f32> = (0..n).map(|_| 1.0 + 0.5 * r.f32()).collect();
        let want: Vec<f64> = (0..rows).flat_map(|rr| {
            let xr = &x[rr * n..(rr + 1) * n];
            let ss: f64 = xr.iter().map(|&v| v as f64 * v as f64).sum();
            let sc = 1.0 / (ss / n as f64 + eps as f64).sqrt();
            xr.iter().zip(&w).map(move |(&v, &wv)| v as f64 * sc * wv as f64).collect::<Vec<_>>()
        }).collect();
        for inplace in [false, true] {
            let (dx, dw) = (g.up(&fb(&x)), g.up(&fb(&w)));
            let dy = if inplace { None } else { Some(g.buf(n * rows * 4)) };
            let yp = dy.as_ref().map(|b| b.p()).unwrap_or(dx.p());
            k.rmsnorm(&g.h, dx.p(), dw.p(), yp, n, rows, eps).unwrap();
            let got = g.f32s(dy.as_ref().unwrap_or(&dx), "dn_rmsnorm");
            let mut worst = 0f64;
            for i in 0..n * rows {
                let e = (got[i] as f64 - want[i]).abs() / want[i].abs().max(1e-6);
                worst = worst.max(e);
                assert!(e <= TOL_NORM, "rmsnorm n={n} in-place {inplace} element {i}: gpu {} cpu {} rel {e:.2e}", got[i], want[i]);
            }
            eprintln!("dn_rmsnorm n={n} rows={rows} in-place {inplace}: worst rel {worst:.1e}");
            g.free(dx); g.free(dw); if let Some(b) = dy { g.free(b); }
        }
    }
}

#[test]
#[ignore = "GPU"]
fn gpu_dense_rope_kv_store() {
    let _l = LOCK.lock().unwrap();
    let g = Dg::new();
    let k = DnKernels::load(&g.h).unwrap();
    let mut r = Rng::new(63);
    let base = 500000f32;
    let sc = Llama3Scaling { factor: 32.0, low_freq_factor: 1.0, high_freq_factor: 4.0, original_ctx: 8192.0 };
    // (head dim, query heads, KV heads, tokens, first position, KV slots, factors)
    let cases = [(64usize, 8usize, 2usize, 1usize, 0usize, 16usize, true), (64, 8, 2, 3, 5, 64, true), (64, 32, 8, 1, 4000, 4096, true),
                 (64, 8, 2, 2, 4000, 128, false), (128, 32, 2, 3, 77, 256, true), (128, 32, 2, 1, 3000, 4096, false)];
    for &(d, nh, nkv, t, pos0, kv_ctx, with_ff) in &cases {
        let n_rot = d;
        let ts = theta_scale(base, n_rot);
        let ff = llama3_freq_factors(base, n_rot, &sc);
        let (qs, ks) = (nh * d + 16, nkv * d + 8); // row strides with padding
        let q: Vec<f32> = (0..t * qs).map(|_| r.f32() * 2.0).collect();
        let kx: Vec<f32> = (0..t * ks).map(|_| r.f32() * 2.0).collect();
        let vx: Vec<f32> = (0..t * ks).map(|_| r.f32() * 2.0).collect();
        let cache = nkv * kv_ctx * d * 2;
        let (dq, dk, dv, dff, dpos) = (g.up(&fb(&q)), g.up(&fb(&kx)), g.up(&fb(&vx)), g.up(&fb(&ff)), g.up(&ib(&[pos0 as i32])));
        let (kc, vc) = (g.buf(cache), g.buf(cache));
        let a = RopeArgs { q: dq.p(), q_stride: qs, k: dk.p(), v: dv.p(), kv_stride: ks, kc: kc.p(), vc: vc.p(), kv_ctx, pos: dpos.p(),
                           ff: if with_ff { dff.p() } else { null() }, theta_scale: ts, n_rot, n_head: nh, n_kv: nkv, t };
        k.rope_kv(&g.h, d, &a).unwrap();
        let gq = g.f32s(&dq, "rope q");
        let (gk, gv) = (g.get(&kc, "k cache"), g.get(&vc, "v cache"));
        let h16 = |b: &[u8], i: usize| u16::from_le_bytes([b[2 * i], b[2 * i + 1]]);
        // the angle in f32 as the kernel: pos * theta_scale^i / ff[i]
        let ang = |pos: usize, i: usize| -> f64 { let mut th = pos as f32 * ts.powf(i as f32); if with_ff { th /= ff[i]; } th as f64 };
        let rot = |x: &[f32], pos: usize, i: usize| -> (f64, f64) {
            let (c, s) = (ang(pos, i).cos(), ang(pos, i).sin());
            let (x0, x1) = (x[2 * i] as f64, x[2 * i + 1] as f64);
            (x0 * c - x1 * s, x0 * s + x1 * c)
        };
        let (mut wq, mut wk) = (0f64, 0f64);
        let mut written = vec![false; nkv * kv_ctx * d];
        for tk in 0..t {
            let pos = pos0 + tk;
            let slot = pos % kv_ctx;
            for hd in 0..nh {
                let x = &q[tk * qs + hd * d..tk * qs + (hd + 1) * d];
                for i in 0..d / 2 {
                    let (r0, r1) = rot(x, pos, i);
                    let m = (x[2 * i].abs() + x[2 * i + 1].abs()) as f64;
                    let o = tk * qs + hd * d + 2 * i;
                    let e = (gq[o] as f64 - r0).abs().max((gq[o + 1] as f64 - r1).abs()) / m.max(1e-6);
                    wq = wq.max(e);
                    assert!(e <= TOL_ROPE_Q, "rope q d={d} pos {pos} head {hd} pair {i}: gpu ({}, {}) cpu ({r0}, {r1}) rel {e:.2e}", gq[o], gq[o + 1]);
                }
            }
            for hk in 0..nkv {
                let x = &kx[tk * ks + hk * d..tk * ks + (hk + 1) * d];
                for i in 0..d / 2 {
                    let (r0, r1) = rot(x, pos, i);
                    let m = (x[2 * i].abs() + x[2 * i + 1].abs()) as f64;
                    let o = (hk * kv_ctx + slot) * d + 2 * i;
                    let (k0, k1) = (f16_to_f32(h16(&gk, o)) as f64, f16_to_f32(h16(&gk, o + 1)) as f64);
                    let e = (k0 - r0).abs().max((k1 - r1).abs()) / m.max(1e-6);
                    wk = wk.max(e);
                    assert!(e <= TOL_ROPE_K, "rope k d={d} pos {pos} kv head {hk} pair {i}: gpu ({k0}, {k1}) cpu ({r0}, {r1}) rel {e:.2e}");
                    for j in 0..2 {
                        let want = f32_to_f16(vx[tk * ks + hk * d + 2 * i + j]);
                        assert_eq!(h16(&gv, o + j), want, "v store d={d} pos {pos} kv head {hk} dim {}", 2 * i + j);
                        written[o + j] = true;
                    }
                }
            }
        }
        // no other slot of the caches changed
        for (i, &w) in written.iter().enumerate() {
            if !w { assert!(gk[2 * i] == SENT && gk[2 * i + 1] == SENT && gv[2 * i] == SENT && gv[2 * i + 1] == SENT, "rope d={d}: cache element {i} written (not a slot of this launch)"); }
        }
        eprintln!("dn_rope_kv_d{d} heads {nh}/{nkv} T={t} pos {pos0} kv_ctx {kv_ctx} factors {with_ff}: worst q {wq:.1e}, k (f16) {wk:.1e}");
        for b in [dq, dk, dv, dff, dpos, kc, vc] { g.free(b); }
    }
}

/// a layer without RoPE (the Muse global layers: n_rot 0): Q is unchanged bit for bit, K and V are stored as f16 at slot
/// pos % kv_ctx, the same values at every position (no position encoding); no other cache slot changes
#[test]
#[ignore = "GPU"]
fn gpu_dense_rope_nope() {
    let _l = LOCK.lock().unwrap();
    let g = Dg::new();
    let k = DnKernels::load(&g.h).unwrap();
    let mut r = Rng::new(71);
    let (d, nh, nkv, kv_ctx) = (128usize, 32usize, 2usize, 64usize);
    let (qs, ks) = (nh * d, nkv * d);
    let q: Vec<f32> = (0..qs).map(|_| r.f32() * 2.0).collect();
    let kx: Vec<f32> = (0..ks).map(|_| r.f32() * 2.0).collect();
    let vx: Vec<f32> = (0..ks).map(|_| r.f32() * 2.0).collect();
    for pos in [0usize, 1, 63, 64, 1000, 100000] {
        let cache = nkv * kv_ctx * d * 2;
        let (dq, dk, dv, dpos) = (g.up(&fb(&q)), g.up(&fb(&kx)), g.up(&fb(&vx)), g.up(&ib(&[pos as i32])));
        let (kc, vc) = (g.buf(cache), g.buf(cache));
        let a = RopeArgs { q: dq.p(), q_stride: qs, k: dk.p(), v: dv.p(), kv_stride: ks, kc: kc.p(), vc: vc.p(), kv_ctx, pos: dpos.p(), ff: null(),
                           theta_scale: crate::core::rope::theta_scale(500000.0, d), n_rot: 0, n_head: nh, n_kv: nkv, t: 1 };
        k.rope_kv(&g.h, d, &a).unwrap();
        let gq = g.f32s(&dq, "nope q");
        assert!(gq.iter().zip(&q).all(|(a, b)| a.to_bits() == b.to_bits()), "nope pos {pos}: q changed");
        let (gk, gv) = (g.get(&kc, "k cache"), g.get(&vc, "v cache"));
        let slot = pos % kv_ctx;
        for hk in 0..nkv {
            for s in 0..kv_ctx {
                for i in 0..d {
                    let o = 2 * ((hk * kv_ctx + s) * d + i);
                    let (hk16, hv16) = (u16::from_le_bytes([gk[o], gk[o + 1]]), u16::from_le_bytes([gv[o], gv[o + 1]]));
                    if s == slot {
                        assert_eq!(hk16, f32_to_f16(kx[hk * d + i]), "nope pos {pos} kv head {hk} dim {i}: K");
                        assert_eq!(hv16, f32_to_f16(vx[hk * d + i]), "nope pos {pos} kv head {hk} dim {i}: V");
                    } else {
                        assert!(gk[o] == SENT && gk[o + 1] == SENT && gv[o] == SENT && gv[o + 1] == SENT, "nope pos {pos}: slot {s} written");
                    }
                }
            }
        }
        for b in [dq, dk, dv, dpos, kc, vc] { g.free(b); }
    }
    eprintln!("dn_rope_kv_d128 n_rot 0: q unchanged, K and V = f16 of the input at 6 positions (no position dependence)");
}

#[test]
#[ignore = "GPU"]
fn gpu_dense_swiglu_add() {
    let _l = LOCK.lock().unwrap();
    let g = Dg::new();
    let k = DnKernels::load(&g.h).unwrap();
    let mut r = Rng::new(64);
    for n in [37usize, 8192 + 37] {
        let a: Vec<f32> = (0..n).map(|_| r.f32() * 6.0).collect();
        let b: Vec<f32> = (0..n).map(|_| r.f32() * 3.0).collect();
        let (da, db, dy) = (g.up(&fb(&a)), g.up(&fb(&b)), g.buf(n * 4));
        k.swiglu(&g.h, da.p(), db.p(), dy.p(), n).unwrap();
        let y = g.f32s(&dy, "dn_swiglu");
        let mut worst = 0f64;
        for i in 0..n {
            let x = a[i] as f64;
            let want = x / (1.0 + (-x).exp()) * b[i] as f64;
            let e = (y[i] as f64 - want).abs() / want.abs().max(1e-6);
            worst = worst.max(e);
            assert!(e <= TOL_SWIGLU, "swiglu element {i}: gpu {} cpu {want} rel {e:.2e}", y[i]);
        }
        k.add(&g.h, da.p(), db.p(), da.p(), n).unwrap(); // in place: a += b
        let s = g.f32s(&da, "dn_add");
        for i in 0..n { assert!(s[i].to_bits() == (a[i] + b[i]).to_bits(), "add element {i}: gpu {} cpu {}", s[i], a[i] + b[i]); }
        eprintln!("dn_swiglu n={n}: worst rel {worst:.1e}; dn_add bit-exact");
        for x in [da, db, dy] { g.free(x); }
    }
}

/// f64 attention of one query head over the visible positions; returns per dimension (value, sum p|V| / sum p)
fn cpu_attn(q: &[f32], scale: f32, kc: &[u16], vc: &[u16], hk: usize, kv_ctx: usize, d: usize, p0: usize, pos: usize) -> Vec<(f64, f64)> {
    let qs: Vec<f64> = q.iter().map(|&v| (v * scale) as f64).collect();
    let row = |c: &[u16], p: usize| -> Vec<f64> { let o = (hk * kv_ctx + p % kv_ctx) * d; c[o..o + d].iter().map(|&x| f16_to_f32(x) as f64).collect() };
    let s: Vec<f64> = (p0..=pos).map(|p| row(kc, p).iter().zip(&qs).map(|(a, b)| a * b).sum()).collect();
    let m = s.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let w: Vec<f64> = s.iter().map(|x| (x - m).exp()).collect();
    let z: f64 = w.iter().sum();
    let mut out = vec![(0f64, 0f64); d];
    for (j, p) in (p0..=pos).enumerate() {
        let v = row(vc, p);
        for i in 0..d { out[i].0 += w[j] * v[i]; out[i].1 += w[j] * v[i].abs(); }
    }
    out.iter().map(|&(a, b)| (a / z, b / z)).collect()
}

#[test]
#[ignore = "GPU"]
fn gpu_dense_attn_decode() {
    let _l = LOCK.lock().unwrap();
    let g = Dg::new();
    let k = DnKernels::load(&g.h).unwrap();
    let mut r = Rng::new(65);
    let nkv = 2usize;
    // (head dim, group, KV slots, window, positions, splits, q magnitude, gate): global layers first (small positions
    // first), then window (ring) layers
    let cases: Vec<(usize, usize, usize, usize, Vec<usize>, Vec<usize>, f32, bool)> = vec![
        (64, 4, 64, 0, vec![0, 1, 31, 62, 63], vec![1, 3], 1.0, false),
        (64, 4, 4096, 0, vec![64, 255, 256, 1000, 4095], vec![1, 7, 32], 1.0, false),
        (64, 4, 4096, 0, vec![300, 4095], vec![16], 8.0, false),
        (64, 4, 128, 100, vec![50, 99, 100, 1000, 4000], vec![1, 5], 4.0, false),
        (128, 16, 64, 0, vec![0, 1, 15, 16, 63], vec![1, 3], 1.0, false),
        (128, 16, 4096, 0, vec![64, 257, 2048, 4095], vec![1, 7, 32], 4.0, false),
        (128, 16, 4096, 0, vec![1000], vec![8], 1.0, true),
        (128, 16, 2048, 2048, vec![2047, 2048, 3000], vec![8], 1.0, false),
        // the Muse window layers: window 2048, a ring of kv_ctx = window + ub (ub 64) slots, positions up to 3 x kv_ctx, gated
        (128, 16, 2048 + 64, 2048, vec![0, 2047, 2048, 2111, 2112, 2113, 5000, 3 * 2112 - 1, 3 * 2112], vec![1, 8], 1.0, true),
        (128, 16, 2048 + 64, 2048, vec![4321], vec![8, 32], 4.0, false),
    ];
    for (d, gq, kv_ctx, win, positions, splits, qmag, gated) in cases {
        let nh = nkv * gq;
        let kc: Vec<u16> = (0..nkv * kv_ctx * d).map(|_| f32_to_f16(r.f32())).collect();
        let vc: Vec<u16> = (0..nkv * kv_ctx * d).map(|_| f32_to_f16(r.f32())).collect();
        let (dk, dv) = (g.up(&hb(&kc)), g.up(&hb(&vc)));
        let scale = 1.0 / (d as f32).sqrt();
        for &pos in &positions {
            let q: Vec<f32> = (0..nh * d).map(|_| r.f32() * qmag).collect();
            let gate: Vec<f32> = (0..nh * d).map(|_| r.f32() * 4.0).collect();
            let p0 = if win > 0 { (pos + 1).saturating_sub(win) } else { 0 };
            assert!(pos - p0 + 1 <= kv_ctx, "case error: visible tokens exceed the KV slots");
            let want: Vec<Vec<(f64, f64)>> = (0..nh).map(|hq| cpu_attn(&q[hq * d..(hq + 1) * d], scale, &kc, &vc, hq / gq, kv_ctx, d, p0, pos)).collect();
            for &ns in &splits {
                let (dq, dpos, dg) = (g.up(&fb(&q)), g.up(&ib(&[pos as i32])), g.up(&fb(&gate)));
                let (op, ml, out) = (g.buf(nh * ns * d * 4), g.buf(nh * ns * 8), g.buf(nh * d * 4));
                let a = AttnArgs { q: dq.p(), kc: dk.p(), vc: dv.p(), kv_ctx, win, pos: dpos.p(), scale, op: op.p(), ml: ml.p(), ns, n_kv: nkv,
                                   gate: if gated { dg.p() } else { null() }, out: out.p() };
                k.attn_dec(&g.h, d, gq, &a).unwrap();
                let got = g.f32s(&out, "attention out");
                g.get(&op, "attention partials"); g.get(&ml, "attention m / l");
                let mut worst = 0f64;
                for hq in 0..nh {
                    for i in 0..d {
                        let (v, mag) = want[hq][i];
                        let v = if gated { v / (1.0 + (-(gate[hq * d + i] as f64)).exp()) } else { v };
                        let e = (got[hq * d + i] as f64 - v).abs() / mag.max(1e-6);
                        worst = worst.max(e);
                        assert!(e <= TOL_ATTN, "attn d={d} g={gq} kv_ctx {kv_ctx} win {win} pos {pos} splits {ns} head {hq} dim {i}: gpu {} cpu {v} rel {e:.2e}", got[hq * d + i]);
                    }
                }
                eprintln!("dn_attn_dec_d{d}_g{gq} kv_ctx {kv_ctx} win {win} pos {pos} splits {ns} q x{qmag}{}: worst rel {worst:.1e}", if gated { " gated" } else { "" });
                for b in [dq, dpos, dg, op, ml, out] { g.free(b); }
            }
        }
        g.free(dk); g.free(dv);
    }
}

/// the QK-norm of the batched prefill (dn_rmsnorm_heads, rows with a stride: Q heads, then K heads after an offset) gives
/// the values of dn_rmsnorm on each head row (the decode QK-norm), bit for bit; the V part and the padding are unchanged
#[test]
#[ignore = "GPU"]
fn gpu_dense_rmsnorm_heads() {
    let _l = LOCK.lock().unwrap();
    let g = Dg::new();
    let k = DnKernels::load(&g.h).unwrap();
    let mut r = Rng::new(72);
    let (d, nq, nk, t, eps) = (128usize, 32usize, 2usize, 5usize, 1e-5f32);
    let stride = nq * d + 2 * nk * d + 8; // Q, K, V of a fused QKV row and padding
    let x: Vec<f32> = (0..t * stride).map(|i| r.f32() * if i % 5 == 0 { 6.0 } else { 1.0 }).collect();
    let (wq, wk): (Vec<f32>, Vec<f32>) = ((0..d).map(|_| 1.0 + r.f32()).collect(), (0..d).map(|_| 1.0 + r.f32()).collect());
    let (dx, dwq, dwk) = (g.up(&fb(&x)), g.up(&fb(&wq)), g.up(&fb(&wk)));
    k.rmsnorm_heads(&g.h, dx.p(), stride, nq * d, dwq.p(), dwk.p(), nq, nk, d, t, eps).unwrap();
    let got = g.f32s(&dx, "dn_rmsnorm_heads");
    // the reference: dn_rmsnorm over the same rows copied to a contiguous buffer
    let rows_q: Vec<f32> = (0..t).flat_map(|z| x[z * stride..z * stride + nq * d].to_vec()).collect();
    let rows_k: Vec<f32> = (0..t).flat_map(|z| x[z * stride + nq * d..z * stride + nq * d + nk * d].to_vec()).collect();
    let (dq, dk) = (g.up(&fb(&rows_q)), g.up(&fb(&rows_k)));
    k.rmsnorm(&g.h, dq.p(), dwq.p(), dq.p(), d, t * nq, eps).unwrap();
    k.rmsnorm(&g.h, dk.p(), dwk.p(), dk.p(), d, t * nk, eps).unwrap();
    let (rq, rk) = (g.f32s(&dq, "rmsnorm q"), g.f32s(&dk, "rmsnorm k"));
    for z in 0..t {
        for i in 0..stride {
            let gv = got[z * stride + i];
            let want = if i < nq * d { rq[z * nq * d + i] } else if i < (nq + nk) * d { rk[z * nk * d + i - nq * d] } else { x[z * stride + i] };
            assert!(gv.to_bits() == want.to_bits(), "rmsnorm_heads token {z} element {i}: gpu {gv} want {want}");
        }
    }
    eprintln!("dn_rmsnorm_heads d={d} heads {nq}+{nk} T={t}: equal to dn_rmsnorm per head row, V and padding unchanged");
    for b in [dx, dwq, dwk, dq, dk] { g.free(b); }
}

#[test]
#[ignore = "GPU"]
fn gpu_dense_rmsnorm_h() {
    let _l = LOCK.lock().unwrap();
    let g = Dg::new();
    let k = DnKernels::load(&g.h).unwrap();
    let mut r = Rng::new(66);
    let (n, rows, eps) = (2048usize, 5usize, 1e-5f32);
    let x: Vec<f32> = (0..n * rows).map(|_| r.f32() * 3.0).collect();
    let w: Vec<f32> = (0..n).map(|_| 1.0 + 0.5 * r.f32()).collect();
    let (dx, dw, dy, dy16) = (g.up(&fb(&x)), g.up(&fb(&w)), g.buf(n * rows * 4), g.buf(n * rows * 2));
    k.rmsnorm(&g.h, dx.p(), dw.p(), dy.p(), n, rows, eps).unwrap();
    k.rmsnorm_h(&g.h, dx.p(), dw.p(), dy16.p(), n, rows, eps).unwrap();
    let y = g.f32s(&dy, "dn_rmsnorm");
    let y16 = g.get(&dy16, "dn_rmsnorm_h");
    for i in 0..n * rows {
        let h = u16::from_le_bytes([y16[2 * i], y16[2 * i + 1]]);
        assert_eq!(h, f32_to_f16(y[i]), "rmsnorm_h element {i}: {:#06x} vs f16 of the f32 kernel {:#06x}", h, f32_to_f16(y[i]));
    }
    eprintln!("dn_rmsnorm_h n={n} rows={rows}: equal to f16(dn_rmsnorm) for every element");
    for b in [dx, dw, dy, dy16] { g.free(b); }
}

#[test]
#[ignore = "GPU"]
fn gpu_dense_attn_prefill() {
    let _l = LOCK.lock().unwrap();
    let g = Dg::new();
    let k = DnKernels::load(&g.h).unwrap();
    let mut r = Rng::new(67);
    let nkv = 2usize;
    // (head dim, group, KV slots, first position, tokens, splits)
    for &(d, gq, kv_ctx, pos0, t, ns) in &[(64usize, 4usize, 64usize, 0usize, 5usize, 1usize), (64, 4, 1024, 0, 37, 2), (64, 4, 1024, 300, 70, 3),
                                           (128, 16, 512, 0, 9, 2), (128, 16, 512, 200, 33, 1)] {
        let nh = nkv * gq;
        let qs = nh * d + 3 * nkv * d; // the q row stride of the fused QKV output
        let kc: Vec<u16> = (0..nkv * kv_ctx * d).map(|_| f32_to_f16(r.f32())).collect();
        let vc: Vec<u16> = (0..nkv * kv_ctx * d).map(|_| f32_to_f16(r.f32())).collect();
        let q: Vec<f32> = (0..t * qs).map(|_| r.f32() * 2.0).collect();
        assert!(pos0 + t <= kv_ctx, "case error: positions beyond the KV slots");
        let scale = 1.0 / (d as f32).sqrt();
        let (dk, dv, dq, dpos) = (g.up(&hb(&kc)), g.up(&hb(&vc)), g.up(&fb(&q)), g.up(&ib(&[pos0 as i32])));
        let (op, ml, out) = (g.buf(t * nh * ns * d * 4), g.buf(t * nh * ns * 8), g.buf(t * nh * d * 2));
        let a = AttnArgs { q: dq.p(), kc: dk.p(), vc: dv.p(), kv_ctx, win: 0, pos: dpos.p(), scale, op: op.p(), ml: ml.p(), ns, n_kv: nkv, gate: null(), out: out.p() };
        k.attn_pre(&g.h, d, gq, &a, qs, t).unwrap();
        let got = g.get(&out, "prefill attention out");
        g.get(&op, "prefill attention partials"); g.get(&ml, "prefill attention m / l");
        let mut worst = 0f64;
        for z in 0..t {
            for hq in 0..nh {
                let want = cpu_attn(&q[z * qs + hq * d..z * qs + (hq + 1) * d], scale, &kc, &vc, hq / gq, kv_ctx, d, 0, pos0 + z);
                for i in 0..d {
                    let o = (z * nh + hq) * d + i;
                    let gv = f16_to_f32(u16::from_le_bytes([got[2 * o], got[2 * o + 1]])) as f64;
                    let (v, mag) = want[i];
                    let e = (gv - v).abs() / (v.abs() + mag * 0.01).max(1e-6);
                    worst = worst.max(e);
                    assert!(e <= TOL_F16, "attn_pre d={d} g={gq} pos {} head {hq} dim {i}: gpu {gv} cpu {v} rel {e:.2e}", pos0 + z);
                }
            }
        }
        eprintln!("dn_attn_pre_d{d}_g{gq} pos {pos0}..{} splits {ns}: worst rel (f16 out) {worst:.1e}", pos0 + t - 1);
        for b in [dk, dv, dq, dpos, op, ml, out] { g.free(b); }
    }
}

/// prefill attention of the Muse layers: d128/g16, window layers (window 2048, ring kv_ctx = window + ub) and global
/// layers, with and without the element-wise sigmoid gate (dn_attn_merge_pre_d128_gate). The ring holds the K / V of
/// position p in slot p % kv_ctx; kv_ctx >= window + T, so every position a token of the batch sees is in its slot.
#[test]
#[ignore = "GPU"]
fn gpu_dense_attn_prefill_window_gate() {
    let _l = LOCK.lock().unwrap();
    let g = Dg::new();
    let k = DnKernels::load(&g.h).unwrap();
    let mut r = Rng::new(70);
    let (nkv, d, gq) = (2usize, 128usize, 16usize);
    let nh = nkv * gq;
    // (KV slots, window, first position, tokens, splits, gate); small first
    let cases = [(64usize, 16usize, 0usize, 5usize, 1usize, true), (64 + 16, 64, 100, 16, 3, true), (512, 0, 200, 33, 2, true),
                 (2048 + 64, 2048, 0, 64, 8, true), (2048 + 64, 2048, 2048 - 20, 64, 8, true), (2048 + 64, 2048, 3 * 2112 - 30, 64, 8, true),
                 (2048 + 64, 2048, 5000, 64, 4, false)];
    for &(kv_ctx, win, pos0, t, ns, gated) in &cases {
        assert!(win == 0 && pos0 + t <= kv_ctx || win > 0 && win + t <= kv_ctx, "case error: the ring is too small for the batch");
        let qs = nh * d + 2 * nkv * d; // the q row stride of a fused QKV output
        let kc: Vec<u16> = (0..nkv * kv_ctx * d).map(|_| f32_to_f16(r.f32())).collect();
        let vc: Vec<u16> = (0..nkv * kv_ctx * d).map(|_| f32_to_f16(r.f32())).collect();
        let q: Vec<f32> = (0..t * qs).map(|_| r.f32() * 2.0).collect();
        let gate: Vec<f32> = (0..t * nh * d).map(|_| r.f32() * 4.0).collect();
        let scale = 1.0 / (d as f32).sqrt();
        let (dk, dv, dq, dpos, dg) = (g.up(&hb(&kc)), g.up(&hb(&vc)), g.up(&fb(&q)), g.up(&ib(&[pos0 as i32])), g.up(&fb(&gate)));
        let (op, ml, out) = (g.buf(t * nh * ns * d * 4), g.buf(t * nh * ns * 8), g.buf(t * nh * d * 2));
        let a = AttnArgs { q: dq.p(), kc: dk.p(), vc: dv.p(), kv_ctx, win, pos: dpos.p(), scale, op: op.p(), ml: ml.p(), ns, n_kv: nkv,
                           gate: if gated { dg.p() } else { null() }, out: out.p() };
        k.attn_pre(&g.h, d, gq, &a, qs, t).unwrap();
        let got = g.get(&out, "prefill attention out");
        g.get(&op, "prefill attention partials"); g.get(&ml, "prefill attention m / l");
        let mut worst = 0f64;
        for z in 0..t {
            let pos = pos0 + z;
            let p0 = if win > 0 { (pos + 1).saturating_sub(win) } else { 0 };
            for hq in 0..nh {
                let want = cpu_attn(&q[z * qs + hq * d..z * qs + (hq + 1) * d], scale, &kc, &vc, hq / gq, kv_ctx, d, p0, pos);
                for i in 0..d {
                    let o = (z * nh + hq) * d + i;
                    let gv = f16_to_f32(u16::from_le_bytes([got[2 * o], got[2 * o + 1]])) as f64;
                    let sg = if gated { 1.0 / (1.0 + (-(gate[o] as f64)).exp()) } else { 1.0 };
                    let (v, mag) = (want[i].0 * sg, want[i].1 * sg);
                    // gated outputs can be f16 subnormals (absolute spacing 2^-24): relative to at least 2^-14
                    let e = (gv - v).abs() / (v.abs() + mag * 0.01).max(F16_MIN_NORMAL);
                    worst = worst.max(e);
                    assert!(e <= TOL_F16, "attn_pre d128 kv_ctx {kv_ctx} win {win} pos {pos} gate {gated} head {hq} dim {i}: gpu {gv} cpu {v} rel {e:.2e}");
                }
            }
        }
        eprintln!("dn_attn_pre_d128_g16 kv_ctx {kv_ctx} win {win} pos {pos0}..{} splits {ns} gate {gated}: worst rel (f16 out) {worst:.1e}", pos0 + t - 1);
        for b in [dk, dv, dq, dpos, dg, op, ml, out] { g.free(b); }
    }
    // a gated prefill merge exists for head dim 128 only
    let a = AttnArgs { q: null(), kc: null(), vc: null(), kv_ctx: 64, win: 0, pos: null(), scale: 1.0, op: null(), ml: null(), ns: 1, n_kv: 2,
                       gate: std::ptr::NonNull::<c_void>::dangling().as_ptr(), out: null() };
    assert!(k.attn_pre(&g.h, 64, 4, &a, 0, 1).is_err(), "a gated d64 prefill must be refused before any launch");
}

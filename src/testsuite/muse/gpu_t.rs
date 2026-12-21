//! Tier 1 (GPU, #[ignore]): the Muse-Glimmer kernels (kernels/models/dense/muse/muse.hip: Q4_K embedding, soft cap, QK-norm
//! of the batched prefill; the fused decode kernels against the separate kernels they replace) against CPU references,
//! through the launch code of the forward pass (models::dense::muse::kernels), with the guarded buffers of the dense kernel tests (src/testsuite/dense/gpu_t.rs).
//! Run: `cargo test --release -- --ignored --test-threads=1 gpu_dense_` (part of tools/test_all.sh --gpu).
use super::super::dense::gpu_t::{fb, ib, null, Dg, Gb, LOCK};
use super::super::qref;
use super::super::util::Rng;
use crate::core::gguf::QType;
use crate::core::hip::DevBuf;
use crate::core::quant::gemv::QKernels;
use crate::models::dense::kernels::{DnKernels, RopeArgs};
use crate::models::dense::muse::kernels::MuseKernels;

/// LM head soft cap vs f64 tanh of the same f32 argument, relative to max(|y|, 1e-3 cap): tanhf (a few ulp) and one
/// product [1.7e-7]
const TOL_SOFTCAP: f64 = 2e-6;

#[test]
#[ignore = "GPU"]
fn gpu_dense_embed_q4_k() {
    let _l = LOCK.lock().unwrap();
    let g = Dg::new();
    let k = MuseKernels::load(&g.h).unwrap();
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
    let k = MuseKernels::load(&g.h).unwrap();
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

/// the QK-norm of the batched prefill (dn_rmsnorm_heads, rows with a stride: Q heads, then K heads after an offset) gives
/// the values of dn_rmsnorm on each head row (the decode QK-norm), bit for bit; the V part and the padding are unchanged
#[test]
#[ignore = "GPU"]
fn gpu_dense_rmsnorm_heads() {
    let _l = LOCK.lock().unwrap();
    let g = Dg::new();
    let (k, dn) = (MuseKernels::load(&g.h).unwrap(), DnKernels::load(&g.h).unwrap());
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
    dn.rmsnorm(&g.h, dq.p(), dwq.p(), dq.p(), d, t * nq, eps).unwrap();
    dn.rmsnorm(&g.h, dk.p(), dwk.p(), dk.p(), d, t * nk, eps).unwrap();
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


/// the reference of the fused decode kernels: the old sequence of separate launches (dense kernels and the core q8
/// quantisation) on copies of the same inputs
struct Q8Ref { qk: QKernels }
impl Q8Ref {
    fn new(g: &Dg) -> Q8Ref { Q8Ref { qk: QKernels::load(&g.h).unwrap() } }
    /// q8 of the f32 row at y (n values): (int8 values, scales as f32 bits)
    fn quant(&self, g: &Dg, y: &Gb, n: usize) -> (Vec<u8>, Vec<u32>) {
        let xq = self.qk.alloc_xq(&g.h, n).unwrap();
        self.qk.quantize(&g.h, &DevBuf { ptr: y.p(), bytes: n * 4 }, &xq).unwrap();
        g.h.sync().unwrap();
        let (mut q, mut d) = (vec![0u8; n], vec![0u8; n / 32 * 4]);
        g.h.d2h(&mut q, &xq.q).unwrap(); g.h.d2h(&mut d, &xq.d).unwrap();
        g.h.free(xq.q).unwrap(); g.h.free(xq.d).unwrap();
        (q, d.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect())
    }
}
fn bits(v: &[f32]) -> Vec<u32> { v.iter().map(|x| x.to_bits()).collect() }
fn q8_of(g: &Dg, xq: &Gb, xd: &Gb, n: usize) -> (Vec<u8>, Vec<u32>) {
    let q = g.get(xq, "xq")[..n].to_vec();
    let d = g.get(xd, "xd")[..n / 32 * 4].chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
    (q, d)
}

/// dn_norm_add_norm_q8 = dn_rmsnorm (post norm, in place) + dn_add + dn_rmsnorm (next norm) + quantize_q8, bit for bit:
/// the residual x and the q8 values and scales; add = false (the embedding norm, t = x) = dn_rmsnorm in place + the rest
#[test]
#[ignore = "GPU"]
fn gpu_dense_norm_add_norm_q8() {
    let _l = LOCK.lock().unwrap();
    let g = Dg::new();
    let (k, dn, rq) = (MuseKernels::load(&g.h).unwrap(), DnKernels::load(&g.h).unwrap(), Q8Ref::new(&g));
    let mut r = Rng::new(73);
    for n in [256usize, 6656, 8192] {
        for (add, alias) in [(true, false), (false, true), (false, false)] {
            let t: Vec<f32> = (0..n).map(|i| r.f32() * if i % 7 == 0 { 40.0 } else { 3.0 }).collect();
            let x: Vec<f32> = (0..n).map(|i| r.f32() * if i % 11 == 0 { 90.0 } else { 5.0 }).collect();
            let wt: Vec<f32> = (0..n).map(|_| 0.5 + r.f32()).collect();
            let wn: Vec<f32> = (0..n).map(|_| 0.5 + r.f32()).collect();
            let (et, en) = (1e-6f32, 1e-5f32);
            let (dwt, dwn) = (g.up(&fb(&wt)), g.up(&fb(&wn)));
            // reference
            let (rt, rx, ry) = (g.up(&fb(if alias { &x } else { &t })), g.up(&fb(&x)), g.buf(n * 4));
            dn.rmsnorm(&g.h, rt.p(), dwt.p(), rt.p(), n, 1, et).unwrap();
            if add { dn.add(&g.h, rx.p(), rt.p(), rx.p(), n).unwrap(); }
            let xs = if add { &rx } else { &rt };
            dn.rmsnorm(&g.h, xs.p(), dwn.p(), ry.p(), n, 1, en).unwrap();
            let want_x = bits(&g.f32s(xs, "ref x"));
            let want_q = rq.quant(&g, &ry, n);
            // fused
            let (ft, fx, xq, xd) = (g.up(&fb(&t)), g.up(&fb(&x)), g.buf(n), g.buf(n / 32 * 4));
            let tp = if alias { fx.p() } else { ft.p() };
            k.norm_add_norm_q8(&g.h, tp, dwt.p(), et, fx.p(), add, dwn.p(), en, xq.p(), xd.p(), n).unwrap();
            let got_x = bits(&g.f32s(&fx, "fused x"));
            let got_q = q8_of(&g, &xq, &xd, n);
            for i in 0..n { assert!(got_x[i] == want_x[i], "norm_add_norm_q8 n={n} add={add} alias={alias}: x[{i}] {:e} want {:e}", f32::from_bits(got_x[i]), f32::from_bits(want_x[i])); }
            assert!(got_q.0 == want_q.0, "norm_add_norm_q8 n={n} add={add} alias={alias}: q8 values differ");
            assert!(got_q.1 == want_q.1, "norm_add_norm_q8 n={n} add={add} alias={alias}: q8 scales differ");
            if !alias { assert!(bits(&g.f32s(&ft, "t")) == bits(&t), "norm_add_norm_q8: t must stay unchanged"); }
            eprintln!("dn_norm_add_norm_q8 n={n} add={add} t=x {alias}: x, q8 values and scales bit-equal to the separate kernels");
            for b in [dwt, dwn, rt, rx, ry, ft, fx, xq, xd] { g.free(b); }
        }
    }
    assert!(k.norm_add_norm_q8(&g.h, null(), null(), 0.0, null(), true, null(), 0.0, null(), null(), 6656 + 32).is_err(), "n % 256 != 0 must be refused");
    assert!(k.norm_add_norm_q8(&g.h, null(), null(), 0.0, null(), true, null(), 0.0, null(), null(), 8448).is_err(), "n > 8192 must be refused");
}

/// dn_swiglu_q8 = dn_swiglu + quantize_q8, bit for bit (q8 values and scales)
#[test]
#[ignore = "GPU"]
fn gpu_dense_swiglu_q8() {
    let _l = LOCK.lock().unwrap();
    let g = Dg::new();
    let (k, dn, rq) = (MuseKernels::load(&g.h).unwrap(), DnKernels::load(&g.h).unwrap(), Q8Ref::new(&g));
    let mut r = Rng::new(74);
    for n in [256usize, 19968] {
        let gv: Vec<f32> = (0..n).map(|i| r.f32() * if i % 13 == 0 { 30.0 } else { 4.0 }).collect();
        let uv: Vec<f32> = (0..n).map(|i| r.f32() * if i % 5 == 0 { 20.0 } else { 2.0 }).collect();
        let (dg, du, y, xq, xd) = (g.up(&fb(&gv)), g.up(&fb(&uv)), g.buf(n * 4), g.buf(n), g.buf(n / 32 * 4));
        dn.swiglu(&g.h, dg.p(), du.p(), y.p(), n).unwrap();
        let want = rq.quant(&g, &y, n);
        k.swiglu_q8(&g.h, dg.p(), du.p(), xq.p(), xd.p(), n).unwrap();
        let got = q8_of(&g, &xq, &xd, n);
        assert!(got.0 == want.0, "swiglu_q8 n={n}: q8 values differ");
        assert!(got.1 == want.1, "swiglu_q8 n={n}: q8 scales differ");
        eprintln!("dn_swiglu_q8 n={n}: q8 values and scales bit-equal to dn_swiglu + quantize_q8");
        for b in [dg, du, y, xq, xd] { g.free(b); }
    }
    assert!(k.swiglu_q8(&g.h, null(), null(), null(), null(), 19968 + 32).is_err(), "n % 256 != 0 must be refused");
}

/// dn_qk_norm_rope_kv_d128 = dn_rmsnorm_heads (one token) + dn_rope_kv_d128, bit for bit: Q, K, V of the fused QKV row and
/// the K and V caches; with RoPE (the window layers) and without (the global layers: n_rot 0)
#[test]
#[ignore = "GPU"]
fn gpu_dense_qk_norm_rope_kv() {
    let _l = LOCK.lock().unwrap();
    let g = Dg::new();
    let (k, dn) = (MuseKernels::load(&g.h).unwrap(), DnKernels::load(&g.h).unwrap());
    let mut r = Rng::new(75);
    let (d, nq, nk, kv_ctx, eps) = (128usize, 32usize, 2usize, 64usize, 1e-6f32);
    let qkv_n = (nq + 2 * nk) * d;
    let ts = 1e6f32.powf(-2.0 / d as f32);
    for (n_rot, pos) in [(128usize, 1000i32), (0, 77), (64, 5)] {
        let x: Vec<f32> = (0..qkv_n).map(|i| r.f32() * if i % 9 == 0 { 12.0 } else { 2.0 }).collect();
        let (wq, wk): (Vec<f32>, Vec<f32>) = ((0..d).map(|_| 0.5 + r.f32()).collect(), (0..d).map(|_| 0.5 + r.f32()).collect());
        let cache: Vec<u8> = (0..nk * kv_ctx * d * 2).map(|i| (i * 31 % 251) as u8).collect();
        let (dwq, dwk, dpos) = (g.up(&fb(&wq)), g.up(&fb(&wk)), g.up(&ib(&[pos])));
        let mut outs = vec![];
        for fused in [false, true] {
            let (dx, kc, vc) = (g.up(&fb(&x)), g.up(&cache), g.up(&cache));
            let off = |b: usize| unsafe { (dx.p() as *mut u8).add(b) as *mut std::ffi::c_void };
            let ra = RopeArgs { q: dx.p(), q_stride: nq * d, k: off(nq * d * 4), v: off((nq + nk) * d * 4), kv_stride: nk * d, kc: kc.p(), vc: vc.p(),
                                kv_ctx, pos: dpos.p(), ff: null(), theta_scale: ts, n_rot, n_head: nq, n_kv: nk, t: 1 };
            if fused {
                k.qk_norm_rope_kv(&g.h, d, &ra, dwq.p(), dwk.p(), eps).unwrap();
            } else {
                k.rmsnorm_heads(&g.h, dx.p(), qkv_n, nq * d, dwq.p(), dwk.p(), nq, nk, d, 1, eps).unwrap();
                dn.rope_kv(&g.h, d, &ra).unwrap();
            }
            outs.push((bits(&g.f32s(&dx, "qkv")), g.get(&kc, "kc"), g.get(&vc, "vc")));
            for b in [dx, kc, vc] { g.free(b); }
        }
        assert!(outs[0].0 == outs[1].0, "qk_norm_rope_kv n_rot {n_rot}: Q / K / V row differs");
        assert!(outs[0].1 == outs[1].1, "qk_norm_rope_kv n_rot {n_rot}: K cache differs");
        assert!(outs[0].2 == outs[1].2, "qk_norm_rope_kv n_rot {n_rot}: V cache differs");
        assert!(outs[0].1 != cache, "qk_norm_rope_kv n_rot {n_rot}: the K cache was not written");
        eprintln!("dn_qk_norm_rope_kv_d128 n_rot {n_rot} pos {pos}: QKV row and K / V caches bit-equal to dn_rmsnorm_heads + dn_rope_kv_d128");
        for b in [dwq, dwk, dpos] { g.free(b); }
    }
    let ra = RopeArgs { q: null(), q_stride: 0, k: null(), v: null(), kv_stride: 0, kc: null(), vc: null(), kv_ctx: 1, pos: null(), ff: null(),
                        theta_scale: 1.0, n_rot: 0, n_head: 1, n_kv: 1, t: 1 };
    assert!(k.qk_norm_rope_kv(&g.h, 64, &ra, null(), null(), eps).is_err(), "head dim 64 must be refused");
    assert!(k.qk_norm_rope_kv(&g.h, 128, &RopeArgs { t: 2, ..ra }, null(), null(), eps).is_err(), "2 tokens must be refused");
}

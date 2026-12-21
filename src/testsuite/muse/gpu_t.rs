//! Tier 1 (GPU, #[ignore]): the Muse-Glimmer kernels (kernels/models/dense/muse/muse.hip: Q4_K embedding, soft cap, QK-norm
//! of the batched prefill) against CPU references, through the launch code of the forward pass (models::dense::muse::kernels),
//! with the guarded buffers of the dense kernel tests (src/testsuite/dense/gpu_t.rs).
//! Run: `cargo test --release -- --ignored --test-threads=1 gpu_dense_` (part of tools/test_all.sh --gpu).
use super::super::dense::gpu_t::{fb, ib, null, Dg, LOCK};
use super::super::qref;
use super::super::util::Rng;
use crate::core::gguf::QType;
use crate::models::dense::kernels::DnKernels;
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


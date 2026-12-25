//! Tier 1 (GPU, #[ignore]): the Muse-Glimmer kernels (kernels/models/dense/muse/muse.hip: Q4_K embedding, soft cap, QK-norm
//! and attention of the batched prefill) against CPU references, through the launch code of the forward pass (models::dense::muse::kernels),
//! with the guarded buffers of the dense kernel tests (src/testsuite/dense/gpu_t.rs).
//! Run: `cargo test --release -- --ignored --test-threads=1 gpu_dense_` (part of tools/test_all.sh --gpu).
use super::super::dense::gpu_t::{cpu_attn, fb, hb, ib, null, Dg, LOCK};
use super::super::qref;
use super::super::util::{f16_to_f32, f32_to_f16, Rng};
use crate::core::gguf::QType;
use crate::models::dense::kernels::{AttnArgs, DnKernels};
use crate::models::dense::muse::kernels::MuseKernels;
use crate::models::dense::muse::spec::SpecKernels;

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


/// WMMA prefill attention vs f64, relative to sum p|V| / sum p: f16 rounding of q * scale and of the weights (2^-11 each,
/// the first one times the score size) and of the output
const TOL_PRE: f64 = 4e-3;

/// dn_mattn_tree_d128_g16: the rows of a tree of drafts see the keys before the tree and their ancestors only; and dn_sp_kv_move
#[test]
#[ignore = "GPU"]
fn gpu_dense_muse_attn_tree() {
    let _l = LOCK.lock().unwrap();
    let g = Dg::new();
    let k = MuseKernels::load(&g.h).unwrap();
    let mut r = Rng::new(73);
    let (nkv, d, gq) = (2usize, 128usize, 16usize);
    let (nh, qs) = (nkv * gq, nkv * gq * d + 2 * nkv * d);
    let scale = 1.0 / (d as f32).sqrt();
    // parents of the rows 1..: two chains, and branches at the root and in the middle
    let parents = [0usize, 1, 2, 3, 0, 5, 6, 2, 8, 9, 10, 4, 12, 9, 14];
    for &(kv_ctx, win, pos0, t, ns) in &[(512usize, 0usize, 200usize, 16usize, 1usize), (512, 0, 250, 11, 3), (256, 64, 1000, 16, 2), (256, 64, 30, 5, 1)] {
        let mut path = vec![vec![0usize]];
        for z in 1..t { let mut p = path[parents[z - 1]].clone(); p.push(z); path.push(p); }
        let mut c = || -> Vec<u16> { (0..nkv * kv_ctx * d).map(|_| f32_to_f16(r.f32())).collect() };
        let (kc, vc) = (c(), c());
        let q: Vec<f32> = (0..t * qs).map(|_| r.f32() * 8.0).collect();
        let gate = vec![0f32; t * nh * d];
        let tpos: Vec<i32> = path.iter().map(|p| (pos0 + p.len() - 1) as i32).collect();
        let anc: Vec<i32> = path.iter().map(|p| p.iter().map(|&i| 1 << i).sum()).collect();
        let (dk, dv, dq, dpos, dg) = (g.up(&hb(&kc)), g.up(&hb(&vc)), g.up(&fb(&q)), g.up(&ib(&[pos0 as i32])), g.up(&fb(&gate)));
        let (dt, da) = (g.up(&ib(&tpos)), g.up(&ib(&anc)));
        let (op, ml, out) = (g.buf(t * nh * ns * d * 4), g.buf(t * nh * ns * 8), g.buf(t * nh * d * 2));
        let a = AttnArgs { q: dq.p(), kc: dk.p(), vc: dv.p(), kv_ctx, win, pos: dpos.p(), scale, op: op.p(), ml: ml.p(), ns, n_kv: nkv, gate: dg.p(), out: out.p() };
        k.attn_rows(&g.h, &a, qs, t, std::ptr::null_mut(), Some((dt.p(), da.p()))).unwrap();
        let got = g.get(&out, "muse tree attention out");
        // the CPU: the path of the row as consecutive positions
        let pack = |c: &[u16], p: &[usize]| -> Vec<u16> {
            let mut x = c.to_vec();
            for h in 0..nkv { for (i, &row) in p.iter().enumerate() {
                let at = |pos: usize| (h * kv_ctx + pos % kv_ctx) * d;
                x[at(pos0 + i)..][..d].copy_from_slice(&c[at(pos0 + row)..][..d]);
            } }
            x
        };
        let mut worst = 0f64;
        for (z, p) in path.iter().enumerate() {
            let (pk, pv, pos) = (pack(&kc, p), pack(&vc, p), tpos[z] as usize);
            let p0 = if win > 0 { (pos + 1).saturating_sub(win) } else { 0 };
            for hq in 0..nh {
                let want = cpu_attn(&q[z * qs + hq * d..z * qs + (hq + 1) * d], scale, &pk, &pv, hq / gq, kv_ctx, d, p0, pos);
                for i in 0..d {
                    let o = (z * nh + hq) * d + i;
                    let gv = f16_to_f32(u16::from_le_bytes([got[2 * o], got[2 * o + 1]])) as f64;
                    let e = (gv - want[i].0 * 0.5).abs() / (want[i].1 * 0.5).max(1e-3);
                    worst = worst.max(e);
                    assert!(e <= TOL_PRE, "tree attention kv_ctx {kv_ctx} win {win} row {z} head {hq} dim {i}: gpu {gv} cpu {} rel {e:.2e}", want[i].0 * 0.5);
                }
            }
        }
        // the last path moves to consecutive positions
        let p = &path[t - 1];
        let n = p.iter().enumerate().take_while(|(i, x)| i == *x).count();
        if p[n..].windows(2).all(|x| x[1] == x[0] + 1) && n < p.len() {
            let tab = g.up(&[dk.p() as u64, dv.p() as u64, kv_ctx as u64].iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>());
            SpecKernels::load(&g.h).unwrap().kv_move(&g.h, None, tab.p(), 1, nkv, 0, pos0 + p[n], pos0 + n, p.len() - n).unwrap();
            assert!(g.get(&dk, "K") == hb(&pack(&kc, p)) && g.get(&dv, "V") == hb(&pack(&vc, p)), "kv_move: another cache");
        }
        eprintln!("dn_mattn_tree kv_ctx {kv_ctx} win {win} pos {pos0} rows {t} splits {ns}: worst rel {worst:.1e}");
        for b in [op, ml, out] { g.free(b); }
        for b in [dk, dv, dq, dpos, dg, dt, da] { g.free(b); }
    }
}

/// the q8_0 V cache of the global layers (kvq8.hip): the store and the decode attention against the CPU with the same rounding; the batch, verify and
/// tree attention against the decode attention; the move of a branch
#[test]
#[ignore = "GPU"]
fn gpu_dense_muse_kvq8() {
    use crate::models::dense::muse::kvq8::{KvQ8, Store, ROW};
    use crate::models::dense::muse::spec::AttnT;
    let _l = LOCK.lock().unwrap();
    let g = Dg::new();
    let mut r = Rng::new(76);
    let (nkv, d, gq) = (2usize, 128usize, 16usize);
    let (nh, qs) = (nkv * gq, nkv * gq * d + 2 * nkv * d);
    let (kd, scale, null) = (nkv * d, 1.0 / (d as f32).sqrt(), std::ptr::null_mut());
    for kq8 in [false, true] { let k = KvQ8::load(&g.h, kq8).unwrap(); for &(kv_ctx, n, ns) in &[(256usize, 1usize, 1usize), (256, 16, 3), (512, 77, 2), (4096, 1000, 48), (4096, 4096, 48)] {
        // n keys; the values of a head have different sizes, as in the model
        let ks: Vec<f32> = (0..n * kd).map(|_| r.f32()).collect();
        let vs: Vec<f32> = (0..n * kd).map(|i| r.f32() * if i % 37 == 5 { 6.0 } else { 1.0 }).collect();
        let to16 = |x: &[f32]| -> Vec<u16> { let mut c = vec![0u16; nkv * kv_ctx * d]; for p in 0..n { for h in 0..nkv { for i in 0..d { c[(h * kv_ctx + p) * d + i] = f32_to_f16(x[(p * nkv + h) * d + i]); } } } c };
        // V as the cache keeps it: H_128, rounding to 127 steps of a f16 scale for each 32 values, H_128 again
        let wht = |x: &mut [f64]| {
            let mut s = 1;
            while s < 128 { for i in 0..128 { if i & s == 0 { let (a, b) = (x[i], x[i | s]); x[i] = a + b; x[i | s] = a - b; } } s *= 2; }
            x.iter_mut().for_each(|v| *v /= 128f64.sqrt());
        };
        let q8 = |x: &[f32]| -> Vec<f32> { x.chunks_exact(d).flat_map(|row| {
            let mut x: Vec<f64> = row.iter().map(|&v| v as f64).collect();
            wht(&mut x);
            for b in x.chunks_exact_mut(32) {
                let s = f16_to_f32(f32_to_f16((b.iter().fold(0f64, |m, v| m.max(v.abs())) / 127.0) as f32)) as f64;
                b.iter_mut().for_each(|v| *v = (*v / s).round().clamp(-127.0, 127.0) * s);
            }
            wht(&mut x);
            x.into_iter().map(|v| v as f32).collect::<Vec<f32>>()
        }).collect() };
        let (kc, vc) = (to16(&if kq8 { q8(&ks) } else { ks.clone() }), to16(&q8(&vs)));
        // an unused slot has NaN scales: no result may depend on it
        let (dks, dvs, dk, dv) = (g.up(&fb(&ks)), g.up(&fb(&vs)), g.up(&vec![0xffu8; nkv * kv_ctx * if kq8 { ROW } else { d * 2 }]), g.up(&vec![0xffu8; nkv * kv_ctx * ROW]));
        let t = n.min(16);
        let q: Vec<f32> = (0..t * qs).map(|_| r.f32() * 8.0).collect();
        let gate: Vec<f32> = (0..t * nh * d).map(|_| r.f32() * 4.0).collect();
        let pos: Vec<i32> = (0..t).map(|z| (n - t + z) as i32).collect();
        let (dq, dg, dp, ds) = (g.up(&fb(&q)), g.up(&fb(&gate)), g.up(&ib(&pos)), g.up(&ib(&vec![0; t])));
        let part = |from: usize, rows: usize, q_heads: usize| {
            let p = g.up(&ib(&[from as i32]));
            let at = |b: *mut std::ffi::c_void, x: usize| unsafe { (b as *mut u8).add(x * 4) as *mut std::ffi::c_void };
            k.store(&g.h, &Store { q: dq.p(), q_stride: qs, n_head: q_heads, k: at(dks.p(), from * kd), v: at(dvs.p(), from * kd), stride: kd, kc: dk.p(), vc: dv.p(), kv_ctx, pos: p.p(), slots: null, to: null, n_kv: nkv, t: rows }).unwrap();
            g.free(p);
        };
        if n > t { part(0, n - t, 0); }
        part(n - t, t, nh);
        let (op, ml) = (g.buf(t * nh * ns * d * 4), g.buf(t * nh * ns * 8));
        let mut dec = vec![];
        let mut worst = 0f64;
        for z in 0..t {
            let (dz, o) = (g.up(&ib(&pos[z..z + 1])), g.buf(nh * d * 4));
            let at = |b: *mut std::ffi::c_void, n: usize| unsafe { (b as *mut u8).add(n * 4) as *mut std::ffi::c_void };
            k.attn_dec(&g.h, &AttnArgs { q: at(dq.p(), z * qs), kc: dk.p(), vc: dv.p(), kv_ctx, win: 0, pos: dz.p(), scale, op: op.p(), ml: ml.p(), ns, n_kv: nkv, gate: at(dg.p(), z * nh * d), out: o.p() }).unwrap();
            let got = g.f32s(&o, "kvq8 decode out");
            for hq in 0..nh {
                let want = cpu_attn(&q[z * qs + hq * d..z * qs + (hq + 1) * d], scale, &kc, &vc, hq / gq, kv_ctx, d, 0, pos[z] as usize);
                for i in 0..d {
                    let sg = 1.0 / (1.0 + (-(gate[(z * nh + hq) * d + i] as f64)).exp());
                    let e = (got[hq * d + i] as f64 - want[i].0 * sg).abs() / (want[i].1 * sg).max(1e-1);
                    worst = worst.max(e);
                    assert!(e <= 1e-2, "kvq8 decode n {n} row {z} head {hq} dim {i}: gpu {} cpu {} rel {e:.2e}", got[hq * d + i], want[i].0 * sg);
                }
            }
            dec.extend(got);
            g.free(dz); g.free(o);
        }
        let near = |what: &str, got: &[f32]| {
            let e = got.iter().zip(&dec).map(|(a, b)| (a - b).abs()).fold(0f32, |m, x| if x.is_nan() { f32::INFINITY } else { m.max(x) });
            assert!(e < 1e-2, "{what} n {n}: {e} from the decode attention");
            e
        };
        let h16 = |b: &[u8]| -> Vec<f32> { b.chunks_exact(2).map(|x| f16_to_f32(u16::from_le_bytes([x[0], x[1]]))).collect() };
        let (o, o16) = (g.buf(t * nh * d * 4), g.buf(t * nh * d * 2));
        k.attn_ver(&g.h, &AttnT { q: dq.p(), q_stride: qs, kc: dk.p(), vc: dv.p(), kv_ctx, win: 0, pos: dp.p(), slot: ds.p(), scale, op: op.p(), ml: ml.p(), ns, n_kv: nkv, gate: dg.p(), out: o.p(), t }, false).unwrap();
        assert!(g.f32s(&o, "kvq8 verify out").iter().zip(&dec).all(|(a, b)| a.to_bits() == b.to_bits()), "kvq8: the verify attention is not bit-exact with the decode attention");
        let a = AttnArgs { q: dq.p(), kc: dk.p(), vc: dv.p(), kv_ctx, win: 0, pos: dp.p(), scale, op: op.p(), ml: ml.p(), ns, n_kv: nkv, gate: dg.p(), out: o16.p() };
        k.attn_rows(&g.h, &a, qs, t, null, None).unwrap();
        let e1 = near("kvq8 batch attention", &h16(&g.get(&o16, "kvq8 batch out")));
        // a chain as a tree
        let anc: Vec<i32> = (0..t).map(|z| ((1u32 << (z + 1)) - 1) as i32).collect();
        let da = g.up(&ib(&anc));
        k.attn_rows(&g.h, &a, qs, t, ds.p(), Some((dp.p(), da.p()))).unwrap();
        let e2 = near("kvq8 tree attention", &h16(&g.get(&o16, "kvq8 tree out")));
        if n > 8 {
            // the last 3 keys move 4 positions to the left: the K rows, the V rows and the scales
            let tab = g.up(&[dk.p() as u64, dv.p() as u64, kv_ctx as u64 | 1 << 62 | (kq8 as u64) << 61].iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>());
            let (mut wk, mut wv) = (g.get(&dk, "K"), g.get(&dv, "V"));
            for h in 0..nkv {
                let (bk, bv) = (h * kv_ctx * d * 2, h * kv_ctx * ROW);
                for i in n - 3..n {
                    if !kq8 { wk.copy_within(bk + i * 256..bk + (i + 1) * 256, bk + (i - 4) * 256); }
                    for c in if kq8 { vec![&mut wk, &mut wv] } else { vec![&mut wv] } {
                        c.copy_within(bv + i * 128..bv + (i + 1) * 128, bv + (i - 4) * 128);
                        let s = bv + kv_ctx * 128;
                        c.copy_within(s + i * 8..s + (i + 1) * 8, s + (i - 4) * 8);
                    }
                }
            }
            SpecKernels::load(&g.h).unwrap().kv_move(&g.h, Some(&k), tab.p(), 1, nkv, 0, n - 3, n - 7, 3).unwrap();
            assert!(g.get(&dk, "K") == wk && g.get(&dv, "V") == wv, "dn_kvq8_move: another cache");
            g.free(tab);
        }
        eprintln!("kvq8 K q8 {kq8} ctx {kv_ctx} keys {n} splits {ns}: decode against the CPU worst rel {worst:.1e}, batch {e1:.1e} and tree {e2:.1e} against decode");
        for b in [dks, dvs, dk, dv, dq, dg, dp, ds, op, ml, o, o16, da] { g.free(b); }
    }
    }
}

/// dn_mattn_pre_d128_g16 and its gated merge: global and window layers, a ring that wraps, token counts that
/// are not a multiple of the workgroup, positions around the 64-key blocks
#[test]
#[ignore = "GPU"]
fn gpu_dense_muse_attn_prefill() {
    let _l = LOCK.lock().unwrap();
    let g = Dg::new();
    let k = MuseKernels::load(&g.h).unwrap();
    let mut r = Rng::new(71);
    let (nkv, d, gq) = (2usize, 128usize, 16usize);
    let nh = nkv * gq;
    // (KV slots, window, first position, tokens, splits); small first
    for &(kv_ctx, win, pos0, t, ns) in &[(64usize, 0usize, 0usize, 1usize, 1usize), (64, 0, 0, 64, 2), (512, 0, 200, 33, 2), (512, 0, 63, 3, 1), (1000, 0, 900, 100, 2),
                                         (256, 64, 100, 70, 2), (2048 + 256, 2048, 0, 64, 2), (2048 + 256, 2048, 2048 - 20, 65, 2),
                                         (2048 + 256, 2048, 3 * 2304 - 30, 64, 2), (2048 + 256, 2048, 5000, 61, 1)] {
        assert!(win == 0 && pos0 + t <= kv_ctx || win > 0 && win + t <= kv_ctx, "case error: the ring is too small for the batch");
        let qs = nh * d + 2 * nkv * d;
        // the slots that no position of the case has written hold NaN: they must have no effect
        let hi = pos0 + t;
        let filled = |p: usize| p < hi;
        let mut c = |_: usize| -> Vec<u16> { (0..nkv * kv_ctx * d).map(|i| if filled(i / d % kv_ctx) { f32_to_f16(r.f32()) } else { 0x7e00 }).collect() };
        let (kc, vc) = (c(0), c(1));
        let q: Vec<f32> = (0..t * qs).map(|_| r.f32() * 8.0).collect();
        let gate: Vec<f32> = (0..t * nh * d).map(|_| r.f32() * 4.0).collect();
        let scale = 1.0 / (d as f32).sqrt();
        let (dk, dv, dq, dpos, dg) = (g.up(&hb(&kc)), g.up(&hb(&vc)), g.up(&fb(&q)), g.up(&ib(&[pos0 as i32])), g.up(&fb(&gate)));
        let (op, ml, out) = (g.buf(t * nh * ns * d * 4), g.buf(t * nh * ns * 8), g.buf(t * nh * d * 2));
        let a = AttnArgs { q: dq.p(), kc: dk.p(), vc: dv.p(), kv_ctx, win, pos: dpos.p(), scale, op: op.p(), ml: ml.p(), ns, n_kv: nkv, gate: dg.p(), out: out.p() };
        k.attn_pre(&g.h, &a, qs, t, std::ptr::null_mut()).unwrap();
        let got = g.get(&out, "muse prefill attention out");
        g.get(&op, "muse prefill attention partials"); g.get(&ml, "muse prefill attention m / l");
        let mut worst = 0f64;
        for z in 0..t {
            let pos = pos0 + z;
            let p0 = if win > 0 { (pos + 1).saturating_sub(win) } else { 0 };
            for hq in 0..nh {
                let want = cpu_attn(&q[z * qs + hq * d..z * qs + (hq + 1) * d], scale, &kc, &vc, hq / gq, kv_ctx, d, p0, pos);
                for i in 0..d {
                    let o = (z * nh + hq) * d + i;
                    let gv = f16_to_f32(u16::from_le_bytes([got[2 * o], got[2 * o + 1]])) as f64;
                    let sg = 1.0 / (1.0 + (-(gate[o] as f64)).exp());
                    let e = (gv - want[i].0 * sg).abs() / (want[i].1 * sg).max(1e-3);
                    worst = worst.max(e);
                    assert!(e <= TOL_PRE, "mattn_pre kv_ctx {kv_ctx} win {win} pos {pos} head {hq} dim {i}: gpu {gv} cpu {} rel {e:.2e}", want[i].0 * sg);
                }
            }
        }
        eprintln!("dn_mattn_pre kv_ctx {kv_ctx} win {win} pos {pos0}..{} splits {ns}: worst rel {worst:.1e}", hi - 1);
        for b in [op, ml, out] { g.free(b); }
        for b in [dk, dv, dq, dpos, dg] { g.free(b); }
    }
}

/// dn_mattn_dec_d128_g16 and its gated merge (one token) vs f64, the tolerance of the prefill: global and window layers, a
/// ring that wraps, more splits than blocks of keys; the slots that no position has written hold NaN
#[test]
#[ignore = "GPU"]
fn gpu_dense_muse_attn_decode() {
    let _l = LOCK.lock().unwrap();
    let g = Dg::new();
    let k = MuseKernels::load(&g.h).unwrap();
    let mut r = Rng::new(72);
    let (nkv, d, gq) = (2usize, 128usize, 16usize);
    let nh = nkv * gq;
    for &(kv_ctx, win, pos, ns) in &[(64usize, 0usize, 0usize, 1usize), (64, 0, 63, 3), (4096, 0, 15, 64), (4096, 0, 16, 1), (4096, 0, 1000, 8), (4096, 0, 4095, 64),
                                     (2304, 2048, 100, 64), (2304, 2048, 2047, 16), (2304, 2048, 2048, 64), (2304, 2048, 6911, 64), (2304, 2048, 6912, 5)] {
        let mut c = || -> Vec<u16> { (0..nkv * kv_ctx * d).map(|i| if i / d % kv_ctx <= pos { f32_to_f16(r.f32()) } else { 0x7e00 }).collect() };
        let (kc, vc) = (c(), c());
        let q: Vec<f32> = (0..nh * d).map(|_| r.f32() * 8.0).collect();
        let gate: Vec<f32> = (0..nh * d).map(|_| r.f32() * 4.0).collect();
        let scale = 1.0 / (d as f32).sqrt();
        let (dk, dv, dq, dpos, dg) = (g.up(&hb(&kc)), g.up(&hb(&vc)), g.up(&fb(&q)), g.up(&ib(&[pos as i32])), g.up(&fb(&gate)));
        let (op, ml, out) = (g.buf(nh * ns * d * 4), g.buf(nh * ns * 8), g.buf(nh * d * 4));
        k.attn_dec(&g.h, &AttnArgs { q: dq.p(), kc: dk.p(), vc: dv.p(), kv_ctx, win, pos: dpos.p(), scale, op: op.p(), ml: ml.p(), ns, n_kv: nkv, gate: dg.p(), out: out.p() }).unwrap();
        let got = g.f32s(&out, "muse decode attention out");
        g.get(&op, "muse decode attention partials"); g.get(&ml, "muse decode attention m / l");
        let p0 = if win > 0 { (pos + 1).saturating_sub(win) } else { 0 };
        let mut worst = 0f64;
        for hq in 0..nh {
            let want = cpu_attn(&q[hq * d..(hq + 1) * d], scale, &kc, &vc, hq / gq, kv_ctx, d, p0, pos);
            for i in 0..d {
                let sg = 1.0 / (1.0 + (-(gate[hq * d + i] as f64)).exp());
                let e = (got[hq * d + i] as f64 - want[i].0 * sg).abs() / (want[i].1 * sg).max(1e-3);
                worst = worst.max(e);
                assert!(e <= TOL_PRE, "mattn_dec kv_ctx {kv_ctx} win {win} pos {pos} splits {ns} head {hq} dim {i}: gpu {} cpu {} rel {e:.2e}", got[hq * d + i], want[i].0 * sg);
            }
        }
        eprintln!("dn_mattn_dec kv_ctx {kv_ctx} win {win} pos {pos} splits {ns}: worst rel {worst:.1e}");
        for b in [dk, dv, dq, dpos, dg, op, ml, out] { g.free(b); }
    }
}

/// dn_mrmsnorm_6656 is bit-exact with dn_rmsnorm, also in place and for more than one row
#[test]
#[ignore = "GPU"]
fn gpu_dense_muse_rmsnorm() {
    let _l = LOCK.lock().unwrap();
    let g = Dg::new();
    let (k, dn) = (MuseKernels::load(&g.h).unwrap(), DnKernels::load(&g.h).unwrap());
    let mut r = Rng::new(73);
    let n = 6656usize;
    // values of all sizes (a few very large ones, as in the residual stream), many rows
    for (rows, eps, mag) in [(1usize, 1e-5f32, 1f32), (3, 1e-8, 1e-3), (2, 1e-5, 300.0), (512, 1e-5, 1.0), (512, 1e-8, 0.03)] {
        let x: Vec<f32> = (0..rows * n).map(|i| { let v = r.f32(); mag * v * v * v * if i % 1009 == 7 { 3000.0 } else { 1.0 } }).collect();
        let w: Vec<f32> = (0..n).map(|_| r.f32() * 2.0).collect();
        let (dx, dw, y0, y1) = (g.up(&fb(&x)), g.up(&fb(&w)), g.buf(rows * n * 4), g.buf(rows * n * 4));
        dn.rmsnorm(&g.h, dx.p(), dw.p(), y0.p(), n, rows, eps).unwrap();
        k.rmsnorm(&g.h, dx.p(), dw.p(), y1.p(), n, rows, eps).unwrap();
        k.rmsnorm(&g.h, dx.p(), dw.p(), dx.p(), n, rows, eps).unwrap();
        let (a, b, c) = (g.f32s(&y0, "dn_rmsnorm"), g.f32s(&y1, "dn_mrmsnorm"), g.f32s(&dx, "dn_mrmsnorm in place"));
        let bad: Vec<usize> = (0..rows * n).filter(|&i| a[i].to_bits() != b[i].to_bits() || a[i].to_bits() != c[i].to_bits()).collect();
        assert!(bad.is_empty(), "rows {rows}: {} different elements, first {}: {} {} {}", bad.len(), bad[0], a[bad[0]], b[bad[0]], c[bad[0]]);
        for z in [dx, dw, y0, y1] { g.free(z); }
    }
    eprintln!("dn_mrmsnorm_6656: bit-exact with dn_rmsnorm");
    assert!(k.rmsnorm(&g.h, null(), null(), null(), 4096, 1, 1e-5).is_err(), "another row length must be refused");
}

/// The kernels of speculative decoding: the verify attention is bit-exact with the decode attention of each token; the block
/// attention of the drafter against the CPU; convolution, RoPE "neox" and top-k against the CPU
#[test]
#[ignore = "GPU"]
fn gpu_dense_muse_spec_kernels() {
    use crate::models::dense::kernels::RopeArgs;
    use crate::models::dense::muse::spec::{topk_bytes, topk_row, AttnT, SpecKernels};
    let _l = LOCK.lock().unwrap();
    let g = Dg::new();
    let (k, sk) = (MuseKernels::load(&g.h).unwrap(), SpecKernels::load(&g.h).unwrap());
    let mut r = Rng::new(74);
    let (d, scale) = (128usize, 1.0 / 128f32.sqrt());
    // verify: 2 KV heads x 16, row stride larger than the heads
    let (nkv, nh, stride, ns) = (2usize, 32usize, 4608usize, 32usize);
    for &(kv_ctx, win, pos, t) in &[(4096usize, 0usize, 0usize, 8usize), (4096, 0, 3000, 5), (2304, 2048, 2045, 8), (2304, 2048, 6909, 3)] {
        let mut c = || -> Vec<u16> { (0..nkv * kv_ctx * d).map(|_| f32_to_f16(r.f32())).collect() };
        let (kc, vc) = (c(), c());
        let q: Vec<f32> = (0..t * stride).map(|_| r.f32() * 8.0).collect();
        let gate: Vec<f32> = (0..t * nh * d).map(|_| r.f32() * 4.0).collect();
        let (dk, dv, dq, dg) = (g.up(&hb(&kc)), g.up(&hb(&vc)), g.up(&fb(&q)), g.up(&fb(&gate)));
        let (op, ml, out) = (g.buf(t * nh * ns * d * 4), g.buf(t * nh * ns * 8), g.buf(t * nh * d * 4));
        let (dp, ds) = (g.up(&ib(&(0..t).map(|i| (pos + i) as i32).collect::<Vec<_>>())), g.up(&ib(&vec![0; t])));
        sk.attn(&g.h, &AttnT { q: dq.p(), q_stride: stride, kc: dk.p(), vc: dv.p(), kv_ctx, win, pos: dp.p(), slot: ds.p(), scale, op: op.p(), ml: ml.p(), ns, n_kv: nkv, gate: dg.p(), out: out.p(), t }, 0, false).unwrap();
        let got = g.f32s(&out, "verify attention");
        for z in 0..t {
            let (q1, g1, p1) = (g.up(&fb(&q[z * stride..][..nh * d])), g.up(&fb(&gate[z * nh * d..][..nh * d])), g.up(&ib(&[(pos + z) as i32])));
            let (o1, m1, y1) = (g.buf(nh * ns * d * 4), g.buf(nh * ns * 8), g.buf(nh * d * 4));
            k.attn_dec(&g.h, &AttnArgs { q: q1.p(), kc: dk.p(), vc: dv.p(), kv_ctx, win, pos: p1.p(), scale, op: o1.p(), ml: m1.p(), ns, n_kv: nkv, gate: g1.p(), out: y1.p() }).unwrap();
            let want = g.f32s(&y1, "decode attention");
            assert!(want.iter().zip(&got[z * nh * d..]).all(|(a, b)| a.to_bits() == b.to_bits()), "verify attention, token {z} of {t} at {pos}, kv_ctx {kv_ctx}: not bit-exact");
            for b in [q1, g1, p1, o1, m1, y1] { g.free(b); }
        }
        for b in [dk, dv, dq, dg, op, ml, out, dp, ds] { g.free(b); }
    }
    // block attention: 8 KV heads x 4, all keys up to the end of the block, a window per token
    let (nkv, nh, win, ns) = (8usize, 32usize, 2048usize, 16usize);
    for &(kv_ctx, pos, t) in &[(2304usize, 0usize, 8usize), (2304, 700, 8), (2304, 2044, 4), (2304, 6908, 8)] {
        let mut c = || -> Vec<u16> { (0..nkv * kv_ctx * d).map(|_| f32_to_f16(r.f32())).collect() };
        let (kc, vc) = (c(), c());
        let q: Vec<f32> = (0..t * nh * d).map(|_| r.f32() * 8.0).collect();
        let (dk, dv, dq, dp) = (g.up(&hb(&kc)), g.up(&hb(&vc)), g.up(&fb(&q)), g.up(&ib(&(0..t).map(|i| (pos + i) as i32).collect::<Vec<_>>())));
        let (t4, ds) = (t, g.up(&ib(&vec![0; t])));
        let (op, ml, out) = (g.buf(t4 * nh * ns * d * 4), g.buf(t4 * nh * ns * 8), g.buf(t * nh * d * 4));
        sk.attn(&g.h, &AttnT { q: dq.p(), q_stride: nh * d, kc: dk.p(), vc: dv.p(), kv_ctx, win, pos: dp.p(), slot: ds.p(), scale, op: op.p(), ml: ml.p(), ns, n_kv: nkv, gate: null(), out: out.p(), t }, t, false).unwrap();
        let got = g.f32s(&out, "block attention");
        let mut worst = 0f64;
        for z in 0..t { for hq in (z % 4..nh).step_by(5) {
            let o = (z * nh + hq) * d;
            let want = cpu_attn(&q[o..o + d], scale, &kc, &vc, hq / 4, kv_ctx, d, (pos + z + 1).saturating_sub(win), pos + t - 1);
            for i in 0..d { worst = worst.max((got[o + i] as f64 - want[i].0).abs() / want[i].1.max(1e-3)); }
        } }
        assert!(worst <= TOL_PRE, "block attention pos {pos} t {t}: rel {worst:.2e}");
        eprintln!("dn_mattn_blk pos {pos} t {t}: worst rel {worst:.1e}");
        for b in [dk, dv, dq, dp, op, ml, out, ds] { g.free(b); }
    }
    // convolution along the block
    let (n, t) = (6656usize, 8usize);
    let mut v = |n: usize| -> Vec<f32> { (0..n).map(|_| r.f32()).collect() };
    let (x, dy, base) = (v(t * n), v(t * n / 4), v(4 * n));
    let (dx, dd, db, out) = (g.up(&fb(&x)), g.up(&fb(&dy)), g.up(&fb(&base)), g.buf(t * n * 4));
    for side in 0..2usize {
        sk.conv(&g.h, dx.p(), dd.p(), db.p(), out.p(), n, side as i32, t, t).unwrap();
        for (j, &y) in g.f32s(&out, "conv").iter().enumerate() {
            let (z, i) = (j / n, j % n);
            let want: f64 = (0..2).filter(|&p| p <= z).map(|p| (dy[(z * 4 + side * 2 + p) * (n / 16) + i / 16] as f64 + base[(side * 2 + p) * n + i] as f64) * x[(z - p) * n + i] as f64).sum();
            assert!((y as f64 - want).abs() < 1e-5, "conv side {side} token {z} channel {i}: {y} {want}");
        }
    }
    for b in [dx, dd, db, out] { g.free(b); }
    // RoPE neox: K at the slots of a ring that wraps, V unchanged
    let (nkv, kv_ctx, pos, t) = (8usize, 256usize, 1020usize, 8usize);
    let kv: Vec<f32> = (0..t * 2 * nkv * d).map(|_| r.f32()).collect();
    let (dkv, dp, dk, dv) = (g.up(&fb(&kv)), g.up(&ib(&[pos as i32])), g.buf(nkv * kv_ctx * d * 2), g.buf(nkv * kv_ctx * d * 2));
    let ts = crate::core::rope::theta_scale(500000.0, d);
    sk.rope(&g.h, &RopeArgs { q: null(), q_stride: 0, k: dkv.p(), v: unsafe { (dkv.p() as *mut u8).add(nkv * d * 4) as _ }, kv_stride: 2 * nkv * d, kc: dk.p(), vc: dv.p(), kv_ctx,
        pos: dp.p(), ff: null(), theta_scale: ts, n_rot: d, n_head: 0, n_kv: nkv, t }, true, null(), null()).unwrap();
    let h16 = |b: Vec<u8>| -> Vec<f32> { b.chunks_exact(2).map(|c| f16_to_f32(u16::from_le_bytes([c[0], c[1]]))).collect() };
    let (gk, gv) = (h16(g.get(&dk, "rope k")), h16(g.get(&dv, "rope v")));
    for z in 0..t { for hk in 0..nkv { for i in 0..64 {
        let th = (pos + z) as f64 * 500000f64.powf(-(i as f64) / 64.0);
        let (a, b) = (kv[(z * 2 * nkv + hk) * d + i] as f64, kv[(z * 2 * nkv + hk) * d + i + 64] as f64);
        let o = (hk * kv_ctx + (pos + z) % kv_ctx) * d + i;
        let e = (gk[o] as f64 - (a * th.cos() - b * th.sin())).abs().max((gk[o + 64] as f64 - (a * th.sin() + b * th.cos())).abs());
        assert!(e < 2e-3, "rope token {z} head {hk} pair {i}: error {e:.1e}");
        assert!((gv[o] - kv[(z * 2 * nkv + nkv + hk) * d + i]).abs() < 1e-3);
    } } }
    for b in [dkv, dp, dk, dv] { g.free(b); }
    // top-k: ties take the lower index
    let (n, t) = (202048usize, 3usize);
    let x: Vec<f32> = (0..t * n).map(|_| (r.f32() * 2000.0).round() / 100.0).collect();
    let dx = g.up(&fb(&x));
    for (k16, kk) in [(false, 1usize), (true, 16)] {
        let host = g.h.host_alloc(topk_bytes(n, kk, t)).unwrap();
        sk.topk(&g.h, dx.p(), host.ptr, n, k16, t).unwrap();
        g.h.sync().unwrap();
        for z in 0..t {
            let mut want: Vec<(i32, f32)> = x[z * n..(z + 1) * n].iter().enumerate().map(|(i, &v)| (i as i32, v)).collect();
            want.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
            assert_eq!(topk_row(host.ptr, n, kk, z), want[..kk], "top {kk} row {z}");
        }
    }
    g.free(dx);
}

/// The products for 1 to 16 tokens (mm16.hip) against the CPU for each weight type (one f16 scale for each group of weights: 2^-11 each), and the same bits for a token in each batch
#[test]
#[ignore = "GPU"]
fn gpu_dense_muse_mm16() {
    use crate::models::dense::model::Mat;
    use crate::models::dense::muse::spec::Mm16;
    let _l = LOCK.lock().unwrap();
    let g = Dg::new();
    let mm = Mm16::load(&g.h).unwrap();
    let mut r = Rng::new(75);
    let (rows, t) = (48usize, 16usize);
    for q in [QType::Q4K, QType::IQ3S, QType::IQ3XXS, QType::IQ2S, QType::Q5K] {
        for k in [256usize, 4096, 6656] {
            let raw = qref::random_blocks(q, rows * k / 256, &mut r);
            let w: Vec<f32> = qref::dequant(q, &raw).iter().map(|&v| f16_to_f32(f32_to_f16(v))).collect();
            let xh: Vec<u16> = (0..t * k).map(|_| f32_to_f16(r.f32())).collect();
            let x: Vec<f32> = xh.iter().map(|&h| f16_to_f32(h)).collect();
            let (dw, dx) = (g.up(&raw), g.up(&hb(&xh)));
            let m = Mat { w: dw.p(), q, k, rows };
            let run = |t: usize| { let y = g.buf(t * rows * 4); mm.run(&g.h, &m, dx.p(), k, y.p(), rows, t).unwrap(); let v = g.f32s(&y, "mm16"); g.free(y); v };
            let y = run(t);
            let mut worst = 0f64;
            for z in 0..t { for n in 0..rows {
                let (a, b) = (0..k).fold((0f64, 0f64), |(a, b), i| { let v = w[n * k + i] as f64 * x[z * k + i] as f64; (a + v, b + v.abs()) });
                worst = worst.max((y[z * rows + n] as f64 - a).abs() / b.max(1e-30));
            } }
            assert!(worst < 3e-4, "mm16 {q:?} k {k}: relative error {worst:.1e}");
            for u in [1usize, 5, 11] { assert!(run(u).iter().zip(&y).all(|(a, b)| a.to_bits() == b.to_bits()), "mm16 {q:?} k {k}: a batch of {u} gives other bits"); }
            eprintln!("dn_mm16 {q:?} k {k}: worst rel {worst:.1e}");
            g.free(dw); g.free(dx);
        }
    }
}

/// The Muse GEMVs (gemv2.hip) with q8 activations: the CPU product, the same bits for a token in each batch (Q4_K), and the same bits for two
/// matrices in one launch as in two launches
#[test]
#[ignore = "GPU"]
fn gpu_dense_muse_gemv2() {
    use crate::core::quant::gemv::QKernels;
    use crate::models::dense::model::Mat;
    let _l = LOCK.lock().unwrap();
    let g = Dg::new();
    let (mk, qk) = (MuseKernels::load(&g.h).unwrap(), QKernels::load(&g.h).unwrap());
    let mut r = Rng::new(76);
    let (k, t) = (6656usize, 8usize);
    // q8 rows and one scale for 32 values
    let xq: Vec<i8> = (0..t * k).map(|_| (r.f32() * 127.0) as i8).collect();
    let xd: Vec<f32> = (0..t * k / 32).map(|_| r.f32().abs() / 64.0).collect();
    let (dq, dd) = (g.up(&xq.iter().map(|&v| v as u8).collect::<Vec<_>>()), g.up(&fb(&xd)));
    let mut mats = vec![];
    for (q, rows) in [(QType::Q4K, 72usize), (QType::Q5K, 72), (QType::IQ3XXS, 56), (QType::IQ3S, 56)] {
        let raw = qref::random_blocks(q, rows * k / 256, &mut r);
        let (w, dw) = (qref::dequant(q, &raw), g.up(&raw));
        let m = Mat { w: dw.p(), q, k, rows };
        let run = |t: usize| { let y = g.buf(t * rows * 4); mk.gemv(&g.h, &qk, &m, dq.p(), dd.p(), y.p(), rows, t).unwrap(); let v = g.f32s(&y, "muse gemv"); g.free(y); v };
        let y = run(1);
        let mut worst = 0f64;
        for n in 0..rows {
            let (a, b) = (0..k).fold((0f64, 0f64), |(a, b), i| { let v = w[n * k + i] as f64 * xq[i] as f64 * xd[i / 32] as f64; (a + v, b + v.abs()) });
            worst = worst.max((y[n] as f64 - a).abs() / b.max(1e-30));
        }
        assert!(worst < 1e-5, "muse gemv {q:?}: relative error {worst:.1e}");
        if q == QType::Q4K {
            let all = run(t);
            for u in 1..t { assert!(run(u).iter().zip(&all).all(|(a, b)| a.to_bits() == b.to_bits()), "muse gemv {q:?}: a batch of {u} gives other bits"); }
        }
        eprintln!("muse gemv {q:?}: worst rel {worst:.1e}");
        mats.push((m, dw, y));
    }
    for a in 0..2 { for b in 2..4 {
        let ((ma, _, ya), (mb, _, yb)) = (&mats[a], &mats[b]);
        let (oa, ob) = (g.buf(ma.rows * 4), g.buf(mb.rows * 4));
        assert!(mk.gemv2(&g.h, ma, mb, dq.p(), dd.p(), oa.p(), ob.p()).unwrap(), "no kernel for {:?} {:?}", ma.q, mb.q);
        for (o, y) in [(oa, ya), (ob, yb)] { assert!(g.f32s(&o, "gemv2").iter().zip(y).all(|(a, b)| a.to_bits() == b.to_bits()), "gemv2 {:?} {:?}: other bits", ma.q, mb.q); g.free(o); }
    } }
    for (_, dw, _) in mats { g.free(dw); }
    g.free(dq); g.free(dd);
}

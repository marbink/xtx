//! Micro-harnesses of the decode / MTP path kernels (no model needed).
use crate::hip::{Args, DevBuf, Hip};
use crate::{flag, opt};
use anyhow::{bail, Result};

fn lcg(seed: &mut u64) -> f32 { *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); ((*seed >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0 }
fn rd_u32(h: &Hip, b: &DevBuf, n: usize) -> Result<Vec<u32>> {
    let mut v = vec![0u8; n * 4];
    h.d2h(&mut v, b)?;
    Ok(v.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect())
}
fn median(v: &mut [f64]) -> f64 { v.sort_by(|a, b| a.partial_cmp(b).unwrap()); v[v.len() / 2] }

/// `xtx scsel-test [--reps N] [--g G] [--verbose]`: XTX_Q4_SCSEL kernel (q4v_idx_scsel_b<B>: indexer score + top-k select in one launch)
/// against the two launches it replaces (q4v_idx_score_b<B> + q4v_idx_select3, and q4_idx_score + q4_idx_select3 for B = 1): every
/// score row (bit for bit) and every selection row must be equal, over pool counts 300 .. 65535, B = 1..5 and 4 key / query
/// distributions (random, heavy ties, half the scores 0, all pools equal). Repeated launches check that the histogram / ticket
/// state is clean between launches. Prints the median time of both forms (event timing, one launch each).
pub fn scsel_test(a: &[String]) -> Result<()> {
    let reps: usize = opt(a, "--reps").map(|v| v.parse()).transpose()?.unwrap_or(20).max(2);
    let g: u32 = opt(a, "--g").map(|v| v.parse()).transpose()?.unwrap_or(48);
    let verbose = flag(a, "--verbose");
    let (topk, sels, idx_d) = (512usize, 520usize, 128usize);
    let h = Hip::new()?;
    let m = h.load_module(&std::fs::read(opt(a, "--hsaco").unwrap_or("kernels/q4.hsaco"))?)?;
    let ctx = 262144usize;
    let lds = ctx / 4;
    let pool = h.alloc(lds * idx_d * 2)?;
    let q = h.alloc(5 * 512 * 4)?;
    let (sc_a, sc_b) = (h.alloc(5 * lds * 4)?, h.alloc(5 * lds * 4)?);
    let (sel_a, sel_b) = (h.alloc(5 * sels * 4)?, h.alloc(5 * sels * 4)?);
    let gh = h.alloc(5 * 2048 * 4 + 64)?;
    let err = h.alloc(16)?;
    let posb = h.alloc(4)?;
    for b in [&gh, &err, &sc_a, &sc_b, &sel_a, &sel_b] { h.memset(b, 0)?; }
    let (e0, e1) = (h.event()?, h.event()?);
    let k_dec = (h.kernel(&m, "q4_idx_score")?, h.kernel(&m, "q4_idx_select3")?);
    let mut seed = 11u64;
    let mut bad = 0usize;
    for &np in &[300usize, 513, 1024, 4097, 8750, 32768, 40000, 65535] {
        for dist in 0..4 {
            // pool keys [np][128] f16, queries [5][512] f32
            let keys: Vec<u8> = (0..np * idx_d).flat_map(|i| {
                let x = lcg(&mut seed);
                let v = match dist { 1 => (x * 4.0).round() * 0.25, 3 => ((i % idx_d) as f32 * 0.37).sin(), _ => x };
                crate::ktest::f32_to_f16(v).to_le_bytes()
            }).collect();
            let qs: Vec<u8> = (0..5 * 512).flat_map(|_| { let x = lcg(&mut seed); (if dist == 2 { x - 0.04 } else { x }).to_le_bytes() }).collect();
            h.h2d_at(&pool, 0, &keys)?;
            h.h2d(&q, &qs)?;
            for bn in 1..=5usize {
                // token B - 1 sees all np pools; pos0 + B = 4 np + 2 (an incomplete tail for some rows)
                let pos0 = 4 * np + 2 - bn;
                h.h2d(&posb, &(pos0 as i32).to_le_bytes())?;
                let ks = h.kernel(&m, &format!("q4v_idx_score_b{bn}"))?;
                let kl = h.kernel(&m, "q4v_idx_select3")?;
                let kf = h.kernel(&m, &format!("q4v_idx_scsel_b{bn}"))?;
                let (mut ta, mut tb) = (vec![], vec![]);
                for rep in 0..reps {
                    h.memset(&sc_a, 0)?; h.memset(&sc_b, 0)?; h.memset(&sel_a, 0)?; h.memset(&sel_b, 0)?;
                    h.record(&e0)?;
                    if bn == 1 && rep % 2 == 1 {
                        // the decode kernels (one token at posp[0])
                        h.run(&k_dec.0, ((ctx / 4).div_ceil(8) as u32, 1, 1), 256, &mut Args::new().buf(&pool).buf(&q).buf(&posb).buf(&sc_a))?;
                        h.run(&k_dec.1, (1, 1, 1), 1024, &mut Args::new().buf(&sc_a).buf(&posb).i32(topk as i32).buf(&sel_a))?;
                    } else {
                        h.run(&ks, (384, 1, 1), 256, &mut Args::new().buf(&pool).buf(&q).buf(&posb).buf(&sc_a).i32(lds as i32).i32(bn as i32))?;
                        h.run(&kl, (bn as u32, 1, 1), 1024, &mut Args::new().buf(&sc_a).i32(lds as i32).buf(&posb).i32(topk as i32).buf(&sel_a).i32(sels as i32))?;
                    }
                    h.record(&e1)?;
                    h.sync()?;
                    ta.push(h.elapsed(&e0, &e1)? as f64 * 1e3);
                    h.record(&e0)?;
                    h.run(&kf, (g, 1, 1), 1024, &mut Args::new().buf(&pool).buf(&q).buf(&posb).buf(&sc_b).i32(lds as i32).i32(topk as i32)
                        .buf(&sel_b).i32(sels as i32).buf(&gh).ptr(unsafe { (gh.ptr as *mut u8).add(5 * 2048 * 4) as *mut _ }).buf(&err))?;
                    h.record(&e1)?;
                    h.sync()?;
                    tb.push(h.elapsed(&e0, &e1)? as f64 * 1e3);
                    if rep < 3 || rep == reps - 1 {
                        let (sa, sb) = (rd_u32(&h, &sc_a, 5 * lds)?, rd_u32(&h, &sc_b, 5 * lds)?);
                        let (la, lb) = (rd_u32(&h, &sel_a, 5 * sels)?, rd_u32(&h, &sel_b, 5 * sels)?);
                        let rows = if bn == 1 && rep % 2 == 1 { 1 } else { bn };
                        for t in 0..rows {
                            let nv = (pos0 + t + 1) >> 2;
                            let (ra, rb) = (&sa[t * lds..t * lds + nv], &sb[t * lds..t * lds + nv]);
                            let nd = ra.iter().zip(rb).filter(|(x, y)| x != y).count();
                            let n = la[t * sels] as usize;
                            let sel_ok = n == lb[t * sels] as usize && n + 2 <= sels && la[t * sels..t * sels + n + 2] == lb[t * sels..t * sels + n + 2];
                            if nd > 0 || !sel_ok {
                                bad += 1;
                                println!("MISMATCH pools {np} dist {dist} B {bn} row {t} rep {rep}: {nd} scores differ, selection {}", if sel_ok { "equal" } else { "DIFFERS" });
                            }
                        }
                        let gz = rd_u32(&h, &gh, 5 * 2048 + 2)?;
                        if gz.iter().any(|&x| x != 0) { bad += 1; println!("MISMATCH pools {np} dist {dist} B {bn}: histogram / counters not zero after the launch"); }
                        if rd_u32(&h, &err, 1)?[0] != 0 { bail!("device error flag set (spin timeout) at pools {np} B {bn}"); }
                    }
                }
                let (ma, mb) = (median(&mut ta[1..]), median(&mut tb[1..]));
                if verbose || dist == 0 { println!("pools {np:6} dist {dist} B {bn}: two launches {ma:7.2} us, scsel (G {g}) {mb:7.2} us ({:+.1} %)", (mb / ma - 1.0) * 100.0); }
            }
        }
    }
    if bad > 0 { bail!("scsel-test: {bad} mismatches"); }
    println!("scsel-test: ALL MATCH");
    Ok(())
}

/// `xtx gdno-test [--reps N] [--npf N]`: XTX_Q4_GDNOUT_FUSE kernels (gdn_bw_q4_abo / gdn_bw_q4_abvo: the GDN launch with the ssm_out
/// GEMV of its workgroups past the 32 heads) against gdn_bw_q4_ab / gdn_bw_q4_abv followed by the GEMV it replaces
/// (gemv_q8_0_t16_w2_u1, gemvb<B>_q8_0_t16_w2_u1). Random weights / inputs; compares the GEMV output, the state, the conv ring,
/// the GDN outputs (f32, q8, scales) and the saved operands bit for bit at several positions and B = 1..5, then times both
/// forms (event timing of 30 back-to-back launches, median).
pub fn gdno_test(a: &[String]) -> Result<()> {
    const GS: usize = 32 * 128 * 128; const LD: usize = 12288; const SAV: usize = 32 * 258; const K: usize = 4096; const NR: usize = 2048;
    let reps: usize = opt(a, "--reps").map(|v| v.parse()).transpose()?.unwrap_or(10).max(2);
    let npf: u32 = opt(a, "--npf").map(|v| v.parse()).transpose()?.unwrap_or(96).max(1);
    let h = Hip::new()?;
    let mq = h.load_module(&std::fs::read("kernels/q4.hsaco")?)?;
    let mg = h.load_module(&std::fs::read("kernels/gemv.hsaco")?)?;
    let (k_ab, k_abv, k_abo, k_abvo) = (h.kernel(&mq, "gdn_bw_q4_ab")?, h.kernel(&mq, "gdn_bw_q4_abv")?, h.kernel(&mq, "gdn_bw_q4_abo")?, h.kernel(&mq, "gdn_bw_q4_abvo")?);
    let k_g1 = h.kernel(&mg, "gemv_q8_0_t16_w2_u1")?;
    let k_gb: Vec<_> = (2..=5).map(|b| h.kernel(&mg, &format!("gemvb{b}_q8_0_t16_w2_u1"))).collect::<Result<_>>()?;
    let fb = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
    let mut seed = 5u64;
    let mut rnd = |n: usize, s: f32, o: f32| -> Vec<f32> { (0..n).map(|_| lcg(&mut seed) * s + o).collect() };
    let up = |v: &[u8]| -> Result<DevBuf> { let b = h.alloc(v.len().max(4))?; h.h2d(&b, v)?; Ok(b) };
    // Q8_0 rows: f16 scale (~0.01) + 32 int8
    let q8 = |rows: usize, k: usize, seed: &mut u64| -> Vec<u8> {
        let mut v = Vec::with_capacity(rows * k / 32 * 34);
        for _ in 0..rows * k / 32 {
            v.extend_from_slice(&crate::ktest::f32_to_f16(0.01 + 0.005 * lcg(seed)).to_le_bytes());
            for _ in 0..32 { v.push((lcg(seed) * 127.0) as i8 as u8); }
        }
        v
    };
    let mut s2 = 99u64;
    let wab = up(&q8(64, 2048, &mut s2))?;
    let wo = up(&q8(NR, K, &mut s2))?;
    let xq = up(&(0..5 * 2048).map(|_| (lcg(&mut s2) * 127.0) as i8 as u8).collect::<Vec<u8>>())?;
    let xd = up(&fb(&rnd(5 * 64, 0.01, 0.02)))?;
    let qkvz = up(&fb(&rnd(5 * LD, 1.0, 0.0)))?;
    let convw = up(&fb(&rnd(8192 * 4, 0.5, 0.0)))?;
    let dt = up(&fb(&rnd(32, 1.0, 0.0)))?;
    let ssma = up(&fb(&rnd(32, 1.0, 0.0).iter().map(|x| -x.exp()).collect::<Vec<f32>>()))?;
    let normw = up(&fb(&rnd(128, 0.5, 1.0)))?;
    let st0 = fb(&rnd(2 * GS, 0.05, 0.0)); let cv0 = fb(&rnd(8 * 8192, 1.0, 0.0));
    let (state, conv) = (h.alloc(2 * GS * 4)?, h.alloc(8 * 8192 * 4)?);
    let (outf, outq, outd) = (h.alloc(5 * K * 4)?, h.alloc(5 * K)?, h.alloc(5 * K / 32 * 4)?);
    let (y, sav, par, pos, cnt, err) = (h.alloc(5 * NR * 4)?, h.alloc(5 * SAV * 4)?, h.alloc(4)?, h.alloc(4)?, h.alloc(64)?, h.alloc(16)?);
    for b in [&par, &cnt, &err] { h.memset(b, 0)?; }
    let eps = (1e-6f32).to_bits() as i64;
    let pf16 = (NR * K / 32 * 34 / 16) as i64;
    let reset = |p: i32| -> Result<()> {
        h.sync()?; h.h2d(&state, &st0)?; h.h2d(&conv, &cv0)?; h.h2d(&pos, &p.to_le_bytes())?;
        for b in [&outf, &outq, &outd, &sav, &y] { h.memset(b, 0xff)?; }
        Ok(())
    };
    let snap = |nb: usize| -> Result<Vec<Vec<u8>>> {
        h.sync()?;
        let mut r = vec![];
        for (b, n) in [(&y, nb * NR * 4), (&state, 2 * GS * 4), (&conv, 8 * 8192 * 4), (&outf, nb * K * 4), (&outq, nb * K), (&outd, nb * K / 32 * 4), (&sav, nb * SAV * 4)] {
            let mut v = vec![0u8; n]; h.d2h(&mut v, b)?; r.push(v);
        }
        Ok(r)
    };
    // decode (nb = 0: gdn_bw_q4_ab form, B = 1 in place) or verify (nb tokens, not in place, sav)
    let common = |args: Args| args.buf(&qkvz).buf(&wab).buf(&xq).buf(&xd).buf(&convw).buf(&dt).buf(&ssma).buf(&normw).buf(&conv).buf(&state).buf(&par)
        .i64(GS as i64).buf(&pos);
    let run_ref = |nb: usize| -> Result<()> {
        if nb == 0 {
            h.run(&k_ab, (32 + npf, 1, 1), 1024, &mut common(Args::new()).buf(&outf).buf(&outq).buf(&outd).i64(eps).buf(&wo).i64(pf16))?;
        } else {
            h.run(&k_abv, (32 + npf, 1, 1), 1024, &mut common(Args::new()).i32(nb as i32).buf(&outf).buf(&outq).buf(&outd).buf(&sav).i64(eps).i32(0)
                .buf(&wo).i64(pf16))?;
        }
        if nb <= 1 {
            h.run(&k_g1, ((NR / 4) as u32, 1, 1), 64, &mut Args::new().buf(&wo).buf(&outq).buf(&outd).buf(&y).i32(K as i32).i32(NR as i32).i64(0)
                .ptr(std::ptr::null_mut()).i32(0).i32(0))
        } else {
            h.run(&k_gb[nb - 2], ((NR / 4) as u32, 1, 1), 64, &mut Args::new().buf(&wo).buf(&outq).buf(&outd).buf(&y).i32(K as i32).i32(NR as i32)
                .i32(K as i32).i32(NR as i32))
        }
    };
    let run_fused = |nb: usize| -> Result<()> {
        if nb == 0 {
            h.run(&k_abo, (32 + npf, 1, 1), 1024, &mut common(Args::new()).buf(&outf).buf(&outq).buf(&outd).i64(eps).buf(&wo).i64(pf16)
                .buf(&wo).buf(&y).i32(K as i32).i32(NR as i32).buf(&cnt).buf(&err))
        } else {
            h.run(&k_abvo, (32 + npf, 1, 1), 1024, &mut common(Args::new()).i32(nb as i32).buf(&outf).buf(&outq).buf(&outd).buf(&sav).i64(eps).i32(0)
                .buf(&wo).i64(pf16).buf(&wo).buf(&y).i32(K as i32).i32(NR as i32).buf(&cnt).buf(&err))
        }
    };
    let names = ["y (ssm_out)", "state", "conv", "outf", "outq", "outd", "sav"];
    let mut bad = 0;
    for &p in &[0i32, 1, 3, 7, 100, 4097] {
        for nb in 0..=5usize {
            let rows = nb.max(1);
            for rep in 0..2 {
                reset(p)?; run_ref(nb)?; let r = snap(rows)?;
                reset(p)?; run_fused(nb)?; let f = snap(rows)?;
                let diff: Vec<&str> = (0..7).filter(|&i| !(nb == 0 && i == 6) && r[i] != f[i]).map(|i| names[i]).collect();
                if !diff.is_empty() { bad += 1; println!("MISMATCH pos {p} {} rep {rep}: {diff:?}", if nb == 0 { "decode".to_string() } else { format!("verify B {nb}") }); }
                let c = rd_u32(&h, &cnt, 2)?;
                if c != [0, 0] { bad += 1; println!("MISMATCH pos {p} B {nb}: counters not reset {c:?}"); }
                if rd_u32(&h, &err, 1)?[0] != 0 { bail!("device error flag set (spin timeout) at pos {p} B {nb}"); }
            }
        }
    }
    println!("gdno-test identity: {}", if bad == 0 { "ALL MATCH".to_string() } else { format!("{bad} MISMATCHES") });
    // timing: 30 back-to-back launches (a layer stack's worth), state slot not reset (values drift, timing only)
    h.h2d(&pos, &1000i32.to_le_bytes())?;
    let (e0, e1) = (h.event()?, h.event()?);
    for nb in [0usize, 3] {
        let (mut tr, mut tf) = (vec![], vec![]);
        for _ in 0..reps {
            h.record(&e0)?; for _ in 0..30 { run_ref(nb)?; } h.record(&e1)?; h.sync()?; tr.push(h.elapsed(&e0, &e1)? as f64 * 1e3 / 30.0);
            h.record(&e0)?; for _ in 0..30 { run_fused(nb)?; } h.record(&e1)?; h.sync()?; tf.push(h.elapsed(&e0, &e1)? as f64 * 1e3 / 30.0);
        }
        let (mr, mf) = (median(&mut tr), median(&mut tf));
        println!("{}: gdn + ssm_out GEMV {mr:7.2} us, fused {mf:7.2} us ({:+.1} %) per layer", if nb == 0 { "decode B=1".to_string() } else { format!("verify B={nb}") }, (mf / mr - 1.0) * 100.0);
    }
    if bad > 0 { bail!("gdno-test: {bad} mismatches"); }
    Ok(())
}

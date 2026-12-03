//! Unit tests / microbenchmarks of the batched kernels (checked by tools/check_prefill_kernels.py).
use crate::gguf::{Gguf, QType};
use crate::hip::{Args, Hip};
use crate::prefill::{null, PK};
use crate::{flag, opt};
use anyhow::{bail, Result};

fn rd(path: &str) -> Result<Vec<u8>> { Ok(std::fs::read(path)?) }
fn lcg(seed: &mut u64) -> f32 { *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); ((*seed >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0 }
fn f16_bytes(v: &[f32]) -> Vec<u8> { v.iter().flat_map(|x| f32_to_f16(*x).to_le_bytes()).collect() }
pub fn f32_to_f16(x: f32) -> u16 {
    // round to nearest even (normal + subnormal range, |x| < 65504)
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

pub fn wmma_test(_a: &[String]) -> Result<()> {
    let h = Hip::new()?;
    let pk = PK::load(&h)?;
    let mut seed = 7u64;
    let a: Vec<f32> = (0..256).map(|_| (lcg(&mut seed) * 8.0).round() / 8.0).collect();
    let b: Vec<f32> = (0..256).map(|_| (lcg(&mut seed) * 8.0).round() / 8.0).collect();
    let (da, db, dd) = (h.alloc(512)?, h.alloc(512)?, h.alloc(1024)?);
    h.h2d(&da, &f16_bytes(&a))?; h.h2d(&db, &f16_bytes(&b))?;
    h.run(&pk.wmma_test, (1, 1, 1), 32, &mut Args::new().buf(&da).buf(&db).buf(&dd))?;
    h.sync()?;
    let mut out = vec![0u8; 1024]; h.d2h(&mut out, &dd)?;
    let d: Vec<f32> = out.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
    let mut maxd = 0f32;
    for i in 0..16 { for j in 0..16 {
        let r: f32 = (0..16).map(|k| a[i * 16 + k] * b[k * 16 + j]).sum();
        maxd = maxd.max((r - d[i * 16 + j]).abs());
    } }
    println!("wmma layout test: max |D - A*B| = {maxd:e} -> {}", if maxd < 1e-4 { "OK" } else { "MISMATCH" });
    Ok(())
}

/// gemm-test <gguf> <tensor> --x X.f16 --m M --out Y.f32 [--expert E] [--bm 64|128] [--grouped]
/// --grouped: rows gathered in reverse order through xrows, tiles (0..37, 37..M) from a device tile list
pub fn gemm_test(a: &[String], path: &str, name: &str) -> Result<()> {
    let g = Gguf::open(path)?;
    let t = g.tensor(name)?;
    let k = t.dims[0] as usize; let n = t.dims[1] as usize;
    let ne = t.dims.get(2).copied().unwrap_or(1) as usize;
    let e: usize = opt(a, "--expert").map(|v| v.parse().unwrap()).unwrap_or(0);
    let m: usize = opt(a, "--m").unwrap().parse()?;
    let bm: u32 = opt(a, "--bm").map(|v| v.parse().unwrap()).unwrap_or(64);
    let eb = t.n_bytes() as usize / ne;
    let h = Hip::new()?;
    let pk = PK::load(&h)?;
    let data = g.bytes(t);
    let w = h.alloc(eb)?; h.h2d(&w, &data[e * eb..(e + 1) * eb])?;
    let xb = rd(opt(a, "--x").unwrap())?;
    let float = matches!(t.qtype, QType::F32 | QType::BF16);
    let x = h.alloc(xb.len())?; h.h2d(&x, &xb)?;
    let y = h.alloc(m * n * 4)?;
    if float {
        pk.gemmf(&h, t.qtype, w.ptr, k, n, x.ptr, k, y.ptr, n, m)?;
    } else if flag(a, "--grouped") {
        let rows: Vec<i32> = (0..m as i32).rev().collect();
        let xr = h.alloc(m * 4)?; h.h2d(&xr, &rows.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>())?;
        let split = 37.min(m);
        let mut tl: Vec<i32> = vec![];
        let mut r0 = 0;
        for (s, len) in [(0, split), (split, m - split)] { let _ = s; let mut o = 0; while o < len { let c = (len - o).min(bm as usize); tl.extend([0, (r0 + o) as i32, c as i32]); o += c; } r0 += len; }
        let nt = tl.len() / 3;
        let tiles = h.alloc(tl.len() * 4)?; h.h2d(&tiles, &tl.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>())?;
        let ntb = h.alloc(4)?; h.h2d(&ntb, &(nt as i32).to_le_bytes())?;
        pk.gemm(&h, t.qtype, w.ptr, 0, k, n, x.ptr, k, xr.ptr, y.ptr, n, m, tiles.ptr, ntb.ptr, nt + 3, bm)?;
    } else {
        pk.gemm(&h, t.qtype, w.ptr, 0, k, n, x.ptr, k, null(), y.ptr, n, m, null(), null(), 0, bm)?;
    }
    h.sync()?;
    let mut out = vec![0u8; m * n * 4]; h.d2h(&mut out, &y)?;
    std::fs::write(opt(a, "--out").unwrap(), &out)?;
    println!("gemm {name} {:?} K={k} N={n} M={m} expert={e} bm={bm} grouped={} done", t.qtype, flag(a, "--grouped"));
    Ok(())
}

/// gemm-bench <gguf> <tensor> [--m 2048] [--bm 64|128] [--reps 5]: dense (2-D) or MoE (3-D: random top-8 routing of
/// m tokens over all experts, grouped through moe_count/scan/scatter like the prefill)
pub fn gemm_bench(a: &[String], path: &str, name: &str) -> Result<()> {
    let g = Gguf::open(path)?;
    let t = g.tensor(name)?;
    let k = t.dims[0] as usize; let n = t.dims[1] as usize;
    let ne = t.dims.get(2).copied().unwrap_or(1) as usize;
    let m: usize = opt(a, "--m").map(|v| v.parse().unwrap()).unwrap_or(2048);
    let reps: usize = opt(a, "--reps").map(|v| v.parse().unwrap()).unwrap_or(5);
    let h = Hip::new()?;
    let pk = PK::load(&h)?;
    let w = h.alloc(t.n_bytes() as usize)?; h.h2d(&w, g.bytes(t))?;
    let eb = t.n_bytes() as usize / ne;
    let mut seed = 11u64;
    let rows = if ne > 1 { m * 8 } else { m };
    let xs: Vec<f32> = (0..m * k).map(|_| lcg(&mut seed)).collect();
    let isf = matches!(t.qtype, QType::F32 | QType::BF16);
    let x = if isf { let b: Vec<u8> = xs.iter().flat_map(|v| v.to_le_bytes()).collect(); let d = h.alloc(b.len())?; h.h2d(&d, &b)?; d }
            else { let d = h.alloc(m * k * 2)?; h.h2d(&d, &f16_bytes(&xs))?; d };
    let y = h.alloc(rows * n * 4)?;
    let (e0, e1) = (h.event()?, h.event()?);
    let bms: Vec<u32> = match opt(a, "--bm") { Some(v) => v.split(',').map(|s| s.parse().unwrap()).collect(), None => vec![64, 128] };
    for bm in bms {
        let mut run: Box<dyn FnMut() -> Result<()>> = if ne > 1 {
            // random distinct top-8 per token
            let mut ids = vec![];
            for _ in 0..m { let mut s: Vec<i32> = vec![]; while s.len() < 8 { let e = ((lcg(&mut seed) * 0.5 + 0.5) * ne as f32) as i32 % ne as i32; if !s.contains(&e) { s.push(e); } } ids.extend(s); }
            let dids = h.alloc(ids.len() * 4)?; h.h2d(&dids, &ids.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>())?;
            let counts = h.alloc(256 * 4)?; let cursor = h.alloc(256 * 4)?;
            let max_tiles = rows.div_ceil(bm as usize) + ne;
            let tiles = h.alloc(max_tiles * 12)?; let ntb = h.alloc(4)?;
            let st = h.alloc(rows * 4)?; let pof = h.alloc(rows * 4)?;
            h.memset(&counts, 0)?; // moe_scan re-zeroes it after use
            h.run(&pk.count, (rows.div_ceil(256) as u32, 1, 1), 256, &mut Args::new().buf(&dids).i32(rows as i32).buf(&counts))?;
            h.run(&pk.scan, (1, 1, 1), 256, &mut Args::new().buf(&counts).buf(&cursor).buf(&tiles).buf(&ntb).i32(bm as i32))?;
            h.run(&pk.scatter, (rows.div_ceil(256) as u32, 1, 1), 256, &mut Args::new().buf(&dids).i32(rows as i32).buf(&cursor).buf(&st).buf(&pof))?;
            h.sync()?;
            let mut nt = [0u8; 4]; h.d2h(&mut nt, &ntb)?;
            println!("  routing: {} tiles of <= {bm} rows over {ne} experts", i32::from_le_bytes(nt));
            let q = t.qtype; let (wp, xp, yp) = (w.ptr, x.ptr, y.ptr);
            let pkr = &pk; let hr = &h;
            let keep = (dids, counts, cursor, pof);
            Box::new(move || { let _ = &keep; pkr.gemm(hr, q, wp, eb, k, n, xp, k, st.ptr, yp, n, rows, tiles.ptr, ntb.ptr, max_tiles, bm) })
        } else {
            let q = t.qtype; let (wp, xp, yp) = (w.ptr, x.ptr, y.ptr); let pkr = &pk; let hr = &h;
            Box::new(move || if matches!(q, QType::F32 | QType::BF16) { pkr.gemmf(hr, q, wp, k, n, xp, k, yp, n, m) }
                             else { pkr.gemm(hr, q, wp, 0, k, n, xp, k, null(), yp, n, m, null(), null(), 0, bm) })
        };
        for _ in 0..3 { run()?; }
        let mut best = f64::MAX;
        for _ in 0..reps {
            h.record(&e0)?; for _ in 0..5 { run()?; } h.record(&e1)?;
            best = best.min(h.elapsed(&e0, &e1)? as f64 / 5.0);
        }
        let flops = 2.0 * rows as f64 * k as f64 * n as f64;
        println!("gemm-bench {name} {:?} K={k} N={n} rows={rows} bm={bm}: {best:.3} ms, {:.1} TFLOP/s", t.qtype, flops / best / 1e9);
    }
    Ok(())
}

/// fattn-test --dir D: reads D/meta.txt (T pos0 ctx nsplit kq8 vq8 vrot path), D/q.f16 [T][16][256], D/k.bin and D/v.bin
/// (both kv heads of one layer in the device cache format, see kernels/prefill.hip); path p = prefill fattn + attn_merge2,
/// d = decode fdq (T <= 5 tokens, verify layout) + attn_merge_b; writes D/out.f32 [T][4096] (gate = sigmoid(0) = 0.5)
pub fn fattn_test(a: &[String]) -> Result<()> {
    let dir = opt(a, "--dir").unwrap();
    let meta: Vec<String> = std::fs::read_to_string(format!("{dir}/meta.txt"))?.split_whitespace().map(|s| s.to_string()).collect();
    let u = |i: usize| -> usize { meta[i].parse().unwrap() };
    let (t, pos0, ctx, nsplit) = (u(0), u(1), u(2), u(3));
    let kv = crate::prefill::KvFmt { kq8: u(4) != 0, vq8: u(5) != 0, krot: false, vrot: u(6) != 0 };
    let dec = meta[7] == "d";
    let chunk: Option<usize> = meta[7].strip_prefix('c').map(|c| c.parse().unwrap());   // c<N>: chunked q8 prefill path
    let h = Hip::new()?;
    let pk = PK::load(&h)?;
    let up = |f: &str| -> Result<crate::hip::DevBuf> { let b = rd(&format!("{dir}/{f}"))?; let d = h.alloc(b.len())?; h.h2d(&d, &b)?; Ok(d) };
    let (q, kc, vc) = (up("q.f16")?, up("k.bin")?, up("v.bin")?);
    let pos = h.alloc(4)?; h.h2d(&pos, &(pos0 as i32).to_le_bytes())?;
    let po = h.alloc(nsplit * t * 16 * 256 * 4)?; let pml = h.alloc(nsplit * t * 16 * 2 * 4)?;
    let gate = h.alloc(t * 9216 * 4)?; h.memset(&gate, 0)?;
    let out = h.alloc(t * 4096 * 4)?;
    if std::env::var("XTX_TEST_NANFILL").is_ok() { h.memset(&po, 0xFF)?; h.memset(&pml, 0xFF)?; }
    if dec {
        pk.fdq(&h, kv, q.ptr, kc.ptr, vc.ptr, ctx, t, pos.ptr, nsplit, po.ptr, pml.ptr)?;
        h.run(&pk.merge_b, (16, t as u32, 1), 256, &mut Args::new().buf(&po).buf(&pml).i32(nsplit as i32).buf(&pos).buf(&gate).i32(9216)
            .buf(&out).ptr(null()).ptr(null()).ptr(null()).i32(kv.vrot as i32))?;
    } else {
        match chunk {
            Some(c) => {
                let (ks, vs) = (h.alloc(2 * c * 512)?, h.alloc(2 * c * 512)?);
                let (po2, pml2) = (h.alloc(t * 16 * 256 * 4)?, h.alloc(t * 16 * 2 * 4)?);
                pk.fattn_q8(&h, kv, q.ptr, kc.ptr, vc.ptr, ctx, t, pos.ptr, pos0 + t, po.ptr, pml.ptr, ks.ptr, vs.ptr, c, po2.ptr, pml2.ptr)?;
            }
            None => pk.fattn(&h, kv, q.ptr, kc.ptr, vc.ptr, ctx, t, pos.ptr, nsplit, po.ptr, pml.ptr)?,
        }
        h.run(&pk.merge, (16, t as u32, 1), 256, &mut Args::new().buf(&po).buf(&pml).i32(nsplit as i32).i32(t as i32).buf(&pos).buf(&gate).i32(9216)
            .buf(&out).ptr(null()).ptr(null()).ptr(null()).i32(kv.vrot as i32))?;
    }
    h.sync()?;
    let mut o = vec![0u8; t * 4096 * 4]; h.d2h(&mut o, &out)?;
    std::fs::write(format!("{dir}/out.f32"), &o)?;
    println!("fattn-test {} T={t} pos0={pos0} ctx={ctx} nsplit={nsplit} {:?} done", if dec { "decode" } else { "prefill" }, kv);
    Ok(())
}

/// prep-test --dir D: D/meta.txt (T pos0 ctx kq8 vq8 krot vrot), D/qkv.f32 [T][9216], D/qn.f32 [256], D/kn.f32 [256];
/// runs attn_prep_b, writes D/q16.f16 [T][16][256], D/k.bin, D/v.bin (one layer, both kv heads, device format)
pub fn prep_test(a: &[String]) -> Result<()> {
    let dir = opt(a, "--dir").unwrap();
    let meta: Vec<usize> = std::fs::read_to_string(format!("{dir}/meta.txt"))?.split_whitespace().map(|s| s.parse().unwrap()).collect();
    let (t, pos0, ctx) = (meta[0], meta[1], meta[2]);
    let kv = crate::prefill::KvFmt { kq8: meta[3] != 0, vq8: meta[4] != 0, krot: meta[5] != 0, vrot: meta[6] != 0 };
    let h = Hip::new()?;
    let pk = PK::load(&h)?;
    let up = |f: &str| -> Result<crate::hip::DevBuf> { let b = rd(&format!("{dir}/{f}"))?; let d = h.alloc(b.len())?; h.h2d(&d, &b)?; Ok(d) };
    let (qkv, qn, kn) = (up("qkv.f32")?, up("qn.f32")?, up("kn.f32")?);
    let (kc, vc) = (h.alloc(2 * kv.hsk(ctx))?, h.alloc(2 * kv.hsv(ctx))?);
    h.memset(&kc, 0)?; h.memset(&vc, 0)?;
    let q16 = h.alloc(t * 4096 * 2)?;
    let pos = h.alloc(4)?; h.h2d(&pos, &(pos0 as i32).to_le_bytes())?;
    let theta_scale = 10000000f32.powf(-2.0 / 64.0);
    pk.prep(&h, kv, qkv.ptr, 9216, qn.ptr, kn.ptr, kc.ptr, vc.ptr, pos.ptr, ctx, t, q16.ptr, 1.0 / 16.0, 1e-6, theta_scale, 64)?;
    h.sync()?;
    let dl = |b: &crate::hip::DevBuf, f: &str| -> Result<()> { let mut v = vec![0u8; b.bytes]; h.d2h(&mut v, b)?; std::fs::write(format!("{dir}/{f}"), &v)?; Ok(()) };
    dl(&q16, "q16.f16")?; dl(&kc, "k.bin")?; dl(&vc, "v.bin")?;
    println!("prep-test T={t} pos0={pos0} ctx={ctx} {kv:?} done");
    Ok(())
}

/// fattn-bench --depth D --t T [--nsplit N] [--ctx C] [--dec NT] [--kv-type f16|q8_0 / -ctk / -ctv]: one layer's KV (both kv
/// heads) filled with random data, timed attention + merge. Prefill: T query tokens after D cached keys (fattn);
/// --dec NT: decode/verify kernel fdq with NT (1..5) tokens at positions D.., nsplit = ctx/256 (max 256) unless --nsplit.
pub fn fattn_bench(a: &[String]) -> Result<()> {
    let depth: usize = opt(a, "--depth").unwrap_or("0").parse()?;
    let dec: Option<usize> = opt(a, "--dec").map(|v| v.parse().unwrap());
    let t: usize = dec.unwrap_or(opt(a, "--t").unwrap_or("2048").parse()?);
    let ctx: usize = opt(a, "--ctx").map(|v| v.parse().unwrap()).unwrap_or((depth + t).div_ceil(256) * 256);
    let nsplit: usize = opt(a, "--nsplit").map(|v| v.parse().unwrap()).unwrap_or(if dec.is_some() { (ctx / 256).clamp(1, 256) } else { 1 });
    if depth + t > ctx { bail!("ctx too small"); }
    let kv = crate::prefill::kv_fmt();
    let h = Hip::new()?;
    let pk = PK::load(&h)?;
    let mut seed = 5u64;
    let rnd: Vec<f32> = (0..(1 << 20)).map(|_| lcg(&mut seed)).collect();
    let rb = f16_bytes(&rnd);
    let fill = |n: usize, q8: bool| -> Result<crate::hip::DevBuf> {
        let d = h.alloc(n)?;
        let mut o = 0; while o < n { let c = (n - o).min(rb.len()); h.h2d_at(&d, o, &rb[..c])?; o += c; }
        if q8 {   // valid f16 scales (0.02) after the int8 values of each head
            let sc = f16_bytes(&vec![0.02f32; ctx * 8]);
            for kvh in 0..2 { h.h2d_at(&d, kvh * ctx * 272 + ctx * 256, &sc)?; }
        }
        Ok(d)
    };
    // --rot N: N copies of the layer's KV, used in rotation (cold cache: working set > the 96 MB Infinity Cache)
    let nrot: usize = opt(a, "--rot").map(|v| v.parse().unwrap()).unwrap_or(1);
    let mut kvs = vec![];
    for _ in 0..nrot { kvs.push((fill(2 * kv.hsk(ctx), kv.kq8)?, fill(2 * kv.hsv(ctx), kv.vq8)?)); }
    let q = fill(t * 16 * 256 * 2, false)?;
    let ri = std::cell::Cell::new(0usize);
    let chunk: Option<usize> = opt(a, "--chunk").map(|v| v.parse().unwrap());
    let scr = match chunk { Some(c) => Some((h.alloc(2 * c * 512)?, h.alloc(2 * c * 512)?, h.alloc(t * 16 * 256 * 4)?, h.alloc(t * 16 * 2 * 4)?)), None => None };
    let pos = h.alloc(4)?; h.h2d(&pos, &(depth as i32).to_le_bytes())?;
    let po = h.alloc(nsplit * t * 16 * 256 * 4)?; let pml = h.alloc(nsplit * t * 16 * 2 * 4)?;
    let gate = h.alloc(t * 9216 * 4)?; h.memset(&gate, 0)?;
    let out = h.alloc(t * 4096 * 4)?;
    let run = || -> Result<()> {
        let (kc, vc) = &kvs[ri.get() % nrot]; ri.set(ri.get() + 1);
        if dec.is_some() {
            pk.fdq(&h, kv, q.ptr, kc.ptr, vc.ptr, ctx, t, pos.ptr, nsplit, po.ptr, pml.ptr)?;
            h.run(&pk.merge_b, (16, t as u32, 1), 256, &mut Args::new().buf(&po).buf(&pml).i32(nsplit as i32).buf(&pos).buf(&gate).i32(9216)
                .buf(&out).ptr(null()).ptr(null()).ptr(null()).i32(kv.vrot as i32))
        } else {
            match (&scr, chunk) {
                (Some((ks, vs, po2, pml2)), Some(c)) => { pk.fattn_q8(&h, kv, q.ptr, kc.ptr, vc.ptr, ctx, t, pos.ptr, depth + t, po.ptr, pml.ptr, ks.ptr, vs.ptr, c, po2.ptr, pml2.ptr)?; }
                _ => pk.fattn(&h, kv, q.ptr, kc.ptr, vc.ptr, ctx, t, pos.ptr, nsplit, po.ptr, pml.ptr)?,
            }
            h.run(&pk.merge, (16, t as u32, 1), 256, &mut Args::new().buf(&po).buf(&pml).i32(nsplit as i32).i32(t as i32).buf(&pos).buf(&gate).i32(9216)
                .buf(&out).ptr(null()).ptr(null()).ptr(null()).i32(kv.vrot as i32))
        }
    };
    for _ in 0..3 { run()?; }
    let (e0, e1) = (h.event()?, h.event()?);
    let mut best = f64::MAX;
    let iters = if dec.is_some() { 50 } else { 3 };
    for _ in 0..5 { h.record(&e0)?; for _ in 0..iters { run()?; } h.record(&e1)?; best = best.min(h.elapsed(&e0, &e1)? as f64 / iters as f64); }
    // causal work: token i sees depth + i + 1 keys
    let keys: f64 = (0..t).map(|i| (depth + i + 1) as f64).sum();
    let flops = keys * 16.0 * 256.0 * 4.0;
    let bytes = (depth + t) as f64 * 2.0 * (kv.hsk(1) + kv.hsv(1)) as f64;
    println!("fattn-bench {} {} depth={depth} T={t} nsplit={nsplit} ctx={ctx} rot={nrot}: {:.1} us per layer, {:.1} TFLOP/s, KV read once {:.0} GB/s",
             if dec.is_some() { "decode" } else { "prefill" }, kv.describe(), best * 1e3, flops / best / 1e9, bytes / best / 1e6);
    Ok(())
}

/// argmax_step (1 workgroup) vs argmax_mb (multi-workgroup, Opt 2): same token on random rows with planted ties,
/// all-equal and -inf rows; GPU time per call (hipGraph of 100 back-to-back calls, best of 5).
/// xtx argmax-bench [--n 248320]
pub fn argmax_bench(a: &[String]) -> Result<()> {
    let h = Hip::new()?;
    let m = h.load_module(&rd("kernels/model.hsaco")?)?;
    let (k1, k2) = (h.kernel(&m, "argmax_step")?, h.kernel(&m, "argmax_mb")?);
    let nmax: usize = opt(a, "--n").map(|v| v.parse().unwrap()).unwrap_or(248320);
    let x = h.alloc(nmax * 4)?;
    let (t1, t2, p1, p2) = (h.alloc(4)?, h.alloc(4)?, h.alloc(4)?, h.alloc(4)?);
    let amx = h.alloc(2048 + 64)?; h.memset(&amx, 0)?;
    let cnt = unsafe { (amx.ptr as *mut u8).add(2048) } as *mut std::ffi::c_void;
    let mut seed = 99u64;
    let mut bad = 0;
    let rdi = |b: &crate::hip::DevBuf| -> Result<i32> { let mut v = [0u8; 4]; h.d2h(&mut v, b)?; Ok(i32::from_le_bytes(v)) };
    let launch = |k: &crate::hip::Kernel, n: usize, tok: &crate::hip::DevBuf, pos: &crate::hip::DevBuf, mb: bool| -> Result<()> {
        if mb { h.run(k, (n.div_ceil(1024).clamp(1, 256) as u32, 1, 1), 256, &mut Args::new().buf(&x).i32(n as i32).buf(tok).buf(pos).buf(&amx).ptr(cnt).ptr(std::ptr::null_mut()).ptr(std::ptr::null_mut())) }
        else { h.run(k, (1, 1, 1), 1024, &mut Args::new().buf(&x).i32(n as i32).buf(tok).buf(pos)) }
    };
    let mut cases = 0;
    for &n in &[nmax, 248320.min(nmax), 131072.min(nmax), 16384, 4096, 1000, 33, 7, 1] {
        for kind in 0..5 {
            let mut v: Vec<f32> = (0..n).map(|_| lcg(&mut seed)).collect();
            match kind {
                1 => { let mx = 3.0; for j in 0..5 { let i = ((seed >> (8 * j)) as usize) % n; v[i] = mx; } }   // ties at the max
                2 => { for e in v.iter_mut() { *e = 0.5; } }
                3 => { for e in v.iter_mut() { *e = f32::NEG_INFINITY; } }
                4 => { let i = n - 1; v[i] = 9.0; }
                _ => {}
            }
            h.h2d(&x, &v.iter().flat_map(|f| f.to_le_bytes()).collect::<Vec<u8>>())?;
            launch(&k1, n, &t1, &p1, false)?; launch(&k2, n, &t2, &p2, true)?; h.sync()?;
            let (a1, a2) = (rdi(&t1)?, rdi(&t2)?);
            // host reference (ties -> lower index; all -inf -> index of the first element with v > -inf, none: argmax_step's 0x7fffffff)
            let mut hb = f32::NEG_INFINITY; let mut hi = 0x7fffffffi32;
            for (i, &e) in v.iter().enumerate() { if e > hb { hb = e; hi = i as i32; } }
            cases += 1;
            if a1 != a2 || a1 != hi { bad += 1; println!("MISMATCH n {n} kind {kind}: argmax_step {a1} argmax_mb {a2} host {hi}"); }
        }
    }
    let (q1, q2) = (rdi(&p1)?, rdi(&p2)?);
    println!("argmax-bench: {cases} cases, {bad} mismatches; pos counters {q1} / {q2} (must be equal)");
    for &n in &[248320.min(nmax), 16384] {
        for (name, k, mb) in [("argmax_step", &k1, false), ("argmax_mb", &k2, true)] {
            h.sync()?; h.begin_capture()?;
            for _ in 0..100 { launch(k, n, &t1, &p1, mb)?; }
            let g = h.end_capture()?;
            let mut best = f32::MAX;
            for _ in 0..5 { best = best.min(h.timed(|| h.graph_launch(&g))? / 100.0); }
            println!("  n {n:6}: {name:12} {:.2} us/call", best * 1e3);
        }
    }
    Ok(())
}

/// MoE routing: route_wave (current) vs the pre-Opt-2 reference on R random rows (with ties / equal values / huge
/// logits): ids and weight bits must be identical; GPU time of a single-row routing (graph of 100 calls, best of 5).
pub fn route_bench(a: &[String]) -> Result<()> {
    let h = Hip::new()?;
    let m = h.load_module(&rd("kernels/model.hsaco")?)?;
    let k = h.kernel(&m, "route_rows")?;
    let rows: usize = opt(a, "--rows").map(|v| v.parse().unwrap()).unwrap_or(4096);
    let mut seed = 5u64;
    let mut v = vec![0f32; rows * 257];
    for r in 0..rows {
        let kind = r % 6;
        for j in 0..257 {
            let u = lcg(&mut seed);
            v[r * 257 + j] = match kind {
                0 => u * 4.0,
                1 => (u * 8.0).round() / 2.0,          // many exact ties
                2 => 0.25,                               // all equal
                3 => u * 60.0,                           // large spread (underflowing exps)
                4 => if j % 37 == 0 { 3.0 } else { u },  // planted ties at the top
                _ => (u * 1e-3) - 2.0,                   // tiny differences
            };
        }
    }
    let x = h.alloc(rows * 257 * 4)?;
    h.h2d(&x, &v.iter().flat_map(|f| f.to_le_bytes()).collect::<Vec<u8>>())?;
    let (i0, i1, w0, w1) = (h.alloc(rows * 32)?, h.alloc(rows * 32)?, h.alloc(rows * 36)?, h.alloc(rows * 36)?);
    let launch = |n: usize, ids: &crate::hip::DevBuf, wts: &crate::hip::DevBuf, which: i32| h.run(&k, (n as u32, 1, 1), 32, &mut Args::new().buf(&x).buf(ids).buf(wts).i32(which));
    launch(rows, &i0, &w0, 0)?; launch(rows, &i1, &w1, 1)?; h.sync()?;
    let rd = |b: &crate::hip::DevBuf, n: usize| -> Result<Vec<u8>> { let mut o = vec![0u8; n]; h.d2h(&mut o, b)?; Ok(o) };
    let (a0, a1, b0, b1) = (rd(&i0, rows * 32)?, rd(&i1, rows * 32)?, rd(&w0, rows * 36)?, rd(&w1, rows * 36)?);
    let bad_ids = (0..rows).filter(|&r| a0[r * 32..(r + 1) * 32] != a1[r * 32..(r + 1) * 32]).count();
    let bad_w = (0..rows).filter(|&r| b0[r * 36..(r + 1) * 36] != b1[r * 36..(r + 1) * 36]).count();
    println!("route-bench: {rows} rows, rows with different ids {bad_ids}, with different weight bits {bad_w}");
    for (name, which) in [("route_wave", 0), ("reference", 1), ("floor (load+store only)", 3)] {
        h.sync()?; h.begin_capture()?;
        for _ in 0..100 { launch(1, &i0, &w0, which)?; }
        let g = h.end_capture()?;
        let mut best = f32::MAX;
        for _ in 0..5 { best = best.min(h.timed(|| h.graph_launch(&g))? / 100.0); }
        println!("  {name:10} {:.2} us/call (1 row)", best * 1e3);
    }
    Ok(())
}

/// Gated DeltaNet decode / verify kernels (Opt 3). Identity: gdn_bw vs gdn_step (B = 1, in place) and gdn_b (B = 1..5,
/// slot par -> 1-par, saved operands) on random inputs at several positions (state slots, conv ring, outf/outq/outd,
/// sav compared bitwise). Speed: GPU time per call from a hipGraph of NL launches, each on another layer copy (NL x 4 MB
/// of state > the 96 MB Infinity Cache: cold state as in the model), best of 5; gdn_replay over 30 layers.
/// xtx gdn-bench [--nl 64] [--no-ident] [--no-time]
pub fn gdn_bench(a: &[String]) -> Result<()> {
    use crate::hip::DevBuf;
    const GS: usize = 32 * 128 * 128; const LD: usize = 12288; const SAV: usize = 32 * 258;
    let h = Hip::new()?;
    let m = h.load_module(&rd("kernels/model.hsaco")?)?;
    let nl: usize = opt(a, "--nl").map(|v| v.parse().unwrap()).unwrap_or(64);
    let kstep = h.kernel(&m, "gdn_step")?; let kb = h.kernel(&m, "gdn_b")?; let kbw = h.kernel(&m, "gdn_bw")?;
    let krep = h.kernel(&m, "gdn_replay")?; let kfl = h.kernel(&m, "gdn_floor")?;
    let fb = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
    let mut seed = 31u64;
    let mut rnd = |n: usize, s: f32, o: f32| -> Vec<f32> { (0..n).map(|_| lcg(&mut seed) * s + o).collect() };
    let state = h.alloc(nl * 2 * GS * 4)?; let conv = h.alloc(nl * 8 * 8192 * 4)?;
    let st0 = fb(&rnd(2 * GS, 0.05, 0.0)); let cv0 = fb(&rnd(8 * 8192, 1.0, 0.0));
    for l in 0..nl { h.h2d_at(&state, l * 2 * GS * 4, &st0)?; h.h2d_at(&conv, l * 8 * 8192 * 4, &cv0)?; }
    let up = |v: Vec<f32>| -> Result<DevBuf> { let b = h.alloc(v.len() * 4)?; h.h2d(&b, &fb(&v))?; Ok(b) };
    let qkvz = up(rnd(5 * LD, 1.0, 0.0))?; let ab = up(rnd(5 * 64, 2.0, 0.0))?; let convw = up(rnd(8192 * 4, 0.5, 0.0))?;
    let dt = up(rnd(32, 1.0, 0.0))?; let ssma = up(rnd(32, 1.0, 0.0).iter().map(|x| -x.exp()).collect())?; let normw = up(rnd(128, 0.5, 1.0))?;
    let (outf, outq, outd) = (h.alloc(5 * 4096 * 4)?, h.alloc(5 * 4096)?, h.alloc(5 * 128 * 4)?);
    let sav = h.alloc(nl * 5 * SAV * 4)?;
    let par = h.alloc(4)?; h.memset(&par, 0)?; let pos = h.alloc(4)?; let nacc = h.alloc(4)?;
    let eps = (1e-6f32).to_bits() as i64;
    let lp = |b: &DevBuf, off: usize| unsafe { (b.ptr as *mut u8).add(off) } as *mut std::ffi::c_void;
    // which: 0 = gdn_step, 1 = gdn_b, 2 = gdn_bw (inplace flag); layer copy l, batch nb
    let launch = |which: u32, l: usize, nb: usize, inplace: bool, with_sav: bool| -> Result<()> {
        let base = Args::new().buf(&qkvz).buf(&ab).buf(&convw).buf(&dt).buf(&ssma).buf(&normw).ptr(lp(&conv, l * 8 * 8192 * 4))
            .ptr(lp(&state, l * 2 * GS * 4)).buf(&par).i64(GS as i64).buf(&pos);
        let sv = if with_sav { lp(&sav, l * 5 * SAV * 4) } else { std::ptr::null_mut() };
        match which {
            0 => h.run(&kstep, (32, 1, 1), 256, &mut base.buf(&outf).buf(&outq).buf(&outd).i64(eps)),
            1 => h.run(&kb, (32, 1, 1), 256, &mut base.i32(nb as i32).buf(&outf).buf(&outq).buf(&outd).ptr(sv).i64(eps)),
            _ => h.run(&kbw, (32, 1, 1), 1024, &mut base.i32(nb as i32).buf(&outf).buf(&outq).buf(&outd).ptr(sv).i64(eps).i32(inplace as i32)),
        }
    };
    let snap = |nb: usize| -> Result<Vec<Vec<u8>>> {
        h.sync()?;
        let mut r = vec![];
        for (b, n) in [(&state, 2 * GS * 4), (&conv, 8 * 8192 * 4), (&outf, nb * 4096 * 4), (&outq, nb * 4096), (&outd, nb * 128 * 4), (&sav, nb * SAV * 4)] {
            let mut v = vec![0u8; n]; h.d2h(&mut v, b)?; r.push(v);
        }
        Ok(r)
    };
    let reset = |p: i32| -> Result<()> {
        h.sync()?; h.h2d_at(&state, 0, &st0)?; h.h2d_at(&conv, 0, &cv0)?; h.h2d(&pos, &p.to_le_bytes())?;
        for b in [&outf, &outq, &outd, &sav] { h.memset(b, 0xff)?; }
        Ok(())
    };
    if !flag(a, "--no-ident") {
        let names = ["state", "conv", "outf", "outq", "outd", "sav"];
        let mut bad = 0; let mut cases = 0;
        for &p in &[0i32, 1, 2, 3, 5, 7, 77, 1000] {
            for nb in 1..=5usize {
                for inplace in [true, false] {
                    if inplace && nb > 1 { continue; }
                    reset(p)?;
                    if inplace { launch(0, 0, 1, true, false)?; } else { launch(1, 0, nb, false, true)?; }
                    let r = snap(nb)?;
                    reset(p)?;
                    launch(2, 0, nb, inplace, !inplace)?;
                    let n = snap(nb)?;
                    cases += 1;
                    let diff: Vec<&str> = (0..6).filter(|&i| !(inplace && i == 5) && r[i] != n[i]).map(|i| names[i]).collect();
                    if !diff.is_empty() { bad += 1; println!("MISMATCH pos {p} B {nb} inplace {inplace}: {diff:?}"); }
                }
            }
        }
        println!("gdn-bench identity gdn_bw vs gdn_step/gdn_b: {cases} cases, {bad} mismatching");
    }
    if flag(a, "--no-time") { return Ok(()); }
    h.h2d(&pos, &100i32.to_le_bytes())?;
    let time = |f: &dyn Fn(usize) -> Result<()>, calls: usize| -> Result<f32> {
        h.sync()?; h.begin_capture()?;
        for l in 0..calls { f(l)?; }
        let g = h.end_capture()?;
        h.graph_launch(&g)?; h.sync()?;
        let mut best = f32::MAX;
        for _ in 0..5 { best = best.min(h.timed(|| h.graph_launch(&g))? / calls as f32); }
        Ok(best * 1e3)
    };
    let mb = 2.0 * GS as f64 * 4.0 / 1e6; // MB moved per layer call (2 MB read + 2 MB written)
    for g in [32u32, 512] {
        let t = time(&|l| h.run(&kfl, (g, 1, 1), 256, &mut Args::new().ptr(lp(&state, l * 2 * GS * 4)).i64(GS as i64).buf(&par)), nl)?;
        println!("floor copy 2 MB + 2 MB, {g:3} WG: {t:6.2} us ({:.0} GB/s)", mb * 1e3 / t as f64);
    }
    let t = time(&|l| launch(0, l, 1, true, false), nl)?;
    let t2 = time(&|l| launch(2, l, 1, true, false), nl)?;
    println!("B=1 in place: gdn_step {t:6.2} us, gdn_bw {t2:6.2} us");
    for nb in 1..=5 {
        let t = time(&|l| launch(1, l, nb, false, true), nl)?;
        let t2 = time(&|l| launch(2, l, nb, false, true), nl)?;
        println!("B={nb}: gdn_b {t:6.2} us, gdn_bw {t2:6.2} us ({:.0} GB/s state stream)", mb * 1e3 / t2 as f64);
    }
    // replay over 30 layers (one launch), n accepted = 0..2 of B = 4 (n = 3: early exit)
    for n in 0..4i32 {
        h.h2d(&nacc, &n.to_le_bytes())?;
        let t = time(&|i| h.run(&krep, (32, 30, 1), 256, &mut Args::new().ptr(lp(&state, (i % 2) * 30 * 2 * GS * 4)).i64((2 * GS) as i64)
            .i64(GS as i64).buf(&par).buf(&nacc).i32(4).ptr(lp(&sav, 0)).i64(0)), 8)?;
        println!("gdn_replay 30 layers, n = {n} of B = 4: {t:7.2} us ({:.0} GB/s)", if n < 3 { 30.0 * mb * 1e3 / t as f64 } else { 0.0 });
    }
    Ok(())
}

/// Opt 4: routed-expert dedup across the verify tokens. Real weights of the given layers (gate/up interleaved per expert
/// as in the model, down, Q6_K/Q8_0 shared expert), random q8 activations, expert ids from an XTX_ROUTE_DUMP file
/// (verify records of the layer with ntok = B, or windows of B consecutive prefill tokens) or random.
/// Identity: every slot output (gate/up, down) and the shared-expert outputs of the dedup launches vs XTX_OPT4_OFF=1,
/// for B = 2..5 (fused and XTX_NOFUSE paths). Speed: GPU time per (gate/up + down) launch pair, hipGraph of 64 pairs
/// cycling over the rounds and layers (cold-ish weights), best of 5; modes: 8B slots (old), dedup, and old with the
/// duplicate experts replaced by unused ones ("distinct": what the slots would cost if every slot were a DRAM read).
/// xtx moe-bench <gguf> --layers 0,1 [--ids dump.bin] [--B 4] [--rounds 64]
pub fn moe_bench(a: &[String], path: &str) -> Result<()> {
    use crate::qk::{GemvArgs, QKernels};
    let g = Gguf::open(path)?;
    let h = Hip::new()?;
    let ks = QKernels::load(&h)?;
    let layers: Vec<usize> = opt(a, "--layers").unwrap_or("0").split(',').map(|v| v.parse().unwrap()).collect();
    let bsel: usize = opt(a, "--B").map(|v| v.parse().unwrap()).unwrap_or(4);
    let nrounds: usize = opt(a, "--rounds").map(|v| v.parse().unwrap()).unwrap_or(64);
    struct L { gu: crate::hip::DevBuf, dn: crate::hip::DevBuf, gsh: crate::hip::DevBuf, dsh: crate::hip::DevBuf,
               qgu: QType, qdn: QType, qgsh: QType, qdsh: QType, egu: usize, edn: usize, il: usize }
    let mut ls = vec![];
    for &il in &layers {
        let t = |n: &str| g.tensor(&format!("blk.{il}.{n}.weight"));
        let (tg, tu, td) = (t("ffn_gate_exps")?, t("ffn_up_exps")?, t("ffn_down_exps")?);
        let (eg, ed) = (tg.n_bytes() as usize / 256, td.n_bytes() as usize / 256);
        let mut v = Vec::with_capacity(eg * 512);
        for e in 0..256 { v.extend_from_slice(&g.bytes(tg)[e * eg..(e + 1) * eg]); v.extend_from_slice(&g.bytes(tu)[e * eg..(e + 1) * eg]); }
        let gu = h.alloc(v.len())?; h.h2d(&gu, &v)?;
        let dn = h.alloc(ed * 256)?; h.h2d(&dn, g.bytes(td))?;
        let (sg, su, sd) = (t("ffn_gate_shexp")?, t("ffn_up_shexp")?, t("ffn_down_shexp")?);
        let mut v = g.bytes(sg).to_vec(); v.extend_from_slice(g.bytes(su));
        let gsh = h.alloc(v.len())?; h.h2d(&gsh, &v)?;
        let dsh = h.alloc(sd.n_bytes() as usize)?; h.h2d(&dsh, g.bytes(sd))?;
        ls.push(L { gu, dn, gsh, dsh, qgu: tg.qtype, qdn: td.qtype, qgsh: sg.qtype, qdsh: sd.qtype, egu: 2 * eg, edn: ed, il });
    }
    // ids per layer: rounds of B tokens x 8
    let mut seed = 77u64;
    let mut ids_of = |il: usize, b: usize| -> Vec<Vec<i32>> {
        let mut r: Vec<Vec<i32>> = vec![];
        if let Some(f) = opt(a, "--ids") {
            let d = std::fs::read(f).unwrap();
            let rdi = |o: usize| i32::from_le_bytes(d[o..o + 4].try_into().unwrap());
            let (mut o, mut pre) = (0, vec![]);
            while o < d.len() {
                let (kind, layer, n) = (rdi(o), rdi(o + 4) as usize, rdi(o + 8) as usize);
                let ids: Vec<i32> = (0..n * 8).map(|i| rdi(o + 12 + 4 * i)).collect();
                o += 12 + n * 32;
                if layer != il { continue; }
                if kind == 0 && n == b { r.push(ids); } else if kind == 1 { pre.extend(ids); }
            }
            for w in pre.chunks_exact(8 * b) { r.push(w.to_vec()); }
        }
        while r.len() < nrounds {
            let mut v = vec![];
            for _ in 0..b { let mut t: Vec<i32> = vec![]; while t.len() < 8 { let e = ((lcg(&mut seed) + 1.0) * 128.0) as i32 % 256; if !t.contains(&e) { t.push(e); } } v.extend(t); }
            r.push(v);
        }
        r.truncate(nrounds);
        r
    };
    let distinct = |v: &[i32]| -> Vec<i32> {
        let mut used: Vec<i32> = v.to_vec(); let mut out = v.to_vec(); let mut next = 0;
        for s in 0..out.len() {
            if out[..s].contains(&out[s]) {
                while used.contains(&next) { next += 1; }
                out[s] = next; used.push(next);
            }
        }
        out
    };
    let bmax = 5;
    let mut sd = 9u64;
    let rq = |n: usize, sd: &mut u64| -> Vec<u8> { (0..n).map(|_| (lcg(sd) * 100.0) as i8 as u8).collect() };
    let rs = |n: usize, sd: &mut u64| -> Vec<u8> { (0..n).flat_map(|_| ((lcg(sd) + 1.5) * 0.01f32).to_le_bytes()).collect() };
    let (xq, xd) = (h.alloc(bmax * 2048)?, h.alloc(bmax * 64 * 4)?);
    h.h2d(&xq, &rq(bmax * 2048, &mut sd))?; h.h2d(&xd, &rs(bmax * 64, &mut sd))?;
    let (aq, ad) = (h.alloc(bmax * 8 * 512)?, h.alloc(bmax * 8 * 16 * 4)?);
    h.h2d(&aq, &rq(bmax * 8 * 512, &mut sd))?; h.h2d(&ad, &rs(bmax * 8 * 16, &mut sd))?;
    let (aqs, ads) = (h.alloc(bmax * 512)?, h.alloc(bmax * 16 * 4)?);
    h.h2d(&aqs, &rq(bmax * 512, &mut sd))?; h.h2d(&ads, &rs(bmax * 16, &mut sd))?;
    let outs: Vec<crate::hip::DevBuf> = [8 * 1024, 1024, 8 * 2048, 2048].iter().map(|n| h.alloc(bmax * n * 4)).collect::<Result<_>>()?;
    let pair = |l: &L, ids: *mut std::ffi::c_void, nb: usize| -> Result<()> {
        let ga = GemvArgs { w: l.gu.ptr, k: 2048, nrows: 1024, expert_stride: l.egu, ids, nslots: 8 * nb, x_stride: 2048 };
        ks.gemv_moe_shared(&h, l.qgu, &ga, xq.ptr, xd.ptr, outs[0].ptr, 3, l.qgsh, l.gsh.ptr, 2048, 1024, xq.ptr, xd.ptr, outs[1].ptr, nb, 2048, 1024)?;
        let ga = GemvArgs { w: l.dn.ptr, k: 512, nrows: 2048, expert_stride: l.edn, ids, nslots: 8 * nb, x_stride: 512 };
        ks.gemv_moe_shared(&h, l.qdn, &ga, aq.ptr, ad.ptr, outs[2].ptr, 0, l.qdsh, l.dsh.ptr, 512, 2048, aqs.ptr, ads.ptr, outs[3].ptr, nb, 512, 2048)?;
        Ok(())
    };
    let snap = || -> Result<Vec<Vec<u8>>> { h.sync()?; outs.iter().map(|b| { let mut v = vec![0u8; b.bytes]; h.d2h(&mut v, b)?; Ok(v) }).collect() };
    let set = |k: &str, v: &str| std::env::set_var(k, v);
    // identity
    if !flag(a, "--no-ident") {
        for l in &ls {
            for nb in 2..=5 {
                for nofuse in ["0", "1"] {
                    set("XTX_NOFUSE", nofuse);
                    let rounds = ids_of(l.il, nb);
                    let (mut nbad, mut nrep) = (0usize, 0usize);
                    let dids = h.alloc(nb * 32)?;
                    for r in rounds.iter().take(16) {
                        h.h2d(&dids, &r.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>())?;
                        for o in &outs { h.memset(o, 0)?; }
                        set("XTX_OPT4_OFF", "1"); pair(l, dids.ptr, nb)?; let v0 = snap()?;
                        for o in &outs { h.memset(o, 0xff)?; }
                        set("XTX_OPT4_OFF", "0"); pair(l, dids.ptr, nb)?; let v1 = snap()?;
                        for (x, y) in v0.iter().zip(&v1) { let n = x.len() / bmax * nb; nbad += x[..n].chunks(4).zip(y[..n].chunks(4)).filter(|(p, q)| p != q).count(); }
                        nrep += 1;
                    }
                    h.sync()?; h.free(dids)?;
                    println!("ident layer {} ({:?} gu, {:?} down) B={nb} nofuse={nofuse}: {nrep} rounds, differing values {nbad}", l.il, l.qgu, l.qdn);
                }
            }
        }
        set("XTX_NOFUSE", "0");
    }
    // speed
    let b = bsel;
    let mut bufs = vec![];
    let mut stats = vec![];
    for l in &ls {
        let r = ids_of(l.il, b);
        let u: f64 = r.iter().map(|v| { let mut s = v.clone(); s.sort(); s.dedup(); s.len() as f64 }).sum::<f64>() / r.len() as f64;
        stats.push(u);
        let real: Vec<u8> = r.iter().flatten().flat_map(|x| x.to_le_bytes()).collect();
        let dist: Vec<u8> = if flag(a, "--same") { r.iter().flat_map(|v| (0..v.len()).map(|i| v[i % 8]).collect::<Vec<i32>>()).flat_map(|x| x.to_le_bytes()).collect() }
            else { r.iter().flat_map(|v| distinct(v)).flat_map(|x| x.to_le_bytes()).collect() };
        let (d0, d1) = (h.alloc(real.len())?, h.alloc(dist.len())?);
        h.h2d(&d0, &real)?; h.h2d(&d1, &dist)?;
        bufs.push((d0, d1));
    }
    println!("speed: B={b}, {nrounds} rounds per layer, mean distinct experts per round {:?} of {}", stats.iter().map(|x| format!("{x:.2}")).collect::<Vec<_>>(), 8 * b);
    // --flush MB: a streaming read of MB megabytes before every pair (evicts the Infinity Cache as the rest of a model
    // round does); its own time (graph of flushes only) is subtracted
    let flush_mb: usize = opt(a, "--flush").map(|v| v.parse().unwrap()).unwrap_or(0);
    let gm = h.load_module(&rd("kernels/gemv.hsaco")?)?;
    let krd = h.kernel(&gm, "read_bw")?;
    let fbuf = h.alloc((flush_mb.max(1)) << 20)?; let fout = h.alloc(4)?;
    let flush = || -> Result<()> { if flush_mb > 0 { h.run(&krd, (1536, 1, 1), 256, &mut Args::new().buf(&fbuf).i64(((flush_mb << 20) / 16) as i64).buf(&fout))?; } Ok(()) };
    let fl_us = if flush_mb > 0 {
        h.sync()?; h.begin_capture()?; for _ in 0..64 { flush()?; } let gr = h.end_capture()?;
        let mut best = f32::MAX; for _ in 0..5 { best = best.min(h.timed(|| h.graph_launch(&gr))? / 64.0); }
        println!("  flush {flush_mb} MB alone: {:.2} us (subtracted below)", best * 1e3);
        best
    } else { 0.0 };
    let alt = if flag(a, "--same") { "every token = token 0's experts" } else { "duplicates -> distinct" };
    // graphs captured once per mode, then timed in 3 interleaved passes (the GPU may be shared): best per mode
    let modes = [("8B slots (old)", "1", false), ("dedup", "0", false), ("old, alt ids", "1", true), ("dedup, alt ids", "0", true)];
    let mut graphs = vec![];
    for (_, off, dist) in modes {
        set("XTX_OPT4_OFF", off);
        h.sync()?; h.begin_capture()?;
        for i in 0..64 {
            let li = i % ls.len(); let ri = (i / ls.len()) % nrounds;
            let base = if dist { bufs[li].1.ptr } else { bufs[li].0.ptr };
            flush()?;
            pair(&ls[li], unsafe { (base as *mut u8).add(ri * 32 * b) as *mut std::ffi::c_void }, b)?;
        }
        graphs.push(h.end_capture()?);
    }
    let mut best = vec![f32::MAX; modes.len()];
    for _ in 0..3 { for (i, gr) in graphs.iter().enumerate() { for _ in 0..3 { best[i] = best[i].min(h.timed(|| h.graph_launch(gr))? / 64.0); } } }
    for (i, (name, _, dist)) in modes.iter().enumerate() {
        println!("  {name:30} {:.2} us per layer (gate/up + down launches){}", (best[i] - fl_us) * 1e3, if *dist { format!(" [alt ids: {alt}]") } else { String::new() });
    }
    set("XTX_OPT4_OFF", "0");
    Ok(())
}

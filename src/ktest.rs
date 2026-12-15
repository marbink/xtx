//! Unit tests / microbenchmarks of the batched kernels (checked by tools/check_prefill_kernels.py).
use crate::gguf::{Gguf, QType};
use crate::hip::{Args, Hip};
use crate::prefill::{null, PK};
use crate::{flag, opt};
use anyhow::{bail, Context, Result};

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

/// gemm-test <gguf> <tensor> --x X.f16 --m M --out Y.f32 [--expert E] [--bm 64|128] [--grouped] [--as-k K]
/// --grouped: rows gathered in reverse order through xrows, tiles (0..37, 37..M) from a device tile list
pub fn gemm_test(a: &[String], path: &str, name: &str) -> Result<()> {
    let g = Gguf::open(path)?;
    let t = g.tensor(name)?;
    let (k, n) = match opt(a, "--as-k") {   // 2-D view as rows of K elements (see `xtx gemv --as-k`)
        Some(v) => { let k: usize = v.parse()?; (k, t.n_elems() as usize / k) }
        None => (t.dims[0] as usize, t.dims[1] as usize),
    };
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
    let float = crate::qk::is_float(t.qtype);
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

/// gemm-bench <gguf> <tensor> [--m 2048] [--bm 64|128] [--reps 5] [--ab]: dense (2-D) or MoE (3-D: random top-8 routing of
/// m tokens over all experts, grouped through moe_count/scan/scatter like the prefill). --ab: the old and the fast
/// dequantisation kernels (XTX_Q4_DEQ_FAST, gemm_*_fd) on the same weights and inputs, outputs compared bit for bit.
/// --ab-pipe: the _fd kernels without and with XTX_Q4_GEMM_PIPE (gemm_*_fd_pl*), compared bit for bit. --bm 256 (dense
/// only): the BM 256 pipelined kernel (XTX_Q4_GEMM_PIPE 1, 3 or 11); kernels without BM 256 (the "fd" side of --ab-pipe) use BM 128
pub fn gemm_bench(a: &[String], path: &str, name: &str) -> Result<()> {
    let g = Gguf::open(path)?;
    let t = g.tensor(name)?;
    let k = t.dims[0] as usize; let n = t.dims[1] as usize;
    let ne = t.dims.get(2).copied().unwrap_or(1) as usize;
    let m: usize = opt(a, "--m").map(|v| v.parse().unwrap()).unwrap_or(2048);
    let reps: usize = opt(a, "--reps").map(|v| v.parse().unwrap()).unwrap_or(5);
    let h = Hip::new()?;
    let ab = flag(a, "--ab");
    let pks: Vec<(&str, PK)> = if flag(a, "--ab-pipe") {
        let m = crate::prefill::gemm_pipe().context("--ab-pipe: set XTX_Q4_GEMM_PIPE (split, 1, 3, 4, 5 or 11)")?;
        vec![("fd", PK::load_cfg(&h, Some(true), Some(u32::MAX))?), ("fd_pipe", PK::load_cfg(&h, Some(true), Some(m))?)]
    } else if ab { vec![("old", PK::load_fd(&h, Some(false))?), ("fd", PK::load_fd(&h, Some(true))?)] }
    else { vec![("", PK::load(&h)?)] };
    let w = h.alloc(t.n_bytes() as usize)?; h.h2d(&w, g.bytes(t))?;
    let eb = t.n_bytes() as usize / ne;
    let mut seed = 11u64;
    let rows = if ne > 1 { m * 8 } else { m };
    let xs: Vec<f32> = (0..m * k).map(|_| lcg(&mut seed)).collect();
    let isf = crate::qk::is_float(t.qtype);
    let x = if isf { let b: Vec<u8> = xs.iter().flat_map(|v| v.to_le_bytes()).collect(); let d = h.alloc(b.len())?; h.h2d(&d, &b)?; d }
            else { let d = h.alloc(m * k * 2)?; h.h2d(&d, &f16_bytes(&xs))?; d };
    let y = h.alloc(rows * n * 4)?;
    let (e0, e1) = (h.event()?, h.event()?);
    let bms: Vec<u32> = match opt(a, "--bm") { Some(v) => v.split(',').map(|s| s.parse().unwrap()).collect(), None => vec![64, 128] };
    for bm in bms {
        if bm == 256 && ne > 1 { bail!("--bm 256: dense tensors only"); }
        // MoE: random distinct top-8 per token, grouped once per bm (shared by the --ab variants)
        let moe = if ne > 1 {
            let pk = &pks[0].1;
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
            Some((max_tiles, tiles, ntb, st, (dids, counts, cursor, pof)))
        } else { None };
        let mut first: Option<(Vec<u8>, u64)> = None;
        for (label, pk) in &pks {
            let q = t.qtype; let (wp, xp, yp) = (w.ptr, x.ptr, y.ptr); let pkr = pk; let hr = &h;
            let mut run: Box<dyn FnMut() -> Result<()>> = match &moe {
                Some((max_tiles, tiles, ntb, st, _)) => {
                    let (mt, tp, np, sp) = (*max_tiles, tiles.ptr, ntb.ptr, st.ptr);
                    Box::new(move || pkr.gemm(hr, q, wp, eb, k, n, xp, k, sp, yp, n, rows, tp, np, mt, bm))
                }
                None => Box::new(move || if crate::qk::is_float(q) { pkr.gemmf(hr, q, wp, k, n, xp, k, yp, n, m) }
                                         else { pkr.gemm(hr, q, wp, 0, k, n, xp, k, null(), yp, n, m, null(), null(), 0, bm) }),
            };
            for _ in 0..3 { run()?; }
            let mut best = f64::MAX;
            for _ in 0..reps {
                h.record(&e0)?; for _ in 0..5 { run()?; } h.record(&e1)?;
                best = best.min(h.elapsed(&e0, &e1)? as f64 / 5.0);
            }
            let flops = 2.0 * rows as f64 * k as f64 * n as f64;
            // checksum of the result (FNV-1a 64 over the f32 bytes of Y): equal between two builds / switches = bit-identical output
            h.memset(&y, 0)?; run()?; h.sync()?;
            let mut yb = vec![0u8; rows * n * 4]; h.d2h(&mut yb, &y)?;
            let mut fnv = 0xcbf29ce484222325u64; for c in yb.chunks_exact(8) { fnv = (fnv ^ u64::from_le_bytes(c.try_into().unwrap())).wrapping_mul(0x100000001b3); }
            let tag = if label.is_empty() { String::new() } else { format!(" [{label}]") };
            println!("gemm-bench {name} {:?} K={k} N={n} rows={rows} bm={bm}{tag}: {best:.3} ms, {:.1} TFLOP/s, y fnv {fnv:016x}", t.qtype, flops / best / 1e9);
            match &first {
                None => first = Some((yb, fnv)),
                Some((y0, f0)) => {
                    let diff = y0.chunks_exact(4).zip(yb.chunks_exact(4)).filter(|(p, q)| p != q).count();
                    println!("  A/B {} vs {label}: {}", pks[0].0, if diff == 0 && *f0 == fnv { "bit-identical".to_string() } else { format!("{diff} of {} outputs DIFFER", rows * n) });
                }
            }
        }
    }
    Ok(())
}

/// deq-check [--types q8_0,q6_k,iq3_xxs,iq3_s,iq4_xs,q4_k] [--step S] [--q4k-blocks N]: exactness of the fast GEMM
/// dequantisation (kernels/prefill.hip FDQ<T>::deqh, the gemm_*_fd kernels) against T::deq rounded to f16 (the old
/// kernels), bit for bit on the GPU, over generated blocks: every non-NaN f16 block scale d (every S-th with --step S)
/// times every value of the other per-weight fields: Q8_0 all 256 q; Q6_K all 256 sub-scales x 64 q; IQ3_XXS all 16
/// scales x 256 grid entries x both signs of every weight (all 128 sign patterns at each position); IQ3_S all 16 scales x
/// 512 grid entries (9-bit index) x both signs (all 256 sign bytes); IQ4_XS all 64 sub-scales x 16 nibbles (low and high). Q4_K
/// (d, dmin, 6-bit scale / min, nibble): N random blocks (default 4M: random d / dmin bit patterns, scale bytes, nibbles).
/// --gemm: also the real GEMM kernels on the same blocks (rows of K = 256, X = the 256 x 256 identity, so Y = W^T exactly),
/// old (gemm_*) against fast (gemm_*_fd) outputs bit for bit, BM 64 and 128.
pub fn deq_check(a: &[String]) -> Result<()> {
    let h = Hip::new()?;
    let m = h.load_module(&std::fs::read("kernels/prefill.hsaco")?)?;
    let types: Vec<String> = opt(a, "--types").unwrap_or("q8_0,q6_k,iq3_xxs,iq3_s,iq4_xs,q4_k").split(',').map(|s| s.to_string()).collect();
    let step: usize = opt(a, "--step").map(|v| v.parse().unwrap()).unwrap_or(1);
    let q4k_blocks: usize = opt(a, "--q4k-blocks").map(|v| v.parse().unwrap()).unwrap_or(4 << 20);
    // every f16 bit pattern except NaN (finite, subnormal, +-0, +-inf)
    let ds: Vec<u16> = (0..=0xFFFFu32).map(|v| v as u16).filter(|v| (v >> 10) & 0x1F != 0x1F || v & 0x3FF == 0).step_by(step).collect();
    let res = h.alloc(64)?;
    let gemm = flag(a, "--gemm");
    let pks = if gemm { Some((PK::load_fd(&h, Some(false))?, PK::load_fd(&h, Some(true))?)) } else { None };
    let xid = h.alloc(256 * 256 * 2)?;
    if gemm { let mut x = vec![0u8; 256 * 256 * 2]; for i in 0..256 { x[(i * 256 + i) * 2 + 1] = 0x3C; } h.h2d(&xid, &x)?; }
    let mut ybufs: Option<(crate::hip::DevBuf, crate::hip::DevBuf)> = None;
    let mut rng = 0x9E3779B97F4A7C15u64;
    let mut rnd = move || { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; rng };
    let mut all_ok = true;
    for ty in &types {
        let (bytes, gpb) = match ty.as_str() { "q8_0" => (34, 1), "q6_k" => (210, 8), "iq3_xxs" => (98, 8), "iq3_s" => (110, 8),
                                               "iq4_xs" => (136, 8), "q4_k" => (144, 8), _ => bail!("deq-check: unknown type {ty}") };
        let kern = h.kernel(&m, &format!("deq_check_{ty}"))?;
        // blocks for one d value (Q4_K: one chunk of random blocks)
        let gen = |d: u16, out: &mut Vec<u8>, rnd: &mut dyn FnMut() -> u64| {
            let dl = d.to_le_bytes();
            match ty.as_str() {
                "q8_0" => for i in 0..8u32 { out.extend_from_slice(&dl); out.extend((0..32u32).map(|j| (32 * i + j) as u8)); },
                "q6_k" => for t in 0..64usize {
                    let mut b = [0u8; 210];
                    for e in 0..256usize {
                        let (ip, k, l) = (e / 128, (e % 128) / 32, e % 32);
                        let q = 16 * (t / 16) + l % 16;
                        b[64 * ip + 32 * (k & 1) + l] |= ((q & 0xF) << (4 * (k >> 1))) as u8;
                        b[128 + 32 * ip + l] |= ((q >> 4) << (2 * k)) as u8;
                    }
                    for sb in 0..16 { b[192 + sb] = (16 * (t % 16) + sb) as u8; }
                    b[208..210].copy_from_slice(&dl);
                    out.extend_from_slice(&b);
                },
                "iq3_xxs" => {
                    // sub-block jobs (scale s, grid entries 8 gc .. 8 gc + 7, polarity), 8 per block
                    let mut b = [0u8; 98]; let mut ib = 0;
                    for s in 0..16u32 { for gc in 0..32u32 { for pol in 0..2u32 {
                        if ib == 0 { b = [0u8; 98]; b[0..2].copy_from_slice(&dl); }
                        let jn = s * 32 + gc;
                        for j in 0..8 { b[2 + 8 * ib + j as usize] = (8 * gc + j) as u8; }
                        let mut aux = s << 28;
                        for l in 0..4u32 { aux |= ((((jn * 4 + l) * 37) % 128) ^ if pol == 1 { 0x7F } else { 0 }) << (7 * l); }
                        b[66 + 4 * ib..70 + 4 * ib].copy_from_slice(&aux.to_le_bytes());
                        ib += 1;
                        if ib == 8 { out.extend_from_slice(&b); ib = 0; }
                    } } }
                }
                "iq3_s" => {
                    let mut b = [0u8; 110]; let mut ib = 0;
                    for s in 0..16u32 { for gc in 0..64u32 { for pol in 0..2u32 {
                        if ib == 0 { b = [0u8; 110]; b[0..2].copy_from_slice(&dl); }
                        let jn = s * 64 + gc;
                        for j in 0..8u32 {
                            let idx = (8 * gc + j + 256 * (j & 1)) % 512;   // high bits of the pairs differ
                            b[2 + 8 * ib + j as usize] = (idx & 0xFF) as u8;
                            b[66 + ib] |= ((idx >> 8) << j) as u8;
                        }
                        for il in 0..4u32 { b[74 + 4 * ib + il as usize] = ((((jn * 4 + il) * 37) % 256) ^ if pol == 1 { 0xFF } else { 0 }) as u8; }
                        b[106 + ib / 2] |= (s << (4 * (ib % 2))) as u8;
                        ib += 1;
                        if ib == 8 { out.extend_from_slice(&b); ib = 0; }
                    } } }
                }
                "iq4_xs" => {
                    let mut b = [0u8; 136]; let mut ib = 0;
                    for ls in 0..64u32 { for var in 0..2u32 {
                        if ib == 0 { b = [0u8; 136]; b[0..2].copy_from_slice(&dl); }
                        for j in 0..16u32 { b[8 + 16 * ib + j as usize] = (j | (((j * 5 + 3 * var) & 15) << 4)) as u8; }
                        b[4 + ib / 2] |= ((ls & 0xF) << (4 * (ib % 2))) as u8;
                        let sh = u16::from_le_bytes([b[2], b[3]]) | (((ls >> 4) as u16) << (2 * ib));
                        b[2..4].copy_from_slice(&sh.to_le_bytes());
                        ib += 1;
                        if ib == 8 { out.extend_from_slice(&b); ib = 0; }
                    } }
                }
                _ => for _ in 0..4096 {   // q4_k: random blocks with finite d / dmin
                    let mut b = [0u8; 144];
                    for c in b.chunks_exact_mut(8) { c.copy_from_slice(&rnd().to_le_bytes()); }
                    for o in [0usize, 2] { loop { let v = rnd() as u16; if (v >> 10) & 0x1F != 0x1F { b[o..o + 2].copy_from_slice(&v.to_le_bytes()); break; } } }
                    out.extend_from_slice(&b);
                },
            }
        };
        let (mut nb, mut bad, mut gbad) = (0usize, 0u64, 0u64);
        let qt = match ty.as_str() { "q8_0" => QType::Q8_0, "q6_k" => QType::Q6K, "iq3_xxs" => QType::IQ3XXS, "iq3_s" => QType::IQ3S,
                                     "iq4_xs" => QType::IQ4XS, _ => QType::Q4K };
        let bpr = 256 / (gpb * 32);   // blocks per weight row of K = 256
        let mut first: Option<[u32; 6]> = None;
        let chunk_d = match ty.as_str() { "q8_0" | "iq4_xs" => 16384, "iq3_s" => 1024, _ => 2048 };
        let units: Vec<Vec<u16>> = if ty == "q4_k" { (0..q4k_blocks.div_ceil(4096)).collect::<Vec<_>>().chunks(64).map(|c| vec![0u16; c.len()]).collect() }
                                   else { ds.chunks(chunk_d).map(|c| c.to_vec()).collect() };
        let mut buf = vec![];
        let mut dbuf: Option<crate::hip::DevBuf> = None;
        for u in &units {
            buf.clear();
            for &d in u { gen(d, &mut buf, &mut rnd); }
            let nblk = buf.len() / bytes;
            let ng = nblk * gpb;
            let nrows = (nblk / bpr).div_ceil(128) * 128;   // GEMM view: zero blocks pad the rows to a multiple of 128
            let need = nrows * bpr * bytes;
            if dbuf.as_ref().map_or(true, |b| b.bytes < need) {
                if let Some(b) = dbuf.take() { h.free(b)?; }
                dbuf = Some(h.alloc(need)?);
            }
            let db = dbuf.as_ref().unwrap();
            if gemm { h.memset(db, 0)?; }
            h.h2d_at(db, 0, &buf)?;
            h.memset(&res, 0)?;
            h.run(&kern, (ng.div_ceil(256) as u32, 1, 1), 256, &mut Args::new().buf(db).i32(ng as i32).buf(&res))?;
            h.sync()?;
            let mut rb = [0u8; 24]; h.d2h(&mut rb, &res)?;
            let r: Vec<u32> = rb.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
            bad += r[0] as u64;
            if r[1] != 0 && first.is_none() {
                let blk = r[2] as usize / gpb;
                println!("  first mismatch: block bytes {:02x?}", &buf[blk * bytes..(blk + 1) * bytes]);
                first = Some([r[0], r[1], r[2], r[3], r[4], r[5]]);
            }
            nb += nblk;
            if let Some((po, pf)) = &pks {
                if ybufs.as_ref().map_or(true, |(y, _)| y.bytes < 256 * nrows * 4) {
                    if let Some((y0, y1)) = ybufs.take() { h.free(y0)?; h.free(y1)?; }
                    ybufs = Some((h.alloc(256 * nrows * 4)?, h.alloc(256 * nrows * 4)?));
                }
                let (y0, y1) = ybufs.as_ref().unwrap();
                for bm in [64u32, 128] {
                    po.gemm(&h, qt, db.ptr, 0, 256, nrows, xid.ptr, 256, null(), y0.ptr, nrows, 256, null(), null(), 0, bm)?;
                    pf.gemm(&h, qt, db.ptr, 0, 256, nrows, xid.ptr, 256, null(), y1.ptr, nrows, 256, null(), null(), 0, bm)?;
                    h.sync()?;
                    let (mut v0, mut v1) = (vec![0u8; 256 * nrows * 4], vec![0u8; 256 * nrows * 4]);
                    h.d2h_ptr(&mut v0, y0.ptr)?; h.d2h_ptr(&mut v1, y1.ptr)?;
                    gbad += v0.chunks_exact(4).zip(v1.chunks_exact(4)).filter(|(p, q)| p != q).count() as u64;
                }
            }
        }
        if let Some(b) = dbuf.take() { h.free(b)?; }
        if let Some(f) = first {
            println!("  group {} (block {}, group {}), f16 pair {}: old {:08x} new {:08x}", f[2], f[2] as usize / gpb, f[2] as usize % gpb, f[3], f[4], f[5]);
        }
        all_ok &= bad == 0 && gbad == 0;
        if gemm { println!("  gemm old vs _fd (identity X, BM 64 + 128): differing outputs {gbad} -> {}", if gbad == 0 { "BIT-IDENTICAL" } else { "MISMATCH" }); }
        let scales = if ty == "q4_k" { format!("{nb} random (d, dmin)") } else { format!("{} d values", ds.len()) };
        println!("deq-check {ty}: {nb} blocks, {} weights, {scales}, mismatching f16 values: {bad} -> {}", nb * gpb * 32,
                 if bad == 0 { "BIT-IDENTICAL" } else { "MISMATCH" });
    }
    println!("deq-check: {}", if all_ok { "all types bit-identical" } else { "MISMATCHES FOUND" });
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
    let kv = crate::prefill::KvFmt { kq8: u(4) != 0, vq8: u(5) != 0, krot: false, vrot: u(6) != 0, vq4: false };
    let dec = meta[7] == "d";
    let chunk: Option<usize> = meta[7].strip_prefix('c').map(|c| c.parse().unwrap());   // c<N>: chunked q8 prefill path
    let h = Hip::new()?;
    let pk = PK::load(&h)?;
    let up = |f: &str| -> Result<crate::hip::DevBuf> { let b = rd(&format!("{dir}/{f}"))?; let d = h.alloc(b.len())?; h.h2d(&d, &b)?; Ok(d) };
    let (q, kc, vc) = (up("q.f16")?, up("k.bin")?, up("v.bin")?);
    let pos = h.alloc(4)?; h.h2d(&pos, &(pos0 as i32).to_le_bytes())?;
    let po = h.alloc(nsplit * t * 16 * 256 * 4)?; let pml = h.alloc(nsplit * t * 16 * 3 * 4)?;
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
                let (po2, pml2) = (h.alloc(t * 16 * 256 * 4)?, h.alloc(t * 16 * 3 * 4)?);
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
    let kv = crate::prefill::KvFmt { kq8: meta[3] != 0, vq8: meta[4] != 0, krot: meta[5] != 0, vrot: meta[6] != 0, vq4: false };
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
    let mut pk = PK::load(&h)?;
    let mut seed = 5u64 + depth as u64;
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
    let scr = match chunk { Some(c) => Some((h.alloc(2 * c * 512)?, h.alloc(2 * c * 512)?, h.alloc(t * 16 * 256 * 4)?, h.alloc(t * 16 * 3 * 4)?)), None => None };
    let pos = h.alloc(4)?; h.h2d(&pos, &(depth as i32).to_le_bytes())?;
    let po = h.alloc(nsplit * t * 16 * 256 * 4)?; let pml = h.alloc(nsplit * t * 16 * 3 * 4)?;
    let gate = h.alloc(t * 9216 * 4)?; h.memset(&gate, 0)?;
    let out = h.alloc(t * 4096 * 4)?;
    // Opt 9: --ident [--vs fdw]: decode attention of the default kernel (XTX_DEC_ATTN, fdx) vs --vs, merged outputs and the
    // (max, sum) of every split compared bitwise (po/pml pre-filled with 0xff so a split written by one kernel only shows)
    if dec.is_some() && flag(a, "--ident") {
        let vs = opt(a, "--vs").unwrap_or("fdw").to_string();
        let mine = pk.dec_attn.clone();
        let mut res = vec![];
        for which in [mine.clone(), vs.clone()] {
            pk.dec_attn = which;
            h.memset(&po, 0xFF)?; h.memset(&pml, 0xFF)?; h.memset(&out, 0)?;
            let (kc, vc) = &kvs[0];
            pk.fdq(&h, kv, q.ptr, kc.ptr, vc.ptr, ctx, t, pos.ptr, nsplit, po.ptr, pml.ptr)?;
            h.run(&pk.merge_b, (16, t as u32, 1), 256, &mut Args::new().buf(&po).buf(&pml).i32(nsplit as i32).buf(&pos).buf(&gate).i32(9216)
                .buf(&out).ptr(null()).ptr(null()).ptr(null()).i32(kv.vrot as i32))?;
            h.sync()?;
            let mut o = vec![0u8; out.bytes]; h.d2h(&mut o, &out)?;
            let mut ml = vec![0u8; pml.bytes]; h.d2h(&mut ml, &pml)?;
            res.push((o, ml));
        }
        pk.dec_attn = mine.clone();
        let d_out = res[0].0.chunks_exact(4).zip(res[1].0.chunks_exact(4)).filter(|(x, y)| x != y).count();
        let d_ml = res[0].1.chunks_exact(4).zip(res[1].1.chunks_exact(4)).filter(|(x, y)| x != y).count();
        println!("fattn-ident {} vs {vs} {} depth={depth} T={t} nsplit={nsplit} ctx={ctx}: differing outputs {d_out} of {}, differing split (max,sum) {d_ml}",
                 mine, kv.describe(), t * 4096, );
        return Ok(());
    }
    let no_merge = flag(a, "--no-merge");
    let run = || -> Result<()> {
        let (kc, vc) = &kvs[ri.get() % nrot]; ri.set(ri.get() + 1);
        if dec.is_some() {
            pk.fdq(&h, kv, q.ptr, kc.ptr, vc.ptr, ctx, t, pos.ptr, nsplit, po.ptr, pml.ptr)?;
            if no_merge { return Ok(()); }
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
    // Opt 9 --act: the swiglu between gate/up and down is part of the pair (moe_act_b launch, or with the default
    // XTX_OPT9_OFF unset the gemvfa* epilogue); identity of aq/ad/aqs/ads and all outputs fused vs XTX_OPT9_OFF=act
    let with_act = flag(a, "--act");
    let mm = h.load_module(&rd("kernels/model.hsaco")?)?;
    let kact = h.kernel(&mm, "moe_act_b")?;
    let acnt = h.alloc(41 * 16 * 4)?; h.memset(&acnt, 0)?;
    let pair = |l: &L, ids: *mut std::ffi::c_void, nb: usize| -> Result<()> {
        let ga = GemvArgs { w: l.gu.ptr, k: 2048, nrows: 1024, expert_stride: l.egu, ids, nslots: 8 * nb, x_stride: 2048 };
        let fused = if with_act && !crate::model::opt9_off("act") {
            ks.gemv_moe_shared_act(&h, l.qgu, &ga, xq.ptr, xd.ptr, outs[0].ptr, 3, l.qgsh, l.gsh.ptr, 2048, 1024, xq.ptr, xd.ptr, outs[1].ptr,
                                   nb, 2048, 1024, aq.ptr, ad.ptr, aqs.ptr, ads.ptr, acnt.ptr)?.is_some()
        } else { false };
        if !fused {
            ks.gemv_moe_shared(&h, l.qgu, &ga, xq.ptr, xd.ptr, outs[0].ptr, 3, l.qgsh, l.gsh.ptr, 2048, 1024, xq.ptr, xd.ptr, outs[1].ptr, nb, 2048, 1024)?;
            if with_act {
                h.run(&kact, (9, 2, nb as u32), 256, &mut Args::new().buf(&outs[0]).buf(&outs[1]).buf(&aq).buf(&ad).buf(&aqs).buf(&ads))?;
            }
        }
        let ga = GemvArgs { w: l.dn.ptr, k: 512, nrows: 2048, expert_stride: l.edn, ids, nslots: 8 * nb, x_stride: 512 };
        ks.gemv_moe_shared(&h, l.qdn, &ga, aq.ptr, ad.ptr, outs[2].ptr, 0, l.qdsh, l.dsh.ptr, 512, 2048, aqs.ptr, ads.ptr, outs[3].ptr, nb, 512, 2048)?;
        Ok(())
    };
    let snap = || -> Result<Vec<Vec<u8>>> { h.sync()?; outs.iter().map(|b| { let mut v = vec![0u8; b.bytes]; h.d2h(&mut v, b)?; Ok(v) }).collect() };
    let set = |k: &str, v: &str| std::env::set_var(k, v);
    if with_act {
        let dids = h.alloc(5 * 32)?;
        for l in &ls {
            for nb in 1..=5 {
                let rounds = ids_of(l.il, nb);
                let mut nbad = 0usize;
                for r in rounds.iter().take(8) {
                    h.h2d(&dids, &r.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>())?;
                    let mut v = vec![];
                    for off in ["act", "none"] {
                        set("XTX_OPT9_OFF", off);
                        for o in outs.iter().chain([&aq, &ad, &aqs, &ads]) { h.memset(o, 0xA5)?; }
                        pair(l, dids.ptr, nb)?; h.sync()?;
                        v.push(outs.iter().chain([&aq, &ad, &aqs, &ads]).map(|b| { let mut x = vec![0u8; b.bytes]; h.d2h(&mut x, b).unwrap(); x }).collect::<Vec<_>>());
                    }
                    for (x, y) in v[0].iter().zip(&v[1]) { nbad += x.chunks(4).zip(y.chunks(4)).filter(|(p, q)| p != q).count(); }
                }
                println!("ident act layer {} B={nb}: fused vs moe_act_b, differing words {nbad} (8 rounds)", l.il);
            }
        }
        set("XTX_OPT9_OFF", "none");
    }
    // F1 --act --moefuse: identity of the Qwen4 fused routed + shared (Q8_0) gate/up + swiglu and down launches
    // (XTX_Q4_MOEFUSE=1) vs the separate launches (=0): every output word, B = 1..5, real expert ids / random ids
    let moefuse = flag(a, "--moefuse");
    if moefuse && with_act {
        let dids = h.alloc(5 * 32)?;
        for l in &ls {
            for nb in 1..=5 {
                let rounds = ids_of(l.il, nb);
                let mut nbad = 0usize;
                for r in rounds.iter().take(16) {
                    h.h2d(&dids, &r.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>())?;
                    let mut v = vec![];
                    for mf in ["0", "1"] {
                        set("XTX_Q4_MOEFUSE", mf);
                        for o in outs.iter().chain([&aq, &ad, &aqs, &ads]) { h.memset(o, 0xA5)?; }
                        pair(l, dids.ptr, nb)?; h.sync()?;
                        v.push(outs.iter().chain([&aq, &ad, &aqs, &ads]).map(|b| { let mut x = vec![0u8; b.bytes]; h.d2h(&mut x, b).unwrap(); x }).collect::<Vec<_>>());
                    }
                    for (x, y) in v[0].iter().zip(&v[1]) { nbad += x.chunks(4).zip(y.chunks(4)).filter(|(p, q)| p != q).count(); }
                }
                println!("ident moefuse layer {} ({:?} gu, {:?} down) B={nb}: fused vs separate, differing words {nbad} (16 rounds)", l.il, l.qgu, l.qdn);
            }
        }
        set("XTX_Q4_MOEFUSE", "0");
    }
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
    let modes: Vec<(&str, &str, &str, bool)> = if moefuse && with_act {
        vec![("separate launches", "0", "none", false), ("moefuse (XTX_Q4_MOEFUSE=1)", "0", "none", false), ("separate launches (2)", "0", "none", false), ("moefuse (2)", "0", "none", false)]
    } else if with_act {
        vec![("moe_act_b launch", "0", "act", false), ("swiglu in gate/up (Opt 9)", "0", "none", false), ("moe_act_b launch (2)", "0", "act", false), ("swiglu in gate/up (2)", "0", "none", false)]
    } else {
        vec![("8B slots (old)", "1", "none", false), ("dedup", "0", "none", false), ("old, alt ids", "1", "none", true), ("dedup, alt ids", "0", "none", true)]
    };
    let mut graphs = vec![];
    for &(_, off, o9, dist) in &modes {
        set("XTX_OPT4_OFF", off); set("XTX_OPT9_OFF", o9);
        if moefuse { set("XTX_Q4_MOEFUSE", if modes[graphs.len()].0.starts_with("moefuse") { "1" } else { "0" }); }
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
    for (i, (name, _, _, dist)) in modes.iter().enumerate() {
        println!("  {name:30} {:.2} us per layer (gate/up + down launches){}", (best[i] - fl_us) * 1e3, if *dist { format!(" [alt ids: {alt}]") } else { String::new() });
    }
    set("XTX_OPT4_OFF", "0"); set("XTX_Q4_MOEFUSE", "0");
    Ok(())
}

/// Opt 8: per-launch cost of a serial chain of no-op kernels (one stream; graph replay vs eager launches).
/// xtx launch-bench [--n 64,256,1024] [--grids 1,96,1024]: us per kernel = time of the chain / N (hip events, best of 5;
/// the graph replays 10 times per measurement). This is the floor a dependent kernel pays on top of its own work.
pub fn launch_bench(a: &[String]) -> Result<()> {
    let h = Hip::new()?;
    let m = h.load_module(&rd("kernels/model.hsaco")?)?;
    let k = h.kernel(&m, "xtx_noop")?;
    let p = h.alloc(64)?;
    let ns: Vec<usize> = opt(a, "--n").unwrap_or("64,256,1024").split(',').map(|v| v.parse().unwrap()).collect();
    let grids: Vec<u32> = opt(a, "--grids").unwrap_or("1,96,1024").split(',').map(|v| v.parse().unwrap()).collect();
    let (e0, e1) = (h.event()?, h.event()?);
    for &g in &grids {
        for &n in &ns {
            let chain = || -> Result<()> { for _ in 0..n { h.run(&k, (g, 1, 1), 256, &mut Args::new().buf(&p).i32(1))?; } Ok(()) };
            h.begin_capture()?; chain()?; let gr = h.end_capture()?;
            let (mut best_g, mut best_e) = (f64::MAX, f64::MAX);
            for _ in 0..5 {
                h.graph_launch(&gr)?; h.sync()?;
                h.record(&e0)?; for _ in 0..10 { h.graph_launch(&gr)?; } h.record(&e1)?;
                best_g = best_g.min(h.elapsed(&e0, &e1)? as f64 * 1e3 / (10 * n) as f64);
                chain()?; h.sync()?;
                h.record(&e0)?; chain()?; h.record(&e1)?;
                best_e = best_e.min(h.elapsed(&e0, &e1)? as f64 * 1e3 / n as f64);
            }
            println!("launch-bench: grid {g:5} x 256, chain {n:5}: graph {best_g:6.2} us/kernel, eager {best_e:6.2} us/kernel");
            h.graph_destroy(gr)?;
        }
    }
    Ok(())
}

/// Opt 9: fused norm + router + routing kernels (norm_router_<t>_b<NB>_w<NW>) on random data: identity of every output
/// (x, hf, hq, hd, logits, ids, wts) vs norm_router_<t>_b<NB>_w8, and GPU time per launch with the router weights cold
/// (hipGraph of 64 launches over --copies weight copies, default 64 x 2.1 MB > the 96 MB Infinity Cache; best of 5).
/// xtx nr-bench [--nb 1,4] [--copies 64] [--bf16]
pub fn nr_bench(a: &[String]) -> Result<()> {
    let h = Hip::new()?;
    let m = h.load_module(&rd("kernels/model.hsaco")?)?;
    let ty = if flag(a, "--bf16") { "bf16" } else { "f32" };
    let wb = if ty == "bf16" { 2 } else { 4 };
    let copies: usize = opt(a, "--copies").map(|v| v.parse().unwrap()).unwrap_or(64);
    let nbs: Vec<usize> = opt(a, "--nb").unwrap_or("1,4").split(',').map(|v| v.parse().unwrap()).collect();
    let mut seed = 11u64;
    let wbytes = 257 * 2048 * wb;
    let w = h.alloc(wbytes * copies)?;
    {
        let v: Vec<u8> = (0..wbytes / 4).flat_map(|_| { let f = lcg(&mut seed) * 0.05; if wb == 4 { f.to_le_bytes() } else { let b = (f.to_bits() >> 16) as u16; let c = (lcg(&mut seed).to_bits() >> 16) as u16 & 0x3fff; [b as u8, (b >> 8) as u8, c as u8, (c >> 8) as u8] } }).collect();
        for c in 0..copies { h.h2d_at(&w, c * wbytes, &v)?; }
    }
    let f32b = |v: &[f32]| v.iter().flat_map(|f| f.to_le_bytes()).collect::<Vec<u8>>();
    let nw: Vec<f32> = (0..2048).map(|_| 1.0 + lcg(&mut seed) * 0.2).collect();
    let dnw = h.alloc(2048 * 4)?; h.h2d(&dnw, &f32b(&nw))?;
    let eps = 1e-6f32;
    for &nb in &nbs {
        let x0: Vec<f32> = (0..nb * 2048).map(|_| lcg(&mut seed) * 2.0).collect();
        let ya: Vec<f32> = (0..nb * 2048).map(|_| lcg(&mut seed)).collect();
        let (dx, dya) = (h.alloc(nb * 2048 * 4)?, h.alloc(nb * 2048 * 4)?);
        h.h2d(&dya, &f32b(&ya))?;
        let (hf, hq, hd) = (h.alloc(nb * 2048 * 4)?, h.alloc(nb * 2048)?, h.alloc(nb * 64 * 4)?);
        let (lg, ids, wts, cnt) = (h.alloc(nb * 257 * 4)?, h.alloc(nb * 8 * 4)?, h.alloc(nb * 9 * 4)?, h.alloc(64)?);
        h.memset(&cnt, 0)?;
        // (Opt 9 also measured a weight-prefetch variant and NW 1/2 here: no gain, not kept, see DESIGN.md Opt 9)
        let names = vec![format!("norm_router_{ty}_b{nb}_w8"), format!("norm_router_{ty}_b{nb}_w4")];
        let mut refo: Option<Vec<Vec<u8>>> = None;
        for name in &names {
            let k = h.kernel(&m, name)?;
            let nwv: u32 = name.rsplit("_w").next().unwrap().parse()?;
            let launch = |c: usize| h.run(&k, (257u32.div_ceil(2 * nwv), 1, 1), nwv * 32, &mut Args::new().buf(&dx).buf(&dya).buf(&dnw)
                .buf(&hf).buf(&hq).buf(&hd).i64(eps.to_bits() as i64).ptr(unsafe { (w.ptr as *mut u8).add(c * wbytes) as *mut std::ffi::c_void })
                .buf(&lg).buf(&ids).buf(&wts).buf(&cnt));
            h.h2d(&dx, &f32b(&x0))?;
            for b in [&hf, &hq, &hd, &lg, &ids, &wts] { h.memset(b, 0xEE)?; }
            launch(0)?; h.sync()?;
            let outs: Vec<Vec<u8>> = [&dx, &hf, &hq, &hd, &lg, &ids, &wts].iter().map(|b| { let mut o = vec![0u8; b.bytes]; h.d2h(&mut o, b).unwrap(); o }).collect();
            let diff = match &refo { None => { refo = Some(outs); 0 }, Some(r) => r.iter().zip(&outs).map(|(p, q)| p.chunks(4).zip(q.chunks(4)).filter(|(u, v)| u != v).count()).sum() };
            h.sync()?; h.begin_capture()?;
            for i in 0..64 { launch(i % copies)?; }
            let g = h.end_capture()?;
            for _ in 0..3 { h.graph_launch(&g)?; }
            let mut best = f32::MAX;
            for _ in 0..5 { best = best.min(h.timed(|| h.graph_launch(&g))? / 64.0); }
            println!("nr-bench nb {nb} {name:26} {:6.2} us/launch (cold weights, graph), differing output words vs w8: {diff}", best * 1e3);
            h.graph_destroy(g)?;
        }
    }
    Ok(())
}

/// Opt 9 C: can a side-stream read pull the next GEMV's weights into the Infinity Cache while a latency-bound kernel
/// runs? Chain per step: spin(T us, 1 workgroup) -> Q6_K GEMV (qkvz shape 12288 x 2048, 20.6 MB, copy i of --copies,
/// default 12 = 247 MB > IC). Modes: cold (no prefetch), hot (always copy 0), prefetch (fork: read_bw of copy i with G
/// workgroups on a second stream parallel to the spin, join before the GEMV), plus the spin / GEMV alone.
/// hipGraph of 48 steps, best of 5. xtx pf-bench [--spin 5,10,20] [--wgs 16,32,96] [--copies 12]
pub fn pf_bench(a: &[String]) -> Result<()> {
    use crate::qk::{GemvArgs, QKernels};
    let h = Hip::new()?;
    let ks = QKernels::load(&h)?;
    let mm = h.load_module(&rd("kernels/model.hsaco")?)?;
    let gm = h.load_module(&rd("kernels/gemv.hsaco")?)?;
    let (kspin, krd0, kpf) = (h.kernel(&mm, "xtx_spin")?, h.kernel(&gm, "read_bw")?, h.kernel(&gm, "xtx_prefetch")?);
    // --rdbw: the plain streaming read (one uint4 per thread per iteration) instead of xtx_prefetch (8 in flight)
    let rdbw = flag(a, "--rdbw");
    let krd = if rdbw { krd0 } else { kpf };
    let pfn = |bytes: usize| -> i64 { (bytes / 16) as i64 };
    let side = h.new_stream()?;
    let copies: usize = opt(a, "--copies").map(|v| v.parse().unwrap()).unwrap_or(12);
    let rows: usize = opt(a, "--rows").map(|v| v.parse().unwrap()).unwrap_or(12288);
    let spins: Vec<f64> = opt(a, "--spin").unwrap_or("5,10,20").split(',').map(|v| v.parse().unwrap()).collect();
    let wgs: Vec<u32> = opt(a, "--wgs").unwrap_or("8,16,32,96").split(',').map(|v| v.parse().unwrap()).collect();
    let wb = rows * 8 * 210;
    let w = h.alloc(wb * copies)?;
    let mut seed = 3u64;
    let v: Vec<u8> = (0..wb).map(|_| (lcg(&mut seed) * 127.0) as i8 as u8).collect();
    for c in 0..copies { h.h2d_at(&w, c * wb, &v)?; }
    let (xq, xd, y, o) = (h.alloc(2048)?, h.alloc(64 * 4)?, h.alloc(rows * 4)?, h.alloc(64)?);
    h.memset(&xq, 1)?; h.memset(&xd, 0)?;
    let wp = |c: usize| unsafe { (w.ptr as *mut u8).add(c * wb) as *mut std::ffi::c_void };
    let gemv = |c: usize| { let ga = GemvArgs { w: wp(c), k: 2048, nrows: rows, expert_stride: 0, ids: crate::qk::null(), nslots: 1, x_stride: 0 };
                            ks.gemv_raw(&h, QType::Q6K, QKernels::default_cfg(QType::Q6K, 2048), &ga, xq.ptr, xd.ptr, y.ptr) };
    let spin = |us: f64| h.run(&kspin, (1, 1, 1), 64, &mut Args::new().i64((us * 100.0) as i64).buf(&o));
    let (e1, e2) = (h.event()?, h.event()?);
    let n = 48;
    let time = |f: &dyn Fn(usize) -> Result<()>| -> Result<f64> {
        h.sync()?; h.begin_capture()?;
        for i in 0..n { f(i)?; }
        let g = h.end_capture()?;
        for _ in 0..3 { h.graph_launch(&g)?; }
        let mut best = f32::MAX;
        for _ in 0..5 { best = best.min(h.timed(|| h.graph_launch(&g))?); }
        h.graph_destroy(g)?;
        Ok(best as f64 * 1e3 / n as f64)
    };
    let tg = time(&|i| gemv(1 + i % (copies - 1)))?;
    let th = time(&|_| gemv(0))?;
    println!("pf-bench: GEMV {rows} x 2048 Q6_K ({:.1} MB) alone: cold {tg:.2} us, hot {th:.2} us per step", wb as f64 / 1e6);
    for &sp in &spins {
        let ts = time(&|_| spin(sp))?;
        let cold = time(&|i| { spin(sp)?; gemv(1 + i % (copies - 1)) })?;
        let hot = time(&|_| { spin(sp)?; gemv(0) })?;
        let mut line = format!("spin {sp:4.1} us (alone {ts:.2}): cold {cold:.2}, hot {hot:.2}");
        for &g in &wgs {
            let pf = time(&|i| {
                let c = 1 + i % (copies - 1);
                h.record(&e1)?; h.wait_on(side, &e1)?;
                h.run_on(side, &krd, (g, 1, 1), 256, &mut Args::new().ptr(wp(c)).i64(pfn(wb)).buf(&o))?;
                spin(sp)?;
                h.record_on(&e2, side)?; h.wait_on(h.stream, &e2)?;
                gemv(c)
            })?;
            line += &format!(", prefetch {g} WG {pf:.2}");
        }
        println!("{line} us per step");
    }
    // layer-like chain (GDN decode layer shape): target GEMV (copy i) -> spin 10 (gdn_bw) -> GEMV 4096 rows (ssm_out) ->
    // spin 5 (norm_router) -> GEMV 3584 rows (gate/up) -> GEMV 2400 rows (down) -> spin 5 (norm9_ab); with prefetch the
    // read of copy i+1 is forked right after the target GEMV of step i and joined before the target GEMV of step i+1
    let ob = 4096 * 8 * 210; let ocop = 16;
    let ow = h.alloc(ob * ocop)?;
    for c in 0..ocop { h.h2d_at(&ow, c * ob, &v[..ob])?; }
    let og = |c: usize, r: usize| { let ga = GemvArgs { w: unsafe { (ow.ptr as *mut u8).add((c % ocop) * ob) as *mut std::ffi::c_void }, k: 2048, nrows: r,
                                      expert_stride: 0, ids: crate::qk::null(), nslots: 1, x_stride: 0 };
                                    ks.gemv_raw(&h, QType::Q6K, QKernels::default_cfg(QType::Q6K, 2048), &ga, xq.ptr, xd.ptr, y.ptr) };
    let rest = |i: usize| -> Result<()> { spin(10.0)?; og(3 * i, 4096)?; spin(5.0)?; og(3 * i + 1, 3584)?; og(3 * i + 2, 2400)?; spin(5.0) };
    let tl = time(&|i| { gemv(1 + i % (copies - 1))?; rest(i) })?;
    let tlh = time(&|i| { gemv(0)?; rest(i) })?;
    let mut line = format!("layer chain: cold {tl:.2}, target hot {tlh:.2}");
    for &g in &wgs {
        let ev: Vec<(crate::hip::Event, crate::hip::Event)> = (0..n).map(|_| Ok((h.event()?, h.event()?))).collect::<Result<_>>()?;
        let pf = time(&|i| {
            let c = 1 + i % (copies - 1);
            if i > 0 { h.wait_on(h.stream, &ev[i - 1].1)?; }
            gemv(c)?;
            if i + 1 < n {
                let cn = 1 + (i + 1) % (copies - 1);
                h.record(&ev[i].0)?; h.wait_on(side, &ev[i].0)?;
                h.run_on(side, &krd, (g, 1, 1), 256, &mut Args::new().ptr(wp(cn)).i64(pfn(wb)).buf(&o))?;
                h.record_on(&ev[i].1, side)?;
            }
            rest(i)
        })?;
        line += &format!(", prefetch {g} WG {pf:.2}");
    }
    println!("{line} us per step");
    Ok(())
}

/// `xtx qsa-select-test [--reps R] [--hsaco kernels/q4.hsaco] [--verbose]`: q4_idx_select (decode) and q4b_idx_select (batched, bitmask) on synthetic score rows
/// (uniform, heavy ties, half zeros, all equal, wide exponents) for pool counts up to 65536, against a CPU reference of
/// the selection rule (the topk largest scores, ties to the lower index, in index order, plus the incomplete tail).
/// Prints mismatches and the median kernel time (events, R reps) per pool count. Buffers sized as the model's.
pub fn qsa_select_test(a: &[String]) -> Result<()> {
    let reps: usize = opt(a, "--reps").map(|v| v.parse()).transpose()?.unwrap_or(20);
    let verbose = flag(a, "--verbose");
    let topk = 512usize;
    let h = Hip::new()?;
    let m = h.load_module(&std::fs::read(opt(a, "--hsaco").unwrap_or("kernels/q4.hsaco"))?)?;
    let ks = h.kernel(&m, &std::env::var("XTX_SEL_KERNEL").unwrap_or("q4_idx_select".into()))?;
    let kb = h.kernel(&m, "q4b_idx_select")?;
    let ctx = 262144usize;
    let (lds, nw) = (ctx / 4, ctx / 128);
    let nt = 4usize;
    let scores = h.alloc(nt * lds * 4)?;
    let sel = h.alloc(4 * 520)?;
    let mask = h.alloc(nt * nw * 4)?;
    let posb = h.alloc(4)?;
    let (e0, e1) = (h.event()?, h.event()?);
    let mut seed = 7u64;
    let mut bad = 0usize;
    for &nvis in &[300usize, 512, 513, 4097, 32768, 40000, 65535] {
        let mut ts = (vec![], vec![]);
        for dist in 0..5 {
            // nt rows: row r has nvis - nt + 1 + r complete pools (positions pos0 + r), pos0 % 4 == 3 - so the last row has nvis
            let rows: Vec<Vec<f32>> = (0..nt).map(|_| (0..lds).map(|_| {
                let x = (lcg(&mut seed) + 1.0) * 0.5;   // [0, 1)
                match dist {
                    0 => x * 2.0,
                    1 => (x * 8.0).floor() * 0.25,
                    2 => if x < 0.5 { 0.0 } else { x },
                    3 => 0.75,
                    _ => (x * 40.0 - 20.0).exp2(),
                }
            }).collect()).collect();
            let flat: Vec<u8> = rows.iter().flat_map(|r| r.iter().flat_map(|v| v.to_le_bytes())).collect();
            h.h2d(&scores, &flat)?;
            let pos0 = 4 * (nvis - nt + 1) - 1 + 2;   // + 2: an incomplete tail of 3 cells in row 0
            // reference: row r at position pos0 + r
            let refsel = |r: usize| -> (Vec<usize>, usize) {
                let pos = pos0 + r;
                let nv = (pos + 1) >> 2;
                let u: Vec<u32> = rows[r][..nv].iter().map(|v| v.to_bits()).collect();
                let mut idx: Vec<usize> = (0..nv).collect();
                if nv > topk {
                    let mut s = u.clone(); s.sort_unstable_by(|x, y| y.cmp(x));
                    let t = s[topk - 1];
                    let gt = u.iter().filter(|&&x| x > t).count();
                    let mut take_eq = topk - gt;
                    idx = (0..nv).filter(|&i| u[i] > t || (u[i] == t && { let ok = take_eq > 0; if ok { take_eq -= 1; } ok })).collect();
                }
                (idx, (pos + 1) & 3)
            };
            // decode kernel, row 0 (scores of row 0 at offset 0)
            h.h2d(&posb, &(pos0 as i32).to_le_bytes())?;
            let n0 = ts.0.len();
            for rep in 0..reps.max(1) {
                h.record(&e0)?;
                h.run(&ks, (1, 1, 1), 1024, &mut Args::new().buf(&scores).buf(&posb).i32(topk as i32).buf(&sel))?;
                h.record(&e1)?;
                h.sync()?;
                if rep > 0 { ts.0.push(h.elapsed(&e0, &e1)? as f64 * 1e3); }
            }
            if verbose { let mut v = ts.0[n0..].to_vec(); v.sort_by(|x, y| x.partial_cmp(y).unwrap()); println!("  pools {nvis} dist {dist}: q4_idx_select {:.2} us", v[v.len() / 2]); }
            let mut sb = vec![0u8; 4 * 520];
            h.d2h(&mut sb, &sel)?;
            let sv: Vec<i32> = sb.chunks_exact(4).map(|c| i32::from_le_bytes(c.try_into().unwrap())).collect();
            let (ri, tail) = refsel(0);
            let mut want: Vec<i32> = ri.iter().map(|&i| i as i32).collect();
            if tail > 0 { want.push(((pos0 + 1) >> 2) as i32); }
            let n = sv[0] as usize;
            let ok = n == want.len() && sv[1] as usize == 4 * ri.len() + tail - 1 && sv[2..2 + n.min(518)] == want[..];
            if !ok { bad += 1; println!("MISMATCH q4_idx_select nvis {nvis} dist {dist}: n {n} vs {}", want.len()); }
            // batched kernel, nt rows
            for rep in 0..reps.max(1) {
                h.record(&e0)?;
                h.run(&kb, (nt as u32, 1, 1), 1024, &mut Args::new().buf(&scores).i32(lds as i32).buf(&posb).i32(0).i32(topk as i32).buf(&mask).i32(nw as i32))?;
                h.record(&e1)?;
                h.sync()?;
                if rep > 0 { ts.1.push(h.elapsed(&e0, &e1)? as f64 * 1e3); }
            }
            let mut mb = vec![0u8; nt * nw * 4];
            h.d2h(&mut mb, &mask)?;
            let mv: Vec<u32> = mb.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
            for r in 0..nt {
                let (ri, _) = refsel(r);
                let nv = (pos0 + r + 1) >> 2;
                let mut want = vec![0u32; nw];
                if nv <= topk { want.iter_mut().for_each(|w| *w = 0xffffffff); } else { for &i in &ri { want[i >> 5] |= 1 << (i & 31); } }
                if mv[r * nw..(r + 1) * nw] != want[..] { bad += 1; println!("MISMATCH q4b_idx_select nvis {nv} dist {dist} row {r}"); }
            }
        }
        let med = |v: &mut Vec<f64>| -> f64 { if v.is_empty() { return 0.0; } v.sort_by(|x, y| x.partial_cmp(y).unwrap()); v[v.len() / 2] };
        println!("pools {nvis:>6}: q4_idx_select {:7.2} us, q4b_idx_select ({nt} rows) {:7.2} us (median over 5 distributions x {} reps)",
                 med(&mut ts.0), med(&mut ts.1), reps.max(2) - 1);
    }
    println!("qsa-select-test: {}", if bad == 0 { "ALL MATCH".to_string() } else { format!("{bad} MISMATCHES") });
    if bad > 0 { bail!("qsa-select-test failed"); }
    Ok(())
}

/// Q8b host prompt cache: cost of keeping a device prefix in host RAM (docs/QWEN4.md section 17.1). A device buffer of
/// --mb MB (default 650 = a ~25k-token full-model entry) split into --regions pieces (default 66 = the full model's
/// kv_regions count) is copied to host RAM (a) as the Q8b save did: 32 MB pinned staging, double-buffered, extended into
/// fresh Vecs (glibc mmap threshold 1 MB, as xtx serve), the previous entry dropped; (b) hipMemcpy straight into a pinned
/// arena (pages of --page MB, allocated once); (c) the same as hipMemcpyAsync on the main stream + one sync. Then the
/// restore: (d) h2d through the staging buffer from the Vec, (e) h2d straight from the pinned pages. Reports ms and GB/s
/// (median of --reps), checks the copied bytes.
pub fn hostcache_bench(a: &[String]) -> Result<()> {
    extern "C" { fn mallopt(param: i32, value: i32) -> i32; }
    unsafe { mallopt(-3, 1 << 20); }
    let h = Hip::new()?;
    let mb: usize = opt(a, "--mb").map(|v| v.parse().unwrap()).unwrap_or(650).min(900);
    let nreg: usize = opt(a, "--regions").map(|v| v.parse().unwrap()).unwrap_or(66).max(1);
    let page: usize = opt(a, "--page").map(|v| v.parse().unwrap()).unwrap_or(32) << 20;
    let reps: usize = opt(a, "--reps").map(|v| v.parse().unwrap()).unwrap_or(5).max(1);
    let bytes = mb << 20;
    let dev = h.alloc(bytes)?;
    let pat: Vec<u8> = (0..bytes).map(|i| (i.wrapping_mul(2654435761) >> 13) as u8).collect();
    h.h2d(&dev, &pat)?;
    let rl = bytes / nreg;
    let regs: Vec<(usize, usize)> = (0..nreg).map(|i| (i * rl, if i + 1 == nreg { bytes - i * rl } else { rl })).collect();
    let dp = |o: usize| unsafe { (dev.ptr as *mut u8).add(o) } as *mut std::ffi::c_void;
    let stage = (h.host_pinned(32 << 20)?, [h.event()?, h.event()?]);
    let med = |v: &mut Vec<f64>| { v.sort_by(|x, y| x.partial_cmp(y).unwrap()); v[v.len() / 2] };
    let rep = |name: &str, v: &mut Vec<f64>| { let m = med(v); println!("{name:<44} {m:8.1} ms  {:6.2} GB/s  (min {:.1} max {:.1})", bytes as f64 / m / 1e6, v[0], v[v.len() - 1]); };
    // (a) Q8b save path
    let mut ta = vec![]; let mut keep: Option<Vec<u8>> = None;
    for _ in 0..reps {
        let t = std::time::Instant::now();
        keep = None;
        let segs: Vec<(*mut std::ffi::c_void, usize, usize)> = regs.iter().map(|&(o, l)| (dp(o), l, 0)).collect();
        let mut v = Vec::with_capacity(bytes);
        crate::server::d2h_segs(&h, Some(&stage), &segs, &mut [&mut v])?;
        keep = Some(v);
        ta.push(t.elapsed().as_secs_f64() * 1e3);
    }
    if keep.as_ref().map(|v| v[..] != pat[..]).unwrap_or(true) { bail!("(a) copied bytes differ"); }
    rep("(a) staging 32 MB -> fresh Vec (Q8b save)", &mut ta);
    // pinned arena pages
    let t = std::time::Instant::now();
    let npages = bytes.div_ceil(page);
    let pages: Vec<crate::hip::DevBuf> = (0..npages).map(|_| h.host_pinned(page)).collect::<Result<_>>()?;
    println!("pinned arena: {npages} pages x {} MB allocated in {:.1} ms", page >> 20, t.elapsed().as_secs_f64() * 1e3);
    let hp = |o: usize| unsafe { (pages[o / page].ptr as *mut u8).add(o % page) } as *mut std::ffi::c_void;
    // pieces of the regions split at page boundaries: (device offset, host offset, len)
    let mut pcs = vec![]; let mut ho = 0;
    for &(o, l) in &regs { let mut d = 0; while d < l { let n = (l - d).min(page - (ho + d) % page); pcs.push((o + d, ho + d, n)); d += n; } ho += l; }
    let check = |what: &str| -> Result<()> { for (i, pg) in pages.iter().enumerate() { let n = page.min(bytes - i * page); if unsafe { std::slice::from_raw_parts(pg.ptr as *const u8, n) } != &pat[i * page..i * page + n] { bail!("{what}: copied bytes differ (page {i})"); } } Ok(()) };
    let mut tb = vec![];
    for _ in 0..reps {
        for pg in &pages { unsafe { std::ptr::write_bytes(pg.ptr as *mut u8, 0, pg.bytes) }; }
        let t = std::time::Instant::now();
        for &(o, hoff, n) in &pcs { h.d2h_ptr(unsafe { std::slice::from_raw_parts_mut(hp(hoff) as *mut u8, n) }, dp(o))?; }
        tb.push(t.elapsed().as_secs_f64() * 1e3);
    }
    check("(b)")?;
    rep("(b) hipMemcpy -> pinned pages", &mut tb);
    let mut tc = vec![];
    for _ in 0..reps {
        for pg in &pages { unsafe { std::ptr::write_bytes(pg.ptr as *mut u8, 0, pg.bytes) }; }
        let t = std::time::Instant::now();
        for &(o, hoff, n) in &pcs { h.d2h_async(hp(hoff), dp(o), n)?; }
        h.stream_sync()?;
        tc.push(t.elapsed().as_secs_f64() * 1e3);
    }
    check("(c)")?;
    rep("(c) hipMemcpyAsync -> pinned pages + sync", &mut tc);
    // restores
    let src = keep.unwrap();
    let mut td = vec![]; let mut te = vec![];
    for _ in 0..reps {
        h.memset(&dev, 0)?;
        let t = std::time::Instant::now();
        for &(o, l) in &regs { crate::server::h2d_staged(&h, Some(&stage), dp(o), &src[o..o + l])?; }
        td.push(t.elapsed().as_secs_f64() * 1e3);
        h.memset(&dev, 0)?;
        let t = std::time::Instant::now();
        for &(o, hoff, n) in &pcs { h.h2d_ptr(dp(o), unsafe { std::slice::from_raw_parts(hp(hoff) as *const u8, n) })?; }
        h.sync()?;
        te.push(t.elapsed().as_secs_f64() * 1e3);
    }
    let mut back = vec![0u8; bytes]; h.d2h(&mut back, &dev)?;
    if back != pat { bail!("(e) restored bytes differ"); }
    rep("(d) restore: Vec -> staging -> device", &mut td);
    rep("(e) restore: pinned pages -> device", &mut te);
    println!("hostcache-bench: {mb} MB, {nreg} regions, {} pieces, PASS (bytes identical)", pcs.len());
    Ok(())
}

/// `xtx hcpf-test <gguf> [--layer L] [--ms 1,7,..] [--bench-m 2048] [--reps R] [--down-bm B] [--upmix split|fused]`: the Qwen4 prefill hc mixer
/// chain (hc_pre, down GEMM, lo, up GEMM, mix) of layer L's attention mixer (real Q8_0 weights, synthetic activations),
/// old kernels (q4b_hc_pre, down GEMM at the prefill's BM, up GEMM + q4b_mix) vs the new ones (q4b_hc_pre4w for mode 9,
/// down GEMM BM --down-bm (64), up GEMM + q4b_mix4 or with --upmix fused q4b_up_mix; docs/QWEN4.md 21) for modes 0 / 1 / 9 (+ mode 9 without xn16) and every M
/// of --ms: R, scs, xn16, li, lo16, mf, m16 compared bytewise (the new path keeps the gates in LDS). Then the median kernel times (events) of both chains at --bench-m, mode 9.
/// Device memory ~ 210 KB x bench-m + 8 MB (2048: ~0.42 GB).
pub fn hcpf_test(a: &[String], path: &str) -> Result<()> {
    use std::ffi::c_void;
    let g = Gguf::open(path)?;
    let il: usize = opt(a, "--layer").map(|v| v.parse()).transpose()?.unwrap_or(0);
    let ms: Vec<usize> = opt(a, "--ms").unwrap_or("1,2,7,15,16,17,31,32,33,63,64,65,127,128,129,300,511,512,513,1000,2048")
        .split(',').map(|s| s.parse().unwrap()).collect();
    let bench_m: usize = opt(a, "--bench-m").map(|v| v.parse()).transpose()?.unwrap_or(2048);
    let reps: usize = opt(a, "--reps").map(|v| v.parse()).transpose()?.unwrap_or(10);
        let mmax = ms.iter().copied().max().unwrap_or(1).max(bench_m);
    const D: usize = 2048; const HD: usize = 8192; const LI: usize = 384;
    let td = g.tensor(&format!("blk.{il}.hc_attn_down_inject.weight"))?;
    let tu = g.tensor(&format!("blk.{il}.hc_attn_up.weight"))?;
    let tn = g.tensor(&format!("blk.{il}.hc_attn_norm.weight"))?;
    if td.qtype != QType::Q8_0 || tu.qtype != QType::Q8_0 || td.dims[0] as usize != HD || tu.dims[0] != 256 || tu.dims[1] as usize != HD
        || td.dims[1] as usize > LI || tn.qtype != QType::F32 || tn.n_bytes() as usize != HD * 4 { bail!("unexpected hc mixer tensors {:?} {:?} / {:?} {:?}", td.qtype, td.dims, tu.qtype, tu.dims); }
    let h = Hip::new()?;
    let pk = PK::load(&h)?;
    let m = h.load_module(&std::fs::read(opt(a, "--hsaco").unwrap_or("kernels/q4.hsaco"))?)?;
    let (k_pre, k_lo, k_mix) = (h.kernel(&m, "q4b_hc_pre")?, h.kernel(&m, "q4b_lo")?, h.kernel(&m, "q4b_mix")?);
    let k_pre4 = h.kernel(&m, "q4b_hc_pre4w")?;
    let k_mix4 = h.kernel(&m, "q4b_mix4")?;
    let fused = opt(a, "--upmix").map(|v| v == "fused").unwrap_or(false);
    let down_bm: u32 = opt(a, "--down-bm").map(|v| v.parse()).transpose()?.unwrap_or(64);
    // weights: down padded to 384 rows (zeros past its rows, the model reads the next bytes of the block there)
    let rb = HD / 32 * 34;
    let mut wd = vec![0u8; LI * rb]; wd[..td.n_bytes() as usize].copy_from_slice(g.bytes(td));
    let dw = h.alloc(wd.len())?; h.h2d(&dw, &wd)?;
    let uw = h.alloc(tu.n_bytes() as usize)?; h.h2d(&uw, g.bytes(tu))?;
    let nw = h.alloc(HD * 4)?; h.h2d(&nw, g.bytes(tn))?;
    let mut seed = 5u64;
    let fv = |n: usize, s: &mut u64, sc: f32| -> Vec<u8> { (0..n).flat_map(|_| (lcg(s) * sc).to_le_bytes()).collect() };
    let up = |b: &crate::hip::DevBuf, v: &[u8]| h.h2d(b, v);
    let r0 = h.alloc(mmax * HD * 4)?; up(&r0, &fv(mmax * HD, &mut seed, 2.0))?;
    let rw = h.alloc(mmax * HD * 4)?;
    let ya = h.alloc(mmax * D * 4)?; up(&ya, &fv(mmax * D, &mut seed, 1.0))?;
    let yd = h.alloc(mmax * 8 * D * 4)?; up(&yd, &fv(mmax * 8 * D, &mut seed, 1.0))?;
    let ysh = h.alloc(mmax * D * 4)?; up(&ysh, &fv(mmax * D, &mut seed, 1.0))?;
    let lip = h.alloc(mmax * LI * 4)?; up(&lip, &fv(mmax * LI, &mut seed, 3.0))?;
    let wts = h.alloc(mmax * 9 * 4)?;
    up(&wts, &(0..mmax * 9).flat_map(|_| ((lcg(&mut seed) + 1.0) * 0.25).to_le_bytes()).collect::<Vec<u8>>())?;
    // pos_of: a permutation of the 8 M routed rows (lcg shuffle)
    let mut po: Vec<i32> = (0..(mmax * 8) as i32).collect();
    for i in (1..po.len()).rev() { let j = (((lcg(&mut seed) + 1.0) * 0.5 * (i + 1) as f32) as usize).min(i); po.swap(i, j); }
    let pof = h.alloc(po.len() * 4)?; up(&pof, &po.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>())?;
    let scs = h.alloc(mmax * 16)?; let xn16 = h.alloc(mmax * HD * 2)?; let li = h.alloc(mmax * LI * 4)?;
    let lo16 = h.alloc(mmax * 256 * 2)?; let gate = h.alloc(mmax * HD * 4)?; let mf = h.alloc(mmax * D * 4)?; let m16 = h.alloc(mmax * D * 2)?;
    let eps = crate::prefill::fb(1e-6);
    let pre = |new: bool, u: usize, mode: i32, xn: bool| -> Result<()> {
        // new: the 1024-thread token-major kernel for mode 9 only (modes 0 / 1 keep q4b_hc_pre, docs/QWEN4.md 21)
        let (k, grid, nt) = if new && mode == 9 { (&k_pre4, (u as u32, 1, 1), 1024) } else { (&k_pre, (u as u32, 4, 1), 256) };
        h.run(k, grid, nt, &mut Args::new().buf(&rw).i32(mode).buf(&ya).buf(&yd).buf(&pof).buf(&wts).buf(&ysh)
            .buf(&lip).buf(&nw).buf(&scs).ptr(if xn { xn16.ptr } else { null() }).i64(eps))
    };
    let bm_old = |u: usize| if u >= 512 { 128u32 } else { 64 };
    let down = |new: bool, u: usize| pk.gemm(&h, QType::Q8_0, dw.ptr, 0, HD, LI, xn16.ptr, HD, null(), li.ptr, LI, u, null(), null(), 0,
                                             if new { down_bm } else { bm_old(u) });
    let lo = |u: usize| h.run(&k_lo, (u as u32, 1, 1), 256, &mut Args::new().buf(&li).buf(&lo16));
    // old: up GEMM -> gate (f32) + q4b_mix; new: q4b_up_mix (the gates stay in LDS, gate buffer untouched)
    let upg = |new: bool, u: usize| -> Result<()> {
        if new && fused { h.run(&pk.q4_up_mix, (u.div_ceil(64) as u32, 64, 1), 256, &mut Args::new().buf(&uw).buf(&lo16).buf(&rw).buf(&scs)
                    .buf(&nw).buf(&mf).buf(&m16).i32(u as i32)) }
        else { pk.gemm(&h, QType::Q8_0, uw.ptr, 0, 256, HD, lo16.ptr, 256, null(), gate.ptr, HD, u, null(), null(), 0, bm_old(u)) }
    };
    let mix = |new: bool, u: usize| -> Result<()> {
        if new && fused { return Ok(()); }
        let (k, grid) = if new { (&k_mix4, (u as u32, 1, 1)) } else { (&k_mix, (u as u32, 8, 1)) };
        h.run(k, grid, 256, &mut Args::new().buf(&rw).buf(&scs).buf(&nw).buf(&gate).buf(&mf).buf(&m16))
    };
    let rd = |b: &crate::hip::DevBuf, n: usize| -> Result<Vec<u8>> { let mut v = vec![0u8; n]; h.d2h_ptr(&mut v, b.ptr as *mut c_void)?; Ok(v) };
    let chain = |new: bool, u: usize, mode: i32, xn: bool| -> Result<Vec<Vec<u8>>> {
        h.d2d(&rw, &r0, u * HD * 4)?;
        for b in [&scs, &xn16, &li, &lo16, &gate, &mf, &m16] { h.memset(b, 0)?; }
        pre(new, u, mode, xn)?;
        if xn { down(new, u)?; lo(u)?; upg(new, u)?; mix(new, u)?; }
        h.sync()?;
        Ok(vec![rd(&rw, u * HD * 4)?, rd(&scs, u * 16)?, rd(&xn16, u * HD * 2)?, rd(&li, u * LI * 4)?, rd(&lo16, u * 512)?,
                rd(&gate, u * HD * 4)?, rd(&mf, u * D * 4)?, rd(&m16, u * D * 2)?])
    };
    let names = ["R", "scs", "xn16", "li", "lo16", "gate", "mf", "m16"];
    let mut bad = 0usize;
    let mut checked = 0usize;
    for &u in &ms {
        for (mode, xn) in [(0, true), (1, true), (9, true), (9, false)] {
            let (o, n) = (chain(false, u, mode, xn)?, chain(true, u, mode, xn)?);
            for (i, nm) in names.iter().enumerate() {
                if *nm == "gate" && fused { continue; }   // not materialised by the fused up + mix
                checked += 1;
                if o[i] != n[i] {
                    bad += 1;
                    let nd = o[i].iter().zip(&n[i]).filter(|(x, y)| x != y).count();
                    println!("MISMATCH M {u} mode {mode} xn16 {xn}: {nm} ({nd} differing bytes)");
                }
            }
        }
    }
    println!("hcpf-test layer {il}: {} M values x 4 modes, {checked} buffers compared, {bad} differing -> {}", ms.len(),
             if bad == 0 { "ALL BIT-IDENTICAL" } else { "MISMATCH" });
    // timing at bench_m, mode 9 with xn16 (the attention mixer after a MoE block), R restored before each hc_pre
    let u = bench_m;
    let (e0, e1) = (h.event()?, h.event()?);
    let time = |f: &dyn Fn() -> Result<()>, restore: bool| -> Result<f64> {
        let mut v = vec![];
        for _ in 0..reps + 2 {
            if restore { h.d2d(&rw, &r0, u * HD * 4)?; }
            h.record(&e0)?; f()?; h.record(&e1)?; h.sync()?;
            v.push(h.elapsed(&e0, &e1)? as f64 * 1e3);
        }
        v.drain(..2); v.sort_by(|a, b| a.partial_cmp(b).unwrap());
        Ok(v[v.len() / 2])
    };
    for new in [false, true] {
        let tp9 = time(&|| pre(new, u, 9, true), true)?;
        let tp1 = time(&|| pre(new, u, 1, true), true)?;
        let td = time(&|| down(new, u), false)?;
        let tl = time(&|| lo(u), false)?;
        let tu = time(&|| upg(new, u), false)?;
        let tm = time(&|| mix(new, u), false)?;
        println!("hcpf-bench M {u} {}: hc_pre mode9 {tp9:.1} us, mode1 {tp1:.1} us, down {td:.1} us, lo {tl:.1} us, up(+mix if new) {tu:.1} us, mix {tm:.1} us; \
                  attn mixer (mode 9) {:.1} us, ffn mixer (mode 1) {:.1} us", if new { "new" } else { "old" },
                 tp9 + td + tl + tu + tm, tp1 + td + tl + tu + tm);
    }
    if bad > 0 { bail!("hcpf-test: {bad} buffers differ"); }
    Ok(())
}

/// gdn-chunk-test [--t 2048] [--decay 0.8] [--reps 5]: gdn_scan_c (chunked WMMA, opt-in) against gdn_scan_b (exact sequential
/// recurrence) on random inputs shaped like the model (unit q/k, decay in [decay, 1), beta in (0, 1), state 0.05 random):
/// relative error of the outputs and of the final state, and the time of both kernels.
pub fn gdn_chunk_test(a: &[String]) -> Result<()> {
    const GS: usize = 32 * 128 * 128;
    let t: usize = opt(a, "--t").map(|v| v.parse().unwrap()).unwrap_or(2048);
    let dmin: f32 = opt(a, "--decay").map(|v| v.parse().unwrap()).unwrap_or(0.8);
    let reps: usize = opt(a, "--reps").map(|v| v.parse().unwrap()).unwrap_or(5);
    let h = Hip::new()?;
    let pk = PK::load(&h)?;
    let mut seed = 5u64;
    let fb = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
    let mut qn = vec![0f32; t * 16 * 128]; let mut kn = vec![0f32; t * 16 * 128]; let mut kq = vec![0f32; t * 16];
    for r in 0..t * 16 {
        let mut q: Vec<f32> = (0..128).map(|_| lcg(&mut seed)).collect(); let mut k: Vec<f32> = (0..128).map(|_| lcg(&mut seed)).collect();
        let nq = q.iter().map(|x| x * x).sum::<f32>().sqrt(); let nk = k.iter().map(|x| x * x).sum::<f32>().sqrt();
        for x in q.iter_mut() { *x /= nq; } for x in k.iter_mut() { *x /= nk; }
        kq[r] = q.iter().zip(&k).map(|(a, b)| a * b).sum();
        qn[r * 128..(r + 1) * 128].copy_from_slice(&q); kn[r * 128..(r + 1) * 128].copy_from_slice(&k);
    }
    let v: Vec<f32> = (0..t * 4096).map(|_| lcg(&mut seed)).collect();
    let eg: Vec<f32> = (0..t * 32).map(|_| dmin + (1.0 - dmin) * (lcg(&mut seed) * 0.5 + 0.5)).collect();
    let beta: Vec<f32> = (0..t * 32).map(|_| 0.05 + 0.9 * (lcg(&mut seed) * 0.5 + 0.5)).collect();
    let st0: Vec<f32> = (0..GS).map(|_| lcg(&mut seed) * 0.05).collect();
    let up = |x: &[f32]| -> Result<crate::hip::DevBuf> { let b = h.alloc(x.len() * 4)?; h.h2d(&b, &fb(x))?; Ok(b) };
    let (dq, dk, dkq, dv, deg, dbeta) = (up(&qn)?, up(&kn)?, up(&kq)?, up(&v)?, up(&eg)?, up(&beta)?);
    let par = h.alloc(4)?; h.memset(&par, 0)?;
    let e0 = h.event()?; let e1 = h.event()?;
    let mut res: Vec<(Vec<f32>, Vec<f32>)> = vec![];
    for (name, kern) in [("gdn_scan_b", &pk.gscan), ("gdn_scan_c", &pk.gscan_c)] {
        let state = h.alloc(GS * 4)?; let o = h.alloc(t * 4096 * 4)?;
        let mut run = || -> Result<()> { h.h2d(&state, &fb(&st0))?; h.run(kern, (32, 4, 1), 256, &mut Args::new().buf(&dq).buf(&dk).buf(&dkq).buf(&dv).buf(&deg).buf(&dbeta).buf(&state).buf(&par).i64(GS as i64).i32(t as i32).buf(&o)) };
        run()?; h.sync()?;
        let mut best = f64::MAX;
        for _ in 0..reps { h.sync()?; h.record(&e0)?; h.run(kern, (32, 4, 1), 256, &mut Args::new().buf(&dq).buf(&dk).buf(&dkq).buf(&dv).buf(&deg).buf(&dbeta).buf(&state).buf(&par).i64(GS as i64).i32(t as i32).buf(&o))?; h.record(&e1)?; best = best.min(h.elapsed(&e0, &e1)? as f64); }
        run()?; h.sync()?;
        let mut ob = vec![0u8; t * 4096 * 4]; h.d2h(&mut ob, &o)?; let mut sb = vec![0u8; GS * 4]; h.d2h(&mut sb, &state)?;
        let f = |b: &[u8]| -> Vec<f32> { b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect() };
        println!("{name}: T={t} best {best:.3} ms");
        res.push((f(&ob), f(&sb)));
    }
    let cmp = |what: &str, x: &[f32], y: &[f32]| {
        let (mut num, mut den, mut mx, mut bad) = (0f64, 0f64, 0f32, 0usize);
        for (a, b) in x.iter().zip(y) { let d = (a - b).abs(); num += (d * d) as f64; den += (a * a) as f64; mx = mx.max(d); if !b.is_finite() { bad += 1; } }
        println!("{what}: rel L2 error {:.3e}, max abs diff {mx:.3e} (rms of reference {:.3e}), non-finite {bad}", (num / den).sqrt(), (den / x.len() as f64).sqrt());
    };
    cmp("o", &res[0].0, &res[1].0); cmp("state", &res[0].1, &res[1].1);
    // error per token position (a few chunks), to see whether it grows along the batch
    let per = |lo: usize, hi: usize| { let (mut num, mut den) = (0f64, 0f64); for i in lo * 4096..hi * 4096 { let d = res[0].0[i] - res[1].0[i]; num += (d * d) as f64; den += (res[0].0[i] * res[0].0[i]) as f64; } (num / den).sqrt() };
    println!("o rel error by position: first 32 {:.2e}, middle {:.2e}, last 32 {:.2e}", per(0, 32.min(t)), per(t / 2, (t / 2 + 32).min(t)), per(t.saturating_sub(32), t));
    Ok(())
}

/// `xtx idx-score-test [--reps R] [--hsaco kernels/q4.hsaco]`: q4b_idx_score3 against q4b_idx_score4 (and q4b_idx_score): bit-for-bit
/// equality of the score rows and the median kernel time for 256 tokens at 8192 / 32768 pools (the prefill sub-batch)
pub fn idx_score_test(a: &[String]) -> Result<()> {
    let reps: usize = opt(a, "--reps").map(|v| v.parse()).transpose()?.unwrap_or(20);
    let h = Hip::new()?;
    let m = h.load_module(&std::fs::read(opt(a, "--hsaco").unwrap_or("kernels/q4.hsaco"))?)?;
    let k3 = h.kernel(&m, "q4b_idx_score3")?;
    let k4 = h.kernel(&m, "q4b_idx_score4")?;
    let (nt, ctx) = (256usize, 262144usize);
    let lds = ctx / 4;
    let mut seed = 11u64;
    let (e0, e1) = (h.event()?, h.event()?);
    let mut bad = 0usize;
    for &npool in &[8192usize, 32768, 32771] {
        let pool: Vec<u8> = (0..npool * 128).flat_map(|_| f32_to_f16(lcg(&mut seed) * 0.5).to_le_bytes()).collect();
        let q: Vec<u8> = (0..nt * 512).flat_map(|_| (lcg(&mut seed) * 0.5).to_le_bytes()).collect();
        let (pb, qb) = (h.alloc(pool.len())?, h.alloc(q.len())?);
        h.h2d(&pb, &pool)?; h.h2d(&qb, &q)?;
        let (s3, s4) = (h.alloc(nt * lds * 4)?, h.alloc(nt * lds * 4)?);
        h.memset(&s3, 0)?; h.memset(&s4, 0)?;
        let mut tt = (vec![], vec![]);
        for rep in 0..reps + 1 {
            for (i, (k, s)) in [(&k3, &s3), (&k4, &s4)].into_iter().enumerate() {
                h.record(&e0)?;
                h.run(k, (npool.div_ceil(96) as u32, nt.div_ceil(32) as u32, 1), 256, &mut Args::new().buf(&pb).buf(&qb).i32(0).i32(nt as i32).i32(npool as i32).i32(lds as i32).buf(s))?;
                h.record(&e1)?; h.event_sync(&e1)?;
                if rep > 0 { let t = h.elapsed(&e0, &e1)? as f64 * 1e3; if i == 0 { tt.0.push(t) } else { tt.1.push(t) } }
            }
        }
        let (mut r3, mut r4) = (vec![0u8; nt * lds * 4], vec![0u8; nt * lds * 4]);
        h.d2h(&mut r3, &s3)?; h.d2h(&mut r4, &s4)?;
        let diff = r3.chunks(4).zip(r4.chunks(4)).filter(|(x, y)| x != y).count();
        if diff > 0 { bad += 1; }
        tt.0.sort_by(|x, y| x.partial_cmp(y).unwrap()); tt.1.sort_by(|x, y| x.partial_cmp(y).unwrap());
        println!("npool {npool:>6}: score3 {:8.1} us, score4 {:8.1} us ({:+.1} %), differing floats {diff}", tt.0[tt.0.len() / 2], tt.1[tt.1.len() / 2], (tt.1[tt.1.len() / 2] / tt.0[tt.0.len() / 2] - 1.0) * 100.0);
    }
    if bad > 0 { bail!("score4 is not bit-identical to score3"); }
    println!("idx-score-test: bit-identical");
    Ok(())
}

/// `xtx fdx-sel-test [--reps R] [--nt N] [--kernels a,b,..]`: times the prefill list attention kernels (default `fdxs_sel_hh`; the first is the
/// reference, the others must match it bit for bit):
/// random f16 caches (ctx 133120), per-token lists of 512 pools + the tail drawn from a slowly moving hot set (as consecutive tokens
/// of a prompt), nt tokens, 8 splits: bit-identical po / pml, and the median kernel time of both.
pub fn fdx_sel_test(a: &[String]) -> Result<()> {
    let reps: usize = opt(a, "--reps").map(|v| v.parse()).transpose()?.unwrap_or(30);
    let nt: usize = opt(a, "--nt").map(|v| v.parse()).transpose()?.unwrap_or(256);
    let h = Hip::new()?;
    let m = h.load_module(&std::fs::read(opt(a, "--hsaco").unwrap_or("kernels/prefill.hsaco"))?)?;
    let names: Vec<&str> = opt(a, "--kernels").unwrap_or("fdxs_sel_hh").split(',').collect();
    let ks: Vec<_> = names.iter().map(|n| h.kernel(&m, n)).collect::<Result<_>>()?;
    let (ctx, nsplit, sels) = (133120usize, 8usize, 520usize);
    let (hsk, hsv) = (ctx * 512, ctx * 512);
    let mut seed = 5u64;
    let kc: Vec<u8> = (0..2 * hsk / 2).flat_map(|_| f32_to_f16(lcg(&mut seed) * 0.3).to_le_bytes()).collect();
    let vc: Vec<u8> = (0..2 * hsv / 2).flat_map(|_| f32_to_f16(lcg(&mut seed) * 0.3).to_le_bytes()).collect();
    let q: Vec<u8> = (0..nt * 16 * 256).flat_map(|_| f32_to_f16(lcg(&mut seed) * 0.3).to_le_bytes()).collect();
    let npool = ctx / 4;
    let mut sel = vec![0i32; nt * sels];
    let mut hot: Vec<i32> = (0..700).map(|_| ((lcg(&mut seed) * 0.5 + 0.5) * (npool - 1) as f32) as i32).collect();
    for t in 0..nt {
        for _ in 0..8 { let i = ((lcg(&mut seed) * 0.5 + 0.5) * 699.0) as usize; hot[i] = ((lcg(&mut seed) * 0.5 + 0.5) * (npool - 1) as f32) as i32; }
        let mut pick: Vec<i32> = hot.clone(); pick.sort(); pick.dedup(); pick.truncate(512);
        let tl = &mut sel[t * sels..(t + 1) * sels];
        tl[0] = pick.len() as i32 + 1; tl[1] = (pick.len() as i32 + 1) * 4 - 1;
        for (j, p) in pick.iter().enumerate() { tl[2 + j] = *p; }
        tl[2 + pick.len()] = (npool - 1) as i32;
    }
    let (kb, vb, qb, sb) = (h.alloc(kc.len())?, h.alloc(vc.len())?, h.alloc(q.len())?, h.alloc(sel.len() * 4)?);
    h.h2d(&kb, &kc)?; h.h2d(&vb, &vc)?; h.h2d(&qb, &q)?;
    h.h2d(&sb, &sel.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>())?;
    let nk = names.len();
    let po: Vec<_> = (0..nk).map(|_| h.alloc(nt * nsplit * 16 * 256 * 4)).collect::<Result<_>>()?;
    let pml: Vec<_> = (0..nk).map(|_| h.alloc(nt * nsplit * 16 * 2 * 4)).collect::<Result<_>>()?;
    let (e0, e1) = (h.event()?, h.event()?);
    let mut tt: Vec<Vec<f64>> = vec![vec![]; nk];
    for rep in 0..reps + 1 {
        for i in 0..nk {
            h.memset(&po[i], 0)?; h.memset(&pml[i], 0)?;
            h.record(&e0)?;
            h.run(&ks[i], (nt as u32, 2, nsplit as u32), 128, &mut Args::new().buf(&qb).buf(&kb).buf(&vb).i64(hsk as i64).i64(hsv as i64)
                .i32(ctx as i32).i32(nt as i32).ptr(unsafe { (sb.ptr as *mut u8).add(4) } as *mut _).i32(sels as i32).buf(&sb).i32(sels as i32).i32(nsplit as i32)
                .buf(&po[i]).buf(&pml[i]).ptr(std::ptr::null_mut()).i64(0))?;
            h.record(&e1)?; h.event_sync(&e1)?;
            if rep > 0 { tt[i].push(h.elapsed(&e0, &e1)? as f64 * 1e3); }
        }
    }
    let mut diff = 0usize;
    let n0 = nt * nsplit * 16 * 256 * 4; let n1 = nt * nsplit * 16 * 2 * 4;
    let (mut b0, mut b1) = (vec![0u8; n0], vec![0u8; n1]);
    h.d2h(&mut b0, &po[0])?; h.d2h(&mut b1, &pml[0])?;
    for i in 0..nk {
        let (mut x, mut y) = (vec![0u8; n0], vec![0u8; n1]);
        h.d2h(&mut x, &po[i])?; h.d2h(&mut y, &pml[i])?;
        let d = x.chunks(4).zip(b0.chunks(4)).filter(|(p, r)| p != r).count() + y.chunks(4).zip(b1.chunks(4)).filter(|(p, r)| p != r).count();
        diff += d;
        tt[i].sort_by(|x, y| x.partial_cmp(y).unwrap());
        let (m0, mi) = (tt[0][tt[0].len() / 2], tt[i][tt[i].len() / 2]);
        println!("{:>18} {mi:8.1} us ({:+.1} %), differing floats {d}", names[i], (mi / m0 - 1.0) * 100.0);
    }
    if diff > 0 { bail!("a variant is not bit-identical"); }
    println!("fdx-sel-test: bit-identical");
    Ok(())
}

// ================================================================ prefill non-GEMM pass 2026-12-14 (`xtx pfx-test`): keep this block together
/// `xtx pfx-test [--reps R] [--ms 1,2,7,..] [--bench-m 2048] [--hsaco kernels/q4.hsaco] [--hsaco-pf kernels/prefill.hsaco]`: the kernels behind
/// XTX_Q4_HCDEFER, XTX_Q4_HCPRE_LDS, XTX_Q4_MIX4V, XTX_Q4_IDXS5 and XTX_Q4_GDNPRE8 against the kernels they replace, bit for bit, on synthetic data (no model file):
/// (1) q4b_idx_score5 vs q4b_idx_score4 (several nt / npool / t0, score rows compared bytewise) and the median kernel times;
/// (2) the prefill hc sequence of one layer boundary: FFN mixer hc_pre (mode 1) + its mix, then the next attention mixer's hc_pre
///     (mode 9, with and without xn16) + its mix, in the old kernels (q4b_hc_pre, q4b_mix4, q4b_hc_pre4w) and in every new variant
///     (defer / o in LDS / 16-byte mix); scs, xn16, mf, m16 after each step and R after the mode-9 step compared bytewise, for every M of --ms;
/// (3) the median kernel times at --bench-m (R restored before each hc_pre); (4) q4b_gdn_pre8 vs gdn_pre_b (prefill.hsaco), pos0 0 and 1001 (ring
/// rows), qn / kn / kq / v / eg / beta bytewise, and their times. Device memory ~ 400 KB x bench-m.
pub fn pfx_test(a: &[String]) -> Result<()> {
    use std::ffi::c_void;
    let reps: usize = opt(a, "--reps").map(|v| v.parse()).transpose()?.unwrap_or(20);
    let ms: Vec<usize> = opt(a, "--ms").unwrap_or("1,2,7,31,64,65,255,256,257,1000,2048").split(',').map(|s| s.parse().unwrap()).collect();
    let bench_m: usize = opt(a, "--bench-m").map(|v| v.parse()).transpose()?.unwrap_or(2048);
    let h = Hip::new()?;
    let m = h.load_module(&std::fs::read(opt(a, "--hsaco").unwrap_or("kernels/q4.hsaco"))?)?;
    let (e0, e1) = (h.event()?, h.event()?);
    let med = |v: &mut Vec<f64>| -> f64 { v.sort_by(|x, y| x.partial_cmp(y).unwrap()); v[v.len() / 2] };
    let rd = |p: *mut c_void, n: usize| -> Result<Vec<u8>> { let mut v = vec![0u8; n]; h.d2h_ptr(&mut v, p)?; Ok(v) };
    let mut bad = 0usize;
    let mut seed = 21u64;
    // ---- (1) indexer score
    {
        let k4 = h.kernel(&m, "q4b_idx_score4")?;
        let k5 = h.kernel(&m, "q4b_idx_score5")?;
        for &(nt, npool, t0, lds) in &[(256usize, 8192usize, 0usize, 65536usize), (256, 32768, 0, 65536), (256, 32771, 0, 65536), (255, 32769, 1, 65536),
                                       (37, 1000, 5, 1003), (1, 97, 3, 100), (33, 96, 0, 96), (256, 512, 7, 515)] {
            let pool: Vec<u8> = (0..npool * 128).flat_map(|_| f32_to_f16(lcg(&mut seed) * 0.5).to_le_bytes()).collect();
            let q: Vec<u8> = (0..(t0 + nt) * 512).flat_map(|_| (lcg(&mut seed) * 0.5).to_le_bytes()).collect();
            let (pb, qb) = (h.alloc(pool.len())?, h.alloc(q.len())?);
            h.h2d(&pb, &pool)?; h.h2d(&qb, &q)?;
            let (s4, s5) = (h.alloc(nt * lds * 4)?, h.alloc(nt * lds * 4)?);
            h.memset(&s4, 0)?; h.memset(&s5, 0)?;
            let timed = npool >= 8192 && nt == 256;
            let mut tt = (vec![], vec![]);
            for rep in 0..if timed { reps + 1 } else { 1 } {
                for (i, (k, s)) in [(&k4, &s4), (&k5, &s5)].into_iter().enumerate() {
                    h.record(&e0)?;
                    h.run(k, (npool.div_ceil(96) as u32, nt.div_ceil(32) as u32, 1), 256, &mut Args::new().buf(&pb).buf(&qb).i32(t0 as i32).i32(nt as i32)
                        .i32(npool as i32).i32(lds as i32).buf(s))?;
                    h.record(&e1)?; h.event_sync(&e1)?;
                    if rep > 0 { let t = h.elapsed(&e0, &e1)? as f64 * 1e3; if i == 0 { tt.0.push(t) } else { tt.1.push(t) } }
                }
            }
            let (r4, r5) = (rd(s4.ptr, nt * lds * 4)?, rd(s5.ptr, nt * lds * 4)?);
            let diff = r4.chunks(4).zip(r5.chunks(4)).filter(|(x, y)| x != y).count();
            if diff > 0 { bad += 1; }
            if timed {
                let (a4, a5) = (med(&mut tt.0), med(&mut tt.1));
                println!("idx score nt {nt} npool {npool:>6} t0 {t0}: score4 {a4:8.1} us, score5 {a5:8.1} us ({:+.1} %), differing floats {diff}", (a5 / a4 - 1.0) * 100.0);
            } else {
                println!("idx score nt {nt} npool {npool:>6} t0 {t0}: differing floats {diff}");
            }
        }
    }
    // ---- (2) + (3) hc mixer kernels
    const D: usize = 2048; const HD: usize = 8192; const LI: usize = 384;
    let mmax = ms.iter().copied().max().unwrap_or(1).max(bench_m);
    let k_pre = h.kernel(&m, "q4b_hc_pre")?;
    let k_pre4w = h.kernel(&m, "q4b_hc_pre4w")?;
    let k_mix4 = h.kernel(&m, "q4b_mix4")?;
    let k_pre1n = h.kernel(&m, "q4b_hc_pre1n")?;
    let k_pre4d = h.kernel(&m, "q4b_hc_pre4d")?;
    let k_pre4o = h.kernel(&m, "q4b_hc_pre4o")?;
    let k_mix4v = h.kernel(&m, "q4b_mix4v")?;
    let fv = |n: usize, s: &mut u64, sc: f32| -> Vec<u8> { (0..n).flat_map(|_| (lcg(s) * sc).to_le_bytes()).collect() };
    let al = |n: usize| h.alloc(n);
    let r0 = al(mmax * HD * 4)?; h.h2d(&r0, &fv(mmax * HD, &mut seed, 2.0))?;
    let rw = al(mmax * HD * 4)?;
    let ya = al(mmax * D * 4)?; h.h2d(&ya, &fv(mmax * D, &mut seed, 1.0))?;
    let yd = al(mmax * 8 * D * 4)?; h.h2d(&yd, &fv(mmax * 8 * D, &mut seed, 1.0))?;
    let ysh = al(mmax * D * 4)?; h.h2d(&ysh, &fv(mmax * D, &mut seed, 1.0))?;
    let lia = al(mmax * LI * 4)?; h.h2d(&lia, &fv(mmax * LI, &mut seed, 3.0))?;
    let lif = al(mmax * LI * 4)?; h.h2d(&lif, &fv(mmax * LI, &mut seed, 3.0))?;
    let nw = al(HD * 4)?; h.h2d(&nw, &(0..HD).flat_map(|_| (1.0 + 0.3 * lcg(&mut seed)).to_le_bytes()).collect::<Vec<u8>>())?;
    let gate1 = al(mmax * HD * 4)?; h.h2d(&gate1, &fv(mmax * HD, &mut seed, 4.0))?;
    let gate2 = al(mmax * HD * 4)?; h.h2d(&gate2, &fv(mmax * HD, &mut seed, 4.0))?;
    let wts = al(mmax * 9 * 4)?;
    h.h2d(&wts, &(0..mmax * 9).flat_map(|_| ((lcg(&mut seed) + 1.0) * 0.25).to_le_bytes()).collect::<Vec<u8>>())?;
    let mut po: Vec<i32> = (0..(mmax * 8) as i32).collect();
    for i in (1..po.len()).rev() { let j = (((lcg(&mut seed) + 1.0) * 0.5 * (i + 1) as f32) as usize).min(i); po.swap(i, j); }
    let pof = al(po.len() * 4)?; h.h2d(&pof, &po.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>())?;
    let scs = al(mmax * 16)?; let xn16 = al(mmax * HD * 2)?; let mf = al(mmax * D * 4)?; let m16 = al(mmax * D * 2)?;
    let eps = crate::prefill::fb(1e-6);
    let nul = null();
    // variant: (defer, olds, mixv); (false, false, false) = the kernels of the model before this pass
    let pre1 = |v: (bool, bool, bool), u: usize| -> Result<()> {
        if v.0 { h.run(&k_pre1n, (u as u32, 4, 1), 256, &mut Args::new().buf(&rw).i32(1).buf(&ya).buf(&lia).buf(&nw).buf(&scs).buf(&xn16).i64(eps)) }
        else { h.run(&k_pre, (u as u32, 4, 1), 256, &mut Args::new().buf(&rw).i32(1).buf(&ya).buf(&yd).buf(&pof).buf(&wts).buf(&ysh).buf(&lia).buf(&nw)
                    .buf(&scs).buf(&xn16).i64(eps)) }
    };
    let pre9 = |v: (bool, bool, bool), u: usize, xn: bool| -> Result<()> {
        let xp = if xn { xn16.ptr } else { nul };
        if v.0 || v.1 {
            let (y1, l1) = if v.0 { (ya.ptr, lia.ptr) } else { (nul, nul) };
            h.run(if v.1 { &k_pre4o } else { &k_pre4d }, (u as u32, 1, 1), 1024, &mut Args::new().buf(&rw).buf(&yd).buf(&pof).buf(&wts).buf(&ysh)
                .buf(&lif).buf(&nw).buf(&scs).ptr(xp).i64(eps).ptr(y1).ptr(l1))
        } else {
            h.run(&k_pre4w, (u as u32, 1, 1), 1024, &mut Args::new().buf(&rw).i32(9).buf(&ya).buf(&yd).buf(&pof).buf(&wts).buf(&ysh).buf(&lif).buf(&nw)
                .buf(&scs).ptr(xp).i64(eps))
        }
    };
    let mix = |v: (bool, bool, bool), u: usize, gate: &crate::hip::DevBuf, pending: bool| -> Result<()> {
        if v.0 || v.2 {
            let (y1, l1) = if v.0 && pending { (ya.ptr, lia.ptr) } else { (nul, nul) };
            h.run(&k_mix4v, (u as u32, 1, 1), 256, &mut Args::new().buf(&rw).buf(&scs).buf(&nw).buf(gate).buf(&mf).buf(&m16).ptr(y1).ptr(l1))
        } else {
            h.run(&k_mix4, (u as u32, 1, 1), 256, &mut Args::new().buf(&rw).buf(&scs).buf(&nw).buf(gate).buf(&mf).buf(&m16))
        }
    };
    let snap = |u: usize, r: bool| -> Result<Vec<Vec<u8>>> {
        h.sync()?;
        let mut v = vec![rd(scs.ptr, u * 16)?, rd(xn16.ptr, u * HD * 2)?, rd(mf.ptr, u * D * 4)?, rd(m16.ptr, u * D * 2)?];
        if r { v.push(rd(rw.ptr, u * HD * 4)?); }
        Ok(v)
    };
    let seq = |v: (bool, bool, bool), u: usize, xn: bool| -> Result<Vec<Vec<u8>>> {
        h.d2d(&rw, &r0, u * HD * 4)?;
        for b in [&scs, &xn16, &mf, &m16] { h.memset(b, 0)?; }
        pre1(v, u)?; mix(v, u, &gate1, true)?;
        let mut out = snap(u, false)?;
        pre9(v, u, xn)?;
        if xn { mix(v, u, &gate2, false)?; }
        out.extend(snap(u, true)?);
        Ok(out)
    };
    let names = ["scs1", "xn16_1", "mf1", "m16_1", "scs2", "xn16_2", "mf2", "m16_2", "R2"];
    let variants = [(false, false, true), (false, true, false), (false, true, true), (true, false, true), (true, true, true)];
    let mut checked = 0usize;
    for &u in &ms {
        for xn in [true, false] {
            let o = seq((false, false, false), u, xn)?;
            for &v in &variants {
                let n = seq(v, u, xn)?;
                for (i, nm) in names.iter().enumerate() {
                    checked += 1;
                    if o[i] != n[i] {
                        bad += 1;
                        let nd = o[i].iter().zip(&n[i]).filter(|(x, y)| x != y).count();
                        println!("MISMATCH M {u} xn16 {xn} defer {} olds {} mix4v {}: {nm} ({nd} differing bytes)", v.0, v.1, v.2);
                    }
                }
            }
        }
    }
    println!("pfx-test hc: {} M values x 2 x {} variants, {checked} buffers compared, {bad} differing", ms.len(), variants.len());
    // timings at bench_m
    let u = bench_m;
    let time = |f: &dyn Fn() -> Result<()>, restore: bool| -> Result<f64> {
        let mut v = vec![];
        for _ in 0..reps + 2 {
            if restore { h.d2d(&rw, &r0, u * HD * 4)?; }
            h.record(&e0)?; f()?; h.record(&e1)?; h.sync()?;
            v.push(h.elapsed(&e0, &e1)? as f64 * 1e3);
        }
        v.drain(..2);
        Ok(med(&mut v))
    };
    let mb = |b: f64, t: f64| b / t * 1e-3;   // bytes / us -> GB/s
    let fu = u as f64;
    let rows: [(&str, Box<dyn Fn() -> Result<()> + '_>, bool, f64); 9] = [
        ("hc_pre mode 1 (q4b_hc_pre)", Box::new(|| pre1((false, false, false), u)), true, fu * (2.0 * 32768.0 + 8192.0 + 16384.0)),
        ("hc_pre mode 1, no R store (q4b_hc_pre1n)", Box::new(|| pre1((true, false, false), u)), true, fu * (32768.0 + 8192.0 + 16384.0)),
        ("mix (q4b_mix4)", Box::new(|| mix((false, false, false), u, &gate1, false)), false, fu * (2.0 * 32768.0 + 8192.0 + 4096.0)),
        ("mix, 16-byte (q4b_mix4v)", Box::new(|| mix((false, false, true), u, &gate1, false)), false, fu * (2.0 * 32768.0 + 8192.0 + 4096.0)),
        ("mix, 16-byte + pending add (q4b_mix4v)", Box::new(|| mix((true, false, true), u, &gate1, true)), false, fu * (2.0 * 32768.0 + 3.0 * 4096.0)),
        ("hc_pre mode 9 (q4b_hc_pre4w)", Box::new(|| pre9((false, false, false), u, true)), true, fu * (2.0 * 32768.0 + 9.0 * 8192.0 + 16384.0)),
        ("hc_pre mode 9 + pending (q4b_hc_pre4d)", Box::new(|| pre9((true, false, true), u, true)), true, fu * (2.0 * 32768.0 + 10.0 * 8192.0 + 16384.0)),
        ("hc_pre mode 9, o in LDS (q4b_hc_pre4o)", Box::new(|| pre9((false, true, false), u, true)), true, fu * (2.0 * 32768.0 + 9.0 * 8192.0 + 16384.0)),
        ("hc_pre mode 9, o in LDS + pending (q4b_hc_pre4o)", Box::new(|| pre9((true, true, true), u, true)), true, fu * (2.0 * 32768.0 + 10.0 * 8192.0 + 16384.0)),
    ];
    for (nm, f, restore, bytes) in rows.iter() {
        let t = time(f.as_ref(), *restore)?;
        println!("pfx-bench M {u}: {nm:<48} {t:8.1} us  ({:.0} GB/s on {:.0} MB)", mb(*bytes, t), bytes / 1e6);
    }
    println!("pfx-bench: old FFN + attn mixer elementwise = pre1 + mix + pre9 + mix; new = pre1n + mix4v(pending) + pre4o(pending) + mix4v");
    // ---- (4) GDN prefill preparation: gdn_pre_b (prefill.hsaco) vs q4b_gdn_pre8 (q4.hsaco)
    {
        let mp = h.load_module(&std::fs::read(opt(a, "--hsaco-pf").unwrap_or("kernels/prefill.hsaco"))?)?;
        let kold = h.kernel(&mp, "gdn_pre_b")?;
        let knew = h.kernel(&m, "q4b_gdn_pre8")?;
        let tmax = ms.iter().copied().max().unwrap_or(1).max(bench_m);
        let ld = 12288usize;
        let qkvz = al(tmax * ld * 4)?; h.h2d(&qkvz, &fv(tmax * ld, &mut seed, 1.5))?;
        let ring = al(8 * 8192 * 4)?; h.h2d(&ring, &fv(8 * 8192, &mut seed, 1.5))?;
        let convw = al(8192 * 16)?; h.h2d(&convw, &fv(8192 * 4, &mut seed, 0.7))?;
        let ab = al(tmax * 128 * 4)?; h.h2d(&ab, &fv(tmax * 128, &mut seed, 4.0))?;
        let dtb = al(32 * 4)?; h.h2d(&dtb, &fv(32, &mut seed, 2.0))?;
        let ssa = al(32 * 4)?; h.h2d(&ssa, &(0..32).flat_map(|_| (-0.1 - 4.0 * (lcg(&mut seed) + 1.0)).to_le_bytes()).collect::<Vec<u8>>())?;
        let posb = al(4)?;
        let outs: Vec<(usize, Vec<crate::hip::DevBuf>)> = [0usize, 1].iter().map(|_| -> Result<(usize, Vec<crate::hip::DevBuf>)> {
            Ok((0, vec![al(tmax * 2048 * 4)?, al(tmax * 2048 * 4)?, al(tmax * 16 * 4)?, al(tmax * 4096 * 4)?, al(tmax * 32 * 4)?, al(tmax * 32 * 4)?]))
        }).collect::<Result<_>>()?;
        let run = |new: bool, t: usize| -> Result<()> {
            let o = &outs[new as usize].1;
            let ga = Args::new().buf(&qkvz).i32(ld as i32).buf(&ring).buf(&convw).buf(&posb).buf(&ab).i32(128).buf(&dtb).buf(&ssa)
                .buf(&o[0]).buf(&o[1]).buf(&o[2]).buf(&o[3]).buf(&o[4]).buf(&o[5]).i64(eps);
            if new { h.run(&knew, (t.div_ceil(8) as u32, 1, 1), 1024, &mut ga.i32(t as i32)) } else { h.run(&kold, (t as u32, 1, 1), 640, &mut { ga }) }
        };
        let gnames = ["qn", "kn", "kq", "v", "eg", "beta"];
        let gsz = |t: usize| [t * 2048 * 4, t * 2048 * 4, t * 16 * 4, t * 4096 * 4, t * 32 * 4, t * 32 * 4];
        let mut gchk = 0usize;
        for &pos0 in &[0i32, 1001] {
            h.h2d(&posb, &pos0.to_le_bytes())?;
            for &t in ms.iter().chain([3usize, 5, 9, 15].iter()) {
                for o in &outs { for b in &o.1 { h.memset(b, 0)?; } }
                run(false, t)?; run(true, t)?; h.sync()?;
                for (i, nm) in gnames.iter().enumerate() {
                    gchk += 1;
                    let (x, y) = (rd(outs[0].1[i].ptr, gsz(t)[i])?, rd(outs[1].1[i].ptr, gsz(t)[i])?);
                    if x != y { bad += 1; println!("MISMATCH gdn_pre T {t} pos0 {pos0}: {nm} ({} differing bytes)", x.iter().zip(&y).filter(|(p, q)| p != q).count()); }
                }
            }
        }
        println!("pfx-test gdn_pre: {gchk} buffers compared");
        let t = bench_m;
        for new in [false, true] {
            let tm = time(&|| run(new, t), false)?;
            let bytes = (t * (8192 + 2048 + 2048 + 4096) * 4) as f64;
            println!("pfx-bench T {t}: {:<48} {tm:8.1} us  ({:.0} GB/s on {:.0} MB unique)", if new { "q4b_gdn_pre8" } else { "gdn_pre_b" }, mb(bytes, tm), bytes / 1e6);
        }
    }
    if bad > 0 { bail!("pfx-test: {bad} comparisons differ"); }
    println!("pfx-test: ALL BIT-IDENTICAL");
    Ok(())
}
// ================================================================ end of the prefill non-GEMM block (2026-12-14)
// ================================================================ prefill numerics block (2026-12-14): XTX_Q4_Q8I8 / XTX_Q4_F16EPI tests

/// wmma-rate [--iters 4096] [--wg 1536]: issue rate of v_wmma_f32_16x16x16_f16, v_wmma_i32_16x16x16_iu8 and v_wmma_i32_16x16x16_iu4
/// (wave32, 8 independent chains per wave, register operands, 256-thread workgroups). Prints T(FL)OP/s per type: on gfx1100
/// the int8 GEMM path (XTX_Q4_Q8I8) can only beat the f16 one by its smaller loads / LDS traffic unless iu8 runs faster than f16.
pub fn wmma_rate(a: &[String]) -> Result<()> {
    let iters: usize = opt(a, "--iters").map(|v| v.parse().unwrap()).unwrap_or(4096);
    let wg: usize = opt(a, "--wg").map(|v| v.parse().unwrap()).unwrap_or(1536);
    let h = Hip::new()?;
    let pk = PK::load(&h)?;
    let mut seed = 3u64;
    let inb: Vec<u8> = (0..32).flat_map(|_| ((lcg(&mut seed) * 1e9) as i32 as u32 & 0x3C003C00 | 0x01010101).to_le_bytes()).collect();
    let din = h.alloc(128)?; h.h2d(&din, &inb)?;
    let dout = h.alloc(256 * 4)?;
    let (e0, e1) = (h.event()?, h.event()?);
    for (i, nm) in ["f16 (v_wmma_f32_16x16x16_f16)", "iu8 (v_wmma_i32_16x16x16_iu8)", "iu4 (v_wmma_i32_16x16x16_iu4)"].iter().enumerate() {
        let k = &pk.wmma_rate[i];
        let run = || h.run(k, (wg as u32, 1, 1), 256, &mut Args::new().buf(&din).i32(iters as i32).buf(&dout));
        run()?; h.sync()?;
        let mut best = f64::MAX;
        for _ in 0..5 { h.record(&e0)?; run()?; h.record(&e1)?; h.sync()?; best = best.min(h.elapsed(&e0, &e1)? as f64); }
        let ops = (wg * 8) as f64 * iters as f64 * 8.0 * 16.0 * 16.0 * 16.0 * 2.0;
        println!("wmma-rate {nm}: {best:.3} ms, {:.1} T(FL)OP/s ({} waves x {iters} x 8 WMMA)", ops / best / 1e9, wg * 8);
    }
    Ok(())
}

/// q8i8-bench <gguf> <Q8_0 tensor> [--m 2048] [--reps 5] [--bm 64,128] [--xdist normal|uniform|outlier] [--ref-rows 16]:
/// XTX_Q4_Q8I8 microbenchmark: the default f16 GEMM (PK::gemm, the kernel the engine runs) against q8x_quant + gemm_q8_0_m*_i8 on
/// the same weights (rows padded with zero to a multiple of 128) and inputs; times (best of reps x 5) and the error of the int8
/// result against the f16 kernel (max |d|, rms(d) / rms(y)) and of both against an f64 host reference on --ref-rows sampled rows
/// (x before its f16 rounding, w = d * q exactly). --xdist outlier: normal with 1 % of the channels x 20 (LLM-like activations).
pub fn q8i8_bench(a: &[String], path: &str, name: &str) -> Result<()> {
    let g = Gguf::open(path)?;
    let t = g.tensor(name)?;
    if t.qtype != QType::Q8_0 { bail!("q8i8-bench: {name} is {:?}, not Q8_0", t.qtype); }
    let k = t.dims[0] as usize; let n = t.dims[1] as usize;
    if t.dims.len() > 2 && t.dims[2] > 1 { bail!("q8i8-bench: 2-D tensors only"); }
    let np = n.div_ceil(128) * 128;
    let m: usize = opt(a, "--m").map(|v| v.parse().unwrap()).unwrap_or(2048);
    let reps: usize = opt(a, "--reps").map(|v| v.parse().unwrap()).unwrap_or(5);
    let refr: usize = opt(a, "--ref-rows").map(|v| v.parse().unwrap()).unwrap_or(16).min(m);
    let dist = opt(a, "--xdist").unwrap_or("normal");
    let bms: Vec<u32> = match opt(a, "--bm") { Some(v) => v.split(',').map(|s| s.parse().unwrap()).collect(), None => vec![64, 128] };
    let h = Hip::new()?;
    let pk = PK::load(&h)?;
    let rb = (k / 32) * 34;
    let wbytes = g.bytes(t);
    let mut wpad = wbytes[..n * rb].to_vec(); wpad.resize(np * rb, 0);
    let w = h.alloc(wpad.len())?; h.h2d(&w, &wpad)?;
    let mut seed = 11u64;
    let gauss = |s: &mut u64| -> f32 { let u1 = (lcg(s) * 0.5 + 0.5).max(1e-7); let u2 = lcg(s) * 0.5 + 0.5; (-2.0 * u1.ln()).sqrt() * (6.2831853 * u2).cos() };
    let hot: Vec<bool> = (0..k).map(|c| (c * 2654435761usize) % 100 == 7).collect();
    let xs: Vec<f32> = (0..m * k).map(|i| match dist {
        "uniform" => lcg(&mut seed),
        "outlier" => gauss(&mut seed) * if hot[i % k] { 20.0 } else { 1.0 },
        _ => gauss(&mut seed),
    }).collect();
    let x = h.alloc(m * k * 2)?; h.h2d(&x, &f16_bytes(&xs))?;
    let xq = h.alloc(m * k)?; let xd = h.alloc(m * k / 32 * 4)?;
    let (y16, y8) = (h.alloc(m * np * 4)?, h.alloc(m * np * 4)?);
    let (e0, e1) = (h.event()?, h.event()?);
    let time = |f: &mut dyn FnMut() -> Result<()>| -> Result<f64> {
        for _ in 0..3 { f()?; }
        let mut best = f64::MAX;
        for _ in 0..reps { h.record(&e0)?; for _ in 0..5 { f()?; } h.record(&e1)?; h.sync()?; best = best.min(h.elapsed(&e0, &e1)? as f64 / 5.0); }
        Ok(best)
    };
    let rdf = |b: &crate::hip::DevBuf| -> Result<Vec<f32>> { h.sync()?; let mut v = vec![0u8; m * np * 4]; h.d2h(&mut v, b)?; Ok(v.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()) };
    // f64 reference on sampled rows
    let rows: Vec<usize> = (0..refr).map(|i| i * m / refr.max(1)).collect();
    let wf: Vec<f32> = {
        let mut o = vec![0f32; n * k];
        for r in 0..n { for b in 0..k / 32 {
            let blk = &wbytes[r * rb + b * 34..r * rb + b * 34 + 34];
            let d = crate::qwen4::f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
            for j in 0..32 { o[r * k + b * 32 + j] = d * (blk[2 + j] as i8) as f32; }
        } }
        o
    };
    let yref: Vec<f64> = rows.iter().flat_map(|&r| { let xr = &xs[r * k..(r + 1) * k]; let wf = &wf; (0..n).map(move |c| (0..k).map(|i| wf[c * k + i] as f64 * xr[i] as f64).sum::<f64>()) }).collect();
    let rel_ref = |y: &[f32]| -> (f64, f64) {
        let (mut se, mut sr, mut mx) = (0f64, 0f64, 0f64);
        for (ri, &r) in rows.iter().enumerate() { for c in 0..n { let e = y[r * np + c] as f64 - yref[ri * n + c]; se += e * e; sr += yref[ri * n + c].powi(2); mx = mx.max(e.abs()); } }
        ((se / sr.max(1e-30)).sqrt(), mx)
    };
    println!("q8i8-bench {name} Q8_0 K={k} N={n} (padded {np}) M={m} x={dist}");
    let tq = time(&mut || pk.q8x_quant(&h, x.ptr, k, k, m, xq.ptr, xd.ptr))?;
    println!("  q8x_quant: {tq:.3} ms ({:.0} GB/s on {:.1} MB)", (m * k * 2 + m * k + m * k / 8) as f64 / tq / 1e6, (m * k * 2 + m * k + m * k / 8) as f64 / 1e6);
    for bm in bms {
        let flops = 2.0 * m as f64 * k as f64 * np as f64;
        let tf = time(&mut || pk.gemm(&h, QType::Q8_0, w.ptr, 0, k, np, x.ptr, k, null(), y16.ptr, np, m, null(), null(), 0, bm))?;
        let ti = time(&mut || pk.gemm_i8(&h, w.ptr, k, np, xq.ptr, xd.ptr, y8.ptr, np, m, bm, false))?;
        let (yf, yi) = (rdf(&y16)?, rdf(&y8)?);
        let (mut md, mut sd, mut sy) = (0f64, 0f64, 0f64);
        for r in 0..m { for c in 0..n { let (p, q) = (yf[r * np + c] as f64, yi[r * np + c] as f64); md = md.max((p - q).abs()); sd += (p - q).powi(2); sy += p * p; } }
        let (ef, mf) = rel_ref(&yf); let (ei, mi) = rel_ref(&yi);
        println!("  bm={bm}: f16 {tf:.3} ms ({:.1} TFLOP/s) | i8 {ti:.3} ms ({:.1} TFLOP/s), i8 + quant {:.3} ms: {:+.1} % (GEMM only {:+.1} %)",
                 flops / tf / 1e9, flops / ti / 1e9, ti + tq, 100.0 * (ti + tq - tf) / tf, 100.0 * (ti - tf) / tf);
        println!("         i8 vs f16 kernel: max |d| {md:.3e}, rms(d)/rms(y) {:.3e} | vs f64 ref ({} rows): f16 rel {ef:.3e} (max {mf:.3e}), i8 rel {ei:.3e} (max {mi:.3e})",
                 (sd / sy.max(1e-30)).sqrt(), rows.len());
    }
    Ok(())
}

/// f16epi-test [--m 2048] [--reps 20] [--hsaco kernels/q4.hsaco] [--gguf G --tensors t1,t2,..]: XTX_Q4_F16EPI.
/// (1) every f16-reading consumer copy against the kernel it replaces, fed with the same values (the old kernel gets the f16 values
/// widened to f32): outputs must be BIT-IDENTICAL (so the only numerical change of the switch is the one f16 rounding of the stored
/// GEMM output); median times old / new at --m (the DRAM saving). q4b_mix4 / q4b_hc_pre4w (mode 9) / q4b_gdn_out (q4.hsaco),
/// gdn_pre_b / gdn_ring_b (prefill.hsaco). (2) with --gguf: for each tensor (2-D, or expert 0 of a 3-D one) the default GEMM
/// (PK::gemm) against its f16-output kernel (gemm_*_fd_pl1_h): y16 must equal f16(y32) bit for bit; times.
pub fn f16epi_test(a: &[String]) -> Result<()> {
    use std::ffi::c_void;
    let m: usize = opt(a, "--m").map(|v| v.parse()).transpose()?.unwrap_or(2048);
    let reps: usize = opt(a, "--reps").map(|v| v.parse()).transpose()?.unwrap_or(20);
    let h = Hip::new()?;
    let pk = PK::load(&h)?;
    let q4m = h.load_module(&std::fs::read(opt(a, "--hsaco").unwrap_or("kernels/q4.hsaco"))?)?;
    let (e0, e1) = (h.event()?, h.event()?);
    let rd = |p: *mut c_void, n: usize| -> Result<Vec<u8>> { h.sync()?; let mut v = vec![0u8; n]; h.d2h_ptr(&mut v, p)?; Ok(v) };
    let time = |f: &dyn Fn() -> Result<()>| -> Result<f64> {
        f()?; h.sync()?;
        let mut v = vec![];
        for _ in 0..reps { h.record(&e0)?; f()?; h.record(&e1)?; h.event_sync(&e1)?; v.push(h.elapsed(&e0, &e1)? as f64 * 1e3); }
        v.sort_by(|x, y| x.partial_cmp(y).unwrap()); Ok(v[v.len() / 2])
    };
    let mut seed = 5u64;
    // f16 values (as f16 bytes and as the same values in f32 bytes)
    let hv = |n: usize, s: &mut u64, sc: f32| -> (Vec<u8>, Vec<u8>) {
        let h16: Vec<u16> = (0..n).map(|_| f32_to_f16(lcg(s) * sc)).collect();
        (h16.iter().flat_map(|v| v.to_le_bytes()).collect(), h16.iter().flat_map(|v| crate::qwen4::f16_to_f32(*v).to_le_bytes()).collect())
    };
    let fv = |n: usize, s: &mut u64, sc: f32| -> Vec<u8> { (0..n).flat_map(|_| (lcg(s) * sc).to_le_bytes()).collect() };
    let up = |b: &[u8]| -> Result<crate::hip::DevBuf> { let d = h.alloc(b.len().max(4))?; h.h2d(&d, b)?; Ok(d) };
    let mut bad = 0usize;
    let mut report = |nm: &str, same: bool, t0: f64, t1: f64| {
        if !same { bad += 1; }
        println!("f16epi {nm:<34} {}  old {t0:8.1} us  new {t1:8.1} us  ({:+.1} %)", if same { "bit-identical" } else { "DIFFER" }, (t1 / t0 - 1.0) * 100.0);
    };
    const D: usize = 2048; const HD: usize = 8192;
    // ---- hc mix: gate f32 vs f16
    {
        let (k0, k1) = (h.kernel(&q4m, "q4b_mix4")?, &pk.mix4_h);
        let r = up(&fv(m * HD, &mut seed, 2.0))?; let scs = up(&fv(m * 4, &mut seed, 1.0))?; let nw = up(&fv(HD, &mut seed, 1.5))?;
        let (g16, g32) = hv(m * HD, &mut seed, 6.0); let (g16, g32) = (up(&g16)?, up(&g32)?);
        let outs: Vec<(crate::hip::DevBuf, crate::hip::DevBuf)> = (0..2).map(|_| Ok((h.alloc(m * D * 4)?, h.alloc(m * D * 2)?))).collect::<Result<_>>()?;
        let run = |i: usize| -> Result<()> { h.run(if i == 0 { &k0 } else { k1 }, (m as u32, 1, 1), 256, &mut Args::new().buf(&r).buf(&scs).buf(&nw)
            .buf(if i == 0 { &g32 } else { &g16 }).buf(&outs[i].0).buf(&outs[i].1)) };
        let (t0, t1) = (time(&|| run(0))?, time(&|| run(1))?);
        let same = rd(outs[0].0.ptr, m * D * 4)? == rd(outs[1].0.ptr, m * D * 4)? && rd(outs[0].1.ptr, m * D * 2)? == rd(outs[1].1.ptr, m * D * 2)?;
        report("hc mix (q4b_mix4 / _h)", same, t0, t1);
    }
    // ---- mode-9 hc_pre: yd / ysh f32 vs f16
    {
        let (k0, k1) = (h.kernel(&q4m, "q4b_hc_pre4w")?, &pk.hc_pre4w_h);
        let r0 = fv(m * HD, &mut seed, 2.0);
        let rr: Vec<crate::hip::DevBuf> = (0..2).map(|_| h.alloc(m * HD * 4)).collect::<Result<_>>()?;
        let (yd16, yd32) = hv(m * 8 * D, &mut seed, 3.0); let (yd16, yd32) = (up(&yd16)?, up(&yd32)?);
        let (ys16, ys32) = hv(m * D, &mut seed, 3.0); let (ys16, ys32) = (up(&ys16)?, up(&ys32)?);
        // pos_of: a permutation of the m * 8 rows (scattered, as the expert-grouped order)
        let mut perm: Vec<i32> = (0..(m * 8) as i32).collect();
        for i in (1..perm.len()).rev() { let j = ((lcg(&mut seed) * 0.5 + 0.5) * (i + 1) as f32) as usize % (i + 1); perm.swap(i, j); }
        let pos_of = up(&perm.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>())?;
        let wts = up(&fv(m * 9, &mut seed, 0.3))?; let li = up(&fv(m * 384, &mut seed, 2.0))?; let nw = up(&fv(HD, &mut seed, 1.5))?;
        let outs: Vec<(crate::hip::DevBuf, crate::hip::DevBuf)> = (0..2).map(|_| Ok((h.alloc(m * 16)?, h.alloc(m * HD * 2)?))).collect::<Result<_>>()?;
        let run = |i: usize| -> Result<()> {
            h.h2d(&rr[i], &r0)?;
            h.run(if i == 0 { &k0 } else { k1 }, (m as u32, 1, 1), 1024, &mut Args::new().buf(&rr[i]).i32(9).ptr(crate::prefill::null())
                .buf(if i == 0 { &yd32 } else { &yd16 }).buf(&pos_of).buf(&wts).buf(if i == 0 { &ys32 } else { &ys16 }).buf(&li).buf(&nw)
                .buf(&outs[i].0).buf(&outs[i].1).i64(crate::prefill::fb(1e-6)))
        };
        run(0)?; run(1)?;
        let same = rd(rr[0].ptr, m * HD * 4)? == rd(rr[1].ptr, m * HD * 4)? && rd(outs[0].0.ptr, m * 16)? == rd(outs[1].0.ptr, m * 16)?
            && rd(outs[0].1.ptr, m * HD * 2)? == rd(outs[1].1.ptr, m * HD * 2)?;
        // timing without the h2d of R (R grows by the add each launch; fine for timing)
        let runk = |i: usize| -> Result<()> { h.run(if i == 0 { &k0 } else { k1 }, (m as u32, 1, 1), 1024, &mut Args::new().buf(&rr[i]).i32(9).ptr(crate::prefill::null())
                .buf(if i == 0 { &yd32 } else { &yd16 }).buf(&pos_of).buf(&wts).buf(if i == 0 { &ys32 } else { &ys16 }).buf(&li).buf(&nw)
                .buf(&outs[i].0).buf(&outs[i].1).i64(crate::prefill::fb(1e-6))) };
        let (t0, t1) = (time(&|| runk(0))?, time(&|| runk(1))?);
        report("hc_pre mode 9 (q4b_hc_pre4w / _h)", same, t0, t1);
    }
    // ---- GDN: gdn_pre_b / gdn_ring_b (prefill.hsaco) and q4b_gdn_out (q4.hsaco) over an f32 vs f16 qkvz
    {
        let ld = 12288usize;
        let (q16, q32) = hv(m * ld, &mut seed, 1.5); let (q16, q32) = (up(&q16)?, up(&q32)?);
        let ring0 = fv(8 * 8192, &mut seed, 1.5);
        let rings: Vec<crate::hip::DevBuf> = (0..2).map(|_| h.alloc(8 * 8192 * 4)).collect::<Result<_>>()?;
        let convw = up(&fv(8192 * 4, &mut seed, 0.7))?; let ab = up(&fv(m * 128, &mut seed, 4.0))?; let dtb = up(&fv(32, &mut seed, 2.0))?;
        let ssa = up(&(0..32).flat_map(|_| (-0.1 - 4.0 * (lcg(&mut seed) + 1.0)).to_le_bytes()).collect::<Vec<u8>>())?;
        let posb = up(&1001i32.to_le_bytes())?;
        let sizes = [m * 2048 * 4, m * 2048 * 4, m * 16 * 4, m * 4096 * 4, m * 32 * 4, m * 32 * 4];
        let outs: Vec<Vec<crate::hip::DevBuf>> = (0..2).map(|_| sizes.iter().map(|&n| h.alloc(n)).collect::<Result<Vec<_>>>()).collect::<Result<_>>()?;
        for r in &rings { h.h2d(r, &ring0)?; }
        let pre = |i: usize| -> Result<()> {
            let o = &outs[i];
            h.run(if i == 0 { &pk.gpre } else { &pk.gpre_h }, (m as u32, 1, 1), 640, &mut Args::new().buf(if i == 0 { &q32 } else { &q16 }).i32(ld as i32)
                .buf(&rings[i]).buf(&convw).buf(&posb).buf(&ab).i32(128).buf(&dtb).buf(&ssa).buf(&o[0]).buf(&o[1]).buf(&o[2]).buf(&o[3]).buf(&o[4]).buf(&o[5])
                .i64(crate::prefill::fb(1e-6)))
        };
        let ring = |i: usize| -> Result<()> { h.run(if i == 0 { &pk.ring } else { &pk.ring_h }, (32, 1, 1), 256, &mut Args::new().buf(if i == 0 { &q32 } else { &q16 })
            .i32(ld as i32).buf(&rings[i]).buf(&posb).i32(m as i32)) };
        pre(0)?; pre(1)?;
        let mut same = true;
        for (j, &n) in sizes.iter().enumerate() { same &= rd(outs[0][j].ptr, n)? == rd(outs[1][j].ptr, n)?; }
        let (t0, t1) = (time(&|| pre(0))?, time(&|| pre(1))?);
        report("gdn_pre (gdn_pre_b / _h)", same, t0, t1);
        ring(0)?; ring(1)?;
        let same = rd(rings[0].ptr, 8 * 8192 * 4)? == rd(rings[1].ptr, 8 * 8192 * 4)?;
        let (t0, t1) = (time(&|| ring(0))?, time(&|| ring(1))?);
        report("gdn ring (gdn_ring_b / _h)", same, t0, t1);
        let k0 = h.kernel(&q4m, "q4b_gdn_out")?;
        let o = up(&fv(m * 4096, &mut seed, 3.0))?; let nw = up(&fv(128, &mut seed, 1.5))?;
        let go: Vec<crate::hip::DevBuf> = (0..2).map(|_| h.alloc(m * 4096 * 2)).collect::<Result<_>>()?;
        let gout = |i: usize| -> Result<()> { h.run(if i == 0 { &k0 } else { &pk.gdn_out_h }, ((m * 32).div_ceil(8) as u32, 1, 1), 256, &mut Args::new().buf(&o)
            .buf(if i == 0 { &q32 } else { &q16 }).i32(ld as i32).buf(&nw).buf(&go[i]).i64(crate::prefill::fb(1e-6)).i32(m as i32)) };
        gout(0)?; gout(1)?;
        let same = rd(go[0].ptr, m * 4096 * 2)? == rd(go[1].ptr, m * 4096 * 2)?;
        let (t0, t1) = (time(&|| gout(0))?, time(&|| gout(1))?);
        report("gdn out (q4b_gdn_out / _h)", same, t0, t1);
    }
    // ---- (2) GEMM f16 epilogue against f16(f32 epilogue)
    if let (Some(path), Some(names)) = (opt(a, "--gguf"), opt(a, "--tensors")) {
        let g = Gguf::open(path)?;
        for name in names.split(',') {
            let t = g.tensor(name)?;
            let ne = t.dims.get(2).copied().unwrap_or(1) as usize;
            let (k, n) = (t.dims[0] as usize, t.dims[1] as usize);
            let eb = t.n_bytes() as usize / ne;
            let w = up(&g.bytes(t)[..eb])?;
            let x = up(&f16_bytes(&(0..m * k).map(|_| lcg(&mut seed)).collect::<Vec<f32>>()))?;
            let (y32, y16) = (h.alloc(m * n * 4)?, h.alloc(m * n * 2)?);
            for bm in [64u32, 128] {
                if !pk.has_h(Some(t.qtype), bm) { println!("f16epi gemm {name}: no f16-output kernel for {:?} (XTX_Q4_DEQ_FAST / XTX_Q4_GEMM_PIPE not default)", t.qtype); break; }
                let r32 = || pk.gemm(&h, t.qtype, w.ptr, 0, k, n, x.ptr, k, null(), y32.ptr, n, m, null(), null(), 0, bm);
                let r16 = || pk.gemm_h(&h, t.qtype, w.ptr, 0, k, n, x.ptr, k, null(), y16.ptr, n, m, null(), null(), 0, bm);
                r32()?; r16()?;
                let a32 = rd(y32.ptr, m * n * 4)?; let a16 = rd(y16.ptr, m * n * 2)?;
                let want: Vec<u8> = a32.chunks_exact(4).flat_map(|c| f32_to_f16(f32::from_le_bytes(c.try_into().unwrap()).clamp(-65504.0, 65504.0)).to_le_bytes()).collect();
                let (t0, t1) = (time(&r32)?, time(&r16)?);
                report(&format!("gemm {:?} {}x{} K {k} bm {bm}", t.qtype, m, n), want == a16, t0, t1);
            }
        }
    }
    if bad > 0 { bail!("f16epi-test: {bad} comparisons differ"); }
    println!("f16epi-test: all consumer copies bit-identical on f16-representable inputs");
    Ok(())
}

//! Infinity Cache study (2026-12-04, DESIGN.md "Infinity Cache study"): `xtx ic-bench <part>` microbenchmarks.
//!
//! Parts (comma list or "all"): lat (pointer-chase latency vs working set, plain and NT loads), post (latency-bound
//! read of fresh data right after a plain / NT stream), wr (plain vs NT store streams), bw (hot re-read bandwidth vs size),
//! cap (re-read of an S MB buffer after X MB of fresh streamed data: effective capacity / replacement), cyc (cyclic
//! streaming over a working set W: LRU cliff vs gradual decay), raw (read after write), alloc (allocation attributes:
//! streaming GB/s of a big buffer of each kind, hot re-read of a 32 MB buffer of that kind, and whether streaming a
//! big buffer of that kind keeps small default buffers resident), pol (hipStreamSetAttribute access policy window).
//! Options: --kinds default,fine,uncached,contig,managed,vmm,vmm_uc  --big-mb 1024  --nt (alloc: also the
//! non-temporal stream kernel). Timings: captured graph of n steps (3 warm-up launches, best of 5), us per step;
//! pol uses eager launches (stream attributes).
use crate::hip::{Args, DevBuf, Hip, Kernel};
use crate::{flag, opt};
use anyhow::Result;
use std::ffi::c_void;

fn at(b: &DevBuf, off: usize) -> *mut c_void { unsafe { (b.ptr as *mut u8).add(off) as *mut c_void } }

/// best-of-5 time per step (us) of a graph of n steps
fn gus(h: &Hip, n: usize, f: &dyn Fn(usize) -> Result<()>) -> Result<f64> { crate::anom::graph_us_pub(h, n, f) }
/// best-of-5 time per step (us) of n eager steps
fn eus(h: &Hip, n: usize, f: &dyn Fn(usize) -> Result<()>) -> Result<f64> {
    for i in 0..3 { f(i)?; }
    let mut best = f32::MAX;
    for _ in 0..5 { best = best.min(h.timed(|| { for i in 0..n { f(i)?; } Ok(()) })?); }
    Ok(best as f64 * 1e3 / n as f64)
}

struct Ks { rd: Kernel, rdnt: Kernel, wr: Kernel, wrnt: Kernel, chase: Kernel, chasent: Kernel }
struct Ctx<'a> { h: &'a Hip, k: Ks, out: DevBuf }
impl Ctx<'_> {
    fn wgs(bytes: usize) -> u32 { ((bytes / 16 / 256 / 4) as u32).clamp(16, 3072) }
    fn read(&self, p: *mut c_void, bytes: usize) -> Result<()> {
        self.h.run(&self.k.rd, (Self::wgs(bytes), 1, 1), 256, &mut Args::new().ptr(p).i64((bytes / 16) as i64).buf(&self.out))
    }
    fn read_nt(&self, p: *mut c_void, bytes: usize) -> Result<()> {
        self.h.run(&self.k.rdnt, (Self::wgs(bytes), 1, 1), 256, &mut Args::new().ptr(p).i64((bytes / 16) as i64).buf(&self.out))
    }
    fn write_nt(&self, p: *mut c_void, bytes: usize, v: u32) -> Result<()> {
        self.h.run(&self.k.wrnt, (Self::wgs(bytes), 1, 1), 256, &mut Args::new().ptr(p).i64((bytes / 16) as i64).i32(v as i32))
    }
    fn write(&self, p: *mut c_void, bytes: usize, v: u32) -> Result<()> {
        self.h.run(&self.k.wr, (Self::wgs(bytes), 1, 1), 256, &mut Args::new().ptr(p).i64((bytes / 16) as i64).i32(v as i32))
    }
}

pub fn bench(a: &[String]) -> Result<()> {
    let h = Hip::new()?;
    let m = h.load_module(&std::fs::read("kernels/ic.hsaco")?)?;
    let k = Ks { rd: h.kernel(&m, "ic_read")?, rdnt: h.kernel(&m, "ic_read_nt")?, wr: h.kernel(&m, "ic_write")?, wrnt: h.kernel(&m, "ic_write_nt")?, chase: h.kernel(&m, "ic_chase")?, chasent: h.kernel(&m, "ic_chase_nt")? };
    let c = Ctx { h: &h, k, out: h.alloc(64)? };
    let parts = a.get(2).map(|s| s.as_str()).unwrap_or("all");
    let on = |p: &str| parts == "all" || parts.split(',').any(|x| x == p);
    let big_mb: usize = opt(a, "--big-mb").and_then(|v| v.parse().ok()).unwrap_or(1024);
    // fresh-data pool: chunks rotate over 1 GB, so a chunk is never in the 96 MB IC when read again
    let pool = h.alloc(big_mb << 20)?; c.write(pool.ptr, pool.bytes, 7)?;
    let pool_mb = big_mb;
    let fresh = |i: usize, mb: usize| -> Result<()> {
        if mb == 0 { return Ok(()); }
        let n = pool_mb / mb;
        c.read(at(&pool, ((i * 7919) % n) * (mb << 20)), mb << 20)
    };
    println!("ic-bench: parts {parts}; fresh-data pool {pool_mb} MB; PAL_MALL_POLICY={}", std::env::var("PAL_MALL_POLICY").unwrap_or("-".into()));

    if on("lat") {
        // one node per 128-byte line, random cyclic order (xorshift Fisher-Yates); latency = time / hops
        println!("[lat] pointer chase, 1 lane, one node per 128 B line, random cyclic order; ns per dependent load (2nd pass, warm)");
        let buf = h.alloc(256 << 20)?;
        for &mb in &[1usize, 2, 4, 6, 8, 16, 32, 48, 64, 80, 88, 96, 104, 112, 128, 192, 256] {
            let lines = (mb << 20) / 128;
            let mut ord: Vec<u32> = (0..lines as u32).collect();
            let mut s = 0x9e3779b97f4a7c15u64;
            for i in (1..lines).rev() { s ^= s << 13; s ^= s >> 7; s ^= s << 17; ord.swap(i, (s % (i as u64 + 1)) as usize); }
            let mut next = vec![0u32; lines * 32];
            for i in 0..lines { next[ord[i] as usize * 32] = ord[(i + 1) % lines] * 32; }
            let bytes: Vec<u8> = next.iter().flat_map(|x| x.to_le_bytes()).collect();
            h.h2d(&buf, &bytes)?;
            let hops = (lines as i64).max(200_000).min(2_000_000);
            let run = |k: &Kernel, hp: i64| h.run(k, (1, 1, 1), 64, &mut Args::new().buf(&buf).i64(hp).i32(ord[0] as i32 * 32).buf(&c.out));
            run(&c.k.chase, lines as i64)?; h.sync()?;
            let t1 = h.timed(|| run(&c.k.chase, hops))?;
            let t0 = h.timed(|| run(&c.k.chase, 1))?;
            // NT chase: from DRAM (the buffer re-written first so no line is resident), then warm (2nd NT pass)
            c.write(buf.ptr, 256 << 20, 0)?; h.h2d(&buf, &bytes)?; h.sync()?;
            let n1 = h.timed(|| run(&c.k.chasent, hops))?;
            let n2 = h.timed(|| run(&c.k.chasent, hops))?;
            println!("  {mb:4} MB: {:7.1} ns/hop ({hops} hops) | NT loads: 1st pass {:7.1}, 2nd pass {:7.1} ns/hop", (t1 - t0) as f64 * 1e6 / hops as f64,
                     (n1 - t0) as f64 * 1e6 / hops as f64, (n2 - t0) as f64 * 1e6 / hops as f64);
        }
        h.free(buf)?;
    }
    if on("bw") {
        println!("[bw] hot re-read of the same S MB buffer (graph of reads back to back), GB/s; vs fresh 256 MB chunks");
        let b = h.alloc(512 << 20)?; c.write(b.ptr, b.bytes, 1)?;
        for &mb in &[1usize, 2, 4, 8, 16, 32, 48, 64, 80, 96, 112, 128, 192, 256, 512] {
            let t = gus(&h, 32, &|_| c.read(b.ptr, mb << 20))?;
            println!("  {mb:4} MB: {:7.1} GB/s ({t:8.2} us)", (mb << 20) as f64 / t / 1e3);
        }
        let t = gus(&h, 16, &|i| fresh(i, 256))?;
        println!("  fresh 256 MB chunks: {:7.1} GB/s", (256usize << 20) as f64 / t / 1e3);
        h.free(b)?;
    }
    if on("cap") {
        println!("[cap] re-read of an S MB buffer after X MB of fresh streamed data; us per re-read (read alone subtracted) and GB/s; hot = X 0, cold = X 256");
        let b = h.alloc(96 << 20)?; c.write(b.ptr, b.bytes, 2)?;
        for &s in &[2usize, 8, 16, 32, 48, 64, 80] {
            let mut line = format!("  S {s:3} MB:");
            for &x in &[0usize, 8, 16, 32, 48, 64, 80, 96, 128, 256] {
                let both = gus(&h, 24, &|i| { fresh(i, x)?; c.read(b.ptr, s << 20) })?;
                let alone = if x == 0 { 0.0 } else { gus(&h, 24, &|i| fresh(i, x))? };
                let t = both - alone;
                line += &format!(" X{x}:{:.0}", (s << 20) as f64 / t / 1e3);
            }
            println!("{line} GB/s");
        }
        h.free(b)?;
    }
    if on("cyc") {
        println!("[cyc] cyclic streaming over a working set of W MB in 8 MB chunks (steady state), GB/s; LRU = cliff past the capacity, random/adaptive = gradual");
        let b = h.alloc(256 << 20)?; c.write(b.ptr, b.bytes, 3)?;
        for &w in &[32usize, 64, 80, 88, 96, 104, 112, 128, 160, 192, 256] {
            let n = w / 8;
            let t = gus(&h, 4 * n, &|i| c.read(at(&b, (i % n) * (8 << 20)), 8 << 20))?;
            println!("  W {w:4} MB: {:7.1} GB/s", (8usize << 20) as f64 / t / 1e3);
        }
        h.free(b)?;
    }
    if on("raw") {
        println!("[raw] read after write: write S MB (kernel), optionally X MB of fresh reads, then read the S MB; read GB/s (write+X+read - write+X)");
        let b = h.alloc(160 << 20)?; c.write(b.ptr, b.bytes, 4)?;
        for &s in &[2usize, 8, 32, 64, 128] {
            let mut line = format!("  S {s:3} MB: hot-read {:.0}", (s << 20) as f64 / gus(&h, 24, &|_| c.read(b.ptr, s << 20))? / 1e3);
            for &x in &[0usize, 32, 64, 128] {
                let both = gus(&h, 24, &|i| { c.write(b.ptr, s << 20, i as u32)?; fresh(i, x)?; c.read(b.ptr, s << 20) })?;
                let wo = gus(&h, 24, &|i| { c.write(b.ptr, s << 20, i as u32)?; fresh(i, x) })?;
                line += &format!(" | X{x}: read {:.0}", (s << 20) as f64 / (both - wo) / 1e3);
            }
            let wt = gus(&h, 24, &|i| c.write(b.ptr, s << 20, i as u32))?;
            println!("{line} GB/s | write alone {:.0} GB/s", (s << 20) as f64 / wt / 1e3);
        }
        h.free(b)?;
    }
    if on("post") {
        println!("[post] cost of a latency-bound 2 MB read of FRESH data (never resident) right after a 20 MB stream with plain / NT loads: us (step - stream alone); does an allocating stream slow the next misses?");
        let fp = h.alloc(1024 << 20)?; c.write(fp.ptr, fp.bytes, 3)?;
        let big = h.alloc(1024 << 20)?; c.write(big.ptr, big.bytes, 1)?;
        let ch = 20usize << 20; let nch = big.bytes / ch; let nf = fp.bytes / (2 << 20);
        for (ntst, ntrd) in [(false, false), (true, false), (false, true), (true, true)] {
            let st = |i: usize| if ntst { c.read_nt(at(&big, ((i * 7) % nch) * ch), ch) } else { c.read(at(&big, ((i * 7) % nch) * ch), ch) };
            let rd = |i: usize| { let q = at(&fp, ((i * 13) % nf) * (2 << 20)); if ntrd { c.read_nt(q, 2 << 20) } else { c.read(q, 2 << 20) } };
            let both = gus(&h, 96, &|i| { st(i)?; rd(i) })?;
            let alone = gus(&h, 96, &|i| st(i))?;
            let solo = gus(&h, 96, &|i| { rd(i) })?;
            println!("  stream {} + fresh 2 MB {}: 2 MB read {:6.2} us in the stream, {:6.2} us alone (back-to-back fresh reads)",
                     if ntst { "NT   " } else { "plain" }, if ntrd { "NT   " } else { "plain" }, both - alone, solo);
        }
        h.free(fp)?; h.free(big)?;
    }
    if on("l2") {
        println!("[l2] small hot data after a 20 MB stream (plain vs NT loads): re-read of S (one grid-strided read, us) and a 1-lane pointer chase over S (ns/hop)");
        println!("     (S <= 6 MB fits the L2; does the stream evict it from the L2 / the IC?)");
        let big = h.alloc(1024 << 20)?; c.write(big.ptr, big.bytes, 1)?;
        let sm = h.alloc(8 << 20)?;
        let ch = 20usize << 20; let nch = big.bytes / ch;
        for &kb in &[64usize, 512, 2048, 4096, 8192] {
            let sz = kb << 10;
            let lines = sz / 128;
            let mut ord: Vec<u32> = (0..lines as u32).collect();
            let mut s = 0x2545f4914f6cdd1du64;
            for i in (1..lines).rev() { s ^= s << 13; s ^= s >> 7; s ^= s << 17; ord.swap(i, (s % (i as u64 + 1)) as usize); }
            let mut next = vec![0u32; lines * 32];
            for i in 0..lines { next[ord[i] as usize * 32] = ord[(i + 1) % lines] * 32; }
            let bytes: Vec<u8> = next.iter().flat_map(|x| x.to_le_bytes()).collect();
            h.h2d_at(&sm, 0, &bytes)?;
            let hops = 2048i64;
            let ch_ = |_: usize| h.run(&c.k.chase, (1, 1, 1), 64, &mut Args::new().buf(&sm).i64(hops).i32(ord[0] as i32 * 32).buf(&c.out));
            let hot_r = gus(&h, 48, &|_| c.read(sm.ptr, sz))?;
            let hot_c = gus(&h, 48, &|i| ch_(i))?;
            let mut line = format!("  S {kb:5} KB: hot read {hot_r:6.2} us, chase {:6.1} ns |", hot_c * 1e3 / hops as f64);
            for nt in [false, true] {
                let st = |i: usize| if nt { c.read_nt(at(&big, ((i * 7) % nch) * ch), ch) } else { c.read(at(&big, ((i * 7) % nch) * ch), ch) };
                let alone = gus(&h, 48, &|i| st(i))?;
                let r = gus(&h, 48, &|i| { st(i)?; c.read(sm.ptr, sz) })? - alone;
                let cc = gus(&h, 48, &|i| { st(i)?; ch_(i) })? - alone;
                line += &format!(" after {} stream: read {r:6.2} us, chase {:6.1} ns |", if nt { "NT   " } else { "plain" }, cc * 1e3 / hops as f64);
            }
            println!("{line}");
        }
        h.free(sm)?; h.free(big)?;
    }
    if on("wr") {
        println!("[wr] write streams: 80 MB written per step (4 x 20 MB chunks of a 1 GB buffer) with plain / non-temporal stores, then a re-read of default small buffers (GB/s; hot ~ IC hit)");
        println!("     and read-after-write of 32 MB written with plain / NT stores (read GB/s right after the write)");
        let big = h.alloc(1024 << 20)?; c.write(big.ptr, big.bytes, 1)?;
        let smalls: Vec<(usize, usize, DevBuf)> = [(4usize, 8usize), (1, 55)].iter()
            .map(|&(n, s)| { let b = h.alloc(n * (s << 20))?; c.write(b.ptr, b.bytes, 5)?; Ok((n, s, b)) }).collect::<Result<_>>()?;
        let ch = 20usize << 20; let nch = big.bytes / ch;
        for ntw in [false, true] {
            let st = |i: usize| -> Result<()> { for j in 0..4 { let q = at(&big, (((i * 4 + j) * 7) % nch) * ch); if ntw { c.write_nt(q, ch, i as u32)? } else { c.write(q, ch, i as u32)? } } Ok(()) };
            let ts = gus(&h, 24, &|i| st(i))?;
            let mut line = format!("  {} stores: write {:6.1} GB/s, keep:", if ntw { "NT   " } else { "plain" }, (4 * ch) as f64 / ts / 1e3);
            for (n, s, b) in &smalls {
                let sb = s << 20;
                let both = gus(&h, 48, &|i| { st(i)?; c.read(at(b, (i % n) * sb), sb) })?;
                line += &format!(" {n}x{s} {:.0}", sb as f64 / (both - ts) / 1e3);
            }
            let w32 = gus(&h, 24, &|i| if ntw { c.write_nt(big.ptr, 32 << 20, i as u32) } else { c.write(big.ptr, 32 << 20, i as u32) })?;
            let wr = gus(&h, 24, &|i| { if ntw { c.write_nt(big.ptr, 32 << 20, i as u32)? } else { c.write(big.ptr, 32 << 20, i as u32)? } c.read(big.ptr, 32 << 20) })?;
            println!("{line} GB/s | RAW 32 MB: read {:.0} GB/s", (32usize << 20) as f64 / (wr - w32) / 1e3);
        }
        for (_, _, b) in smalls { h.free(b)?; }
        h.free(big)?;
    }
    if on("alloc") {
        let kinds: Vec<String> = opt(a, "--kinds").unwrap_or("default,fine,uncached,contig,managed,vmm,vmm_uc").split(',').map(String::from).collect();
        let nt = flag(a, "--nt");
        let per: usize = opt(a, "--per-step").and_then(|v| v.parse().ok()).unwrap_or(4);
        println!("[alloc] per allocation kind K: stream = 20 MB chunks over a {big_mb} MB buffer of K (GB/s, cold); hot32 = repeated read of a 32 MB buffer of K (GB/s; ~DRAM = never IC-resident);");
        println!("        keep(S) = re-read GB/s of default small buffers (40 x 2 / 4 x 8 / 1 x 55 MB, round-robin), {per} x 20 MB chunks of K streamed between re-reads (hot ~ IC hit, ~DRAM = evicted)");
        let smalls: Vec<(usize, usize, DevBuf)> = [(40usize, 2usize), (4, 8), (1, 55)].iter()
            .map(|&(n, s)| { let b = h.alloc(n * (s << 20))?; c.write(b.ptr, b.bytes, 5)?; Ok((n, s, b)) }).collect::<Result<_>>()?;
        // reference: small re-read hot (no stream) and after a default 128 MB fresh read
        let mut refl = "  reference re-read GB/s: ".to_string();
        for (n, s, b) in &smalls {
            let sb = s << 20;
            let hot = gus(&h, 2 * n.max(&24), &|i| c.read(at(b, (i % n) * sb), sb))?;
            let cold = gus(&h, 2 * n.max(&24), &|i| { fresh(i, 128)?; c.read(at(b, (i % n) * sb), sb) })? - gus(&h, 2 * n.max(&24), &|i| fresh(i, 128))?;
            refl += &format!(" {n}x{s}: hot {:.0} cold {:.0} |", sb as f64 / hot / 1e3, sb as f64 / cold / 1e3);
        }
        println!("{refl}");
        for kd in &kinds {
            for ntk in if nt { vec![false, true] } else { vec![false] } {
                let big = match h.alloc_kind(big_mb << 20, kd) { Ok(b) => b, Err(e) => { println!("  {kd}: alloc failed: {e}"); continue; } };
                let hb = h.alloc_kind(32 << 20, kd)?;
                c.write(big.ptr, big.bytes, 9)?; c.write(hb.ptr, hb.bytes, 9)?; h.sync()?;
                let ch = 20usize << 20; let nch = big.bytes / ch;
                let st1 = |i: usize| if ntk { c.read_nt(at(&big, ((i * 7) % nch) * ch), ch) } else { c.read(at(&big, ((i * 7) % nch) * ch), ch) };
                // `per` chunks (20 MB each) streamed between two small re-reads (default 4 = 80 MB: with LRU and a plain
                // stream, a 55 MB buffer is evicted; 1 chunk = 20 MB would leave it resident whatever the policy)
                let st = |i: usize| -> Result<()> { for j in 0..per { st1(i * per + j)?; } Ok(()) };
                let ts = gus(&h, 48, &|i| st(i))?;
                let th = gus(&h, 32, &|_| c.read(hb.ptr, 32 << 20))?;
                let mut line = format!("  {:10}{}: stream {:6.1} GB/s, hot32 {:6.1} GB/s, keep:", kd, if ntk { "+nt" } else { "   " }, (per * ch) as f64 / ts / 1e3, (32usize << 20) as f64 / th / 1e3);
                for (n, s, b) in &smalls {
                    let sb = s << 20;
                    let nn = (2 * n).max(48);
                    let both = gus(&h, nn, &|i| { st(i)?; c.read(at(b, (i % n) * sb), sb) })?;
                    let alone = gus(&h, nn, &|i| st(i))?;
                    line += &format!(" {n}x{s} {:.0}", sb as f64 / (both - alone) / 1e3);
                }
                println!("{line} GB/s");
                h.free_kind(hb)?; h.free_kind(big)?;
            }
        }
        for (_, _, b) in smalls { h.free(b)?; }
    }
    if on("pol") {
        println!("[pol] hipStreamSetAttribute(AccessPolicyWindow) on the stream (eager launches): window = the 1 GB streamed buffer, hitProp streaming / or the 55 MB buffer persisting");
        let big = h.alloc(1024 << 20)?; c.write(big.ptr, big.bytes, 6)?;
        let sm = h.alloc(55 << 20)?; c.write(sm.ptr, sm.bytes, 6)?;
        let ch = 20usize << 20; let nch = big.bytes / ch;
        let st = |i: usize| c.read(at(&big, ((i * 7) % nch) * ch), ch);
        let meas = |tag: &str| -> Result<()> {
            let both = eus(&h, 48, &|i| { st(i)?; c.read(sm.ptr, 55 << 20) })?;
            let alone = eus(&h, 48, &|i| st(i))?;
            let hot = eus(&h, 48, &|_| c.read(sm.ptr, 55 << 20))?;
            println!("  {tag:28}: 55 MB re-read in the stream {:6.1} GB/s (hot alone {:6.1}), stream {:6.1} GB/s", (55usize << 20) as f64 / (both - alone) / 1e3,
                     (55usize << 20) as f64 / hot / 1e3, ch as f64 / alone / 1e3);
            Ok(())
        };
        meas("no policy")?;
        let r = h.set_access_policy(big.ptr, big.bytes, 1, 1.0, 1);
        println!("  set window(big, streaming) -> hip error {r}");
        meas("big streaming")?;
        let r = h.set_access_policy(sm.ptr, sm.bytes, 2, 1.0, 1);
        println!("  set window(55 MB, persisting) -> hip error {r}");
        meas("55 MB persisting")?;
        let _ = h.set_access_policy(std::ptr::null_mut(), 0, 0, 0.0, 0);
    }
    Ok(())
}

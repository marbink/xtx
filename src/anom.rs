//! Anomaly list (from a full-GPU profiler window): same-binary switches and the
//! microbenchmarks behind the decisions (see DESIGN.md "Anomalies").
//!
//! XTX_ANOM_OFF=a,b,..: switch kept changes off (same binary A/B; "all" = every one): sample (multi-workgroup
//! sample_b), order (round tail order: gdn_replay before the MTP ingest).
use crate::hip::{Args, Hip};
use crate::{flag, opt};
use anyhow::Result;

pub fn off(name: &str) -> bool {
    static V: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    let v = V.get_or_init(|| std::env::var("XTX_ANOM_OFF").unwrap_or_default());
    v.split(',').any(|x| x == name || x == "all")
}

pub fn graph_us_pub(h: &Hip, n: usize, f: &dyn Fn(usize) -> Result<()>) -> Result<f64> { graph_us(h, n, f) }

fn rd(path: &str) -> Result<Vec<u8>> { Ok(std::fs::read(path)?) }

/// time per step (us) of a captured graph of n steps (3 warm-up launches, best of 5)
fn graph_us(h: &Hip, n: usize, f: &dyn Fn(usize) -> Result<()>) -> Result<f64> {
    h.sync()?; h.begin_capture()?;
    for i in 0..n { f(i)?; }
    let g = h.end_capture()?;
    for _ in 0..3 { h.graph_launch(&g)?; }
    let mut best = f32::MAX;
    for _ in 0..5 { best = best.min(h.timed(|| h.graph_launch(&g))?); }
    h.graph_destroy(g)?;
    Ok(best as f64 * 1e3 / n as f64)
}

/// xtx anom-bench --icache [--flush-mb 128] [--grid 32]: cost of cold kernel code. Per kernel K (straight-line code of
/// 1/4/16/32 KB, the same instruction count as a loop, and 16/32 KB with the instruction prefetch distance raised):
/// hot = graph of K back to back; after-L2 = each K after a 16 MB read of the same buffer (L2 flushed, the code stays in
/// the Infinity Cache); cold = each K after a FLUSH MB read of fresh data (L2 + Infinity Cache flushed). Reported as the
/// extra time over the 1 KB loop kernel in the same position (the flush itself cancels).
///
/// xtx anom-bench --ic [--big-mb 2048] [--chunk-mb 20]: Infinity Cache pollution (item 5). Each step streams the next
/// chunk of a big buffer (weights-like, read once per "token") with cache policy P, then re-reads one of K small buffers
/// of S MB (router / draft head / state like; buffer step mod K). Reported per policy and (K x S): streaming GB/s
/// (stream alone), the re-read time in that context (both - stream alone) vs the same re-read hot (no streaming) and cold.
pub fn bench(a: &[String]) -> Result<()> {
    let h = Hip::new()?;
    let am = h.load_module(&rd("kernels/anom.hsaco")?)?;
    let gm = h.load_module(&rd("kernels/gemv.hsaco")?)?;
    let rbw = h.kernel(&gm, "read_bw")?;
    let out = h.alloc(64)?;
    let mb = |s: &str, d: usize| -> usize { opt(a, s).map(|v| v.parse().unwrap()).unwrap_or(d) };
    if flag(a, "--icache") {
        let fl = mb("--flush-mb", 128) << 20;
        let grid: u32 = mb("--grid", 32) as u32;
        let nf = 4;
        let fb = h.alloc(fl * nf)?; h.memset(&fb, 1)?;
        let fp = |i: usize| unsafe { (fb.ptr as *mut u8).add((i % nf) * fl) as *mut std::ffi::c_void };
        let flush = |i: usize, bytes: usize| h.run(&rbw, (1536, 1, 1), 256, &mut Args::new().ptr(fp(i)).i64((bytes / 16) as i64).buf(&out));
        let names = ["anom_loop_1", "anom_code_1", "anom_code_4", "anom_code_16", "anom_code_32", "anom_code_16_pf", "anom_code_32_pf",
                     "anom_loop_4", "anom_loop_16", "anom_loop_32"];
        let ks: Vec<_> = names.iter().map(|n| h.kernel(&am, n)).collect::<Result<_>>()?;
        let k = |j: usize| h.run(&ks[j], (grid, 1, 1), 64, &mut Args::new().buf(&out).i32(1));
        let n = 24;
        let mut base = (0.0, 0.0, 0.0);
        println!("anom-bench icache: grid {grid} x 64, flush {} MB (fresh data per step), us per launch; extra = time - (the 1 KB loop kernel in the same position)", fl >> 20);
        for (j, nm) in names.iter().enumerate() {
            let hot = graph_us(&h, 48, &|_| k(j))?;
            let l2 = graph_us(&h, n, &|_| { flush(0, 16 << 20)?; k(j) })?;
            let cold = graph_us(&h, n, &|i| { flush(i, fl)?; k(j) })?;
            if j == 0 { base = (hot, l2, cold); }
            println!("  {nm:18} hot {hot:7.2}  after-L2-flush {l2:8.2} (extra {:6.2})  after-IC-flush {cold:8.2} (extra {:6.2})  [hot extra {:5.2}]",
                     l2 - base.1, cold - base.2, hot - base.0);
        }
        return Ok(());
    }
    if flag(a, "--ic") {
        let big = mb("--big-mb", 2048) << 20;
        let chunk = mb("--chunk-mb", 20) << 20;
        let nch = big / chunk;
        let bb = h.alloc(big)?; h.memset(&bb, 3)?;
        let cp = |i: usize| unsafe { (bb.ptr as *mut u8).add((i % nch) * chunk) as *mut std::ffi::c_void };
        let pols: Vec<String> = opt(a, "--pols").unwrap_or("p0,p1,p2,p3,p4,p5,p6,p7,nt").split(',').map(String::from).collect();
        let sk: Vec<_> = pols.iter().map(|p| h.kernel(&am, &format!("anom_stream_{p}"))).collect::<Result<_>>()?;
        let rr = h.kernel(&am, "anom_reread")?;
        // the stream kernels read 4 x b128 per thread per iteration without a tail: grid = n16 / (1024 * iterations)
        let q = chunk / 16 / 1024;
        let it = (1..=q).find(|i| q % i == 0 && q / i <= 1536).unwrap();
        let sw = (q / it) as u32;
        anyhow::ensure!(chunk % (16 * 1024) == 0, "--chunk-mb must give a multiple of 16 KiB");
        let stream = |j: usize, i: usize| h.run(&sk[j], (sw, 1, 1), 256, &mut Args::new().ptr(cp(i)).i64((chunk / 16) as i64).buf(&out));
        // (count, MB): 40 x 2 MB = the routers of the 40 layers, 1 x 55 MB = the compact draft head, 4 x 8 MB, 1 x 2 MB
        let cfgs: Vec<(usize, usize)> = opt(a, "--small").unwrap_or("40x2,1x55,4x8,1x2").split(',')
            .map(|c| { let mut p = c.split('x'); (p.next().unwrap().parse().unwrap(), p.next().unwrap().parse().unwrap()) }).collect();
        println!("anom-bench ic: big {} MB streamed in {} MB chunks ({sw} WGs, 4 x b128 in flight per thread), us per step", big >> 20, chunk >> 20);
        let mut sgbs = vec![];
        for (j, p) in pols.iter().enumerate() {
            let t = graph_us(&h, 96, &|i| stream(j, i))?;
            sgbs.push(t);
            println!("  stream {p:3}: {t:7.2} us per {} MB chunk = {:6.1} GB/s", chunk >> 20, chunk as f64 / t / 1e3);
        }
        for &(cnt, smb) in &cfgs {
            let sz = smb << 20;
            let sb = h.alloc(sz * cnt)?; h.memset(&sb, 5)?;
            let sp = |i: usize| unsafe { (sb.ptr as *mut u8).add((i % cnt) * sz) as *mut std::ffi::c_void };
            let g = ((sz / 16384) as u32).clamp(32, 1536);
            let reread = |i: usize| h.run(&rr, (g, 1, 1), 256, &mut Args::new().ptr(sp(i)).i64((sz / 16) as i64).buf(&out));
            let n = (2 * cnt).max(48);
            let hot = graph_us(&h, n, &|i| reread(i))?;
            // cold: a 128 MB plain read of the big buffer before each re-read (minus that read alone)
            let fc = (128usize << 20).div_ceil(chunk);
            let fl = |i: usize| h.run(&rbw, (1536, 1, 1), 256, &mut Args::new().ptr(cp((i * 7) % (nch - fc))).i64((128 << 20) / 16).buf(&out));
            let cold = graph_us(&h, n, &|i| { fl(i)?; reread(i) })? - graph_us(&h, n, &|i| fl(i))?;
            let mut line = format!("  small {cnt} x {smb} MB: re-read hot {hot:6.2} cold {cold:6.2} us | in the stream:");
            for (j, p) in pols.iter().enumerate() {
                let both = graph_us(&h, n, &|i| { stream(j, i)?; reread(i) })?;
                let alone = graph_us(&h, n, &|i| stream(j, i))?;
                line += &format!(" {p} {:.2} (stream {:.1} GB/s)", both - alone, chunk as f64 / alone / 1e3);
            }
            println!("{line}");
            h.free(sb)?;
        }
        return Ok(());
    }
    anyhow::bail!("anom-bench --icache | --ic")
}

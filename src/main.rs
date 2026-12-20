mod core;
mod models;
#[cfg(test)]
mod testsuite;
use anyhow::{bail, Context, Result};
use crate::core::{gguf, hip, prefill, prof};
use crate::core::chat::{grammar, toolparse};
use crate::core::spec::{adapt, dvocab, ndpol};
use crate::core::tok::tokenizer;
use crate::core::quant::gemv;
use crate::core::serve::http;
use crate::models::qwen4;
use gguf::{Gguf, TensorInfo};
use hip::{DevBuf, Hip};
use gemv::{GemvArgs, QKernels};
use std::collections::BTreeMap;

const USAGE: &str = "usage:
  xtx info <gguf> [--kv] [--ple SHARD]          (split GGUFs: give the first split, the others are opened from its directory)
  xtx ls <gguf> [substring] [--ple SHARD]
  xtx q4-check <gguf> [--ple SHARD]                 (Qwen4 / qwen4exp: hparams + tensor map check)
  xtx ple-rows <gguf> --tokens a,b,.. [--out E.f32] (Qwen4 PLE n-gram hash rows per token; --out: gathered f32 embedding)
  xtx ple-bench <gguf> [--n 4096] [--threads 1,4,16] [--no-mmap]   (PLE row gather latency: O_DIRECT reads, mmap)
  xtx q4-sample-test <gguf> [--samples N] [--mtp N] [--temp T --top-k K ...] [model opts]   (Qwen4 sampled-serving distribution check)
  xtx spec-tf <gguf> --tokens-file F (--depths D1,D2,.. | --prompt-len P) [--n 256] [--mtp 2[,a3,..]] [--runs 3] [--no-plain] [--make-text OUT]
                  [--json OUT] [--ctx C] [--ub 2048] [--budget-mb MB] [DRAFT] [--ngram]   (Qwen4: teacher-forced speculative decoding)
  xtx batch-test <gguf> [--np 3] [--depths 256,32768,65536] [--tokens-file F] [--n 32] [--ctx 131072] [--kv-pool-tokens P] [--ub 2048] [--no-sampled]
  xtx q4-forward <gguf> --tokens ids [--decode] [--dump DIR] [--names a,b] [--layers ..] [--stream] [--ple on|off|auto]
  xtx decode-bench <gguf> [--prompt id0,id1,.. | --tokens-file F] [--n N] [--runs R] [--pp-reps R] [--ctx C] [--ub 2048] [--mtp N] [DRAFT]
  xtx generate <gguf> --prompt-file F [--chat|--json] [--no-think] --n N [--ctx C] [--ub U] [--ignore-eos] [--mtp N] [DRAFT] [--ngram]
  xtx serve <gguf> [--host 0.0.0.0] [--port 8080] [--ctx 131072] [--ub 2048] [--mtp 3] [--mtp-adaptive on|off] [--cache-ram 1024] [--snapshots 4] [--alias NAME] [DRAFT]
  xtx tokenize <gguf> (--text T | --file F | --cases C.json) [--no-special]
  xtx dequant <gguf> <tensor> <out.f32> [ngroups|all] [start_group]
  xtx gemv <gguf> <tensor> <x.f32> <out.f32> [--as-k K] [--experts e0,e1,..] [--tpr 4|8|16|32] [--nw 2|4] [--variant V] [--wgs N] [--f32x] [--xq <out.bin>]
  xtx bench-gemv <gguf> <tensor> [--experts N] [--tpr 4|8|16|32|all] [--nw 2|4|all] [--variant V|all] [--wgs N] [--f32x] [--with-quantize] [--hot] [--cold-mb MB] [--reps R] [--ms MS] [--warmup-ms MS] [--nb 1..4] [--rows R]
  xtx bench-read [--mb-per-call MB] [--set-mb MB] [--blocks N]
  xtx prof-calib [--out F.json] [--read-mb 256] [--set-mb 768]
  xtx prof-summary F.json
  xtx ngram-probe --model GGUF --set REPLAY.json [--k 2,3,4] [--d 4,8] [--no-history] [--json OUT]
  xtx mtp-sim ...
  xtx draft-vocab <gguf> ... | draft-vocab-sim <gguf> ... | draft-vocab-export <gguf> ...
  xtx parse-test --cases F.json | parse-stream ... | chat4 ... | grammar-dump ... | grammar-test ...
  KV cache (every model command): default hybrid -ctk f16 -ctv q8_0; override with --kv-type f16|q8_0 or -ctk/-ctv separately; --kv-rot on|off";

fn main() -> Result<()> {
    let a: Vec<String> = std::env::args().collect();
    prefill::set_kv_fmt(prefill::KvFmt::from_args(&a)?);
    let pos: Vec<&str> = positional(&a);
    match pos.get(1).copied() {
        Some("info") => info(&a, pos[2]),
        Some("ls") => ls(&a, pos[2], pos.get(3).copied().unwrap_or("")),
        Some("q4-check") => qwen4::hparams::check_cmd(&a, pos[2]),
        Some("ple-rows") => qwen4::hparams::rows_cmd(&a, pos[2]),
        Some("ple-bench") => qwen4::hparams::bench_cmd(&a, pos[2]),
        Some("q4-forward") => qwen4::cmd::forward(&a, pos[2]),
        Some("q4-sample-test") => qwen4::cmd::sample_test(&a, pos[2]),
        Some("spec-tf") => qwen4::cmd::spec_tf(&a, &a[2]),
        Some("dequant") => dequant(pos[2], pos[3], pos[4], pos.get(5).copied().unwrap_or("all"), pos.get(6).map(|s| s.parse().unwrap()).unwrap_or(0)),
        Some("gemv") => gemv(&a, pos[2], pos[3], pos[4], pos[5]),
        Some("bench-gemv") => bench_gemv(&a, pos[2], pos[3]),
        Some("bench-read") => bench_read(&a),
        Some("prof-calib") => prof::calib_cmd(&a),
        Some("prof-summary") => prof::summary_cmd(&a),
        Some("decode-bench") => qwen4::cmd::decode_bench(&a, &a[2]),
        Some("batch-test") => if pos.len() > 2 { qwen4::cmd::batch_test(&a, pos[2]) } else { anyhow::bail!("usage: xtx batch-test <gguf> ...") },
        Some("tokenize") => tokenize_cmd(&a, &a[2]),
        Some("generate") => qwen4::cmd::generate(&a, &a[2]),
        Some("mtp-sim") => ndpol::mtp_sim(&a),
        Some("serve") => http::serve(&a, &a[2]),
        Some("draft-vocab") => dvocab::cmd(&a, &a[2]),
        Some("draft-vocab-sim") => adapt::sim(&a, &a[2]),
        Some("draft-vocab-export") => adapt::export_cmd(&a, &a[2]),
        Some("parse-test") => http::parse_cmd(&a),
        Some("grammar-dump") | Some("grammar-test") => grammar::cmd(&a),
        Some("parse-stream") => toolparse::stream_cmd(&a),
        Some("chat4") => qwen4::chat::cmd(&a),
        Some("ngram-probe") => qwen4::ngram::cmd(&a),
        _ => bail!("{USAGE}"),
    }
}

/// positional args: everything not an --option or its value (all options except --f32x/--hot take a value)
fn positional(a: &[String]) -> Vec<&str> {
    let mut v = vec![]; let mut i = 0;
    while i < a.len() {
        if a[i].starts_with("--") || ["-ctk", "-ctv", "-np"].contains(&a[i].as_str()) { i += if ["--f32x", "--hot", "--with-quantize", "--stream", "--no-graph", "--check", "--grouped", "--prefill-only", "--ignore-eos", "--margins", "--no-special", "--chat", "--no-think", "--raw", "--force", "--verbose", "--bench", "--fixup", "--jinja", "--log-requests", "--log-prompts", "--ident", "--no-merge", "--bf16", "--rdbw", "--act", "--prekv", "--stale", "--reset", "--icache", "--ic", "--kv", "--no-mmap", "--decode", "--ple-evict", "--no-sampled", "--sampled"].contains(&a[i].as_str()) { 1 } else { 2 }; continue; }
        v.push(a[i].as_str()); i += 1;
    }
    v
}
pub(crate) fn opt<'a>(a: &'a [String], name: &str) -> Option<&'a str> {
    a.iter().position(|x| x == name).and_then(|i| a.get(i + 1)).map(|s| s.as_str())
}
pub(crate) fn flag(a: &[String], name: &str) -> bool { a.iter().any(|x| x == name) }

fn open_model(a: &[String], path: &str) -> Result<Gguf> {
    let shards: Vec<String> = opt(a, "--ple").map(|s| s.split(',').map(String::from).collect()).unwrap_or_default();
    Gguf::open_with(path, &shards)
}

fn info(a: &[String], path: &str) -> Result<()> {
    let g = open_model(a, path)?;
    println!("arch={} tensors={} data_start={}", g.get_s("general.architecture").unwrap_or("?"), g.tensors.len(), g.data_start);
    for (p, _, ds) in &g.extra { println!("  + file {p} (data_start={ds})"); }
    for p in &g.missing { println!("  missing split {p}"); }
    let mut by: BTreeMap<String, (usize, u64)> = BTreeMap::new();
    for t in &g.tensors { let e = by.entry(format!("{:?}", t.qtype)).or_default(); e.0 += 1; e.1 += t.n_bytes(); }
    for (k, (n, b)) in by { println!("  {k:8} {n:4} tensors {:.2} GiB", b as f64 / (1u64 << 30) as f64); }
    if flag(a, "--kv") {
        let mut keys: Vec<&String> = g.kv.keys().collect();
        keys.sort();
        for k in keys {
            let v = match &g.kv[k] {
                gguf::Val::Arr(x) if x.len() > 64 => format!("[array of {}]", x.len()),
                gguf::Val::S(s) if s.len() > 120 => format!("<string of {} bytes>", s.len()),
                v => format!("{v:?}"),
            };
            println!("  {k} = {v}");
        }
    }
    Ok(())
}

fn ls(a: &[String], path: &str, filt: &str) -> Result<()> {
    let g = open_model(a, path)?;
    for t in g.tensors.iter().filter(|t| t.name.contains(filt)) {
        println!("{:48} {:6?} {:?} {} bytes{}", t.name, t.qtype, t.dims, t.n_bytes(), if t.file > 0 { format!(" [file {}]", t.file) } else { String::new() });
    }
    Ok(())
}

/// shape helpers: K = row length, nrows, n_expert (1 for 2-D), bytes per row / per expert
struct Shape { k: usize, nrows: usize, nexp: usize, row_bytes: usize, exp_bytes: usize }
fn shape(t: &TensorInfo) -> Shape {
    let k = t.dims[0] as usize;
    let nrows = t.dims.get(1).copied().unwrap_or(1) as usize;
    let nexp = t.dims.get(2).copied().unwrap_or(1) as usize;
    let (be, bb) = t.qtype.block();
    let row_bytes = k / be * bb;
    Shape { k, nrows, nexp, row_bytes, exp_bytes: row_bytes * nrows }
}

/// shape() with an optional `--as-k K` override: a 2-D view of the tensor as rows of K elements (small tensors whose
/// row length is not a multiple of the block, e.g. the F16 PLE conv kernel [4, 8192], checked as [32, 1024])
fn shape_as(a: &[String], t: &TensorInfo) -> Result<Shape> {
    let Some(k) = opt(a, "--as-k") else { return Ok(shape(t)) };
    let k: usize = k.parse()?;
    let n = t.n_elems() as usize;
    if k == 0 || n % k != 0 || k % t.qtype.block().0 != 0 { bail!("--as-k {k} does not divide {n} elements into whole blocks"); }
    let row_bytes = k / t.qtype.block().0 * t.qtype.block().1;
    Ok(Shape { k, nrows: n / k, nexp: 1, row_bytes, exp_bytes: row_bytes * (n / k) })
}

fn read_f32(path: &str) -> Result<Vec<f32>> {
    let b = std::fs::read(path).with_context(|| format!("read {path}"))?;
    Ok(b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect())
}
pub(crate) fn as_bytes(v: &[f32]) -> &[u8] { unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) } }

fn dequant(path: &str, name: &str, out: &str, ngroups: &str, start: usize) -> Result<()> {
    let g = Gguf::open(path)?;
    let t = g.tensor(name)?;
    let data = g.bytes(t);
    let (be, bb) = t.qtype.block();
    let gpb = (be / 32).max(1);
    let total = t.n_elems() as usize / 32;
    if start % gpb != 0 { bail!("start_group must be a multiple of {gpb}"); }
    let n = if ngroups == "all" { total - start } else { ngroups.parse::<usize>()?.min(total - start) };
    let n = n.div_ceil(gpb) * gpb;
    let (b0, b1) = (start / gpb * bb * if be == 1 { 32 } else { 1 }, (start + n) / gpb * bb * if be == 1 { 32 } else { 1 });
    let h = Hip::new()?;
    let ks = QKernels::load(&h)?;
    let din = h.alloc(b1 - b0)?; let dout = h.alloc(n * 32 * 4)?;
    h.h2d(&din, &data[b0..b1])?;
    let ms = h.timed(|| ks.dequant(&h, t.qtype, din.ptr, &dout, n))?;
    h.sync()?;
    let mut buf = vec![0u8; n * 32 * 4];
    h.d2h(&mut buf, &dout)?;
    std::fs::write(out, &buf)?;
    println!("dequantised {} elements ({:?}) of {name} from group {start} in {ms:.3} ms -> {out}", n * 32, t.qtype);
    Ok(())
}

/// Upload a tensor (whole) to the GPU.
fn upload(h: &Hip, g: &Gguf, t: &TensorInfo) -> Result<DevBuf> {
    let data = g.bytes(t);
    let b = h.alloc(data.len())?;
    h.h2d(&b, data)?;
    Ok(b)
}

fn gemv(a: &[String], path: &str, name: &str, xpath: &str, out: &str) -> Result<()> {
    let g = Gguf::open(path)?;
    let t = g.tensor(name)?;
    let s = shape_as(a, t)?;
    let experts: Vec<i32> = match opt(a, "--experts") { Some(e) => e.split(',').map(|v| v.parse().unwrap()).collect(), None => vec![] };
    let nslots = experts.len().max(1);
    if experts.iter().any(|&e| e < 0 || e as usize >= s.nexp) { bail!("expert index out of range (n_expert={})", s.nexp); }
    let x = read_f32(xpath)?;
    let x_stride = if x.len() == s.k * nslots && nslots > 1 { s.k } else if x.len() == s.k { 0 } else { bail!("x has {} values, want {} or {}", x.len(), s.k, s.k * nslots) };
    let h = Hip::new()?;
    let mut ks = QKernels::load(&h)?;
    if let Some(v) = opt(a, "--wgs") { ks.lds_wgs = v.parse()?; }
    let w = upload(&h, &g, t)?;
    let ids = h.alloc(nslots * 4)?;
    if !experts.is_empty() { h.h2d(&ids, &experts.iter().flat_map(|e| e.to_le_bytes()).collect::<Vec<u8>>())?; }
    let dx = h.alloc(x.len() * 4)?; h.h2d(&dx, as_bytes(&x))?;
    let dy = h.alloc(nslots * s.nrows * 4)?;
    let ga = GemvArgs { w: w.ptr, k: s.k, nrows: s.nrows, expert_stride: s.exp_bytes, ids: if experts.is_empty() { gemv::null() } else { ids.ptr },
                        nslots, x_stride };
    let def = QKernels::default_cfg(t.qtype, s.k);
    let cfg = (opt(a, "--tpr").map(|v| v.parse().unwrap()).unwrap_or(def.0), opt(a, "--nw").map(|v| v.parse().unwrap()).unwrap_or(def.1),
               opt(a, "--variant").map(|v| v.parse().unwrap()).unwrap_or(def.2));
    if flag(a, "--f32x") || gemv::is_float(t.qtype) {
        ks.gemv_f32x(&h, t.qtype, &ga, &dx, &dy)?;
    } else {
        let xq = ks.alloc_xq(&h, x.len())?;
        ks.quantize(&h, &dx, &xq)?;
        ks.gemv(&h, t.qtype, cfg, &ga, &xq, &dy)?;
        if let Some(p) = opt(a, "--xq") {
            let mut q = vec![0u8; x.len()]; h.d2h(&mut q, &xq.q)?;
            let mut d = vec![0u8; x.len() / 8]; h.d2h(&mut d, &xq.d)?;
            q.extend_from_slice(&d);
            std::fs::write(p, &q)?;
        }
    }
    h.sync()?;
    let mut y = vec![0u8; nslots * s.nrows * 4];
    h.d2h(&mut y, &dy)?;
    std::fs::write(out, &y)?;
    println!("gemv {name} {:?} K={} rows={} slots={nslots} tpr={} nw={} variant={} -> {out}", t.qtype, s.k, s.nrows, cfg.0, cfg.1, cfg.2);
    Ok(())
}

fn stats(v: &mut [f64]) -> (f64, f64) {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    (v[0], v[v.len() / 2])
}

fn bench_gemv(a: &[String], path: &str, name: &str) -> Result<()> {
    let g = Gguf::open(path)?;
    let t = g.tensor(name)?;
    let s = shape(t);
    let q = t.qtype;
    let f32x = flag(a, "--f32x") || gemv::is_float(q);
    let nslots: usize = if s.nexp > 1 { opt(a, "--experts").map(|v| v.parse().unwrap()).unwrap_or(8) } else { 1 };
    if s.nexp > 1 && (nslots == 0 || s.nexp % nslots != 0) { bail!("--experts must divide n_expert={}", s.nexp); }
    let hot = flag(a, "--hot");
    let with_q = flag(a, "--with-quantize"); // quantize x before every GEMV (llama.cpp's per-node pattern)
    let reps: usize = opt(a, "--reps").map(|v| v.parse().unwrap()).unwrap_or(9);
    let warmup_ms: f64 = opt(a, "--warmup-ms").map(|v| v.parse().unwrap()).unwrap_or(300.0);
    let rep_ms: f64 = opt(a, "--ms").map(|v| v.parse().unwrap()).unwrap_or(40.0);
    let cold_bytes: usize = opt(a, "--cold-mb").map(|v| v.parse::<usize>().unwrap()).unwrap_or(512) << 20;
    let def = QKernels::default_cfg(q, s.k);
    let tprs: Vec<u32> = match opt(a, "--tpr") { Some("all") => gemv::TPRS.to_vec(), Some(v) => v.split(',').map(|x| x.parse().unwrap()).collect(), None => vec![def.0] };
    let nws: Vec<u32> = match opt(a, "--nw") { Some("all") => gemv::NWS.to_vec(), Some(v) => v.split(',').map(|x| x.parse().unwrap()).collect(), None => vec![def.1] };
    let unrs: Vec<u32> = match opt(a, "--variant") { Some("all") => gemv::UNRS.to_vec(), Some(v) => v.split(',').map(|x| x.parse().unwrap()).collect(), None => vec![def.2] };
    let cfgs: Vec<(u32, u32, u32)> = tprs.iter().flat_map(|&t| nws.iter().flat_map({ let unrs = unrs.clone(); move |&w| unrs.clone().into_iter().map(move |u| (t, w, u)) })).collect();

    let h = Hip::new()?;
    let mut ks = QKernels::load(&h)?;
    if let Some(v) = opt(a, "--wgs") { ks.lds_wgs = v.parse()?; }
    // --rows R: only the first R rows of a 2-D tensor (stand-in for concatenated projections of the same K)
    let rows = opt(a, "--rows").map(|v| v.parse::<usize>().unwrap()).unwrap_or(s.nrows).min(s.nrows);
    let nb: usize = opt(a, "--nb").map(|v| v.parse().unwrap()).unwrap_or(1);
    if (rows != s.nrows || nb > 1) && s.nexp > 1 { bail!("--rows/--nb only for 2-D tensors"); }
    let s = Shape { nrows: rows, exp_bytes: s.row_bytes * rows, ..s };
    let tbytes = if s.nexp > 1 { t.n_bytes() as usize } else { s.row_bytes * rows };
    // cold: enough distinct copies that the rotating working set exceeds the 96 MB Infinity Cache several times
    let copies = if hot { 1 } else { cold_bytes.div_ceil(tbytes).max(1) };
    if copies * tbytes > (1200usize << 20) { bail!("working set {} MB over the 1.2 GB budget", copies * tbytes >> 20); }
    let w0 = { let data = &g.bytes(t)[..tbytes]; let b = h.alloc(tbytes)?; h.h2d(&b, data)?; b };
    let mut ws = vec![];
    for _ in 1..copies { let b = h.alloc(tbytes)?; h.d2d(&b, &w0, tbytes)?; ws.push(b); }
    let wptr = |c: usize| if c == 0 { w0.ptr } else { ws[c - 1].ptr };
    // expert sets: set p = {p + P*j}, P = n_expert / nslots (disjoint, scattered like real routing)
    let nsets = if hot { 1 } else { s.nexp / nslots };
    let ids_host: Vec<u8> = (0..nsets).flat_map(|p| (0..nslots).map(move |j| (p + nsets * j) as i32)).flat_map(|e| e.to_le_bytes()).collect();
    let ids = h.alloc(ids_host.len().max(4))?; h.h2d(&ids, &ids_host)?;
    let x: Vec<f32> = (0..s.k * nb).map(|i| ((i * 7919 % 1000) as f32 / 500.0 - 1.0) * 0.1).collect();
    let dx = h.alloc(s.k * nb * 4)?; h.h2d(&dx, as_bytes(&x))?;
    let xq = ks.alloc_xq(&h, s.k * nb)?;
    ks.quantize(&h, &dx, &xq)?;
    let dy = h.alloc(nslots * nb * s.nrows * 4)?;
    let (free, _) = h.mem_info()?;
    let call_bytes = if s.nexp > 1 { nslots * s.exp_bytes } else { tbytes };
    let positions = copies * nsets;
    println!("bench {name} {q:?} NB={nb} K={} rows={} experts/call={} weight bytes/call={} working set={:.0} MB ({} copies x {} sets) {} VRAM free after alloc {:.2} GiB",
             s.k, s.nrows, if s.nexp > 1 { nslots } else { 0 }, call_bytes, (positions * call_bytes) as f64 / 1e6, copies, nsets,
             if hot { "HOT" } else { "cold" }, free as f64 / (1u64 << 30) as f64);

    let call = |i: usize, tpr: (u32, u32, u32)| -> Result<()> {
        let pos = i % positions;
        let (c, p) = (pos / nsets, pos % nsets);
        let ga = GemvArgs { w: wptr(c), k: s.k, nrows: s.nrows, expert_stride: s.exp_bytes,
                            ids: if s.nexp > 1 { unsafe { (ids.ptr as *mut u8).add(p * nslots * 4) as _ } } else { gemv::null() }, nslots, x_stride: 0 };
        if f32x { return ks.gemv_f32x(&h, q, &ga, &dx, &dy); }
        if with_q { ks.quantize(&h, &dx, &xq)?; }
        if nb > 1 { return ks.gemvb_raw_cfg(&h, q, tpr, ga.w, s.k, s.nrows, xq.q.ptr, xq.d.ptr, dy.ptr, nb, s.k, s.nrows).map(|_| ()); }
        ks.gemv(&h, q, tpr, &ga, &xq, &dy)
    };
    let (e0, e1) = (h.event()?, h.event()?);
    for &tpr in &cfgs {
        // warmup: touch every position once, estimate the per-call time, then keep the GPU busy for --warmup-ms
        // (default 300) so that the clocks have left the idle state before measuring
        if let Err(e) = call(0, tpr) { println!("  tpr={:2} nw={} variant={}: skipped ({e})", tpr.0, tpr.1, tpr.2); continue; }
        for i in 0..positions.max(20) { call(i, tpr)?; }
        h.record(&e0)?; for i in 0..20 { call(i, tpr)?; } h.record(&e1)?;
        let est_ms = h.elapsed(&e0, &e1)? as f64 / 20.0;
        let wu = ((warmup_ms / est_ms) as usize).min(200000);
        for i in 0..wu { call(i, tpr)?; }
        let iters = ((rep_ms / est_ms) as usize).clamp(20, 20000);
        let mut us = vec![];
        for r in 0..reps {
            h.record(&e0)?;
            for i in 0..iters { call(r * iters + i, tpr)?; }
            h.record(&e1)?;
            us.push(h.elapsed(&e0, &e1)? as f64 * 1000.0 / iters as f64);
        }
        let (best, med) = stats(&mut us);
        println!("  {}{} tpr={:2} nw={} variant={:3}: {iters} calls x {reps} reps: best {best:8.2} us {:7.1} GB/s | median {med:8.2} us {:7.1} GB/s",
                 if f32x { "f32x" } else { "q8x " }, if with_q { "+quantize" } else { "" }, tpr.0, tpr.1, tpr.2, call_bytes as f64 / best / 1e3, call_bytes as f64 / med / 1e3);
    }
    if !f32x {
        h.record(&e0)?; for _ in 0..1000 { ks.quantize(&h, &dx, &xq)?; } h.record(&e1)?;
        println!("  quantize_q8 K={}: {:.2} us/call (back-to-back)", s.k, h.elapsed(&e0, &e1)? as f64);
    }
    Ok(())
}

/// Calibration: read bandwidth of a trivial streaming kernel over `mb-per-call` bytes, rotating through a `set-mb`
/// working set (default 2.7 MB per call over 512 MB, i.e. the 8-expert IQ2_S case).
fn bench_read(a: &[String]) -> Result<()> {
    let per: usize = (opt(a, "--mb-per-call").map(|v| v.parse::<f64>().unwrap()).unwrap_or(2.6875) * 1048576.0) as usize / 16 * 16;
    let set: usize = opt(a, "--set-mb").map(|v| v.parse::<usize>().unwrap()).unwrap_or(512) << 20;
    let h = Hip::new()?;
    let m = h.load_module(&std::fs::read("kernels/gemv.hsaco")?)?;
    let k = h.kernel(&m, "read_bw")?;
    let npos = (set / per).max(1);
    let buf = h.alloc(npos * per)?;
    let out = h.alloc(4)?;
    let blocks: Vec<u32> = match opt(a, "--blocks") { Some(v) => v.split(',').map(|x| x.parse().unwrap()).collect(), None => vec![(per / 16).div_ceil(256 * 4) as u32, 768, 1536, 3072] };
    let (e0, e1) = (h.event()?, h.event()?);
    for nb in blocks {
        let call = |i: usize| h.run(&k, (nb, 1, 1), 256, &mut hip::Args::new().ptr(unsafe { (buf.ptr as *mut u8).add((i % npos) * per) } as _).i64((per / 16) as i64).buf(&out));
        h.record(&e0)?; for i in 0..20 { call(i)?; } h.record(&e1)?;
        let est = h.elapsed(&e0, &e1)? as f64 / 20.0;
        for i in 0..(300.0 / est) as usize { call(i)?; }
        let iters = ((30.0 / est) as usize).max(20);
        let mut us = vec![];
        for r in 0..7 { h.record(&e0)?; for i in 0..iters { call(r * iters + i)?; } h.record(&e1)?; us.push(h.elapsed(&e0, &e1)? as f64 * 1000.0 / iters as f64); }
        let (best, med) = stats(&mut us);
        println!("read {:.2} MB/call, set {} MB, {nb} blocks x 256: best {best:.2} us {:.1} GB/s | median {med:.2} us {:.1} GB/s",
                 per as f64 / 1048576.0, npos * per >> 20, per as f64 / best / 1e3, per as f64 / med / 1e3);
    }
    Ok(())
}

pub(crate) fn model_opts(a: &[String]) -> (Option<Vec<usize>>, usize, usize) {
    // --layers none: no trunk layer (Qwen4 MTP draft / head micro-benchmarks: embedding -> head, the MTP block)
    let layers = opt(a, "--layers").map(|v| if v == "none" { vec![] } else { v.split(',').map(|x| x.parse().unwrap()).collect() });
    let ctx = opt(a, "--ctx").map(|v| v.parse().unwrap()).unwrap_or(4096);
    let budget = opt(a, "--budget-mb").map(|v| v.parse().unwrap()).unwrap_or(1400);
    (layers, ctx, budget)
}

/// token ids after --tokens: space separated until the next --option, or one comma list
pub(crate) fn tokens_arg(a: &[String], name: &str) -> Vec<i32> {
    let Some(i) = a.iter().position(|x| x == name) else { return vec![] };
    a[i + 1..].iter().take_while(|x| !x.starts_with("--")).flat_map(|x| x.split(',').filter(|s| !s.is_empty()).map(|s| s.parse::<i32>().unwrap()).collect::<Vec<_>>()).collect()
}

fn tokenize_cmd(a: &[String], path: &str) -> Result<()> {
    let g = Gguf::open(path)?;
    let t = tokenizer::Tokenizer::from_gguf(&g)?;
    if let Some(f) = opt(a, "--cases") {
        let cases: Vec<String> = serde_json::from_str(&std::fs::read_to_string(f)?)?;
        for c in cases { println!("{}", serde_json::to_string(&t.encode(&c, true))?); }
        return Ok(());
    }
    let text = match (opt(a, "--text"), opt(a, "--file")) {
        (Some(s), _) => s.to_string(),
        (None, Some(f)) => std::fs::read_to_string(f)?,
        _ => bail!("--text or --file"),
    };
    let ids = t.encode(&text, !flag(a, "--no-special"));
    println!("{}", ids.iter().map(|i| i.to_string()).collect::<Vec<_>>().join(" "));
    Ok(())
}

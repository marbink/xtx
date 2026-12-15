mod gguf;
mod hip;
pub(crate) mod model;
mod qk;
mod prefill;
mod tokenizer;
mod unicode_data;
mod chat;
mod gen;
mod ktest;
mod server;
mod grammar;
mod grammar4;
mod chat4;
mod ngram;
mod ngdraft;
mod toolparse;
mod dvocab;
mod adapt;
mod ndpol;
mod prof;
mod anom;
mod ic;
mod qwen4;
mod q4model;
mod q4ple;
mod q4cmd;
mod dtest;
mod big4;
use anyhow::{bail, Context, Result};
use gguf::{Gguf, QType, TensorInfo};
use hip::{DevBuf, Hip};
use qk::{GemvArgs, QKernels};
use std::collections::BTreeMap;

const USAGE: &str = "usage:
  xtx info <gguf> [--kv] [--ple SHARD]          (split GGUFs: give the first split, the others are opened from its directory)
  xtx ls <gguf> [substring] [--ple SHARD]
  xtx q4-check <gguf> [--ple SHARD]                 (Qwen4 / qwen4exp: hparams + tensor map check)
  xtx ple-rows <gguf> --tokens a,b,.. [--out E.f32] (Qwen4 PLE n-gram hash rows per token; --out: gathered f32 embedding)
  xtx ple-bench <gguf> [--n 4096] [--threads 1,4,16] [--no-mmap]   (PLE row gather latency: O_DIRECT reads, mmap)
  xtx q4-sample-test <gguf> [--samples N] [--mtp N] [--temp T --top-k K ...] [model opts]   (Qwen4 sampled-serving distribution check)
  xtx spec-tf <gguf> --tokens-file F (--depths D1,D2,.. | --prompt-len P) [--n 256] [--mtp 2[,a3,..]] [--runs 3] [--no-plain] [--make-text OUT]
                  [--json OUT] [--ctx C] [--ub 2048] [--budget-mb MB] [DRAFT] [--ngram]   (Qwen4: teacher-forced speculative decoding on
                  the fixed text of F: plain and MTP rounds over the N tokens after each depth; cost per round + accept histogram)
  xtx q4-forward <gguf> --tokens ids [--decode] [--dump DIR] [--names a,b] [--layers ..] [--stream] [--ple on|off|auto]
                  (Qwen4: prefill / decode with the logits of every position and llama.cpp-named per-token dumps)
  Qwen4 (qwen4exp) models: decode-bench and generate take --ple on|off|auto (default auto = on if the PLE table split is
  present), --ple-file SHARD (PLE-only GGUF shard), decode-bench --ple-evict (cold PLE gathers) --pp-reps R (warm prefill median); --mtp N [DRAFT]
  (decode-bench: --mtp list of N / aN = adaptive with at most N, x --draft-variants N[@K],..; --profile-nd 0,1,2 = draft counts
  of the profiled rounds; --mtp-adaptive on|step; generate / serve: --ngram or XTX_Q4_NGRAM=1 (n-gram drafts gated against MTP, --ngram-d D --ngram-k K --ngram-cost plain,row,mtp ms);
  Qwen4: --mtp 2 is the measured best, the draft head defaults to 32768 rows, docs/QWEN4.md 13.1);
  generate --auto-chat (raw / *.chat.txt / *.nothink.txt per prompt file); no chat server yet
  xtx dequant <gguf> <tensor> <out.f32> [ngroups|all] [start_group]      (group = 32 elements)
  xtx gemv <gguf> <tensor> <x.f32> <out.f32> [--as-k K] [--experts e0,e1,..] [--tpr 4|8|16|32] [--nw 2|4] [--variant V] [--wgs N] [--f32x] [--xq <out.bin>]
  variant = base + 100*wide: base 1|2|4 direct kernel with that unroll, 11|13 LDS-staged pipelined (prefetch 1|3),
            99 load-only probe; wide 0|1|2 = 32|128|64-weight units per lane step (see src/qk.rs)
  xtx bench-read [--mb-per-call MB] [--set-mb MB] [--blocks N]     (streaming-read ceiling, same rotation protocol)
  xtx prof-calib [--out F.json] [--read-mb 256] [--set-mb 768]      (profiler ceilings: read GB/s, WMMA peak, boundary / stamp / event costs)
  xtx ngram-probe --model GGUF --set REPLAY.json [--k 2,3,4] [--d 4,8] [--no-history] [--json OUT] [--t-plain MS --t-mtp2 MS
                  --mtp-tpr T --row MS]   (CPU: prompt-lookup drafting potential on a replay set; aggregates only)
  xtx prof-summary F.json                                           (human summary of a --profile JSON)
  PROFILE (decode-bench, depth-bench, spec-check --bench, generate, serve): --profile F.json or env XTX_PROFILE=F.json
  xtx forward <gguf> --tokens id0 id1 .. [--stream] [--layers 0,3,..] [--ctx N] [--dump DIR] [--top N] [--budget-mb MB]
  xtx decode-bench <gguf> [--prompt id0,id1,..] [--n N] [--layers ..] [--vocab-limit V] [--ctx N] [--budget-mb MB] [--no-graph] [--check]
  xtx tokenize <gguf> (--text T | --file F) [--no-special]
  xtx chat-render <gguf> --json REQUEST.json [--no-gen]             (OpenAI-style body: messages, tools, chat_template_kwargs)
  xtx generate <gguf> --prompt-file F [--chat|--json] [--no-think] --n N [--ctx C] [--ub U] [--ignore-eos] [--margins] [--budget-mb MB] [--mtp N] [DRAFT]
  xtx depth-bench <gguf> [--depths 0,65536,126976] [--chunk 2048] [--gen 128] [--reps 5] [--warmup 1] [--ub 2048] [--ctx 131072]
                  [--mtp N] [DRAFT] [--filler-text F1,F2] [--dump-ids FILE] [--save-gen FILE] [--forced-gen FILE]
                  [--draft-variants V1,V2,..]   (V = N[@K]: draft vocab N (0 = full) with K full-head draft steps; per depth
                  and rep every variant runs on the same snapshot, generated text compared with the first variant's)
  DRAFT = MTP draft vocabulary (Opt 5; outputs never change, only acceptance/speed): --draft-vocab N (0 = full, default; Qwen4: 32768)
          [--draft-vocab-file IDS.bin: top N of a ranked u32 id list, else the first N ids] [--draft-full-steps K]
          [Qwen4: --draft-vocab-prompt on|off (default on): N/2 ids of that order + the prompt's tokens by count + the rest]
  xtx draft-vocab <gguf> --count F1,F2 [--prio-cases C.json] [--out IDS.bin] [--cover name=heldout|gen:F|json:F|cases:F,..] [--ns ..]
                  (frequency-ranked draft vocabulary + offline coverage; text files by path, aggregates only) [--out-heldout F]
  xtx draft-vocab-sim <gguf> --src name=gen:F|json:F|cases:F|text:F1+..,.. [--seed-file IDS.bin] [--scenario mix|shift:A+B>C]
                  [--variants name:n=../hl=../every=../pw=../prior=../drop=../seed=file|none/adaptive=0|1;..] [--checkpoints ..]
                  (Opt 6 adaptive draft vocabulary, offline: learn on the even requests, coverage on the odd ones; aggregates only)
  xtx draft-vocab-export <gguf> --state S [--draft-vocab N] [--draft-vocab-file SEED] [--draft-prior P] [--vocab-limit V] --out IDS.bin
                  (ranked id list = the top-N set a server with this --draft-vocab-state installs, then the rest by score)
  xtx kv-eval <gguf> --prompt-file F1,F2 --n N (--save DIR | --compare DIR) [--ctx C] [--ub U] [--stream]   (KV / decode-path quality vs a reference)
  xtx serve <gguf> [--host 0.0.0.0] [--port 8080] [--ctx 131072] [--ub 2048] [--mtp 3] [--cache-ram 1024] [--snapshots 2] [--alias NAME] [DRAFT]
  xtx spec-check <gguf> --tokens a,b,.. [--layers ..] [--vocab-limit V] [--mtp N] [DRAFT] [--n N] [--force] [--verbose] [--bench]   (MTP rounds vs step(), bitwise)
  xtx gemvb-test <gguf> <tensor>..                                    (batched GEMV vs batch-1, bitwise)
  xtx parse-test --cases F.json                                       (chat output parser: reasoning / content / tool calls)
  xtx grammar-dump --body REQUEST.json                                (tool-call GBNF llama-server would use for the request)
  xtx grammar-test <gguf> (--pieces LLAMA_PIECES | --spec SPEC.json)  (grammar matcher vs the llama.cpp oracle, tools/grammar_check.py)
  xtx prefill-check <gguf> --tokens .. [--layers ..] [--stream] [--ub U] [--dump DIR] [--prefill-only]
  KV cache (every model command): --kv-type f16|q8_0 (default f16), or -ctk/-ctv f16|q8_0 separately; --kv-rot on|off
            (Hadamard rotation of quantised K/V as llama.cpp, default on; env LLAMA_ATTN_ROT_DISABLE=1 = off)
  xtx bench-gemv <gguf> <tensor> [--experts N] [--tpr 4|8|16|32|all] [--nw 2|4|all] [--variant V|all] [--wgs N] [--f32x] [--with-quantize] [--hot] [--cold-mb MB] [--reps R] [--ms MS] [--warmup-ms MS] [--nb 1..4] [--rows R]";

fn main() -> Result<()> {
    let a: Vec<String> = std::env::args().collect();
    prefill::set_kv_fmt(prefill::KvFmt::from_args(&a)?);
    let pos: Vec<&str> = positional(&a);
    match pos.get(1).copied() {
        Some("info") => info(&a, pos[2]),
        Some("ls") => ls(&a, pos[2], pos.get(3).copied().unwrap_or("")),
        Some("q4-check") => qwen4::check_cmd(&a, pos[2]),
        Some("ple-rows") => qwen4::rows_cmd(&a, pos[2]),
        Some("ple-bench") => qwen4::bench_cmd(&a, pos[2]),
        Some("q4-forward") => q4cmd::forward(&a, pos[2]),
        Some("q4-sample-test") => q4cmd::sample_test(&a, pos[2]),
        Some("spec-tf") => q4cmd::spec_tf(&a, &a[2]),
        Some("dequant") => dequant(pos[2], pos[3], pos[4], pos.get(5).copied().unwrap_or("all"), pos.get(6).map(|s| s.parse().unwrap()).unwrap_or(0)),
        Some("gemv") => gemv(&a, pos[2], pos[3], pos[4], pos[5]),
        Some("bench-gemv") => bench_gemv(&a, pos[2], pos[3]),
        Some("bench-read") => bench_read(&a),
        Some("prof-calib") => prof::calib_cmd(&a),
        Some("prof-summary") => prof::summary_cmd(&a),
        Some("forward") => forward(&a, &a[2]),
        Some("decode-bench") if q4cmd::is_q4(&a[2]) => q4cmd::decode_bench(&a, &a[2]),
        Some("decode-bench") => decode_bench(&a, &a[2]),
        Some("tokenize") => gen::tokenize_cmd(&a, &a[2]),
        Some("chat-render") => gen::chat_render_cmd(&a, &a[2]),
        Some("generate") if q4cmd::is_q4(&a[2]) => q4cmd::generate(&a, &a[2]),
        Some("generate") => gen::generate(&a, &a[2]),
        Some("depth-bench") => gen::depth_bench(&a, &a[2]),
        Some("spec-trace") => gen::spec_trace(&a, &a[2]),
        Some("mtp-sim") => ndpol::mtp_sim(&a),
        Some("kv-eval") => gen::kv_eval(&a, &a[2]),
        Some("prefill-check") => prefill_check(&a, &a[2]),
        Some("prefill-split") => prefill_split(&a, &a[2]),
        Some("wmma-test") => ktest::wmma_test(&a),
        Some("gdn-chunk-test") => ktest::gdn_chunk_test(&a),
        Some("gemm-test") => ktest::gemm_test(&a, pos[2], pos[3]),
        Some("gemm-bench") => ktest::gemm_bench(&a, pos[2], pos[3]),
        Some("deq-check") => ktest::deq_check(&a),
        Some("fattn-test") => ktest::fattn_test(&a),
        Some("fattn-bench") => ktest::fattn_bench(&a),
        Some("prep-test") => ktest::prep_test(&a),
        Some("qsa-select-test") => ktest::qsa_select_test(&a),
        Some("idx-score-test") => ktest::idx_score_test(&a),
        Some("fdx-sel-test") => ktest::fdx_sel_test(&a),
        Some("hcpf-test") => ktest::hcpf_test(&a, pos[2]),
        Some("pfx-test") => ktest::pfx_test(&a),
        Some("wmma-rate") => ktest::wmma_rate(&a),
        Some("q8i8-bench") => ktest::q8i8_bench(&a, pos[2], pos[3]),
        Some("f16epi-test") => ktest::f16epi_test(&a),
        Some("argmax-bench") => ktest::argmax_bench(&a),
        Some("route-bench") => ktest::route_bench(&a),
        Some("gdn-bench") => ktest::gdn_bench(&a),
        Some("hostcache-bench") => ktest::hostcache_bench(&a),
        Some("moe-bench") => ktest::moe_bench(&a, &a[2]),
        Some("launch-bench") => ktest::launch_bench(&a),
        Some("nr-bench") => ktest::nr_bench(&a),
        Some("pf-bench") => ktest::pf_bench(&a),
        Some("anom-bench") => anom::bench(&a),
        Some("ic-bench") => ic::bench(&a),
        Some("serve") => server::serve(&a, &a[2]),
        Some("draft-vocab") => dvocab::cmd(&a, &a[2]),
        Some("draft-vocab-sim") => adapt::sim(&a, &a[2]),
        Some("draft-vocab-export") => adapt::export_cmd(&a, &a[2]),
        Some("parse-test") => server::parse_cmd(&a),
        Some("grammar-dump") | Some("grammar-test") => grammar::cmd(&a),
        Some("parse-stream") => toolparse::stream_cmd(&a),
        Some("chat4") => chat4::cmd(&a),
        Some("ngram-probe") => ngram::cmd(&a),
        Some("spec-check") => model::spec::spec_check(&a, &a[2]),
        Some("sample-test") => model::spec::sample_test(&a),
        Some("gemvb-test") => model::spec::gemvb_test(&a, &a[2]),
        Some("scsel-test") => dtest::scsel_test(&a),
        Some("gdno-test") => dtest::gdno_test(&a),
        _ => bail!("{USAGE}"),
    }
}

/// positional args: everything not an --option or its value (all options except --f32x/--hot take a value)
fn positional(a: &[String]) -> Vec<&str> {
    let mut v = vec![]; let mut i = 0;
    while i < a.len() {
        if a[i].starts_with("--") || ["-ctk", "-ctv"].contains(&a[i].as_str()) { i += if ["--f32x", "--hot", "--with-quantize", "--stream", "--no-graph", "--check", "--grouped", "--prefill-only", "--ignore-eos", "--margins", "--no-special", "--chat", "--no-think", "--raw", "--force", "--verbose", "--bench", "--fixup", "--jinja", "--log-requests", "--log-prompts", "--ident", "--no-merge", "--bf16", "--rdbw", "--act", "--prekv", "--stale", "--reset", "--icache", "--ic", "--kv", "--no-mmap", "--decode", "--ple-evict"].contains(&a[i].as_str()) { 1 } else { 2 }; continue; }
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
    let ga = GemvArgs { w: w.ptr, k: s.k, nrows: s.nrows, expert_stride: s.exp_bytes, ids: if experts.is_empty() { qk::null() } else { ids.ptr },
                        nslots, x_stride };
    let def = QKernels::default_cfg(t.qtype, s.k);
    let cfg = (opt(a, "--tpr").map(|v| v.parse().unwrap()).unwrap_or(def.0), opt(a, "--nw").map(|v| v.parse().unwrap()).unwrap_or(def.1),
               opt(a, "--variant").map(|v| v.parse().unwrap()).unwrap_or(def.2));
    if flag(a, "--f32x") || qk::is_float(t.qtype) {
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
    let f32x = flag(a, "--f32x") || qk::is_float(q);
    let nslots: usize = if s.nexp > 1 { opt(a, "--experts").map(|v| v.parse().unwrap()).unwrap_or(8) } else { 1 };
    if s.nexp > 1 && (nslots == 0 || s.nexp % nslots != 0) { bail!("--experts must divide n_expert={}", s.nexp); }
    let hot = flag(a, "--hot");
    let with_q = flag(a, "--with-quantize"); // quantize x before every GEMV (llama.cpp's per-node pattern)
    let reps: usize = opt(a, "--reps").map(|v| v.parse().unwrap()).unwrap_or(9);
    let warmup_ms: f64 = opt(a, "--warmup-ms").map(|v| v.parse().unwrap()).unwrap_or(300.0);
    let rep_ms: f64 = opt(a, "--ms").map(|v| v.parse().unwrap()).unwrap_or(40.0);
    let cold_bytes: usize = opt(a, "--cold-mb").map(|v| v.parse::<usize>().unwrap()).unwrap_or(512) << 20;
    let def = QKernels::default_cfg(q, s.k);
    let tprs: Vec<u32> = match opt(a, "--tpr") { Some("all") => qk::TPRS.to_vec(), Some(v) => v.split(',').map(|x| x.parse().unwrap()).collect(), None => vec![def.0] };
    let nws: Vec<u32> = match opt(a, "--nw") { Some("all") => qk::NWS.to_vec(), Some(v) => v.split(',').map(|x| x.parse().unwrap()).collect(), None => vec![def.1] };
    let unrs: Vec<u32> = match opt(a, "--variant") { Some("all") => qk::UNRS.to_vec(), Some(v) => v.split(',').map(|x| x.parse().unwrap()).collect(), None => vec![def.2] };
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

    let mut call = |i: usize, tpr: (u32, u32, u32)| -> Result<()> {
        let pos = i % positions;
        let (c, p) = (pos / nsets, pos % nsets);
        let ga = GemvArgs { w: wptr(c), k: s.k, nrows: s.nrows, expert_stride: s.exp_bytes,
                            ids: if s.nexp > 1 { unsafe { (ids.ptr as *mut u8).add(p * nslots * 4) as _ } } else { qk::null() }, nslots, x_stride: 0 };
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

fn forward(a: &[String], path: &str) -> Result<()> {
    let toks = tokens_arg(a, "--tokens");
    if toks.is_empty() { bail!("--tokens required"); }
    let g = Gguf::open(path)?;
    let h = Hip::new()?;
    let (layers, ctx, budget) = model_opts(a);
    let m = model::Model::new(&h, &g, layers, ctx, flag(a, "--stream"), budget)?;
    let top: usize = opt(a, "--top").map(|v| v.parse().unwrap()).unwrap_or(10);
    let dump_dir = opt(a, "--dump").map(|s| s.to_string());
    for (i, &t) in toks.iter().enumerate() {
        m.set_token(&h, t)?;
        m.launches.set(0);
        let t0 = std::time::Instant::now();
        match &dump_dir {
            Some(dir) => {
                let td = format!("{dir}/t{i}");
                std::fs::create_dir_all(&td)?;
                let hh = &h;
                let mut f = |name: &str, ptr: *mut std::ffi::c_void, n: usize| -> Result<()> {
                    hh.sync()?;
                    let mut v = vec![0u8; n * 4];
                    hh.d2h_ptr(&mut v, ptr)?;
                    std::fs::write(format!("{td}/{name}.f32"), &v)?;
                    Ok(())
                };
                m.step(&h, Some(&mut f))?;
            }
            None => m.step(&h, None)?,
        }
        h.sync()?;
        let lg = m.logits(&h)?;
        if let Some(dir) = &dump_dir { std::fs::write(format!("{dir}/t{i}/logits.f32"), as_bytes(&lg))?; }
        let next = m.read_i32(&h, "tok")?;
        println!("token {i} id {t} -> argmax {next} logit {:.4} ({} launches, {:.1} ms)", lg[next as usize], m.launches.get(), t0.elapsed().as_secs_f64() * 1e3);
        if i + 1 == toks.len() {
            let mut idx: Vec<usize> = (0..lg.len()).collect();
            idx.sort_by(|&x, &y| lg[y].partial_cmp(&lg[x]).unwrap());
            for &j in idx.iter().take(top) { println!("  {j:7} {:.4}", lg[j]); }
        }
    }
    Ok(())
}

fn decode_bench(a: &[String], path: &str) -> Result<()> {
    let g = Gguf::open(path)?;
    let h = Hip::new()?;
    let (layers, ctx, budget) = model_opts(a);
    let partial = layers.is_some();
    let m = model::Model::new_full(&h, &g, layers, ctx, false, budget, 0, 0, opt(a, "--vocab-limit").map(|v| v.parse().unwrap()))?;
    let profiling = match prof::path_from(a) { Some(pp) => { prof::init(&h, &pp, a)?; true } None => false };
    let prompt = { let p = tokens_arg(a, "--prompt"); if p.is_empty() { vec![760] } else { p } };
    let n: usize = opt(a, "--n").map(|v| v.parse().unwrap()).unwrap_or(64);
    if prompt.len() + n + 8 > ctx { bail!("ctx too small"); }
    let feed = |m: &model::Model| -> Result<()> {
        m.reset(&h)?;
        for &t in &prompt { m.set_token(&h, t)?; m.step(&h, None)?; }
        h.sync()
    };
    m.launches.set(0);
    feed(&m)?;
    let per_step = m.launches.get() / prompt.len();
    println!("launches per decode step: {per_step}{}", if partial { "  [PARTIAL MODEL: --layers subset, timings are not model tok/s]" } else { "" });
    let use_graph = !flag(a, "--no-graph");
    let graph = if use_graph {
        h.begin_capture()?; m.step(&h, None)?; let gr = h.end_capture()?; Some(gr)
    } else { None };
    let one = |m: &model::Model| -> Result<()> { match &graph { Some(gr) => h.graph_launch(gr), None => m.step(&h, None) } };
    if flag(a, "--check") {
        // greedy token sequence: eager vs the selected mode, read back after every step
        let mut seqs = vec![];
        for mode in 0..2 {
            feed(&m)?;
            let mut s = vec![m.read_i32(&h, "tok")?];
            for _ in 0..n { if mode == 0 { m.step(&h, None)?; } else { one(&m)?; } h.sync()?; s.push(m.read_i32(&h, "tok")?); }
            seqs.push(s);
        }
        println!("eager tokens: {:?}", seqs[0]);
        println!("{} tokens: {:?}", if use_graph { "graph" } else { "eager" }, seqs[1]);
        println!("check: {}", if seqs[0] == seqs[1] { "IDENTICAL" } else { "DIFFERENT" });
    }
    let (e0, e1) = (h.event()?, h.event()?);
    let mut res = vec![];
    for _ in 0..3 {
        feed(&m)?;
        for _ in 0..4.min(n) { one(&m)?; } // warmup (clocks)
        h.sync()?;
        let t0 = std::time::Instant::now();
        h.record(&e0)?;
        for _ in 0..n { one(&m)?; }
        h.record(&e1)?;
        let ms = h.elapsed(&e0, &e1)? as f64;
        let wall = t0.elapsed().as_secs_f64() * 1e3;
        res.push((ms, wall));
    }
    res.sort_by(|x, y| x.0.partial_cmp(&y.0).unwrap());
    let (ms, wall) = res[1];
    println!("decode {} tokens after a {}-token prompt ({}): median of 3 runs {:.3} ms/token GPU-event, {:.3} ms/token wall -> {:.1} tok/s{}",
             n, prompt.len(), if use_graph { "hipGraph" } else { "eager launches" }, ms / n as f64, wall / n as f64, 1000.0 * n as f64 / ms,
             if partial { "  [PARTIAL MODEL]" } else { "" });
    if profiling {
        // one more run of the same protocol with the profiler (a graph captured with stamps, or eager steps)
        feed(&m)?;
        prof::enable(true);
        let gp = if use_graph { h.begin_capture()?; m.step(&h, None)?; Some(h.end_capture()?) } else { None };
        let onep = |m: &model::Model| -> Result<()> { match &gp { Some(gr) => h.graph_launch(gr), None => m.step(&h, None) } };
        for _ in 0..4.min(n) { onep(&m)?; }
        prof::discard(&h)?;
        h.record(&e0)?;
        for _ in 0..n { onep(&m)?; }
        h.record(&e1)?;
        let pms = h.elapsed(&e0, &e1)? as f64 / n as f64;
        prof::harvest(&h)?;
        prof::enable(false);
        prof::seg_ref("decode step", ms / n as f64, &format!("decode-bench median of 3 runs x {n} steps ({}), hip events, no profiler", if use_graph { "graph" } else { "eager" }));
        prof::seg_prof_ms("decode step", pms);
        println!("decode (profiled): {pms:.3} ms/token GPU-event (unprofiled {:.3}, x{:.3})", ms / n as f64, pms * n as f64 / ms);
        if let Some(gr) = gp { h.graph_destroy(gr)?; }
        prof::finish(&h)?;
    }
    Ok(())
}

fn dumper<'a>(h: &'a Hip, dir: String) -> impl FnMut(&str, *mut std::ffi::c_void, usize) -> Result<()> + 'a {
    std::fs::create_dir_all(&dir).unwrap();
    move |name: &str, ptr: *mut std::ffi::c_void, n: usize| -> Result<()> {
        h.sync()?;
        let mut v = vec![0u8; n * 4];
        h.d2h_ptr(&mut v, ptr)?;
        std::fs::write(format!("{dir}/{name}.f32"), &v)?;
        Ok(())
    }
}

fn logit_cmp(a: &[f32], b: &[f32]) -> String {
    let am = |v: &[f32]| v.iter().enumerate().fold((0, f32::MIN), |m, (i, &x)| if x > m.1 { (i, x) } else { m }).0;
    let num: f64 = a.iter().zip(b).map(|(x, y)| ((x - y) as f64).powi(2)).sum();
    let den: f64 = b.iter().map(|y| (*y as f64).powi(2)).sum();
    let top = |v: &[f32]| { let mut i: Vec<usize> = (0..v.len()).collect(); i.sort_by(|&x, &y| v[y].partial_cmp(&v[x]).unwrap()); i.truncate(10); i };
    let (ta, tb) = (top(a), top(b));
    format!("argmax {} vs {} top10 overlap {}/10 relL2 {:.2e}", am(a), am(b), ta.iter().filter(|x| tb.contains(x)).count(), (num / den).sqrt())
}

/// prefill the tokens (ubatch --ub) and compare the last token's logits and per-layer hidden states with the
/// token-by-token decode path of the same model; dumps under --dump DIR/{prefill,decode}
fn prefill_check(a: &[String], path: &str) -> Result<()> {
    let mut toks = tokens_arg(a, "--tokens");
    if let Some(n) = opt(a, "--filler") { let n: usize = n.parse()?; toks = (0..n).map(|i| 1000 + ((i * 7919) % 100_000) as i32).collect(); }
    if toks.is_empty() { bail!("--tokens required"); }
    let g = Gguf::open(path)?;
    let h = Hip::new()?;
    let (layers, ctx, budget) = model_opts(a);
    let ub: usize = opt(a, "--ub").map(|v| v.parse().unwrap()).unwrap_or(512);
    let m = model::Model::new_ub(&h, &g, layers, ctx, flag(a, "--stream"), budget, ub)?;
    let dir = opt(a, "--dump").unwrap_or("out/pcheck").to_string();
    let t0 = std::time::Instant::now();
    if flag(a, "--reset") { m.reset(&h)?; }
    { let mut f = dumper(&h, format!("{dir}/prefill")); m.prefill(&h, &toks, Some(&mut f))?; }
    h.sync()?;
    let lp = m.logits(&h)?;
    std::fs::write(format!("{dir}/prefill/logits.f32"), as_bytes(&lp))?;
    println!("prefill {} tokens: argmax {} ({:.1} ms incl. dumps), pos after {}", toks.len(), m.read_i32(&h, "tok")?, t0.elapsed().as_secs_f64() * 1e3, m.pos(&h)?);
    if flag(a, "--prefill-only") { return Ok(()); }
    m.reset(&h)?;
    for (i, &t) in toks.iter().enumerate() {
        m.set_token(&h, t)?;
        if i + 1 == toks.len() { let mut f = dumper(&h, format!("{dir}/decode")); m.step(&h, Some(&mut f))?; } else { m.step(&h, None)?; }
    }
    h.sync()?;
    let ld = m.logits(&h)?;
    std::fs::write(format!("{dir}/decode/logits.f32"), as_bytes(&ld))?;
    println!("decode argmax {}", m.read_i32(&h, "tok")?);
    println!("last-token logits prefill vs decode: {}", logit_cmp(&lp, &ld));
    Ok(())
}

/// Opt 10: prefill split invariance. Prefill a prompt from token 0 (pieces of --piece tokens, default 4*ub, as the server)
/// vs. with stops at --at a1,a2,... where the recurrent state is snapshotted and restored (restore_from + set_pos +
/// write_pend, exactly as a prompt-cache resume), then compare the last-token logits, every GDN layer's state + conv
/// ring, the MTP pending h and the KV bytes of every attention layer (first differing key position per layer).
///   xtx prefill-split MODEL --text-file F | --filler N [--at A,B] [--piece P] [--ub U] [--ctx C] [--layers L] [--stream] [--mtp]
fn prefill_split(a: &[String], path: &str) -> Result<()> {
    let g = Gguf::open(path)?;
    let tk = tokenizer::Tokenizer::from_gguf(&g)?;
    let mut toks = match opt(a, "--text-file") { Some(f) => tk.encode(&std::fs::read_to_string(f)?, true), None => vec![] };
    if let Some(n) = opt(a, "--filler") { let n: usize = n.parse()?; toks = (0..n).map(|i| 1000 + ((i * 7919) % 100_000) as i32).collect(); }
    if let Some(n) = opt(a, "--n") { toks.truncate(n.parse()?); }
    if toks.len() < 2 { bail!("--text-file or --filler required"); }
    let n = toks.len();
    let h = Hip::new()?;
    let (layers, ctx, budget) = model_opts(a);
    let ub: usize = opt(a, "--ub").map(|v| v.parse().unwrap()).unwrap_or(512);
    let piece: usize = opt(a, "--piece").map(|v| v.parse().unwrap()).unwrap_or(4 * ub);
    let mtp = flag(a, "--mtp");
    let m = model::Model::new_full(&h, &g, layers, ctx, flag(a, "--stream"), budget, ub, if mtp { 4 } else { 1 }, opt(a, "--vocab-limit").map(|v| v.parse().unwrap()))?;
    let cuts: Vec<usize> = opt(a, "--at").map(|v| v.split(',').map(|x| x.parse().unwrap()).filter(|&c: &usize| c > 0 && c < n - 1).collect()).unwrap_or_default();
    let sc = h.alloc(m.n_gdn.max(1) * model::RING * 8192 * 4)?; let ss = h.alloc(m.n_gdn.max(1) * model::GSTATE * 4)?;
    let ddir = opt(a, "--dump").map(|s| s.to_string());
    let run = |cuts: &[usize], prekv: Option<&Vec<Vec<u8>>>| -> Result<(Vec<f32>, Vec<u8>, Vec<u8>, Vec<u8>, Vec<Vec<u8>>)> {
        m.reset(&h)?;
        // --prekv: the KV cache starts with the scratch run's values (as a server's stale KV past the resume point)
        if let Some(kv) = prekv { for ((p, _), v) in m.kv_regions(n).into_iter().zip(kv) { h.h2d_ptr(p, v)?; } }
        let mut at = 0;
        let tag = if cuts.is_empty() { "scratch" } else { "resumed" };
        for &c in cuts.iter().chain([n - 1].iter()) {
            for p in toks[at..c].chunks(piece) {
                match &ddir { Some(d) => { let mut f = dumper(&h, format!("{d}/{tag}")); m.prefill(&h, p, Some(&mut f))?; } None => m.prefill(&h, p, None)? }
            }
            at = c;
            if c < n - 1 {
                let pend = if m.has_mtp() { m.read_pend(&h)? } else { vec![] };
                m.snapshot_into(&h, &sc, &ss)?;
                // (the live state is never reused: a resume restores the snapshot; KV before c stays)
                m.restore_from(&h, &sc, &ss)?; m.set_pos(&h, c)?;
                if m.has_mtp() { m.write_pend(&h, &pend)?; }
            }
        }
        m.prefill(&h, &toks[n - 1..], None)?;
        h.sync()?;
        let lg = m.logits(&h)?;
        let pend = if m.has_mtp() { m.read_pend(&h)? } else { vec![] };
        m.snapshot_into(&h, &sc, &ss)?;
        let mut c = vec![0u8; sc.bytes]; h.d2h(&mut c, &sc)?;
        let mut s = vec![0u8; ss.bytes]; h.d2h(&mut s, &ss)?;
        let kv = m.kv_regions(n).into_iter().map(|(p, len)| { let mut v = vec![0u8; len]; h.d2h_ptr(&mut v, p).map(|_| v) }).collect::<Result<Vec<_>>>()?;
        Ok((lg, c, s, pend, kv))
    };
    let t0 = std::time::Instant::now();
    let r0 = run(&[], None)?;
    let t1 = t0.elapsed().as_secs_f64();
    // --stale: the resumed run starts on a cache full of other (finite, realistic) values: the scratch KV rotated by
    // 4 KiB (as a server's KV holding an earlier, longer conversation past the resume point)
    let stale: Vec<Vec<u8>> = r0.4.iter().map(|v| { let mut w = v.clone(); let k = 4096.min(w.len()); w.rotate_left(k); w }).collect();
    let r1 = run(&cuts, if flag(a, "--prekv") { Some(&r0.4) } else if flag(a, "--stale") { Some(&stale) } else { None })?;
    println!("prefill-split: {n} tokens, ub {ub}, piece {piece}, cuts {cuts:?}, {} GDN + {} attention layers{} ({t1:.1} s per prefill)", m.n_gdn, m.n_attn, if m.has_mtp() { " + MTP" } else { "" });
    let ne = |a: &[u8], b: &[u8]| a.iter().zip(b).position(|(x, y)| x != y);
    let gl = model::GSTATE * 4; let cl = model::RING * 8192 * 4;
    let bad_s: Vec<usize> = (0..m.n_gdn).filter(|&l| r0.2[l * gl..(l + 1) * gl] != r1.2[l * gl..(l + 1) * gl]).collect();
    // conv ring: only the slots of the last 3 positions are ever read (gdn_ring_b writes 3 per call; older slots are stale)
    let slot = |l: usize, q: usize| (l * cl + (q & 7) * 8192 * 4)..(l * cl + ((q & 7) + 1) * 8192 * 4);
    let bad_c: Vec<usize> = (0..m.n_gdn).filter(|&l| (1..=3).any(|d| r0.1[slot(l, n - d)] != r1.1[slot(l, n - d)])).collect();
    println!("logits identical: {} ({})", r0.0 == r1.0, logit_cmp(&r0.0, &r1.0));
    println!("GDN state differs in GDN layers {bad_s:?}; conv ring differs in {bad_c:?}; MTP pending identical: {}", r0.3 == r1.3);
    let per = r0.4.len() / (m.n_attn + m.has_mtp() as usize).max(1);
    for (i, (x, y)) in r0.4.iter().zip(&r1.4).enumerate() {
        if let Some(o) = ne(x, y) { println!("KV region {i} (attention layer {}, part {}): first difference at byte {o} (16-key tile from key {})", i / per.max(1), i % per.max(1), o / 8192 * 16); }
    }
    let ok = r0.0 == r1.0 && bad_s.is_empty() && bad_c.is_empty() && r0.3 == r1.3 && r0.4 == r1.4;
    println!("prefill-split: {}", if ok { "IDENTICAL" } else { "DIFFERENT" });
    Ok(())
}

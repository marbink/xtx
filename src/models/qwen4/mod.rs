//! Qwen4-35B-A3B (GGUF arch qwen4exp): hyper-parameters and tensor map (hparams), weights, buffers and forward pass
//! (model, with the speculative decoder model/spec.rs and the multi-slot batch model/batch.rs), PLE host gather (ple),
//! prefill kernels launch code (big4), bench and test commands (cmd), chat template (chat), tool grammar (grammar), the
//! HTTP engine (serve) and the offline n-gram probe (ngram).
pub mod big4;
pub mod chat;
pub mod cmd;
pub mod consts;
pub mod grammar;
pub mod hparams;
pub mod model;
pub mod ngram;
pub mod opts;
pub mod ple;
pub mod serve;
pub mod serve_impl;
pub mod vision;

use crate::core::engine::ModelEntry;
/// The registry entry of Qwen4 (src/models/mod.rs). The command names and flags are those of the tools and of the
/// reference trees (for example tools/ab_compare.sh calls `q4-forward`); do not rename them.
pub static ENTRY: ModelEntry = ModelEntry {
    arch: "qwen4exp",
    family: "qwen4",
    usage: USAGE,
    commands: &[
        ("q4-check", |a| hparams::check_cmd(a, crate::positional(a)[2])),
        ("ple-rows", |a| hparams::rows_cmd(a, crate::positional(a)[2])),
        ("ple-bench", |a| hparams::bench_cmd(a, crate::positional(a)[2])),
        ("q4-nll", |a| cmd::nll(a, crate::positional(a)[2])),
        ("q4-forward", |a| cmd::forward(a, crate::positional(a)[2])),
        ("q4-sample-test", |a| cmd::sample_test(a, crate::positional(a)[2])),
        ("spec-tf", |a| cmd::spec_tf(a, &a[2])),
        ("decode-bench", |a| cmd::decode_bench(a, &a[2])),
        ("batch-test", |a| { let pos = crate::positional(a); if pos.len() > 2 { cmd::batch_test(a, pos[2]) } else { anyhow::bail!("usage: xtx batch-test <gguf> ...") } }),
        ("generate", |a| cmd::generate(a, &a[2])),
        ("chat4", chat::cmd),
        ("ngram-probe", ngram::cmd),
        ("vit-test", vision::vit::test_cmd),
        ("parse-stream", chat::parse_stream_cmd),
    ],
    serve: serve::serve_entry,
};
const USAGE: &str = "  xtx q4-check <gguf> [--ple SHARD]                 (Qwen4 / qwen4exp: hparams + tensor map check)
  xtx ple-rows <gguf> --tokens a,b,.. [--out E.f32] (Qwen4 PLE n-gram hash rows per token; --out: gathered f32 embedding)
  xtx q4-nll <gguf> --files a,b,.. [--from 256] [--out F] (mean next-token NLL and top-1 per file of token ids: compare two model files)
  xtx ple-bench <gguf> [--n 4096] [--threads 1,4,16] [--no-mmap]   (PLE row gather latency: O_DIRECT reads, mmap)
  xtx q4-sample-test <gguf> [--samples N] [--mtp N] [--temp T --top-k K ...] [model opts]   (Qwen4 sampled-serving distribution check)
  xtx spec-tf <gguf> --tokens-file F (--depths D1,D2,.. | --prompt-len P) [--n 256] [--mtp 2[,a3,..]] [--runs 3] [--no-plain] [--make-text OUT]
                  [--json OUT] [--ctx C] [--ub 2048] [--budget-mb MB] [DRAFT] [--ngram]   (Qwen4: teacher-forced speculative decoding)
  xtx batch-test <gguf> [--np 3] [--depths 256,32768,65536] [--tokens-file F] [--n 32] [--ctx 131072] [--kv-pool-tokens P] [--ub 2048] [--no-sampled]
  xtx q4-forward <gguf> --tokens ids [--decode] [--dump DIR] [--names a,b] [--layers ..] [--stream] [--ple on|off|auto]
  xtx decode-bench <gguf> [--prompt id0,id1,.. | --tokens-file F] [--n N] [--runs R] [--pp-reps R] [--ctx C] [--ub 2048] [--mtp N] [DRAFT]
  xtx generate <gguf> --prompt-file F [--chat|--json] [--no-think] --n N [--ctx C] [--ub U] [--ignore-eos] [--mtp N] [DRAFT] [--ngram]
  xtx ngram-probe --model GGUF --set REPLAY.json [--k 2,3,4] [--d 4,8] [--no-history] [--json OUT]
  xtx chat4 --model GGUF --cases F.json [--no-protect] | parse-stream --q4 --model GGUF --body B.json --text F";

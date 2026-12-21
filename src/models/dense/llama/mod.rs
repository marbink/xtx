//! Llama 3 (GGUF arch `llama`, validation model Llama-3.2-1B-Instruct Q8_0) in the dense family: the registry entry and
//! the Llama 3 chat format. The forward pass is the plain dense graph of models/dense/model.rs. Everything of this model
//! is listed in manifests/llama32.manifest.
pub mod chat;

use super::{cmd, serve};
use crate::core::engine::ModelEntry;
/// The registry entry of llama (src/models/mod.rs).
pub static ENTRY: ModelEntry = ModelEntry {
    arch: "llama",
    family: super::FAMILY,
    usage: USAGE,
    commands: &[
        ("dense-check", |a| cmd::check(a, crate::positional(a).get(2).copied().unwrap_or(""))),
        ("dense-chat", |a| cmd::chat(a, crate::positional(a).get(2).copied().unwrap_or(""))),
        ("dense-forward", |a| cmd::forward(a, crate::positional(a).get(2).copied().unwrap_or(""))),
        ("generate", |a| cmd::generate(a, crate::positional(a).get(2).copied().unwrap_or(""))),
        ("decode-bench", |a| cmd::decode_bench(a, crate::positional(a).get(2).copied().unwrap_or(""))),
        ("dense-gemv-sweep", super::gemv_sweep::sweep),
    ],
    serve: serve::serve_entry,
};
const USAGE: &str = "  xtx dense-check <gguf> [--layout]                 (dense / llama: hparams, tensor map, weight plan; --layout prints the layout lines)
  xtx dense-chat <gguf> (--body B.json | --cases F.json)   (Llama 3 chat format: prompt tokens of a request body; per body of a list: text, tokens)
  xtx dense-forward <gguf> [--tokens ids | --tokens-file F] [--last N] [--dump DIR] [--ctx C] [--ub U] [--layout-out FILE]
                  (eager teacher-forced decode steps, logits of the last N positions; without tokens: engine layout vs plan, no GPU)
  xtx generate <gguf> (--tokens ids | --prompt-file F [--chat [--date D]] | --greedy-ref FILE) [--last-dec 1] [--out-json F] [--n 64] [--ctx C] [--ub U] [--no-graph] [--ignore-eos]
                  (dense: greedy decode, hipGraph replay; --greedy-ref: reference check and graph = eager check)
  xtx decode-bench <gguf> [--prompt ids | --tokens-file F [--prompt-len L] | --depth D] [--n 128] [--runs 3] [--ctx C] [--ub U]   (dense: prefill and decode tok/s; --ub U: batched prefill)
  xtx dense-gemv-sweep <gguf> TENSOR[+TENSOR..] [...] [--out F.json] [--reps 7] [--ms 30] [--cold-mb 512]   (GEMV configs with a verified output; GPU)";

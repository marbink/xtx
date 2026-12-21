//! Dense decoder family (docs/REFACTOR_PLAN.md section 10): GGUF arch `llama` (validation model Llama-3.2-1B-Instruct) and,
//! as a second registry entry, `muse-glimmer` (section 11; stage 1: hyper-parameters, tensor map, weight plan).
//! Stage 1 (no GPU): hyper-parameters and tensor map (hparams), the pure weight plan (weights), the Llama 3 chat format
//! (chat) and the commands `dense-check` and `dense-chat` (cmd). Stage 2: the kernels of kernels/models/dense (kernels), the
//! model on the GPU and its forward pass (model), `dense-forward`, `generate`, `decode-bench` (cmd). The server glue (stage 3) is serve.rs.
pub mod chat;
pub mod cmd;
pub mod hparams;
pub mod kernels;
pub mod model;
pub mod muse_chat;
pub mod serve;
pub mod weights;

use crate::core::engine::ModelEntry;
/// The registry entry of the dense family (src/models/mod.rs).
pub static ENTRY: ModelEntry = ModelEntry {
    arch: "llama",
    family: "dense",
    usage: USAGE,
    commands: &[
        ("dense-check", |a| cmd::check(a, crate::positional(a).get(2).copied().unwrap_or(""))),
        ("dense-chat", |a| cmd::chat(a, crate::positional(a).get(2).copied().unwrap_or(""))),
        ("dense-forward", |a| cmd::forward(a, crate::positional(a).get(2).copied().unwrap_or(""))),
        ("generate", |a| cmd::generate(a, crate::positional(a).get(2).copied().unwrap_or(""))),
        ("decode-bench", |a| cmd::decode_bench(a, crate::positional(a).get(2).copied().unwrap_or(""))),
    ],
    serve: serve::serve_entry,
};
/// The registry entry of Muse-Glimmer (arch `muse-glimmer`): the same family module, the graph options in
/// `hparams::Variant::Muse`. Stage 1 (no GPU): `dense-check` and `dense-chat` (models/dense/muse_chat.rs). Stage 2.3:
/// `dense-forward` (eager decode steps, model::DenseModel::record_muse). Stage 2.4: `generate` and `decode-bench` (graph
/// decode). Stage 2.5: the batched prefill (`--ub U`). `xtx serve`: single slot, tools refused, no KV ring (serve.rs).
pub static MUSE_ENTRY: ModelEntry = ModelEntry {
    arch: "muse-glimmer",
    family: "dense",
    usage: MUSE_USAGE,
    commands: &[
        ("dense-check", |a| cmd::check(a, crate::positional(a).get(2).copied().unwrap_or(""))),
        ("dense-chat", |a| cmd::chat(a, crate::positional(a).get(2).copied().unwrap_or(""))),
        ("dense-forward", |a| cmd::forward(a, crate::positional(a).get(2).copied().unwrap_or(""))),
        ("generate", |a| cmd::generate(a, crate::positional(a).get(2).copied().unwrap_or(""))),
        ("decode-bench", |a| cmd::decode_bench(a, crate::positional(a).get(2).copied().unwrap_or(""))),
    ],
    serve: serve::serve_entry,
};
const MUSE_USAGE: &str = "  xtx dense-check <muse-glimmer gguf> [--layout]   (muse-glimmer: hparams, tensor map, weight plan)
  xtx dense-chat <muse-glimmer gguf> (--body B.json | --cases F.json)   (Muse-Glimmer chat format: prompt text and tokens)
  xtx dense-forward <muse-glimmer gguf> [--tokens ids | --tokens-file F] [--last N] [--dump DIR] [--ctx C] [--ub U] [--no-ring] [--layout-out FILE]
                  (eager teacher-forced decode steps; --ub U: batched prefill; without tokens: engine layout vs plan, no GPU)
  xtx generate <muse-glimmer gguf> (--tokens ids | --tokens-file F | --prompt-file F [--chat [--date D]] | --greedy-ref FILE) [--out-json F] [--n 64] [--ctx C] [--ub U] [--no-graph] [--check-eager] [--ignore-eos]
                  (greedy decode, hipGraph replay; the prompt as decode steps, or batched with --ub U)
  xtx decode-bench <muse-glimmer gguf> [--prompt ids | --tokens-file F | --depth D] [--n 128] [--runs 3] [--ctx C] [--ub U] [--profile F.json]   (prefill and decode tok/s; --profile: per-kernel profile of n more steps)
  xtx serve <muse-glimmer gguf> [-c C] [-ub U]   (single slot, tools refused, no KV ring)";
const USAGE: &str = "  xtx dense-check <gguf> [--layout]                 (dense / llama: hparams, tensor map, weight plan; --layout prints the layout lines)
  xtx dense-chat <gguf> (--body B.json | --cases F.json)   (Llama 3 chat format: prompt tokens of a request body; per body of a list: text, tokens)
  xtx dense-forward <gguf> [--tokens ids | --tokens-file F] [--last N] [--dump DIR] [--ctx C] [--ub U] [--layout-out FILE]
                  (eager teacher-forced decode steps, logits of the last N positions; without tokens: engine layout vs plan, no GPU)
  xtx generate <gguf> (--tokens ids | --prompt-file F [--chat [--date D]] | --greedy-ref FILE) [--last-dec 1] [--out-json F] [--n 64] [--ctx C] [--ub U] [--no-graph] [--ignore-eos]
                  (dense: greedy decode, hipGraph replay; --greedy-ref: reference check and graph = eager check)
  xtx decode-bench <gguf> [--prompt ids | --tokens-file F [--prompt-len L] | --depth D] [--n 128] [--runs 3] [--ctx C] [--ub U]   (dense: prefill and decode tok/s; --ub U: batched prefill)";

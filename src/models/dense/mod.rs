//! Dense decoder family (docs/REFACTOR_PLAN.md section 10): GGUF arch `llama` (validation model Llama-3.2-1B-Instruct).
//! Stage 1 (no GPU): hyper-parameters and tensor map (hparams), the pure weight plan (weights), the Llama 3 chat format
//! (chat) and the commands `dense-check` and `dense-chat` (cmd). Stage 2: the kernels of kernels/models/dense (kernels), the
//! model on the GPU and its forward pass (model), `dense-forward`, `generate`, `decode-bench` (cmd). The server glue is stage 3.
pub mod chat;
pub mod cmd;
pub mod hparams;
pub mod kernels;
pub mod model;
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
    serve: |_, _| anyhow::bail!("xtx serve: the dense model has no engine yet (docs/REFACTOR_PLAN.md section 10, stage 3)"),
};
const USAGE: &str = "  xtx dense-check <gguf> [--layout]                 (dense / llama: hparams, tensor map, weight plan; --layout prints the layout lines)
  xtx dense-chat <gguf> (--body B.json | --cases F.json)   (Llama 3 chat format: prompt tokens of a request body; per body of a list: text, tokens)
  xtx dense-forward <gguf> [--tokens ids | --tokens-file F] [--last N] [--dump DIR] [--ctx C] [--ub U] [--layout-out FILE]
                  (eager teacher-forced decode steps, logits of the last N positions; without tokens: engine layout vs plan, no GPU)
  xtx generate <gguf> (--tokens ids | --prompt-file F [--chat [--date D]] | --greedy-ref FILE) [--n 64] [--ctx C] [--ub U] [--no-graph] [--ignore-eos]
                  (dense: greedy decode, hipGraph replay; --greedy-ref: reference check and graph = eager check)
  xtx decode-bench <gguf> [--prompt ids | --tokens-file F [--prompt-len L] | --depth D] [--n 128] [--runs 3] [--ctx C] [--ub U]   (dense: prefill and decode tok/s; --ub U: batched prefill)";

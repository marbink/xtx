//! Dense decoder family (docs/REFACTOR_PLAN.md section 10): GGUF arch `llama` (validation model Llama-3.2-1B-Instruct).
//! Stage 1 (no GPU): hyper-parameters and tensor map (hparams), the pure weight plan (weights), the Llama 3 chat format
//! (chat) and the commands `dense-check` and `dense-chat` (cmd). The forward pass, the kernels in kernels/models/dense and the server glue are stage 2 and 3.
pub mod chat;
pub mod cmd;
pub mod hparams;
// the launch code of kernels/models/dense; the forward pass (stage 2 step 3) is its first non-test user
#[allow(dead_code)]
pub mod kernels;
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
    ],
    serve: |_, _| anyhow::bail!("xtx serve: the dense model has no engine yet (docs/REFACTOR_PLAN.md section 10, stage 3)"),
};
const USAGE: &str = "  xtx dense-check <gguf> [--layout]                 (dense / llama: hparams, tensor map, weight plan; --layout prints the layout lines)
  xtx dense-chat <gguf> (--body B.json | --cases F.json)   (Llama 3 chat format: prompt tokens of a request body; per body of a list: text, tokens)";

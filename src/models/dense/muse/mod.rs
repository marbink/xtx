//! Muse-Glimmer (GGUF arch `muse-glimmer`) in the dense family: the registry entry, the hyper-parameter variant
//! (hparams), the chat format (chat), the kernels of the code object dense_muse (kernels) and the forward pass
//! (forward: decode step and batched prefill). Everything of this
//! model is listed in manifests/muse.manifest.
pub mod chat;
pub mod dflash;
pub mod forward;
pub mod hparams;
pub mod kernels;
pub mod kvq8;
pub mod spec;
pub mod tools;

use super::{cmd, serve};
use crate::core::engine::ModelEntry;
/// The registry entry of Muse-Glimmer (arch `muse-glimmer`): the same family module, the graph options in
/// `hparams::Variant::Muse`. Stage 1 (no GPU): `dense-check` and `dense-chat` (models/dense/muse_chat.rs). Stage 2.3:
/// `dense-forward` (eager decode steps, model::DenseModel::record_muse). Stage 2.4: `generate` and `decode-bench` (graph
/// decode). Stage 2.5: the batched prefill (`--ub U`). `xtx serve`: 1 to 4 slots, KV rings when they save memory (serve.rs).
pub static ENTRY: ModelEntry = ModelEntry {
    arch: "muse-glimmer",
    family: super::FAMILY,
    usage: USAGE,
    commands: &[
        ("dense-check", |a| cmd::check(a, crate::positional(a).get(2).copied().unwrap_or(""))),
        ("dense-chat", |a| cmd::chat(a, crate::positional(a).get(2).copied().unwrap_or(""))),
        ("dense-forward", |a| cmd::forward(a, crate::positional(a).get(2).copied().unwrap_or(""))),
        ("generate", |a| cmd::generate(a, crate::positional(a).get(2).copied().unwrap_or(""))),
        ("decode-bench", |a| cmd::decode_bench(a, crate::positional(a).get(2).copied().unwrap_or(""))),
        ("dense-gemv-sweep", super::gemv_sweep::sweep),
        ("muse-parse", tools::parse_cmd),
    ],
    serve: serve::serve_entry,
};
const USAGE: &str = "  xtx dense-check <muse-glimmer gguf> [--layout]   (muse-glimmer: hparams, tensor map, weight plan)
  xtx dense-chat <muse-glimmer gguf> (--body B.json | --cases F.json)   (Muse-Glimmer chat format: prompt text and tokens)
  xtx dense-forward <muse-glimmer gguf> [--tokens ids | --tokens-file F] [--last N] [--dump DIR] [--ctx C] [--ub U] [--no-ring] [--layout-out FILE]
                  (eager teacher-forced decode steps; --ub U: batched prefill; without tokens: engine layout vs plan, no GPU)
  xtx generate <muse-glimmer gguf> (--tokens ids | --tokens-file F | --prompt-file F [--chat [--date D]] | --greedy-ref FILE) [--out-json F] [--n 64] [--ctx C] [--ub U] [--no-graph] [--check-eager] [--ignore-eos]
                  (greedy decode, hipGraph replay; the prompt as decode steps, or batched with --ub U)
  xtx decode-bench <muse-glimmer gguf> [--prompt ids | --tokens-file F | --depth D] [--n 128] [--runs 3] [--ctx C] [--ub U] [--profile F.json]   (prefill and decode tok/s; --profile: per-kernel profile of n more steps)
  xtx serve <muse-glimmer gguf> [-c C] [-ub U]   [-np N] [-md DRAFTER]   (XTX_DENSE_KV_RING=off: no KV rings)
  xtx muse-parse <muse-glimmer gguf> --cases F.json   (output format check: grammar, parser state after each token; no GPU)
  xtx dense-gemv-sweep <gguf> TENSOR[+TENSOR..] [...] [--out F.json] [--reps 7] [--ms 30] [--cold-mb 512]   (GEMV configs with a verified output; GPU)";

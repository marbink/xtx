//! Model modules (docs/REFACTOR_PLAN.md section 2.1). Each model owns its forward pass, kernels launch code, state layout,
//! speculative decoding and chat format. Models: one registry line each (below); manifests/<name>.manifest lists their files.
pub mod dense;
pub mod qwen4; // @model qwen4

/// The model registry: one entry per GGUF architecture (core::engine::ModelEntry). A new model adds its module above
/// and one line here; `main` finds the model of a command or of `xtx serve` through it.
/// A line that belongs to one model ends with `@model <name>` (manifests/<name>.manifest, tools/model_remove_check.sh).
pub static REGISTRY: &[&crate::core::engine::ModelEntry] = &[
    &qwen4::ENTRY, // @model qwen4
    &dense::llama::ENTRY, // @model llama32
    &dense::muse::ENTRY, // @model muse
];

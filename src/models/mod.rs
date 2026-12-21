//! Model modules (docs/REFACTOR_PLAN.md section 2.1). Each model owns its forward pass, kernels launch code, state layout,
//! speculative decoding and chat format. Models: Qwen4 (qwen4exp) and the dense family (llama, muse-glimmer).
pub mod dense;
pub mod qwen4;

/// The model registry: one entry per GGUF architecture (core::engine::ModelEntry). A new model adds its module above
/// and one line here; `main` finds the model of a command or of `xtx serve` through it.
pub static REGISTRY: &[&crate::core::engine::ModelEntry] = &[&qwen4::ENTRY, &dense::ENTRY, &dense::MUSE_ENTRY];

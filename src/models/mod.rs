//! Model modules (docs/REFACTOR_PLAN.md section 2.1). Each model owns its forward pass, kernels launch code, state layout,
//! speculative decoding and chat format. Qwen4 is the only model today.
pub mod qwen4;

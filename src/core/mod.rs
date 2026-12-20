//! Model-agnostic core (docs/REFACTOR_PLAN.md section 2.1): HIP runtime, launch trace, profiler, GGUF reader, quantised
//! GEMV library, GEMM / attention launchers, paged KV pool and shared policy helpers. Some files still hold Qwen4 parts
//! (mixed modules: prefill, kvpool, shared); later phases move them to src/models/.
pub mod gguf;
pub mod hip;
pub mod kvpool;
pub mod prefill;
pub mod prof;
pub mod quant;
pub mod shared;
pub mod trace;

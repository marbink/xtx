//! Model-agnostic core (docs/REFACTOR_PLAN.md section 2.1): HIP runtime, launch trace, profiler, GGUF reader, quantised
//! GEMV library, GEMM / attention launchers, paged KV pool, RoPE frequency helpers, tokenizer, chat helpers (GBNF, output parser),
//! host speculative-decoding policies and shared policy helpers. Some files still hold Qwen4 parts
//! (mixed modules: prefill, kvpool, shared); later phases move them to src/models/.
pub mod chat;
pub mod engine;
pub mod gemm;
pub mod gguf;
pub mod hip;
pub mod kvpool;
pub mod opts;
pub mod prefill;
pub mod prof;
pub mod quant;
pub mod rope;
// used by the dense model (next commit)
#[allow(dead_code)]
pub mod sampler;
pub mod serve;
pub mod shared;
pub mod spec;
pub mod tok;
pub mod trace;

//! Model-agnostic core (docs/REFACTOR_PLAN.md section 2.1): HIP runtime, launch trace, profiler, GGUF reader, quantised
//! GEMV library, GEMM / attention launchers, paged KV pool, RoPE frequency helpers, tokenizer, chat helpers (GBNF, output parser),
//! host speculative-decoding policies and shared policy helpers. Some files still hold Qwen4 parts
//! (mixed modules: prefill, kvpool, shared); later phases move them to src/models/.
pub mod chat;
pub mod engine;
pub mod gguf;
pub mod hip;
pub mod kvpool;
pub mod opts;
pub mod prefill;
pub mod prof;
pub mod quant;
// first user: models/dense (the next commits); until then only the Tier 0 tests call it
#[allow(dead_code)]
pub mod rope;
pub mod serve;
pub mod shared;
pub mod spec;
pub mod tok;
pub mod trace;

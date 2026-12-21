//! Test suite (compiled only for `cargo test`). See docs/TESTING.md.
//!
//! Tier 0 (CPU only, no model, no GPU; runs with plain `cargo test`):
//!   gguf_t    GGUF parsing, metadata, tensor directory, splits, PLE shards (synthetic files)
//!   quant_t   CPU reference dequantisation (qref.rs) against gguf-py fixtures (tests/ref/quant_fixtures.json)
//!   tok_t     byte-level BPE tokenizer on a synthetic vocabulary; real-vocabulary goldens when the model GGUF exists
//!   chat_t    Qwen4 chat-template rendering goldens (tests/ref/chat4_render.json)
//!   dense_t   dense family: hyper-parameters, tensor map, weight plan (synthetic files; Llama 3.2 1B model-gated)
//!   dense_chat_t  Llama 3 chat template against llama.cpp upstream (tests/ref/llama32_chat_cases.json)
//!   muse_chat_t   Muse-Glimmer chat template against llama.cpp upstream (tests/ref/muse_chat_cases.json)
//!   rope_t    RoPE frequency helpers: llama3 factors against a GGUF tensor
//!   ngram_t   n-gram / suffix drafter against a brute-force reference
//!   kvpool_t  paged-KV pool: random operation sequences against invariants
//!   kvfmt_t   KV cache byte sizes with a head-dim parameter
//!   gemm_t    the kernel names of the GEMM-only loader (core/gemm.rs) exist in the kernel resource baseline
//!   (server JSON shapes: src/testsuite/server_t.rs, included from server.rs because the types are private there)
//! Tier 1 (GPU, #[ignore]; `cargo test --release -- --ignored --test-threads=1 gpu_`):
//!   gpu_t     kernel parity against the CPU references, small guarded sizes
//!   dense_gpu_t  the dense kernels (embedding, RMSNorm, RoPE + KV store, SwiGLU, add, decode attention), guarded buffers
pub mod util;
pub mod qref;
mod gguf_t;
mod quant_t;
pub mod tok_t;
mod chat_t;
mod dense_t;
mod dense_chat_t;
mod muse_chat_t;
mod rope_t;
mod ngram_t;
mod kvpool_t;
mod kvfmt_t;
mod gemm_t;
mod gpu_t;
mod dense_gpu_t;

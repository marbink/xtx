//! Qwen4-35B-A3B (GGUF arch qwen4exp): hyper-parameters and tensor map (hparams), weights, buffers and forward pass
//! (model, with the speculative decoder model/spec.rs and the multi-slot batch model/batch.rs), PLE host gather (ple),
//! prefill kernels launch code (big4), bench and test commands (cmd), chat template (chat), tool grammar (grammar), the
//! HTTP engine (serve) and the offline n-gram probe (ngram).
pub mod big4;
pub mod chat;
pub mod cmd;
pub mod consts;
pub mod engine;
pub mod grammar;
pub mod hparams;
pub mod model;
pub mod ngram;
pub mod opts;
pub mod ple;
pub mod serve;

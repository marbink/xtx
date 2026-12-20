//! HTTP server: request parsing, handlers, SSE and the `Eng` engine boundary (http.rs, ex server.rs) and the /stats page
//! (stats.rs). The Qwen4 engine behind it is src/models/qwen4/serve.rs (P4 moves its generic scheduler parts here).
pub mod cache;
pub mod engine;
pub mod http;
pub mod policy;
pub mod stats;

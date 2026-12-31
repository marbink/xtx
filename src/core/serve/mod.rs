//! The server: the HTTP layer (http.rs, ex server.rs), the /stats page (stats.rs), and the generic engine behind it:
//! `engine.rs` (the model traits, `Engine<M>`, the single-slot path), `sched.rs` (multi-slot scheduler, swap), `cache.rs`
//! (snapshot pool and host-RAM cache), `policy.rs` (pure policies with their tests). A model implements the traits and
//! gives its load sequence (src/models/<model>/serve.rs); everything else is shared.
pub mod anthropic;
pub mod boot;
pub mod cache;
pub mod engine;
pub mod hsnap;
pub mod http;
pub mod media;
pub mod policy;
pub mod sched;
pub mod stats;

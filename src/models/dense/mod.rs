//! Dense decoder family (docs/REFACTOR_PLAN.md sections 10 and 11): the shared dense engine and one sub-module per model.
//! Shared: hyper-parameters and tensor map (hparams), the pure weight plan (weights), the kernels of kernels/models/dense
//! (kernels), the model on the GPU with the plain dense forward pass (model), the chat format list (chat), the commands
//! (cmd) and the server glue (serve). One sub-module per model (its registry entry, chat format and, when it has graph
//! options, its variant, kernels and forward pass; everything that is deleted with the model: manifests/<name>.manifest).
//! A line of a shared file that belongs to one model ends with the marker `@model <name>`; a block of lines is framed by
//! `@model <name> begin` and `@model <name> end` (tools/model_remove_check.sh removes them with the model).
pub mod chat;
pub mod cmd;
pub mod gemv_sweep;
pub mod hparams;
pub mod kernels;
pub mod llama; // @model llama32
pub mod model;
pub mod muse; // @model muse
pub mod serve;
pub mod weights;

/// the family name of the dense registry entries (core::engine::ModelEntry::family)
pub const FAMILY: &str = "dense";

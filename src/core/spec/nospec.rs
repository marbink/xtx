//! C6 (docs/REFACTOR_PLAN.md 10.3, 10.5): the speculative part of `ServeModel` for a model without a draft head. The
//! engine keeps `spec: Option<M::Spec>` as `None` and branches on `has_mtp()`, so it never builds a round driver and never
//! calls the speculative methods; a model without speculative decoding implements them with `no_spec!(Type)`:
//! `Round = Spec = NoSpec` (no value of it is ever made), `Draft = ()`, `has_mtp() = false`, the draft vocabulary
//! methods do nothing, and the methods that only a speculative round calls return an error. The generic engine code is
//! not changed, so a model with speculative decoding runs the same code as before.
use crate::core::engine::{SpecDecode, SpecRound};
use crate::core::hip::Hip;
use crate::core::serve::engine::ServeSpec;
use anyhow::{bail, Result};

/// the round driver type of a model without speculative decoding: construction fails, so no value of it exists
#[allow(dead_code)] // until the first model without speculative decoding uses no_spec! (next commit)
pub struct NoSpec;

/// the draft-count cost model of a model without speculative decoding (never read)
#[allow(dead_code)]
pub const NO_SPEC_COST: crate::core::spec::ndpol::CostModel =
    crate::core::spec::ndpol::CostModel { c0: 1.0, c1_full: 0.0, c1_compact: 0.0, cpos: 0.0, prior: 0.0, min: 0, min_from: 0 };

impl<M: ?Sized> SpecRound<M> for NoSpec {
    fn new(_m: &M, _h: &Hip, _nd: usize, _graphs: bool) -> Result<Self> { bail!("this model has no speculative decoding") }
    fn warmup(&mut self, _m: &M, _h: &Hip) -> Result<usize> { Ok(0) }
    fn round(&mut self, _m: &M, _h: &Hip, _hist: &[i32], _pending: i32, _forced: Option<&[i32]>) -> Result<(Vec<i32>, i32)> {
        bail!("this model has no speculative decoding")
    }
    fn destroy(self, _h: &Hip) -> Result<()> { Ok(()) }
}

impl<M: SpecDecode + ?Sized> ServeSpec<M> for NoSpec {
    fn last_nd(&self) -> usize { 0 }
    fn last_ng(&self) -> bool { false }
    fn begin_request(&mut self) {}
    fn record_response(&mut self, _out: &[i32]) {}
    fn ngram_stats(&self) -> Option<String> { None }
    fn ngram_tot(&self) -> Option<[u64; 4]> { None }
    fn draft_mut(&mut self) -> Option<&mut M::Draft> { None }
    fn draft(&self) -> Option<&M::Draft> { None }
    const BMAX: usize = 1;
    fn max_draft(&self) -> usize { 0 }
}

/// `no_spec!(Type)`: `SpecDecode` and `DraftVocab` of a model without speculative decoding (see the module text)
#[macro_export]
macro_rules! no_spec {
    ($t:ty) => {
        impl $crate::core::engine::SpecDecode for $t {
            type Round = $crate::core::spec::nospec::NoSpec;
            type Draft = ();
            const COST: $crate::core::spec::ndpol::CostModel = $crate::core::spec::nospec::NO_SPEC_COST;
            fn has_mtp(&self) -> bool { false }
            fn spec_start(&self, _h: &$crate::core::hip::Hip) -> anyhow::Result<()> { Ok(()) }
            fn spec_end(&self, _h: &$crate::core::hip::Hip) -> anyhow::Result<()> { Ok(()) }
            fn spec_fixup(&self, _h: &$crate::core::hip::Hip, _nd: usize, _n: usize, _k: usize, _tok: i32) -> anyhow::Result<()> {
                anyhow::bail!("this model has no speculative decoding")
            }
            fn verify_logits(&self, _h: &$crate::core::hip::Hip, _row: usize) -> anyhow::Result<Vec<f32>> {
                anyhow::bail!("this model has no speculative decoding")
            }
            fn spec_stats(&self, _h: &$crate::core::hip::Hip) -> anyhow::Result<(u64, u64)> { Ok((0, 0)) }
        }
        impl $crate::core::spec::dvocab::DraftVocab for $t {
            fn draft_prompt(&self, _h: &$crate::core::hip::Hip, _d: Option<&mut ()>, _prompt: &[i32]) -> anyhow::Result<()> { Ok(()) }
            fn draft_set(&self, _h: &$crate::core::hip::Hip, _d: Option<&mut ()>, _ids: &[i32]) -> anyhow::Result<()> { Ok(()) }
            fn draft_set_base(&self, _d: Option<&mut ()>, _base: Vec<u32>) {}
        }
    };
}

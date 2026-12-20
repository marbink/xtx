//! Qwen4's implementation of the core model traits (src/core/engine.rs). Each method delegates to the existing `Q4`
//! method; nothing here launches a kernel of its own, so the GPU work and its order stay as before.
//!
//! Decode step plan: PLE off = one graph (part 0, the whole step); PLE on = graph A (part 1: embedding + the layers
//! before the PLE layer), the host PLE row gather of the token, graph B (part 2: the PLE layer onwards). Graph variants:
//! 0 = full QSA, 1 = the QSA short-context path (`qsa_short`).
use crate::core::engine::{Decode, Model, StepPlan};
use crate::core::hip::Hip;
use crate::models::qwen4::model::Q4;
use anyhow::Result;

impl Model for Q4<'_> {
    #[inline]
    fn graphs_ok(&self) -> bool { !self.stream }
}

impl Decode for Q4<'_> {
    const VARIANTS: usize = 2;
    #[inline]
    fn step_plan(&self) -> StepPlan { if self.ple_on() { StepPlan { a: 1, hook: Some((0, 2)) } } else { StepPlan { a: 0, hook: None } } }
    #[inline]
    fn warmup_variants(&self) -> &'static [usize] { if self.qsa { &[0, 1] } else { &[0] } }
    #[inline]
    fn variant(&self) -> usize { self.qsa_short.get() as usize }
    #[inline]
    fn set_variant(&self, v: usize) { self.qsa_short.set(v != 0); }
    #[inline]
    fn begin_step(&self, h: &Hip, seq: &[i32]) -> Result<usize> {
        self.ensure_pages(h, 0, (seq.len() + self.pos_shift.get()).min(self.ctx))?;
        Ok(self.set_short_for(seq.len().saturating_sub(1)) as usize)
    }
    #[inline]
    fn record(&self, h: &Hip, part: u32) -> Result<()> { self.step_part(h, part, None) }
    #[inline]
    fn host_hook(&self, _h: &Hip, _hook: u32, seq: &[i32]) -> Result<()> { self.ple_rows(seq) }
    #[inline]
    fn hook_name(&self, _hook: u32) -> &'static str { "ple_gather" }
}

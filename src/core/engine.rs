//! The model interface of the core (docs/REFACTOR_PLAN.md section 2.2, decision D1: coarse traits).
//!
//! A model records its own forward pass. The core sees one call per decode step, prefill chunk or speculative round,
//! never one per layer or kernel. The traits are generic and resolved at compile time (monomorphised): the per-token
//! path has no `dyn` call. `dyn` is used only at the registry and the HTTP boundary.
//!
//! `Decoder` is the generic decode driver: it captures the graphs of the model's step plan once (on first use or at
//! warm-up) and replays them; between two graphs it runs the model's host hook (for example a host-side table gather).
use crate::core::hip::{Event, Graph, Hip};
use crate::core::prof;
use anyhow::Result;

/// What every model gives the core.
pub trait Model {
    /// hipGraph capture is possible (false in an eager debug mode of the model)
    fn graphs_ok(&self) -> bool;
}

/// The work of one decode step: graph part `a`; with a host hook, then the hook and graph part `b`
/// (for example: part 1, a host table gather, part 2). The parts are recorded by `Decode::record`, the hook runs in
/// `Decode::host_hook` while the GPU works on part `a`. A fixed shape (not a list of segments): the driver then has
/// the same branches as the model-specific driver it replaces, and no loop over segments in the per-token path.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StepPlan { pub a: u32, pub hook: Option<(u32, u32)> }

/// Plain decode: one token per step.
pub trait Decode: Model {
    /// number of graph variants of the step (for example a short-context path next to the full path)
    const VARIANTS: usize;
    /// the plan of one step, fixed after load
    fn step_plan(&self) -> StepPlan;
    /// the variants that warm-up captures, in capture order
    fn warmup_variants(&self) -> &'static [usize];
    /// the variant of the next launches, and the setter that warm-up uses to capture each variant
    fn variant(&self) -> usize;
    fn set_variant(&self, v: usize);
    /// host work before the step of the token `seq.last()` (`seq` = the whole history with it): KV pages, the variant
    /// of this step. Returns the variant.
    fn begin_step(&self, h: &Hip, seq: &[i32]) -> Result<usize>;
    /// issue the launches of one graph part (inside a capture, or eagerly without graphs)
    fn record(&self, h: &Hip, part: u32) -> Result<()>;
    /// run the host hook of the plan; `seq` as in `begin_step`
    fn host_hook(&self, h: &Hip, hook: u32, seq: &[i32]) -> Result<()>;
    /// profiler label of a host hook (`prof::host_ms`)
    fn hook_name(&self, hook: u32) -> &'static str;
}

/// Decode driver for generate / decode-bench / the server: one token per step, hipGraph replay. Graphs are captured per
/// variant on first use (part `a`, then part `b`). With a host hook: graph `a` runs, the hook runs while the GPU works
/// on it, then graph `b`. Greedy (the step ends with the model's own sampling).
/// The type is not generic: its methods are (static dispatch). Use one Decoder with one model.
pub struct Decoder {
    /// per variant: [graph a, graph b], captured on first use
    graphs: Vec<[Option<Graph>; 2]>, use_graphs: bool,
    /// with a host hook: hook time per step (us); whether graph `a` was still running on the GPU when the hook finished
    /// (= the hook was hidden behind it); GPU time of graph `a` per step (ms, events)
    pub gather_us: Vec<f64>, pub hidden: Vec<bool>, pub a_ms: Vec<f64>,
    ev: Option<(Event, Event)>, pending_ev: bool,
}
impl Decoder {
    pub fn new<M: Decode>(m: &M, h: &Hip, graphs: bool) -> Result<Self> {
        let ev = if m.step_plan().hook.is_some() { Some((h.event()?, h.event()?)) } else { None };
        let mut g = Vec::with_capacity(M::VARIANTS);
        g.resize_with(M::VARIANTS, || [None, None]);
        Ok(Decoder { graphs: g, use_graphs: graphs && m.graphs_ok(), gather_us: vec![], hidden: vec![], a_ms: vec![], ev, pending_ev: false })
    }
    fn ensure<M: Decode>(&mut self, m: &M, h: &Hip, v: usize) -> Result<()> {
        if !self.use_graphs || self.graphs[v][0].is_some() { return Ok(()); }
        let cap = |part: u32| -> Result<Graph> {
            h.begin_capture()?;
            let r = m.record(h, part);
            let g = h.end_capture()?;
            if let Err(e) = r { let _ = h.graph_destroy(g); return Err(e); }
            Ok(g)
        };
        let plan = m.step_plan();
        self.graphs[v][0] = Some(cap(plan.a)?);
        if let Some((_, b)) = plan.hook { self.graphs[v][1] = Some(cap(b)?); }
        Ok(())
    }
    /// Pre-capture the decode graphs of every warm-up variant without executing them. Returns the number captured.
    pub fn warmup<M: Decode>(&mut self, m: &M, h: &Hip) -> Result<usize> {
        if !self.use_graphs { return Ok(0); }
        let prev = m.variant();
        let mut n = 0usize;
        for &v in m.warmup_variants() {
            if self.graphs[v][0].is_none() {
                m.set_variant(v);
                self.ensure(m, h, v)?;
                n += if m.step_plan().hook.is_some() { 2 } else { 1 };
            }
        }
        m.set_variant(prev);
        Ok(n)
    }
    pub fn clear(&mut self) { self.gather_us.clear(); self.hidden.clear(); self.a_ms.clear(); self.pending_ev = false; }
    /// One decode step for the token of the model's input (= seq.last(), seq = the whole history with it). Returns after
    /// the step's work is enqueued; with a host hook, after the hook is done and graph `b` is enqueued. With a host hook,
    /// the caller synchronises before the next step (the next hook needs the sampled token).
    pub fn step<M: Decode>(&mut self, m: &M, h: &Hip, seq: &[i32]) -> Result<()> {
        let v = m.begin_step(h, seq)?;
        self.ensure(m, h, v)?;
        let plan = m.step_plan();
        let Some((hook, b)) = plan.hook else {
            return match &self.graphs[v][0] { Some(g) => h.graph_launch(g), None => m.record(h, plan.a) };
        };
        let (e0, e1) = self.ev.as_ref().unwrap();
        if self.pending_ev { if let Ok(ms) = h.elapsed(e0, e1) { self.a_ms.push(ms as f64); } }
        h.record(e0)?;
        match &self.graphs[v][0] { Some(g) => h.graph_launch(g)?, None => m.record(h, plan.a)? }
        h.record(e1)?;
        let t0 = std::time::Instant::now();
        m.host_hook(h, hook, seq)?;
        let us = t0.elapsed().as_secs_f64() * 1e6;
        self.hidden.push(!h.event_done(e1)?);
        self.pending_ev = true;
        self.gather_us.push(us);
        if prof::on() { prof::host_ms(m.hook_name(hook), us / 1e3); }
        match &self.graphs[v][1] { Some(g) => h.graph_launch(g), None => m.record(h, b) }
    }
    pub fn destroy(mut self, h: &Hip) -> Result<()> {
        // the order of the old model-specific driver: every graph a, then every graph b
        for i in 0..2 { for gs in self.graphs.iter_mut() { if let Some(g) = gs[i].take() { h.graph_destroy(g)?; } } }
        Ok(())
    }
}

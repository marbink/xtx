//! The model interface of the core (docs/REFACTOR_PLAN.md section 2.2, decision D1: coarse traits).
//!
//! A model records its own forward pass. The core sees one call per decode step, prefill chunk or speculative round,
//! never one per layer or kernel. The traits are generic and resolved at compile time (monomorphised): the per-token
//! path has no `dyn` call. `dyn` is used only at the registry and the HTTP boundary.
//!
//! `Decoder` is the generic decode driver: it captures the graphs of the model's step plan once (on first use or at
//! warm-up) and replays them; between two graphs it runs the model's host hook (for example a host-side table gather).
//!
//! Optional capabilities: `SpecDecode` (speculative rounds with a single-slot round driver `SpecRound`), the multi-slot
//! drivers `BatchStep` (decode steps) and `BatchRound` (speculative rounds), `DeviceSampling` (sampled serving on the device) and `SlotState` (per-slot state regions for snapshots and host
//! swap). The drivers are model types; the core gives their interface and the request / result types.
use crate::core::gguf;
use crate::core::hip::{Event, Graph, Hip};
use crate::core::serve::http::ServeCfg;
use crate::core::prof;
use crate::core::shared::spec::Sampling;
use crate::core::spec::ndpol::CostModel;
use anyhow::{bail, Result};
use std::ffi::c_void;

/// A model command of the CLI (bench, test and tool commands): the whole argument list in, as `main` got it.
pub type Cmd = fn(&[String]) -> Result<()>;
/// One model of the registry (src/models/mod.rs), keyed by the GGUF `general.architecture`. Cold path: function
/// pointers, called once per process. Inside, the model calls its generic code with its own type (static dispatch).
pub struct ModelEntry {
    /// GGUF general.architecture
    pub arch: &'static str,
    /// a short name for logs and errors
    pub family: &'static str,
    /// the usage lines of the model commands (`xtx` without a known command prints them)
    pub usage: &'static str,
    /// the model commands: name, function. A name can be in more than one entry; the model file then selects the entry
    pub commands: &'static [(&'static str, Cmd)],
    /// `xtx serve`: the model's engine behind the HTTP layer (core::serve::http)
    pub serve: fn(&[String], &ServeCfg) -> Result<()>,
}
/// the registry entry of an architecture
pub fn lookup(reg: &[&'static ModelEntry], arch: &str) -> Result<&'static ModelEntry> {
    match reg.iter().find(|e| e.arch == arch) {
        Some(e) => Ok(e),
        None => bail!("unsupported model architecture `{arch}` (this build knows: {})", reg.iter().map(|e| e.arch).collect::<Vec<_>>().join(", ")),
    }
}
/// the registry entry of a model file (reads only the GGUF metadata up to general.architecture)
pub fn lookup_file(reg: &[&'static ModelEntry], path: &str) -> Result<&'static ModelEntry> { lookup(reg, &gguf::read_arch(path)?) }
/// the model command `name`: None when no entry has it. With a readable model file the entry of its architecture is
/// used (an error if that model has no such command); without one, the only entry that has the command.
pub fn find_command(reg: &[&'static ModelEntry], name: &str, model: Option<&str>) -> Result<Option<Cmd>> {
    let has = |e: &ModelEntry| e.commands.iter().find(|c| c.0 == name).map(|c| c.1);
    let cands: Vec<&ModelEntry> = reg.iter().copied().filter(|e| has(e).is_some()).collect();
    if cands.is_empty() { return Ok(None); }
    if let Some(arch) = model.and_then(|p| gguf::read_arch(p).ok()) {
        return match cands.iter().find(|e| e.arch == arch) {
            Some(e) => Ok(has(e)),
            None => bail!("model architecture `{arch}`: the command `{name}` is a command of {} only", cands.iter().map(|e| e.arch).collect::<Vec<_>>().join(", ")),
        };
    }
    if cands.len() > 1 { bail!("command `{name}`: give the model file (it is a command of {})", cands.iter().map(|e| e.arch).collect::<Vec<_>>().join(", ")); }
    Ok(has(cands[0]))
}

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
    /// the input token and position of the next step (host to device)
    fn set_token(&self, h: &Hip, t: i32) -> Result<()>;
    fn set_pos(&self, h: &Hip, pos: usize) -> Result<()>;
    /// logits of the last step or prefill token (device to host, after a synchronisation)
    fn logits(&self, h: &Hip) -> Result<Vec<f32>>;
    /// the token of the last step (host-mapped copy, valid after the step is complete)
    fn host_tok(&self) -> i32;
}

/// Speculative decoding: draft tokens, verify them in one batch, accept a prefix (exact: the emitted tokens equal plain
/// decoding). One round = one call of the round driver.
pub trait SpecDecode: Decode {
    /// the single-slot round driver (graphs per draft count, draft-count policy, optional n-gram drafts)
    type Round: SpecRound<Self>;
    /// a reduced draft head (a smaller LM head for the drafts), when the model has one
    type Draft;
    /// round-cost model of the adaptive draft-count policy (core/spec/ndpol.rs)
    const COST: CostModel;
    /// the model has the draft block (the speculative paths need it)
    fn has_mtp(&self) -> bool;
    /// start of speculative decoding after a prefill or a plain step; end: the state back to the plain-decode layout
    fn spec_start(&self, h: &Hip) -> Result<()>;
    fn spec_end(&self, h: &Hip) -> Result<()>;
    /// grammar correction after a round of nd drafts that accepted n: keep k < n drafts and make `tok` the pending token
    fn spec_fixup(&self, h: &Hip, nd: usize, n: usize, k: usize, tok: i32) -> Result<()>;
    /// logits row `row` of the last verify batch
    fn verify_logits(&self, h: &Hip, row: usize) -> Result<Vec<f32>>;
    /// (drafted, accepted) since spec_start
    fn spec_stats(&self, h: &Hip) -> Result<(u64, u64)>;
}
/// The single-slot round driver of a model `M`.
pub trait SpecRound<M: ?Sized>: Sized {
    fn new(m: &M, h: &Hip, nd: usize, graphs: bool) -> Result<Self>;
    /// pre-capture the round graphs of every active draft count; returns the number captured
    fn warmup(&mut self, m: &M, h: &Hip) -> Result<usize>;
    /// one round after the history `hist` with the pending token `pending` (forced: drafts given by the caller, for
    /// example n-gram drafts); returns (emitted tokens, the next pending token)
    fn round(&mut self, m: &M, h: &Hip, hist: &[i32], pending: i32, forced: Option<&[i32]>) -> Result<(Vec<i32>, i32)>;
    fn destroy(self, h: &Hip) -> Result<()>;
}

/// One active sequence's next decode token of a multi-slot step.
pub struct SlotReq<'a> { pub slot: usize, pub tok: i32, pub pos: usize, pub seq: &'a [i32], pub sampled: bool }
/// One active sequence's speculative round of a multi-slot round.
pub struct SpecReq<'a> { pub slot: usize, pub pending: i32, pub pos: usize, pub hist: &'a [i32], pub sampled: bool }
/// Per-slot result of a multi-slot round: emitted tokens, next pending token, drafts verified and accepted, first verify row.
pub struct SpecOut { pub emitted: Vec<i32>, pub next: i32, pub nd: usize, pub nacc: usize, pub tok_off: usize }

/// The multi-slot (continuous batching) step driver of a model `M`. (A trait `BatchDecode` that names a model's driver
/// types, as in the plan's sketch, comes with its first generic user, the server engine of phase P4: an unused trait
/// is a compiler warning.)
pub trait BatchStep<M: ?Sized>: Sized {
    fn new(m: &M, h: &Hip, graphs: bool) -> Result<Self>;
    /// pre-capture the step graphs of every batch size and mode; returns the number captured
    fn warmup(&mut self, m: &M, h: &Hip) -> Result<usize>;
    /// one decode step of every request (one token each); returns the next token of each
    fn step(&mut self, m: &M, h: &Hip, reqs: &[SlotReq]) -> Result<Vec<i32>> { self.step_opt(m, h, reqs, false) }
    /// as `step`; `ingest_spec`: also feed the draft block (the slots then continue with speculative rounds)
    fn step_opt(&mut self, m: &M, h: &Hip, reqs: &[SlotReq], ingest_spec: bool) -> Result<Vec<i32>>;
    fn destroy(self, h: &Hip) -> Result<()>;
}
/// The multi-slot speculative round driver of a model `M`.
pub trait BatchRound<M: SpecDecode + ?Sized>: Sized {
    fn new(m: &M, h: &Hip, graphs: bool) -> Result<Self>;
    fn warmup(&mut self, m: &M, h: &Hip, dh: Option<&M::Draft>) -> Result<usize>;
    /// one round of every request with nd drafts each
    fn round(&mut self, m: &M, h: &Hip, reqs: &[SpecReq], nd: usize, dh: Option<&M::Draft>) -> Result<Vec<SpecOut>>;
    /// grammar correction of one slot after a round (see SpecDecode::spec_fixup)
    fn fixup_slot(&mut self, m: &M, h: &Hip, slot: usize, n_acc: usize, k_keep: usize, sampled: bool) -> Result<()>;
    /// the slot's recurrent state back to the plain-decode layout; forget the slot's layout
    fn sync_slot_bank0(&mut self, m: &M, h: &Hip, slot: usize) -> Result<()>;
    fn reset_slot_par(&mut self, slot: usize);
    fn destroy(self, h: &Hip) -> Result<()>;
}

/// Sampled serving on the device (temperature, top-k / top-p / min-p, penalties, grammar resample).
pub trait DeviceSampling: Model {
    /// sampling parameters of the slot's next generation; returns whether the slot samples (false: greedy argmax path)
    fn set_sampling_slot(&self, h: &Hip, slot: usize, s: &Sampling) -> Result<bool>;
    /// grammar resample: mask the row (None = the decode logits, Some(r) = verify row r) with `bits`, sample at `pos`
    fn masked_sample_slot(&self, h: &Hip, slot: usize, row: Option<usize>, bits: &[u32], pos: usize) -> Result<i32>;
    /// penalty history of the slot = the last tokens of `toks`
    fn set_hist_slot(&self, h: &Hip, slot: usize, toks: &[i32]) -> Result<()>;
    /// after the prefill of the whole prompt: the first token from the prefill logits (window = prompt); returns it
    fn sample_first_slot(&self, h: &Hip, slot: usize, prompt: &[i32]) -> Result<i32>;
    /// plain decode, sampled: before the step keep the input token for the penalty window; after the step sample the logits
    fn sample_pre(&self, h: &Hip) -> Result<()>;
    fn sample_tok(&self, h: &Hip) -> Result<()>;
}

/// Per-slot state: what a snapshot or a host-RAM copy of a sequence holds.
pub trait SlotState: Model {
    /// recurrent state regions of the slot (device pointer, bytes)
    fn state_regions_slot(&self, slot: usize) -> Vec<(*mut c_void, usize)>;
    /// position-indexed cache regions of the slot's first `pos` tokens (KV and the model's other caches)
    fn kv_regions_slot(&self, slot: usize, pos: usize) -> Vec<(*mut c_void, usize)>;
    /// clear the slot (state, position, pages)
    fn reset_slot(&self, h: &Hip, slot: usize) -> Result<()>;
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

//! Integrated profiler (`--profile FILE.json` / env XTX_PROFILE=FILE.json; see DESIGN.md "Profiler").
//!
//! Method (chosen by measurement, see DESIGN.md): every kernel launch is followed by a one-wave stamp kernel
//! (kernels/prof.hip xtx_stamp) that appends [site id, wall_clock64, payload] to a device log. Stamps are ordinary
//! launches, so they are captured into hipGraphs too: graphs stay on, clocks stay real (no profiler interposition, no
//! per-dispatch completion signals). The interval between two consecutive stamps is (stamp exec + boundary) + (kernel +
//! boundary); the empty stamp-to-stamp interval d0 is calibrated at start, so a launch's attributed time = interval - d0
//! = its kernel time plus ONE boundary, i.e. exactly what the launch costs in the unprofiled stream. The payload carries
//! the data-dependent part of a launch's bytes (routed expert ids, KV position, prefill expert cursor), read by the stamp
//! after the kernel ran.
//! Cost when off: one relaxed atomic load per launch / tag call; no extra launches, syncs or allocations.
//! Attribution: segment (graph / eager region), phase, layer, layer type, role, kernel, quant from the tag context
//! (phase / layer guards + the `op` annotation of the launch site). Bytes / FLOPs of weight-reading kernels come from
//! the tensor sizes and quant types; roofline targets use the measured read ceiling and WMMA peak (prof-calib).
use crate::hip::{Args, DevBuf, Hip, Kernel, Module};
use anyhow::{bail, Context, Result};
use serde_json::{json, Value};
use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

pub const SCHEMA: &str = "xtx-prof/1";
const SEG_BIT: u32 = 0x8000_0000;
const MAX_SAMPLES: usize = 8192;

static ON: AtomicBool = AtomicBool::new(false);
static ST: Mutex<Option<Prof>> = Mutex::new(None);

/// profiling active (one relaxed load: the only cost of every hook when off)
#[inline(always)]
pub fn on() -> bool { ON.load(Ordering::Relaxed) }
static SESSION: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
/// 0 when off, else the id of the profiler session: graphs captured with stamps bake in the log pointer and the site
/// ids of their session, so graph caches key on this (a later session captures its own graphs)
pub fn session_key() -> u32 { if on() { SESSION.load(Ordering::Relaxed) } else { 0 } }

/// data-dependent byte count of a launch, resolved from the stamp payload
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum Dyn {
    #[default]
    None,
    /// routed experts: payload = expert ids of all slots; bytes += distinct(ids) * ex (weights of one expert slot)
    Experts { ex: u64 },
    /// attention: payload = position of the first query token; keys = pos + nt; bytes += keys * per_key,
    /// flops = fpk * nt * (pos + (nt + 1) / 2) (causal), depth bucket = pos
    /// sep: the nt tokens read separate key sets of pos + 1 keys each (QSA scratch per token in the MTP verify)
    Kv { per_key: u64, nt: u32, fpk: f64, sep: bool },
    /// prefill grouped GEMM: payload = moe cursor[256] (end row per expert after the scatter); bytes += experts with rows * ex
    Cursor { ex: u64 },
}

/// annotation of the launches inside an `op` scope (the first launch owns the bytes / flops)
#[derive(Clone, Copy, Debug)]
pub struct Op {
    pub role: &'static str, pub ltype: &'static str, pub quant: &'static str, pub bytes: u64, pub flops: f64, pub ntok: u32,
    pub dynk: Dyn, pub src: *const c_void, pub n: u32,
}
impl Op {
    pub fn new(role: &'static str) -> Self {
        Op { role, ltype: "", quant: "", bytes: 0, flops: 0.0, ntok: 1, dynk: Dyn::None, src: std::ptr::null(), n: 0 }
    }
    pub fn lt(mut self, l: &'static str) -> Self { self.ltype = l; self }
    pub fn q(mut self, q: &'static str) -> Self { self.quant = q; self }
    pub fn bytes(mut self, b: u64) -> Self { self.bytes = b; self }
    pub fn flops(mut self, f: f64) -> Self { self.flops = f; self }
    pub fn tok(mut self, n: usize) -> Self { self.ntok = n as u32; self }
    /// routed experts: `ids` (device int[n]) read after the launch
    pub fn experts(mut self, ex: u64, ids: *mut c_void, n: usize) -> Self { self.dynk = Dyn::Experts { ex }; self.src = ids; self.n = n as u32; self }
    pub fn kv(mut self, per_key: u64, nt: usize, fpk: f64, posp: *mut c_void) -> Self {
        self.dynk = Dyn::Kv { per_key, nt: nt as u32, fpk, sep: false }; self.src = posp; self.n = 1; self.ntok = nt as u32; self
    }
    /// nt tokens, each over its own pos + 1 keys (pos = *posp, the first token's; the MTP verify's per-token QSA scratch)
    pub fn kv_sep(mut self, per_key: u64, nt: usize, fpk: f64, posp: *mut c_void) -> Self {
        self.dynk = Dyn::Kv { per_key, nt: nt as u32, fpk, sep: true }; self.src = posp; self.n = 1; self.ntok = nt as u32; self
    }
    pub fn cursor(mut self, ex: u64, cur: *mut c_void) -> Self { self.dynk = Dyn::Cursor { ex }; self.src = cur; self.n = 256; self }
}

/// scope guards (restore the previous tag on drop); inert when profiling is off
pub struct Guard(u8, &'static str, i32, &'static str);
impl Drop for Guard {
    fn drop(&mut self) {
        if self.0 == 0 { return; }
        if let Some(p) = ST.lock().unwrap().as_mut() {
            match self.0 { 1 => p.phase = self.1, 2 => { p.layer = self.2; p.lkind = self.3; } 3 => if p.op_gen == self.2 as u32 { p.op = None; p.op_used = false; }, _ => {} }
        }
    }
}
pub fn phase(ph: &'static str) -> Guard {
    if !on() { return Guard(0, "", 0, ""); }
    let mut g = ST.lock().unwrap();
    let Some(p) = g.as_mut() else { return Guard(0, "", 0, "") };
    let old = std::mem::replace(&mut p.phase, ph);
    Guard(1, old, 0, "")
}
/// layer index (-1 = none) and its kind ("gdn", "attn", "mtp")
pub fn layer(il: i32, kind: &'static str) -> Guard {
    if !on() { return Guard(0, "", 0, ""); }
    let mut g = ST.lock().unwrap();
    let Some(p) = g.as_mut() else { return Guard(0, "", 0, "") };
    let (ol, ok) = (p.layer, p.lkind);
    p.layer = il; p.lkind = kind;
    Guard(2, "", ol, ok)
}
/// annotate the launches of one operation (closure evaluated only when profiling)
pub fn op(f: impl FnOnce() -> Op) -> Guard {
    if !on() { return Guard(0, "", 0, ""); }
    let o = f();
    let mut g = ST.lock().unwrap();
    let Some(p) = g.as_mut() else { return Guard(0, "", 0, "") };
    p.op_gen = p.op_gen.wrapping_add(1);
    p.op = Some(o); p.op_used = false;
    Guard(3, "", p.op_gen as i32, "")
}
/// depth label of a prefill chunk at position pos: the largest bucket <= pos of 0, 1k, 2k, 4k, 8k, 16k, 32k, 48k, 64k,
/// 96k, 124k (126976 = the 127k depth of the benches)
pub fn depth_bucket(pos: usize) -> String {
    let k = [124usize, 96, 64, 48, 32, 16, 8, 4, 2, 1].into_iter().find(|&k| pos >= k * 1024);
    k.map(|k| format!("{k}k")).unwrap_or_else(|| "0".into())
}
pub const DRAFT: [&str; 6] = ["draft 0", "draft 1", "draft 2", "draft 3", "draft 4", "draft 5"];

/// start of a segment (a captured graph or an eager region): one marker stamp is launched (captured when capturing)
pub fn seg(h: &Hip, label: &str) {
    if !on() { return; }
    let mut g = ST.lock().unwrap();
    let Some(p) = g.as_mut() else { return };
    let full = format!("{label}{}", p.suffix);
    let si = p.seg_index(&full);
    p.cur_seg = si;
    if !p.capturing { p.seg_events.push((Instant::now(), si)); }
    p.cap_seg = Some(si);
    let _ = p.stamp(h, SEG_BIT | si, std::ptr::null(), 0);
    if p.capturing { p.cap_words += 4; } else { p.pending_words += 4; }
}
/// context suffix appended to every segment label from now on (e.g. " @d32k" in depth-bench)
pub fn set_suffix(s: &str) {
    let mut g = ST.lock().unwrap();
    if let Some(p) = g.as_mut() { p.suffix = s.to_string(); }
}
pub fn suffix() -> String { ST.lock().unwrap().as_ref().map(|p| p.suffix.clone()).unwrap_or_default() }
/// label under which the inter-segment gaps of the next harvest are filed ("b2b" back-to-back replays, "loop" with the
/// host round trip, "serve", ...)
pub fn gap_label(s: &str) {
    let mut g = ST.lock().unwrap();
    if let Some(p) = g.as_mut() { p.gap_label = s.to_string(); }
}
/// drop everything logged since the last harvest (warm-up replays); synchronises
pub fn discard(h: &Hip) -> Result<()> {
    let mut g = ST.lock().unwrap();
    let Some(p) = g.as_mut() else { return Ok(()) };
    h.sync()?;
    h.memset(&DevBuf { ptr: p.log.ptr, bytes: 16 }, 0)?;
    p.pending_words = 0;
    p.last_t = None;
    Ok(())
}
/// unprofiled reference time of a segment (ms per call), measured by the caller without the profiler
pub fn seg_ref(label: &str, unprof_ms: f64, how: &str) {
    let mut g = ST.lock().unwrap();
    let Some(p) = g.as_mut() else { return };
    let l = format!("{label}{}", p.suffix);
    let si = p.seg_index(&l) as usize;
    p.segs[si].unprof_ms = Some(unprof_ms); p.segs[si].unprof_how = how.to_string();
}
/// profiled time per call of a segment measured by the caller (hip events around the profiled replays)
pub fn seg_prof_ms(label: &str, ms: f64) {
    let mut g = ST.lock().unwrap();
    let Some(p) = g.as_mut() else { return };
    let l = format!("{label}{}", p.suffix);
    let si = p.seg_index(&l) as usize;
    p.segs[si].prof_ms = Some(ms);
}
/// free-form note / key value stored in the JSON
pub fn note(k: &str, v: Value) {
    let mut g = ST.lock().unwrap();
    if let Some(p) = g.as_mut() { p.notes.insert(k.to_string(), v); }
}
/// append a value to the JSON array notes[k]
pub fn push_note(k: &str, v: Value) {
    let mut g = ST.lock().unwrap();
    if let Some(p) = g.as_mut() {
        let e = p.notes.entry(k.to_string()).or_insert_with(|| json!([]));
        if let Some(a) = e.as_array_mut() { if a.len() < 100_000 { a.push(v); } }
    }
}
/// host-side span (ms), e.g. graph launch call, result readback, host sampling / grammar / stop logic per round
pub fn host_ms(name: &'static str, ms: f64) {
    if !on() { return; }
    let mut g = ST.lock().unwrap();
    if let Some(p) = g.as_mut() { let e = p.host.entry(name).or_default(); e.0 += 1; e.1 += ms; if e.2.len() < MAX_SAMPLES { e.2.push(ms as f32); } }
}

// ------------------------------------------------------------------------------------------------ hooks (hip.rs)
/// after every kernel launch on the main stream: intern the site, launch the stamp
pub(crate) fn after_launch(h: &Hip, k: &Kernel, grid: (u32, u32, u32), block: (u32, u32, u32)) {
    let mut g = ST.lock().unwrap();
    let Some(p) = g.as_mut() else { return };
    if p.in_stamp { return; }
    let (op, first) = match p.op { Some(o) => { let f = !p.op_used; p.op_used = true; (o, f) } None => (Op::new(""), true) };
    let ltype = if p.lkind == "mtp" { "mtp" } else if !op.ltype.is_empty() { op.ltype } else if p.layer >= 0 { p.lkind } else { "io" };
    let role = if op.role.is_empty() { k.1 } else { op.role };
    let key = SiteKey { seg: p.cur_seg, phase: p.phase, layer: p.layer, ltype, role, kernel: k.1, grid: [grid.0, grid.1, grid.2], first };
    let id = match p.site_ix.get(&key) { Some(&i) => i, None => {
        let i = p.sites.len() as u32;
        let (bytes, flops, dynk) = if first { (op.bytes, op.flops, op.dynk) } else { (0, 0.0, Dyn::None) };
        p.sites.push(Site { key: key.clone(), quant: op.quant, block: block.0, bytes, flops, ntok: op.ntok, dynk, cont: !first, ..Default::default() });
        p.site_ix.insert(key, i);
        i
    } };
    let (src, n) = if first && op.dynk != Dyn::None { (op.src, op.n) } else { (std::ptr::null(), 0) };
    if let Err(e) = p.stamp(h, id, src, n) { eprintln!("profiler: stamp launch failed: {e:#}"); }
    if p.capturing { p.cap_words += 4 + n as u64; } else { p.pending_words += 4 + n as u64; }
}
pub(crate) fn capture_begin() {
    let mut g = ST.lock().unwrap();
    if let Some(p) = g.as_mut() { p.capturing = true; p.cap_words = 0; p.cap_seg = None; p.pre_cap_seg = p.cur_seg; }
}
/// end of a capture: (segment of the graph, log words per replay)
pub(crate) fn capture_end() -> (Option<u32>, u64) {
    let mut g = ST.lock().unwrap();
    let Some(p) = g.as_mut() else { return (None, 0) };
    p.capturing = false;
    p.cur_seg = p.pre_cap_seg;
    (p.cap_seg.take(), p.cap_words)
}
pub(crate) fn graph_launched(seg: Option<u32>, words: u64) {
    let mut g = ST.lock().unwrap();
    let Some(p) = g.as_mut() else { return };
    if let Some(s) = seg { p.seg_events.push((Instant::now(), s)); p.cur_seg = s; }
    p.pending_words += words;
}

// ------------------------------------------------------------------------------------------------ state
#[derive(Clone, PartialEq, Eq, Hash, Default, Debug)]
struct SiteKey { seg: u32, phase: &'static str, layer: i32, ltype: &'static str, role: &'static str, kernel: &'static str, grid: [u32; 3], first: bool }

#[derive(Default)]
struct Site {
    key: SiteKey, quant: &'static str, block: u32, bytes: u64, flops: f64, ntok: u32, dynk: Dyn, cont: bool,
    n: u64, sum: f64, sumsq: f64, min: f64, max: f64, samples: Vec<f32>, dbytes: f64, dflops: f64,
    /// (depth, us) of Kv sites
    depth: Vec<(u32, f32)>,
    /// distinct experts per call (Experts / Cursor sites)
    nexp: f64,
}

#[derive(Default)]
struct Seg {
    label: String, calls: u64, gaps: HashMap<String, Vec<f32>>, unprof_ms: Option<f64>, unprof_how: String, prof_ms: Option<f64>,
    records: u64, invalid: u64,
}

struct Calib { d0_us: f64, boundary_us: f64, noop_attr_us: f64, tick_mhz: f64, read_gbs: f64, read_src: String, wmma_tflops: f64, wmma_src: String, extra: Value }

struct Telemetry { stop: Arc<AtomicBool>, samples: Arc<Mutex<Vec<(f64, u32, u32, u32, u32, u32)>>>, th: Option<std::thread::JoinHandle<()>> }

pub struct Prof {
    path: String, t0: Instant, _m: Module, kstamp: Kernel, log: DevBuf, log_words: u64,
    phase: &'static str, layer: i32, lkind: &'static str, op: Option<Op>, op_used: bool, op_gen: u32,
    capturing: bool, cap_words: u64, cap_seg: Option<u32>, cur_seg: u32, pre_cap_seg: u32, in_stamp: bool, pending_words: u64,
    sites: Vec<Site>, site_ix: HashMap<SiteKey, u32>, segs: Vec<Seg>, seg_events: Vec<(Instant, u32)>,
    last_t: Option<u64>, calib: Calib, host: HashMap<&'static str, (u64, f64, Vec<f32>)>, notes: serde_json::Map<String, Value>,
    tel: Telemetry, harvests: u64, harvest_ms: f64, dropped: u64, cmd: Vec<String>, suffix: String, gap_label: String,
}
unsafe impl Send for Prof {}

impl Prof {
    fn seg_index(&mut self, label: &str) -> u32 {
        if let Some(i) = self.segs.iter().position(|s| s.label == label) { return i as u32; }
        self.segs.push(Seg { label: label.to_string(), ..Default::default() });
        (self.segs.len() - 1) as u32
    }
    fn stamp(&mut self, h: &Hip, id: u32, src: *const c_void, n: u32) -> Result<()> {
        self.in_stamp = true;
        let r = h.launch_raw(&self.kstamp, (1, 1, 1), (64, 1, 1), 0, &mut Args::new().buf(&self.log).i32(self.log_words as i32)
            .i32(id as i32).ptr(src as *mut c_void).i32(n as i32));
        self.in_stamp = false;
        r
    }
}

/// --profile FILE or env XTX_PROFILE=FILE (the flag wins)
pub fn path_from(a: &[String]) -> Option<String> {
    crate::opt(a, "--profile").map(|s| s.to_string()).or_else(|| std::env::var("XTX_PROFILE").ok().filter(|s| !s.is_empty()))
}

/// set up the profiler (log buffer, stamp kernel, quick calibration, telemetry thread); profiling stays OFF until
/// `enable(true)` (commands time their unprofiled reference first)
pub fn init(h: &Hip, path: &str, a: &[String]) -> Result<()> {
    let m = h.load_module(&std::fs::read("kernels/prof.hsaco").context("kernels/prof.hsaco (run ./build.sh)")?)?;
    let kstamp = h.kernel(&m, "xtx_stamp")?;
    let mb: usize = std::env::var("XTX_PROF_LOG_MB").ok().and_then(|v| v.parse().ok()).unwrap_or(32);
    SESSION.fetch_add(1, Ordering::SeqCst);
    let log = h.alloc(mb << 20)?;
    h.memset(&log, 0)?;
    let cap_words = ((mb << 20) / 4) as u64;
    let calib = quick_calib(h, &m, &kstamp, &log, cap_words)?;
    println!("profiler: log {mb} MB, stamp-to-stamp d0 {:.3} us, boundary {:.3} us (noop chain), noop attributed {:.3} us, wall clock {:.2} MHz; read ceiling {:.0} GB/s ({}), WMMA peak {:.1} TFLOP/s ({})",
             calib.d0_us, calib.boundary_us, calib.noop_attr_us, calib.tick_mhz, calib.read_gbs, calib.read_src, calib.wmma_tflops, calib.wmma_src);
    let tel = telemetry_start();
    let p = Prof {
        path: path.to_string(), t0: Instant::now(), _m: m, kstamp, log, log_words: cap_words, phase: "other", layer: -1, lkind: "", op: None, op_used: false, op_gen: 0,
        capturing: false, cap_words: 0, cap_seg: None, cur_seg: 0, pre_cap_seg: 0, in_stamp: false, pending_words: 0, sites: vec![], site_ix: HashMap::new(),
        segs: vec![Seg { label: "unlabelled".into(), ..Default::default() }], seg_events: vec![], last_t: None, calib, host: HashMap::new(),
        notes: serde_json::Map::new(), tel, harvests: 0, harvest_ms: 0.0, dropped: 0, cmd: a.to_vec(), suffix: String::new(), gap_label: "b2b".into(),
    };
    *ST.lock().unwrap() = Some(p);
    Ok(())
}
pub fn active() -> bool { ST.lock().unwrap().is_some() }
/// switch stamping on / off (sites and statistics are kept); graphs captured while on contain stamps
pub fn enable(on: bool) {
    if ST.lock().unwrap().is_some() { ON.store(on, Ordering::SeqCst); }
}

/// stamp kernel calibration: d0 = interval between back-to-back empty stamps (graph), boundary = graph of 64 no-op
/// kernels (hip events), noop attributed = (noop, stamp) chain interval - d0 (must equal the boundary)
fn quick_calib(h: &Hip, m: &Module, ks: &Kernel, log: &DevBuf, cap: u64) -> Result<Calib> {
    let spin = h.kernel(m, "xtx_prof_spin")?;
    let mm = h.load_module(&std::fs::read("kernels/model.hsaco")?)?;
    let noop = h.kernel(&mm, "xtx_noop")?;
    let scratch = h.alloc(64)?;
    let st = |id: u32| h.launch_raw(ks, (1, 1, 1), (64, 1, 1), 0, &mut Args::new().buf(log).i32(cap as i32).i32(id as i32).ptr(std::ptr::null_mut()).i32(0));
    let read = |h: &Hip| -> Result<Vec<(u32, u64)>> {
        h.sync()?;
        let mut c = [0u8; 4]; h.d2h(&mut c, log)?;
        let n = u32::from_le_bytes(c) as usize;
        let mut v = vec![0u8; (4 + n) * 4]; h.d2h(&mut v, log)?;
        h.memset(&DevBuf { ptr: log.ptr, bytes: 16 }, 0)?;
        let w: Vec<u32> = v.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
        let mut out = vec![]; let mut i = 4;
        while i + 4 <= w.len() { out.push((w[i], w[i + 2] as u64 | (w[i + 3] as u64) << 32)); i += 4 + w[i + 1] as usize; }
        Ok(out)
    };
    // wall clock rate: two stamps around a host sleep (sync after each)
    st(1)?; h.sync()?; let t0 = Instant::now();
    std::thread::sleep(std::time::Duration::from_millis(60));
    st(2)?; h.sync()?; let el = t0.elapsed().as_secs_f64();
    let r = read(h)?;
    let tick_mhz_raw = (r[1].1 - r[0].1) as f64 / el / 1e6;
    let tick_mhz = if (tick_mhz_raw - 100.0).abs() < 5.0 { 100.0 } else { tick_mhz_raw };
    let med = |mut v: Vec<f64>| { v.sort_by(|a, b| a.partial_cmp(b).unwrap()); v[v.len() / 2] };
    // warm the GPU so the chains run at load clocks
    h.run(&spin, (1, 1, 1), 32, &mut Args::new().i64((tick_mhz * 1e6 * 0.15) as i64).buf(&scratch))?;
    h.begin_capture_raw()?; for _ in 0..65 { st(3)?; } let g = h.end_capture_raw()?;
    let mut d = vec![];
    for _ in 0..20 { h.graph_launch_raw(&g)?; let r = read(h)?; for w in r.windows(2) { d.push((w[1].1 - w[0].1) as f64 / tick_mhz); } }
    let d0 = med(d);
    h.graph_destroy(g)?;
    let (e0, e1) = (h.event()?, h.event()?);
    h.begin_capture_raw()?; for _ in 0..64 { h.launch_raw(&noop, (1, 1, 1), (32, 1, 1), 0, &mut Args::new().buf(&scratch).i32(1))?; } let g = h.end_capture_raw()?;
    let mut b = vec![];
    for _ in 0..20 { h.graph_launch_raw(&g)?; h.sync()?; h.record(&e0)?; for _ in 0..5 { h.graph_launch_raw(&g)?; } h.record(&e1)?; b.push(h.elapsed(&e0, &e1)? as f64 * 1e3 / 320.0); }
    let boundary = med(b);
    h.graph_destroy(g)?;
    h.begin_capture_raw()?; st(SEG_BIT)?; for _ in 0..64 { h.launch_raw(&noop, (1, 1, 1), (32, 1, 1), 0, &mut Args::new().buf(&scratch).i32(1))?; st(4)?; } let g = h.end_capture_raw()?;
    let mut na = vec![];
    for _ in 0..20 { h.graph_launch_raw(&g)?; let r = read(h)?; for w in r.windows(2) { if w[1].0 == 4 { na.push((w[1].1 - w[0].1) as f64 / tick_mhz - d0); } } }
    let noop_attr = med(na);
    h.graph_destroy(g)?;
    h.free(scratch)?;
    let mut c = Calib { d0_us: d0, boundary_us: boundary, noop_attr_us: noop_attr, tick_mhz, read_gbs: 890.0, read_src: "assumed (DESIGN.md bench-read ~890 GB/s)".into(),
                        wmma_tflops: 0.0, wmma_src: String::new(), extra: json!({"tick_mhz_measured": tick_mhz_raw}) };
    // ceilings: XTX_PROF_CALIB=file (xtx prof-calib --out) else the quick WMMA probe + the assumed read ceiling
    if let Ok(f) = std::env::var("XTX_PROF_CALIB") {
        let v: Value = serde_json::from_str(&std::fs::read_to_string(&f).with_context(|| format!("XTX_PROF_CALIB {f}"))?)?;
        if let Some(x) = v.get("read_gbs").and_then(|x| x.as_f64()) { c.read_gbs = x; c.read_src = format!("prof-calib {f}"); }
        if let Some(x) = v.get("wmma_tflops").and_then(|x| x.as_f64()) { c.wmma_tflops = x; c.wmma_src = format!("prof-calib {f}"); }
        c.extra["calib_file"] = v;
    }
    if c.wmma_tflops == 0.0 { c.wmma_tflops = wmma_peak(h, m)?; c.wmma_src = "quick probe at start".into(); }
    Ok(c)
}

fn wmma_peak(h: &Hip, m: &Module) -> Result<f64> {
    let k = h.kernel(m, "xtx_wmma_peak")?;
    let out = h.alloc(64)?;
    let (e0, e1) = (h.event()?, h.event()?);
    let (wgs, iters) = (96u32 * 16, 4096i32);
    let mut best = 0f64;
    for r in 0..6 {
        h.record(&e0)?; h.run(&k, (wgs, 1, 1), 256, &mut Args::new().i32(iters).buf(&out))?; h.record(&e1)?;
        let ms = h.elapsed(&e0, &e1)? as f64;
        let flops = wgs as f64 * 8.0 * iters as f64 * 8.0 * 2.0 * 4096.0;
        if r > 0 { best = best.max(flops / ms / 1e9); }
    }
    h.free(out)?;
    Ok(best)
}

// ------------------------------------------------------------------------------------------------ telemetry (sysfs)
fn sysfs_dirs() -> Option<(String, String)> {
    for e in std::fs::read_dir("/sys/class/drm").ok()?.flatten() {
        let d = e.path().join("device");
        if d.join("mem_info_vram_used").exists() {
            let hw = std::fs::read_dir(d.join("hwmon")).ok()?.flatten().next()?.path();
            return Some((d.to_string_lossy().into_owned(), hw.to_string_lossy().into_owned()));
        }
    }
    None
}
fn rd_u64(p: &str) -> u64 { std::fs::read_to_string(p).ok().and_then(|s| s.trim().parse().ok()).unwrap_or(0) }
fn telemetry_start() -> Telemetry {
    let stop = Arc::new(AtomicBool::new(false));
    let samples = Arc::new(Mutex::new(vec![]));
    let th = sysfs_dirs().map(|(dev, hw)| {
        let (stop, samples) = (stop.clone(), samples.clone());
        let t0 = Instant::now();
        std::thread::spawn(move || {
            let ms: u64 = std::env::var("XTX_PROF_TEL_MS").ok().and_then(|v| v.parse().ok()).unwrap_or(20);
            while !stop.load(Ordering::Relaxed) {
                let s = (t0.elapsed().as_secs_f64(), (rd_u64(&format!("{hw}/freq1_input")) / 1_000_000) as u32,
                         (rd_u64(&format!("{hw}/freq2_input")) / 1_000_000) as u32, (rd_u64(&format!("{hw}/power1_average")) / 1_000_000) as u32,
                         (rd_u64(&format!("{hw}/temp1_input")) / 1000) as u32, rd_u64(&format!("{dev}/gpu_busy_percent")) as u32);
                samples.lock().unwrap().push(s);
                std::thread::sleep(std::time::Duration::from_millis(ms));
            }
        })
    });
    Telemetry { stop, samples, th }
}

// ------------------------------------------------------------------------------------------------ harvest
/// read the device log (caller context: no capture in progress); synchronises the stream
pub fn harvest(h: &Hip) -> Result<()> {
    let mut g = ST.lock().unwrap();
    let Some(p) = g.as_mut() else { return Ok(()) };
    if p.capturing { return Ok(()); }
    let t0 = Instant::now();
    h.sync()?;
    let mut c = [0u8; 4];
    h.d2h(&mut c, &p.log)?;
    let n = u32::from_le_bytes(c) as u64;
    let used = n.min(p.log_words - 4);
    if n > p.log_words - 4 { p.dropped += n - (p.log_words - 4); }
    let mut v = vec![0u8; (4 + used as usize) * 4];
    h.d2h(&mut v, &p.log)?;
    h.memset(&DevBuf { ptr: p.log.ptr, bytes: 16 }, 0)?;
    p.pending_words = 0;
    let w: Vec<u32> = v.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
    let rate = p.calib.tick_mhz;
    let d0 = p.calib.d0_us;
    let mut i = 4usize;
    let mut first = true;   // the first record after a harvest follows host idle time: its interval is not a kernel's
    while i + 4 <= w.len() {
        let (id, nn) = (w[i], w[i + 1] as usize);
        let t = w[i + 2] as u64 | (w[i + 3] as u64) << 32;
        let pl = &w[(i + 4).min(w.len())..(i + 4 + nn).min(w.len())];
        i += 4 + nn;
        let dt = match (p.last_t, first) { (Some(l), false) if t >= l => Some((t - l) as f64 / rate), _ => None };
        p.last_t = Some(t);
        first = false;
        if id & SEG_BIT != 0 {
            let s = &mut p.segs[(id & !SEG_BIT) as usize];
            s.calls += 1;
            if let Some(dt) = dt { let v = s.gaps.entry(p.gap_label.clone()).or_default(); if v.len() < MAX_SAMPLES { v.push(dt as f32); } }
            continue;
        }
        let Some(site) = p.sites.get_mut(id as usize) else { continue };
        let seg = site.key.seg as usize;
        let Some(dt) = dt else { p.segs[seg].invalid += 1; continue };
        p.segs[seg].records += 1;
        let us = (dt - d0).max(0.0);
        site.n += 1; site.sum += us; site.sumsq += us * us;
        site.min = if site.n == 1 { us } else { site.min.min(us) }; site.max = site.max.max(us);
        if site.samples.len() < MAX_SAMPLES { site.samples.push(us as f32); }
        let (b, f) = match site.dynk {
            Dyn::None => (site.bytes as f64, site.flops),
            Dyn::Experts { ex } => {
                let mut ids: Vec<u32> = pl.to_vec(); ids.sort_unstable(); ids.dedup();
                site.nexp += ids.len() as f64;
                (site.bytes as f64 + ids.len() as f64 * ex as f64, site.flops)
            }
            Dyn::Kv { per_key, nt, fpk, sep: true } => {
                let pos = pl.first().copied().unwrap_or(0) as f64;
                if site.depth.len() < MAX_SAMPLES { site.depth.push((pos as u32, us as f32)); }
                (site.bytes as f64 + nt as f64 * (pos + 1.0) * per_key as f64, site.flops + fpk * nt as f64 * (pos + 1.0))
            }
            Dyn::Kv { per_key, nt, fpk, sep: false } => {
                let pos = pl.first().copied().unwrap_or(0) as f64;
                if site.depth.len() < MAX_SAMPLES { site.depth.push((pos as u32, us as f32)); }
                (site.bytes as f64 + (pos + nt as f64) * per_key as f64, site.flops + fpk * nt as f64 * (pos + (nt as f64 + 1.0) / 2.0))
            }
            Dyn::Cursor { ex } => {
                let mut prev = 0u32; let mut ne = 0;
                for &c in pl { if c > prev { ne += 1; } prev = prev.max(c); }
                site.nexp += ne as f64;
                (site.bytes as f64 + ne as f64 * ex as f64, site.flops)
            }
        };
        site.dbytes += b; site.dflops += f;
    }
    p.harvests += 1;
    p.harvest_ms += t0.elapsed().as_secs_f64() * 1e3;
    Ok(())
}
/// harvest only when the log may fill up (call at a point where a stream sync is harmless, e.g. after a round result)
pub fn maybe_harvest(h: &Hip) -> Result<()> {
    if !on() { return Ok(()); }
    let need = { let g = ST.lock().unwrap(); g.as_ref().map(|p| p.pending_words * 2 > p.log_words).unwrap_or(false) };
    if need { harvest(h)?; }
    Ok(())
}

// ------------------------------------------------------------------------------------------------ report
fn pct(v: &mut [f32], q: f64) -> f64 {
    if v.is_empty() { return 0.0; }
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[((v.len() - 1) as f64 * q).round() as usize] as f64
}
fn r3(x: f64) -> f64 { (x * 1000.0).round() / 1000.0 }
fn r1(x: f64) -> f64 { (x * 10.0).round() / 10.0 }

fn fnv(bytes: &[u8]) -> String {
    let mut h = 0xcbf29ce484222325u64;
    for &b in bytes { h ^= b as u64; h = h.wrapping_mul(0x100000001b3); }
    format!("{h:016x}")
}
fn git_rev() -> String {
    let head = std::fs::read_to_string(".git/HEAD").unwrap_or_default();
    let head = head.trim();
    if let Some(r) = head.strip_prefix("ref: ") {
        if let Ok(s) = std::fs::read_to_string(format!(".git/{r}")) { return s.trim().to_string(); }
        for l in std::fs::read_to_string(".git/packed-refs").unwrap_or_default().lines() {
            if l.ends_with(r) { return l.split(' ').next().unwrap_or("").to_string(); }
        }
        return format!("? ({r})");
    }
    head.to_string()
}
/// build / runtime / GPU identity (for the ROCm A/B: everything a compare needs to tell two builds apart)
pub fn identity(h: &Hip) -> Value {
    let mut ks = serde_json::Map::new();
    if let Ok(rd) = std::fs::read_dir("kernels") {
        let mut v: Vec<_> = rd.flatten().map(|e| e.path()).filter(|p| p.extension().map(|x| x == "hsaco").unwrap_or(false)).collect();
        v.sort();
        for p in v { if let Ok(b) = std::fs::read(&p) { ks.insert(p.file_name().unwrap().to_string_lossy().into_owned(), json!(fnv(&b))); } }
    }
    let exe = std::fs::read("/proc/self/exe").map(|b| fnv(&b)).unwrap_or_default();
    let rocm_info = std::fs::read_to_string("/opt/rocm/.info/version").map(|s| s.trim().to_string()).unwrap_or_default();
    let (dev, _) = sysfs_dirs().unwrap_or_default();
    let sf = |n: &str| std::fs::read_to_string(format!("{dev}/{n}")).map(|s| s.trim().to_string()).unwrap_or_default();
    json!({
        "build": {"git": git_rev(), "binary_fnv": exe, "kernels_fnv": ks, "build_id_env": std::env::var("XTX_BUILD_ID").unwrap_or_default()},
        "rocm": {"runtime_version": h.runtime_version(), "driver_version": h.driver_version(), "opt_rocm_info_version": rocm_info,
                 "hip_lib": h.lib_path()},
        "gpu": {"name": h.device_name(), "pci_bus_id": h.pci_bus_id(), "pci_device": sf("device"), "pci_revision": sf("revision"),
                "vbios": sf("vbios_version"), "power_cap_w": rd_u64(&format!("{}/power1_cap", sysfs_dirs().map(|x| x.1).unwrap_or_default())) / 1_000_000,
                "kernel": std::fs::read_to_string("/proc/sys/kernel/osrelease").map(|s| s.trim().to_string()).unwrap_or_default()},
        "env": std::env::vars().filter(|(k, _)| k.starts_with("XTX_") || k.starts_with("HIP_") || k.starts_with("HSA_") || k.starts_with("ROC") || k.starts_with("AMD_") || k.starts_with("GPU_"))
            .map(|(k, v)| (k, json!(v))).collect::<serde_json::Map<_, _>>(),
    })
}

struct Agg { launches: f64, us: f64, bytes: f64, flops: f64, lb: f64 }
impl Agg { fn new() -> Self { Agg { launches: 0.0, us: 0.0, bytes: 0.0, flops: 0.0, lb: 0.0 } } }

/// write the JSON + the human summary (FILE.txt) and stop the telemetry thread; returns the summary text
pub fn finish(h: &Hip) -> Result<String> {
    harvest(h)?;
    ON.store(false, Ordering::SeqCst);
    let Some(mut p) = ST.lock().unwrap().take() else { bail!("profiler not initialised") };
    p.tel.stop.store(true, Ordering::SeqCst);
    if let Some(t) = p.tel.th.take() { let _ = t.join(); }
    let tel = std::mem::take(&mut *p.tel.samples.lock().unwrap());
    let c = &p.calib;
    let (ceil, peak, bnd) = (c.read_gbs, c.wmma_tflops, c.boundary_us);
    let lb_of = |bytes: f64, flops: f64| (bytes / (ceil * 1e3)).max(if peak > 0.0 { flops / (peak * 1e6) } else { 0.0 });
    // telemetry per segment: samples within 300 ms after a launch of that segment (latest launch wins)
    let mut ev = p.seg_events.clone();
    ev.sort_by_key(|e| e.0);
    let mut seg_tel: HashMap<u32, Vec<(u32, u32, u32, u32)>> = HashMap::new();
    let mut j = 0usize;
    for s in &tel {
        let ts = p.t0 + std::time::Duration::from_secs_f64(s.0);
        while j + 1 < ev.len() && ev[j + 1].0 <= ts { j += 1; }
        if let Some(e) = ev.get(j) { if e.0 <= ts && ts.duration_since(e.0).as_secs_f64() < 0.3 { seg_tel.entry(e.1).or_default().push((s.1, s.2, s.3, s.5)); } }
    }
    let tsum = |v: &[(u32, u32, u32, u32)]| -> Value {
        let b: Vec<_> = v.iter().filter(|x| x.3 > 30).collect();
        if b.is_empty() { return json!(null); }
        let m = |f: fn(&&(u32, u32, u32, u32)) -> u32| b.iter().map(|x| f(x) as f64).sum::<f64>() / b.len() as f64;
        let mut sc: Vec<f32> = b.iter().map(|x| x.0 as f32).collect();
        json!({"sclk_mhz": r1(m(|x| x.0)), "sclk_p10": pct(&mut sc, 0.1), "sclk_p90": pct(&mut sc, 0.9), "mclk_mhz": r1(m(|x| x.1)), "power_w": r1(m(|x| x.2)), "busy_pct": r1(m(|x| x.3)), "samples": b.len()})
    };
    // sites
    let mut sites_j = vec![];
    let mut per_seg_phase: HashMap<(u32, &'static str), Agg> = HashMap::new();
    let mut per_seg_kernel: HashMap<(u32, &'static str), Agg> = HashMap::new();
    let mut per_seg_lt: HashMap<(u32, &'static str), Agg> = HashMap::new();
    let mut per_seg_role: HashMap<(u32, &'static str, &'static str), Agg> = HashMap::new();
    let mut seg_tot: HashMap<u32, Agg> = HashMap::new();
    let mut anomalies: Vec<Value> = vec![];
    let mut floor_small: Vec<f32> = vec![];
    for s in p.sites.iter_mut() {
        if s.n == 0 { continue; }
        let calls = p.segs[s.key.seg as usize].calls.max(1) as f64;
        let per_call = s.n as f64 / calls;
        let mean = s.sum / s.n as f64;
        let (bm, fm) = (s.dbytes / s.n as f64, s.dflops / s.n as f64);
        let lb = lb_of(bm, fm);
        let mut v = s.samples.clone();
        let (p50, p90, p99) = (pct(&mut v, 0.5), pct(&mut v, 0.9), pct(&mut v, 0.99));
        let sd = (s.sumsq / s.n as f64 - mean * mean).max(0.0).sqrt();
        let gbs = if mean > 0.0 { bm / mean / 1e3 } else { 0.0 };
        let gbs_x = if mean > bnd { bm / (mean - bnd) / 1e3 } else { 0.0 };
        let tf = if mean > 0.0 { fm / mean / 1e6 } else { 0.0 };
        if bm < 65536.0 && fm < 1e8 { floor_small.push(p50 as f32); }
        let nout = v.iter().filter(|&&x| x as f64 > 3.0 * p50.max(1.0)).count();
        sites_j.push(json!({
            "seg": p.segs[s.key.seg as usize].label, "phase": s.key.phase, "layer": s.key.layer, "ltype": s.key.ltype, "role": s.key.role,
            "kernel": s.key.kernel, "quant": s.quant, "grid": s.key.grid, "block": s.block, "ntok": s.ntok, "cont": s.cont,
            "n": s.n, "per_call": r3(per_call), "us": {"mean": r3(mean), "p50": r3(p50), "p90": r3(p90), "p99": r3(p99), "min": r3(s.min), "max": r3(s.max), "sd": r3(sd)},
            "bytes": bm.round(), "flops": fm.round(), "gbs": r1(gbs), "gbs_excl_boundary": r1(gbs_x), "pct_read_ceiling": r1(100.0 * gbs_x / ceil),
            "tflops": r3(tf), "lb_us": r3(lb), "outliers_3x": nout,
            "experts_per_call": if s.nexp > 0.0 { json!(r3(s.nexp / s.n as f64)) } else { json!(null) },
        }));
        let add = |a: &mut Agg| { a.launches += per_call; a.us += mean * per_call; a.bytes += bm * per_call; a.flops += fm * per_call; a.lb += lb * per_call; };
        add(per_seg_phase.entry((s.key.seg, s.key.phase)).or_insert_with(Agg::new));
        add(per_seg_kernel.entry((s.key.seg, s.key.kernel)).or_insert_with(Agg::new));
        add(per_seg_lt.entry((s.key.seg, s.key.ltype)).or_insert_with(Agg::new));
        add(per_seg_role.entry((s.key.seg, s.key.phase, s.key.role)).or_insert_with(Agg::new));
        add(seg_tot.entry(s.key.seg).or_insert_with(Agg::new));
        // variance outliers
        if s.n >= 20 && p99 > 2.0 * p50.max(1.0) && nout as f64 > 0.01 * s.n as f64 {
            anomalies.push(json!({"kind": "variance", "severity": "warn", "seg": p.segs[s.key.seg as usize].label, "phase": s.key.phase, "layer": s.key.layer,
                "kernel": s.key.kernel, "role": s.key.role, "detail": format!("p50 {p50:.2} us, p99 {p99:.2} us, max {:.2} us, {nout}/{} samples > 3x p50", s.max, s.n)}));
        }
    }
    floor_small.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let floor = if floor_small.is_empty() { 2.0 * bnd } else { floor_small[floor_small.len() / 2] as f64 };
    // siblings: same kernel + grid in the same segment and phase, compare median time
    let mut groups: HashMap<(String, String, String, String), Vec<(i32, f64, f64)>> = HashMap::new();
    for s in &sites_j {
        let k = (s["seg"].as_str().unwrap().to_string(), s["phase"].as_str().unwrap().to_string(), s["kernel"].as_str().unwrap().to_string(), s["grid"].to_string());
        if s["role"].as_str().unwrap_or("").is_empty() { continue; }
        groups.entry(k).or_default().push((s["layer"].as_i64().unwrap_or(-1) as i32, s["us"]["p50"].as_f64().unwrap(), s["bytes"].as_f64().unwrap()));
    }
    for ((seg, ph, kern, _), v) in &groups {
        if v.len() < 4 { continue; }
        let mut ts: Vec<f32> = v.iter().map(|x| x.1 as f32).collect();
        let m = pct(&mut ts, 0.5);
        for &(l, t, _) in v {
            if t > 1.5 * m && t - m > 2.0 {
                anomalies.push(json!({"kind": "sibling", "severity": "warn", "seg": seg, "phase": ph, "layer": l, "kernel": kern,
                    "detail": format!("p50 {t:.2} us vs {m:.2} us median of {} sibling launches (same kernel and grid)", v.len())}));
            }
        }
    }
    // above the DRAM ceiling: the bytes came (partly) from the Infinity Cache (96 MB): the roofline lb is pessimistic there
    for s in &sites_j {
        let (b, g) = (s["bytes"].as_f64().unwrap(), s["gbs_excl_boundary"].as_f64().unwrap());
        if b >= 1e6 && g > 1.1 * ceil {
            anomalies.push(json!({"kind": "above-ceiling", "severity": "info", "seg": s["seg"], "phase": s["phase"], "layer": s["layer"], "kernel": s["kernel"], "role": s["role"],
                "detail": format!("{:.1} MB at {g:.0} GB/s excl. boundary > the {ceil:.0} GB/s DRAM ceiling: Infinity Cache hits (lb pessimistic)", b / 1e6)}));
        }
    }
    // bandwidth far below the ceiling for big weight reads
    for s in &sites_j {
        let (b, g) = (s["bytes"].as_f64().unwrap(), s["gbs_excl_boundary"].as_f64().unwrap());
        if b >= 4e6 && g > 0.0 && g < 0.5 * ceil && s["flops"].as_f64().unwrap() / b.max(1.0) < 50.0 {
            anomalies.push(json!({"kind": "low-bandwidth", "severity": "info", "seg": s["seg"], "phase": s["phase"], "layer": s["layer"], "kernel": s["kernel"], "role": s["role"],
                "detail": format!("{:.1} MB at {g:.0} GB/s excl. boundary = {:.0}% of the {ceil:.0} GB/s ceiling", b / 1e6, 100.0 * g / ceil)}));
        }
    }
    // depth scaling of KV-reading kernels: fit t = a + b * depth over all samples of each kernel; a vs the latency floor
    let mut kvfit: Vec<Value> = vec![];
    {
        let mut by: HashMap<(String, &'static str, u32), Vec<(u32, f32)>> = HashMap::new();
        for s in &p.sites { if !s.depth.is_empty() { by.entry((p.segs[s.key.seg as usize].label.clone(), s.key.kernel, s.ntok)).or_default().extend(s.depth.iter().copied()); } }
        for ((seg, kern, nt), v) in by {
            let n = v.len() as f64;
            if n < 4.0 { continue; }
            let mx = v.iter().map(|x| x.0 as f64).sum::<f64>() / n; let my = v.iter().map(|x| x.1 as f64).sum::<f64>() / n;
            let sxx: f64 = v.iter().map(|x| (x.0 as f64 - mx).powi(2)).sum(); let sxy: f64 = v.iter().map(|x| (x.0 as f64 - mx) * (x.1 as f64 - my)).sum();
            let (b, a) = if sxx > 0.0 { let b = sxy / sxx; (b, my - b * mx) } else { (0.0, my) };
            let dmin = v.iter().map(|x| x.0).min().unwrap(); let dmax = v.iter().map(|x| x.0).max().unwrap();
            let mut short: Vec<f32> = v.iter().filter(|x| x.0 <= dmin.max(64) * 2).map(|x| x.1).collect();
            let ts = pct(&mut short, 0.5);
            kvfit.push(json!({"seg": seg, "kernel": kern, "ntok": nt, "samples": v.len(), "depth_min": dmin, "depth_max": dmax, "intercept_us": r3(a),
                              "us_per_1k_keys": r3(b * 1000.0), "short_depth_p50_us": r3(ts), "latency_floor_us": r3(floor)}));
            if ts > 2.0 * floor && dmin < 4096 {
                let r = ts / floor;
                anomalies.push(json!({"kind": "depth-scaling", "severity": if r > 3.0 { "warn" } else { "info" }, "seg": seg, "kernel": kern, "ntok": nt, "ratio": r3(r),
                    "detail": format!("{ts:.2} us at depth <= {} (keys read ~nothing) = {r:.1}x the latency floor of {floor:.2} us (median of small kernels): fixed cost per launch, not bandwidth", dmin.max(64) * 2)}));
            }
        }
    }
    // batch scaling: same role / phase kind across segments "round nd k" (verify B = k + 1) vs nd 0
    let mut bscale: Vec<Value> = vec![];
    {
        let mut by: HashMap<(&'static str, &'static str, i32), Vec<(usize, f64, f64)>> = HashMap::new();
        for s in &p.sites {
            if s.n == 0 || s.key.phase != "verify" || s.cont { continue; }
            let lab = &p.segs[s.key.seg as usize].label;
            let Some(nd) = lab.strip_prefix("round nd ").and_then(|x| x.split_whitespace().next()).and_then(|x| x.parse::<usize>().ok()) else { continue };
            by.entry((s.key.role, s.key.ltype, s.key.layer)).or_default().push((nd + 1, s.sum / s.n as f64, s.dbytes / s.n as f64));
        }
        let mut agg: HashMap<(&'static str, &'static str, usize), (f64, f64, usize)> = HashMap::new();
        for ((role, lt, _), v) in &by {
            let Some(b1) = v.iter().find(|x| x.0 == 1) else { continue };
            for x in v { let e = agg.entry((role, lt, x.0)).or_insert((0.0, 0.0, 0)); e.0 += x.1 / b1.1.max(0.01); e.1 += if b1.2 > 0.0 { x.2 / b1.2 } else { 1.0 }; e.2 += 1; }
        }
        let mut keys: Vec<_> = agg.keys().copied().collect(); keys.sort();
        for k in keys {
            let (tr, br, n) = agg[&k];
            let (tr, br) = (tr / n as f64, br / n as f64);
            bscale.push(json!({"role": k.0, "ltype": k.1, "B": k.2, "time_ratio_vs_B1": r3(tr), "bytes_ratio_vs_B1": r3(br), "layers": n}));
            if k.2 > 1 && tr > 1.5 * br.max(1.0) && tr > 1.3 {
                anomalies.push(json!({"kind": "batch-scaling", "severity": "info", "role": k.0, "ltype": k.1, "B": k.2,
                    "detail": format!("time x{tr:.2} vs B=1 while bytes x{br:.2} (mean over {n} layers): per-token compute, not weight reads, grows")}));
            }
        }
    }
    // segments + targets
    let mut segs_j = vec![];
    let mut targets = vec![];
    let mut order: Vec<u32> = (0..p.segs.len() as u32).collect();
    order.retain(|&i| p.segs[i as usize].calls > 0 || seg_tot.contains_key(&i));
    for &si in &order {
        let s = &p.segs[si as usize];
        let t = seg_tot.get(&si);
        let attr_ms = t.map(|a| a.us / 1e3).unwrap_or(0.0);
        let launches = t.map(|a| a.launches).unwrap_or(0.0);
        let gaps: serde_json::Map<String, Value> = s.gaps.iter().map(|(k, v)| {
            let mut v = v.clone();
            let mean = if v.is_empty() { 0.0 } else { v.iter().map(|&x| x as f64).sum::<f64>() / v.len() as f64 };
            (k.clone(), json!({"n": v.len(), "p50_us": r3(pct(&mut v, 0.5)), "p90_us": r3(pct(&mut v, 0.9)), "mean_us": r3(mean)}))
        }).collect();
        let gap50 = gaps.get("b2b").or_else(|| gaps.values().next()).and_then(|x| x["p50_us"].as_f64()).unwrap_or(0.0);
        let exp_over_ms = launches * c.d0_us / 1e3;
        segs_j.push(json!({
            "label": s.label, "calls": s.calls, "launches_per_call": r3(launches), "attributed_ms_per_call": r3(attr_ms),
            "unprof_ms_per_call": s.unprof_ms.map(r3), "unprof_how": s.unprof_how, "prof_ms_per_call": s.prof_ms.map(r3),
            "attributed_vs_unprof": s.unprof_ms.map(|u| r3(attr_ms / u)), "prof_overhead_ms": match (s.prof_ms, s.unprof_ms) { (Some(a), Some(b)) => json!(r3(a - b)), _ => json!(null) },
            "expected_stamp_overhead_ms": r3(exp_over_ms), "gap_before_p50_us": r3(gap50), "gaps_before_us": Value::Object(gaps),
            "records": s.records, "records_without_interval": s.invalid, "telemetry": tsum(seg_tel.get(&si).map(|v| v.as_slice()).unwrap_or(&[])),
        }));
        let mut ph: Vec<_> = per_seg_phase.iter().filter(|(k, _)| k.0 == si).collect();
        ph.sort_by(|a, b| b.1.us.partial_cmp(&a.1.us).unwrap());
        let mut tl = Agg::new();
        let mut rows = vec![];
        for ((_, name), a) in ph {
            let bud = a.launches * bnd;
            let kex = (a.us - bud - a.lb).max(0.0);
            rows.push(json!({"phase": name, "launches": r3(a.launches), "measured_us": r3(a.us), "lb_us": r3(a.lb), "boundary_budget_us": r3(bud),
                "target_us": r3(a.lb + bud), "headroom_us": r3(a.us - a.lb - bud), "kernel_excess_us": r3(kex), "bytes": a.bytes.round(), "flops": a.flops.round(),
                "achieved_gbs": r1(if a.us > 0.0 { a.bytes / a.us / 1e3 } else { 0.0 })}));
            tl.launches += a.launches; tl.us += a.us; tl.lb += a.lb; tl.bytes += a.bytes; tl.flops += a.flops;
        }
        let bud = tl.launches * bnd;
        targets.push(json!({"seg": s.label, "total": {"launches": r3(tl.launches), "measured_us": r3(tl.us), "lb_us": r3(tl.lb), "boundary_budget_us": r3(bud),
            "target_us": r3(tl.lb + bud), "headroom_us": r3(tl.us - tl.lb - bud), "bytes": tl.bytes.round(), "unprof_us": s.unprof_ms.map(|u| r3(u * 1e3))}, "phases": rows}));
    }
    let tab = |m: &HashMap<(u32, &'static str), Agg>| -> Value {
        let mut out = serde_json::Map::new();
        for &si in &order {
            let mut v: Vec<_> = m.iter().filter(|(k, _)| k.0 == si).collect();
            v.sort_by(|a, b| b.1.us.partial_cmp(&a.1.us).unwrap());
            let tot = seg_tot.get(&si).map(|a| a.us).unwrap_or(1.0).max(1e-9);
            out.insert(p.segs[si as usize].label.clone(), json!(v.iter().map(|((_, n), a)| json!({"name": n, "launches": r3(a.launches), "us": r3(a.us),
                "share": r3(a.us / tot), "bytes": a.bytes.round(), "gbs": r1(if a.us > 0.0 { a.bytes / a.us / 1e3 } else { 0.0 }), "lb_us": r3(a.lb)})).collect::<Vec<_>>()));
        }
        Value::Object(out)
    };
    let mut roles = serde_json::Map::new();
    for &si in &order {
        let mut v: Vec<_> = per_seg_role.iter().filter(|(k, _)| k.0 == si).collect();
        v.sort_by(|a, b| b.1.us.partial_cmp(&a.1.us).unwrap());
        roles.insert(p.segs[si as usize].label.clone(), json!(v.iter().map(|((_, ph, r), a)| json!({"phase": ph, "role": r, "launches": r3(a.launches), "us": r3(a.us),
            "bytes": a.bytes.round(), "gbs": r1(if a.us > 0.0 { a.bytes / a.us / 1e3 } else { 0.0 }), "lb_us": r3(a.lb)})).collect::<Vec<_>>()));
    }
    let mut host = serde_json::Map::new();
    for (k, (n, ms, v)) in p.host.iter_mut() {
        host.insert(k.to_string(), json!({"n": n, "total_ms": r3(*ms), "mean_us": r3(*ms * 1e3 / (*n).max(1) as f64), "p50_us": r3(pct(v, 0.5) * 1e3), "p90_us": r3(pct(v, 0.9) * 1e3)}));
    }
    let telall = tsum(&tel.iter().map(|s| (s.1, s.2, s.3, s.5)).collect::<Vec<_>>());
    let out = json!({
        "schema": SCHEMA, "created_unix": std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0),
        "cmd": p.cmd, "identity": identity(h),
        "method": {"kind": "stamp", "desc": "one-wave stamp kernel (wall_clock64) after every launch, graphs kept; attributed = stamp interval - d0 = kernel + one boundary",
                   "d0_us": r3(c.d0_us), "boundary_us": r3(c.boundary_us), "noop_attributed_us": r3(c.noop_attr_us), "tick_mhz": c.tick_mhz,
                   "read_ceiling_gbs": c.read_gbs, "read_ceiling_src": c.read_src, "wmma_peak_tflops": r1(c.wmma_tflops), "wmma_peak_src": c.wmma_src,
                   "latency_floor_us": r3(floor), "calib_extra": c.extra, "harvests": p.harvests, "harvest_ms": r3(p.harvest_ms), "dropped_words": p.dropped},
        "telemetry": {"all": telall, "n_samples": tel.len(), "period_ms": std::env::var("XTX_PROF_TEL_MS").ok().and_then(|v| v.parse::<u64>().ok()).unwrap_or(20)},
        "segments": segs_j, "targets": targets, "phases": tab(&per_seg_phase), "kernels": tab(&per_seg_kernel), "ltypes": tab(&per_seg_lt),
        "roles": Value::Object(roles), "kv_depth_fit": kvfit, "batch_scaling": bscale, "host": Value::Object(host), "anomalies": anomalies,
        "notes": Value::Object(std::mem::take(&mut p.notes)), "sites": sites_j,
    });
    let txt = summary_text(&out);
    std::fs::write(&p.path, serde_json::to_string_pretty(&out)?).with_context(|| format!("write {}", p.path))?;
    std::fs::write(format!("{}.txt", p.path.trim_end_matches(".json")), &txt)?;
    let _ = h.free(std::mem::replace(&mut p.log, DevBuf { ptr: std::ptr::null_mut(), bytes: 0 }));
    println!("{txt}");
    println!("profile written: {} (+ .txt summary)", p.path);
    Ok(txt)
}

/// human summary of a profile JSON (also used by `xtx prof-summary FILE`)
pub fn summary_text(v: &Value) -> String {
    use std::fmt::Write;
    let mut s = String::new();
    let m = &v["method"];
    let id = &v["identity"];
    let _ = writeln!(s, "== xtx profile ({}) git {} rocm runtime {} ({}) gpu {} {}", v["schema"].as_str().unwrap_or(""), id["build"]["git"].as_str().unwrap_or("?").get(..10).unwrap_or("?"),
                     id["rocm"]["runtime_version"], id["rocm"]["opt_rocm_info_version"].as_str().unwrap_or(""), id["gpu"]["name"].as_str().unwrap_or(""), id["gpu"]["pci_bus_id"].as_str().unwrap_or(""));
    let _ = writeln!(s, "method: stamp after every launch (graphs kept); d0 {} us, boundary {} us (noop attributed {} us), read ceiling {} GB/s ({}), WMMA peak {} TFLOP/s; telemetry {}",
                     m["d0_us"], m["boundary_us"], m["noop_attributed_us"], m["read_ceiling_gbs"], m["read_ceiling_src"].as_str().unwrap_or(""), m["wmma_peak_tflops"], v["telemetry"]["all"]);
    let _ = writeln!(s, "\n-- segments (ms per call): attributed = sum of launch times (kernel + one boundary each); unprof = same work without the profiler; prof = profiled wall (events)");
    let _ = writeln!(s, "{:<34} {:>6} {:>7} {:>9} {:>9} {:>9} {:>7} {:>8} {:>8}  {}", "segment", "calls", "launch", "attrib", "unprof", "prof", "att/unp", "over", "gap p50", "clock");
    for g in v["segments"].as_array().unwrap_or(&vec![]) {
        let f = |x: &Value| x.as_f64().map(|y| format!("{y:.3}")).unwrap_or("-".into());
        let tel = &g["telemetry"];
        let clk = if tel.is_null() { "-".to_string() } else { format!("{} MHz {} W", tel["sclk_mhz"], tel["power_w"]) };
        let _ = writeln!(s, "{:<34} {:>6} {:>7.1} {:>9} {:>9} {:>9} {:>7} {:>8} {:>8}  {clk}", g["label"].as_str().unwrap_or(""), g["calls"], g["launches_per_call"].as_f64().unwrap_or(0.0),
                         f(&g["attributed_ms_per_call"]), f(&g["unprof_ms_per_call"]), f(&g["prof_ms_per_call"]), f(&g["attributed_vs_unprof"]), f(&g["prof_overhead_ms"]), f(&g["gap_before_p50_us"]));
    }
    let _ = writeln!(s, "\n-- targets per segment and phase (us per call): lb = sum over launches of max(bytes / read ceiling, flops / WMMA peak); boundary budget = launches x {} us;\n   target = lb + budget; headroom = measured - target; kernel excess = measured - budget - lb", m["boundary_us"]);
    for t in v["targets"].as_array().unwrap_or(&vec![]) {
        let tt = &t["total"];
        let _ = writeln!(s, "[{}] measured {:.1} | lb {:.1} + boundary {:.1} = target {:.1} | headroom {:.1} us ({:.0}% of measured){}", t["seg"].as_str().unwrap_or(""),
                         tt["measured_us"].as_f64().unwrap_or(0.0), tt["lb_us"].as_f64().unwrap_or(0.0), tt["boundary_budget_us"].as_f64().unwrap_or(0.0),
                         tt["target_us"].as_f64().unwrap_or(0.0), tt["headroom_us"].as_f64().unwrap_or(0.0),
                         100.0 * tt["headroom_us"].as_f64().unwrap_or(0.0) / tt["measured_us"].as_f64().unwrap_or(1.0).max(1e-9),
                         tt["unprof_us"].as_f64().map(|u| format!(" | unprofiled {u:.1}")).unwrap_or_default());
        let _ = writeln!(s, "   {:<12} {:>7} {:>10} {:>9} {:>9} {:>10} {:>10} {:>8}", "phase", "launch", "measured", "lb", "boundary", "headroom", "k.excess", "GB/s");
        for r in t["phases"].as_array().unwrap_or(&vec![]) {
            let _ = writeln!(s, "   {:<12} {:>7.1} {:>10.1} {:>9.1} {:>9.1} {:>10.1} {:>10.1} {:>8.0}", r["phase"].as_str().unwrap_or(""), r["launches"].as_f64().unwrap_or(0.0),
                             r["measured_us"].as_f64().unwrap_or(0.0), r["lb_us"].as_f64().unwrap_or(0.0), r["boundary_budget_us"].as_f64().unwrap_or(0.0),
                             r["headroom_us"].as_f64().unwrap_or(0.0), r["kernel_excess_us"].as_f64().unwrap_or(0.0), r["achieved_gbs"].as_f64().unwrap_or(0.0));
        }
    }
    let _ = writeln!(s, "\n-- top kernels per segment (us per call, share, launches per call, GB/s incl. boundary, lb us)");
    if let Some(o) = v["kernels"].as_object() {
        for (seg, ks) in o {
            let _ = writeln!(s, "[{seg}]");
            for k in ks.as_array().unwrap().iter().take(12) {
                let _ = writeln!(s, "   {:>9.1} {:>5.1}% x{:>6.1} {:>6.0} GB/s lb {:>8.1}  {}", k["us"].as_f64().unwrap_or(0.0), 100.0 * k["share"].as_f64().unwrap_or(0.0),
                                 k["launches"].as_f64().unwrap_or(0.0), k["gbs"].as_f64().unwrap_or(0.0), k["lb_us"].as_f64().unwrap_or(0.0), k["name"].as_str().unwrap_or(""));
            }
        }
    }
    let _ = writeln!(s, "\n-- layer types per segment (us per call)");
    if let Some(o) = v["ltypes"].as_object() {
        for (seg, ks) in o {
            let _ = writeln!(s, "[{seg}] {}", ks.as_array().unwrap().iter().map(|k| format!("{} {:.1} ({:.0}%)", k["name"].as_str().unwrap_or(""), k["us"].as_f64().unwrap_or(0.0), 100.0 * k["share"].as_f64().unwrap_or(0.0))).collect::<Vec<_>>().join(", "));
        }
    }
    if let Some(a) = v["kv_depth_fit"].as_array() {
        if !a.is_empty() { let _ = writeln!(s, "\n-- attention time vs depth (fit t = a + b * depth)"); }
        for k in a {
            let _ = writeln!(s, "   [{}] {} T={}: a {} us, {} us per 1k keys, depth {}..{}, short-depth p50 {} us ({} samples)", k["seg"].as_str().unwrap_or(""), k["kernel"].as_str().unwrap_or(""),
                             k["ntok"], k["intercept_us"], k["us_per_1k_keys"], k["depth_min"], k["depth_max"], k["short_depth_p50_us"], k["samples"]);
        }
    }
    if let Some(h) = v["host"].as_object() {
        if !h.is_empty() { let _ = writeln!(s, "\n-- host spans"); }
        for (k, x) in h { let _ = writeln!(s, "   {k}: n {} mean {} us p50 {} us p90 {} us total {} ms", x["n"], x["mean_us"], x["p50_us"], x["p90_us"], x["total_ms"]); }
    }
    let an = v["anomalies"].as_array().cloned().unwrap_or_default();
    let _ = writeln!(s, "\n-- anomalies ({})", an.len());
    let mut an = an;
    let rank = |a: &Value| match a["severity"].as_str() { Some("warn") => 0, _ => 1 };
    an.sort_by_key(rank);
    for a in an.iter().take(80) {
        let ctx: Vec<String> = ["seg", "phase", "layer", "role", "ltype", "B", "kernel"].iter()
            .filter_map(|k| a.get(*k).filter(|x| !x.is_null()).map(|x| if k == &"layer" { format!("L{x}") } else if k == &"B" { format!("B={x}") } else { x.as_str().map(|y| y.to_string()).unwrap_or(x.to_string()) }))
            .collect();
        let _ = writeln!(s, "   [{}/{}] {}: {}", a["severity"].as_str().unwrap_or(""), a["kind"].as_str().unwrap_or(""), ctx.join(" | "), a["detail"].as_str().unwrap_or(""));
    }
    if an.len() > 80 { let _ = writeln!(s, "   ... {} more in the JSON", an.len() - 80); }
    s
}

/// `xtx prof-summary FILE.json`: re-print the human summary of a profile
pub fn summary_cmd(a: &[String]) -> Result<()> {
    let f = a.get(2).context("usage: xtx prof-summary FILE.json")?;
    let v: Value = serde_json::from_str(&std::fs::read_to_string(f)?)?;
    print!("{}", summary_text(&v));
    Ok(())
}

/// `xtx prof-calib [--out F.json] [--read-mb 256] [--set-mb 768]`: measured ceilings for the targets (read bandwidth of the
/// streaming kernel at large sizes, WMMA f16 peak), the boundary and stamp costs, and the overhead of the alternatives
/// (hip events between eager launches, eager vs graph). Sysfs clock / power while measuring.
pub fn calib_cmd(a: &[String]) -> Result<()> {
    let h = Hip::new()?;
    let per: usize = crate::opt(a, "--read-mb").map(|v| v.parse::<usize>().unwrap()).unwrap_or(256) << 20;
    let set: usize = crate::opt(a, "--set-mb").map(|v| v.parse::<usize>().unwrap()).unwrap_or(768) << 20;
    let tel = telemetry_start();
    let gm = h.load_module(&std::fs::read("kernels/gemv.hsaco")?)?;
    let rk = h.kernel(&gm, "read_bw")?;
    let npos = (set / per).max(1);
    let buf = h.alloc(npos * per)?;
    let out = h.alloc(64)?;
    let (e0, e1) = (h.event()?, h.event()?);
    let mut read = vec![];
    for nb in [1536u32, 3072, 6144] {
        let call = |i: usize| h.run(&rk, (nb, 1, 1), 256, &mut Args::new().ptr(unsafe { (buf.ptr as *mut u8).add((i % npos) * per) } as _).i64((per / 16) as i64).buf(&out));
        for i in 0..6 { call(i)?; }
        let mut best = 0f64;
        for r in 0..5 { h.record(&e0)?; for i in 0..6 { call(r * 6 + i)?; } h.record(&e1)?; best = best.max(6.0 * per as f64 / (h.elapsed(&e0, &e1)? as f64 * 1e6)); }
        read.push((nb, best));
        println!("prof-calib: read_bw {} MB per call over {} MB, {nb} workgroups: {best:.1} GB/s", per >> 20, (npos * per) >> 20);
    }
    h.free(buf)?;
    let read_gbs = read.iter().map(|x| x.1).fold(0.0, f64::max);
    let m = h.load_module(&std::fs::read("kernels/prof.hsaco")?)?;
    let wm = wmma_peak(&h, &m)?;
    println!("prof-calib: WMMA f16 peak {wm:.1} TFLOP/s");
    // alternatives: noop chain eager with hip events after every launch vs plain eager vs graph
    let mm = h.load_module(&std::fs::read("kernels/model.hsaco")?)?;
    let noop = h.kernel(&mm, "xtx_noop")?;
    let n = 256;
    let ev: Vec<_> = (0..=n).map(|_| h.event()).collect::<Result<_>>()?;
    let chain = |evs: bool| -> Result<()> {
        for i in 0..n { h.run(&noop, (1, 1, 1), 32, &mut Args::new().buf(&out).i32(1))?; if evs { h.record(&ev[i])?; } }
        Ok(())
    };
    let med = |mut v: Vec<f64>| { v.sort_by(|a, b| a.partial_cmp(b).unwrap()); v[v.len() / 2] };
    let (mut pe, mut pv) = (vec![], vec![]);
    for _ in 0..7 {
        chain(false)?; h.sync()?;
        h.record(&e0)?; chain(false)?; h.record(&e1)?; pe.push(h.elapsed(&e0, &e1)? as f64 * 1e3 / n as f64);
        h.record(&e0)?; chain(true)?; h.record(&e1)?; pv.push(h.elapsed(&e0, &e1)? as f64 * 1e3 / n as f64);
    }
    h.begin_capture_raw()?; chain(false)?; let g = h.end_capture_raw()?;
    let mut pg = vec![];
    for _ in 0..7 { h.graph_launch_raw(&g)?; h.sync()?; h.record(&e0)?; h.graph_launch_raw(&g)?; h.record(&e1)?; pg.push(h.elapsed(&e0, &e1)? as f64 * 1e3 / n as f64); }
    h.graph_destroy(g)?;
    let (pe, pv, pg) = (med(pe), med(pv), med(pg));
    println!("prof-calib: no-op chain of {n}: graph {pg:.3} us/launch, eager {pe:.3} us/launch, eager + hipEventRecord after every launch {pv:.3} us/launch (event overhead {:.3} us)", pv - pe);
    // stamp chain cost (the profiler's own method)
    let ks = h.kernel(&m, "xtx_stamp")?;
    let log = h.alloc(1 << 20)?; h.memset(&log, 0)?;
    h.begin_capture_raw()?;
    for _ in 0..n { h.run(&noop, (1, 1, 1), 32, &mut Args::new().buf(&out).i32(1))?; h.launch_raw(&ks, (1, 1, 1), (64, 1, 1), 0, &mut Args::new().buf(&log).i32((1 << 18) as i32).i32(1).ptr(std::ptr::null_mut()).i32(0))?; }
    let g = h.end_capture_raw()?;
    let mut ps = vec![];
    for _ in 0..7 { h.memset(&log, 0)?; h.graph_launch_raw(&g)?; h.sync()?; h.memset(&log, 0)?; h.record(&e0)?; h.graph_launch_raw(&g)?; h.record(&e1)?; ps.push(h.elapsed(&e0, &e1)? as f64 * 1e3 / n as f64); }
    h.graph_destroy(g)?;
    let ps = med(ps);
    println!("prof-calib: graph no-op chain with a stamp after every launch {ps:.3} us/launch (stamp overhead {:.3} us per launch)", ps - pg);
    tel.stop.store(true, Ordering::SeqCst);
    if let Some(t) = tel.th { let _ = t.join(); }
    let sm = tel.samples.lock().unwrap();
    let busy: Vec<_> = sm.iter().filter(|x| x.5 > 30).collect();
    let sclk = if busy.is_empty() { 0.0 } else { busy.iter().map(|x| x.1 as f64).sum::<f64>() / busy.len() as f64 };
    let pw = if busy.is_empty() { 0.0 } else { busy.iter().map(|x| x.3 as f64).sum::<f64>() / busy.len() as f64 };
    println!("prof-calib: sclk {sclk:.0} MHz, power {pw:.0} W while busy ({} samples)", busy.len());
    let v = json!({"schema": "xtx-prof-calib/1", "read_gbs": r1(read_gbs), "read_by_wgs": read.iter().map(|x| json!([x.0, r1(x.1)])).collect::<Vec<_>>(),
        "read_mb_per_call": per >> 20, "read_set_mb": (npos * per) >> 20, "wmma_tflops": r1(wm),
        "noop_graph_us": r3(pg), "noop_eager_us": r3(pe), "noop_eager_events_us": r3(pv), "event_overhead_us": r3(pv - pe), "stamp_graph_us": r3(ps),
        "stamp_overhead_us": r3(ps - pg), "sclk_mhz": r1(sclk), "power_w": r1(pw), "identity": identity(&h)});
    if let Some(f) = crate::opt(a, "--out") { std::fs::write(f, serde_json::to_string_pretty(&v)?)?; println!("prof-calib: written {f}"); }
    Ok(())
}

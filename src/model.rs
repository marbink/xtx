//! Shared Infinity Cache / non-temporal policy helpers, profiler constants, and sampling configuration.
use crate::hip::Hip;
use anyhow::Result;
use std::cell::Cell;
use std::ffi::c_void;

/// Infinity Cache study: XTX_IC=g1,g2,.. selects groups of main-model loads made non-temporal (no allocation in the L2
/// / Infinity Cache; default IC_DEFAULT, XTX_IC=none = off):
/// w (the main model's GEMV weights), head (the main LM head), wproj / wout / wexp (subsets of w, see role_nt).
/// The MTP block and the draft head keep cached loads.
pub(crate) fn ic_nt(group: &str) -> bool {
    static V: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    let v = V.get_or_init(ic_groups);
    v.split(',').any(|x| x == group || x == "all")
}

/// Default XTX_IC groups; XTX_IC=none = everything allocates.
pub(crate) const IC_DEFAULT: &str = "w,router,ab,state,replay";

pub(crate) fn ic_groups() -> String {
    match std::env::var("XTX_IC") {
        Ok(v) if v == "none" || v == "0" => String::new(),
        Ok(v) => v,
        Err(_) => IC_DEFAULT.to_string(),
    }
}

/// Legacy switch: XTX_NT=1 = every main-model GEMV (layers + LM head) non-temporal.
pub(crate) fn nt_legacy() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("XTX_NT").map(|v| v == "1").unwrap_or(false))
}

/// XTX_IC GEMV groups: wproj, wout, wexp, w (the three), head (the main LM head).
pub(crate) fn role_nt(group: &str) -> bool {
    nt_legacy() || ic_nt(group) || (group != "head" && ic_nt("w"))
}

/// Sets QKernels::ntrole for one GEMV call site (effective only inside an NtOn region = the main model), restores it.
pub(crate) struct NtRole<'a>(&'a Cell<bool>, bool);
impl<'a> NtRole<'a> {
    pub fn new(c: &'a Cell<bool>, group: &str) -> Self {
        let prev = c.get();
        c.set(role_nt(group));
        Self(c, prev)
    }
}
impl Drop for NtRole<'_> {
    fn drop(&mut self) { self.0.set(self.1); }
}

/// Marks a region as main-model execution so QKernels can select non-temporal weight loads.
pub(crate) struct NtOn<'a>(&'a Cell<bool>, bool);
impl<'a> NtOn<'a> {
    pub fn new(c: &'a Cell<bool>) -> Self {
        let prev = c.get();
        c.set(true);
        Self(c, prev)
    }
}
impl Drop for NtOn<'_> {
    fn drop(&mut self) { self.0.set(self.1); }
}

/// Attention FLOPs per (query token, key): QK and PV over 16 heads x 256 dims.
pub(crate) const ATT_FPK: f64 = 4.0 * 16.0 * 256.0;

/// Dev statistics: XTX_ROUTE_DUMP=FILE appends the expert ids of every routed batch (eager runs only: verify
/// layers and prefill ubatches) as little-endian i32 records [kind (0 verify, 1 prefill), layer, ntok, ids[ntok*8]].
pub(crate) fn route_dump(h: &Hip, kind: i32, layer: usize, ids: *mut c_void, ntok: usize) -> Result<()> {
    use std::io::Write;
    let Ok(path) = std::env::var("XTX_ROUTE_DUMP") else { return Ok(()) };
    h.sync()?;
    let mut v = vec![0u8; ntok * 8 * 4];
    h.d2h_ptr(&mut v, ids)?;
    let mut f = std::fs::OpenOptions::new().create(true).append(true).open(path)?;
    for x in [kind, layer as i32, ntok as i32] { f.write_all(&x.to_le_bytes())?; }
    f.write_all(&v)?;
    Ok(())
}

pub mod spec {
    #[derive(Clone, Copy, Debug)]
    pub struct Sampling {
        pub temp: f32,
        pub top_k: i32,
        pub top_p: f32,
        pub min_p: f32,
        pub rep: f32,
        pub freq: f32,
        pub pres: f32,
        pub last_n: i32,
        pub seed: u64,
    }

    impl Default for Sampling {
        fn default() -> Self {
            Sampling {
                temp: 0.0,
                top_k: 40,
                top_p: 0.95,
                min_p: 0.05,
                rep: 1.0,
                freq: 0.0,
                pres: 0.0,
                last_n: 64,
                seed: 0,
            }
        }
    }

    impl Sampling {
        pub fn greedy(&self) -> bool { self.temp <= 0.0 || self.top_k == 1 }
    }

    /// Workgroups per row of multi-WG greedy argmax (~16k logits per workgroup, at most 32).
    pub fn sample_wgs(vocab: usize) -> u32 {
        if let Some(g) = std::env::var("XTX_SAMPLE_WGS").ok().and_then(|v| v.parse::<u32>().ok()) {
            return g.clamp(1, 32);
        }
        vocab.div_ceil(16384).clamp(1, 32) as u32
    }
}

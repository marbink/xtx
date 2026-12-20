//! Core switches (docs/REFACTOR_PLAN.md step 2.3): the `XTX_*` variables that the core modules read (HIP runtime, GEMM /
//! attention launchers, KV pool, GEMV library, n-gram drafter, cache policy, sampler, debug guards), in one struct.
//! `opts()` reads the environment once, at the first call, and every later call returns the same values. Names, parsing,
//! defaults and the warnings for bad values are the same as in the per-switch readers that were here before. Some of these
//! switches still have an `XTX_Q4_` name (GEMM and KV pool knobs that are generic); the names stay, so that every script
//! keeps working.
//!
//! Not here: XTX_LAUNCH_TRACE (core/trace.rs sets and removes it at run time), XTX_PROFILE and the XTX_PROF_* profiler
//! settings (core/prof.rs, with the --profile argument), XTX_BUILD_ID (build metadata), the argument fallbacks of the
//! n-gram drafter and the draft policy (XTX_Q4_NGRAM*, XTX_MTP_*: read once per construction with their arguments), and
//! LLAMA_ATTN_ROT_DISABLE (KV format parse of main).
use std::sync::OnceLock;

#[derive(Clone, Debug)]
pub struct Opts {
    // ---- debug and statistics
    /// XTX_CHECK=1: guard mode of the MTP path (host validation of the device token / position lists, device guard flags)
    pub check: bool,
    /// XTX_ROUTE_DUMP=FILE: append the expert ids of every routed eager batch to FILE (`route_dump_set`: the variable exists)
    pub route_dump: Option<String>,
    pub route_dump_set: bool,
    // ---- cache policy and sampler (core/shared.rs)
    /// XTX_IC=g1,g2,..: groups of loads made non-temporal (unset: IC_DEFAULT; "none" or "0": none)
    pub ic: String,
    /// XTX_SAMPLE_WGS=N: workgroups per row of the multi-WG argmax (clamped 1..=32 where it is used)
    pub sample_wgs: Option<u32>,
    // ---- GEMM and attention launchers (core/prefill.rs)
    /// XTX_Q4_DEQ_FAST (default "1"): _fd GEMM kernels ("0" off, or a list of type names)
    pub deq_fast: String,
    /// XTX_Q4_GEMM_PIPE (default 1; "0" = None, "split" = 0, 1 | 3 | 4 | 5 | 11)
    pub gemm_pipe: Option<u32>,
    /// XTX_GEMM_PROBE = a..e: timing probes (wrong outputs)
    pub gemm_probe: Option<char>,
    /// XTX_Q4_GEMM_PIPE_TYPES (default "all")
    pub gemm_pipe_types: String,
    /// XTX_Q4_GEMM_BM256=1 (default off)
    pub gemm_bm256: bool,
    /// XTX_Q4_Q8I8 (default 0; "all" = 63, else a site mask & 63)
    pub q8i8: u32,
    /// XTX_Q4_F16EPI (default "all" = 7; "0" = 0, else a mask & 7)
    pub f16epi: u32,
    /// XTX_GEMM_PF (default "q6"; "0", "all")
    pub gemm_pf: String,
    /// XTX_Q4_FATTN_PT: hot pass variant of the f16 QSA attention kernel (default 1)
    pub fattn_pt: Option<String>,
    /// XTX_DEC_ATTN (default "fdx")
    pub dec_attn: String,
    /// XTX_GDN_CHUNK (default on) and XTX_GDN_CHUNK_MIN (default 64)
    pub gdn_chunk: bool,
    pub gdn_chunk_min: usize,
    // ---- paged KV pool (core/kvpool.rs)
    /// XTX_Q4_PAGED_KV = 1 | on | true (default off)
    pub paged_kv: bool,
    /// XTX_Q4_PAGED_PERM=1 (default off): scrambled physical page allocator (tests)
    pub paged_perm: bool,
    // ---- GEMV library (core/quant/gemv.rs)
    /// XTX_Q4_MOEFUSE (default on): routed + shared expert gate/up and down in one launch each
    pub moefuse: bool,
    // ---- n-gram / suffix drafter (core/spec/ngdraft.rs)
    /// XTX_Q4_SUFFIX (default on), XTX_Q4_SUFFIX_MINEXT (default 8), XTX_Q4_NGSYNC_FULL=1 (default off)
    pub suffix: bool,
    pub suffix_min_ext: usize,
    pub ngsync_full: bool,
    // ---- HIP runtime (core/hip.rs)
    /// XTX_STREAM_PRIO=P: create the stream with priority P
    pub stream_prio: Option<i32>,
    /// XTX_PAD_NOOP=1: a no-op kernel after every kernel (probe)
    pub pad_noop: bool,
    /// XTX_STAGED_UPLOAD (default on): host-to-device copies through a pinned staging buffer
    pub staged_upload: bool,
    /// XTX_GRAPH_FLAGS=F (default 0), XTX_GRAPH_UPLOAD=1 (default off)
    pub graph_flags: u64,
    pub graph_upload: bool,
}

fn var(k: &str) -> Option<String> { std::env::var(k).ok() }
fn on(k: &str, d: bool) -> bool { std::env::var(k).map(|v| v != "0").unwrap_or(d) }
fn one(k: &str) -> bool { std::env::var(k).map(|v| v == "1").unwrap_or(false) }

impl Opts {
    pub fn from_env() -> Self {
        Opts {
            check: one("XTX_CHECK"),
            route_dump: var("XTX_ROUTE_DUMP"),
            route_dump_set: std::env::var_os("XTX_ROUTE_DUMP").is_some(),
            ic: match std::env::var("XTX_IC") {
                Ok(v) if v == "none" || v == "0" => String::new(),
                Ok(v) => v,
                Err(_) => crate::core::shared::IC_DEFAULT.to_string(),
            },
            sample_wgs: var("XTX_SAMPLE_WGS").and_then(|v| v.parse::<u32>().ok()),
            deq_fast: std::env::var("XTX_Q4_DEQ_FAST").unwrap_or_else(|_| "1".into()),
            gemm_pipe: match std::env::var("XTX_Q4_GEMM_PIPE").unwrap_or_default().trim() {
                "0" => None,
                "" => Some(1),
                "split" => Some(0),
                v => match v.parse::<u32>() { Ok(m @ (1 | 3 | 4 | 5 | 11)) => Some(m), _ => { eprintln!("XTX_Q4_GEMM_PIPE={v}: use 0, split, 1, 3, 4, 5 or 11"); Some(1) } },
            },
            gemm_probe: var("XTX_GEMM_PROBE").and_then(|v| v.trim().chars().next()).filter(|c| ('a'..='e').contains(c)),
            gemm_pipe_types: std::env::var("XTX_Q4_GEMM_PIPE_TYPES").unwrap_or_else(|_| "all".into()),
            gemm_bm256: one("XTX_Q4_GEMM_BM256"),
            q8i8: match std::env::var("XTX_Q4_Q8I8").unwrap_or_default().trim() {
                "" | "0" => 0,
                "all" => 63,
                v => v.parse::<u32>().unwrap_or_else(|_| { eprintln!("XTX_Q4_Q8I8={v}: use all or a site bit mask (1..63)"); 0 }) & 63,
            },
            f16epi: match std::env::var("XTX_Q4_F16EPI").unwrap_or_default().trim() {
                "0" => 0,
                "" | "all" => 7,
                v => v.parse::<u32>().unwrap_or_else(|_| { eprintln!("XTX_Q4_F16EPI={v}: use all or a bit mask (1..7)"); 0 }) & 7,
            },
            gemm_pf: std::env::var("XTX_GEMM_PF").unwrap_or_else(|_| "q6".into()),
            fattn_pt: var("XTX_Q4_FATTN_PT"),
            dec_attn: std::env::var("XTX_DEC_ATTN").unwrap_or_else(|_| "fdx".into()),
            gdn_chunk: on("XTX_GDN_CHUNK", true),
            gdn_chunk_min: var("XTX_GDN_CHUNK_MIN").and_then(|v| v.parse::<usize>().ok()).unwrap_or(64),
            paged_kv: matches!(var("XTX_Q4_PAGED_KV").as_deref(), Some("1") | Some("on") | Some("true")),
            paged_perm: one("XTX_Q4_PAGED_PERM"),
            moefuse: on("XTX_Q4_MOEFUSE", true),
            suffix: on("XTX_Q4_SUFFIX", true),
            suffix_min_ext: var("XTX_Q4_SUFFIX_MINEXT").and_then(|s| s.parse::<usize>().ok()).unwrap_or(8),
            ngsync_full: one("XTX_Q4_NGSYNC_FULL"),
            stream_prio: var("XTX_STREAM_PRIO").and_then(|v| v.parse::<i32>().ok()),
            pad_noop: one("XTX_PAD_NOOP"),
            staged_upload: on("XTX_STAGED_UPLOAD", true),
            graph_flags: var("XTX_GRAPH_FLAGS").and_then(|v| v.parse::<u64>().ok()).unwrap_or(0),
            graph_upload: one("XTX_GRAPH_UPLOAD"),
        }
    }
}

/// the core switches, read from the environment at the first call
pub fn opts() -> &'static Opts {
    static O: OnceLock<Opts> = OnceLock::new();
    O.get_or_init(Opts::from_env)
}

#[cfg(test)]
mod tests {
    use super::*;
    /// the defaults (no XTX_* variable set): the values of the old per-switch readers
    #[test]
    fn core_opts_defaults() {
        if std::env::vars().any(|(k, _)| k.starts_with("XTX_")) { eprintln!("SKIPPED: XTX_* variables are set"); return; }
        let got = format!("{:?}", Opts::from_env());
        assert_eq!(got, DEFAULTS, "{got}");
    }
    const DEFAULTS: &str = concat!(
        "Opts { check: false, route_dump: None, route_dump_set: false, ic: \"w,router,ab,state,replay\", sample_wgs: None, ",
        "deq_fast: \"1\", gemm_pipe: Some(1), gemm_probe: None, gemm_pipe_types: \"all\", gemm_bm256: false, q8i8: 0, ",
        "f16epi: 7, gemm_pf: \"q6\", fattn_pt: None, dec_attn: \"fdx\", gdn_chunk: true, gdn_chunk_min: 64, paged_kv: false, ",
        "paged_perm: false, moefuse: true, suffix: true, suffix_min_ext: 8, ngsync_full: false, stream_prio: None, ",
        "pad_noop: false, staged_upload: true, graph_flags: 0, graph_upload: false }",
    );
}

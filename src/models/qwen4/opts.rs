//! Qwen4 switches (docs/REFACTOR_PLAN.md step 2.3): every `XTX_Q4_*` variable (and the other Qwen4-only `XTX_*`
//! variables) that the Qwen4 modules read, in one struct. `opts()` reads the environment once, at the first call
//! (`Q4::new_with_slots` calls it before anything else), and every later call returns the same values. Names, parsing and
//! defaults are the same as in the per-switch `OnceLock` readers that were here before; the accessor functions of the
//! modules (`gdnpf()`, `vatt_on()`, ...) return these fields. Switches read once per call before (`XTX_Q4_SEL3`,
//! `XTX_Q4_HCPF_UPMIX`, `XTX_Q4_MASKSTAT`, `XTX_Q4_DRAFT_IDS`, ...) are now read once per process: the environment does not
//! change while the process runs, so the values are the same.
//!
//! Not here (they also take a command-line argument, or they are not Qwen4 switches): `--draft-vocab` / XTX_ARG_DRAFT_VOCAB
//! (+ _STATE), the `--mtp-cost` / XTX_MTP_COST* fallbacks, LLAMA_ARG_*, and the core switches (src/core/opts.rs).
use std::str::FromStr;
use std::sync::OnceLock;

/// XTX_Q4_MARGIN (default off): the margin gate of the second draft. off | log (verify all drafts as before and print "mar"
/// lines with the margins and the accepted count of every full round, for tuning) | a number T: verify the second draft only
/// when its margin is >= T; XTX_Q4_MARGIN_D1=T1: a round whose first margin is < T1 verifies no draft (a plain step).
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Margin { Off, Log, Thr(f32, f32) }

#[derive(Clone, Debug)]
pub struct Opts {
    // ---- loader
    /// XTX_LAYOUT_DUMP=FILE: Q4::new_with_slots writes the weight plan to FILE (docs/TESTING.md "Weight layout")
    pub layout_dump: Option<String>,
    /// XTX_Q4_QSA (default on): QSA sparse attention when ctx > top-k + pool - 1; 0 = dense attention
    pub qsa: bool,
    /// XTX_Q4_MTP_Q8 (default on): the MTP block mixers converted to Q8_0; 0 = the original Q4_K mixers
    pub mtp_q8: bool,
    /// XTX_Q4_TEST_VOCAB=V (tests only): keep the first V LM-head rows (the loader applies 0 < V < rows)
    pub test_vocab: Option<usize>,
    /// XTX_Q4_ROUTER_BF16: unset = BF16 routers when every value is exact in BF16; 0 = off; any other value = force
    pub router_bf16: Option<bool>,
    /// XTX_Q4_ROUTER_BF16_LOG (set): print how many router values the BF16 rounding changes
    pub router_bf16_log: bool,
    // ---- decode and verify
    /// XTX_Q4_GDNPF=N (default 96): extra workgroups of the GDN launch prefetch ssm_out; 0 = off
    pub gdnpf: u32,
    /// XTX_Q4_ATTPF=N (default 96): extra workgroups of the decode / verify attention prefetch attn_output; 0 = off
    pub attpf: u32,
    /// XTX_Q4_SCSEL=1 (default off): QSA pool score + top-k select in one launch
    pub scsel: bool,
    /// XTX_Q4_SCSEL_G (default 48, at least 5): workgroups of the XTX_Q4_SCSEL launch
    pub scsel_g: u32,
    /// XTX_Q4_COPYFOLD (default on): the 4-byte copies after the argmax / spec_finish are done by those kernels
    pub copyfold: bool,
    /// XTX_Q4_GDNOUT_FUSE=1 (default off): the ssm_out GEMV inside the GDN launch (needs XTX_Q4_GDNPF >= 1)
    pub gdnout_fuse: bool,
    /// XTX_Q4_SELATT_DEC (default on): decode attends through the selection list (fdxs_sel_hh); 0 = gather + fdx_hh
    pub selatt_dec: bool,
    /// XTX_Q4_SEL2 (default on): q4_idx_select2 / 3 (12-bit histogram); 0 = q4_idx_select
    pub sel2: bool,
    /// XTX_Q4_SEL3 (default on; needs SEL2): 3-pass radix select for the rows above 8192 pools
    pub sel3: bool,
    /// XTX_Q4_QSAFUSE (default on): attn_prep + idx_prep in one launch
    pub qsafuse: bool,
    /// XTX_Q4_MIXV_VGPR=1 (default off): q4_mixer_vs
    pub mixv_vgpr: bool,
    /// XTX_Q4_MIXV (default on): q4_mixer_v; 0 = q4_mixer
    pub mixv: bool,
    /// XTX_Q4_SCOREP (default on): the paged indexer score with packed wave sums (q4v_idx_score_p<B>_paged, q4_idx_score_p_ms)
    pub scorep: bool,
    /// XTX_Q4_IC (default on): the XTX_IC cache policy on the Qwen4 decode / MTP paths
    pub ic: bool,
    /// XTX_Q4_HCFUSE (default 3): 0 three launches, 1 hc_pre_down + up_mix, 2 q4_mixer, 3 q4_mixer + router
    pub hcfuse: u8,
    /// XTX_Q4_QSASPLIT (1..=64, default QSA_SCR / 256 = 9): splits of the QSA decode / verify attention
    pub qsasplit: usize,
    /// XTX_Q4_PFSEL=P (default 2048; not a number = off = usize::MAX): prefill batches from position P use selection lists
    pub pfsel: usize,
    /// XTX_Q4_SHORT=0: no QSA short path
    pub no_short: bool,
    // ---- prefill
    /// XTX_Q4_MOEBM=64|128: force the M tile of the grouped MoE GEMMs (default by ubatch size)
    pub moebm: Option<u32>,
    /// XTX_Q4_MOE_TIGHT=1 (default off): grouped MoE GEMM grid of rows / bm + 256 tiles
    pub moe_tight: bool,
    /// XTX_Q4_SWIGLU_EPI (default on): gate/up GEMMs write f16(silu(g) * u) from the epilogue
    pub swiglu_epi: bool,
    /// XTX_Q4_WMMAF (default 2): bf16 WMMA for the prefill f32 projections (0 scalar, 1, 2, 3)
    pub wmmaf: u32,
    /// XTX_Q4_WMMAF_MASK (default 7): bit 0 router, bit 1 ple_kv, bit 2 idx_proj
    pub wmmaf_mask: u32,
    /// XTX_Q4_HCPF_UPMIX=fused: up GEMM + mix in one kernel (q4b_up_mix)
    pub hcpf_upmix_fused: bool,
    /// XTX_Q4_HCDEFER (default off), XTX_Q4_HCPRE_LDS (default off), XTX_Q4_MIX4V (default off), XTX_Q4_IDXS5 (default on),
    /// XTX_Q4_GDNPRE8 (default off): prefill non-GEMM kernel variants (bit-identical)
    pub hcdefer: bool,
    pub hcpre_lds: bool,
    pub mix4v: bool,
    pub idxs5: bool,
    pub gdnpre8: bool,
    /// XTX_Q4_MASKSTAT (set): debug statistics of the prefill attention mask
    pub maskstat: bool,
    /// big4.rs: XTX_Q4_HC_F16, XTX_Q4_MOE_PERSIST, XTX_Q4_FDXFUSE, XTX_Q4_GDN_PRE8H, XTX_Q4_MOE_LPT, XTX_Q4_GDN_WY (default on)
    pub hc_f16: bool,
    pub moe_persist: bool,
    pub fdxfuse: bool,
    pub gdn_pre8h: bool,
    pub moe_lpt: bool,
    pub gdn_wy: bool,
    /// XTX_Q4_MOE_WGS (default 192, clamped 32..=768): persistent MoE workgroups
    pub moe_wgs: u32,
    /// XTX_Q4_IDX_WMMA (default 1, at most 2): prefill indexer score on WMMA
    pub idx_wmma: u32,
    /// XTX_Q4_MOE_SPLIT (default 64, clamped 64..=127): persistent MoE split threshold
    pub moe_split: i32,
    // ---- speculative decoding (model/spec.rs)
    /// XTX_Q4_MARGIN, XTX_Q4_MARGIN_D1
    pub margin: Margin,
    /// XTX_Q4_ARGMAX_MB (default on): the verify argmax with 64 workgroups per row
    pub argmax_mb: bool,
    /// XTX_Q4_VATT (default on): the verify attention as one launch per op for the B tokens
    pub vatt: bool,
    /// XTX_Q4_VGATHER (default 16-cell tiles; =8: q4v_kv_gather)
    pub vgather16: bool,
    /// XTX_Q4_MTP_NT (default on): the MTP block follows XTX_IC
    pub mtp_nt: bool,
    /// XTX_Q4_INGEST=token: the MTP ingest token by token
    pub ingest_token: bool,
    /// XTX_Q4_HOST_FAST (default on): the fast host code of the MTP round
    pub host_fast: bool,
    /// XTX_Q4_ABFUSE (default on): the verify ssm_beta_alpha GEMV inside the GDN launch
    pub abfuse: bool,
    /// XTX_Q4_VSCORE (default on), XTX_Q4_VSCORE_G (default 384), XTX_Q4_VSCORE_SPLIT (default on)
    pub vscore: bool,
    pub vscore_g: u32,
    pub vscore_split: bool,
    /// XTX_Q4_INGEST_TRIM (default on), XTX_Q4_INGEST_IDXB (default on)
    pub ingest_trim: bool,
    pub ingest_idxb: bool,
    /// XTX_Q4_SELATT (default on): the verify attends through the selection lists
    pub selatt: bool,
    /// XTX_Q4_PLE_PIPE (default on): PLE rows of the round gathered while part A runs
    pub ple_pipe: bool,
    /// XTX_Q4_PLE_BATCH (default on): the verify's ple_kv projection in one batched launch
    pub ple_batch: bool,
    /// XTX_Q4_TCDEPTH=D: drafts inside a tool call (default: 3 when nd >= 3)
    pub tcdepth: Option<usize>,
    /// XTX_Q4_DRAFT_IDS (set): print the draft ids of every round (test aid)
    pub draft_ids: bool,
    // ---- multi-slot batch (model/batch.rs)
    /// XTX_Q4_BATCH_MTP (default on): concurrent multi-slot batched MTP
    pub batch_mtp: bool,
    /// XTX_Q4_BATCH_MTP_ND=1|2: draft count of the batched MTP
    pub batch_mtp_nd: Option<usize>,
    // ---- PLE gather (ple.rs)
    /// XTX_Q4_PLE_PF (default on): parallel prefill PLE gather
    pub ple_pf: bool,
    /// XTX_PLE_THREADS (default 64, at least 1): PLE gather threads
    pub ple_threads: usize,
    // ---- server engine (serve.rs)
    /// XTX_Q4_LAST_DEC (default on): a single trailing prompt token runs through the decode graph
    pub last_dec: bool,
    /// XTX_Q4_ADMIT_GUARD (default on): KV pool room check before a concurrent slot is admitted
    pub admit_guard: bool,
    /// XTX_Q4_DEC_PER_CHUNK (default 4, clamped 1..=32): decode steps between concurrent prefill chunks
    pub dec_per_chunk: usize,
    /// XTX_TEST_MAX_NEW=N (test hook): at most N generated tokens
    pub test_max_new: usize,
}

fn var(k: &str) -> Option<String> { std::env::var(k).ok() }
/// on unless the value is "0" (unset: `d`)
fn on(k: &str, d: bool) -> bool { std::env::var(k).map(|v| v != "0").unwrap_or(d) }
/// on only for "1"
fn one(k: &str) -> bool { std::env::var(k).map(|v| v == "1").unwrap_or(false) }
fn set(k: &str) -> bool { std::env::var(k).is_ok() }
fn num<T: FromStr>(k: &str) -> Option<T> { std::env::var(k).ok().and_then(|v| v.parse::<T>().ok()) }

impl Opts {
    pub fn from_env() -> Self {
        Opts {
            layout_dump: var("XTX_LAYOUT_DUMP").filter(|v| !v.is_empty()),
            qsa: on("XTX_Q4_QSA", true),
            mtp_q8: on("XTX_Q4_MTP_Q8", true),
            test_vocab: num::<usize>("XTX_Q4_TEST_VOCAB"),
            router_bf16: match var("XTX_Q4_ROUTER_BF16").as_deref() { Some("0") => Some(false), Some(_) => Some(true), None => None },
            router_bf16_log: set("XTX_Q4_ROUTER_BF16_LOG"),
            gdnpf: num::<u32>("XTX_Q4_GDNPF").unwrap_or(96),
            attpf: num::<u32>("XTX_Q4_ATTPF").unwrap_or(96),
            scsel: on("XTX_Q4_SCSEL", false),
            scsel_g: num::<u32>("XTX_Q4_SCSEL_G").unwrap_or(48u32).max(5),
            copyfold: on("XTX_Q4_COPYFOLD", true),
            gdnout_fuse: on("XTX_Q4_GDNOUT_FUSE", false),
            selatt_dec: on("XTX_Q4_SELATT_DEC", true),
            sel2: on("XTX_Q4_SEL2", true),
            sel3: on("XTX_Q4_SEL3", true),
            qsafuse: on("XTX_Q4_QSAFUSE", true),
            mixv_vgpr: on("XTX_Q4_MIXV_VGPR", false),
            mixv: on("XTX_Q4_MIXV", true),
            scorep: on("XTX_Q4_SCOREP", true),
            ic: on("XTX_Q4_IC", true),
            hcfuse: num::<u8>("XTX_Q4_HCFUSE").unwrap_or(3),
            qsasplit: num::<usize>("XTX_Q4_QSASPLIT").filter(|&v| (1..=64).contains(&v)).unwrap_or(super::consts::QSA_SCR / 256),
            pfsel: std::env::var("XTX_Q4_PFSEL").map(|v| v.parse().unwrap_or(usize::MAX)).unwrap_or(2048),
            no_short: std::env::var("XTX_Q4_SHORT").map(|v| v == "0").unwrap_or(false),
            moebm: num::<u32>("XTX_Q4_MOEBM").filter(|&v| v == 64 || v == 128),
            moe_tight: one("XTX_Q4_MOE_TIGHT"),
            swiglu_epi: on("XTX_Q4_SWIGLU_EPI", true),
            wmmaf: num::<u32>("XTX_Q4_WMMAF").unwrap_or(2),
            wmmaf_mask: num::<u32>("XTX_Q4_WMMAF_MASK").unwrap_or(7),
            hcpf_upmix_fused: std::env::var("XTX_Q4_HCPF_UPMIX").map(|v| v == "fused").unwrap_or(false),
            hcdefer: on("XTX_Q4_HCDEFER", false),
            hcpre_lds: on("XTX_Q4_HCPRE_LDS", false),
            mix4v: on("XTX_Q4_MIX4V", false),
            idxs5: on("XTX_Q4_IDXS5", true),
            gdnpre8: on("XTX_Q4_GDNPRE8", false),
            maskstat: set("XTX_Q4_MASKSTAT"),
            hc_f16: on("XTX_Q4_HC_F16", true),
            moe_persist: on("XTX_Q4_MOE_PERSIST", true),
            fdxfuse: on("XTX_Q4_FDXFUSE", true),
            gdn_pre8h: on("XTX_Q4_GDN_PRE8H", true),
            moe_lpt: on("XTX_Q4_MOE_LPT", true),
            gdn_wy: on("XTX_Q4_GDN_WY", true),
            moe_wgs: num::<u32>("XTX_Q4_MOE_WGS").unwrap_or(192).clamp(32, 768),
            idx_wmma: num::<u32>("XTX_Q4_IDX_WMMA").unwrap_or(1).min(2),
            moe_split: num::<i32>("XTX_Q4_MOE_SPLIT").unwrap_or(64).clamp(64, 127),
            margin: match var("XTX_Q4_MARGIN").as_deref() {
                None | Some("") | Some("off") | Some("0") => Margin::Off,
                Some("log") => Margin::Log,
                Some(t) => Margin::Thr(t.parse().unwrap_or(f32::INFINITY), num::<f32>("XTX_Q4_MARGIN_D1").unwrap_or(f32::NEG_INFINITY)),
            },
            argmax_mb: on("XTX_Q4_ARGMAX_MB", true),
            vatt: on("XTX_Q4_VATT", true),
            vgather16: std::env::var("XTX_Q4_VGATHER").map(|v| v != "8").unwrap_or(true),
            mtp_nt: on("XTX_Q4_MTP_NT", true),
            ingest_token: std::env::var("XTX_Q4_INGEST").map(|v| v == "token").unwrap_or(false),
            host_fast: on("XTX_Q4_HOST_FAST", true),
            abfuse: on("XTX_Q4_ABFUSE", true),
            vscore: on("XTX_Q4_VSCORE", true),
            vscore_g: num::<u32>("XTX_Q4_VSCORE_G").unwrap_or(384),
            vscore_split: on("XTX_Q4_VSCORE_SPLIT", true),
            ingest_trim: on("XTX_Q4_INGEST_TRIM", true),
            ingest_idxb: on("XTX_Q4_INGEST_IDXB", true),
            selatt: on("XTX_Q4_SELATT", true),
            ple_pipe: on("XTX_Q4_PLE_PIPE", true),
            ple_batch: on("XTX_Q4_PLE_BATCH", true),
            tcdepth: num::<usize>("XTX_Q4_TCDEPTH"),
            draft_ids: set("XTX_Q4_DRAFT_IDS"),
            batch_mtp: on("XTX_Q4_BATCH_MTP", true),
            batch_mtp_nd: num::<usize>("XTX_Q4_BATCH_MTP_ND").filter(|&v| (1..=2).contains(&v)),
            ple_pf: on("XTX_Q4_PLE_PF", true),
            ple_threads: num::<usize>("XTX_PLE_THREADS").unwrap_or(64).max(1),
            last_dec: on("XTX_Q4_LAST_DEC", true),
            admit_guard: on("XTX_Q4_ADMIT_GUARD", true),
            dec_per_chunk: num::<usize>("XTX_Q4_DEC_PER_CHUNK").unwrap_or(4).clamp(1, 32),
            test_max_new: num::<usize>("XTX_TEST_MAX_NEW").unwrap_or(usize::MAX),
        }
    }
}

/// the Qwen4 switches, read from the environment at the first call
pub fn opts() -> &'static Opts {
    static O: OnceLock<Opts> = OnceLock::new();
    O.get_or_init(Opts::from_env)
}

/// /stats.json "effective": (name, effective value, default) of the important switches, in the order of the page
/// (REFACTOR_PLAN step 2.3: the model gives this list; P3 makes it `Model::effective_flags`)
pub fn effective_flags() -> Vec<(&'static str, String, &'static str)> {
    let o = opts();
    let env = |k: &str| std::env::var(k).ok();
    let f = |b: bool| -> String { if b { "on" } else { "off" }.to_string() };
    let c = crate::core::opts::opts();
    let f16epi = c.f16epi;
    vec![
        ("XTX_Q4_WMMAF", o.wmmaf.to_string(), "2"),
        ("XTX_Q4_WMMAF_MASK", o.wmmaf_mask.to_string(), "7"),
        ("XTX_Q4_PFSEL", if o.pfsel == usize::MAX { "off".into() } else { o.pfsel.to_string() }, "2048"),
        ("XTX_Q4_FDXFUSE", f(o.fdxfuse), "on"),
        ("XTX_Q4_IDX_WMMA", o.idx_wmma.to_string(), "1"),
        ("XTX_Q4_GDN_PRE8H", f(o.gdn_pre8h), "on"),
        ("XTX_Q4_GDN_WY", f(o.gdn_wy), "on"),
        ("XTX_Q4_HC_F16", f(o.hc_f16), "on"),
        ("XTX_Q4_MOE_PERSIST", f(o.moe_persist), "on"),
        ("XTX_Q4_MOE_LPT", f(o.moe_lpt), "on"),
        ("XTX_Q4_F16EPI", match f16epi { 0 => "off".into(), 7 => "all".into(), m => m.to_string() }, "all"),
        ("XTX_Q4_SWIGLU_EPI", f(o.swiglu_epi), "on"),
        ("XTX_Q4_QSAFUSE", f(o.qsafuse), "on"),
        ("XTX_Q4_INGEST_TRIM", f(o.ingest_trim), "on"),
        ("XTX_Q4_PLE_PIPE", f(o.ple_pipe), "on"),
        ("XTX_Q4_PLE_PF", f(o.ple_pf), "on"),
        ("XTX_Q4_LAST_DEC", f(o.last_dec), "on"),
        ("XTX_Q4_IC", f(o.ic), "on"),
        // ngdraft.rs from_env: on unless "0" or empty (--ngram forces it on: see config.ngram)
        ("XTX_Q4_NGRAM", if env("XTX_Q4_NGRAM").map(|v| v != "0" && !v.is_empty()).unwrap_or(true) { "on" } else { "off" }.to_string(), "on"),
        ("XTX_Q4_SUFFIX", f(c.suffix), "on"),
        ("XTX_Q4_SUFFIX_MINEXT", c.suffix_min_ext.to_string(), "8"),
        // core/prefill.rs: XTX_GDN_CHUNK (default on) with XTX_GDN_CHUNK_MIN (default 64)
        ("XTX_GDN_CHUNK", if c.gdn_chunk { format!("on (min {})", c.gdn_chunk_min) } else { "off".into() }, "on (min 64)"),
        ("XTX_Q4_PAGED_KV", f(c.paged_kv), "off"),
        ("XTX_Q4_BATCH_MTP", f(o.batch_mtp), "on"),
        ("XTX_Q4_ADMIT_GUARD", f(o.admit_guard), "on"),
        ("XTX_Q4_DEC_PER_CHUNK", o.dec_per_chunk.to_string(), "4"),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    /// the defaults (no XTX_* variable set): the values of the old per-switch readers
    #[test]
    fn qwen4_opts_defaults() {
        if std::env::vars().any(|(k, _)| k.starts_with("XTX_")) { eprintln!("SKIPPED: XTX_* variables are set"); return; }
        let got = format!("{:?}", Opts::from_env());
        assert_eq!(got, DEFAULTS, "{got}");
    }
    const DEFAULTS: &str = concat!(
        "Opts { layout_dump: None, qsa: true, mtp_q8: true, test_vocab: None, router_bf16: None, ",
        "router_bf16_log: false, gdnpf: 96, attpf: 96, scsel: false, scsel_g: 48, copyfold: true, ",
        "gdnout_fuse: false, selatt_dec: true, sel2: true, sel3: true, qsafuse: true, mixv_vgpr: false, ",
        "mixv: true, scorep: true, ic: true, hcfuse: 3, qsasplit: 9, pfsel: 2048, no_short: false, moebm: None, ",
        "moe_tight: false, swiglu_epi: true, wmmaf: 2, wmmaf_mask: 7, hcpf_upmix_fused: false, hcdefer: false, ",
        "hcpre_lds: false, mix4v: false, idxs5: true, gdnpre8: false, maskstat: false, hc_f16: true, ",
        "moe_persist: true, fdxfuse: true, gdn_pre8h: true, moe_lpt: true, gdn_wy: true, moe_wgs: 192, ",
        "idx_wmma: 1, moe_split: 64, margin: Off, argmax_mb: true, vatt: true, vgather16: true, mtp_nt: true, ",
        "ingest_token: false, host_fast: true, abfuse: true, vscore: true, vscore_g: 384, vscore_split: true, ",
        "ingest_trim: true, ingest_idxb: true, selatt: true, ple_pipe: true, ple_batch: true, tcdepth: None, ",
        "draft_ids: false, batch_mtp: true, batch_mtp_nd: None, ple_pf: true, ple_threads: 64, last_dec: true, ",
        "admit_guard: true, dec_per_chunk: 4, test_max_new: 18446744073709551615 }",
    );
    #[test]
    fn switches_report_current_defaults() {
        let s = crate::core::serve::stats::switches(effective_flags());
        let eff = s["effective"].as_array().unwrap();
        let find = |k: &str| eff.iter().find(|e| e["name"] == k).unwrap_or_else(|| panic!("missing switch {k}"));
        assert_eq!(find("XTX_Q4_PFSEL")["default"], json!("2048"));
        assert_eq!(find("XTX_Q4_F16EPI")["default"], json!("all"));
        assert_eq!(find("XTX_Q4_IDX_WMMA")["default"], json!("1"));
        assert_eq!(find("XTX_Q4_SUFFIX_MINEXT")["default"], json!("8"));
        assert_eq!(find("XTX_Q4_PAGED_KV")["default"], json!("off"));
        for k in ["XTX_Q4_FDXFUSE", "XTX_Q4_GDN_PRE8H", "XTX_Q4_GDN_WY", "XTX_Q4_HC_F16", "XTX_Q4_MOE_PERSIST", "XTX_Q4_MOE_LPT", "XTX_Q4_QSAFUSE", "XTX_Q4_PLE_PIPE", "XTX_Q4_PLE_PF", "XTX_Q4_LAST_DEC", "XTX_Q4_SUFFIX"] {
            assert_eq!(find(k)["default"], json!("on"));
        }
    }
    /// /stats.json "effective" (moved from core/serve/stats.rs in P3: the list is Qwen4's): the list of switches, their effective values and defaults (plan step 2.3 keeps it identical
    /// when the switches move into the options structs). Only with no XTX_* variable in the test environment.
    #[test]
    fn stats_effective_switches_default_list() {
        if std::env::vars().any(|(k, _)| k.starts_with("XTX_")) { eprintln!("SKIPPED: XTX_* variables are set"); return; }
        let got: Vec<String> = crate::core::serve::stats::switches(effective_flags())["effective"].as_array().unwrap().iter()
            .map(|e| format!("{}={}|{}|{}", e["name"].as_str().unwrap(), e["value"].as_str().unwrap(), e["default"].as_str().unwrap(), e["set"])).collect();
        let want = EFFECTIVE_DEFAULT;
        assert_eq!(got, want, "effective switch list: {got:#?}");
    }
    const EFFECTIVE_DEFAULT: &[&str] = &[
        "XTX_Q4_WMMAF=2|2|false",
        "XTX_Q4_WMMAF_MASK=7|7|false",
        "XTX_Q4_PFSEL=2048|2048|false",
        "XTX_Q4_FDXFUSE=on|on|false",
        "XTX_Q4_IDX_WMMA=1|1|false",
        "XTX_Q4_GDN_PRE8H=on|on|false",
        "XTX_Q4_GDN_WY=on|on|false",
        "XTX_Q4_HC_F16=on|on|false",
        "XTX_Q4_MOE_PERSIST=on|on|false",
        "XTX_Q4_MOE_LPT=on|on|false",
        "XTX_Q4_F16EPI=all|all|false",
        "XTX_Q4_SWIGLU_EPI=on|on|false",
        "XTX_Q4_QSAFUSE=on|on|false",
        "XTX_Q4_INGEST_TRIM=on|on|false",
        "XTX_Q4_PLE_PIPE=on|on|false",
        "XTX_Q4_PLE_PF=on|on|false",
        "XTX_Q4_LAST_DEC=on|on|false",
        "XTX_Q4_IC=on|on|false",
        "XTX_Q4_NGRAM=on|on|false",
        "XTX_Q4_SUFFIX=on|on|false",
        "XTX_Q4_SUFFIX_MINEXT=8|8|false",
        "XTX_GDN_CHUNK=on (min 64)|on (min 64)|false",
        "XTX_Q4_PAGED_KV=off|off|false",
        "XTX_Q4_BATCH_MTP=on|on|false",
        "XTX_Q4_ADMIT_GUARD=on|on|false",
        "XTX_Q4_DEC_PER_CHUNK=4|4|false",
    ];
}

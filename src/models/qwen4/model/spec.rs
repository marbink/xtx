//! Qwen4 MTP speculative decoding (phase 3b, Q6): the qwen4exp MTP block (blk.n_layer) as the drafter, exact batched
//! verify, rollback. Child module of q4model (uses its private items).
//!
//! Round (B = nd + 1 tokens: the pending token vt[0] at position pos + nd drafts):
//!   drafts   MTP step i: token vt[i] at dpos with h = pend (i = 0) or the MTP's own residual (i > 0) -> greedy vt[i+1]
//!            (QSA in the MTP layer over its own KV + indexer caches, as the trunk)
//!   verify   the trunk on vt[0..B) at pos.. with kernels whose per-token arithmetic is that of the decode step (the
//!            hc / router kernels take the token from blockIdx.y; batch GEMVs bit-identical to batch 1; attention, the
//!            indexer and the PLE block run per token with the decode functions; GDN through gdn_bw_q4 with B tokens:
//!            reads state slot par, writes slot 1 - par, saves its per-token operands) -> greedy targets st[0..B)
//!   accept   n = leading drafts equal to the previous row's target; emitted vt[0..=n], next pending st[n]
//!   ingest   MTP K / V + indexer keys of vt[0..B) at pos.. paired with (pend, trunk residual rows)
//!   rollback GDN: replay of tokens 0..n from slot par into slot 1 - par when n < B - 1 (gdn_replay); par ^= 1. KV,
//!            indexer raw / pooled keys, the GDN conv ring and the PLE conv ring are indexed by position: the rejected
//!            cells are rewritten by the next round before any query reads them (pools are only formed from a prefix).
//!   finish   pend = trunk residual of row n, pos += n + 1
//! PLE on: the rows of the B tokens are needed in layer 1, so a round is three graphs: D (drafts, copy of vt to host
//! memory), A (embedding + layer 0 of the verify), B (the rest); the host gathers the rows between D and B while A runs.
use super::*;
use std::collections::HashMap;

const AMXV: usize = (8 * BMAX + 1) * 16 * 4;

pub(super) struct SK { pub(super) posv: Kernel, ab: Kernel, gdn_abv: Kernel, gdn_abvo: Kernel, finish_h: Kernel, start: Kernel, accept: Kernel, replay: Kernel, finish: Kernel, mtp_in: Kernel, b_mtp_in: Kernel,
                pub(super) copy_n: Kernel, pub(super) argmax_rows: Kernel, pub(super) argmax_rows_mb: Kernel, act_b: Kernel }

pub(super) struct VBufs {
    pub(super) k: SK,
    pub(super) vt: DevBuf, pub(super) st: DevBuf, nacc: DevBuf, res: DevBuf, stats: DevBuf, posv: DevBuf, dpos: DevBuf, pub par: DevBuf,
    pub(super) r: DevBuf, pub pend: DevBuf, mr: DevBuf, pub(super) mrv: DevBuf, pub(super) xnq: DevBuf, pub(super) xnd: DevBuf,
    pub(super) part: DevBuf, pub(super) li_a: DevBuf, pub(super) li_f: DevBuf,
    pub(super) mf: DevBuf, pub(super) mq: DevBuf, pub(super) md: DevBuf, pub(super) proj: DevBuf, ab: DevBuf, pub(super) q16: DevBuf, pub(super) of: DevBuf, pub(super) oq: DevBuf, pub(super) od: DevBuf,
    pub(super) y: DevBuf, pub(super) ysh: DevBuf, pub(super) ya: DevBuf, pub(super) router: DevBuf, pub(super) ids: DevBuf, pub(super) wts: DevBuf, pub(super) cnt: DevBuf, pub(super) bar: DevBuf, pub(super) gu: DevBuf, pub(super) gus: DevBuf,
    pub(super) aq: DevBuf, pub(super) ad: DevBuf, pub(super) aqs: DevBuf, pub(super) ads: DevBuf, pub(super) amx: DevBuf, pub(super) sav: DevBuf, pub(super) logits: DevBuf, pub(super) cq: DevBuf, pub(super) cd: DevBuf,
    /// batched MTP ingest / multi-slot QSA decode: indexer projections [B][640] and roped indexer queries [B][512]
    pub(super) iproj: DevBuf, pub(super) qidx: DevBuf,
    /// OPT audit A1: PLE embeddings [B][D] and projections [B][HD + D] of the batched ple_kv GEMV
    pub(super) pe: DevBuf, pub(super) pkv: DevBuf,
    /// OPT-08 q4_argmax_rows_mb: per-workgroup partials (BMAX x 64 floats + ints) and one ticket counter per row (zero between launches)
    pub(super) apart: DevBuf, pub(super) acnt: DevBuf,
    /// host-mapped: PLE rows of the B tokens, vt copy after the drafts, round result [n, st[0..B)]
    pub(super) hrows: DevBuf, hvt: DevBuf, hres: DevBuf,
    /// XTX_Q4_MARGIN: top-2 logit margin of every draft step (host-mapped, written by argmax_mb_m) and the workgroup second-best scratch
    hmar: DevBuf, mp2: DevBuf,
    /// batched verify attention (XTX_Q4_VATT, docs/QWEN4.md 22); None: the per-token path
    pub(super) va: Option<VAtt>,
}

/// XTX_Q4_MARGIN: how many of the MTP drafts a round verifies, from the top-2 logit margin of the drafts (idea 1 of the study of
/// rx7900xtx-local-llm; the verify is exact for every width, so only speed changes). off (default) | log (verify all drafts as before and
/// print "mar" lines with the margins and the accepted count of every full round, for tuning) | a number T: verify the second draft only when
/// its margin is >= T; XTX_Q4_MARGIN_D1=T1: a round whose first margin is < T1 verifies no draft (a plain step).
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Margin { Off, Log, Thr(f32, f32) }
pub fn margin_mode() -> Margin {
    static B: std::sync::OnceLock<Margin> = std::sync::OnceLock::new();
    *B.get_or_init(|| match std::env::var("XTX_Q4_MARGIN").ok().as_deref() {
        None | Some("") | Some("off") | Some("0") => Margin::Off,
        Some("log") => Margin::Log,
        Some(t) => Margin::Thr(t.parse().unwrap_or(f32::INFINITY), std::env::var("XTX_Q4_MARGIN_D1").ok().and_then(|v| v.parse().ok()).unwrap_or(f32::NEG_INFINITY)),
    })
}
/// XTX_Q4_ARGMAX_MB=0: the verify argmax as one workgroup per row (q4_argmax_rows) instead of 64 per row (default 1, OPT-08)
pub(super) fn argmax_mb_on() -> bool { static B: std::sync::OnceLock<bool> = std::sync::OnceLock::new(); *B.get_or_init(|| std::env::var("XTX_Q4_ARGMAX_MB").map(|v| v != "0").unwrap_or(true)) }
/// XTX_Q4_VATT: the verify's attention (indexer, top-k, gather, attention, merge) as one launch per op for the B tokens
/// (bit-identical per token to the decode step; docs/QWEN4.md 22). Default on since the 2026-12-06 B1 window;
/// XTX_Q4_VATT=0: one launch per op and token (the old path)
pub fn vatt_on() -> bool { static B: std::sync::OnceLock<bool> = std::sync::OnceLock::new(); *B.get_or_init(|| std::env::var("XTX_Q4_VATT").map(|v| v != "0").unwrap_or(true)) }
/// XTX_Q4_VGATHER=8: the batched verify gathers with q4_kv_gather's 8-byte V pieces (q4v_kv_gather); default: 16-cell tiles
/// (q4v_kv_gather16) for B >= 2 (B = 1: q4v_kv_gather, the faster one for a single scratch)
fn gather16() -> bool { static B: std::sync::OnceLock<bool> = std::sync::OnceLock::new(); *B.get_or_init(|| std::env::var("XTX_Q4_VGATHER").map(|v| v != "8").unwrap_or(true)) }
/// indexer projection rows [k_raw 128 | 4 query heads x 128]: the k_raw rows (the only ones the MTP ingest keeps)
pub(super) const IDX_KR: usize = 128;

/// per-token QSA buffers of the batched verify attention: pool scores [B][ctx / 4], selections [B][QSA_SEL_ROW], compact K / V
/// scratch caches per token (2 kv heads of QSA_SCR cells each), split partials of B tokens (po / pml, fdq layout)
pub(super) struct VAtt {
    prep: Kernel, prep_f: Kernel, ingest_f: Kernel, score: Kernel, score_b: Kernel, score_bn: Vec<Kernel>, select: Kernel, gather: Kernel, gather16: Kernel,
    pub(super) scores: DevBuf, pub(super) sel: DevBuf, ks: DevBuf, vs: DevBuf, pub(super) po: DevBuf, pub(super) pml: DevBuf,
    pub(super) lds: usize, kts: usize, vts: usize,
}

impl VBufs {
    /// qsa: (hsk, hsv) of the QSA scratch (QSA_SCR cells) when QSA is on: the batched verify attention's buffers (XTX_Q4_VATT)
    #[allow(clippy::too_many_arguments)]
    pub fn new(h: &Hip, m: &Module, n_gdn: usize, vocab: usize, ctx: usize, mtp: bool, max_slots: usize, nsplit: usize,
               qsa: Option<(usize, usize)>) -> Result<Self> {
        let kk = |n: &str| h.kernel(m, n);
        let k = SK { posv: kk("q4_posv")?, ab: kk("q4v_ab")?, gdn_abv: kk("gdn_bw_q4_abv")?, gdn_abvo: kk("gdn_bw_q4_abvo")?, finish_h: kk("q4_spec_finish_h")?, start: kk("q4_spec_start")?, accept: kk("spec_accept")?, replay: kk("gdn_replay")?, finish: kk("q4_spec_finish")?,
                     mtp_in: kk("q4_mtp_in")?, b_mtp_in: kk("q4b_mtp_in")?, copy_n: kk("q4_copy_n")?, argmax_rows: kk("q4_argmax_rows")?, argmax_rows_mb: kk("q4_argmax_rows_mb")?,
                     act_b: kk("moe_act_b")? };
        let a = |n: usize| h.alloc(n);
        let bm = BMAX;
        let v = VBufs {
            k,
            vt: a(64)?, st: a(64)?, nacc: a(16)?, res: a(64)?, stats: a(16)?, posv: a(64)?, dpos: a(16)?, par: a(16)?,
            r: a(bm * sz(HD))?, pend: a(if mtp { max_slots * sz(HD) } else { 4 })?, mr: a(sz(HD))?, mrv: a(bm * sz(HD))?, xnq: a(bm * HD)?, xnd: a(bm * sz(HD / 32))?,
            part: a(bm * sz(256))?, li_a: a(bm * sz(264))?, li_f: a(bm * sz(264))?, mf: a(bm * sz(D))?, mq: a(bm * D)?, md: a(bm * sz(D / 32))?,
            proj: a(bm * sz(GDN_QKVZ_ROWS))?, ab: a(bm * sz(64))?, q16: a(bm * 16 * 256 * 2)?, of: a(bm * sz(OUT_DIM))?, oq: a(bm * OUT_DIM)?,
            od: a(bm * sz(128))?, y: a(bm * 8 * sz(D))?, ysh: a(bm * sz(D))?, ya: a(bm * sz(D))?, router: a(bm * sz(264))?,
            ids: a(bm * 8 * 4)?, wts: a(bm * sz(9))?, cnt: a(bm * 64)?, bar: a(bm * 32)?, gu: a(bm * 8 * sz(1024))?, gus: a(bm * sz(1024))?,
            aq: a(bm * 8 * 512)?, ad: a(bm * 8 * sz(16))?, aqs: a(bm * 512)?, ads: a(bm * sz(16))?, amx: a(AMXV)?,
            sav: a(if mtp { n_gdn.max(1) * bm * sz(SAV) } else { 4 })?, logits: a(bm * sz(vocab))?, cq: a(bm * 4 * 4096)?, cd: a(bm * 4 * sz(128))?,
            iproj: a(bm * sz(IDX_PROJ_ROWS))?, qidx: a(bm * sz(IDX_Q_ROWS))?, pe: a(bm * sz(D))?, pkv: a(bm * sz(HD + D))?, apart: a(bm * 64 * 8)?, acnt: a(64)?,
            hrows: h.host_alloc(bm * 16 * PLE_ROW)?, hvt: h.host_alloc(64)?, hres: h.host_alloc(64)?, hmar: h.host_alloc(64)?, mp2: a(1024)?,
            va: None,
        };
        let mut v = v;
        if let (Some((hsk, hsv)), true) = (qsa, vatt_on() || max_slots > 1) {
            let nsp = crate::models::qwen4::model::qsa_nsp();
            let need_scr = !selatt_on();
            let va = VAtt { prep: kk("q4v_idx_prep")?, prep_f: kk("q4v_attn_idx_prep")?, ingest_f: kk("q4v_ingest_kv_idx_prep")?, score: kk("q4v_idx_score")?, score_b: kk("q4v_idx_score_b")?, score_bn: (1..=BMAX).map(|b| kk(&format!("q4v_idx_score_b{b}"))).collect::<Result<Vec<_>>>()?, select: kk(crate::models::qwen4::model::sel_name(true))?, gather: kk("q4v_kv_gather")?, gather16: kk("q4v_kv_gather16")?,
                            scores: a(bm * sz(ctx / 4))?, sel: a(bm * 4 * QSA_SEL_ROW)?,
                            ks: a(if need_scr { bm * 2 * hsk } else { 4 })?, vs: a(if need_scr { bm * 2 * hsv } else { 4 })?,
                            po: a(bm * sz(nsp * 16 * 256))?, pml: a(bm * sz(nsp * 16 * 2))?, lds: ctx / 4, kts: 2 * hsk, vts: 2 * hsv };
            for b in [&va.sel, &va.ks, &va.vs] { h.memset(b, 0)?; }
            v.va = Some(va);
        } else if qsa.is_none() && max_slots > 1 {
            let va = VAtt { prep: kk("q4v_idx_prep")?, prep_f: kk("q4v_attn_idx_prep")?, ingest_f: kk("q4v_ingest_kv_idx_prep")?, score: kk("q4v_idx_score")?, score_b: kk("q4v_idx_score_b")?, score_bn: vec![], select: kk(crate::models::qwen4::model::sel_name(true))?, gather: kk("q4v_kv_gather")?, gather16: kk("q4v_kv_gather16")?,
                            scores: a(4)?, sel: a(4)?, ks: a(4)?, vs: a(4)?,
                            po: a(bm * sz(nsplit * 16 * 256))?, pml: a(bm * sz(nsplit * 16 * 2))?, lds: 0, kts: 0, vts: 0 };
            v.va = Some(va);
        }
        for b in [&v.vt, &v.st, &v.nacc, &v.res, &v.stats, &v.posv, &v.dpos, &v.par, &v.pend, &v.mr, &v.cnt, &v.bar, &v.amx, &v.ids, &v.wts, &v.acnt] { h.memset(b, 0)?; }
        Ok(v)
    }
}

/// Opt Q4-1: compact draft LM head (Qwen3.6 Opt 5 `--draft-vocab`): the MTP draft steps run the LM-head GEMV over N rows
/// only; verification always uses the full head, so the emitted tokens never change (only acceptance / speed).
/// w = Some: the head rows of the first N distinct ids of a ranked list gathered into a compact matrix of the same
/// quantisation, map = those ids on the device (argmax row -> token id); w = None: the first N rows of the head (no copy).
/// full_steps: draft steps 0..full_steps keep the full head (hybrid).
pub struct DHead { pub(super) w: Option<DevBuf>, pub(super) map: Option<DevBuf>, pub(super) mat: Mat, pub n: usize, pub full_steps: usize, pub bytes: usize, pub label: String,
                  /// prompt mode: the base id order (ranked file or 0..vocab) and the installed selection (draft_head_prompt)
                  base: Option<Vec<u32>>, sel: Vec<i32> }

/// --draft-vocab-prompt on|off (default on): the compact draft head mixes in the prompt's tokens (13.6)
pub fn draft_prompt(a: &[String]) -> Result<bool> {
    match crate::opt(a, "--draft-vocab-prompt").unwrap_or("on") { "on" => Ok(true), "off" => Ok(false), x => bail!("--draft-vocab-prompt {x}: on|off") }
}

/// XTX_Q4_MTP_NT=0: the MTP block's weights keep the default cache policy (else they follow XTX_IC like the trunk)
pub(super) fn mtp_nt() -> bool { static B: std::sync::OnceLock<bool> = std::sync::OnceLock::new(); *B.get_or_init(|| std::env::var("XTX_Q4_MTP_NT").map(|v| v != "0").unwrap_or(true)) }

fn i32s(v: &[i32]) -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() }

/// XTX_CHECK=1: debug guard mode for the MTP path (host validation of the device token / position lists after the
/// drafts and after every round, device guard flags checked every round; a sync after the drafts)
pub fn xcheck() -> bool { static B: std::sync::OnceLock<bool> = std::sync::OnceLock::new(); *B.get_or_init(|| std::env::var("XTX_CHECK").map(|v| v == "1").unwrap_or(false)) }
fn route_dump_on() -> bool { static B: std::sync::OnceLock<bool> = std::sync::OnceLock::new(); *B.get_or_init(|| std::env::var_os("XTX_ROUTE_DUMP").is_some()) }
fn ingest_token() -> bool { static B: std::sync::OnceLock<bool> = std::sync::OnceLock::new(); *B.get_or_init(|| std::env::var("XTX_Q4_INGEST").map(|v| v == "token").unwrap_or(false)) }

fn rd_i32(h: &Hip, b: &DevBuf, n: usize) -> Result<Vec<i32>> {
    let mut v = vec![0u8; 4 * n];
    h.d2h(&mut v, b)?;
    Ok(v.chunks(4).map(|c| i32::from_le_bytes(c.try_into().unwrap())).collect())
}

/// XTX_Q4_SELATT=0: the verify gathers the selected cells to scratch caches (q4v_kv_gather16) and attends over them
/// (fdxs_hh); default: fdxs_sel_hh reads the layer's caches through the selection lists, no gather launch
/// XTX_Q4_ABFUSE=0: the verify's ssm_beta_alpha GEMV runs as its own launch (q4v_ab) before gdn_bw_q4; default: inside the
/// GDN launch (gdn_bw_q4_abv, bit-identical)
/// XTX_Q4_HOST_FAST=0: the previous host code of the MTP round (history copy for the PLE gather, device sync + synchronous copies on
/// n-gram rounds); default 1 (roadmap section 17 W1 / W5; the same device work and results)
pub(crate) fn host_fast() -> bool { static B: std::sync::OnceLock<bool> = std::sync::OnceLock::new(); *B.get_or_init(|| std::env::var("XTX_Q4_HOST_FAST").map(|v| v != "0").unwrap_or(true)) }
fn abfuse_on() -> bool { static B: std::sync::OnceLock<bool> = std::sync::OnceLock::new(); *B.get_or_init(|| std::env::var("XTX_Q4_ABFUSE").map(|v| v != "0").unwrap_or(true)) }
/// XTX_Q4_VSCORE=0: the verify pool scores with one workgroup grid per token (q4v_idx_score); default: one pass over the pool for
/// all tokens, persistent grid of XTX_Q4_VSCORE_G workgroups (q4v_idx_score_b, same arithmetic)
fn vscore_on() -> bool { static B: std::sync::OnceLock<bool> = std::sync::OnceLock::new(); *B.get_or_init(|| std::env::var("XTX_Q4_VSCORE").map(|v| v != "0").unwrap_or(true)) }
pub(crate) fn vscore_enabled() -> bool { vscore_on() }
static VSCORE_G_CELL: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
#[allow(non_snake_case)]
fn VSCORE_G_get() -> u32 { *VSCORE_G_CELL.get_or_init(|| std::env::var("XTX_Q4_VSCORE_G").ok().and_then(|v| v.parse().ok()).unwrap_or(384)) }
pub(crate) fn vscore_g() -> u32 { VSCORE_G_get() }
pub(crate) fn selatt_enabled() -> bool { selatt_on() }
/// XTX_Q4_INGEST_IDXB=0: the MTP ingest projects the indexer queries / keys token by token (default: one batched launch, bit-identical)
/// XTX_Q4_INGEST_TRIM=0: the batched MTP ingest projects every attn_qkv row (Q, gate, K, V) and every indexer row (k_raw + the 4 query
/// heads) and stores with attn_prep_b + q4b_idx_raw + q4b_idx_pool. Default: only the rows the ingest keeps (K / V: the last 2 * n_head_kv *
/// head_dim qkv rows; k_raw: the first 128 indexer rows; per row the same GEMV arithmetic) and, with QSA on an f16 cache, one
/// q4v_ingest_kv_idx_prep launch (the kv-head and idx_prep code of q4v_attn_idx_prep). K / V / indexer caches bit-identical.
fn ingest_trim_on() -> bool { static B: std::sync::OnceLock<bool> = std::sync::OnceLock::new(); *B.get_or_init(|| std::env::var("XTX_Q4_INGEST_TRIM").map(|v| v != "0").unwrap_or(true)) }
fn ingest_idxb_on() -> bool { static B: std::sync::OnceLock<bool> = std::sync::OnceLock::new(); *B.get_or_init(|| std::env::var("XTX_Q4_INGEST_IDXB").map(|v| v != "0").unwrap_or(true)) }
/// XTX_Q4_VSCORE_SPLIT=0: q4v_idx_score_b (one entry point, switch on B) in place of q4v_idx_score_b1..5 (default; same arithmetic)
fn vscore_split_on() -> bool { static B: std::sync::OnceLock<bool> = std::sync::OnceLock::new(); *B.get_or_init(|| std::env::var("XTX_Q4_VSCORE_SPLIT").map(|v| v != "0").unwrap_or(true)) }
fn selatt_on() -> bool { static B: std::sync::OnceLock<bool> = std::sync::OnceLock::new(); *B.get_or_init(|| std::env::var("XTX_Q4_SELATT").map(|v| v != "0").unwrap_or(true)) }

impl<'g> Q4<'g> {
    pub(super) fn vb(&self) -> &VBufs { self.vb.as_ref().expect("model built without --mtp") }
    pub fn has_mtp(&self) -> bool { self.mtp.is_some() }

    pub(super) fn gemvb(&self, h: &Hip, base: *mut c_void, m: &Mat, xq: *mut c_void, xd: *mut c_void, y: *mut c_void, nb: usize, xtok: usize) -> Result<()> {
        let n = self.ks.gemvb_raw(h, m.q.unwrap(), p(base, m.off), m.k, m.nrows, xq, xd, y, nb, xtok, m.nrows)?;
        self.launches.set(self.launches.get() + n);
        Ok(())
    }

    /// fused mixer over nb tokens (residual rows r + t * 8192): combine of the pending output (na = 9: routed rows
    /// ya + t * ytok + MoE shared row ysh + t * 2048 with wts; na = 1: ya + t * ytok; scatter weights li_prev + 264 t),
    /// grouped norm, down(+inject) -> li + 264 t, up + gated mean -> vb.mf / mq / md rows
    #[allow(clippy::too_many_arguments)]
    pub(super) fn mixer_v(&self, h: &Hip, base: *mut c_void, mx: &Mixer, nb: usize, li: *mut c_void, r: *mut c_void, na: i32, ya: *mut c_void,
               ysh: *mut c_void, ytok: usize, wts: *mut c_void, li_prev: *mut c_void, pre_only: bool, rt: Option<&Layer>) -> Result<bool> {
        let vb = self.vb();
        let u = nb as u32;
        if !pre_only && Self::hcfuse(mx) >= 2 {
            let rtl = rt.filter(|ly| Self::hcfuse(mx) >= 3 && crate::models::qwen4::model::router_fusable(&ly.router));
            let (wr, cnt) = match rtl { Some(ly) => (p(base, ly.router.off), vb.cnt.ptr), None => (null(), null()) };
            let _o = prof::op(|| wop("hc_mixer", &mx.down).lt("hc").tok(nb));
            // Keep grid_barrier co-resident: single launch for nb <= 5 (unchanged), chunks of <= 4 tokens for nb > 5.
            let mut b0 = 0;
            while b0 < nb {
                let c = if nb <= 5 { nb } else { (nb - b0).min(4) };
                let opt = |ptr: *mut c_void, off: usize| if ptr.is_null() { null() } else { p(ptr, off) };
                self.run(h, &self.k.mixer, (64, c as u32, 1), 256, &mut Args::new().ptr(p(base, mx.down.off)).i32(mx.down.nrows as i32)
                    .ptr(p(r, b0 * sz(HD))).ptr(opt(ya, b0 * sz(ytok))).ptr(opt(ysh, b0 * sz(D))).i32(ytok as i32)
                    .ptr(opt(wts, b0 * sz(9))).i32(na).ptr(opt(li_prev, b0 * sz(264))).ptr(p(base, mx.norm))
                    .ptr(p(vb.xnq.ptr, b0 * HD)).ptr(p(vb.xnd.ptr, b0 * sz(HD / 32))).ptr(p(vb.part.ptr, b0 * sz(HD / 32)))
                    .i64(fb(self.eps)).ptr(p(li, b0 * sz(264))).ptr(p(base, mx.up.off))
                    .ptr(p(vb.mf.ptr, b0 * sz(D))).ptr(p(vb.mq.ptr, b0 * D)).ptr(p(vb.md.ptr, b0 * sz(D / 32)))
                    .ptr(p(vb.bar.ptr, b0 * 32)).buf(&self.b.err)
                    .ptr(wr).ptr(p(vb.router.ptr, b0 * sz(264))).ptr(p(vb.ids.ptr, b0 * 8 * 4))
                    .ptr(p(vb.wts.ptr, b0 * sz(9))).ptr(opt(cnt, b0 * 4)))?;
                b0 += c;
            }
            return Ok(rtl.is_some());
        }
        if !pre_only && Self::hcfuse(mx) == 1 {
            let _o = prof::op(|| wop("hc_pre_down", &mx.down).lt("hc").tok(nb));
            self.run(h, &self.k.hc_pre_down, (mx.down.nrows.div_ceil(4) as u32, u, 1), 128, &mut Args::new().ptr(p(base, mx.down.off)).i32(mx.down.nrows as i32)
                .ptr(r).ptr(ya).ptr(ysh).i32(ytok as i32).ptr(wts).i32(na).ptr(li_prev).ptr(p(base, mx.norm)).buf(&vb.xnq).buf(&vb.xnd).buf(&vb.part)
                .i64(fb(self.eps)).ptr(li).buf(&vb.bar).buf(&self.b.err))?;
            let _o = prof::op(|| wop("hc_up", &mx.up).lt("hc").tok(nb));
            self.run(h, &self.k.up_mix, ((D / 32) as u32, u, 1), 256, &mut Args::new().ptr(li).ptr(p(base, mx.up.off)).ptr(r).ptr(p(base, mx.norm))
                .buf(&vb.part).i64(fb(self.eps)).buf(&vb.mf).buf(&vb.mq).buf(&vb.md))?;
            return Ok(false);
        }
        let _o = prof::op(|| Op::new("hc_pre").lt("hc").tok(nb));
        self.run(h, &self.k.hc_pre, ((HD / 256) as u32, u, 1), 256, &mut Args::new().ptr(r).ptr(ya).ptr(ysh).i32(ytok as i32).ptr(wts).i32(na)
            .ptr(li_prev).ptr(p(base, mx.norm)).buf(&vb.xnq).buf(&vb.xnd).buf(&vb.part))?;
        if pre_only { return Ok(false); }
        let _o = prof::op(|| wop("hc_down", &mx.down).lt("hc").tok(nb));
        self.run(h, &self.k.hc_down, (mx.down.nrows.div_ceil(4) as u32, u, 1), 128, &mut Args::new().ptr(p(base, mx.down.off)).i32(mx.down.nrows as i32)
            .buf(&vb.xnq).buf(&vb.xnd).buf(&vb.part).i64(fb(self.eps)).ptr(li))?;
        let _o = prof::op(|| wop("hc_up", &mx.up).lt("hc").tok(nb));
        self.run(h, &self.k.up_mix, ((D / 32) as u32, u, 1), 256, &mut Args::new().ptr(li).ptr(p(base, mx.up.off)).ptr(r).ptr(p(base, mx.norm))
            .buf(&vb.part).i64(fb(self.eps)).buf(&vb.mf).buf(&vb.mq).buf(&vb.md))?;
        Ok(false)
    }

    /// verify: embedding of vt[0..nb) (part != 2) and the trunk layers of the part (1: before the PLE layer, 2: from it,
    /// 0: all), then (part != 1) the head -> vb.st targets
    fn verify_part(&self, h: &Hip, nb: usize, part: u32) -> Result<()> {
        let (b, vb) = (&self.b, self.vb());
        let nl = self.hp.n_layer();
        let u = nb as u32;
        let rr = |t: usize| p(vb.r.ptr, t * sz(HD));
        let split = if self.ple.is_some() { self.run_layers.iter().position(|&l| l >= self.ple_layer).unwrap_or(self.run_layers.len()) } else { self.run_layers.len() };
        let _ph = prof::phase("verify");
        if part != 2 {
            self.run(h, &vb.k.posv, (1, 1, 1), 32, &mut Args::new().buf(&b.pos).buf(&vb.posv).i32(nb as i32))?;
            let eb = self.block(h, nl + 1)?;
            for t in 0..nb {
                self.run(h, &self.k.embed, (1, 1, 1), 64, &mut Args::new().ptr(p(eb, self.embd.off)).ptr(p(vb.vt.ptr, 4 * t)).ptr(rr(t)).i32(self.hp.n_vocab as i32).buf(&b.err))?;
            }
        }
        let theta_scale = (self.hp.rope_base as f32).powf(-2.0 / self.hp.n_rot as f32);
        let range = match part { 1 => 0..split, 2 => split..self.run_layers.len(), _ => 0..self.run_layers.len() };
        for ri in range {
            let il = self.run_layers[ri];
            let ly = &self.layers[il];
            let base = self.block(h, il)?;
            let _l = prof::layer(il as i32, if ly.attn { "attn" } else { "gdn" });
            let na = if ri > 0 { 9 } else { 0 };
            if let Some(pl) = &ly.ple {
                self.mixer_v(h, base, &ly.mix_a, nb, vb.li_a.ptr, vb.r.ptr, na, vb.y.ptr, vb.ysh.ptr, 8 * D, vb.wts.ptr, vb.li_f.ptr, true, None)?;
                if crate::models::qwen4::model::ple_batch_on() && nb > 1 && pl.kv.q.is_some() {
                    // the ple_kv projection (BF16 [D -> HD + D], 42 MB) of all nb tokens in one batched launch (the same per-token arithmetic as the
                    // single-token GEMV), then the per-token blocks in order (they update the ring)
                    for t in 0..nb { self.ple_deq_to(h, p(vb.hrows.ptr, t * 16 * PLE_ROW), p(vb.pe.ptr, t * sz(D)))?; }
                    {
                        let _o = prof::op(|| wop("ple_kv", &pl.kv).lt("ple").tok(nb));
                        let n = self.ks.gemvfb_raw(h, pl.kv.q.unwrap(), p(base, pl.kv.off), pl.kv.k, pl.kv.nrows, vb.pe.ptr, vb.pkv.ptr, nb, D, HD + D)?;
                        self.launches.set(self.launches.get() + n);
                    }
                    for t in 0..nb { self.ple_core(h, base, pl, rr(t), p(vb.posv.ptr, 4 * t), p(vb.pkv.ptr, t * sz(HD + D)), false)?; }
                } else {
                    for t in 0..nb {
                        self.ple_block(h, base, pl, rr(t), p(vb.posv.ptr, 4 * t), p(vb.hrows.ptr, t * 16 * PLE_ROW), false)?;
                    }
                }
                self.mixer_v(h, base, &ly.mix_a, nb, vb.li_a.ptr, vb.r.ptr, 0, null(), null(), 0, null(), null(), false, None)?;
            } else {
                self.mixer_v(h, base, &ly.mix_a, nb, vb.li_a.ptr, vb.r.ptr, na, vb.y.ptr, vb.ysh.ptr, 8 * D, vb.wts.ptr, vb.li_f.ptr, false, None)?;
            }
            if ly.attn {
                let _o = prof::op(|| wop("attn_qkv", &ly.qkv).tok(nb));
                self.gemvb(h, base, &ly.qkv, vb.mq.ptr, vb.md.ptr, vb.proj.ptr, nb, D)?;
                let kvl = ly.kv_idx;
                let (kcl, vcl) = (p(b.kc.ptr, kvl * self.hp.n_head_kv * self.kv.hsk(self.kv_ctx)), p(b.vc.ptr, kvl * self.hp.n_head_kv * self.kv.hsv(self.kv_ctx)));
                let qsa_v = vb.va.is_some() && self.qsa && self.pk.dec_attn == "fdx";
                let fuse = qsa_v && crate::models::qwen4::model::qsafuse_on() && !self.kv.vq4;
                if !fuse {
                    let _o = prof::op(|| Op::new("attn_prep").tok(nb));
                    self.launches.set(self.launches.get() + 1);
                    self.attn_prep(h, vb.proj.ptr, ly.qkv.nrows, p(base, ly.qn), p(base, ly.kn), kcl, vcl, b.pos.ptr, nb, vb.q16.ptr,
                                   1.0 / (self.hp.head_dim as f32).sqrt(), theta_scale)?;
                }
                if qsa_v {
                    self.attn_v(h, base, ly, nb, theta_scale, kcl, vcl, fuse)?;
                } else {
                    for t in 0..nb {
                        self.attn_tok(h, base, ly, p(vb.posv.ptr, 4 * t), theta_scale, kcl, vcl, p(vb.mf.ptr, t * sz(D)), p(vb.q16.ptr, t * 16 * 256 * 2),
                                      p(vb.proj.ptr, t * sz(ly.qkv.nrows)), p(vb.of.ptr, t * sz(OUT_DIM)), p(vb.oq.ptr, t * OUT_DIM), p(vb.od.ptr, t * sz(128)), false)?;
                    }
                }
                let _o = prof::op(|| wop("attn_out", &ly.wo).tok(nb));
                self.gemvb(h, base, &ly.wo, vb.oq.ptr, vb.od.ptr, vb.ya.ptr, nb, ly.wo.k)?;
            } else {
                let _o = prof::op(|| { let o = wop("gdn_qkvz", &ly.qkvz).tok(nb); o.bytes(o.bytes + wbytes(&ly.ab)).flops(o.flops + 2.0 * (ly.ab.nrows * ly.ab.k) as f64) });
                self.gemvb(h, base, &ly.qkvz, vb.mq.ptr, vb.md.ptr, vb.proj.ptr, nb, D)?;
                if ly.ab.q != Some(QType::Q8_0) || ly.ab.k != D || ly.ab.nrows != 64 { bail!("MTP verify: ssm_beta_alpha Q8_0 [2048 -> 64] expected"); }
                let gi = ly.gdn_idx;
                let mut gdn_out_done = false;
                if abfuse_on() {
                    if nb > BMAX { bail!("MTP verify: {nb} tokens > {BMAX}"); }
                    let _o = prof::op(|| Op::new("gdn").bytes(GDN_STATE_BYTES + (nb * SAV * 4) as u64).tok(nb));
                    let npf = crate::models::qwen4::model::gdnpf();
                    let (pfp, pf16) = if npf > 0 { crate::models::qwen4::model::pf_range(base, &ly.ssm_out) } else { (null(), 0) };
                    let args = Args::new().buf(&vb.proj).ptr(p(base, ly.ab.off)).buf(&vb.mq).buf(&vb.md)
                        .ptr(p(base, ly.convw)).ptr(p(base, ly.dt))
                        .ptr(p(base, ly.ssm_a)).ptr(p(base, ly.ssm_norm)).ptr(p(b.conv.ptr, gi * sz(RING * GDN_CONV_CH))).ptr(p(b.state.ptr, gi * sz(self.gstride)))
                        .buf(&vb.par).i64(GSTATE as i64).buf(&b.pos).i32(nb as i32).ptr(null()).buf(&vb.oq).buf(&vb.od)
                        .ptr(p(vb.sav.ptr, gi * sz(BMAX * SAV))).i64(fb(self.eps)).i32(0).ptr(pfp).i64(pf16);
                    if crate::models::qwen4::model::gdnout_ok(&ly.ssm_out) {
                        // GDN scan + ssm_out GEMV of the nb tokens in one launch (bit-identical to the gemvb below)
                        let _o2 = prof::op(|| wop("gdn_out", &ly.ssm_out).tok(nb));
                        self.run(h, &vb.k.gdn_abvo, (32 + npf, 1, 1), 1024, &mut args.ptr(p(base, ly.ssm_out.off)).buf(&vb.ya).i32(ly.ssm_out.k as i32)
                            .i32(ly.ssm_out.nrows as i32).ptr(p(b.gh.ptr, crate::models::qwen4::model::GDNO_CNT)).buf(&b.err))?;
                        gdn_out_done = true;
                    } else {
                        self.run(h, &vb.k.gdn_abv, (32 + npf, 1, 1), 1024, &mut { args })?;
                    }
                } else {
                    self.run(h, &vb.k.ab, (64, u, 1), 32, &mut Args::new().ptr(p(base, ly.ab.off)).buf(&vb.mq).buf(&vb.md).buf(&vb.ab))?;
                    let _o = prof::op(|| Op::new("gdn").bytes(GDN_STATE_BYTES + (nb * SAV * 4) as u64).tok(nb));
                    self.run(h, &self.k.gdn, (32, 1, 1), 1024, &mut Args::new().buf(&vb.proj).buf(&vb.ab).ptr(p(base, ly.convw)).ptr(p(base, ly.dt))
                        .ptr(p(base, ly.ssm_a)).ptr(p(base, ly.ssm_norm)).ptr(p(b.conv.ptr, gi * sz(RING * GDN_CONV_CH))).ptr(p(b.state.ptr, gi * sz(self.gstride)))
                        .buf(&vb.par).i64(GSTATE as i64).buf(&b.pos).i32(nb as i32).ptr(null()).buf(&vb.oq).buf(&vb.od)
                        .ptr(p(vb.sav.ptr, gi * sz(BMAX * SAV))).i64(fb(self.eps)).i32(0))?;
                }
                if !gdn_out_done {
                    let _o = prof::op(|| wop("gdn_out", &ly.ssm_out).tok(nb));
                    self.gemvb(h, base, &ly.ssm_out, vb.oq.ptr, vb.od.ptr, vb.ya.ptr, nb, ly.ssm_out.k)?;
                }
            }
            let routed = self.mixer_v(h, base, &ly.mix_f, nb, vb.li_f.ptr, vb.r.ptr, 1, vb.ya.ptr, null(), D, null(), vb.li_a.ptr, false, Some(ly))?;
            self.moe_v(h, base, ly, nb, routed)?;
        }
        if part == 1 { return Ok(()); }
        let hb = self.block(h, nl)?;
        let pend = !self.run_layers.is_empty();
        self.mixer_v(h, hb, &self.head_mix, nb, vb.li_a.ptr, vb.r.ptr, if pend { 9 } else { 0 }, vb.y.ptr, vb.ysh.ptr, 8 * D, vb.wts.ptr, vb.li_f.ptr, false, None)?;
        let _o = prof::op(|| wop("lm_head", &self.head).lt("head").tok(nb));
        let _nr = crate::core::shared::NtRole::new(&self.ks.ntrole, "head");
        self.gemvb(h, hb, &self.head, vb.mq.ptr, vb.md.ptr, vb.logits.ptr, nb, D)?;
        drop(_nr);
        if self.smp_on.get() {
            // sampled serving: the sampler chain on every verify row (row r: penalty window = history + vt[0..=r], RNG
            // position posv[1] + r = the position of the token it samples)
            let sm = &self.smp;
            let _o = prof::op(|| Op::new("sample").lt("head").tok(nb));
            return self.run(h, &sm.sample_b, (sm.g, u, 1), 1024, &mut Args::new().buf(&vb.logits).i32(self.vocab() as i32).buf(&sm.sp)
                .buf(&sm.hist).i32(sm.hmask as i32).buf(&vb.vt).ptr(p(vb.posv.ptr, 4)).buf(&vb.st).buf(&sm.pcnt).buf(&sm.gpart).buf(&sm.gcnt));
        }
        let _o = prof::op(|| Op::new("argmax").lt("head").tok(nb));
        if argmax_mb_on() {
            return self.run(h, &vb.k.argmax_rows_mb, (64, u, 1), 256, &mut Args::new().buf(&vb.logits).i32(self.vocab() as i32).buf(&vb.st).buf(&vb.apart).buf(&vb.acnt));
        }
        self.run(h, &vb.k.argmax_rows, (u, 1, 1), 1024, &mut Args::new().buf(&vb.logits).i32(self.vocab() as i32).buf(&vb.st))
    }

    /// attention of the nb verify tokens (QSA on, K / V stored, roped queries in vb.q16) with one launch per op: the
    /// per-token arithmetic of attn_tok (same impl functions, token from the grid; bit-identical rows, docs/QWEN4.md 22).
    /// The pooled keys a token completes are formed from the projection rows of the batch, so all tokens prepare at once:
    /// token t's scores read pools < (pos0 + t + 1) / 4 only, none of which a later token of the batch forms.
    #[allow(clippy::too_many_arguments)]
    fn attn_v(&self, h: &Hip, base: *mut c_void, ly: &Layer, nb: usize, theta_scale: f32, kcl: *mut c_void, vcl: *mut c_void, fuse: bool) -> Result<()> {
        let vb = self.vb();
        let va = vb.va.as_ref().unwrap();
        let u = nb as u32;
        let (ctx, kvl) = (self.kv_ctx, ly.kv_idx);
        if ly.idx.nrows != IDX_PROJ_ROWS || ly.idx.k != D { bail!("MTP verify: indexer projection [2048 -> 640] expected"); }
        if nb > BMAX { bail!("MTP verify: {nb} > {BMAX} tokens"); }
        {
            let _o = prof::op(|| Op::new("idx_proj").lt("qsa").q(qname(&ly.idx)).bytes(wbytes(&ly.idx)).tok(nb));
            let n = self.ks.gemvfb_raw(h, ly.idx.q.unwrap(), p(base, ly.idx.off), ly.idx.k, ly.idx.nrows, vb.mf.ptr, vb.iproj.ptr, nb, D, IDX_PROJ_ROWS)?;
            self.launches.set(self.launches.get() + n);
        }
        let (raw, pool) = (p(self.b.idxr.ptr, kvl * crate::models::qwen4::model::IDXR_RING * 256), p(self.b.idxp.ptr, kvl * ctx / 4 * 256));
        if fuse {
            // attn_prep + idx_prep in one launch (q4v_attn_idx_prep, bit-identical)
            let _o = prof::op(|| Op::new("attn_prep").tok(nb));
            self.launches.set(self.launches.get() + 1);
            if let Some(pg) = &self.paged {
                self.run(h, &pg.k.q4v_attn_idx_prep, (19, u, 1), 512, &mut Args::new().buf(&vb.proj).i32(ly.qkv.nrows as i32).ptr(p(base, ly.qn)).ptr(p(base, ly.kn)).ptr(kcl).ptr(vcl)
                    .buf(&self.b.pos).buf(&vb.q16).i64(fb(1.0 / (self.hp.head_dim as f32).sqrt())).i64(fb(self.eps)).i64(fb(theta_scale)).i32(self.hp.n_rot as i32)
                    .i64(self.kv.hsk(ctx) as i64).i64(self.kv.hsv(ctx) as i64).buf(&vb.iproj).ptr(p(base, ly.ikn)).ptr(p(base, ly.iqn)).ptr(raw).ptr(pool)
                    .buf(&vb.posv).buf(&vb.qidx)
                    .i32(ctx as i32).i32(self.kv.kq8 as i32).i32(self.kv.vq8 as i32).i32(self.kv.krot as i32).i32(self.kv.vrot as i32).ptr(pg.bt_slot_ptr(0)))?;
            } else {
                self.run(h, &va.prep_f, (19, u, 1), 512, &mut Args::new().buf(&vb.proj).i32(ly.qkv.nrows as i32).ptr(p(base, ly.qn)).ptr(p(base, ly.kn)).ptr(kcl).ptr(vcl)
                    .buf(&self.b.pos).buf(&vb.q16).i64(fb(1.0 / (self.hp.head_dim as f32).sqrt())).i64(fb(self.eps)).i64(fb(theta_scale)).i32(self.hp.n_rot as i32)
                    .i64(self.kv.hsk(ctx) as i64).i64(self.kv.hsv(ctx) as i64).buf(&vb.iproj).ptr(p(base, ly.ikn)).ptr(p(base, ly.iqn)).ptr(raw).ptr(pool)
                    .buf(&vb.posv).buf(&vb.qidx)
                    .i32(ctx as i32).i32(self.kv.kq8 as i32).i32(self.kv.vq8 as i32).i32(self.kv.krot as i32).i32(self.kv.vrot as i32))?;
            }
        } else {
            let _o = prof::op(|| Op::new("idx_prep").lt("qsa").tok(nb));
            if let Some(pg) = &self.paged {
                self.run(h, &pg.k.q4v_idx_prep, (u, 1, 1), 512, &mut Args::new().buf(&vb.iproj).ptr(p(base, ly.ikn)).ptr(p(base, ly.iqn)).ptr(raw).ptr(pool)
                    .buf(&vb.posv).buf(&vb.qidx).i64(fb(self.eps)).i64(fb(theta_scale)).i32(self.hp.n_rot as i32).ptr(pg.bt_slot_ptr(0)))?;
            } else {
                self.run(h, &va.prep, (u, 1, 1), 512, &mut Args::new().buf(&vb.iproj).ptr(p(base, ly.ikn)).ptr(p(base, ly.iqn)).ptr(raw).ptr(pool)
                    .buf(&vb.posv).buf(&vb.qidx).i64(fb(self.eps)).i64(fb(theta_scale)).i32(self.hp.n_rot as i32))?;
            }
        }
        let nsp = crate::models::qwen4::model::qsa_nsp();
        let per_key = (self.hp.n_head_kv * (self.kv.hsk(1) + self.kv.hsv(1))) as u64;
        let ldg = ly.qkv.nrows;
        if self.qsa_short.get() {
            // short context: every token over the cache itself (its own position), split count of the scratch: attn_tok's
            // short path for B tokens
            let _o = prof::op(|| Op::new("attn").kv(per_key, nb, crate::core::shared::ATT_FPK, vb.posv.ptr));
            self.launches.set(self.launches.get() + 1);
            self.fdq_pf_paged(h, vb.q16.ptr, kcl, vcl, ctx, nb, vb.posv.ptr, nsp, va.po.ptr, va.pml.ptr, crate::models::qwen4::model::att_pf(base, &ly.wo, nsp))?;
            let _o = prof::op(|| Op::new("attn_merge").tok(nb));
            return self.run(h, &self.pk.merge_bs, (16, u, 1), 256, &mut Args::new().buf(&va.po).buf(&va.pml).i32(nsp as i32).buf(&vb.posv).i32(0)
                .buf(&vb.proj).i32(ldg as i32).buf(&vb.of).ptr(null()).buf(&vb.oq).buf(&vb.od).i32(self.kv.vrot as i32));
        }
        let topk = self.hp.idx_top_k / self.hp.kpool;
        if topk + 3 > QSA_SEL_ROW { bail!("QSA top-k {topk} > {}", QSA_SEL_ROW - 3); }
        if crate::models::qwen4::model::scsel_on() && nb <= 5 {
            // score + select in one launch (bit-identical to the two launches below with the default kernels)
            let _o = prof::op(|| Op::new("idx_scsel").lt("qsa").bytes(256 * 64).tok(nb));
            let gh = &self.b.gh;
            if let Some(pg) = &self.paged {
                self.run(h, &pg.k.q4v_idx_scsel[nb.clamp(1, 5) - 1], (crate::models::qwen4::model::scsel_g(), 1, 1), 1024, &mut Args::new().ptr(pool).buf(&vb.qidx).buf(&vb.posv)
                    .buf(&va.scores).i32(va.lds as i32).i32(topk as i32).buf(&va.sel).i32(QSA_SEL_ROW as i32).buf(gh).ptr(p(gh.ptr, crate::models::qwen4::model::SCSEL_CNT))
                    .buf(&self.b.err).ptr(pg.bt_slot_ptr(0)))?;
            } else {
                self.run(h, &self.k.scsel[nb.clamp(1, 5) - 1], (crate::models::qwen4::model::scsel_g(), 1, 1), 1024, &mut Args::new().ptr(pool).buf(&vb.qidx).buf(&vb.posv)
                    .buf(&va.scores).i32(va.lds as i32).i32(topk as i32).buf(&va.sel).i32(QSA_SEL_ROW as i32).buf(gh).ptr(p(gh.ptr, crate::models::qwen4::model::SCSEL_CNT))
                    .buf(&self.b.err))?;
            }
        } else {
        {
            let _o = prof::op(|| Op::new("idx_score").lt("qsa").bytes(256 * 64).tok(nb));
            if let Some(pg) = &self.paged {
                self.run(h, &pg.k.q4v_idx_score_bn[nb.clamp(1, BMAX) - 1], (VSCORE_G_get(), 1, 1), 256, &mut Args::new().ptr(pool).buf(&vb.qidx).buf(&vb.posv).buf(&va.scores)
                    .i32(va.lds as i32).i32(nb as i32).ptr(pg.bt_slot_ptr(0)))?;
            } else if vscore_on() {
                self.run(h, if vscore_split_on() { &va.score_bn[nb.clamp(1, BMAX) - 1] } else { &va.score_b }, (VSCORE_G_get(), 1, 1), 256, &mut Args::new().ptr(pool).buf(&vb.qidx).buf(&vb.posv).buf(&va.scores)
                    .i32(va.lds as i32).i32(nb as i32))?;
            } else {
                self.run(h, &va.score, ((self.ctx / 4).div_ceil(8) as u32, u, 1), 256, &mut Args::new().ptr(pool).buf(&vb.qidx).buf(&vb.posv).buf(&va.scores)
                    .i32(va.lds as i32))?;
            }
        }
        {
            let _o = prof::op(|| Op::new("idx_select").lt("qsa").tok(nb));
            if let Some(pg) = &self.paged {
                self.run(h, &pg.k.q4v_idx_select3, (u, 1, 1), 1024, &mut Args::new().buf(&va.scores).i32(va.lds as i32).buf(&vb.posv).i32(topk as i32)
                    .buf(&va.sel).i32(QSA_SEL_ROW as i32).ptr(pg.bt_slot_ptr(0)))?;
            } else {
                self.run(h, &va.select, (u, 1, 1), 1024, &mut Args::new().buf(&va.scores).i32(va.lds as i32).buf(&vb.posv).i32(topk as i32)
                    .buf(&va.sel).i32(QSA_SEL_ROW as i32))?;
            }
        }
        }
        let selatt = selatt_on();
        if !selatt {
            let _o = prof::op(|| Op::new("kv_gather").lt("qsa").tok(nb));
            let (k, g, bs) = if nb >= 2 && gather16() { (&va.gather16, (topk + 1).div_ceil(4), 256) } else { (&va.gather, topk + 1, 64) };
            self.run(h, k, (g as u32, 2, u), bs, &mut Args::new().ptr(kcl).ptr(vcl).i64(self.kv.hsk(ctx) as i64)
                .i64(self.kv.hsv(ctx) as i64).buf(&va.sel).i32(QSA_SEL_ROW as i32).buf(&va.ks).buf(&va.vs).i64(self.kv.hsk(QSA_SCR) as i64)
                .i64(self.kv.hsv(QSA_SCR) as i64).i64(va.kts as i64).i64(va.vts as i64))?;
        }
        let selp = p(va.sel.ptr, 4);
        let _o = prof::op(|| Op::new("attn").kv_sep(per_key, nb, crate::core::shared::ATT_FPK, selp));
        self.launches.set(self.launches.get() + 1);
        if selatt {
            self.pk.fdxs_sel(h, self.kv, vb.q16.ptr, kcl, vcl, self.kv.hsk(ctx), self.kv.hsv(ctx), ctx, nb, selp, QSA_SEL_ROW, va.sel.ptr, QSA_SEL_ROW, nsp, va.po.ptr, va.pml.ptr,
                             crate::models::qwen4::model::att_pf(base, &ly.wo, nsp))?;
        } else {
            self.pk.fdxs(h, vb.q16.ptr, va.ks.ptr, va.vs.ptr, self.kv.hsk(QSA_SCR), self.kv.hsv(QSA_SCR), QSA_SCR, nb, selp, QSA_SEL_ROW, va.kts, va.vts, nsp,
                         va.po.ptr, va.pml.ptr, crate::models::qwen4::model::att_pf(base, &ly.wo, nsp))?;
        }
        let _o = prof::op(|| Op::new("attn_merge").tok(nb));
        self.run(h, &self.pk.merge_bs, (16, u, 1), 256, &mut Args::new().buf(&va.po).buf(&va.pml).i32(nsp as i32).ptr(selp).i32(QSA_SEL_ROW as i32)
            .buf(&vb.proj).i32(ldg as i32).buf(&vb.of).ptr(null()).buf(&vb.oq).buf(&vb.od).i32(self.kv.vrot as i32))
    }

    /// router + MoE of nb tokens (vb.mf / mq / md rows) -> routed rows vb.y (slot 8t + k), shared rows vb.ysh, wts
    pub(super) fn moe_v(&self, h: &Hip, base: *mut c_void, ly: &Layer, nb: usize, routed: bool) -> Result<()> {
        let vb = self.vb();
        let u = nb as u32;
        if !crate::models::qwen4::model::router_fusable(&ly.router) { bail!("MTP verify: F32 router expected"); }
        if !routed {
            let _o = prof::op(|| wop("router", &ly.router).lt("moe").tok(nb));
            self.run(h, &self.k.router, (257usize.div_ceil(4) as u32, u, 1), 128, &mut Args::new().ptr(p(base, ly.router.off)).buf(&vb.mf)
                .buf(&vb.router).buf(&vb.ids).buf(&vb.wts).buf(&vb.cnt))?;
        }
        // dev statistics (OPT-05): XTX_ROUTE_DUMP=FILE appends [kind 0, layer, ntok, ids[ntok * 8]] of every verify batch (eager runs only: --no-graph)
        if route_dump_on() {
            let il = self.layers.iter().position(|l| std::ptr::eq(l, ly)).unwrap_or(0);
            crate::core::shared::route_dump(h, 0, il, vb.ids.ptr, nb)?;
        }
        let ga = |m: &Mat, xs: usize| GemvArgs { w: p(base, m.off), k: m.k, nrows: m.nrows, expert_stride: m.estride, ids: vb.ids.ptr, nslots: 8 * nb, x_stride: xs };
        let ms = &ly.gu_sh;
        // profiler: the distinct routed experts of all 8 nb slots (vb.ids holds 8 BMAX ids) + the shared expert's bytes
        let _o = prof::op(|| Op::new("moe_gate_up").lt("moe").q(qname(&ly.gu)).experts(ly.gu.estride as u64, vb.ids.ptr, 8 * nb).bytes(wbytes(ms)).tok(nb));
        let fused = self.ks.gemv_moe_shared_act(h, ly.gu.q.unwrap(), &ga(&ly.gu, D), vb.mq.ptr, vb.md.ptr, vb.gu.ptr, 3, ms.q.unwrap(), p(base, ms.off),
            ms.k, ms.nrows, vb.mq.ptr, vb.md.ptr, vb.gus.ptr, nb, D, ms.nrows, vb.aq.ptr, vb.ad.ptr, vb.aqs.ptr, vb.ads.ptr, vb.amx.ptr)?;
        if let Some(n) = fused { self.launches.set(self.launches.get() + n); } else {
            let n = self.ks.gemv_moe_shared(h, ly.gu.q.unwrap(), &ga(&ly.gu, D), vb.mq.ptr, vb.md.ptr, vb.gu.ptr, 3, ms.q.unwrap(), p(base, ms.off),
                ms.k, ms.nrows, vb.mq.ptr, vb.md.ptr, vb.gus.ptr, nb, D, ms.nrows)?;
            self.launches.set(self.launches.get() + n);
            self.run(h, &vb.k.act_b, (9, 2, u), 256, &mut Args::new().buf(&vb.gu).buf(&vb.gus).buf(&vb.aq).buf(&vb.ad).buf(&vb.aqs).buf(&vb.ads))?;
        }
        let md = &ly.down_sh;
        let _o = prof::op(|| Op::new("moe_down").lt("moe").q(qname(&ly.down)).experts(ly.down.estride as u64, vb.ids.ptr, 8 * nb).bytes(wbytes(md)).tok(nb));
        let n = self.ks.gemv_moe_shared(h, ly.down.q.unwrap(), &ga(&ly.down, 512), vb.aq.ptr, vb.ad.ptr, vb.y.ptr, 0, md.q.unwrap(), p(base, md.off),
            md.k, md.nrows, vb.aqs.ptr, vb.ads.ptr, vb.ysh.ptr, nb, 512, md.nrows)?;
        self.launches.set(self.launches.get() + n);
        Ok(())
    }

    /// compact draft head (see DHead): n = 0 or >= the head rows: None (full head). ids: a ranked u32 id list (the first n
    /// distinct ids < vocab, topped up with the lowest unused ids), None: the first n head rows.
    pub fn draft_head(&self, h: &Hip, n: usize, ids: Option<&[u32]>, full_steps: usize) -> Result<Option<DHead>> {
        let v = self.vocab();
        if n == 0 || n >= v { return Ok(None); }
        let mat0 = Mat { off: 0, q: self.head.q, k: self.head.k, nrows: n, estride: 0, ..Mat::default() };
        let Some(ids) = ids else {
            return Ok(Some(DHead { w: None, map: None, mat: Mat { off: self.head.off, ..mat0 }, n, full_steps, bytes: 0, label: format!("first {n}"), base: None, sel: vec![] }));
        };
        let mut seen = vec![false; v];
        let mut sel: Vec<i32> = Vec::with_capacity(n);
        for i in ids.iter().map(|&i| i as usize).chain(0..v) {
            if i < v && !seen[i] { seen[i] = true; sel.push(i as i32); if sel.len() == n { break; } }
        }
        // bounds: every map entry is a row of the full head (< vocab), the compact matrix has exactly n rows
        if sel.len() != n || sel.iter().any(|&i| i < 0 || i as usize >= v) { bail!("draft head: id selection invalid"); }
        let (be, bb) = self.head.q.context("head type")?.block();
        let rb = self.head.k / be * bb;
        let w = h.alloc(n * rb)?;
        let map = h.alloc(n * 4)?;
        self.upload_draft_head(h, &w, &map, &sel)?;
        Ok(Some(DHead { w: Some(w), map: Some(map), mat: mat0, n, full_steps, bytes: n * rb + 4 * n, label: format!("top {n} ranked"), base: None, sel }))
    }
    /// Populate compact draft head rows + map: uses on-GPU `gather_rows` from the resident LM head (~0.07 ms for 32k rows)
    /// when resident and 4-byte aligned, falling back to host gather + PCIe H2D in streamed mode.
    fn upload_draft_head(&self, h: &Hip, w: &DevBuf, map: &DevBuf, sel: &[i32]) -> Result<()> {
        let n = sel.len();
        let (be, bb) = self.head.q.context("head type")?.block();
        let rb = self.head.k / be * bb;
        if n * rb != w.bytes || 4 * n != map.bytes { bail!("draft head: buffer sizes changed"); }
        h.sync()?;
        h.h2d(map, &i32s(sel))?;
        let nl = self.hp.n_layer();
        if rb % 4 == 0 {
            if let Some(hb) = &self.blocks[nl] {
                h.run(&self.k.gather_rows, (n as u32, 1, 1), 128,
                      &mut Args::new().ptr(p(hb.ptr, self.head.off)).buf(w).buf(map).i32((rb / 4) as i32))?;
                return h.sync();
            }
        }
        let buf = self.head_rows(sel)?;
        h.h2d(w, &buf)
    }
    /// the LM-head rows of `sel` (every id < vocab, checked by the callers), concatenated (host bytes)
    fn head_rows(&self, sel: &[i32]) -> Result<Vec<u8>> {
        let t = self.g.tensor("output.weight")?;
        let rb = t.n_bytes() as usize / t.dims[1] as usize;
        let (be, bb) = self.head.q.context("head type")?.block();
        if rb != self.head.k / be * bb { bail!("draft head: row size {rb} != {}", self.head.k / be * bb); }
        let src = self.g.bytes(t);
        let mut buf = Vec::with_capacity(sel.len() * rb);
        for &i in sel { let i = i as usize; buf.extend_from_slice(&src[i * rb..(i + 1) * rb]); }
        Ok(buf)
    }
    /// prompt-mixed compact draft head (13.6): a gathered head of n rows whose set is chosen per prompt by
    /// draft_head_prompt (until then: the first n ids of `ids` / of the id order)
    pub fn draft_head_mixed(&self, h: &Hip, n: usize, ids: Option<&[u32]>, full_steps: usize) -> Result<Option<DHead>> {
        let v = self.vocab();
        if n == 0 || n >= v { return Ok(None); }
        let base: Vec<u32> = match ids { Some(x) => x.to_vec(), None => (0..v as u32).collect() };
        let mut d = self.draft_head(h, n, Some(&base), full_steps)?.context("draft head")?;
        d.label = format!("prompt+{} {n}", if ids.is_some() { "ranked" } else { "first" });
        d.base = Some(base);
        Ok(Some(d))
    }
    /// prompt mode: the first n / 2 ids of the base order, then the prompt's tokens by count (ties: lower id), then the
    /// rest of the base order, n in all; rewrites the head rows + map in place (same buffers: captured round graphs stay
    /// valid). Outputs never change (the verify uses the full head), only which drafts can be accepted. No-op for other heads.
    pub fn draft_head_prompt(&self, h: &Hip, d: Option<&mut DHead>, prompt: &[i32]) -> Result<()> {
        let Some(d) = d else { return Ok(()) };
        let Some(base) = &d.base else { return Ok(()) };
        let (v, n) = (self.vocab(), d.n);
        let mut cnt: HashMap<i32, u32> = HashMap::new();
        for &t in prompt { if t >= 0 && (t as usize) < v { *cnt.entry(t).or_insert(0) += 1; } }
        let mut pt: Vec<(i32, u32)> = cnt.into_iter().collect();
        pt.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
        let mut seen = vec![false; v];
        let mut sel: Vec<i32> = Vec::with_capacity(n);
        let mut take = |i: usize, sel: &mut Vec<i32>| { if i < v && !seen[i] && sel.len() < n { seen[i] = true; sel.push(i as i32); } };
        for &i in base.iter().take(n / 2) { take(i as usize, &mut sel); }
        for &(t, _) in &pt { take(t as usize, &mut sel); }
        for i in base.iter().map(|&i| i as usize).chain(0..v) { if sel.len() == n { break; } take(i, &mut sel); }
        // bounds: exactly n rows, every map entry a row of the full head
        if sel.len() != n || sel.iter().any(|&i| i < 0 || i as usize >= v) { bail!("draft head: prompt selection invalid"); }
        if sel == d.sel { return Ok(()); }
        let (w, map) = (d.w.as_ref().context("draft head rows")?, d.map.as_ref().context("draft head map")?);
        self.upload_draft_head(h, w, map, &sel)?;
        d.sel = sel;
        Ok(())
    }
    /// Replace the active selection of a gathered draft head in place (same buffers: captured round graphs stay valid).
    pub fn draft_head_set(&self, h: &Hip, d: Option<&mut DHead>, ids: &[i32]) -> Result<()> {
        let Some(d) = d else { return Ok(()) };
        let (v, n) = (self.vocab(), d.n);
        if ids.len() != n || ids.iter().any(|&i| i < 0 || i as usize >= v) { bail!("draft head: selection invalid"); }
        if ids == d.sel.as_slice() { return Ok(()); }
        let (w, map) = (d.w.as_ref().context("draft head rows")?, d.map.as_ref().context("draft head map")?);
        self.upload_draft_head(h, w, map, ids)?;
        d.sel = ids.to_vec();
        Ok(())
    }
    /// Update the base ranking used by `draft_head_prompt` (e.g. from `Adapt::rank_order()`).
    pub fn draft_head_set_base(&self, d: Option<&mut DHead>, base: Vec<u32>) {
        if let Some(d) = d { d.base = Some(base); }
    }
    /// --draft-vocab N [--draft-vocab-file F] [--draft-full-steps K]
    pub fn draft_head_args(&self, h: &Hip, a: &[String]) -> Result<Option<DHead>> {
        let n: usize = match crate::opt(a, "--draft-vocab").map(String::from)
            .or_else(|| std::env::var("XTX_ARG_DRAFT_VOCAB").ok().filter(|s| !s.is_empty())) {
            Some(v) => v.parse()?,
            None => DRAFT_VOCAB_DEF,
        };
        let k: usize = crate::opt(a, "--draft-full-steps").map(|v| v.parse()).transpose()?.unwrap_or(0);
        let ids = crate::opt(a, "--draft-vocab-file").map(crate::core::spec::dvocab::load_ids).transpose()?;
        if draft_prompt(a)? { self.draft_head_mixed(h, n, ids.as_deref(), k) } else { self.draft_head(h, n, ids.as_deref(), k) }
    }

    /// MTP draft step i: token vt[i] at dpos, h = pend (i = 0) or the MTP residual -> greedy vt[i + 1], dpos += 1
    fn draft_step(&self, h: &Hip, i: usize, dh: Option<&DHead>) -> Result<()> {
        let (b, vb, mw) = (&self.b, self.vb(), self.mtp.as_ref().unwrap());
        let nl = self.hp.n_layer();
        let _ph = prof::phase(prof::DRAFT[i.min(5)]);
        let eb = self.block(h, nl + 1)?;
        let mb = self.block(h, nl + 2)?;
        let h0 = if i == 0 { vb.pend.ptr } else { vb.mr.ptr };
        let _nm = (!mtp_nt()).then(|| crate::core::shared::NtRole::new(&self.ks.ntrole, "head"));
        let _o = prof::op(|| Op::new("mtp_in"));
        self.run(h, &vb.k.mtp_in, (1, 2 * HC as u32, 1), 256, &mut Args::new().ptr(p(eb, self.embd.off)).ptr(p(vb.vt.ptr, 4 * i)).ptr(h0).ptr(null())
            .ptr(p(mb, mw.enorm)).ptr(p(mb, mw.hnorm)).i64(fb(self.eps)).buf(&vb.cq).buf(&vb.cd).i32(self.hp.n_vocab as i32).buf(&b.err))?;
        let _o = prof::op(|| wop("mtp_eh", &mw.eh).tok(HC));
        self.gemvb(h, mb, &mw.eh, vb.cq.ptr, vb.cd.ptr, vb.mr.ptr, HC, 2 * D)?;
        let mut nod = |_: String, _: *mut c_void, _: usize| -> Result<()> { Ok(()) };
        self.layer(h, nl, vb.mr.ptr, vb.dpos.ptr, None, null(), false, &mut nod)?;
        let mb = self.block(h, nl + 2)?;
        self.mixer(h, mb, &mw.head_mix, &b.li_a, vb.mr.ptr, 9, b.wts.ptr, b.li_f.ptr, None)?;
        let hb = self.block(h, nl)?;
        // compact draft head (steps >= full_steps): N rows, argmax row -> token id through the map (argmax_mb only reads
        // map[idx] for idx < n; its no-maximum sentinel passes through and is clamped + flagged by the q4_tok guard)
        let (base, head, map) = match dh.filter(|d| i >= d.full_steps) {
            Some(d) => (d.w.as_ref().map(|w| w.ptr).unwrap_or(hb), &d.mat, d.map.as_ref().map(|m| m.ptr).unwrap_or(null())),
            None => (hb, &self.head, null()),
        };
        let _o = prof::op(|| wop("lm_head", head).lt("head"));
        let _nr = crate::core::shared::NtRole::new(&self.ks.ntrole, "head");
        self.gemv(h, base, head, b.mq.ptr, b.md.ptr, b.logits.ptr)?;
        drop(_nr);
        let n = head.nrows;
        let g = n.div_ceil(1024).clamp(1, 256) as u32;
        if margin_mode() != Margin::Off {
            return self.run(h, &self.k.argmax_mbm, (g, 1, 1), 256, &mut Args::new().buf(&b.logits).i32(n as i32).ptr(p(vb.vt.ptr, 4 * (i + 1))).buf(&vb.dpos)
                .buf(&b.amx).ptr(p(b.amx.ptr, AMX_CNT_ARGMAX)).ptr(null()).ptr(map).buf(&vb.mp2).ptr(p(vb.hmar.ptr, 4 * i)));
        }
        self.run(h, &self.k.argmax_mb, (g, 1, 1), 256, &mut Args::new().buf(&b.logits).i32(n as i32).ptr(p(vb.vt.ptr, 4 * (i + 1))).buf(&vb.dpos)
            .buf(&b.amx).ptr(p(b.amx.ptr, AMX_CNT_ARGMAX)).ptr(null()).ptr(map))
    }

    /// MTP K / V + indexer keys of vt[0..nb) at pos.. with h = pend (row 0) and the verify's trunk residual rows
    fn ingest(&self, h: &Hip, nb: usize) -> Result<()> {
        let (b, vb, mw) = (&self.b, self.vb(), self.mtp.as_ref().unwrap());
        let nl = self.hp.n_layer();
        let ly = &self.layers[nl];
        let _ph = prof::phase("ingest");
        let _nm = (!mtp_nt()).then(|| crate::core::shared::NtRole::new(&self.ks.ntrole, "head"));
        let eb = self.block(h, nl + 1)?;
        let mb = self.block(h, nl + 2)?;
        let _o = prof::op(|| Op::new("mtp_in").tok(nb));
        self.run(h, &vb.k.mtp_in, (nb as u32, 2 * HC as u32, 1), 256, &mut Args::new().ptr(p(eb, self.embd.off)).buf(&vb.vt).buf(&vb.pend).buf(&vb.r)
            .ptr(p(mb, mw.enorm)).ptr(p(mb, mw.hnorm)).i64(fb(self.eps)).buf(&vb.cq).buf(&vb.cd).i32(self.hp.n_vocab as i32).buf(&b.err))?;
        self.gemvb(h, mb, &mw.eh, vb.cq.ptr, vb.cd.ptr, vb.mrv.ptr, HC * nb, 2 * D)?;
        let kvl = ly.kv_idx;
        let (kcl, vcl) = (p(b.kc.ptr, kvl * self.hp.n_head_kv * self.kv.hsk(self.kv_ctx)), p(b.vc.ptr, kvl * self.hp.n_head_kv * self.kv.hsv(self.kv_ctx)));
        let theta_scale = (self.hp.rope_base as f32).powf(-2.0 / self.hp.n_rot as f32);
        let (raw, pool) = (p(self.b.idxr.ptr, kvl * crate::models::qwen4::model::IDXR_RING * 256), p(self.b.idxp.ptr, kvl * self.kv_ctx / 4 * 256));
        // batched (Q8_0 MTP mixers, the default): the fused mixer, the qkv GEMV and the K / V store over the nb tokens at
        // once (the verify kernels: per token the decode step's arithmetic), the indexer projections per token, then the
        // raw indexer keys and the pools completed by the batch with the batched prefill kernels. K / V + indexer keys only.
        if Self::fusable(&ly.mix_a) && !ingest_token() {
            let u = nb as u32;
            self.mixer_v(h, mb, &ly.mix_a, nb, vb.li_a.ptr, vb.mrv.ptr, 0, null(), null(), 0, null(), null(), false, None)?;
            if ingest_trim_on() && self.ingest_trim(h, mb, ly, nb, kcl, vcl, raw, pool, theta_scale)? { return Ok(()); }
            let _o = prof::op(|| wop("attn_qkv", &ly.qkv).tok(nb));
            self.gemvb(h, mb, &ly.qkv, vb.mq.ptr, vb.md.ptr, vb.proj.ptr, nb, D)?;
            let _o = prof::op(|| Op::new("attn_prep").tok(nb));
            self.launches.set(self.launches.get() + 1);
            self.attn_prep(h, vb.proj.ptr, ly.qkv.nrows, p(mb, ly.qn), p(mb, ly.kn), kcl, vcl, b.pos.ptr, nb, vb.q16.ptr,
                           1.0 / (self.hp.head_dim as f32).sqrt(), theta_scale)?;
            if self.qsa {
                let _o = prof::op(|| Op::new("idx_proj").lt("qsa").tok(nb));
                if ingest_idxb_on() {
                    // OPT-08 item 4: one batched launch over the nb tokens (gemvfb, the verify's indexer projection; per token the same arithmetic)
                    let n = self.ks.gemvfb_raw(h, ly.idx.q.unwrap(), p(mb, ly.idx.off), ly.idx.k, ly.idx.nrows, vb.mf.ptr, vb.iproj.ptr, nb, D, IDX_PROJ_ROWS)?;
                    self.launches.set(self.launches.get() + n);
                } else {
                    for t in 0..nb { self.gemv_f32(h, mb, &ly.idx, p(vb.mf.ptr, t * sz(D)), p(vb.iproj.ptr, t * sz(IDX_PROJ_ROWS)))?; }
                }
                let _o = prof::op(|| Op::new("idx_keys").lt("qsa").tok(nb));
                if let Some(pg) = &self.paged {
                    self.run(h, &pg.k.q4b_idx_pool, (u, 1, 1), 128, &mut Args::new().buf(&vb.iproj).i32(IDX_PROJ_ROWS as i32).ptr(p(mb, ly.ikn)).ptr(raw).ptr(pool)
                        .buf(&b.pos).i64(fb(self.eps)).i64(fb(theta_scale)).i32(self.hp.n_rot as i32).ptr(pg.bt_slot_ptr(0)))?;
                } else {
                    self.run(h, &self.k.b_idx_pool, (u, 1, 1), 128, &mut Args::new().buf(&vb.iproj).i32(IDX_PROJ_ROWS as i32).ptr(p(mb, ly.ikn)).ptr(raw).ptr(pool)
                        .buf(&b.pos).i64(fb(self.eps)).i64(fb(theta_scale)).i32(self.hp.n_rot as i32))?;
                }
                self.run(h, &self.k.b_idx_raw, (u, 1, 1), 512, &mut Args::new().buf(&vb.iproj).i32(IDX_PROJ_ROWS as i32).ptr(p(mb, ly.iqn)).ptr(raw)
                    .buf(&b.pos).buf(&vb.qidx).i64(fb(self.eps)).i64(fb(theta_scale)).i32(self.hp.n_rot as i32))?;
            }
            return Ok(());
        }
        // per token with the decode functions (XTX_Q4_INGEST=token, or Q4_K mixers with XTX_Q4_MTP_Q8=0)
        for t in 0..nb {
            let post = p(vb.posv.ptr, 4 * t);
            self.mixer(h, mb, &ly.mix_a, &b.li_a, p(vb.mrv.ptr, t * sz(HD)), 0, null(), null(), None)?;
            self.gemv(h, mb, &ly.qkv, b.mq.ptr, b.md.ptr, b.proj.ptr)?;
            self.launches.set(self.launches.get() + 1);
            self.attn_prep(h, b.proj.ptr, ly.qkv.nrows, p(mb, ly.qn), p(mb, ly.kn), kcl, vcl, post, 1, b.q16.ptr,
                           1.0 / (self.hp.head_dim as f32).sqrt(), theta_scale)?;
            if self.qsa {
                self.gemv_f32(h, mb, &ly.idx, b.mf.ptr, b.iproj.ptr)?;
                if let Some(pg) = &self.paged {
                    self.run(h, &pg.k.q4_idx_prep, (1, 1, 1), 512, &mut Args::new().buf(&b.iproj).ptr(p(mb, ly.ikn)).ptr(p(mb, ly.iqn)).ptr(raw).ptr(pool)
                        .ptr(post).buf(&b.qidx).i64(fb(self.eps)).i64(fb(theta_scale)).i32(self.hp.n_rot as i32).ptr(pg.bt_slot_ptr(0)))?;
                } else {
                    self.run(h, &self.k.idx_prep, (1, 1, 1), 512, &mut Args::new().buf(&b.iproj).ptr(p(mb, ly.ikn)).ptr(p(mb, ly.iqn)).ptr(raw).ptr(pool)
                        .ptr(post).buf(&b.qidx).i64(fb(self.eps)).i64(fb(theta_scale)).i32(self.hp.n_rot as i32))?;
                }
            }
        }
        Ok(())
    }

    /// MTP K/V + indexer ingest for a single trailing prompt token (`tok` at `pos`, after `Decoder::step` wrote its
    /// final trunk residual into `b.r` and advanced `b.pos` to `pos + 1`): runs `ingest(1)` with `vb.pend` (= residual
    /// of `pos - 1`), then updates `vb.pend <- b.r` and restores `b.pos = pos + 1`.
    pub fn ingest_last_tok(&self, h: &Hip, tok: i32, pos: usize) -> Result<()> {
        let (b, vb) = (&self.b, self.vb());
        self.ensure_pages(h, 0, (pos + 1).min(self.ctx))?;
        h.h2d_at(&vb.vt, 0, &tok.to_le_bytes())?;
        h.h2d(&b.pos, &(pos as i32).to_le_bytes())?;
        h.h2d_at(&vb.posv, 0, &(pos as i32).to_le_bytes())?;
        self.ingest(h, 1)?;
        h.d2d_async(vb.pend.ptr, b.r.ptr, sz(HD))?;
        h.h2d(&b.pos, &((pos + 1) as i32).to_le_bytes())?;
        h.sync()
    }

    /// XTX_Q4_INGEST_TRIM (default on): the batched ingest after the mixer, only the K / V qkv rows and the k_raw indexer rows (same
    /// per-row GEMV arithmetic, output rows at their usual offsets of vb.proj / vb.iproj), K / V + indexer keys stored as in the
    /// full path. The Q / gate rows of vb.proj and the query rows of vb.iproj are not refreshed: only vb.q16 / vb.qidx (scratch of
    /// the verify, rewritten there before use) depend on them. false: layout not the expected one (nothing launched: the caller runs the full path).
    #[allow(clippy::too_many_arguments)]
    fn ingest_trim(&self, h: &Hip, mb: *mut c_void, ly: &Layer, nb: usize, kcl: *mut c_void, vcl: *mut c_void, raw: *mut c_void, pool: *mut c_void,
                   theta_scale: f32) -> Result<bool> {
        let (b, vb) = (&self.b, self.vb());
        let (hd, nh, nkv) = (self.hp.head_dim, self.hp.n_head, self.hp.n_head_kv);
        // qkv rows: [Q | gate] (n_head * 2 * head_dim), then K, V (n_head_kv * head_dim each), as attn_prep_b reads them
        let (q0, nkvr) = (nh * 2 * hd, 2 * nkv * hd);
        let Some(qt) = ly.qkv.q else { return Ok(false) };
        let (be, bb) = qt.block();
        if hd != 256 || nh != 16 || nkv != 2 || q0 + nkvr != ly.qkv.nrows || ly.qkv.k % be != 0 { return Ok(false); }
        if self.qsa && (ly.idx.nrows != IDX_PROJ_ROWS || ly.idx.k != D || ly.idx.q.is_none()) { return Ok(false); }
        // the K / V rows of the weight (row q0 on: the address the full launch reads them at); outputs at row q0 of each token's
        // ld-float row of vb.proj, where attn_prep reads K / V
        let kv = Mat { off: ly.qkv.off + q0 * (ly.qkv.k / be * bb), nrows: nkvr, ..ly.qkv };
        {
            let _o = prof::op(|| wop("attn_qkv", &kv).tok(nb));
            let n = self.ks.gemvb_raw(h, qt, p(mb, kv.off), kv.k, kv.nrows, vb.mq.ptr, vb.md.ptr, p(vb.proj.ptr, sz(q0)), nb, D, ly.qkv.nrows)?;
            self.launches.set(self.launches.get() + n);
        }
        let ld = ly.qkv.nrows;
        let qscale = 1.0 / (hd as f32).sqrt();
        if !self.qsa {
            let _o = prof::op(|| Op::new("attn_prep").tok(nb));
            self.launches.set(self.launches.get() + 1);
            self.attn_prep(h, vb.proj.ptr, ld, p(mb, ly.qn), p(mb, ly.kn), kcl, vcl, b.pos.ptr, nb, vb.q16.ptr,
                           qscale, theta_scale)?;
            return Ok(true);
        }
        // indexer: k_raw rows only (row stride 640 kept: the layout q4v / q4b idx kernels read)
        let idx = Mat { nrows: IDX_KR, ..ly.idx };
        {
            let _o = prof::op(|| wop("idx_proj", &idx).lt("qsa").tok(nb));
            if ingest_idxb_on() {
                let n = self.ks.gemvfb_raw(h, idx.q.unwrap(), p(mb, idx.off), idx.k, idx.nrows, vb.mf.ptr, vb.iproj.ptr, nb, D, IDX_PROJ_ROWS)?;
                self.launches.set(self.launches.get() + n);
            } else {
                for t in 0..nb { self.gemv_f32(h, mb, &idx, p(vb.mf.ptr, t * sz(D)), p(vb.iproj.ptr, t * sz(IDX_PROJ_ROWS)))?; }
            }
        }
        let u = nb as u32;
        let fuse = crate::models::qwen4::model::qsafuse_on() && !self.kv.vq4;
        if let (true, Some(va)) = (fuse, vb.va.as_ref()) {
            // K / V of the 2 kv heads + idx_prep in one launch (grid 3 x nb)
            let _o = prof::op(|| Op::new("attn_prep").tok(nb));
            self.launches.set(self.launches.get() + 1);
            if let Some(pg) = &self.paged {
                self.run(h, &pg.k.q4v_ingest_kv_idx_prep, (3, u, 1), 512, &mut Args::new().buf(&vb.proj).i32(ld as i32).ptr(p(mb, ly.qn)).ptr(p(mb, ly.kn)).ptr(kcl).ptr(vcl)
                    .buf(&b.pos).buf(&vb.q16).i64(fb(qscale)).i64(fb(self.eps)).i64(fb(theta_scale)).i32(self.hp.n_rot as i32)
                    .i64(self.kv.hsk(self.kv_ctx) as i64).i64(self.kv.hsv(self.kv_ctx) as i64).buf(&vb.iproj).ptr(p(mb, ly.ikn)).ptr(p(mb, ly.iqn)).ptr(raw).ptr(pool)
                    .buf(&b.pos).buf(&vb.qidx)
                    .i32(self.kv_ctx as i32).i32(self.kv.kq8 as i32).i32(self.kv.vq8 as i32).i32(self.kv.krot as i32).i32(self.kv.vrot as i32).ptr(pg.bt_slot_ptr(0)))?;
            } else {
                self.run(h, &va.ingest_f, (3, u, 1), 512, &mut Args::new().buf(&vb.proj).i32(ld as i32).ptr(p(mb, ly.qn)).ptr(p(mb, ly.kn)).ptr(kcl).ptr(vcl)
                    .buf(&b.pos).buf(&vb.q16).i64(fb(qscale)).i64(fb(self.eps)).i64(fb(theta_scale)).i32(self.hp.n_rot as i32)
                    .i64(self.kv.hsk(self.kv_ctx) as i64).i64(self.kv.hsv(self.kv_ctx) as i64).buf(&vb.iproj).ptr(p(mb, ly.ikn)).ptr(p(mb, ly.iqn)).ptr(raw).ptr(pool)
                    .buf(&b.pos).buf(&vb.qidx)
                    .i32(self.kv_ctx as i32).i32(self.kv.kq8 as i32).i32(self.kv.vq8 as i32).i32(self.kv.krot as i32).i32(self.kv.vrot as i32))?;
            }
            return Ok(true);
        }
        {
            let _o = prof::op(|| Op::new("attn_prep").tok(nb));
            self.launches.set(self.launches.get() + 1);
            self.attn_prep(h, vb.proj.ptr, ld, p(mb, ly.qn), p(mb, ly.kn), kcl, vcl, b.pos.ptr, nb, vb.q16.ptr,
                           qscale, theta_scale)?;
        }
        let _o = prof::op(|| Op::new("idx_keys").lt("qsa").tok(nb));
        if let Some(pg) = &self.paged {
            self.run(h, &pg.k.q4b_idx_pool, (u, 1, 1), 128, &mut Args::new().buf(&vb.iproj).i32(IDX_PROJ_ROWS as i32).ptr(p(mb, ly.ikn)).ptr(raw).ptr(pool)
                .buf(&b.pos).i64(fb(self.eps)).i64(fb(theta_scale)).i32(self.hp.n_rot as i32).ptr(pg.bt_slot_ptr(0)))?;
        } else {
            self.run(h, &self.k.b_idx_pool, (u, 1, 1), 128, &mut Args::new().buf(&vb.iproj).i32(IDX_PROJ_ROWS as i32).ptr(p(mb, ly.ikn)).ptr(raw).ptr(pool)
                .buf(&b.pos).i64(fb(self.eps)).i64(fb(theta_scale)).i32(self.hp.n_rot as i32))?;
        }
        self.run(h, &self.k.b_idx_raw, (u, 1, 1), 512, &mut Args::new().buf(&vb.iproj).i32(IDX_PROJ_ROWS as i32).ptr(p(mb, ly.iqn)).ptr(raw)
            .buf(&b.pos).buf(&vb.qidx).i64(fb(self.eps)).i64(fb(theta_scale)).i32(self.hp.n_rot as i32))?;
        Ok(true)
    }

    /// end of a round after the verify: accept, ingest, GDN replay, finish, round result -> host memory
    fn round_tail(&self, h: &Hip, nb: usize, forced: bool) -> Result<()> {
        let (b, vb) = (&self.b, self.vb());
        let _ = forced;
        self.run(h, &vb.k.accept, (1, 1, 1), 32, &mut Args::new().buf(&vb.vt).buf(&vb.st).i32(nb as i32).buf(&vb.nacc).buf(&vb.res).buf(&vb.stats))?;
        // sampled serving: the committed tokens vt[0..=n] join the penalty history
        if self.smp_on.get() {
            let sm = &self.smp;
            self.run(h, &sm.push, (1, 1, 1), 32, &mut Args::new().buf(&vb.vt).buf(&vb.nacc).i32(0).buf(&sm.hist).i32(sm.hmask as i32))?;
        }
        if self.mtp.is_some() { self.ingest(h, nb)?; }
        if nb > 1 && self.n_gdn > 0 {
            let _ph = prof::phase("gdn replay");
            self.run(h, &vb.k.replay, (32, self.n_gdn as u32, 1), 256, &mut Args::new().buf(&b.state).i64((2 * GSTATE) as i64).i64(GSTATE as i64)
                .buf(&vb.par).buf(&vb.nacc).i32(nb as i32).buf(&vb.sav).i64((BMAX * SAV) as i64))?;
        }
        if crate::models::qwen4::model::copyfold_on() {
            return self.run(h, &vb.k.finish_h, (1, 1, 1), 256, &mut Args::new().buf(&vb.r).buf(&vb.pend).buf(&vb.vt).buf(&vb.st).buf(&vb.nacc)
                .buf(&b.pos).buf(&vb.dpos).buf(&vb.par).buf(&vb.res).buf(&vb.hres).i32(nb as i32 + 1));
        }
        self.run(h, &vb.k.finish, (1, 1, 1), 256, &mut Args::new().buf(&vb.r).buf(&vb.pend).buf(&vb.vt).buf(&vb.st).buf(&vb.nacc)
            .buf(&b.pos).buf(&vb.dpos).buf(&vb.par))?;
        self.run(h, &vb.k.copy_n, (1, 1, 1), 32, &mut Args::new().buf(&vb.res).buf(&vb.hres).i32(nb as i32 + 1))
    }

    /// MTP prompt ingest of a batched prefill chunk (u tokens pb.tok at pb.pos, trunk residual rows pb.r complete):
    /// MTP K / V + indexer keys with h = pend (token 0) / the previous rows; pend <- the last row
    #[allow(clippy::too_many_arguments)]
    pub(super) fn ingest_prefill_slot(&self, h: &Hip, slot: usize, u: usize, r_buf: &DevBuf, x16: *mut c_void, rr: *mut c_void,
                      mixer: &dyn Fn(*mut c_void, *mut c_void, &Mixer) -> Result<()>,
                      mf: *mut c_void, m16: *mut c_void, proj: *mut c_void, q16: *mut c_void, iproj: *mut c_void, qidx: *mut c_void, hc_f16: bool) -> Result<()> {
        let (b, vb, mw) = (&self.b, self.vb(), self.mtp.as_ref().unwrap());
        let pb = self.pb.as_ref().unwrap();
        let nl = self.hp.n_layer();
        let ly = &self.layers[nl];
        let eb = self.block(h, nl + 1)?;
        let mb = self.block(h, nl + 2)?;
        let pend = self.slot_pend(slot);
        let _l = prof::layer(nl as i32, "mtp");
        let km = if hc_f16 { &self.b4.b_mtp_in_rh } else { &vb.k.b_mtp_in };
        self.run(h, km, (u as u32, 1, 1), 256, &mut Args::new().ptr(p(eb, self.embd.off)).buf(&pb.tok).ptr(pend).buf(r_buf)
            .ptr(p(mb, mw.enorm)).ptr(p(mb, mw.hnorm)).i64(fb(self.eps)).ptr(x16).i32(self.hp.n_vocab as i32).buf(&b.err))?;
        if hc_f16 {
            self.run(h, &self.b4.b_h2f, ((HD / 2048) as u32, 1, 1), 256, &mut Args::new().ptr(p(r_buf.ptr, (u - 1) * HD * 2)).ptr(pend).i32(HD as i32))?;
        } else {
            h.d2d_async(pend, p(r_buf.ptr, (u - 1) * sz(HD)), sz(HD))?;
        }
        let bm = if u >= 512 { 128 } else { 64 };
        self.launches.set(self.launches.get() + 2);
        self.pk.gemm(h, mw.eh.q.unwrap(), p(mb, mw.eh.off), 0, mw.eh.k, mw.eh.nrows, x16, 2 * D, null(), rr, D, HC * u, null(), null(), 0, bm)?;
        mixer(rr, mb, &ly.mix_a)?;
        self.pk.gemm(h, ly.qkv.q.unwrap(), p(mb, ly.qkv.off), 0, ly.qkv.k, ly.qkv.nrows, m16, D, null(), proj, ly.qkv.nrows, u, null(), null(), 0, bm)?;
        let kvl = ly.kv_idx;
        let (kcl, vcl) = (p(b.kc.ptr, kvl * self.hp.n_head_kv * self.kv.hsk(self.kv_ctx)), p(b.vc.ptr, kvl * self.hp.n_head_kv * self.kv.hsv(self.kv_ctx)));
        let theta_scale = (self.hp.rope_base as f32).powf(-2.0 / self.hp.n_rot as f32);
        self.launches.set(self.launches.get() + 1);
        self.attn_prep_slot(h, proj, ly.qkv.nrows, p(mb, ly.qn), p(mb, ly.kn), kcl, vcl, pb.pos.ptr, u, q16,
                            1.0 / (self.hp.head_dim as f32).sqrt(), theta_scale, slot)?;
        if self.qsa {
            let (raw, pool) = (self.slot_idxr(slot, kvl), p(b.idxp.ptr, kvl * self.kv_ctx / 4 * 256));
            self.launches.set(self.launches.get() + 1);
            self.pk.gemmf(h, ly.idx.q.unwrap(), p(mb, ly.idx.off), ly.idx.k, ly.idx.nrows, mf, D, iproj, IDX_PROJ_ROWS, u)?;
            if let Some(pg) = &self.paged {
                self.run(h, &pg.k.q4b_idx_pool, (u as u32, 1, 1), 128, &mut Args::new().ptr(iproj).i32(IDX_PROJ_ROWS as i32).ptr(p(mb, ly.ikn)).ptr(raw).ptr(pool)
                    .buf(&pb.pos).i64(fb(self.eps)).i64(fb(theta_scale)).i32(self.hp.n_rot as i32).ptr(pg.bt_slot_ptr(slot)))?;
            } else {
                self.run(h, &self.k.b_idx_pool, (u as u32, 1, 1), 128, &mut Args::new().ptr(iproj).i32(IDX_PROJ_ROWS as i32).ptr(p(mb, ly.ikn)).ptr(raw).ptr(pool)
                    .buf(&pb.pos).i64(fb(self.eps)).i64(fb(theta_scale)).i32(self.hp.n_rot as i32))?;
            }
            self.run(h, &self.k.b_idx_raw, (u as u32, 1, 1), 512, &mut Args::new().ptr(iproj).i32(IDX_PROJ_ROWS as i32).ptr(p(mb, ly.iqn)).ptr(raw)
                .buf(&pb.pos).ptr(qidx).i64(fb(self.eps)).i64(fb(theta_scale)).i32(self.hp.n_rot as i32))?;
        }
        Ok(())
    }

    /// start of speculative decoding after a prefill: vt[0] = the sampled token, dpos = pos, par = 0, stats zero
    pub fn spec_start(&self, h: &Hip) -> Result<()> {
        let (b, vb) = (&self.b, self.vb());
        if host_fast() {
            // the same four writes as below, in stream order after the work that produced b.tok / b.pos (no host round trip)
            return self.run(h, &vb.k.start, (1, 1, 1), 32, &mut Args::new().buf(&b.tok).buf(&b.pos).buf(&vb.vt).buf(&vb.dpos).buf(&vb.par).buf(&vb.stats));
        }
        h.sync()?;
        let mut t = [0u8; 4];
        h.d2h(&mut t, &b.tok)?;
        h.h2d_at(&vb.vt, 0, &t)?;
        let mut ps = [0u8; 4];
        h.d2h(&mut ps, &b.pos)?;
        h.h2d(&vb.dpos, &ps)?;
        h.memset(&vb.par, 0)?;
        h.memset(&vb.stats, 0)?;
        h.sync()
    }
    /// end of speculative decoding: the live GDN state back to slot 0 (decode / prefill use slot 0), b.tok = pending
    pub fn spec_end(&self, h: &Hip) -> Result<()> {
        let (b, vb) = (&self.b, self.vb());
        self.check_err(h, "end of speculative decoding")?;
        let mut v = [0u8; 4];
        h.d2h(&mut v, &vb.par)?;
        if i32::from_le_bytes(v) == 1 {
            for gi in 0..self.n_gdn { h.d2d_raw(p(b.state.ptr, gi * sz(self.gstride)), p(b.state.ptr, gi * sz(self.gstride) + sz(GSTATE)), sz(GSTATE))?; }
            h.memset(&vb.par, 0)?;
        }
        h.d2h(&mut v, &vb.vt)?;
        h.h2d(&b.tok, &v)?;
        h.sync()
    }
    /// replace the pending token (vt[0]) after spec_start or a round (grammar correction of the next token)
    pub fn set_pending(&self, h: &Hip, tok: i32) -> Result<()> { h.sync()?; h.h2d_at(&self.vb().vt, 0, &tok.to_le_bytes()) }
    /// grammar correction after a round of nd drafts that accepted n: keep only k < n accepted drafts (commit the pending
    /// token + k drafts) and make `tok` the pending token. The round's tail is re-run with nacc = k from the state it
    /// left: pos / parity back to their values before q4_spec_finish, gdn_replay of k + 1 tokens from the base slot (the
    /// saved operands of the round are intact), q4_spec_finish (pend = verify row k, pos += k + 1, dpos, parity), then
    /// vt[0] = tok. KV, MTP KV, indexer / pooled keys, GDN conv and PLE rings past the new position are stale and get
    /// rewritten before any later token reads them (the same argument as for rejected drafts).
    pub fn spec_fixup(&self, h: &Hip, nd: usize, n: usize, k: usize, tok: i32) -> Result<()> {
        if k >= n { return self.set_pending(h, tok); }
        if nd == 0 || n > nd { bail!("spec_fixup: n {n} > nd {nd}"); }
        let (b, vb) = (&self.b, self.vb());
        h.sync()?;
        let rd = |bf: &DevBuf, i: usize| -> Result<i32> { Ok(rd_i32(h, bf, i + 1)?[i]) };
        let wr = |bf: &DevBuf, i: usize, x: i32| -> Result<()> { h.h2d_at(bf, i * 4, &x.to_le_bytes()) };
        let par = rd(&vb.par, 0)?;
        let pos = rd(&b.pos, 0)?;
        wr(&vb.par, 0, 1 - par)?;
        wr(&b.pos, 0, pos - n as i32 - 1)?;
        wr(&vb.nacc, 0, k as i32)?;
        let nb = nd + 1;
        if self.n_gdn > 0 {
            self.run(h, &vb.k.replay, (32, self.n_gdn as u32, 1), 256, &mut Args::new().buf(&b.state).i64((2 * GSTATE) as i64).i64(GSTATE as i64)
                .buf(&vb.par).buf(&vb.nacc).i32(nb as i32).buf(&vb.sav).i64((BMAX * SAV) as i64))?;
        }
        self.run(h, &vb.k.finish, (1, 1, 1), 256, &mut Args::new().buf(&vb.r).buf(&vb.pend).buf(&vb.vt).buf(&vb.st).buf(&vb.nacc)
            .buf(&b.pos).buf(&vb.dpos).buf(&vb.par))?;
        h.sync()?;
        wr(&vb.stats, 1, rd(&vb.stats, 1)? - (n - k) as i32)?;
        if self.smp_on.get() {
            // the round pushed vt[0..=n] to the penalty history; only vt[0..=k] stay committed
            let sm = &self.smp;
            let cnt = rd(&sm.hist, sm.hmask + 1)?;
            wr(&sm.hist, sm.hmask + 1, cnt - (n - k) as i32)?;
        }
        if xcheck() {
            let (p2, par2) = (rd(&b.pos, 0)?, rd(&vb.par, 0)?);
            if p2 != pos - (n - k) as i32 || par2 != par { bail!("XTX_CHECK: spec_fixup pos {p2} (expected {}), parity {par2} (expected {par})", pos - (n - k) as i32); }
        }
        self.set_pending(h, tok)
    }
    /// logits row t of the last verify batch (test: compared bitwise with the 1-token decode step's logits)
    pub fn verify_logits(&self, h: &Hip, t: usize) -> Result<Vec<f32>> {
        let n = self.vocab();
        let mut v = vec![0u8; n * 4];
        h.sync()?;
        h.d2h_ptr(&mut v, p(self.vb().logits.ptr, t * n * 4))?;
        Ok(v.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect())
    }
    /// (drafted, accepted) since spec_start
    pub fn spec_stats(&self, h: &Hip) -> Result<(u64, u64)> {
        h.sync()?;
        let mut v = [0u8; 8];
        h.d2h(&mut v, &self.vb().stats)?;
        Ok((u32::from_le_bytes(v[0..4].try_into().unwrap()) as u64, u32::from_le_bytes(v[4..8].try_into().unwrap()) as u64))
    }
}

impl<'g> Q4<'g> {
    /// sampling parameters of the next generation (llama-server semantics, crate::core::shared::spec::Sampling); sampled mode = not
    /// greedy, or greedy with penalties (sample_b applies them before its argmax). Pure greedy keeps the argmax kernels.
    pub fn set_sampling_slot(&self, h: &Hip, slot: usize, s: &crate::core::shared::spec::Sampling) -> Result<bool> {
        if slot >= self.max_slots { bail!("set_sampling_slot: slot {slot} >= {}", self.max_slots); }
        let sm = &self.smp;
        let pen = (s.rep != 1.0 || s.freq != 0.0 || s.pres != 0.0) && s.last_n != 0;
        let on = !s.greedy() || pen;
        let ring = sm.hmask as i32 + 1;
        let win = if s.last_n < 0 { ring } else { s.last_n.min(ring) };
        let mut v = [0f32; 16];
        v[..12].copy_from_slice(&[if s.greedy() { 1.0 } else { 0.0 }, s.temp, s.top_k as f32, s.top_p, s.min_p, s.rep, s.freq, s.pres,
                                  win as f32, f32::from_bits(s.seed as u32), f32::from_bits((s.seed >> 32) as u32), 0.0]);
        let b = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
        h.sync()?;
        h.h2d_at(&sm.sp, slot * 64, &b(&v))?;
        // grammar resample: penalties already applied to the row in place by sample_b; RNG stream 1 (sp[11]), so the
        // resample draws independently of the rejected sample (llama.cpp: a fresh draw after the grammar is applied)
        let mut vf = v; vf[5] = 1.0; vf[6] = 0.0; vf[7] = 0.0; vf[8] = 0.0; vf[11] = f32::from_bits(1);
        h.h2d_at(&sm.spfix, slot * 64, &b(&vf))?;
        if slot == 0 { self.smp_on.set(on); }
        Ok(on)
    }
    pub fn set_sampling(&self, h: &Hip, s: &crate::core::shared::spec::Sampling) -> Result<bool> {
        self.set_sampling_slot(h, 0, s)
    }
    /// penalty history = the last ring-size tokens of toks
    pub fn set_hist_slot(&self, h: &Hip, slot: usize, toks: &[i32]) -> Result<()> {
        if slot >= self.max_slots { bail!("set_hist_slot: slot {slot} >= {}", self.max_slots); }
        let sm = &self.smp;
        let slot_off = slot * (sm.hmask + 2) * 4;
        let tail = &toks[toks.len().saturating_sub(sm.hmask + 1)..];
        h.sync()?;
        if !tail.is_empty() { h.h2d_at(&sm.hist, slot_off, &i32s(tail))?; }
        h.h2d_at(&sm.hist, slot_off + (sm.hmask + 1) * 4, &(tail.len() as i32).to_le_bytes())
    }
    pub(super) fn rewind_hist_slot(&self, h: &Hip, slot: usize, delta: usize) -> Result<()> {
        if delta == 0 { return Ok(()); }
        if slot >= self.max_slots { bail!("rewind_hist_slot: slot {slot} >= {}", self.max_slots); }
        let sm = &self.smp;
        let cnt_off = (slot * (sm.hmask + 2) + sm.hmask + 1) * 4;
        let mut buf = [0u8; 4];
        h.sync()?;
        h.d2h_ptr(&mut buf, p(sm.hist.ptr, cnt_off))?;
        let cnt = i32::from_le_bytes(buf);
        let new_cnt = (cnt - delta as i32).max(0);
        h.h2d_at(&sm.hist, cnt_off, &new_cnt.to_le_bytes())
    }
    /// sampled mode, after the prefill of the whole prompt: the first token from the prefill logits (penalty window =
    /// prompt, RNG position = b.pos = the prompt length) -> b.tok (+ host copy); history = prompt. Returns the token.
    pub fn sample_first_slot(&self, h: &Hip, slot: usize, prompt: &[i32]) -> Result<i32> {
        if slot >= self.max_slots { bail!("sample_first_slot: slot {slot} >= {}", self.max_slots); }
        let (b, sm) = (&self.b, &self.smp);
        let last = *prompt.last().context("empty prompt")?;
        self.set_hist_slot(h, slot, &prompt[..prompt.len() - 1])?;
        h.h2d(&sm.vt1, &last.to_le_bytes())?;
        let sp_ptr = p(sm.sp.ptr, slot * 64);
        let hist_ptr = p(sm.hist.ptr, slot * (sm.hmask + 2) * 4);
        let _o = prof::op(|| Op::new("sample").lt("head"));
        self.run(h, &sm.sample_b, (sm.g, 1, 1), 1024, &mut Args::new().buf(&b.logits).i32(self.vocab() as i32).ptr(sp_ptr)
            .ptr(hist_ptr).i32(sm.hmask as i32).buf(&sm.vt1).buf(&b.pos).buf(&b.tok).buf(&sm.pcnt).buf(&sm.gpart).buf(&sm.gcnt))?;
        self.run(h, &sm.push, (1, 1, 1), 32, &mut Args::new().buf(&sm.vt1).ptr(null()).i32(1).ptr(hist_ptr).i32(sm.hmask as i32))?;
        self.run(h, &self.k.copy_i32, (1, 1, 1), 32, &mut Args::new().buf(&b.tok).buf(&b.htok))?;
        h.sync()?;
        Ok(self.read_i32(h, "tok")?)
    }
    pub fn sample_first(&self, h: &Hip, prompt: &[i32]) -> Result<i32> {
        self.sample_first_slot(h, 0, prompt)
    }
    /// sampled mode, plain decode: before the step (b.tok = its input token) keep that token for the penalty window
    pub fn sample_pre(&self, h: &Hip) -> Result<()> {
        let (b, sm) = (&self.b, &self.smp);
        self.run(h, &self.k.copy_i32, (1, 1, 1), 32, &mut Args::new().buf(&b.tok).buf(&sm.vt1))
    }
    /// sampled mode: sample b.logits (window = history + vt1, RNG position b.pos) -> b.tok, history += vt1, host copy
    /// of the token (decode: after the step, which already advanced b.pos to the sampled token's position)
    pub fn sample_tok(&self, h: &Hip) -> Result<()> {
        let (b, sm) = (&self.b, &self.smp);
        let _o = prof::op(|| Op::new("sample").lt("head"));
        self.run(h, &sm.sample_b, (sm.g, 1, 1), 1024, &mut Args::new().buf(&b.logits).i32(self.vocab() as i32).buf(&sm.sp)
            .buf(&sm.hist).i32(sm.hmask as i32).buf(&sm.vt1).buf(&b.pos).buf(&b.tok).buf(&sm.pcnt).buf(&sm.gpart).buf(&sm.gcnt))?;
        self.run(h, &sm.push, (1, 1, 1), 32, &mut Args::new().buf(&sm.vt1).ptr(null()).i32(1).buf(&sm.hist).i32(sm.hmask as i32))?;
        self.run(h, &self.k.copy_i32, (1, 1, 1), 32, &mut Args::new().buf(&b.tok).buf(&b.htok))
    }
    /// grammar resample in sampled mode (llama.cpp: grammar applied to the logits, then the chain again): tokens whose
    /// bit is clear get -inf in the row (in place), then the chain without penalties (already applied) with RNG stream
    /// 1 at position `pos` (the position of the token). row: None = the decode / prefill logits, Some(r) = verify row r.
    pub fn masked_sample_slot(&self, h: &Hip, slot: usize, row: Option<usize>, bits: &[u32], pos: usize) -> Result<i32> {
        if slot >= self.max_slots { bail!("masked_sample_slot: slot {slot} >= {}", self.max_slots); }
        let sm = &self.smp;
        let n = self.vocab();
        if bits.len() < n.div_ceil(32) { bail!("grammar mask: {} words < {}", bits.len(), n.div_ceil(32)); }
        let rp = match row {
            None => self.b.logits.ptr,
            Some(r) => { if r >= BMAX { bail!("verify row {r} >= {BMAX}"); } p(self.vb().logits.ptr, r * n * 4) }
        };
        h.sync()?;
        h.h2d(&sm.mbits, &bits[..n.div_ceil(32)].iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>())?;
        h.h2d(&sm.fpos, &(pos as i32).to_le_bytes())?;
        self.run(h, &sm.mask, (n.div_ceil(256) as u32, 1, 1), 256, &mut Args::new().ptr(rp).buf(&sm.mbits).i32(n as i32))?;
        self.run(h, &sm.sample_b, (sm.g, 1, 1), 1024, &mut Args::new().ptr(rp).i32(n as i32).ptr(p(sm.spfix.ptr, slot * 64))
            .ptr(p(sm.hist.ptr, slot * (sm.hmask + 2) * 4)).i32(sm.hmask as i32)
            .buf(&sm.vt1).buf(&sm.fpos).buf(&sm.fout).buf(&sm.pcnt).buf(&sm.gpart).buf(&sm.gcnt))?;
        h.sync()?;
        let mut v = [0u8; 4];
        h.d2h(&mut v, &sm.fout)?;
        let t = i32::from_le_bytes(v);
        if !(0..n as i32).contains(&t) { bail!("masked sample: token {t} outside the vocabulary"); }
        Ok(t)
    }
    pub fn masked_sample(&self, h: &Hip, row: Option<usize>, bits: &[u32], pos: usize) -> Result<i32> {
        self.masked_sample_slot(h, 0, row, bits, pos)
    }
}

/// XTX_Q4_PLE_PIPE (default on, 0 = off): stream per-draft hipGraphs and overlap PLE host gather
/// (pending token + each draft token as its step completes) with Part D drafting and Part A verify.
pub fn ple_pipe_on() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("XTX_Q4_PLE_PIPE").map(|v| v != "0").unwrap_or(true))
}

/// round driver (graphs per (drafts, QSA short path, part) captured on first use; eager with --stream)
pub struct Spec {
    /// drafts per round (the maximum with an adaptive policy)
    pub nd: usize,
    /// draft count per round (Qwen3.6 Opt 7 NdPolicy; fixed nd unless --mtp-adaptive): the verify is exact for every
    /// draft count, so the policy changes only speed; deterministic (a function of this generation's acceptance)
    pub pol: crate::core::spec::ndpol::NdPolicy,
    /// compact draft head (None: the full head)
    pub dh: Option<DHead>,
    graphs: bool,
    g: HashMap<(usize, bool, u32, bool), Graph>,
    pub gather_us: Vec<f64>,
    ev: crate::core::hip::Event,
    evs: Vec<crate::core::hip::Event>,
    /// draft count of the last round (spec_fixup needs it)
    pub last_nd: usize,
    /// idea N1: host n-gram (prompt lookup) drafts gated against the MTP drafts (XTX_Q4_NGRAM=1); None: MTP drafts only
    pub ng: Option<crate::core::spec::ngdraft::NgDraft>,
    /// idea 7 (XTX_Q4_TCDEPTH=D): (<tool_call> id, </tool_call> id, D): rounds inside an open tool call draft D tokens (D > nd)
    pub tcd: Option<(i32, i32, usize)>,
    /// teacher-forced benchmark (spec-tf, with_teacher): address of a host-mapped buffer [truth: BMAX ints | model argmax:
    /// BMAX ints at byte 32]; every verify copies its targets to the second half, then the truth over them (accept / finish
    /// then follow the given text). None (every other use): no extra launch, the graphs are unchanged
    tf: Option<usize>,
    /// the last round's drafts came from the n-gram drafter (not the MTP block)
    pub last_ng: bool,
}
impl Spec {
    /// most tokens of a round (pending + drafts); set_truth takes this many
    pub const BMAX: usize = BMAX;
    pub fn new(m: &Q4, h: &Hip, nd: usize, graphs: bool) -> Result<Self> {
        if nd + 1 > BMAX { bail!("--mtp {nd}: at most {} drafts", BMAX - 1); }
        if m.mtp.is_none() { bail!("model built without the MTP block"); }
        if xcheck() { println!("XTX_CHECK=1: MTP guard mode (host validation of token / position lists and device flags every round)"); }
        let mut evs = Vec::with_capacity(BMAX);
        for _ in 0..BMAX { evs.push(h.event()?); }
        Ok(Spec { nd, pol: crate::core::spec::ndpol::NdPolicy::fixed(nd), dh: None, graphs: graphs && !m.stream, g: HashMap::new(), gather_us: vec![], ev: h.event()?, evs, last_nd: 0, ng: None, tcd: None, tf: None, last_ng: false })
    }
    /// --mtp-adaptive off|on|step [--mtp-min N] [--mtp-cost c0,c1,cpos] [--mtp-cost-compact ..] (src/core/spec/ndpol.rs) with Qwen4
    /// round-cost defaults when no cost is given: T(nd) = 7.0 + c1 * nd + 0.006 * pos / 1k ms, c1 = 2.0 (full draft
    /// head) / 1.6 (compact head); from the Q6 window (plain step 6.8 ms, +2.3 ms per draft before the MTP fusions)
    pub fn with_policy(mut self, a: &[String], def: &str) -> Result<Self> {
        let compact = self.dh.is_some();
        let mut p = crate::core::spec::ndpol::NdPolicy::from_args(a, self.nd, def, compact)?;
        let given = |f: &str, e: &str| crate::opt(a, f).is_some() || std::env::var(e).is_ok();
        let custom = if compact { given("--mtp-cost-compact", "XTX_MTP_COST_COMPACT") || given("--mtp-cost", "XTX_MTP_COST") } else { given("--mtp-cost", "XTX_MTP_COST") };
        // Fitted to RX 7900 XTX Qwen4 round timings (MTP2 7.27/7.84 ms vs MTP3 9.06/9.76 ms at short/32k):
        // T(nd) = 3.85 + 1.75 * nd + 0.020 * pos/1k (compact) or c1 = 2.20 (full).
        // Minimum nd = 2 (when max >= 2) so EMA never drops to 1; prior = 0.78 starts at nd=2 and promotes to 3 only
        // when conditional acceptance exceeds ~88-90%.
        if !custom { (p.c0, p.c1, p.cpos) = (3.85, if compact { 1.75 } else { 2.20 }, 0.020); }
        if p.kind == crate::core::spec::ndpol::Kind::Ema {
            if crate::opt(a, "--mtp-prior").is_none() { p.prior = 0.78; }
            if crate::opt(a, "--mtp-min").is_none() && self.nd >= 2 { p.min = 2; }
            p.reset();
        }
        self.pol = p;
        Ok(self)
    }
    /// start of a generation: the adaptive policy forgets its acceptance history
    pub fn reset(&mut self) { self.pol.reset(); if let Some(n) = self.ng.as_mut() { n.reset(); } }
    /// XTX_Q4_TCDEPTH=D: inside a tool call (after <tool_call>, before </tool_call>) the rounds draft D tokens instead of the
    /// policy's count; the text in a call (names, tags, JSON keys) is more predictable. Default: 3 when nd >= 3 (0 = off).
    pub fn with_tool_depth(mut self, tc: i32, tce: i32) -> Self {
        let d = match std::env::var("XTX_Q4_TCDEPTH").ok().and_then(|v| v.parse::<usize>().ok()) {
            Some(v) => v,
            None => if self.nd >= 3 { 3 } else { 0 },
        };
        if (1..BMAX).contains(&d) {
            self.nd = self.nd.max(d);
            self.tcd = Some((tc, tce, d));
            println!("tool-call draft depth: {d} inside <tool_call> (else {})", self.pol.describe());
        }
        self
    }
    /// is the position after `pending` inside an open tool call (the last of the two tags in the last 8192 tokens is the open one)
    fn in_tool_call(&self, hist: &[i32], pending: i32) -> bool {
        let Some((tc, tce, _)) = self.tcd else { return false };
        if pending == tc { return true; }
        if pending == tce { return false; }
        for &t in hist.iter().rev().take(8192) { if t == tc { return true; } if t == tce { return false; } }
        false
    }
    /// XTX_Q4_NGRAM=1 / --ngram (src/core/spec/ngdraft.rs): n-gram drafts of up to D <= BMAX - 1 tokens, verified like the MTP drafts
    pub fn with_ngram(mut self, a: &[String]) -> Result<Self> {
        self.ng = crate::core::spec::ngdraft::NgDraft::from_env(a, BMAX - 1)?;
        if let Some(n) = &self.ng { println!("{}", n.describe()); }
        Ok(self)
    }
    /// compact draft head for the drafts of this Spec (set before the first round: graphs are captured with it)
    pub fn with_draft(mut self, dh: Option<DHead>) -> Result<Self> {
        if !self.g.is_empty() { bail!("with_draft after round graphs were captured"); }
        self.dh = dh;
        Ok(self)
    }
    /// teacher-forced mode (benchmark only, before the first round): `buf` = a host-mapped buffer of at least 64 bytes
    /// (Hip::host_alloc) owned by the caller. Each round, before it starts, set_truth gives the B text tokens that follow the
    /// pending one; after the verify the model's targets st[0..B) are saved (tf_argmax) and replaced by them, so the accept
    /// length = leading drafts equal to the text and the next pending token / position follow the text
    pub fn with_teacher(mut self, buf: &crate::core::hip::DevBuf) -> Result<Self> {
        if !self.g.is_empty() { bail!("with_teacher after round graphs were captured"); }
        if buf.bytes < 64 { bail!("with_teacher: buffer of {} bytes (64 needed)", buf.bytes); }
        self.tf = Some(buf.ptr as usize);
        Ok(self)
    }
    /// teacher-forced mode: the text tokens at positions pos + 1 .. pos + 1 + BMAX (pos = the pending token's position)
    pub fn set_truth(&self, t: &[i32]) -> Result<()> {
        let Some(b) = self.tf else { bail!("set_truth without with_teacher") };
        if t.len() < BMAX { bail!("set_truth: {} tokens ({BMAX} needed)", t.len()); }
        for (i, &x) in t[..BMAX].iter().enumerate() { unsafe { std::ptr::write_volatile((b as *mut i32).add(i), x); } }
        std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
        Ok(())
    }
    /// teacher-forced mode: the model's own greedy targets of rows 0..n of the last verify (read after the round)
    pub fn tf_argmax(&self, n: usize) -> Vec<i32> {
        let Some(b) = self.tf else { return vec![] };
        (0..n.min(BMAX)).map(|i| unsafe { std::ptr::read_volatile((b as *const i32).add(8 + i)) }).collect()
    }
    /// teacher-forced mode: targets -> tf[8..8 + nb], truth tf[0..nb] -> targets (two copy_n launches after the verify)
    fn tf_force(m: &Q4, h: &Hip, nb: usize, tf: Option<usize>) -> Result<()> {
        let Some(b) = tf else { return Ok(()) };
        let vb = m.vb();
        m.run(h, &vb.k.copy_n, (1, 1, 1), 32, &mut Args::new().buf(&vb.st).ptr(p(b as *mut c_void, 32)).i32(nb as i32))?;
        m.run(h, &vb.k.copy_n, (1, 1, 1), 32, &mut Args::new().ptr(b as *mut c_void).buf(&vb.st).i32(nb as i32))
    }
    fn part(m: &Q4, h: &Hip, nd: usize, part: u32, dh: Option<&DHead>, tf: Option<usize>) -> Result<()> {
        let nb = nd + 1;
        let vb = m.vb();
        // IC policy as the decode step (XTX_Q4_IC=1 + XTX_IC): trunk and MTP weights non-temporal, the LM heads (full / compact draft
        // head) default; XTX_Q4_MTP_NT=0 keeps the MTP block's weights temporal
        let _nt = crate::core::shared::NtOn::new(&m.ks.nt);
        let _nr = q4_ic().then(|| crate::core::shared::NtRole::new(&m.ks.ntrole, "w"));
        match part {
            // D: drafts (+ the vt copy for the host's PLE gather)
            0 => { for i in 0..nd { m.draft_step(h, i, dh)?; } m.run(h, &vb.k.copy_n, (1, 1, 1), 32, &mut Args::new().buf(&vb.vt).buf(&vb.hvt).i32(nb as i32)) }
            // Streamed per-draft step (part = 10 + i): draft_step(i) + copy vt[i+1] -> hvt[i+1]
            p_id if p_id >= 10 => {
                let i = (p_id - 10) as usize;
                m.draft_step(h, i, dh)?;
                m.run(h, &m.k.copy_i32, (1, 1, 1), 32, &mut Args::new().ptr(p(vb.vt.ptr, 4 * (i + 1))).ptr(p(vb.hvt.ptr, 4 * (i + 1))))
            }
            // A: verify embedding + layers before the PLE layer; B: the rest + the round tail; 3: all of the verify + tail
            1 => m.verify_part(h, nb, 1),
            2 => { m.verify_part(h, nb, 2)?; Self::tf_force(m, h, nb, tf)?; m.round_tail(h, nb, false) }
            _ => { m.verify_part(h, nb, 0)?; Self::tf_force(m, h, nb, tf)?; m.round_tail(h, nb, false) }
        }
    }
    /// Pre-capture hipGraphs for all active draft counts (and SuffixDecoding forced verify) without executing them,
    /// eliminating lazy capture stalls on the first turn of each mode.
    pub fn warmup(&mut self, m: &Q4, h: &Hip) -> Result<usize> {
        if !self.graphs { return Ok(0); }
        let prev_smp = m.smp_on.get();
        let prev_short = m.qsa_short.get();
        let mut nds: Vec<usize> = if self.pol.on() { (self.pol.min..=self.nd).collect() } else { vec![self.nd] };
        if let Some((_, _, d)) = self.tcd { if !nds.contains(&d) { nds.push(d); } }
        let ng_d = self.ng.as_ref().map(|n| n.d).unwrap_or(0);
        let parts: &[u32] = if m.ple_on() { &[0, 1, 2] } else { &[0, 3] };
        let vparts: &[u32] = if m.ple_on() { &[1, 2] } else { &[3] };
        let shorts: &[bool] = if m.qsa { &[true, false] } else { &[false] };
        let mut captured = 0usize;
        for &smp in &[false, true] {
            m.smp_on.set(smp);
            for &short in shorts {
                m.qsa_short.set(short);
                for &nd in &nds {
                    for &part in parts {
                        let key = (nd, short, part, smp);
                        if !self.g.contains_key(&key) {
                            h.begin_capture()?;
                            let r = Self::part(m, h, nd, part, self.dh.as_ref(), self.tf);
                            let g = h.end_capture()?;
                            if let Err(e) = r { let _ = h.graph_destroy(g); return Err(e); }
                            self.g.insert(key, g);
                            captured += 1;
                        }
                    }
                }
                if m.ple_on() && ple_pipe_on() && !smp {
                    let max_nd = nds.iter().copied().max().unwrap_or(0);
                    for i in 0..max_nd {
                        let key = (0, short, 10 + i as u32, false);
                        if !self.g.contains_key(&key) {
                            h.begin_capture()?;
                            let r = Self::part(m, h, 0, 10 + i as u32, self.dh.as_ref(), self.tf);
                            let g = h.end_capture()?;
                            if let Err(e) = r { let _ = h.graph_destroy(g); return Err(e); }
                            self.g.insert(key, g);
                            captured += 1;
                        }
                    }
                }
                if ng_d > 0 {
                    for nd in 1..=ng_d {
                        for &part in vparts {
                            let key = (nd, short, part, smp);
                            if !self.g.contains_key(&key) {
                                h.begin_capture()?;
                                let r = Self::part(m, h, nd, part, self.dh.as_ref(), self.tf);
                                let g = h.end_capture()?;
                                if let Err(e) = r { let _ = h.graph_destroy(g); return Err(e); }
                                self.g.insert(key, g);
                                captured += 1;
                            }
                        }
                    }
                }
            }
        }
        m.smp_on.set(prev_smp);
        m.qsa_short.set(prev_short);
        Ok(captured)
    }

    fn launch(&mut self, m: &Q4, h: &Hip, nd: usize, short: bool, part: u32) -> Result<()> {
        if !self.graphs { return Self::part(m, h, nd, part, self.dh.as_ref(), self.tf); }
        let key = (nd, short, part, m.smp_on.get());
        if !self.g.contains_key(&key) {
            h.begin_capture()?;
            let r = Self::part(m, h, nd, part, self.dh.as_ref(), self.tf);
            let g = h.end_capture()?;
            r?;
            self.g.insert(key, g);
        }
        h.graph_launch(&self.g[&key])
    }
    fn launch_draft_step(&mut self, m: &Q4, h: &Hip, i: usize, short: bool) -> Result<()> {
        let part = 10 + i as u32;
        if !self.graphs { return Self::part(m, h, 0, part, self.dh.as_ref(), self.tf); }
        let key = (0, short, part, false);
        if !self.g.contains_key(&key) {
            h.begin_capture()?;
            let r = Self::part(m, h, 0, part, self.dh.as_ref(), self.tf);
            let g = h.end_capture()?;
            r?;
            self.g.insert(key, g);
        }
        h.graph_launch(&self.g[&key])
    }
    /// one round; hist = every token before the pending one (positions 0..pos), pos = hist.len() + pos_shift.
    /// forced: test mode, these draft tokens replace the MTP drafts (eager). Returns the emitted tokens (pending + the
    /// accepted drafts); the new pending token is the last target.
    pub fn round(&mut self, m: &Q4, h: &Hip, hist: &[i32], pending: i32, forced: Option<&[i32]>) -> Result<(Vec<i32>, i32)> {
        // n-gram drafts (idea N1): the gate picks them over the MTP drafts; they take the forced-draft path (host-supplied
        // drafts, the same exact verify). Test-forced drafts keep their path (and their fixed count).
        let prop: Option<Vec<i32>> = if forced.is_none() { self.ng.as_mut().and_then(|n| n.propose(hist, pending, m.vocab() as i32)) } else { None };
        let ng_round = prop.is_some();
        self.last_ng = ng_round;
        let forced = prop.as_deref().or(forced);
        let (out, nx) = self.round_inner(m, h, hist, pending, forced, ng_round)?;
        if let Some(n) = self.ng.as_mut() {
            if forced.is_none() || ng_round {
                let mut after = out[1..].to_vec();
                after.push(nx);
                n.observe(&after);
            }
        }
        Ok((out, nx))
    }

    fn round_inner(&mut self, m: &Q4, h: &Hip, hist: &[i32], pending: i32, forced: Option<&[i32]>, ng_round: bool) -> Result<(Vec<i32>, i32)> {
        let vb = m.vb();
        let pos = hist.len() + m.pos_shift.get();
        // draft count of this round (test-forced drafts: always nd; n-gram drafts: their length); never past the context end
        let nd = if ng_round { forced.unwrap().len() } else if forced.is_some() { self.nd } else if self.tcd.is_some() && self.in_tool_call(hist, pending) { self.tcd.unwrap().2 } else { self.pol.choose(pos).min(self.nd) }.min(m.ctx.saturating_sub(pos + 1));
        let nd_drafted = nd;
        let nb = nd + 1;
        let nv = m.vocab() as i32;
        // host guards (always): positions of the round inside the caches, token ids inside the vocabulary
        if pos + nb > m.ctx { bail!("MTP round at position {pos} with {nb} tokens exceeds ctx {}", m.ctx); }
        m.ensure_pages(h, 0, pos + nb)?;
        if !(0..nv).contains(&pending) { bail!("MTP round: pending token {pending} outside the vocabulary"); }
        if let Some(f) = forced {
            if f.len() < nd || f[..nd].iter().any(|t| !(0..nv).contains(t)) { bail!("MTP round: forced drafts {f:?} invalid"); }
        }
        let chk = xcheck();
        if prof::seg_on() { prof::seg(h, &format!("q4 mtp{nd} round")); }
        let short = m.qsa && pos + nb - 1 <= QSA_SHORT_MAX && !no_short();
        m.qsa_short.set(short);
        let ple_pipe = ple_pipe_on() && m.ple.is_some() && forced.is_none() && margin_mode() == Margin::Off && !chk && nd > 0;
        let toks: Vec<i32> = if let Some(f) = forced {
            if host_fast() {
                // W5 (roadmap section 17): the stream is idle (the last round ended with stream_sync) and part D (the only writer /
                // reader of hvt) does not run in this round: the drafts go through the pinned hvt with one async copy on the stream
                // (ordered before part A), no device sync and no synchronous copies
                if nd > 0 {
                    for (i, &t) in f[..nd].iter().enumerate() { unsafe { std::ptr::write_volatile((vb.hvt.ptr as *mut i32).add(1 + i), t); } }
                    h.h2d_async(p(vb.vt.ptr, 4), p(vb.hvt.ptr, 4), 4 * nd)?;
                }
            } else {
                h.sync()?;
                h.h2d_at(&vb.vt, 4, &i32s(&f[..nd]))?;
                h.h2d(&vb.hvt, &i32s(&[&[pending], &f[..nd]].concat()))?;
            }
            [&[pending], &f[..nd]].concat()
        } else if ple_pipe {
            vec![]
        } else {
            self.launch(m, h, nd, short, 0)?;
            if chk {
                m.check_err(h, "MTP drafts")?;
                let vt = rd_i32(h, &vb.vt, nb)?;
                let dp = rd_i32(h, &vb.dpos, 1)?[0];
                if vt[0] != pending || vt.iter().any(|t| !(0..nv).contains(t)) || dp as usize != pos + nd {
                    bail!("XTX_CHECK: after the drafts vt {vt:?} (pending {pending}), dpos {dp} (expected {})", pos + nd);
                }
                // test aid (draft-path comparisons): XTX_Q4_DRAFT_IDS=1 prints the draft ids of every round
                if std::env::var("XTX_Q4_DRAFT_IDS").is_ok() { println!("draft ids: {:?}", &vt[1..]); }
            }
            vec![]
        };
        // XTX_Q4_MARGIN=T: wait for the drafts (the PLE path waits for them anyway) and verify only the first draft when the second one is unsure
        let (nd, nb, short) = match margin_mode() {
            Margin::Thr(t2, t1) if forced.is_none() && nd_drafted >= 2 && nd_drafted <= 8 => {
                h.record(&self.ev)?; h.event_sync(&self.ev)?;
                let mar = |i: usize| unsafe { *(vb.hmar.ptr as *const f32).add(i) };
                // the first draft always (unless its margin is < T1: no draft), draft k + 1 only while every margin so far is >= T
                let mut nd2 = if mar(0) < t1 { 0 } else { 1 };
                while nd2 >= 1 && nd2 < nd_drafted && mar(nd2) >= t2 { nd2 += 1; }
                if nd2 == nd { (nd, nb, short) } else {
                    let sh = m.qsa && pos + nd2 <= QSA_SHORT_MAX && !no_short();
                    m.qsa_short.set(sh);
                    (nd2, nd2 + 1, sh)
                }
            }
            _ => (nd, nb, short),
        };
        if m.ple.is_none() {
            if forced.is_none() { /* drafts already enqueued */ }
            self.launch(m, h, nd, short, 3)?;
        } else if ple_pipe {
            // Exp 7: enqueue per-draft steps + events + Part A back-to-back, then stream PLE gathers
            // (pending overlaps draft_0; draft i+1 overlaps draft_{i+1} / Part A) before launching Part B.
            for i in 0..nd {
                self.launch_draft_step(m, h, i, short)?;
                h.record(&self.evs[i])?;
            }
            self.launch(m, h, nd, short, 1)?;
            let ple = m.ple.as_ref().unwrap();
            let per = 16 * PLE_ROW;
            let dst = unsafe { std::slice::from_raw_parts_mut(vb.hrows.ptr as *mut u8, nb * per) };
            let np = m.hp.ple_ngram.saturating_sub(1);
            let tail = &hist[hist.len().saturating_sub(np)..];
            let mut sb = [0i32; 32];
            if tail.len() + nb > sb.len() { bail!("PLE gather: {} + {nb} tokens", tail.len()); }
            sb[..tail.len()].copy_from_slice(tail);
            sb[tail.len()] = pending;
            let mut gather_s = 0.0f64;
            let mut pending_io = 0usize;
            let t0 = std::time::Instant::now();
            pending_io += ple.submit_token(&m.hp, &sb[..tail.len() + 1], &mut dst[..per])?;
            gather_s += t0.elapsed().as_secs_f64();
            for i in 0..nd {
                if let Err(e) = h.event_sync(&self.evs[i]) {
                    let _ = ple.wait_submitted(pending_io);
                    return Err(e);
                }
                let t1 = std::time::Instant::now();
                let tok = unsafe { std::ptr::read_volatile((vb.hvt.ptr as *const i32).add(i + 1)) };
                sb[tail.len() + 1 + i] = tok;
                match ple.submit_token(&m.hp, &sb[..tail.len() + 2 + i], &mut dst[(i + 1) * per..(i + 2) * per]) {
                    Ok(n_io) => pending_io += n_io,
                    Err(e) => { let _ = ple.wait_submitted(pending_io); return Err(e); }
                }
                gather_s += t1.elapsed().as_secs_f64();
            }
            let t2 = std::time::Instant::now();
            ple.wait_submitted(pending_io)?;
            gather_s += t2.elapsed().as_secs_f64();
            self.gather_us.push(gather_s * 1e6);
            self.launch(m, h, nd, short, 2)?;
        } else {
            // the rows of the B tokens: wait for the drafts only, gather while part A runs (forced drafts: nothing to wait for)
            let wait = !(host_fast() && forced.is_some());
            if wait { h.record(&self.ev)?; }
            self.launch(m, h, nd, short, 1)?;
            if wait { h.event_sync(&self.ev)?; }
            let vt: Vec<i32> = if forced.is_some() { toks.clone() } else {
                (0..nb).map(|i| unsafe { *(vb.hvt.ptr as *const i32).add(i) }).collect()
            };
            let t0 = std::time::Instant::now();
            let dst = unsafe { std::slice::from_raw_parts_mut(vb.hrows.ptr as *mut u8, nb * 16 * PLE_ROW) };
            if host_fast() {
                // W1 (roadmap section 17): the gather reads the ple_ngram - 1 tokens before vt[0] and vt, not the whole history
                // (the old path copied the history, up to 512 KB per round): the same rows
                let np = m.hp.ple_ngram.saturating_sub(1);
                let tail = &hist[hist.len().saturating_sub(np)..];
                let mut sb = [0i32; 32];
                if tail.len() + nb > sb.len() { bail!("PLE gather: {} + {nb} tokens", tail.len()); }
                sb[..tail.len()].copy_from_slice(tail);
                sb[tail.len()..tail.len() + nb].copy_from_slice(&vt);
                m.ple.as_ref().unwrap().gather_many(&m.hp, &sb[..tail.len() + nb], tail.len(), nb, dst)?;
            } else {
                let mut seq = hist.to_vec();
                seq.extend_from_slice(&vt);
                m.ple.as_ref().unwrap().gather_many(&m.hp, &seq, hist.len(), nb, dst)?;
            }
            self.gather_us.push(t0.elapsed().as_secs_f64() * 1e6);
            self.launch(m, h, nd, short, 2)?;
        }
        h.stream_sync()?;
        let res: Vec<i32> = (0..nb + 1).map(|i| unsafe { *(vb.hres.ptr as *const i32).add(i) }).collect();
        if res[0] < 0 || res[0] as usize > nd || res[1..].iter().any(|t| !(0..nv).contains(t)) {
            bail!("MTP round result invalid: {res:?} (nd {nd}, vocab {nv})");
        }
        if chk {
            m.check_err(h, "MTP round")?;
            let p2 = rd_i32(h, &m.b.pos, 1)?[0] as usize;
            if p2 != pos + res[0] as usize + 1 { bail!("XTX_CHECK: pos {p2} after the round, expected {}", pos + res[0] as usize + 1); }
        }
        let n = res[0] as usize;
        if margin_mode() == Margin::Log && !ng_round && forced.is_none() && nd_drafted >= 2 {
            let mm = |i: usize| unsafe { *(vb.hmar.ptr as *const f32).add(i) };
            eprintln!("mar {:.3} {:.3} {} {} {:.3}", mm(0), mm(1), n, pos, if nd_drafted > 2 { mm(2) } else { f32::NAN });
        }
        if !ng_round { self.pol.observe(nd, n); }
        self.last_nd = nd;
        let mut out = vec![pending];
        out.extend_from_slice(&res[1..1 + n]);
        Ok((out, res[1 + n]))
    }
    pub fn destroy(self, h: &Hip) -> Result<()> {
        for (_, g) in self.g { h.graph_destroy(g)?; }
        if let Some(d) = self.dh {
            h.sync()?;
            if let Some(w) = d.w { h.free(w)?; }
            if let Some(m) = d.map { h.free(m)?; }
        }
        Ok(())
    }
}

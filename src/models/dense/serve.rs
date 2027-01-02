//! The dense model behind `xtx serve` (stage 3, docs/REFACTOR_PLAN.md 10.3): the server traits of core::serve for
//! `DenseModel` and the load sequence. One or more slots with contiguous KV each (no pages): the prompt cache reuses a prefix
//! through device snapshots that hold only the position (the KV stays in place) and through the host-RAM copies of the
//! KV ranges. Speculative decoding: muse/spec.rs, the core device sampler (`core::sampler::DevSampler`), the
//! chat format of the architecture (models/dense/chat.rs FORMATS), stop on the end-of-generation ids of the vocabulary.
//! Tools, the grammar and the output parser belong to the chat format of the model (models/dense/<model>/chat.rs).
//! Window layers (`ring_pays`): a ring keeps only the last positions, so its content is per-sequence state, as the recurrent
//! state of a hybrid model: a device snapshot and a host-RAM entry hold the rings, and a prompt resumes at a snapshot.
//! Without a ring (a small context) every layer has ctx slots and a prompt resumes at any position of the common prefix.
use super::model::DenseModel;
use crate::core::chat::grammar::GVocab;
use crate::core::chat::ChatFormat;
use crate::core::engine::{DeviceSampling, SlotState};
use crate::core::hip::Hip;
use crate::core::serve::boot::{alloc_prompt_cache, spawn_listener};
use crate::core::serve::cache::{PromptKv, HPAGE};
use crate::core::serve::engine::{rss_anon_mb, Engine, ServeModel, ServeOpts, ServePrep};
use crate::core::serve::http::*;
use crate::core::serve::stats;
use super::muse::spec::{self, MuseBatch, MuseBatchSpec, MuseSpec}; // @model muse
use crate::core::engine::{BatchRound, BatchStep, SpecRound};
use crate::core::kvpool::PAGE_TOKENS;
use crate::core::tok::tokenizer::Tokenizer;
use anyhow::{bail, Context, Result};
use serde_json::{json, Value};
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicUsize, Ordering};
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::{Arc, Mutex, OnceLock};

fn off(p: *mut c_void, b: usize) -> *mut c_void { unsafe { (p as *mut u8).add(b) as *mut c_void } }

impl DenseModel {
    fn smp(&self, slot: usize) -> Result<&crate::core::sampler::DevSampler> { self.smp.get(slot).context("the device sampler is not set up (xtx serve only)") }
}

/// Per-sequence state: the full KV rings of the window layers (they are valid at one position only); position-indexed: the KV
/// of the first `pos` tokens of the layers with ctx slots (per layer, per KV head: K then V)
impl SlotState for DenseModel {
    fn state_regions_slot(&self, slot: usize) -> Vec<(*mut c_void, usize)> {
        (0..self.kv.len()).map(|l| (self.kv_at(l, slot), self.kvc[l])).filter(|x| x.1 != self.ctx)
            .flat_map(|((kc, vc), n)| { let b = self.hp.layers[0].n_head_kv * n * self.hp.head_dim * 2; [(kc, b), (vc, b)] })
            .chain(self.draft_kv(slot, true, 0)) // @model muse
            .collect()
    }
    fn kv_regions_slot(&self, slot: usize, pos: usize) -> Vec<(*mut c_void, usize)> {
        let (d, nkv) = (self.hp.head_dim, self.hp.layers[0].n_head_kv);
        let mut r = vec![];
        for (l, ((kc, vc), n)) in (0..self.kv.len()).map(|l| (l, (self.kv_at(l, slot), self.kvc[l]))).filter(|x| x.1.1 == self.ctx) {
            let (kr, vr) = self.hp.kv_row(&self.hp.layers[l]);
            for (c, row) in [(kc, kr), (vc, vr)] {
                for c in (0..nkv).map(|kh| off(c, kh * n * row)) {
                    if row == d * 2 { r.push((c, pos.min(n) * row)); continue; }
                    // q8_0: the values, then the scales
                    r.push((c, pos.min(n) * d)); r.push((off(c, n * d), pos.min(n) * (row - d)));
                }
            }
        }
        r.extend(self.draft_kv(slot, false, pos)); // @model muse
        r
    }
    fn reset_slot(&self, h: &Hip, slot: usize) -> Result<()> {
        // (the KV stays: the prompt cache can use it again)
        h.sync()?;
        if slot == 0 {
            self.put_pos(h, 0)?;
            self.put_token(h, 0)?;
        }
        if let Some(s) = self.smp.get(slot) { s.reset(h)?; }
        h.sync()
    }
}

/// The prompt cache view: contiguous KV per slot, no pages. For the scheduler of several slots, each slot always has the pages of
/// its full context, so it never waits for memory (the other page methods have neutral values)
impl PromptKv for DenseModel {
    fn paged(&self) -> bool { false }
    fn ctx(&self) -> usize { self.ctx }
    fn total_pages(&self) -> usize { self.ctx.div_ceil(PAGE_TOKENS) }
    fn slot_page_counts(&self, _slot: usize) -> (usize, usize) { (0, 0) }
    fn slot_reclaimable_pages(&self, _slot: usize) -> usize { 0 }
    fn reset_all(&self, h: &Hip) -> Result<()> { (0..self.np).try_for_each(|s| self.reset_slot(h, s)) }
    fn ensure_pages(&self, _h: &Hip, _slot: usize, up_to_tokens: usize) -> Result<()> {
        if up_to_tokens > self.ctx { bail!("{up_to_tokens} tokens > ctx {}", self.ctx); }
        Ok(())
    }
    fn available_pages(&self) -> usize { self.np * self.ctx.div_ceil(PAGE_TOKENS) + 16 }
    fn paged_stats(&self) -> Option<crate::core::kvpool::KvPoolStats> { None }
    fn slot_pages_snapshot(&self, _slot: usize) -> Vec<u32> { vec![] }
    fn has_prefix(&self, _tokens: &[i32]) -> bool { false }
    fn lookup_prefix(&self, _tokens: &[i32]) -> Option<Vec<u32>> { None }
    fn active_prefix_pages(&self, _tokens: &[i32]) -> usize { 0 }
    fn register_full_pages(&self, _slot: usize, _tokens: &[i32]) {}
    fn match_prefix(&self, _h: &Hip, _slot: usize, _tokens: &[i32]) -> Result<usize> { Ok(0) }
    fn copy_page_buf(&self, _h: &Hip, _pg: u32, _buf: *mut c_void, _save: bool) -> Result<()> { bail!("dense model: no KV pages") }
    fn kv_regions_with_tail(&self, _full_pages: &[u32], _tail_buf: Option<*mut c_void>) -> Vec<(*mut c_void, usize)> { vec![] }
}

/// Sampled serving on the device: the core sampler on the decode logits row
impl DeviceSampling for DenseModel {
    fn set_sampling_slot(&self, h: &Hip, slot: usize, s: &crate::core::shared::spec::Sampling) -> Result<bool> {
        let on = self.smp(slot)?.set(h, s)?;
        self.set_samp(slot, on); // @model muse
        Ok(on)
    }
    fn masked_sample_slot(&self, h: &Hip, slot: usize, row: Option<usize>, bits: &[u32], pos: usize) -> Result<i32> {
        let logits = match row { None => self.logits, Some(r) => self.verify_row(r)? }; // @model muse
        self.smp(slot)?.masked(h, logits, bits, pos)
    }
    fn set_hist_slot(&self, h: &Hip, slot: usize, toks: &[i32]) -> Result<()> {
        self.smp(slot)?.set_hist(h, toks)
    }
    fn sample_first_slot(&self, h: &Hip, slot: usize, prompt: &[i32]) -> Result<i32> {
        if slot != 0 { bail!("dense model: the decode graph is for slot 0 (slot {slot})"); }
        self.smp(0)?.sample_first(h, self.logits, self.pos, self.tok, self.htok.ptr, prompt)
    }
    fn sample_pre(&self, h: &Hip) -> Result<()> { self.smp(0)?.pre(h, self.tok) }
    fn sample_tok(&self, h: &Hip) -> Result<()> { self.smp(0)?.sample(h, self.logits, self.pos, self.tok, self.htok.ptr) }
}

/// The chat side: the chat format of the architecture (models/dense/chat.rs FORMATS), the grammar vocabulary, the token
/// text
pub struct DensePrep { gv: GVocab, chat: &'static super::chat::DenseChat }
impl ChatFormat for DensePrep {
    fn chat_setup(&self, tk: &Tokenizer, b: &Value) -> Result<(ChatSetup, bool)> { self.chat.fmt.chat_setup(tk, b) }
    fn efforts(&self) -> &'static [&'static str] { self.chat.fmt.efforts() }
}
impl ServePrep for DensePrep {
    fn gv(&self) -> &GVocab { &self.gv }
    fn tool_token(&self) -> i32 { -1 }
    /// llama-server renders control and unknown tokens as nothing unless the request asks for them; for the output parser
    /// of the model (special) a delimiter token has the parser's notation
    fn push_text(&self, tk: &Tokenizer, special: bool, t: i32, bytes: &mut Vec<u8>) {
        match if special { (self.chat.delimiter)(tk, t) } else { None } {
            Some(c) => bytes.extend(c.encode_utf8(&mut [0; 4]).as_bytes()),
            None => if !hidden(tk, t) { bytes.extend(tk.token_bytes(t)); }
        }
    }
}

/// a token that llama.cpp does not render without `special` (llama_vocab::token_to_piece: the attributes CONTROL and
/// UNKNOWN, GGUF token types 3 and 2); a user-defined token (type 4) is rendered as text
fn hidden(tk: &Tokenizer, t: i32) -> bool { matches!(tk.types.get(t as usize), Some(2 | 3)) }

/// the content text of `xtx serve` for generated ids (no special rendering): the reference of the serve smoke test
pub fn server_text(tk: &Tokenizer, ids: &[i32]) -> String {
    String::from_utf8_lossy(&ids.iter().filter(|&&t| !hidden(tk, t)).flat_map(|&t| tk.token_bytes(t)).collect::<Vec<u8>>()).into_owned()
}

impl ServeModel for DenseModel {
    const NAME: &'static str = "dense";
    type Prep = DensePrep;
    type Spec = MuseSpec; // @model muse (without it: core::spec::nospec::NoSpec)
    fn serve_opts() -> ServeOpts {
        // the last prompt token through the captured decode graph (its logits row is the decode row the sampler reads)
        let test_max_new = std::env::var("XTX_TEST_MAX_NEW").ok().and_then(|v| v.parse().ok()).unwrap_or(usize::MAX);
        ServeOpts { last_dec: true, admit_guard: false, dec_per_chunk: 1, test_max_new }
    }
    fn prefill_chunk(&self, h: &Hip, hist: &[i32], toks: &[i32]) -> Result<()> {
        self.prefill_at(h, hist.len(), toks, toks.len(), |_, _| Ok(())).map(|_| ())
    }
    fn read_tok(&self, h: &Hip) -> Result<i32> {
        h.sync()?;
        let mut v = [0u8; 4];
        h.d2h_ptr(&mut v, self.tok)?;
        Ok(i32::from_le_bytes(v))
    }
    fn ingest_last_tok(&self, h: &Hip, _tok: i32, pos: usize) -> Result<()> { self.ingest_last(h, pos) }
    fn prefill_slot(&self, h: &Hip, slot: usize, pos0: usize, _hist: &[i32], toks: &[i32], _want_last: bool) -> Result<()> {
        self.pslot.set(slot);
        let r = self.prefill_at(h, pos0, toks, toks.len(), |_, _| Ok(()));
        self.pslot.set(0);
        r.map(|_| ())
    }
    fn batch_mtp_nd() -> Option<usize> { None }
}

/// bytes of the KV caches of the window layers with `ring` or with ctx slots
fn window_kv(hp: &super::hparams::Hp, ctx: usize, ub: usize, ring: bool) -> usize {
    hp.layers.iter().filter(|l| l.window.is_some()).map(|l| 4 * l.n_head_kv * hp.head_dim * super::model::kv_slots(l.window, ctx, ub, ring)).sum()
}
/// the server uses KV rings when the rings and their `nsnap` snapshots need less memory than ctx slots per window layer (and
/// there is a snapshot: without one, no prompt could resume)
pub fn ring_pays(hp: &super::hparams::Hp, ctx: usize, ub: usize, np: usize, nsnap: usize) -> bool {
    nsnap > 0 && window_kv(hp, ctx, ub, true) * (np + nsnap) < np * window_kv(hp, ctx, ub, false)
}

fn no_flags() -> Vec<(&'static str, String, &'static str)> { vec![] }

/// `xtx serve` of the registry entry (core::engine::ModelEntry::serve)
pub(crate) fn serve_entry(a: &[String], c: &ServeCfg) -> Result<()> {
    let np = c.np;
    let (kq8, vq8) = super::model::kv_check(a)?;
    let path = c.path.as_str();
    let g = crate::core::gguf::Gguf::open(path)?;
    let mut hp = super::hparams::Hp::from_gguf(&g)?;
    (hp.kq8, hp.vq8) = (kq8, vq8);
    DenseModel::supported(&g, &hp)?;
    let tk = Tokenizer::from_gguf(&g)?;
    let name = argv(a, &["-a", "--alias"]).or_else(|| std::env::var("LLAMA_ARG_ALIAS").ok().filter(|s| !s.is_empty()))
        .unwrap_or_else(|| std::path::Path::new(path).file_name().unwrap().to_string_lossy().into_owned());
    let defaults = sampling_defaults(a, &g);
    println!("sampling defaults: temperature {}, top_k {}, top_p {}, min_p {}, repeat_penalty {} (last {}), presence {}, frequency {}",
             defaults.temp, defaults.top_k, defaults.top_p, defaults.min_p, defaults.rep, defaults.last_n, defaults.pres, defaults.freq);
    // default 262144 for one slot (a token costs 13 KB: only the global layers of Muse-Glimmer keep it), else the common default for each slot
    let ctx = if argv(a, &["-c", "--ctx-size", "--ctx"]).is_none() && np == 1 { 262144 } else { c.ctx };
    let ctx = ctx.min(hp.n_ctx_train.max(1));
    let sh = Arc::new(Shared { tk: OnceLock::new(), chat: OnceLock::new(), model_name: name, ctx, np, info: Mutex::new(json!({})), state: AtomicU8::new(LOADING),
        queued: AtomicUsize::new(0), active_slots: AtomicUsize::new(0), busy: AtomicBool::new(false), defaults, slots_info: Mutex::new(json!([])),
        dv: Mutex::new(json!({"enabled": false})), prof: Mutex::new(json!({"running": false})), stats: stats::Stats::new(), flags: no_flags });
    let _ = sh.tk.set(Tokenizer::from_gguf(&g)?);
    let (jtx, jrx): (Sender<Job>, Receiver<Job>) = channel();
    spawn_listener(&c.host, c.port, &sh, jtx)?;
    println!("xtx serve ({}): listening on {}:{}, loading {path}", <DenseModel as ServeModel>::NAME, c.host, c.port);
    // --model-draft: a drafter GGUF (speculative decoding); --mtp / --spec-draft-n-max: most drafts of a round; --spec-type none: off
    let draft = argv(a, &["-md", "--model-draft"]).or_else(|| std::env::var("LLAMA_ARG_SPEC_DRAFT_MODEL").ok().filter(|s| !s.is_empty())).filter(|_| c.nd > 0);
    let nd = if argv(a, &["--spec-draft-n-max", "--mtp", "--draft-max", "--draft"]).is_some() { c.nd } else { spec::BMAX - 1 };
    let use_spec = nd > 0 && c.nd > 0 && hp.muse_hp().is_some(); // @model muse (without a drafter: drafts from the text only)
    let h = Hip::new()?;
    let (free0, total) = h.mem_info()?;
    println!("VRAM before load: device used {} MB of {} MB (all processes)", (total - free0) >> 20, total >> 20);
    let chat = super::chat::format_of(&hp.arch)?;
    if np > 1 && hp.muse_hp().is_none() { bail!("dense model: -np {np}: this architecture has one slot only (-np 1)"); } // @model muse
    // several slots share the snapshots
    let want_snap = if argv(a, &["--snapshots"]).is_some() { c.nsnap } else { c.nsnap.max(2 * np) };
    let ring_of = |ub: usize| std::env::var("XTX_DENSE_KV_RING").as_deref() != Ok("off") && ring_pays(&hp, ctx, ub, np, want_snap);
    // the need is checked before the load
    let plan = super::weights::plan(&g, &hp)?.total_bytes();
    let need_of = |ub: usize| -> Result<usize> {
        let ring = ring_of(ub);
        let need = super::model::need_bytes(&hp, plan, ctx, ub, ring)
            + (np - 1) * super::model::kv_bytes(&hp, ctx, ub, ring)
            + if ring { want_snap * window_kv(&hp, ctx, ub, true) } else { 0 };
        let need = need + match &draft { Some(f) => super::muse::dflash::need_bytes(f, ctx, ub, ring)?, None => 0 }; // @model muse
        Ok(need)
    };
    // default 2048: the fastest prefill (1.7 % faster than 1024; 3072 is slower). 1024 when the budget has no room for the larger KV rings and
    // all their snapshots: with too few snapshots the server reads a long prompt again
    let ub = if argv(a, &["-ub", "--ubatch-size", "--ub"]).is_some() { c.ub.clamp(64, 2048) } else if need_of(2048)? <= c.budget << 20 { 2048 } else { 1024 };
    let (ring, need) = (ring_of(ub), need_of(ub)?);
    if free0 < need { bail!("GPU busy: {} MiB free, about {} MiB needed (ctx {ctx}, ub {ub})", free0 >> 20, need >> 20); }
    let mut m = DenseModel::load_np(&h, &g, &hp, ctx, ub, ring, np)?;
    m.smp = (0..np).map(|_| crate::core::sampler::DevSampler::new(&h, hp.n_vocab, ctx)).collect::<Result<_>>()?;
    let graphs = !crate::flag(a, "--no-graph");
    if use_spec || np > 1 { spec::setup(&mut m, &h, draft.as_deref(), use_spec, graphs)?; } // @model muse
    let mut dec = crate::core::engine::Decoder::new(&m, &h, graphs)?;
    let ndg = dec.warmup(&m, &h)?;
    println!("decode: pre-captured {ndg} hipGraph(s)");
    let spec = if use_spec {
        let mut s = MuseSpec::new(&m, &h, nd, graphs)?;
        println!("speculative decoding: up to {} drafts, {} graph(s) captured", nd.min(spec::BMAX - 1), s.warmup(&m, &h)?);
        Some(s)
    } else { None };
    // several slots: the drivers of the batches
    let batch = if np > 1 {
        let mut b = MuseBatch::new(&m, &h, graphs)?;
        let mut n = b.warmup(&m, &h)?;
        let bs = if use_spec { let mut s = MuseBatchSpec::new(&m, &h, graphs)?; n += s.warmup(&m, &h, None)?; Some(s) } else { None };
        println!("{np} slots of {ctx} tokens: {n} more graph(s) captured");
        Some((b, bs))
    } else { None };
    let plan_mb = m.arena.bytes() >> 20;
    let kv_name = if kq8 { "K q8_0 V q8_0 (Hadamard rotation H128)" } else if vq8 { "K f16 V q8_0 (Hadamard rotation V H128)" } else { "K f16 V f16" };
    // with rings a prompt resumes only at a snapshot: also take one at the end of the first message (the system prompt)
    let head = if ring { (chat.msg_start)(&tk) } else { None };
    // and one each 8192 tokens (a prefill chunk at ub 2048, no measurable cost): a different question about the same long text then reads
    // 8192 tokens at most, and not the full text
    let mut ac = c.ac;
    if ring && argv(a, &["--anchor-interval"]).is_none() { ac.interval = 8192; }
    let (mut pc, nsnap, snap_mb, kv_tok) = alloc_prompt_cache(&m, &h, 0, plan_mb, c.budget, want_snap, c.cache_ram, ac, head, c.log,
        if ring { "KV rings of the window layers" } else { "position only" }, "KV")?;
    if ring && nsnap == 0 { bail!("no room for a snapshot of the KV rings in --budget-mb {}", c.budget); }
    if np > 1 { pc.held = Some(vec![vec![]; np]); pc.xbuf = Some(h.alloc(HPAGE)?); }
    let used_load = total - h.mem_info()?.0;
    println!("VRAM after load: device used {} MB, xtx {} MB", used_load >> 20, (used_load - (total - free0)) >> 20);
    if c.vram_limit > 0 && (used_load >> 20) > c.vram_limit { bail!("device VRAM after load {} MB > --vram-limit-mb {}", used_load >> 20, c.vram_limit); }
    let eog = tk.eog_ids();
    let gv = GVocab::new(tk.pieces(), &eog);
    *sh.info.lock().unwrap() = json!({"model": super::FAMILY, "arch": hp.arch, "vram_before_load_mb": (total - free0) >> 20, "vram_after_load_mb": used_load >> 20,
        "xtx_vram_after_load_mb": (used_load - (total - free0)) >> 20, "mtp": if use_spec { nd } else { 0 }, "draft": draft, "ctx": ctx, "np": np, "kv_pool": np * ctx, "ub": ub, "snapshots": nsnap,
        "snapshot_mb": (snap_mb * 10.0).round() / 10.0, "cache_ram_mb": c.cache_ram, "kv_kb_per_token": (kv_tok / 102.4).round() / 10.0,
        "kv": kv_name, "kv_ring": ring,
        "sampling": "llama.cpp chain (penalties, top_k, top_p, min_p, temperature); greedy path at temperature 0"});
    let prep = Arc::new(DensePrep { gv, chat });
    let _ = sh.chat.set(prep.clone());
    let mut e = Engine::new(&m, &h, &tk, prep, spec, dec, ub, pc, eog, sh.clone(), c.log, total - free0, used_load, total, None, false);
    e.rss_base = rss_anon_mb();
    sh.info.lock().unwrap()["rss_anon_after_load_mb"] = json!(e.rss_base);
    unsafe { signal(15, on_signal); signal(2, on_signal); }
    *sh.stats.cfg.lock().unwrap() = json!({"arch": hp.arch, "ctx": ctx, "np": np, "kv_pool": np * ctx, "ub": ub, "mtp": if use_spec { nd } else { 0 }, "kv": kv_name,
        "cache_ram_mb": c.cache_ram, "snapshots": nsnap, "anchors": e.pc.ac.on, "host_page_mb": HPAGE >> 20});
    sh.stats.loaded();
    sh.state.store(READY, Ordering::SeqCst);
    println!("xtx serve ({}): ready (ctx {ctx}, np {np}, ub {ub}, prompt cache: {nsnap} device snapshots)", <DenseModel as ServeModel>::NAME);
    if let Some((b, bs)) = batch {
        // the prefill of one slot stops the others for a chunk: 128 tokens take about 100 ms
        let chunk = if argv(a, &["--prefill-chunk"]).is_some() { c.prefill_chunk } else { 128 };
        return e.run_multi(&jrx, np, chunk, b, bs);
    }
    e.run_single(&jrx)
}

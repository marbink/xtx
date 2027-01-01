//! Qwen4's implementations of the server traits of core::serve (the thin glue between the generic engine and `Q4`): each
//! method is the inherent method of `Q4`, forwarded and inlined, so the generic engine makes the same calls as the old
//! single-file engine.
use crate::core::chat::grammar::GVocab;
use crate::core::hip::Hip;
use crate::core::serve::cache::PromptKv;
use crate::core::serve::engine::{ServeModel, ServeOpts, ServePrep, ServeSpec};
use crate::core::spec::dvocab::DraftVocab;
use crate::core::tok::tokenizer::Tokenizer;
use crate::models::qwen4::model::DHead;
use crate::models::qwen4::model::{Spec, Q4};
use crate::models::qwen4::serve::Q4PrepCtx;
use anyhow::Result;
use std::ffi::c_void;

/// The paged KV pool and its page copies, as the prompt cache of core::serve::cache sees them. Each method is the
/// inherent method of `Q4`, forwarded; inlined, so the calls are the old calls.
impl PromptKv for Q4<'_> {
    #[inline] fn paged(&self) -> bool { self.paged.is_some() }
    #[inline] fn ctx(&self) -> usize { self.ctx }
    #[inline] fn total_pages(&self) -> usize { Q4::total_pages(self) }
    #[inline] fn slot_page_counts(&self, slot: usize) -> (usize, usize) { Q4::slot_page_counts(self, slot) }
    #[inline] fn slot_reclaimable_pages(&self, slot: usize) -> usize { Q4::slot_reclaimable_pages(self, slot) }
    #[inline] fn reset_all(&self, h: &Hip) -> Result<()> { Q4::reset(self, h) }
    fn tier_line(&self, h: &Hip) -> Result<Option<String>> { self.cold_line(h) }
    fn idle_work(&self, h: &Hip) -> Result<bool> { self.tier_idle(h) }
    fn set_layout(&self, h: &Hip, slot: usize, prompt: &[i32]) -> Result<()> {
        match &self.paged { Some(pg) => pg.set_rope(h, slot, prompt, &crate::models::qwen4::vision::store::grid_of), None => Ok(()) }
    }
    #[inline] fn tiered(&self) -> bool { self.cold.is_some() }
    #[inline] fn ensure_pages(&self, h: &Hip, slot: usize, up_to_tokens: usize) -> Result<()> { Q4::ensure_pages(self, h, slot, up_to_tokens) }
    #[inline] fn available_pages(&self) -> usize { Q4::available_pages(self) }
    #[inline] fn paged_stats(&self) -> Option<crate::core::kvpool::KvPoolStats> { Q4::paged_stats(self) }
    #[inline] fn slot_pages_snapshot(&self, slot: usize) -> Vec<u32> { Q4::slot_pages_snapshot(self, slot) }
    #[inline] fn has_prefix(&self, tokens: &[i32]) -> bool { Q4::has_prefix(self, tokens) }
    #[inline] fn lookup_prefix(&self, tokens: &[i32]) -> Option<Vec<u32>> { Q4::lookup_prefix(self, tokens) }
    #[inline] fn active_prefix_pages(&self, tokens: &[i32]) -> usize { Q4::active_prefix_pages(self, tokens) }
    #[inline] fn loses_prefix(&self, tokens: &[i32], n: usize, keep: &[i32]) -> bool { Q4::loses_prefix(self, tokens, n, keep) }
    #[inline] fn register_full_pages(&self, slot: usize, tokens: &[i32]) { Q4::register_full_pages(self, slot, tokens) }
    #[inline] fn match_prefix(&self, h: &Hip, slot: usize, tokens: &[i32]) -> Result<usize> { Q4::match_prefix(self, h, slot, tokens) }
    #[inline] fn page_regions(&self, pg: u32) -> Vec<(*mut c_void, usize)> { Q4::page_regions(self, pg) }
    #[inline] fn copy_page_buf(&self, h: &Hip, pg: u32, buf: *mut c_void, save: bool) -> Result<()> { Q4::copy_page_buf(self, h, pg, buf, save) }
    #[inline] fn kv_regions_with_tail(&self, full_pages: &[u32], tail_buf: Option<*mut c_void>) -> Vec<(*mut c_void, usize)> { Q4::kv_regions_with_tail(self, full_pages, tail_buf) }
}


/// The chat side of the engine: grammar vocabulary, the tool-call token of the forced-call test hook, the token bytes.
impl ServePrep for Q4PrepCtx {
    #[inline] fn gv(&self) -> &GVocab { &self.gv }
    #[inline] fn tool_token(&self) -> i32 { self.k.tc as i32 }
    #[inline]
    fn push_text(&self, tk: &Tokenizer, special: bool, t: i32, bytes: &mut Vec<u8>) {
        if special { crate::models::qwen4::chat::q4_push(tk, &self.k, t, bytes); } else { bytes.extend(tk.token_bytes(t)); }
    }
}

/// The host view of the single-slot round driver: plain field reads and calls of `Spec`.
impl<'g> ServeSpec<Q4<'g>> for Spec {
    #[inline] fn last_nd(&self) -> usize { self.last_nd }
    #[inline] fn last_ng(&self) -> bool { self.last_ng }
    #[inline] fn begin_request(&mut self) { self.reset(); self.pol.reset_stats(); self.gather_us.clear(); }
    #[inline] fn record_response(&mut self, out: &[i32]) { if let Some(ng) = self.ng.as_mut() { ng.record_response(out); } }
    #[inline] fn ngram_stats(&self) -> Option<String> { self.ng.as_ref().map(|n| n.stats()) }
    #[inline] fn ngram_tot(&self) -> Option<[u64; 4]> { self.ng.as_ref().map(|n| n.tot) }
    #[inline] fn draft_mut(&mut self) -> Option<&mut DHead> { self.dh.as_mut() }
    #[inline] fn draft(&self) -> Option<&DHead> { self.dh.as_ref() }
    const BMAX: usize = Spec::BMAX;
    #[inline] fn max_draft(&self) -> usize { self.nd }
}

/// The device regather of the adaptive draft vocabulary: the existing `draft_head_*` methods.
impl DraftVocab for Q4<'_> {
    fn draft_prompt(&self, h: &Hip, d: Option<&mut DHead>, prompt: &[i32]) -> Result<()> { self.draft_head_prompt(h, d, prompt) }
    fn draft_set(&self, h: &Hip, d: Option<&mut DHead>, ids: &[i32]) -> Result<()> { self.draft_head_set(h, d, ids) }
    fn draft_set_base(&self, d: Option<&mut DHead>, base: Vec<u32>) { self.draft_head_set_base(d, base) }
}

impl<'g> ServeModel for Q4<'g> {
    const NAME: &'static str = "Qwen4";
    type Prep = Q4PrepCtx;
    type Spec = Spec;
    fn serve_opts() -> ServeOpts {
        let o = crate::models::qwen4::opts::opts();
        ServeOpts { last_dec: o.last_dec, admit_guard: o.admit_guard, dec_per_chunk: o.dec_per_chunk, test_max_new: o.test_max_new }
    }
    #[inline]
    fn prefill_chunk(&self, h: &Hip, hist: &[i32], toks: &[i32]) -> Result<()> { self.prefill(h, hist, toks, None, None) }
    #[inline]
    fn prefill_ahead(&self, toks: &[i32], at: usize, end: usize) { Q4::prefill_ahead(self, toks, at, end) }
    #[inline]
    fn read_tok(&self, h: &Hip) -> Result<i32> { self.read_i32(h, "tok") }
    #[inline]
    fn ingest_last_tok(&self, h: &Hip, tok: i32, pos: usize) -> Result<()> { Q4::ingest_last_tok(self, h, tok, pos) }
    #[inline]
    fn prefill_slot(&self, h: &Hip, slot: usize, pos0: usize, hist: &[i32], toks: &[i32], want_last: bool) -> Result<()> {
        self.prefill_b_slot(h, slot, pos0, hist, toks, want_last, None, None).map(|_| ())
    }
    #[inline]
    fn batch_mtp_nd() -> Option<usize> { crate::models::qwen4::model::batch_mtp_nd() }
}

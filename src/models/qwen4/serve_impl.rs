//! Qwen4's implementations of the server traits of core::serve (the thin glue between the generic engine and `Q4`): each
//! method is the inherent method of `Q4`, forwarded and inlined, so the generic engine makes the same calls as the old
//! single-file engine.
use crate::core::hip::Hip;
use crate::core::serve::cache::PromptKv;
use crate::models::qwen4::model::Q4;
use anyhow::Result;
use std::ffi::c_void;

/// The paged KV pool and its page copies, as the prompt cache of core::serve::cache sees them. Each method is the
/// inherent method of `Q4`, forwarded; inlined, so the calls are the old calls.
impl PromptKv for Q4<'_> {
    #[inline] fn paged(&self) -> bool { self.paged.is_some() }
    #[inline] fn reset_all(&self, h: &Hip) -> Result<()> { Q4::reset(self, h) }
    #[inline] fn ensure_pages(&self, h: &Hip, slot: usize, up_to_tokens: usize) -> Result<()> { Q4::ensure_pages(self, h, slot, up_to_tokens) }
    #[inline] fn available_pages(&self) -> usize { Q4::available_pages(self) }
    #[inline] fn paged_stats(&self) -> Option<crate::core::kvpool::KvPoolStats> { Q4::paged_stats(self) }
    #[inline] fn slot_pages_snapshot(&self, slot: usize) -> Vec<u32> { Q4::slot_pages_snapshot(self, slot) }
    #[inline] fn has_prefix(&self, tokens: &[i32]) -> bool { Q4::has_prefix(self, tokens) }
    #[inline] fn lookup_prefix(&self, tokens: &[i32]) -> Option<Vec<u32>> { Q4::lookup_prefix(self, tokens) }
    #[inline] fn register_full_pages(&self, slot: usize, tokens: &[i32]) { Q4::register_full_pages(self, slot, tokens) }
    #[inline] fn match_prefix(&self, h: &Hip, slot: usize, tokens: &[i32]) -> Result<usize> { Q4::match_prefix(self, h, slot, tokens) }
    #[inline] fn copy_page_buf(&self, h: &Hip, pg: u32, buf: *mut c_void, save: bool) -> Result<()> { Q4::copy_page_buf(self, h, pg, buf, save) }
    #[inline] fn kv_regions_with_tail(&self, full_pages: &[u32], tail_buf: Option<*mut c_void>) -> Vec<(*mut c_void, usize)> { Q4::kv_regions_with_tail(self, full_pages, tail_buf) }
}


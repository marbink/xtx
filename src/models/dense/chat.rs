//! The chat formats of the dense family: the type of a format entry and the list of the formats, one per model
//! (models/dense/<model>/chat.rs), plus the helpers that every format uses (the rendered prompt, today's date).
use crate::core::chat::ChatFormat;
use anyhow::{bail, Result};
use serde_json::Value;

/// the rendered prompt text (without BOS) and the generation prompt (the assistant header, plus the content of a continuation)
#[derive(Debug, Clone, PartialEq)]
pub struct Rendered { pub prompt: String, pub gen_prompt: String }

/// the chat format of one dense architecture: the server format, the prompt renderer, the default date (in the format of
/// the model's template) and the delimiter tokens in the notation of the model's output parser (ChatSetup::out)
pub struct DenseChat {
    pub arch: &'static str,
    pub fmt: &'static (dyn ChatFormat + Sync),
    pub render: fn(&Value, &str) -> Result<Rendered>,
    pub date: fn() -> String,
    pub delimiter: fn(&crate::core::tok::tokenizer::Tokenizer, i32) -> Option<char>,
    /// the token that starts each message (the head anchor of the prompt cache); None: no such token
    pub msg_start: fn(&crate::core::tok::tokenizer::Tokenizer) -> Option<i32>,
}

/// the chat formats of the dense models (one line per model)
pub static FORMATS: &[&DenseChat] = &[
    &super::llama::chat::CHAT, // @model llama32
    &super::muse::chat::CHAT, // @model muse
];

/// the chat format of a GGUF architecture
pub fn format_of(arch: &str) -> Result<&'static DenseChat> {
    match FORMATS.iter().find(|f| f.arch == arch) { Some(f) => Ok(f), None => bail!("architecture {arch}: no chat format in this build") }
}

/// today in local time in a strftime format (C locale). XTX_CHAT_DATE, when set, is returned as is (a fixed date for
/// tests: the server and `generate --chat` render the same prompt; give it in the format of the model's template)
pub fn today_fmt(fmt: &str) -> String {
    if let Ok(d) = std::env::var("XTX_CHAT_DATE") { if !d.is_empty() { return d; } }
    let fmt = std::ffi::CString::new(fmt).unwrap_or_default();
    extern "C" {
        fn time(t: *mut i64) -> i64;
        fn localtime_r(t: *const i64, tm: *mut u8) -> *mut u8;
        fn strftime(s: *mut u8, max: usize, fmt: *const u8, tm: *const u8) -> usize;
    }
    let mut tm = [0u64; 16]; // struct tm (56 bytes on glibc x86-64), 8-byte aligned
    let mut buf = [0u8; 64];
    unsafe {
        let t = time(std::ptr::null_mut());
        if localtime_r(&t, tm.as_mut_ptr() as *mut u8).is_null() { return "26 Jul 2024".into(); }
        let n = strftime(buf.as_mut_ptr(), buf.len(), fmt.as_ptr() as *const u8, tm.as_ptr() as *const u8);
        String::from_utf8_lossy(&buf[..n]).into_owned()
    }
}


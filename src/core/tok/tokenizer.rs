//! Byte-level BPE tokenizer from GGUF metadata (tokenizer.ggml.*), a port of llama.cpp's BPE path for the
//! "qwen35", "llama3" and "gpt-4o" pre-tokenizers (src/llama-vocab.cpp + src/unicode.cpp, MIT, (c) the ggml authors):
//!   1. special-token partition: control / user-defined / unknown tokens, longest text first, split every raw fragment
//!      at each occurrence (parse_special = true; no lstrip/rstrip attributes for these model families);
//!   2. pre-tokenizer (`Pre`, chosen by tokenizer.ggml.pre): unicode_regex_split_custom_qwen35 or
//!      unicode_regex_split_custom_llama3 (hand-written forms of the tokenizer.json regexes), or split_gpt4o (a hand-written
//!      form of what std::regex does with the GPT4O regex in llama.cpp);
//!   3. GPT-2 byte-to-unicode encoding of each word, BPE merges by rank (lowest rank first, ties: leftmost);
//!   4. symbol -> token id, unknown symbols fall back to single-byte tokens.
use crate::core::gguf::{Gguf, Val};
use crate::core::tok::unicode_data::{RANGES, WHITESPACE};
use anyhow::{bail, Context, Result};
use std::collections::{BinaryHeap, HashMap};

const F_NUMBER: u16 = 0x0002;
const F_LETTER: u16 = 0x0004;
const F_ACCENT: u16 = 0x0010;

#[derive(Clone, Copy, Default)]
struct Flags { bits: u16, ws: bool }
impl Flags {
    fn number(self) -> bool { self.bits & F_NUMBER != 0 }
    fn letter(self) -> bool { self.bits & F_LETTER != 0 }
    fn accent(self) -> bool { self.bits & F_ACCENT != 0 }
    fn nonzero(self) -> bool { self.bits != 0 || self.ws }
}

fn flags_of(c: u32) -> Flags {
    if c >= 0x110000 { return Flags { bits: 0x0001, ws: false }; }
    let i = RANGES.partition_point(|&(s, _)| s <= c) - 1;
    Flags { bits: RANGES[i].1, ws: WHITESPACE.binary_search(&c).is_ok() }
}

/// UTF-8 -> codepoints, invalid sequences -> U+FFFD one byte at a time (llama.cpp unicode_cpts_from_utf8)
fn cpts(s: &[u8]) -> Vec<u32> {
    let mut v = vec![]; let mut i = 0;
    while i < s.len() {
        match std::str::from_utf8(&s[i..(i + 4).min(s.len())]).or_else(|e| std::str::from_utf8(&s[i..i + e.valid_up_to()])) {
            Ok(st) if !st.is_empty() => { let c = st.chars().next().unwrap(); v.push(c as u32); i += c.len_utf8(); }
            _ => { v.push(0xFFFD); i += 1; }
        }
    }
    v
}

/// unicode_regex_split_custom_qwen35: word lengths (in codepoints) of one fragment
fn split_qwen35(c: &[u32]) -> Vec<usize> {
    let n = c.len();
    const OOR: u32 = 0xFFFF_FFFF;
    let get = |p: usize| if p < n { c[p] } else { OOR };
    let fl = |p: usize| if p < n { flags_of(c[p]) } else { Flags::default() };
    let mut out = vec![];
    let mut prev = 0usize;
    let add = |end: usize, prev: &mut usize, out: &mut Vec<usize>| -> usize { let l = end - *prev; if l > 0 { out.push(l); } *prev = end; l };
    let lower = |x: u32| if (b'A' as u32..=b'Z' as u32).contains(&x) { x + 32 } else { x };
    let mut pos = 0;
    while pos < n {
        let cpt = get(pos);
        let f = fl(pos);
        // (?i:'s|'t|'re|'ve|'m|'ll|'d)
        if cpt == '\'' as u32 && pos + 1 < n {
            let nx = lower(get(pos + 1));
            if [b's', b't', b'm', b'd'].iter().any(|&ch| nx == ch as u32) { pos += add(pos + 2, &mut prev, &mut out); continue; }
            if pos + 2 < n {
                let nn = lower(get(pos + 2));
                if (nx == 'r' as u32 && nn == 'e' as u32) || (nx == 'v' as u32 && nn == 'e' as u32) || (nx == 'l' as u32 && nn == 'l' as u32) {
                    pos += add(pos + 3, &mut prev, &mut out); continue;
                }
            }
        }
        // [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
        if !(cpt == '\r' as u32 || cpt == '\n' as u32 || f.number()) && (f.letter() || f.accent() || fl(pos + 1).accent() || fl(pos + 1).letter()) {
            pos += 1;
            while fl(pos).letter() || fl(pos).accent() { pos += 1; }
            add(pos, &mut prev, &mut out);
            continue;
        }
        // \p{N}
        if f.number() { pos += 1; add(pos, &mut prev, &mut out); continue; }
        // <space>?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
        let mut f2 = if cpt == ' ' as u32 { fl(pos + 1) } else { f };
        if !(f2.ws || f2.letter() || f2.accent() || f2.number()) && f.nonzero() {
            if cpt == ' ' as u32 { pos += 1; }
            while !(f2.ws || f2.letter() || f2.accent() || f2.number()) && f2.nonzero() { pos += 1; f2 = fl(pos); }
            let mut c2 = get(pos);
            while c2 == '\r' as u32 || c2 == '\n' as u32 { pos += 1; c2 = get(pos); }
            add(pos, &mut prev, &mut out);
            continue;
        }
        let mut nws = 0; let mut last_rn = 0;
        while fl(pos + nws).ws {
            let c2 = get(pos + nws);
            if c2 == '\r' as u32 || c2 == '\n' as u32 { last_rn = pos + nws + 1; }
            nws += 1;
        }
        // \s*[\r\n]+
        if last_rn > 0 { pos = last_rn; add(pos, &mut prev, &mut out); continue; }
        // \s+(?!\S)
        if nws > 1 && get(pos + nws) != OOR { pos += nws - 1; add(pos, &mut prev, &mut out); continue; }
        // \s+
        if nws > 0 { pos += nws; add(pos, &mut prev, &mut out); continue; }
        pos += 1;
        add(pos, &mut prev, &mut out);
    }
    out
}

/// unicode_regex_split_custom_llama3: word lengths (in codepoints) of one fragment. The regex of tokenizer.json:
/// (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
/// Against Pre::Qwen35: letter runs hold no marks (\p{M} goes to the punctuation class), digits form groups of 1 to 3.
fn split_llama3(c: &[u32]) -> Vec<usize> {
    let n = c.len();
    const OOR: u32 = 0xFFFF_FFFF;
    let get = |p: usize| if p < n { c[p] } else { OOR };
    let fl = |p: usize| if p < n { flags_of(c[p]) } else { Flags::default() };
    let mut out = vec![];
    let mut prev = 0usize;
    let add = |end: usize, prev: &mut usize, out: &mut Vec<usize>| -> usize { let l = end - *prev; if l > 0 { out.push(l); } *prev = end; l };
    // unicode_tolower: only the ASCII letters s t m d r v e l are compared, and no other codepoint lowers to one of them
    let lower = |x: u32| if (b'A' as u32..=b'Z' as u32).contains(&x) { x + 32 } else { x };
    let mut pos = 0;
    while pos < n {
        let cpt = get(pos);
        let f = fl(pos);
        // (?i:'s|'t|'re|'ve|'m|'ll|'d)
        if cpt == '\'' as u32 && pos + 1 < n {
            let nx = lower(get(pos + 1));
            if [b's', b't', b'm', b'd'].iter().any(|&ch| nx == ch as u32) { pos += add(pos + 2, &mut prev, &mut out); continue; }
            if pos + 2 < n {
                let nn = lower(get(pos + 2));
                if (nx == 'r' as u32 && nn == 'e' as u32) || (nx == 'v' as u32 && nn == 'e' as u32) || (nx == 'l' as u32 && nn == 'l' as u32) {
                    pos += add(pos + 3, &mut prev, &mut out); continue;
                }
            }
        }
        // [^\r\n\p{L}\p{N}]?\p{L}+
        if !(cpt == '\r' as u32 || cpt == '\n' as u32 || f.number()) && (f.letter() || fl(pos + 1).letter()) {
            pos += 1;
            while fl(pos).letter() { pos += 1; }
            add(pos, &mut prev, &mut out);
            continue;
        }
        // \p{N}{1,3}
        if f.number() {
            let mut ini = pos;
            while fl(pos).number() {
                pos += 1;
                if pos - ini >= 3 { add(pos, &mut prev, &mut out); ini = pos; }
            }
            add(pos, &mut prev, &mut out);
            continue;
        }
        // <space>?[^\s\p{L}\p{N}]+[\r\n]*
        let mut f2 = if cpt == ' ' as u32 { fl(pos + 1) } else { f };
        if !(f2.ws || f2.letter() || f2.number()) && f.nonzero() {
            if cpt == ' ' as u32 { pos += 1; }
            while !(f2.ws || f2.letter() || f2.number()) && f2.nonzero() { pos += 1; f2 = fl(pos); }
            let mut c2 = get(pos);
            while c2 == '\r' as u32 || c2 == '\n' as u32 { pos += 1; c2 = get(pos); }
            add(pos, &mut prev, &mut out);
            continue;
        }
        let mut nws = 0; let mut last_rn = 0;
        while fl(pos + nws).ws {
            let c2 = get(pos + nws);
            if c2 == '\r' as u32 || c2 == '\n' as u32 { last_rn = pos + nws + 1; }
            nws += 1;
        }
        // \s*[\r\n]+
        if last_rn > 0 { pos = last_rn; add(pos, &mut prev, &mut out); continue; }
        // \s+(?!\S)
        if nws > 1 && get(pos + nws) != OOR { pos += nws - 1; add(pos, &mut prev, &mut out); continue; }
        // \s+
        if nws > 0 { pos += nws; add(pos, &mut prev, &mut out); continue; }
        pos += 1;
        add(pos, &mut prev, &mut out);
    }
    out
}

/// Pre::Gpt4o: llama.cpp has no hand-written form of the LLAMA_VOCAB_PRE_TYPE_GPT4O regex. It runs this regex with
/// std::regex (ECMAScript: at each start the alternatives in order, greedy quantifiers with backtracking, the first match
/// wins) on the "collapsed" text (unicode_regex_split: every codepoint >= 128 becomes one byte per category, white space
/// becomes \v):
///   [^\r\n\p{L}\p{N}]?((?=[\p{L}\p{M}])([^a-z]))*((?=[\p{L}\p{M}])([^A-Z]))+(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])?
///  |[^\r\n\p{L}\p{N}]?((?=[\p{L}\p{M}])([^a-z]))+((?=[\p{L}\p{M}])([^A-Z]))*(?:'[sS]|...|'[dD])?
///  |\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+
/// After the collapse, [^a-z] and [^A-Z] test ASCII letters only: every letter or mark >= 128 is in both classes. For a
/// codepoint < 128, \s is the C-locale class (space, \t, \n, \v, \f, \r) and \p{L} / \p{N} are A-Z, a-z / 0-9. Every
/// codepoint starts a match of one of the alternatives, so the words cover the fragment without gaps.
fn split_gpt4o(c: &[u32]) -> Vec<usize> {
    const L: u8 = 1; const M: u8 = 2; const N: u8 = 4; const S: u8 = 8; const LO: u8 = 16; const UP: u8 = 32; const RN: u8 = 64;
    let class = |x: u32| -> u8 {
        if x < 128 {
            let b = x as u8;
            return match b {
                b'a'..=b'z' => L | LO, b'A'..=b'Z' => L | UP, b'0'..=b'9' => N,
                b'\r' | b'\n' => S | RN, b' ' | b'\t' | 0x0b | 0x0c => S, _ => 0,
            };
        }
        let f = flags_of(x);
        if f.ws { return S; }
        // unicode_regex_split collapses only single categories (a letter may also carry the case bits)
        match f.bits & 0x00ff { 0x0004 => L, 0x0010 => M, 0x0002 => N, _ => 0 }
    };
    let k: Vec<u8> = c.iter().map(|&x| class(x)).collect();
    let n = k.len();
    let is = |p: usize, m: u8| p < n && k[p] & m != 0;
    let upper = |p: usize| p < n && k[p] & (L | M) != 0 && k[p] & LO == 0;   // (?=[\p{L}\p{M}])[^a-z]
    let lower = |p: usize| p < n && k[p] & (L | M) != 0 && k[p] & UP == 0;   // (?=[\p{L}\p{M}])[^A-Z]
    let p0 = |p: usize| p < n && k[p] & (RN | L | N) == 0;                    // [^\r\n\p{L}\p{N}]
    let run = |mut p: usize, f: &dyn Fn(usize) -> bool| { let s = p; while f(p) { p += 1; } p - s };
    let lc = |p: usize| if p < n && c[p] < 128 { (c[p] as u8).to_ascii_lowercase() } else { 0 };
    let contraction = |p: usize| -> usize {
        if p >= n || c[p] != '\'' as u32 { return 0; }
        match (lc(p + 1), lc(p + 2)) {
            (b's' | b't' | b'm' | b'd', _) => 2,
            (b'r', b'e') | (b'v', b'e') | (b'l', b'l') => 3,
            _ => 0,
        }
    };
    let mut out = vec![];
    let mut pos = 0;
    while pos < n {
        let lead: &[usize] = if p0(pos) { &[1, 0] } else { &[0] };
        let mut len = 0;
        // alternative 1: P? U* L+ C?  (U* backtracks until L+ matches)
        'a1: for &d in lead {
            let j = pos + d;
            let umax = run(j, &upper);
            for u in (0..=umax).rev() {
                let lw = run(j + u, &lower);
                if lw > 0 { let e = j + u + lw; len = e + contraction(e) - pos; break 'a1; }
            }
        }
        // alternative 2: P? U+ L* C?
        if len == 0 {
            for &d in lead {
                let j = pos + d;
                let u = run(j, &upper);
                if u > 0 { let e = j + u + run(j + u, &lower); len = e + contraction(e) - pos; break; }
            }
        }
        // \p{N}{1,3}
        if len == 0 && is(pos, N) { len = run(pos, &|p| is(p, N)).min(3); }
        //  ?[^\s\p{L}\p{N}]+[\r\n/]*
        if len == 0 {
            let other = |p: usize| p < n && k[p] & (S | L | N) == 0;
            let j = if c[pos] == ' ' as u32 && other(pos + 1) { pos + 1 } else { pos };
            let o = run(j, &other);
            if o > 0 { let e = j + o; len = e + run(e, &|p| is(p, RN) || (p < n && c[p] == '/' as u32)) - pos; }
        }
        if len == 0 {
            let w = run(pos, &|p| is(p, S));
            // \s*[\r\n]+: up to the last \r or \n of the white-space run
            if let Some(r) = (0..w).rev().find(|&i| is(pos + i, RN)) { len = r + 1; }
            // \s+(?!\S): the run without its last space when a non-space follows
            else if w > 1 && pos + w < n { len = w - 1; }
            // \s+
            else if w > 0 { len = w; }
        }
        let len = len.max(1);   // not reached: every codepoint starts a match
        out.push(len);
        pos += len;
    }
    out
}

/// the pre-tokenizer (llama.cpp LLAMA_VOCAB_PRE_TYPE_*) of a tokenizer.ggml.pre value
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Pre { Qwen35, Llama3, Gpt4o }
/// the tokenizer.ggml.pre values this build knows: (value, pre-tokenizer, ignore_merges, add_bos default), as llama.cpp's
/// vocabulary loader. ignore_merges: a pre-token that is itself a vocabulary entry is emitted as is (llm_tokenizer_bpe_session).
pub const PRE_NAMES: &[(&str, Pre, bool, bool)] = &[
    ("qwen35", Pre::Qwen35, false, false),
    ("qwen4", Pre::Qwen35, true, false),
    ("llama3", Pre::Llama3, true, true),
    ("llama-v3", Pre::Llama3, true, true),
    ("llama-bpe", Pre::Llama3, true, true),
    ("inkling2", Pre::Gpt4o, true, false),
];
/// tokenizer.ggml.pre -> (pre-tokenizer, ignore_merges, add_bos default)
pub fn pre_of(name: Option<&str>) -> Result<(Pre, bool, bool)> {
    match PRE_NAMES.iter().find(|e| Some(e.0) == name) {
        Some(e) => Ok((e.1, e.2, e.3)),
        None => bail!("pre-tokenizer {name:?} not supported (supported: {})", PRE_NAMES.iter().map(|e| e.0).collect::<Vec<_>>().join(", ")),
    }
}

/// GPT-2 bytes_to_unicode
fn byte_map() -> [char; 256] {
    let mut m = ['\0'; 256];
    let mut n = 0u32;
    for b in 0..256u32 {
        let printable = (0x21..=0x7E).contains(&b) || (0xA1..=0xAC).contains(&b) || (0xAE..=0xFF).contains(&b);
        m[b as usize] = if printable { char::from_u32(b).unwrap() } else { let c = char::from_u32(256 + n).unwrap(); n += 1; c };
    }
    m
}

pub struct Tokenizer {
    pub tokens: Vec<String>,
    pub types: Vec<i32>,
    tok_id: HashMap<String, i32>,
    ranks: HashMap<(String, String), i32>,
    special: Vec<i32>,            // special token ids, longest text first
    bmap: [char; 256],
    unmap: HashMap<char, u8>,
    pub eos: i32,
    /// BOS id (tokenizer.ggml.bos_token_id) and whether a prompt starts with it (tokenizer.ggml.add_bos_token, else the
    /// default of the pre-tokenizer). `encode` never adds it: the chat format of the model does.
    pub bos: Option<i32>,
    pub add_bos: bool,
    pub pre: Pre,
    ignore_merges: bool,
}

impl Tokenizer {
    pub fn from_gguf(g: &Gguf) -> Result<Self> {
        if g.get_s("tokenizer.ggml.model") != Some("gpt2") { bail!("tokenizer model {:?} not supported (gpt2/BPE only)", g.get_s("tokenizer.ggml.model")); }
        let (pre, ignore_merges, add_bos_default) = pre_of(g.get_s("tokenizer.ggml.pre"))?;
        let arr = |k: &str| match g.kv.get(k) { Some(Val::Arr(v)) => Ok(v), _ => bail!("missing {k}") };
        let tokens: Vec<String> = arr("tokenizer.ggml.tokens")?.iter().map(|v| if let Val::S(s) = v { s.clone() } else { String::new() }).collect();
        let types: Vec<i32> = arr("tokenizer.ggml.token_type")?.iter().map(|v| match v { Val::I(x) => *x as i32, Val::U(x) => *x as i32, _ => 1 }).collect();
        let mut ranks = HashMap::new();
        for (i, v) in arr("tokenizer.ggml.merges")?.iter().enumerate() {
            if let Val::S(s) = v { let (a, b) = s.split_once(' ').context("bad merge")?; ranks.insert((a.to_string(), b.to_string()), i as i32); }
        }
        let tok_id: HashMap<String, i32> = tokens.iter().enumerate().map(|(i, t)| (t.clone(), i as i32)).collect();
        // CONTROL (3), USER_DEFINED (4), UNKNOWN (2); llama.cpp also forces <|im_end|>/<|endoftext|> to control
        let mut special: Vec<i32> = (0..tokens.len() as i32)
            .filter(|&i| matches!(types[i as usize], 2..=4) || tokens[i as usize] == "<|im_end|>" || tokens[i as usize] == "<|endoftext|>").collect();
        special.sort_by(|&a, &b| tokens[b as usize].len().cmp(&tokens[a as usize].len()));
        let bmap = byte_map();
        let unmap = bmap.iter().enumerate().map(|(b, &c)| (c, b as u8)).collect();
        let eos = g.get_u("tokenizer.ggml.eos_token_id").unwrap_or(0) as i32;
        let bos = g.get_u("tokenizer.ggml.bos_token_id").map(|b| b as i32);
        let add_bos = match g.kv.get("tokenizer.ggml.add_bos_token") { Some(Val::B(b)) => *b, _ => add_bos_default } && bos.is_some();
        Ok(Self { tokens, types, tok_id, ranks, special, bmap, unmap, eos, bos, add_bos, pre, ignore_merges })
    }

    pub fn n_vocab(&self) -> usize { self.tokens.len() }
    pub fn is_special(&self, id: i32) -> bool { matches!(self.types.get(id as usize), Some(2..=4)) }

    /// text -> ids (never a BOS, see `add_bos`). parse_special: recognise special token texts.
    pub fn encode(&self, text: &str, parse_special: bool) -> Vec<i32> {
        // fragments: Ok(raw text) | Err(special id)
        let mut frags: Vec<std::result::Result<&str, i32>> = vec![Ok(text)];
        if parse_special {
            for &sid in &self.special {
                let st = self.tokens[sid as usize].as_str();
                if st.is_empty() { continue; }
                let mut nf = Vec::with_capacity(frags.len());
                for f in frags {
                    match f {
                        Ok(mut s) => {
                            while let Some(i) = s.find(st) {
                                if i > 0 { nf.push(Ok(&s[..i])); }
                                nf.push(Err(sid));
                                s = &s[i + st.len()..];
                            }
                            if !s.is_empty() { nf.push(Ok(s)); }
                        }
                        e => nf.push(e),
                    }
                }
                frags = nf;
            }
        }
        let mut out = vec![];
        for f in frags {
            match f { Err(id) => out.push(id), Ok(s) => self.bpe_fragment(s, &mut out) }
        }
        out
    }

    /// a prompt as llama.cpp tokenizes it with add_special: the BOS when the vocabulary adds one, then the text (special
    /// token texts recognised)
    pub fn encode_prompt(&self, text: &str) -> Vec<i32> {
        let mut v: Vec<i32> = self.bos.filter(|_| self.add_bos).into_iter().collect();
        v.extend(self.encode(text, true));
        v
    }

    /// word lengths (in codepoints) of one raw fragment
    fn split(&self, c: &[u32]) -> Vec<usize> {
        match self.pre { Pre::Qwen35 => split_qwen35(c), Pre::Llama3 => split_llama3(c), Pre::Gpt4o => split_gpt4o(c) }
    }

    fn bpe_fragment(&self, text: &str, out: &mut Vec<i32>) {
        let c = cpts(text.as_bytes());
        let mut start = 0;
        let words = self.split(&c);
        for len in words {
            let word: String = c[start..start + len].iter().map(|&x| char::from_u32(x).unwrap_or('\u{FFFD}')).collect();
            start += len;
            let enc: String = word.bytes().map(|b| self.bmap[b as usize]).collect();
            if self.ignore_merges { if let Some(&id) = self.tok_id.get(&enc) { out.push(id); continue; } }
            self.bpe_word(&enc, out);
        }
    }

    /// the pre-tokens of a raw fragment (Tier 0 tests of the splitters)
    #[cfg(test)]
    pub(crate) fn pre_split(&self, text: &str) -> Vec<String> {
        let c = cpts(text.as_bytes());
        let words = self.split(&c);
        let mut start = 0;
        words.iter().map(|&l| { let w: String = c[start..start + l].iter().map(|&x| char::from_u32(x).unwrap_or('\u{FFFD}')).collect(); start += l; w }).collect()
    }

    fn bpe_word(&self, word: &str, out: &mut Vec<i32>) {
        // symbols: (start byte, len) in a linked list; queue of (rank, left) with stale-entry check, like llama.cpp
        let chars: Vec<(usize, usize)> = word.char_indices().map(|(i, ch)| (i, ch.len_utf8())).collect();
        let n = chars.len();
        let mut sym: Vec<(usize, usize, i64, i64)> = chars.iter().enumerate().map(|(k, &(s, l))| (s, l, k as i64 - 1, if k + 1 == n { -1 } else { k as i64 + 1 })).collect();
        #[derive(PartialEq, Eq)]
        struct Bg { rank: i32, left: usize, right: usize, text: String }
        impl Ord for Bg { fn cmp(&self, o: &Self) -> std::cmp::Ordering { o.rank.cmp(&self.rank).then(o.left.cmp(&self.left)) } }
        impl PartialOrd for Bg { fn partial_cmp(&self, o: &Self) -> Option<std::cmp::Ordering> { Some(self.cmp(o)) } }
        let mut q = BinaryHeap::new();
        let push = |l: i64, r: i64, sym: &Vec<(usize, usize, i64, i64)>, q: &mut BinaryHeap<Bg>| {
            if l < 0 || r < 0 { return; }
            let (a, b) = (&sym[l as usize], &sym[r as usize]);
            let (ta, tb) = (&word[a.0..a.0 + a.1], &word[b.0..b.0 + b.1]);
            if let Some(&rank) = self.ranks.get(&(ta.to_string(), tb.to_string())) {
                q.push(Bg { rank, left: l as usize, right: r as usize, text: format!("{ta}{tb}") });
            }
        };
        for i in 1..n { push(i as i64 - 1, i as i64, &sym, &mut q); }
        while let Some(bg) = q.pop() {
            let (l, r) = (bg.left, bg.right);
            if sym[l].1 == 0 || sym[r].1 == 0 { continue; }
            let cur = format!("{}{}", &word[sym[l].0..sym[l].0 + sym[l].1], &word[sym[r].0..sym[r].0 + sym[r].1]);
            if cur != bg.text { continue; }
            sym[l].1 += sym[r].1;
            sym[r].1 = 0;
            sym[l].3 = sym[r].3;
            if sym[r].3 >= 0 { let nx = sym[r].3 as usize; sym[nx].2 = l as i64; }
            let (pl, nl) = (sym[l].2, sym[l].3);
            push(pl, l as i64, &sym, &mut q);
            push(l as i64, nl, &sym, &mut q);
        }
        for s in sym.iter().filter(|s| s.1 > 0) {
            let t = &word[s.0..s.0 + s.1];
            match self.tok_id.get(t) {
                Some(&id) => out.push(id),
                None => for ch in t.chars() { if let Some(&id) = self.tok_id.get(&ch.to_string()) { out.push(id); } },
            }
        }
    }

    /// raw bytes of one token (special tokens: their text)
    pub fn token_bytes(&self, id: i32) -> Vec<u8> {
        let t = &self.tokens[id as usize];
        if self.types.get(id as usize) == Some(&5) { return vec![]; } // UNUSED: llama.cpp renders nothing
        if self.is_special(id) { return t.as_bytes().to_vec(); }
        t.chars().map(|c| self.unmap.get(&c).copied().unwrap_or(b'?')).collect()
    }
    pub fn decode(&self, ids: &[i32]) -> String {
        String::from_utf8_lossy(&ids.iter().flat_map(|&i| self.token_bytes(i)).collect::<Vec<u8>>()).into_owned()
    }
    pub fn id(&self, text: &str) -> Option<i32> { self.tok_id.get(text).copied() }
    /// end-of-generation tokens as llama.cpp's vocab loader finds them (eos + the known end-of-turn / FIM texts)
    pub fn eog_ids(&self) -> Vec<i32> {
        let mut v = vec![self.eos];
        for s in ["<|eot_id|>", "<|im_end|>", "<|end|>", "<end_of_turn>", "<|endoftext|>", "<EOT>", "_<EOT>", "<\u{ff5c}end\u{2581}of\u{2581}sentence\u{ff5c}>",
                  "<|fim_pad|>", "<|repo_name|>", "<|file_sep|>", "<end_of_utterance>", "<|return|>", "<|call|>", "<|end_of_text|>", "<|eom_id|>", "<|eot|>"] {
            if let Some(i) = self.id(s) { if !v.contains(&i) { v.push(i); } }
        }
        v
    }
    /// token pieces as the llama.cpp grammar sampler sees them (special tokens rendered as their text)
    pub fn pieces(&self) -> Vec<Vec<u8>> { (0..self.tokens.len() as i32).map(|i| self.token_bytes(i)).collect() }
}

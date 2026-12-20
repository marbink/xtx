//! Tier 0: tokenizer (tokenizer.rs).
//!   - synthetic byte-level BPE vocabulary (no model): round trips, merge ranks, special tokens, pre-tokenizer splits,
//!     the "qwen4" ignore_merges rule;
//!   - real Qwen4 vocabulary (model-gated: skipped without the GGUF): token ids equal llama.cpp upstream's on the texts
//!     of tests/ref/tokenizer_cases.json (tools/gen_text_fixtures.py), decode(encode(text)) == text.
use super::util::{model_path, repo, GgufWriter, TempDir, KV};
use crate::core::gguf::Gguf;
use crate::core::tok::tokenizer::Tokenizer;
use std::sync::OnceLock;

/// GPT-2 bytes_to_unicode (independent copy for the synthetic vocabulary)
fn byte_char(b: u8) -> char {
    let printable = |c: u32| (0x21..=0x7E).contains(&c) || (0xA1..=0xAC).contains(&c) || (0xAE..=0xFF).contains(&c);
    if printable(b as u32) { return char::from_u32(b as u32).unwrap(); }
    let n = (0..b as u32).filter(|&c| !printable(c)).count() as u32;
    char::from_u32(256 + n).unwrap()
}
fn enc(s: &str) -> String { s.bytes().map(byte_char).collect() }

/// 256 byte tokens, then merged tokens, then specials; merges in rank order
fn synth(pre: &str) -> Tokenizer {
    let mut toks: Vec<String> = (0..=255u8).map(|b| byte_char(b).to_string()).collect();
    let mut types = vec![1i32; 256];
    let merges: Vec<(&str, &str)> = vec![("h", "e"), ("l", "l"), ("he", "ll"), ("hell", "o"), ("Ġ", "w"), ("Ġw", "o"), ("r", "l"), ("Ġwo", "rl"), ("Ġworl", "d"),
                                         ("e", "l"), ("Ġ", "Ġ")];
    for (a, b) in &merges { let t = format!("{a}{b}"); if !toks.contains(&t) { toks.push(t); types.push(1); } }
    toks.push(enc("xyz")); types.push(1);              // a vocabulary word without merges (qwen4 ignore_merges)
    for s in ["<|im_start|>", "<|im_end|>", "<think>"] { toks.push(s.into()); types.push(3); }
    toks.push("<unused>".into()); types.push(5);
    let d = TempDir::new("tok");
    GgufWriter::new().kv("tokenizer.ggml.model", KV::Str("gpt2".into())).kv("tokenizer.ggml.pre", KV::Str(pre.into()))
        .kv("tokenizer.ggml.tokens", KV::ArrStr(toks)).kv("tokenizer.ggml.token_type", KV::ArrI32(types))
        .kv("tokenizer.ggml.merges", KV::ArrStr(merges.iter().map(|(a, b)| format!("{a} {b}")).collect()))
        .kv("tokenizer.ggml.eos_token_id", KV::U32(0)).write(&d.path("t.gguf"));
    Tokenizer::from_gguf(&Gguf::open(&d.s("t.gguf")).unwrap()).unwrap()
}

#[test]
fn synthetic_roundtrip_and_merges() {
    for pre in ["qwen35", "qwen4"] {
        let t = synth(pre);
        let texts = ["hello world", "hello", "", " ", "a\r\nb\n\n", "héllo wörld ñ 日本 😀", "12345 6.7", "it's they'll WE'RE", "  two  spaces\t\ttab",
                     "<|im_start|>user\nhello<|im_end|>", "\u{0}\u{1}\u{7f}", "xyz xyzxyz"];
        for s in texts {
            let ids = t.encode(s, true);
            assert_eq!(t.decode(&ids), s, "{pre}: round trip of {s:?} via {ids:?}");
            assert!(ids.iter().all(|&i| (i as usize) < t.n_vocab()));
        }
        // merges by rank: "hello" is one token, " world" one token
        let hello = t.id("hello").unwrap();
        assert_eq!(t.encode("hello", false), vec![hello]);
        assert_eq!(t.encode("hello world", false), vec![hello, t.id(&enc(" world")).unwrap()]);
        // partial merges: "hel" -> "he" + "l" ("he" rank 0 beats "el" rank 9)
        assert_eq!(t.encode("hel", false), vec![t.id("he").unwrap(), t.id("l").unwrap()]);
        // digits are split one by one (\p{N}), contractions are their own pre-token
        assert_eq!(t.encode("2026", false).len(), 4);
        assert_eq!(t.encode("it's", false), vec![t.id("i").unwrap(), t.id("t").unwrap(), t.id("'").unwrap(), t.id("s").unwrap()]);
        // special tokens: parsed only with parse_special, rendered as their text
        let im = t.id("<|im_start|>").unwrap();
        assert_eq!(t.encode("<|im_start|>", true), vec![im]);
        assert!(t.encode("<|im_start|>", false).len() > 1);
        assert!(t.is_special(im));
        assert_eq!(t.token_bytes(im), b"<|im_start|>");
        assert_eq!(t.token_bytes(t.id("<unused>").unwrap()), Vec::<u8>::new());
        // invalid UTF-8 split across tokens decodes lossily, never panics
        assert_eq!(t.decode(&[t.id(&byte_char(0xe6).to_string()).unwrap()]), "\u{FFFD}");
        // eog list holds eos and <|im_end|>
        assert!(t.eog_ids().contains(&t.id("<|im_end|>").unwrap()));
    }
    // ignore_merges: "xyz" has no merge path; qwen4 emits the vocabulary word, qwen35 the bytes
    assert_eq!(synth("qwen4").encode("xyz", false).len(), 1);
    assert_eq!(synth("qwen35").encode("xyz", false).len(), 3);
}

#[test]
fn rejects_unsupported_tokenizers() {
    let d = TempDir::new("tok-bad");
    GgufWriter::new().kv("tokenizer.ggml.model", KV::Str("llama".into())).write(&d.path("a.gguf"));
    assert!(Tokenizer::from_gguf(&Gguf::open(&d.s("a.gguf")).unwrap()).is_err());
    GgufWriter::new().kv("tokenizer.ggml.model", KV::Str("gpt2".into())).kv("tokenizer.ggml.pre", KV::Str("llama3".into())).write(&d.path("b.gguf"));
    assert!(Tokenizer::from_gguf(&Gguf::open(&d.s("b.gguf")).unwrap()).is_err());
}

/// the synthetic qwen4-style tokenizer, built once (server JSON tests)
pub fn synth_static() -> &'static Tokenizer {
    static T: OnceLock<Tokenizer> = OnceLock::new();
    T.get_or_init(|| synth("qwen4"))
}

/// the real Qwen4 tokenizer (model-gated)
pub fn real() -> Option<&'static Tokenizer> {
    static T: OnceLock<Option<Tokenizer>> = OnceLock::new();
    T.get_or_init(|| model_path().map(|p| Tokenizer::from_gguf(&Gguf::open(&p).unwrap()).unwrap())).as_ref()
}

#[test]
fn real_vocab_matches_llama_cpp_ids() {
    let Some(t) = real() else { return };
    let f: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(repo("tests/ref/tokenizer_cases.json")).unwrap()).unwrap();
    let mut bad = vec![];
    for c in f["cases"].as_array().unwrap() {
        let text = c["text"].as_str().unwrap();
        let want: Vec<i32> = c["ids"].as_array().unwrap().iter().map(|x| x.as_i64().unwrap() as i32).collect();
        let got = t.encode(text, true);
        if got != want { bad.push(format!("{text:?}: xtx {got:?} llama.cpp {want:?}")); }
        assert_eq!(t.decode(&got), text, "round trip {text:?}");
    }
    assert!(bad.is_empty(), "{} of {} texts differ:\n{}", bad.len(), f["cases"].as_array().unwrap().len(), bad.join("\n"));
}

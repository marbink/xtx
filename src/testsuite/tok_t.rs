//! Tier 0: tokenizer (tokenizer.rs).
//!   - synthetic byte-level BPE vocabulary (no model): round trips, merge ranks, special tokens, pre-tokenizer splits,
//!     the "qwen4" ignore_merges rule;
//!   - real Qwen4 vocabulary (model-gated: skipped without the GGUF): token ids equal llama.cpp upstream's on the texts
//!     of tests/ref/tokenizer_cases.json (tools/gen_text_fixtures.py), decode(encode(text)) == text;
//!   - the llama3 pre-tokenizer ("llama-bpe"): splitter rules on the synthetic vocabulary; the real Llama-3.2-1B vocabulary
//!     (model-gated, $XTX_DENSE_MODEL) against tests/ref/llama32_tokenizer_cases.json (tools/gen_dense_fixtures.py);
//!     the GPT4O splitter ("inkling2") and the Muse-Glimmer vocabulary (model-gated, $XTX_MUSE_MODEL) against
//!     tests/ref/muse_tokenizer_cases.json (tools/gen_muse_fixtures.py).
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
fn synth(pre: &str) -> Tokenizer { synth_kv(pre, vec![]) }
fn synth_kv(pre: &str, extra: Vec<(&str, KV)>) -> Tokenizer {
    let mut toks: Vec<String> = (0..=255u8).map(|b| byte_char(b).to_string()).collect();
    let mut types = vec![1i32; 256];
    let merges: Vec<(&str, &str)> = vec![("h", "e"), ("l", "l"), ("he", "ll"), ("hell", "o"), ("Ġ", "w"), ("Ġw", "o"), ("r", "l"), ("Ġwo", "rl"), ("Ġworl", "d"),
                                         ("e", "l"), ("Ġ", "Ġ")];
    for (a, b) in &merges { let t = format!("{a}{b}"); if !toks.contains(&t) { toks.push(t); types.push(1); } }
    toks.push(enc("xyz")); types.push(1);              // a vocabulary word without merges (qwen4 ignore_merges)
    for s in ["<|im_start|>", "<|im_end|>", "<think>"] { toks.push(s.into()); types.push(3); }
    toks.push("<unused>".into()); types.push(5);
    let d = TempDir::new("tok");
    let w = GgufWriter::new().kv("tokenizer.ggml.model", KV::Str("gpt2".into())).kv("tokenizer.ggml.pre", KV::Str(pre.into()))
        .kv("tokenizer.ggml.tokens", KV::ArrStr(toks)).kv("tokenizer.ggml.token_type", KV::ArrI32(types))
        .kv("tokenizer.ggml.merges", KV::ArrStr(merges.iter().map(|(a, b)| format!("{a} {b}")).collect()))
        .kv("tokenizer.ggml.eos_token_id", KV::U32(0));
    let w = extra.into_iter().fold(w, |w, (k, v)| w.kv(k, v));
    w.write(&d.path("t.gguf"));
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
    GgufWriter::new().kv("tokenizer.ggml.model", KV::Str("gpt2".into())).kv("tokenizer.ggml.pre", KV::Str("unknown-pre".into())).write(&d.path("b.gguf"));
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

#[test]
fn llama3_pre_tokenizer_rules() {
    let q = synth("qwen35");
    let l = synth("llama-bpe");
    let sp = |t: &Tokenizer, s: &str| t.pre_split(s);
    // digits: groups of 1 to 3 (llama3), one by one (qwen35)
    assert_eq!(sp(&l, "12345 abc"), ["123", "45", " abc"]);
    assert_eq!(sp(&l, "1234567"), ["123", "456", "7"]);
    assert_eq!(sp(&q, "12345"), ["1", "2", "3", "4", "5"]);
    // marks: outside the letter runs (llama3), inside them (qwen35)
    assert_eq!(sp(&l, "e\u{301}x"), ["e", "\u{301}x"]);
    assert_eq!(sp(&q, "e\u{301}x"), ["e\u{301}x"]);
    // case-insensitive contractions, punctuation with a leading space and trailing newlines, whitespace before a word
    assert_eq!(sp(&l, "x'S x'LL"), ["x", "'S", " x", "'LL"]);
    assert_eq!(sp(&l, "a ?!..\n\nb"), ["a", " ?!..\n\n", "b"]);
    assert_eq!(sp(&l, "a   b"), ["a", "  ", " b"]);
    assert_eq!(sp(&l, "\r\n\r\n  \n\t x"), ["\r\n\r\n  \n", "\t", " x"]);
    // the splitter changes the words only: round trips hold for every text
    for s in ["12345 6.7 1e10", "e\u{301} caf\u{e9} \u{928}\u{92e}\u{938}\u{94d}\u{924}\u{947}", "it's THEY'LL", "  two  spaces\t\ttab ", ""] {
        assert_eq!(l.decode(&l.encode(s, true)), s);
        assert_eq!(sp(&l, s).concat(), s);
    }
    // ignore_merges and add_bos follow llama.cpp: llama3 names ignore merges and add a BOS when the GGUF has a BOS id
    assert_eq!(l.encode("xyz", false).len(), 1);
    assert!(!l.add_bos && l.bos.is_none(), "no BOS id: no BOS");
    let lb = synth_kv("llama-bpe", vec![("tokenizer.ggml.bos_token_id", KV::U32(256))]);
    assert!(lb.add_bos && lb.bos == Some(256));
    assert_eq!(lb.encode_prompt("hello"), [256, lb.id("hello").unwrap()]);
    assert_eq!(l.encode_prompt("hello"), l.encode("hello", true));
    let lo = synth_kv("llama-bpe", vec![("tokenizer.ggml.bos_token_id", KV::U32(256)), ("tokenizer.ggml.add_bos_token", KV::Bool(false))]);
    assert!(!lo.add_bos);
    let qb = synth_kv("qwen4", vec![("tokenizer.ggml.bos_token_id", KV::U32(256))]);
    assert!(!qb.add_bos, "qwen pre-tokenizers do not add a BOS");
    for name in ["llama3", "llama-v3"] { assert_eq!(synth(name).pre, l.pre); }
}

#[test]
fn gpt4o_pre_tokenizer_rules() {
    // tokenizer.ggml.pre "inkling2" (Muse-Glimmer): llama.cpp's GPT4O regex as std::regex runs it on the collapsed text
    let t = synth("inkling2");
    let sp = |s: &str| t.pre_split(s);
    // case runs: upper* lower+ first, then upper+ lower*; a leading space or punctuation joins the word
    assert_eq!(sp("HELLOworld helloWorld"), ["HELLOworld", " hello", "World"]);
    assert_eq!(sp("ABC DEF"), ["ABC", " DEF"]);
    // after the collapse every letter or mark >= U+0080 is in both case classes
    assert_eq!(sp("\u{c9}COLE\u{e9}cole"), ["\u{c9}COLE\u{e9}cole"]);
    // contractions after a case run, digits in groups of 1 to 3
    assert_eq!(sp("DON'T don't"), ["DON'T", " don't"]);
    assert_eq!(sp("1234567"), ["123", "456", "7"]);
    // punctuation runs take [\r\n/]* after them; one punctuation codepoint can lead a word
    assert_eq!(sp("a/b//c\n/"), ["a", "/b", "//", "c", "\n", "/"]);
    assert_eq!(sp("!?/\n\n/x"), ["!?/\n\n/", "x"]);
    // marks stay in the letter runs; a leading mark leads the word
    assert_eq!(sp("e\u{301}x \u{301}x"), ["e\u{301}x", " \u{301}x"]);
    // white space: the run before a word without its last space, a run at the end, NBSP as a leading codepoint
    assert_eq!(sp("a   b"), ["a", "  ", " b"]);
    assert_eq!(sp("\t\t"), ["\t\t"]);
    assert_eq!(sp("trailing   "), ["trailing", "   "]);
    assert_eq!(sp("x\u{a0}y"), ["x", "\u{a0}y"]);
    assert_eq!(sp("\r\n\r\n  \n\t x"), ["\r\n\r\n  \n", "\t", " x"]);
    // the splitter changes the words only
    for s in ["12345 6.7 1e10", "e\u{301} caf\u{e9} \u{65e5}\u{672c} \u{1F600}", "it's THEY'LL", "  two  spaces\t\ttab ", "", "\u{0}\u{1c}\u{85}"] {
        assert_eq!(t.decode(&t.encode(s, true)), s);
        assert_eq!(sp(s).concat(), s);
    }
    // ignore_merges as llama.cpp upstream; no BOS by default (the GGUF of the model sets one)
    assert_eq!(t.encode("xyz", false).len(), 1);
    assert!(!t.add_bos);
    let tb = synth_kv("inkling2", vec![("tokenizer.ggml.bos_token_id", KV::U32(256)), ("tokenizer.ggml.add_bos_token", KV::Bool(true))]);
    assert!(tb.add_bos && tb.encode_prompt("hello") == [256, tb.id("hello").unwrap()]);
}

/// the GGUF of the dense validation model (Llama-3.2-1B-Instruct Q8_0) used by the model-gated tests: $XTX_DENSE_MODEL or
/// the dev container default; None (test skipped with a note) when absent
pub fn dense_model_path() -> Option<String> {
    let p = std::env::var("XTX_DENSE_MODEL").unwrap_or_else(|_| "/models/bartowski/Llama-3.2-1B-Instruct-GGUF/Llama-3.2-1B-Instruct-Q8_0.gguf".into());
    if std::path::Path::new(&p).exists() { Some(p) } else { eprintln!("SKIPPED (model-gated): {p} not found (set XTX_DENSE_MODEL)"); None }
}

/// the real Llama-3.2-1B tokenizer (model-gated)
pub fn real_dense() -> Option<&'static Tokenizer> {
    static T: OnceLock<Option<Tokenizer>> = OnceLock::new();
    T.get_or_init(|| dense_model_path().map(|p| Tokenizer::from_gguf(&Gguf::open(&p).unwrap()).unwrap())).as_ref()
}

#[test]
fn real_llama32_vocab_matches_llama_cpp_ids() {
    let Some(t) = real_dense() else { return };
    let f: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(repo("tests/ref/llama32_tokenizer_cases.json")).unwrap()).unwrap();
    assert_eq!(t.bos, Some(f["bos"].as_i64().unwrap() as i32));
    assert_eq!(t.eos, f["eos"].as_i64().unwrap() as i32);
    assert!(t.add_bos);
    let mut eog = t.eog_ids(); eog.sort();
    let want: Vec<i32> = f["eog_ids"].as_array().unwrap().iter().map(|x| x.as_i64().unwrap() as i32).collect();
    assert_eq!(eog, want, "end-of-generation ids");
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

/// the GGUF of Muse-Glimmer-1.5-30B used by the model-gated tests: $XTX_MUSE_MODEL or the dev container default; None
/// (test skipped with a note) when absent. The tests read only the header (metadata and tensor directory).
pub fn muse_model_path() -> Option<String> {
    let p = std::env::var("XTX_MUSE_MODEL").unwrap_or_else(|_| "/models/unsloth/Muse-Glimmer-1.5-30B-GGUF/Muse-Glimmer-1.5-30B-UD-IQ3_XXS.gguf".into());
    if std::path::Path::new(&p).exists() { Some(p) } else { eprintln!("SKIPPED (model-gated): {p} not found (set XTX_MUSE_MODEL)"); None }
}

/// the real Muse-Glimmer tokenizer (model-gated)
pub fn real_muse() -> Option<&'static Tokenizer> {
    static T: OnceLock<Option<Tokenizer>> = OnceLock::new();
    T.get_or_init(|| muse_model_path().map(|p| Tokenizer::from_gguf(&Gguf::open(&p).unwrap()).unwrap())).as_ref()
}

#[test]
fn real_muse_vocab_matches_llama_cpp_ids() {
    let Some(t) = real_muse() else { return };
    let f: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(repo("tests/ref/muse_tokenizer_cases.json")).unwrap()).unwrap();
    assert_eq!(t.bos, Some(f["bos"].as_i64().unwrap() as i32));
    assert_eq!(t.eos, f["eos"].as_i64().unwrap() as i32);
    assert!(t.add_bos);
    let mut eog = t.eog_ids(); eog.sort();
    let want: Vec<i32> = f["eog_ids"].as_array().unwrap().iter().map(|x| x.as_i64().unwrap() as i32).collect();
    assert_eq!(eog, want, "end-of-generation ids (<|end_of_text|>, <|eot|>; not <|eom|>)");
    assert!(t.id("<|eom|>").is_some() && !eog.contains(&t.id("<|eom|>").unwrap()));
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

#[test]
fn real_qwen4_eog_has_no_llama_tokens() {
    // "<|eom_id|>" (Llama 3) and "<|eot|>" (Muse-Glimmer) joined the end-of-generation texts: the Qwen4 vocabulary has no
    // such token, so its list is unchanged
    let Some(t) = real() else { return };
    assert!(t.id("<|eom_id|>").is_none() && t.id("<|eot_id|>").is_none() && t.id("<|eot|>").is_none());
    assert!(!t.add_bos);
}

#[test]
fn completion_prompt_bos_follows_the_vocabulary() {
    // llama-server add_special: one BOS before a leading string when the vocabulary adds one (Llama 3), none for Qwen4
    use crate::core::serve::http::prompt_of_tk;
    use serde_json::json;
    if let Some(t) = real_dense() {
        let p = prompt_of_tk(t, &json!({"prompt": "Hello"})).unwrap();
        assert_eq!(p[0], 128000);
        assert_eq!(&p[1..], &t.encode("Hello", true)[..]);
        assert_eq!(prompt_of_tk(t, &json!({"prompt": ["Hello", 13]})).unwrap()[0], 128000);
        assert_eq!(prompt_of_tk(t, &json!({"prompt": [9906, 13]})).unwrap(), vec![9906, 13]);
    }
    if let Some(t) = real() {
        assert_eq!(prompt_of_tk(t, &json!({"prompt": "Hello"})).unwrap(), t.encode("Hello", true));
    }
}

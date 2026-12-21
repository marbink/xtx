//! Tests of Llama 3 (GGUF arch `llama`, validation model Llama-3.2-1B-Instruct Q8_0; manifests/llama32.manifest). Tier 0:
//! hyper-parameters, the tensor map check and the weight plan on synthetic `llama` files (no model); the model
//! description (hyper-parameters, RoPE factor kind, layout lines and hash of the weight plan) against
//! tests/ref/llama32/model.json (model-gated, $XTX_DENSE_MODEL; rewritten only with XTX_REGEN_REF=1); the engine layout;
//! the registry entry; the real vocabulary against tests/ref/llama32/tokenizer_cases.json (tools/llama32/gen_fixtures.py);
//! the rope_freqs tensor; the chat format (chat_t).
mod chat_t;

use super::dense::{engine_layout_hash, open, F32, Q8_0};
use super::rope_t::{close, FACTORS_500K_D64, SCALE_F32};
use super::util::{repo, GgufWriter, TempDir, KV};
use crate::core::gguf::Gguf;
use crate::core::rope::llama3_freq_factors;
use crate::core::tok::tokenizer::Tokenizer;
use crate::models::dense::hparams::Hp;
use crate::models::dense::weights::{layout_hash, plan, ALIGN};
use serde_json::{json, Value};
use std::sync::OnceLock;

const IQ2_XXS: u32 = 16; // a matrix type without kernels

/// the GGUF of the dense validation model (Llama-3.2-1B-Instruct Q8_0) used by the model-gated tests: $XTX_DENSE_MODEL or
/// the dev container default; None (test skipped with a note) when absent
pub fn model_path() -> Option<String> {
    let p = std::env::var("XTX_DENSE_MODEL").unwrap_or_else(|_| "/models/bartowski/Llama-3.2-1B-Instruct-GGUF/Llama-3.2-1B-Instruct-Q8_0.gguf".into());
    if std::path::Path::new(&p).exists() { Some(p) } else { eprintln!("SKIPPED (model-gated): {p} not found (set XTX_DENSE_MODEL)"); None }
}

/// the real Llama-3.2-1B tokenizer (model-gated)
pub fn real() -> Option<&'static Tokenizer> {
    static T: OnceLock<Option<Tokenizer>> = OnceLock::new();
    T.get_or_init(|| model_path().map(|p| Tokenizer::from_gguf(&Gguf::open(&p).unwrap()).unwrap())).as_ref()
}

#[test]
fn real_llama32_vocab_matches_llama_cpp_ids() {
    let Some(t) = real() else { return };
    let f: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(repo("tests/ref/llama32/tokenizer_cases.json")).unwrap()).unwrap();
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

/// a small llama GGUF: 2 layers, 64 dims, 4 heads (head dim 16), 2 KV heads, ffn 128, vocab 96; zero tensor data
fn synth(edit: impl Fn(GgufWriter) -> GgufWriter, skip: &str, type_of: impl Fn(&str) -> Option<u32>) -> GgufWriter {
    let (e, ff, v, kv) = (64u64, 128u64, 96u64, 32u64);
    let mut w = GgufWriter::new()
        .kv("general.architecture", KV::Str("llama".into()))
        .kv("llama.block_count", KV::U32(2)).kv("llama.embedding_length", KV::U32(64)).kv("llama.feed_forward_length", KV::U32(128))
        .kv("llama.attention.head_count", KV::U32(4)).kv("llama.attention.head_count_kv", KV::U32(2))
        .kv("llama.attention.layer_norm_rms_epsilon", KV::F32(1e-5)).kv("llama.context_length", KV::U32(4096))
        .kv("llama.rope.freq_base", KV::F32(500000.0)).kv("llama.vocab_size", KV::U32(96));
    w = edit(w);
    let add = |w: GgufWriter, n: &str, d: &[u64], ty: u32| {
        if n == skip { return w; }
        let ty = type_of(n).unwrap_or(ty);
        let elems: u64 = d.iter().product();
        let bytes = match ty { 0 => elems * 4, 8 => elems / 32 * 34, 16 => elems / 256 * 66, 13 => elems / 256 * 176, _ => unreachable!() };
        w.tensor(n, d, ty, vec![0u8; bytes as usize])
    };
    w = add(w, "token_embd.weight", &[e, v], Q8_0);
    w = add(w, "output_norm.weight", &[e], F32);
    for i in 0..2 {
        w = add(w, &format!("blk.{i}.attn_norm.weight"), &[e], F32);
        w = add(w, &format!("blk.{i}.attn_q.weight"), &[e, e], Q8_0);
        w = add(w, &format!("blk.{i}.attn_k.weight"), &[e, kv], Q8_0);
        w = add(w, &format!("blk.{i}.attn_v.weight"), &[e, kv], Q8_0);
        w = add(w, &format!("blk.{i}.attn_output.weight"), &[e, e], Q8_0);
        w = add(w, &format!("blk.{i}.ffn_norm.weight"), &[e], F32);
        w = add(w, &format!("blk.{i}.ffn_gate.weight"), &[e, ff], Q8_0);
        w = add(w, &format!("blk.{i}.ffn_up.weight"), &[e, ff], Q8_0);
        w = add(w, &format!("blk.{i}.ffn_down.weight"), &[ff, e], Q8_0);
    }
    w
}
#[test]
fn llama32_hparams_check_and_plan_on_a_synthetic_file() {
    let d = TempDir::new("dense");
    let g = open(synth(|w| w, "", |_| None), &d);
    let hp = Hp::from_gguf(&g).unwrap();
    assert_eq!((hp.n_layer, hp.n_embd, hp.n_ff, hp.n_head, hp.head_dim, hp.head_dim_v, hp.n_rot), (2, 64, 128, 4, 16, 16, 16));
    assert_eq!((hp.n_head_kv(), hp.n_vocab, hp.n_ctx_train, hp.tied), (Some(2), 96, 4096, true));
    assert!(hp.rope_factors.is_none() && hp.rope_kind() == "none" && hp.layers.iter().all(|l| l.window.is_none()));
    assert!(hp.check(&g).is_empty(), "{:?}", hp.check(&g));
    let p = plan(&g, &hp).unwrap();
    let labels: Vec<&str> = p.blocks.iter().map(|b| b.label.as_str()).collect();
    assert_eq!(labels, ["layer_0", "layer_1", "head", "token_embd"]);
    for b in &p.blocks {
        for c in &b.copies { assert_eq!(c.dst % ALIGN, 0); assert_eq!(c.len as u64, g.tensors[c.tensor].n_bytes()); }
        for w in b.copies.windows(2) { assert!(w[0].dst + w[0].len <= w[1].dst); }
        assert_eq!(b.bytes, b.copies.last().map(|c| c.dst + c.len).unwrap());
    }
    // 9 copies and 7 matrices per layer; the tied LM head is the token_embd copy (no second copy)
    assert_eq!((p.blocks[0].copies.len(), p.blocks[0].mats.len()), (9, 7));
    let roles: Vec<&str> = p.blocks[0].mats.iter().map(|m| m.role).collect();
    assert_eq!(roles, ["q", "k", "v", "o", "gate", "up", "down"]);
    let te = &p.blocks[3];
    assert_eq!(te.copies.len(), 1);
    assert_eq!(te.mats.iter().map(|m| (m.role, m.off, m.k, m.rows)).collect::<Vec<_>>(), [("token_embd", 0, 64, 96), ("lm_head", 0, 64, 96)]);
    // the k matrix of layer 0: Q8_0, row length 64, 32 rows, after attn_norm (256 bytes) and q (64 x 64 Q8_0 = 4352 bytes)
    let k = &p.blocks[0].mats[1];
    assert_eq!((k.off, k.k, k.rows), (256 + 4352usize.div_ceil(ALIGN) * ALIGN, 64, 32));
    // the layout lines are deterministic and name every tensor once
    let lines = p.lines(&g);
    assert_eq!(lines.iter().filter(|l| l.starts_with("C ")).count(), g.tensors.len());
    assert_eq!(layout_hash(&lines), layout_hash(&plan(&g, &hp).unwrap().lines(&g)));
    // an untied head: output.weight gets its own copy in the head block
    let g2 = open(synth(|w| w, "", |_| None).tensor("output.weight", &[64, 96], Q8_0, vec![0; 64 * 96 / 32 * 34]), &TempDir::new("dense2"));
    let hp2 = Hp::from_gguf(&g2).unwrap();
    assert!(!hp2.tied && hp2.check(&g2).is_empty());
    let p2 = plan(&g2, &hp2).unwrap();
    assert_eq!(p2.blocks[2].mats.iter().map(|m| m.role).collect::<Vec<_>>(), ["lm_head"]);
    assert_eq!(p2.blocks[3].mats.len(), 1);
}

#[test]
fn llama32_rejects_bad_files() {
    let check = |w: GgufWriter| { let d = TempDir::new("dense-bad"); let g = open(w, &d); Hp::from_gguf(&g).map(|hp| hp.check(&g)) };
    // a missing tensor, a matrix type without GEMV kernels, a norm that is not F32
    let r = check(synth(|w| w, "blk.1.attn_k.weight", |_| None)).unwrap();
    assert_eq!(r, ["missing blk.1.attn_k.weight"]);
    let r = check(synth(|w| w, "", |n| (n == "blk.0.ffn_down.weight").then_some(IQ2_XXS))).unwrap();
    assert!(r.len() == 1 && r[0].contains("blk.0.ffn_down.weight: type IQ2XXS"), "{r:?}");
    let r = check(synth(|w| w, "", |n| (n == "output_norm.weight").then_some(Q8_0)));
    assert!(r.is_err() || !r.unwrap().is_empty());
    // an unexpected tensor
    let r = check(synth(|w| w, "", |_| None).tensor("blk.0.extra.weight", &[64], F32, vec![0; 256])).unwrap();
    assert_eq!(r, ["unexpected blk.0.extra.weight"]);
    // hyper-parameters: KV heads that do not divide the query heads, another architecture, rope factors of a bad length
    assert!(check(synth(|w| w.kv("llama.attention.head_count_kv", KV::U32(3)), "", |_| None)).is_err());
    let other = synth(|w| w, "", |_| None);
    let other = GgufWriter { kv: other.kv.into_iter().map(|(k, v)| if k == "general.architecture" { (k, KV::Str("qwen4exp".into())) } else { (k, v) }).collect(), ..other };
    assert!(check(other).is_err());
    assert!(check(synth(|w| w, "", |_| None).tensor("rope_freqs.weight", &[5], F32, vec![0; 20])).is_err());
    // per-layer KV heads (an array): accepted, the shapes follow per layer
    let w = synth(|w| w, "", |_| None);
    let w = GgufWriter { kv: w.kv.into_iter().map(|(k, v)| if k == "llama.attention.head_count_kv" { (k, KV::ArrU32(vec![2, 2])) } else { (k, v) }).collect(), ..w };
    assert_eq!(check(w).unwrap(), Vec::<String>::new());
}

const FIXTURE: &str = "tests/ref/llama32/model.json";

fn describe(g: &Gguf) -> Value {
    let hp = Hp::from_gguf(g).unwrap();
    let p = plan(g, &hp).unwrap();
    let lines = p.lines(g);
    json!({"note": "Llama-3.2-1B-Instruct-Q8_0.gguf: the dense hyper-parameters, tensor map check and weight plan xtx derives; regenerate with XTX_REGEN_REF=1 cargo test llama32_model_description",
           "arch": hp.arch, "n_layer": hp.n_layer, "n_embd": hp.n_embd, "n_ff": hp.n_ff, "n_head": hp.n_head, "n_head_kv": hp.n_head_kv(),
           "head_dim": hp.head_dim, "head_dim_v": hp.head_dim_v, "n_rot": hp.n_rot, "rope_base": hp.rope_base, "rope_kind": hp.rope_kind(),
           "rope_factors": hp.rope_factors, "eps": hp.eps, "n_vocab": hp.n_vocab, "n_ctx_train": hp.n_ctx_train, "tied": hp.tied,
           "check": hp.check(g), "total_bytes": p.total_bytes(), "layout_hash": format!("{:016x}", layout_hash(&lines)), "layout": lines})
}

#[test]
fn llama32_model_description() {
    let Some(path) = model_path() else { return };
    let got = describe(&Gguf::open(&path).unwrap());
    if std::env::var("XTX_REGEN_REF").is_ok() {
        std::fs::write(repo(FIXTURE), serde_json::to_string_pretty(&got).unwrap() + "\n").unwrap();
        eprintln!("wrote {FIXTURE}");
        return;
    }
    let want: Value = serde_json::from_str(&std::fs::read_to_string(repo(FIXTURE)).expect("tests/ref/llama32/model.json (XTX_REGEN_REF=1 with the model)")).unwrap();
    for k in want.as_object().unwrap().keys() { assert_eq!(got[k], want[k], "model description field {k}"); }
    assert_eq!(got["check"], json!([]));
    assert_eq!(got["rope_kind"], json!("llama3 (factor 32)"));
}

/// the engine layout equals the plan: tied and untied head (synthetic), and Llama 3.2 1B (hash e198ce1fd37219c4, model-gated)
#[test]
fn llama32_engine_layout_equals_plan() {
    engine_layout_hash(&open(synth(|w| w, "", |_| None), &TempDir::new("dense-bind")));
    engine_layout_hash(&open(synth(|w| w, "", |_| None).tensor("output.weight", &[64, 96], Q8_0, vec![0; 64 * 96 / 32 * 34]), &TempDir::new("dense-bind2")));
    let Some(path) = model_path() else { return };
    assert_eq!(engine_layout_hash(&Gguf::open(&path).unwrap()), "e198ce1fd37219c4");
}

#[test]
fn llama32_registry_entry() {
    let e = crate::core::engine::lookup(crate::models::REGISTRY, "llama").unwrap();
    assert_eq!(e.family, "dense");
    assert!(e.commands.iter().any(|c| c.0 == "dense-check"));
}

/// a llama file keeps window None and RoPE on every layer even with window keys (llama.cpp's llama graph has no window)
#[test]
fn llama32_ignores_window_keys() {
    let d = TempDir::new("llama-win");
    let g = open(synth(|w| w.kv("llama.attention.sliding_window", KV::U32(8)), "", |_| None), &d);
    let l = Hp::from_gguf(&g).unwrap();
    assert!(l.layers.iter().all(|x| x.window.is_none() && x.rope) && l.variant == crate::models::dense::hparams::Variant::Plain);
}

/// llama-server add_special: one BOS before a leading string when the vocabulary adds one (Llama 3)
#[test]
fn llama32_completion_prompt_bos() {
    use crate::core::serve::http::prompt_of_tk;
    use serde_json::json;
    if let Some(t) = real() {
        let p = prompt_of_tk(t, &json!({"prompt": "Hello"})).unwrap();
        assert_eq!(p[0], 128000);
        assert_eq!(&p[1..], &t.encode("Hello", true)[..]);
        assert_eq!(prompt_of_tk(t, &json!({"prompt": ["Hello", 13]})).unwrap()[0], 128000);
        assert_eq!(prompt_of_tk(t, &json!({"prompt": [9906, 13]})).unwrap(), vec![9906, 13]);
    }
}

#[test]
fn llama32_rope_factors_of_the_real_gguf() {
    let Some(p) = model_path() else { return };
    let g = crate::core::gguf::Gguf::open(&p).unwrap();
    let t = g.tensor("rope_freqs.weight").unwrap();
    let want: Vec<f32> = g.bytes(t).chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
    close(&want, &FACTORS_500K_D64).unwrap();
    close(&llama3_freq_factors(g.get_f("llama.rope.freq_base").unwrap() as f32, 64, &SCALE_F32), &want).unwrap();
}


//! Tier 0: the dense family (models/dense): hyper-parameters, the tensor map check and the weight plan on synthetic GGUF
//! files (no model), and the model description of Llama-3.2-1B-Instruct (hyper-parameters, RoPE factor kind, layout lines
//! and hash of the weight plan) against tests/ref/llama32_model.json (model-gated, $XTX_DENSE_MODEL; rewritten only with
//! XTX_REGEN_REF=1), and the engine layout of models::dense::model (fake addresses) against the plan.
use super::tok_t::dense_model_path;
use super::util::{repo, GgufWriter, TempDir, KV};
use crate::core::gguf::Gguf;
use crate::models::dense::hparams::Hp;
use crate::models::dense::weights::{layout_hash, plan, ALIGN};
use serde_json::{json, Value};

const Q8_0: u32 = 8;
const F32: u32 = 0;
const Q5_K: u32 = 13;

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
        let bytes = match ty { 0 => elems * 4, 8 => elems / 32 * 34, 13 => elems / 256 * 176, _ => unreachable!() };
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
fn open(w: GgufWriter, d: &TempDir) -> Gguf { w.write(&d.path("m.gguf")); Gguf::open(&d.s("m.gguf")).unwrap() }

#[test]
fn dense_hparams_check_and_plan_on_a_synthetic_file() {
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
fn dense_rejects_bad_files() {
    let check = |w: GgufWriter| { let d = TempDir::new("dense-bad"); let g = open(w, &d); Hp::from_gguf(&g).map(|hp| hp.check(&g)) };
    // a missing tensor, a matrix type without GEMV kernels, a norm that is not F32
    let r = check(synth(|w| w, "blk.1.attn_k.weight", |_| None)).unwrap();
    assert_eq!(r, ["missing blk.1.attn_k.weight"]);
    let r = check(synth(|w| w, "", |n| (n == "blk.0.ffn_down.weight").then_some(Q5_K))).unwrap();
    assert!(r.len() == 1 && r[0].contains("blk.0.ffn_down.weight: type Q5K"), "{r:?}");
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

const FIXTURE: &str = "tests/ref/llama32_model.json";

fn describe(g: &Gguf) -> Value {
    let hp = Hp::from_gguf(g).unwrap();
    let p = plan(g, &hp).unwrap();
    let lines = p.lines(g);
    json!({"note": "Llama-3.2-1B-Instruct-Q8_0.gguf: the dense hyper-parameters, tensor map check and weight plan xtx derives; regenerate with XTX_REGEN_REF=1 cargo test dense_model_description",
           "arch": hp.arch, "n_layer": hp.n_layer, "n_embd": hp.n_embd, "n_ff": hp.n_ff, "n_head": hp.n_head, "n_head_kv": hp.n_head_kv(),
           "head_dim": hp.head_dim, "head_dim_v": hp.head_dim_v, "n_rot": hp.n_rot, "rope_base": hp.rope_base, "rope_kind": hp.rope_kind(),
           "rope_factors": hp.rope_factors, "eps": hp.eps, "n_vocab": hp.n_vocab, "n_ctx_train": hp.n_ctx_train, "tied": hp.tied,
           "check": hp.check(g), "total_bytes": p.total_bytes(), "layout_hash": format!("{:016x}", layout_hash(&lines)), "layout": lines})
}

#[test]
fn dense_model_description() {
    let Some(path) = dense_model_path() else { return };
    let got = describe(&Gguf::open(&path).unwrap());
    if std::env::var("XTX_REGEN_REF").is_ok() {
        std::fs::write(repo(FIXTURE), serde_json::to_string_pretty(&got).unwrap() + "\n").unwrap();
        eprintln!("wrote {FIXTURE}");
        return;
    }
    let want: Value = serde_json::from_str(&std::fs::read_to_string(repo(FIXTURE)).expect("tests/ref/llama32_model.json (XTX_REGEN_REF=1 with the model)")).unwrap();
    for k in want.as_object().unwrap().keys() { assert_eq!(got[k], want[k], "model description field {k}"); }
    assert_eq!(got["check"], json!([]));
    assert_eq!(got["rope_kind"], json!("llama3 (factor 32)"));
}

#[test]
fn registry_finds_the_dense_entry() {
    let e = crate::core::engine::lookup(crate::models::REGISTRY, "llama").unwrap();
    assert_eq!(e.family, "dense");
    assert!(crate::core::engine::find_command(crate::models::REGISTRY, "dense-check", None).unwrap().is_some());
    assert_eq!(crate::core::engine::lookup(crate::models::REGISTRY, "qwen4exp").unwrap().family, "qwen4");
}

/// the engine layout (models::dense::model::Bind, the addresses of the forward pass) made with fake block addresses
/// equals the plan lines: tied and untied head (synthetic), and Llama 3.2 1B (hash e198ce1fd37219c4, model-gated)
#[test]
fn dense_engine_layout_equals_plan() {
    use crate::models::dense::model::Bind;
    let same = |g: &Gguf| -> String {
        let hp = Hp::from_gguf(g).unwrap();
        let p = plan(g, &hp).unwrap();
        let bases: Vec<usize> = (0..p.blocks.len()).map(|i| (i + 1) << 40).collect();
        let w = Bind::new(g, &hp, &p, &bases).unwrap();
        assert_eq!(w.lines(g, &hp).unwrap(), p.lines(g));
        assert_eq!(w.layers.len(), hp.n_layer);
        format!("{:016x}", layout_hash(&p.lines(g)))
    };
    same(&open(synth(|w| w, "", |_| None), &TempDir::new("dense-bind")));
    same(&open(synth(|w| w, "", |_| None).tensor("output.weight", &[64, 96], Q8_0, vec![0; 64 * 96 / 32 * 34]), &TempDir::new("dense-bind2")));
    let Some(path) = dense_model_path() else { return };
    assert_eq!(same(&Gguf::open(&path).unwrap()), "e198ce1fd37219c4");
}

/// C4: the KV format default of the dense model is f16 / f16 (no option needed); a quantised type is refused
#[test]
fn dense_kv_format_default() {
    use crate::models::dense::model::kv_check;
    let a = |v: &[&str]| -> Vec<String> { v.iter().map(|s| s.to_string()).collect() };
    assert!(kv_check(&a(&["xtx", "generate", "m.gguf"])).is_ok());
    assert!(kv_check(&a(&["xtx", "generate", "m.gguf", "--kv-type", "f16"])).is_ok());
    assert!(kv_check(&a(&["xtx", "generate", "m.gguf", "-ctk", "f16", "-ctv", "f16", "--kv-rot", "on"])).is_ok());
    for bad in [&["-ctv", "q8_0"][..], &["--kv-type", "q8_0"], &["-ctk", "q8_0"], &["-ctv", "q4_0"]] {
        let mut v = a(&["xtx", "generate", "m.gguf"]);
        v.extend(a(bad));
        let e = kv_check(&v).unwrap_err().to_string();
        assert!(e.contains("not supported"), "{bad:?}: {e}");
    }
}

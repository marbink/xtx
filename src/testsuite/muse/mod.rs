//! Tests of Muse-Glimmer (GGUF arch `muse-glimmer`; manifests/muse.manifest). Tier 0: the hyper-parameter variant, the
//! window pattern, the tensor map and the weight plan on synthetic files; the model description against
//! tests/ref/muse/model.json (model-gated, $XTX_MUSE_MODEL, header only; rewritten only with XTX_REGEN_REF=1); the engine
//! layout; the registry entry; the memory estimate; the real vocabulary against tests/ref/muse/tokenizer_cases.json
//! (tools/muse/gen_fixtures.py); the chat format (chat_t). Tier 1: the Muse kernels (gpu_t).
mod chat_t;
mod gpu_t;

use super::dense::{engine_layout_hash, open, F32, Q8_0};
use super::util::{repo, GgufWriter, TempDir, KV};
use crate::core::gguf::Gguf;
use crate::core::tok::tokenizer::Tokenizer;
use crate::models::dense::hparams::Hp;
use crate::models::dense::weights::{layout_hash, plan, ALIGN};
use serde_json::{json, Value};
use std::sync::OnceLock;

/// the GGUF of Muse-Glimmer-1.5-30B used by the model-gated tests: $XTX_MUSE_MODEL or the dev container default; None
/// (test skipped with a note) when absent. The tests read only the header (metadata and tensor directory).
pub fn model_path() -> Option<String> {
    let p = std::env::var("XTX_MUSE_MODEL").unwrap_or_else(|_| "/models/unsloth/Muse-Glimmer-1.5-30B-GGUF/Muse-Glimmer-1.5-30B-UD-IQ3_XXS.gguf".into());
    if std::path::Path::new(&p).exists() { Some(p) } else { eprintln!("SKIPPED (model-gated): {p} not found (set XTX_MUSE_MODEL)"); None }
}

/// the real Muse-Glimmer tokenizer (model-gated)
pub fn real() -> Option<&'static Tokenizer> {
    static T: OnceLock<Option<Tokenizer>> = OnceLock::new();
    T.get_or_init(|| model_path().map(|p| Tokenizer::from_gguf(&Gguf::open(&p).unwrap()).unwrap())).as_ref()
}

#[test]
fn real_muse_vocab_matches_llama_cpp_ids() {
    let Some(t) = real() else { return };
    let f: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(repo("tests/ref/muse/tokenizer_cases.json")).unwrap()).unwrap();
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

/// a small muse-glimmer GGUF: 4 layers (3 window, 1 global), 64 dims, 4 heads (head dim 16), 1 KV head, ffn 128, vocab
/// 96, window 8; zero tensor data; every shape stored with 4 dims. `edit` changes the metadata, `skip` drops a tensor, `type_of` changes a tensor type.
fn synth_muse(edit: impl Fn(GgufWriter) -> GgufWriter, skip: &str, type_of: impl Fn(&str) -> Option<u32>) -> GgufWriter {
    let (e, ff, v, kv, hd) = (64u64, 128u64, 96u64, 16u64, 16u64);
    let a = |k: &str| format!("muse-glimmer.{k}");
    let mut w = GgufWriter::new()
        .kv("general.architecture", KV::Str("muse-glimmer".into()))
        .kv(&a("block_count"), KV::U32(4)).kv(&a("embedding_length"), KV::U32(64)).kv(&a("feed_forward_length"), KV::U32(128))
        .kv(&a("attention.head_count"), KV::U32(4)).kv(&a("attention.head_count_kv"), KV::U32(1))
        .kv(&a("attention.key_length"), KV::U32(16)).kv(&a("attention.value_length"), KV::U32(16))
        .kv(&a("attention.layer_norm_rms_epsilon"), KV::F32(1e-5)).kv(&a("context_length"), KV::U32(4096))
        .kv(&a("rope.freq_base"), KV::F32(500000.0)).kv(&a("vocab_size"), KV::U32(96))
        .kv(&a("attention.sliding_window"), KV::U32(8)).kv(&a("logit_scale"), KV::F32(0.25)).kv(&a("final_logit_softcapping"), KV::F32(20.0));
    w = edit(w);
    let add = |w: GgufWriter, n: &str, d: &[u64], ty: u32| {
        if n == skip { return w; }
        let ty = type_of(n).unwrap_or(ty);
        let elems: u64 = d.iter().product();
        let bytes = match ty { 0 => elems * 4, 8 => elems / 32 * 34, 16 => elems / 256 * 66, 13 => elems / 256 * 176, _ => unreachable!() };
        // 4 dims for every tensor, as the writer of the real file (trailing 1s)
        let d4: Vec<u64> = (0..4).map(|i| d.get(i).copied().unwrap_or(1)).collect();
        w.tensor(n, &d4, ty, vec![0u8; bytes as usize])
    };
    w = add(w, "output.weight", &[e, v], Q8_0);
    w = add(w, "output_norm.weight", &[e], F32);
    w = add(w, "token_embd.weight", &[e, v], Q8_0);
    for i in 0..4 {
        // the GGUF order of the real file (alphabetical per layer); the plan has its own order
        for (n, d, ty) in [("attn_gate", vec![e, 4 * hd], Q8_0), ("attn_k", vec![e, kv], Q8_0), ("attn_k_norm", vec![hd], F32),
                           ("attn_norm", vec![e], F32), ("attn_output", vec![4 * hd, e], Q8_0), ("attn_q", vec![e, 4 * hd], Q8_0),
                           ("attn_q_norm", vec![hd], F32), ("attn_v", vec![e, kv], Q8_0), ("ffn_down", vec![ff, e], Q8_0),
                           ("ffn_gate", vec![e, ff], Q8_0), ("ffn_norm", vec![e], F32), ("ffn_up", vec![e, ff], Q8_0),
                           ("post_attention_norm", vec![e], F32), ("post_ffw_norm", vec![e], F32)] {
            w = add(w, &format!("blk.{i}.{n}.weight"), &d, ty);
        }
    }
    w
}

#[test]
fn muse_hparams_check_and_plan_on_a_synthetic_file() {
    use crate::models::dense::hparams::Variant;
    use crate::models::dense::muse::hparams::MUSE_POST_NORM_EPS;
    let g = open(synth_muse(|w| w, "", |_| None), &TempDir::new("muse"));
    let hp = Hp::from_gguf(&g).unwrap();
    assert_eq!((hp.n_layer, hp.n_embd, hp.n_ff, hp.n_head, hp.head_dim, hp.n_head_kv(), hp.n_vocab, hp.tied), (4, 64, 128, 4, 16, Some(1), 96, false));
    // default pattern (no sliding_window_pattern key): 3 window layers with RoPE, then 1 global layer without RoPE
    assert_eq!(hp.layers.iter().map(|l| (l.window, l.rope)).collect::<Vec<_>>(), [(Some(8), true), (Some(8), true), (Some(8), true), (None, false)]);
    let Variant::Muse(m) = &hp.variant else { panic!("variant {:?}", hp.variant) };
    assert_eq!((m.logit_scale, m.softcap, m.post_norm_eps), (0.25, Some(20.0), MUSE_POST_NORM_EPS));
    assert!(hp.check(&g).is_empty(), "{:?}", hp.check(&g));
    let p = plan(&g, &hp).unwrap();
    let labels: Vec<&str> = p.blocks.iter().map(|b| b.label.as_str()).collect();
    assert_eq!(labels, ["layer_0", "layer_1", "layer_2", "layer_3", "head", "token_embd"]);
    // per layer: 14 copies in the order of the forward pass, 8 matrices
    let names: Vec<String> = p.blocks[1].copies.iter().map(|c| g.tensors[c.tensor].name.trim_start_matches("blk.1.").trim_end_matches(".weight").to_string()).collect();
    assert_eq!(names, ["attn_norm", "attn_q", "attn_k", "attn_v", "attn_q_norm", "attn_k_norm", "attn_gate", "attn_output", "post_attention_norm",
                       "ffn_norm", "ffn_gate", "ffn_up", "ffn_down", "post_ffw_norm"]);
    assert_eq!(p.blocks[1].mats.iter().map(|m| m.role).collect::<Vec<_>>(), ["q", "k", "v", "attn_gate", "o", "gate", "up", "down"]);
    assert_eq!(p.blocks[1].mats.iter().map(|m| (m.k, m.rows)).collect::<Vec<_>>(), [(64, 64), (64, 16), (64, 16), (64, 64), (64, 64), (64, 128), (64, 128), (128, 64)]);
    for b in &p.blocks { for c in &b.copies { assert_eq!(c.dst % ALIGN, 0); } }
    // untied: the LM head is output.weight in the head block, token_embd is only the embedding table
    assert_eq!(p.blocks[4].mats.iter().map(|m| m.role).collect::<Vec<_>>(), ["lm_head"]);
    assert_eq!(p.blocks[5].mats.iter().map(|m| m.role).collect::<Vec<_>>(), ["token_embd"]);
    assert_eq!(p.lines(&g).iter().filter(|l| l.starts_with("C ")).count(), g.tensors.len());
    // the forward pass is refused for this attention shape (head dim 16, group 4: no kernel instantiation), with no GPU
    assert!(crate::models::dense::model::DenseModel::supported(&g, &hp).unwrap_err().to_string().contains("attention shape"), "{:?}",
            crate::models::dense::model::DenseModel::supported(&g, &hp));
}

#[test]
fn muse_window_pattern_and_bad_files() {
    let hp_of = |w: GgufWriter| { let d = TempDir::new("muse-bad"); let g = open(w, &d); Hp::from_gguf(&g).map(|hp| (hp.check(&g), hp)) };
    let pat = |hp: &Hp| hp.layers.iter().map(|l| l.window.is_some()).collect::<Vec<_>>();
    // an explicit per-layer pattern (bool array) and a period (integer, llama.cpp set_swa_pattern)
    let (_, hp) = hp_of(synth_muse(|w| w.kv("muse-glimmer.attention.sliding_window_pattern", KV::ArrBool(vec![true, false, true, false])), "", |_| None)).unwrap();
    assert_eq!(pat(&hp), [true, false, true, false]);
    assert!(hp.layers.iter().all(|l| l.rope == l.window.is_some()));
    let (_, hp) = hp_of(synth_muse(|w| w.kv("muse-glimmer.attention.sliding_window_pattern", KV::U32(2)), "", |_| None)).unwrap();
    assert_eq!(pat(&hp), [true, false, true, false]);
    assert!(hp_of(synth_muse(|w| w.kv("muse-glimmer.attention.sliding_window_pattern", KV::ArrBool(vec![true, false])), "", |_| None)).is_err());
    // no soft cap when the key is 0; a missing logit scale or window is an error; a second RoPE base is refused
    let (_, hp) = hp_of(synth_muse(|w| { let mut w = w; w.kv.retain(|(k, _)| !k.ends_with("final_logit_softcapping")); w.kv("muse-glimmer.final_logit_softcapping", KV::F32(0.0)) }, "", |_| None)).unwrap();
    assert_eq!(hp.muse_hp().unwrap().softcap, None);
    for key in ["logit_scale", "attention.sliding_window"] {
        assert!(hp_of(synth_muse(|w| { let mut w = w; w.kv.retain(|(k, _)| !k.ends_with(key)); w }, "", |_| None)).is_err(), "{key}");
    }
    assert!(hp_of(synth_muse(|w| w.kv("muse-glimmer.rope.freq_base_swa", KV::F32(10000.0)), "", |_| None)).is_err());
    // the tensor map: a missing gate or post norm, a matrix in a type without GEMV kernels, a tied file (no output.weight)
    assert_eq!(hp_of(synth_muse(|w| w, "blk.2.attn_gate.weight", |_| None)).unwrap().0, ["missing blk.2.attn_gate.weight"]);
    assert_eq!(hp_of(synth_muse(|w| w, "blk.0.post_ffw_norm.weight", |_| None)).unwrap().0, ["missing blk.0.post_ffw_norm.weight"]);
    let r = hp_of(synth_muse(|w| w, "", |n| (n == "blk.3.attn_q.weight").then_some(F32))).unwrap().0;
    assert!(r.len() == 1 && r[0].contains("blk.3.attn_q.weight: type F32 not supported"), "{r:?}");
    assert_eq!(hp_of(synth_muse(|w| w, "output.weight", |_| None)).unwrap().0, ["missing output.weight"]);
}

const MUSE_FIXTURE: &str = "tests/ref/muse/model.json";

fn describe_muse(g: &Gguf) -> Value {
    let hp = Hp::from_gguf(g).unwrap();
    let m = hp.muse_hp().unwrap();
    let p = plan(g, &hp).unwrap();
    let lines = p.lines(g);
    let mut types = std::collections::BTreeMap::new();
    for t in &g.tensors { *types.entry(format!("{:?}", t.qtype)).or_insert(0usize) += 1; }
    json!({"note": "Muse-Glimmer-1.5-30B-UD-IQ3_XXS.gguf: the dense hyper-parameters (muse-glimmer variant), tensor map check and weight plan xtx derives; regenerate with XTX_REGEN_REF=1 cargo test muse_model_description",
           "arch": hp.arch, "n_layer": hp.n_layer, "n_embd": hp.n_embd, "n_ff": hp.n_ff, "n_head": hp.n_head, "n_head_kv": hp.n_head_kv(),
           "head_dim": hp.head_dim, "head_dim_v": hp.head_dim_v, "n_rot": hp.n_rot, "rope_base": hp.rope_base, "eps": hp.eps,
           "n_vocab": hp.n_vocab, "n_ctx_train": hp.n_ctx_train, "tied": hp.tied,
           "window": hp.layers.iter().map(|l| l.window.unwrap_or(0)).collect::<Vec<_>>(), "rope": hp.layers.iter().map(|l| l.rope).collect::<Vec<_>>(),
           "logit_scale": m.logit_scale, "softcap": m.softcap, "post_norm_eps": m.post_norm_eps, "tensor_types": types,
           "check": hp.check(g), "total_bytes": p.total_bytes(), "layout_hash": format!("{:016x}", layout_hash(&lines)), "layout": lines})
}

/// Muse-Glimmer-1.5-30B (model-gated, header only): hyper-parameters, the tensor map check and the layout of the weight
/// plan against tests/ref/muse_model.json
#[test]
fn muse_model_description() {
    let Some(path) = model_path() else { return };
    let got = describe_muse(&Gguf::open(&path).unwrap());
    if std::env::var("XTX_REGEN_REF").is_ok() {
        std::fs::write(repo(MUSE_FIXTURE), serde_json::to_string_pretty(&got).unwrap() + "\n").unwrap();
        eprintln!("wrote {MUSE_FIXTURE}");
        return;
    }
    let want: Value = serde_json::from_str(&std::fs::read_to_string(repo(MUSE_FIXTURE)).expect("tests/ref/muse/model.json (XTX_REGEN_REF=1 with the model)")).unwrap();
    for k in want.as_object().unwrap().keys() { assert_eq!(got[k], want[k], "model description field {k}"); }
    // facts of the GGUF header (docs/models/muse-glimmer.md 11.1), independent of the fixture
    assert_eq!((got["n_layer"].as_u64(), got["n_embd"].as_u64(), got["n_ff"].as_u64(), got["n_vocab"].as_u64()), (Some(52), Some(6656), Some(19968), Some(202048)));
    let w = got["window"].as_array().unwrap();
    assert_eq!(w.iter().filter(|x| x.as_u64() == Some(2048)).count(), 39);
    assert!(w.iter().enumerate().all(|(i, x)| (x.as_u64() == Some(0)) == (i % 4 == 3)));
    // every tensor loadable (the 16 Q5_K matrices have kernels since C10)
    assert_eq!(got["check"], json!([]));
}

/// the engine layout equals the plan: QK-norm, gate and post-norm tensors in the layer blocks (synthetic), and
/// Muse-Glimmer-1.5-30B (hash 8edfff4c9406fbb6, model-gated)
#[test]
fn muse_engine_layout_equals_plan() {
    engine_layout_hash(&open(synth_muse(|w| w, "", |_| None), &TempDir::new("muse-bind")));
    let Some(path) = model_path() else { return };
    assert_eq!(engine_layout_hash(&Gguf::open(&path).unwrap()), "8edfff4c9406fbb6");
}

/// muse-glimmer: a second entry of the dense family, with its commands
#[test]
fn muse_registry_entry() {
    let m = crate::core::engine::lookup(crate::models::REGISTRY, "muse-glimmer").unwrap();
    assert_eq!(m.family, "dense");
    assert_eq!(m.commands.iter().map(|c| c.0).collect::<Vec<_>>(), ["dense-check", "dense-chat", "dense-forward", "generate", "decode-bench", "dense-gemv-sweep", "muse-parse"]);
}

/// the device memory estimate of the Muse model at ctx 4096 (model-gated): the plan plus a small rest, below 14 GiB
#[test]
fn muse_memory_need() {
    use crate::models::dense::model::need_bytes;
    let Some(path) = model_path() else { return };
    let g = Gguf::open(&path).unwrap();
    let hp = Hp::from_gguf(&g).unwrap();
    crate::models::dense::model::DenseModel::supported(&g, &hp).unwrap();
    let pb = plan(&g, &hp).unwrap().total_bytes();
    // the server: rings only when they and their snapshots need less memory than ctx slots
    let pays = crate::models::dense::serve::ring_pays;
    assert!(pays(&hp, 32768, 1024, 1, 4) && pays(&hp, 131072, 2048, 1, 4));
    assert!(!pays(&hp, 8192, 1024, 1, 4) && !pays(&hp, 15360, 1024, 1, 4) && !pays(&hp, 32768, 1024, 1, 0));
    let (n, nr) = (need_bytes(&hp, pb, 4096, 0, true), need_bytes(&hp, pb, 4096, 0, false));
    // KV at ctx 4096: 13 global layers x 4096 + 39 window layers x 2048 slots, 1 KiB per slot (2 KV heads x 128 x f16, K and V)
    let kv = (13 * 4096 + 39 * 2048) << 10;
    assert!(n > pb + kv + (512 << 20) && n < pb + kv + (600 << 20), "need {} MiB, plan {} MiB", n >> 20, pb >> 20);
    assert_eq!(nr - n, (39 * 2048) << 10);
    assert!(n < 14 << 30, "{} MiB", n >> 20);
    eprintln!("muse need at ctx 4096: {} MiB (plan {} MiB), without the ring {} MiB", n >> 20, pb >> 20, nr >> 20);
}

/// the choice of the number of drafts, and the drafts copied from the text
#[test]
fn muse_draft_policy() {
    use crate::models::dense::muse::spec::{choose, Lookup};
    let ms = [19.7, 20.4, 22.0, 26.3, 31.2, 39.6, 41.7, 46.8];
    assert_eq!(choose(&[], 7.0, &ms).0, 0);
    assert_eq!(choose(&[0.01; 7], 7.0, &ms).0, 0);
    assert_eq!(choose(&[1.0; 7], 7.0, &ms).0, 7);
    let l = choose(&[0.9, 0.7, 0.2, 0.9, 0.9, 0.9, 0.9], 7.0, &ms).0;
    assert_eq!(l, 2);
    // a repeated text: the copy is proposed and its tokens follow; copies that fail are not used any more
    let mut k = Lookup::new(7);
    let text: Vec<i32> = (0..40).chain(0..12).collect();
    let d = k.propose(&text, 12, 7, &ms).unwrap();
    assert!(d.len() >= 3 && [13, 14, 15, 16, 17, 18, 19].starts_with(&d), "{d:?}");
    k.observe(&[13, 14, 99], 46.8);
    assert_eq!(k.propose(&text, 12, 2, &ms).unwrap().len(), 2);
    for _ in 0..60 { k.propose(&text, 12, 7, &ms); k.observe(&[99], 19.7); }
    assert!(k.propose(&text, 12, 7, &ms).is_none());
}

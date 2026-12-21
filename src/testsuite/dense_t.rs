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
const IQ2_XXS: u32 = 16; // a matrix type without kernels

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
    use crate::core::engine::{find_command, lookup};
    let reg = crate::models::REGISTRY;
    let e = lookup(reg, "llama").unwrap();
    assert_eq!(e.family, "dense");
    assert!(e.commands.iter().any(|c| c.0 == "dense-check"));
    assert_eq!(lookup(reg, "qwen4exp").unwrap().family, "qwen4");
    // muse-glimmer: a second entry of the dense family; `dense-check` is in both entries, so the model file selects one
    let m = lookup(reg, "muse-glimmer").unwrap();
    assert_eq!(m.family, "dense");
    assert_eq!(m.commands.iter().map(|c| c.0).collect::<Vec<_>>(), ["dense-check", "dense-chat", "dense-forward", "generate", "decode-bench"]);
    assert!(find_command(reg, "dense-check", None).is_err());
    assert!(find_command(reg, "dense-forward", None).is_err());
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
    // muse-glimmer: QK-norm, gate and post-norm tensors in the layer blocks (synthetic; the real file is model-gated)
    same(&open(synth_muse(|w| w, "", |_| None), &TempDir::new("muse-bind")));
    if let Some(path) = super::tok_t::muse_model_path() { assert_eq!(same(&Gguf::open(&path).unwrap()), "8edfff4c9406fbb6"); }
    let Some(path) = dense_model_path() else { return };
    assert_eq!(same(&Gguf::open(&path).unwrap()), "e198ce1fd37219c4");
}

/// the KV slots per layer (docs/REFACTOR_PLAN.md 11.7): a window layer keeps a ring of window + ub slots rounded up to
/// 256 (at most ctx); a global layer, or every layer without the ring, has ctx slots; and the device memory estimate of
/// the Muse model at ctx 4096 (model-gated): the plan plus a small rest, below 14 GiB
#[test]
fn dense_kv_slots_and_memory_need() {
    use crate::models::dense::model::{kv_slots, need_bytes};
    assert_eq!(kv_slots(Some(2048), 4096, 0, true), 2048);
    assert_eq!(kv_slots(Some(2048), 8192, 100, true), 2304);
    assert_eq!(kv_slots(Some(2048), 8192, 512, true), 2560);
    assert_eq!(kv_slots(Some(2048), 1000, 512, true), 1000);
    assert_eq!(kv_slots(Some(2048), 8192, 512, false), 8192);
    assert_eq!(kv_slots(None, 8192, 512, true), 8192);
    let Some(path) = super::tok_t::muse_model_path() else { return };
    let g = Gguf::open(&path).unwrap();
    let hp = Hp::from_gguf(&g).unwrap();
    crate::models::dense::model::DenseModel::supported(&g, &hp).unwrap();
    let pb = plan(&g, &hp).unwrap().total_bytes();
    let (n, nr) = (need_bytes(&hp, pb, 4096, 0, true), need_bytes(&hp, pb, 4096, 0, false));
    // KV at ctx 4096: 13 global layers x 4096 + 39 window layers x 2048 slots, 1 KiB per slot (2 KV heads x 128 x f16, K and V)
    let kv = (13 * 4096 + 39 * 2048) << 10;
    assert!(n > pb + kv + (512 << 20) && n < pb + kv + (600 << 20), "need {} MiB, plan {} MiB", n >> 20, pb >> 20);
    assert_eq!(nr - n, (39 * 2048) << 10);
    assert!(n < 14 << 30, "{} MiB", n >> 20);
    eprintln!("muse need at ctx 4096: {} MiB (plan {} MiB), without the ring {} MiB", n >> 20, pb >> 20, nr >> 20);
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
    // a llama file keeps window None and RoPE on every layer even with window keys (llama.cpp's llama graph has no window)
    let (_, l) = hp_of(synth(|w| w.kv("llama.attention.sliding_window", KV::U32(8)), "", |_| None)).unwrap();
    assert!(l.layers.iter().all(|x| x.window.is_none() && x.rope) && l.muse_hp().is_none());
}

const MUSE_FIXTURE: &str = "tests/ref/muse_model.json";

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
    let Some(path) = super::tok_t::muse_model_path() else { return };
    let got = describe_muse(&Gguf::open(&path).unwrap());
    if std::env::var("XTX_REGEN_REF").is_ok() {
        std::fs::write(repo(MUSE_FIXTURE), serde_json::to_string_pretty(&got).unwrap() + "\n").unwrap();
        eprintln!("wrote {MUSE_FIXTURE}");
        return;
    }
    let want: Value = serde_json::from_str(&std::fs::read_to_string(repo(MUSE_FIXTURE)).expect("tests/ref/muse_model.json (XTX_REGEN_REF=1 with the model)")).unwrap();
    for k in want.as_object().unwrap().keys() { assert_eq!(got[k], want[k], "model description field {k}"); }
    // facts of the GGUF header (docs/REFACTOR_PLAN.md 11.1), independent of the fixture
    assert_eq!((got["n_layer"].as_u64(), got["n_embd"].as_u64(), got["n_ff"].as_u64(), got["n_vocab"].as_u64()), (Some(52), Some(6656), Some(19968), Some(202048)));
    let w = got["window"].as_array().unwrap();
    assert_eq!(w.iter().filter(|x| x.as_u64() == Some(2048)).count(), 39);
    assert!(w.iter().enumerate().all(|(i, x)| (x.as_u64() == Some(0)) == (i % 4 == 3)));
    // every tensor loadable (the 16 Q5_K matrices have kernels since C10)
    assert_eq!(got["check"], json!([]));
}

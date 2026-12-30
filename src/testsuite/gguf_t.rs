//! Tier 0: GGUF reader (gguf.rs) on synthetic files, and the Qwen4 model description (qwen4::Hp: hyper-parameters, the
//! expected tensor map, the PLE n-gram hash) on a metadata + tensor-table fixture of the real model
//! (tests/ref/qwen4_model.json). The fixture is checked against the real GGUF when it is present (model-gated) and is
//! rewritten only with XTX_REGEN_REF=1.
use super::util::{model_path, repo, GgufWriter, TempDir, KV};
use crate::core::gguf::{split_path, Gguf, QType, Val, PLE_TABLE};
use serde_json::{json, Value};

fn small() -> GgufWriter {
    GgufWriter::new()
        .kv("general.architecture", KV::Str("test".into()))
        .kv("t.u8", KV::U8(200)).kv("t.i8", KV::I8(-5)).kv("t.u16", KV::U16(65000)).kv("t.i16", KV::I16(-30000))
        .kv("t.u32", KV::U32(4_000_000_000)).kv("t.i32", KV::I32(-2_000_000_000)).kv("t.f32", KV::F32(1.5)).kv("t.bool", KV::Bool(true))
        .kv("t.u64", KV::U64(1 << 40)).kv("t.i64", KV::I64(-(1 << 40))).kv("t.f64", KV::F64(1e-6)).kv("t.str", KV::Str("héllo".into()))
        .kv("t.arr_s", KV::ArrStr(vec!["a".into(), "".into(), "c c".into()])).kv("t.arr_i", KV::ArrI32(vec![1, -2, 3]))
        .kv("t.arr_b", KV::ArrBool(vec![true, false, true])).kv("t.arr_u", KV::ArrU32(vec![7, 4_000_000_000])).kv("t.arr_f", KV::ArrF32(vec![0.5, -0.25]))
        .tensor("a.weight", &[32, 3], 8, vec![1u8; 3 * 34])          // Q8_0, 3 blocks
        .tensor("b.weight", &[5], 0, (0..5).flat_map(|i| (i as f32).to_le_bytes()).collect()) // F32 (unaligned size)
        .tensor("c.weight", &[256, 2, 2], 18, vec![7u8; 4 * 98])     // IQ3_XXS, 3-D (experts)
}

#[test]
fn gguf_roundtrip_metadata_and_tensors() {
    for align in [32usize, 64] {
        let d = TempDir::new("gguf");
        let mut w = small();
        if align != 32 { w = w.kv("general.alignment", KV::U32(align as u32)); }
        w.align = align;
        w.write(&d.path("m.gguf"));
        let g = Gguf::open(&d.s("m.gguf")).unwrap();
        assert_eq!(g.get_s("general.architecture"), Some("test"));
        assert_eq!(g.get_u("t.u8"), Some(200)); assert_eq!(g.get_u("t.u16"), Some(65000)); assert_eq!(g.get_u("t.u32"), Some(4_000_000_000));
        assert_eq!(g.get_u("t.u64"), Some(1 << 40));
        assert!(matches!(g.kv["t.i8"], Val::I(-5))); assert!(matches!(g.kv["t.i16"], Val::I(-30000)));
        assert!(matches!(g.kv["t.i32"], Val::I(-2_000_000_000))); assert!(matches!(g.kv["t.i64"], Val::I(x) if x == -(1 << 40)));
        assert_eq!(g.get_f("t.f32"), Some(1.5)); assert_eq!(g.get_f("t.f64"), Some(1e-6)); assert_eq!(g.get_f("t.u8"), Some(200.0));
        assert!(matches!(g.kv["t.bool"], Val::B(true)));
        assert_eq!(g.get_s("t.str"), Some("héllo"));
        assert_eq!(g.get_arr_u("t.arr_b"), Some(vec![1, 0, 1]));
        assert_eq!(g.get_arr_u("t.arr_u"), Some(vec![7, 4_000_000_000]));
        match &g.kv["t.arr_s"] { Val::Arr(v) => assert_eq!(v.len(), 3), _ => panic!() }
        assert_eq!(g.tensors.len(), 3);
        assert_eq!(g.data_start % align, 0);
        let a = g.tensor("a.weight").unwrap();
        assert_eq!((a.qtype, a.n_elems(), a.n_bytes()), (QType::Q8_0, 96, 102));
        assert_eq!(g.bytes(a), &vec![1u8; 102][..]);
        let b = g.tensor("b.weight").unwrap();
        assert_eq!(b.offset % align as u64, 0);
        let bv: Vec<f32> = g.bytes(b).chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
        assert_eq!(bv, vec![0.0, 1.0, 2.0, 3.0, 4.0]);
        let c = g.tensor("c.weight").unwrap();
        assert_eq!((c.qtype, c.dims.clone(), c.n_bytes()), (QType::IQ3XXS, vec![256, 2, 2], 392));
        assert_eq!(g.bytes(c)[0], 7);
        assert!(g.tensor("nope").is_err());
    }
}

#[test]
fn gguf_rejects_bad_files() {
    let d = TempDir::new("gguf-bad");
    let good = small().bytes();
    let check = |name: &str, bytes: &[u8], what: &str| {
        let p = d.path(name);
        std::fs::write(&p, bytes).unwrap();
        let e = Gguf::open(p.to_str().unwrap()).err().unwrap_or_else(|| panic!("{name}: accepted"));
        assert!(format!("{e:#}").contains(what), "{name}: error {e:#} does not mention {what:?}");
    };
    let mut b = good.clone(); b[0] = b'X'; check("magic.gguf", &b, "not a GGUF");
    let mut b = good.clone(); b[4] = 2; check("ver.gguf", &b, "version 2");
    check("trunc.gguf", &good[..good.len().min(200)], "truncated");
    let bad_type = GgufWriter::new().tensor("x", &[32], 2 /* Q4_0: no engine support */, vec![0; 18]).bytes();
    check("type.gguf", &bad_type, "unsupported ggml type id 2");
}

fn split_model(d: &TempDir, n: usize, with_ple: bool) -> String {
    let declared = 2 + with_ple as u64;
    let p = |i: usize| d.s(&format!("m-{:05}-of-{n:05}.gguf", i + 1));
    GgufWriter::new().kv("general.architecture", KV::Str("test".into())).kv("split.no", KV::U16(0)).kv("split.count", KV::U16(n as u16))
        .kv("split.tensors.count", KV::I32(declared as i32)).tensor("a", &[32], 8, vec![1; 34]).write(std::path::Path::new(&p(0)));
    GgufWriter::new().kv("split.no", KV::U16(1)).kv("split.count", KV::U16(n as u16)).tensor("b", &[32], 8, vec![2; 34]).write(std::path::Path::new(&p(1)));
    if with_ple && n == 3 {
        GgufWriter::new().kv("split.no", KV::U16(2)).kv("split.count", KV::U16(3)).tensor(PLE_TABLE, &[32, 4], 20, vec![3; 4 * 18]).write(std::path::Path::new(&p(2)));
    }
    p(0)
}

#[test]
fn gguf_splits_and_ple_shard() {
    assert_eq!(split_path("/x/m-00001-of-00003.gguf", 2, 3).as_deref(), Some("/x/m-00003-of-00003.gguf"));
    assert_eq!(split_path("/x/m.gguf", 1, 2), None);
    // complete 3-split model: tensors merged, file index per split, bytes read from the right file
    let d = TempDir::new("split");
    let first = split_model(&d, 3, true);
    let g = Gguf::open(&first).unwrap();
    assert_eq!(g.tensors.len(), 3);
    assert!(g.missing.is_empty());
    assert_eq!((g.tensor("a").unwrap().file, g.tensor("b").unwrap().file, g.tensor(PLE_TABLE).unwrap().file), (0, 1, 2));
    assert_eq!(g.bytes(g.tensor("b").unwrap())[0], 2);
    assert_eq!(g.bytes(g.tensor(PLE_TABLE).unwrap())[0], 3);
    // opening a later split is refused
    assert!(format!("{:#}", Gguf::open(&d.s("m-00002-of-00003.gguf")).err().unwrap()).contains("first split"));
    // the PLE split missing: accepted (PLE off), reported in `missing`
    std::fs::remove_file(d.path("m-00003-of-00003.gguf")).unwrap();
    let g = Gguf::open(&first).unwrap();
    assert_eq!(g.missing.len(), 1);
    assert!(g.tensor(PLE_TABLE).is_err());
    // ... and given back as an extra shard (llama.cpp --ple)
    GgufWriter::new().tensor(PLE_TABLE, &[32, 4], 20, vec![9; 4 * 18]).write(&d.path("ple.gguf"));
    let g = Gguf::open_with(&first, &[d.s("ple.gguf")]).unwrap();
    assert_eq!(g.bytes(g.tensor(PLE_TABLE).unwrap())[0], 9);
    // a non-PLE split missing: incomplete model
    let d2 = TempDir::new("split2");
    let first2 = split_model(&d2, 3, false);
    std::fs::remove_file(d2.path("m-00002-of-00003.gguf")).unwrap();
    assert!(format!("{:#}", Gguf::open(&first2).err().unwrap()).contains("incomplete"));
    // a shard that duplicates a normal tensor is refused
    GgufWriter::new().tensor("a", &[32], 8, vec![0; 34]).write(&d.path("dup.gguf"));
    assert!(Gguf::open_with(&first, &[d.s("dup.gguf")]).is_err());
    // a PLE shard replaces the model's own table
    let d3 = TempDir::new("split3");
    let first3 = split_model(&d3, 3, true);
    let g = Gguf::open_with(&first3, &[d.s("ple.gguf")]).unwrap();
    assert_eq!(g.bytes(g.tensor(PLE_TABLE).unwrap())[0], 9);
    assert_eq!(g.tensors.len(), 3);
}

// ------------------------------------------------------------------------------------------------------------------
// Qwen4 model description

const FIXTURE: &str = "tests/ref/qwen4_model.json";
/// tokens of the PLE hash golden: ordinary ids, an EOS in the middle (cuts the n-gram window), large ids
const PLE_TOKENS: [i64; 12] = [9707, 11, 1879, 0, 248044, 151645, 12, 99999, 248319, 5, 5, 5];

fn val_json(v: &Val) -> Value {
    match v { Val::U(x) => json!(x), Val::I(x) => json!(x), Val::F(x) => json!(x), Val::B(x) => json!(x), Val::S(s) => json!(s), Val::Arr(a) => Value::Array(a.iter().map(val_json).collect()) }
}
fn qname(q: QType) -> String { format!("{q:?}") }
fn qtype_id(s: &str) -> u32 {
    match s { "F32" => 0, "F16" => 1, "BF16" => 30, "Q8_0" => 8, "Q4K" => 12, "Q5K" => 13, "Q6K" => 14, "IQ3XXS" => 18, "IQ3S" => 21, "IQ4NL" => 20, "IQ4XS" => 23, "Q2K" => 10, "Q3K" => 11, "IQ2S" => 22, _ => panic!("type {s}") }
}

/// the description the engine derives from a GGUF: hparams (Debug), expected tensor map, PLE rows of PLE_TOKENS
fn describe(g: &Gguf) -> Value {
    let hp = crate::models::qwen4::hparams::Hp::from_gguf(g).unwrap();
    let ple_rows = g.tensor(PLE_TABLE).ok().map(|t| t.dims[1]);
    let exp: Vec<Value> = hp.expected(ple_rows).into_iter().map(|(n, d)| json!([n, d])).collect();
    let ple: Vec<Vec<u32>> = if hp.ple_layers.is_empty() { vec![] } else { hp.ple_rows_seq(&PLE_TOKENS) };
    json!({"hparams": format!("{hp:?}"), "expected": exp, "ple_rows": ple})
}

fn fixture_from_gguf(g: &Gguf) -> Value {
    let mut kv: Vec<(&String, &Val)> = g.kv.iter().filter(|(k, _)| k.starts_with("qwen4exp.") || k.as_str() == "general.architecture").collect();
    kv.sort_by(|a, b| a.0.cmp(b.0));
    let mut tensors: Vec<Value> = g.tensors.iter().map(|t| json!([t.name, t.dims, qname(t.qtype)])).collect();
    tensors.sort_by(|a, b| a[0].as_str().cmp(&b[0].as_str()));
    json!({"note": "metadata (qwen4exp.* keys) and tensor table of the Qwen4-35B-A3B UD-IQ3_XXS GGUF, and the description xtx derives from it; regenerate with XTX_REGEN_REF=1 cargo test model_description",
           "n_vocab": g.get_arr_u("tokenizer.ggml.token_type").map(|v| v.len()).unwrap_or(0),
           "kv": Value::Object(kv.into_iter().map(|(k, v)| (k.clone(), val_json(v))).collect()),
           "tensors": tensors, "description": describe(g)})
}

/// a synthetic GGUF with the fixture's metadata and tensor directory (no tensor data: only the directory is read)
fn synthetic(f: &Value, d: &TempDir) -> String {
    let mut w = GgufWriter::new();
    for (k, v) in f["kv"].as_object().unwrap() {
        let kv = match v {
            Value::String(s) => KV::Str(s.clone()),
            Value::Bool(b) => KV::Bool(*b),
            Value::Number(n) if n.is_u64() => KV::U64(n.as_u64().unwrap()),
            Value::Number(n) if n.is_i64() => KV::I64(n.as_i64().unwrap()),
            Value::Number(n) => KV::F64(n.as_f64().unwrap()),
            Value::Array(a) if a.iter().all(|x| x.is_u64()) => KV::ArrU64(a.iter().map(|x| x.as_u64().unwrap()).collect()),
            Value::Array(a) if a.iter().all(|x| x.is_i64()) => KV::ArrI32(a.iter().map(|x| x.as_i64().unwrap() as i32).collect()),
            Value::Array(a) if a.iter().all(|x| x.is_boolean()) => KV::ArrBool(a.iter().map(|x| x.as_bool().unwrap()).collect()),
            Value::Array(a) => KV::ArrF32(a.iter().map(|x| x.as_f64().unwrap() as f32).collect()),
            _ => panic!("kv {k}"),
        };
        w = w.kv(k, kv);
    }
    w = w.kv("tokenizer.ggml.token_type", KV::ArrI32(vec![1; f["n_vocab"].as_u64().unwrap() as usize]));
    for t in f["tensors"].as_array().unwrap() {
        let dims: Vec<u64> = t[1].as_array().unwrap().iter().map(|x| x.as_u64().unwrap()).collect();
        w = w.tensor(t[0].as_str().unwrap(), &dims, qtype_id(t[2].as_str().unwrap()), vec![]);
    }
    let p = d.s("q4.gguf");
    w.write(std::path::Path::new(&p));
    p
}

#[test]
fn model_description_from_fixture_metadata() {
    let f: Value = serde_json::from_str(&std::fs::read_to_string(repo(FIXTURE)).expect("tests/ref/qwen4_model.json (XTX_REGEN_REF=1 with the model to create)")).unwrap();
    let d = TempDir::new("q4meta");
    let g = Gguf::open(&synthetic(&f, &d)).unwrap();
    let got = describe(&g);
    let want = &f["description"];
    assert_eq!(got["hparams"], want["hparams"], "qwen4::Hp::from_gguf changed");
    assert_eq!(got["ple_rows"], want["ple_rows"], "PLE n-gram hash rows changed");
    assert_eq!(got["expected"], want["expected"], "qwen4::Hp::expected (tensor map) changed");
    // the expected map covers the real tensor table exactly (names and shapes), as `xtx q4-check` requires
    let mut exp: Vec<(String, Vec<u64>)> = serde_json::from_value::<Vec<(String, Vec<u64>)>>(got["expected"].clone()).unwrap();
    exp.sort();
    let mut real: Vec<(String, Vec<u64>)> = f["tensors"].as_array().unwrap().iter().filter(|t| t[0] != crate::models::qwen4::hparams::PLE_SCALE)
        .map(|t| (t[0].as_str().unwrap().to_string(), t[1].as_array().unwrap().iter().map(|x| x.as_u64().unwrap()).collect())).collect();
    real.sort();
    assert_eq!(exp, real, "expected tensor map != real tensor table");
    // the weight types of the real model are the ones the tests cover (qref::MODEL_TYPES)
    let types: std::collections::BTreeSet<&str> = f["tensors"].as_array().unwrap().iter().map(|t| t[2].as_str().unwrap()).collect();
    let covered: std::collections::BTreeSet<String> = super::qref::MODEL_TYPES.iter().map(|&q| qname(q)).collect();
    for t in &types { assert!(covered.contains(*t), "model type {t} not in qref::MODEL_TYPES"); }
    // ple_rows_into (the allocation-free decode path) equals ple_rows(ple_ctx())
    let hp = crate::models::qwen4::hparams::Hp::from_gguf(&g).unwrap();
    let np = hp.ple_ngram - 1;
    let seq = hp.ple_rows_seq(&PLE_TOKENS);
    for i in 0..PLE_TOKENS.len() {
        let prev: Vec<i64> = (0..np).map(|k| { let p = i as i64 - np as i64 + k as i64; if p < 0 { -1 } else { PLE_TOKENS[p as usize] } }).collect();
        let mut out = vec![0u32; hp.ple_heads()];
        hp.ple_rows_into(PLE_TOKENS[i], &prev, &mut out);
        assert_eq!(out, seq[i], "ple_rows_into differs at token {i}");
    }
}

#[test]
fn model_description_fixture_matches_real_gguf() {
    let Some(p) = model_path() else { return };
    let g = Gguf::open(&p).unwrap();
    let now = fixture_from_gguf(&g);
    if std::env::var("XTX_REGEN_REF").as_deref() == Ok("1") {
        std::fs::write(repo(FIXTURE), serde_json::to_string(&now).unwrap() + "\n").unwrap();
        eprintln!("rewrote {FIXTURE}");
        return;
    }
    let f: Value = serde_json::from_str(&std::fs::read_to_string(repo(FIXTURE)).unwrap()).unwrap();
    assert_eq!(now["kv"], f["kv"], "model metadata differs from the fixture (another GGUF?)");
    assert_eq!(now["tensors"], f["tensors"], "tensor table differs from the fixture");
    assert_eq!(now["description"], f["description"], "engine description of the real GGUF differs from the fixture");
}

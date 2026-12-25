//! Tests of the shared dense engine (models/dense): Tier 0 helpers and tests that need no model of a given architecture
//! (KV slots, KV format, the registry rule for shared commands), the engine layout check that the model tests call, and
//! the Tier 1 kernel tests (gpu_t). The tests of one model are in src/testsuite/<model>/ (manifests/<model>.manifest).
pub mod gpu_t;

use super::util::{GgufWriter, TempDir};
use crate::core::gguf::Gguf;
use crate::models::dense::hparams::Hp;
use crate::models::dense::weights::{layout_hash, plan};

/// GGUF type ids of the synthetic files
pub const Q8_0: u32 = 8;
pub const F32: u32 = 0;

/// write a synthetic GGUF into d and open it
pub fn open(w: GgufWriter, d: &TempDir) -> Gguf { w.write(&d.path("m.gguf")); Gguf::open(&d.s("m.gguf")).unwrap() }

/// the KV slots per layer (the Muse-Glimmer model file, section 11.7): a window layer keeps a ring of window + ub slots rounded up to
/// 256 (at most ctx); a global layer, or every layer without the ring, has ctx slots
#[test]
fn dense_kv_slots() {
    use crate::models::dense::model::kv_slots;
    assert_eq!(kv_slots(Some(2048), 4096, 0, true), 2048);
    assert_eq!(kv_slots(Some(2048), 8192, 100, true), 2304);
    assert_eq!(kv_slots(Some(2048), 8192, 512, true), 2560);
    assert_eq!(kv_slots(Some(2048), 1000, 512, true), 1000);
    assert_eq!(kv_slots(Some(2048), 8192, 512, false), 8192);
    assert_eq!(kv_slots(None, 8192, 512, true), 8192);
}

/// C4: the KV format default of the dense model is f16 / f16 (no option needed); V can be q8_0 (rotated); another quantised type is refused
#[test]
fn dense_kv_format_default() {
    use crate::models::dense::model::kv_check;
    let a = |v: &[&str]| -> Vec<String> { v.iter().map(|s| s.to_string()).collect() };
    assert!(kv_check(&a(&["xtx", "generate", "m.gguf"])).is_ok());
    assert!(kv_check(&a(&["xtx", "generate", "m.gguf", "--kv-type", "f16"])).is_ok());
    assert!(kv_check(&a(&["xtx", "generate", "m.gguf", "-ctk", "f16", "-ctv", "f16", "--kv-rot", "on"])).is_ok());
    assert_eq!(kv_check(&a(&["xtx", "generate", "m.gguf"])).unwrap(), (false, false));
    assert_eq!(kv_check(&a(&["xtx", "generate", "m.gguf", "-ctv", "q8_0"])).unwrap(), (false, true));
    assert_eq!(kv_check(&a(&["xtx", "generate", "m.gguf", "--kv-type", "q8_0"])).unwrap(), (true, true));
    for bad in [&["-ctv", "q8_0", "--kv-rot", "off"][..], &["-ctk", "q8_0"], &["-ctv", "q4_0"]] {
        let mut v = a(&["xtx", "generate", "m.gguf"]);
        v.extend(a(bad));
        let e = kv_check(&v).unwrap_err().to_string();
        assert!(e.contains("not supported"), "{bad:?}: {e}");
    }
}

/// the engine layout (models::dense::model::Bind, the addresses of the forward pass) made with fake block addresses
/// equals the plan lines; returns the layout hash (16 hex digits)
pub fn engine_layout_hash(g: &Gguf) -> String {
    use crate::models::dense::model::Bind;
    let hp = Hp::from_gguf(g).unwrap();
    let p = plan(g, &hp).unwrap();
    let bases: Vec<usize> = (0..p.blocks.len()).map(|i| (i + 1) << 40).collect();
    let w = Bind::new(g, &hp, &p, &bases).unwrap();
    assert_eq!(w.lines(g, &hp).unwrap(), p.lines(g));
    assert_eq!(w.layers.len(), hp.n_layer);
    format!("{:016x}", layout_hash(&p.lines(g)))
}

/// a command that two registry entries of the dense family share (dense-check, ...) needs the model file to select the
/// entry: without a file, find_command refuses it when more than one entry has it
#[test]
fn registry_shared_dense_commands_need_the_model_file() {
    use crate::core::engine::find_command;
    let reg = crate::models::REGISTRY;
    for c in ["dense-check", "dense-forward"] {
        let n = reg.iter().filter(|e| e.commands.iter().any(|x| x.0 == c)).count();
        if n > 1 { assert!(find_command(reg, c, None).is_err(), "{c}"); }
    }
}

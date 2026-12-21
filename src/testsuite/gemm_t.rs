//! Tier 0: the GEMM-only loader (core/gemm.rs) names kernels that exist: every (type, tile rows) pair of the default
//! configuration, plain and swiglu epilogue, is a kernel of kernels/gemm.hsaco in tools/ref/kernel_resources.json.
use super::util::repo;
use crate::core::gemm::gemm_names;
use crate::core::gguf::QType;
use crate::core::prefill::GEMM_TYPES;

#[test]
fn gemm_loader_names_exist() {
    let refs = std::fs::read_to_string(repo("tools/ref/kernel_resources.json")).unwrap();
    for q in GEMM_TYPES {
        for bm in [64u32, 128] {
            let (g, s) = gemm_names(q, bm);
            for n in [&g, &s] { assert!(refs.contains(&format!("\"gemm:{n}\"")), "{q:?} bm {bm}: kernel {n} is not in the baseline"); }
        }
    }
    assert_eq!(gemm_names(QType::Q8_0, 128).0, "gemm_q8_0_m128_fd_pl1");
}

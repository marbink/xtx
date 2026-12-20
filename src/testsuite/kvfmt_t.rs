//! Tier 0: KV cache byte sizes of KvFmt (core/prefill.rs) with a head-dim parameter: the old functions (the D = 256 layout
//! of kernels/lib/attn.h, used by Qwen4) give the values they gave before; other head dims scale per element.
use crate::core::prefill::{KvFmt, ATTN_LIB_D};

#[test]
fn kv_bytes_with_head_dim() {
    let fmts = [KvFmt::new(false, false, false), KvFmt::new(false, true, true), KvFmt::new(true, true, true), KvFmt::new(true, false, false),
                KvFmt::new(false, false, true).with_v_q4(true), KvFmt::new(true, false, true).with_v_q4(false)];
    for ctx in [0usize, 1, 3, 16, 64, 4096, 131072, 262144 + 17] {
        // the values of the formulas before the head-dim parameter (prefill.rs at f7235e8)
        assert_eq!(KvFmt::head_bytes_d(false, ctx, ATTN_LIB_D), ctx * 512);
        assert_eq!(KvFmt::head_bytes_d(true, ctx, ATTN_LIB_D), ctx * 272);
        for f in fmts {
            let k_old = if f.kq8 { ctx * 272 } else { ctx * 512 };
            let v_old = if f.vq4 { ctx * 144 } else if f.vq8 { ctx * 272 } else { ctx * 512 };
            assert_eq!((f.hsk(ctx), f.hsv(ctx)), (k_old, v_old), "{f:?} ctx {ctx}");
            assert_eq!((f.hsk_d(ctx, ATTN_LIB_D), f.hsv_d(ctx, ATTN_LIB_D)), (k_old, v_old));
            // other head dims: f16 2 bytes per element, q8_0 34 bytes per 32 elements, q4 18 bytes per 32
            for d in [64usize, 128] {
                let per = |q8: bool, q4: bool| if q4 { d / 32 * 18 } else if q8 { d / 32 * 34 } else { d * 2 };
                assert_eq!(f.hsk_d(ctx, d), ctx * per(f.kq8, false));
                assert_eq!(f.hsv_d(ctx, d), ctx * per(f.vq8, f.vq4));
            }
        }
    }
}

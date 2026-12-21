#!/usr/bin/env python3
"""Generate tests/ref/quant_fixtures.json: random quantised blocks and their dequantised values, computed by gguf-py
(llama.cpp's independent numpy implementation, gguf.quants.dequantize). The Rust CPU reference (src/testsuite/qref.rs)
must give these values; the GPU dequant kernels are then checked against the Rust reference (Tier 1).

Run inside the dev container (numpy + gguf-py on PYTHONPATH), for example:
  ./run.sh python3 tools/gen_quant_fixtures.py tests/ref/quant_fixtures.json
The output is deterministic (fixed seed). Regenerate only when a new weight type is added.
"""
import json
import sys

import numpy as np
from gguf.constants import GGMLQuantizationType as T
from gguf.quants import dequantize

# name: (ggml type, elements per block, bytes per block, offsets of f16 scale fields)
TYPES = {
    "F32": (T.F32, 1, 4, None),
    "F16": (T.F16, 1, 2, None),
    "BF16": (T.BF16, 1, 2, None),
    "Q8_0": (T.Q8_0, 32, 34, [0]),
    "Q2_K": (T.Q2_K, 256, 84, [80, 82]),
    "Q3_K": (T.Q3_K, 256, 110, [108]),
    "Q4_K": (T.Q4_K, 256, 144, [0, 2]),
    "Q6_K": (T.Q6_K, 256, 210, [208]),
    "IQ2_S": (T.IQ2_S, 256, 82, [0]),
    "IQ3_XXS": (T.IQ3_XXS, 256, 98, [0]),
    "IQ3_S": (T.IQ3_S, 256, 110, [0]),
    "IQ4_NL": (T.IQ4_NL, 32, 18, [0]),
    "IQ4_XS": (T.IQ4_XS, 256, 136, [0]),
    "Q5_K": (T.Q5_K, 256, 176, [0, 2]),   # last: the random draws of the types above do not change
}
N_ELEMS = 512  # per type


def sane_f16(rng, n):
    """random finite f16 scales of both signs over several binades (no NaN / Inf, a few exact zeros and subnormals)"""
    v = rng.uniform(-1.0, 1.0, n) * np.exp2(rng.integers(-14, 3, n))
    v[rng.random(n) < 0.05] = 0.0
    v[rng.random(n) < 0.05] = 3e-6  # f16 subnormal
    return v.astype(np.float16)


def main():
    out_path = sys.argv[1] if len(sys.argv) > 1 else "tests/ref/quant_fixtures.json"
    rng = np.random.default_rng(20261218)
    cases = []
    for name, (qt, be, bb, f16off) in TYPES.items():
        nblk = N_ELEMS // be
        if name == "F32":
            raw = rng.standard_normal(N_ELEMS).astype(np.float32).view(np.uint8)
        elif name == "F16":
            raw = sane_f16(rng, N_ELEMS).view(np.uint8)
        elif name == "BF16":
            f = rng.standard_normal(N_ELEMS).astype(np.float32)
            raw = (f.view(np.uint32) >> 16).astype(np.uint16).view(np.uint8)
        else:
            raw = rng.integers(0, 256, nblk * bb, dtype=np.uint8).reshape(nblk, bb)
            for off in f16off:
                raw[:, off:off + 2] = sane_f16(rng, nblk).view(np.uint8).reshape(nblk, 2)
            raw = raw.reshape(-1)
        y = dequantize(raw.copy(), qt).astype(np.float32).reshape(-1)
        assert y.size == N_ELEMS, (name, y.size)
        assert np.isfinite(y).all(), name
        cases.append({"type": name, "block_elems": be, "block_bytes": bb, "raw": raw.tobytes().hex(),
                      "f32_bits": y.view(np.uint32).astype("<u4").tobytes().hex()})
    with open(out_path, "w") as fh:
        json.dump({"generator": "tools/gen_quant_fixtures.py (gguf-py gguf.quants.dequantize)", "elems": N_ELEMS, "cases": cases}, fh, indent=0)
        fh.write("\n")
    print(f"wrote {len(cases)} types to {out_path}")


if __name__ == "__main__":
    main()

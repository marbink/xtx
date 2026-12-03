"""Reference dequantisation with gguf-py (any ggml type), same group addressing as `xtx dequant`.
usage: ref_dequant.py <gguf> <tensor> <out.f32> [ngroups|all] [start_group]     (group = 32 elements)
Library use: raw_bytes(tensor), ref_dequant(tensor, start_elem, n_elems), dequant_rows(tensor, expert)"""
import sys
import numpy as np
from gguf import GGUFReader
from gguf.constants import GGML_QUANT_SIZES
from gguf.quants import dequantize


def raw_bytes(t) -> np.ndarray:
    return np.asarray(t.data).view(np.uint8).reshape(-1)


def ref_dequant(t, start: int, n: int) -> np.ndarray:
    """f32 values of elements [start, start+n) of tensor t (flat ggml order); start and n block-aligned."""
    be, bb = GGML_QUANT_SIZES[t.tensor_type]
    assert start % be == 0 and n % be == 0
    raw = raw_bytes(t)[start // be * bb:(start + n) // be * bb]
    return dequantize(raw.reshape(-1, bb), t.tensor_type).astype(np.float32).reshape(-1)


def dequant_rows(t, expert: int = 0) -> np.ndarray:
    """[nrows, K] f32 matrix of a 2-D tensor or of one expert of a 3-D tensor."""
    k, nrows = int(t.shape[0]), int(t.shape[1])
    return ref_dequant(t, expert * k * nrows, k * nrows).reshape(nrows, k)


_readers = {}


def find(path: str, name: str):
    if path not in _readers:  # parsing the metadata (250k-token vocab) takes seconds, keep one reader per file
        _readers[path] = GGUFReader(path)
    return next(t for t in _readers[path].tensors if t.name == name)


if __name__ == '__main__':
    t = find(sys.argv[1], sys.argv[2])
    total = int(np.prod([int(d) for d in t.shape])) // 32
    start = int(sys.argv[5]) if len(sys.argv) > 5 else 0
    ng = total - start if len(sys.argv) <= 4 or sys.argv[4] == 'all' else min(int(sys.argv[4]), total - start)
    ref = ref_dequant(t, start * 32, ng * 32)
    ref.tofile(sys.argv[3])
    print('ref', t.tensor_type.name, ref.shape, float(np.abs(ref).max()))

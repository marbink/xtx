#!/usr/bin/env bash
# Qwen4 (qwen4exp) llama.cpp oracle: builds tools/llama_q4_probe.cpp inside the upstream llama.cpp image that supports
# qwen4exp ($LLAMA_Q4_IMAGE: libllama/libggml in /app, g++) with the headers of the matching source tree ($LLAMA_Q4_SRC)
# and runs it there. CPU only unless NGL is set (then the GPU devices are passed; keep NGL small on a shared GPU).
#   tools/llama_q4_ref.sh build
#   tools/llama_q4_ref.sh tok "text"
#   tools/llama_q4_ref.sh tokf TEXTFILE OUTFILE [MAX]     (container paths; the CORPUS files are mounted at /corpus/<i>.txt)
#   tools/llama_q4_ref.sh run OUTDIR names id0 id1 ...     (OUTDIR relative to the repository root, e.g. out/q4ref/x)
#   tools/llama_q4_ref.sh eval OUTDIR id0 id1 ...          (one ubatch, logits of every position)
#   tools/llama_q4_ref.sh evald OUTDIR names id0 id1 ...   (same + named graph tensors of every position, e.g. l_last)
#   tools/llama_q4_ref.sh gen N id0 id1 ...
#   tools/llama_q4_ref.sh evaltail OUTDIR NLAST IDFILE     (long prompt from an id file, logits of the last NLAST positions)
#   tools/llama_q4_ref.sh ple-zero                         (out/q4/ple_zero.gguf: sparse all-zero PLE-only shard; with
#                                                           SHARDS=/w/out/q4/ple_zero.gguf the PLE contribution is 0)
# env: XTX_Q4_MODEL (container path of the first split), NGL, THREADS, SHARDS (container paths), CTX, UB (evaltail ubatch)
set -euo pipefail
cd "$(dirname "$0")/.."
. tools/env.sh
LLAMA_Q4_IMAGE=${LLAMA_Q4_IMAGE:-ghcr.io/ggml-org/llama.cpp:server-rocm}
LLAMA_Q4_SRC=${LLAMA_Q4_SRC:-$PWD/../llama.cpp-qwen4}
XTX_Q4_MODEL=${XTX_Q4_MODEL:-/models/unsloth/Qwen4-35B-A3B-GGUF/UD-IQ3_XXS/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf}
GPU=""; [ -n "${NGL:-}" ] && GPU="$XTX_GPU"
D="docker run --rm --name xtx-q4ref-$$ --entrypoint= $GPU --user $(id -u):$(id -g) -e HOME=/tmp -e LD_LIBRARY_PATH=/app -e GGML_BACKEND_DIR=/app
   -e NGL=${NGL:-0} -e THREADS=${THREADS:-8} -e SHARDS=${SHARDS:-} -e CTX=${CTX:-} -e UB=${UB:-}
   -v $PWD:/w -v $XTX_MODELS:/models:ro $CORPUS_VOLS -v $LLAMA_Q4_SRC/include:/lli:ro -v $LLAMA_Q4_SRC/ggml/include:/li:ro -w /w $LLAMA_Q4_IMAGE"
cmd=${1:-}; shift || true
mkdir -p out/q4
case "$cmd" in
  build) $D g++ -O2 -std=c++17 -I/lli -I/li tools/llama_q4_probe.cpp -o out/llama_q4_probe -L/app -l:libllama.so.1 -l:libggml.so.1 -l:libggml-base.so.1 ;;
  tok|tokf|run|eval|evald|evaltail|gen) $D out/llama_q4_probe "$XTX_Q4_MODEL" "$cmd" "$@" ;;
  ple-zero)
    # header of a GGUF v3 holding one tensor per_layer_token_embd.weight IQ4_NL [128, ROWS] at offset 0, then a sparse
    # all-zero data section (an IQ4_NL block with d = 0 dequantises to 0); ROWS = the table rows of the model
    ROWS=${ROWS:-160003584} python3 - <<'PY'
import os, struct
rows = int(os.environ['ROWS']); name = b'per_layer_token_embd.weight'
h = b'GGUF' + struct.pack('<IQQ', 3, 1, 0) + struct.pack('<Q', len(name)) + name + struct.pack('<I', 2) + struct.pack('<QQ', 128, rows) \
    + struct.pack('<IQ', 20, 0)
h += b'\0' * (-len(h) % 32)
with open('out/q4/ple_zero.gguf', 'wb') as f:
    f.write(h); f.truncate(len(h) + rows * 72)
print('out/q4/ple_zero.gguf', len(h) + rows * 72, 'bytes (sparse)')
PY
    ;;
  *) echo "usage: $0 build | tok TEXT | run OUTDIR names ids... | eval OUTDIR ids... | evald OUTDIR names ids... | gen N ids... | ple-zero"; exit 1 ;;
esac

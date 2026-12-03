#!/usr/bin/env bash
# Build and run tools/llama_mmvq_probe.cpp against the reference llama.cpp build (libraries from $LLAMA_BIN,
# headers from $LLAMA_SRC), optionally under rocprofv3 to get per-kernel GPU durations.
#   tools/llama_probe.sh build
#   tools/llama_probe.sh run  <tensor> [experts] [cold_mb] [runs]          wall clock only
#   tools/llama_probe.sh prof <tensor> [experts] [cold_mb] [runs]          + rocprofv3 kernel trace -> out/prof/llama_<tensor>
# External dirs are mounted read-only; nothing outside the repository is written.
set -euo pipefail
cd "$(dirname "$0")/.."
. tools/env.sh
MODEL=$XTX_MODEL
D="docker run --rm --user $(id -u):$(id -g) $XTX_GPU
   -e HOME=/tmp -e LD_LIBRARY_PATH=/lb:/opt/rocm/lib -e PYTHONPATH=/gp
   -v $PWD:/w -v $XTX_MODELS:/models:ro -v $LLAMA_BIN:/lb:ro -v $LLAMA_SRC/ggml/include:/li:ro
   -v $GGUF_PY:/gp:ro -w /w $XTX_IMAGE"
cmd=${1:-}; shift || true
case "$cmd" in
  build) $D g++ -O2 -std=c++17 -I/li tools/llama_mmvq_probe.cpp -o out/llama_mmvq_probe -L/lb -l:libggml.so.1 -l:libggml-base.so.1 ;;
  run)   $D out/llama_mmvq_probe $MODEL "$@" ;;
  prof)  t=$1; mkdir -p out/prof
         $D rocprofv3 --kernel-trace --output-format csv -d out/prof/llama_$t -o trace -- out/llama_mmvq_probe $MODEL "$@" ;;
  *) echo "usage: $0 build | run <tensor> [experts] [cold_mb] [runs] | prof <tensor> ..."; exit 1 ;;
esac

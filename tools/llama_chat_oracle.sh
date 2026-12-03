#!/usr/bin/env bash
# Tool-call grammar / parser oracle (reference llama.cpp build: libllama-common + libllama from $LLAMA_BIN, CPU only, vocabulary only: no GPU, no VRAM).
#   tools/llama_chat_oracle.sh build
#   tools/llama_chat_oracle.sh grammar BODY.json | mask SPEC.json | parse BODY.json TEXT     (paths relative to the repository root)
set -euo pipefail
cd "$(dirname "$0")/.."
. tools/env.sh
MODEL=$XTX_MODEL
L=$LLAMA_SRC
D="docker run --rm -i --user $(id -u):$(id -g) -e HOME=/tmp -e LD_LIBRARY_PATH=/lb:/opt/rocm/lib
   -v $PWD:/w -v $XTX_MODELS:/models:ro -v $LLAMA_BIN:/lb:ro -v ${XTX_ORACLE_TMP:-/tmp}:/tmpx
   -v $L:/src:ro -w /w $XTX_IMAGE"
cmd=${1:-}; shift || true
case "$cmd" in
  build) $D g++ -O2 -std=c++17 -I/src/common -I/src/include -I/src/ggml/include -I/src/vendor tools/llama_chat_oracle.cpp \
           -o out/llama_chat_oracle -L/lb -l:libllama-common.so.1 -l:libllama.so.1 -l:libggml.so.1 -l:libggml-base.so.1 ;;
  grammar|mask|parse|pieces) $D out/llama_chat_oracle $MODEL $cmd "$@" ;;
  *) echo "usage: $0 build | grammar BODY | mask SPEC | parse BODY TEXT"; exit 1 ;;
esac

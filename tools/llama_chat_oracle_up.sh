#!/usr/bin/env bash
# Chat / grammar / parser oracle against llama.cpp UPSTREAM master (Qwen4 path; tools/llama_chat_oracle_up.cpp). CPU only,
# vocabulary only: no GPU, no VRAM. The upstream libraries are copied once from the llama-upstream image to
# out/llama-upstream/app (LLAMA_UP_IMAGE, default: the newest local llama-upstream:master-* image); headers from
# LLAMA_UP_SRC (default: $LLAMA_SRC_UP or ../llama.cpp-master), which must be the same commit.
#   tools/llama_chat_oracle_up.sh build
#   tools/llama_chat_oracle_up.sh apply BODY.json | mask SPEC.json | parse BODY.json TEXT [stream] | pieces | tokenize TEXTS.json
#   (paths relative to the repository root; MODEL = $XTX_Q4_MODEL, the Qwen4 GGUF inside /models)
set -euo pipefail
cd "$(dirname "$0")/.."
. tools/env.sh
MODEL=${XTX_Q4_MODEL:-/models/unsloth/Qwen4-35B-A3B-GGUF/UD-IQ3_XXS/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf}
SRC=${LLAMA_UP_SRC:-${LLAMA_SRC_UP:-$PWD/../llama.cpp-master}}
IMG=${LLAMA_UP_IMAGE:-$(docker images --format '{{.Repository}}:{{.Tag}}' 'llama-upstream' | grep ':master-' | head -1)}
LIB=out/llama-upstream/app
cmd=${1:-}; shift || true
case "$cmd" in
  build)
    rm -rf $LIB; mkdir -p out/llama-upstream
    cid=$(docker create "$IMG"); docker cp "$cid:/app/." $LIB > /dev/null; docker rm "$cid" > /dev/null
    echo "$IMG" > out/llama-upstream/image.txt
    docker run --rm --user $(id -u):$(id -g) -e HOME=/tmp -v $PWD:/w -v $SRC:/src:ro -w /w $XTX_IMAGE \
      g++ -O2 -std=c++17 -I/src/common -I/src/include -I/src/ggml/include -I/src/vendor tools/llama_chat_oracle_up.cpp \
      -o out/llama_chat_oracle_up -L/w/$LIB -l:libllama-common.so.1 -l:libllama.so.1 -l:libggml.so.1 -l:libggml-base.so.1
    echo "built out/llama_chat_oracle_up against $IMG ($(git -C $SRC log --oneline -1))" ;;
  apply|apply-cases|mask|parse|pieces|tokenize)
    docker run --rm -i --user $(id -u):$(id -g) -e HOME=/tmp -e LD_LIBRARY_PATH=/app --entrypoint /w/out/llama_chat_oracle_up \
      -v $PWD:/w -v $XTX_MODELS:/models:ro -w /w "$(cat out/llama-upstream/image.txt)" $MODEL $cmd "$@" ;;
  *) echo "usage: $0 build | apply BODY | mask SPEC | parse BODY TEXT [stream] | pieces | tokenize TEXTS"; exit 1 ;;
esac

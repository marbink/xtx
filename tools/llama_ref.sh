#!/usr/bin/env bash
# CPU-only llama.cpp oracle (libraries from $LLAMA_BIN, headers from $LLAMA_SRC): no GPU device is passed to the
# container, so it never touches VRAM. XTX_REF_NO_REPACK=1: no CPU weight repacking (the weights stay in the mmap of the
# GGUF). REF_MEM=13g: a hard memory cap of the container (RAM and swap together: docker --memory = --memory-swap), so a
# large model cannot push the host into swap; the page cache of the GGUF counts in it and is reclaimed inside the cap.
# REF_NAME=NAME: the container name (a watchdog can stop it). NGL=99 tools/llama_ref.sh run ... = same probe fully on the GPU (needs ~13 GiB of free VRAM). See tools/llama_ref_probe.cpp.
#   tools/llama_ref.sh build
#   tools/llama_ref.sh tok "text"
#   tools/llama_ref.sh run OUTDIR names id0 id1 ...      (OUTDIR relative to the repository root, e.g. out/ref)
#   tools/llama_ref.sh gen N id0 id1 ...                 (greedy, top-1/top-2 margins per step)
set -euo pipefail
cd "$(dirname "$0")/.."
. tools/env.sh
MODEL=$XTX_MODEL
GPU=""; [ -n "${NGL:-}" ] && GPU="$XTX_GPU -e NGL=$NGL"
[ -n "${XTX_REF_NO_REPACK:-}" ] && GPU="$GPU -e XTX_REF_NO_REPACK=1"
[ -n "${REF_MEM:-}" ] && GPU="$GPU --memory=$REF_MEM --memory-swap=$REF_MEM"
[ -n "${REF_NAME:-}" ] && GPU="$GPU --name $REF_NAME"
D="docker run --rm $GPU --user $(id -u):$(id -g) -e HOME=/tmp -e LD_LIBRARY_PATH=/lb:/opt/rocm/lib
   -v $PWD:/w -v $XTX_MODELS:/models:ro -v $LLAMA_BIN:/lb:ro
   -v $LLAMA_SRC/include:/lli:ro -v $LLAMA_SRC/ggml/include:/li:ro -w /w $XTX_IMAGE"
cmd=${1:-}; shift || true
case "$cmd" in
  build) $D g++ -O2 -std=c++17 -I/lli -I/li tools/llama_ref_probe.cpp -o out/llama_ref_probe -L/lb -l:libllama.so.1 -l:libggml.so.1 -l:libggml-base.so.1 ;;
  tok)   $D out/llama_ref_probe $MODEL tok "$@" ;;
  run)   $D out/llama_ref_probe $MODEL run "$@" ;;
  gen)   $D out/llama_ref_probe $MODEL gen "$@" ;;
  *) echo "usage: $0 build | tok TEXT | run OUTDIR names ids... | gen N ids..."; exit 1 ;;
esac

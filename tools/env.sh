# Shared settings for build.sh, run.sh and the scripts in tools/ (sourced, not executed). Every value can be overridden
# from the environment. Paths are host paths unless stated otherwise.
#
#   XTX_IMAGE    ROCm dev container image with hipcc (gfx1100), rocprofv3, g++, python3 + numpy, curl. The Rust toolchain
#                lives in ./rust-home (mounted at /rh), so the image needs no Rust. Default: xtx-dev
#   XTX_MODELS   host directory with the GGUF files, mounted read-only at /models. Default: ./models
#   XTX_Q4_MODEL model path INSIDE the container (the GPU test tiers and tools use it). Default: the UD-IQ3_XXS file of the
#                unsloth Qwen4-35B-A3B-GGUF repository under /models (first split)
#   XTX_MODEL    model path INSIDE the container for the older tools and tools/xtx_serve.sh. Default: $XTX_Q4_MODEL
#   XTX_RENDER   DRM render node of the GPU. Default: /dev/dri/renderD128 (groups of /dev/kfd and the node are added)
#   XTX_PYENV    optional host site-packages dir (e.g. numpy for the image's python3), mounted at /pyenv ($PYENV_VOL)
#   LLAMA_BIN    llama.cpp ROCm build used as reference/oracle: directory with llama-server and the shared libraries
#                (libllama.so.1, libggml*.so.1, libllama-common.so.1). Needed only by the llama.cpp comparison steps.
#   LLAMA_SRC    llama.cpp source tree matching LLAMA_BIN (headers, common/, vendor/) for the oracle probes.
#   LLAMA_IMAGE  image that runs $LLAMA_BIN/llama-server (needs the ROCm runtime). Default: $XTX_IMAGE
#   GGUF_PY      gguf-py directory (from llama.cpp) for the Python checks. Default: $LLAMA_SRC/gguf-py
#   CORPUS       comma-separated host text files used as real-text filler (depth benchmarks, draft-vocab counting);
#                each file is mounted read-only at /corpus/<i>.txt and passed BY PATH (never printed).
#   REPLAY_SET   host path of a replay set (JSON list of recorded chat-completion requests; used by the replay tools).
#   BENCH_DIR    external replay harness directory with replay_speed.py / replay_eval.py (not part of this repository).
# Optional machine-local overrides (not tracked by git): tools/env.local.sh is sourced first, so it can set any of the
# variables below (and RANK, BENCH_DIR, ...) without touching tracked files.
_xtx_local="$(dirname "${BASH_SOURCE[0]}")/env.local.sh"; [ -f "$_xtx_local" ] && . "$_xtx_local"
XTX_IMAGE=${XTX_IMAGE:-xtx-dev}
XTX_MODELS=${XTX_MODELS:-$PWD/models}
XTX_Q4_MODEL=${XTX_Q4_MODEL:-/models/unsloth/Qwen4-35B-A3B-GGUF/UD-IQ3_XXS/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf}
XTX_MODEL=${XTX_MODEL:-$XTX_Q4_MODEL}
XTX_RENDER=${XTX_RENDER:-/dev/dri/renderD128}
XTX_PYENV=${XTX_PYENV:-}
PYENV_VOL=""; [ -n "$XTX_PYENV" ] && PYENV_VOL="-v $XTX_PYENV:/pyenv:ro"
LLAMA_BIN=${LLAMA_BIN:-$PWD/../llama.cpp/build/bin}
LLAMA_SRC=${LLAMA_SRC:-$PWD/../llama.cpp}
LLAMA_IMAGE=${LLAMA_IMAGE:-$XTX_IMAGE}
GGUF_PY=${GGUF_PY:-$LLAMA_SRC/gguf-py}
REPLAY_SET=${REPLAY_SET:-}
# replay set -> container mount at /replay.json ($REPLAY_VOL; for the tools that read it inside the container)
REPLAY_VOL=""; [ -n "$REPLAY_SET" ] && REPLAY_VOL="-v $(realpath "$REPLAY_SET"):/replay.json:ro"
BENCH_DIR=${BENCH_DIR:-}
XTX_GPU="--device /dev/kfd --device $XTX_RENDER --group-add $(stat -c %g /dev/kfd 2>/dev/null || echo video) --group-add $(stat -c %g "$XTX_RENDER" 2>/dev/null || echo render)"
# CORPUS -> container mounts ($CORPUS_VOLS) and the comma-separated container paths ($FILLER; $FILLER1 = first file only)
CORPUS_VOLS=""; FILLER=""; _i=0
IFS=, read -r -a _corpus <<< "${CORPUS:-}"
for _f in "${_corpus[@]}"; do
  _i=$((_i + 1)); CORPUS_VOLS="$CORPUS_VOLS -v $(realpath "$_f"):/corpus/$_i.txt:ro"; FILLER="${FILLER:+$FILLER,}/corpus/$_i.txt"
done
FILLER1=${FILLER%%,*}
CORPUS1=${_corpus[0]:-}
need_corpus() { [ -n "$FILLER" ] || { echo "$0: set CORPUS=file1[,file2] (real-text filler files)" >&2; exit 1; }; }
need_replay() { [ -n "$REPLAY_SET" ] && [ -f "$REPLAY_SET" ] || { echo "$0: set REPLAY_SET=<replay set JSON>" >&2; exit 1; }; }
need_bench() { [ -n "$BENCH_DIR" ] && [ -f "$BENCH_DIR/replay_speed.py" ] || { echo "$0: set BENCH_DIR=<dir with replay_speed.py / replay_eval.py>" >&2; exit 1; }; }

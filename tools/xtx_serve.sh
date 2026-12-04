#!/usr/bin/env bash
# xtx server in the dev image ($XTX_IMAGE, tools/env.sh), with a llama-server-style command line (the same flags a
# llama-server for this model would get; xtx accepts them). Dockerfile-less: binary, kernels and the Rust-free runtime come from this directory (built by ./build.sh).
#   tools/xtx_serve.sh                      foreground on :8080 (Ctrl-C stops)
#   Recommended (best measured, README "Recommended configuration"):
#     XTX_DRAFT_VOCAB=32768 XTX_DRAFT_VOCAB_FILE=none tools/xtx_serve.sh
#                                           = MTP 3, f16 KV, adaptive 32k draft head learned online from a cold start,
#                                           counts persisted under XTX_DRAFT_STATE_DIR; leave XTX_IC, XTX_NT and
#                                           XTX_PREFETCH unset (the default Infinity Cache policy is the measured best)
#   XTX_DETACH=1 XTX_NAME=xtx XTX_PORT=8080 tools/xtx_serve.sh [extra xtx flags]   detached container (docker logs NAME)
#   XTX_MTP=N                               MTP draft tokens per round (default 3; 0 = plain decoding)
#   XTX_KV=q8_0 tools/xtx_serve.sh          KV cache type for K and V (-ctk/-ctv, default f16; q8_0 = llama.cpp q8_0 blocks
#                                           with the Hadamard rotation as llama.cpp, ~1.3 GiB less VRAM at ctx 131072)
#   XTX_DRAFT_VOCAB=32768 tools/xtx_serve.sh   Opt 5 reduced MTP draft vocabulary (default unset = full vocabulary, as
#                                           llama.cpp):      drafts over the top N ids of XTX_DRAFT_VOCAB_FILE (default
#                                           out/opt5/draft_vocab.bin, made by `xtx draft-vocab`, see DESIGN.md Opt 5;
#                                           path relative to this directory); XTX_DRAFT_FULL_STEPS=K keeps the full head
#                                           for the first K draft steps of a round. Outputs are unchanged (verification
#                                           uses the full head); only acceptance and speed change.
#   Opt 6 (with XTX_DRAFT_VOCAB set): XTX_DRAFT_ADAPTIVE=on|off (default on: the server learns the ranking from the ids
#                                           it emits, re-ranking between requests; off = static Opt 5 head);
#                                           XTX_DRAFT_VOCAB_FILE=none = no seed ranking (cold start from the id order);
#                                           XTX_DRAFT_HALFLIFE / XTX_DRAFT_REBUILD_EVERY / XTX_DRAFT_PROMPT_WEIGHT (tokens);
#                                           XTX_DRAFT_STATE_DIR=DIR (default out/state; none = no persistence): mounted
#                                           read-write at /state, counts kept in /state/draft_vocab.counts (aggregate
#                                           u32 id -> f32 counts only, no text), saved every 65536 counted tokens and on
#                                           docker stop (SIGTERM). Compose: volumes [<dir>:/state] +
#                                           --draft-vocab 32768 --draft-vocab-state /state/draft_vocab.counts
# Compose equivalent (example service):
#   image: $XTX_IMAGE
#   devices: [/dev/kfd, /dev/dri/renderD128]   group_add: [<gid of /dev/kfd>, <gid of the render node>]   working_dir: /w
#   volumes: [<this repository>:/w:ro, <models>:/models:ro]      restart: unless-stopped
#   healthcheck: curl -fs localhost:8080/health   (503 while loading, 500 after a fatal GPU error: the process also exits 3)
#   volumes (adaptive draft head): + [<state dir>:/state]   (read-write; the learned counts survive restarts)
#   command: ./target/release/xtx serve -m /models/unsloth/Qwen3.6-35B-A3B-MTP-GGUF/Qwen3.6-35B-A3B-UD-IQ3_XXS.gguf
#            --spec-type draft-mtp --spec-draft-n-max 3 --alias qwen3.6-35b-a3b --host 0.0.0.0 --port 8080 -ngl 99 -lm dio
#            -c 131072 -fa on -np 1 -ub 2048 -b 2048 -ctk f16 -ctv f16 --cache-ram 1024 --jinja --vram-limit-mb 20480
#            --draft-vocab 32768 --draft-adaptive on --draft-vocab-state /state/draft_vocab.counts
# All flags: ./run.sh ./target/release/xtx serve --help
set -euo pipefail
cd "$(dirname "$0")/.."
. tools/env.sh
PORT=${XTX_PORT:-8080}; NAME=${XTX_NAME:-xtx-serve}
ARGS="serve -m $XTX_MODEL --spec-type draft-mtp --spec-draft-n-max ${XTX_MTP:-3}
      --alias qwen3.6-35b-a3b --host 0.0.0.0 --port $PORT -ngl 99 -lm dio -c 131072 -fa on -np 1 -ub 2048 -b 2048 -ctk ${XTX_KV:-f16} -ctv ${XTX_KV:-f16}
      --cache-ram 1024 --jinja --log-requests"
VOLS=""
if [ -n "${XTX_DRAFT_VOCAB:-}" ] && [ "${XTX_DRAFT_VOCAB}" != 0 ]; then
  ARGS="$ARGS --draft-vocab $XTX_DRAFT_VOCAB --draft-full-steps ${XTX_DRAFT_FULL_STEPS:-0} --draft-adaptive ${XTX_DRAFT_ADAPTIVE:-on}"
  DVF=${XTX_DRAFT_VOCAB_FILE:-out/opt5/draft_vocab.bin}
  [ "$DVF" != none ] && ARGS="$ARGS --draft-vocab-file $DVF"
  [ -n "${XTX_DRAFT_HALFLIFE:-}" ] && ARGS="$ARGS --draft-halflife $XTX_DRAFT_HALFLIFE"
  [ -n "${XTX_DRAFT_REBUILD_EVERY:-}" ] && ARGS="$ARGS --draft-rebuild-every $XTX_DRAFT_REBUILD_EVERY"
  [ -n "${XTX_DRAFT_PROMPT_WEIGHT:-}" ] && ARGS="$ARGS --draft-prompt-weight $XTX_DRAFT_PROMPT_WEIGHT"
  SD=${XTX_DRAFT_STATE_DIR:-$PWD/out/state}
  if [ "${XTX_DRAFT_ADAPTIVE:-on}" = on ] && [ "$SD" != none ]; then
    mkdir -p "$SD"; VOLS="-v $(cd "$SD" && pwd):/state"; ARGS="$ARGS --draft-vocab-state /state/draft_vocab.counts"
  fi
fi
D=""; [ "${XTX_DETACH:-0}" = 1 ] && D="-d --name $NAME" || D="--rm -it"
exec docker run $D --user $(id -u):$(id -g) $XTX_GPU \
  -p $PORT:$PORT -v $PWD:/w:ro $VOLS -v $XTX_MODELS:/models:ro -w /w $XTX_IMAGE ./target/release/xtx $ARGS "$@"

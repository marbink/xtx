#!/usr/bin/env bash
# M4 steps that need the whole GPU. Needs the GPU free of other workloads (this script never stops other
# containers). Non-interactive; every step has a timeout and a failing step does not
# stop the others. Results: out/m4_full/ (steps.log, summary.md, per-step logs, telemetry.tsv, vram_<step>.txt);
# replay JSON goes to $O/replay/.
# Usage: tools/m4_full_gpu.sh [steps]   default: "parity depth xserve llama summary"
#   parity : 22 prompts (tools/m4_prompts + ~8k/~32k-token prompts cut from the first CORPUS file by path) x 256
#            greedy tokens: xtx non-MTP (--margins) vs xtx MTP3 (exact identity) vs llama.cpp (fetched in 'llama')
#   depth  : xtx depth-bench MTP3 / no-MTP / MTP3 draft-vocab 32k (depth 0 only), real-text ids (CORPUS
#            files), depths 0/65536/126976, chunk 2048, gen 128, 5 reps + 1 warmup; ids dumped for llama
#   xserve : xtx serve (ctx 131072, ub 2048, mtp 3, cache-ram 1024) + replay_speed x2 + replay_eval x2
#   llama  : llama-server reference build, reference flags + MTP3 (--jinja --spec-type draft-mtp --spec-draft-n-max 3, f16 KV,
#            ub 2048): parity fetch, depth with the same ids, replay_speed x2 + replay_eval x2
#   summary: out/m4_full/summary.md (tools/m4_summary.py)
# The GPU sampler (tools/gpu_sampler.sh) runs through all steps and attributes VRAM/clock samples to the step name.
set -uo pipefail
cd "$(dirname "$0")/.."
STEPS=${1:-"parity depth xserve llama summary"}
case " $STEPS " in *" parity "*|*" depth "*) need_corpus;; esac
case " $STEPS " in *" xserve "*|*" llama "*) need_bench;; esac
. tools/env.sh
M=$XTX_MODEL
O=out/m4_full; mkdir -p $O; chmod 700 $O
RES=$O/replay; mkdir -p "$RES"
GPU="$XTX_GPU"
# xtx in the dev container, CORPUS files mounted read-only (corpus files are passed by path, never printed)
XRUN="docker run --rm --user $(id -u):$(id -g) $GPU -e HOME=/rh -v $PWD/rust-home:/rh -v $PWD:/w -v $XTX_MODELS:/models:ro $CORPUS_VOLS -w /w $XTX_IMAGE"
X="$XRUN ./target/release/xtx"
BUD="--budget-mb 23000"
FILLER=$FILLER
log() { echo "[$(date +%T)] $*" | tee -a $O/steps.log; }
step() { echo "$1" > $O/.step; }
reap() { docker ps -q --filter ancestor=$XTX_IMAGE | xargs -r docker kill > /dev/null 2>&1; }
run() { local t=$1 name=$2; shift 2; step "$name"; log "start $name"; timeout --kill-after=30 "$t" "$@" > "$O/$name.txt" 2>&1; local rc=$?
        log "end $name rc=$rc"; { [ $rc = 124 ] || [ $rc = 137 ]; } && reap; step idle; return 0; }
wait_health() { local url=$1 n=$2; for i in $(seq 1 $n); do curl -fsS $url/health > /dev/null 2>&1 && return 0; sleep 5; done; return 1; }

step start
tools/gpu_sampler.sh $O/telemetry.tsv $O/.step & SAMPLER=$!
trap 'kill $SAMPLER 2>/dev/null; docker rm -f xtx-m4-serve xtx-m4-llama > /dev/null 2>&1' EXIT
log "steps: $STEPS; results dir $RES; vram used now $(( $(cat /sys/class/drm/card*/device/mem_info_vram_used | head -1) / 1048576 )) MiB"
[ -x target/release/xtx ] || ./build.sh > $O/build.txt 2>&1
step idle; sleep 5

# ---------------------------------------------------------------- parity (xtx side)
if [[ " $STEPS " == *" parity "* ]]; then
  mkdir -p $O/prompts; chmod 700 $O/prompts
  cp tools/m4_prompts/* $O/prompts/
  # long prompts cut from the CORPUS files by path only (deleted again at the end of the script)
  [ -n "$CORPUS1" ] && python3 - "$CORPUS1" "$O/prompts" <<'EOF'
import sys
t = open(sys.argv[1], encoding='utf-8', errors='replace').read()
for name, n in (('L1_8k', 28000), ('L2_32k', 112000)):
    open(f'{sys.argv[2]}/{name}.nothink.txt', 'w').write('Summarize what the following source code does, file by file:\n\n' + t[:n])
EOF
  P=$(ls $O/prompts/* | paste -sd, -)
  run 3600 gen_plain sh -c "$X generate $M $BUD --ctx 65536 --ub 2048 --n 256 --ignore-eos --margins --prompt-file $P | grep -v '^generated text:'"
  run 3600 gen_mtp3 sh -c "$X generate $M $BUD --ctx 65536 --ub 2048 --n 256 --ignore-eos --mtp 3 --prompt-file $P | grep -v '^generated text:'"
fi

# ---------------------------------------------------------------- depth (xtx)
if [[ " $STEPS " == *" depth "* ]]; then
  run 5400 xtx_depth_mtp3 $X depth-bench $M $BUD --ctx 131072 --ub 2048 --depths 0,65536,126976 --chunk 2048 --gen 128 --reps 5 --warmup 1 --mtp 3 --filler-text $FILLER --dump-ids $O/depth_ids.json
  run 5400 xtx_depth_plain $X depth-bench $M $BUD --ctx 131072 --ub 2048 --depths 0,65536,126976 --chunk 2048 --gen 128 --reps 5 --warmup 1 --filler-text $FILLER
  run 1800 xtx_depth_mtp3_dv32k $X depth-bench $M $BUD --ctx 131072 --ub 2048 --depths 0 --chunk 2048 --gen 128 --reps 5 --warmup 1 --mtp 3 --draft-vocab 32768 --filler-text $FILLER
fi

# ---------------------------------------------------------------- xtx serve + replay
replay() {  # engine url
  local e=$1 url=$2
  for r in 1 2; do
    run 7200 replay_speed_${e}_$r sh -c "cd $BENCH_DIR && python3 replay_speed.py --url $url --label m4-$e-r$r --out $RES"
    run 10800 replay_eval_${e}_$r sh -c "cd $BENCH_DIR && python3 replay_eval.py --url $url --model x --label m4-$e-r$r --out $RES | grep -v '^\[m4'"
  done
}
if [[ " $STEPS " == *" xserve "* ]]; then
  docker rm -f xtx-m4-serve > /dev/null 2>&1
  step xtx_serve_load; log "start xtx serve on :18081"
  docker run -d --name xtx-m4-serve --user $(id -u):$(id -g) $GPU -e HOME=/rh -v $PWD/rust-home:/rh -v $PWD:/w -v $XTX_MODELS:/models:ro \
    -w /w -p 18081:18081 $XTX_IMAGE ./target/release/xtx serve $M --port 18081 --ctx 131072 --ub 2048 --mtp 3 --cache-ram 1024 $BUD > /dev/null
  if wait_health http://localhost:18081 120; then
    log "xtx serve healthy"; step xtx_serve_idle; sleep 15
    curl -fsS localhost:18081/health > $O/xtx_health_idle.json
    replay xtx http://localhost:18081
    curl -fsS localhost:18081/health > $O/xtx_health.json
  else log "xtx serve NOT healthy"; fi
  docker logs xtx-m4-serve > $O/xtx_server.log 2>&1; docker rm -f xtx-m4-serve > /dev/null 2>&1; step idle; log "xtx serve stopped"
fi

# ---------------------------------------------------------------- llama.cpp reference build, MTP3
if [[ " $STEPS " == *" llama "* ]]; then
  docker rm -f xtx-m4-llama > /dev/null 2>&1
  step llama_load; log "start llama-server (reference flags, MTP3) on :18080"
  docker run -d --name xtx-m4-llama $GPU --security-opt seccomp=unconfined --ipc host -p 18080:18080 -e LD_LIBRARY_PATH=/engine-bin \
    -v $XTX_MODELS:/models:ro -v $LLAMA_BIN:/engine-bin:ro --entrypoint /engine-bin/llama-server \
    $LLAMA_IMAGE -m $M --host 0.0.0.0 --port 18080 -ngl 99 -lm dio -c 131072 -fa on -np 1 --jinja --cache-ram 1024 \
    -ctk f16 -ctv f16 -ub 2048 -b 2048 --spec-type draft-mtp --spec-draft-n-max 3 > $O/llama_container.txt 2>&1
  if wait_health http://localhost:18080 120; then
    log "llama-server healthy"; step llama_idle; sleep 15
    [ -f $O/gen_plain.txt ] && run 3600 llama_parity python3 tools/m4_parity.py fetch $O/gen_plain.txt $O/ref_llama http://localhost:18080 256
    [ -f $O/depth_ids.json ] && run 7200 llama_depth_mtp3 python3 tools/llama_depth.py --url http://localhost:18080 --ids $O/depth_ids.json \
        --label llama.cpp-MTP3 --depths 0,65536,126976 --chunk 2048 --gen 128 --reps 5 --warmup 1 --json $O/llama_depth_mtp3.json
    replay llama http://localhost:18080
  else log "llama-server NOT healthy"; fi
  docker logs xtx-m4-llama > $O/llama_server.log 2>&1; docker rm -f xtx-m4-llama > /dev/null 2>&1; step idle; log "llama-server stopped"
fi

# ---------------------------------------------------------------- summary
if [[ " $STEPS " == *" summary "* ]]; then
  [ -f $O/gen_plain.txt ] && python3 tools/m4_parity.py compare $O/gen_plain.txt $O/gen_mtp3.txt $O/ref_llama > $O/parity.txt 2>&1
  rm -rf $O/prompts   # derived from the CORPUS files
  kill $SAMPLER 2>/dev/null
  python3 tools/m4_summary.py $O > /dev/null 2>&1 || log "summary failed"
  log "done; summary in $O/summary.md"
  grep -h "RESULT\|identity\|xtx-vs-llama" $O/*.txt 2>/dev/null | tee -a $O/steps.log
fi

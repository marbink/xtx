#!/usr/bin/env bash
# Qwen4 N1 window: n-gram (prompt lookup) drafting gated against MTP2 (XTX_Q4_NGRAM=1, src/ngdraft.rs, docs/QWEN4.md 24).
# Identity first, then alternating-process speed. Needs the WHOLE GPU (aborts if more than XTX_MAX_USED_MB, default 3072,
# of VRAM is in use at start; never stops containers it did not start). Steps (default "ident serve_ident speed replay"):
#   ident        XTX_CHECK=1 xtx generate on the 21 prompts (tools/m4_prompts + tools/q6_prompts), 128 greedy tokens, --mtp 2:
#                --mtp-force (plain ids + forced-draft rollbacks; also --mtp 4: B = 5 rows, partial accepts of 4 drafts), real MTP drafts, XTX_Q4_NGRAM=1 (gated), XTX_Q4_NGRAM=1 with
#                XTX_Q4_NGRAM_GATE=always (every proposal verified: stress); every id list must equal plain greedy
#   serve_ident  xtx serve MTP2 off vs on (separate processes): tools/n1_serve_ident.py (greedy, seeded sampling, penalties,
#                forced tool-call grammar; synthetic prompts): every output identical
#   speed        the 21 prompts, REPS alternating processes off / on (xtx generate --mtp 2, no checks): decode tok/s, tokens per
#                round, accepted-length histogram of the n-gram rounds, n-gram share of the rounds
#   replay       REPS alternating xtx serve processes off / on; each: $BENCH_DIR/replay_speed.py + replay_eval.py (unchanged,
#                by path; private data stays in $O/replay) -> TG / PP, draft acceptance, quality metrics, n-gram counters
#                (/health ngram) per process
# Server flags as tools/q8_window.sh (-c 131072 -ub 2048 --spec-draft-n-max 2 ...). Cap CAP_MIN (default 180) minutes.
# Env: NO_BUILD=1 (skip ./build.sh), REPLAY_SET, BENCH_DIR (tools/env.sh), REPS (3), N1_ENV (extra env for the "on" runs, e.g. "XTX_Q4_NGRAM_COST=6.65,0.61,8.9"),
#      XTX_Q4_MODEL. WINDOW_TEST=1: plumbing test next to other GPU workloads (<= 1.2 GiB, partial model, numbers meaningless).
# Usage: tools/n1_window.sh [steps]
set -uo pipefail
cd "$(dirname "$0")/.."
. tools/env.sh
STEPS=${1:-"ident serve_ident speed replay"}
TEST=${WINDOW_TEST:-0}
M=${XTX_Q4_MODEL:-/models/unsloth/Qwen4-35B-A3B-GGUF/UD-IQ3_XXS/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf}
O=out/n1w/window-$(date +%Y%m%d-%H%M); [ $TEST = 1 ] && O=$O-test
mkdir -p $O/replay; chmod 700 $O $O/replay
REPS=${REPS:-3}; CAP_MIN=${CAP_MIN:-180}; N=128
T0=$(date +%s); DEADLINE=$((T0 + CAP_MIN * 60))
PX=18093; NX=xtx-n1-serve
CTX=131072; LIMIT=""
B="--budget-mb 23500"
FLAGS="-ngl 99 -fa on -c $CTX -t 4 -lm dio -np 1 -ub 2048 -b 2048 -ctk f16 -ctv f16 --cache-ram 1024 --jinja --spec-draft-n-max 2"
XSERVE="$B"; TENV=""
if [ $TEST = 1 ]; then
  REPS=1; N=24; LIMIT="--limit 1"; TENV="XTX_Q4_TEST_VOCAB=16384"; B="--budget-mb 1150 --layers 3 --stream"
  FLAGS="-c 32768 -ub 128 -b 128 -np 1 --cache-ram 1024 --jinja --spec-draft-n-max 2"; XSERVE="--budget-mb 1150 --layers 0,3 --stream"
fi
has() { [[ " $STEPS " == *" $1 "* ]]; }
log() { echo "[$(date +%T)] $*" | tee -a $O/steps.log; }
left() { echo $((DEADLINE - $(date +%s))); }
budget() { local l=$(( $(left) - 120 )); [ $l -lt 60 ] && { echo 0; return; }; echo $(( $1 < l ? $1 : l )); }
CARD=$(ls -d /sys/class/drm/card*/device 2>/dev/null | while read -r d; do [ -f "$d/mem_info_vram_used" ] && echo "$d" && break; done)
used=$(( $(cat $CARD/mem_info_vram_used) >> 20 ))
if [ $TEST != 1 ] && [ $used -gt ${XTX_MAX_USED_MB:-3072} ]; then
  echo "n1_window: $used MiB of VRAM in use - another GPU workload running? (stop it first; this script never does)"; exit 2; fi
cleanup() { docker rm -f $NX > /dev/null 2>&1; }
trap cleanup EXIT
run() {  # NAME CAP cmd...: timeout, output -> $O/NAME.txt; never aborts the window
  local name=$1 t; t=$(budget $2); shift 2
  [ $t = 0 ] && { log "skip $name (cap ${CAP_MIN} min)"; return 1; }
  local t0; t0=$(date +%s); log "start $name (timeout ${t}s)"
  timeout --kill-after=20 $t "$@" > $O/$name.txt 2>&1; local rc=$?
  log "end $name rc=$rc$([ $rc = 124 ] && echo ' TIMEOUT') in $(( $(date +%s) - t0 )) s"
  return $rc
}
wait_health() { for i in $(seq 1 $2); do curl -fsS $1/health > /dev/null 2>&1 && return 0; sleep 3; done; return 1; }
log "n1 window $O: HEAD $(git rev-parse --short HEAD)$(git diff --quiet HEAD -- src kernels || echo '+dirty'); VRAM used at start $used MiB; steps: $STEPS; REPS $REPS cap $CAP_MIN min; on-env: ${N1_ENV:-none}"
[ "${NO_BUILD:-0}" = 1 ] || ./build.sh > $O/build.txt 2>&1 || { log "build FAILED (see $O/build.txt)"; exit 1; }
# xtx serve TAG ENV...: on :$PX with the window flags; ENV = "VAR=val" strings given to the container
upx() {
  local tag=$1; shift
  local e=""; for v in "$@"; do e="$e -e $v"; done
  docker rm -f $NX > /dev/null 2>&1
  log "start xtx serve $tag: $FLAGS --spec-type draft-mtp $XSERVE; env: $*"
  docker run -d --name $NX --user $(id -u):$(id -g) $XTX_GPU $e -p 127.0.0.1:$PX:$PX -v $PWD:/w:ro -v $XTX_MODELS:/models:ro -w /w \
    $XTX_IMAGE ./target/release/xtx serve -m $M --host 0.0.0.0 --port $PX $FLAGS --spec-type draft-mtp $XSERVE --log-requests > /dev/null
  wait_health http://127.0.0.1:$PX 400 && return 0
  log "xtx serve $tag NOT healthy"; docker logs $NX 2>&1 | tail -5 >> $O/steps.log; return 1
}
downx() { curl -fsS 127.0.0.1:$PX/health > $O/health_$1.json 2>/dev/null; docker logs $NX > $O/serve_$1.log 2>&1; docker stop -t 10 $NX > /dev/null 2>&1; docker rm -f $NX > /dev/null 2>&1; }
ONENV=(${N1_ENV:-})

PLIST=$(ls tools/m4_prompts/*.txt tools/q6_prompts/*.txt); [ $TEST = 1 ] && PLIST="tools/m4_prompts/k01_fib.txt tools/q6_prompts/q03_mutex.chat.txt"
PROMPTS=$(echo $PLIST | tr ' ' '\n' | sed 's|^|/w/|' | paste -sd,)
GEN="./target/release/xtx generate $M --ctx 8192 $B --prompt-file $PROMPTS --auto-chat --n $N --ignore-eos --mtp 2"

if has ident; then
  run ident_force 1800 ./run.sh env XTX_CHECK=1 $TENV $GEN --mtp-force
  run ident_force4 1800 ./run.sh env XTX_CHECK=1 $TENV ${GEN/--mtp 2/--mtp 4} --mtp-force
  run ident_mtp 1800 ./run.sh env XTX_CHECK=1 $TENV $GEN
  run ident_ng 1800 ./run.sh env XTX_CHECK=1 XTX_Q4_NGRAM=1 $TENV $GEN
  run ident_ngalways 1800 ./run.sh env XTX_CHECK=1 XTX_Q4_NGRAM=1 XTX_Q4_NGRAM_GATE=always XTX_Q4_NGRAM_KMIN=1 $TENV $GEN
  python3 tools/n1_summary.py $O --ident | tee -a $O/steps.log
fi

if has serve_ident; then
  ok=1
  for mode in off on; do
    envs=(); [ $mode = on ] && envs=(XTX_Q4_NGRAM=1 XTX_Q4_NGRAM_GATE=always XTX_Q4_NGRAM_KMIN=1 "${ONENV[@]}")
    [ $mode = off ] && envs=(XTX_Q4_NGRAM=0)
    if upx ident_$mode "${envs[@]}"; then run si_$mode 1800 python3 tools/n1_serve_ident.py collect http://127.0.0.1:$PX $O/si_$mode.json --n $([ $TEST = 1 ] && echo 24 || echo 96); fi
    downx ident_$mode
  done
  run si_cmp 60 python3 tools/n1_serve_ident.py compare $O/si_off.json $O/si_on.json
  cat $O/si_cmp.txt | tee -a $O/steps.log
fi

if has speed; then
  for r in $(seq 1 $REPS); do
    run speed_off_$r 1800 ./run.sh env XTX_Q4_NGRAM=0 $TENV $GEN
    run speed_on_$r 1800 ./run.sh env XTX_Q4_NGRAM=1 "${ONENV[@]}" $TENV $GEN
  done
fi

if has replay; then
  need_replay; need_bench
  for r in $(seq 1 $REPS); do
    for mode in off on; do
      envs=(XTX_Q4_NGRAM=0); [ $mode = on ] && envs=(XTX_Q4_NGRAM=1 "${ONENV[@]}")
      if upx replay_${mode}_$r "${envs[@]}"; then
        run rs_${mode}_$r 2400 sh -c "cd $BENCH_DIR && python3 replay_speed.py --url http://127.0.0.1:$PX --label n1-$mode-r$r --out $PWD/$O/replay $LIMIT"
        run re_${mode}_$r 2400 sh -c "cd $BENCH_DIR && python3 replay_eval.py --url http://127.0.0.1:$PX --model x --label n1-$mode-r$r --out $PWD/$O/replay $LIMIT | grep -v '^\[n1'"
      fi
      downx replay_${mode}_$r
    done
  done
fi

python3 tools/n1_summary.py $O > $O/summary_stdout.txt 2>&1 || log "summary failed (see $O/summary_stdout.txt)"
log "done in $(( ($(date +%s) - T0) / 60 )) min; summary $O/summary.md"

#!/usr/bin/env bash
# Qwen4 Q8b full-GPU window (docs/QWEN4.md section 18): sampled serving (section 16) and the host-RAM prompt cache +
# anchors (section 17) on the whole model, ~60-75 min. Needs the WHOLE GPU (aborts above XTX_MAX_USED_MB, default 3072,
# of VRAM in use at start; never stops containers it did not start). Steps (default "ident sample serve cache soak
# replay"; each with a timeout; a failing step is logged and the window goes on; hard cap CAP_MIN, default 80 min):
#   ident   XTX_CHECK=1 generate on the 21 prompts, 128 greedy tokens, --mtp 2 --mtp-force and --mtp 2: ids vs plain greedy
#   sample  xtx q4-sample-test (full model, resident, MTP 2): seeded plain vs MTP identity, forced drafts under sampling,
#           token frequencies vs the chain distribution of the prefill / verify logits; 2 settings
#   serve   tools/q8b_serve_check.py against: the previous build (PREV, default 61964c6 = the Q8b window build, which
#           samples; built by tools/build_rev.sh into out/q8b/old-PREV: greedy + seeded reference; PREV=3fb3419 = the Q8 build,
#           greedy-only, its sampled checks fail by design), this build MTP2 (greedy (+ seeded) identical to the previous build; sampled seeded determinism,
#           different seeds differ, sampled tool calls valid), this build MTP0 cold (no prompt cache: greedy AND seeded
#           sampled outputs identical to MTP2)
#   cache   tools/q8b_cache_check.py (interleaved multi-turn agent conversations sharing a long head): on the MTP2 server
#           with --cache-ram 1024 and --anchor-save-min 512 (the short synthetic turns would stay under the default 2048
#           save threshold; host hits, TTFT, restore cost) and on the cold MTP0 server (reference): greedy outputs identical
#   soak    tools/q7_serve_test.sh $SOAK full: protocol tests + 300-request soak (VRAM flat, RssAnon growth <= --cache-ram
#           + 76 MB, host cache <= budget) + forced-grammar MTP2 vs MTP0; forced-grammar outputs vs the Q8 window's reference
#   replay  xtx serve with the Q8 flags (now with the host cache: --cache-ram 1024), REPS x (replay_speed + replay_eval),
#           default (greedy) settings: speed and quality vs the Q8 window (BASE) and the previous q8b window (BASE_B);
#           equal-work lines (prefilled tokens and prompt time per request: replay PP alone is not comparable when the
#           cache prefills fewer tokens, docs/QWEN4.md section 19); /health prompt-cache counters, per-save times
# Short confirmation of the Q8c host-save fix (~30 min): tools/q8b_window.sh "serve cache soak replay"
# Server flags as Q8: -ngl 99 -fa on -c 131072 -t 4 -lm dio -np 1 -ub 2048 -b 2048 -ctk f16 -ctv f16 --cache-ram 1024
#   --jinja --spec-type draft-mtp --spec-draft-n-max 2.
# A sampler records the device VRAM every 2 s (peak per step in steps.log / summary.md).
# Privacy: the replay set is read BY PATH by the tools; replay outputs stay in $O/replay (never committed).
# Env: REPLAY_SET, BENCH_DIR (tools/env.sh), REPS (2), SOAK (300), CAP_MIN (80), BASE (Q8 window dir for the comparison),
#   XTX_Q4_MODEL. WINDOW_TEST=1: plumbing on partial models next to other GPU workloads (<= 1.2 GiB; numbers meaningless).
# Usage: tools/q8b_window.sh [steps]
set -uo pipefail
cd "$(dirname "$0")/.."
. tools/env.sh
STEPS=${1:-"ident sample serve cache soak replay"}
TEST=${WINDOW_TEST:-0}
M=${XTX_Q4_MODEL:-/models/unsloth/Qwen4-35B-A3B-GGUF/UD-IQ3_XXS/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf}
O=out/q8b/window-$(date +%Y%m%d-%H%M); [ $TEST = 1 ] && O=$O-test
mkdir -p $O/replay; chmod 700 $O $O/replay
REPS=${REPS:-2}; SOAK=${SOAK:-300}; CAP_MIN=${CAP_MIN:-80}; N=128; NS=${NS:-1000}
BASE=${BASE:-$(ls -d out/q8w/window-2026* 2>/dev/null | grep -v test | tail -1)}
BASE_B=${BASE_B:-$(ls -d out/q8b/window-2026* 2>/dev/null | grep -v test | grep -vx "$O" | tail -1)}
T0=$(date +%s); DEADLINE=$((T0 + CAP_MIN * 60))
PX=18093; NX=xtx-q8b-serve; LIMIT=""
FLAGS="-ngl 99 -fa on -c 131072 -t 4 -lm dio -np 1 -ub 2048 -b 2048 -ctk f16 -ctv f16 --cache-ram 1024 --jinja"
B="--budget-mb 23500"; GEN_B="--budget-mb 23500"; TENV=""; CHK=""; CACHE_ARGS="--convs 3 --turns 4 --words 1500"; SMP_LAYERS=""
if [ $TEST = 1 ]; then
  N=16; NS=300; REPS=1; SOAK=${SOAK_TEST:-10}; LIMIT="--limit 1"
  TENV="XTX_Q4_TEST_VOCAB=16384"; GEN_B="--budget-mb 1150 --layers 3 --stream"; SMP_LAYERS="--layers 3"
  FLAGS="-c 32768 -ub 256 -b 256 -np 1 --cache-ram 256 --jinja"; B="--budget-mb 1150 --layers 0,3 --stream"
  CHK="--forced"; CACHE_ARGS="--convs 3 --turns 3 --words 600"
fi
has() { [[ " $STEPS " == *" $1 "* ]]; }
log() { echo "[$(date +%T)] $*" | tee -a $O/steps.log; }
left() { echo $((DEADLINE - $(date +%s))); }
budget() { local l=$(( $(left) - 120 )); [ $l -lt 60 ] && { echo 0; return; }; echo $(( $1 < l ? $1 : l )); }
CARD=$(ls -d /sys/class/drm/card*/device 2>/dev/null | while read -r d; do [ -f "$d/mem_info_vram_used" ] && echo "$d" && break; done)
used=$(( $(cat $CARD/mem_info_vram_used) >> 20 ))
if [ $TEST != 1 ] && [ $used -gt ${XTX_MAX_USED_MB:-3072} ]; then
  echo "q8b_window: $used MiB of VRAM in use - another GPU workload running? (stop it first; this script never does)"; exit 2; fi
( while :; do echo "$(date +%s) $(( $(cat $CARD/mem_info_vram_used 2>/dev/null || echo 0) >> 20 ))"; sleep 2; done ) > $O/vram.samples &
SAMPLER=$!
cleanup() { kill $SAMPLER 2>/dev/null; docker rm -f $NX > /dev/null 2>&1; }
trap cleanup EXIT
vram_peak() { awk -v from="$1" '$1 >= from { if ($2 > m) m = $2 } END { print m + 0 }' $O/vram.samples; }
run() {
  local name=$1 t; t=$(budget $2); shift 2
  [ $t = 0 ] && { log "skip $name (cap ${CAP_MIN} min)"; return 1; }
  local t0; t0=$(date +%s); log "start $name (timeout ${t}s)"
  timeout --kill-after=20 $t "$@" > $O/$name.txt 2>&1; local rc=$?
  log "end $name rc=$rc$([ $rc = 124 ] && echo ' TIMEOUT') in $(( $(date +%s) - t0 )) s; VRAM peak $(vram_peak $t0) MiB"
  return $rc
}
wait_health() { for i in $(seq 1 $2); do curl -fsS $1/health > /dev/null 2>&1 && return 0; sleep 3; done; return 1; }
log "q8b window $O: BASE_B $BASE_B; HEAD $(git rev-parse --short HEAD)$(git diff --quiet HEAD -- src kernels || echo '+dirty'); VRAM used at start $used MiB; steps: $STEPS; REPS $REPS SOAK $SOAK cap $CAP_MIN min; baseline $BASE"
./build.sh > $O/build.txt 2>&1 || { log "build FAILED (see $O/build.txt)"; exit 1; }
# the previous build (reference of the serve step): binary + kernels of PREV (default 61964c6 = the Q8b window build)
PREV=${PREV:-61964c6}; OLD=out/q8b/old-$PREV
# PREV without sampling (the Q8 build 3fb3419): compare greedy outputs only
CMPMODE="--greedy-only-compare"; git merge-base --is-ancestor f564900 $PREV 2>/dev/null && CMPMODE=""
has serve && { tools/build_rev.sh $PREV $OLD > $O/build_prev.txt 2>&1 || log "build of $PREV FAILED (serve step without the previous-build reference)"; }

# xtx serve in a container on :$PX. upx TAG BIN_DIR extra-flags... (BIN_DIR: . = this build, $OLD = the previous one)
upx() {
  local tag=$1 dir=$2; shift 2
  docker rm -f $NX > /dev/null 2>&1
  local t0; t0=$(date +%s); log "start xtx serve $tag ($dir): $FLAGS $B $*"
  docker run -d --name $NX --user $(id -u):$(id -g) $XTX_GPU -p 127.0.0.1:$PX:$PX -v $PWD:/w:ro -v $XTX_MODELS:/models:ro -w /w/$dir \
    $XTX_IMAGE ./$([ $dir = . ] && echo target/release/xtx || echo xtx) serve -m $M --host 0.0.0.0 --port $PX $FLAGS $B --log-requests "$@" > /dev/null
  if wait_health http://127.0.0.1:$PX 400; then
    curl -fsS 127.0.0.1:$PX/health > $O/health_$tag.json 2>/dev/null; log "xtx serve $tag ready; VRAM peak at load $(vram_peak $t0) MiB"; return 0; fi
  log "xtx serve $tag NOT healthy"; docker logs $NX 2>&1 | tail -5 >> $O/steps.log; return 1
}
downx() { curl -fsS 127.0.0.1:$PX/health > $O/health_$1_end.json 2>/dev/null; docker logs $NX > $O/serve_$1.log 2>&1; docker stop -t 10 $NX > /dev/null 2>&1; docker rm -f $NX > /dev/null 2>&1; }
URL=http://127.0.0.1:$PX

# ---------------------------------------------------------------- ident (engine-level greedy identity)
PLIST=$(ls tools/m4_prompts/*.txt tools/q6_prompts/*.txt); [ $TEST = 1 ] && PLIST="tools/m4_prompts/k01_fib.txt tools/q6_prompts/q03_mutex.chat.txt"
PROMPTS=$(echo $PLIST | tr ' ' '\n' | sed 's|^|/w/|' | paste -sd,)
if has ident; then
  for mode in force2 mtp2; do
    MF="--mtp 2"; [ $mode = force2 ] && MF="--mtp 2 --mtp-force"
    run ident_$mode 900 ./run.sh env XTX_CHECK=1 $TENV ./target/release/xtx generate $M --ctx 8192 $GEN_B --prompt-file $PROMPTS --auto-chat --n $N --ignore-eos $MF
  done
fi

# ---------------------------------------------------------------- sample (distribution + seeded identity, engine level)
if has sample; then
  SB="--ctx 4096 --budget-mb 23500"; [ $TEST = 1 ] && SB="--ctx 1024 --budget-mb 1150"
  run sample_a 1200 ./run.sh env XTX_CHECK=1 $TENV ./target/release/xtx q4-sample-test $M $SMP_LAYERS $SB --samples $NS --mtp 2 \
    --temp 0.6 --top-k 8 --top-p 0.9 --min-p 0.02 --repeat-penalty 1.2 --presence-penalty 0.5 --frequency-penalty 0.2
  run sample_b 1200 ./run.sh env XTX_CHECK=1 $TENV ./target/release/xtx q4-sample-test $M $SMP_LAYERS $SB --samples $NS --mtp 2 \
    --temp 1.0 --top-k 40 --top-p 0.95 --min-p 0.05
fi

# ---------------------------------------------------------------- serve (sampled serving, greedy identity) + cache
SC="python3 tools/q8b_serve_check.py $URL $CHK"
CC="python3 tools/q8b_cache_check.py $URL $CACHE_ARGS"
if has serve || has cache; then
  if has serve && [ -x $OLD/xtx ]; then
    if upx old $OLD --spec-type draft-mtp --spec-draft-n-max 2; then run serve_old 900 $SC --save $O/ref_old.json; fi; downx old
  fi
  if upx mtp2 . --spec-type draft-mtp --spec-draft-n-max 2 --anchor-save-min 512; then
    if has serve; then
      if [ -s $O/ref_old.json ]; then run serve_mtp2 900 $SC --save $O/ref_mtp2.json --compare $O/ref_old.json $CMPMODE
      else run serve_mtp2 900 $SC --save $O/ref_mtp2.json; fi
    fi
    has cache && run cache_mtp2 1200 $CC --save $O/cache_mtp2.json --json $O/cache_mtp2_stats.json --expect-host-hits
  fi
  downx mtp2
  if upx mtp0cold . --spec-type none --cache-ram 0 --snapshots 0 --anchors off; then
    has serve && [ -s $O/ref_mtp2.json ] && run serve_mtp0cold 900 $SC --compare $O/ref_mtp2.json
    has cache && [ -s $O/cache_mtp2.json ] && run cache_cold 1200 $CC --compare $O/cache_mtp2.json --json $O/cache_cold_stats.json
  fi
  downx mtp0cold
fi

# ---------------------------------------------------------------- soak (q7 full: protocol, 300-request soak, VRAM + host RAM)
if has soak; then
  [ -s out/q7/grammar_ref.json ] && cp out/q7/grammar_ref.json $O/grammar_ref_before.json
  if [ $TEST = 1 ]; then run soak 3600 ./run.sh sh tools/q7_serve_test.sh $SOAK dev
  else run soak 2400 ./run.sh sh tools/q7_serve_test.sh $SOAK full; fi
  cp out/q7/serve_test_*.log $O/ 2>/dev/null
  if [ $TEST != 1 ] && [ -s $O/grammar_ref_before.json ] && [ -s out/q7/grammar_ref.json ]; then
    python3 -c 'import json,sys; a=json.load(open(sys.argv[1])); b=json.load(open(sys.argv[2])); print(("PASS" if a==b else "FAIL")+" forced-grammar greedy outputs identical to the previous window (%d requests)" % len(a))' \
      $O/grammar_ref_before.json out/q7/grammar_ref.json | tee $O/grammar_vs_before.txt | tee -a $O/steps.log
  fi
fi

# ---------------------------------------------------------------- replay (default greedy settings, the Q8 flags)
if has replay; then
  need_replay; need_bench
  if upx replay . --spec-type draft-mtp --spec-draft-n-max 2; then
    for r in $(seq 1 $REPS); do
      run rs_X_$r 1200 sh -c "cd $BENCH_DIR && python3 replay_speed.py --url $URL --label q8b-X-r$r --out $PWD/$O/replay $LIMIT"
      run re_X_$r 1200 sh -c "cd $BENCH_DIR && python3 replay_eval.py --url $URL --model x --label q8b-X-r$r --out $PWD/$O/replay $LIMIT | grep -v '^\[q8'"
    done
    curl -fsS 127.0.0.1:$PX/health > $O/health_X_replay_end.json 2>/dev/null
  fi
  downx replay
fi

python3 tools/q8_summary.py $O $([ $TEST = 1 ] && echo --test) > $O/summary_stdout.txt 2>&1 || log "replay summary failed (see $O/summary_stdout.txt)"
python3 tools/q8b_summary.py $O "$BASE" "$BASE_B" > $O/summary_q8b_stdout.txt 2>&1 || log "q8b summary failed (see $O/summary_q8b_stdout.txt)"
log "done in $(( ($(date +%s) - T0) / 60 )) min; summary $O/summary.md"

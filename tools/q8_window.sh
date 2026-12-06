#!/usr/bin/env bash
# Qwen4 Q8 full-GPU window (docs/QWEN4.md section Q8): xtx vs llama.cpp upstream master on the same Qwen4 GGUF, with the
# command line of a long-running agent server. Needs the WHOLE GPU: stop the other GPU users first (this script never
# stops containers it did not start; it aborts if more than XTX_MAX_USED_MB, default 3072, of VRAM is in use at start).
# Steps (default "ident depth serve replay"; each step has a timeout, a failing step is logged and the window continues):
#   ident   XTX_CHECK=1 xtx generate on the 21 prompts (tools/m4_prompts + tools/q6_prompts, *.txt), 128 greedy tokens:
#           --mtp 2 --mtp-force (plain decode + forced drafts with rejections) and --mtp 2 (real drafts): token ids of
#           every prompt must equal plain greedy
#   depth   real text (token ids of the first CORPUS file, llama.cpp tokenizer, ~140k ids; the SAME ids for every engine):
#           a) xtx decode-bench plain + MTP2 at 2048 / 32768 / 131072 (PP = median of warm prefills, TG median of runs)
#           b) tools/llama_depth.py (cached D-token prefix + a new 2048-token chunk + 128 greedy tokens, 1 warmup +
#              DREPS reps, medians) at 2048 / 32768 / ~127k against: xtx serve (MTP2), llama-server --spec-type none,
#              llama-server --spec-type draft-mtp; all servers with the same flags (below)
#   serve   tools/q7_serve_test.sh 300 full: server protocol tests + 300-request flat-VRAM soak on the full model (MTP2),
#           then the forced-grammar outputs of MTP2 vs MTP0 (identical required)
#   replay  per engine (xtx serve, llama-server; same flags): REPS x ($BENCH_DIR/replay_speed.py + replay_eval.py, full
#           set, unchanged scripts) and tools/replay_diag.py
# Server flags (both engines): -m M -ngl 99 -fa on -c 131072 -t 4 -lm dio -np 1 -ub 2048 -b 2048 -ctk f16 -ctv f16
#   --cache-ram 1024 --jinja --spec-type draft-mtp --spec-draft-n-max 2 (xtx ignores -t/-lm/-fa/-ngl/-b/-ctk/-ctv/--jinja: same
#   semantics; --cache-ram: no host-RAM prompt cache for Qwen4 in xtx yet, device snapshots only)
# A sampler records the device VRAM every 2 s; the peak of every step goes to steps.log and summary.md.
# Privacy: the replay set and corpus are read BY PATH by the tools; replay outputs stay in $O/replay (never committed).
# Output: out/q8w/window-<date>/summary.md (tools/q8_summary.py), steps.log, per-step logs.
# Duration estimate (whole window, default steps): ~2.5 h (ident ~15 min, depth ~50 min, serve ~20 min, replay ~60 min);
# hard cap CAP_MIN (default 240) minutes.
# Env: NO_LLAMA=1 (skip every llama.cpp server step), REPLAY_SET, BENCH_DIR, CORPUS (tools/env.sh), LLAMA_Q4_IMAGE (llama.cpp upstream with qwen4exp; default the newest
# local llama-upstream:master-* image), REPS (3), DREPS (3), SOAK (300), CAP_MIN, XTX_Q4_MODEL.
# WINDOW_TEST=1: plumbing test next to other GPU workloads (<= 1.2 GiB): partial xtx model (generate / decode-bench: layer 3
#   streamed, 16k test LM head; servers: layers 0 + 3 streamed, real LM head, ctx 32768 for the replay prompts), the "llama" server is an xtx partial stand-in, 1 replay item, tiny depths; numbers meaningless.
# Usage: tools/q8_window.sh [steps]
set -uo pipefail
cd "$(dirname "$0")/.."
. tools/env.sh
STEPS=${1:-"ident depth serve replay"}
TEST=${WINDOW_TEST:-0}
M=${XTX_Q4_MODEL:-/models/unsloth/Qwen4-35B-A3B-GGUF/UD-IQ3_XXS/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf}
O=out/q8w/window-$(date +%Y%m%d-%H%M); [ $TEST = 1 ] && O=$O-test
mkdir -p $O/replay; chmod 700 $O $O/replay
REPS=${REPS:-3}; DREPS=${DREPS:-3}; SOAK=${SOAK:-300}; CAP_MIN=${CAP_MIN:-240}; N=128
T0=$(date +%s); DEADLINE=$((T0 + CAP_MIN * 60))
PX=18091; PL=18092; NX=xtx-q8-serve
CTX=131072; DEPTHS_DB="2048 32768 131072"; DEPTHS_S="2048,32768,126976"; NIDS=140000; LIMIT=""
B="--budget-mb 23500"
FLAGS="-ngl 99 -fa on -c $CTX -t 4 -lm dio -np 1 -ub 2048 -b 2048 -ctk f16 -ctv f16 --cache-ram 1024 --jinja --spec-draft-n-max 2"
XSERVE="$B"; TENV=""
if [ $TEST = 1 ]; then
  CTX=8192; DEPTHS_DB="512 2048"; DEPTHS_S="256,1024"; NIDS=6000; LIMIT="--limit 1"; REPS=1; DREPS=1; SOAK=${SOAK_TEST:-10}; N=16
  TENV="XTX_Q4_TEST_VOCAB=16384"; B="--budget-mb 1150 --layers 3 --stream"
  FLAGS="-c 32768 -ub 128 -b 128 -np 1 --cache-ram 1024 --jinja --spec-draft-n-max 2"; XSERVE="--budget-mb 1150 --layers 0,3 --stream"
fi
has() { [[ " $STEPS " == *" $1 "* ]]; }
log() { echo "[$(date +%T)] $*" | tee -a $O/steps.log; }
left() { echo $((DEADLINE - $(date +%s))); }
budget() { local l=$(( $(left) - 180 )); [ $l -lt 60 ] && { echo 0; return; }; echo $(( $1 < l ? $1 : l )); }
CARD=$(ls -d /sys/class/drm/card*/device 2>/dev/null | while read -r d; do [ -f "$d/mem_info_vram_used" ] && echo "$d" && break; done)
used=$(( $(cat $CARD/mem_info_vram_used) >> 20 ))
if [ $TEST != 1 ] && [ $used -gt ${XTX_MAX_USED_MB:-3072} ]; then
  echo "q8_window: $used MiB of VRAM in use - another GPU workload running? (stop it first; this script never does)"; exit 2; fi
( while :; do echo "$(date +%s) $(( $(cat $CARD/mem_info_vram_used 2>/dev/null || echo 0) >> 20 ))"; sleep 2; done ) > $O/vram.samples &
SAMPLER=$!
LNAME=""
cleanup() { kill $SAMPLER 2>/dev/null; docker rm -f $NX > /dev/null 2>&1; [ -n "$LNAME" ] && docker rm -f $LNAME > /dev/null 2>&1; }
trap cleanup EXIT
vram_peak() { awk -v from="$1" '$1 >= from { if ($2 > m) m = $2 } END { print m + 0 }' $O/vram.samples; }
# run NAME CAP cmd...: timeout, output -> $O/NAME.txt, rc + VRAM peak -> steps.log; never aborts the window
run() {
  local name=$1 t; t=$(budget $2); shift 2
  [ $t = 0 ] && { log "skip $name (cap ${CAP_MIN} min)"; return 1; }
  local t0; t0=$(date +%s); log "start $name (timeout ${t}s)"
  timeout --kill-after=20 $t "$@" > $O/$name.txt 2>&1; local rc=$?
  log "end $name rc=$rc$([ $rc = 124 ] && echo ' TIMEOUT') in $(( $(date +%s) - t0 )) s; VRAM peak $(vram_peak $t0) MiB"
  return $rc
}
wait_health() { for i in $(seq 1 $2); do curl -fsS $1/health > /dev/null 2>&1 && return 0; sleep 3; done; return 1; }
log "q8 window $O: HEAD $(git rev-parse --short HEAD)$(git diff --quiet HEAD -- src kernels || echo '+dirty'); VRAM used at start $used MiB; steps: $STEPS; REPS $REPS DREPS $DREPS SOAK $SOAK cap $CAP_MIN min"
./build.sh > $O/build.txt 2>&1 || { log "build FAILED (see $O/build.txt)"; exit 1; }
LIMG=${LLAMA_Q4_IMAGE:-$(docker images --format '{{.Repository}}:{{.Tag}}' 'llama-upstream' | grep ':master-' | head -1)}
LIMG=${LIMG:-ghcr.io/ggml-org/llama.cpp:server-rocm}
log "llama.cpp image: $LIMG ($(docker image inspect -f '{{.Created}}' $LIMG 2>/dev/null))"

# ---------------------------------------------------------------- servers
upx() {  # TAG extra-flags...: xtx serve, the window flags, on :$PX
  local tag=$1; shift
  docker rm -f $NX > /dev/null 2>&1
  local t0; t0=$(date +%s); log "start xtx serve $tag: $FLAGS --spec-type draft-mtp $XSERVE $*"
  docker run -d --name $NX --user $(id -u):$(id -g) $XTX_GPU -p 127.0.0.1:$PX:$PX -v $PWD:/w:ro -v $XTX_MODELS:/models:ro -w /w \
    $XTX_IMAGE ./target/release/xtx serve -m $M --host 0.0.0.0 --port $PX $FLAGS --spec-type draft-mtp $XSERVE --log-requests "$@" > /dev/null
  if wait_health http://127.0.0.1:$PX 400; then
    curl -fsS 127.0.0.1:$PX/health > $O/health_X_$tag.json 2>/dev/null; log "xtx serve $tag ready; VRAM peak at load $(vram_peak $t0) MiB"; return 0; fi
  log "xtx serve $tag NOT healthy"; docker logs $NX 2>&1 | tail -5 >> $O/steps.log; return 1
}
downx() { docker logs $NX > $O/serve_X_$1.log 2>&1; docker stop -t 10 $NX > /dev/null 2>&1; docker rm -f $NX > /dev/null 2>&1; }
upl() {  # SPEC (none|draft-mtp): llama.cpp upstream llama-server, the window flags, on :$PL (TEST: xtx partial stand-in)
  local st=$1 t0; t0=$(date +%s)
  [ "${NO_LLAMA:-0}" = 1 ] && { log "llama-server $st skipped (NO_LLAMA=1)"; return 1; }
  if [ $TEST = 1 ]; then
    LNAME=xtx-q8-llama-standin; docker rm -f $LNAME > /dev/null 2>&1
    local nd=""; [ $st = none ] && nd="--spec-type none"
    docker run -d --name $LNAME --user $(id -u):$(id -g) $XTX_GPU -p 127.0.0.1:$PL:$PL -v $PWD:/w:ro -v $XTX_MODELS:/models:ro -w /w \
      $XTX_IMAGE ./target/release/xtx serve -m $M --host 0.0.0.0 --port $PL $FLAGS $XSERVE $nd > /dev/null
  else
    log "start llama-server --spec-type $st: $FLAGS"
    PORT=$PL LLAMA_SERVER=1 LLAMA_Q4_IMAGE=$LIMG SAMPLE=10 tools/q4_llama_diag.sh $O/llama_$st 14400 -m $M --host 0.0.0.0 --port $PL \
      --spec-type $st $FLAGS > /dev/null 2>&1 &
    for i in $(seq 1 20); do [ -s $O/llama_$st.name ] && break; sleep 1; done
    LNAME=$(cat $O/llama_$st.name 2>/dev/null)
  fi
  if wait_health http://127.0.0.1:$PL 400; then log "llama-server $st ready; VRAM peak at load $(vram_peak $t0) MiB"; return 0; fi
  log "llama-server $st NOT healthy"; return 1
}
downl() {
  [ -n "$LNAME" ] || return 0
  [ $TEST = 1 ] && docker logs $LNAME > $O/serve_L_$1.log 2>&1
  docker stop -t 10 $LNAME > /dev/null 2>&1; docker rm -f $LNAME > /dev/null 2>&1; LNAME=""; sleep 3
}

# ---------------------------------------------------------------- ident
PLIST=$(ls tools/m4_prompts/*.txt tools/q6_prompts/*.txt); [ $TEST = 1 ] && PLIST="tools/m4_prompts/k01_fib.txt tools/q6_prompts/q03_mutex.chat.txt"
PROMPTS=$(echo $PLIST | tr ' ' '\n' | sed 's|^|/w/|' | paste -sd,)
if has ident; then
  for mode in force2 mtp2; do
    MF="--mtp 2"; [ $mode = force2 ] && MF="--mtp 2 --mtp-force"
    run ident_$mode 1800 ./run.sh env XTX_CHECK=1 $TENV ./target/release/xtx generate $M --ctx 8192 $B --prompt-file $PROMPTS --auto-chat --n $N --ignore-eos $MF
  done
  python3 tools/q8_summary.py $O --ident | tee -a $O/steps.log
fi

# ---------------------------------------------------------------- depth
IDS=$O/ids.txt
if has depth; then
  if [ $TEST = 1 ]; then ./run.sh ./target/release/xtx tokenize $M --file /w/docs/QWEN4.md > $IDS 2>/dev/null
  else need_corpus; tools/llama_q4_ref.sh tokf /corpus/1.txt /w/$IDS $NIDS > $O/tokf.txt 2>&1; fi
  python3 -c 'import json,sys; v=[int(x) for x in open(sys.argv[1]).read().split()]; json.dump(v, open(sys.argv[2], "w")); print(len(v))' $IDS $O/ids.json > $O/ids_n.txt 2>&1
  NI=$(cat $O/ids_n.txt 2>/dev/null || echo 0); log "depth ids: $NI (real text, llama.cpp tokenizer$([ $TEST = 1 ] && echo '; TEST: xtx tokenizer, docs'))"
  # the deepest server depth must leave room for 1 + DREPS + 2 chunks of 2048 new ids (tools/llama_depth.py)
  CH=2048; [ $TEST = 1 ] && CH=256
  DMAX=$(( NI - (DREPS + 3) * CH )); DS=""
  for d in ${DEPTHS_S//,/ }; do [ $d -le $DMAX ] && [ $((d + CH + N)) -lt $CTX ] && DS="$DS,$d"; done; DS=${DS#,}
  [ "$DS" = "${DEPTHS_S}" ] || log "depth: server depths limited by $NI ids / ctx: $DS"
  for d in $DEPTHS_DB; do
    [ $d -lt $NI ] || { log "skip decode-bench depth $d (only $NI ids)"; continue; }
    R=3; PR=3; [ $d -gt 40000 ] && { R=2; PR=2; }; [ $TEST = 1 ] && { R=1; PR=1; }
    run db_$d 2400 ./run.sh env $TENV ./target/release/xtx decode-bench $M --ctx $((CTX + 2048)) $B --ple on --n $N --tokens-file /w/$IDS \
      --prompt-len $d --ub $([ $TEST = 1 ] && echo 512 || echo 2048) --runs $R --pp-reps $PR --mtp 2
  done
  LD="python3 tools/llama_depth.py --ids $O/ids.json --depths $DS --chunk $CH --gen $N --reps $DREPS --warmup 1"
  if [ -n "$DS" ]; then
    if upx depth; then run ds_X 3600 $LD --url http://127.0.0.1:$PX --label xtx-mtp2 --json $O/ds_X.json; fi; downx depth
    for st in none draft-mtp; do
      if upl $st; then run ds_L_$st 3600 $LD --url http://127.0.0.1:$PL --label llama-$st --json $O/ds_L_$st.json; fi; downl depth_$st
    done
  fi
fi

# ---------------------------------------------------------------- serve tests + soak (full model)
if has serve; then
  if [ $TEST = 1 ]; then run serve 3600 ./run.sh sh tools/q7_serve_test.sh $SOAK dev
  else run serve 3600 ./run.sh sh tools/q7_serve_test.sh $SOAK full; fi
  cp out/q7/serve_test_*.log $O/ 2>/dev/null
fi

# ---------------------------------------------------------------- replay (same flags, same request sequence)
if has replay; then
  need_replay; need_bench
  measure() {  # ENGINE URL
    local e=$1 url=$2 r
    for r in $(seq 1 $REPS); do
      run rs_${e}_$r 2400 sh -c "cd $BENCH_DIR && python3 replay_speed.py --url $url --label q8-$e-r$r --out $PWD/$O/replay $LIMIT"
      run re_${e}_$r 2400 sh -c "cd $BENCH_DIR && python3 replay_eval.py --url $url --model x --label q8-$e-r$r --out $PWD/$O/replay $LIMIT | grep -v '^\[q8'"
    done
    run diag_$e 2400 python3 tools/replay_diag.py --url $url --set $REPLAY_SET --label $e --json $O/diag_$e.json $LIMIT
  }
  if upx replay; then measure X http://127.0.0.1:$PX; curl -fsS 127.0.0.1:$PX/health > $O/health_X_replay_end.json 2>/dev/null; fi
  downx replay
  if upl draft-mtp; then measure L http://127.0.0.1:$PL; fi
  downl replay
fi

python3 tools/q8_summary.py $O $([ $TEST = 1 ] && echo --test) > $O/summary_stdout.txt 2>&1 || log "summary failed (see $O/summary_stdout.txt)"
log "done in $(( ($(date +%s) - T0) / 60 )) min; summary $O/summary.md"

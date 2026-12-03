#!/usr/bin/env bash
# Final comparison window: llama.cpp reference build vs xtx (full draft vocabulary, adaptive 32k cold, adaptive 32k corpus-seeded),
# all with the reference command line: MTP3, ctx 131072, ub/b 2048, f16 KV, -np 1, --cache-ram 1024, --jinja, -lm dio.
# Needs the GPU free of other workloads: this script never stops other containers (its own containers: xtx-win-serve,
# xtx-win-llama, xtx-win-job) and aborts if more than XTX_MAX_USED_MB (default 3072) of VRAM is in use at start.
# Env (tools/env.sh): REPLAY_SET, BENCH_DIR, CORPUS, LLAMA_BIN, LLAMA_IMAGE. Hard cap CAP_MIN (default 180) minutes, every step has a timeout.
# Configurations (one server at a time):
#   L   llama-server reference build ($LLAMA_BIN/llama-server, image $LLAMA_IMAGE), the same flags
#   XF  xtx serve, full draft vocabulary (tools/xtx_serve.sh, XTX_DRAFT_VOCAB unset)
#   XA0 xtx serve, adaptive top 32768, cold start (no seed file), state learned ONLY on the odd half of the replay set:
#       start with an empty state dir -> LEARN_PASSES (default 2) odd-half passes with learning -> docker stop (SIGTERM saves
#       the state) -> restart from the state file (what a long-running server with a persistent state gets) ->
#       measurements with "xtx_draft_learn": false (the set stays the learned one; even half = held out)
#   XAC as XA0, seeded with the Opt 5 corpus ranking (out/opt5/draft_vocab.bin, built BY PATH from the CORPUS files
#       if missing)
# Per configuration (identical request sequence after load: L, XF and the restarted XA0/XAC start with a cold prompt cache):
#   even x REPS  tools/opt6_replay.py --parity even --eval: replay_speed + replay_eval scoring on the even (held-out) half
#   all  x REPS  the same on the full set (XA*: still no learning, so odd items are in-sample, even items held out)
#   diag         tools/replay_diag.py, full set (XA*: learning on from here)
#   real x REAL_REPS (default 1)  $BENCH_DIR/replay_speed.py + replay_eval.py unchanged on the full set (cross-check with
#                the historical numbers; XA*: learning on)
#   XF, L: tools/kv_probe.py probe (m4 prompts, greedy 32 tokens, top-20 logprobs) -> greedy xtx vs llama.cpp parity
#   XF, XA0, L, MTP0 server: tools/opt6_serve_test.py --prompts tools/m4_prompts (20 prompts, greedy 256): MTP vs plain
# Depth: xtx depth-bench MTP3, f16, depths 0/8k/32k/64k/127k, chunk 2048, gen 128, 5 reps + 1 warmup, real text
#   (CORPUS files by path): run 1 --draft-variants 0,32768 with the ranking exported from the XA0
#   learned state (xtx draft-vocab-export; [full] = XF, [32k] = XA0 ranking; ids dumped), run 2 the same with the XAC
#   ranking ([full] = XF second sample, [32k] = XAC ranking); L: tools/llama_depth.py with the identical ids.
# Soak: XA0 config restarted from a copy of the learned state, tools/m5_serve_test.py --soak 300 (protocol tests + 300
#   varied requests, VRAM flat), /draft-vocab before/after (re-ranks, max stall).
# VRAM: tools/gpu_sampler.sh through all steps (step names "CFG:step"), /health after load (xtx).
# Privacy: the replay set and corpus are read BY PATH by the tools; only aggregates are printed; replay JSON goes
# to out/final/window-<date>/replay/; learned states / rankings stay in out/final/window-<date>/ (never committed).
# Output: out/final/window-<date>/summary.md (tools/final_summary.py), steps.log, telemetry.tsv, per-step logs.
# Expected duration ~2 h (M6 / Opt 6 window timings: xtx full-set pass ~1.9 min, even half ~1.3 min, llama ~2.9 / ~1.5 min).
# XTX_WINDOW_TEST=1: plumbing test next to other GPU workloads on partial models (<= 1.2 GiB; L = an xtx partial server stand-in, 6 replay
# items, N = 4096, tiny depths, soak 20): numbers meaningless.
set -uo pipefail
cd "$(dirname "$0")/.."
. tools/env.sh
M=$XTX_MODEL
TEST=${XTX_WINDOW_TEST:-0}
need_replay; need_bench; need_corpus
STAMP=$(date +%Y%m%d-%H%M)
O=out/final/window-$STAMP; [ $TEST = 1 ] && O=$O-test
mkdir -p $O; chmod 700 out/final $O
RES=$O/replay; [ $TEST = 1 ] && RES=$O/results
REPS=${REPS:-3}; REAL_REPS=${REAL_REPS:-1}; LEARN_PASSES=${LEARN_PASSES:-2}; SOAK=${SOAK:-300}; CAP_MIN=${CAP_MIN:-180}
T0=$(date +%s); DEADLINE=$((T0 + CAP_MIN * 60))
DV=out/opt5/draft_vocab.bin; N=32768; LIMIT=""; PX=18081; PL=18080
NX=xtx-win-serve; NL=xtx-win-llama; NJ=xtx-win-job
GPU="$XTX_GPU"
DR="docker run --rm --name $NJ --user $(id -u):$(id -g) $GPU -v $PWD:/w -v $XTX_MODELS:/models:ro $CORPUS_VOLS -w /w $XTX_IMAGE"
# depth / serve geometry (test mode: partial model within 1.2 GiB next to other GPU workloads)
DEPTHS=0,8192,32768,65536,126976; DREPS=5; CHUNK=2048; DB_EXTRA="--budget-mb 23000 --ctx 131072 --ub 2048"; VL=""
TSERVE="--layers 2 --vocab-limit 16384 -c 32768 -ub 128 --budget-mb 1228 --cache-ram 200"
if [ $TEST = 1 ]; then
  N=4096; LIMIT="--limit 6"; DEPTHS=0,256; DREPS=2; CHUNK=256; DB_EXTRA="--budget-mb 1228 --layers 3 --vocab-limit 16384 --ctx 1024 --ub 64"
  VL="--vocab-limit 16384"; SOAK=${SOAK_TEST:-20}
fi
log() { echo "[$(date +%T)] $*" | tee -a $O/steps.log; }
left() { echo $((DEADLINE - $(date +%s))); }
st() { echo "$1" > $O/.step; }
used=$(( $(cat /sys/class/drm/card*/device/mem_info_vram_used | head -1) / 1048576 ))
if [ $TEST != 1 ] && [ $used -gt ${XTX_MAX_USED_MB:-3072} ]; then
  echo "final_window: $used MiB of VRAM in use - another GPU workload running? (stop it first; this script never does)"; exit 2; fi
for c in $NX $NL $NJ; do docker rm -f $c > /dev/null 2>&1; done
log "final window: working tree $(git rev-parse --short HEAD)$(git diff --quiet HEAD -- src kernels || echo '+dirty'); vram used at start $used MiB; REPS $REPS REAL_REPS $REAL_REPS LEARN_PASSES $LEARN_PASSES SOAK $SOAK cap $CAP_MIN min; results $RES"
./build.sh > $O/build.txt 2>&1 || { log "build FAILED (see $O/build.txt)"; exit 1; }
st idle
tools/gpu_sampler.sh $O/telemetry.tsv $O/.step & SAMPLER=$!
trap 'kill $SAMPLER 2>/dev/null; for c in $NX $NL $NJ; do docker rm -f $c > /dev/null 2>&1; done' EXIT
mkdir -p "$RES"; chmod 700 "$RES"

# step budget: min(cap, time left - 5 min reserved for the summary); skip when less than 60 s would be left
budget() { local l=$(( $(left) - 300 )); [ $l -lt 60 ] && { echo 0; return; }; echo $(( $1 < l ? $1 : l )); }
# run CAP NAME cmd...: host command with timeout, output -> $O/NAME.txt (step name for the VRAM sampler: $CUR:NAME)
CUR=prep
run() {
  local t=$(budget $1) name=$2; shift 2
  [ $t = 0 ] && { log "skip $CUR:$name (${CAP_MIN} min cap)"; return 0; }
  st "$CUR:$name"; log "start $CUR:$name"
  timeout --kill-after=20 $t "$@" > $O/$name.txt 2>&1; local rc=$?
  log "end $CUR:$name rc=$rc"; { [ $rc = 124 ] || [ $rc = 137 ]; } && docker rm -f $NJ > /dev/null 2>&1
  st "$CUR:idle"; return 0
}
wait_health() { for i in $(seq 1 $2); do curl -fsS $1/health > /dev/null 2>&1 && return 0; sleep 3; done; return 1; }
jget() { curl -fsS "$1" > "$2" 2>/dev/null || rm -f "$2"; }

# ---------------------------------------------------------------- corpus ranking (Opt 5; corpus by path, aggregates only)
if [ ! -s $DV ]; then
  run 600 vocab $DR sh -c "python3 tools/opt5_toolcalls.py --split A --n 60 --seed 1 > $O/cases_A.json && ./target/release/xtx draft-vocab $M --count $FILLER --prio-cases $O/cases_A.json --out $DV"
fi
[ -s $DV ] || { log "no $DV - abort"; exit 1; }

# ---------------------------------------------------------------- servers
# upx CFG STATE_DIR|none KEY=VAL...: xtx serve (reference command line via tools/xtx_serve.sh; test: partial model) on :$PX
upx() {
  local c=$1 sd=$2; shift 2
  docker rm -f $NX > /dev/null 2>&1
  CUR=$c; st "$c:load"; log "start xtx serve $c ($*; state $sd)"
  if [ $TEST = 1 ]; then
    local x="" vols=""
    for e in "$@"; do case $e in
      XTX_DRAFT_VOCAB=*) x="$x --draft-vocab ${e#*=}";; XTX_DRAFT_VOCAB_FILE=none) ;; XTX_DRAFT_VOCAB_FILE=*) x="$x --draft-vocab-file ${e#*=}";;
      XTX_DRAFT_ADAPTIVE=*) x="$x --draft-adaptive ${e#*=}";; XTX_MTP=*) x="$x --spec-draft-n-max ${e#*=}";; esac; done
    [ "$sd" != none ] && { vols="-v $(cd $sd && pwd):/state"; x="$x --draft-vocab-state /state/draft_vocab.counts"; }
    docker run -d --name $NX --user $(id -u):$(id -g) $GPU -p $PX:$PX -v $PWD:/w:ro $vols -v $XTX_MODELS:/models:ro -w /w $XTX_IMAGE \
      ./target/release/xtx serve -m $M --port $PX $TSERVE --log-requests $x > $O/serve_$c.container.txt 2>&1
  else
    env "$@" XTX_DRAFT_STATE_DIR=$sd XTX_NAME=$NX XTX_PORT=$PX XTX_DETACH=1 tools/xtx_serve.sh > $O/serve_$c.container.txt 2>&1
  fi
  if wait_health http://localhost:$PX 200; then
    st "$c:idle"; sleep 15; jget localhost:$PX/health $O/health_${c}_idle.json; jget localhost:$PX/draft-vocab $O/dv_${c}_idle.json; return 0
  fi
  log "xtx serve $c NOT healthy"; return 1
}
# upl: llama-server reference build, reference flags (test: an xtx partial server stand-in) on :$PL
upl() {
  docker rm -f $NL > /dev/null 2>&1
  CUR=L; st "L:load"; log "start llama-server L (reference build, same flags)$([ $TEST = 1 ] && echo ' - TEST: xtx partial stand-in')"
  if [ $TEST = 1 ]; then
    docker run -d --name $NL --user $(id -u):$(id -g) $GPU -p $PL:$PL -v $PWD:/w:ro -v $XTX_MODELS:/models:ro -w /w $XTX_IMAGE \
      ./target/release/xtx serve -m $M --port $PL $TSERVE --spec-draft-n-max 3 --log-requests > $O/serve_L.container.txt 2>&1
  else
    docker run -d --name $NL $GPU --security-opt seccomp=unconfined --ipc host -p $PL:$PL -e LD_LIBRARY_PATH=/engine-bin \
      -v $XTX_MODELS:/models:ro -v $LLAMA_BIN:/engine-bin:ro --entrypoint /engine-bin/llama-server \
      $LLAMA_IMAGE -m $M --spec-type draft-mtp --spec-draft-n-max 3 --alias qwen3.6-35b-a3b --host 0.0.0.0 --port $PL \
      -ngl 99 -lm dio -c 131072 -fa on -np 1 -ub 2048 -b 2048 -ctk f16 -ctv f16 --cache-ram 1024 --jinja > $O/serve_L.container.txt 2>&1
  fi
  if wait_health http://localhost:$PL 200; then st "L:idle"; sleep 15; return 0; fi
  log "llama-server L NOT healthy"; return 1
}
# down NAME CFG: keep the relevant log lines, stop (SIGTERM: xtx saves its draft-vocab state), remove
down() {
  docker stop -t 30 $1 > /dev/null 2>&1
  docker logs $1 > $O/server_$2.full.log 2>&1
  grep -E "VRAM|draft vocab|state|error|stopping|n_rot|KV self size|KV buffer|model buffer|compute buffer" $O/server_$2.full.log > $O/server_$2.log 2>/dev/null
  rm -f $O/server_$2.full.log
  docker rm -f $1 > /dev/null 2>&1; st idle; log "server $2 stopped"
}
# rp CFG TAG URL KIND [--no-learn]: one replay pass (speed + quality) on the even / odd half or the full set
rp() {
  local c=$1 tag=$2 url=$3 kind=$4; shift 4
  run 1200 rp_${c}_$tag python3 tools/opt6_replay.py --url $url --set $REPLAY_SET --label final-$c-$tag --out $RES --parity $kind --eval $LIMIT "$@"
  [ $url = http://localhost:$PX ] && { jget $url/health $O/health_${c}_$tag.json; jget $url/draft-vocab $O/dv_${c}_$tag.json; }
  return 0
}
# measure CFG URL [--no-learn]: the common measurement block (identical request sequence for every configuration)
measure() {
  local c=$1 url=$2; shift 2
  for r in $(seq 1 $REPS); do rp $c even$r $url even "$@"; done
  for r in $(seq 1 $REPS); do rp $c all$r $url all "$@"; done
  run 1200 diag_$c python3 tools/replay_diag.py --url $url --set $REPLAY_SET --label $c --json $O/diag_$c.json ${LIMIT}
  for r in $(seq 1 $REAL_REPS); do
    run 1200 real_speed_${c}_$r sh -c "cd $BENCH_DIR && python3 replay_speed.py --url $url --label final-$c-r$r --out $RES $LIMIT"
    run 1200 real_eval_${c}_$r sh -c "cd $BENCH_DIR && python3 replay_eval.py --url $url --model x --label final-$c-r$r --out $RES $LIMIT | grep -v '^\[final'"
  done
  [ $url = http://localhost:$PX ] && { jget $url/health $O/health_${c}_end.json; jget $url/draft-vocab $O/dv_${c}_end.json; }
  return 0
}
P=$(ls tools/m4_prompts/* | paste -sd, -)
ident() { run 900 ident_$1 python3 tools/opt6_serve_test.py $2 --prompts tools/m4_prompts --run $O/ident_$1.json; }
probe() { run 900 probe_$1 python3 tools/kv_probe.py probe --url $2 --prompts $P --n 32 --label $1 --out $O/probe_$1.json; }

# ---------------------------------------------------------------- XA0 / XAC: learn on the odd half, restart, measure
adaptive() {   # CFG SEED(none|file)
  local c=$1 seed=$2 sd=$O/state_$1
  rm -rf $sd; mkdir -p $sd; chmod 700 $sd
  local env="XTX_DRAFT_VOCAB=$N XTX_DRAFT_VOCAB_FILE=$seed XTX_DRAFT_ADAPTIVE=on"
  [ $(budget 1800) = 0 ] && { log "skip $c (cap)"; return 0; }
  if upx $c $sd $env; then
    for p in $(seq 1 $LEARN_PASSES); do rp $c learn$p http://localhost:$PX odd; done
  fi
  down $NX ${c}_learn
  [ -s $sd/draft_vocab.counts ] || { log "$c: no state saved - skip"; return 0; }
  cp $sd/draft_vocab.counts $O/$c.learned.counts
  local sf=""; [ $seed != none ] && sf="--draft-vocab-file $seed"
  run 300 export_$c $DR ./target/release/xtx draft-vocab-export $M --state $O/$c.learned.counts --draft-vocab $N $sf $VL --out $O/rank_$c.bin
  log "$c: $(grep draft-vocab-export $O/export_$c.txt)"
  if upx $c $sd $env; then
    log "$c restarted from the learned state: $(grep -o 'load set fnv [0-9a-f]*' <(docker logs $NX 2>&1) | head -1)"
    measure $c http://localhost:$PX --no-learn
    [ $c = XA0 ] && ident XA0 http://localhost:$PX
  fi
  down $NX $c
}
adaptive XA0 none
adaptive XAC $DV

# ---------------------------------------------------------------- depth (xtx: XF + learned rankings; ids for L)
CUR=depth
DB="./target/release/xtx depth-bench $M $DB_EXTRA --depths $DEPTHS --chunk $CHUNK --gen 128 --reps $DREPS --warmup 1 --mtp 3 -ctk f16 -ctv f16 --filler-text $FILLER"
if [ -s $O/rank_XA0.bin ]; then run 1800 depth_xa0 $DR $DB --draft-vocab-file $O/rank_XA0.bin --draft-variants 0,$N --dump-ids $O/depth_ids.json
else run 1800 depth_xa0 $DR $DB --dump-ids $O/depth_ids.json; fi
[ -s $O/rank_XAC.bin ] && run 1800 depth_xac $DR $DB --draft-vocab-file $O/rank_XAC.bin --draft-variants 0,$N

# ---------------------------------------------------------------- XF
if [ $(budget 1800) != 0 ] && upx XF none XTX_DRAFT_VOCAB=0; then
  measure XF http://localhost:$PX
  probe XF http://localhost:$PX
  ident XF http://localhost:$PX
fi
down $NX XF

# ---------------------------------------------------------------- L (llama.cpp reference build)
if [ $(budget 1800) != 0 ] && upl; then
  [ -s $O/depth_ids.json ] && run 1800 depth_L python3 tools/llama_depth.py --url http://localhost:$PL --ids $O/depth_ids.json --label L \
      --depths $DEPTHS --chunk $CHUNK --gen 128 --reps $DREPS --warmup 1 --json $O/depth_L.json
  measure L http://localhost:$PL
  probe L http://localhost:$PL
  ident L http://localhost:$PL
fi
down $NL L

# ---------------------------------------------------------------- plain decoding (identity reference)
if [ $(budget 600) != 0 ] && upx MTP0 none XTX_MTP=0; then ident MTP0 http://localhost:$PX; fi
down $NX MTP0

# ---------------------------------------------------------------- soak: XA0 config from a copy of the learned state
if [ -s $O/XA0.learned.counts ] && [ $(budget 1200) != 0 ]; then
  sd=$O/state_soak; rm -rf $sd; mkdir -p $sd; cp $O/XA0.learned.counts $sd/draft_vocab.counts
  if upx SOAK $sd XTX_DRAFT_VOCAB=$N XTX_DRAFT_VOCAB_FILE=none XTX_DRAFT_ADAPTIVE=on; then
    run 2400 soak python3 tools/m5_serve_test.py http://localhost:$PX --soak $SOAK --vram-tol-mb 16
    jget localhost:$PX/health $O/health_SOAK_end.json; jget localhost:$PX/draft-vocab $O/dv_SOAK_end.json
  fi
  down $NX SOAK
  rm -rf $sd
fi

# ---------------------------------------------------------------- summary
kill $SAMPLER 2>/dev/null
st done
python3 tools/final_summary.py $O $([ $TEST = 1 ] && echo --test) > $O/summary_stdout.txt 2>&1 || log "summary failed (see $O/summary_stdout.txt)"
log "done in $(( ($(date +%s) - T0) / 60 )) min; summary $O/summary.md"

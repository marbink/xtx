#!/usr/bin/env bash
# Tier 4: quick profile regression check with the integrated profiler (src/core/prof.rs, decode-bench --profile).
# One run = one decode-bench process: 4096-token prompt (real text, out/q6w/ids128k.txt), one profiled prefill, 64 plain
# greedy decode steps, MTP2 rounds with 2 drafts profiled (--profile-nd 2). Why this shape: 4096 tokens is the shortest
# depth where every prefill ub kind runs (two ub 2048 chunks) and the QSA indexer selects (depth > top-k); 64 steps give
# 64 samples per decode launch site; MTP2 is the default decode path. About 60 s per run, all 40 layers (the profile
# must show the real per-layer mix, and a partial model changes the MoE / attention share).
# The groups (role tags) and kernel families are summed per section and compared with tools/ref/prof_baseline.json by
# tools/prof_gate.py: a group fails when it is slower by more than 5 % AND more than 0.05 ms per token / round
# (1 ms per prefill). The profiler adds one stamp launch after every kernel: the absolute times are those of the
# profiled stream (attributed = kernel + one boundary); compare only with a baseline of the same method.
#
# Usage: tools/prof_gate.sh [--runs N] [--wait S] [--bin PATH] [--ids FILE] [--write-baseline] [--rel PCT] [-- ENV=VAL ...]
#   --runs N           runs (default 3; the median per group is compared, the noise max - min is printed)
#   --write-baseline   store the median of this run set as tools/ref/prof_baseline.json (explicit only; never silent)
# Exit: 0 pass, 1 regression, 2 run error, 3 GPU busy.
set -uo pipefail
cd "$(dirname "$0")/.."
. tools/env.sh
. tools/gpu_wait.sh
RUNS=3; WAIT=0; BIN=./target/release/xtx; IDS=out/q6w/ids128k.txt; WRITE=0; REL=5; EXTRA=()
OUT=out/gate/prof-$(date +%Y%m%d-%H%M%S)
while [ $# -gt 0 ]; do case "$1" in
  --runs) RUNS=$2; shift 2;; --wait) WAIT=$2; shift 2;; --bin) BIN=$2; shift 2;; --ids) IDS=$2; shift 2;;
  --write-baseline) WRITE=1; shift;; --rel) REL=$2; shift 2;; --out) OUT=$2; shift 2;; --) shift; EXTRA=("$@"); break;;
  *) echo "unknown option $1" >&2; exit 2;; esac; done
BASE=tools/ref/prof_baseline.json
[ -x "$BIN" ] && [ -f "$IDS" ] || { echo "need $BIN and $IDS" >&2; exit 2; }
mkdir -p "$OUT"
gpu_wait 23000 "$WAIT" || exit 3
echo "profile check: $(git rev-parse --short HEAD)$(git diff --quiet HEAD -- src kernels || echo '+dirty'), $RUNS run(s), env ${EXTRA[*]:-default}; GPU: $(gpu_status)"
for r in $(seq 1 "$RUNS"); do
  t0=$SECONDS
  timeout 600 ./run.sh env ${EXTRA[@]+"${EXTRA[@]}"} $BIN decode-bench "$XTX_Q4_MODEL" --ctx 8192 --budget-mb 23500 --ple on --n 64 \
    --tokens-file "/w/$IDS" --prompt-len 4096 --ub 2048 --runs 1 --pp-reps 1 --mtp 2 --profile-nd 2 --profile "/w/$OUT/prof_$r.json" > "$OUT/run_$r.txt" 2>&1
  rc=$?
  grep -qi 'out of memory' "$OUT/run_$r.txt" && { echo "run $r: hipMalloc out of memory: the GPU is busy, not an engine bug" >&2; exit 3; }
  [ $rc -eq 0 ] && [ -s "$OUT/prof_$r.json" ] || { echo "run $r failed (rc $rc): $OUT/run_$r.txt" >&2; tail -3 "$OUT/run_$r.txt" >&2; exit 2; }
  python3 tools/prof_gate.py extract "$OUT/prof_$r.json" "$OUT/run_$r.txt" "$OUT/g_$r.json" > /dev/null || exit 2
  echo "run $r: $((SECONDS - t0)) s"
done
python3 tools/prof_gate.py merge "$OUT/result.json" "$OUT"/g_*.json || exit 2
if [ $WRITE -eq 1 ]; then cp "$OUT/result.json" "$BASE"; echo "baseline written: $BASE"; exit 0; fi
[ -f "$BASE" ] || { echo "no baseline $BASE: run with --write-baseline first" >&2; exit 2; }
python3 tools/prof_gate.py compare "$OUT/result.json" "$BASE" --rel "$REL"

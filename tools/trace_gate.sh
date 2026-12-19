#!/usr/bin/env bash
# Launch trace gate (refactor safety, docs/TESTING.md): proves that a change did not change what runs on the GPU, and if
# it did, names the kernel. One `xtx decode-bench` process with XTX_LAUNCH_TRACE (src/trace.rs) records every kernel
# launch (name, grid, block, dynamic LDS, non-address arguments), copy, memset, host synchronisation, graph capture and
# graph replay: a 4096-token prompt (two prefill chunks of 2048: d0 and d2k), plain decode steps (hipGraph replays) and
# MTP2 rounds, 32 tokens each. tools/trace_compare.py expands the graph replays (execution order) and compares the
# graphs, the steady-state instance of each segment (decode step, q4 mtp2 round, prefill ub 2048 d0 / d2k) and the
# whole run stream.
#
# Usage: tools/trace_gate.sh capture|check|det [--tree DIR] [--bin PATH] [--ref-tree DIR] [--ref FILE] [--trace FILE]
#                            [--out DIR] [--wait S] [--bench-args "ARGS"] [--max-lines N] [-- ENV=VAL ...]
#   capture        trace the build of --tree and store the reference: the summary (--ref, default
#                  tools/ref/launch_trace.json: hashes and per-kernel counts of each segment and graph) and the full trace
#                  (out/trace/reference.txt, local, not in git: the operation lists for the detailed diff). Explicit only.
#   check          trace the build of --tree and compare it with the reference: the stored --ref, or with --ref-tree DIR a
#                  fresh trace of the build in DIR (run first, same settings: the A/B of two builds)
#   det            trace the build of --tree two times and compare the runs (the trace must be deterministic)
#   --ref FILE     reference summary (default tools/ref/launch_trace.json)
#   --tree DIR     build tree of the new build (default: this repository); binary DIR/--bin, kernels DIR/kernels, the
#                  process runs with DIR as working directory (DIR/run.sh, DIR/tools/env.local.sh as in tools/mtp_gate.sh)
#   --bin PATH     binary inside the tree (default target/release/xtx)
#   --ref-tree DIR build tree of the reference build. It must contain the trace hook (src/trace.rs): an older build writes
#                  no trace and the tool stops with exit 2.
#   --trace FILE   no GPU run for the new build: use this raw trace (check / capture)
#   --bench-args   extra decode-bench arguments of both builds (default: none; the KV cache is pinned to -ctk f16 -ctv q8_0)
#   ENV=VAL        extra environment of every run
# The token file is out/q6w/ids128k.txt of this repository; a tree without it gets a real copy (symbolic links outside the
# tree do not resolve in the container). Full traces stay under DIR/out/trace/ (local, about 3 MB each).
# Exit: 0 identical, 1 different, 2 run error, 3 GPU busy. Runtime: about 1.5 min per traced build (model load included).
set -uo pipefail
HERE=$(cd "$(dirname "$0")/.." && pwd)
cd "$HERE"
. tools/env.sh
. tools/gpu_wait.sh
. tools/tree_lib.sh
MODE=${1:-}; shift || true
TREE=$HERE; BIN=target/release/xtx; REFTREE=; REF=tools/ref/launch_trace.json; TRACE=; OUT=; WAIT=0; BARGS=; MAXL=60; EXTRA=()
while [ $# -gt 0 ]; do case "$1" in
  --tree) TREE=$2; shift 2;; --bin) BIN=${2#./}; shift 2;; --ref-tree) REFTREE=$2; shift 2;; --ref) REF=$2; shift 2;;
  --trace) TRACE=$2; shift 2;; --out) OUT=$2; shift 2;; --wait) WAIT=$2; shift 2;; --bench-args) BARGS=$2; shift 2;;
  --max-lines) MAXL=$2; shift 2;; --) shift; EXTRA=("$@"); break;; *) echo "unknown option $1" >&2; exit 2;; esac; done
case "$MODE" in capture|check|det) ;; *) sed -n 2,29p "$0"; exit 2;; esac
IDS=out/q6w/ids128k.txt
STAMP=$(date +%Y%m%d-%H%M%S)

# trace_run TREE OUTFILE: one traced decode-bench process of the build in TREE; the trace is written to OUTFILE (inside TREE)
trace_run() {
  local tree=$1 out=$2 rel log
  tree=$(realpath "$tree")
  tree_prep "$tree" "$BIN" "$IDS" || return 2
  case "$out" in "$tree"/*) ;; *) echo "trace file $out must be inside $tree" >&2; return 2;; esac
  rel=${out#"$tree"/}; log=${out%.txt}.log
  mkdir -p "$(dirname "$out")"; rm -f "$out"
  gpu_wait 23000 "$WAIT" || return 3
  local t0=$SECONDS
  (cd "$tree" && timeout 600 ./run.sh env XTX_LAUNCH_TRACE="/w/$rel" ${EXTRA[@]+"${EXTRA[@]}"} "$BIN" decode-bench "$XTX_Q4_MODEL" \
     --ctx 8192 --budget-mb 23500 --ple on --n 32 --tokens-file "/w/$IDS" --prompt-len 4096 --ub 2048 --runs 1 --pp-reps 0 \
     --mtp 2 -ctk f16 -ctv q8_0 $BARGS) > "$log" 2>&1
  local rc=$?
  grep -qi 'out of memory' "$log" && { echo "hipMalloc out of memory: the GPU is busy (another process), not an engine bug" >&2; return 3; }
  [ $rc -eq 0 ] || { echo "decode-bench failed (rc $rc), see $log" >&2; tail -3 "$log" >&2; return 2; }
  [ -s "$out" ] || { echo "no trace written by $tree/$BIN: the build has no launch trace hook (src/trace.rs, XTX_LAUNCH_TRACE)" >&2; return 2; }
  echo "traced $tree ($(tree_id "$tree" "$BIN")): $(grep -c . "$out") lines, $((SECONDS - t0)) s; $(grep -o 'identity vs plain greedy.*' "$log" | head -1)"
}

TREE=$(realpath "$TREE")
[ -n "$OUT" ] || OUT=$TREE/out/trace/$MODE-$STAMP
case "$OUT" in /*) ;; *) OUT=$HERE/$OUT;; esac
mkdir -p "$OUT"
echo "trace gate $MODE: tree $TREE, out $OUT, env ${EXTRA[*]:-default}, bench args ${BARGS:-none}"

new_trace() {  # the trace of the new build -> $NEW
  if [ -n "$TRACE" ]; then NEW=$TRACE; return 0; fi
  NEW=$OUT/new.txt
  case "$OUT" in "$TREE"/*) ;; *) NEW=$TREE/out/trace/new-$STAMP.txt;; esac
  trace_run "$TREE" "$NEW"
}

case "$MODE" in
capture)
  new_trace || exit $?
  mkdir -p out/trace
  [ "$(realpath "$NEW")" = "$(realpath out/trace/reference.txt 2>/dev/null)" ] || cp "$NEW" out/trace/reference.txt || exit 2
  python3 tools/trace_compare.py summarize out/trace/reference.txt "$REF" out/trace/reference.txt || exit 2
  echo "reference written: $REF (summary, $(stat -c %s "$REF") bytes) and out/trace/reference.txt (full trace, local)"
  [ "$(stat -c %s "$REF")" -lt 200000 ] || echo "warning: $REF is larger than 200 KB (the privacy hook refuses files above 200 KB)"
  exit 0;;
det)
  [ -z "$TRACE" ] || { echo "det needs GPU runs (no --trace)" >&2; exit 2; }
  trace_run "$TREE" "$TREE/out/trace/det-$STAMP-1.txt" || exit $?
  trace_run "$TREE" "$TREE/out/trace/det-$STAMP-2.txt" || exit $?
  if cmp -s "$TREE/out/trace/det-$STAMP-1.txt" "$TREE/out/trace/det-$STAMP-2.txt"; then echo "TRACE DETERMINISTIC: the two runs are byte-identical"; exit 0; fi
  python3 tools/trace_compare.py compare "$TREE/out/trace/det-$STAMP-1.txt" "$TREE/out/trace/det-$STAMP-2.txt" --max-lines "$MAXL"
  echo "TRACE NOT DETERMINISTIC (see the differences above)"; exit 1;;
check)
  if [ -n "$REFTREE" ]; then
    REFTREE=$(realpath "$REFTREE")
    REFT=$REFTREE/out/trace/ref-$STAMP.txt
    trace_run "$REFTREE" "$REFT" || exit $?
    REFARG=$REFT
  else
    [ -f "$REF" ] || { echo "no reference $REF: run 'capture' first (or use --ref-tree DIR)" >&2; exit 2; }
    REFARG=$REF
  fi
  new_trace || exit $?
  python3 tools/trace_compare.py compare "$REFARG" "$NEW" --max-lines "$MAXL" | tee "$OUT/compare.txt"
  rc=${PIPESTATUS[0]}
  [ $rc -eq 0 ] && echo "TRACE GATE PASS: the same GPU work as the reference" || \
    { [ $rc -eq 1 ] && echo "TRACE GATE FAIL: see the kernels above. If the change is intended, measure it (tools/ab_compare.sh) and run 'capture'."; }
  exit $rc;;
esac

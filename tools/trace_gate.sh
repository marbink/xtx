#!/usr/bin/env bash
# Launch trace gate (refactor safety, docs/TESTING.md): proves that a change did not change what runs on the GPU, and if
# it did, names the kernel. An xtx process with XTX_LAUNCH_TRACE (src/core/trace.rs) records every kernel launch (name, grid,
# block, dynamic LDS, non-address arguments), copy, memset, host synchronisation, graph capture and graph replay.
# tools/trace_compare.py expands the graph replays (execution order) and compares the graphs, the steady-state instance of
# each segment (decode step, q4 mtp2 round, batch step, prefill chunks), the per-request segment counts (server) and the
# whole run stream.
#
# Trace runs (--runs; the default is "decode", the run of the first version of this tool):
#   decode         decode-bench: a 4096-token prompt (two prefill chunks of 2048: d0 and d2k), 32 plain decode steps
#                  (hipGraph replays) and 32 tokens of MTP2 rounds, PLE on
#   decode-pleoff  the same with --ple off (single-graph decode step, other layout)
#   ngram          generate --mtp 2 with the n-gram drafter (XTX_Q4_NGRAM_GATE=always) on a fixed repetitive prompt:
#                  forced-draft verify graphs with up to 7 drafts
#   batch          batch-test -np 3 --mtp 2 --no-sampled, depths 3072,1024,256: BatchDecoder and BatchSpec graphs (greedy)
#   batch-sampled  the same with the sampled tests (fixed seeds in batch-test: sample_b, mask_logits, penalties)
#   server-off1    xtx serve -np 1 --spec-type none, sequential requests (tools/mtp_server_check.sh --trace)
#   server-on1     xtx serve -np 1 draft-mtp (3 drafts, adaptive), sequential requests
#   Groups: cli = decode decode-pleoff ngram batch batch-sampled; server = server-off1 server-on1; all = cli + server.
#   Compare mode: full for the cli runs; graphs only (graphs + per-request segment counts) for the server runs, because
#   host timing could change the number of steps of a server (see docs/TESTING.md "Launch trace").
#
# Usage: tools/trace_gate.sh capture|check|det [--runs LIST] [--tree DIR] [--bin PATH] [--ref-tree DIR] [--ref FILE]
#                            [--trace FILE] [--out DIR] [--wait S] [--bench-args "ARGS"] [--graphs-only | --full]
#                            [--server-cats LIST] [--server-n N] [--max-lines N] [-- ENV=VAL ...]
#   capture        trace the build of --tree and store the reference entries of the runs: the summary (--ref, default
#                  tools/ref/launch_trace.json, one entry per run: hashes and per-kernel counts of each segment and graph;
#                  the entries of the other runs stay) and the full trace (out/trace/reference.txt for decode,
#                  out/trace/reference-RUN.txt for the others; local, not in git). Explicit only.
#   check          trace the build of --tree and compare it with the reference: the stored --ref entry of each run, or with
#                  --ref-tree DIR a fresh trace of the build in DIR (run first, same settings: the A/B of two builds)
#   det            trace the build of --tree two times per run and compare the runs (the trace must be deterministic). If
#                  the two traces differ, the tool also prints the graphs-only verdict (is only the step count different?)
#   --runs LIST    comma-separated run names or groups (default decode)
#   --ref FILE     reference summary (default tools/ref/launch_trace.json)
#   --tree DIR     build tree of the new build (default: this repository); binary DIR/--bin, kernels DIR/kernels, the
#                  process runs with DIR as working directory (DIR/run.sh, DIR/tools/env.local.sh as in tools/mtp_gate.sh)
#   --bin PATH     binary inside the tree (default target/release/xtx)
#   --ref-tree DIR build tree of the reference build. It must contain the trace hook (src/core/trace.rs): an older build writes
#                  no trace and the tool stops with exit 2.
#   --trace FILE   no GPU run for the new build: use this raw trace (check / capture; one run only)
#   --bench-args   extra decode-bench arguments of both builds, runs decode and decode-pleoff only (default: none)
#   --graphs-only  compare every run in graphs-only mode; --full: full mode also for the server runs
#   --server-cats  prompt categories of the server runs (default tools,repetitive,multiturn: 13 prompts); --server-n
#                  max_tokens (default 64). The reference entries of the server runs are valid only for these settings.
#   ENV=VAL        extra environment of every cli run (not the server runs)
#   --profile P    tool profile of another model (tools/profiles/P.sh, C5): its runs (PROF_TRACE_RUNS, group cli = all),
#                  token ids, reference summary (PROF_TRACE_REF) and full traces out/trace/P-reference-RUN.txt
# The token file is out/q6w/ids128k.txt of this repository; a tree without it gets a real copy (symbolic links outside the
# tree do not resolve in the container). Full traces stay under DIR/out/trace/ (local, 3 to 30 MB each).
# Exit: 0 identical, 1 different, 2 run error, 3 GPU busy (the first error stops the tool; with several runs the verdict
# is the worst run). Runtime per traced build: decode, decode-pleoff, ngram about 1.5 min each; batch and batch-sampled
# about 2 min each; server-off1 + server-on1 together about 3 min (model load included).
set -uo pipefail
HERE=$(cd "$(dirname "$0")/.." && pwd)
cd "$HERE"
. tools/env.sh
. tools/gpu_wait.sh
. tools/tree_lib.sh
MODE=${1:-}; shift || true
TREE=$HERE; BIN=target/release/xtx; REFTREE=; REF=tools/ref/launch_trace.json; TRACE=; OUT=; WAIT=0; BARGS=; MAXL=60; EXTRA=()
RUNS=decode; PROFILE=; CMODE=; SCATS=tools,repetitive,multiturn; SN=64
while [ $# -gt 0 ]; do case "$1" in
  --tree) TREE=$2; shift 2;; --bin) BIN=${2#./}; shift 2;; --ref-tree) REFTREE=$2; shift 2;; --ref) REF=$2; shift 2;;
  --trace) TRACE=$2; shift 2;; --out) OUT=$2; shift 2;; --wait) WAIT=$2; shift 2;; --bench-args) BARGS=$2; shift 2;;
  --runs) RUNS=$2; shift 2;; --graphs-only) CMODE=--graphs-only; shift;; --full) CMODE=--full; shift;;
  --server-cats) SCATS=$2; shift 2;; --profile) PROFILE=$2; shift 2;; --server-n) SN=$2; shift 2;;
  --max-lines) MAXL=$2; shift 2;; --) shift; EXTRA=("$@"); break;; *) echo "unknown option $1" >&2; exit 2;; esac; done
case "$MODE" in capture|check|det) ;; *) sed -n 2,53p "$0"; exit 2;; esac
IDS=out/q6w/ids128k.txt
if [ -n "$PROFILE" ]; then
  . tools/profiles/$PROFILE.sh || exit 2
  IDS=$PROF_IDS; prof_ids || exit 2
  [ "$REF" = tools/ref/launch_trace.json ] && REF=$PROF_TRACE_REF
  [ "$RUNS" = decode ] && RUNS=cli
fi
NGP=out/trace/ngram_prompt.txt
STAMP=$(date +%Y%m%d-%H%M%S)
CLI_RUNS="decode decode-pleoff ngram batch batch-sampled"
SERVER_RUNS="server-off1 server-on1"
[ -n "$PROFILE" ] && { CLI_RUNS=$PROF_TRACE_RUNS; SERVER_RUNS=; }
LIST=
for r in ${RUNS//,/ }; do case "$r" in
  cli) LIST="$LIST $CLI_RUNS";; server) LIST="$LIST $SERVER_RUNS";; all) LIST="$LIST $CLI_RUNS $SERVER_RUNS";;
  decode|decode-pleoff|ngram|batch|batch-sampled|server-off1|server-on1) [ -z "$PROFILE" ] || { echo "run $r is not a run of profile $PROFILE ($CLI_RUNS)" >&2; exit 2; }; LIST="$LIST $r";;
  *) [ -n "$PROFILE" ] && [[ " $CLI_RUNS " == *" $r "* ]] && { LIST="$LIST $r"; continue; }
     echo "unknown trace run $r (runs: $CLI_RUNS $SERVER_RUNS; groups cli, server, all)" >&2; exit 2;; esac; done
LIST=$(echo $LIST | tr ' ' '\n' | awk '!s[$0]++' | tr '\n' ' ')
[ -z "$TRACE" ] || [ "$(echo $LIST | wc -w)" = 1 ] || { echo "--trace needs exactly one run" >&2; exit 2; }

# the fixed prompt of the ngram run (written into each tree: the same bytes everywhere)
ngram_prompt() {
  mkdir -p "$(dirname "$1")"
  { echo "The following list repeats one sentence with a counter."
    for i in $(seq 1 24); do echo "Line $i: the quick brown fox jumps over the lazy dog, and then the dog sleeps in the warm sun."; done
    printf 'Line 25:'; } > "$1"
}

# run_cmd RUN: the xtx command line of a cli run (after the binary); paths are container paths
run_cmd() {
  [ -n "$PROFILE" ] && { prof_trace_cmd "$1" "$IDS" "$NGP"; return; }
  local dec="decode-bench $XTX_Q4_MODEL --ctx 8192 --budget-mb 23500"
  local tail="--n 32 --tokens-file /w/$IDS --prompt-len 4096 --ub 2048 --runs 1 --pp-reps 0 --mtp 2 -ctk f16 -ctv q8_0 $BARGS"
  local bt="batch-test $XTX_Q4_MODEL --np 3 --mtp 2 --depths 3072,1024,256 --n 32 --ctx 8192 --ub 2048 --budget-mb 23500 --ple on --tokens-file /w/$IDS -ctk f16 -ctv q8_0"
  case "$1" in
    decode) echo "$dec --ple on $tail";;
    decode-pleoff) echo "$dec --ple off $tail";;
    ngram) echo "generate $XTX_Q4_MODEL --prompt-file /w/$NGP --n 96 --ignore-eos --ctx 4096 --ub 512 --budget-mb 23500 --ple on --mtp 2 -ctk f16 -ctv q8_0";;
    batch) echo "$bt --no-sampled";;
    batch-sampled) echo "$bt";;
  esac
}
run_env() { case "$1" in ngram) echo "XTX_Q4_NGRAM=1 XTX_Q4_NGRAM_GATE=always";; esac; }

# trace_run TREE OUTFILE RUN: one traced cli process of the build in TREE; the trace is written to OUTFILE (inside TREE)
trace_run() {
  local tree=$1 out=$2 run=$3 rel log
  tree=$(realpath "$tree")
  tree_prep "$tree" "$BIN" "$IDS" || return 2
  case "$out" in "$tree"/*) ;; *) echo "trace file $out must be inside $tree" >&2; return 2;; esac
  rel=${out#"$tree"/}; log=${out%.txt}.log
  mkdir -p "$(dirname "$out")"; rm -f "$out"
  case "$run" in ngram|dense-gen) ngram_prompt "$tree/$NGP";; esac
  gpu_wait ${PROF_VRAM_MB:-23000} "$WAIT" || return 3
  local t0=$SECONDS
  # shellcheck disable=SC2046
  (cd "$tree" && timeout 600 ./run.sh env XTX_LAUNCH_TRACE="/w/$rel" $(run_env "$run") ${EXTRA[@]+"${EXTRA[@]}"} "$BIN" $(run_cmd "$run")) > "$log" 2>&1
  local rc=$?
  grep -qi 'out of memory' "$log" && { echo "hipMalloc out of memory: the GPU is busy (another process), not an engine bug" >&2; return 3; }
  [ $rc -eq 124 ] && { echo "$run: timeout after 600 s, see $log" >&2; return 2; }
  [ $rc -eq 0 ] || { echo "$run failed (rc $rc), see $log" >&2; tail -3 "$log" >&2; return 2; }
  [ -s "$out" ] || { echo "no trace written by $tree/$BIN: the build has no launch trace hook (src/core/trace.rs, XTX_LAUNCH_TRACE)" >&2; return 2; }
  local info=
  case "$run" in
    dense-decode) info=$(grep -o '^prefill (batched.*' "$log" | head -1);;
    dense-gen) info=$(grep -c '^generated text' "$log")" generated text(s)";;
    decode*) info=$(grep -o 'identity vs plain greedy.*' "$log" | head -1);;
    batch*) info="$(grep -c '\[PASS\]' "$log") tests PASS";;
    ngram) info=$(grep -o 'MTP: .*rounds.*' "$log" | head -1);;
  esac
  echo "traced $run: $tree ($(tree_id "$tree" "$BIN")): $(grep -c . "$out") lines, $((SECONDS - t0)) s; $info"
}

# server_run TREE DIR RUNS...: the server runs of TREE in one tools/mtp_server_check.sh --trace call; the trace of run R is
# DIR/R.txt (DIR inside TREE)
server_run() {
  local tree=$1 dir=$2; shift 2
  local tags="" r rc t0=$SECONDS
  for r in "$@"; do tags="$tags ${r#server-}"; done
  tree=$(realpath "$tree")
  tree_prep "$tree" "$BIN" || return 2
  [ "$BIN" = target/release/xtx ] || { echo "the server runs use target/release/xtx of the tree (--bin is not supported)" >&2; return 2; }
  mkdir -p "$dir"
  rm -f "$dir"/*.trace.txt
  tools/mtp_server_check.sh --tree "$tree" --trace --servers "$tags" --np 1 --out "$dir" --cats "$SCATS" --n "$SN" --wait "$WAIT" > "$dir/server_check.log" 2>&1
  rc=$?
  [ $rc -eq 3 ] && { echo "server runs: the GPU is busy (see $dir/server_check.log)" >&2; return 3; }
  [ $rc -eq 2 ] && { echo "server runs failed (rc 2), see $dir/server_check.log" >&2; tail -5 "$dir/server_check.log" >&2; return 2; }
  [ $rc -eq 1 ] && echo "WARNING: the server outputs differ between the servers (server check FAIL, see $dir/summary.txt); the traces are compared all the same"
  for r in "$@"; do
    [ -s "$dir/${r#server-}.trace.txt" ] || { echo "no trace for $r in $dir (an older build without the trace hook?)" >&2; return 2; }
    mv "$dir/${r#server-}.trace.txt" "$dir/$r.txt"
    echo "traced $r: $tree ($(tree_id "$tree" "$BIN")): $(grep -c . "$dir/$r.txt") lines, $(grep -c '^R ' "$dir/$r.txt") requests"
  done
  echo "server runs: $((SECONDS - t0)) s"
}

# trace_all TREE TAG: trace every run of LIST for TREE; the trace of run R is TREE/out/trace/TAG-R.txt -> $T_<R>
declare -A T
trace_all() {
  local tree=$1 tag=$2 r srv=()
  tree=$(realpath "$tree")
  for r in $LIST; do
    case "$r" in server-*) srv+=("$r"); continue;; esac
    T[$r]=$tree/out/trace/$tag-$r.txt
    trace_run "$tree" "${T[$r]}" "$r" || return $?
  done
  if [ ${#srv[@]} -gt 0 ]; then
    server_run "$tree" "$tree/out/trace/$tag-server" "${srv[@]}" || return $?
    for r in "${srv[@]}"; do T[$r]=$tree/out/trace/$tag-server/$r.txt; done
  fi
  return 0
}

TREE=$(realpath "$TREE")
[ -n "$OUT" ] || OUT=$TREE/out/trace/$MODE-$STAMP
case "$OUT" in /*) ;; *) OUT=$HERE/$OUT;; esac
mkdir -p "$OUT"
echo "trace gate $MODE: runs $LIST; tree $TREE, out $OUT, env ${EXTRA[*]:-default}, bench args ${BARGS:-none}"

# verdict of several runs: the worst exit code (2 > 1 > 0)
worst=0
note() { local rc=$1; [ "$rc" -gt "$worst" ] && worst=$rc; }
# legacy single-run file names of the decode run (the first version of this tool)
full_ref() { [ -n "$PROFILE" ] && { echo "out/trace/$PROFILE-reference-$1.txt"; return; }; [ "$1" = decode ] && echo out/trace/reference.txt || echo "out/trace/reference-$1.txt"; }

case "$MODE" in
capture)
  if [ -n "$TRACE" ]; then LIST=${LIST// /}; T[$LIST]=$(realpath "$TRACE"); else trace_all "$TREE" "new-$STAMP" || exit $?; fi
  mkdir -p out/trace
  for r in $LIST; do
    f=$(full_ref "$r")
    [ "$(realpath "${T[$r]}")" = "$(realpath "$f" 2>/dev/null)" ] || cp "${T[$r]}" "$f" || exit 2
    python3 tools/trace_compare.py summarize "$f" "$REF" "$f" --run "$r" > "$OUT/summary-$r.txt" || exit 2
    echo "reference entry $r written: $REF and $f (full trace, local)"
  done
  python3 tools/trace_compare.py runs "$REF"
  [ "$(stat -c %s "$REF")" -lt 200000 ] || echo "warning: $REF is larger than 200 KB (the privacy hook refuses files above 200 KB)"
  exit 0;;
det)
  [ -z "$TRACE" ] || { echo "det needs GPU runs (no --trace)" >&2; exit 2; }
  declare -A T1
  trace_all "$TREE" "det-$STAMP-1" || exit $?
  for r in $LIST; do T1[$r]=${T[$r]}; done
  trace_all "$TREE" "det-$STAMP-2" || exit $?
  for r in $LIST; do
    a=${T1[$r]}; b=${T[$r]}
    # the R lines carry no operation; a server trace can differ only in them when a request was cut differently
    if cmp -s "$a" "$b"; then echo "[$r] TRACE DETERMINISTIC: the two runs are byte-identical"; continue; fi
    python3 tools/trace_compare.py compare "$a" "$b" --run "$r" --full --max-lines "$MAXL" > "$OUT/det-$r-full.txt"; rf=$?
    python3 tools/trace_compare.py compare "$a" "$b" --run "$r" --graphs-only --max-lines "$MAXL" > "$OUT/det-$r-graphs.txt"; rg=$?
    if [ $rf -eq 0 ]; then echo "[$r] TRACE DETERMINISTIC (equal after the expansion of the graph replays; graph ids or setup differ)"; continue; fi
    cat "$OUT/det-$r-full.txt"
    if [ $rg -eq 0 ]; then
      echo "[$r] TRACE NOT DETERMINISTIC in full mode; graphs-only: IDENTICAL (same graphs and per-request segment counts:"
      echo "     only the number or order of the instances differs). Use graphs-only mode for this run (RUN_MODE in tools/trace_compare.py)."
      case "$r" in server-*) note 0;; *) note 1;; esac
    else
      sed -n '/^graphs/,$p' "$OUT/det-$r-graphs.txt"
      echo "[$r] TRACE NOT DETERMINISTIC, also in graphs-only mode (see $OUT/det-$r-*.txt)"; note 1
    fi
  done
  [ $worst -eq 0 ] && echo "TRACE DETERMINISTIC: runs $LIST" || echo "TRACE NOT DETERMINISTIC (see above)"
  exit $worst;;
check)
  declare -A R
  if [ -n "$REFTREE" ]; then
    REFTREE=$(realpath "$REFTREE")
    trace_all "$REFTREE" "ref-$STAMP" || exit $?
    for r in $LIST; do R[$r]=${T[$r]}; done
  else
    [ -f "$REF" ] || { echo "no reference $REF: run 'capture' first (or use --ref-tree DIR)" >&2; exit 2; }
    for r in $LIST; do
      python3 tools/trace_compare.py runs "$REF" 2>/dev/null | grep -q "^  $r " || \
        { [ "$r" = decode ] && head -3 "$REF" | grep -q 'xtx-launch-trace/1'; } || \
        { echo "no entry for run $r in $REF: run 'capture --runs $r' first (or use --ref-tree DIR)" >&2; exit 2; }
      R[$r]=$REF
    done
  fi
  if [ -n "$TRACE" ]; then LIST=${LIST// /}; T[$LIST]=$(realpath "$TRACE"); else trace_all "$TREE" "new-$STAMP" || exit $?; fi
  for r in $LIST; do
    echo; echo "===== run $r"
    python3 tools/trace_compare.py compare "${R[$r]}" "${T[$r]}" --run "$r" $CMODE --max-lines "$MAXL" | tee "$OUT/compare-$r.txt"
    rc=${PIPESTATUS[0]}; note $rc
    [ $rc -eq 0 ] && echo "[$r] TRACE GATE PASS: the same GPU work as the reference" || \
      { [ $rc -eq 1 ] && echo "[$r] TRACE GATE FAIL: see the kernels above. If the change is intended, measure it (tools/ab_compare.sh) and run 'capture --runs $r'."; }
    if [ $rc -eq 1 ] && ! grep -q '^mode: graphs only' "$OUT/compare-$r.txt"; then
      # information: is only the number or the order of the instances different (graphs and per-request counts equal)?
      python3 tools/trace_compare.py compare "${R[$r]}" "${T[$r]}" --run "$r" --graphs-only --max-lines "$MAXL" > "$OUT/compare-$r-graphs.txt"
      [ $? -eq 0 ] && echo "[$r] note: graphs-only comparison IDENTICAL (same graphs; only the instances differ: other step or round counts)" \
                   || echo "[$r] note: graphs-only comparison also DIFFERENT (see $OUT/compare-$r-graphs.txt)"
    fi
  done
  [ "$(echo $LIST | wc -w)" -gt 1 ] && { [ $worst -eq 0 ] && echo "TRACE GATE PASS: runs $LIST" || echo "TRACE GATE FAIL or error (exit $worst): runs $LIST"; }
  exit $worst;;
esac

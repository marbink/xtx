#!/usr/bin/env bash
# Server invariant check of speculative decoding: greedy (temperature 0) outputs of `xtx serve` must be IDENTICAL with
# speculative decoding off and on, with -np 1 and -np 3, and with sequential and 3 concurrent requests. This tests the
# batched MTP path of the multi-slot server and the prompt cache (every prompt is sent several times).
#
# Usage: tools/mtp_server_check.sh [--tree DIR] [--out DIR] [--wait S] [--port 8091] [--n 96] [--cats LIST] [--np "1 3"]
#   --tree DIR   source tree of the build (default this repository); the server runs with DIR as working directory
#   --out DIR    result directory (default DIR/out/mtp/server-<date>)
#   --port P     host port of the test server (default 8091; never 8080). The server listens on 127.0.0.1 only.
#   --n N        max_tokens per request (default 96)
#   --cats LIST  only these categories of tools/mtp_prompts/prompts.jsonl
#   --np LIST    slot counts to test (default "1 3"; a build without multi-slot support skips -np 3 with a note)
#   --servers L  only these servers (for example "off1 on1"; default all). Without off1 the outputs are not compared.
#   --trace      launch trace mode (docs/TESTING.md "Launch trace", tools/trace_gate.sh --runs server): every server runs
#                with XTX_LAUNCH_TRACE=OUT/<server>.trace.txt (OUT must be inside the tree), only the sequential passes run
#                (the order of concurrent requests depends on the timing), and the tool waits until the trace file stops
#                growing before it stops a server. The server writes an `R n slot` line at the start of each request.
# Servers (each one process, started and stopped by this script; their names start with xtx-mtpcheck-):
#   off1  --spec-type none, -np 1: the reference outputs (sequential requests)
#   on1   --spec-type draft-mtp --spec-draft-n-max 3 --mtp-adaptive on, -np 1: sequential, then 3 concurrent
#   off3  --spec-type none, -np 3: sequential, then 3 concurrent
#   on3   draft-mtp, -np 3: sequential, then 3 concurrent
# Common flags: -c 16384 -ub 2048 --prefill-chunk 512 --snapshots 4 --cache-ram 1024 -ctk f16 -ctv q8_0
# (the main-service KV setting), XTX_ARG_DRAFT_VOCAB=32768 (as the service image). Every pass must give the outputs of
# off1 (content, reasoning and tool calls). Exit: 0 identical, 1 a difference, 2 run error, 3 GPU busy.
set -uo pipefail
HERE=$(cd "$(dirname "$0")/.." && pwd)
cd "$HERE"
. tools/env.sh
. tools/gpu_wait.sh
TREE=$HERE; OUT=; WAIT=0; PORT=8091; NTOK=96; CATS=; NPS="1 3"; SERVERS=; TRACE=0
while [ $# -gt 0 ]; do case "$1" in
  --tree) TREE=$2; shift 2;; --out) OUT=$2; shift 2;; --wait) WAIT=$2; shift 2;; --port) PORT=$2; shift 2;;
  --n) NTOK=$2; shift 2;; --cats) CATS=$2; shift 2;; --np) NPS=$2; shift 2;;
  --servers) SERVERS=$2; shift 2;; --trace) TRACE=1; shift;;
  -h|--help) sed -n 2,27p "$0"; exit 0;; *) echo "unknown option $1" >&2; exit 2;; esac; done
[ "$PORT" = 8080 ] && { echo "port 8080 is the service port: use another one" >&2; exit 2; }
TREE=$(realpath "$TREE")
[ -x "$TREE/target/release/xtx" ] || { echo "no $TREE/target/release/xtx" >&2; exit 2; }
[ -n "$OUT" ] || OUT=$TREE/out/mtp/server-$(date +%Y%m%d-%H%M%S)
mkdir -p "$OUT"; OUT=$(realpath "$OUT")
case "$OUT/" in "$TREE"/*) ;; *) [ $TRACE = 1 ] && { echo "--trace: --out $OUT must be inside the tree $TREE (the container sees only the tree)" >&2; exit 2; };; esac
want() { [ -z "${SERVERS// /}" ] || [[ " $SERVERS " == *" $1 "* ]]; }
HAS_NP=0; grep -qa 'concurrent slots in 1..=4' "$TREE/target/release/xtx" && HAS_NP=1
if ss -ltn 2>/dev/null | grep -q ":$PORT "; then echo "port $PORT is in use: choose another --port" >&2; exit 2; fi
gpu_wait 21000 "$WAIT" || exit 3
NAME=xtx-mtpcheck-$PORT-$$
cleanup() { docker rm -f "$NAME" > /dev/null 2>&1 || true; }
trap cleanup EXIT
start() {  # start TAG NP SPEC...: start one server, wait for /health; returns 4 when the build refuses the slot count
  local tag=$1 np=$2; shift 2
  local pool=""; [ "$np" -gt 1 ] && pool="--kv-pool-tokens $((16384 * np))"
  local tenv="XTX_LAUNCH_TRACE="; [ $TRACE = 1 ] && { tenv="XTX_LAUNCH_TRACE=/w/${OUT#"$TREE"/}/$tag.trace.txt"; rm -f "$OUT/$tag.trace.txt"; }
  cleanup
  (cd "$TREE" && . tools/env.sh && docker run -d --name "$NAME" --user "$(id -u):$(id -g)" $XTX_GPU -p "127.0.0.1:$PORT:$PORT" \
     -e LD_LIBRARY_PATH=/opt/rocm/lib -e XTX_ARG_DRAFT_VOCAB=32768 -e "$tenv" -v "$TREE:/w" -v "$XTX_MODELS:/models:ro" -w /w "$XTX_IMAGE" \
     ./target/release/xtx serve -m "$XTX_Q4_MODEL" --host 0.0.0.0 --port "$PORT" -c 16384 -ub 2048 --prefill-chunk 512 --snapshots 4 \
     --cache-ram 1024 -ctk f16 -ctv q8_0 --budget-mb 23000 -np "$np" $pool "$@") > /dev/null || { echo "docker run failed" >&2; exit 2; }
  local t0=$SECONDS
  while [ $((SECONDS - t0)) -lt 400 ]; do
    if ! docker ps -q --filter "name=^$NAME$" | grep -q .; then
      docker logs "$NAME" > "$OUT/$tag.server.log" 2>&1
      grep -q 'one slot\|--parallel must be' "$OUT/$tag.server.log" && return 4
      grep -qi 'out of memory' "$OUT/$tag.server.log" && { echo "$tag: out of memory: the GPU is busy" >&2; exit 3; }
      echo "$tag: the server stopped during the start:" >&2; tail -5 "$OUT/$tag.server.log" >&2; exit 2
    fi
    curl -sf "http://127.0.0.1:$PORT/health" > /dev/null 2>&1 && { echo "  $tag: ready in $((SECONDS - t0)) s"; return 0; }
    sleep 3
  done
  echo "$tag: no /health after 400 s" >&2; docker logs "$NAME" 2>&1 | tail -5 >&2; exit 2
}
stop() {
  if [ $TRACE = 1 ]; then  # the engine can still work after the last response (prompt-cache save): wait for a quiet trace
    local f="$OUT/$1.trace.txt" n0=-1 n q=0 t0=$SECONDS
    while [ $q -lt 3 ] && [ $((SECONDS - t0)) -lt 60 ]; do n=$(stat -c %s "$f" 2>/dev/null || echo 0); [ "$n" = "$n0" ] && q=$((q + 1)) || q=0; n0=$n; sleep 1; done
    [ $q -ge 3 ] || echo "  $1: WARNING: the trace still grows after 60 s"
    echo "  $1: trace $(grep -c . "$f" 2>/dev/null) lines, $(grep -c '^R ' "$f" 2>/dev/null) requests"
  fi
  docker logs "$NAME" > "$OUT/$1.server.log" 2>&1; cleanup
}
conc() { [ $TRACE = 1 ] || client "$@"; }
client() { python3 tools/mtp_server_client.py --port "$PORT" --n "$NTOK" --cats "$CATS" "$@" || exit 2; }
SPEC_OFF="--spec-type none"
SPEC_ON="--spec-type draft-mtp --spec-draft-n-max 3 --mtp-adaptive on"
echo "server check: tree $TREE, port $PORT, max_tokens $NTOK, out $OUT$([ $TRACE = 1 ] && echo ', launch trace on (sequential passes only)')"
if want off1; then start off1 1 $SPEC_OFF; client --out "$OUT/off1_seq.json" --conc 1; stop off1; fi
if want on1; then start on1 1 $SPEC_ON; client --out "$OUT/on1_seq.json" --conc 1; conc --out "$OUT/on1_conc.json" --conc 3; stop on1; fi
for np in $NPS; do
  [ "$np" = 1 ] && continue
  want "off$np" || want "on$np" || continue
  if [ $HAS_NP = 0 ]; then echo "  -np $np: skipped (this build serves one slot)"; continue; fi
  if want "off$np"; then
    start "off$np" "$np" $SPEC_OFF; rc=$?
    if [ $rc -eq 4 ]; then echo "  -np $np: skipped (refused by this build)"; continue; fi
    client --out "$OUT/off${np}_seq.json" --conc 1; conc --out "$OUT/off${np}_conc.json" --conc 3; stop "off$np"
  fi
  if want "on$np"; then
    start "on$np" "$np" $SPEC_ON; rc=$?
    if [ $rc -eq 4 ]; then echo "  -np $np: skipped (refused by this build)"; continue; fi
    client --out "$OUT/on${np}_seq.json" --conc 1; conc --out "$OUT/on${np}_conc.json" --conc 3; stop "on$np"
  fi
done
[ -f "$OUT/off1_seq.json" ] || { echo "no off1 pass: the outputs are not compared"; exit 0; }
python3 tools/mtp_server_client.py --compare "$OUT/off1_seq.json" "$OUT"/*.json | tee "$OUT/summary.txt"
exit "${PIPESTATUS[0]}"

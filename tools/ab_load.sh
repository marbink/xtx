#!/usr/bin/env bash
# A/B speed under concurrent load: `xtx serve -np 3` (MTP on) of two build trees, driven by tools/bench_concurrent.py
# (single-user probes, then 2 and 3 concurrent streams). The trees run in alternating rounds; the report shows the median
# aggregate and per-stream tg, TTFT and ITL per scenario, and the output parity of every concurrent stream.
#
# Usage: tools/ab_load.sh --ref-tree DIR [--tree DIR] [--rounds N] [--out DIR] [--port 8092] [--wait S]
#   --ref-tree DIR  the baseline build (needs target/release/xtx)
#   --tree DIR      the build under test (default this repository)
#   --rounds N      alternating rounds per tree (default 3)
#   --port P        host port of the test servers (never 8080)
#   --stress-swap  add the scenario of 3 prompts of 200 KB (more tokens than the KV pool: slot swap and host cache)
# Exit: 0 pass (warnings possible), 1 regression or parity failure, 2 run error, 3 GPU busy.
# Gate: a drop of the best-round aggregate tg of more than 3 % in a scenario fails (c3 is bimodal: prefix-cache hit or miss); more than 1.5 % warns.
set -uo pipefail
HERE=$(cd "$(dirname "$0")/.." && pwd)
cd "$HERE"
. tools/env.sh
. tools/gpu_wait.sh
REF=; TREE=$HERE; ROUNDS=3; OUT=; PORT=8092; WAIT=0; CARGS=
while [ $# -gt 0 ]; do case "$1" in
  --ref-tree) REF=$2; shift 2;; --tree) TREE=$2; shift 2;; --rounds) ROUNDS=$2; shift 2;; --out) OUT=$2; shift 2;;
  --port) PORT=$2; shift 2;; --stress-swap) CARGS=--stress-swap; shift;; --wait) WAIT=$2; shift 2;;
  -h|--help) sed -n 2,12p "$0"; exit 0;; *) echo "unknown option $1" >&2; exit 2;; esac; done
[ "$PORT" = 8080 ] && { echo "port 8080 is the service port" >&2; exit 2; }
[ -n "$REF" ] || { sed -n 2,12p "$0"; exit 2; }
REF=$(realpath "$REF"); TREE=$(realpath "$TREE")
for t in "$REF" "$TREE"; do [ -x "$t/target/release/xtx" ] || { echo "no $t/target/release/xtx" >&2; exit 2; }; done
[ -n "$OUT" ] || OUT=$TREE/out/load/ab-$(date +%Y%m%d-%H%M%S)
mkdir -p "$OUT"; OUT=$(realpath "$OUT")
NAME=xtx-abload-$PORT-$$
cleanup() { docker rm -f "$NAME" > /dev/null 2>&1 || true; }
trap cleanup EXIT
serve_one() {  # serve_one TREE TAG ROUND
  local tree=$1 tag=$2 r=$3 f="$OUT/$2-r$3"
  gpu_wait 21000 "$WAIT" || exit 3
  cleanup
  (cd "$tree" && . tools/env.sh && docker run -d --name "$NAME" --user "$(id -u):$(id -g)" $XTX_GPU -p "127.0.0.1:$PORT:$PORT" \
     -e LD_LIBRARY_PATH=/opt/rocm/lib -e XTX_ARG_DRAFT_VOCAB=32768 -v "$tree:/w" -v "$XTX_MODELS:/models:ro" -w /w "$XTX_IMAGE" \
     ./target/release/xtx serve -m "$XTX_Q4_MODEL" --alias qwen4-35b-a3b --host 0.0.0.0 --port "$PORT" -c 131072 -np 3 \
     --kv-pool-tokens 147456 --prefill-chunk 512 -ub 2048 -b 2048 --snapshots 4 --cache-ram 1024 \
     --spec-type draft-mtp --spec-draft-n-max 3 --mtp-adaptive on -ctk f16 -ctv q8_0 --budget-mb 23000 --jinja) > /dev/null \
     || { echo "docker run failed" >&2; exit 2; }
  local t0=$SECONDS
  until curl -sf "http://127.0.0.1:$PORT/health" > /dev/null 2>&1; do
    docker ps -q --filter "name=^$NAME$" | grep -q . || { docker logs "$NAME" 2>&1 | tail -5 >&2; echo "$tag: server stopped" >&2; exit 2; }
    [ $((SECONDS - t0)) -lt 400 ] || { echo "$tag: no /health after 400 s" >&2; exit 2; }
    sleep 3
  done
  timeout 1500 python3 tools/bench_concurrent.py --url "http://127.0.0.1:$PORT" --out "$f.json" --corpus none $CARGS > "$f.log" 2>&1
  local rc=$?
  docker logs "$NAME" > "$f.server.log" 2>&1; cleanup
  [ $rc -eq 0 ] && [ -s "$f.json" ] || { echo "$tag round $r: bench_concurrent failed (rc $rc), see $f.log" >&2; exit 2; }
  echo "  $tag round $r done"
}
echo "load A/B: ref $REF, tree $TREE, $ROUNDS rounds, out $OUT"
for r in $(seq 1 "$ROUNDS"); do
  if [ $((r % 2)) = 1 ]; then serve_one "$REF" ref "$r"; serve_one "$TREE" new "$r"
  else serve_one "$TREE" new "$r"; serve_one "$REF" ref "$r"; fi
done
python3 tools/ab_load_report.py "$OUT" | tee "$OUT/report.txt"
exit "${PIPESTATUS[0]}"

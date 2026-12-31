#!/usr/bin/env bash
# Vision test of Qwen4 (tools/vision/README.md): fixed images, encoder rows, latency, decode speed, questions with known answers.
#   encoder   `xtx vit-test` (no language model): encode times; the rows of each image must be bit-identical to tools/vision/ref.json
#   server    xtx serve with --mmproj: tools/vision/bench.py run
#   llama     the same client on the reference llama-server (LLAMA_BENCH_IMAGE, or $LLAMA_BIN), same flags as tools/readme_bench.sh
# Usage: tools/vision/gate.sh [encoder] [server] [llama] [--update] [--reps N] [--wait S] [--out DIR]    (default: encoder server)
#   --update  write the rows of this build as the new reference (explicit only)
# env: XTX_Q4_MODEL, XTX_MMPROJ (default: mmproj-BF16.gguf of the same repository; the reference is valid only for this file)
# Exit: 0 pass, 1 different rows, 2 run error, 3 GPU busy.
set -uo pipefail
cd "$(dirname "$0")/../.."
. tools/env.sh
. tools/gpu_wait.sh
MMPROJ=${XTX_MMPROJ:-/models/unsloth/Qwen4-35B-A3B-GGUF/mmproj-BF16.gguf}
PARTS=; UPDATE=; REPS=5; WAIT=0; OUT=out/vision/$(date +%Y%m%d-%H%M%S); PORT=18105; NAME=xtx-vision-test
while [ $# -gt 0 ]; do case "$1" in
  encoder|server|llama) PARTS="$PARTS $1"; shift;; --update) UPDATE=--update; shift;; --reps) REPS=$2; shift 2;;
  --wait) WAIT=$2; shift 2;; --out) OUT=$2; shift 2;; *) sed -n 2,11p "$0"; exit 2;; esac; done
PARTS=${PARTS:-encoder server}; mkdir -p "$OUT"
gpu_wait 23000 "$WAIT" || exit 3
trap 'docker rm -f $NAME > /dev/null 2>&1' EXIT
COMMON="-m $XTX_Q4_MODEL --mmproj $MMPROJ --image-max-tokens 1024 --host 0.0.0.0 --port $PORT -c 65536 -np 2 -ub 2048 -b 2048 -ctk f16 -ctv q8_0 --cache-ram 1024 --jinja --spec-type draft-mtp --spec-draft-n-max 2"
serve() {  # NAME docker-args... : start, wait, measure, stop
  local e=$1; shift
  docker rm -f $NAME > /dev/null 2>&1
  docker run -d --name $NAME --user "$(id -u):$(id -g)" $XTX_GPU --ulimit memlock=-1 -e HOME=/tmp -p 127.0.0.1:$PORT:$PORT -v "$XTX_MODELS:/models:ro" "$@" > /dev/null || exit 2
  local ok=; for _ in $(seq 300); do curl -sf http://127.0.0.1:$PORT/health > /dev/null && { ok=1; break; }; docker ps -q -f name=$NAME | grep -q . || break; sleep 1; done
  [ -n "$ok" ] || { docker logs $NAME 2>&1 | tail -5; echo "$e does not start" >&2; exit 2; }
  echo "== $e, VRAM $(( $(gpu_free_mib) )) MiB free"
  python3 tools/vision/bench.py run http://127.0.0.1:$PORT "$OUT/$e.json" --reps "$REPS"; local rc=$?
  docker logs $NAME > "$OUT/$e.log" 2>&1; docker rm -f $NAME > /dev/null 2>&1
  [ $rc -eq 0 ] || exit 2
}
echo "vision test: $(git rev-parse --short HEAD)$(git diff --quiet HEAD -- src kernels || echo +dirty), ${MMPROJ##*/}, ${XTX_Q4_MODEL##*/}, out $OUT"
RC=0
for p in $PARTS; do case $p in
  encoder)
    IMGS=$(python3 -c 'import sys; sys.path.insert(0, "tools/vision"); import bench, os; print(",".join(os.path.relpath(bench.path(n)) for n in bench.IMAGES))')
    ./run.sh ./target/release/xtx vit-test --mmproj "$MMPROJ" --image "$IMGS" --out "$OUT/enc" --runs 7 > "$OUT/encoder.log" 2>&1 || { tail -5 "$OUT/encoder.log"; exit 2; }
    python3 tools/vision/bench.py encoder "$OUT/encoder.log" "$OUT/enc" tools/vision/ref.json $UPDATE | tee "$OUT/encoder.txt"; [ "${PIPESTATUS[0]}" -eq 0 ] || RC=1
    rm -f "$OUT"/enc*.rgb;;
  server) serve xtx -e LD_LIBRARY_PATH=/opt/rocm/lib -e XTX_Q4_NGRAM=0 -v "$PWD:/w:ro" -w /w "$XTX_IMAGE" ./target/release/xtx serve $COMMON --mtp-adaptive off --budget-mb 23500;;
  llama)
    if [ -n "${LLAMA_BENCH_IMAGE:-}" ]; then L="--entrypoint /app/llama-server -e LD_LIBRARY_PATH=/app:/opt/rocm/lib $LLAMA_BENCH_IMAGE"
    else L="--entrypoint /lb/llama-server -e LD_LIBRARY_PATH=/lb:/opt/rocm/lib -v $LLAMA_BIN:/lb:ro $LLAMA_IMAGE"; fi
    serve llama $L $COMMON -ngl 99 -fa on -t 4 -lm dio;;
esac; done
exit $RC

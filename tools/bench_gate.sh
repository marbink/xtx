#!/usr/bin/env bash
# End-to-end M0 zero-regression + concurrency gate runner for xtx.
#
# Usage:
#   ./tools/bench_gate.sh <tag> [--compare <baseline_tag>] [--np N] [--ctx N] \
#       [--kv-pool-tokens N] [--prefill-chunk N] [--cache-ram MB] [--live-only] \
#       [--skip-tests] [--url URL] [--stress-swap] [-- ENV=VAL ...]
set -euo pipefail
cd "$(dirname "$0")/.."

usage() {
  cat <<'EOF'
Usage: ./tools/bench_gate.sh <tag> [options] [-- ENV=VAL ...]

Options:
  --compare <tag>          Compare against out/bench/<tag> using tools/bench_gate.py
  --np <N>                 Active server concurrency slots (default: 1)
  --ctx <N>                Server context size for concurrent test (default: 131072)
  --kv-pool-tokens <N>     Optional --kv-pool-tokens flag forwarded to xtx serve
  --prefill-chunk <N>      Optional --prefill-chunk flag forwarded to xtx serve
  --cache-ram <MB>         Host RAM cache / swap budget in MB (default: 1024)
  --live-only              Skip unit tests and decode-bench suite; run live concurrent harness only
  --skip-tests             Skip cargo test --release --locked
  --url <URL>              Benchmark an already-running xtx serve URL (skips container start & suite)
  --stress-swap            Include c6_s3_stress_swap (3x180KB KV pressure scenario)
  -h, --help               Show this help text
EOF
}

if [ $# -lt 1 ] || [ "${1:-}" = "-h" ] || [ "${1:-}" = "--help" ]; then
  usage
  [ $# -lt 1 ] && exit 2 || exit 0
fi

TAG="$1"
shift

COMPARE=""
NP=1
CTX=131072
KV_POOL_TOKENS=""
PREFILL_CHUNK=""
CACHE_RAM=1024
LIVE_ONLY=0
SKIP_TESTS=0
URL=""
STRESS_SWAP=0
ENV_ARGS=()

while [ $# -gt 0 ]; do
  case "$1" in
    --compare) COMPARE="${2:?missing value for --compare}"; shift 2 ;;
    --np) NP="${2:?missing value for --np}"; shift 2 ;;
    --ctx) CTX="${2:?missing value for --ctx}"; shift 2 ;;
    --kv-pool-tokens) KV_POOL_TOKENS="${2:?missing value for --kv-pool-tokens}"; shift 2 ;;
    --prefill-chunk) PREFILL_CHUNK="${2:?missing value for --prefill-chunk}"; shift 2 ;;
    --cache-ram) CACHE_RAM="${2:?missing value for --cache-ram}"; shift 2 ;;
    --live-only) LIVE_ONLY=1; shift ;;
    --skip-tests) SKIP_TESTS=1; shift ;;
    --url) URL="${2:?missing value for --url}"; shift 2 ;;
    --stress-swap) STRESS_SWAP=1; shift ;;
    -h|--help) usage; exit 0 ;;
    --) shift; ENV_ARGS=("$@"); break ;;
    *) echo "Unknown option: $1" >&2; usage; exit 2 ;;
  esac
done

. tools/env.sh
M="${XTX_Q4_MODEL:-/models/unsloth/Qwen4-35B-A3B-GGUF/UD-IQ3_XXS/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf}"
OUT="out/bench/$TAG"
mkdir -p "$OUT"

# 1. Production safety guard: refuse to share GPU if qwen4 is running
if [ -z "$URL" ]; then
  if docker ps --filter 'name=^/qwen4$' --format '{{.Names}}' 2>/dev/null | grep -qx 'qwen4'; then
    echo "ERROR: production container 'qwen4' is currently running on the GPU." >&2
    echo "Stop it cleanly first (for example: docker stop qwen4) before running GPU benchmarks." >&2
    exit 1
  fi
fi

# 2. Rust unit tests
if [ "$SKIP_TESTS" -eq 0 ] && [ "$LIVE_ONLY" -eq 0 ]; then
  echo "=== [1/4] Cargo release unit tests ==="
  ./run.sh cargo test --release --locked
fi

# 3. Single-user decode-bench + multi-turn suite
if [ "$LIVE_ONLY" -eq 0 ] && [ -z "$URL" ]; then
  echo "=== [2/4] Single-user decode-bench + multi-turn suite ($TAG) ==="
  ./tools/bench_suite.sh "$TAG" ${ENV_ARGS[@]+"${ENV_ARGS[@]}"}
fi

# Ensure corpus exists when --live-only or --url skipped bench_suite.sh
if [ ! -f out/bench_data/unique_src.txt ]; then
  echo "Generating zero-duplicate benchmark corpus..."
  docker run --rm --user "$(id -u):$(id -g)" -v "$PWD":/w -v "$XTX_MODELS":/models:ro -w /w "$XTX_IMAGE" \
    python3 tools/make_bench_data.py "$M"
fi

# 4. Concurrent + single-user live parity harness
CONC_ARGS=()
[ "$STRESS_SWAP" -eq 1 ] && CONC_ARGS+=(--stress-swap)

echo "=== [3/4] Live single-user parity & concurrency suite ($TAG, -np $NP, ctx $CTX) ==="
if [ -n "$URL" ]; then
  python3 tools/bench_concurrent.py --url "$URL" --out "$OUT/concurrent.json" ${CONC_ARGS[@]+"${CONC_ARGS[@]}"}
else
  SRV_NAME="xtx-gate-srv-$$"
  cleanup_srv() { docker rm -f "$SRV_NAME" >/dev/null 2>&1 || true; }
  trap cleanup_srv EXIT

  EXTRA_SRV_FLAGS=()
  [ -n "$KV_POOL_TOKENS" ] && EXTRA_SRV_FLAGS+=(--kv-pool-tokens "$KV_POOL_TOKENS")
  [ -n "$PREFILL_CHUNK" ] && EXTRA_SRV_FLAGS+=(--prefill-chunk "$PREFILL_CHUNK")

  docker run -d --rm --name "$SRV_NAME" --user "$(id -u):$(id -g)" $XTX_GPU \
    -p 127.0.0.1:8099:8099 \
    -e LD_LIBRARY_PATH=/opt/rocm/lib \
    -v "$PWD":/w -v "$XTX_MODELS":/models:ro -w /w "$XTX_IMAGE" \
    env ${ENV_ARGS[@]+"${ENV_ARGS[@]}"} ./target/release/xtx serve \
      -m "$M" --alias qwen4-35b-a3b --host 0.0.0.0 --port 8099 \
      -c "$CTX" -ub 2048 -b 2048 -np "$NP" --jinja \
      --spec-type draft-mtp --spec-draft-n-max 3 --mtp-adaptive on \
      -ctk f16 -ctv q8_0 --cache-ram "$CACHE_RAM" --budget-mb 23500 \
      ${EXTRA_SRV_FLAGS[@]+"${EXTRA_SRV_FLAGS[@]}"} \
    > "$OUT/serve_concurrent.cid" 2>&1

  READY=0
  for _ in $(seq 1 90); do
    if curl -fsS http://127.0.0.1:8099/health >/dev/null 2>&1; then
      READY=1
      break
    fi
    if ! docker ps --filter "name=^/${SRV_NAME}$" --format '{{.Names}}' | grep -qx "$SRV_NAME"; then
      echo "ERROR: $SRV_NAME exited during startup:" >&2
      docker logs "$SRV_NAME" >&2 || true
      exit 1
    fi
    sleep 2
  done
  if [ "$READY" -ne 1 ]; then
    echo "ERROR: $SRV_NAME failed to become healthy within 180s" >&2
    docker logs "$SRV_NAME" > "$OUT/serve_concurrent.log" 2>&1 || true
    exit 1
  fi

  python3 tools/bench_concurrent.py --url http://127.0.0.1:8099 --out "$OUT/concurrent.json" ${CONC_ARGS[@]+"${CONC_ARGS[@]}"}
  docker logs "$SRV_NAME" > "$OUT/serve_concurrent.log" 2>&1 || true
  cleanup_srv
  trap - EXIT
fi

# 5. Evaluate hard PASS/FAIL gates against golden baseline
if [ -n "$COMPARE" ]; then
  echo "=== [4/4] Regression & concurrency gate ($COMPARE vs $TAG) ==="
  GATE_ARGS=(--out "$OUT/gate_report.md" --json-out "$OUT/gate_report.json")
  [ "$LIVE_ONLY" -eq 1 ] && GATE_ARGS+=(--live-only)
  python3 tools/bench_gate.py "out/bench/$COMPARE" "$OUT" "${GATE_ARGS[@]}"
fi

#!/usr/bin/env bash
# Local entry point of the test tiers (docs/TESTING.md). Runs the selected tiers in order, stops at the first failure
# and exits non-zero. Everything runs in the dev container (tools/env.sh); nothing here stops or kills another process.
#
# Usage: tools/test_all.sh [--tier0] [--res] [--code-hash] [--layout] [--lint] [--gpu] [--gate] [--trace] [--perf] [--prof]
#                          [--serve] [--serve-quick] [--mtp] [--mtp-ref DIR] [--all] [--build] [--model] [--wait S]
#   --tier0   Tier 0: CPU tests (`cargo test`), no GPU, no model. About 30 s with the build.
#   --res     kernel resource check (tools/kernel_resources.py check: VGPR, occupancy, LDS, scratch, spills against
#             tools/ref/kernel_resources.json). No GPU, about 1 s.
#   --code-hash  kernel resources and code hash of each kernel (tools/kernel_resources.py check --code in the dev
#             container: llvm-objdump). A changed instruction in any kernel is a failure. No GPU, about 20 s.
#   --layout  weight-layout hash (tools/layout_hash.py check against tools/ref/weight_layout.json, from the model fixture;
#             with --model also from the GGUF header of $XTX_Q4_MODEL). No GPU, about 1 s (15 s with --model).
#   --lint    model lint in enforce mode (tools/model_lint.sh --enforce: model names and constants outside the model modules;
#             kernels/lib and kernels/core must have 0, src counts must not go above tools/ref/model_lint.txt). Fails when a
#             count goes up. No GPU, no container, less than 1 s.
#   --gpu     Tier 1: GPU kernel parity tests (small buffers, about 300 MiB of VRAM). About 30 s.
#   --gate    Tier 2: greedy identity gate (tools/ident_gate.sh, full model). About 5 min.
#   --trace   launch trace check (tools/trace_gate.sh check against tools/ref/launch_trace.json, full model). About 1.5 min.
#   --perf    Tier 3: performance gate + KL check (tools/perf_gate.sh, tools/kl_gate.sh check, full model). Both models. About 30 min.
#   --prof    Tier 4: profile regression check (tools/prof_gate.sh, full model). About 3 min.
#   --serve   server speed gate of each supported model: single requests, requests at the same time, images
#             (tools/serve_gate.sh). --serve-quick: the short version. Not part of --all: run it before each push.
#   --mtp     MTP suite (tools/mtp_gate.sh: check, generate, long context, teacher-forced, server identity; full model).
#             About 30 min (55 min with --mtp-ref). Not part of --all.
#   --mtp-ref DIR  result directory of the reference build (tools/mtp_gate.sh --tree <its tree>): the MTP suite then runs
#             the teacher-forced mode on its texts and tools/mtp_compare.py DIR <this result> gives the verdict
#   --all     all tiers (0 to 4) with --res, --code-hash, --layout, --lint and --trace
#   --build   build kernels and target/release/xtx first (./build.sh); Tiers 2 to 4 use target/release/xtx
#   --model   Tier 0 also runs the tests that read the model file, and --layout also reads the GGUF header (mounts the
#             models directory, still no GPU)
#   --wait S  wait up to S seconds for a free GPU before each GPU tier (default 0: fail with exit 3 when busy)
# With no tier option: --tier0. Exit: 0 all selected tiers pass, else the exit code of the first failed tier
# (1 test failure / regression, 2 run error, 3 GPU busy).
set -uo pipefail
cd "$(dirname "$0")/.."
. tools/env.sh
. tools/gpu_wait.sh
T0=0; T1=0; T2=0; T3=0; T4=0; TM=0; TR=0; TT=0; TC=0; TL=0; TN=0; TS=; MTPREF=; BUILD=0; MODEL=0; WAIT=0
[ $# -eq 0 ] && T0=1
while [ $# -gt 0 ]; do case "$1" in
  --tier0) T0=1;; --gpu) T1=1;; --gate) T2=1;; --perf) T3=1;; --prof) T4=1;; --res) TR=1;; --trace) TT=1;;
  --code-hash) TC=1;; --layout) TL=1;; --lint) TN=1;;
  --all) T0=1; T1=1; T2=1; T3=1; T4=1; TR=1; TT=1; TC=1; TL=1; TN=1;;
  --serve) TS=full;; --serve-quick) TS=--quick;;
  --mtp) TM=1;; --mtp-ref) MTPREF=$2; TM=1; shift;;
  --build) BUILD=1;; --model) MODEL=1;; --wait) WAIT=$2; shift;;
  -h|--help) sed -n 2,33p "$0"; exit 0;; *) echo "unknown option $1" >&2; exit 2;; esac; shift; done
mkdir -p rust-home out
RESULTS=()
step() {  # step NAME CMD...: run, record the time and the verdict, stop on failure
  local name=$1; shift
  local t0=$SECONDS
  echo; echo "===== $name ====="
  "$@"; local rc=$?
  RESULTS+=("$(printf '%-28s %-5s %4d s' "$name" "$([ $rc -eq 0 ] && echo PASS || echo "FAIL($rc)")" $((SECONDS - t0)))")
  if [ $rc -ne 0 ]; then summary; exit $rc; fi
}
summary() { echo; echo "===== summary ====="; printf '%s\n' "${RESULTS[@]}"; }
# cargo in the dev container; CARGO_TARGET_DIR out/test keeps the test build apart from target/
CARGO_RUN="docker run --rm --user $(id -u):$(id -g) -e HOME=/rh -e CARGO_HOME=/rh/cargo -e RUSTUP_HOME=/rh/rustup -e PATH=/rh/cargo/bin:/usr/bin:/bin -e CARGO_TARGET_DIR=/w/out/test -e XTX_Q4_MODEL="$XTX_Q4_MODEL" -v $PWD/rust-home:/rh -v $PWD:/w -w /w"
tier0() {
  local mv=""; [ $MODEL -eq 1 ] && mv="-v $XTX_MODELS:/models:ro"
  $CARGO_RUN $mv "$XTX_IMAGE" cargo test --release --offline 2>&1 | tee out/test/tier0.log | grep -E "^test result|FAILED|panicked|SKIPPED|^error" ; return "${PIPESTATUS[0]}"
}
# python3 in the dev container (llvm-objdump for the code hash; the models directory for --layout --model)
PY_RUN="docker run --rm --user $(id -u):$(id -g) -v $PWD:/w -w /w"
code_hash() { $PY_RUN "$XTX_IMAGE" python3 tools/kernel_resources.py check --code; }
layout() {
  $PY_RUN "$XTX_IMAGE" python3 tools/layout_hash.py check || return $?
  [ $MODEL -eq 1 ] || return 0
  $PY_RUN -v "$XTX_MODELS:/models:ro" "$XTX_IMAGE" python3 tools/layout_hash.py check --model "$XTX_Q4_MODEL"
}
tier1() {
  gpu_wait 512 "$WAIT" || return 3
  # GPU_WAIT_SELF: not needed, the cargo container starts after the check
  ./run.sh env CARGO_TARGET_DIR=/w/out/test cargo test --release --offline -- --ignored --test-threads=1 gpu_ 2>&1 | tee out/test/tier1.log | grep -E "^test |^test result|panicked|GPU busy|^error"
  local rc=${PIPESTATUS[0]}
  grep -q "GPU busy" out/test/tier1.log && return 3
  return "$rc"
}
mkdir -p out/test
[ $BUILD -eq 1 ] && step "build" ./build.sh
[ $T0 -eq 1 ] && step "Tier 0 CPU tests" tier0
[ $TN -eq 1 ] && step "model lint (enforce)" tools/model_lint.sh --enforce
[ $TR -eq 1 ] && step "kernel resource check" python3 tools/kernel_resources.py check
[ $TC -eq 1 ] && step "kernel code hash check" code_hash
[ $TL -eq 1 ] && step "weight layout check" layout
[ $T1 -eq 1 ] && step "Tier 1 GPU kernel parity" tier1
[ $T2 -eq 1 ] && step "Tier 2 identity gate" tools/ident_gate.sh --wait "$WAIT"
[ $TT -eq 1 ] && step "launch trace check" tools/trace_gate.sh check --wait "$WAIT"
[ $T3 -eq 1 ] && step "Tier 3 performance gate" tools/perf_gate.sh --wait "$WAIT"
[ $T3 -eq 1 ] && step "Tier 3 performance gate (Muse)" tools/perf_gate.sh --profile muse --wait "$WAIT" # @model muse
[ $T3 -eq 1 ] && step "Tier 3 KL check" tools/kl_gate.sh check --wait "$WAIT"
[ $T4 -eq 1 ] && step "Tier 4 profile check" tools/prof_gate.sh --wait "$WAIT"
if [ -n "$TS" ]; then
  [ "$TS" = full ] && TS=
  step "server speed gate" tools/serve_gate.sh --wait "$WAIT" $TS
fi
if [ $TM -eq 1 ]; then
  MTPOUT=out/mtp/test-$(date +%Y%m%d-%H%M%S)
  step "MTP suite" tools/mtp_gate.sh --wait "$WAIT" --out "$MTPOUT" ${MTPREF:+--tf-ref "$MTPREF"}
  [ -n "$MTPREF" ] && step "MTP compare" python3 tools/mtp_compare.py "$MTPREF" "$MTPOUT"
fi
summary

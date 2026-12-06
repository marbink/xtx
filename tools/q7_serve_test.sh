#!/bin/sh
# Qwen4 port of tools/m5_serve_test.sh. Run inside the dev container: ./run.sh sh tools/q7_serve_test.sh [SOAK_N] [MODE]
#   MODE dev  (default, fits next to other GPU workloads, <= 1.2 GiB): partial Qwen4 (layers 0 + 3 streamed: one GDN and
#             one attention layer, MTP block, the real LM head: the grammar needs the special tokens; ctx 8192) with MTP 2, XTX_CHECK=1: protocol / robustness /
#             grammar fix-ups and roll-backs inside MTP rounds / prompt-cache snapshots / host-RAM prompt cache (256 MB) /
#             sampling (seeds) / VRAM + host-RAM soak (tools/m5_serve_test.py)
#   MODE full (full-GPU window only): the whole model with MTP 2, then MTP 0; the forced-grammar greedy outputs of both runs
#             must be identical (grammar fix-ups inside speculative rounds keep greedy identity)
# Logs: out/q7/serve_test_*.log, out/q7/serve_*.log. Env XTX_EXTRA: extra server flags. Exit status 0 only if every run passed.
M=${XTX_Q4_MODEL:-/models/unsloth/Qwen4-35B-A3B-GGUF/UD-IQ3_XXS/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf}
N=${1:-300}; MODE=${2:-dev}
P=${XTX_TEST_PORT:-18556}
run() {  # tag server-args -- test-args
  tag=$1; shift
  sargs=""; while [ "$1" != "--" ]; do sargs="$sargs $1"; shift; done; shift
  $SENV ./target/release/xtx serve -m $M --port $P --host 127.0.0.1 --log-requests $sargs > out/q7/serve_$tag.log 2>&1 &
  SP=$!
  for i in $(seq 1 900); do curl -fs 127.0.0.1:$P/health > /dev/null && break; kill -0 $SP 2>/dev/null || { echo "server died"; tail -5 out/q7/serve_$tag.log; FAILED=1; return 1; }; sleep 1; done
  python3 tools/m5_serve_test.py http://127.0.0.1:$P "$@" > out/q7/serve_test_$tag.log 2>&1; trc=$?
  cat out/q7/serve_test_$tag.log
  grep -E 'VRAM|prompt cache|mtp' out/q7/serve_$tag.log | head -5
  kill $SP; wait $SP 2>/dev/null
  [ $trc = 0 ] || FAILED=1
}
FAILED=0
mkdir -p out/q7
if [ "$MODE" = dev ]; then
  SENV="env XTX_CHECK=1"
  run dev --layers 0,3 --stream -c 8192 -ub 256 --spec-draft-n-max 2 --budget-mb 1150 --snapshots 4 --cache-ram 256 --anchor-save-min 512 $XTX_EXTRA -- --soak $N --long-words 600 --expect-fixups --rss-budget-mb 320
else
  SENV="env"
  run full_mtp2 -c 131072 -ub 2048 --spec-draft-n-max 2 --budget-mb 23000 -t 4 -lm dio -fa on -ngl 99 -np 1 --cache-ram 1024 $XTX_EXTRA -- --save out/q7/grammar_ref.json --soak $N --vram-tol-mb 16 --rss-budget-mb 1100
  run full_mtp0 -c 131072 -ub 2048 --spec-type none --budget-mb 23000 $XTX_EXTRA -- --compare out/q7/grammar_ref.json
fi
echo "q7_serve_test: $([ $FAILED = 0 ] && echo ALL PASS || echo FAILURES)"
exit $FAILED

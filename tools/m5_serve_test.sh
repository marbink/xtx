#!/bin/sh
# run inside the dev container: ./run.sh sh tools/m5_serve_test.sh [SOAK_N] [MODE]
#   MODE dev  (default, fits next to other GPU workloads): partial model (layer 2 = one GDN layer, 16k LM-head rows, ctx 1024, no MTP block)
#             ~1.1 GiB VRAM: protocol / robustness / grammar fix-ups / VRAM soak (tools/m5_serve_test.py)
#   MODE full (full-GPU window only): the whole model with MTP 3, then MTP 0; the forced-grammar greedy outputs of both
#             runs must be identical (grammar fix-ups inside speculative rounds keep greedy identity)
# Logs: out/m5/serve_test_*.log, out/m5/serve_*.log. Env XTX_EXTRA: extra server flags (e.g. "--kv-type q8_0").
# Exit status 0 only if every run passed.
M=${XTX_MODEL:-/models/unsloth/Qwen3.6-35B-A3B-MTP-GGUF/Qwen3.6-35B-A3B-UD-IQ3_XXS.gguf}
N=${1:-300}; MODE=${2:-dev}
P=18555
run() {  # tag server-args -- test-args
  tag=$1; shift
  sargs=""; while [ "$1" != "--" ]; do sargs="$sargs $1"; shift; done; shift
  ./target/release/xtx serve -m $M --port $P --host 127.0.0.1 --log-requests $sargs > out/m5/serve_$tag.log 2>&1 &
  SP=$!
  for i in $(seq 1 600); do curl -fs 127.0.0.1:$P/health > /dev/null && break; kill -0 $SP 2>/dev/null || { echo "server died"; tail -5 out/m5/serve_$tag.log; return 1; }; sleep 1; done
  python3 tools/m5_serve_test.py http://127.0.0.1:$P "$@" > out/m5/serve_test_$tag.log 2>&1; trc=$?
  cat out/m5/serve_test_$tag.log
  kill $SP; wait $SP 2>/dev/null   # (the killed server's status, 143, is not the test result)
  [ $trc = 0 ] || FAILED=1
}
FAILED=0
mkdir -p out/m5
if [ "$MODE" = dev ]; then
  run dev --layers 2 --vocab-limit 16384 -c 1024 -ub 64 --spec-draft-n-max 0 --budget-mb 1100 --cache-ram 400 $XTX_EXTRA -- --soak $N --long-words 600 --expect-fixups
else
  run full_mtp3 -c 131072 -ub 2048 --spec-draft-n-max 3 --cache-ram 1024 --budget-mb 23000 $XTX_EXTRA -- --save out/m5/grammar_ref.json --soak $N --vram-tol-mb 16
  run full_mtp0 -c 131072 -ub 2048 --spec-draft-n-max 0 --cache-ram 1024 --budget-mb 23000 $XTX_EXTRA -- --compare out/m5/grammar_ref.json
fi
echo "m5_serve_test: $([ $FAILED = 0 ] && echo ALL PASS || echo FAILURES)"
exit $FAILED

#!/bin/sh
# Opt 6 adaptive draft vocabulary, serve test. Run inside the dev container: ./run.sh sh tools/opt6_serve_test.sh [MODE]
#   MODE dev  (default, ~1.1 GiB, fits next to other GPU workloads): partial model (layer 3 + MTP block, 16k LM-head rows, ctx 2048), MTP 3;
#             server A: adaptive top 4096, re-rank every 8 generated tokens (many re-gathers mid-conversation), state
#             file; server B: full draft head; server C: static Opt 5 head (no adaptive); the same request sequence must
#             give identical outputs on A, B, C; A: rebuilds, VRAM flat, stall, endpoints; A restarted (SIGTERM saves
#             the state, the restart loads it)
#   MODE full (full-GPU window only): the whole model, adaptive 32768 re-rank every 64 vs full head
# Logs: out/opt6/serve_*.log, out/opt6/test_*.json. Exit 0 only if every check passed.
M=${XTX_MODEL:-/models/unsloth/Qwen3.6-35B-A3B-MTP-GGUF/Qwen3.6-35B-A3B-UD-IQ3_XXS.gguf}
MODE=${1:-dev}; P=18556; O=out/opt6; mkdir -p $O; FAILED=0
ST=$O/test_state/draft_vocab.counts; rm -rf $O/test_state
if [ "$MODE" = dev ]; then
  BASE="--layers 3 --vocab-limit 16384 -c 2048 -ub 64 --spec-draft-n-max 3 --budget-mb 1228 --cache-ram 200"; N=60; DVN=4096; EVERY=8
else
  BASE="-c 131072 -ub 2048 --spec-draft-n-max 3 --cache-ram 1024 --budget-mb 23000"; N=60; DVN=32768; EVERY=64
fi
start() {  # tag args
  tag=$1; shift
  ./target/release/xtx serve -m $M --port $P --host 127.0.0.1 --log-requests $BASE "$@" > $O/serve_$tag.log 2>&1 &
  SP=$!
  for i in $(seq 1 900); do curl -fs 127.0.0.1:$P/health > /dev/null && return 0; kill -0 $SP 2>/dev/null || { echo "server $tag died"; tail -5 $O/serve_$tag.log; return 1; }; sleep 1; done
  return 1
}
stop() { kill $SP; wait $SP; echo "server exit status $?"; }
t() { python3 tools/opt6_serve_test.py "$@" || FAILED=1; }
start A --draft-vocab $DVN --draft-rebuild-every $EVERY --draft-vocab-state $ST || exit 1
t http://127.0.0.1:$P --run $O/test_A.json --n $N --adaptive --reload-file out/opt5/draft_vocab.bin
stop
[ -s $ST ] && echo "PASS state saved at SIGTERM ($(stat -c %s $ST) bytes)" || { echo "FAIL no state file"; FAILED=1; }
grep -c "draft vocab: rebuild" $O/serve_A.log | sed 's/^/rebuild log lines: /'
start A2 --draft-vocab $DVN --draft-rebuild-every $EVERY --draft-vocab-state $ST || exit 1
grep "state loaded" $O/serve_A2.log && echo "PASS state loaded on restart" || { echo "FAIL state not loaded"; FAILED=1; }
t http://127.0.0.1:$P --run $O/test_A2.json --n 12
stop
start B || exit 1
t http://127.0.0.1:$P --run $O/test_B.json --n $N
stop
start C --draft-vocab $DVN --draft-vocab-file out/opt5/draft_vocab.bin --draft-adaptive off || exit 1
t http://127.0.0.1:$P --run $O/test_C.json --n $N
stop
t --compare $O/test_A.json $O/test_B.json
t --compare $O/test_C.json $O/test_B.json
python3 - $O <<'PY'
import json, sys
a, b = (json.load(open(f'{sys.argv[1]}/test_{x}.json'))['out'] for x in ('A2', 'B'))
n = sum(x == y for x, y in zip(a, b[:len(a) - 1])) + (a[-1] == b[-1])
print(('PASS' if n == len(a) else 'FAIL') + f' restarted adaptive server outputs identical to the full head ({n}/{len(a)})')
sys.exit(0 if n == len(a) else 1)
PY
[ $? = 0 ] || FAILED=1
echo "opt6_serve_test: $([ $FAILED = 0 ] && echo ALL PASS || echo FAILURES)"
exit $FAILED

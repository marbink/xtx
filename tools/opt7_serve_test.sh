#!/bin/sh
# Opt 7 (variable MTP draft count) serve test, dev GPU mode (~1.1 GiB, fits next to other GPU workloads): ./run.sh sh tools/opt7_serve_test.sh
# Partial model (layer 3 + MTP block, 16k LM-head rows, ctx 2048). The opt6_serve_test.py request sequence (multi-turn
# chats with prefix reuse, forced tool grammar with fix-ups, raw ids, seeded sampling) on
#   P  plain decoding (--spec-draft-n-max 0)
#   F  MTP 3, policy off (the pre-Opt-7 path)
#   A  MTP 4, --mtp-adaptive on, static 4096-id draft head (Opt 5 file)
#   S  MTP 4, --mtp-adaptive step --mtp-min 0 (exercises nd = 0..4 rounds)
# Every server's outputs must equal P's. Logs: out/opt7/serve_*.log, out/opt7/test_*.json. Exit 0 only if all passed.
M=${XTX_MODEL:-/models/unsloth/Qwen3.6-35B-A3B-MTP-GGUF/Qwen3.6-35B-A3B-UD-IQ3_XXS.gguf}
P=18557; O=out/opt7; mkdir -p $O; FAILED=0
BASE="--layers 3 --vocab-limit 16384 -c 2048 -ub 64 --budget-mb 1228 --cache-ram 200"
start() {  # tag args
  tag=$1; shift
  ./target/release/xtx serve -m $M --port $P --host 127.0.0.1 --log-requests $BASE "$@" > $O/serve_$tag.log 2>&1 &
  SP=$!
  for i in $(seq 1 900); do curl -fs 127.0.0.1:$P/health > /dev/null && return 0; kill -0 $SP 2>/dev/null || { echo "server $tag died"; tail -5 $O/serve_$tag.log; return 1; }; sleep 1; done
  return 1
}
stop() { kill $SP; wait $SP; }
t() { python3 tools/opt6_serve_test.py "$@" || FAILED=1; }
for c in "P --spec-draft-n-max 0" "F --spec-draft-n-max 3" "A --spec-draft-n-max 4 --mtp-adaptive on --draft-vocab 4096 --draft-vocab-file out/opt5/draft_vocab.bin --draft-adaptive off" \
         "S --spec-draft-n-max 4 --mtp-adaptive step --mtp-min 0"; do
  set -- $c; tag=$1; shift
  start $tag "$@" || exit 1
  t http://127.0.0.1:$P --run $O/test_$tag.json --n 60
  stop
  h=$(grep -o "rounds per nd [0-9/]*" $O/serve_$tag.log | awk '{split($4,a,"/"); for(i=1;i<=length(a);i++) s[i]+=a[i]; n=length(a)} END {for(i=1;i<=n;i++) printf "%s%d", (i>1?"/":""), s[i]}')
  echo "server $tag: $(grep -m1 'mtp draft count' $O/serve_$tag.log); rounds per nd over all requests: ${h:--}"
done
for x in F A S; do t --compare $O/test_P.json $O/test_$x.json; done
echo "opt7_serve_test: $([ $FAILED = 0 ] && echo ALL PASS || echo FAILURES)"
exit $FAILED

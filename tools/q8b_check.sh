#!/bin/sh
# Qwen4 sampled serving + greedy identity check (docs/QWEN4.md section 16). Inside the dev container:
#   ./run.sh sh tools/q8b_check.sh TAG REF_MODE [server flags...]
# Starts xtx serve with the flags, runs tools/q8b_serve_check.py (always writes out/q8b/ref_TAG.json; REF_MODE: save = nothing more; compare:F =
# compare with F (greedy + seeded sampled outputs); gcompare:F = greedy outputs only), stops the server.
# Env: XTX_BIN (default ./target/release/xtx), XTX_TEST_PORT, CHECK_ARGS (extra args of the check, e.g. --forced), SENV.
M=${XTX_Q4_MODEL:-/models/unsloth/Qwen4-35B-A3B-GGUF/UD-IQ3_XXS/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf}
TAG=$1; REF=$2; shift 2
P=${XTX_TEST_PORT:-18557}; BIN=${XTX_BIN:-./target/release/xtx}; OUT=${Q8B_OUT:-out/q8b}
mkdir -p $OUT
$SENV $BIN serve -m $M --port $P --host 127.0.0.1 --log-requests "$@" > $OUT/serve_$TAG.log 2>&1 &
SP=$!
for i in $(seq 1 900); do curl -fs 127.0.0.1:$P/health > /dev/null && break; kill -0 $SP 2>/dev/null || { echo "server died"; tail -5 $OUT/serve_$TAG.log; exit 1; }; sleep 1; done
case $REF in
  save) RA="";;
  compare:*) RA="--compare ${REF#compare:}";;
  gcompare:*) RA="--compare ${REF#gcompare:} --greedy-only-compare";;
  *) RA="";;
esac
python3 tools/q8b_serve_check.py http://127.0.0.1:$P $CHECK_ARGS --save $OUT/ref_$TAG.json $RA > $OUT/check_$TAG.log 2>&1; rc=$?
cat $OUT/check_$TAG.log
grep -E 'VRAM after|prompt cache:|sampling defaults' $OUT/serve_$TAG.log | head -4
kill $SP; wait $SP 2>/dev/null
exit $rc

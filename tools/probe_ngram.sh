#!/usr/bin/env bash
# Probe 2 (docs/QWEN4.md section 20): prompt-lookup (n-gram) drafting potential on recorded agent traffic. CPU only (no
# GPU device is passed to the container): `xtx ngram-probe` renders every replay item with the Qwen4 template (thinking
# off) plus its recorded reply, tokenizes it with the model's tokenizer and replays prompt lookup (k = 2, 3, 4 and the
# 4..2 back-off; D = 4, 8) over the recorded replies and over every earlier assistant turn of the longest item per session.
# PRIVACY: the replay set is mounted read-only and read BY PATH; the tool prints / writes aggregates only (rates,
# histograms, model speedups), never text, token ids or tool names. Output: out/probe/ngram-<date>/ (ngram.txt, ngram.json).
# Resources: nice 19, container memory capped at NGRAM_MEM (default 1536m; the machine's RAM is shared with production).
# Cost model flags (defaults: 2k-depth full-GPU numbers, docs/QWEN4.md 13.1 / 15): NGRAM_ARGS="--t-plain 6.6 --t-mtp2 10.0
# --mtp-tpr 2.59 --row 1.6" (override e.g. with the probe-1 round times of tools/probe_window.sh).
# Env: REPLAY_SET (tools/env.sh), XTX_Q4_MODEL, NGRAM_MEM, NGRAM_ARGS. Usage: tools/probe_ngram.sh [--limit N]
set -uo pipefail
cd "$(dirname "$0")/.."
. tools/env.sh
need_replay
M=${XTX_Q4_MODEL:-/models/unsloth/Qwen4-35B-A3B-GGUF/UD-IQ3_XXS/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf}
O=out/probe/ngram-$(date +%Y%m%d-%H%M); mkdir -p $O; chmod 700 $O
[ -x target/release/xtx ] || { echo "probe_ngram: build first (./build.sh)"; exit 1; }
echo "probe_ngram: $O (HEAD $(git rev-parse --short HEAD)$(git diff --quiet HEAD -- src || echo '+dirty'))"
nice -n 19 docker run --rm --user $(id -u):$(id -g) --memory ${NGRAM_MEM:-1536m} --memory-swap ${NGRAM_MEM:-1536m} \
  -v $PWD:/w -v $XTX_MODELS:/models:ro $REPLAY_VOL -w /w $XTX_IMAGE \
  nice -n 19 ./target/release/xtx ngram-probe --model $M --set /replay.json --json /w/$O/ngram.json ${NGRAM_ARGS:-} "$@" \
  > $O/ngram.txt 2> $O/stderr.txt
rc=$?
cat $O/ngram.txt
tail -3 $O/stderr.txt
echo "probe_ngram: rc=$rc; $O/ngram.txt (aggregates only)"
exit $rc

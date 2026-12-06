#!/usr/bin/env bash
# Probes before pass 4 (docs/QWEN4.md section 20): measurements that decide whether the review's optimisation items are
# worth implementing. Needs the WHOLE GPU: stop the other GPU users first (this script never stops containers; it
# aborts if more than XTX_MAX_USED_MB, default 3072, of VRAM is in use at start). Probe 2 (n-gram lookup) is CPU-only and
# separate: tools/probe_ngram.sh.
# Steps (default "calib probe1 probe4 probe8"; each with a timeout, a failing step is logged and the window continues):
#   calib   xtx prof-calib: DRAM read ceiling, WMMA f16 peak, no-op kernel chain in a hipGraph (= the launch boundary cost
#           on this GPU; probe 4's calibration). The profiles below use it (XTX_PROF_CALIB).
#   probe1  cost of each extra verify row: decode-bench on a real-text prompt (token ids of the first CORPUS file) at
#           2048 / 32768 / 131072 tokens, PLE on, full model: timed plain + MTP1/2 (MTP2 only at 128k), then profiled
#           (--profile, stamp method) plain steps and MTP rounds with 0, 1 and 2 drafts (--profile-nd 0,1,2: verify of 1,
#           2, 3 tokens); per-op-family increments per extra token (tools/probe_summary.py)
#   probe4  kernel-boundary fusion potential: launches per plain step / MTP2 round, boundary cost (calib), saved launches
#           and time of the review's candidate fusions (hc_pre into the preceding GEMV, idx_score into idx_prep, attention
#           merge at short depth), from the probe-1 profiles (CPU only)
#   probe8  full-model prefill profile: decode-bench --pp-reps 2 --profile on a 34816-token prompt (ub 2048): the profiled
#           prefill's ubatches at depth 2048 ("d2k") and 32768 ("d32k"); kernel families, TFLOP/s and GB/s vs peak
# A sampler records the device VRAM every 2 s; the peak of every step goes to steps.log.
# Output: out/probe/window-<date>/summary.md (tools/probe_summary.py), steps.log, per-step logs, profiles (prof_p1_*.json, prof_p8.json + .txt).
# Duration estimate (whole GPU): build ~4 min, calib 1, probe1 ~16 (2k 3, 32k 5, 128k 8), probe4 < 1, probe8 ~3: ~25 min;
# hard cap CAP_MIN (default 60) minutes.
# Env: CORPUS (tools/env.sh), PROBE_IDS (token ids file, default out/q6w/ids128k.txt when it has >= 131200 ids, else
# tokenized from CORPUS), XTX_Q4_MODEL, CAP_MIN, DEPTHS (probe 1, default "2048 32768 131072"), NSTEP (64).
# WINDOW_TEST=1: plumbing test next to other GPU workloads (<= 1.2 GiB): layer 3 (attention; TEST_LAYERS) streamed, 16k test
#   LM head, ctx 8192, depths 512 / 2048 / 4096, prefill ub 128 on a 2304-token prompt; numbers meaningless.
# SKIP_BUILD=1: use the existing build (the TEST runs).
# Usage: tools/probe_window.sh [steps]
set -uo pipefail
cd "$(dirname "$0")/.."
. tools/env.sh
STEPS=${1:-"calib probe1 probe4 probe8"}
TEST=${WINDOW_TEST:-0}
M=${XTX_Q4_MODEL:-/models/unsloth/Qwen4-35B-A3B-GGUF/UD-IQ3_XXS/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf}
O=out/probe/window-$(date +%Y%m%d-%H%M); [ $TEST = 1 ] && O=$O-test
mkdir -p $O; chmod 700 $O
CAP_MIN=${CAP_MIN:-60}; NSTEP=${NSTEP:-64}
T0=$(date +%s); DEADLINE=$((T0 + CAP_MIN * 60))
CTX=133120; DEPTHS=${DEPTHS:-"2048 32768 131072"}; UB=2048; P8LEN=34816; P8UB=2048
B="--budget-mb 23500"; TENV=""; CALARGS=""
IDS=${PROBE_IDS:-out/q6w/ids128k.txt}
if [ $TEST = 1 ]; then
  CTX=8192; DEPTHS=${TEST_DEPTHS:-"512 2048 4096"}; UB=128; P8LEN=2304; P8UB=128; NSTEP=16
  TENV="XTX_Q4_TEST_VOCAB=16384 XTX_PROF_LOG_MB=4"; B="--budget-mb ${TEST_BUDGET_MB:-900} --layers ${TEST_LAYERS:-3} --stream"; CALARGS="--read-mb 64 --set-mb 256"
  IDS=$O/test_ids.txt
fi
has() { [[ " $STEPS " == *" $1 "* ]]; }
log() { echo "[$(date +%T)] $*" | tee -a $O/steps.log; }
left() { echo $((DEADLINE - $(date +%s))); }
budget() { local l=$(( $(left) - 60 )); [ $l -lt 60 ] && { echo 0; return; }; echo $(( $1 < l ? $1 : l )); }
CARD=$(ls -d /sys/class/drm/card*/device 2>/dev/null | while read -r d; do [ -f "$d/mem_info_vram_used" ] && echo "$d" && break; done)
used=$(( $(cat $CARD/mem_info_vram_used) >> 20 ))
if [ $TEST != 1 ] && [ $used -gt ${XTX_MAX_USED_MB:-3072} ]; then
  echo "probe_window: $used MiB of VRAM in use - another GPU workload running? (stop it first; this script never does)"; exit 2; fi
( while :; do echo "$(date +%s) $(( $(cat $CARD/mem_info_vram_used 2>/dev/null || echo 0) >> 20 ))"; sleep 2; done ) > $O/vram.samples &
SAMPLER=$!
trap 'kill $SAMPLER 2>/dev/null' EXIT
vram_peak() { awk -v from="$1" '$1 >= from { if ($2 > m) m = $2 } END { print m + 0 }' $O/vram.samples; }
# run NAME CAP cmd...: timeout, output -> $O/NAME.txt, rc + VRAM peak -> steps.log; never aborts the window
run() {
  local name=$1 t; t=$(budget $2); shift 2
  [ $t = 0 ] && { log "skip $name (cap ${CAP_MIN} min)"; return 1; }
  local t0; t0=$(date +%s); log "start $name (timeout ${t}s)"
  timeout --kill-after=20 $t "$@" > $O/$name.txt 2>&1; local rc=$?
  log "end $name rc=$rc$([ $rc = 124 ] && echo ' TIMEOUT') in $(( $(date +%s) - t0 )) s; VRAM peak $(vram_peak $t0) MiB"
  grep -E '^Error|panicked|guard|fault' $O/$name.txt | head -3 >> $O/steps.log
  return $rc
}
log "probe window $O: HEAD $(git rev-parse --short HEAD)$(git diff --quiet HEAD -- src kernels || echo '+dirty'); VRAM used at start $used MiB; steps: $STEPS; depths $DEPTHS; cap $CAP_MIN min"
[ "${SKIP_BUILD:-0}" = 1 ] || ./build.sh > $O/build.txt 2>&1 || { log "build FAILED (see $O/build.txt)"; exit 1; }
X="./run.sh env $TENV ./target/release/xtx"
PCAL=""

# ---------------------------------------------------------------- calib (read ceiling, WMMA peak, boundary of a no-op chain)
if has calib; then
  run calib 300 ./run.sh ./target/release/xtx prof-calib $CALARGS --out /w/$O/calib.json
fi
[ -s $O/calib.json ] && PCAL="XTX_PROF_CALIB=/w/$O/calib.json"
XP="./run.sh env $TENV $PCAL ./target/release/xtx"

# ---------------------------------------------------------------- prompt token ids (real text)
if has probe1 || has probe8; then
  NI=$( (wc -w < $IDS) 2>/dev/null || echo 0)
  if [ $TEST = 1 ]; then ./run.sh ./target/release/xtx tokenize $M --file /w/docs/QWEN4.md > $IDS 2>/dev/null; NI=$(wc -w < $IDS)
  elif [ $NI -lt 131200 ]; then
    need_corpus; IDS=$O/ids.txt
    tools/llama_q4_ref.sh tokf /corpus/1.txt /w/$IDS 140000 > $O/tokf.txt 2>&1; NI=$(wc -w < $IDS 2>/dev/null || echo 0)
  fi
  log "prompt ids: $IDS ($NI ids$([ $TEST = 1 ] && echo ', TEST: xtx tokenizer, docs/QWEN4.md'))"
fi

# ---------------------------------------------------------------- probe 1: cost per extra verify row
if has probe1; then
  for d in $DEPTHS; do
    [ $d -le $NI ] || { log "skip probe1 depth $d (only $NI ids)"; continue; }
    R=2; MT="1,2"; [ $d -gt 40000 ] && { R=1; MT=2; }; [ $TEST = 1 ] && R=1
    run p1_$d 1200 $XP decode-bench $M --ctx $CTX $B --ple on --n $NSTEP --tokens-file /w/$IDS --prompt-len $d --ub $UB --runs $R \
      --mtp $MT --profile-nd 0,1,2 --profile /w/$O/prof_p1_$d.json
  done
fi

# ---------------------------------------------------------------- probe 8: prefill profile at depth 2k / 32k
if has probe8; then
  if [ $P8LEN -le $NI ]; then
    run p8 900 $XP decode-bench $M --ctx $CTX $B --ple on --n 8 --tokens-file /w/$IDS --prompt-len $P8LEN --ub $P8UB --runs 1 \
      --pp-reps 2 --mtp 2 --profile-nd 2 --profile /w/$O/prof_p8.json
  else log "skip probe8 (only $NI ids)"; fi
fi

# ---------------------------------------------------------------- summary (probe 4 = analysis of the probe-1 profiles)
SA=""; [ $TEST = 1 ] && SA="--test"
has probe4 && SA="$SA --probe4"
run summary 300 python3 tools/probe_summary.py $O $SA || log "summary failed (see $O/summary.txt)"
log "done in $(( ($(date +%s) - T0) / 60 )) min; summary $O/summary.md"

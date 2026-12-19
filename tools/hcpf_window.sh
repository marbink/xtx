#!/usr/bin/env bash
# NOTE: historical window. XTX_Q4_HCPF was removed in P1 (docs/REFACTOR_PLAN.md 1.3): the "old" runs now use the
# token-major kernels too, so only BASE_REV still measures the old kernels.
# Prefill hc mixer window (docs/QWEN4.md section 21): A/B of the token-major prefill hc mixers (XTX_Q4_HCPF=1, "new")
# against the current kernels (XTX_Q4_HCPF=0, "old", same binary) and the base commit BASE_REV (the commit before the
# change, built into out/hcpf/base), on the WHOLE GPU. Stop the other GPU users first: this script never stops
# containers and refuses to start if more than XTX_MAX_USED_MB (default 3072) of VRAM is in use.
# Steps (default "build ident pp prof"; each with a timeout, a failing step is logged and the window continues):
#   build  ./build.sh (HEAD) + tools/build_rev.sh BASE_REV out/hcpf/base (CPU only)
#   ident  XTX_CHECK=1 generate on the 21 prompts (tools/m4_prompts + tools/q6_prompts), 128 greedy tokens, ctx 8192:
#          new --mtp 2 --mtp-force (plain decode + forced drafts; verify rows bitwise vs the decode steps), new --mtp 2,
#          old --mtp 2, base --mtp 2. Every prompt's prefill runs the
#          batched prefill with its own M (= prompt length: odd sizes, < 64, ...). Pass = new plain == new MTP2 == old
#          MTP2 == base MTP2 token ids on 21 / 21, forced-draft verify rows 0 differing, no guard / fault.
#   pp     decode-bench prefill speed on the real-text prompt (token ids of the first CORPUS file) at 2048 / 32768 /
#          131072 tokens, ub 2048, PLE on: PP = median of the warm prefills (--pp-reps 3; 2 at 128k), new vs old
#          (interleaved per depth), base at 2048 / 32768
#   prof   probe-8 style profile (--profile, stamp method) of a 34816-token prefill, ub 2048: ubatches at depth 2k and
#          32k, new and old; hc mixer time per role and the ubatch totals
# A sampler records the device VRAM every 2 s (peaks per step in steps.log). Output: out/hcpf/window-<date>/summary.md
# (tools/hcpf_summary.py), steps.log, per-step logs, profiles.
# Duration estimate (whole GPU): build ~5 min (base + head), ident ~8 (4 runs x ~1.5 min + base groups), pp ~17 (2k
# 3 x 1.5, 32k 3 x 2, 128k 2 x 4), prof ~7 (2 x 3.5): ~37 min; hard cap CAP_MIN (default 60).
# Env: BASE_REV (default 4eae776, the commit before the change), CORPUS (tools/env.sh), IDS (token ids file, default
# out/q6w/ids128k.txt), XTX_Q4_MODEL, CAP_MIN, DEPTHS ("2048 32768 131072").
# WINDOW_TEST=1: plumbing test next to other GPU workloads (<= 1.2 GiB): layer 3 (attention + MoE; TEST_LAYERS)
#   streamed, 16k test LM head, ctx 8192, 3 prompts, depths 512 / 2048 of this repository's docs, ub 512, profile of a
#   2304-token prompt at ub 256; numbers meaningless.
# SKIP_BUILD=1: use the existing builds.
# Usage: tools/hcpf_window.sh [steps]
set -uo pipefail
cd "$(dirname "$0")/.."
. tools/env.sh
STEPS=${1:-"build ident pp prof"}
TEST=${WINDOW_TEST:-0}
M=${XTX_Q4_MODEL:-/models/unsloth/Qwen4-35B-A3B-GGUF/UD-IQ3_XXS/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf}
BASE_REV=${BASE_REV:-4eae776}
BASE=out/hcpf/base
O=out/hcpf/window-$(date +%Y%m%d-%H%M); [ $TEST = 1 ] && O=$O-test
mkdir -p $O; chmod 700 $O
CAP_MIN=${CAP_MIN:-60}
T0=$(date +%s); DEADLINE=$((T0 + CAP_MIN * 60))
CTX=133120; DEPTHS=${DEPTHS:-"2048 32768 131072"}; UB=2048; P8LEN=34816; P8UB=2048; N=128
B="--budget-mb 23500"; TENV=""
IDS=${IDS:-out/q6w/ids128k.txt}
PLIST=$(ls tools/m4_prompts/*.txt tools/q6_prompts/*.txt)
if [ $TEST = 1 ]; then
  CTX=8192; DEPTHS=${TEST_DEPTHS:-"512 2048"}; UB=512; P8LEN=2304; P8UB=256; N=16
  TENV="XTX_Q4_TEST_VOCAB=16384"; B="--budget-mb ${TEST_BUDGET_MB:-900} --layers ${TEST_LAYERS:-3} --stream"
  IDS=$O/test_ids.txt
  PLIST="tools/m4_prompts/k01_fib.txt tools/m4_prompts/c01_sky.nothink.txt tools/q6_prompts/q03_mutex.chat.txt"
fi
has() { [[ " $STEPS " == *" $1 "* ]]; }
log() { echo "[$(date +%T)] $*" | tee -a $O/steps.log; }
left() { echo $((DEADLINE - $(date +%s))); }
budget() { local l=$(( $(left) - 60 )); [ $l -lt 60 ] && { echo 0; return; }; echo $(( $1 < l ? $1 : l )); }
CARD=$(ls -d /sys/class/drm/card*/device 2>/dev/null | while read -r d; do [ -f "$d/mem_info_vram_used" ] && echo "$d" && break; done)
used=$(( $(cat $CARD/mem_info_vram_used) >> 20 ))
if [ $TEST != 1 ] && [ $used -gt ${XTX_MAX_USED_MB:-3072} ]; then
  echo "hcpf_window: $used MiB of VRAM in use - another GPU workload running? (stop it first; this script never does)"; exit 2; fi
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
  grep -E '^Error|panicked|guard|fault|MISMATCH' $O/$name.txt | head -3 >> $O/steps.log
  return $rc
}
log "hcpf window $O: HEAD $(git rev-parse --short HEAD)$(git diff --quiet HEAD -- src kernels || echo '+dirty'), base $BASE_REV; VRAM used at start $used MiB; steps: $STEPS; depths $DEPTHS; cap $CAP_MIN min"
if has build && [ "${SKIP_BUILD:-0}" != 1 ]; then
  ./build.sh > $O/build.txt 2>&1 || { log "build FAILED (see $O/build.txt)"; exit 1; }
  tools/build_rev.sh $BASE_REV $BASE >> $O/build.txt 2>&1 || { log "base build FAILED (see $O/build.txt)"; exit 1; }
  log "built HEAD + base $(cat $BASE/REV | cut -c1-9)"
fi
[ -x $BASE/xtx ] || { log "no base binary in $BASE (run the build step)"; exit 1; }
# XN / XO: HEAD with the new / old prefill hc mixers; XBA: the base binary with its own kernels (working dir $BASE)
XN="./run.sh env XTX_Q4_HCPF=1 $TENV ./target/release/xtx"
XO="./run.sh env XTX_Q4_HCPF=0 $TENV ./target/release/xtx"
XBA="./run.sh env -C /w/$BASE $TENV ./xtx"

# ---------------------------------------------------------------- ident (XTX_CHECK=1)
if has ident; then
  PROMPTS=$(echo $PLIST | tr ' ' '\n' | sed 's|^|/w/|' | paste -sd,)
  G="generate $M --ctx 8192 $B --n $N --ignore-eos"
  XTX_CHECK=1 run ident_force2 900 $XN $G --prompt-file $PROMPTS --auto-chat --mtp 2 --mtp-force
  XTX_CHECK=1 run ident_new2 600 $XN $G --prompt-file $PROMPTS --auto-chat --mtp 2
  XTX_CHECK=1 run ident_old2 600 $XO $G --prompt-file $PROMPTS --auto-chat --mtp 2
  XTX_CHECK=1 run ident_base2 600 $XBA $G --prompt-file $PROMPTS --auto-chat --mtp 2
fi

# ---------------------------------------------------------------- prompt token ids (real text)
if has pp || has prof; then
  if [ $TEST = 1 ]; then ./run.sh ./target/release/xtx tokenize $M --file /w/docs/QWEN4.md > $IDS 2>/dev/null
  elif [ ! -s $IDS ]; then
    need_corpus; IDS=$O/ids.txt
    tools/llama_q4_ref.sh tokf /corpus/1.txt /w/$IDS 140000 > $O/tokf.txt 2>&1
  fi
  NI=$( (wc -w < $IDS) 2>/dev/null || echo 0)
  log "prompt ids: $IDS ($NI ids)"
fi

# ---------------------------------------------------------------- pp (warm prefill medians)
if has pp; then
  for d in $DEPTHS; do
    [ $d -le $NI ] || { log "skip pp depth $d (only $NI ids)"; continue; }
    R=3; [ $d -gt 40000 ] && R=2; [ $TEST = 1 ] && R=1
    DB="decode-bench $M --ctx $CTX $B --ple on --n 16 --tokens-file /w/$IDS --prompt-len $d --ub $UB --runs 1 --pp-reps $R"
    run pp_new_$d 900 $XN $DB
    run pp_old_$d 900 $XO $DB
    [ $d -le 40000 ] && run pp_base_$d 900 $XBA $DB
    grep -h '^prefill reps' $O/pp_*_$d.txt 2>/dev/null | head -3 >> $O/steps.log
  done
fi

# ---------------------------------------------------------------- prof (probe-8 style prefill profile, new and old)
if has prof; then
  if [ $P8LEN -le $NI ]; then
    for v in new old; do
      f=$XN; [ $v = old ] && f=$XO
      run p8_$v 900 $f decode-bench $M --ctx $CTX $B --ple on --n 8 --tokens-file /w/$IDS --prompt-len $P8LEN --ub $P8UB --runs 1 \
        --pp-reps 2 --profile /w/$O/prof_p8_$v.json
    done
  else log "skip prof (only $NI ids)"; fi
fi

SA=""; [ $TEST = 1 ] && SA="--test"
run summary 300 python3 tools/hcpf_summary.py $O $SA || log "summary failed (see $O/summary.txt)"
log "done in $(( ($(date +%s) - T0) / 60 )) min; summary $O/summary.md"

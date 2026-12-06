#!/usr/bin/env bash
# B1 window (docs/QWEN4.md section 22): A/B of the batched MTP verify attention (XTX_Q4_VATT=1, "new") against the
# per-token path (XTX_Q4_VATT=0, "old") in the same binary, on the WHOLE GPU. Stop the other GPU users first: this
# script never stops containers and refuses to start if more than XTX_MAX_USED_MB (default 3072) of VRAM is in use.
# Steps (default "build calib ident tg prof pp"; each with a timeout, a failing step is logged and the window continues):
#   build  ./build.sh (HEAD)
#   calib  xtx prof-calib: DRAM read ceiling, WMMA f16 peak, no-op launch boundary (used by the profiles and the
#          "distance from the limit" section)
#   ident  XTX_CHECK=1 generate on the 21 prompts (tools/m4_prompts + tools/q6_prompts), 128 greedy tokens, ctx 8192:
#          new --mtp 2 --mtp-force (plain decode + forced drafts; verify rows bitwise vs the decode steps), new --mtp 2,
#          old --mtp 2; plus forced drafts on real-text token prompts that put the verify on the QSA boundaries:
#          2030 tokens + 64 (the 2048 / 2050 cell crossing: short path -> full QSA path), 4097 + 32 and 9001 + 32
#          (selection active, partial pools at every phase of the 4-cell pool), each with --mtp 2 and --mtp 4 (B = 5).
#          Pass = new plain == new MTP2 == old MTP2 on 21 / 21, every forced run 0 differing verify rows, no guard / fault.
#   tg     decode-bench (plain + MTP2, 128 tokens, --runs 2) on the real-text prompt at 2048 / 32768 / 131072 tokens,
#          PLE on, new and old alternating per process (REPS pairs, default 3): median and spread of the tok/s
#   prof   probe-1 profile (--profile-nd 0,1,2: verify of 1 / 2 / 3 tokens), new and old, at the same depths
#   pp     decode-bench --pp-reps 2 --profile on a 34816-token prompt (ub 2048, new): prefill FLOPs per token for the
#          roofline section (the prefill path is unchanged by B1)
# A sampler records the device VRAM every 2 s (peaks per step in steps.log). Output: out/b1/window-<date>/summary.md
# (tools/b1_summary.py, with the "distance from the limit" section of tools/roofline_summary.py), steps.log, logs, profiles.
# Duration estimate (whole GPU): build ~5 min, calib 1, ident ~9, tg ~14 (3 pairs: 2k 6 x 0.5, 32k 6 x 0.8, 128k 6 x 1),
# prof ~19 (2 x (1 + 2.5 + 6)), pp ~3: ~50 min; hard cap CAP_MIN (default 80).
# Env: CORPUS (tools/env.sh), IDS (token ids file, default out/q6w/ids128k.txt), XTX_Q4_MODEL, CAP_MIN, DEPTHS
# ("2048 32768 131072"), REPS (3).
# WINDOW_TEST=1: plumbing test next to other GPU workloads (<= 1.3 GiB): layer 3 (attention + MoE; TEST_LAYERS) streamed,
#   16k test LM head, ctx 16384, 3 prompts, depths 2048 / 4096 of this repository's docs; numbers meaningless.
# SKIP_BUILD=1: use the existing build.
# Usage: tools/b1_window.sh [steps]
set -uo pipefail
cd "$(dirname "$0")/.."
. tools/env.sh
STEPS=${1:-"build calib ident tg prof pp"}
TEST=${WINDOW_TEST:-0}
M=${XTX_Q4_MODEL:-/models/unsloth/Qwen4-35B-A3B-GGUF/UD-IQ3_XXS/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf}
O=out/b1/window-$(date +%Y%m%d-%H%M); [ $TEST = 1 ] && O=$O-test
mkdir -p $O; chmod 700 $O
CAP_MIN=${CAP_MIN:-80}; REPS=${REPS:-3}
T0=$(date +%s); DEADLINE=$((T0 + CAP_MIN * 60))
CTX=133120; DEPTHS=${DEPTHS:-"2048 32768 131072"}; UB=2048; P8LEN=34816; P8UB=2048; N=128; NSTEP=64
B="--budget-mb 23500"; TENV=""; CALARGS=""; ICTX=16384
IDS=${IDS:-out/q6w/ids128k.txt}
PLIST=$(ls tools/m4_prompts/*.txt tools/q6_prompts/*.txt)
if [ $TEST = 1 ]; then
  CTX=16384; DEPTHS=${TEST_DEPTHS:-"2048 4096"}; UB=512; P8LEN=4096; P8UB=512; N=16; NSTEP=16; REPS=1
  TENV="XTX_Q4_TEST_VOCAB=16384 XTX_PROF_LOG_MB=4"; B="--budget-mb ${TEST_BUDGET_MB:-1200} --layers ${TEST_LAYERS:-3} --stream"
  CALARGS="--read-mb 64 --set-mb 256"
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
  echo "b1_window: $used MiB of VRAM in use - another GPU workload running? (stop it first; this script never does)"; exit 2; fi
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
  grep -E '^Error|panicked|guard|fault|MISMATCH|DIFFER' $O/$name.txt | grep -v 'guard mode' | head -3 >> $O/steps.log
  return $rc
}
log "b1 window $O: HEAD $(git rev-parse --short HEAD)$(git diff --quiet HEAD -- src kernels || echo '+dirty'); VRAM used at start $used MiB; steps: $STEPS; depths $DEPTHS; reps $REPS; cap $CAP_MIN min"
if has build && [ "${SKIP_BUILD:-0}" != 1 ]; then
  ./build.sh > $O/build.txt 2>&1 || { log "build FAILED (see $O/build.txt)"; exit 1; }
  log "built HEAD"
fi
PCAL=""
if has calib; then run calib 300 ./run.sh ./target/release/xtx prof-calib $CALARGS --out /w/$O/calib.json; fi
[ -s $O/calib.json ] && PCAL="XTX_PROF_CALIB=/w/$O/calib.json"
# XN / XO: the batched / per-token verify attention
XN="./run.sh env XTX_Q4_VATT=1 $TENV $PCAL ./target/release/xtx"
XO="./run.sh env XTX_Q4_VATT=0 $TENV $PCAL ./target/release/xtx"

# ---------------------------------------------------------------- prompt token ids (real text)
if [ $TEST = 1 ]; then ./run.sh ./target/release/xtx tokenize $M --file /w/docs/QWEN4.md > $IDS 2>/dev/null
elif [ ! -s $IDS ]; then
  need_corpus; IDS=$O/ids.txt
  tools/llama_q4_ref.sh tokf /corpus/1.txt /w/$IDS 140000 > $O/tokf.txt 2>&1
fi
NI=$( (wc -w < $IDS) 2>/dev/null || echo 0)
log "prompt ids: $IDS ($NI ids)"
ids_csv() { tr -s ' \n' '\n' < $IDS | grep -v '^$' | head -n $1 | paste -sd,; }

# ---------------------------------------------------------------- ident (XTX_CHECK=1)
if has ident; then
  PROMPTS=$(echo $PLIST | tr ' ' '\n' | sed 's|^|/w/|' | paste -sd,)
  G="generate $M --ctx 8192 $B --n $N --ignore-eos"
  XTX_CHECK=1 run ident_force2 900 $XN $G --prompt-file $PROMPTS --auto-chat --mtp 2 --mtp-force
  XTX_CHECK=1 run ident_new2 600 $XN $G --prompt-file $PROMPTS --auto-chat --mtp 2
  XTX_CHECK=1 run ident_old2 600 $XO $G --prompt-file $PROMPTS --auto-chat --mtp 2
  # QSA boundaries: 2048 / 2050 crossing, selection active with partial pools (real-text token prompts)
  for pl in 2030:64 4097:32 9001:32; do
    l=${pl%:*}; n=${pl#*:}
    [ $l -le $NI ] || { log "skip ident_qsa_$l (only $NI ids)"; continue; }
    for nd in 2 4; do
      XTX_CHECK=1 run ident_qsa_${l}_f$nd 600 $XN generate $M --ctx $ICTX $B --n $n --ignore-eos --tokens $(ids_csv $l) --mtp $nd --mtp-force
    done
  done
fi

# ---------------------------------------------------------------- tg (alternating new / old processes)
if has tg; then
  for d in $DEPTHS; do
    [ $d -le $NI ] || { log "skip tg depth $d (only $NI ids)"; continue; }
    DB="decode-bench $M --ctx $CTX $B --ple on --n $N --tokens-file /w/$IDS --prompt-len $d --ub $UB --runs 2 --mtp 2"
    for r in $(seq 1 $REPS); do
      run tg_new_${d}_$r 900 $XN $DB
      run tg_old_${d}_$r 900 $XO $DB
    done
  done
fi

# ---------------------------------------------------------------- prof (probe-1 profiles, new and old)
if has prof; then
  for d in $DEPTHS; do
    [ $d -le $NI ] || continue
    for v in new old; do
      f=$XN; [ $v = old ] && f=$XO
      run p1_${v}_$d 1200 $f decode-bench $M --ctx $CTX $B --ple on --n $NSTEP --tokens-file /w/$IDS --prompt-len $d --ub $UB --runs 1 \
        --mtp 2 --profile-nd 0,1,2 --profile /w/$O/prof_p1_${v}_$d.json
    done
  done
fi

# ---------------------------------------------------------------- pp (prefill profile for the roofline section)
if has pp; then
  if [ $P8LEN -le $NI ]; then
    run p8 900 $XN decode-bench $M --ctx $CTX $B --ple on --n 8 --tokens-file /w/$IDS --prompt-len $P8LEN --ub $P8UB --runs 1 \
      --pp-reps 2 --profile /w/$O/prof_p8.json
  else log "skip pp (only $NI ids)"; fi
fi

SA=""; [ $TEST = 1 ] && SA="--test"
run summary 300 python3 tools/b1_summary.py $O $SA || log "summary failed (see $O/summary.txt)"
log "done in $(( ($(date +%s) - T0) / 60 )) min; summary $O/summary.md"

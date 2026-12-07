#!/usr/bin/env bash
# F1 window (docs/QWEN4.md section 24): A/B of the fused Qwen4 MoE launches (XTX_Q4_MOEFUSE=1, "new": routed + shared
# (Q8_0) gate/up + swiglu in ONE launch, routed + shared down in ONE launch; -3 launches per layer pass) against the
# separate launches (XTX_Q4_MOEFUSE=0 / unset, "old") in the same binary, on the WHOLE GPU. Stop the other GPU users
# first: this script never stops containers and refuses to start if more than XTX_MAX_USED_MB (default 3072) of VRAM
# is in use.
# Steps (default "build calib kident ident tg prof"; each with a timeout, a failing step is logged, the window continues):
#   build   ./build.sh (HEAD)
#   calib   xtx prof-calib (read ceiling, no-op boundary; used by the profiles)
#   kident  xtx moe-bench --act --moefuse on real layers 3 / 24 / 33 (every routed / shared type pair: IQ3_XXS gu + IQ3_S
#           down, IQ4_XS gu + Q4_K down, IQ3_S gu + IQ4_XS down), B = 1..5: every output word fused vs separate
#   ident   as tools/b1_window.sh: XTX_CHECK=1 generate on the 21 prompts (tools/m4_prompts + tools/q6_prompts), 128 greedy
#           tokens: new --mtp 2 --mtp-force (forced drafts; verify rows bitwise vs the decode steps), new --mtp 2, old
#           --mtp 2, plus forced drafts at the QSA boundaries (2030 + 64, 4097 + 32, 9001 + 32 tokens, --mtp 2 / 4).
#           Pass = new plain == new MTP2 == old MTP2 on 21 / 21, 0 differing verify rows, no guard / fault. The summary
#           also compares the generated ids of new and old run for run.
#   tg      decode-bench (plain + MTP2) on the real-text prompt at 2048 / 32768 tokens, new and old alternating per process
#   prof    probe-1 profile (--profile-nd 0,1,2), new and old, at the same depths: launches and us per family
# Output: out/f1/window-<date>/summary.md (tools/b1_summary.py), steps.log, logs, profiles. Duration: ~45 min, cap CAP_MIN (70).
# Env: CORPUS (tools/env.sh), IDS (token ids file, default out/q6w/ids128k.txt), XTX_Q4_MODEL, CAP_MIN, DEPTHS, REPS (3).
# WINDOW_TEST=1: plumbing test next to other GPU workloads (<= 1.3 GiB): layer 3 streamed, 16k test head; numbers meaningless.
# SKIP_BUILD=1: use the existing build.
# Usage: tools/f1_window.sh [steps]
set -uo pipefail
cd "$(dirname "$0")/.."
. tools/env.sh
STEPS=${1:-"build calib kident ident tg prof"}
TEST=${WINDOW_TEST:-0}
M=${XTX_Q4_MODEL:-/models/unsloth/Qwen4-35B-A3B-GGUF/UD-IQ3_XXS/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf}
O=out/f1/window-$(date +%Y%m%d-%H%M); [ $TEST = 1 ] && O=$O-test
mkdir -p $O; chmod 700 $O
CAP_MIN=${CAP_MIN:-70}; REPS=${REPS:-3}
T0=$(date +%s); DEADLINE=$((T0 + CAP_MIN * 60))
CTX=133120; DEPTHS=${DEPTHS:-"2048 32768"}; UB=2048; P8LEN=34816; P8UB=2048; N=128; NSTEP=64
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
  echo "f1_window: $used MiB of VRAM in use - another GPU workload running? (stop it first; this script never does)"; exit 2; fi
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
log "f1 window $O: HEAD $(git rev-parse --short HEAD)$(git diff --quiet HEAD -- src kernels || echo '+dirty'); VRAM used at start $used MiB; steps: $STEPS; depths $DEPTHS; reps $REPS; cap $CAP_MIN min"
if has build && [ "${SKIP_BUILD:-0}" != 1 ]; then
  ./build.sh > $O/build.txt 2>&1 || { log "build FAILED (see $O/build.txt)"; exit 1; }
  log "built HEAD"
fi
PCAL=""
if has calib; then run calib 300 ./run.sh ./target/release/xtx prof-calib $CALARGS --out /w/$O/calib.json; fi
[ -s $O/calib.json ] && PCAL="XTX_PROF_CALIB=/w/$O/calib.json"
# XN / XO: fused / separate MoE launches
XN="./run.sh env XTX_Q4_MOEFUSE=1 $TENV $PCAL ./target/release/xtx"
XO="./run.sh env XTX_Q4_MOEFUSE=0 $TENV $PCAL ./target/release/xtx"

# ---------------------------------------------------------------- prompt token ids (real text)
if [ $TEST = 1 ]; then ./run.sh ./target/release/xtx tokenize $M --file /w/docs/QWEN4.md > $IDS 2>/dev/null
elif [ ! -s $IDS ]; then
  need_corpus; IDS=$O/ids.txt
  tools/llama_q4_ref.sh tokf /corpus/1.txt /w/$IDS 140000 > $O/tokf.txt 2>&1
fi
NI=$( (wc -w < $IDS) 2>/dev/null || echo 0)
log "prompt ids: $IDS ($NI ids)"
ids_csv() { tr -s ' \n' '\n' < $IDS | grep -v '^$' | head -n $1 | paste -sd,; }

# ---------------------------------------------------------------- kident (moe-bench identity on real layers)
if has kident; then
  KL="3,24 33"; [ $TEST = 1 ] && KL="3"
  for l in $KL; do
    run kident_$(echo $l | tr , _) 300 ./run.sh ./target/release/xtx moe-bench $M --layers $l --act --moefuse --no-ident --rounds 16
  done
fi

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

SA=""; [ $TEST = 1 ] && SA="--test"
run summary 300 env SUMMARY_TITLE="F1 window summary (XTX_Q4_MOEFUSE new=1 / old=0)" python3 tools/b1_summary.py $O $SA || log "summary failed (see $O/summary.txt)"
log "done in $(( ($(date +%s) - T0) / 60 )) min; summary $O/summary.md"

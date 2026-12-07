#!/usr/bin/env bash
# R1 window (docs/QWEN4.md section 25): where is the engine farthest from the hardware limit? Per-kernel roofline from
# the profiler (tools/roofline_kernels.py) plus the microbenchmarks the profile data cannot give: the bandwidth a
# small streaming kernel really reaches at the byte counts of the real ops (calibrated per-size ceiling), the real GEMV
# shapes against that ceiling (batch 1 / 3, 8 / 16 / 32 experts), the prefill GEMM shapes against the WMMA peak, and
# the attention kernels (prefill ub 2048, decode / verify) against bytes and FLOPs. Only EXISTING kernels and commands
# run (xtx prof-calib, bench-read, bench-gemv, gemm-bench, fattn-bench, decode-bench --profile): no new GPU code, so
# no new addressing to bound-check; every microbenchmark allocates <= 1.2 GiB (bench-gemv refuses more), smallest
# configurations first, XTX_CHECK is not needed (nothing is compared) but the profiler's own guards stay on.
# Whole GPU: stop the other GPU users first (this script never stops containers) - it refuses to start if more than
# XTX_MAX_USED_MB (default 3072) of VRAM is in use. WINDOW_TEST=1: plumbing test next to other workloads (<= 1.2 GiB, one
# layer streamed, 1 rep; refuses if less than 1.6 GiB of VRAM is free); numbers meaningless.
# Steps (default "build calib mb prof pp summary"; each step has a timeout, a failing one is logged, the window goes on):
#   build  ./build.sh (HEAD)
#   calib  xtx prof-calib (read ceiling, WMMA peak, no-op launch in a hipGraph) - used by the profiles and the summary
#   mb     microbenchmarks, ALTERNATING per rep (REPS, default 2): [bench-read size ladder | bench-gemv real shapes |
#          gemm-bench prefill shapes | fattn-bench] one after the other, so clock / thermal drift hits all alike;
#          the summary takes the median over reps
#   prof   probe-1 profile (decode step + MTP rounds with verify of 1 / 2 / 3 tokens, --profile-nd 0,1,2) at DEPTHS,
#          new annotations (bytes / FLOPs of every verify GEMV, src/q4spec.rs)
#   pp     decode-bench --pp-reps 2 --profile on a 34816-token prompt (ub 2048): per-op prefill profile at depths d0..d32k
#   summary tools/r1_summary.py: microbenchmark tables + tools/roofline_kernels.py of the profiles -> summary.md
# Duration estimate (whole GPU): build 5, calib 1, mb ~12, prof ~6 x 3 depths = 18 (1 run each), pp 3: ~40 min; hard cap CAP_MIN (default 60).
# Env: XTX_Q4_MODEL (GGUF path inside the container), IDS (token ids file, default out/q6w/ids128k.txt), CORPUS (tools/env.sh), CAP_MIN,
# DEPTHS ("2048 32768 131072"), REPS (2), SKIP_BUILD=1.
# Output: out/r1/window-<date>/ (summary.md, steps.log, mb_*.txt, prof_p1_<depth>.json, prof_p8.json, vram.samples).
# Usage: tools/r1_window.sh [steps]
set -uo pipefail
cd "$(dirname "$0")/.."
. tools/env.sh
STEPS=${1:-"build calib mb prof pp summary"}
TEST=${WINDOW_TEST:-0}
M=${XTX_Q4_MODEL:-/models/unsloth/Qwen4-35B-A3B-GGUF/UD-IQ3_XXS/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf}
O=out/r1/window-$(date +%Y%m%d-%H%M); [ $TEST = 1 ] && O=$O-test
mkdir -p $O; chmod 700 $O
CAP_MIN=${CAP_MIN:-60}; REPS=${REPS:-2}
T0=$(date +%s); DEADLINE=$((T0 + CAP_MIN * 60))
CTX=133120; DEPTHS=${DEPTHS:-"2048 32768 131072"}; UB=2048; P8LEN=34816; N=64
B="--budget-mb 23500"; TENV=""; CALARGS=""; GV="--reps 7 --ms 30"; GVC=""
SIZES="1 2 4 8 16 32 64"; BLOCKS="64,128,256,512,1024,2304,3072"; FADEPTHS="2048 32768 131072"
IDS=${IDS:-out/q6w/ids128k.txt}
if [ $TEST = 1 ]; then
  CTX=16384; DEPTHS=${TEST_DEPTHS:-"2048"}; UB=512; P8LEN=4096; N=16; REPS=1
  TENV="XTX_Q4_TEST_VOCAB=16384 XTX_PROF_LOG_MB=4"; B="--budget-mb ${TEST_BUDGET_MB:-1200} --layers ${TEST_LAYERS:-3} --stream"
  CALARGS="--read-mb 64 --set-mb 256"; GV="--reps 3 --ms 10"; GVC="--cold-mb 128"
  SIZES="1 4 16"; BLOCKS="128,1024"; FADEPTHS="2048"; IDS=$O/test_ids.txt
fi
has() { [[ " $STEPS " == *" $1 "* ]]; }
log() { echo "[$(date +%T)] $*" | tee -a $O/steps.log; }
left() { echo $((DEADLINE - $(date +%s))); }
budget() { local l=$(( $(left) - 60 )); [ $l -lt 60 ] && { echo 0; return; }; echo $(( $1 < l ? $1 : l )); }
CARD=$(ls -d /sys/class/drm/card*/device 2>/dev/null | while read -r d; do [ -f "$d/mem_info_vram_used" ] && echo "$d" && break; done)
used=$(( $(cat $CARD/mem_info_vram_used) >> 20 )); total=$(( $(cat $CARD/mem_info_vram_total) >> 20 ))
if [ $TEST != 1 ] && [ $used -gt ${XTX_MAX_USED_MB:-3072} ]; then
  echo "r1_window: $used MiB of VRAM in use - another GPU workload running? (stop it first; this script never does)"; exit 2; fi
if [ $TEST = 1 ] && [ $((total - used)) -lt 1600 ]; then echo "r1_window: test mode needs 1.6 GiB free VRAM, have $((total - used)) MiB"; exit 2; fi
( while :; do echo "$(date +%s) $(( $(cat $CARD/mem_info_vram_used 2>/dev/null || echo 0) >> 20 ))"; sleep 2; done ) > $O/vram.samples &
SAMPLER=$!
trap 'kill $SAMPLER 2>/dev/null' EXIT
vram_peak() { awk -v from="$1" '$1 >= from { if ($2 > m) m = $2 } END { print m + 0 }' $O/vram.samples; }
run() {
  local name=$1 t; t=$(budget $2); shift 2
  [ $t = 0 ] && { log "skip $name (cap ${CAP_MIN} min)"; return 1; }
  local t0; t0=$(date +%s); log "start $name (timeout ${t}s)"
  timeout --kill-after=20 $t "$@" > $O/$name.txt 2>&1; local rc=$?
  log "end $name rc=$rc$([ $rc = 124 ] && echo ' TIMEOUT') in $(( $(date +%s) - t0 )) s; VRAM peak $(vram_peak $t0) MiB"
  grep -E '^Error|panicked|guard|fault|MISMATCH|DIFFER' $O/$name.txt | grep -v 'guard mode' | head -3 >> $O/steps.log
  return $rc
}
log "r1 window $O: HEAD $(git rev-parse --short HEAD)$(git diff --quiet HEAD -- src kernels || echo '+dirty'); VRAM used at start $used MiB; steps: $STEPS; depths $DEPTHS; reps $REPS; cap $CAP_MIN min"
if has build && [ "${SKIP_BUILD:-0}" != 1 ]; then
  ./build.sh > $O/build.txt 2>&1 || { log "build FAILED (see $O/build.txt)"; exit 1; }
  log "built HEAD"
fi
PCAL=""
if has calib; then run calib 300 ./run.sh ./target/release/xtx prof-calib $CALARGS --out /w/$O/calib.json; fi
[ -s $O/calib.json ] && PCAL="XTX_PROF_CALIB=/w/$O/calib.json"
X="./run.sh env $TENV $PCAL ./target/release/xtx"
XP="./run.sh ./target/release/xtx"

# ---------------------------------------------------------------- mb: microbenchmarks, alternating per rep
# shapes: name tensor extra-args (the real op's weight bytes per call come from the bench-gemv header line)
SHAPES="
attn_qkv:blk.3.attn_q.weight:
attn_out:blk.3.attn_output.weight:
gdn_qkvz:blk.4.attn_qkv_gate.weight:
gdn_out:blk.4.ssm_out.weight:
router:blk.3.ffn_gate_inp.weight:
shexp_gate:blk.3.ffn_gate_shexp.weight:
head:output.weight:
moe_gate_e8:blk.3.ffn_gate_exps.weight:--experts 8
moe_gate_e16:blk.3.ffn_gate_exps.weight:--experts 16
moe_gate_e32:blk.3.ffn_gate_exps.weight:--experts 32
moe_down_e8:blk.3.ffn_down_exps.weight:--experts 8
moe_down_e16:blk.3.ffn_down_exps.weight:--experts 16
moe_down_e32:blk.3.ffn_down_exps.weight:--experts 32
"
# bench-gemv takes one tensor per call; batch 3 for the 2-D tensors (gemvb)
if has mb; then
  for r in $(seq 1 $REPS); do
    # (1) streaming ceiling of a small kernel: size ladder x grid sizes (bench-read, rotating through 512 MB)
    for s in $SIZES; do
      run mb_read_${s}MiB_$r 300 $XP bench-read --mb-per-call $s --blocks $BLOCKS --set-mb $([ $TEST = 1 ] && echo 128 || echo 512)
    done
    # (2) the real GEMV shapes, cold, default configuration of the engine, B = 1 (and 3 for 2-D tensors)
    for sh in $(echo "$SHAPES" | tr ' ' '~' | grep .); do
      sh=${sh//\~/ }; IFS=: read -r nm tn ex <<< "$sh"
      run mb_gemv_${nm}_b1_$r 240 $XP bench-gemv $M $tn $ex $GV $GVC
      case $nm in moe_*) ;; *) run mb_gemv_${nm}_b3_$r 240 $XP bench-gemv $M $tn --nb 3 $GV $GVC ;; esac
    done
    # (3) prefill GEMMs at M = 2048 (TFLOP/s against the WMMA peak): dense and grouped MoE
    for sh in blk.3.attn_q.weight blk.3.attn_output.weight blk.4.attn_qkv_gate.weight blk.4.ssm_out.weight blk.3.ffn_gate_exps.weight blk.3.ffn_down_exps.weight; do
      run mb_gemm_${sh//./_}_$r 240 $XP gemm-bench $M $sh --m 2048 --bm 64,128 --reps 5
    done
    # (4) attention kernels: prefill ub 2048 at depth, decode / verify (B = 1, 3) at depth
    for d in $FADEPTHS; do
      run mb_fattn_pf_${d}_$r 240 $XP fattn-bench --t 2048 --depth $d
      for b in 1 3; do run mb_fattn_dec${b}_${d}_$r 240 $XP fattn-bench --dec $b --depth $d; done
    done
  done
fi

# ---------------------------------------------------------------- prompt token ids (real text)
if has prof || has pp; then
  if [ $TEST = 1 ]; then ./run.sh ./target/release/xtx tokenize $M --file /w/docs/QWEN4.md > $IDS 2>/dev/null
  elif [ ! -s $IDS ]; then
    need_corpus; IDS=$O/ids.txt
    tools/llama_q4_ref.sh tokf /corpus/1.txt /w/$IDS 140000 > $O/tokf.txt 2>&1
  fi
  NI=$( (wc -w < $IDS) 2>/dev/null || echo 0)
  log "prompt ids: $IDS ($NI ids)"
fi
if has prof; then
  for d in $DEPTHS; do
    [ $d -le $NI ] || { log "skip prof depth $d (only $NI ids)"; continue; }
    run p1_$d 1200 $X decode-bench $M --ctx $CTX $B --ple on --n $N --tokens-file /w/$IDS --prompt-len $d --ub $UB --runs 1 \
      --mtp 2 --profile-nd 0,1,2 --profile /w/$O/prof_p1_$d.json
  done
fi
if has pp; then
  if [ $P8LEN -le ${NI:-0} ]; then
    run p8 900 $X decode-bench $M --ctx $CTX $B --ple on --n 8 --tokens-file /w/$IDS --prompt-len $P8LEN --ub $UB --runs 1 \
      --pp-reps 2 --profile /w/$O/prof_p8.json
  else log "skip pp (only ${NI:-0} ids)"; fi
fi
if has summary; then
  run summary 300 python3 tools/r1_summary.py $O || log "summary failed (see $O/summary.txt)"
fi
log "done in $(( ($(date +%s) - T0) / 60 )) min; summary $O/summary.md"

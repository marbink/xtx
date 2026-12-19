#!/usr/bin/env bash
# NOTE: historical window. XTX_Q4_FUSE was removed in P1 (docs/REFACTOR_PLAN.md 1.3): both decode runs now use the
# fused launches.
# Qwen4 phase 3a full-GPU window (needs the whole GPU): decode before/after the launch work (XTX_Q4_FUSE=0 / 1, PLE off
# and on), profiles, the QSA validation runs at 4k / 16k (resident q4-forward, logits of the last 8 positions, compared
# with the CPU oracle of tools/llama_q4_ref.sh evaltail) and the decode depth curve with QSA (synthetic context, see
# Q4::fill_depth) and with dense attention for comparison. Output: out/q4w3a/<step>.txt.
# llama: llama.cpp upstream decode / prefill (tools/q4_llama_diag.sh, sampled), llama-server timings, draft-mtp.
# Usage: tools/q4_window3a.sh [steps] (default "llama dec depth pp"; qsaval: resident rerun of the 4k / 16k checks); needs out/q4long/ids16k.txt (token ids of a long
# text, e.g. tools/llama_q4_ref.sh tokf) and, for qsaval, the oracle logits in out/q4long/ref4k, ref16k.
# env: LLAMA_LM (default dio), LLAMA_SPEC (server spec types; set to "-" to skip), NO_DENSE=1 (skip the dense depth runs)
set -uo pipefail
cd "$(dirname "$0")/.."
. tools/env.sh
STEPS=${1:-"llama dec depth pp"}
M=${XTX_Q4_MODEL:-/models/unsloth/Qwen4-35B-A3B-GGUF/UD-IQ3_XXS/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf}
O=out/q4w3a; mkdir -p $O
X="./run.sh ./target/release/xtx"
P1="760,6511,314,9338,369,11751,13,561,6511,314,14898,369"
B="--budget-mb 23500"
IDS=/w/out/q4long/ids16k.txt
has() { [[ " $STEPS " == *" $1 "* ]]; }
log() { echo "[$(date +%T)] $*" | tee -a $O/steps.log; }
if has llama; then
  # load mode: with the default mmap load the 15.6 GB GPU upload is page-fault bound (~110 MB/s from a SATA SSD), so a
  # run spends minutes in load_tensors before the first token; dio (direct I/O) reads sequentially
  LMODE=${LLAMA_LM:-dio}
  log "llama bench -lm $LMODE -ngl 99 -fa 1: pp512, tg64 (x2)"
  tools/q4_llama_diag.sh $O/lb_$LMODE 600 bench -m $M -ngl 99 -fa 1 -p 512 -n 64 -r 2 -t 4 -lm $LMODE
  grep -E "\| *(pp|tg)" $O/lb_$LMODE.log | tee -a $O/steps.log
  log "llama bench -lm $LMODE: tg32 at depth 32768 (-d 32768)"
  tools/q4_llama_diag.sh $O/lb_${LMODE}_d32k 600 bench -m $M -ngl 99 -fa 1 -p 2048 -n 32 -d 32768 -r 1 -t 4 -lm $LMODE
  grep -E "\| *(pp|tg)" $O/lb_${LMODE}_d32k.log | tee -a $O/steps.log
  for st in ${LLAMA_SPEC:-none draft-mtp}; do
    [ "$st" = "-" ] && continue
    log "llama-server -lm $LMODE spec-type $st: /completion 128 tokens"
    PORT=18089 LLAMA_SERVER=1 tools/q4_llama_diag.sh $O/ls_$st 600 -m $M -ngl 99 -fa on -c 8192 --host 0.0.0.0 --port 18089 --spec-type $st -t 4 -lm $LMODE &
    dp=$!
    for i in $(seq 1 110); do curl -sf 127.0.0.1:18089/health > /dev/null && break; sleep 5; done
    for r in 1 2; do
      curl -s 127.0.0.1:18089/completion -d '{"prompt":"Write a short explanation of how a hash table works, with an example in C.","n_predict":128,"temperature":0,"cache_prompt":false}' \
        | python3 -c 'import json,sys; t=json.load(sys.stdin)["timings"]; print({k: t[k] for k in t if k in ("prompt_n","prompt_per_second","predicted_n","predicted_per_second","draft_n","draft_n_accepted")})' 2>&1 | tee -a $O/steps.log
    done
    docker stop -t 2 $(cat $O/ls_$st.name) > /dev/null 2>&1; wait $dp
  done
fi
if has lsched; then
  log "llama bench -v, GGML_SCHED_DEBUG=2, tg1 (graph splits / backend assignment)"
  DENV="-e GGML_SCHED_DEBUG=2" tools/q4_llama_diag.sh $O/lb_sched ${LSCHED_CAP:-240} bench -m $M -ngl 99 -fa 1 -p 0 -n 1 -r 1 -t 4 -v --no-warmup
  grep -cE "^## SPLIT|split #" $O/lb_sched.log | tee -a $O/steps.log
fi
if has dec; then
  for f in 0 1; do
    log "decode-bench PLE off, XTX_Q4_FUSE=$f"
    ./run.sh env XTX_Q4_FUSE=$f ./target/release/xtx decode-bench $M --ctx 4096 $B --ple off --n 128 --check --prompt $P1 > $O/dec_off_f$f.txt 2>&1
    log "decode-bench PLE on (warm), XTX_Q4_FUSE=$f"
    ./run.sh env XTX_Q4_FUSE=$f ./target/release/xtx decode-bench $M --ctx 4096 $B --ple on --n 128 --check --prompt $P1 > $O/dec_on_f$f.txt 2>&1
  done
  log "decode-bench PLE off, profiled (fused)"
  $X decode-bench $M --ctx 4096 $B --ple off --n 128 --prompt $P1 --profile $O/prof_off.json > $O/dec_off_prof.txt 2>&1
  grep -hE "launches|VRAM|GPU-event|readback|check:|PLE host" $O/dec_*.txt | tee -a $O/steps.log
fi
if has qsaval; then
  for n in 4k 16k; do
    log "q4-forward QSA $n (resident, last 8 positions)"
    nt=$(wc -l < out/q4long/ids$n.txt)
    $X q4-forward $M --ctx $(( (nt + 256) / 256 * 256 + 256 )) $B --ple on --ub 4096 --last 8 --dump $O/qsa_$n --names result_norm --tokens-file /w/out/q4long/ids$n.txt > $O/qsa_$n.txt 2>&1
    ./run.sh python3 tools/q4_compare.py $O/qsa_$n out/q4long/ref$n 2>&1 | tee $O/qsa_$n.cmp | grep -E "logits|pos |last" | tee -a $O/steps.log
    log "q4-forward dense $n (XTX_Q4_QSA=0)"
    ./run.sh env XTX_Q4_QSA=0 ./target/release/xtx q4-forward $M --ctx $(( (nt + 256) / 256 * 256 + 256 )) $B --ple on --ub 4096 --last 8 --dump $O/dense_$n --names result_norm --tokens-file /w/out/q4long/ids$n.txt > $O/dense_$n.txt 2>&1
    ./run.sh python3 tools/q4_compare.py $O/dense_$n out/q4long/ref$n 2>&1 | tee $O/dense_$n.cmp | grep -E "logits|last" | tee -a $O/steps.log
  done
fi
if has depth; then
  CTX=${DEPTH_CTX:-133120}
  for d in 0 32768 131072; do
    [ $d -gt $((CTX - 512)) ] && continue
    fl=""; [ $d -gt 0 ] && fl="--fill-depth $d"
    log "depth $d: decode-bench QSA, PLE on, 2048-token prompt, ctx $CTX"
    $X decode-bench $M --ctx $CTX $B --ple on --n 64 --tokens-file $IDS --prompt-len 2048 --ub 2048 $fl > $O/depth_qsa_$d.txt 2>&1
    grep -hE "VRAM|readback|KV cache" $O/depth_qsa_$d.txt | tee -a $O/steps.log
    if [ $d -gt 0 ] && [ -z "${NO_DENSE:-}" ]; then
      log "depth $d: decode-bench dense attention (XTX_Q4_QSA=0), PLE on"
      ./run.sh env XTX_Q4_QSA=0 ./target/release/xtx decode-bench $M --ctx $CTX $B --ple on --n 64 --tokens-file $IDS --prompt-len 2048 --ub 2048 $fl > $O/depth_dense_$d.txt 2>&1
      grep -hE "readback" $O/depth_dense_$d.txt | tee -a $O/steps.log
    fi
  done
  log "depth 131072 profiled (QSA, PLE off)"
  $X decode-bench $M --ctx $CTX $B --ple off --n 64 --tokens-file $IDS --prompt-len 2048 --ub 2048 --fill-depth 131072 --profile $O/prof_d128k.json > $O/depth_prof.txt 2>&1
fi
if has pp; then
  log "prefill 2048 tokens (layer-major decode kernels), PLE on"
  grep -h "prefill:" $O/depth_qsa_0.txt 2>/dev/null | tee -a $O/steps.log
fi
log "done"

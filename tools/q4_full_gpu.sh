#!/usr/bin/env bash
# Qwen4 (qwen4exp) full-model window (needs the whole GPU, ~15-25 min): xtx plain decode (no MTP) with PLE off / on
# (page cache warm) / on (cold: table evicted before each run), a profiled PLE-on run, resident q4-forward of the three
# oracle prompts (vs tools/q4_oracle_dumps.sh output), greedy generate vs the llama.cpp CPU greedy of p3, llama.cpp
# upstream TG (llama bench, PLE table on the CPU, no MTP, time-capped) and the llama.cpp GPU oracle logits of p1 / p3.
# Output: out/q4full/<step>.txt. Usage: tools/q4_full_gpu.sh [steps] (default: all of "dec fwd gen llama oracle")
set -uo pipefail
cd "$(dirname "$0")/.."
. tools/env.sh
STEPS=${1:-"dec fwd gen llama oracle"}
M=${XTX_Q4_MODEL:-/models/unsloth/Qwen4-35B-A3B-GGUF/UD-IQ3_XXS/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf}
O=out/q4full; mkdir -p $O
X="./run.sh ./target/release/xtx"
P1="760 6511 314 9338 369 11751 13 561 6511 314 14898 369"
P2="727 73111 1393 1590 198 262 4071 5423 279 307 7324 76938 1324 71483 198 262 413 307 361 220 17 25 198 285 460 307 198 262 460"
P3="248045 846 198 14749 5947 279 11183 3648 84259 21622 314 11144 3775 11 321 303 864 1007 557 424 1118 4501 30 248046 198 248045 74455 198 248068 248069"
B="--ctx 4096 --budget-mb 23000"
has() { [[ " $STEPS " == *" $1 "* ]]; }
log() { echo "[$(date +%T)] $*" | tee -a $O/steps.log; }
if has dec; then
  log "decode-bench PLE off"
  $X decode-bench $M $B --ple off --n 128 --check --prompt $(echo $P1 | tr ' ' ,) > $O/dec_off.txt 2>&1
  log "decode-bench PLE on (warm)"
  $X decode-bench $M $B --ple on --n 128 --check --prompt $(echo $P1 | tr ' ' ,) > $O/dec_on_warm.txt 2>&1
  log "decode-bench PLE on (cold: evicted before each run)"
  $X decode-bench $M $B --ple on --n 128 --ple-evict --prompt $(echo $P1 | tr ' ' ,) > $O/dec_on_cold.txt 2>&1
  log "decode-bench PLE on, profiled (warm)"
  $X decode-bench $M $B --ple on --n 128 --prompt $(echo $P1 | tr ' ' ,) --profile $O/prof_on.json > $O/dec_on_prof.txt 2>&1
  log "decode-bench PLE off, profiled"
  $X decode-bench $M $B --ple off --n 128 --prompt $(echo $P1 | tr ' ' ,) --profile $O/prof_off.json > $O/dec_off_prof.txt 2>&1
  grep -hE 'VRAM|tok/s|PLE host|PLE overlap|check:' $O/dec_*.txt | tee -a $O/steps.log
fi
if has fwd; then
  for p in 1 2 3; do eval T=\$P$p; for m in off on; do
    r=zero; [ $m = on ] && r=real
    log "q4-forward p$p PLE $m (resident)"
    $X q4-forward $M $B --ple $m --dump $O/fwd_p${p}_$m --names l_last,result_norm,ple_embd --tokens $T > $O/fwd_p${p}_$m.log 2>&1
    ./run.sh python3 tools/q4_compare.py $O/fwd_p${p}_$m out/q4dump/p${p}_$r --tokens $(echo $T | tr ' ' ,) 2>&1 | grep -E 'logits|last|NLL|l_last-39 ' > $O/fwd_p${p}_$m.cmp
    cat $O/fwd_p${p}_$m.cmp | tee -a $O/steps.log
  done; done
fi
if has gen; then
  log "generate p3 PLE on/off, 20 tokens (llama.cpp CPU greedy: out/q4ref/p3_gen_on.log / p3_gen_off.log)"
  $X generate $M $B --ple on --n 20 --ignore-eos --tokens $(echo $P3 | tr ' ' ,) > $O/gen_p3_on.txt 2>&1
  $X generate $M $B --ple off --n 20 --ignore-eos --tokens $(echo $P3 | tr ' ' ,) > $O/gen_p3_off.txt 2>&1
  for m in on off; do
    echo "p3 PLE $m xtx  : $(grep '^generated ids' $O/gen_p3_$m.txt)" | tee -a $O/steps.log
    echo "p3 PLE $m llama: $(grep '^generated ids' out/q4ref/p3_gen_$m.log 2>/dev/null)" | tee -a $O/steps.log
  done
fi
if has llama; then
  # detached with a time cap (LLAMA_CAP s per run): in the first window neither run reported a TG result within minutes
  IMG=${LLAMA_Q4_IMAGE:-ghcr.io/ggml-org/llama.cpp:server-rocm}
  for d in 0 12; do
    log "llama.cpp upstream bench: TG 32, depth $d, all layers on the GPU, PLE table on the CPU, flash attention, no MTP"
    docker run -d --rm --name xtx-q4bench-$$ --entrypoint= $XTX_GPU -v $XTX_MODELS:/models:ro $IMG \
      /app/llama bench -m $M -ngl 99 -fa 1 -p 0 -n 32 -d $d -r 2 --progress -ot per_layer_token_embd=CPU > /dev/null
    for i in $(seq 1 $(( ${LLAMA_CAP:-300} / 5 ))); do docker logs xtx-q4bench-$$ 2>&1 | grep -q 'tg32' && break; sleep 5; done
    docker logs xtx-q4bench-$$ > $O/llama_bench_d$d.txt 2>&1; docker stop -t 2 xtx-q4bench-$$ > /dev/null 2>&1
    grep -E 'tg32' $O/llama_bench_d$d.txt | tee -a $O/steps.log || log "no TG result within the cap"
  done
fi
if has oracle; then
  for p in 1 3; do eval T=\$P$p;
    log "llama.cpp GPU oracle p$p PLE on (eval, NGL 99)"
    NGL=99 tools/llama_q4_ref.sh evald $O/gpuref_p${p}_on l_last,result_norm $T > $O/gpuref_p${p}_on.log 2>&1
    echo "CPU oracle vs GPU oracle (p$p, PLE on):" | tee -a $O/steps.log
    ./run.sh python3 tools/q4_compare.py $O/gpuref_p${p}_on out/q4dump/p${p}_real --tokens $(echo $T | tr ' ' ,) 2>&1 | grep -E 'logits|last|l_last-39 ' | tee -a $O/steps.log
    echo "xtx vs GPU oracle (p$p, PLE on):" | tee -a $O/steps.log
    [ -d $O/fwd_p${p}_on ] && ./run.sh python3 tools/q4_compare.py $O/fwd_p${p}_on $O/gpuref_p${p}_on --tokens $(echo $T | tr ' ' ,) 2>&1 | grep -E 'logits|last|l_last-39 ' | tee -a $O/steps.log
  done
fi
log "done"

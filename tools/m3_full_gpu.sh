#!/usr/bin/env bash
# M3 steps that need the whole GPU (~13 GiB weights + up to 2.7 GiB KV at ctx 131072). Needs the GPU free of other
# workloads. Non-interactive, every step has a timeout, a failing step does not stop the others.
# Writes out/m3_full/*.  Usage: tools/m3_full_gpu.sh [steps]   (default: all = "check gen bench nomtp")
#   check : full-model prefill vs decode (resident) and vs llama.cpp logits dumps (CPU oracle out/ref/seq1, GPU oracle out/m2_full)
#   gen   : greedy generation of 6 synthetic prompts (tools/m3_prompts), xtx vs llama.cpp on the GPU (NGL=99)
#   bench : xtx decode-bench (TG at empty context) + depth-bench (PP/TG at 0 / 65536 / 126976, chunk 2048, gen 128)
#   nomtp : llama.cpp reference build (llama-server, same flags WITHOUT MTP, port 18080) PP/TG at the same depths with the
#           same synthetic token ids (tools/llama_depth.py), for an apples-to-apples no-MTP baseline
set -uo pipefail
cd "$(dirname "$0")/.."
. tools/env.sh
STEPS=${1:-"check gen bench nomtp"}
M=$XTX_MODEL
O=out/m3_full; mkdir -p $O/ref_gen
X="./run.sh ./target/release/xtx"
BUD="--budget-mb 22000"
PY="docker run --rm --user $(id -u):$(id -g) -e PYTHONPATH=/pyenv -v $PWD:/w $PYENV_VOL -w /w $XTX_IMAGE python3"
log() { echo "[$(date +%T)] $*" | tee -a $O/steps.log; }
# on timeout the docker client dies but its container would keep the GPU: kill containers of the dev image (only this
# script's own xtx/probe containers use $XTX_IMAGE during the window)
reap() { docker ps -q --filter ancestor=$XTX_IMAGE | xargs -r docker kill > /dev/null 2>&1; }
run() { local t=$1 name=$2; shift 2; log "start $name"; timeout --kill-after=30 "$t" "$@" > "$O/$name.txt" 2>&1; local rc=$?; log "end $name rc=$rc"; [ $rc = 124 ] || [ $rc = 137 ] && reap; return 0; }
free_mb=$(timeout 60 docker run --rm $XTX_GPU $XTX_IMAGE sh -c 'rocm-smi --showmeminfo vram --csv 2>/dev/null' | tail -1)
log "steps: $STEPS; vram: $free_mb"
[ -x target/release/xtx ] || ./build.sh > $O/build.txt 2>&1
[ -x out/llama_ref_probe ] || tools/llama_ref.sh build > $O/probe_build.txt 2>&1
T12="760 6511 314 9338 369 11751 13 561 6511 314 14898 369"

if [[ " $STEPS " == *" check "* ]]; then
  run 1800 check_prefill $X prefill-check $M $BUD --ctx 4096 --ub 2048 --tokens $T12 --dump $O/pcheck
  run 600 check_cmp $PY tools/cmp_dumps.py $O/pcheck/prefill $O/pcheck/decode
  run 600 check_cmp_cpu $PY tools/cmp_dumps.py $O/pcheck/prefill out/ref/seq1/t11
  run 600 check_cmp_gpu $PY tools/cmp_dumps.py $O/pcheck/prefill out/m2_full/ref_gpu/t11
fi

if [[ " $STEPS " == *" gen "* ]]; then
  P=$(ls tools/m3_prompts/* | paste -sd, -)
  run 3600 gen_xtx $X generate $M $BUD --ctx 8192 --ub 2048 --n 64 --margins --prompt-file $P
  # llama.cpp oracle on the GPU, same prompt token ids (xtx tokenisation == llama.cpp's, tools/check_chat.py)
  awk '/^=== prompt /{f=$3; sub(/:$/,"",f); n=split(f,a,"/"); f=a[n]} /^prompt ids: /{sub(/^prompt ids: /,""); print f"\t"$0}' $O/gen_xtx.txt > $O/gen_prompts.tsv
  while IFS=$'\t' read -r name ids; do
    log "start ref_gen $name"
    NGL=99 timeout --kill-after=30 1800 tools/llama_ref.sh gen 64 $ids > $O/ref_gen/$name.txt 2> $O/ref_gen/$name.err
    rc=$?; log "end ref_gen $name rc=$rc"; [ $rc = 124 ] || [ $rc = 137 ] && reap
  done < $O/gen_prompts.tsv
  run 300 gen_compare $PY tools/compare_gen.py $O/gen_xtx.txt $O/ref_gen
fi

if [[ " $STEPS " == *" bench "* ]]; then
  run 1800 decode_bench $X decode-bench $M $BUD --ctx 4096 --n 128 --check
  run 5400 depth_bench $X depth-bench $M $BUD --ctx 131072 --ub 2048 --depths 0,65536,126976 --chunk 2048 --gen 128 --reps 3 --warmup 1
fi

if [[ " $STEPS " == *" nomtp "* ]]; then
  NAME=xtx-llama-nomtp
  docker rm -f $NAME > /dev/null 2>&1
  log "start llama-server (no MTP) on :18080"
  docker run -d --name $NAME $XTX_GPU \
    --security-opt seccomp=unconfined --ipc host -p 18080:18080 -e LD_LIBRARY_PATH=/engine-bin \
    -v $XTX_MODELS:/models:ro -v $LLAMA_BIN:/engine-bin:ro --entrypoint /engine-bin/llama-server \
    $LLAMA_IMAGE -m $M --host 0.0.0.0 --port 18080 -ngl 99 -lm dio -c 131072 -fa on -np 1 \
    -ub 2048 -b 2048 -ctk f16 -ctv f16 --cache-ram 1024 > $O/nomtp_container.txt 2>&1
  ok=0; for i in $(seq 1 120); do curl -fsS localhost:18080/health > /dev/null 2>&1 && { ok=1; break; }; sleep 5; done
  log "llama-server healthy=$ok"
  if [ $ok = 1 ]; then
    run 7200 nomtp_depth python3 tools/llama_depth.py --url http://localhost:18080 --depths 0,65536,126976 --chunk 2048 --gen 128 --reps 3 --warmup 1
  fi
  docker logs $NAME > $O/nomtp_server_log.txt 2>&1
  docker rm -f $NAME > /dev/null 2>&1
  log "llama-server stopped"
fi
log "done; summary:"
grep -h "RESULT\|decode 128\|check:" $O/*.txt 2>/dev/null | tee -a $O/steps.log
grep -h "identical\|IDENTICAL\|prompts identical" $O/gen_compare.txt 2>/dev/null | tee -a $O/steps.log

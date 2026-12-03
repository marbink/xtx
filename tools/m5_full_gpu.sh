#!/usr/bin/env bash
# M5 steps that need the whole GPU. Needs the GPU free of other workloads (this script never stops other
# containers). Non-interactive; every step has a timeout and a failing step
# does not stop the others. Results: out/m5_full/ (steps.log, summary.md, per-step logs, telemetry.tsv); replay JSON
# goes to $O/replay/. Env (tools/env.sh): CORPUS, REPLAY_SET, BENCH_DIR, LLAMA_BIN, LLAMA_SRC. replay_diag / grammar_check print aggregates only.
# Usage: tools/m5_full_gpu.sh [steps]   default: "gram depth xserve xtest llama summary"   (~3-4 h)
#   gram   : tool-call GBNF of the replay tools, xtx vs the reference libllama-common (CPU only, aggregates only)
#   parity : xtx generate greedy, MTP3 vs no-MTP on tools/m4_prompts (20 prompts x 256 tokens): exact identity required
#   prof   : rocprofv3 kernel trace of a full-model MTP3 decode (1 prompt, 256 tokens): per-kernel time share, the input
#            for the M5 fusion list (out/m5_full/prof_kernels.txt)
#   depth  : xtx depth-bench MTP3 and no-MTP, real-text ids (CORPUS files), depths 0/8k/32k/64k/127k,
#            chunk 2048, gen 128, 5 reps + 1 warmup; ids dumped for llama (identical token ids)
#   xserve : xtx serve with the reference command line (tools/xtx_serve.sh flags) + replay_speed x3 + replay_eval x3 + replay_diag
#   xtest  : tools/m5_serve_test.sh full: protocol/robustness tests + 300-request VRAM soak on the full model (MTP3), then
#            MTP0, forced-grammar greedy outputs MTP3 == MTP0 (fix-ups inside speculative rounds keep greedy identity)
#   llama  : llama-server reference build, reference flags (MTP3): depth with the same ids, replay_speed x3 + replay_eval x3 + replay_diag
#   summary: out/m5_full/summary.md (tools/m5_summary.py): ratios with spread, VRAM peaks (limit 20 GiB), quality deltas
# The GPU sampler (tools/gpu_sampler.sh) runs through all steps and attributes VRAM/clock samples to the step name.
set -uo pipefail
cd "$(dirname "$0")/.."
STEPS=${1:-"gram parity prof depth xserve xtest llama summary"}
case " $STEPS " in *" depth "*) need_corpus;; esac
case " $STEPS " in *" gram "*|*" xserve "*|*" llama "*) need_replay;; esac
case " $STEPS " in *" xserve "*|*" llama "*) need_bench;; esac
. tools/env.sh
M=$XTX_MODEL
O=out/m5_full; mkdir -p $O; chmod 700 $O
RES=$O/replay; mkdir -p "$RES"
GPU="$XTX_GPU"
XRUN="docker run --rm --user $(id -u):$(id -g) $GPU -e HOME=/rh -v $PWD/rust-home:/rh -v $PWD:/w -v $XTX_MODELS:/models:ro $CORPUS_VOLS -w /w $XTX_IMAGE"
X="$XRUN ./target/release/xtx"
BUD="--budget-mb 23000"
FILLER=$FILLER
DEPTHS=0,8192,32768,65536,126976
REPS=${REPS:-3}
log() { echo "[$(date +%T)] $*" | tee -a $O/steps.log; }
step() { echo "$1" > $O/.step; }
reap() { docker ps -q --filter ancestor=$XTX_IMAGE | xargs -r docker kill > /dev/null 2>&1; }
run() { local t=$1 name=$2; shift 2; step "$name"; log "start $name"; timeout --kill-after=30 "$t" "$@" > "$O/$name.txt" 2>&1; local rc=$?
        log "end $name rc=$rc"; { [ $rc = 124 ] || [ $rc = 137 ]; } && reap; step idle; return 0; }
wait_health() { local url=$1 n=$2; for i in $(seq 1 $n); do curl -fsS $url/health > /dev/null 2>&1 && return 0; sleep 5; done; return 1; }

step start
tools/gpu_sampler.sh $O/telemetry.tsv $O/.step & SAMPLER=$!
trap 'kill $SAMPLER 2>/dev/null; docker rm -f xtx-m5-serve xtx-m5-llama > /dev/null 2>&1' EXIT
log "steps: $STEPS; results dir $RES; vram used now $(( $(cat /sys/class/drm/card*/device/mem_info_vram_used | head -1) / 1048576 )) MiB"
[ -x target/release/xtx ] || ./build.sh > $O/build.txt 2>&1
[ -x out/llama_chat_oracle ] || tools/llama_chat_oracle.sh build > $O/oracle_build.txt 2>&1
step idle; sleep 5

# ---------------------------------------------------------------- grammar identity on the replay tools (CPU only)
if [[ " $STEPS " == *" gram "* ]]; then
  run 1800 grammar_replay python3 tools/grammar_check.py --replay $REPLAY_SET
fi

# ---------------------------------------------------------------- MTP identity (xtx)
if [[ " $STEPS " == *" parity "* ]]; then
  P=$(ls tools/m4_prompts/* | paste -sd, -)
  run 3600 gen_plain sh -c "$X generate $M $BUD --ctx 65536 --ub 2048 --n 256 --ignore-eos --prompt-file $P | grep -v '^generated text:'"
  run 3600 gen_mtp3 sh -c "$X generate $M $BUD --ctx 65536 --ub 2048 --n 256 --ignore-eos --mtp 3 --prompt-file $P | grep -v '^generated text:'"
  python3 - $O/gen_plain.txt $O/gen_mtp3.txt > $O/parity.txt <<'PYEOF'
import sys
g = lambda f: [l for l in open(f) if l.startswith('generated ids:')]
a, b = g(sys.argv[1]), g(sys.argv[2])
n = sum(x == y for x, y in zip(a, b))
print(f'MTP-vs-plain identity: {n}/{len(a)} prompts identical' + ('' if len(a) == len(b) else f' (count mismatch {len(a)} vs {len(b)})'))
PYEOF
  log "$(cat $O/parity.txt)"
fi

# ---------------------------------------------------------------- decode profile (xtx)
if [[ " $STEPS " == *" prof "* ]]; then
  rm -rf $O/prof
  run 3600 prof_mtp3 $XRUN rocprofv3 --kernel-trace --output-format csv -d $O/prof -o trace -- ./target/release/xtx generate $M $BUD \
      --ctx 8192 --ub 2048 --n 256 --ignore-eos --mtp 3 --prompt-file tools/m4_prompts/p5_code.txt
  python3 tools/kernel_stats.py $O/prof > $O/prof_kernels.txt 2>&1
  python3 - $O/prof_kernels.txt >> $O/prof_kernels.txt <<'PYEOF'
import re, sys
rows = [(int(l.split()[0]), float(re.search(r'mean\s+([\d.]+)', l)[1]), l.split('us')[-1].strip()) for l in open(sys.argv[1]) if re.match(r'\s*\d+\s+min', l)]
tot = sum(n * m for n, m, _ in rows)
print(f'\nTOTAL kernel time {tot / 1e3:.1f} ms over {sum(n for n, _, _ in rows)} launches; share by kernel:')
for n, m, k in sorted(rows, key=lambda r: -r[0] * r[1])[:25]: print(f'  {100 * n * m / tot:5.1f}%  {n:7d} x {m:8.2f} us  {k[:90]}')
PYEOF
  rm -rf $O/prof
fi

# ---------------------------------------------------------------- depth (xtx)
if [[ " $STEPS " == *" depth "* ]]; then
  run 9000 xtx_depth_mtp3 $X depth-bench $M $BUD --ctx 131072 --ub 2048 --depths $DEPTHS --chunk 2048 --gen 128 --reps 5 --warmup 1 --mtp 3 --filler-text $FILLER --dump-ids $O/depth_ids.json
  run 9000 xtx_depth_plain $X depth-bench $M $BUD --ctx 131072 --ub 2048 --depths $DEPTHS --chunk 2048 --gen 128 --reps 5 --warmup 1 --filler-text $FILLER
fi

# ---------------------------------------------------------------- replay (both engines)
replay() {  # engine url
  local e=$1 url=$2
  for r in $(seq 1 $REPS); do
    run 7200 replay_speed_${e}_$r sh -c "cd $BENCH_DIR && python3 replay_speed.py --url $url --label m5-$e-r$r --out $RES"
    run 10800 replay_eval_${e}_$r sh -c "cd $BENCH_DIR && python3 replay_eval.py --url $url --model x --label m5-$e-r$r --out $RES | grep -v '^\[m5'"
  done
  run 10800 replay_diag_${e} python3 tools/replay_diag.py --url $url --set $REPLAY_SET --label $e --json $O/replay_diag_${e}.json
}
if [[ " $STEPS " == *" xserve "* ]]; then
  docker rm -f xtx-m5-serve > /dev/null 2>&1
  step xtx_serve_load; log "start xtx serve on :18081 (llama-server-style command line of tools/xtx_serve.sh)"
  XTX_NAME=xtx-m5-serve XTX_PORT=18081 XTX_DETACH=1 tools/xtx_serve.sh > $O/xtx_container.txt 2>&1
  if wait_health http://localhost:18081 120; then
    log "xtx serve healthy"; step xtx_serve_idle; sleep 15
    curl -fsS localhost:18081/health > $O/xtx_health_idle.json
    replay xtx http://localhost:18081
    curl -fsS localhost:18081/health > $O/xtx_health.json
  else log "xtx serve NOT healthy"; fi
  docker logs xtx-m5-serve > $O/xtx_server.log 2>&1; docker rm -f xtx-m5-serve > /dev/null 2>&1; step idle; log "xtx serve stopped"
fi

# ---------------------------------------------------------------- server tests + VRAM soak (full model)
if [[ " $STEPS " == *" xtest "* ]]; then
  run 10800 xtx_serve_test $XRUN sh tools/m5_serve_test.sh 300 full
  cp out/m5/serve_test_full_mtp3.log out/m5/serve_test_full_mtp0.log $O/ 2>/dev/null
  grep -h "VRAM after\|request error" out/m5/serve_full_mtp3.log out/m5/serve_full_mtp0.log > $O/xtx_serve_test_server.txt 2>/dev/null
fi

# ---------------------------------------------------------------- llama.cpp reference build, MTP3
if [[ " $STEPS " == *" llama "* ]]; then
  docker rm -f xtx-m5-llama > /dev/null 2>&1
  step llama_load; log "start llama-server (reference flags, MTP3) on :18080"
  docker run -d --name xtx-m5-llama $GPU --security-opt seccomp=unconfined --ipc host -p 18080:18080 -e LD_LIBRARY_PATH=/engine-bin \
    -v $XTX_MODELS:/models:ro -v $LLAMA_BIN:/engine-bin:ro --entrypoint /engine-bin/llama-server \
    $LLAMA_IMAGE -m $M --spec-type draft-mtp --spec-draft-n-max 3 --alias qwen3.6-35b-a3b --host 0.0.0.0 --port 18080 \
    -ngl 99 -lm dio -c 131072 -fa on -np 1 -ub 2048 -b 2048 -ctk f16 -ctv f16 --cache-ram 1024 --jinja > $O/llama_container.txt 2>&1
  if wait_health http://localhost:18080 120; then
    log "llama-server healthy"; step llama_idle; sleep 15
    [ -f $O/depth_ids.json ] && run 9000 llama_depth_mtp3 python3 tools/llama_depth.py --url http://localhost:18080 --ids $O/depth_ids.json \
        --label llama.cpp-MTP3 --depths $DEPTHS --chunk 2048 --gen 128 --reps 5 --warmup 1 --json $O/llama_depth_mtp3.json
    replay llama http://localhost:18080
  else log "llama-server NOT healthy"; fi
  docker logs xtx-m5-llama > $O/llama_server.log 2>&1; docker rm -f xtx-m5-llama > /dev/null 2>&1; step idle; log "llama-server stopped"
fi

# ---------------------------------------------------------------- summary
if [[ " $STEPS " == *" summary "* ]]; then
  kill $SAMPLER 2>/dev/null
  python3 tools/m5_summary.py $O > /dev/null 2>&1 || log "summary failed"
  log "done; summary in $O/summary.md"
fi

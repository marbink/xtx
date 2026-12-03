#!/usr/bin/env bash
# M6 steps that need the whole GPU. Needs the GPU free of other workloads (this script never stops other
# containers). Non-interactive; every step has a timeout and a failing step does not
# stop the others. Results: out/m6_full/ (steps.log, summary.md, per-step logs, telemetry.tsv); replay JSON goes to $O/replay/; replay_diag / kv-eval / kv_probe print aggregates or token ids only (no text).
# Configurations: xtx f16 KV, xtx q8_0 KV, llama.cpp reference build f16 KV (reference flags), llama.cpp q8_0 KV (-ctk/-ctv q8_0,
# otherwise the same flags: MTP3, ctx 131072, ub 2048).
# Usage: tools/m6_full_gpu.sh [steps]   default: all of
#   prompts : 20 tools/m4_prompts + ~8k/~32k/~64k-token prompts cut from the first CORPUS file BY PATH (deleted at the end)
#   kvq     : xtx kv-eval: f16 reference (prompt end + 31 teacher-forced greedy steps, full logits) vs q8_0 (rotation on, as
#             llama.cpp), q8_0 without rotation, and the M5 decode attention (XTX_DEC_ATTN=fdq) vs the M6 one (fdw):
#             logit relL2 / KL / top-1 agreement, greedy identity over 32 tokens
#   parity  : xtx generate greedy, MTP3 vs plain on the prompts (256 tokens), f16 and q8_0: exact identity required
#   prof    : rocprofv3 kernel trace of a full-model MTP3 decode (as M5: ctx 8192, 1 prompt, 256 tokens)
#   depth   : xtx depth-bench MTP3 / no-MTP x f16 / q8_0, real-text ids (CORPUS files), depths
#             0/8k/32k/64k/127k, chunk 2048, gen 128, 5 reps + 1 warmup; ids dumped for llama (identical ids)
#   xserve  : xtx serve (llama-server-style command line of tools/xtx_serve.sh) f16, then q8_0: replay_speed + replay_eval x REPS, replay_diag, kv_probe
#   xtest   : tools/m5_serve_test.sh full (protocol tests + 300-request VRAM soak MTP3, MTP0 forced-grammar identity), f16;
#             then the MTP3 soak with q8_0
#   llama   : llama-server reference build, f16 then q8_0: depth (same ids, generated ids saved), replay x REPS, replay_diag,
#             kv_probe
#   forced  : xtx depth-bench MTP3 f16 with llama.cpp's f16 generated tokens forced (depths 0/8k/32k): xtx's MTP drafts
#             scored on llama.cpp's own text -> acceptance comparable per rep with llama.cpp's (needs llama)
#   summary : out/m6_full/summary.md (tools/m6_summary.py)
# The GPU sampler (tools/gpu_sampler.sh) runs through all steps and attributes VRAM/clock samples to the step name.
# Expected duration ~2.5-3 h with REPS=3 (M5's similar window took 50 min for half the configurations).
set -uo pipefail
cd "$(dirname "$0")/.."
STEPS=${1:-"prompts kvq parity prof depth xserve xtest llama forced summary"}
case " $STEPS " in *" depth "*|*" forced "*) need_corpus;; esac
case " $STEPS " in *" xserve "*|*" llama "*) need_replay; need_bench;; esac
. tools/env.sh
M=$XTX_MODEL
O=out/m6_full; mkdir -p $O; chmod 700 $O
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
prompts() { ls $O/prompts/* 2>/dev/null | paste -sd, -; }

step start
tools/gpu_sampler.sh $O/telemetry.tsv $O/.step & SAMPLER=$!
trap 'kill $SAMPLER 2>/dev/null; docker rm -f xtx-m6-serve xtx-m6-llama > /dev/null 2>&1; rm -rf $O/prompts $O/kvref' EXIT
log "steps: $STEPS; results dir $RES; REPS $REPS; vram used now $(( $(cat /sys/class/drm/card*/device/mem_info_vram_used | head -1) / 1048576 )) MiB"
[ -x target/release/xtx ] || ./build.sh > $O/build.txt 2>&1
step idle; sleep 5

# ---------------------------------------------------------------- prompt set (long prompts cut from the CORPUS files BY PATH)
if [[ " $STEPS " == *" prompts "* ]] || [ ! -d $O/prompts ]; then
  rm -rf $O/prompts; mkdir -p $O/prompts; chmod 700 $O/prompts
  cp tools/m4_prompts/* $O/prompts/
  [ -n "$CORPUS1" ] && python3 - "$CORPUS1" "$O/prompts" <<'EOF'
import sys
t = open(sys.argv[1], encoding='utf-8', errors='replace').read()
for name, n in (('L1_8k', 28000), ('L2_32k', 112000), ('L3_64k', 230000)):
    if len(t) >= n * 0.9:
        open(f'{sys.argv[2]}/{name}.nothink.txt', 'w').write('Summarize what the following source code does, file by file:\n\n' + t[:n])
EOF
  log "prompt set: $(ls $O/prompts | wc -l) files (long ones derived from the CORPUS files, never printed)"
fi
P=$(prompts)

# ---------------------------------------------------------------- KV quality (xtx, in-process logits)
if [[ " $STEPS " == *" kvq "* ]]; then
  rm -rf $O/kvref
  KE="$X kv-eval $M $BUD --ctx 131072 --ub 2048 --n 32 --prompt-file $P"
  run 5400 kvq_ref_f16 $KE --save $O/kvref -ctk f16 -ctv f16
  run 5400 kvq_q8 $KE --compare $O/kvref -ctk q8_0 -ctv q8_0
  run 5400 kvq_q8_norot $KE --compare $O/kvref -ctk q8_0 -ctv q8_0 --kv-rot off
  run 5400 kvq_k8_vf16 $KE --compare $O/kvref -ctk q8_0 -ctv f16
  run 5400 kvq_fdq_f16 $XRUN sh -c "XTX_DEC_ATTN=fdq ./target/release/xtx kv-eval $M $BUD --ctx 131072 --ub 2048 --n 32 --prompt-file $P --compare $O/kvref"
  rm -rf $O/kvref
  for f in kvq_q8 kvq_q8_norot kvq_k8_vf16 kvq_fdq_f16; do log "$f: $(grep SUMMARY $O/$f.txt | cut -c1-400)"; done
fi

# ---------------------------------------------------------------- MTP identity (xtx)
if [[ " $STEPS " == *" parity "* ]]; then
  for kv in f16 q8_0; do
    run 3600 gen_plain_$kv sh -c "$X generate $M $BUD --ctx 131072 --ub 2048 --n 256 --ignore-eos --prompt-file $P -ctk $kv -ctv $kv | grep -v '^generated text:'"
    run 3600 gen_mtp3_$kv sh -c "$X generate $M $BUD --ctx 131072 --ub 2048 --n 256 --ignore-eos --mtp 3 --prompt-file $P -ctk $kv -ctv $kv | grep -v '^generated text:'"
    python3 - $O/gen_plain_$kv.txt $O/gen_mtp3_$kv.txt > $O/parity_$kv.txt <<'PYEOF'
import sys
g = lambda f: [l for l in open(f) if l.startswith('generated ids:')]
a, b = g(sys.argv[1]), g(sys.argv[2])
n = sum(x == y for x, y in zip(a, b))
print(f'MTP-vs-plain identity: {n}/{len(a)} prompts identical' + ('' if len(a) == len(b) else f' (count mismatch {len(a)} vs {len(b)})'))
PYEOF
    log "parity $kv: $(cat $O/parity_$kv.txt)"
  done
fi

# ---------------------------------------------------------------- decode profile (xtx, f16, as M5)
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
  DB="$X depth-bench $M $BUD --ctx 131072 --ub 2048 --depths $DEPTHS --chunk 2048 --gen 128 --reps 5 --warmup 1 --filler-text $FILLER"
  run 9000 xtx_depth_mtp3_f16 $DB --mtp 3 -ctk f16 -ctv f16 --dump-ids $O/depth_ids.json
  run 9000 xtx_depth_mtp3_q8 $DB --mtp 3 -ctk q8_0 -ctv q8_0
  run 9000 xtx_depth_plain_f16 $DB -ctk f16 -ctv f16
  run 9000 xtx_depth_plain_q8 $DB -ctk q8_0 -ctv q8_0
fi

# ---------------------------------------------------------------- replay helpers (both engines)
replay() {  # config url
  local e=$1 url=$2
  for r in $(seq 1 $REPS); do
    run 7200 replay_speed_${e}_$r sh -c "cd $BENCH_DIR && python3 replay_speed.py --url $url --label m6-$e-r$r --out $RES"
    run 10800 replay_eval_${e}_$r sh -c "cd $BENCH_DIR && python3 replay_eval.py --url $url --model x --label m6-$e-r$r --out $RES | grep -v '^\[m6'"
  done
  run 10800 replay_diag_${e} python3 tools/replay_diag.py --url $url --set $REPLAY_SET --label $e --json $O/replay_diag_${e}.json
  run 5400 probe_${e} python3 tools/kv_probe.py probe --url $url --prompts $P --n 32 --label $e --out $O/probe_${e}.json
}

# ---------------------------------------------------------------- xtx serve (llama-server-style command line of tools/xtx_serve.sh), f16 then q8_0
if [[ " $STEPS " == *" xserve "* ]]; then
  for kv in f16 q8_0; do
    c=xtx_${kv%_0}
    docker rm -f xtx-m6-serve > /dev/null 2>&1
    step ${c}_serve_load; log "start xtx serve $kv on :18081 (llama-server-style command line of tools/xtx_serve.sh)"
    XTX_KV=$kv XTX_NAME=xtx-m6-serve XTX_PORT=18081 XTX_DETACH=1 tools/xtx_serve.sh > $O/${c}_container.txt 2>&1
    if wait_health http://localhost:18081 120; then
      log "xtx serve $kv healthy"; step ${c}_serve_idle; sleep 15
      curl -fsS localhost:18081/health > $O/${c}_health_idle.json
      replay $c http://localhost:18081
      curl -fsS localhost:18081/health > $O/${c}_health.json
    else log "xtx serve $kv NOT healthy"; fi
    docker logs xtx-m6-serve > $O/${c}_server.log 2>&1; docker rm -f xtx-m6-serve > /dev/null 2>&1; step idle; log "xtx serve $kv stopped"
  done
fi

# ---------------------------------------------------------------- server tests + VRAM soak (full model)
if [[ " $STEPS " == *" xtest "* ]]; then
  run 14400 xtx_serve_test $XRUN sh tools/m5_serve_test.sh 300 full
  cp out/m5/serve_test_full_mtp3.log $O/serve_test_f16_mtp3.log 2>/dev/null; cp out/m5/serve_test_full_mtp0.log $O/serve_test_f16_mtp0.log 2>/dev/null
  grep -h "VRAM after\|request error" out/m5/serve_full_mtp3.log out/m5/serve_full_mtp0.log > $O/xtx_serve_test_server_f16.txt 2>/dev/null
  run 14400 xtx_serve_test_q8 $XRUN sh -c 'XTX_EXTRA="-ctk q8_0 -ctv q8_0" sh tools/m5_serve_test.sh 300 full'
  cp out/m5/serve_test_full_mtp3.log $O/serve_test_q8_mtp3.log 2>/dev/null; cp out/m5/serve_test_full_mtp0.log $O/serve_test_q8_mtp0.log 2>/dev/null
  grep -h "VRAM after\|request error\|KV cache" out/m5/serve_full_mtp3.log out/m5/serve_full_mtp0.log > $O/xtx_serve_test_server_q8.txt 2>/dev/null
fi

# ---------------------------------------------------------------- llama.cpp reference build, MTP3, f16 then q8_0 KV
if [[ " $STEPS " == *" llama "* ]]; then
  for kv in f16 q8_0; do
    c=llama_${kv%_0}
    docker rm -f xtx-m6-llama > /dev/null 2>&1
    step ${c}_load; log "start llama-server (reference flags, MTP3, KV $kv) on :18080"
    docker run -d --name xtx-m6-llama $GPU --security-opt seccomp=unconfined --ipc host -p 18080:18080 -e LD_LIBRARY_PATH=/engine-bin \
      -v $XTX_MODELS:/models:ro -v $LLAMA_BIN:/engine-bin:ro --entrypoint /engine-bin/llama-server \
      $LLAMA_IMAGE -m $M --spec-type draft-mtp --spec-draft-n-max 3 --alias qwen3.6-35b-a3b --host 0.0.0.0 --port 18080 \
      -ngl 99 -lm dio -c 131072 -fa on -np 1 -ub 2048 -b 2048 -ctk $kv -ctv $kv --cache-ram 1024 --jinja > $O/${c}_container.txt 2>&1
    if wait_health http://localhost:18080 120; then
      log "llama-server $kv healthy"; step ${c}_idle; sleep 15
      [ -f $O/depth_ids.json ] && run 9000 ${c}_depth_mtp3 python3 tools/llama_depth.py --url http://localhost:18080 --ids $O/depth_ids.json \
          --label llama.cpp-$kv-MTP3 --depths $DEPTHS --chunk 2048 --gen 128 --reps 5 --warmup 1 --json $O/${c}_depth_mtp3.json \
          --save-gen $O/${c}_depth_gen.json
      replay $c http://localhost:18080
    else log "llama-server $kv NOT healthy"; fi
    docker logs xtx-m6-llama > $O/${c}_server.log 2>&1; docker rm -f xtx-m6-llama > /dev/null 2>&1; step idle; log "llama-server $kv stopped"
    grep -E "n_rot_k|n_rot_v|attention rotation|KV self size|K \(|V \(" $O/${c}_server.log | head -8 > $O/${c}_kvinfo.txt
  done
fi

# ---------------------------------------------------------------- forced-text MTP acceptance (xtx drafts on llama.cpp's text)
if [[ " $STEPS " == *" forced "* ]] && [ -f $O/llama_f16_depth_gen.json ]; then
  run 9000 xtx_forced_f16 $X depth-bench $M $BUD --ctx 131072 --ub 2048 --depths 0,8192,32768 --chunk 2048 --gen 128 --reps 5 --warmup 1 \
      --mtp 3 --filler-text $FILLER -ctk f16 -ctv f16 --forced-gen $O/llama_f16_depth_gen.json
fi

# ---------------------------------------------------------------- summary
if [[ " $STEPS " == *" summary "* ]]; then
  kill $SAMPLER 2>/dev/null
  python3 tools/m6_summary.py $O > $O/summary_stdout.txt 2>&1 || log "summary failed (see $O/summary_stdout.txt)"
  log "done; summary in $O/summary.md"
fi

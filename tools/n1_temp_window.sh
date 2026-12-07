#!/usr/bin/env bash
# N1 under sampling: replay TG with the n-gram drafting off / on at temperature > 0 (the server default for requests that
# set none is 1). REPS alternating xtx serve processes per temperature; tools/replay_speed_t.py (aggregates only, the set is
# read by path and never printed). Needs the WHOLE GPU (aborts if more than XTX_MAX_USED_MB, default 3072, is in use).
# Env: TEMPS (default "0.7 1.0"), REPS (3), TOP_P (1.0), CAP_MIN (120), LIMIT_N (0 = all turns), REPLAY_SET (tools/env.sh).
# Usage: tools/n1_temp_window.sh
set -uo pipefail
cd "$(dirname "$0")/.."
. tools/env.sh
need_replay
O=out/n1t/window-$(date +%Y%m%d-%H%M); mkdir -p $O; chmod 700 $O
M=${XTX_Q4_MODEL:-/models/unsloth/Qwen4-35B-A3B-GGUF/UD-IQ3_XXS/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf}
TEMPS=${TEMPS:-"0.7 1.0"}; REPS=${REPS:-3}; TOP_P=${TOP_P:-1.0}; CAP_MIN=${CAP_MIN:-120}; LIMIT_N=${LIMIT_N:-0}
PX=18094; NX=xtx-n1t-serve
T0=$(date +%s); DEADLINE=$((T0 + CAP_MIN * 60))
FLAGS="-ngl 99 -fa on -c 131072 -t 4 -lm dio -np 1 -ub 2048 -b 2048 -ctk f16 -ctv f16 --cache-ram 1024 --jinja --spec-draft-n-max 2"
log() { echo "[$(date +%T)] $*" | tee -a $O/steps.log; }
CARD=$(ls -d /sys/class/drm/card*/device 2>/dev/null | while read -r d; do [ -f "$d/mem_info_vram_used" ] && echo "$d" && break; done)
used=$(( $(cat $CARD/mem_info_vram_used) >> 20 ))
if [ $used -gt ${XTX_MAX_USED_MB:-3072} ]; then echo "n1_temp_window: $used MiB VRAM in use (stop other GPU workloads first)"; exit 2; fi
cleanup() { docker rm -f $NX > /dev/null 2>&1; }
trap cleanup EXIT
log "n1 temp window $O: HEAD $(git rev-parse --short HEAD); temps: $TEMPS; REPS $REPS"
for t in $TEMPS; do
  for r in $(seq 1 $REPS); do
    for mode in off on; do
      [ $(date +%s) -gt $((DEADLINE - 600)) ] && { log "cap reached, skipping"; continue; }
      docker rm -f $NX > /dev/null 2>&1
      docker run -d --name $NX --user $(id -u):$(id -g) $XTX_GPU -e XTX_Q4_NGRAM=$([ $mode = on ] && echo 1 || echo 0) \
        -p 127.0.0.1:$PX:$PX -v $PWD:/w:ro -v $XTX_MODELS:/models:ro -w /w $XTX_IMAGE \
        ./target/release/xtx serve -m $M --host 0.0.0.0 --port $PX $FLAGS --spec-type draft-mtp --budget-mb 23500 > /dev/null
      ok=0; for i in $(seq 1 400); do curl -fsS 127.0.0.1:$PX/health > /dev/null 2>&1 && { ok=1; break; }; sleep 3; done
      if [ $ok = 1 ]; then
        timeout 2400 python3 tools/replay_speed_t.py --set "$REPLAY_SET" --url http://127.0.0.1:$PX --label t$t-$mode-r$r \
          --out $O --temperature $t --top-p $TOP_P --seed $((r * 1000)) --limit $LIMIT_N | tee -a $O/steps.log
        curl -fsS 127.0.0.1:$PX/health > $O/health_t$t-$mode-r$r.json 2>/dev/null
      else log "serve t$t $mode r$r NOT healthy"; fi
      docker stop -t 10 $NX > /dev/null 2>&1; docker rm -f $NX > /dev/null 2>&1
    done
  done
done
python3 - $O <<'EOF'
import json, glob, sys, statistics as st
o = sys.argv[1]; rows = {}
for f in sorted(glob.glob(o + '/rst-*.json')):
    s = json.load(open(f))['summary']; _, t, mode, r = s['label'].replace('t', '', 1).split('-') if False else (None,) + tuple(s['label'][1:].split('-'))
    rows.setdefault((t, mode), []).append(s)
out = ['| temperature | mode | runs | TG tok/s median | draft acc | errors |', '|---|---|---|---|---|---|']
for (t, mode), v in sorted(rows.items()):
    tg = [x['tg_tps'] for x in v if x['tg_tps']]; da = [x['draft_acc'] for x in v if x['draft_acc'] is not None]
    out.append(f"| {t} | {mode} | {len(v)} | {st.median(tg):.1f} | {st.median(da):.3f} | {sum(x['errors'] for x in v)} |" if tg and da else f"| {t} | {mode} | {len(v)} | n/a | n/a | {sum(x['errors'] for x in v)} |")
open(o + '/summary.md', 'w').write('\n'.join(out) + '\n'); print('\n'.join(out))
EOF
log "done in $(( ($(date +%s) - T0) / 60 )) min; summary $O/summary.md"

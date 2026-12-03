#!/usr/bin/env bash
# Opt 6 full-GPU window: adaptive MTP draft vocabulary in xtx serve (reference command line, tools/xtx_serve.sh) on the agent
# replay set (REPLAY_SET). Needs the GPU free of other workloads: this script never stops other containers and aborts
# if more than XTX_MAX_USED_MB (default 3072) of VRAM is in use. Hard cap 45 min. Env (tools/env.sh): REPLAY_SET,
# BENCH_DIR, CORPUS (only if out/opt5/draft_vocab.bin is missing).
# Servers (one at a time, port 18081; state persistence off; each: VRAM, /draft-vocab aggregates after every pass):
#   a  full vocabulary                                 replay_speed x1, even-half measure x1
#   b  32k static corpus-ranked (Opt 5)                replay_speed x1, even-half measure x1
#   c  32k adaptive, cold start (no seed, no state)    replay_speed passes 1, 2, 3 (learns from them)
#   cs 32k adaptive, cold start, disjoint halves       measure even (no learning) -> [learn odd, measure even] x2
#   d  32k adaptive seeded with the corpus ranking     measure even -> learn odd -> measure even -> replay_speed passes 1, 2
#   id identity: 20 tools/m4_prompts greedy (256 tokens) on an adaptive server (re-rank every 64 tokens) vs MTP 0
# "measure" = tools/opt6_replay.py --no-learn (the server does not count these requests); "learn" = the odd items counted.
# The replay set is read by the tools themselves (by path); only aggregates are printed; JSON -> $O/replay/.
# Output: out/opt6/window-<date>/ (logs, telemetry.tsv, summary.txt printed at the end).
# XTX_WINDOW_TEST=1: plumbing test on a 1-layer partial model next to other GPU workloads (<= 1.2 GiB; 4 replay items; numbers meaningless).
set -uo pipefail
cd "$(dirname "$0")/.."
. tools/env.sh
M=$XTX_MODEL
TEST=${XTX_WINDOW_TEST:-0}
need_replay; need_bench; [ -s out/opt5/draft_vocab.bin ] || need_corpus
O=out/opt6/window-$(date +%Y%m%d-%H%M); [ $TEST = 1 ] && O=$O-test
mkdir -p $O; chmod 700 out/opt6 $O
RES=$O/replay; [ $TEST = 1 ] && RES=$O/results
T0=$(date +%s); DEADLINE=$((T0 + 45 * 60))
DV=out/opt5/draft_vocab.bin; N=32768; LIMIT=""; PORT=18081; NAME=xtx-opt6-serve
[ $TEST = 1 ] && { N=4096; LIMIT="--limit 4"; }
GPU="$XTX_GPU"
log() { echo "[$(date +%T)] $*" | tee -a $O/steps.log; }
left() { echo $((DEADLINE - $(date +%s))); }
used=$(( $(cat /sys/class/drm/card*/device/mem_info_vram_used | head -1) / 1048576 ))
if [ $TEST != 1 ] && [ $used -gt ${XTX_MAX_USED_MB:-3072} ]; then echo "opt6_window: $used MiB of VRAM in use - another GPU workload running? (stop it first; this script never does)"; exit 2; fi
log "opt6 window: working tree $(git rev-parse --short HEAD)$(git diff --quiet HEAD -- src kernels || echo '+dirty'); vram used at start $used MiB"
./build.sh > $O/build.txt 2>&1 || { log "build FAILED (see $O/build.txt)"; exit 1; }
echo idle > $O/.step
tools/gpu_sampler.sh $O/telemetry.tsv $O/.step & SAMPLER=$!
trap 'kill $SAMPLER 2>/dev/null; docker rm -f $NAME > /dev/null 2>&1' EXIT
if [ ! -s $DV ]; then   # the Opt 5 corpus ranking (corpus by path, aggregates only)
  docker run --rm --user $(id -u):$(id -g) -v $PWD:/w -v $XTX_MODELS:/models:ro $CORPUS_VOLS -w /w $XTX_IMAGE sh -c \
    "python3 tools/opt5_toolcalls.py --split A --n 60 --seed 1 > $O/cases_A.json && ./target/release/xtx draft-vocab $M --count $FILLER --prio-cases $O/cases_A.json --out $DV" > $O/vocab.txt 2>&1
fi
[ -s $DV ] || { log "no $DV - abort"; exit 1; }
mkdir -p $RES

# up TAG [env assignments...]: start the server (llama-server-style command line of tools/xtx_serve.sh) and wait for /health
up() {
  local tag=$1; shift
  docker rm -f $NAME > /dev/null 2>&1
  echo load_$tag > $O/.step; log "start server $tag"
  if [ $TEST = 1 ]; then
    local x=""; for e in "$@"; do case $e in
      XTX_DRAFT_VOCAB=*) x="$x --draft-vocab ${e#*=}";; XTX_DRAFT_VOCAB_FILE=none) ;; XTX_DRAFT_VOCAB_FILE=*) x="$x --draft-vocab-file ${e#*=}";;
      XTX_DRAFT_ADAPTIVE=*) x="$x --draft-adaptive ${e#*=}";; XTX_DRAFT_REBUILD_EVERY=*) x="$x --draft-rebuild-every ${e#*=}";;
      XTX_MTP=*) x="$x --spec-draft-n-max ${e#*=}";; esac; done
    docker run -d --name $NAME --user $(id -u):$(id -g) $GPU -p $PORT:$PORT -v $PWD:/w:ro -v $XTX_MODELS:/models:ro -w /w $XTX_IMAGE \
      ./target/release/xtx serve -m $M --port $PORT --layers 2 --vocab-limit 16384 -c 32768 -ub 128 --budget-mb 1228 --cache-ram 200 --log-requests $x > $O/serve_$tag.container.txt 2>&1
  else
    env "$@" XTX_DRAFT_STATE_DIR=none XTX_NAME=$NAME XTX_PORT=$PORT XTX_DETACH=1 tools/xtx_serve.sh > $O/serve_$tag.container.txt 2>&1
  fi
  for i in $(seq 1 120); do curl -fsS localhost:$PORT/health > /dev/null 2>&1 && { curl -fsS localhost:$PORT/health > $O/health_$tag.json; return 0; }; sleep 3; done
  log "server $tag NOT healthy"; return 1
}
down() { docker logs $NAME 2>&1 | grep -E "VRAM|draft vocab|error|stopping" > $O/serve_$1.log; docker stop -t 20 $NAME > /dev/null 2>&1; docker rm -f $NAME > /dev/null 2>&1; echo idle > $O/.step; }
# pass TAG KIND: KIND = full (replay_speed.py, learning) | even (measure even half, no learning) | odd (learn odd half)
pass() {
  local tag=$1 kind=$2
  [ $(left) -lt 150 ] && { log "skip $tag (45 min cap)"; return 0; }
  echo $tag > $O/.step; log "start $tag ($kind)"
  local t=$(( $(left) < 600 ? $(left) : 600 ))
  if [ $kind = full ]; then
    timeout --kill-after=20 $t sh -c "cd $BENCH_DIR && python3 replay_speed.py --url http://localhost:$PORT --label opt6-$tag --out $RES $LIMIT" > $O/rs_$tag.txt 2>&1
  else
    local f=""; [ $kind = even ] && f="--no-learn"
    timeout --kill-after=20 $t python3 tools/opt6_replay.py --url http://localhost:$PORT --set $REPLAY_SET --label opt6-$tag --out $RES \
      --parity $kind $f $LIMIT > $O/rs_$tag.txt 2>&1
  fi
  log "end $tag rc=$?"
  curl -fsS localhost:$PORT/health > $O/health_$tag.json 2>/dev/null; curl -fsS localhost:$PORT/draft-vocab > $O/dv_$tag.json 2>/dev/null
  echo $tag > $O/.step
}

up a XTX_DRAFT_VOCAB=0 && { pass a_full full; pass a_even even; }; down a
up b XTX_DRAFT_VOCAB=$N XTX_DRAFT_VOCAB_FILE=$DV XTX_DRAFT_ADAPTIVE=off && { pass b_full full; pass b_even even; }; down b
up c XTX_DRAFT_VOCAB=$N XTX_DRAFT_VOCAB_FILE=none XTX_DRAFT_ADAPTIVE=on && { pass c_full1 full; pass c_full2 full; pass c_full3 full; }; down c
up cs XTX_DRAFT_VOCAB=$N XTX_DRAFT_VOCAB_FILE=none XTX_DRAFT_ADAPTIVE=on && { pass cs_even0 even; pass cs_odd1 odd; pass cs_even1 even; pass cs_odd2 odd; pass cs_even2 even; }; down cs
up d XTX_DRAFT_VOCAB=$N XTX_DRAFT_VOCAB_FILE=$DV XTX_DRAFT_ADAPTIVE=on && { pass d_even0 even; pass d_odd1 odd; pass d_even1 even; pass d_full1 full; pass d_full2 full; }; down d
# identity: adaptive MTP 3 (re-rank every 64 generated tokens) vs MTP 0 (plain decoding)
if [ $(left) -gt 240 ]; then
  up id_mtp3 XTX_DRAFT_VOCAB=$N XTX_DRAFT_VOCAB_FILE=none XTX_DRAFT_ADAPTIVE=on XTX_DRAFT_REBUILD_EVERY=64 && \
    { echo ident > $O/.step; python3 tools/opt6_serve_test.py http://localhost:$PORT --prompts tools/m4_prompts --run $O/ident_mtp3.json > $O/ident_mtp3.txt 2>&1;
      curl -fsS localhost:$PORT/draft-vocab > $O/dv_id_mtp3.json; }; down id_mtp3
  up id_mtp0 XTX_MTP=0 && { echo ident > $O/.step; python3 tools/opt6_serve_test.py http://localhost:$PORT --prompts tools/m4_prompts --run $O/ident_mtp0.json > $O/ident_mtp0.txt 2>&1; }; down id_mtp0
  python3 tools/opt6_serve_test.py --compare $O/ident_mtp3.json $O/ident_mtp0.json > $O/ident.txt 2>&1
else log "skip identity (45 min cap)"; fi
kill $SAMPLER 2>/dev/null

python3 - $O > $O/summary.txt <<'PYEOF'
import json, os, sys, glob
O = sys.argv[1]
def js(f):
    try: return json.load(open(f))
    except Exception: return {}
peak = {}
if os.path.exists(f'{O}/telemetry.tsv'):
    for l in open(f'{O}/telemetry.tsv'):
        p = l.split('\t')
        if len(p) > 2 and p[1] not in ('idle', 'none'): peak[p[1]] = max(peak.get(p[1], 0), int(p[2]))
prev = {}
print('| pass | turns | gen tokens | TG tok/s | draft acc % | pass coverage % [3-tok windows] | rebuilds | max rebuild ms | xtx VRAM now MB | device peak MiB |')
print('| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |')
for f in sorted(glob.glob(f'{O}/rs_*.txt'), key=os.path.getmtime):
    tag = f.split('rs_')[1][:-4]
    j = [l for l in open(f, errors='replace') if l.startswith('{')]
    if not j: print(f'| {tag} | FAIL | | | | | | | | |'); continue
    s = json.loads(j[-1]); d = js(f'{O}/dv_{tag}.json'); h = js(f'{O}/health_{tag}.json').get('xtx', {})
    # coverage of THIS pass's generated tokens: difference of the cumulative counters (previous pass of the same server)
    srv = tag.split('_')[0]
    p0 = prev.get(srv, {}); prev[srv] = d
    dn = d.get('seen_tokens', 0) - p0.get('seen_tokens', 0); dw = d.get('seen_windows3', 0) - p0.get('seen_windows3', 0)
    cov = f"{100 * (d['seen_hits'] - p0.get('seen_hits', 0)) / dn:.2f} [{100 * (d['seen_hits3'] - p0.get('seen_hits3', 0)) / max(dw, 1):.1f}]" if d.get('adaptive') and dn else '-'
    print(f"| {tag} | {s['turns']} (+{s['errors']} err) | {s['gen_tokens']} | {s['tg_tps'] or 0:.1f} | {100 * (s['draft_acc'] or 0):.1f} | {cov} | "
          f"{d.get('rebuilds', '-')} | {d.get('max_rebuild_ms', 0):.2f} | {h.get('xtx_vram_now_mb', '-')} | {peak.get(tag, '-')} |")
for t in ('a', 'b', 'c', 'cs', 'd', 'id_mtp3', 'id_mtp0'):
    h = js(f'{O}/health_{t}.json').get('xtx', {})
    if h: print(f"server {t}: VRAM after load {h.get('vram_after_load_mb')} MB (xtx {h.get('xtx_vram_after_load_mb')}), draft_vocab {h.get('draft_vocab')}, adaptive {h.get('draft_vocab_adaptive')}")
d = js(f'{O}/dv_id_mtp3.json')
if d: print(f"identity server: rebuilds {d.get('rebuilds')}, max rebuild ms {d.get('max_rebuild_ms', 0):.2f}")
if os.path.exists(f'{O}/ident.txt'): print('identity MTP3 adaptive vs MTP0: ' + open(f'{O}/ident.txt').read().strip())
PYEOF
log "done in $(( ($(date +%s) - T0) / 60 )) min; results $O"
cat $O/summary.txt

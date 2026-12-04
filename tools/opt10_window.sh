#!/usr/bin/env bash
# Opt 10 full-GPU window (<= 35 min hard cap): prompt-cache anchor snapshots - HEAD (new) vs BASE_REV (default HEAD~1; the development-history base was f014985).
# Needs the GPU free of other workloads: this script never stops other containers (own containers: xtx-opt10-serve, xtx-opt10-job)
# and aborts if more than XTX_MAX_USED_MB (default 3072)
# of VRAM is in use at start. Every step is fail-fast on its own (timeout, rc logged) and the window goes on with the next.
# Per config (B = base, R = new with --anchors off, N = new; reference command line: ctx 131072, ub 2048, MTP 3, f16 KV, --cache-ram 1024, static top-32768
# draft head from RANK: a draft ranking file (u32 ids) under the repository, e.g. in out/, never committed), three cold-started servers
# (no step sees another step's prompt cache): 1 = full, 2 = even x2, 3 = synth, m4, soak:
#   synth   tools/opt10_prefix_test.py: 38 synthetic agent requests sharing a ~9.3k-token system + tools prefix (new
#           conversations, sub-agents, parent resume, retried turn), greedy, 8 tokens + logprobs: TTFT (server prompt_ms),
#           wall, prefilled / cached tokens
#   even    tools/opt6_replay.py --parity even --eval --hash, x2 (held-out half, as the Opt 6-9 windows)
#   full    tools/opt6_replay.py --parity all --eval --hash, x1 (all 98 turns in the original agent order)
#   m4      the 20 m4 prompts through the server (greedy, 256 tokens, logprobs)
#   soak    (N only) tools/m5_serve_test.py --soak 300 --vram-tol-mb 16 on the same server (VRAM must stay flat)
#   ppbench (first, once) PP microbench: prefill attention of one full-model layer (fattn-bench T 2048 = ub 2048, f16 KV,
#           attention + merge) at depths 0/8k/32k/127k, base vs new interleaved x3 (median, us; ~2 min, ~0.3 GiB)
#   /slots  prompt_cache counters after each step (hits, anchors, host saves / restores, reuse)
# Identity: R vs N (must be 100%: R is the from-scratch reference, since the new prefill attention no longer depends on
# stale KV past a token), B vs N and B vs R; tokens + logprobs (synth, m4), response digests (replay, per pass); outputs
# never stored.
# Output: out/opt10/window-<date>/ (summary.md, steps.log, telemetry.tsv, per-step logs); replay JSON (per-request
# timings / digests only) under $O/replay/.
# XTX_WINDOW_TEST=1: plumbing test next to other GPU workloads on a partial model (layer 2 GDN + layer 3 attention, both MoE) + MTP (<= 1.2 GiB; numbers meaningless,
# ctx 32768, replay limited to its first 6 items, 48 tokens each, synthetic
# workload with 8 tools and 1 round; takes ~40 min on the streamed partial model: run with CAP_MIN=60).
# Env (tools/env.sh): REPLAY_SET, RANK, XTX_IMAGE, XTX_MODELS, XTX_MODEL.
# Usage: tools/opt10_window.sh [BASE_REV]
set -uo pipefail
cd "$(dirname "$0")/.."
BASE_REV=${1:-${BASE_REV:-HEAD~1}}
. tools/env.sh
M=$XTX_MODEL
need_replay
RANK=${RANK:-}
TEST=${XTX_WINDOW_TEST:-0}
STAMP=$(date +%Y%m%d-%H%M)
O=out/opt10/window-$STAMP; [ $TEST = 1 ] && O=$O-test
mkdir -p $O; chmod 700 out/opt10 $O
RES=$O/replay; [ $TEST = 1 ] && RES=$O/results
CAP_MIN=${CAP_MIN:-35}; T0=$(date +%s); DEADLINE=$((T0 + CAP_MIN * 60))
NX=xtx-opt10-serve; NJ=xtx-opt10-job; PX=18094; BASE=out/opt/base10
GPU="$XTX_GPU"
N=32768; RLIM=""; SYN=""; SCTX="-c 131072 -ub 2048 -b 2048 --cache-ram 1024"; NP=256; SOAK=300
if [ $TEST = 1 ]; then
  N=4096; RLIM="--limit 6 --max-tokens 48"; SYN="--tools 8 --rounds 1"; SCTX="--stream --layers 2,3 --vocab-limit 16384 -c 32768 -ub 512 --budget-mb 1228 --cache-ram 400"; NP=16; SOAK=20
fi
log() { echo "[$(date +%T)] $*" | tee -a $O/steps.log; }
st() { echo "$1" > $O/.step; }
used=$(( $(cat /sys/class/drm/card*/device/mem_info_vram_used | head -1) / 1048576 ))
if [ $TEST != 1 ] && [ $used -gt ${XTX_MAX_USED_MB:-3072} ]; then
  echo "opt10_window: $used MiB of VRAM in use - another GPU workload running? (stop it first; this script never does)"; exit 2; fi
[ -s "$RANK" ] || { echo "opt10_window: no ranking file $RANK"; exit 1; }
for c in $NX $NJ; do docker rm -f $c > /dev/null 2>&1; done
log "opt10 window: new = working tree $(git rev-parse --short HEAD)$(git diff --quiet HEAD -- src kernels || echo '+dirty'), base = $BASE_REV; vram used at start $used MiB; cap $CAP_MIN min; rank $RANK"
./build.sh > $O/build_new.txt 2>&1 || { log "build of the working tree FAILED (see $O/build_new.txt)"; exit 1; }
tools/build_rev.sh "$BASE_REV" $BASE > $O/build_base.txt 2>&1 || { log "build of $BASE_REV FAILED (see $O/build_base.txt)"; exit 1; }
log "base binary: $(cat $BASE/REV)"
st idle
tools/gpu_sampler.sh $O/telemetry.tsv $O/.step & SAMPLER=$!
trap 'kill $SAMPLER 2>/dev/null; for c in $NX $NJ; do docker rm -f $c > /dev/null 2>&1; done' EXIT
mkdir -p "$RES"; chmod 700 "$RES"
budget() { local l=$(( DEADLINE - $(date +%s) - 90 )); [ $l -lt 45 ] && { echo 0; return; }; echo $(( $1 < l ? $1 : l )); }
left() { echo $(( DEADLINE - $(date +%s) )); }
# host step: CAP NAME cmd...  (output in $O/NAME.txt; prompt_cache counters after it in $O/slots_NAME.json)
run() {
  local t=$(budget $1) name=$2; shift 2
  [ $t = 0 ] && { log "skip $name (${CAP_MIN} min cap)"; return 0; }
  st $name; log "start $name"
  timeout --kill-after=20 $t "$@" > $O/$name.txt 2>&1
  local rc=$?
  curl -fsS localhost:$PX/slots > $O/slots_$name.json 2>/dev/null
  log "end $name rc=$rc"; st idle; return 0
}
wait_health() { for i in $(seq 1 $2); do curl -fsS $1/health > /dev/null 2>&1 && return 0; docker ps -q -f name=$NX | grep -q . || return 1; sleep 3; done; return 1; }
upx() {   # CFG WHICH extra-flags...
  local c=$1 which=$2; shift 2
  docker rm -f $NX > /dev/null 2>&1
  local w=/w bin=./target/release/xtx; [ $which = base ] && { w=/w/$BASE; bin=./xtx; }
  st $c:load; log "start xtx serve $c ($which $*)"
  docker run -d --name $NX --user $(id -u):$(id -g) $GPU -p $PX:$PX -v $PWD:/w:ro -v $XTX_MODELS:/models:ro -w $w $XTX_IMAGE \
    $bin serve -m $M --spec-type draft-mtp --spec-draft-n-max 3 --alias qwen3.6-35b-a3b --host 0.0.0.0 --port $PX -ngl 99 -lm dio $SCTX \
    -fa on -np 1 -ctk f16 -ctv f16 --jinja --log-requests --draft-vocab $N --draft-vocab-file /w/$RANK --draft-adaptive off "$@" > $O/serve_$c.container.txt 2>&1
  if wait_health http://localhost:$PX 200; then st $c:idle; sleep 5; curl -fsS localhost:$PX/health > $O/health_$c.json 2>/dev/null; return 0; fi
  docker logs $NX > $O/server_$c.fail.log 2>&1; log "xtx serve $c NOT healthy"; return 1
}
down() { curl -fsS localhost:$PX/health > $O/health_$1_end.json 2>/dev/null; docker stop -t 30 $NX > /dev/null 2>&1; docker logs $NX > $O/server_$1.full.log 2>&1
  grep -E "VRAM|prompt cache|draft|mtp|error|request:" $O/server_$1.full.log | grep -v "^request: prompt" > $O/server_$1.log
  grep -c "^request:" $O/server_$1.full.log >> $O/server_$1.log; rm -f $O/server_$1.full.log
  docker rm -f $NX > /dev/null 2>&1; st idle; log "server $1 stopped"; }
P4=$(ls tools/m4_prompts/* | paste -sd, -)
RP="python3 tools/opt6_replay.py --url http://localhost:$PX --set $REPLAY_SET --eval --hash $RLIM --out $RES"
session() {   # CFG WHICH extra-flags...: three cold-started servers so that no step sees another step's cache: (1) full
  # replay in the original order, (2) even half x2, (3) synthetic workload, m4 prompts, soak (N)
  local c=$1 which=$2; shift 2
  [ $(budget 600) = 0 ] && { log "skip session $c (cap)"; return 0; }
  if upx $c-1 $which "$@"; then run 600 full_$c $RP --label opt10-$c-full --parity all; fi
  down $c-1
  [ $(budget 300) = 0 ] && { log "skip $c even (cap)"; return 0; }
  if upx $c-2 $which "$@"; then for r in 1 2; do run 420 even${r}_$c $RP --label opt10-$c-even$r --parity even; done; fi
  down $c-2
  [ $(budget 240) = 0 ] && { log "skip $c synth (cap)"; return 0; }
  if upx $c-3 $which "$@"; then
    run 420 synth_$c python3 tools/opt10_prefix_test.py --url http://localhost:$PX --label synth-$c --out $O $SYN
    run 240 m4_$c python3 tools/opt10_prefix_test.py --url http://localhost:$PX --label m4-$c --out $O --prompts $P4 --n-predict $NP
    [ $c = N ] && run 600 soak_N python3 tools/m5_serve_test.py http://localhost:$PX --soak $SOAK --vram-tol-mb 16
  fi
  down $c-3
}
# PP microbench (prefill attention, one full-model layer: fattn-bench T 2048 = ub 2048, f16 KV, attention + merge),
# base vs new interleaved, 3 runs per depth -> $O/ppbench.txt ("depth which run us"); ~2 min
st ppbench; log "start ppbench"
for d in 0 8192 32768 126976; do for r in 1 2 3; do for which in base new; do
  w=/w; bin=./target/release/xtx; [ $which = base ] && { w=/w/$BASE; bin=./xtx; }
  us=$(timeout 120 docker run --rm --name $NJ --user $(id -u):$(id -g) $GPU -v $PWD:/w:ro -w $w $XTX_IMAGE \
    $bin fattn-bench --t 2048 --depth $d 2>&1 | grep -o '[0-9.]* us per layer' | cut -d' ' -f1)
  echo "$d $which $r ${us:-FAIL}" >> $O/ppbench.txt
done; done; done
log "end ppbench"; st idle
session B base
session R new --anchors off
session N new
kill $SAMPLER 2>/dev/null; st done

# ---------------------------------------------------------------- summary
python3 - $O $RES > $O/summary.md <<'PYEOF'
import re, sys, os, json, glob, statistics as stt
O, RES = sys.argv[1], sys.argv[2]
def lj(p):
    try: return json.load(open(p))
    except Exception: return None
rd = lambda n: open(f'{O}/{n}.txt', errors='replace').read() if os.path.exists(f'{O}/{n}.txt') else ''
print(f'# Opt 10 window: prompt-cache anchor snapshots ({os.path.basename(O)})\n')
print('```'); print(open(f'{O}/steps.log').read().splitlines()[0]); print('```\n')
tel = {}
if os.path.exists(f'{O}/telemetry.tsv'):
    for l in open(f'{O}/telemetry.tsv'):
        p = l.rstrip('\n').split('\t')
        if len(p) < 7 or p[1] in ('idle', 'none', 'done'): continue
        tel.setdefault(p[1].split(':')[0], []).append((int(p[2]), int(p[3]), int(p[4]), int(p[6] or 0)))
def clk(n):
    v = [x for x in tel.get(n, []) if x[3] > 50]
    return f'{stt.mean(x[1] for x in v):.0f} MHz' if v else '-'
def pc(step):
    d = lj(f'{O}/slots_{step}.json')
    return (d[0].get('prompt_cache') or {}) if isinstance(d, list) and d else {}
def pcs(step):
    c = pc(step)
    if not c or 'hits' not in c: return '-'
    h, t = c['hits'], c['anchors_taken']
    return (f"reuse {100 * c['reuse_rate']:.1f}%, hits end/anchor/host/miss {h['end']}/{h['anchor']}/{h['host']}/{h['miss']}, anchors h/b/i {t['head']}/{t['branch']}/{t['interval']}, "
            f"host saves {c['host_saves']} ({c['host_save_ms']:.0f} ms) restores {c['host_restores']} ({c['host_restore_ms']:.0f} ms), snap {c['snapshot_ms']:.0f} ms")
pp = {}
for l in (rd('ppbench').splitlines()):
    p = l.split()
    if len(p) == 4 and p[3] != 'FAIL': pp.setdefault(int(p[0]), {}).setdefault(p[1], []).append(float(p[3]))
if pp:
    print('## PP microbench: prefill attention per full-model layer (fattn-bench T 2048, f16, median of 3, us)\n')
    print('| depth | base | new | new/base |'); print('|---|---|---|---|')
    for d in sorted(pp):
        b, n = (stt.median(pp[d][k]) if pp[d].get(k) else None for k in ('base', 'new'))
        print(f"| {d} | {b if b else '-'} | {n if n else '-'} | {f'{n / b:.3f}' if b and n else '-'} |")
    print()
print('## Synthetic shared-prefix agent workload (tools/opt10_prefix_test.py, 38 requests, greedy, 8 tokens)\n')
print('Configs: B = BASE_REV, R = new binary with --anchors off (reference: the new attention is independent of stale KV, so\n'
      'R gives the from-scratch result), N = new binary (anchors on).\n')
print('| config | requests (err) | TTFT sum s (server prompt_ms) | wall s | prefilled tokens | cached tokens | prompt cache (cumulative) |'); print('|---|---|---|---|---|---|---|')
syn = {c: lj(f'{O}/pt-synth-{c}.json') for c in 'BRN'}
for c, d in syn.items():
    if not d: print(f'| {c} | FAIL | | | | | |'); continue
    s = d['summary']; print(f"| {c} | {s['requests']} ({s['errors']}) | {s['ttft_s']:.2f} | {s['wall_s']:.2f} | {s['prefill_tokens']} | {s['cache_tokens']} | {pcs('synth_' + c)} |")
if syn['B'] and syn['N']:
    sb, sn = syn['B']['summary'], syn['N']['summary']
    print(f"\nN/B: TTFT x{sn['ttft_s'] / sb['ttft_s']:.3f}, wall x{sn['wall_s'] / sb['wall_s']:.3f}; per request kind (TTFT s B -> N, prefilled tokens B -> N):")
    for k in sorted(sb['by_kind']):
        b, n = sb['by_kind'][k], sn['by_kind'].get(k, {})
        print(f"- {k} (n={b['n']}): {b['ttft_s']:.2f} -> {n.get('ttft_s', 0):.2f} s, {b['prefill_tokens']} -> {n.get('prefill_tokens', '-')} tokens")
PAIRS = (('R', 'N', 'anchors on vs off, same binary: must be 100%'), ('B', 'N', 'base vs new'), ('B', 'R', 'base vs new without anchors: the attention-mask fix alone'))
def ident(d, label):
    for x, y, what in PAIRS:
        if d.get(x) and d.get(y):
            rx, ry = d[x]['rows'], d[y]['rows']
            print(f"- {label} identity {x} vs {y} ({what}): tokens {sum(a.get('toks') == b.get('toks') and 'toks' in a for a, b in zip(rx, ry))}/{len(rx)}, "
                  f"logprobs {sum(a.get('lps') == b.get('lps') and 'lps' in a for a, b in zip(rx, ry))}/{len(rx)}")
print()
ident(syn, 'synth')
print('\n## Replay (opt6_replay.py, static 32k head, MTP 3; TTFT = server prompt_ms)\n')
print('| config | pass | turns (err) | wall s | TTFT sum s | TTFT mean ms | prefilled | cached | PP tok/s | TG tok/s | gen tokens | made_call | name_match | args_exact | clock | prompt cache (cumulative) |')
print('|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|')
rs = {}
for c in 'BRN':
    for ps in ('even1', 'even2', 'full'):
        d = lj(f'{RES}/rs-opt10-{c}-{ps}.json')
        if not d: print(f'| {c} | {ps} | FAIL | | | | | | | | | | | | | |'); continue
        rs[(c, ps)] = d; s = d['summary']; q = s.get('quality', {}); g = lambda k: f'{100 * q[k][0]:.1f}%' if q.get(k) and q[k][0] is not None else '-'
        pms = s.get('prompt_ms') or 0
        print(f"| {c} | {ps} | {s['turns']} ({s['errors']}) | {s['wall_s']:.1f} | {pms / 1e3:.1f} | {pms / max(1, s['turns']):.0f} | {s['prompt_tokens']} | {s.get('cache_tokens', '-')} | "
              f"{s['pp_tps'] or 0:.0f} | {s['tg_tps'] or 0:.1f} | {s['gen_tokens']} | {g('made_call')} | {g('name_match')} | {g('args_exact')} | {clk(ps + '_' + c)} | {pcs(ps + '_' + c)} |")
print()
for ps in ('even1', 'even2', 'full'):
    if ('B', ps) in rs and ('N', ps) in rs:
        b, n = rs[('B', ps)], rs[('N', ps)]
        sb, sn = b['summary'], n['summary']
        print(f"- {ps}: N/B wall x{sn['wall_s'] / sb['wall_s']:.3f}, TTFT x{(sn.get('prompt_ms') or 0) / max(1e-9, sb.get('prompt_ms') or 0):.3f}, "
              f"prefilled {sb['prompt_tokens']} -> {sn['prompt_tokens']}")
    for x, y, what in PAIRS:
        if (x, ps) in rs and (y, ps) in rs:
            hx, hy = [r.get('h') for r in rs[(x, ps)]['rows']], [r.get('h') for r in rs[(y, ps)]['rows']]
            print(f"  - {ps} responses identical {x} vs {y} ({what}): {sum(a == b and a is not None for a, b in zip(hx, hy))}/{len(hx)}")
print('\n## m4 prompts through the server (greedy, logprobs)\n')
m4 = {c: lj(f'{O}/pt-m4-{c}.json') for c in 'BRN'}
ident(m4, 'm4')
print('\n## Soak (N, tools/m5_serve_test.py on the full model) and VRAM\n')
t = rd('soak_N')
for l in t.splitlines():
    if l.startswith('soak:') or 'VRAM flat' in l or l.startswith('ALL PASS') or l.startswith('FAIL'): print('- ' + l[:300])
print(f"- soak checks: {t.count('PASS ')} PASS, {t.count('FAIL ')} FAIL")
for c in ('B-1', 'B-2', 'B-3', 'R-1', 'R-2', 'R-3', 'N-1', 'N-2', 'N-3'):
    h = (lj(f'{O}/health_{c}.json') or {}).get('xtx', {}); he = (lj(f'{O}/health_{c}_end.json') or {}).get('xtx', {})
    print(f"- serve {c}: after load {h.get('vram_after_load_mb')} MB (xtx {h.get('xtx_vram_after_load_mb')}, {h.get('snapshots')} snapshots x {h.get('snapshot_mb', '-')} MB), "
          f"end: now {he.get('vram_now_mb')} peak {he.get('vram_peak_mb')} MB, host cache {he.get('host_cache_mb')} MB")
peak = {k: max(x[0] for x in v) for k, v in tel.items()}
print('- VRAM peak MiB per step (device, all processes): ' + ', '.join(f'{k} {v}' for k, v in sorted(peak.items())))
fails = [l.split('] ', 1)[1].strip() for l in open(f'{O}/steps.log') if re.search(r'rc=(?!0\b)\d+|FAILED|NOT healthy|skip ', l)]
print('\nSteps with a non-zero rc / skipped: ' + ('; '.join(fails) if fails else 'none'))
PYEOF
log "done in $(( ($(date +%s) - T0) / 60 )) min; summary $O/summary.md"
cat $O/summary.md

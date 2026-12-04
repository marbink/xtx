#!/usr/bin/env bash
# Anomaly-list window (<= 35 min of GPU steps, full model): the anomaly commits (multi-WG sample_b, fdx q in LDS, round
# tail order) HEAD vs BASE_REV (default HEAD~1; the development-history base was dd576c4,
# the previous release), plus the opt-in non-temporal weight loads experiment (XTX_NT=1, off).
# Needs the GPU free of other workloads: this script never stops other containers (own containers: xtx-anom-serve, xtx-anom-job)
# and aborts if more than XTX_MAX_USED_MB (default 3072)
# of VRAM is in use at start. Every step is fail-fast on its own (timeout, rc logged) and the window goes on.
# Builds come first and are NOT in the 35 min (build.sh recompiles every kernel, ~5 min; the base build is cached in
# out/opt/base_anom): run XTX_BUILD_ONLY=1 tools/anom_window.sh while other GPU workloads still run, then the window with
# XTX_SKIP_BUILD=1. Steps, in priority order (the cap skips the tail; skips are listed in the summary):
#   calib  xtx prof-calib (every profile uses it)
#   prof   spec-check --bench --mtp 3 --profile (decode step, round costs nd 0..3, loop with readback; the correctness
#          loop runs profiled and must stay bit-identical): base / new x full head / static 32k head (RANK: a draft ranking file
#          (u32 ids) under the repository, e.g. exported from a learned state into out/, never committed); tools/prof_compare.py base vs new
#   nt     the same, new binary with XTX_NT=1 (32k, full); prof_compare new vs new+NT
#   ic     xtx anom-bench --ic on the full GPU (2 GB big buffer; stream GB/s per cache policy, small re-reads)
#   ident  generate (m4 prompts x 256, 32k head for MTP): new plain, new MTP 3, base plain, new plain XTX_NT=1
#   depth  depth-bench MTP 3 (32k head), f16 KV, ctx 131072, depths 0 / 32768 / 126976, 2 reps + 1 warm-up, real text
#          (the first CORPUS file, by path): base, new
#   tg     depth-bench without MTP at depths 0 / 32768: base, new
#   replay xtx serve (reference command line, static 32k head, MTP 3, cold start), tools/opt6_replay.py --eval: new
#          even half x2 (held out of nothing: static head), then the full set x1
#   vram   tools/gpu_sampler.sh (all processes) per step
# Output: out/anom/window-<date>/ (summary.md, steps.log, telemetry.tsv, per-step logs, profiles); replay JSON (per-request timings
# only) under $O/replay/.
# XTX_WINDOW_TEST=1: plumbing test next to other GPU workloads on a 1-layer partial model (<= 1.2 GiB; numbers meaningless).
# Env (tools/env.sh): CORPUS, REPLAY_SET, RANK (required), XTX_IMAGE, XTX_MODELS, XTX_MODEL.
# Usage: tools/anom_window.sh [BASE_REV]
set -uo pipefail
cd "$(dirname "$0")/.."
BASE_REV=${1:-${BASE_REV:-HEAD~1}}
. tools/env.sh
M=$XTX_MODEL
need_corpus; [ "${XTX_WINDOW_TEST:-0}" = 1 ] || need_replay
RANK=${RANK:-}
TEST=${XTX_WINDOW_TEST:-0}
STAMP=$(date +%Y%m%d-%H%M)
BASE=out/opt/base_anom
if [ "${XTX_BUILD_ONLY:-0}" = 1 ]; then
  ./build.sh > /dev/null 2>&1 && tools/build_rev.sh "$BASE_REV" $BASE && echo "anom_window: builds done"; exit $?; fi
O=out/anom/window-$STAMP; [ $TEST = 1 ] && O=$O-test
mkdir -p $O; chmod 700 out/anom $O
RES=$O/replay; [ $TEST = 1 ] && RES=$O/results
NX=xtx-anom-serve; NJ=xtx-anom-job; PX=18095
GPU="$XTX_GPU"
DR="docker run --rm --name $NJ --user $(id -u):$(id -g) $GPU -v $PWD:/w -v $XTX_MODELS:/models:ro $CORPUS_VOLS $REPLAY_VOL $XTX_IMAGE"
N=32768; DEPTHS=0,32768,126976; TGD=0,32768; CTX=131072; GCTX=16384; LIM=""; UB=2048; CH=2048; BUD="--budget-mb 23000"
RLIM=""; SCTX="-c 131072 -ub 2048 -b 2048"; CAL="--read-mb 256 --set-mb 768"; IC="--big-mb 2048"; FILL="--filler-text $FILLER1"
if [ $TEST = 1 ]; then
  N=4096; DEPTHS=0,256,512; TGD=0,256; CTX=1024; GCTX=1024; LIM="--layers 3 --vocab-limit 16384"; UB=64; CH=128; BUD="--budget-mb 1150"
  RLIM="--limit 3"; SCTX="--layers 3 --vocab-limit 16384 -c 8192 -ub 128 --budget-mb 1150 --cache-ram 100 --snapshots 1"
  CAL="--read-mb 128 --set-mb 384"; IC="--big-mb 384 --small 4x8,1x2"; FILL=""
fi
log() { echo "[$(date +%T)] $*" | tee -a $O/steps.log; }
st() { echo "$1" > $O/.step; }
used=$(( $(cat /sys/class/drm/card*/device/mem_info_vram_used | head -1) / 1048576 ))
if [ $TEST != 1 ] && [ $used -gt ${XTX_MAX_USED_MB:-3072} ]; then
  echo "anom_window: $used MiB of VRAM in use - another GPU workload running? (stop it first; this script never does)"; exit 2; fi
[ -s "$RANK" ] || { echo "anom_window: no ranking file $RANK"; exit 1; }
for c in $NX $NJ; do docker rm -f $c > /dev/null 2>&1; done
if [ "${XTX_SKIP_BUILD:-0}" != 1 ]; then
  ./build.sh > $O/build_new.txt 2>&1 || { echo "anom_window: build of the working tree FAILED ($O/build_new.txt)"; exit 1; }
fi
tools/build_rev.sh "$BASE_REV" $BASE > $O/build_base.txt 2>&1 || { echo "anom_window: build of $BASE_REV FAILED ($O/build_base.txt)"; exit 1; }
[ -s kernels/gemv_nt.hsaco ] || { echo "anom_window: kernels/gemv_nt.hsaco missing (run ./build.sh)"; exit 1; }
CAP_MIN=${CAP_MIN:-35}; T0=$(date +%s); DEADLINE=$((T0 + CAP_MIN * 60))
log "anom window: new = working tree $(git rev-parse --short HEAD)$(git diff --quiet HEAD -- src kernels || echo '+dirty'), base = $(cat $BASE/REV | cut -c1-7) ($BASE_REV); vram used at start $used MiB; cap $CAP_MIN min; rank $RANK"
st idle
tools/gpu_sampler.sh $O/telemetry.tsv $O/.step & SAMPLER=$!
trap 'kill $SAMPLER 2>/dev/null; for c in $NX $NJ; do docker rm -f $c > /dev/null 2>&1; done' EXIT
mkdir -p "$RES"; chmod 700 "$RES"
XENV=""
budget() { local l=$(( DEADLINE - $(date +%s) - 60 )); [ $l -lt 45 ] && { echo 0; return; }; echo $(( $1 < l ? $1 : l )); }
left() { echo $(( DEADLINE - $(date +%s) )); }
# run CAP NAME WHICH(new|base|host) args...   (cwd /w for new, /w/$BASE for base: kernels/ is cwd-relative);
# XENV="K=V ..." is put in front of the xtx command
run() {
  local t=$(budget $1) name=$2 which=$3; shift 3
  [ $t = 0 ] && { log "skip $name (${CAP_MIN} min cap)"; return 0; }
  local cmd="cd /w && env $XENV ./target/release/xtx"; [ $which = base ] && cmd="cd /w/$BASE && env $XENV ./xtx"
  st $name; log "start $name${XENV:+ ($XENV)}"
  if [ $which = host ]; then timeout --kill-after=20 $t "$@" > $O/$name.txt 2>&1
  else timeout --kill-after=20 $t $DR sh -c "$cmd $*" > $O/$name.txt 2>&1; fi
  local rc=$?
  log "end $name rc=$rc"; { [ $rc = 124 ] || [ $rc = 137 ]; } && docker rm -f $NJ > /dev/null 2>&1
  st idle; return 0
}
# (the profiler writes its text summary next to the JSON: p_<name>.txt; the run's own output stays in <name>.txt)
cmp() { [ -s $O/p_$1.json ] && [ -s $O/p_$2.json ] && python3 tools/prof_compare.py $O/p_$1.json $O/p_$2.json --top 25 > $O/cmp_$3.txt 2>&1; return 0; }

# ---------------------------------------------------------------- calibration
run 120 calib new "prof-calib --out /w/$O/calib.json $CAL"
PCAL=""; [ -s $O/calib.json ] && PCAL="XTX_PROF_CALIB=/w/$O/calib.json" || log "no calib.json: profiles use the defaults"

# ---------------------------------------------------------------- profiles = round costs (decode step, nd 0..3, loop)
TOK="--tokens 760,6511,314,9338,369,12095,13,576,6511,314,15919,369"
RC="spec-check $M $BUD $LIM --ctx 4096 --mtp 3 --n 8 --bench $TOK"
V32="--draft-vocab $N --draft-vocab-file /w/$RANK"
XENV="$PCAL"
run 200 sc_base_32k base "$RC $V32 --profile /w/$O/p_sc_base_32k.json"
run 200 sc_new_32k new "$RC $V32 --profile /w/$O/p_sc_new_32k.json"
run 200 sc_base_full base "$RC --profile /w/$O/p_sc_base_full.json"
run 200 sc_new_full new "$RC --profile /w/$O/p_sc_new_full.json"
cmp sc_base_32k sc_new_32k base_new_32k; cmp sc_base_full sc_new_full base_new_full
XENV="$PCAL XTX_NT=1"
run 200 sc_nt_32k new "$RC $V32 --profile /w/$O/p_sc_nt_32k.json"
run 200 sc_nt_full new "$RC --profile /w/$O/p_sc_nt_full.json"
cmp sc_new_32k sc_nt_32k new_nt_32k; cmp sc_new_full sc_nt_full new_nt_full
XENV=""

# ---------------------------------------------------------------- Infinity Cache microbench (full GPU)
run 180 ic new "anom-bench --ic $IC"

# ---------------------------------------------------------------- identity
P=$(ls tools/m4_prompts/* | sed 's|^|/w/|' | paste -sd, -)
[ $TEST = 1 ] && P=$(ls tools/m4_prompts/* | grep -v p6_long | sed 's|^|/w/|' | paste -sd, -)
GEN="generate $M $BUD $LIM --ctx $GCTX --ub $UB --n 256 --ignore-eos --prompt-file $P"
run 240 gen_plain new "$GEN | grep -v '^generated text:'"
run 240 gen_mtp3 new "$GEN --mtp 3 $V32 | grep -v '^generated text:'"
run 240 gen_base_plain base "$GEN | grep -v '^generated text:'"
XENV="XTX_NT=1"; run 240 gen_nt_mtp3 new "$GEN --mtp 3 $V32 | grep -v '^generated text:'"; XENV=""

# ---------------------------------------------------------------- depth (MTP 3, 32k head) and plain TG
DEPTH="depth-bench $M $BUD $LIM --ctx $CTX --ub $UB --depths $DEPTHS --chunk $CH --gen 128 --reps 2 --warmup 1 -ctk f16 -ctv f16 $FILL --draft-variants $N --draft-vocab-file /w/$RANK --mtp 3"
TGB="depth-bench $M $BUD $LIM --ctx $CTX --ub $UB --depths $TGD --chunk $CH --gen 128 --reps 2 --warmup 1 -ctk f16 -ctv f16 $FILL"
run 420 depth_base base "$DEPTH"
run 420 depth_new new "$DEPTH"
run 240 tg_base base "$TGB"
run 240 tg_new new "$TGB"

# ---------------------------------------------------------------- replay: new, static 32k head, MTP 3
wait_health() { for i in $(seq 1 $2); do curl -fsS $1/health > /dev/null 2>&1 && return 0; [ "$(docker inspect -f {{.State.Running}} $NX 2>/dev/null)" = true ] || return 1; sleep 3; done; return 1; }
upx() {   # CFG extra-flags...
  local c=$1; shift
  docker rm -f $NX > /dev/null 2>&1
  st $c:load; log "start xtx serve $c ($*)"
  docker run -d --name $NX --user $(id -u):$(id -g) $GPU -p $PX:$PX -v $PWD:/w:ro -v $XTX_MODELS:/models:ro -w /w $XTX_IMAGE \
    ./target/release/xtx serve -m $M --spec-type draft-mtp --spec-draft-n-max 3 --alias qwen3.6-35b-a3b --host 0.0.0.0 --port $PX -ngl 99 -lm dio $SCTX \
    -fa on -np 1 -ctk f16 -ctv f16 --jinja --log-requests --draft-vocab $N --draft-vocab-file /w/$RANK --draft-adaptive off "$@" > /dev/null 2>&1
  if wait_health http://localhost:$PX 100; then st $c:idle; sleep 5; curl -fsS localhost:$PX/health > $O/health_$c.json 2>/dev/null; return 0; fi
  log "xtx serve $c NOT healthy"; return 1
}
down() { docker stop -t 30 $NX > /dev/null 2>&1; docker logs $NX > $O/server_$1.full.log 2>&1
  grep -E "VRAM|draft|mtp|error|request:" $O/server_$1.full.log > $O/server_$1.log; rm -f $O/server_$1.full.log
  docker rm -f $NX > /dev/null 2>&1; st idle; log "server $1 stopped"; }
if [ $TEST = 1 ] && [ ! -s "$REPLAY_SET" ]; then log "skip replay (no replay set)"
elif [ $(budget 300) = 0 ]; then log "skip replay (cap)"
elif upx N3; then
  for r in 1 2; do run 420 rp_even$r host python3 tools/opt6_replay.py --url http://localhost:$PX --set $REPLAY_SET --label anom-even$r --out $RES --parity even --eval $RLIM; done
  run 900 rp_all host python3 tools/opt6_replay.py --url http://localhost:$PX --set $REPLAY_SET --label anom-all --out $RES --parity all --eval $RLIM
  down N3
else down N3; fi

kill $SAMPLER 2>/dev/null; st done
log "steps done ($(( ($(date +%s) - T0) / 60 )) min)"

# ---------------------------------------------------------------- summary
python3 - $O > $O/summary.md <<'PYEOF'
import re, sys, os, json, glob, statistics as stt
O = sys.argv[1]
rd = lambda n: open(f'{O}/{n}.txt', errors='replace').read() if os.path.exists(f'{O}/{n}.txt') else ''
print(f'# Anomaly window: HEAD vs BASE_REV, + XTX_NT=1 experiment ({os.path.basename(O)})\n')
print('```'); print(open(f'{O}/steps.log').read().splitlines()[0]); print('```\n')
tel = {}
if os.path.exists(f'{O}/telemetry.tsv'):
    for l in open(f'{O}/telemetry.tsv'):
        p = l.rstrip('\n').split('\t')
        if len(p) < 7 or p[1] in ('idle', 'none', 'done'): continue
        tel.setdefault(p[1].split(':')[0], []).append((int(p[2]), int(p[3]), int(p[4]), int(p[6] or 0)))
def clk(n):
    v = [x for x in tel.get(n, []) if x[3] > 50]
    return f'{stt.mean(x[1] for x in v):.0f} MHz / {stt.mean(x[2] for x in v):.0f} W' if v else '-'
print('## Round cost (spec-check --bench, profiled run, unprofiled graph ms per call; loop = launch + readback)\n')
cols = ['step'] + [f'nd {k}' for k in range(4)] + ['loop rd3', 'loop step']
print('| run | ' + ' | '.join(cols) + ' | bit-identical | sclk / power |'); print('|---' * (len(cols) + 3) + '|')
rows = {}
for n in ['sc_base_full', 'sc_new_full', 'sc_nt_full', 'sc_base_32k', 'sc_new_32k', 'sc_nt_32k']:
    t = rd(n)
    if not t: continue
    s = re.search(r'bench: decode step ([\d.]+) ms', t); r = dict(re.findall(r'round with (\d) drafts \(B=\d\) ([\d.]+) ms', t))
    lr = re.search(r'loop round with \d drafts \+ readback ([\d.]+)', t); ls = re.search(r'loop decode step \+ readback ([\d.]+)', t)
    bi = re.findall(r'logit rows not bit-identical: (\d+)', t)
    v = [s[1] if s else '-'] + [r.get(str(k), '-') for k in range(4)] + [lr[1] if lr else '-', ls[1] if ls else '-']
    rows[n] = v
    print(f'| {n} | ' + ' | '.join(v) + f' | {",".join(bi) or "-"} | {clk(n)} |')
def f(x):
    try: return float(x)
    except Exception: return None
def ratio(a, b, i):
    x, y = f(rows.get(a, ['-'] * 7)[i]), f(rows.get(b, ['-'] * 7)[i])
    return f'{x / y:.3f}' if x and y else '-'
print('\nratios (< 1 = faster):')
for a, b, lab in (('sc_new_full', 'sc_base_full', 'new/base full'), ('sc_new_32k', 'sc_base_32k', 'new/base 32k'),
                  ('sc_nt_full', 'sc_new_full', 'NT/new full'), ('sc_nt_32k', 'sc_new_32k', 'NT/new 32k')):
    print(f'- {lab}: ' + ', '.join(f'{c} {ratio(a, b, i)}' for i, c in enumerate(cols)))
for c in ('base_new_32k', 'base_new_full', 'new_nt_32k', 'new_nt_full'):
    t = rd(f'cmp_{c}')
    if not t: continue
    L = t.splitlines(); i = next((k for k, l in enumerate(L) if l.startswith('-- segments')), 0)
    print(f'\n### prof_compare {c} (segments + first kernel deltas; full: cmp_{c}.txt)\n'); print('```'); print('\n'.join(L[i:i + 70])); print('```')
print('\n## Infinity Cache microbench (anom-bench --ic, full GPU)\n'); print('```'); print(rd('ic').strip() or '-'); print('```')
def depth_table(runs, title, mtp):
    print(f'\n## {title}\n')
    print('| run | variant | depth | TG | acc % | round ms | sclk / power |' if mtp else '| run | depth | TG tok/s | PP tok/s | sclk / power |')
    print('|---|---|---|---|---|---|---|' if mtp else '|---|---|---|---|---|')
    res = {}
    for r in runs:
        t = rd(r)
        if mtp:
            for m in re.finditer(r'RESULT depth (\d+)(?: \[(\w+)\])?: PP (\d+)[^\n]*?TG ([\d.]+) tok/s \(min ([\d.]+) max ([\d.]+)\), acceptance ([\d.]+)%(?:[^\n]*?round ([\d.]+) ms)?', t):
                d, v = int(m[1]), m[2] or 'single'; res[(r, v, d)] = float(m[4])
                print(f'| {r} | {v} | {d} | {m[4]} [{m[5]}-{m[6]}] | {m[7]} | {m[8] or "-"} | {clk(r)} |')
        else:
            for m in re.finditer(r'RESULT depth (\d+): PP (\d+)[^\n]*?TG ([\d.]+) tok/s \(min ([\d.]+) max ([\d.]+)\)', t):
                d = int(m[1]); res[(r, 'plain', d)] = float(m[3])
                print(f'| {r} | {d} | {m[3]} [{m[4]}-{m[5]}] | {m[2]} | {clk(r)} |')
    return res
res = depth_table(['depth_base', 'depth_new'], 'depth-bench MTP 3, 32k head (TG tok/s median [min-max], acceptance, ms/round)', True)
print('\n' + ', '.join(f'depth {k[2]} [{k[1]}]: new/base {res[("depth_new",) + k[1:]] / v:.3f}' for k, v in sorted(res.items()) if k[0] == 'depth_base' and ('depth_new',) + k[1:] in res))
def reps(r): return [(m[1], m[2], m[3], m[4], m[5]) for m in re.finditer(r'd=(\d+) rep (\d+)(?: \[(\w+)\])?[^\n]*?draft acceptance ([\d.]+)%[^\n]*?(\d+) rounds', rd(r))]
print(f'\nper-rep acceptance + round count identical new vs base: {reps("depth_new") == reps("depth_base") and len(reps("depth_base")) > 0} ({len(reps("depth_base"))} reps)')
tg = depth_table(['tg_base', 'tg_new'], 'Plain decode (no MTP) TG', False)
print('\n' + ', '.join(f'depth {d}: new/base {tg[("tg_new", "plain", d)] / tg[("tg_base", "plain", d)]:.3f}' for d in sorted({k[2] for k in tg}) if ("tg_new", "plain", d) in tg and ("tg_base", "plain", d) in tg))
print('\n## Replay, new, static 32k head, MTP 3 (opt6_replay.py --eval)\n')
print('| run | turns (err) | TG tok/s | PP tok/s | draft acc % | gen tokens | made_call | name_match | args_exact | args_sim | sclk / power |'); print('|---' * 11 + '|')
for r in ('rp_even1', 'rp_even2', 'rp_all'):
    t = rd(r)
    if not t: continue
    try: s = json.loads([l for l in t.splitlines() if l.startswith('{')][-1])
    except Exception: print(f'| {r} | FAIL |||||||||'); continue
    q = s.get('quality', {}); g = lambda k: f'{100 * q[k][0]:.1f}%' if q.get(k) and q[k][0] is not None else '-'
    n1 = lambda x, k=1: '-' if x is None else f'{x:.{k}f}'
    print(f"| {r} | {s['turns']} ({s['errors']}) | {n1(s['tg_tps'])} | {n1(s['pp_tps'], 0)} | {100 * (s['draft_acc'] or 0):.1f} | {s['gen_tokens']} | {g('made_call')} | {g('name_match')} | {g('args_exact')} | {q.get('args_sim_mean') or 0:.3f} | {clk(r)} |")
print('\n## Identity and VRAM\n')
g = lambda n: [l for l in rd(n).splitlines() if l.startswith('generated ids:')]
pa, pb, pc, pn = g('gen_plain'), g('gen_mtp3'), g('gen_base_plain'), g('gen_nt_mtp3')
for lab, x, y in (('new plain vs new MTP 3 (32k head)', pa, pb), ('new plain vs base plain', pa, pc), ('new MTP 3 vs new MTP 3 + XTX_NT=1', pb, pn)):
    print(f'- {lab}: {sum(i == j for i, j in zip(x, y))}/{len(x)} identical' + ('' if len(x) == len(y) and x else ' COUNT MISMATCH / missing'))
for n in ('sc_base_full', 'sc_new_full', 'sc_nt_full', 'sc_base_32k', 'sc_new_32k', 'sc_nt_32k'):
    t = rd(n); m = re.search(r'tokens identical: (\w+); logit rows not bit-identical: (\d+)', t)
    if m: print(f'- {n}: profiled spec-check tokens identical {m[1]}, differing logit rows {m[2]}')
peak = {k: max(x[0] for x in v) for k, v in tel.items()}
print('- VRAM peak MiB per step (device, all processes): ' + ', '.join(f'{k} {v}' for k, v in sorted(peak.items())))
for r in ('depth_base', 'depth_new', 'tg_base', 'tg_new'):
    v = re.search(r'peak during bench (\d+) MB.*xtx share ~(\d+) MB', rd(r))
    if v: print(f'- {r}: peak {v[1]} MB (xtx {v[2]} MB)')
try: h = json.load(open(f'{O}/health_N3.json'))['xtx']; print(f'- serve N3: after load {h.get("vram_after_load_mb")} MB (xtx {h.get("xtx_vram_after_load_mb")})')
except Exception: pass
fails = [l.split('] ', 1)[1].strip() for l in open(f'{O}/steps.log') if re.search(r'rc=(?!0\b)\d+|FAILED|NOT healthy|skip ', l)]
print('\nSteps with a non-zero rc / skipped: ' + ('; '.join(fails) if fails else 'none'))
PYEOF
log "done in $(( ($(date +%s) - T0) / 60 )) min; summary $O/summary.md"
cat $O/summary.md

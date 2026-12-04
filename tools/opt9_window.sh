#!/usr/bin/env bash
# Opt 9 full-GPU window (<= 35 min hard cap): fdx decode attention (9a), swiglu in the gate/up launch (9b), experimental
# Infinity Cache prefetch (9c, XTX_PREFETCH, default off) - HEAD vs BASE_REV (default HEAD~1; the development-history base was ea1d3df).
# Needs the GPU free of other workloads: this script never stops other containers (own containers: xtx-opt9-serve, xtx-opt9-job)
# and aborts if more than XTX_MAX_USED_MB (default 3072)
# of VRAM is in use at start. Every step is fail-fast on its own (timeout, rc logged) and the window goes on with the next.
# Steps (base = BASE_REV built by tools/build_rev.sh into out/opt/base9, new = working tree; 32k = static top-32768 head
# from RANK: a draft ranking file (u32 ids) under the
# repository (e.g. exported from a learned state into out/), never committed). Every timed xtx run warms up first
# (spec-check --bench: >= 300 ms of calls before each timed graph; depth-bench: 1 warm-up rep); sclk / power per step.
#   rcost  spec-check --bench --mtp 3 (graphs; decode step, rounds nd 0..3, loop with readback), full model:
#          base full / 32k, new full / 32k, same-binary A/B on 32k: XTX_DEC_ATTN=fdw (9a off), XTX_OPT9_OFF=act (9b off),
#          XTX_PREFETCH=16 / 32 (9c on; also full), new 32k again (order drift)
#   depth  depth-bench MTP 3, f16 KV, ctx 131072, depths 0 / 32768 / 126976, chunk 2048, gen 128, 3 reps + 1 warm-up,
#          real text (the first CORPUS file, by path), --draft-variants 0,32768: base, new
#   tg     depth-bench WITHOUT MTP (plain decode graph), depths 0 / 32768, same protocol: base, new
#   ident  generate plain (base, new) and new MTP 3 with the 32k head, 20 m4 prompts x 256 tokens: ids identical k/20
#   replay xtx serve with the reference command line, static 32k head (--draft-adaptive off), MTP 3 (policy off), cold
#          start, tools/opt6_replay.py --parity even --eval x2: B3 = base, N3 = new
#   extra  (only if the cap allows) depth-bench MTP 3 new + XTX_PREFETCH=16; rocprofv3 kernel trace of the new 32k
#          bench (tools/opt8_trace.py: busy vs T, top kernels per graph)
#   vram   tools/gpu_sampler.sh (all processes) per step
# Output: out/opt9/window-<date>/ (summary.md, steps.log, telemetry.tsv, per-step logs); replay JSON (per-request
# timings only) under $O/replay/.
# XTX_WINDOW_TEST=1: plumbing test next to other GPU workloads on a 1-layer partial model (<= 1.2 GiB; numbers meaningless).
# Env (tools/env.sh): CORPUS, REPLAY_SET, RANK, XTX_IMAGE, XTX_MODELS, XTX_MODEL.
# Usage: tools/opt9_window.sh [BASE_REV]
set -uo pipefail
cd "$(dirname "$0")/.."
BASE_REV=${1:-${BASE_REV:-HEAD~1}}
. tools/env.sh
M=$XTX_MODEL
need_corpus; need_replay
RANK=${RANK:-}
TEST=${XTX_WINDOW_TEST:-0}
STAMP=$(date +%Y%m%d-%H%M)
O=out/opt9/window-$STAMP; [ $TEST = 1 ] && O=$O-test
mkdir -p $O; chmod 700 out/opt9 $O
RES=$O/replay; [ $TEST = 1 ] && RES=$O/results
CAP_MIN=${CAP_MIN:-35}; T0=$(date +%s); DEADLINE=$((T0 + CAP_MIN * 60))
NX=xtx-opt9-serve; NJ=xtx-opt9-job; PX=18093; BASE=out/opt/base9
GPU="$XTX_GPU"
DR="docker run --rm --name $NJ --user $(id -u):$(id -g) $GPU -v $PWD:/w -v $XTX_MODELS:/models:ro $CORPUS_VOLS $REPLAY_VOL $XTX_IMAGE"
N=32768; DEPTHS=0,32768,126976; TGD=0,32768; CTX=131072; GCTX=16384; LIM=""; UB=2048; CH=2048; BUD="--budget-mb 23000"
RLIM=""; SCTX="-c 131072 -ub 2048 -b 2048"
if [ $TEST = 1 ]; then
  N=4096; DEPTHS=0,256; TGD=0,256; CTX=1024; GCTX=1024; LIM="--layers 3 --vocab-limit 16384"; UB=64; CH=256; BUD="--budget-mb 1228"
  RLIM="--limit 4"; SCTX="--layers 3 --vocab-limit 16384 -c 32768 -ub 128 --budget-mb 1228 --cache-ram 200"
fi
log() { echo "[$(date +%T)] $*" | tee -a $O/steps.log; }
st() { echo "$1" > $O/.step; }
used=$(( $(cat /sys/class/drm/card*/device/mem_info_vram_used | head -1) / 1048576 ))
if [ $TEST != 1 ] && [ $used -gt ${XTX_MAX_USED_MB:-3072} ]; then
  echo "opt9_window: $used MiB of VRAM in use - another GPU workload running? (stop it first; this script never does)"; exit 2; fi
[ -s "$RANK" ] || { echo "opt9_window: no ranking file $RANK"; exit 1; }
for c in $NX $NJ; do docker rm -f $c > /dev/null 2>&1; done
log "opt9 window: new = working tree $(git rev-parse --short HEAD)$(git diff --quiet HEAD -- src kernels || echo '+dirty'), base = $BASE_REV; vram used at start $used MiB; cap $CAP_MIN min; rank $RANK"
./build.sh > $O/build_new.txt 2>&1 || { log "build of the working tree FAILED (see $O/build_new.txt)"; exit 1; }
tools/build_rev.sh "$BASE_REV" $BASE > $O/build_base.txt 2>&1 || { log "build of $BASE_REV FAILED (see $O/build_base.txt)"; exit 1; }
log "base binary: $(cat $BASE/REV)"
st idle
tools/gpu_sampler.sh $O/telemetry.tsv $O/.step & SAMPLER=$!
trap 'kill $SAMPLER 2>/dev/null; for c in $NX $NJ; do docker rm -f $c > /dev/null 2>&1; done' EXIT
mkdir -p "$RES"; chmod 700 "$RES"
# run CAP NAME WHICH(new|base|host|raw) args...   (cwd /w for new, /w/$BASE for base: kernels/ is cwd-relative);
# XENV="K=V ..." is put in front of the xtx command; raw = args are the whole command in /w
XENV=""
budget() { local l=$(( DEADLINE - $(date +%s) - 120 )); [ $l -lt 60 ] && { echo 0; return; }; echo $(( $1 < l ? $1 : l )); }
run() {
  local t=$(budget $1) name=$2 which=$3; shift 3
  [ $t = 0 ] && { log "skip $name (${CAP_MIN} min cap)"; return 0; }
  local cmd="cd /w && env $XENV ./target/release/xtx"; [ $which = base ] && cmd="cd /w/$BASE && env $XENV ./xtx"
  [ $which = raw ] && cmd="cd /w && env $XENV"
  st $name; log "start $name${XENV:+ ($XENV)}"
  if [ $which = host ]; then timeout --kill-after=20 $t "$@" > $O/$name.txt 2>&1
  else timeout --kill-after=20 $t $DR sh -c "$cmd $*" > $O/$name.txt 2>&1; fi
  local rc=$?
  log "end $name rc=$rc"; { [ $rc = 124 ] || [ $rc = 137 ]; } && docker rm -f $NJ > /dev/null 2>&1
  st idle; return 0
}
left() { echo $(( DEADLINE - $(date +%s) )); }

# ---------------------------------------------------------------- round costs (graphs), same-binary A/B
TOK="--tokens 760,6511,314,9338,369,12095,13,576,6511,314,15919,369"
RC="spec-check $M $BUD $LIM --ctx 4096 --mtp 3 --n 8 --bench $TOK"
V32="--draft-vocab $N --draft-vocab-file /w/$RANK"
run 240 rc_base_full base "$RC"
run 240 rc_base_32k base "$RC $V32"
run 240 rc_new_full new "$RC"
run 240 rc_new_32k new "$RC $V32"
XENV="XTX_DEC_ATTN=fdw"; run 240 rc_fdw_32k new "$RC $V32"
XENV="XTX_OPT9_OFF=act"; run 240 rc_noact_32k new "$RC $V32"
XENV="XTX_PREFETCH=16"; run 240 rc_pf16_32k new "$RC $V32"; run 240 rc_pf16_full new "$RC"
XENV="XTX_PREFETCH=32"; run 240 rc_pf32_32k new "$RC $V32"
XENV=""; run 240 rc_new_32k_2 new "$RC $V32"

# ---------------------------------------------------------------- depth (MTP 3) and plain TG
DEPTH="depth-bench $M $BUD $LIM --ctx $CTX --ub $UB --depths $DEPTHS --chunk $CH --gen 128 --reps 3 --warmup 1 -ctk f16 -ctv f16 --filler-text $FILLER1 --draft-variants 0,$N --draft-vocab-file /w/$RANK --mtp 3"
TGB="depth-bench $M $BUD $LIM --ctx $CTX --ub $UB --depths $TGD --chunk $CH --gen 128 --reps 3 --warmup 1 -ctk f16 -ctv f16 --filler-text $FILLER1"
run 600 depth_base base "$DEPTH"
run 600 depth_new new "$DEPTH"
run 400 tg_base base "$TGB"
run 400 tg_new new "$TGB"

# ---------------------------------------------------------------- identity
P=$(ls tools/m4_prompts/* | sed 's|^|/w/|' | paste -sd, -)
[ $TEST = 1 ] && P=$(ls tools/m4_prompts/* | grep -v p6_long | sed 's|^|/w/|' | paste -sd, -)
GEN="generate $M $BUD $LIM --ctx $GCTX --ub $UB --n 256 --ignore-eos --prompt-file $P"
run 300 gen_plain new "$GEN | grep -v '^generated text:'"
run 300 gen_mtp3 new "$GEN --mtp 3 $V32 | grep -v '^generated text:'"
run 300 gen_base_plain base "$GEN | grep -v '^generated text:'"

# ---------------------------------------------------------------- replay (even half), static 32k head, MTP 3
wait_health() { for i in $(seq 1 $2); do curl -fsS $1/health > /dev/null 2>&1 && return 0; sleep 3; done; return 1; }
upx() {   # CFG WHICH extra-flags...
  local c=$1 which=$2; shift 2
  docker rm -f $NX > /dev/null 2>&1
  local w=/w bin=./target/release/xtx; [ $which = base ] && { w=/w/$BASE; bin=./xtx; }
  st $c:load; log "start xtx serve $c ($which $*)"
  docker run -d --name $NX --user $(id -u):$(id -g) $GPU -p $PX:$PX -v $PWD:/w:ro -v $XTX_MODELS:/models:ro -w $w $XTX_IMAGE \
    $bin serve -m $M --spec-type draft-mtp --spec-draft-n-max 3 --alias qwen3.6-35b-a3b --host 0.0.0.0 --port $PX -ngl 99 -lm dio $SCTX \
    -fa on -np 1 -ctk f16 -ctv f16 --jinja --log-requests --draft-vocab $N --draft-vocab-file /w/$RANK --draft-adaptive off "$@" > $O/serve_$c.container.txt 2>&1
  if wait_health http://localhost:$PX 200; then st $c:idle; sleep 10; curl -fsS localhost:$PX/health > $O/health_$c.json 2>/dev/null; return 0; fi
  log "xtx serve $c NOT healthy"; return 1
}
down() { docker stop -t 30 $NX > /dev/null 2>&1; docker logs $NX > $O/server_$1.full.log 2>&1
  grep -E "VRAM|draft|mtp|error|request:" $O/server_$1.full.log > $O/server_$1.log; rm -f $O/server_$1.full.log
  docker rm -f $NX > /dev/null 2>&1; st idle; log "server $1 stopped"; }
replay() {   # CFG WHICH flags...
  local c=$1; [ $(budget 420) = 0 ] && { log "skip replay $c (cap)"; return 0; }
  if upx "$@"; then
    for r in 1 2; do run 600 rp_${c}_even$r host python3 tools/opt6_replay.py --url http://localhost:$PX --set $REPLAY_SET --label opt9-$c-even$r --out $RES --parity even --eval $RLIM; done
  fi
  down $c
}
replay B3 base
replay N3 new

# ---------------------------------------------------------------- extras (only with time left)
if [ $(left) -gt 330 ]; then XENV="XTX_PREFETCH=16"; run 240 depth_newp new "$DEPTH"; XENV=""; else log "skip depth_newp (cap)"; fi
if [ $(left) -gt 300 ]; then
  run 120 prof_ref new "$RC $V32"
  run 180 prof raw "rocprofv3 --kernel-trace --output-format csv -d /w/$O/prof -o trace -- ./target/release/xtx $RC $V32"
  python3 tools/opt8_trace.py $O/prof $O/prof_ref.txt --top 15 > $O/prof_summary.txt 2>&1 || log "trace summary FAILED"
  rm -rf $O/prof
else log "skip prof (cap)"; fi

kill $SAMPLER 2>/dev/null; st done

# ---------------------------------------------------------------- summary
python3 - $O > $O/summary.md <<'PYEOF'
import re, sys, os, json, glob, statistics as stt
O = sys.argv[1]
rd = lambda n: open(f'{O}/{n}.txt', errors='replace').read() if os.path.exists(f'{O}/{n}.txt') else ''
print(f'# Opt 9 window: fdx attention, swiglu in gate/up, IC prefetch A/B ({os.path.basename(O)})\n')
print('```'); print(open(f'{O}/steps.log').read().splitlines()[0]); print('```\n')
tel = {}
if os.path.exists(f'{O}/telemetry.tsv'):
    for l in open(f'{O}/telemetry.tsv'):
        p = l.rstrip('\n').split('\t')
        if len(p) < 7 or p[1] in ('idle', 'none', 'done'): continue
        tel.setdefault(p[1].split(':')[0], []).append((int(p[2]), int(p[3]), int(p[4]), int(p[6] or 0)))
def clk(n):
    v = [x for x in tel.get(n, []) if x[3] > 50]
    return f'{stt.mean(x[1] for x in v):.0f} MHz / {stt.mean(x[2] for x in v):.0f} W ({len(v)} samples)' if v else '-'
print('## Round cost (spec-check --bench, graphs, ms per call; loop = launch + blocking result readback, wall)\n')
cols = ['step'] + [f'nd {k}' for k in range(4)] + ['loop rd3', 'loop step']
print('| run | env | ' + ' | '.join(cols) + ' | launches step/rd3 | sclk / power |'); print('|---' * (len(cols) + 4) + '|')
rows = {}
env = {'rc_fdw_32k': 'XTX_DEC_ATTN=fdw', 'rc_noact_32k': 'XTX_OPT9_OFF=act', 'rc_pf16_32k': 'XTX_PREFETCH=16', 'rc_pf16_full': 'XTX_PREFETCH=16', 'rc_pf32_32k': 'XTX_PREFETCH=32'}
names = ['rc_base_full', 'rc_base_32k', 'rc_new_full', 'rc_new_32k', 'rc_fdw_32k', 'rc_noact_32k', 'rc_pf16_32k', 'rc_pf16_full', 'rc_pf32_32k', 'rc_new_32k_2']
for n in names:
    t = rd(n)
    if not t: continue
    s = re.search(r'bench: decode step ([\d.]+) ms', t); r = dict(re.findall(r'round with (\d) drafts \(B=\d\) ([\d.]+) ms', t))
    lr = re.search(r'loop round with \d drafts \+ readback ([\d.]+)', t); ls = re.search(r'loop decode step \+ readback ([\d.]+)', t)
    ln = re.search(r'captured decode step graph: (\d+)', t); lr3 = re.search(r'round graph: 3 drafts, (\d+) kernel', t)
    v = [s[1] if s else '-'] + [r.get(str(k), '-') for k in range(4)] + [lr[1] if lr else '-', ls[1] if ls else '-']
    rows[n] = v
    print(f'| {n} | {env.get(n, "")} | ' + ' | '.join(v) + f' | {ln[1] if ln else "-"}/{lr3[1] if lr3 else "-"} | {clk(n)} |')
def f(x):
    try: return float(x)
    except Exception: return None
def ratio(a, b, i):
    x, y = f(rows.get(a, ['-'] * 7)[i]), f(rows.get(b, ['-'] * 7)[i])
    return f'{x / y:.3f}' if x and y else '-'
print('\nratios (< 1 = faster):')
for a, b, lab in (('rc_new_full', 'rc_base_full', 'new/base full'), ('rc_new_32k', 'rc_base_32k', 'new/base 32k'),
                  ('rc_new_32k', 'rc_fdw_32k', 'fdx/fdw (9a, same binary)'), ('rc_new_32k', 'rc_noact_32k', 'act fused/launch (9b, same binary)'),
                  ('rc_pf16_32k', 'rc_new_32k', 'prefetch 16/off (9c) 32k'), ('rc_pf16_full', 'rc_new_full', 'prefetch 16/off (9c) full'),
                  ('rc_pf32_32k', 'rc_new_32k', 'prefetch 32/off (9c) 32k'), ('rc_new_32k_2', 'rc_new_32k', 'new 32k repeat/first (drift)')):
    print(f'- {lab}: ' + ', '.join(f'{c} {ratio(a, b, i)}' for i, c in enumerate(cols)))
def depth_table(runs, title, mtp):
    print(f'\n## {title}\n')
    print('| run | variant | depth | TG | acc % | round ms | sclk / power |' if mtp else '| run | depth | TG tok/s | PP tok/s | sclk / power |')
    print('|---|---|---|---|---|---|---|' if mtp else '|---|---|---|---|---|')
    res = {}
    for r in runs:
        t = rd(r)
        if mtp:
            for m in re.finditer(r'RESULT depth (\d+) \[(\w+)\]: PP (\d+).*?TG ([\d.]+) tok/s \(min ([\d.]+) max ([\d.]+)\), acceptance ([\d.]+)%.*?round ([\d.]+) ms', t):
                d, v = int(m[1]), m[2]; res[(r, v, d)] = float(m[4])
                print(f'| {r} | {v} | {d} | {m[4]} [{m[5]}-{m[6]}] | {m[7]} | {m[8]} | {clk(r)} |')
        else:
            for m in re.finditer(r'RESULT depth (\d+): PP (\d+).*?TG ([\d.]+) tok/s \(min ([\d.]+) max ([\d.]+)\)', t):
                d = int(m[1]); res[(r, 'plain', d)] = float(m[3])
                print(f'| {r} | {d} | {m[3]} [{m[4]}-{m[5]}] | {m[2]} | {clk(r)} |')
    return res
res = depth_table(['depth_base', 'depth_new', 'depth_newp'], 'depth-bench MTP 3 (TG tok/s median [min-max], acceptance, ms/round)', True)
print('\n| depth | variant | new/base | new+prefetch16/base |'); print('|---|---|---|---|')
for d in sorted({k[2] for k in res}):
    for v in sorted({k[1] for k in res}):
        b = res.get(('depth_base', v, d)); g = lambda r: f'{res[(r, v, d)] / b:.3f}' if b and (r, v, d) in res else '-'
        print(f'| {d} | {v} | {g("depth_new")} | {g("depth_newp")} |')
def reps(r): return [(m[1], m[2], m[3], m[4]) for m in re.finditer(r'd=(\d+) rep (\d+) \[(\w+)\].*?draft acceptance ([\d.]+)%', rd(r))]
print(f'\nper-rep acceptance identical new vs base: {reps("depth_new") == reps("depth_base") and len(reps("depth_base")) > 0} ({len(reps("depth_base"))} reps); '
      'text identical across variants: ' + ', '.join(f'{r}: ' + ','.join(re.findall(r'text identical to \[full\]: (\d+/\d+)', rd(r))) for r in ('depth_base', 'depth_new', 'depth_newp')))
tg = depth_table(['tg_base', 'tg_new'], 'Plain decode (no MTP) TG, depth-bench graph', False)
print('\n' + ', '.join(f'depth {d}: new/base {tg[("tg_new", "plain", d)] / tg[("tg_base", "plain", d)]:.3f}' for d in sorted({k[2] for k in tg}) if ("tg_new", "plain", d) in tg and ("tg_base", "plain", d) in tg))
print('\n## Agent replay, even half, static 32k head, MTP 3 (opt6_replay.py)\n')
print('| config | run | turns (err) | TG tok/s | PP tok/s | draft acc % | gen tokens | made_call | name_match | args_exact | args_sim |'); print('|---|---|---|---|---|---|---|---|---|---|---|')
tgs = {}
for c in ('B3', 'N3'):
    for r in (1, 2):
        fl = glob.glob(f'{O}/rp_{c}_even{r}.txt')
        if not fl: continue
        try: s = json.loads([l for l in open(fl[0]) if l.startswith('{')][-1])
        except Exception: print(f'| {c} | {r} | FAIL | | | | | | | | |'); continue
        q = s.get('quality', {}); g = lambda k: f'{100 * q[k][0]:.1f}%' if q.get(k) and q[k][0] is not None else '-'
        tgs.setdefault(c, []).append(s['tg_tps'])
        print(f"| {c} | {r} | {s['turns']} ({s['errors']}) | {s['tg_tps']:.1f} | {s['pp_tps']:.0f} | {100 * (s['draft_acc'] or 0):.1f} | {s['gen_tokens']} | {g('made_call')} | {g('name_match')} | {g('args_exact')} | {q.get('args_sim_mean') or 0:.3f} |")
if 'B3' in tgs: print('\nTG vs B3 (mean of runs): ' + ', '.join(f'{c} x{stt.mean(v) / stt.mean(tgs["B3"]):.3f}' for c, v in tgs.items()))
print(f'clocks: B3 {clk("rp_B3_even1")}, N3 {clk("rp_N3_even1")}')
print('\n## Identity and VRAM\n')
g = lambda n: [l for l in rd(n).splitlines() if l.startswith('generated ids:')]
pa, pb, pc = g('gen_plain'), g('gen_mtp3'), g('gen_base_plain')
print(f'- new plain vs new MTP 3 (32k head), m4 prompts x 256: {sum(x == y for x, y in zip(pa, pb))}/{len(pa)} identical' + ('' if len(pa) == len(pb) else ' COUNT MISMATCH'))
print(f'- new plain vs base plain: {sum(x == y for x, y in zip(pa, pc))}/{len(pa)} identical' + ('' if len(pa) == len(pc) else ' COUNT MISMATCH'))
peak = {k: max(x[0] for x in v) for k, v in tel.items()}
print('- VRAM peak MiB per step (device, all processes): ' + ', '.join(f'{k} {v}' for k, v in sorted(peak.items())))
for r in ('depth_base', 'depth_new', 'depth_newp', 'tg_base', 'tg_new'):
    v = re.search(r'peak during bench (\d+) MB.*xtx share ~(\d+) MB', rd(r))
    if v: print(f'- {r}: peak {v[1]} MB (xtx {v[2]} MB)')
for c in ('B3', 'N3'):
    try: h = json.load(open(f'{O}/health_{c}.json'))['xtx']; print(f'- serve {c}: after load {h.get("vram_after_load_mb")} MB (xtx {h.get("xtx_vram_after_load_mb")})')
    except Exception: pass
if os.path.exists(f'{O}/prof_summary.txt'):
    print(f'\n## Kernel trace (rocprofv3, new, 32k head; clocks profiled {clk("prof")}, unprofiled {clk("prof_ref")})\n')
    print('```'); print(open(f'{O}/prof_summary.txt').read().strip()); print('```')
fails = [l.split('] ', 1)[1].strip() for l in open(f'{O}/steps.log') if re.search(r'rc=(?!0\b)\d+|FAILED|NOT healthy|skip ', l)]
print('\nSteps with a non-zero rc / skipped: ' + ('; '.join(fails) if fails else 'none'))
PYEOF
log "done in $(( ($(date +%s) - T0) / 60 )) min; summary $O/summary.md"
cat $O/summary.md

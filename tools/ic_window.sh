#!/usr/bin/env bash
# Infinity Cache study window (<= 30 min of GPU steps, full model, idle GPU): IC characterisation microbench, profiled
# round costs base vs each XTX_IC candidate, depth-bench MTP 3, plain TG, held-out replay, identity, VRAM.
# Needs the GPU free of other workloads: this script never stops other containers (own containers: xtx-ic-serve, xtx-ic-job)
# and aborts if more than XTX_MAX_USED_MB (default 3072) MiB
# of VRAM is in use at start. Every step is fail-fast on its own (timeout, rc logged) and the window goes on.
# Builds are NOT in the 30 min (build.sh recompiles every kernel, ~8 min): XTX_BUILD_ONLY=1 tools/ic_window.sh builds the
# working tree + BASE_REV (out/opt/base_ic) and exits; then run the window with XTX_SKIP_BUILD=1.
# Candidates: CANDS="NAME=XTX_IC ..." (same binary, env only; see DESIGN.md "Infinity Cache study"), BEST = the one used
# for depth / TG / replay / identity (default the first of CANDS). Steps, in priority order (the cap skips the tail):
#   calib  xtx prof-calib
#   icb    xtx ic-bench (lat, bw, cap, cyc, raw, wr, l2, post, alloc + NT, pol) on the idle GPU
#   prof   spec-check --bench --mtp 3 --profile (decode step, rounds nd 0..3, loop; the correctness loop runs profiled
#          and must stay bit-identical) x 32k head (RANK) / full head: base (BASE_REV binary), off (new binary with
#          XTX_IC=none = the base cache policy), each candidate (the first = the new default, IC_DEFAULT in src/model.rs);
#          tools/prof_compare.py base vs each; tools/ic_reuse.py reuse map of base and BEST
#   depth  depth-bench MTP 3 (32k head), f16 KV, ctx 131072, depths 0 / 32768 / 126976: base, BEST
#   tg     depth-bench without MTP at depths 0 / 32768: base, BEST
#   ident  generate (m4 prompts x 256, MTP 3 32k head): off plain, BEST plain, BEST MTP 3, base plain
#   replay xtx serve (reference command line, static 32k head, MTP 3), tools/opt6_replay.py --eval, even half x1: base, BEST
#   vram   tools/gpu_sampler.sh per step
# Output: out/ic/window-<date>/ (summary.md, steps.log, telemetry.tsv, per-step logs, profiles); replay JSON (per-request timings
# only) under $O/replay/.
# XTX_WINDOW_TEST=1: plumbing test on a 1-layer partial model (numbers meaningless).
# BASE_REV default HEAD~1 (the development-history base was 302c8e7, the anomaly fixes).
# Env (tools/env.sh): CORPUS, REPLAY_SET, RANK (required), XTX_IMAGE, XTX_MODELS, XTX_MODEL.
# Usage: tools/ic_window.sh [BASE_REV]   (env: BASE_REV, RANK, CANDS, BEST, CAP_MIN)
set -uo pipefail
cd "$(dirname "$0")/.."
BASE_REV=${1:-${BASE_REV:-HEAD~1}}
. tools/env.sh
M=$XTX_MODEL
need_corpus; [ "${XTX_WINDOW_TEST:-0}" = 1 ] || need_replay
RANK=${RANK:-}
CANDS=${CANDS:-"ic=w,router,ab,state,replay ich=w,head,router,ab,state,replay icrc=w,router,ab,state"}
BEST=${BEST:-${CANDS%% *}}; BEST_N=${BEST%%=*}; BEST_IC=${BEST#*=}
TEST=${XTX_WINDOW_TEST:-0}
STAMP=$(date +%Y%m%d-%H%M)
BASE=out/opt/base_ic
if [ "${XTX_BUILD_ONLY:-0}" = 1 ]; then
  ./build.sh > /dev/null 2>&1 && tools/build_rev.sh "$BASE_REV" $BASE && echo "ic_window: builds done"; exit $?; fi
O=out/ic/window-$STAMP; [ $TEST = 1 ] && O=$O-test
mkdir -p $O; chmod 700 out/ic $O
RES=$O/replay; [ $TEST = 1 ] && RES=$O/results
NX=xtx-ic-serve; NJ=xtx-ic-job; PX=18096
GPU="$XTX_GPU"
DR="docker run --rm --name $NJ --user $(id -u):$(id -g) $GPU -v $PWD:/w -v $XTX_MODELS:/models:ro $CORPUS_VOLS $REPLAY_VOL $XTX_IMAGE"
N=32768; DEPTHS=0,32768,126976; TGD=0,32768; CTX=131072; GCTX=16384; LIM=""; UB=2048; CH=2048; BUD="--budget-mb 20000"
RLIM=""; SCTX="-c 131072 -ub 2048 -b 2048"; CAL="--read-mb 256 --set-mb 768"; ICB="--big-mb 1024 --nt --kinds default,uncached,fine,vmm_uc"; FILL="--filler-text $FILLER1"
ICP=all
if [ $TEST = 1 ]; then
  N=4096; DEPTHS=0,256,512; TGD=0,256; CTX=1024; GCTX=1024; LIM="--layers 3 --vocab-limit 16384"; UB=64; CH=128; BUD="--budget-mb 1150"
  RLIM="--limit 3"; SCTX="--layers 3 --vocab-limit 16384 -c 8192 -ub 128 --budget-mb 1150 --cache-ram 100 --snapshots 1"
  CAL="--read-mb 128 --set-mb 384"; ICB="--big-mb 256 --kinds default,uncached"; ICP=bw,cap,alloc,l2; FILL=""
fi
log() { echo "[$(date +%T)] $*" | tee -a $O/steps.log; }
st() { echo "$1" > $O/.step; }
used=$(( $(cat /sys/class/drm/card*/device/mem_info_vram_used | head -1) / 1048576 ))
if [ $TEST != 1 ] && [ $used -gt ${XTX_MAX_USED_MB:-3072} ]; then
  echo "ic_window: $used MiB of VRAM in use - another GPU workload running? (stop it first; this script never does)"; exit 2; fi
[ -s "$RANK" ] || { echo "ic_window: no ranking file $RANK"; exit 1; }
for c in $NX $NJ; do docker rm -f $c > /dev/null 2>&1; done
if [ "${XTX_SKIP_BUILD:-0}" != 1 ]; then
  ./build.sh > $O/build_new.txt 2>&1 || { echo "ic_window: build of the working tree FAILED ($O/build_new.txt)"; exit 1; }
fi
tools/build_rev.sh "$BASE_REV" $BASE > $O/build_base.txt 2>&1 || { echo "ic_window: build of $BASE_REV FAILED ($O/build_base.txt)"; exit 1; }
for k in gemv_nt model_ic prefill_ic ic; do [ -s kernels/$k.hsaco ] || { echo "ic_window: kernels/$k.hsaco missing (run ./build.sh)"; exit 1; }; done
CAP_MIN=${CAP_MIN:-30}; T0=$(date +%s); DEADLINE=$((T0 + CAP_MIN * 60))
log "ic window: new = working tree $(git rev-parse --short HEAD)$(git diff --quiet HEAD -- src kernels || echo '+dirty'), base = $(cat $BASE/REV | cut -c1-7) ($BASE_REV); vram used at start $used MiB; cap $CAP_MIN min; rank $RANK; cands $CANDS; best $BEST"
st idle
tools/gpu_sampler.sh $O/telemetry.tsv $O/.step & SAMPLER=$!
trap 'kill $SAMPLER 2>/dev/null; for c in $NX $NJ; do docker rm -f $c > /dev/null 2>&1; done' EXIT
mkdir -p "$RES"; chmod 700 "$RES"
XENV=""
budget() { local l=$(( DEADLINE - $(date +%s) - 60 )); [ $l -lt 45 ] && { echo 0; return; }; echo $(( $1 < l ? $1 : l )); }
# run CAP NAME WHICH(new|base|host) args...   (cwd /w for new, /w/$BASE for base); XENV="K=V ..." goes in front of xtx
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
cmp() { [ -s $O/p_$1.json ] && [ -s $O/p_$2.json ] && python3 tools/prof_compare.py $O/p_$1.json $O/p_$2.json --top 25 > $O/cmp_$3.txt 2>&1; return 0; }

# ---------------------------------------------------------------- calibration + IC characterisation (idle GPU)
run 120 calib new "prof-calib --out /w/$O/calib.json $CAL"
PCAL=""; [ -s $O/calib.json ] && PCAL="XTX_PROF_CALIB=/w/$O/calib.json" || log "no calib.json: profiles use the defaults"
run 420 icb new "ic-bench $ICP $ICB"

# ---------------------------------------------------------------- profiled round costs: base, new default, candidates
TOK="--tokens 760,6511,314,9338,369,12095,13,576,6511,314,15919,369"
RC="spec-check $M $BUD $LIM --ctx 4096 --mtp 3 --n 8 --bench $TOK"
V32="--draft-vocab $N --draft-vocab-file /w/$RANK"
for hd in 32k full; do
  V=""; [ $hd = 32k ] && V="$V32"
  XENV="$PCAL"
  run 200 sc_base_$hd base "$RC $V --profile /w/$O/p_sc_base_$hd.json"
  XENV="$PCAL XTX_IC=none"; run 200 sc_off_$hd new "$RC $V --profile /w/$O/p_sc_off_$hd.json"
  for c in $CANDS; do n=${c%%=*}; XENV="$PCAL XTX_IC=${c#*=}"
    run 200 sc_${n}_$hd new "$RC $V --profile /w/$O/p_sc_${n}_$hd.json"; cmp sc_base_$hd sc_${n}_$hd base_${n}_$hd
  done
  cmp sc_base_$hd sc_off_$hd base_off_$hd
done
XENV=""
for p in base $BEST_N; do [ -s $O/p_sc_${p}_32k.json ] && python3 tools/ic_reuse.py $O/p_sc_${p}_32k.json --seg "round nd 3 h32k" $( [ $p = base ] || echo "--nt $BEST_IC" ) --top 30 > $O/reuse_$p.txt 2>&1; done

# ---------------------------------------------------------------- depth (MTP 3, 32k head) and plain TG: base vs BEST
DEPTH="depth-bench $M $BUD $LIM --ctx $CTX --ub $UB --depths $DEPTHS --chunk $CH --gen 128 --reps 2 --warmup 1 -ctk f16 -ctv f16 $FILL --draft-variants $N --draft-vocab-file /w/$RANK --mtp 3"
TGB="depth-bench $M $BUD $LIM --ctx $CTX --ub $UB --depths $TGD --chunk $CH --gen 128 --reps 2 --warmup 1 -ctk f16 -ctv f16 $FILL"
run 420 depth_base base "$DEPTH"
XENV="XTX_IC=$BEST_IC"; run 420 depth_best new "$DEPTH"; XENV=""
run 240 tg_base base "$TGB"
XENV="XTX_IC=$BEST_IC"; run 240 tg_best new "$TGB"; XENV=""

# ---------------------------------------------------------------- identity (full model)
P=$(ls tools/m4_prompts/* | sed 's|^|/w/|' | paste -sd, -)
[ $TEST = 1 ] && P=$(ls tools/m4_prompts/* | grep -v p6_long | sed 's|^|/w/|' | paste -sd, -)
GEN="generate $M $BUD $LIM --ctx $GCTX --ub $UB --n 256 --ignore-eos --prompt-file $P"
XENV="XTX_IC=none"; run 240 gen_off_plain new "$GEN | grep -v '^generated text:'"
XENV="XTX_IC=$BEST_IC"; run 240 gen_best_plain new "$GEN | grep -v '^generated text:'"
run 240 gen_best_mtp3 new "$GEN --mtp 3 $V32 | grep -v '^generated text:'"; XENV=""
run 240 gen_base_plain base "$GEN | grep -v '^generated text:'"

# ---------------------------------------------------------------- replay: base vs BEST, static 32k head, MTP 3, even half
wait_health() { for i in $(seq 1 $2); do curl -fsS $1/health > /dev/null 2>&1 && return 0; [ "$(docker inspect -f {{.State.Running}} $NX 2>/dev/null)" = true ] || return 1; sleep 3; done; return 1; }
upx() {   # CFG WHICH(new|base) XTX_IC
  local c=$1 w=$2 ic=$3 bin=./target/release/xtx wd=/w
  [ $w = base ] && { bin=./xtx; wd=/w/$BASE; }
  docker rm -f $NX > /dev/null 2>&1
  st $c:load; log "start xtx serve $c ($w${ic:+, XTX_IC=$ic})"
  docker run -d --name $NX --user $(id -u):$(id -g) $GPU -e XTX_IC=$ic -p $PX:$PX -v $PWD:/w:ro -v $XTX_MODELS:/models:ro -w $wd $XTX_IMAGE \
    $bin serve -m $M --spec-type draft-mtp --spec-draft-n-max 3 --alias qwen3.6-35b-a3b --host 0.0.0.0 --port $PX -ngl 99 -lm dio $SCTX \
    -fa on -np 1 -ctk f16 -ctv f16 --jinja --log-requests --draft-vocab $N --draft-vocab-file /w/$RANK --draft-adaptive off > /dev/null 2>&1
  if wait_health http://localhost:$PX 100; then st $c:idle; sleep 5; curl -fsS localhost:$PX/health > $O/health_$c.json 2>/dev/null; return 0; fi
  log "xtx serve $c NOT healthy"; return 1
}
down() { docker stop -t 30 $NX > /dev/null 2>&1; docker logs $NX > $O/server_$1.full.log 2>&1
  grep -E "VRAM|draft|mtp|error|request:|Infinity" $O/server_$1.full.log > $O/server_$1.log; rm -f $O/server_$1.full.log
  docker rm -f $NX > /dev/null 2>&1; st idle; log "server $1 stopped"; }
for cfg in base:base: best:new:$BEST_IC; do
  c=${cfg%%:*}; r=${cfg#*:}; w=${r%%:*}; ic=${r#*:}
  if [ $TEST = 1 ] && [ ! -s "$REPLAY_SET" ]; then log "skip replay $c (no replay set)"; continue; fi
  [ $(budget 300) = 0 ] && { log "skip replay $c (cap)"; continue; }
  if upx $c $w "$ic"; then
    run 420 rp_$c host python3 tools/opt6_replay.py --url http://localhost:$PX --set $REPLAY_SET --label ic-$c --out $RES --parity even --eval $RLIM
  fi
  down $c
done

kill $SAMPLER 2>/dev/null; st done
log "steps done ($(( ($(date +%s) - T0) / 60 )) min)"

# ---------------------------------------------------------------- summary
python3 - $O "$CANDS" "$BEST_N" > $O/summary.md <<'PYEOF'
import re, sys, os, json, statistics as stt
O, CANDS, BEST = sys.argv[1], sys.argv[2].split(), sys.argv[3]
names = [c.split('=')[0] for c in CANDS]; ics = dict(c.split('=', 1) for c in CANDS); ics['off'] = 'none'
rd = lambda n: open(f'{O}/{n}.txt', errors='replace').read() if os.path.exists(f'{O}/{n}.txt') else ''
print(f'# Infinity Cache window ({os.path.basename(O)})\n')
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
print('## IC characterisation (xtx ic-bench, idle GPU)\n'); print('```'); print(rd('icb').strip() or '-'); print('```\n')
print('## Round cost (spec-check --bench, unprofiled graph ms per call; loop = launch + readback)\n')
cols = ['step'] + [f'nd {k}' for k in range(4)] + ['loop rd3', 'loop step']
print('| run | XTX_IC | ' + ' | '.join(cols) + ' | bit-identical | sclk / power |'); print('|---' * (len(cols) + 4) + '|')
rows = {}
for hd in ('32k', 'full'):
    for n in ['base', 'off'] + names:
        t = rd(f'sc_{n}_{hd}')
        if not t: continue
        s = re.search(r'bench: decode step ([\d.]+) ms', t); r = dict(re.findall(r'round with (\d) drafts \(B=\d\) ([\d.]+) ms', t))
        lr = re.search(r'loop round with \d drafts \+ readback ([\d.]+)', t); ls = re.search(r'loop decode step \+ readback ([\d.]+)', t)
        bi = re.findall(r'logit rows not bit-identical: (\d+)', t)
        v = [s[1] if s else '-'] + [r.get(str(k), '-') for k in range(4)] + [lr[1] if lr else '-', ls[1] if ls else '-']
        rows[(n, hd)] = v
        print(f'| sc_{n}_{hd} | {ics.get(n, "-")} | ' + ' | '.join(v) + f' | {",".join(bi) or "-"} | {clk(f"sc_{n}_{hd}")} |')
def f(x):
    try: return float(x)
    except Exception: return None
print('\nratios vs base (< 1 = faster):')
for hd in ('32k', 'full'):
    for n in ['off'] + names:
        if (n, hd) not in rows or ('base', hd) not in rows: continue
        print(f'- {n} {hd}: ' + ', '.join(f'{c} {f(rows[(n, hd)][i]) / f(rows[("base", hd)][i]):.3f}' if f(rows[(n, hd)][i]) and f(rows[("base", hd)][i]) else f'{c} -' for i, c in enumerate(cols)))
for n in names:
    t = rd(f'cmp_base_{n}_32k')
    if not t: continue
    L = t.splitlines(); i = next((k for k, l in enumerate(L) if l.startswith('-- segments')), 0)
    print(f'\n### prof_compare base vs {n} 32k (segments + first kernel deltas; full: cmp_base_{n}_32k.txt)\n'); print('```'); print('\n'.join(L[i:i + 60])); print('```')
for p in ('base', BEST):
    t = rd(f'reuse_{p}')
    if t: print(f'\n### reuse map round nd 3 h32k, {p} (tools/ic_reuse.py; estimates)\n'); print('```'); print('\n'.join(t.splitlines()[:8] + t.splitlines()[-4:])); print('```')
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
res = depth_table(['depth_base', 'depth_best'], f'depth-bench MTP 3, 32k head, base vs {BEST} (TG tok/s median [min-max], acceptance, ms/round)', True)
print('\n' + ', '.join(f'depth {k[2]} [{k[1]}]: best/base {res[("depth_best",) + k[1:]] / v:.3f}' for k, v in sorted(res.items()) if k[0] == 'depth_base' and ('depth_best',) + k[1:] in res))
def reps(r): return [(m[1], m[2], m[3], m[4], m[5]) for m in re.finditer(r'd=(\d+) rep (\d+)(?: \[(\w+)\])?[^\n]*?draft acceptance ([\d.]+)%[^\n]*?(\d+) rounds', rd(r))]
print(f'\nper-rep acceptance + round count identical best vs base: {reps("depth_best") == reps("depth_base") and len(reps("depth_base")) > 0} ({len(reps("depth_base"))} reps)')
tg = depth_table(['tg_base', 'tg_best'], f'Plain decode (no MTP) TG, base vs {BEST}', False)
print('\n' + ', '.join(f'depth {d}: best/base {tg[("tg_best", "plain", d)] / tg[("tg_base", "plain", d)]:.3f}' for d in sorted({k[2] for k in tg}) if ("tg_best", "plain", d) in tg and ("tg_base", "plain", d) in tg))
print(f'\n## Replay even half x1, static 32k head, MTP 3 (opt6_replay.py --eval): base vs {BEST}\n')
print('| run | turns (err) | TG tok/s | PP tok/s | draft acc % | gen tokens | made_call | name_match | args_exact | args_sim | sclk / power |'); print('|---' * 11 + '|')
for r in ('rp_base', 'rp_best'):
    t = rd(r)
    if not t: continue
    try: s = json.loads([l for l in t.splitlines() if l.startswith('{')][-1])
    except Exception: print(f'| {r} | FAIL |||||||||'); continue
    q = s.get('quality', {}); g = lambda k: f'{100 * q[k][0]:.1f}%' if q.get(k) and q[k][0] is not None else '-'
    n1 = lambda x, k=1: '-' if x is None else f'{x:.{k}f}'
    print(f"| {r} | {s['turns']} ({s['errors']}) | {n1(s['tg_tps'])} | {n1(s['pp_tps'], 0)} | {100 * (s['draft_acc'] or 0):.1f} | {s['gen_tokens']} | {g('made_call')} | {g('name_match')} | {g('args_exact')} | {q.get('args_sim_mean') or 0:.3f} | {clk(r)} |")
print('\n## Identity and VRAM\n')
g = lambda n: [l for l in rd(n).splitlines() if l.startswith('generated ids:')]
pa, pb, pc, pd = g('gen_off_plain'), g('gen_best_plain'), g('gen_best_mtp3'), g('gen_base_plain')
for lab, x, y in (('off plain vs best plain', pa, pb), ('best plain vs best MTP 3', pb, pc), ('best plain vs base plain', pb, pd), ('off plain vs base plain', pa, pd)):
    print(f'- {lab}: {sum(i == j for i, j in zip(x, y))}/{len(x)} identical' + ('' if len(x) == len(y) and x else ' COUNT MISMATCH / missing'))
for hd in ('32k', 'full'):
    for n in ['base', 'off'] + names:
        m = re.search(r'tokens identical: (\w+); logit rows not bit-identical: (\d+)', rd(f'sc_{n}_{hd}'))
        if m: print(f'- sc_{n}_{hd}: profiled spec-check tokens identical {m[1]}, differing logit rows {m[2]}')
peak = {k: max(x[0] for x in v) for k, v in tel.items()}
print('- VRAM peak MiB per step (device, all processes): ' + ', '.join(f'{k} {v}' for k, v in sorted(peak.items())))
for r in ('depth_base', 'depth_best', 'tg_base', 'tg_best'):
    v = re.search(r'peak during bench (\d+) MB.*xtx share ~(\d+) MB', rd(r))
    if v: print(f'- {r}: peak {v[1]} MB (xtx {v[2]} MB)')
for c in ('base', 'best'):
    try: h = json.load(open(f'{O}/health_{c}.json'))['xtx']; print(f'- serve {c}: after load {h.get("vram_after_load_mb")} MB (xtx {h.get("xtx_vram_after_load_mb")})')
    except Exception: pass
fails = [l.split('] ', 1)[1].strip() for l in open(f'{O}/steps.log') if re.search(r'rc=(?!0\b)\d+|FAILED|NOT healthy|skip ', l)]
print('\nSteps with a non-zero rc / skipped: ' + ('; '.join(fails) if fails else 'none'))
PYEOF
log "done in $(( ($(date +%s) - T0) / 60 )) min; summary $O/summary.md"
cat $O/summary.md

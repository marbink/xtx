#!/usr/bin/env bash
# Opt 7 full-GPU window (<= 40 min hard cap): variable MTP draft count per round, final HEAD vs BASE_REV (default HEAD~1; the development-history base was ae4d62f).
# Needs the GPU free of other workloads: this script never stops other containers (own containers: xtx-opt7-serve, xtx-opt7-job)
# and aborts if more than XTX_MAX_USED_MB (default 3072)
# of VRAM is in use at start.
# Draft ranking for the 32k variants: RANK (a ranking file of u32 ids under the repository, e.g. exported from a learned
# draft state into out/; static, never committed).
# Steps (base = BASE_REV binary built by tools/build_rev.sh into out/opt/base7, new = working tree):
#   rcost  new: spec-check --bench --mtp 4, full model: GPU time of one round per draft count 0..4 (full / 32k head);
#          linear fit c0 + c1*nd -> --mtp-cost / --mtp-cost-compact of every adaptive run below
#   trace  new: xtx spec-trace, full model, K = 4 drafts, variants full + 32k: per-position accepted-draft counts L(p)
#          (no text) of greedy generations: tools/m4_prompts (256 tokens) + ODD replay items (--limit 24, 384 tokens;
#          the measured replay below is the EVEN half) -> trace.json; xtx mtp-sim on it (policies fixed1..4, step, ema
#          max 3/4, per-round oracle) with the measured / default cost model and two alternatives -> sim_*.txt;
#          gen_fix4 (real --mtp 4 rounds on the same prompts) must reproduce the trace's fixed-4 rounds
#   depth  depth-bench MTP, f16 KV, ctx 131072, depths 0 / 32768 / 126976, chunk 2048, gen 128, 3 reps + 1 warmup, real
#          text (the first CORPUS file, by path), --draft-variants 0,32768 (full / RANK top 32k) in every run:
#            base     BASE_REV --mtp 3
#            off3     new --mtp 3 (policy off: must equal base rep by rep: acceptance per rep identical, bit-identical text)
#            ema4     new --mtp 4 --mtp-adaptive on
#            ema3     new --mtp 3 --mtp-adaptive on
#   replay xtx serve, reference command line, static 32k draft head from RANK (--draft-vocab 32768 --draft-adaptive off),
#          cold start, tools/opt6_replay.py --parity even --eval x2 per config: B3 = base MTP3, N4 = new
#          --spec-draft-n-max 4 --mtp-adaptive on, N3 = new --spec-draft-n-max 3 --mtp-adaptive on
#   ident  new: generate plain vs --mtp 4 --mtp-adaptive on (32k head) on the 20 m4 prompts, 256 tokens: ids identical k/20
#   vram   tools/gpu_sampler.sh (all processes) per step + depth-bench / server load lines
# Output: out/opt7/window-<date>/ (summary.md, steps.log, telemetry.tsv, per-step logs); replay JSON (per-request
# timings only) under $O/replay/.
# XTX_WINDOW_TEST=1: plumbing test next to other GPU workloads on a 1-layer partial model (<= 1.2 GiB; numbers meaningless).
# Env (tools/env.sh): CORPUS, REPLAY_SET, RANK, XTX_IMAGE, XTX_MODELS, XTX_MODEL.
# Usage: tools/opt7_window.sh [BASE_REV]
set -uo pipefail
cd "$(dirname "$0")/.."
BASE_REV=${1:-${BASE_REV:-HEAD~1}}
. tools/env.sh
M=$XTX_MODEL
need_corpus; need_replay
RANK=${RANK:-}
TEST=${XTX_WINDOW_TEST:-0}
STAMP=$(date +%Y%m%d-%H%M)
O=out/opt7/window-$STAMP; [ $TEST = 1 ] && O=$O-test
mkdir -p $O; chmod 700 out/opt7 $O
RES=$O/replay; [ $TEST = 1 ] && RES=$O/results
CAP_MIN=${CAP_MIN:-40}; T0=$(date +%s); DEADLINE=$((T0 + CAP_MIN * 60))
NX=xtx-opt7-serve; NJ=xtx-opt7-job; PX=18091; BASE=out/opt/base7
GPU="$XTX_GPU"
DR="docker run --rm --name $NJ --user $(id -u):$(id -g) $GPU -v $PWD:/w -v $XTX_MODELS:/models:ro $CORPUS_VOLS $REPLAY_VOL $XTX_IMAGE"
N=32768; DEPTHS=0,32768,126976; CTX=131072; GCTX=16384; LIM=""; UB=2048; CH=2048; BUD="--budget-mb 23000"
TRN=256; TRR=384; TRLIM=24; RLIM=""; SCTX="-c 131072 -ub 2048 -b 2048"
if [ $TEST = 1 ]; then
  N=4096; DEPTHS=0,256; CTX=1024; GCTX=1024; LIM="--layers 3 --vocab-limit 16384"; UB=64; CH=256; BUD="--budget-mb 1228"
  TRN=24; TRR=24; TRLIM=2; RLIM="--limit 4"; SCTX="--layers 3 --vocab-limit 16384 -c 32768 -ub 128 --budget-mb 1228 --cache-ram 200"
fi
log() { echo "[$(date +%T)] $*" | tee -a $O/steps.log; }
st() { echo "$1" > $O/.step; }
used=$(( $(cat /sys/class/drm/card*/device/mem_info_vram_used | head -1) / 1048576 ))
if [ $TEST != 1 ] && [ $used -gt ${XTX_MAX_USED_MB:-3072} ]; then
  echo "opt7_window: $used MiB of VRAM in use - another GPU workload running? (stop it first; this script never does)"; exit 2; fi
[ -s "$RANK" ] || { echo "opt7_window: no ranking file $RANK"; exit 1; }
for c in $NX $NJ; do docker rm -f $c > /dev/null 2>&1; done
log "opt7 window: new = working tree $(git rev-parse --short HEAD)$(git diff --quiet HEAD -- src kernels || echo '+dirty'), base = $BASE_REV; vram used at start $used MiB; cap $CAP_MIN min; rank $RANK"
./build.sh > $O/build_new.txt 2>&1 || { log "build of the working tree FAILED (see $O/build_new.txt)"; exit 1; }
tools/build_rev.sh "$BASE_REV" $BASE > $O/build_base.txt 2>&1 || { log "build of $BASE_REV FAILED (see $O/build_base.txt)"; exit 1; }
log "base binary: $(cat $BASE/REV)"
st idle
tools/gpu_sampler.sh $O/telemetry.tsv $O/.step & SAMPLER=$!
trap 'kill $SAMPLER 2>/dev/null; for c in $NX $NJ; do docker rm -f $c > /dev/null 2>&1; done' EXIT
mkdir -p "$RES"; chmod 700 "$RES"
# run CAP NAME WHICH(new|base) xtx-args...   (cwd /w for new, /w/$BASE for base: kernels/ is cwd-relative)
budget() { local l=$(( DEADLINE - $(date +%s) - 120 )); [ $l -lt 60 ] && { echo 0; return; }; echo $(( $1 < l ? $1 : l )); }
run() {
  local t=$(budget $1) name=$2 which=$3; shift 3
  [ $t = 0 ] && { log "skip $name (${CAP_MIN} min cap)"; return 0; }
  local cmd="cd /w && ./target/release/xtx"; [ $which = base ] && cmd="cd /w/$BASE && ./xtx"
  [ $which = host ] && cmd=""
  st $name; log "start $name"
  if [ $which = host ]; then timeout --kill-after=20 $t "$@" > $O/$name.txt 2>&1
  else timeout --kill-after=20 $t $DR sh -c "$cmd $*" > $O/$name.txt 2>&1; fi
  local rc=$?
  log "end $name rc=$rc"; { [ $rc = 124 ] || [ $rc = 137 ]; } && docker rm -f $NJ > /dev/null 2>&1
  st idle; return 0
}

# ---------------------------------------------------------------- round cost per draft count (graphs, depth ~12)
TOK="--tokens 760,6511,314,9338,369,12095,13,576,6511,314,15919,369"
RC="spec-check $M $BUD $LIM --ctx 4096 --mtp 4 --n 8 --bench $TOK"
run 300 rcost_full new "$RC"
run 300 rcost_32k new "$RC --draft-vocab $N --draft-vocab-file /w/$RANK"
# least-squares fit T(nd) = c0 + c1 * nd over nd 1..4 -> the cost model of the adaptive runs (cpos 0.05 ms per 1k
# positions from the final window's depth-bench rounds); empty (= built-in defaults) when the bench failed
fit() { python3 - $O/$1.txt <<'PY'
import re, sys
r = {int(k): float(v) for k, v in re.findall(r'round with (\d) drafts \(B=\d\) ([\d.]+) ms', open(sys.argv[1]).read())}
if all(k in r for k in (1, 2, 3, 4)):
    xs = [1, 2, 3, 4]; ys = [r[k] for k in xs]; mx, my = sum(xs) / 4, sum(ys) / 4
    c1 = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)
    print(f'{my - c1 * mx:.3f},{c1:.3f},0.05')
PY
}
CF=$(fit rcost_full); CC=$(fit rcost_32k)
COST=""; [ -n "$CF" ] && COST="--mtp-cost $CF"; [ -n "$CC" ] && COST="$COST --mtp-cost-compact $CC"
log "measured round cost model: full '$CF', 32k '$CC' -> adaptive runs use: ${COST:-built-in defaults}"

# ---------------------------------------------------------------- trace + offline simulation
P=$(ls tools/m4_prompts/* | sed 's|^|/w/|' | paste -sd, -)
[ $TEST = 1 ] && P=$(ls tools/m4_prompts/* | grep -v p6_long | head -3 | sed 's|^|/w/|' | paste -sd, -)
TR="spec-trace $M $BUD $LIM --ctx 32768 --ub $UB --mtp 4 --draft-variants 0,$N --draft-vocab-file /w/$RANK"
run 600 trace_m4 new "$TR --n $TRN --ignore-eos --prompt-file $P --out /w/$O/trace_m4.json"
run 600 trace_rp new "$TR --n $TRR --replay /replay.json --parity odd --limit $TRLIM --out /w/$O/trace_rp.json"
python3 - $O <<'PY'
import json, sys
O = sys.argv[1]; items = []; K = None; var = None
for f in ('trace_m4', 'trace_rp'):
    try: d = json.load(open(f'{O}/{f}.json'))
    except Exception: continue
    K, var = d['K'], d['variants']; items += d['items']
if items: json.dump({'K': K, 'variants': var, 'items': items}, open(f'{O}/trace.json', 'w'))
PY
SIMV=32k; [ $TEST = 1 ] && SIMV=4k
for v in full $SIMV; do
  for c in measured default "5.0,0.6,0.05" "5.0,1.6,0.05"; do
    cc="--mtp-cost $c --mtp-cost-compact $c"; [ $c = default ] && cc=""; [ $c = measured ] && cc="$COST"
    [ $c = measured ] && [ -z "$COST" ] && continue
    run 120 sim_${v}_${c//,/_} new "mtp-sim --trace /w/$O/trace.json --variant $v $cc --policies fixed1,fixed2,fixed3,fixed4,step,ema,oracle --groups replay,t0,k,c,p"
    run 120 sim3_${v}_${c//,/_} new "mtp-sim --trace /w/$O/trace.json --variant $v $cc --mtp-max 3 --policies fixed3,step,ema --groups replay,t0,k,c,p"
  done
done

# trace check: real fixed-4 rounds on the same prompts / length must reproduce the trace (rounds, accepted drafts)
run 300 gen_fix4 new "generate $M $BUD $LIM --ctx 4096 --ub $UB --n $TRN --ignore-eos --mtp 4 --prompt-file $P | grep -v '^generated text:'"

# ---------------------------------------------------------------- depth
DEPTH="depth-bench $M $BUD $LIM --ctx $CTX --ub $UB --depths $DEPTHS --chunk $CH --gen 128 --reps 3 --warmup 1 -ctk f16 -ctv f16 --filler-text $FILLER1 --draft-variants 0,$N --draft-vocab-file /w/$RANK"
run 600 depth_base base "$DEPTH --mtp 3"
run 600 depth_off3 new "$DEPTH --mtp 3"
run 600 depth_ema4 new "$DEPTH --mtp 4 --mtp-adaptive on $COST"
run 600 depth_ema3 new "$DEPTH --mtp 3 --mtp-adaptive on $COST"

# ---------------------------------------------------------------- replay (even half), static 32k head
wait_health() { for i in $(seq 1 $2); do curl -fsS $1/health > /dev/null 2>&1 && return 0; sleep 3; done; return 1; }
upx() {   # CFG WHICH NMAX extra-flags...
  local c=$1 which=$2 nd=$3; shift 3
  docker rm -f $NX > /dev/null 2>&1
  local w=/w bin=./target/release/xtx; [ $which = base ] && { w=/w/$BASE; bin=./xtx; }
  st $c:load; log "start xtx serve $c ($which, n-max $nd $*)"
  docker run -d --name $NX --user $(id -u):$(id -g) $GPU -p $PX:$PX -v $PWD:/w:ro -v $XTX_MODELS:/models:ro -w $w $XTX_IMAGE \
    $bin serve -m $M --spec-type draft-mtp --spec-draft-n-max $nd --alias qwen3.6-35b-a3b --host 0.0.0.0 --port $PX -ngl 99 -lm dio $SCTX \
    -fa on -np 1 -ctk f16 -ctv f16 --jinja --log-requests --draft-vocab $N --draft-vocab-file /w/$RANK --draft-adaptive off "$@" > $O/serve_$c.container.txt 2>&1
  if wait_health http://localhost:$PX 200; then st $c:idle; sleep 10; curl -fsS localhost:$PX/health > $O/health_$c.json 2>/dev/null; return 0; fi
  log "xtx serve $c NOT healthy"; return 1
}
down() { docker stop -t 30 $NX > /dev/null 2>&1; docker logs $NX > $O/server_$1.full.log 2>&1
  grep -E "VRAM|draft|mtp|error|request:" $O/server_$1.full.log > $O/server_$1.log; rm -f $O/server_$1.full.log
  docker rm -f $NX > /dev/null 2>&1; st idle; log "server $1 stopped"; }
replay() {   # CFG WHICH NMAX flags...
  local c=$1; [ $(budget 420) = 0 ] && { log "skip replay $c (cap)"; return 0; }
  if upx "$@"; then
    for r in 1 2; do run 600 rp_${c}_even$r host python3 tools/opt6_replay.py --url http://localhost:$PX --set $REPLAY_SET --label opt7-$c-even$r --out $RES --parity even --eval $RLIM; done
  fi
  down $c
}
replay B3 base 3
replay N4 new 4 --mtp-adaptive on $COST
replay N3 new 3 --mtp-adaptive on $COST

# ---------------------------------------------------------------- identity (new): plain vs adaptive MTP 4, 32k head
P=$(ls tools/m4_prompts/* | sed 's|^|/w/|' | paste -sd, -)
[ $TEST = 1 ] && P=$(ls tools/m4_prompts/* | grep -v p6_long | sed 's|^|/w/|' | paste -sd, -)
GEN="generate $M $BUD $LIM --ctx $GCTX --ub $UB --n 256 --ignore-eos --prompt-file $P"
run 300 gen_plain new "$GEN | grep -v '^generated text:'"
run 300 gen_ema4 new "$GEN --mtp 4 --mtp-adaptive on $COST --draft-vocab $N --draft-vocab-file /w/$RANK | grep -v '^generated text:'"
kill $SAMPLER 2>/dev/null; st done

# ---------------------------------------------------------------- summary
python3 - $O > $O/summary.md <<'PYEOF'
import re, sys, os, json, glob, statistics as stt
O = sys.argv[1]
rd = lambda n: open(f'{O}/{n}.txt', errors='replace').read() if os.path.exists(f'{O}/{n}.txt') else ''
print(f'# Opt 7 window: variable MTP draft count ({os.path.basename(O)})\n')
print('```'); print(open(f'{O}/steps.log').read().splitlines()[0]); print('```\n')
print('## Offline simulation on the full-model trace (tokens/s from the cost model, NOT measured; x = vs fixed 3)\n')
for f in sorted(glob.glob(f'{O}/sim*_*.txt')):
    print(f'### {os.path.basename(f)[:-4]}\n```'); print(re.sub(r' \((\d+\.\d+) tok/rd, acc (\d+)%\)', r' (\1/rd \2%)', open(f).read().strip())); print('```')
print('\n## Round cost per draft count (spec-check --bench, full model, graphs, depth ~12; measured)\n')
for v in ('full', '32k'):
    r = re.findall(r'round with (\d) drafts \(B=\d\) ([\d.]+) ms', rd(f'rcost_{v}'))
    st0 = re.search(r'decode step ([\d.]+) ms', rd(f'rcost_{v}'))
    print(f'- {v} draft head: decode step {st0[1] if st0 else "-"} ms; rounds ' + ', '.join(f'nd {k}: {x} ms' for k, x in r))
print('- ' + [l for l in open(f'{O}/steps.log') if 'measured round cost' in l][0].split('] ', 1)[1].strip() if any('measured round cost' in l for l in open(f'{O}/steps.log')) else '- (no fit)')
# trace exactness: fixed-4 simulation from the trace vs real fixed-4 rounds of the same prompts
try:
    t = json.load(open(f'{O}/trace_m4.json')); g = rd('gen_fix4')
    real = [(int(m[1]), int(m[2]), int(m[3])) for m in re.finditer(r'\((\d+) rounds, mtp 4: drafted (\d+) accepted (\d+)', g)]
    ok = 0; rows = []
    for it, rr in zip(t['items'], real):
        L = it['L']['full']; n = it['gen']; tok, rounds, acc = 1, 0, 0
        while tok < n:
            na = min(L[tok - 1], 4); rounds += 1; acc += na; tok += na + 1
        good = rounds == rr[0] and abs(acc - rr[2]) <= 4
        ok += good; rows.append(f'{it["label"]}: sim {rounds} rounds / {acc} acc, real {rr[0]} / {rr[2]}')
    print(f'\nTrace check (fixed 4 from the trace vs real generate --mtp 4, same prompts, {t["items"][0]["gen"] if t["items"] else 0} tokens): {ok}/{len(real)} prompts match (rounds equal, accepted within the last round)')
    if ok < len(real): print('  ' + '; '.join(rows))
except Exception as e:
    print(f'\nTrace check: not available ({type(e).__name__})')
tr = rd('trace_m4') + rd('trace_rp')
print('\nTrace items: ' + str(len(re.findall(r'^trace ', tr, re.M))) + '\n')
print('## depth-bench (TG tok/s median [min-max], acceptance, ms/round, tok/round)\n')
print('| run | variant | depth | TG | acc % | round ms | rounds per nd (rep 1) |'); print('|---|---|---|---|---|---|---|')
res = {}
for r in ('base', 'off3', 'ema4', 'ema3'):
    t = rd(f'depth_{r}')
    for m in re.finditer(r'RESULT depth (\d+) \[(\w+)\]: PP (\d+).*?TG ([\d.]+) tok/s \(min ([\d.]+) max ([\d.]+)\), acceptance ([\d.]+)%.*?round ([\d.]+) ms', t):
        d, v = int(m[1]), m[2]
        nh = re.search(rf'd={d} rep 1 \[{v}\].*?rounds per nd ([\d/]+)', t)
        res[(r, v, d)] = float(m[4])
        print(f'| {r} | {v} | {d} | {m[4]} [{m[5]}-{m[6]}] | {m[7]} | {m[8]} | {nh[1] if nh else "-"} |')
print('\n| depth | variant | off3/base | ema4/base | ema3/base |'); print('|---|---|---|---|---|')
for d in sorted({k[2] for k in res}):
    for v in sorted({k[1] for k in res}):
        b = res.get(('base', v, d))
        f = lambda r: f'{res[(r, v, d)] / b:.3f}' if b and (r, v, d) in res else '-'
        print(f'| {d} | {v} | {f("off3")} | {f("ema4")} | {f("ema3")} |')
def reps(r):
    return [(m[1], m[2], m[3], m[4]) for m in re.finditer(r'd=(\d+) rep (\d+) \[(\w+)\].*?draft acceptance ([\d.]+)%', rd(f'depth_{r}'))]
same = reps('base') == reps('off3') and len(reps('base')) > 0
print(f'\nPolicy off vs base: per-rep acceptance identical: {same} ({len(reps("base"))} reps); text identical across variants: ' +
      ', '.join(f'{r}: ' + ','.join(re.findall(r'text identical to \[full\]: (\d+/\d+)', rd(f'depth_{r}'))) for r in ('base', 'off3', 'ema4', 'ema3')))
print('\n## Agent replay, even half (held out for the trace), static 32k head (opt6_replay.py)\n')
print('| config | run | turns (err) | TG tok/s | PP tok/s | draft acc % | gen tokens | made_call | name_match | args_exact | args_sim |'); print('|---|---|---|---|---|---|---|---|---|---|---|')
tg = {}
for c in ('B3', 'N4', 'N3'):
    for r in (1, 2):
        f = glob.glob(f'{O}/rp_{c}_even{r}.txt')
        if not f: continue
        try: s = json.loads([l for l in open(f[0]) if l.startswith('{')][-1])
        except Exception: print(f'| {c} | {r} | FAIL | | | | | | | | |'); continue
        q = s.get('quality', {}); g = lambda k: f'{100 * q[k][0]:.1f}%' if q.get(k) and q[k][0] is not None else '-'
        tg.setdefault(c, []).append(s['tg_tps'])
        print(f"| {c} | {r} | {s['turns']} ({s['errors']}) | {s['tg_tps']:.1f} | {s['pp_tps']:.0f} | {100 * (s['draft_acc'] or 0):.1f} | {s['gen_tokens']} | {g('made_call')} | {g('name_match')} | {g('args_exact')} | {q.get('args_sim_mean') or 0:.3f} |")
if 'B3' in tg:
    print('\nTG vs B3 (mean of runs): ' + ', '.join(f'{c} x{stt.mean(v) / stt.mean(tg["B3"]):.3f}' for c, v in tg.items()))
for c in ('N4', 'N3'):
    l = rd(f'server_{c}').replace('.txt', '') if False else (open(f'{O}/server_{c}.log').read() if os.path.exists(f'{O}/server_{c}.log') else '')
    h = [list(map(int, x.split('/'))) for x in re.findall(r'rounds per nd ([\d/]+)', l)]
    if h:
        tot = [sum(x[i] for x in h if i < len(x)) for i in range(max(map(len, h)))]
        print(f'{c}: rounds per nd over all requests (nd 0..max): {"/".join(map(str, tot))}')
print('\n## Identity and VRAM\n')
g = lambda n: [l for l in rd(n).splitlines() if l.startswith('generated ids:')]
pa, pb = g('gen_plain'), g('gen_ema4')
print(f'- generate plain vs MTP 4 adaptive (32k head), m4 prompts x 256: {sum(x == y for x, y in zip(pa, pb))}/{len(pa)} identical' + ('' if len(pa) == len(pb) else ' COUNT MISMATCH'))
peak = {}
if os.path.exists(f'{O}/telemetry.tsv'):
    for l in open(f'{O}/telemetry.tsv'):
        p = l.split('\t')
        if len(p) > 2 and p[1] not in ('idle', 'none', 'done'): peak[p[1].split(':')[0]] = max(peak.get(p[1].split(':')[0], 0), int(p[2]))
print('- VRAM peak MiB per step (device, all processes): ' + ', '.join(f'{k} {v}' for k, v in sorted(peak.items())))
for r in ('base', 'off3', 'ema4', 'ema3'):
    v = re.search(r'peak during bench (\d+) MB.*xtx share ~(\d+) MB', rd(f'depth_{r}'))
    if v: print(f'- depth_{r}: peak {v[1]} MB (xtx {v[2]} MB)')
for c in ('B3', 'N4', 'N3'):
    try: h = json.load(open(f'{O}/health_{c}.json'))['xtx']; print(f'- serve {c}: after load {h.get("vram_after_load_mb")} MB (xtx {h.get("xtx_vram_after_load_mb")}), mtp_adaptive {h.get("mtp_adaptive")}')
    except Exception: pass
PYEOF
log "done in $(( ($(date +%s) - T0) / 60 )) min; summary $O/summary.md"
cat $O/summary.md

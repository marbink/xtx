#!/usr/bin/env bash
# Opt 5 full-GPU window: reduced MTP draft vocabulary (frequency-ranked, compact LM head) vs the full vocabulary.
# Needs the GPU free of other workloads: this script never stops other containers and aborts if more than
# XTX_MAX_USED_MB (default 3072) of VRAM is already in use. Hard cap 40 min. Env (tools/env.sh): CORPUS, BENCH_DIR.
# Steps (all with the working-tree binary; outputs never change between variants, only acceptance / speed):
#   vocab  : out/opt5/draft_vocab.bin from the CORPUS files BY PATH (xtx draft-vocab, aggregates
#            only) + the offline coverage table (no GPU)
#   own    : depth-bench MTP3, f16 KV, ctx 131072, depths 0 / 32768 / 126976, chunk 2048, gen 128, 3 reps + 1 warmup,
#            --filler-text <first CORPUS file> (by path); per depth and rep every variant of $VARIANTS runs on the same
#            snapshot (interleaved), graphs captured per variant; TG, acceptance, ms per round, and the generated text
#            compared with the full-vocabulary variant (must be identical: exact verification); xtx's full-vocab greedy
#            text saved (--save-gen) for the next step
#   forced : the same depths / variants with that saved text forced (--forced-gen; eager rounds, acceptance only - TG
#            of this step is not a speed): llama.cpp-free same-text acceptance (must equal the own-text acceptance)
#   ident  : greedy generate plain vs MTP3 for the full vocabulary and every reduced variant, 20 prompts of
#            tools/m4_prompts, 256 tokens, ctx 16384: generated ids must be identical (k/20)
#   replay : xtx serve with the reference command line (tools/xtx_serve.sh) for the full vocabulary and the best 2 reduced
#            variants of "own" (geometric mean TG over the depths; override REPLAY_VARIANTS="32768 32768@1"), one
#            $BENCH_DIR/replay_speed.py run each (the replay set is read by the harness itself; it prints only
#            aggregates; its JSON goes to $O/replay/)
#   vram   : tools/gpu_sampler.sh per step + depth-bench's peak line + serve /health after load
# Output: out/opt5/window-<date>/ (logs, telemetry.tsv, summary.txt = compact table, printed at the end).
# Usage: tools/opt5_window.sh            (VARIANTS="0,16384,32768,65536,32768@1" by default; N@K = top-N draft vocabulary
#        with K full-head draft steps first; 0 = full vocabulary, must be first)
# XTX_WINDOW_TEST=1: plumbing test on a 1-layer partial model within 1.2 GiB next to other GPU workloads (numbers are NOT model speeds;
# replay is skipped).
set -uo pipefail
cd "$(dirname "$0")/.."
. tools/env.sh
M=$XTX_MODEL
TEST=${XTX_WINDOW_TEST:-0}
need_corpus; [ $TEST = 1 ] || need_bench
O=out/opt5/window-$(date +%Y%m%d-%H%M); [ $TEST = 1 ] && O=$O-test
mkdir -p $O; chmod 700 out/opt5 $O
RES=$O/replay
T0=$(date +%s); DEADLINE=$((T0 + 40 * 60))
VARIANTS=${VARIANTS:-0,16384,32768,65536,32768@1}
[ $TEST = 1 ] && VARIANTS=${XTX_TEST_VARIANTS:-0,4096,8192,8192@1}   # vocab-limit 16384 in the test
DV=out/opt5/draft_vocab.bin
GPU="$XTX_GPU"
DR="docker run --rm --user $(id -u):$(id -g) $GPU -v $PWD:/w -v $XTX_MODELS:/models:ro $CORPUS_VOLS -w /w $XTX_IMAGE"
log() { echo "[$(date +%T)] $*" | tee -a $O/steps.log; }
reap() { docker ps -q --filter ancestor=$XTX_IMAGE | xargs -r docker kill > /dev/null 2>&1; }   # as tools/opt_window.sh
left() { echo $((DEADLINE - $(date +%s))); }
# run NAME TIMEOUT_S cmd...   (inside the dev container, cwd /w)
run() {
  local name=$1 t=$2; shift 2
  local l=$(left); [ $l -lt 30 ] && { log "skip $name (40 min cap reached)"; return 0; }
  [ $t -gt $l ] && t=$l
  echo "$name" > $O/.step; log "start $name"
  timeout --kill-after=20 $t $DR sh -c "$*" > $O/$name.txt 2>&1; local rc=$?
  log "end $name rc=$rc"; { [ $rc = 124 ] || [ $rc = 137 ]; } && reap; echo idle > $O/.step; return 0
}
wait_health() { for i in $(seq 1 $2); do curl -fsS $1/health > /dev/null 2>&1 && return 0; sleep 5; done; return 1; }

used=$(( $(cat /sys/class/drm/card*/device/mem_info_vram_used | head -1) / 1048576 ))
if [ $TEST != 1 ] && [ $used -gt ${XTX_MAX_USED_MB:-3072} ]; then echo "opt5_window: $used MiB of VRAM in use - another GPU workload running? (stop it first; this script never does)"; exit 2; fi
log "opt5 window: working tree $(git rev-parse --short HEAD)$(git diff --quiet HEAD -- src kernels || echo '+dirty'), variants $VARIANTS; vram used at start $used MiB"
./build.sh > $O/build.txt 2>&1 || { log "build FAILED (see $O/build.txt)"; exit 1; }
echo idle > $O/.step
tools/gpu_sampler.sh $O/telemetry.tsv $O/.step & SAMPLER=$!
trap 'kill $SAMPLER 2>/dev/null; docker rm -f xtx-opt5-serve > /dev/null 2>&1' EXIT

BUD="--budget-mb 23000"; DEPTHS=0,32768,126976; CTX=131072; GCTX=16384; LIM=""; UB=2048; CH=2048
if [ $TEST = 1 ]; then BUD="--budget-mb 1228 --layers 3"; DEPTHS=0,256; CTX=1024; GCTX=1024; LIM="--vocab-limit 16384"; UB=64; CH=256; fi

# ---------------------------------------------------------------- vocab (no GPU; corpus by path, aggregates only)
run vocab 300 "python3 tools/opt5_toolcalls.py --split A --n 60 --seed 1 > $O/cases_A.json && python3 tools/opt5_toolcalls.py --split B --n 200 --seed 2 > $O/cases_B.json && \
  ./target/release/xtx draft-vocab $M --count $FILLER --prio-cases $O/cases_A.json --out $DV \
  --cover heldout=heldout,synth_toolcalls_B=cases:$O/cases_B.json"
[ -s $DV ] || { log "no $DV - abort"; exit 1; }

# ---------------------------------------------------------------- own text + forced text (same process per step)
DB="./target/release/xtx depth-bench $M $BUD $LIM --ctx $CTX --ub $UB --depths $DEPTHS --chunk $CH --gen 128 --reps 3 --warmup 1 --mtp 3 \
    -ctk f16 -ctv f16 --filler-text $FILLER1 --draft-vocab-file $DV --draft-variants $VARIANTS"
run own 900 "$DB --save-gen $O/xtx_gen.json"
[ -s $O/xtx_gen.json ] && run forced 900 "$DB --forced-gen $O/xtx_gen.json"

# ---------------------------------------------------------------- MTP-vs-plain greedy identity per variant
P=$(ls tools/m4_prompts/* | sed 's|^|/w/|' | paste -sd, -)
[ $TEST = 1 ] && P=$(ls tools/m4_prompts/* | grep -v p6_long | sed 's|^|/w/|' | paste -sd, -)
GEN="./target/release/xtx generate $M $BUD $LIM --ctx $GCTX --ub $UB --n 256 --ignore-eos --prompt-file $P"
run gen_plain 300 "$GEN | grep -v '^generated text:'"
for v in ${VARIANTS//,/ }; do
  n=${v%@*}; k=0; [ "$v" != "$n" ] && k=${v#*@}
  run gen_mtp3_v$v 300 "$GEN --mtp 3 --draft-vocab $n --draft-vocab-file $DV --draft-full-steps $k | grep -v '^generated text:'"
done

# ---------------------------------------------------------------- replay speed against xtx serve (llama-server-style command line of tools/xtx_serve.sh)
if [ $TEST != 1 ]; then
  RV=${REPLAY_VARIANTS:-$(python3 - $O/own.txt <<'PY'
import re, sys, math
t = open(sys.argv[1], errors='replace').read()
tg = {}
for m in re.finditer(r'RESULT depth (\d+) \[([^\]]+)\]: .*?TG ([\d.]+) tok/s', t): tg.setdefault(m[2], []).append(float(m[3]))
ok = {v: math.exp(sum(map(math.log, x)) / len(x)) for v, x in tg.items() if v != 'full' and len(x) == len(tg.get('full', []))}
best = sorted(ok, key=lambda v: -ok[v])[:2]
conv = lambda v: (str(int(v.split('@')[0].rstrip('k')) * 1024) + ('@' + v.split('@')[1] if '@' in v else ''))
print(' '.join(conv(v) for v in best) or '32768 32768@1')
PY
)}
  log "replay variants: full $RV"
  mkdir -p "$RES"
  for v in 0 $RV; do
    n=${v%@*}; k=0; [ "$v" != "$n" ] && k=${v#*@}
    [ $(left) -lt 300 ] && { log "skip replay v$v (40 min cap)"; continue; }
    docker rm -f xtx-opt5-serve > /dev/null 2>&1
    echo serve_load_v$v > $O/.step; log "start xtx serve (llama-server-style command line of tools/xtx_serve.sh) draft vocab $v on :18081"
    XTX_DRAFT_VOCAB=$n XTX_DRAFT_FULL_STEPS=$k XTX_DRAFT_VOCAB_FILE=$DV XTX_NAME=xtx-opt5-serve XTX_PORT=18081 XTX_DETACH=1 tools/xtx_serve.sh > $O/serve_v$v.container.txt 2>&1
    if wait_health http://localhost:18081 60; then
      curl -fsS localhost:18081/health > $O/serve_v${v}_health.json
      echo replay_v$v > $O/.step; log "start replay_speed v$v"
      timeout --kill-after=20 $(( $(left) < 900 ? $(left) : 900 )) sh -c "cd $BENCH_DIR && python3 replay_speed.py --url http://localhost:18081 --label opt5-v$v --out $RES" > $O/replay_v$v.txt 2>&1
      log "end replay_speed v$v rc=$?"
      curl -fsS localhost:18081/health > $O/serve_v${v}_health_end.json
    else log "xtx serve v$v NOT healthy"; fi
    docker logs xtx-opt5-serve 2>&1 | grep -E "VRAM|draft vocabulary|error" > $O/serve_v$v.log; docker rm -f xtx-opt5-serve > /dev/null 2>&1; echo idle > $O/.step
  done
fi
kill $SAMPLER 2>/dev/null

# ---------------------------------------------------------------- summary
python3 - $O "$VARIANTS" > $O/summary.txt <<'PYEOF'
import re, sys, os, json, glob
O, VARS = sys.argv[1], sys.argv[2].split(',')
rd = lambda n: open(f'{O}/{n}', errors='replace').read() if os.path.exists(f'{O}/{n}') else ''
def results(t):
    r = {}
    for m in re.finditer(r'RESULT depth (\d+) \[([^\]]+)\]: PP (\d+) tok/s.*?TG ([\d.]+) tok/s \(min ([\d.]+) max ([\d.]+)\)(?:, acceptance ([\d.]+)%)?.*?, round ([\d.]+) ms, text identical to \[\w+\]: (\d+)/(\d+)', t):
        r[(m[2], int(m[1]))] = dict(pp=int(m[3]), tg=float(m[4]), mn=float(m[5]), mx=float(m[6]), acc=float(m[7] or 0), ms=float(m[8] or 0), same=f'{m[9]}/{m[10]}')
    return r
own, frc = results(rd('own.txt')), results(rd('forced.txt'))
names = []
for k in own:
    if k[0] not in names: names.append(k[0])
depths = sorted({k[1] for k in own})
out = []
def row(*c): out.append('| ' + ' | '.join(str(x) for x in c) + ' |')
row('variant', *[f'd={d}: TG tok/s [min-max] / acc % / ms per round / TG vs full' for d in depths], 'forced-text acc % per depth', 'text = full (own)', 'MTP==plain ident')
row(*['---'] * (len(depths) + 4))
gp = [l for l in rd('gen_plain.txt').splitlines() if l.startswith('generated ids:')]
for vi, n in enumerate(names):
    cells = []
    for d in depths:
        r, f = own.get((n, d)), own.get(('full', d))
        cells.append(f"{r['tg']:.1f} [{r['mn']:.1f}-{r['mx']:.1f}] / {r['acc']:.1f} / {r['ms']:.3f} / {r['tg'] / f['tg']:.3f}" if r and f else 'FAIL')
    fa = ' / '.join(f"{frc[(n, d)]['acc']:.1f}" if (n, d) in frc else '-' for d in depths)
    same = ' '.join(own[(n, d)]['same'] for d in depths if (n, d) in own)
    v = VARS[vi] if vi < len(VARS) else '?'
    gm = [l for l in rd(f'gen_mtp3_v{v}.txt').splitlines() if l.startswith('generated ids:')]
    ident = f'{sum(x == y for x, y in zip(gp, gm))}/{len(gp)}' + ('' if len(gp) == len(gm) else ' COUNT MISMATCH') if gp else '-'
    row(f'{n} ({v})', *cells, fa, same, ident)
out.append('')
for f in sorted(glob.glob(f'{O}/replay_v*.txt')):
    v = f.split('replay_v')[1][:-4]
    j = [l for l in open(f, errors='replace') if l.startswith('{')]
    h = {}
    try: h = json.load(open(f'{O}/serve_v{v}_health.json'))
    except Exception: pass
    hv = lambda k: h.get(k, h.get('info', {}).get(k, '-')) if isinstance(h, dict) else '-'
    if j:
        s = json.loads(j[-1])
        out.append(f"replay_speed v{v}: tg {s.get('tg_tps', 0):.1f} tok/s, pp {s.get('pp_tps', 0):.0f} tok/s, draft_acc {100 * s.get('draft_acc', 0):.1f}%, "
                   f"turns {s.get('turns')}, errors {s.get('errors')}, gen_tokens {s.get('gen_tokens')}, wall {s.get('wall_s', 0):.0f} s; "
                   f"VRAM after load {hv('vram_after_load_mb')} MB (xtx {hv('xtx_vram_after_load_mb')}), draft_vocab {hv('draft_vocab')} full_steps {hv('draft_full_steps')}")
    else: out.append(f'replay_speed v{v}: FAIL (see {f})')
peak = {}
if os.path.exists(f'{O}/telemetry.tsv'):
    for l in open(f'{O}/telemetry.tsv'):
        p = l.split('\t')
        if len(p) > 2 and p[1] not in ('idle', 'none'): peak[p[1]] = max(peak.get(p[1], 0), int(p[2]))
v = re.search(r'peak during bench (\d+) MB.*xtx share ~(\d+) MB', rd('own.txt'))
out.append('VRAM peak MiB (sampler, device): ' + ', '.join(f'{k} {x}' for k, x in sorted(peak.items())))
if v: out.append(f'VRAM depth-bench own (all variants loaded): peak {v[1]} MB, xtx share ~{v[2]} MB')
out.append('compact heads: ' + '; '.join(f'{a} {b} MB' for a, b in re.findall(r'draft variant (\S+): N \d+, full-head draft steps \d+, compact head ([\d.]+) MB', rd('own.txt'))))
print('\n'.join(out))
PYEOF
log "done in $(( ($(date +%s) - T0) / 60 )) min; results $O"
cat $O/summary.txt

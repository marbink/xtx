#!/usr/bin/env bash
# Short full-GPU A/B window for one optimisation step (reusable; ~10-15 min, hard cap 25 min).
# Needs the GPU free of other workloads: this script never stops other containers and aborts if more than
# XTX_MAX_USED_MB (default 3072) of VRAM is already in use.
# A = the binary of BASE_REV (default HEAD~1, built by tools/build_rev.sh into out/opt/base), B = the working-tree build
# (./build.sh). Both run the same steps, interleaved (base then new per step) so clock/thermal drift hits both:
#   decode : decode-bench, no MTP, full model, hipGraph, 256 tokens after a 12-token prompt (median of 3 runs)
#   depth  : depth-bench MTP3, f16 KV, ctx 131072, depths 0 / 32768 / 126976, chunk 2048, gen 128, 3 reps + 1 warmup,
#            real text: --filler-text <first CORPUS file> (passed BY PATH, never read or printed here). When both binaries
#            are bit-identical the generated text and the acceptance per rep are identical, so TG compares rep by rep.
#   ident  : new binary, greedy generate plain vs MTP3 on the 20 prompts of tools/m4_prompts (256 tokens, ctx 16384):
#            generated ids must be identical (k/20)
#   vram   : peak device VRAM per step (tools/gpu_sampler.sh, all processes) + depth-bench's own peak line
# No replay. Output: out/opt/window-<date>/ (per-step logs, telemetry.tsv, summary.txt); the compact table is printed.
# Usage: tools/opt_window.sh [BASE_REV]   (or BASE_REV=<rev> tools/opt_window.sh; e.g. BASE_REV=fc8090d for Opt 2)
set -uo pipefail
cd "$(dirname "$0")/.."
BASE_REV=${1:-${BASE_REV:-HEAD~1}}
. tools/env.sh
M=$XTX_MODEL
O=out/opt/window-$(date +%Y%m%d-%H%M); mkdir -p $O; chmod 700 $O
T0=$(date +%s); DEADLINE=$((T0 + 25 * 60))
GPU="$XTX_GPU"
DR="docker run --rm --user $(id -u):$(id -g) $GPU -v $PWD:/w -v $XTX_MODELS:/models:ro $CORPUS_VOLS $XTX_IMAGE"
BUD="--budget-mb 23000"
log() { echo "[$(date +%T)] $*" | tee -a $O/steps.log; }
reap() { docker ps -q --filter ancestor=$XTX_IMAGE | xargs -r docker kill > /dev/null 2>&1; }
# run NAME TIMEOUT_S WHICH(new|base) xtx-args...   (cwd /w for new, /w/out/opt/base for base: kernels/ is cwd-relative)
run() {
  local name=$1 t=$2 which=$3; shift 3
  local left=$((DEADLINE - $(date +%s))); [ $left -lt 30 ] && { log "skip $name (25 min cap reached)"; return 0; }
  [ $t -gt $left ] && t=$left
  local cmd="cd /w && ./target/release/xtx"; [ $which = base ] && cmd="cd /w/out/opt/base && ./xtx"
  echo "$name" > $O/.step; log "start $name"
  timeout --kill-after=20 $t $DR sh -c "$cmd $*" > $O/$name.txt 2>&1; local rc=$?
  log "end $name rc=$rc"; { [ $rc = 124 ] || [ $rc = 137 ]; } && reap; echo idle > $O/.step; return 0
}

used=$(( $(cat /sys/class/drm/card*/device/mem_info_vram_used | head -1) / 1048576 ))
# XTX_WINDOW_TEST=1: plumbing test on a 1-layer partial model within 1.2 GiB next to other GPU workloads (numbers are NOT model speeds)
TEST=${XTX_WINDOW_TEST:-0}
need_corpus
if [ $TEST = 1 ]; then O=$O-test; mkdir -p $O; fi
if [ $TEST != 1 ] && [ $used -gt ${XTX_MAX_USED_MB:-3072} ]; then echo "opt_window: $used MiB of VRAM in use - another GPU workload running? (stop it first; this script never does)"; exit 2; fi
log "window: new = working tree $(git rev-parse --short HEAD)$(git diff --quiet HEAD -- src kernels || echo '+dirty'), base = $BASE_REV; vram used at start $used MiB"
./build.sh > $O/build_new.txt 2>&1 || { log "build of the working tree FAILED (see $O/build_new.txt)"; exit 1; }
tools/build_rev.sh "$BASE_REV" out/opt/base > $O/build_base.txt 2>&1 || { log "build of $BASE_REV FAILED (see $O/build_base.txt)"; exit 1; }
log "base binary: $(cat out/opt/base/REV)"
echo idle > $O/.step
tools/gpu_sampler.sh $O/telemetry.tsv $O/.step & SAMPLER=$!
trap 'kill $SAMPLER 2>/dev/null' EXIT
sleep 3

DEPTHS=0,32768,126976; CTX=131072; GCTX=16384; LIM=""; UB=2048; CH=2048
if [ $TEST = 1 ]; then BUD="--budget-mb 1228 --layers 3"; DEPTHS=0,256; CTX=1024; GCTX=1024; LIM="--vocab-limit 16384"; UB=64; CH=256; fi
DEC="decode-bench $M $BUD --ctx $([ $TEST = 1 ] && echo 1024 || echo 4096) --n 256 --prompt 760,6511,314,9338,369,12095,13,576,6511,314,15919,369"
DEPTH="depth-bench $M $BUD $LIM --ctx $CTX --ub $UB --depths $DEPTHS --chunk $CH --gen 128 --reps 3 --warmup 1 --mtp 3 -ctk f16 -ctv f16 --filler-text $FILLER1"
P=$(ls tools/m4_prompts/* | sed 's|^|/w/|' | paste -sd, -)
[ $TEST = 1 ] && P=$(ls tools/m4_prompts/* | grep -v p6_long | sed 's|^|/w/|' | paste -sd, -)
GEN="generate $M $BUD $LIM --ctx $GCTX --ub $UB --n 256 --ignore-eos --prompt-file $P"
[ $TEST = 1 ] || for b in base new; do run decode_$b 300 $b "$DEC"; done   # (no vocab limit in decode-bench: skipped in the 1.2 GiB test)
for b in base new; do run depth_$b 600 $b "$DEPTH"; done
run gen_plain 300 new "$GEN | grep -v '^generated text:'"
run gen_mtp3 300 new "$GEN --mtp 3 | grep -v '^generated text:'"
kill $SAMPLER 2>/dev/null

python3 - $O > $O/summary.txt <<'PYEOF'
import re, sys, os, statistics as st
O = sys.argv[1]
rd = lambda n: open(f'{O}/{n}.txt', errors='replace').read() if os.path.exists(f'{O}/{n}.txt') else ''
out = []
def row(*c): out.append('| ' + ' | '.join(str(x) for x in c) + ' |')
row('metric', 'base', 'new', 'new/base'); row('---', '---', '---', '---')
def ratio(a, b): return f'{b / a:.3f}' if a and b else '-'
dec = {}
for b in ('base', 'new'):
    m = re.search(r'median of 3 runs ([\d.]+) ms/token GPU-event.*-> ([\d.]+) tok/s', rd(f'decode_{b}'))
    dec[b] = (float(m[1]), float(m[2])) if m else (None, None)
row('decode no-MTP tok/s (ms/token)', *[f'{dec[b][1]} ({dec[b][0]})' if dec[b][1] else ('FAIL' if rd(f'decode_{b}') else 'not run') for b in ('base', 'new')], ratio(dec['base'][1], dec['new'][1]))
reps = {}
res = {}
for b in ('base', 'new'):
    t = rd(f'depth_{b}')
    for m in re.finditer(r'd=(\d+) rep (\d+): pp (\d+) tok/s, tg ([\d.]+) tok/s, draft acceptance ([\d.]+)%', t):
        reps.setdefault((b, int(m[1])), []).append((int(m[2]), float(m[4]), float(m[5]), int(m[3])))
    for m in re.finditer(r'RESULT depth (\d+): PP (\d+) tok/s.*?TG ([\d.]+) tok/s \(min ([\d.]+) max ([\d.]+)\), acceptance ([\d.]+)%', t):
        res[(b, int(m[1]))] = (int(m[2]), float(m[3]), float(m[4]), float(m[5]), float(m[6]))
    v = re.search(r'peak during bench (\d+) MB.*xtx share ~(\d+) MB', t)
    res[(b, 'vram')] = (int(v[1]), int(v[2])) if v else None
for d in sorted({k[1] for k in res if isinstance(k[1], int)}):
    a, n = res.get(('base', d)), res.get(('new', d))
    f = lambda r: f'{r[1]:.1f} [{r[2]:.1f}-{r[3]:.1f}] acc {r[4]:.1f}%' if r else 'FAIL'
    row(f'MTP3 TG tok/s depth {d} median [min-max]', f(a), f(n), ratio(a and a[1], n and n[1]))
    ra, rn = reps.get(('base', d), []), reps.get(('new', d), [])
    pr = [y[1] / x[1] for x, y in zip(sorted(ra), sorted(rn)) if x[0] == y[0]]
    same_acc = all(x[2] == y[2] for x, y in zip(sorted(ra), sorted(rn))) if ra and rn else False
    row(f'  per-rep TG ratio new/base depth {d}', '', '', (' '.join(f'{p:.3f}' for p in pr) or '-') + f' (acceptance per rep identical: {same_acc})')
    row(f'  PP tok/s depth {d}', a and a[0], n and n[0], ratio(a and a[0], n and n[0]))
g = lambda n: [l for l in rd(n).splitlines() if l.startswith('generated ids:')]
pa, pb = g('gen_plain'), g('gen_mtp3')
row('MTP-vs-plain greedy identity (new, 20 prompts)', '', f'{sum(x == y for x, y in zip(pa, pb))}/{len(pa)}' + ('' if len(pa) == len(pb) else ' COUNT MISMATCH'), '')
# VRAM peak per step from the sampler (device, all processes)
peak = {}
if os.path.exists(f'{O}/telemetry.tsv'):
    for l in open(f'{O}/telemetry.tsv'):
        p = l.split('\t')
        if len(p) > 2 and p[1] not in ('idle', 'none'):
            peak[p[1]] = max(peak.get(p[1], 0), int(p[2]))
row('VRAM peak MiB depth (sampler, device)', peak.get('depth_base', '-'), peak.get('depth_new', '-'), '')
row('VRAM peak MB depth-bench (all / xtx share)', *[f'{res[(b, "vram")][0]} / {res[(b, "vram")][1]}' if res.get((b, 'vram')) else '-' for b in ('base', 'new')], '')
row('VRAM peak MiB decode / gen (sampler)', peak.get('decode_base', '-'), f"{peak.get('decode_new', '-')} / {max(peak.get('gen_plain', 0), peak.get('gen_mtp3', 0))}", '')
print('\n'.join(out))
PYEOF
log "done in $(( ($(date +%s) - T0) / 60 )) min; results $O"
cat $O/summary.txt

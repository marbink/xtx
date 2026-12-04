#!/usr/bin/env bash
# Profiler window (<= 20 min hard cap, full model): integrated-profiler (--profile, src/prof.rs) baselines of the
# working tree: per-kernel GPU time at real clocks, targets (roofline lb + boundary budget) and headroom, anomalies.
# Needs the GPU free of other workloads: this script never stops other containers (own containers: xtx-prof-serve, xtx-prof-job)
# and aborts if more than XTX_MAX_USED_MB (default 3072)
# of VRAM is in use at start. Every step is fail-fast on its own (timeout, rc logged) and the window goes on.
# Steps (32k = static top-32768 draft head from RANK: a draft ranking file (u32 ids) under the
# repository (e.g. exported from a learned state into out/), never committed):
#   calib   xtx prof-calib: read ceiling (bench-read kernel), WMMA peak, event vs stamp overhead, clocks; every later
#           profile uses it (XTX_PROF_CALIB)
#   sc      spec-check --bench --mtp 3 --profile (decode step, rounds nd 0..3 = MTP draft k + verify + sample, the loop
#           with readback; the correctness loop runs profiled and must stay bit-identical): full head, 32k head
#   pp      depth-bench --mtp 3 (32k head) --profile: prefill ub 2048 at depths 0 / 8192 / 32768 / 126976 and MTP3
#           rounds at those depths (real text: the first CORPUS file, by path); unprofiled medians of the same run = reference
#   ident   generate --mtp 3 (32k head) --profile on the m4 prompts: every prompt unprofiled then profiled, ids identical
#   serve   xtx serve (reference flags, static 32k head, MTP 3): replay segment (tools/opt6_replay.py, even half, first
#           REPLAY_N requests) cold without the profiler, then a fresh server with --profile --profile-requests REPLAY_N
#           and the same segment (tg/pp tok/s of both from the replay summary lines)
# Output: out/prof/window-<date>/ (summary.md: identity, calibration, per-profile targets/headroom tables, overhead
# check, anomaly list; *.json profiles + *.txt summaries; steps.log; telemetry.tsv). Replay JSON under
# $O/replay/.
# XTX_WINDOW_TEST=1: plumbing test next to other GPU workloads on a 1-layer partial model (<= 1.2 GiB; numbers meaningless).
# Env (tools/env.sh): CORPUS, REPLAY_SET, RANK, XTX_IMAGE, XTX_MODELS, XTX_MODEL.
# Usage: tools/prof_window.sh
set -uo pipefail
cd "$(dirname "$0")/.."
. tools/env.sh
M=$XTX_MODEL
need_corpus; [ "${XTX_WINDOW_TEST:-0}" = 1 ] || need_replay
RANK=${RANK:-}
TEST=${XTX_WINDOW_TEST:-0}
STAMP=$(date +%Y%m%d-%H%M)
O=out/prof/window-$STAMP; [ $TEST = 1 ] && O=$O-test
mkdir -p $O; chmod 700 out/prof $O
RES=$O/replay; [ $TEST = 1 ] && RES=$O/results
CAP_MIN=${CAP_MIN:-20}; T0=$(date +%s); DEADLINE=$((T0 + CAP_MIN * 60))
NX=xtx-prof-serve; NJ=xtx-prof-job; PX=18094
GPU="$XTX_GPU"
DR="docker run --rm --name $NJ --user $(id -u):$(id -g) $GPU -v $PWD:/w -v $XTX_MODELS:/models:ro $CORPUS_VOLS $REPLAY_VOL $XTX_IMAGE"
N=32768; DEPTHS=0,8192,32768,126976; CTX=131072; GCTX=16384; LIM=""; UB=2048; CH=2048; BUD="--budget-mb 23000"; REPLAY_N=${REPLAY_N:-8}
CAL="--read-mb 256 --set-mb 768"; SCTX="-c 131072 -ub 2048 -b 2048"; FILL="--filler-text $FILLER1"
if [ $TEST = 1 ]; then
  N=4096; DEPTHS=0,256,512,1024; CTX=2048; GCTX=1024; LIM="--layers 3 --vocab-limit 16384"; UB=128; CH=128; BUD="--budget-mb 1150"
  REPLAY_N=3; CAL="--read-mb 128 --set-mb 384"; SCTX="--layers 3 --vocab-limit 16384 -c 8192 -ub 128 --budget-mb 1150 --cache-ram 100 --snapshots 1"
  FILL=""   # synthetic filler ids (the full vocabulary embedding stays loaded)
fi
log() { echo "[$(date +%T)] $*" | tee -a $O/steps.log; }
st() { echo "$1" > $O/.step; }
used=$(( $(cat /sys/class/drm/card*/device/mem_info_vram_used | head -1) / 1048576 ))
if [ $TEST != 1 ] && [ $used -gt ${XTX_MAX_USED_MB:-3072} ]; then
  echo "prof_window: $used MiB of VRAM in use - another GPU workload running? (stop it first; this script never does)"; exit 2; fi
[ -s "$RANK" ] || { echo "prof_window: no ranking file $RANK"; exit 1; }
for c in $NX $NJ; do docker rm -f $c > /dev/null 2>&1; done
log "prof window: working tree $(git rev-parse --short HEAD)$(git diff --quiet HEAD -- src kernels || echo '+dirty'); vram used at start $used MiB; cap $CAP_MIN min; rank $RANK"
./build.sh > $O/build.txt 2>&1 || { log "build FAILED (see $O/build.txt)"; exit 1; }
st idle
tools/gpu_sampler.sh $O/telemetry.tsv $O/.step & SAMPLER=$!
trap 'kill $SAMPLER 2>/dev/null; for c in $NX $NJ; do docker rm -f $c > /dev/null 2>&1; done' EXIT
mkdir -p "$RES"; chmod 700 "$RES"
XENV=""
budget() { local l=$(( DEADLINE - $(date +%s) - 60 )); [ $l -lt 45 ] && { echo 0; return; }; echo $(( $1 < l ? $1 : l )); }
# run CAP NAME WHICH(new|host) args...   (XENV="K=V ..." in front of the xtx command)
run() {
  local t=$(budget $1) name=$2 which=$3; shift 3
  [ $t = 0 ] && { log "skip $name (${CAP_MIN} min cap)"; return 0; }
  st $name; log "start $name${XENV:+ ($XENV)}"
  if [ $which = host ]; then timeout --kill-after=20 $t "$@" > $O/$name.log 2>&1
  else timeout --kill-after=20 $t $DR sh -c "cd /w && env $XENV ./target/release/xtx $*" > $O/$name.log 2>&1; fi
  local rc=$?
  log "end $name rc=$rc"; { [ $rc = 124 ] || [ $rc = 137 ]; } && docker rm -f $NJ > /dev/null 2>&1
  st idle; return 0
}

# ---------------------------------------------------------------- calibration
run 120 calib new "prof-calib --out /w/$O/calib.json $CAL"
[ -s $O/calib.json ] && XENV="XTX_PROF_CALIB=/w/$O/calib.json" || log "no calib.json: profiles use the quick WMMA probe + the assumed 890 GB/s"
PENV=$XENV

# ---------------------------------------------------------------- decode step, MTP3 round (draft k / verify / sample)
TOK="--tokens 760,6511,314,9338,369,12095,13,576,6511,314,15919,369"
RC="spec-check $M $BUD $LIM --ctx 4096 --mtp 3 --n 8 --bench $TOK"
V32="--draft-vocab $N --draft-vocab-file /w/$RANK"
run 200 sc_full new "$RC --profile /w/$O/sc_full.json"
run 200 sc_32k new "$RC $V32 --profile /w/$O/sc_32k.json"

# ---------------------------------------------------------------- prefill ub 2048 at depths + rounds at depth
run 420 pp_depth new "depth-bench $M $BUD $LIM --ctx $CTX --ub $UB --depths $DEPTHS --chunk $CH --gen 64 --reps 2 --warmup 1 -ctk f16 -ctv f16 $FILL $V32 --mtp 3 --profile /w/$O/pp_depth.json"

# ---------------------------------------------------------------- identity: generate, profiler off vs on
P=$(ls tools/m4_prompts/* | sed 's|^|/w/|' | head -6 | paste -sd, -)
[ $TEST = 1 ] && P=$(ls tools/m4_prompts/* | grep -v p6_long | sed 's|^|/w/|' | head -3 | paste -sd, -)
run 180 gen_ident new "generate $M $BUD $LIM --ctx $GCTX --ub $UB --n 128 --ignore-eos --prompt-file $P --mtp 3 $V32 --profile /w/$O/gen_ident.json | grep -v '^generated text:'"

# ---------------------------------------------------------------- serve replay segment: unprofiled, then profiled
wait_health() { for i in $(seq 1 $2); do curl -fsS $1/health > /dev/null 2>&1 && return 0; [ "$(docker inspect -f {{.State.Running}} $NX 2>/dev/null)" = true ] || return 1; sleep 3; done; return 1; }
upx() {   # CFG extra-flags...
  local c=$1; shift
  docker rm -f $NX > /dev/null 2>&1
  st $c:load; log "start xtx serve $c ($*)"
  docker run -d --name $NX --user $(id -u):$(id -g) $GPU -p $PX:$PX -v $PWD:/w:ro -v $PWD/$O:/prof -v $XTX_MODELS:/models:ro -w /w \
    -e XTX_PROF_CALIB=$( [ -s $O/calib.json ] && echo /prof/calib.json ) $XTX_IMAGE \
    ./target/release/xtx serve -m $M --spec-type draft-mtp --spec-draft-n-max 3 --alias qwen3.6-35b-a3b --host 0.0.0.0 --port $PX -ngl 99 -lm dio $SCTX \
    -fa on -np 1 -ctk f16 -ctv f16 --jinja --log-requests --draft-vocab $N --draft-vocab-file /w/$RANK --draft-adaptive off "$@" > /dev/null 2>&1
  if wait_health http://localhost:$PX 100; then st $c:idle; return 0; fi
  log "xtx serve $c NOT healthy"; return 1
}
down() { docker stop -t 30 $NX > /dev/null 2>&1; docker logs $NX > $O/server_$1.full.log 2>&1
  grep -E "VRAM|draft|mtp|error|request:|profiler" $O/server_$1.full.log > $O/server_$1.log; rm -f $O/server_$1.full.log
  docker rm -f $NX > /dev/null 2>&1; st idle; log "server $1 stopped"; }
replay() {   # CFG flags...
  local c=$1; shift; [ $(budget 240) = 0 ] && { log "skip serve $c (cap)"; return 0; }
  if upx $c "$@"; then
    run 300 rp_$c host python3 tools/opt6_replay.py --url http://localhost:$PX --set $REPLAY_SET --label prof-$c --out $RES --parity even --eval --limit $REPLAY_N
    sleep 2
  fi
  down $c
}
if [ $TEST = 1 ] && [ ! -s "$REPLAY_SET" ]; then log "skip serve (no replay set)"; else
  replay serve_unprof
  replay serve_prof --profile /prof/serve_prof.json --profile-requests $REPLAY_N
fi

kill $SAMPLER 2>/dev/null; st done
log "steps done ($(( ($(date +%s) - T0) / 60 )) min)"

# ---------------------------------------------------------------- summary
python3 - $O > $O/summary.md <<'PYEOF'
import sys, os, json, glob, re
O = sys.argv[1]
rd = lambda n: open(f'{O}/{n}', errors='replace').read() if os.path.exists(f'{O}/{n}') else ''
print(f'# Profiler window ({os.path.basename(O)})\n')
print('```'); print(rd('steps.log').rstrip()); print('```\n')
profs = {}
for f in sorted(glob.glob(f'{O}/*.json')):
    try:
        v = json.load(open(f))
    except Exception:
        continue
    if str(v.get('schema', '')).startswith('xtx-prof/'):
        profs[os.path.basename(f)[:-5]] = v
c = json.loads(rd('calib.json') or '{}')
if profs:
    v = next(iter(profs.values()))
    i = v['identity']
    print('## Identity\n')
    print(f"- build: git {i['build'].get('git')} binary fnv {i['build'].get('binary_fnv')}")
    print(f"- ROCm: runtime {i['rocm'].get('runtime_version')} ({i['rocm'].get('opt_rocm_info_version')}), {i['rocm'].get('hip_lib')}")
    print(f"- GPU: {i['gpu'].get('name')} {i['gpu'].get('pci_bus_id')} dev {i['gpu'].get('pci_device')} rev {i['gpu'].get('pci_revision')} vbios {i['gpu'].get('vbios')} power cap {i['gpu'].get('power_cap_w')} W\n")
print('## Calibration (xtx prof-calib)\n')
print('```'); print('\n'.join(l for l in rd('calib.log').splitlines() if l.startswith('prof-calib'))); print('```\n')
print('## Method and overhead\n')
print('Stamp kernel after every launch (graphs kept). attributed = kernel time + one boundary; unprof = the same work '
      'without the profiler (hip events or wall, see "how"); prof = profiled wall. att/unp ~ 1 means the per-launch '
      'times add up to the real unprofiled time; over = prof - unprof (the stamps themselves: launches x d0).\n')
def seg_rows(v):
    for s in v['segments']:
        yield s
for name, v in profs.items():
    m = v['method']; t = v['telemetry']['all']
    print(f"### {name}\n")
    print(f"d0 {m['d0_us']} us, boundary {m['boundary_us']} us, read ceiling {m['read_ceiling_gbs']} GB/s ({m['read_ceiling_src']}), "
          f"WMMA {m['wmma_peak_tflops']} TFLOP/s ({m['wmma_peak_src']}); sclk {t.get('sclk_mhz')} MHz (p10 {t.get('sclk_p10')}, p90 {t.get('sclk_p90')}), "
          f"power {t.get('power_w')} W; dropped log words {m.get('dropped_words')}\n")
    print('| segment | calls | launches | attributed ms | unprof ms | prof ms | att/unp | over ms | expected over ms | sclk MHz |')
    print('|---|---|---|---|---|---|---|---|---|---|')
    for s in seg_rows(v):
        f = lambda x: '-' if x is None else x
        print(f"| {s['label']} | {s['calls']} | {s['launches_per_call']} | {s['attributed_ms_per_call']} | {f(s['unprof_ms_per_call'])} | {f(s['prof_ms_per_call'])} | "
              f"{f(s['attributed_vs_unprof'])} | {f(s['prof_overhead_ms'])} | {s['expected_stamp_overhead_ms']} | {(s.get('telemetry') or {}).get('sclk_mhz', '-')} |")
    print()
    print('Targets and headroom (us per call; lb = bytes / read ceiling or flops / WMMA peak; budget = launches x boundary):\n')
    print('| segment | phase | launches | measured | lb | budget | target | headroom | kernel excess | GB/s |')
    print('|---|---|---|---|---|---|---|---|---|---|')
    for tg in v['targets']:
        T = tg['total']
        if T['launches'] < 2:
            continue
        print(f"| **{tg['seg']}** | total | {T['launches']} | {T['measured_us']} | {T['lb_us']} | {T['boundary_budget_us']} | {T['target_us']} | "
              f"**{T['headroom_us']}** ({100 * T['headroom_us'] / max(T['measured_us'], 1e-9):.0f}%) | | |")
        for p in tg['phases']:
            print(f"| | {p['phase']} | {p['launches']} | {p['measured_us']} | {p['lb_us']} | {p['boundary_budget_us']} | {p['target_us']} | {p['headroom_us']} | {p.get('kernel_excess_us', '')} | {p.get('achieved_gbs', '')} |")
    print()
    for k, n in v.get('notes', {}).items():
        if k in ('eager_vs_graph', 'identity_profiled_vs_unprofiled', 'wall_unprofiled_vs_profiled', 'loop_round_wall_ms'):
            print(f"- note {k}: `{json.dumps(n if k != 'wall_unprofiled_vs_profiled' else {x: n[x] for x in n if x != 'passes'})[:600]}`")
    hs = v.get('host', {})
    for k, h in hs.items():
        print(f"- host {k}: n {h.get('n')} p50 {h.get('p50_us')} us mean {h.get('mean_us')} us")
    print()
print('## Checks\n')
for f in sorted(glob.glob(f'{O}/sc_*.log')):
    l = [x for x in open(f, errors='replace') if 'bit-identical' in x]
    print(f"- {os.path.basename(f)}: {l[0].strip() if l else 'NO identity line (failed?)'}")
for x in open(f'{O}/gen_ident.log', errors='replace') if os.path.exists(f'{O}/gen_ident.log') else []:
    if x.startswith('profiler identity') or x.startswith('profiler wall') or 'IDENTITY FAILURE' in x:
        print(f"- gen_ident: {x.strip()}")
for x in open(f'{O}/pp_depth.log', errors='replace') if os.path.exists(f'{O}/pp_depth.log') else []:
    if '(profiled)' in x:
        print(f"- pp_depth: {x.strip()}")
for c in ('serve_unprof', 'serve_prof'):
    for x in rd(f'rp_{c}.log').splitlines():
        if x.startswith('{'):
            try:
                s = json.loads(x)
                print(f"- replay {c}: turns {s.get('turns')} errors {s.get('errors')} tg {s.get('tg_tps') and round(s['tg_tps'], 1)} tok/s pp {s.get('pp_tps') and round(s['pp_tps'])} tok/s draft acc {s.get('draft_acc') and round(s['draft_acc'], 3)}")
            except Exception:
                pass
print()
print('## Anomalies (warn: all; info: counts per kind, details in the .txt / JSON)\n')
for name, v in profs.items():
    an = v.get('anomalies', [])
    warns = [a for a in an if a.get('severity') == 'warn']
    kinds = {}
    for a in an:
        if a.get('severity') != 'warn':
            kinds[a['kind']] = kinds.get(a['kind'], 0) + 1
    print(f"### {name}: {len(warns)} warn, info {kinds}\n")
    for a in warns[:60]:
        ctx = ' | '.join(str(a[k]) for k in ('seg', 'phase', 'layer', 'role', 'kernel') if a.get(k) is not None)
        print(f"- [{a['kind']}] {ctx}: {a.get('detail')}")
    print()
for name, v in profs.items():
    fits = v.get('kv_depth_fit', [])
    if fits:
        print(f"### attention time vs depth ({name})\n")
        for f in fits:
            print(f"- {f['seg']} {f['kernel']} T={f['ntok']}: {f['intercept_us']} us + {f['us_per_1k_keys']} us per 1k keys (depth {f['depth_min']}..{f['depth_max']}, short-depth p50 {f['short_depth_p50_us']} us, floor {f['latency_floor_us']} us)")
        print()
PYEOF
log "summary: $O/summary.md"

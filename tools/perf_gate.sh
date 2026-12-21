#!/usr/bin/env bash
# Tier 3: performance regression gate. Per depth (4096 / 34816 / 130000 tokens) one `xtx decode-bench` process measures
# cold prefill, warm prefill (median of 3 repetitions), plain greedy decode and MTP2 decode (128 tokens each) and the
# TTFT (cold prefill time). ROUNDS rounds (default 3), depths alternating inside each round, medians written to JSON and
# compared with tools/ref/perf_baseline.json by tools/perf_gate.py: warm prefill, plain decode and MTP2 decode fail below
# -3 % and warn below -1.5 %; cold prefill and TTFT only warn, below -10 % (their run-to-run noise is 4 to 27 %).
#
# Usage: tools/perf_gate.sh [--wait S] [--rounds N] [--depths "4096 34816 130000"] [--tree DIR] [--bin PATH] [--ids FILE]
#                           [--out DIR] [--write-baseline] [--no-compare] [--fail PCT] [--warn PCT] [--cold-warn PCT]
#                           [--bench-args "ARGS"] [-- ENV=VAL ...]
#   --tree DIR         build tree of the measured build (default: this repository): binary DIR/--bin, kernels DIR/kernels,
#                      working directory DIR (DIR/run.sh). The token file is copied into DIR when it is not there.
#   --no-compare       measure and write OUT/perf.json only (tools/ab_compare.sh uses this)
#   --fail / --warn    limits of pp_warm, tg_plain, tg_mtp2 in % (default 3 / 1.5)
#   --cold-warn PCT    warning limit of pp_cold and ttft_s in % (default 10; these two never fail)
#   --ids FILE         token ids (one per line or space separated, >= 130k tokens; default out/q6w/ids128k.txt, the file
#                      of the historical windows). The baseline records its md5: results on another file are not comparable.
#   --bench-args "ARGS"  extra arguments for `xtx decode-bench` (for example "-ctk f16 -ctv q8_0" to pin the KV cache type)
#   --write-baseline   store this run as tools/ref/perf_baseline.json (explicit only; never done silently)
#   ENV=VAL            extra environment of every run (A/B of switches)
#   --profile P        tool profile of another model (tools/profiles/P.sh, C5): its decode-bench command, depths, token
#                      ids and baseline (PROF_PERF_BASE); no MTP2 metric
# Exit: 0 pass (warnings allowed), 1 regression, 2 run error, 3 GPU busy. Runtime: about 18 min for 3 rounds (one round of
# the three depths: 63 s + 97 s + 202 s).
# Before trusting a number: no other GPU load (tools/gpu_wait.sh refuses to start otherwise), default clocks.
set -uo pipefail
cd "$(dirname "$0")/.."
. tools/env.sh
. tools/gpu_wait.sh
. tools/tree_lib.sh
BARGS=; WAIT=0; ROUNDS=3; DEPTHS="4096 34816 130000"; BIN=./target/release/xtx; IDS=out/q6w/ids128k.txt; OUT=out/gate/perf-$(date +%Y%m%d-%H%M%S)
WRITE=0; FAIL=3; WARN=1.5; COLD=10; TREE=$PWD; COMPARE=1; PROFILE=; DEPTHSARG=; IDSARG=; EXTRA=()
while [ $# -gt 0 ]; do case "$1" in
  --wait) WAIT=$2; shift 2;; --rounds) ROUNDS=$2; shift 2;; --depths) DEPTHSARG=$2; shift 2;; --profile) PROFILE=$2; shift 2;; --bin) BIN=$2; shift 2;; --bench-args) BARGS=$2; shift 2;; --ids) IDSARG=$2; shift 2;;
  --out) OUT=$2; shift 2;; --write-baseline) WRITE=1; shift;; --fail) FAIL=$2; shift 2;; --warn) WARN=$2; shift 2;;
  --cold-warn) COLD=$2; shift 2;; --tree) TREE=$2; shift 2;; --no-compare) COMPARE=0; shift;;
  --) shift; EXTRA=("$@"); break;; *) echo "unknown option $1" >&2; exit 2;; esac; done
BASE=tools/ref/perf_baseline.json
if [ -n "$PROFILE" ]; then
  . tools/profiles/$PROFILE.sh || exit 2
  DEPTHS=$PROF_PERF_DEPTHS; BASE=$PROF_PERF_BASE
  [ -n "$IDSARG" ] || { IDS=$PROF_IDS; prof_ids || exit 2; }
fi
[ -n "$DEPTHSARG" ] && DEPTHS=$DEPTHSARG
[ -n "$IDSARG" ] && IDS=$IDSARG
TREE=$(realpath "$TREE"); BIN=${BIN#./}
[ -f "$IDS" ] || { echo "no token file $IDS (--ids FILE: >= 130k token ids of real text)" >&2; exit 2; }
case "$IDS" in /*) echo "--ids must be a path inside the repository (relative): the container sees only the tree" >&2; exit 2;; esac
tree_prep "$TREE" "$BIN" "$IDS" || exit 2
GITREV=$(git -C "$TREE" rev-parse --short HEAD 2>/dev/null || echo unknown)$(git -C "$TREE" diff --quiet HEAD -- src kernels 2>/dev/null || echo '+dirty')
mkdir -p "$OUT"
gpu_wait ${PROF_VRAM_MB:-23000} "$WAIT" || exit 3
IDS_MD5=$(md5sum "$IDS" | cut -c1-12)
echo "perf gate: $GITREV tree $TREE bin $BIN (md5 $(md5sum "$TREE/$BIN" | cut -c1-12)), ids $IDS ($IDS_MD5), rounds $ROUNDS, depths $DEPTHS, env ${EXTRA[*]:-default}"
echo "GPU: $(gpu_status)"
for r in $(seq 1 "$ROUNDS"); do for d in $DEPTHS; do
  f=$OUT/d${d}_r$r.txt
  t0=$SECONDS
  if [ -n "$PROFILE" ]; then
    # shellcheck disable=SC2046
    (cd "$TREE" && timeout 1500 ./run.sh env ${EXTRA[@]+"${EXTRA[@]}"} $BIN $(prof_perf_cmd "$IDS" "$d") $BARGS) > "$f" 2>&1
  else
  (cd "$TREE" && timeout 1500 ./run.sh env ${EXTRA[@]+"${EXTRA[@]}"} $BIN decode-bench "$XTX_Q4_MODEL" --ctx 133120 --budget-mb 23500 --ple on --n 128 \
    --tokens-file "/w/$IDS" --prompt-len "$d" --ub 2048 --runs 1 --pp-reps 3 --mtp 2 $BARGS) > "$f" 2>&1
  fi
  rc=$?
  if grep -qi 'out of memory' "$f"; then echo "d$d r$r: hipMalloc out of memory: the GPU is busy (another process), not an engine bug" >&2; exit 3; fi
  [ $rc -eq 0 ] || { echo "d$d r$r: decode-bench failed (rc $rc), see $f" >&2; tail -3 "$f" >&2; exit 2; }
  echo "d$d r$r ($((SECONDS - t0)) s): cold $(grep '^prefill:' "$f" | grep -o 'in [0-9.]* s ([0-9.]* tok/s') warm $(grep '^prefill reps' "$f" | grep -o 'median [0-9.]* tok/s') plain $(grep '^decode ' "$f" | grep -o '[0-9.]* tok/s' | tail -1) mtp2 $(grep '^MTP2 decode' "$f" | grep -o '[0-9.]* tok/s' | head -1)"
done; done
python3 tools/perf_gate.py parse "$OUT/perf.json" "$OUT"/d*_r*.txt || exit 2
python3 - "$OUT/perf.json" "$IDS_MD5" "$GITREV" "${EXTRA[*]:-}" "$ROUNDS" "$(realpath --relative-to="$PWD" "$TREE")" "$BARGS" <<'PY'
import json, sys, datetime
p, md5, sha, env, rounds, tree, bargs = sys.argv[1:]
j = json.load(open(p)); j.update({"ids_md5": md5, "git": sha, "env": env, "rounds": int(rounds), "tree": tree, "bench_args": bargs,
                                  "date": datetime.date.today().isoformat()})
json.dump(j, open(p, "w"), indent=1)
PY
if [ $WRITE -eq 1 ]; then cp "$OUT/perf.json" "$BASE"; echo "baseline written: $BASE"; exit 0; fi
[ $COMPARE -eq 1 ] || exit 0
[ -f "$BASE" ] || { echo "no baseline $BASE: run with --write-baseline first" >&2; exit 2; }
BMD5=$(python3 -c "import json;print(json.load(open('$BASE')).get('ids_md5',''))")
[ "$BMD5" = "$IDS_MD5" ] || { echo "token file differs from the baseline's ($IDS_MD5 vs $BMD5): not comparable" >&2; exit 2; }
python3 tools/perf_gate.py compare "$OUT/perf.json" "$BASE" --fail "$FAIL" --warn "$WARN" --cold-warn "$COLD"

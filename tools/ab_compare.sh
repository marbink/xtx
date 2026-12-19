#!/usr/bin/env bash
# A/B speed and numerics comparison of two build trees in one free-GPU window (refactor safety, docs/TESTING.md).
# The same measurement as tools/perf_gate.sh (one `xtx decode-bench` process per depth: cold prefill = TTFT, warm prefill
# median of 3, plain decode 128 tokens, MTP2 decode 128 tokens) on a reference build and a new build, with identical
# settings (KV cache -ctk f16 -ctv q8_0, --mtp 2, the same token file and environment), ALTERNATING: round 1 reference,
# round 1 new, round 2 reference, ... The table shows the median of the rounds, the delta and the noise of each build.
# MTP2: the text-independent figure is ms per round (decode-bench has no n-gram drafts: every round has 2 drafts);
# acceptance and tokens per round are information (decode-bench drafts on its own text, which changes with the numerics).
# Then the KL of the new build against the reference build at 4096 tokens (q4-forward logits of the last 64 positions, as
# tools/kl_gate.sh; KL 0 and bit-identical logits = the same numerics) and, with --ident, the identity gate hash of both.
#
# Usage: tools/ab_compare.sh --ref-tree DIR [--new-tree DIR] [--quick | --full] [--rounds N] [--wait S] [--out DIR]
#                            [--bench-args "ARGS"] [--ident] [--no-kl] [--fail PCT] [--warn PCT] [--cold-warn PCT] [-- ENV=VAL ...]
#   --ref-tree DIR   build tree of the reference build (for example a git worktree of main under out/, built with its own
#                    ./build.sh). See tools/tree_lib.sh: the tool copies the token file (real copy) and tools/env.local.sh
#                    into the tree when they are missing.
#   --new-tree DIR   build tree of the new build (default: this repository)
#   --quick          depth 4096 only, 2 rounds (default): about 6 min (one 4096 run is about 63 s, the KL step 2 min)
#   --full           depths 4096, 34816 and 130000, 3 rounds, and --ident: about 45 min (one round of the three depths is
#                    about 6 min per build)
#   --rounds N       alternating rounds (default 2 with --quick, 3 with --full); the median of the rounds is compared
#   --ident          also the identity gate (tools/ident_gate.sh --quick, 21 prompts, run A) of both builds: +5 min
#   --no-kl          no KL step
#   --bench-args     extra decode-bench arguments for both builds (added after -ctk f16 -ctv q8_0)
#   --fail / --warn / --cold-warn   limits of the verdict (tools/ab_compare.py; defaults 3 / 1.5 / 10 %)
#   ENV=VAL          extra environment of every run of both builds
# Output: OUT (default out/ab/<date>, inside this repository): ref/ and new/ (logs and perf.json), kl.json, table.txt.
# Exit: 0 pass (warnings allowed), 1 the new build is slower (FAIL) or its numerics changed, 2 run error, 3 GPU busy.
set -uo pipefail
HERE=$(cd "$(dirname "$0")/.." && pwd)
cd "$HERE"
. tools/env.sh
. tools/gpu_wait.sh
. tools/tree_lib.sh
REFT=; NEWT=$HERE; DEPTHS=4096; ROUNDS=; WAIT=0; OUT=out/ab/$(date +%Y%m%d-%H%M%S); BX=; IDENT=0; KL=1; LIM=(); EXTRA=()
BIN=target/release/xtx; IDS=out/q6w/ids128k.txt
while [ $# -gt 0 ]; do case "$1" in
  --ref-tree) REFT=$2; shift 2;; --new-tree) NEWT=$2; shift 2;; --quick) DEPTHS=4096; shift;;
  --full) DEPTHS="4096 34816 130000"; IDENT=1; shift;; --rounds) ROUNDS=$2; shift 2;; --wait) WAIT=$2; shift 2;;
  --out) OUT=$2; shift 2;; --bench-args) BX=$2; shift 2;; --ident) IDENT=1; shift;; --no-kl) KL=0; shift;;
  --fail|--warn|--cold-warn) LIM+=("$1" "$2"); shift 2;; --) shift; EXTRA=("$@"); break;;
  *) echo "unknown option $1" >&2; exit 2;; esac; done
[ -n "$REFT" ] || { sed -n 2,28p "$0"; exit 2; }
[ -n "$ROUNDS" ] || { [ "$DEPTHS" = 4096 ] && ROUNDS=2 || ROUNDS=3; }
REFT=$(realpath "$REFT"); NEWT=$(realpath "$NEWT")
case "$OUT" in /*) ;; *) OUT=$HERE/$OUT;; esac
case "$OUT" in "$HERE"/*) ;; *) echo "--out must be inside this repository (the KL step reads it in this repository's container)" >&2; exit 2;; esac
[ "$REFT" != "$NEWT" ] || echo "note: reference and new tree are the same directory (noise measurement)"
tree_prep "$REFT" "$BIN" "$IDS" || exit 2
tree_prep "$NEWT" "$BIN" "$IDS" || exit 2
BARGS="-ctk f16 -ctv q8_0 $BX"
mkdir -p "$OUT/ref" "$OUT/new"
gpu_wait 23000 "$WAIT" || exit 3
{
echo "A/B: reference $REFT ($(tree_id "$REFT" "$BIN")), new $NEWT ($(tree_id "$NEWT" "$BIN"))"
echo "     depths $DEPTHS, $ROUNDS alternating rounds, bench args $BARGS, env ${EXTRA[*]:-default}, out $OUT; GPU: $(gpu_status)"
} | tee "$OUT/header.txt"
T0=$SECONDS
side_tree() { [ "$1" = ref ] && echo "$REFT" || echo "$NEWT"; }
# ---------------------------------------------------------------- speed: alternating rounds (tools/perf_gate.sh --no-compare)
for r in $(seq 1 "$ROUNDS"); do
  for side in ref new; do
    echo "--- round $r/$ROUNDS: $side ($((SECONDS - T0)) s)"
    tools/perf_gate.sh --tree "$(side_tree $side)" --bin "$BIN" --ids "$IDS" --rounds 1 --depths "$DEPTHS" --bench-args "$BARGS" \
      --out "$OUT/$side-r$r" --no-compare --wait $((WAIT + 120)) -- ${EXTRA[@]+"${EXTRA[@]}"} > "$OUT/$side-r$r.log" 2>&1
    rc=$?
    grep -E '^d[0-9]+ r1' "$OUT/$side-r$r.log" | sed "s/^/  /"
    [ $rc -eq 0 ] || { tail -5 "$OUT/$side-r$r.log" >&2; [ $rc -eq 3 ] && exit 3; exit 2; }
    for d in $DEPTHS; do cp "$OUT/$side-r$r/d${d}_r1.txt" "$OUT/$side/d${d}_r$r.txt"; done
  done
done
for side in ref new; do
  python3 tools/perf_gate.py parse "$OUT/$side/perf.json" "$OUT/$side"/d*_r*.txt > /dev/null || exit 2
  # the settings of the build (git, tree, token file md5, env, bench args) from its first round
  python3 - "$OUT/$side/perf.json" "$OUT/$side-r1/perf.json" "$ROUNDS" <<'PY' || exit 2
import json, sys
p, first, rounds = sys.argv[1:]
j, f = json.load(open(p)), json.load(open(first))
for k in ("git", "tree", "ids_md5", "env", "bench_args", "date"): j[k] = f.get(k)
j["rounds"] = int(rounds)
json.dump(j, open(p, "w"), indent=1)
PY
done
# ---------------------------------------------------------------- KL at 4096 tokens: new against reference
KLARG=()
if [ $KL -eq 1 ]; then
  echo "--- KL at 4096 tokens ($((SECONDS - T0)) s)"
  head -c 3000000 "$IDS" | tr -s ' \n' '\n\n' | head -n 4096 | tr '\n' ' ' > "$OUT/ids_4096.txt"
  STAMP=$(basename "$OUT")
  for side in ref new; do
    t=$(side_tree $side); w=out/ab/kl-$STAMP-$side
    mkdir -p "$t/out/ab"; cp "$OUT/ids_4096.txt" "$t/out/ab/kl-$STAMP-ids.txt"; rm -rf "${t:?}/$w"; mkdir -p "$t/$w"
    (cd "$t" && timeout 900 ./run.sh env ${EXTRA[@]+"${EXTRA[@]}"} "$BIN" q4-forward "$XTX_Q4_MODEL" --tokens-file "/w/out/ab/kl-$STAMP-ids.txt" \
       --last 64 --ctx 4352 --budget-mb 23500 --ple on --ub 2048 --dump "/w/$w" $BARGS) > "$OUT/kl_$side.log" 2>&1
    rc=$?
    grep -qi 'out of memory' "$OUT/kl_$side.log" && { echo "hipMalloc out of memory: the GPU is busy" >&2; exit 3; }
    [ $rc -eq 0 ] && [ -s "$t/$w/logits.f32" ] || { echo "q4-forward ($side) failed: $OUT/kl_$side.log" >&2; tail -3 "$OUT/kl_$side.log" >&2; exit 2; }
    mkdir -p "$OUT/kl_$side"; [ "$t/$w" = "$OUT/kl_$side" ] || cp "$t/$w/logits.f32" "$OUT/kl_$side/logits.f32"
  done
  K=$(./run.sh python3 tools/kl_compare.py compare "/w/${OUT#"$HERE"/}/kl_ref" "/w/${OUT#"$HERE"/}/kl_new" "/w/${OUT#"$HERE"/}/ids_4096.txt" 2>/dev/null | tail -1)
  BI=false; cmp -s "$OUT/kl_ref/logits.f32" "$OUT/kl_new/logits.f32" && BI=true
  python3 -c "import json,sys; k=json.loads(sys.argv[1]); k['bit_identical']=$( [ $BI = true ] && echo True || echo False ); json.dump(k,open(sys.argv[2],'w'))" "$K" "$OUT/kl.json" \
    || { echo "kl_compare failed: $K" >&2; exit 2; }
  KLARG=(--kl "$OUT/kl.json")
fi
# ---------------------------------------------------------------- identity gate hash of both builds (optional)
IDARG=()
if [ $IDENT -eq 1 ]; then
  for side in ref new; do
    echo "--- identity gate ($side, run A, $((SECONDS - T0)) s)"
    tools/ident_gate.sh --tree "$(side_tree $side)" --bin "$BIN" --quick --gen-args "-ctk f16 -ctv q8_0" --out "$OUT/ident_$side" \
      --wait $((WAIT + 120)) -- ${EXTRA[@]+"${EXTRA[@]}"} > "$OUT/ident_$side.log" 2>&1
    rc=$?; [ $rc -eq 3 ] && exit 3
    grep -q '^run A' "$OUT/ident_$side.log" || { tail -5 "$OUT/ident_$side.log" >&2; exit 2; }
  done
  python3 - "$OUT" <<'PY' || exit 2
import json, re, sys
o = sys.argv[1]
h = {s: re.search(r"^run A .*hash (\w+)", open(f"{o}/ident_{s}.log").read(), re.M).group(1) for s in ("ref", "new")}
json.dump(h, open(f"{o}/ident.json", "w"))
PY
  IDARG=(--ident "$OUT/ident.json")
fi
echo "--- done in $((SECONDS - T0)) s"
python3 tools/ab_compare.py "$OUT/ref/perf.json" "$OUT/new/perf.json" ${KLARG[@]+"${KLARG[@]}"} ${IDARG[@]+"${IDARG[@]}"} ${LIM[@]+"${LIM[@]}"} | tee "$OUT/table.txt"
exit "${PIPESTATUS[0]}"

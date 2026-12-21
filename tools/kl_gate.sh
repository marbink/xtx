#!/usr/bin/env bash
# KL check (part of Tier 3): teacher-forced logits of the last 64 positions of a 4096- and a 34816-token prompt
# (q4-forward prefill path, default switches) against a reference.
#   capture   writes the reference of THIS build: full logits in $KL_REF_DIR (default out/kl_ref, local, ~64 MB per depth,
#             not in git) and a compact summary (top-1 ids, NLL, and the KL of the default path against the exact-epilogue
#             path XTX_Q4_F16EPI=0) in tools/ref/kl_ref.json (in git)
#   check     runs the current build and compares: KL against the local reference logits (if present) and top-1 / NLL
#             against tools/ref/kl_ref.json. Fail: KL mean > KL_FAIL (default 0.002, half the known cost of F16EPI) or top-1
#             agreement < 98 % or NLL worse by > 0.01 nats. A bit-identical build gives KL 0 and top-1 100 %.
# Usage: tools/kl_gate.sh capture|check [--wait S] [--bin PATH] [--ids FILE] [--profile P] [-- ENV=VAL ...]
#   --profile P  tool profile of another model (tools/profiles/P.sh, C5): its forward command, depths, token ids,
#                vocabulary, local reference directory and summary file
# Exit: 0 pass, 1 fail, 2 run error, 3 GPU busy. Runtime: about 1 min (check), 2 min (capture).
set -uo pipefail
cd "$(dirname "$0")/.."
. tools/env.sh
. tools/gpu_wait.sh
MODE=${1:-}; shift || true
WAIT=0; BIN=./target/release/xtx; IDS=out/q6w/ids128k.txt; IDSARG=; PROFILE=; EXTRA=()
KL_REF_ENV=${KL_REF_DIR:-}; KL_REF_DIR=${KL_REF_DIR:-out/kl_ref}; KL_FAIL=${KL_FAIL:-0.002}
while [ $# -gt 0 ]; do case "$1" in
  --wait) WAIT=$2; shift 2;; --bin) BIN=$2; shift 2;; --ids) IDSARG=$2; shift 2;; --profile) PROFILE=$2; shift 2;; --) shift; EXTRA=("$@"); break;;
  *) echo "unknown option $1" >&2; exit 2;; esac; done
[ "$MODE" = capture ] || [ "$MODE" = check ] || { sed -n 2,15p "$0"; exit 2; }
DEPTHS="4096 34816"; KLJSON=tools/ref/kl_ref.json; VOC=
if [ -n "$PROFILE" ]; then
  . tools/profiles/$PROFILE.sh || exit 2
  [ -n "$IDSARG" ] || { IDS=$PROF_IDS; prof_ids || exit 2; }
  DEPTHS=$PROF_KL_DEPTHS; KLJSON=$PROF_KL_JSON; VOC="--vocab $PROF_VOCAB"; KL_REF_DIR=${KL_REF_ENV:-$PROF_KL_REF_DIR}
fi
[ -n "$IDSARG" ] && IDS=$IDSARG
[ -x "$BIN" ] && [ -f "$IDS" ] || { echo "need $BIN and $IDS" >&2; exit 2; }
gpu_wait ${PROF_VRAM_MB:-23000} "$WAIT" || exit 3
OUT=out/gate/kl-$(date +%Y%m%d-%H%M%S); mkdir -p "$OUT"
PY="./run.sh python3"
fwd() {  # fwd N DIR [ENV...]: dump the logits of the last 64 positions of the first N tokens
  local n=$1 dir=$2; shift 2
  local cmd="q4-forward $XTX_Q4_MODEL --tokens-file /w/$OUT/ids_$n.txt --last 64 --ctx $((n + 256)) --budget-mb 23500 --ple on --ub 2048 --dump /w/$dir"
  [ -n "$PROFILE" ] && cmd=$(prof_kl_cmd "/w/$OUT/ids_$n.txt" "$n" "/w/$dir")
  [ "${FWD_ALT:-0}" = 1 ] && cmd=$(prof_kl_cmd_alt "/w/$OUT/ids_$n.txt" "$n" "/w/$dir")
  head -c 3000000 "$IDS" | tr -s ' \n' '\n\n' | head -n "$n" | tr '\n' ' ' > "$OUT/ids_$n.txt"
  rm -rf "$dir"; mkdir -p "$dir"
  # shellcheck disable=SC2086
  timeout 1500 ./run.sh env "$@" ${EXTRA[@]+"${EXTRA[@]}"} $BIN $cmd > "$dir.log" 2>&1
  local rc=$?
  grep -qi 'out of memory' "$dir.log" && { echo "hipMalloc out of memory: GPU busy" >&2; exit 3; }
  [ $rc -eq 0 ] && [ -s "$dir/logits.f32" ] || { echo "${cmd%% *} failed ($dir.log)" >&2; tail -3 "$dir.log" >&2; exit 2; }
}
FAILED=0
if [ "$MODE" = capture ]; then
  echo "{" > "$OUT/kl_ref.json"; first=1
  if [ -n "$PROFILE" ]; then
    # profile: the summary per depth; at the first depth also the KL of the profile's alternative path (prof_kl_cmd_alt)
    for n in $DEPTHS; do
      fwd $n "$KL_REF_DIR/$n" XTX_KL=ref
      cp "$OUT/ids_$n.txt" "$KL_REF_DIR/ids_$n.txt"
      S=$($PY tools/kl_compare.py summary "/w/$KL_REF_DIR/$n" "/w/$OUT/ids_$n.txt" $VOC) || exit 2
      X=
      if [ "$n" = "${DEPTHS%% *}" ]; then
        FWD_ALT=1 fwd $n "$OUT/alt_$n"
        E=$($PY tools/kl_compare.py compare "/w/$KL_REF_DIR/$n" "/w/$OUT/alt_$n" "/w/$OUT/ids_$n.txt" $VOC) || exit 2
        X=", \"$PROF_KL_ALT_NAME\": $E"; echo "depth $n: $PROF_KL_ALT_NAME: $E"
      fi
      [ $first -eq 1 ] || echo "," >> "$OUT/kl_ref.json"; first=0
      echo "\"$n\": {\"summary\": $S$X}" >> "$OUT/kl_ref.json"
    done
  else
  for n in 4096 34816; do
    fwd $n "$KL_REF_DIR/$n" XTX_KL=ref
    fwd $n "$OUT/exact_$n" XTX_Q4_F16EPI=0
    cp "$OUT/ids_$n.txt" "$KL_REF_DIR/ids_$n.txt"
    S=$($PY tools/kl_compare.py summary "/w/$KL_REF_DIR/$n" "/w/$OUT/ids_$n.txt")
    E=$($PY tools/kl_compare.py compare "/w/$OUT/exact_$n" "/w/$KL_REF_DIR/$n" "/w/$OUT/ids_$n.txt")
    [ $first -eq 1 ] || echo "," >> "$OUT/kl_ref.json"; first=0
    echo "\"$n\": {\"summary\": $S, \"default_vs_exact_epilogue\": $E}" >> "$OUT/kl_ref.json"
    echo "depth $n: default path vs XTX_Q4_F16EPI=0: $E"
  done
  fi
  echo ", \"git\": \"$(git rev-parse --short HEAD)\", \"ids_md5\": \"$(md5sum "$IDS" | cut -c1-12)\", \"date\": \"$(date -u +%F)\"}" >> "$OUT/kl_ref.json"
  python3 -m json.tool "$OUT/kl_ref.json" > "$KLJSON" && echo "wrote $KLJSON and $KL_REF_DIR/"
  exit 0
fi
# shellcheck disable=SC2086
for n in $DEPTHS; do
  fwd $n "$OUT/cur_$n"
  python3 -c "import json;json.dump(json.load(open('$KLJSON'))['$n']['summary'],open('$OUT/sum_$n.json','w'))"
  C=$($PY tools/kl_compare.py check-summary "/w/$OUT/sum_$n.json" "/w/$OUT/cur_$n" "/w/$OUT/ids_$n.txt" $VOC)
  echo "depth $n vs stored summary: $C"
  python3 - "$C" <<'PY' || FAILED=1
import json, sys
c = json.loads(sys.argv[1])
ok = c["top1_pct"] >= 98.0 and c["nll_cur"] - c["nll_ref"] <= 0.01
print("  top-1 / NLL:", "ok" if ok else "FAIL"); sys.exit(0 if ok else 1)
PY
  if [ -s "$KL_REF_DIR/$n/logits.f32" ]; then
    K=$($PY tools/kl_compare.py compare "/w/$KL_REF_DIR/$n" "/w/$OUT/cur_$n" "/w/$OUT/ids_$n.txt" $VOC)
    echo "depth $n vs local reference logits: $K"
    python3 - "$K" "$KL_FAIL" <<'PY' || FAILED=1
import json, sys
k = json.loads(sys.argv[1]); lim = float(sys.argv[2])
ok = k["kl_mean"] <= lim
print(f"  KL mean {k['kl_mean']:.6f} (limit {lim}):", "ok" if ok else "FAIL"); sys.exit(0 if ok else 1)
PY
  else
    echo "depth $n: no local reference logits in $KL_REF_DIR/$n (run 'capture' on the baseline build): KL not checked"
  fi
done
[ $FAILED -eq 0 ] && echo "KL CHECK PASS" || echo "KL CHECK FAIL (logs in $OUT)"
exit $FAILED

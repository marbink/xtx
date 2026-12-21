#!/usr/bin/env bash
# Tier 2: greedy identity gate. 21 prompts (tools/m4_prompts/*.txt, tools/q6_prompts/*.txt), 128 greedy tokens each,
# full model on the GPU. Two runs:
#   A  XTX_CHECK=1, --mtp 4 --mtp-force: every verify row is compared with a plain decode step ("N compared, 0 differing")
#   B  the default speculative path (--mtp 2, n-gram drafting on)
# Gate hash = first 8 hex digits of md5 over all "generated text" lines (the historical r14n hash). The tool prints the
# hash of both runs, the per-prompt hashes that differ from tools/ref/ident_gate.ref, and the verify mismatches.
#
# Usage: tools/ident_gate.sh [--wait SECONDS] [--update] [--quick] [--bin PATH] [--out DIR] [-- ENV=VAL ...]
#   --wait S   wait up to S seconds for a free GPU (default 0: check once). The gate needs about 23.5 GB of VRAM.
#   --update   write the result of this build as the new reference (only after you decide that a change is intended)
#   --quick    run A only
#   --gen-args "ARGS"  extra arguments for `xtx generate` in both runs (for example "-ctk f16 -ctv f16" to pin the KV cache type)
#   --ref FILE  reference file (default tools/ref/ident_gate.ref); with --update the new reference is written there
#   --bin P    xtx binary (default ./target/release/xtx; the path must be inside the repository or the --tree)
#   --tree DIR build tree of the tested build (default: this repository; see tools/tree_lib.sh): the runs use DIR/--bin,
#              DIR/kernels and DIR as working directory. The prompt files of DIR must be identical to this repository's.
#   --profile P  tool profile of another model (tools/profiles/P.sh, C5): its generate command, runs A (graph replay)
#              and B (eager), its reference; no verify rows (no speculative decoding)
#   --logs A [B]  no GPU run: evaluate existing logs of runs A and B (checks the gate logic on old logs)
#   ENV=VAL    extra environment for both runs (A/B tests of switches)
# Exit: 0 identical to the reference, 1 mismatch, 2 run error, 3 GPU busy. Runtime: about 2.5 min per run.
set -uo pipefail
cd "$(dirname "$0")/.."
. tools/env.sh
. tools/gpu_wait.sh
. tools/tree_lib.sh
GENX=; REFARG=; PROFILE=; TREE=$PWD; WAIT=0; UPDATE=0; QUICK=0; LOGA=; LOGB=; BIN=./target/release/xtx; OUT=out/gate/ident-$(date +%Y%m%d-%H%M%S); EXTRA=()
while [ $# -gt 0 ]; do case "$1" in
  --wait) WAIT=$2; shift 2;; --update) UPDATE=1; shift;; --quick) QUICK=1; shift;; --gen-args) GENX=$2; shift 2;; --profile) PROFILE=$2; shift 2;; --ref) REFARG=$2; shift 2;; --bin) BIN=$2; shift 2;; --tree) TREE=$2; shift 2;; --out) OUT=$2; shift 2;; --logs) LOGA=$2; shift 2; if [ $# -gt 0 ] && [ "${1#--}" = "$1" ]; then LOGB=$1; shift; fi;;
  --) shift; EXTRA=("$@"); break;; *) echo "unknown option $1" >&2; exit 2;; esac; done
if [ -n "$PROFILE" ]; then . tools/profiles/$PROFILE.sh || exit 2; fi
REF=${REFARG:-${PROF_IDENT_REF:-tools/ref/ident_gate.ref}}
mkdir -p "$OUT"
TREE=$(realpath "$TREE"); BIN=./${BIN#./}
if [ -z "$LOGA" ]; then
  tree_prep "$TREE" "$BIN" || exit 2
  if [ "$TREE" != "$PWD" ]; then
    for f in tools/m4_prompts/*.txt tools/q6_prompts/*.txt; do cmp -s "$f" "$TREE/$f" || { echo "prompt $f differs or is missing in $TREE" >&2; exit 2; }; done
  fi
  gpu_wait ${PROF_VRAM_MB:-23000} "$WAIT" || exit 3
else
  cp "$LOGA" "$OUT/A.txt"; if [ -n "$LOGB" ]; then cp "$LOGB" "$OUT/B.txt"; else QUICK=1; fi
fi
PLIST=$(ls tools/m4_prompts/*.txt tools/q6_prompts/*.txt); PROMPTS=$(echo $PLIST | tr ' ' '\n' | sed 's|^|/w/|' | paste -sd,)
GEN="$BIN generate $XTX_Q4_MODEL --ctx 8192 --budget-mb 23500 --ple on --prompt-file $PROMPTS --auto-chat --n 128 --ignore-eos $GENX"
[ -n "$PROFILE" ] && GEN="$BIN $PROF_IDENT_GEN --prompt-file $PROMPTS $GENX"
echo "identity gate: $(tree_id "$TREE" "$BIN") tree $TREE, env: ${EXTRA[*]:-<default>}, out $OUT"

# per run: total hash, prompt=hash list, verify summary
summ() {
  local f=$1
  TOTAL=$(grep '^generated text' "$f" | md5sum | cut -c1-8)
  NGEN=$(grep -c '^generated text' "$f")
  PER=$(awk '/^=== prompt /{n=$3; sub(/.*\//,"",n); sub(/\.txt:$/,"",n); sub(/:$/,"",n)} /^generated text/{print n}' "$f" | paste -d' ' - <(grep '^generated text' "$f" | while IFS= read -r l; do printf '%s' "$l" | md5sum | cut -c1-8; done))
  VER=$(grep -o '[0-9]* compared, [0-9]* differing' "$f" | sort | uniq -c | sed 's/^ *//' | paste -sd';')
}
run() {
  local tag=$1; shift
  local t0=$SECONDS
  (cd "$TREE" && timeout 1800 ./run.sh env "$@" ${EXTRA[@]+"${EXTRA[@]}"} $GEN_ARGS) > "$OUT/$tag.txt" 2>&1
  local rc=$?
  echo "run $tag: rc=$rc, $((SECONDS - t0)) s"
  if [ $rc -ne 0 ] || grep -q 'hipErrorOutOfMemory\|out of memory' "$OUT/$tag.txt"; then
    grep -qi 'out of memory' "$OUT/$tag.txt" && { echo "run $tag: hipMalloc out of memory: the GPU is busy (another process), not an engine bug" >&2; exit 3; }
    tail -5 "$OUT/$tag.txt" >&2; exit 2
  fi
}
if [ -n "$PROFILE" ]; then [ -z "$LOGA" ] && { GEN_ARGS="$GEN $PROF_IDENT_A"; run A XTX_GATE_RUN=A; }
else [ -z "$LOGA" ] && { GEN_ARGS="$GEN --mtp 4 --mtp-force"; run A XTX_CHECK=1; }; fi
summ "$OUT/A.txt"; A_TOTAL=$TOTAL; A_PER=$PER; A_VER=$VER; A_N=$NGEN
B_TOTAL=$A_TOTAL; B_PER=$A_PER; B_N=$A_N
if [ $QUICK -eq 0 ]; then [ -z "$LOGA" ] && { if [ -n "$PROFILE" ]; then GEN_ARGS="$GEN $PROF_IDENT_B"; else GEN_ARGS="$GEN --mtp 2"; fi; run B XTX_GATE_RUN=B; }; summ "$OUT/B.txt"; B_TOTAL=$TOTAL; B_PER=$PER; B_N=$NGEN; fi
if [ -n "$PROFILE" ]; then echo "run A (profile $PROFILE, graph replay): hash $A_TOTAL, $A_N prompts"; [ $QUICK -eq 0 ] && echo "run B (profile $PROFILE, eager):        hash $B_TOTAL, $B_N prompts"
else
echo "run A (XTX_CHECK, MTP4 forced): hash $A_TOTAL, $A_N prompts, verify: ${A_VER:-none}"
[ $QUICK -eq 0 ] && echo "run B (default MTP2 + n-gram):  hash $B_TOTAL, $B_N prompts"
fi
{ echo "# xtx greedy identity gate reference (tools/ident_gate.sh). Written by --update; edit only by re-running it."
  echo "# build $(git -C "$TREE" rev-parse --short HEAD 2>/dev/null), $(date -u +%Y-%m-%d), env ${EXTRA[*]:-default}"
  echo "hash $A_TOTAL"; echo "$A_PER" | sed 's/^/prompt /'; } > "$OUT/result.ref"
if [ $UPDATE -eq 1 ]; then
  [ "$A_TOTAL" = "$B_TOTAL" ] && { [ -n "$PROFILE" ] || ! echo "$A_VER" | grep -qv ' 0 differing'; } || { echo "refusing --update: runs A and B differ or verify rows differ" >&2; exit 1; }
  cp "$OUT/result.ref" "$REF"; echo "reference updated: $REF (hash $A_TOTAL)"; exit 0
fi
FAIL=0
REF_HASH=$(awk '$1=="hash"{print $2}' "$REF")
[ "$A_N" -eq 21 ] && [ "$B_N" -eq 21 ] || { echo "FAIL: expected 21 generated texts (A $A_N, B $B_N)"; FAIL=1; }
if [ -z "$PROFILE" ]; then
echo "$A_VER" | tr ';' '\n' | grep -v '^$' | grep -qv ' 0 differing' && { echo "FAIL: verify rows differ from plain decode: $A_VER"; FAIL=1; }
echo "$A_VER" | grep -q compared || { echo "FAIL: no verify comparison lines in run A (XTX_CHECK)"; FAIL=1; }
fi
[ "$A_TOTAL" = "$B_TOTAL" ] || { echo "FAIL: run A ($A_TOTAL) and run B ($B_TOTAL) differ: ${PROFILE:+the eager path or }the speculative path changes the output"; FAIL=1; }
if [ "$A_TOTAL" != "$REF_HASH" ]; then
  echo "FAIL: hash $A_TOTAL != reference $REF_HASH ($REF). Prompts that differ:"
  diff <(awk '$1=="prompt"{print $2, $3}' "$REF") <(echo "$A_PER") | grep '^[<>]' | sed 's/^</  reference/; s/^>/  this build/'
  FAIL=1
fi
if [ $FAIL -eq 0 ]; then echo "IDENTITY GATE PASS: $A_TOTAL (21 prompts, ${A_VER})"; else echo "IDENTITY GATE FAIL (logs in $OUT)"; fi
exit $FAIL

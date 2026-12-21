#!/usr/bin/env bash
# tools/model_remove_check.sh NAME [--no-kernels] [--keep]: prove that the support for one model can be deleted cleanly.
# No GPU: the container runs without the GPU devices (hipcc and cargo only). Nothing is pushed; the worktree is detached
# (no branch, no remote ref) and is removed at the end (--keep: keep it).
#
#   1. a temporary git worktree of HEAD in out/model_rm/NAME (commit the work first: uncommitted changes are not in it);
#   2. tools/model_manifest.py strip NAME: delete the paths of manifests/NAME.manifest, the marker lines and blocks
#      ("@model NAME", "@model NAME begin" ... "@model NAME end"), the `lines` patterns, and the manifest;
#   3. tools/model_manifest.py scan NAME: no line of code may name the model (FAIL); source comments (WARN) and docs or
#      data files (INFO) are listed for the manual update (the `doc` lines of the manifest); tools/model_manifest.py refs
#      NAME: no remaining file may link to a deleted model file (docs/models/<name>.md; mark such lines "<!-- @model NAME -->");
#   4. in the dev container without the GPU: cargo build --release with 0 warnings, cargo test --release (Tier 0),
#      kernels/build_kernels.sh and tools/kernel_resources.py check --code against the baseline without the kernels of
#      the code objects that the removal deleted from kernels/build.list (--no-kernels: skip the kernel steps);
#   5. tools/model_lint.sh --enforce (with the model-name check) in the worktree.
# Output: out/model_rm/NAME.log and a PASS / FAIL line per step. Exit 1 when a step fails.
set -o pipefail
cd "$(dirname "$0")/.."
NAME=${1:-}; shift || true
KERN=1; KEEP=0
for a in "$@"; do case "$a" in --no-kernels) KERN=0;; --keep) KEEP=1;; *) echo "unknown option $a" >&2; exit 2;; esac; done
if [ -z "$NAME" ] || [ ! -f "manifests/$NAME.manifest" ]; then
  echo "usage: tools/model_remove_check.sh NAME [--no-kernels] [--keep]   (NAME: $(ls manifests/*.manifest 2>/dev/null | sed 's#manifests/##; s#\.manifest##' | tr '\n' ' '))" >&2
  exit 2
fi
. tools/env.sh
OUT=out/model_rm; WT=$OUT/$NAME; LOG=$OUT/$NAME.log; TGT=$OUT/target-$NAME
mkdir -p "$OUT" "$TGT"
: > "$LOG"
RES=(); FAILED=0
res() { RES+=("$1 $2"); [ "$1" = FAIL ] && FAILED=1; echo "$1 $2" | tee -a "$LOG"; }
cleanup() { [ $KEEP -eq 1 ] || { git worktree remove --force "$WT" >/dev/null 2>&1; rm -rf "$WT"; }; }
trap cleanup EXIT

python3 tools/model_manifest.py show "$NAME" >> "$LOG" 2>&1 || { res FAIL "manifest: manifests/$NAME.manifest (registry line not marked?)"; exit 1; }
git worktree remove --force "$WT" >/dev/null 2>&1; rm -rf "$WT"
git worktree add --detach "$WT" HEAD >> "$LOG" 2>&1 || { res FAIL "worktree"; exit 1; }
echo "worktree $WT at $(git rev-parse --short HEAD)" | tee -a "$LOG"
cp kernels/build.list "$OUT/build.list.before"
python3 tools/model_manifest.py strip "$NAME" --root "$WT" >> "$LOG" 2>&1 || { res FAIL "strip"; exit 1; }
res PASS "strip: $(grep -c '^deleted' "$LOG") paths deleted, $(grep '^stripped' "$LOG" | awk '{s += $3} END {print s + 0}') lines in $(grep -c '^stripped' "$LOG") shared files"

python3 tools/model_manifest.py scan "$NAME" --root "$WT" > "$OUT/$NAME.scan" 2>&1
sc=$?; tail -1 "$OUT/$NAME.scan" | tee -a "$LOG"
grep '^FAIL' "$OUT/$NAME.scan" | head -40 | tee -a "$LOG"
[ $sc -eq 0 ] && res PASS "scan: no code line names $NAME" || res FAIL "scan: code lines still name $NAME (out/model_rm/$NAME.scan)"
python3 tools/model_manifest.py refs "$NAME" --root "$WT" > "$OUT/$NAME.refs" 2>&1
rr=$?; tail -1 "$OUT/$NAME.refs" | tee -a "$LOG"; grep '^FAIL' "$OUT/$NAME.refs" | head -20 | tee -a "$LOG"
[ $rr -eq 0 ] && res PASS "refs: no link to a deleted model file" || res FAIL "refs: links to the deleted model files remain (out/model_rm/$NAME.refs)"

# the kernel baseline without the code objects that the removal deleted from kernels/build.list
python3 - "$OUT/build.list.before" "$WT/kernels/build.list" tools/ref/kernel_resources.json "$WT/out_kernel_ref.json" <<'PY' >> "$LOG"
import json, sys
stems = lambda f: {l.split("|")[0] for l in open(f) if l.strip() and not l.startswith("#") and "|" in l}
gone = stems(sys.argv[1]) - stems(sys.argv[2])
d = json.load(open(sys.argv[3]))
n = len(d["kernels"])
d["kernels"] = {k: v for k, v in d["kernels"].items() if k.split(":")[0] not in gone}
json.dump(d, open(sys.argv[4], "w"), indent=0)
print(f"kernel baseline: {n} -> {len(d['kernels'])} kernels (code objects removed: {sorted(gone) or 'none'})")
PY

KCMD="true"
[ $KERN -eq 1 ] && KCMD='echo "== kernels"; sh kernels/build_kernels.sh > /tmp/kb.log 2>&1 || { tail -20 /tmp/kb.log; echo "KERNEL BUILD FAIL"; exit 13; }
  python3 tools/kernel_resources.py check --code --ref out_kernel_ref.json > /tmp/kr.log 2>&1; r=$?; tail -6 /tmp/kr.log; [ $r -eq 0 ] || exit 14'
docker run --rm --user "$(id -u):$(id -g)" \
  -e HOME=/rh -e CARGO_HOME=/rh/cargo -e RUSTUP_HOME=/rh/rustup -e PATH=/rh/cargo/bin:/usr/bin:/bin:/opt/rocm/bin \
  -e CARGO_TARGET_DIR=/t -e CARGO_NET_OFFLINE=true -v "$PWD/rust-home:/rh" -v "$PWD/$WT:/w" -v "$PWD/$TGT:/t" \
  -v "$XTX_MODELS":/models:ro -w /w "$XTX_IMAGE" bash -c '
  echo "== build"; cargo build --release 2>&1 | tee /tmp/b.log | tail -3; [ ${PIPESTATUS[0]} -eq 0 ] || { grep -E "^error" -A14 /tmp/b.log | head -80; exit 10; }
  w=$(grep -c "^warning" /tmp/b.log); echo "warnings: $w"; [ "$w" -eq 0 ] || { grep -A6 "^warning" /tmp/b.log | head -40; exit 11; }
  echo "== test"; cargo test --release 2>&1 | tee /tmp/t.log | grep -E "^test result|FAILED|panicked|^error" | head -20; [ ${PIPESTATUS[0]} -eq 0 ] || { grep -E "^error|panicked" -A14 /tmp/t.log | head -80; exit 12; }
  w=$(grep -c "^warning" /tmp/t.log); echo "test warnings: $w"; [ "$w" -eq 0 ] || exit 11
  '"$KCMD"'
  exit 0' >> "$LOG" 2>&1
rc=$?
grep -E "^(warnings|test warnings|test result|KERNEL|code hash|[0-9]+ -> [0-9]+ kernels|kernel baseline)" "$LOG" | sed 's/^/  /'
if [ $rc -ne 0 ] && [ $rc -le 12 ]; then sed -n '/^== build/,$p' "$LOG" | grep -E "^error|^warning|panicked" -A14 | head -60; fi
case $rc in
  0) res PASS "build (0 warnings), cargo test$([ $KERN -eq 1 ] && echo ', kernel build, kernel_resources check --code')";;
  10) res FAIL "cargo build (see $LOG)";; 11) res FAIL "compiler warnings (see $LOG)";; 12) res FAIL "cargo test (see $LOG)";;
  13) res FAIL "kernel build (see $LOG)";; 14) res FAIL "kernel_resources check (see $LOG)";; *) res FAIL "container step rc $rc (see $LOG)";;
esac

if bash "$WT/tools/model_lint.sh" --enforce >> "$LOG" 2>&1; then res PASS "model_lint --enforce"; else
  grep -E "^  |MODEL LINT" "$LOG" | tail -15; res FAIL "model_lint --enforce (see $LOG)"; fi

echo "== model_remove_check $NAME: $([ $FAILED -eq 0 ] && echo PASS || echo FAIL)" | tee -a "$LOG"
exit $FAILED

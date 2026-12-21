#!/usr/bin/env bash
# tools/model_lint.sh [--strict] [--list] [--write-baseline] [--ref FILE]: static model-coupling lint (docs/REFACTOR_PLAN.md
# section 5.4, docs/TESTING.md "Model lint"). No GPU, no container: bash + grep, and python3 for the model-name check.
#
# It counts, per file, the lines that name a model or contain a model constant, in the files that are NOT model modules:
#   names      qwen|Qwen|qwen4exp|XTX_Q4_|q4_/q4b_/q4v_ (word start)|PLE|ple_|QSA|indexer|hyper-conn|hc_|nextn|MTP, and the
#              Qwen4 types and modules: Q4, q4model, q4spec, q4batch, q4cmd, q4ple, big4, chat4, grammar4, server4, Engine4, Toks4
#   constants  the Qwen4 shapes 2048 (hidden size, top-k), 8192 (HC x hidden), 12288 (GDN qkvz rows), 9216 (fused QKV rows),
#              257 (router + shared gate rows), 260 / 384 (HC down rows, padded), 640, 520 (as whole numbers)
#              256 (expert count, head dim) is not in the list: it is also a generic tile and block size.
#   imports    "crate::models" in src/core (dependency direction; src/core does not exist yet)
# Scanned: src/**/*.rs and kernels/**/*.{hip,h}, without the model modules, the tests (src/testsuite) and the generated
# src/core/tok/unicode_data.rs. Model modules (allowed to name the model):
#   src/models/** and kernels/models/**
# Generic kernels: kernels/lib and kernels/core must have 0 hits (the kernel names that must stay are in the allow-list).
#   Exception: src/models/qwen4/serve.rs (ex server4.rs) is scanned. After phase P4 it holds only model glue (chat setup,
#   load sequence); it stays in the report so that the numbers stay comparable with the earlier baselines.
# Mixed files (core/serve/http.rs, core/serve/stats.rs, core/prefill.rs, core/kvpool.rs, core/quant/gemv.rs, core/shared.rs,
# kernels/model.h, prefill.hip ...) are counted: these counts are the work that remains (the target is 0 in src/core,
# kernels/core and kernels/lib).
# Model-name check (tools/model_manifest.py lint; part of --enforce and --strict): for each manifests/<name>.manifest with
# `lint strict` (the dense models), a code line that names the model in a shared file must carry the marker "@model <name>"
# (family files: src/models/mod.rs, src/models/dense/*.rs, kernels/models/dense/common, src/testsuite/mod.rs), and in core
# files (src/core, kernels/core, kernels/lib, src/main.rs, the shared src/testsuite files) it is not allowed at all; the
# allow-list below applies. Comments are not checked.
# Model variables (tools/model_manifest.py envdoc; part of --enforce and --strict): for each manifest with `docfile`, every
# XTX_* variable that only the code of the model reads must be named in its model file (docs/models/<name>.md).
# Optional allow-list tools/model_lint.allow: one entry per line, "path:text" (text is a fixed string; a line of that file that
# contains it is not counted), then " # reason". Lines that start with "#" are comments.
#
# Modes:
#   (default)         report: the counts per file and the change against the baseline. Exit 0.
#   --strict          exit 1 when a scanned file has a count above 0 (the final target for all scanned files)
#   --enforce         exit 1 when (a) a file under kernels/ has a count above 0, (b) a file under src/ has a count above its
#                     baseline value, or has hits and no baseline entry (a new file), (c) an import of crate::models is in
#                     src/core. This is the mode of tools/test_all.sh --lint: counts in src can only go down (then write
#                     the baseline), kernels/lib and kernels/core stay at 0.
#   --list            also print each counted line (file:line:text)
#   --write-baseline  write the counts to the baseline (explicit only)
#   --ref FILE        baseline file (default tools/ref/model_lint.txt: "names constants imports path" per line)
set -o pipefail
cd "$(dirname "$0")/.."
STRICT=0; ENFORCE=0; LIST=0; WRITE=0; REF=tools/ref/model_lint.txt
while [ $# -gt 0 ]; do case "$1" in
  --strict) STRICT=1;; --enforce) ENFORCE=1;; --list) LIST=1;; --write-baseline) WRITE=1;; --ref) REF=$2; shift;;
  -h|--help) sed -n 2,41p "$0"; exit 0;; *) echo "unknown option $1" >&2; exit 2;; esac; shift; done

PAT='qwen|Qwen|qwen4exp|XTX_Q4_|\bq4[bv]?_(?!(k(?![a-z])|0|1))|\bPLE\b|\bple_|\bQSA\b|indexer|hyper.?conn|\bhc_|nextn|\bMTP\b'
PAT="$PAT"'|\bQ4\b|\bq4(model|spec|batch|cmd|ple)\b|\b(big4|chat4|grammar4|server4)\b|Engine4|Toks4'
CONST='\b(2048|8192|12288|9216|257|260|384|640|520)\b'
SCAN_IN_MODELS=' src/models/qwen4/serve.rs '
ALLOW=${MODEL_LINT_ALLOW:-tools/model_lint.allow}

files=()
while IFS= read -r f; do
  case "$f" in src/testsuite/*|src/core/tok/unicode_data.rs) continue;; esac
  case "$f" in src/models/*|kernels/models/*) [[ "$SCAN_IN_MODELS" == *" $f "* ]] || continue;; esac
  files+=("$f")
done < <(find src kernels -type f \( -name '*.rs' -o -name '*.hip' -o -name '*.h' \) | sort)

# hits FILE PATTERN: the matching lines (file:line:text), without the allow-listed ones
hits() {
  local out; out=$(grep -nHP "$2" "$1" 2>/dev/null)
  if [ -n "$out" ] && [ -f "$ALLOW" ]; then  # drop a hit when "path:text" of an entry matches (path equal, text contained)
    out=$(printf '%s\n' "$out" | awk 'NR == FNR { if ($0 ~ /^[ \t]*#/ || $0 !~ /:/) next; sub(/[ \t]+#.*$/, ""); i = index($0, ":");
                                                  ap[++n] = substr($0, 1, i - 1); at[n] = substr($0, i + 1); next }
                                       { i = index($0, ":"); f = substr($0, 1, i - 1); r = substr($0, i + 1); t = substr(r, index(r, ":") + 1)
                                         for (k = 1; k <= n; k++) if (ap[k] == f && index(t, at[k])) next; print }' "$ALLOW" -)
  fi
  [ -n "$out" ] && printf '%s\n' "$out"
}

declare -A OLD
if [ -f "$REF" ]; then
  while read -r n c i p; do [[ "$n" =~ ^[0-9]+$ ]] && OLD[$p]="$n $c $i"; done < "$REF"
fi
TN=0; TC=0; TI=0; NF=0; rows=(); VIOL=()
printf '%-28s %6s %6s %6s   %s\n' "file" "names" "consts" "import" "change vs baseline (names consts imports)"
for f in "${files[@]}"; do
  hn=$(hits "$f" "$PAT"); hc=$(hits "$f" "$CONST"); hi=""
  [[ "$f" == src/core/* ]] && hi=$(hits "$f" 'crate::models')
  n=$(printf '%s' "$hn" | grep -c .); c=$(printf '%s' "$hc" | grep -c .); i=$(printf '%s' "$hi" | grep -c .)
  rows+=("$n $c $i $f")
  TN=$((TN + n)); TC=$((TC + c)); TI=$((TI + i))
  [ $((n + c + i)) -gt 0 ] && NF=$((NF + 1))
  d=""
  if [ $ENFORCE -eq 1 ]; then
    if [[ "$f" == kernels/* ]]; then
      [ $((n + c + i)) -gt 0 ] && VIOL+=("$f: $n names, $c constants (kernels/lib and kernels/core must have 0)")
    elif [ -n "${OLD[$f]+x}" ]; then
      read -r on oc oi <<< "${OLD[$f]}"
      { [ "$n" -gt "$on" ] || [ "$c" -gt "$oc" ] || [ "$i" -gt "$oi" ]; } && VIOL+=("$f: $n $c $i above the baseline $on $oc $oi")
    elif [ $((n + c + i)) -gt 0 ]; then VIOL+=("$f: new file with $n names, $c constants, $i imports")
    fi
    [ "$i" -gt 0 ] && VIOL+=("$f: $i import(s) of crate::models in src/core")
  fi
  if [ -n "${OLD[$f]+x}" ]; then
    read -r on oc oi <<< "${OLD[$f]}"
    [ "$on $oc $oi" != "$n $c $i" ] && d="$((n - on)) $((c - oc)) $((i - oi))"
  elif [ ${#OLD[@]} -gt 0 ]; then d="new file"; fi
  [ $((n + c + i)) -gt 0 ] || [ -n "$d" ] && printf '%-28s %6d %6d %6d   %s\n' "$f" "$n" "$c" "$i" "$d"
  if [ $LIST -eq 1 ]; then
    [ -n "$hn" ] && printf '%s\n' "$hn" | sed 's/^/  name  /'
    [ -n "$hc" ] && printf '%s\n' "$hc" | sed 's/^/  const /'
    [ -n "$hi" ] && printf '%s\n' "$hi" | sed 's/^/  import /'
  fi
done
for p in "${!OLD[@]}"; do
  printf '%s\n' "${rows[@]}" | grep -q " $p\$" || printf '%-28s %6s %6s %6s   %s\n' "$p" - - - "gone (was ${OLD[$p]})"
done
echo "total: ${#files[@]} files scanned, $NF with hits; names $TN, constants $TC, imports $TI (lines)"
if [ -f "$REF" ]; then
  read -r bn bc bi < <(awk '$1 ~ /^[0-9]+$/ { n += $1; c += $2; i += $3 } END { print n + 0, c + 0, i + 0 }' "$REF")
  echo "baseline $REF: names $bn, constants $bc, imports $bi; change: names $((TN - bn)), constants $((TC - bc)), imports $((TI - bi))"
fi
if [ $WRITE -eq 1 ]; then
  { echo "# tools/model_lint.sh --write-baseline: lines with model names, model constants, crate::models imports per scanned file"
    echo "# names constants imports path"
    printf '%s\n' "${rows[@]}"; } > "$REF"
  echo "baseline written: $REF"
fi
MN=0
if [ $ENFORCE -eq 1 ] || [ $STRICT -eq 1 ] || [ $LIST -eq 1 ]; then
  python3 tools/model_manifest.py lint || MN=1
  python3 tools/model_manifest.py envdoc || MN=2
fi
if [ $ENFORCE -eq 1 ]; then
  [ $MN -eq 1 ] && VIOL+=("model-name check: a shared file names a dense model without its marker (tools/model_manifest.py lint)")
  [ $MN -eq 2 ] && VIOL+=("model variables: a variable that only the model code reads is not in its model file (tools/model_manifest.py envdoc)")
  if [ ${#VIOL[@]} -gt 0 ]; then
    printf '  %s\n' "${VIOL[@]}" | sort -u
    echo "MODEL LINT FAIL (--enforce): a count went up, or a generic kernel file names a model (see --list)"; exit 1
  fi
  echo "MODEL LINT PASS (--enforce): kernels/lib and kernels/core at 0, src counts not above the baseline, model names marked"; exit 0
fi
if [ $STRICT -eq 1 ] && [ $((TN + TC + TI + MN)) -gt 0 ]; then
  echo "MODEL LINT FAIL (--strict): model names or constants outside the model modules (see --list)"; exit 1
fi
echo "MODEL LINT $([ $STRICT -eq 1 ] && echo PASS || echo "REPORT (not enforced; --strict enforces)")"
exit 0

#!/usr/bin/env bash
# MTP regression suite: speculative decoding (MTP head, n-gram drafts, adaptive draft count) of one build on a fixed
# prompt suite (tools/mtp_prompts/prompts.jsonl, 21 identity-gate prompts + 50 new prompts in 12 categories) and on
# long-context windows (about 4k, 35k and 130k tokens of synthetic text). Compare two result directories with
# tools/mtp_compare.py. See docs/TESTING.md, "MTP suite".
#
# Usage: tools/mtp_gate.sh [--tree DIR] [--out DIR] [--wait S] [--modes LIST] [--configs LIST] [--n N] [--nl N]
#                          [--tf-ref DIR] [--tf-self K] [--cats LIST] [--quick] [--corpus-ids FILE] [-- ENV=VAL ...]
#   --tree DIR     source tree of the build (default: this repository). The binary is DIR/target/release/xtx and its
#                  kernels are DIR/kernels/*.hsaco: every model command runs with DIR as working directory (DIR/run.sh).
#                  For the reference build give the directory of its git worktree.
#   --out DIR      result directory, must be inside --tree (default DIR/out/mtp/<git>-<date>)
#   --wait S       wait up to S seconds for a free GPU (default 0: exit 3 at once when the GPU is busy)
#   --modes LIST   comma list (default check,gen,long,tf,corpus,server):
#     check   XTX_CHECK=1 generate --mtp 3 --mtp-force, N+16 tokens per prompt: every verify row of the speculative
#             path is compared bit for bit with a plain decode step ("X compared, 0 differing"). The plain greedy ids
#             of this run are also the fixed text of the teacher-forced mode.
#     gen     generate N tokens per prompt with each --configs entry; per prompt: drafted, accepted, rounds,
#             tokens/round, ms/round, decode tok/s, n-gram share
#     long    check + gen (configs m2, m3a, a3) on the long-context windows, NL tokens per window
#     tf      teacher-forced (`xtx spec-tf`, needs a build that has it): the token sequences of the check runs of
#             --tf-ref (prompt ids + plain greedy ids of THAT build) are fed to this build with --mtp 2,a3 and the
#             n-gram drafts off. The text is identical for both builds, so the acceptance difference is not confounded
#             by different generated texts. Also K "self" prompts on this build's own check text (--tf-self K): there
#             the teacher-forced counters must equal the generated counters exactly (a check of the method).
#     corpus  teacher-forced on the long synthetic text (or --corpus-ids FILE) at 4 windows of 256 tokens per depth
#             tier ending at 4096, 34816 and 130000 (absolute values for later builds; needs spec-tf)
#     server  tools/mtp_server_check.sh (greedy identity of `xtx serve`: speculative decoding on/off, -np 1/3,
#             sequential/concurrent)
#   --configs LIST generate configurations of the gen mode (default g2,m2,a3,m3a):
#     g2  --mtp 2 (n-gram drafts on: the default path, as run B of the identity gate)
#     m2  --mtp 2, XTX_Q4_NGRAM=0 (MTP head only)
#     a3  --mtp 3 --mtp-adaptive on (the server setting: --spec-draft-n-max 3 --mtp-adaptive on, n-gram on)
#     m3a --mtp 3 --mtp-adaptive on, XTX_Q4_NGRAM=0
#   --n N          generated tokens per short prompt (default 192); --nl N: per long window (default 256)
#   --tf-ref DIR   result directory of the other build (for example the reference build) for the tf mode
#                  (default: this run's own directory, then all prompts are "self")
#   --tf-self K    self prompts of the tf mode when --tf-ref is given (default 12; 0 = none)
#   --cats LIST    only these categories of the suite (for example gate,code)
#   --quick        --cats gate --modes check,gen --configs g2,m2 (about 4 min)
#   ENV=VAL        extra environment of every model run (A/B tests of switches)
# All runs pin the KV cache to -ctk f16 -ctv q8_0 (the reference build defaults to f16, the server runs the hybrid).
# Exit: 0 all invariants pass, 1 an invariant failed (verify row differs, speculative output differs from plain greedy,
# server outputs differ), 2 run error, 3 GPU busy.
set -uo pipefail
HERE=$(cd "$(dirname "$0")/.." && pwd)
cd "$HERE"
. tools/env.sh
. tools/gpu_wait.sh
TREE=$HERE; OUT=; WAIT=0; MODES=check,gen,long,tf,corpus,server; CONFIGS=g2,m2,a3,m3a; N=192; NL=256; TFREF=; TFSELF=12
CATS=; CORPUS_IDS=; EXTRA=(); CHECK_ND=3; LONG=4096,34816,130000
while [ $# -gt 0 ]; do case "$1" in
  --tree) TREE=$2; shift 2;; --out) OUT=$2; shift 2;; --wait) WAIT=$2; shift 2;; --modes) MODES=$2; shift 2;;
  --configs) CONFIGS=$2; shift 2;; --n) N=$2; shift 2;; --nl) NL=$2; shift 2;; --tf-ref) TFREF=$2; shift 2;;
  --tf-self) TFSELF=$2; shift 2;; --cats) CATS=$2; shift 2;; --corpus-ids) CORPUS_IDS=$2; shift 2;;
  --quick) CATS=gate; MODES=check,gen; CONFIGS=g2,m2; shift;;
  -h|--help) sed -n 2,48p "$0"; exit 0;;
  --) shift; EXTRA=("$@"); break;; *) echo "unknown option $1" >&2; exit 2;; esac; done
has() { [[ ",$1," == *",$2,"* ]]; }
TREE=$(realpath "$TREE")
BIN=target/release/xtx
[ -x "$TREE/$BIN" ] && [ -x "$TREE/run.sh" ] || { echo "no $TREE/$BIN or $TREE/run.sh (build first)" >&2; exit 2; }
ls "$TREE"/kernels/*.hsaco > /dev/null 2>&1 || { echo "no kernels in $TREE/kernels (build first)" >&2; exit 2; }
GITREV=$(git -C "$TREE" rev-parse --short HEAD 2>/dev/null || echo unknown)
git -C "$TREE" diff --quiet HEAD -- src kernels 2>/dev/null || GITREV="$GITREV+dirty"
[ -n "$OUT" ] || OUT=$TREE/out/mtp/${GITREV}-$(date +%Y%m%d-%H%M%S)
mkdir -p "$OUT"; OUT=$(realpath "$OUT")
case "$OUT" in "$TREE"/*) ;; *) echo "--out $OUT must be inside --tree $TREE (the container sees only the tree)" >&2; exit 2;; esac
WREL=${OUT#"$TREE"/}
HAS_TF=0; grep -qa 'xtx spec-tf' "$TREE/$BIN" && HAS_TF=1
HAS_NP=0; grep -qa 'concurrent slots in 1..=4' "$TREE/$BIN" && HAS_NP=1
SUITE=tools/mtp_prompts/prompts.jsonl
echo "mtp gate: tree $TREE ($GITREV, bin md5 $(md5sum "$TREE/$BIN" | cut -c1-12)), out $OUT, modes $MODES, configs $CONFIGS, n $N/$NL, spec-tf: $([ $HAS_TF = 1 ] && echo yes || echo no), env ${EXTRA[*]:-default}"

# ---------------------------------------------------------------- render (CPU, this repository's binary: one renderer for all trees)
RBIN=./target/release/xtx
[ -x "$RBIN" ] || { echo "no renderer $HERE/$RBIN (build this repository first)" >&2; exit 2; }
LONGARG=""; has "$MODES" long && LONGARG=$LONG
CORP=0; has "$MODES" corpus && [ -z "$CORPUS_IDS" ] && CORP=131584
KEY=$(cat "$SUITE" tools/mtp_prompts.py | md5sum | cut -c1-10)-$(echo "$LONGARG/$CORP/$CATS" | md5sum | cut -c1-6)
RC=out/mtp/render-$KEY
if [ ! -s "$RC/chat4.out" ]; then
  echo "render: $RC"
  mkdir -p "$RC"
  if [ -n "$LONGARG" ] || [ "$CORP" != 0 ]; then
    python3 tools/mtp_prompts.py paras "$RC" || exit 2
    timeout 600 ./run.sh "$RBIN" tokenize "$XTX_Q4_MODEL" --cases "/w/$RC/paras.json" > "$RC/paras.ids" 2> "$RC/tokenize.err" || { cat "$RC/tokenize.err" >&2; exit 2; }
  fi
  python3 tools/mtp_prompts.py cases "$SUITE" "$RC" --long "$LONGARG" --corpus "$CORP" --cats "$CATS" || exit 2
  timeout 600 ./run.sh "$RBIN" chat4 --model "$XTX_Q4_MODEL" --cases "/w/$RC/chat4_cases.json" > "$RC/chat4.out.tmp" 2> "$RC/chat4.err" || { cat "$RC/chat4.err" >&2; exit 2; }
  mv "$RC/chat4.out.tmp" "$RC/chat4.out"
fi
rm -rf "$OUT/prompts"; mkdir -p "$OUT/prompts"
cp "$RC/index.json" "$RC/chat4.out" "$OUT/prompts/"
python3 tools/mtp_prompts.py materialize "$SUITE" "$OUT/prompts" "$WREL/prompts" | tee "$OUT/prompts/render.txt" || exit 2
[ -n "$CORPUS_IDS" ] && cp "$CORPUS_IDS" "$OUT/prompts/corpus.ids"

python3 - "$OUT/meta.json" <<PY
import json, sys, datetime
json.dump({"tree": "$TREE", "git": "$GITREV", "bin_md5": "$(md5sum "$TREE/$BIN" | cut -c1-12)", "n": $N, "nl": $NL, "check_nd": $CHECK_ND,
           "modes": "$MODES", "configs": "$CONFIGS", "cats": "$CATS", "long": "$LONGARG", "env": "${EXTRA[*]:-}",
           "render": open("$OUT/prompts/render.txt").read().strip(), "suite_md5": "$(md5sum $SUITE | cut -c1-12)",
           "spec_tf": $HAS_TF, "np_multi": $HAS_NP, "date": datetime.datetime.now().isoformat(timespec="seconds")}, open(sys.argv[1], "w"), indent=1)
PY

# ---------------------------------------------------------------- model runs
NEED_GPU=0; for m in check gen long tf corpus; do has "$MODES" $m && NEED_GPU=1; done
if [ $NEED_GPU = 1 ]; then gpu_wait 23000 "$WAIT" || exit 3; echo "GPU: $(gpu_status)"; fi
COMMON="--budget-mb 23500 --ple on --ub 2048 -ctk f16 -ctv q8_0"
cfg_args() { case "$1" in
  g2) echo "--mtp 2";; m2) echo "--mtp 2";; a3) echo "--mtp 3 --mtp-adaptive on";; m3a) echo "--mtp 3 --mtp-adaptive on";;
  check) echo "--mtp $CHECK_ND --mtp-force";; *) echo "unknown config $1" >&2; exit 2;; esac; }
cfg_env() { case "$1" in m2|m3a) echo "XTX_Q4_NGRAM=0";; check) echo "XTX_CHECK=1";; *) echo "XTX_MTP_GATE=1";; esac; }
mrun() {  # mrun LOG TIMEOUT ENV... -- ARGS...: one model process in the tree's container; OOM -> exit 3, failure -> exit 2
  local log=$1 to=$2; shift 2
  local envs=(); while [ "$1" != "--" ]; do envs+=("$1"); shift; done; shift
  local t0=$SECONDS
  (cd "$TREE" && timeout "$to" ./run.sh env "${envs[@]}" ${EXTRA[@]+"${EXTRA[@]}"} "$BIN" "$@") > "$log" 2>&1
  local rc=$?
  if grep -qi 'out of memory' "$log"; then echo "$(basename "$log"): hipMalloc out of memory: the GPU is busy (another process), not an engine bug" >&2; exit 3; fi
  if [ $rc -ne 0 ]; then echo "$(basename "$log"): failed (rc $rc, $((SECONDS - t0)) s)" >&2; tail -4 "$log" >&2; exit 2; fi
  echo "  $(basename "$log"): $((SECONDS - t0)) s"
}
gen() {  # gen TAG LIST CTX NTOK CONFIG
  local tag=$1 list=$2 ctx=$3 n=$4 cfg=$5
  mrun "$OUT/$tag.txt" 3600 $(cfg_env "$cfg") -- generate "$XTX_Q4_MODEL" --ctx "$ctx" $COMMON --prompt-file "$(cat "$OUT/prompts/$list")" \
    --auto-chat --n "$n" --ignore-eos $(cfg_args "$cfg")
}
if has "$MODES" check; then echo "check (XTX_CHECK, --mtp $CHECK_ND --mtp-force, n $((N + 16)))"; gen gen_check short.list 8192 $((N + 16)) check; fi
if has "$MODES" gen; then
  echo "gen (n $N): $CONFIGS"
  for c in ${CONFIGS//,/ }; do gen "gen_$c" short.list 8192 "$N" "$c"; done
fi
if has "$MODES" long; then
  echo "long (n $NL): check m2 m3a a3"
  gen long_check long.list 133120 $((NL + 16)) check
  for c in m2 m3a a3; do gen "long_$c" long.list 133120 "$NL" "$c"; done
fi
tf_set() {  # tf_set CHECKLOG DIR N CTX MAXITEMS
  local log=$1 dir=$2 n=$3 ctx=$4 max=$5
  python3 tools/mtp_prompts.py tfprep "$log" "$dir" "$n" || exit 2
  local k=0
  while IFS=$'\t' read -r f p; do
    [ "$k" -ge "$max" ] && break; k=$((k + 1))
    mrun "$dir/${f%.ids}.log" 1800 XTX_Q4_NGRAM=0 XTX_Q4_TCDEPTH=0 -- spec-tf "$XTX_Q4_MODEL" --tokens-file "/w/${dir#"$TREE"/}/$f" \
      --prompt-len "$p" --n "$n" --mtp 2,a3 --runs 2 --ctx "$ctx" $COMMON --json "/w/${dir#"$TREE"/}/${f%.ids}.json" > /dev/null
  done < <(python3 -c "import json,sys;[print(i['file'],i['prompt_len'],sep='\t') for i in json.load(open(sys.argv[1]))['items']]" "$dir/manifest.json")
  echo "  tf $(basename "$dir"): $k token files"
}
if has "$MODES" tf; then
  if [ $HAS_TF = 0 ]; then echo "tf: skipped (this build has no spec-tf; run the tf mode on a build that has it with --tf-ref $OUT)"
  else
    REF=${TFREF:-$OUT}; REF=$(realpath "$REF")
    RN=$(python3 -c "import json;print(json.load(open('$REF/meta.json'))['n'])"); RNL=$(python3 -c "import json;print(json.load(open('$REF/meta.json'))['nl'])")
    TAG=self; [ "$REF" != "$OUT" ] && TAG=ref
    echo "tf ($TAG text of $REF, n $RN/$RNL)"
    [ -s "$REF/gen_check.txt" ] || { echo "tf: no $REF/gen_check.txt (run the check mode there first)" >&2; exit 2; }
    tf_set "$REF/gen_check.txt" "$OUT/tf_$TAG/short" "$RN" 8192 9999
    [ -s "$REF/long_check.txt" ] && tf_set "$REF/long_check.txt" "$OUT/tf_$TAG/long" "$RNL" 133120 9999
    echo "$REF" > "$OUT/tf_$TAG/source.txt"
    if [ "$TAG" = ref ] && [ "$TFSELF" -gt 0 ] && [ -s "$OUT/gen_check.txt" ]; then
      echo "tf (self text, $TFSELF prompts)"; tf_set "$OUT/gen_check.txt" "$OUT/tf_self/short" "$N" 8192 "$TFSELF"; echo "$OUT" > "$OUT/tf_self/source.txt"
    fi
  fi
fi
if has "$MODES" corpus; then
  if [ $HAS_TF = 0 ]; then echo "corpus: skipped (no spec-tf in this build)"
  else
    D=""; for t in ${LONG//,/ }; do for w in 3 2 1 0; do D="$D,$((t - 256 * w))"; done; done
    echo "corpus (depths ${D#,}, n 256)"
    mrun "$OUT/corpus.log" 3600 XTX_Q4_NGRAM=0 XTX_Q4_TCDEPTH=0 -- spec-tf "$XTX_Q4_MODEL" --tokens-file "/w/$WREL/prompts/corpus.ids" \
      --depths "${D#,}" --n 256 --mtp 2,a3 --runs 2 $COMMON --json "/w/$WREL/corpus.json"
  fi
fi
if has "$MODES" server; then
  echo "server check"
  tools/mtp_server_check.sh --tree "$TREE" --out "$OUT/server" --wait "$WAIT" --cats "$CATS"; rc=$?
  [ $rc -eq 3 ] && exit 3; [ $rc -eq 2 ] && exit 2
fi
python3 tools/mtp_compare.py --single "$OUT"

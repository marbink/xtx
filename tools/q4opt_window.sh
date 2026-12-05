#!/usr/bin/env bash
# Qwen4 optimisation window (docs/QWEN4.md section 12): A/B of the working-tree build (HEAD, ./target/release/xtx) against
# a base commit built into out/opt/base, on the WHOLE GPU (stop the other GPU users first; this script does not touch
# them). Budget ~45 min without llama.cpp (+7 min with LLAMA=1).
# Steps (default "build ident tg"; LLAMA=1 adds "llama"; "ic" on request):
#   build  tools/build_rev.sh $BASE_REV out/opt/base (CPU only; can run before the GPU is free: `... q4opt_window.sh build`)
#   ident  XTX_CHECK=1 generate on the 21 prompts (tools/m4_prompts + tools/q6_prompts, *.txt), 128 greedy tokens:
#          HEAD --mtp 3 --mtp-force (plain decode + forced drafts with rejections, verify rows bitwise vs the decode steps),
#          HEAD --mtp 2 / --mtp 3 (default draft head: 32768 rows mixed with the prompt's tokens, 13.6), --mtp 2 with the
#          first 32768 rows (mtp2f), --mtp 3 --mtp-adaptive on, --mtp 3 with the
#          full head, base plain (BASE_IDENT=0 skips): every output must equal HEAD plain; acceptance + median tok/s
#   tg     decode-bench on a real text prompt (token ids of the first CORPUS file) of 2048 / 32768 / 131072 tokens, PLE on,
#          128 tokens: HEAD plain + MTP 1/2/3/a3 (deeper: 2/3/a3) x draft heads full / first $DVN / prompt-mixed $DVN;
#          base plain + MTP 2/3/a3
#          (deeper: 2/a3) with the $DVN head; PP = median of PPR warm prefills (--pp-reps; 3, 2 at depth > 40k)
#   ic     same-binary A/B of the opt-in IC policy: HEAD with XTX_Q4_IC=1, plain + MTP2 at the first two depths
#   llama  llama.cpp upstream llama-server --spec-type none / draft-mtp on the same depth prompts (tools/q6_window.sh llama)
# A sampler records the device VRAM every 2 s; peaks per step in steps.log. Summary: $O/summary.txt.
# Env: BASE_REV (default: the last commit measured on the full GPU), DEPTHS, N, DVN, PPR, CTX.
# Usage: tools/q4opt_window.sh [steps]
set -uo pipefail
cd "$(dirname "$0")/.."
. tools/env.sh
STEPS=${1:-"build ident tg${LLAMA:+ llama}"}
M=${XTX_Q4_MODEL:-/models/unsloth/Qwen4-35B-A3B-GGUF/UD-IQ3_XXS/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf}
BASE_REV=${BASE_REV:-c10108f}   # docs/QWEN4.md 13.1 (the 2026-12-05 window's defaults)
BASE=out/opt/base
O=${O:-out/q4optw/window-$(date +%Y%m%d-%H%M)}; mkdir -p $O
B="--budget-mb 23500"
N=${N:-128}
UB=${UB:-2048}
CTX=${CTX:-133120}
DEPTHS=${DEPTHS:-"2048 32768 131072"}
D0=${DEPTHS%% *}
IDS=${IDS:-out/q6w/ids128k.txt}
DVN=${DVN:-32768}          # the default draft head (first DVN rows of the LM head; Qwen4 default since 13.1)
# WINDOW_TEST=1: plumbing test on a shared dev GPU (<= 1.2 GiB): layer 3 + MTP block streamed, a 16k test LM head,
# 3 prompts, depths 512 / 4096 of this repository's docs as the prompt text; speeds are meaningless
TENV=""
if [ "${WINDOW_TEST:-0}" = 1 ]; then
  O=$O-test; mkdir -p $O
  TENV="XTX_Q4_TEST_VOCAB=16384"; B="--budget-mb 1150 --layers 3 --stream"; CTX=8192; N=16; UB=512; DEPTHS=${TEST_DEPTHS:-"512 4096"}; D0=${DEPTHS%% *}
  IDS=$O/test_ids.txt; BASE_IDENT=${BASE_IDENT:-0}
  ./run.sh ./target/release/xtx tokenize $M --file /w/docs/QWEN4.md > $IDS 2>/dev/null
  PTEST="tools/m4_prompts/k01_fib.txt tools/m4_prompts/c01_sky.nothink.txt tools/q6_prompts/q03_mutex.chat.txt"
  RUNS0=1; RUNSD=1; PPR=1; HM0=${HM0:-3,a3}; HMD=${HMD:-3}; BM0=${BM0:-2}; BMD=${BMD:-2}; DVN=4096
fi
X="./run.sh env ${XENV:-XTX_Q4_IC=0} $TENV ./target/release/xtx"
XB() { ./run.sh sh -c "cd /w/$BASE && env $TENV ./xtx $*"; }
has() { [[ " $STEPS " == *" $1 "* ]]; }
log() { echo "[$(date +%T)] $*" | tee -a $O/steps.log; }
CARD=$(ls -d /sys/class/drm/card*/device 2>/dev/null | while read -r d; do [ -f "$d/mem_info_vram_used" ] && echo "$d" && break; done)
( while :; do echo "$(date +%T) $(( $(cat $CARD/mem_info_vram_used 2>/dev/null || echo 0) >> 20 ))"; sleep 2; done ) > $O/vram.samples &
SAMPLER=$!
trap 'kill $SAMPLER 2>/dev/null' EXIT
vram_peak() { awk -v from="$1" '$1 >= from { if ($2 > m) m = $2 } END { print m + 0 }' $O/vram.samples; }
log "window $O: HEAD $(git rev-parse --short HEAD)$(git diff --quiet HEAD -- src kernels || echo '+dirty'), base $BASE_REV, steps: $STEPS"

if has build; then
  log "build base $BASE_REV -> $BASE"
  tools/build_rev.sh $BASE_REV $BASE 2>&1 | tail -1 | tee -a $O/steps.log
fi
[ -x $BASE/xtx ] || { log "no base binary in $BASE (run the build step)"; exit 1; }
if [ ! -s $IDS ] && { has tg || has ic || has llama; }; then
  need_corpus
  log "token ids of the first CORPUS file (CPU, llama.cpp tokenizer): $IDS"
  tools/llama_q4_ref.sh tokf /corpus/1.txt /w/$IDS 133000 | tail -1 | tee -a $O/steps.log
fi

PLIST=${PTEST:-$(ls tools/m4_prompts/*.txt tools/q6_prompts/*.txt)}
PROMPTS=$(echo $PLIST | tr ' ' '\n' | sed 's|^|/w/|' | paste -sd,)
if has ident; then
  t0=$(date +%T)
  run_ident() {  # name, extra flags
    log "ident $1: generate $N tokens x $(echo $PLIST | wc -w) prompts (XTX_CHECK=1)"
    XTX_CHECK=1 $X generate $M --ctx 8192 $B --prompt-file $PROMPTS --auto-chat --n $N --ignore-eos $2 > $O/ident_$1.txt 2>&1
    grep -E "^Error|panicked|guard" $O/ident_$1.txt | tee -a $O/steps.log
  }
  run_ident force3 "--mtp 3 --mtp-force"
  run_ident mtp2 "--mtp 2"
  run_ident mtp2f "--mtp 2 --draft-vocab-prompt off"
  run_ident mtp3 "--mtp 3"
  run_ident ada3 "--mtp 3 --mtp-adaptive on"
  run_ident full3 "--mtp 3 --draft-vocab 0"
  if [ "${BASE_IDENT:-1}" = 1 ]; then
    for grp in raw nt ch; do
      P=$(echo $PLIST | tr ' ' '\n' | grep -v -E '\.(chat|nothink)\.txt$' | sed 's|^|/w/|' | paste -sd,); F=""
      [ $grp = nt ] && { P=$(echo $PLIST | tr ' ' '\n' | grep -E '\.nothink\.txt$' | sed 's|^|/w/|' | paste -sd,); F="--no-think"; }
      [ $grp = ch ] && { P=$(echo $PLIST | tr ' ' '\n' | grep -E '\.chat\.txt$' | sed 's|^|/w/|' | paste -sd,); F="--chat"; }
      [ -n "$P" ] || continue
      log "ident base plain $grp"
      XTX_CHECK=1 XB generate $M --ctx 8192 $B --prompt-file $P $F --n $N --ignore-eos > $O/ident_base_$grp.txt 2>&1
      grep -E "^Error|panicked" $O/ident_base_$grp.txt | tee -a $O/steps.log
    done
  fi
  python3 - $O <<'EOF' | tee -a $O/steps.log $O/ident_summary.txt
import os, re, sys
o = sys.argv[1]
def runs(f):
    r, cur, pl = {}, None, None
    if not os.path.exists(f): return r
    for l in open(f):
        # --mtp-force prints the plain reference ("plain ids:") before the prompt's own "=== prompt" header
        if l.startswith("plain ids:"): pl = l.split(":", 1)[1].split()
        elif l.startswith("=== prompt"): cur = {"plain": pl} if pl else {}; pl = None; r[l.split()[2].rstrip(":").split("/")[-1]] = cur
        elif cur is None: continue
        elif l.startswith("generated ids:") and "ids" not in cur: cur["ids"] = l.split(":", 1)[1].split()
        elif l.startswith("MTP:"):
            g = re.search(r"drafted (\d+), accepted (\d+)", l); cur["dr"], cur["ac"] = int(g.group(1)), int(g.group(2))
        elif l.startswith("verify logits rows"):
            g = re.search(r"(\d+) compared, (\d+) differing", l); cur["rows"] = (int(g.group(1)), int(g.group(2)))
        elif l.startswith("decode:"): cur["tps"] = float(re.search(r"= ([0-9.]+) tok/s", l).group(1))
    return r
f = runs(f"{o}/ident_force3.txt")
plain = {k: v.get("plain") for k, v in f.items()}
n = len(plain)
rows = [v.get("rows", (0, 0)) for v in f.values()]
print(f"ident HEAD forced drafts: {sum(v.get('ids') == plain[k] for k, v in f.items())}/{n} identical to plain; verify rows vs decode steps: "
      f"{sum(r[0] for r in rows)} compared, {sum(r[1] for r in rows)} differing")
for m in ("mtp2", "mtp2f", "mtp3", "ada3", "full3"):
    r = runs(f"{o}/ident_{m}.txt")
    if not r: continue
    same = sum(v.get("ids") == plain.get(k) for k, v in r.items())
    dr = sum(v.get("dr", 0) for v in r.values()); ac = sum(v.get("ac", 0) for v in r.values())
    tps = sorted(v.get("tps", 0) for v in r.values())
    print(f"ident HEAD {m}: {same}/{len(r)} identical to plain; acceptance {ac}/{dr} = {100.0 * ac / max(dr, 1):.1f} %; decode tok/s median {tps[len(tps) // 2]:.1f}")
b = {}
for g in ("raw", "nt", "ch"): b.update(runs(f"{o}/ident_base_{g}.txt"))
if b:
    print(f"ident base plain vs HEAD plain: {sum(v.get('ids') == plain.get(k) for k, v in b.items())}/{len(b)} identical")
EOF
  log "ident VRAM peak (device): $(vram_peak $t0) MiB"
fi

dbench() {  # tag, binary (head|base), depth, runs, extra
  local tag=$1 bin=$2 d=$3 r=$4; shift 4
  local t0; t0=$(date +%T)
  log "tg $tag depth $d: $*"
  if [ $bin = head ]; then
    ./run.sh env ${XENV:-XTX_Q4_IC=0} $TENV ./target/release/xtx decode-bench $M --ctx $CTX $B --ple on --n $N --tokens-file /w/$IDS --prompt-len $d --ub $UB --runs $r "$@" > $O/tg_${tag}_$d.txt 2>&1
  else
    XB decode-bench $M --ctx $CTX $B --ple on --n $N --tokens-file /w/$IDS --prompt-len $d --ub $UB --runs $r "$@" > $O/tg_${tag}_$d.txt 2>&1
  fi
  grep -hE "^Error|panicked|^prefill:|^prefill reps:|^MTP.* identity|readback per (token|round)" $O/tg_${tag}_$d.txt | sed -E 's/  \[PARTIAL.*//' | tee -a $O/steps.log
  log "tg $tag depth $d VRAM peak (device): $(vram_peak $t0) MiB"
}
if has tg; then
  for d in $DEPTHS; do
    case $d in
      $D0) R=${RUNS0:-3}; PR=${PPR:-3}; HM=${HM0:-1,2,3,a3}; BM=${BM0:-2,3,a3} ;;
      *) R=${RUNSD:-3}; PR=${PPR:-3}; [ $d -gt 40000 ] && { R=1; PR=${PPR:-2}; }; HM=${HMD:-2,3,a3}; BM=${BMD:-2,a3} ;;
    esac
    # draft heads: full + the default (first $DVN rows); base: the default head only; PP: median of $PR warm prefills
    dbench head head $d $R --pp-reps $PR --mtp $HM --draft-variants 0,$DVN,p$DVN
    dbench base base $d $R --pp-reps $PR --mtp $BM --draft-variants $DVN
  done
fi
if has ic; then
  for d in $(echo $DEPTHS | cut -d' ' -f1-2); do
    XENV=XTX_Q4_IC=1 dbench ic head $d 2 --mtp 2 --draft-variants $DVN
  done
fi
if has llama; then
  log "llama.cpp: tools/q6_window.sh llama (out/q6w)"
  DEPTHS="$DEPTHS" tools/q6_window.sh llama
  grep -E "^llama" out/q6w/steps.log | tail -8 | tee -a $O/steps.log
fi

python3 - $O <<'EOF' | tee $O/summary.txt
import glob, os, re, sys
o = sys.argv[1]
print(f"== Qwen4 optimisation window {o}")
for l in open(f"{o}/steps.log"):
    if l.startswith("ident ") or "VRAM peak" in l or l.startswith("[") and "window" in l: print(l.rstrip())
print("\n== decode-bench (tok/s wall incl. readback; acc = draft acceptance, tpr = tokens per round)")
for f in sorted(glob.glob(f"{o}/tg_*.txt"), key=lambda p: (int(p.rsplit("_", 1)[1][:-4]), p)):
    tag, d = os.path.basename(f)[3:-4].rsplit("_", 1)
    pp = ""
    for l in open(f):
        m = re.match(r"prefill: (\d+) tokens in ([0-9.]+) s \(([0-9.]+) tok/s", l)
        if m: pp = f"PP {float(m.group(3)):.0f} tok/s (first)"
        m = re.match(r"prefill reps: \d+ tokens, (\d+) warm runs: median ([0-9.]+) tok/s \(min ([0-9.]+), max ([0-9.]+)\)", l)
        if m: pp = f"PP {float(m.group(2)):.0f} tok/s (median of {m.group(1)} warm, {float(m.group(3)):.0f}-{float(m.group(4)):.0f})"
        m = re.match(r"decode \d+ tokens after a \d+-token prompt \(PLE on.*readback per token\): .* -> ([0-9.]+) tok/s", l)
        if m: print(f"{tag:10} {d:>7}  plain      {float(m.group(1)):7.1f} tok/s   {pp}")
        m = re.match(r"(MTPa?\d) decode .* -> ([0-9.]+) tok/s; acceptance \S+ = ([0-9.]+) %, ([0-9.]+) tokens per round.*?(\[draft head [^]]*\])?( \[adaptive[^]]*\])?( \[rounds per nd ([0-9/]+)\])?$", l.strip())
        if m:
            head = re.sub(r"\[draft head (.*?)(?: ranked)? @(\d), .*\]", r"\1@\2", m.group(5) or "full")
            nd = f" nd {m.group(8)}" if m.group(8) else ""
            print(f"{tag:10} {d:>7}  {m.group(1):5} {head:14} {float(m.group(2)):7.1f} tok/s  acc {float(m.group(3)):5.1f} %  tpr {m.group(4)}{nd}")
        m = re.match(r"(MTPa?\d) identity vs plain greedy \((\d+) tokens\): (\S+)", l)
        if m and m.group(3) != "IDENTICAL": print(f"{tag:10} {d:>7}  {m.group(1)} NOT IDENTICAL to plain: {l.strip()}")
EOF
log "done"

#!/usr/bin/env bash
# Qwen4 Q6 (MTP) full-GPU window: needs the whole GPU (stop the other GPU users first; this script does not touch them).
# Steps (default "ident tg llama"):
#   ident  xtx generate on the 21 prompts of tools/m4_prompts/*.txt + tools/q6_prompts/*.txt, 128 greedy tokens each:
#          plain vs --mtp 3 (real drafts) vs --mtp 3 --mtp-force (forced drafts with rejections); the per-prompt token ids
#          must be identical; acceptance and decode tok/s per prompt
#   tg     xtx decode-bench on a real text prompt (token ids from the first CORPUS file) of 2048 / 32768 / 131072 tokens:
#          plain greedy TG and MTP3 TG (+ acceptance, identity vs plain, VRAM); MTP1 / MTP2 at the short depth
#   llama  llama.cpp upstream llama-server, --spec-type none and draft-mtp, same model: the same 21 prompts (as token ids,
#          from the ident step) and the same 2048 / 32768 / 131072-token prompts, 128 tokens each (timings: TG, drafts)
# A sampler records the device VRAM in use every 2 s (out/q6w/vram.samples, peak in steps.log).
# Needs: CORPUS (tools/env.sh), the oracle image for tokf (tools/llama_q4_ref.sh), LLAMA_Q4_IMAGE (llama.cpp with qwen4exp;
# default: the newest local llama-upstream:master-* image, else ghcr.io/ggml-org/llama.cpp:server-rocm).
# Output: out/q6w/<step>*.txt, summary lines in out/q6w/steps.log. Usage: tools/q6_window.sh [steps]
set -uo pipefail
cd "$(dirname "$0")/.."
. tools/env.sh
STEPS=${1:-"ident tg llama"}
M=${XTX_Q4_MODEL:-/models/unsloth/Qwen4-35B-A3B-GGUF/UD-IQ3_XXS/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf}
O=out/q6w; mkdir -p $O
X="./run.sh ./target/release/xtx"
B="--budget-mb 23500"
N=${N:-128}
CTX=${CTX:-133120}
DEPTHS=${DEPTHS:-"2048 32768 131072"}
IDS=$O/ids128k.txt
has() { [[ " $STEPS " == *" $1 "* ]]; }
log() { echo "[$(date +%T)] $*" | tee -a $O/steps.log; }
CARD=$(ls -d /sys/class/drm/card*/device 2>/dev/null | while read -r d; do [ -f "$d/mem_info_vram_used" ] && echo "$d" && break; done)
( while :; do echo "$(date +%T) $(( $(cat $CARD/mem_info_vram_used 2>/dev/null || echo 0) >> 20 ))"; sleep 2; done ) > $O/vram.samples &
SAMPLER=$!
trap 'kill $SAMPLER 2>/dev/null' EXIT
vram_peak() { awk -v from="$1" '$1 >= from { if ($2 > m) m = $2 } END { print m + 0 }' $O/vram.samples; }
if [ ! -s $IDS ] && { has tg || has llama; }; then
  need_corpus
  log "token ids of the first CORPUS file (CPU, llama.cpp tokenizer): $IDS"
  tools/llama_q4_ref.sh tokf /corpus/1.txt /w/$IDS 133000 | tail -1 | tee -a $O/steps.log
fi
PROMPTS_RAW=$(ls tools/m4_prompts/*.txt tools/q6_prompts/*.txt | grep -v -E '\.(chat|nothink)\.txt$' | paste -sd,)
PROMPTS_NT=$(ls tools/m4_prompts/*.nothink.txt tools/q6_prompts/*.nothink.txt | paste -sd,)
PROMPTS_CH=$(ls tools/m4_prompts/*.chat.txt tools/q6_prompts/*.chat.txt | paste -sd,)
if has ident; then
  t0=$(date +%T)
  for grp in raw nt ch; do
    case $grp in raw) P=$PROMPTS_RAW; F="" ;; nt) P=$PROMPTS_NT; F="--no-think" ;; ch) P=$PROMPTS_CH; F="--chat" ;; esac
    for mode in plain mtp3 force3; do
      case $mode in plain) MF="" ;; mtp3) MF="--mtp 3" ;; force3) MF="--mtp 3 --mtp-force" ;; esac
      log "ident $grp $mode: generate $N tokens per prompt"
      $X generate $M --ctx 8192 $B --prompt-file $P $F --n $N --ignore-eos $MF > $O/ident_${grp}_$mode.txt 2>&1
      grep -E "^Error|panicked" $O/ident_${grp}_$mode.txt | tee -a $O/steps.log
    done
    python3 - $O/ident_${grp}_plain.txt $O/ident_${grp}_mtp3.txt $O/ident_${grp}_force3.txt <<'EOF' | tee -a $O/steps.log
import re, sys
def runs(f):
    r, cur = [], None
    for l in open(f):
        if l.startswith("=== prompt"): cur = {"name": l.split()[2].rstrip(":").split("/")[-1]}; r.append(cur)
        elif cur is None: continue
        elif l.startswith("generated ids:") and "ids" not in cur: cur["ids"] = l.split(":", 1)[1].split()
        elif l.startswith("MTP:"): cur["mtp"] = l.strip()
        elif l.startswith("decode:"): cur["tps"] = float(re.search(r"= ([0-9.]+) tok/s", l).group(1))
    return r
p, m, f = runs(sys.argv[1]), runs(sys.argv[2]), runs(sys.argv[3])
same_m = sum(a.get("ids") == b.get("ids") for a, b in zip(p, m)); same_f = sum(a.get("ids") == b.get("ids") for a, b in zip(p, f))
dr = ac = 0
for a, b in zip(p, m):
    g = re.search(r"drafted (\d+), accepted (\d+)", b.get("mtp", ""))
    if g: dr += int(g.group(1)); ac += int(g.group(2))
    print(f"  {a['name']}: plain {a.get('tps', 0):.1f} tok/s, mtp3 {b.get('tps', 0):.1f} tok/s, {b.get('mtp', '-')}")
print(f"identity {sys.argv[1].split('_')[1]}: mtp3 {same_m}/{len(p)}, forced {same_f}/{len(p)} prompts identical to plain; acceptance {ac}/{dr} = {100.0 * ac / max(dr, 1):.1f} %")
EOF
  done
  log "ident VRAM peak (device): $(vram_peak $t0) MiB"
fi
if has tg; then
  for d in $DEPTHS; do
    t0=$(date +%T)
    R=3; [ $d -gt 40000 ] && R=1
    log "tg depth $d: decode-bench plain + MTP3, real prompt of $d tokens, PLE on, runs $R"
    $X decode-bench $M --ctx $CTX $B --ple on --n $N --tokens-file /w/$IDS --prompt-len $d --ub 2048 --runs $R --mtp 3 > $O/tg_mtp3_$d.txt 2>&1
    grep -hE "^Error|panicked|^prefill:|VRAM|readback per token|^MTP3 identity|^MTP3 decode" $O/tg_mtp3_$d.txt | tee -a $O/steps.log
    log "tg depth $d VRAM peak (device): $(vram_peak $t0) MiB"
  done
  for nd in 1 2; do
    d=${DEPTHS%% *}
    log "tg depth $d: MTP$nd"
    $X decode-bench $M --ctx $CTX $B --ple on --n $N --tokens-file /w/$IDS --prompt-len $d --ub 2048 --mtp $nd > $O/tg_mtp${nd}_$d.txt 2>&1
    grep -hE "^Error|panicked|^MTP$nd identity|^MTP$nd decode" $O/tg_mtp${nd}_$d.txt | tee -a $O/steps.log
  done
fi
if has llama; then
  LIMG=${LLAMA_Q4_IMAGE:-$(docker images --format '{{.Repository}}:{{.Tag}}' 'llama-upstream' | grep ':master-' | head -1)}
  LIMG=${LIMG:-ghcr.io/ggml-org/llama.cpp:server-rocm}
  log "llama.cpp image: $LIMG ($(docker image inspect -f '{{.Created}}' $LIMG 2>/dev/null))"
  for st in ${LLAMA_SPEC:-none draft-mtp}; do
    t0=$(date +%T)
    log "llama-server -lm dio --spec-type $st, ctx $CTX"
    PORT=18089 LLAMA_SERVER=1 LLAMA_Q4_IMAGE=$LIMG SAMPLE=10 tools/q4_llama_diag.sh $O/ls_$st 7200 -m $M -ngl 99 -fa on -c $CTX \
      --host 0.0.0.0 --port 18089 --spec-type $st -t 4 -lm dio -np 1 &
    dp=$!
    for i in $(seq 1 120); do curl -sf 127.0.0.1:18089/health > /dev/null && break; sleep 5; done
    # the 21 ident prompts as token ids (exactly the xtx inputs), then the depth prompts
    for f in $O/ident_raw_plain.txt $O/ident_nt_plain.txt $O/ident_ch_plain.txt; do
      [ -f $f ] || continue
      grep "^prompt ids:" $f | cut -d: -f2 | while read -r ids; do
        python3 -c 'import json,sys; print(json.dumps({"prompt":[int(x) for x in sys.argv[1].split()],"n_predict":int(sys.argv[2]),"temperature":0,"cache_prompt":False,"ignore_eos":True}))' "$ids" $N > $O/req.json
        curl -s 127.0.0.1:18089/completion -d @$O/req.json | python3 -c 'import json,sys; t=json.load(sys.stdin)["timings"]; print("prompts", {k: t[k] for k in t if k in ("prompt_n","predicted_n","predicted_per_second","draft_n","draft_n_accepted")})' >> $O/llama_$st.txt 2>&1
      done
    done
    python3 - $O/llama_$st.txt $st <<'EOF' | tee -a $O/steps.log
import ast, sys
rows = [ast.literal_eval(l.split(" ", 1)[1]) for l in open(sys.argv[1]) if l.startswith("prompts ")]
if rows:
    tps = sorted(r["predicted_per_second"] for r in rows)
    dr = sum(r.get("draft_n", 0) for r in rows); ac = sum(r.get("draft_n_accepted", 0) for r in rows)
    print(f"llama {sys.argv[2]}: {len(rows)} prompts, TG median {tps[len(tps)//2]:.1f} tok/s (min {tps[0]:.1f} max {tps[-1]:.1f}), drafts accepted {ac}/{dr} = {100.0*ac/max(dr,1):.1f} %")
EOF
    for d in $DEPTHS; do
      python3 -c 'import json,sys; ids=open(sys.argv[1]).read().split()[:int(sys.argv[2])]; print(json.dumps({"prompt":[int(x) for x in ids],"n_predict":int(sys.argv[3]),"temperature":0,"cache_prompt":False,"ignore_eos":True}))' $IDS $d $N > $O/req.json
      curl -s 127.0.0.1:18089/completion -d @$O/req.json | python3 -c 'import json,sys; t=json.load(sys.stdin)["timings"]; print({k: round(t[k], 2) for k in t if k in ("prompt_n","prompt_per_second","predicted_n","predicted_per_second","draft_n","draft_n_accepted")})' 2>&1 \
        | sed "s/^/llama $st depth $d: /" | tee -a $O/steps.log
    done
    docker stop -t 2 $(cat $O/ls_$st.name) > /dev/null 2>&1; wait $dp
    log "llama $st VRAM peak (device): $(vram_peak $t0) MiB"
  done
fi
log "done"

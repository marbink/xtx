#!/usr/bin/env bash
# Primary M1 comparison (no profiler): GPU-bound time per call, both sides with the same cold-cache rotation.
#   3-D expert tensors: xtx bench-gemv (x quantised once, back-to-back GEMV launches, hip events)
#                       vs llama.cpp probe with shared_x=1 (x quantised once per graph, HIP-graph replay; host enqueue
#                       is printed and stays far below the per-node time, so the wall time is GPU time)
#   2-D tensors:        xtx bench-gemv --with-quantize (quantize + GEMV per call) vs llama.cpp probe shared_x=0
#                       (quantize_q8_1 + mmvq per node; shared x would make ggml concatenate rows of several nodes)
# Each side is run REPS times (default 3); the table gives best and median over the runs of the per-call median.
# usage: tools/compare_llama.sh [case-filter]          output: out/compare/<case>.txt + summary on stdout
set -uo pipefail
cd "$(dirname "$0")/.."
. tools/env.sh
M=$XTX_MODEL
REPS=${REPS:-3}
CASES="iq2s_e8:blk.0.ffn_gate_exps.weight:8 iq2s_e256:blk.0.ffn_gate_exps.weight:256
iq3s_e8:blk.0.ffn_down_exps.weight:8 iq3s_e256:blk.0.ffn_down_exps.weight:256
iq3s_k2048_e8:blk.39.ffn_gate_exps.weight:8
iq4xs_e8:blk.34.ffn_down_exps.weight:8 iq4xs_e256:blk.34.ffn_down_exps.weight:256
q2k_e8:blk.40.ffn_gate_exps.weight:8 q2k_e256:blk.40.ffn_gate_exps.weight:256
q3k_e8:blk.40.ffn_down_exps.weight:8 q3k_e256:blk.40.ffn_down_exps.weight:256
q6k_out:output.weight:0 q6k_qkv:blk.0.attn_qkv.weight:0 q6k_attnout:blk.3.attn_output.weight:0
q80_q:blk.39.attn_q.weight:0 q80_ehproj:blk.40.nextn.eh_proj.weight:0"
[ -x out/llama_mmvq_probe ] || tools/llama_probe.sh build
mkdir -p out/compare
printf "%-14s %-8s %12s %10s | %12s %12s | %7s\n" case type bytes/call "" "xtx us b/m" "llama us b/m" ratio
for c in $CASES; do
  IFS=: read -r name t e <<< "$c"
  [[ -n "${1:-}" && "$name" != *"$1"* ]] && continue
  f=out/compare/$name.txt; : > "$f"
  if [ "$e" != 0 ]; then xo=(--experts "$e"); le=$e; sx=1; else xo=(--with-quantize); le=8; sx=0; fi
  for r in $(seq "$REPS"); do
    ./run.sh ./target/release/xtx bench-gemv $M "$t" "${xo[@]}" --reps 7 --ms 30 >> "$f" 2>&1
    tools/llama_probe.sh run "$t" "$le" 512 30 "$sx" 2>&1 | grep -E "^llama|^host" >> "$f"
    sleep 1
  done
  python3 - "$f" "$name" <<'EOF'
import re, statistics, sys
txt = open(sys.argv[1]).read()
x = [float(m) for m in re.findall(r'q8x.*?median\s+([\d.]+) us', txt)]
l = [float(m) for m in re.findall(r'wall ([\d.]+) us/node', txt)]
b = re.search(r'weight bytes/call=(\d+)', txt); ty = re.search(r'^bench \S+ (\S+)', txt, re.M)
xb, xm, lb, lm = min(x), statistics.median(x), min(l), statistics.median(l)
nb = int(b.group(1))
print(f'{sys.argv[2]:14s} {ty.group(1):8s} {nb:12d} {nb/xm/1e3:6.0f}GB/s | {xb:5.1f}/{xm:6.1f} {lb:5.1f}/{lm:6.1f} | {lm/xm:6.2f}x')
EOF
done

#!/usr/bin/env bash
# M1 GEMV benchmark: for one big tensor per type, time xtx (hip events, and rocprofv3 kernel durations) and llama.cpp's
# own mmvq kernels (reference build in $LLAMA_BIN, rocprofv3 kernel durations) with the same cold-cache protocol.
# usage: tools/bench_all.sh [case-filter]        results in out/bench/<case>.txt
set -uo pipefail
cd "$(dirname "$0")/.."
. tools/env.sh
M=$XTX_MODEL
# name tensor experts-per-call (0 for 2-D)
CASES="iq2s_e8:blk.0.ffn_gate_exps.weight:8 iq2s_e256:blk.0.ffn_gate_exps.weight:256
iq3s_e8:blk.0.ffn_down_exps.weight:8 iq3s_e256:blk.0.ffn_down_exps.weight:256
iq4xs_e8:blk.34.ffn_down_exps.weight:8 iq4xs_e256:blk.34.ffn_down_exps.weight:256
q2k_e8:blk.40.ffn_gate_exps.weight:8 q2k_e256:blk.40.ffn_gate_exps.weight:256
q3k_e8:blk.40.ffn_down_exps.weight:8 q3k_e256:blk.40.ffn_down_exps.weight:256
q6k_out:output.weight:0 q6k_qkv:blk.0.attn_qkv.weight:0
q80_q:blk.39.attn_q.weight:0"
[ -x out/llama_mmvq_probe ] || tools/llama_probe.sh build
mkdir -p out/bench out/prof
for c in $CASES; do
  IFS=: read -r name t e <<< "$c"
  [[ -n "${1:-}" && "$name" != *"$1"* ]] && continue
  ex=(); [ "$e" != 0 ] && ex=(--experts "$e")
  le=${e/#0/8}
  {
    echo "== $name $t experts=$e"
    ./run.sh ./target/release/xtx bench-gemv $M "$t" "${ex[@]}" --reps 9 2>&1 | grep -v "^ *quantize"
    rm -rf "out/prof/x_$name"
    ./run.sh rocprofv3 --kernel-trace --output-format csv -d "out/prof/x_$name" -o trace -- \
      ./target/release/xtx bench-gemv $M "$t" "${ex[@]}" --reps 3 --ms 20 > /dev/null 2>&1
    bytes=$(./run.sh ./target/release/xtx bench-gemv $M "$t" "${ex[@]}" --reps 1 --ms 1 2>&1 | sed -n 's/.*weight bytes\/call=\([0-9]*\).*/\1/p')
    echo "-- xtx kernel durations (rocprofv3)"
    ./run.sh python3 tools/kernel_stats.py "out/prof/x_$name" gemv quantize --bytes "$bytes"
    rm -rf "out/prof/llama_$name"
    echo "-- llama.cpp reference build kernel durations (rocprofv3)"
    docker_out=$(tools/llama_probe.sh prof "$t" "$le" 512 10 2>&1 | grep "^llama")
    mv "out/prof/llama_$t" "out/prof/llama_$name" 2>/dev/null
    echo "$docker_out"
    ./run.sh python3 tools/kernel_stats.py "out/prof/llama_$name" mul_mat quantize --bytes "$bytes" | cut -c1-260
  } 2>&1 | tee "out/bench/$name.txt"
done

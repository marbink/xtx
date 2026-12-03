#!/usr/bin/env bash
# M2 steps that need the whole GPU (~13 GiB of weights resident). Needs the GPU free of other
# workloads. Writes out/m2_full/*. Usage: tools/m2_full_gpu.sh
set -euo pipefail
cd "$(dirname "$0")/.."
. tools/env.sh
M=$XTX_MODEL
T="760 6511 314 9338 369 11751 13 561 6511 314 14898 369"
O=out/m2_full; mkdir -p $O
PY="docker run --rm --user $(id -u):$(id -g) -e PYTHONPATH=/pyenv -v $PWD:/w $PYENV_VOL -w /w $XTX_IMAGE python3"
# 1. resident forward (same tokens as the streamed run) vs CPU oracle and vs the GPU llama.cpp oracle
./run.sh ./target/release/xtx forward $M --budget-mb 20000 --dump $O/xtx --tokens $T | tee $O/forward.txt
NGL=99 tools/llama_ref.sh run $O/ref_gpu - $T | tee $O/ref_gpu.txt
$PY tools/compare_forward.py $O/xtx out/ref/seq1 | tee $O/cmp_vs_cpu.txt
$PY tools/compare_forward.py $O/xtx $O/ref_gpu | tee $O/cmp_vs_gpu.txt
$PY tools/compare_forward.py $O/ref_gpu out/ref/seq1 | tee $O/cmp_gpu_vs_cpu.txt
# 2. decode speed, greedy, no MTP: graph vs eager identity check, then tok/s at short context
./run.sh ./target/release/xtx decode-bench $M --budget-mb 20000 --ctx 4096 --n 128 --check | tee $O/decode_graph.txt
./run.sh ./target/release/xtx decode-bench $M --budget-mb 20000 --ctx 4096 --n 128 --no-graph | tee $O/decode_eager.txt

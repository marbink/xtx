#!/usr/bin/env bash
# Partial-model (dev GPU, <= 1.2 GiB) greedy identity check: generate plain and MTP3 with the working-tree binary and with
# the binary in BASE (tools/build_rev.sh), compare generated ids of every prompt of tools/m4_prompts (4 runs).
# Usage: tools/opt_gen_ident.sh [LAYERS=3] [BASE=out/opt/base] [N=64]
set -uo pipefail
cd "$(dirname "$0")/.."
. tools/env.sh
L=${1:-3}; BASE=${2:-out/opt/base}; N=${3:-64}
M=$XTX_MODEL
O=out/opt/ident; mkdir -p $O
P=$(ls tools/m4_prompts/* | grep -v p6_long | sed 's|^|/w/|' | paste -sd, -)
ARGS="generate $M --layers $L --vocab-limit 16384 --ctx 1024 --ub 64 --n $N --ignore-eos --budget-mb 1228 --prompt-file $P"
D="docker run --rm --user $(id -u):$(id -g) $XTX_GPU -v $PWD:/w -v $XTX_MODELS:/models:ro $XTX_IMAGE"
$D sh -c "cd /w && ./target/release/xtx $ARGS" > $O/new_plain.txt 2>&1
$D sh -c "cd /w && ./target/release/xtx $ARGS --mtp 3" > $O/new_mtp3.txt 2>&1
$D sh -c "cd /w/$BASE && ./xtx $ARGS --mtp 3" > $O/base_mtp3.txt 2>&1
$D sh -c "cd /w/$BASE && ./xtx $ARGS" > $O/base_plain.txt 2>&1
python3 - $O <<'PY'
import sys, re
d = sys.argv[1]
g = lambda f: [l for l in open(f'{d}/{f}.txt') if l.startswith('generated ids:')]
acc = lambda f: [l.split('drafted')[1].strip() for l in open(f'{d}/{f}.txt') if 'drafted' in l]
r = {k: g(k) for k in ('new_plain', 'new_mtp3', 'base_plain', 'base_mtp3')}
n = len(r['new_plain'])
for a, b in (('new_plain', 'new_mtp3'), ('new_plain', 'base_plain'), ('new_mtp3', 'base_mtp3')):
    print(f'{a} vs {b}: {sum(x == y for x, y in zip(r[a], r[b]))}/{n} prompts identical' + ('' if len(r[a]) == len(r[b]) == n else ' COUNT MISMATCH'))
print('MTP draft stats identical new vs base:', acc('new_mtp3') == acc('base_mtp3'), f'({len(acc("new_mtp3"))} prompts)')
PY

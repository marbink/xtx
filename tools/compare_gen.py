"""Compare greedy generations: xtx `generate --margins` output (one or more '=== prompt' sections) against llama.cpp
oracle outputs (tools/llama_ref.sh gen), one file per prompt.
usage: python3 tools/compare_gen.py XTX_LOG REF_DIR      (REF_DIR/<prompt basename>.txt)
Reports the common prefix length and, at the first divergence, both top-1/top-2 margins: a divergence is "near-tied"
when the oracle's top-1 probability margin over top-2 is small (p1 - p2 < 0.1) or the xtx token is the oracle's top-2."""
import os, re, sys
xlog, rdir = sys.argv[1], sys.argv[2]
STEP = re.compile(r'step (\d+): top1 (\d+) \(([-\d.]+), p ([\d.]+)\) top2 (\d+) \(([-\d.]+), p ([\d.]+)\) gap ([-\d.]+)')

def parse(lines):
    steps, ids = [], None
    for l in lines:
        m = STEP.search(l)
        if m:
            steps.append(dict(t1=int(m[2]), l1=float(m[3]), p1=float(m[4]), t2=int(m[5]), p2=float(m[7]), gap=float(m[8])))
        if l.startswith('generated ids:'):
            ids = [int(x) for x in l.split(':', 1)[1].split()]
    return steps, ids

sections, cur = {}, None
for l in open(xlog):
    if l.startswith('=== prompt '):
        cur = os.path.basename(l.split()[2].rstrip(':'))
        sections[cur] = []
    elif cur:
        sections[cur].append(l.rstrip('\n'))
tot_ok = 0
for name, lines in sections.items():
    xs, xi = parse(lines)
    rf = os.path.join(rdir, name + '.txt')
    if not os.path.exists(rf):
        print(f'{name}: no reference ({rf})'); continue
    rs, ri = parse(open(rf).read().splitlines())
    if xi is None or ri is None:
        print(f'{name}: missing ids (xtx {xi is not None}, ref {ri is not None})'); continue
    n = min(len(xi), len(ri))
    k = next((i for i in range(n) if xi[i] != ri[i]), n)
    if k == n:
        print(f'{name}: IDENTICAL for all {n} compared tokens (xtx {len(xi)}, llama {len(ri)})')
        tot_ok += 1
        continue
    r, x = rs[k], xs[k] if k < len(xs) else None
    tied = (r['p1'] - r['p2'] < 0.1) or xi[k] == r['t2']
    print(f'{name}: first {k} of {n} tokens identical; step {k}: xtx {xi[k]} vs llama {ri[k]}; '
          f'llama top1 {r["t1"]} p {r["p1"]:.3f} top2 {r["t2"]} p {r["p2"]:.3f} (logit gap {r["gap"]:.3f}); '
          + (f'xtx top1 {x["t1"]} p {x["p1"]:.3f} top2 {x["t2"]} p {x["p2"]:.3f} (gap {x["gap"]:.3f}); ' if x else '')
          + ('NEAR-TIED divergence' if tied else 'NOT a near-tie: investigate'))
print(f'{tot_ok}/{len(sections)} prompts identical over the compared length')

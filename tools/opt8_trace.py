"""Opt 8: kernel busy time vs graph time from a rocprofv3 --kernel-trace of `xtx spec-check --bench`.
usage: opt8_trace.py <trace dir> <bench log of a run WITHOUT the profiler> [<bench log of the profiled run>] [--top 12]

The bench log gives the graphs' kernel counts ("captured ... N kernel launches") and their hip-event times per call
without the profiler. In the trace, the back-to-back replays of each graph are found as long stretches where the kernel
name sequence repeats with that period (>= 50 calls). Per graph (median over calls):
  busy  = union of the kernel intervals of one call (from the profiler's timestamps),
  T     = hip-event time per call of the same graph in the run without the profiler,
  gap   = T - busy: estimate of the idle time per call between dependent kernels (launch / barrier overhead),
  gap/k = gap per kernel boundary.
CAVEAT: kernel-trace adds a completion signal per dispatch and stretches the graph (the profiled call's wall time is
printed for reference); kernel durations under it can also run at other clocks. busy is therefore an estimate; the
XTX_PAD_NOOP bench (marginal cost of one extra dependent launch) is the profiler-free cross-check."""
import csv, glob, os, re, statistics as st, sys

a = sys.argv[1:]
top = 12
if '--top' in a: i = a.index('--top'); top = int(a[i + 1]); del a[i:i + 2]
root, log = a[0], open(a[1], errors='replace').read()
plog = open(a[2], errors='replace').read() if len(a) > 2 else ''
files = glob.glob(os.path.join(root, '**', '*kernel_trace.csv'), recursive=True)
if not files: sys.exit(f'no kernel_trace.csv under {root}')
ks = []
for f in files:
    for r in csv.DictReader(open(f)):
        ks.append((int(r['Start_Timestamp']), int(r['End_Timestamp']), r['Kernel_Name'].split('(')[0][:64]))
ks.sort()
names = [k[2] for k in ks]

graphs = []   # (label, period, event ms)
m = re.search(r'captured decode step graph: (\d+) kernel launches', log); s = re.search(r'bench: decode step ([\d.]+) ms', log)
if m and s: graphs.append(('decode step', int(m[1]), float(s[1])))
for c, r in zip(re.finditer(r'captured speculative round graph: (\d+) drafts, (\d+) kernel launches', log),
                re.finditer(r'bench: round with (\d+) drafts \(B=\d\) ([\d.]+) ms', log)):
    graphs.append((f'round nd {c[1]}', int(c[2]), float(r[2])))

def stretches(p):
    """maximal [i, j) with names[x] == names[x - p] for all x in (i + p, j) and >= 50 periods"""
    out, i, n = [], 0, len(names)
    x = p
    while x < n:
        if names[x] == names[x - p]:
            j = x
            while j < n and names[j] == names[j - p]: j += 1
            if j - (x - p) >= 50 * p: out.append((x - p, j))
            x = j + 1
        else: x += 1
    return out

print(f'{len(ks)} kernels in the trace')
print(f'{"graph":14s} {"kern":>5s} {"T ms":>8s} {"busy ms":>8s} {"gap ms":>8s} {"gap %":>6s} {"gap/k us":>8s} {"prof wall ms":>12s}  calls')
done = set(); details = []
for lab, p, t in graphs:
    if p in done: continue
    done.add(p)
    sts = []
    for q in sorted(range(max(1, p - 4), p + 5), key=lambda q: abs(q - p)):   # host launch count vs kernels: allow +-4
        sts = stretches(q)
        if sts: p = q; break
    if not sts: print(f'{lab:14s} {p:5d} {t:8.3f}   (not found in the trace)'); continue
    i, j = max(sts, key=lambda s: s[1] - s[0])
    # align the call start: the graph's first kernel is the name that starts the captured sequence; use the stretch start
    calls = [ks[i + c * p:i + (c + 1) * p] for c in range((j - i) // p)]
    busy, wall = [], []
    for c, cl in enumerate(calls):
        b, end = 0, 0
        for (t0, t1, _) in cl:
            t0 = max(t0, end); b += max(0, t1 - t0); end = max(end, t1)
        busy.append(b / 1e6)
        if c + 1 < len(calls): wall.append((calls[c + 1][0][0] - cl[0][0]) / 1e6)
    b = st.median(busy); w = st.median(wall) if wall else float('nan')
    print(f'{lab:14s} {p:5d} {t:8.3f} {b:8.3f} {t - b:8.3f} {100 * (t - b) / t:5.1f}% {1e3 * (t - b) / p:8.2f} {w:12.3f}  {len(calls)}')
    agg = {}
    for cl in calls:
        for (t0, t1, n) in cl: agg.setdefault(n, []).append((t1 - t0) / 1e3)
    details.append((lab, b, agg, len(calls)))
for lab, b, agg, nc in details:
    print(f'\n-- {lab}: top kernels (us per call, share of busy {1e3 * b:.0f} us, launches per call, median us per launch)')
    for n, v in sorted(agg.items(), key=lambda kv: -sum(kv[1]))[:top]:
        per = sum(v) / nc
        print(f'   {per:8.1f} {100 * per / (1e3 * b):5.1f}%  x{len(v) / nc:5.1f}  {st.median(v):8.2f}  {n}')

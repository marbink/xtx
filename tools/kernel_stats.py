"""Summarise a rocprofv3 --kernel-trace CSV: per kernel name, count / min / median / mean GPU duration in us.
usage: kernel_stats.py <dir-containing-*kernel_trace.csv> [name-substring ...] [--bytes N]
--bytes N: also print GB/s for N bytes per call (median-based and min-based)."""
import csv, glob, os, statistics, sys

args = [a for a in sys.argv[1:]]
nbytes = None
if '--bytes' in args:
    i = args.index('--bytes'); nbytes = int(args[i + 1]); del args[i:i + 2]
root, filt = args[0], args[1:]
files = glob.glob(os.path.join(root, '**', '*kernel_trace.csv'), recursive=True)
if not files:
    sys.exit(f'no kernel_trace.csv under {root}')
durs = {}
for f in files:
    for r in csv.DictReader(open(f)):
        n = r['Kernel_Name']
        if filt and not any(s in n for s in filt):
            continue
        durs.setdefault(n, []).append((int(r['End_Timestamp']) - int(r['Start_Timestamp'])) / 1000.0)
for n, v in sorted(durs.items(), key=lambda kv: -sum(kv[1])):
    med, mn = statistics.median(v), min(v)
    line = f'{len(v):7d}  min {mn:9.2f} us  median {med:9.2f} us  mean {statistics.fmean(v):9.2f} us  {n[:110]}'
    if nbytes:
        line += f'  | {nbytes / med / 1e3:6.1f} GB/s median, {nbytes / mn / 1e3:6.1f} best'
    print(line)

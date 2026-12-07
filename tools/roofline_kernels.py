#!/usr/bin/env python3
"""Per-kernel / per-op roofline report (docs/QWEN4.md section 26). Reads stamp-profiler JSONs (xtx decode-bench
--profile / --profile-nd, schema xtx-prof/1; the "sites" array) and, for every op family of a step / round / prefill
ubatch, prints: launches, measured us (p50, mean; attributed = kernel + one launch boundary), annotated bytes and
FLOPs, the theoretical minimum us = max(bytes / DRAM read ceiling, FLOPs / WMMA peak, launches x launch floor),
achieved GB/s and % of the ceiling, the gap (measured - theoretical) and its share of the step, and a class:
bandwidth-bound / compute-bound (>= 75 % of that ceiling), latency/launch-bound (tiny work or < 25 % of the ceiling
at a small time per launch), tail/occupancy-suspect (below the ceiling with a small or ragged grid), "-below ceiling"
(below the ceiling, grid is fine: memory-level parallelism / instruction-bound suspect), unannotated (no bytes).
'gap-b' = measured - (max(bytes, FLOPs minimum) + one launch boundary per launch): what is left when the launch structure is
kept (the stamp-attributed time of a graph-chained launch contains one boundary). Aggregates only (no text). Markdown on stdout.

Ceilings: the profile's own method block (prof-calib of that run), overridden by --calib CALIB.json / --read-gbs /
--wmma-tflops / --floor-us. Floor default 2.7 us (no-op launch inside a hipGraph).

Bytes the batched verify GEMVs do not annotate (old profiles: attn_qkv / attn_out / gdn_* / hc_* / lm_head / router of
the MTP verify) are taken from the same layer + role of the plain decode step of the SAME file (a weight is read once
per batch) and marked '*'. Prefill element-wise kernels have no annotation: --est (default on) uses the unique-traffic
estimates of docs/QWEN4.md section 21 for the hc mixer kernels, marked '~'. All other bytes-less rows have
theoretical min = launch floor only, so their gap is a LOWER bound of the true gap.

  python3 tools/roofline_kernels.py --window OUTDIR [--depths 2048,32768,131072] [--top 25] [--kernels]
  python3 tools/roofline_kernels.py PROF.json --scn "title=decode step A+decode step B" [--scn ...] [--top N] [--kernels]
"""
import argparse, glob, json, math, os, re, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import roofline_summary as rl

CUS = 96
DENSE = set(rl.DENSE) | {'hc_down', 'hc_up', 'idx_proj', 'router', 'lm_head', 'mtp_eh', 'shexp_gate_up', 'shexp_down'}
BORROW = {'attn_qkv', 'attn_out', 'gdn_qkvz', 'gdn_out', 'hc_down', 'hc_up', 'lm_head', 'router'}
# unique DRAM traffic per ubatch of 2048 tokens (docs/QWEN4.md section 21), keyed by kernel; scaled by ntok / 2048
EST_PER_UB = {'q4b_hc_pre4w': 320e6, 'q4b_hc_pre': 183e6, 'q4b_mix4': 160e6, 'q4b_mix': 160e6}
GROUPS = [
    ('hc mixers', ('hc_pre', 'hc_down', 'hc_lo', 'hc_up', 'hc_mix', 'hc_norm', 'hc_combine')),
    ('MoE GEMMs + routing', ('moe_gate_up', 'moe_down', 'moe_act', 'moe_route', 'router', 'shexp_gate_up', 'shexp_down')),
    ('attention + indexer', ('attn_qkv', 'attn_prep', 'attn', 'attn_merge', 'attn_out', 'idx_proj', 'idx_prep', 'idx_score', 'idx_select', 'kv_gather', 'idx_keys')),
    ('GDN', ('gdn_qkvz', 'gdn_ab', 'gdn', 'gdn_out', 'gdn_pre', 'gdn_ring', 'gdn_replay')),
    ('head / embed / sampling', ('lm_head', 'argmax', 'embed', 'norm', 'sample', 'spec_accept', 'q4_spec_finish', 'q4_copy_n', 'q4_posv')),
    ('MTP drafter', ('mtp_in', 'mtp_eh')),
    ('PLE', ('ple_kv', 'ple_deq', 'ple_block')),
]


def group_of(role):
    for g, rs in GROUPS:
        if role in rs: return g
    return 'other'


class Ceil:
    def __init__(self, prof, a):
        m = prof.get('method', {})
        cal = rl.load(a.calib) if a.calib else None
        self.bw = a.read_gbs or (cal or {}).get('read_gbs') or m.get('read_ceiling_gbs') or 917.0
        self.pk = a.wmma_tflops or (cal or {}).get('wmma_tflops') or m.get('wmma_peak_tflops') or 115.0
        self.floor = a.floor_us


def blocks(grid): return grid[0] * grid[1] * grid[2]


def tail_eff(b):
    w = b / CUS
    return w / math.ceil(w) if w > 0 else 1.0


def site_rows(prof, segs, ref, a):
    """one dict per (phase, role, kernel, layer, grid) site of the given segments, per-call normalised"""
    out = []
    for s in prof['sites']:
        if s['seg'] not in segs: continue
        calls = max(next((g['calls'] for g in prof['segments'] if g['label'] == s['seg']), 1), 1)
        per = s['n'] / calls
        by, fl, tag = s['bytes'], s['flops'], ''
        ntok = s['ntok']
        if s['role'] in DENSE and ntok > 1: fl *= ntok  # annotation is per token (prefill convention)
        if by == 0 and not s['cont'] and s['role'] in BORROW and ref is not None:
            r = ref.get((s['layer'], s['role']))
            if r: by, fl, tag = r[0], r[1] * ntok, '*'
        if by == 0 and a.est and s['kernel'] in EST_PER_UB and s['phase'] == 'prefill':
            by, tag = EST_PER_UB[s['kernel']] * ntok / 2048.0, '~'
        out.append(dict(phase=s['phase'], role=s['role'], ltype=s['ltype'], kernel=s['kernel'], layer=s['layer'], per=per,
                        mean=s['us']['mean'], p50=s['us']['p50'], bytes=by, flops=fl, blocks=blocks(s['grid']), tag=tag, cont=s['cont']))
    return out


def make_ref(prof):
    ref = {}
    for s in prof['sites']:
        if s['seg'] in ('decode step A', 'decode step B') and s['bytes'] > 0 and not s['cont'] and s['role'] in BORROW:
            ref.setdefault((s['layer'], s['role']), (s['bytes'], s['flops']))
    return ref


def classify(L, T, by, fl, ce, blks, tailx):
    tb = by / ce.bw / 1e3 if by else 0.0           # us (bytes / (GB/s) = ns /1e3 -> us)
    tf = fl / ce.pk / 1e6 if fl else 0.0
    fl_us = L * ce.floor
    tmin = max(tb, tf, fl_us)
    per = T / max(L, 1e-9)
    if not by and not fl:
        return tmin, ('latency/launch-bound (no bytes)' if per <= 12 else 'unannotated (no bytes)')
    dom = 'bandwidth' if tb >= tf else 'compute'
    top = max(tb, tf)
    eff = tmin / T if T else 1.0
    if top < 2 * fl_us:
        if per >= 40 and eff < 0.25: return tmin, f'under-annotated (measured {1 / max(eff, 1e-9):.0f}x the annotated minimum)'
        return tmin, ('latency/launch-bound' if T > 1.5 * tmin else 'launch floor')
    if eff >= 0.75: return tmin, f'{dom}-bound'
    if blks < 2 * CUS or tailx < 0.8: return tmin, f'tail/occupancy-suspect ({dom}, {100 * eff:.0f} %)'
    if eff < 0.25 and per < 40: return tmin, 'latency/launch-bound'
    return tmin, f'{dom}-bound, below ceiling ({100 * eff:.0f} %)'


def families(rows, ce, multi_phase, by_kernel):
    fam = {}
    for r in rows:
        k = (r['phase'] if multi_phase else '', r['role'], r['kernel'] if by_kernel else '', r['ltype'] if not by_kernel else '')
        f = fam.setdefault(k, dict(L=0.0, T=0.0, P=0.0, by=0.0, fl=0.0, kern={}, bw=0.0, tags=set(), ltype=r['ltype'], blk=0.0, tail=0.0))
        f['L'] += r['per']; f['T'] += r['per'] * r['mean']; f['P'] += r['per'] * r['p50']
        f['by'] += r['per'] * r['bytes']; f['fl'] += r['per'] * r['flops']
        f['kern'][r['kernel']] = f['kern'].get(r['kernel'], 0) + r['per'] * r['mean']
        f['blk'] += r['per'] * r['blocks']; f['tail'] += r['per'] * tail_eff(r['blocks'])
        if r['tag']: f['tags'].add(r['tag'])
    res = []
    for k, f in fam.items():
        L = f['L']
        tmin, cls = classify(L, f['T'], f['by'], f['fl'], ce, f['blk'] / max(L, 1e-9), f['tail'] / max(L, 1e-9))
        tb = f['by'] / ce.bw / 1e3; tf = f['fl'] / ce.pk / 1e6
        res.append(dict(key=k, f=f, tmin=tmin, cls=cls, gap=f['T'] - tmin, gapb=f['T'] - (max(tb, tf) + L * ce.floor)))
    return res


def fmt_us(x): return f'{x:,.0f}' if abs(x) >= 1000 else f'{x:.1f}'


def table(res, tot, ce, top, by_kernel, multi_phase):
    res = sorted(res, key=lambda r: -r['gap'])
    h = ['rank'] + (['phase'] if multi_phase else []) + ['op', 'kernels' if not by_kernel else 'kernel', 'launches', 'p50 us', 'mean us', 'MB', 'GFLOP', 'min us',
                                                          'GB/s', '% BW', '% WMMA', 'gap us', 'gap-b us', '% step', 'class']
    o = ['| ' + ' | '.join(h) + ' |', '|' + '---|' * len(h)]
    for i, r in enumerate(res[:top], 1):
        f = r['f']; ph, role, kern, lt = r['key']
        tag = ''.join(sorted(f['tags']))
        ks = kern if by_kernel else ','.join(k for k, _ in sorted(f['kern'].items(), key=lambda kv: -kv[1])[:2]) + ('+' if len(f['kern']) > 2 else '')
        gbs = f['by'] / f['T'] / 1e3 if f['T'] and f['by'] else 0.0
        tfl = f['fl'] / f['T'] / 1e6 if f['T'] and f['fl'] else 0.0
        c = [str(i)] + ([ph] if multi_phase else []) + [role + (f' ({lt})' if lt and not by_kernel else ''), ks, f'{f["L"]:.1f}', fmt_us(f['P']), fmt_us(f['T']),
                                                          (f'{f["by"] / 1e6:.1f}{tag}' if f['by'] else '-'), (f'{f["fl"] / 1e9:.2f}' if f['fl'] else '-'), fmt_us(r['tmin']),
                                                          (f'{gbs:.0f}' if f['by'] else '-'), (f'{100 * gbs / ce.bw:.0f}' if f['by'] else '-'),
                                                          (f'{100 * tfl / ce.pk:.0f}' if f['fl'] else '-'), fmt_us(r['gap']), fmt_us(r['gapb']), f'{100 * r["gap"] / tot:.1f}', r['cls']]
        o.append('| ' + ' | '.join(c) + ' |')
    if len(res) > top:
        rest = res[top:]
        o.append(f'| | ... {len(rest)} more rows | | {sum(r["f"]["L"] for r in rest):.1f} | | {fmt_us(sum(r["f"]["T"] for r in rest))} | | | {fmt_us(sum(r["tmin"] for r in rest))} | | | | '
                 f'{fmt_us(sum(r["gap"] for r in rest))} | {fmt_us(sum(r["gapb"] for r in rest))} | {100 * sum(r["gap"] for r in rest) / tot:.1f} | |' if not multi_phase else
                 f'| | | ... {len(rest)} more rows | | {sum(r["f"]["L"] for r in rest):.1f} | | {fmt_us(sum(r["f"]["T"] for r in rest))} | | | {fmt_us(sum(r["tmin"] for r in rest))} | | | | '
                 f'{fmt_us(sum(r["gap"] for r in rest))} | {fmt_us(sum(r["gapb"] for r in rest))} | {100 * sum(r["gap"] for r in rest) / tot:.1f} | |')
    return o


def group_table(rows, ce):
    g = {}
    for r in rows:
        x = g.setdefault(group_of(r['role']), dict(L=0.0, T=0.0, by=0.0, fl=0.0, tm=0.0))
        x['L'] += r['per']; x['T'] += r['per'] * r['mean']; x['by'] += r['per'] * r['bytes']; x['fl'] += r['per'] * r['flops']
        x['tm'] += r['per'] * max(r['bytes'] / ce.bw / 1e3, r['flops'] / ce.pk / 1e6, ce.floor)
    tot = sum(x['T'] for x in g.values())
    o = ['| group | launches | measured us | % step | sum of per-launch min us | gap us | MB | GFLOP |', '|---|---|---|---|---|---|---|---|']
    for k, x in sorted(g.items(), key=lambda kv: -(kv[1]['T'] - kv[1]['tm'])):
        o.append(f'| {k} | {x["L"]:.0f} | {fmt_us(x["T"])} | {100 * x["T"] / tot:.1f} | {fmt_us(x["tm"])} | {fmt_us(x["T"] - x["tm"])} | {x["by"] / 1e6:.0f} | {x["fl"] / 1e9:.1f} |')
    return o


def scenario(prof, title, segs, a, ref):
    ce = Ceil(prof, a)
    rows = site_rows(prof, segs, ref, a)
    if not rows: return [f'### {title}', '', 'no data (segment missing).', '']
    tot = sum(r['per'] * r['mean'] for r in rows)
    phases = {r['phase'] for r in rows}; multi = len(phases) > 1
    res = families(rows, ce, multi, False)
    tmin = sum(r['tmin'] for r in res); gap = sum(r['gap'] for r in res)
    nl = sum(r['per'] for r in rows)
    un = sum(r['per'] * r['mean'] for r in rows if not r['bytes'] and not r['flops'])
    nb = sum(r['per'] * r['bytes'] for r in rows)
    o = [f'### {title}', '',
         f'{nl:.0f} launches, attributed {tot / 1e3:.3f} ms; sum of per-op minima {tmin / 1e3:.3f} ms (ceilings: {ce.bw:.0f} GB/s, {ce.pk:.1f} TFLOP/s, floor {ce.floor} us); '
         f'annotated {nb / 1e6:.0f} MB = {nb / ce.bw / 1e3 / 1e3:.3f} ms at the ceiling ({100 * nb / ce.bw / 1e3 / tot:.0f} % of the attributed time); '
         f'time of launches without bytes / FLOPs {un / 1e3:.3f} ms ({100 * un / tot:.0f} %).', '']
    o += group_table(rows, ce) + ['']
    o += table(res, tot, ce, a.top, False, multi) + ['']
    if a.kernels:
        resk = families(rows, ce, multi, True)
        o += [f'Per kernel (bytes are on the first launch of an op; a cont. launch carries none):', ''] + table(resk, tot, ce, a.top, True, multi) + ['']
    return o


def window(d, a):
    md = []
    depths = [x for x in a.depths.split(',') if x]
    p1 = lambda dep: next((p for p in (f'{d}/prof_p1_new_{dep}.json', f'{d}/prof_p1_{dep}.json') if os.path.exists(p)), None)
    for dep in depths:
        p = p1(dep)
        if not p: md += [f'## depth {dep}: no decode / MTP profile in {os.path.basename(d.rstrip("/"))}', '']; continue
        prof = json.load(open(p)); ref = make_ref(prof)
        labels = {g['label'] for g in prof['segments']}
        md += [f'## Decode at depth {dep} (profile {os.path.basename(p)})', '']
        md += scenario(prof, f'plain decode step, depth {dep}', ['decode step A', 'decode step B'], a, ref)
        for k, B in (('q4 mtp0 round', 1), ('q4 mtp1 round', 2), ('q4 mtp2 round', 3)):
            if k in labels: md += scenario(prof, f'MTP round with verify B={B} ({k}), depth {dep}', [k], a, ref)
    p8 = f'{d}/prof_p8.json'
    if os.path.exists(p8):
        prof = json.load(open(p8)); ref = make_ref(prof)
        for lab in a.prefill.split(','):
            segs = [g['label'] for g in prof['segments'] if g['label'].startswith('prefill ub') and g['label'].endswith(' ' + lab)]
            if segs:
                md += [f'## Prefill, ubatch at context depth {lab} (profile prof_p8.json)', '']
                md += scenario(prof, f'{segs[0]}', segs[:1], a, ref)
    else:
        md += ['## Prefill: no prof_p8.json in this window', '']
    return md


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('prof', nargs='?')
    ap.add_argument('--window'); ap.add_argument('--depths', default='2048,32768,131072'); ap.add_argument('--prefill', default='d2k,d32k')
    ap.add_argument('--scn', action='append', default=[], help='"title=segA+segB"')
    ap.add_argument('--top', type=int, default=25); ap.add_argument('--kernels', action='store_true')
    ap.add_argument('--calib'); ap.add_argument('--read-gbs', type=float); ap.add_argument('--wmma-tflops', type=float)
    ap.add_argument('--floor-us', type=float, default=2.7)
    ap.add_argument('--no-est', dest='est', action='store_false')
    a = ap.parse_args()
    md = ['# Per-kernel roofline report', '']
    if a.window: md += window(a.window, a)
    elif a.prof:
        prof = json.load(open(a.prof)); ref = make_ref(prof)
        for s in a.scn or [f'{g["label"]}={g["label"]}' for g in prof['segments'] if g['launches_per_call']]:
            t, segs = s.split('=', 1)
            md += scenario(prof, t, segs.split('+'), a, ref)
    else: ap.error('give --window DIR or PROF.json')
    print('\n'.join(md))


if __name__ == '__main__':
    main()

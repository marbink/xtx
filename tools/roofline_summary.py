#!/usr/bin/env python3
""""Distance from the limit" section for window summaries (docs/QWEN4.md section 22). Reads only a window's own outputs:
stamp-profiler JSONs, decode-bench stdout, the xtx prof-calib JSON. Prints markdown (and returns it when imported).

Decode: the unavoidable bytes of a token = every byte the profiler annotates for the launches of a plain decode step
(weights of the dense GEMVs incl. LM head, the distinct routed experts, attention K / V, indexer keys); for MTP2 the
annotated bytes of a profiled 2-draft round (drafts + verify + ingest; distinct experts over the verify's tokens)
divided by the measured tokens per round of the unprofiled MTP2 run. Bound = tok/s when those bytes stream at the
measured DRAM read ceiling (prof-calib), nothing else costing time. % of bound = measured / bound.
Prefill: FLOPs per token of a profiled ubatch (the annotated GEMM / attention FLOPs) x the measured warm PP tok/s =
achieved TFLOP/s, against the measured WMMA f16 peak (prof-calib).

  python3 tools/roofline_summary.py --calib CALIB.json [--decode LABEL:PROF.json:STDOUT.txt ...] [--prefill PROF.json:STDOUT.txt]
"""
import json, os, re, sys

DENSE = {'hc_down', 'hc_up', 'attn_qkv', 'attn_out', 'gdn_qkvz', 'gdn_ab', 'gdn_out', 'router', 'idx_proj', 'ple_kv', 'shexp_gate_up', 'shexp_down',
         'mtp_eh', 'lm_head'}


def load(p):
    try: return json.load(open(p))
    except Exception: return None


def stdout_nums(txt):
    r = {}
    if not txt or not os.path.exists(txt): return r
    for l in open(txt):
        m = re.search(r'^decode \d+ tokens after a (\d+)-token prompt .*: median of \d+ runs ([0-9.]+) ms/token wall', l)
        if m: r['plain_ms'] = float(m.group(2))
        m = re.search(r'^MTP(\d) decode .* ([0-9.]+) ms/token wall .*acceptance (\d+)/(\d+) = ([0-9.]+) %, ([0-9.]+) tokens per round', l)
        if m: r[f'mtp{m.group(1)}'] = {'ms_tok': float(m.group(2)), 'acc': float(m.group(5)), 'tpr': float(m.group(6))}
        m = re.search(r'^prefill reps: (\d+) tokens, \d+ warm runs: median ([0-9.]+) tok/s', l)
        if m: r['pp'] = float(m.group(2))
    return r


def seg_bytes(prof, pred):
    """annotated bytes and attributed us per segment call over the sites of the segments matching pred"""
    by = us = 0.0
    for s in prof['sites']:
        if pred(s['seg']):
            by += s['per_call'] * s['bytes']; us += s['per_call'] * s['us']['mean']
    return by, us


def decode_section(entries, ceil):
    """entries: [(label, prof, nums)] -> markdown lines"""
    out = ['| depth | mode | measured tok/s | unavoidable MB / token | bound tok/s at %.0f GB/s | %% of bound |' % ceil, '|---|---|---|---|---|---|']
    for label, prof, nums in entries:
        if not prof: out.append(f'| {label} | - | profile missing | | | |'); continue
        pb, _ = seg_bytes(prof, lambda l: l in ('decode step', 'decode step A', 'decode step B'))
        if pb and 'plain_ms' in nums:
            meas = 1e3 / nums['plain_ms']; bound = ceil * 1e9 / pb
            out.append(f'| {label} | plain | {meas:.1f} | {pb / 1e6:.1f} | {bound:.1f} | {100 * meas / bound:.1f} % |')
        rb, _ = seg_bytes(prof, lambda l: l == 'q4 mtp2 round')
        m2 = nums.get('mtp2')
        if rb and m2:
            bpt = rb / m2['tpr']
            meas = 1e3 / m2['ms_tok']; bound = ceil * 1e9 / bpt
            out.append(f'| {label} | MTP2 ({m2["tpr"]:.2f} tok/round) | {meas:.1f} | {bpt / 1e6:.1f} | {bound:.1f} | {100 * meas / bound:.1f} % |')
    return out


def prefill_section(prof, nums, peak):
    out = []
    if not prof: return ['no prefill profile.']
    segs = [s for s in prof['segments'] if s['label'].startswith('prefill ub ')]
    pp = nums.get('pp')
    out.append('| ubatch segment | GFLOP / token | attributed TFLOP/s (ubatch) | % of WMMA peak | warm PP tok/s (whole prompt) | TFLOP/s at that PP | % of peak |')
    out.append('|---|---|---|---|---|---|---|')
    for sg in segs:
        lab = sg['label']; calls = max(sg['calls'], 1)
        u = int(re.search(r'ub (\d+)', lab).group(1))
        fl = us = 0.0
        for s in prof['sites']:
            if s['seg'] != lab: continue
            n_per = s['n'] / calls
            fl += s['flops'] * (s['ntok'] if s['role'] in DENSE else 1) * n_per
            us += s['us']['mean'] * n_per
        if not us: continue
        tf = fl / us / 1e6
        fpt = fl / u
        ppc = f'{pp:.0f} | {pp * fpt / 1e12:.1f} | {100 * pp * fpt / 1e12 / peak:.1f} %' if pp else '- | - | -'
        out.append(f'| {lab} | {fpt / 1e9:.2f} | {tf:.1f} | {100 * tf / peak:.1f} % | {ppc} |')
    return out


def section(calib, decode=(), prefill=None):
    """calib: dict (prof-calib); decode: [(label, prof_path, stdout_path)]; prefill: (prof_path, stdout_path) or None"""
    md = ['## Distance from the limit', '']
    ceil = calib.get('read_gbs'); peak = calib.get('wmma_tflops')
    if decode:
        if not ceil:
            ceil = next((p['method']['read_ceiling_gbs'] for _, pp, _ in decode for p in [load(pp)] if p), 917.0)
        md.append(f'Decode: measured tok/s (unprofiled, readback per token / round) vs the tok/s of reading the annotated bytes of a token at the '
                  f'measured DRAM read ceiling ({ceil:.0f} GB/s, prof-calib). Bytes: plain = the launches of a decode step; MTP2 = a profiled '
                  f'2-draft round / the measured tokens per round.')
        md.append('')
        md += decode_section([(l, load(p), stdout_nums(t)) for l, p, t in decode], ceil)
        md.append('')
    if prefill:
        pf = load(prefill[0])
        if not peak and pf: peak = pf['method']['wmma_peak_tflops']
        md.append(f'Prefill: annotated FLOPs per token of a profiled ubatch x the warm PP vs the measured WMMA f16 peak ({peak} TFLOP/s).')
        md.append('')
        md += prefill_section(pf, stdout_nums(prefill[1]), peak or 118.8)
        md.append('')
    return md


if __name__ == '__main__':
    a = sys.argv[1:]
    calib, dec, pre = {}, [], None
    i = 0
    while i < len(a):
        if a[i] == '--calib': calib = load(a[i + 1]) or {}; i += 2
        elif a[i] == '--decode': dec.append(tuple(a[i + 1].split(':', 2))); i += 2
        elif a[i] == '--prefill': pre = tuple(a[i + 1].split(':', 1)); i += 2
        else: sys.exit(__doc__)
    print('\n'.join(section(calib, dec, pre)))

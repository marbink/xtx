#!/usr/bin/env python3
"""Summary of tools/probe_window.sh (docs/QWEN4.md section 20): probe 1 (cost per extra verify row), probe 4 (kernel-
boundary fusion potential), probe 8 (prefill profile). Reads only this window's own outputs (profile JSONs of the stamp
profiler, decode-bench stdout, prof-calib JSON). Writes summary.md next to them and prints it.

  python3 tools/probe_summary.py OUTDIR [--test] [--probe4]
"""
import glob, json, os, re, sys

O = sys.argv[1]
TEST = '--test' in sys.argv
P4 = '--probe4' in sys.argv
md = []
def w(s=''): md.append(s)

calib = json.load(open(f'{O}/calib.json')) if os.path.exists(f'{O}/calib.json') else {}

# ------------------------------------------------------------------------------------------------ helpers
def load(p):
    try: return json.load(open(p))
    except Exception: return None

def seg_sites(prof, seg_pred):
    return [s for s in prof['sites'] if seg_pred(s['seg'])]

def seg_info(prof, label):
    for s in prof['segments']:
        if s['label'] == label: return s
    return None

FAM_ORDER = ['experts', 'router', 'attn GEMV (qkv/out)', 'attn per-token (prep/QSA/fdx/merge)', 'GDN', 'PLE', 'hc mixers', 'norms',
             'LM head + argmax', 'embed / io', 'MTP draft step', 'ingest', 'GDN replay', 'round tail']
def family(s):
    r, k, ph, lt = s['role'], s['kernel'], s['phase'], s['ltype']
    if ph.startswith('draft'): return 'MTP draft step'
    if ph == 'ingest': return 'ingest'
    if ph == 'gdn replay': return 'GDN replay'
    if r in ('moe_gate_up', 'moe_down', 'moe_act', 'moe_act_b') or k in ('moe_act_b', 'moe_act'): return 'experts'
    if r in ('router', 'moe_route'): return 'router'
    if r in ('attn_qkv', 'attn_out'): return 'attn GEMV (qkv/out)'
    if r in ('attn_prep', 'attn', 'attn_merge', 'idx_proj', 'idx_prep', 'idx_score', 'idx_select', 'kv_gather'): return 'attn per-token (prep/QSA/fdx/merge)'
    if r in ('gdn_qkvz', 'gdn', 'gdn_out', 'gdn_ab', 'q4v_ab') or k == 'q4v_ab': return 'GDN'
    if r.startswith('ple'): return 'PLE'
    if r.startswith('hc_'): return 'hc mixers'
    if 'norm' in r: return 'norms'
    if r in ('lm_head', 'argmax', 'sample'): return 'LM head + argmax'
    if ph == 'other' and k in ('spec_accept', 'q4_spec_finish', 'q4_copy_n', 'spec_push'): return 'round tail'
    return 'embed / io'

def agg(sites):
    """per family: us per call (segment call), launches per call, bytes per call"""
    out = {}
    for s in sites:
        f = family(s)
        a = out.setdefault(f, [0.0, 0.0, 0.0])
        a[0] += s['per_call'] * s['us']['mean']; a[1] += s['per_call']; a[2] += s['per_call'] * s['bytes']
    return out

def tot(a, i): return sum(v[i] for v in a.values())

def stdout_nums(txt):
    """unprofiled numbers of a decode-bench run"""
    r = {}
    if not os.path.exists(txt): return r
    for l in open(txt):
        m = re.search(r'^decode \d+ tokens after a (\d+)-token prompt \(PLE \w+.*readback per token\): median of \d+ runs ([0-9.]+) ms/token wall', l)
        if m: r['plain_ms'] = float(m.group(2))
        m = re.search(r'^MTP(\d) decode .* ([0-9.]+) ms/token wall .*acceptance (\d+)/(\d+) = ([0-9.]+) %, ([0-9.]+) tokens per round', l)
        if m: r[f'mtp{m.group(1)}'] = {'ms_tok': float(m.group(2)), 'acc': float(m.group(5)), 'tpr': float(m.group(6))}
        m = re.search(r'^MTP(\d) \(profiled\): (\d+) rounds, (\d+) tokens, accepted (\d+)/(\d+)', l)
        if m: r[f'prof_mtp{m.group(1)}'] = (int(m.group(2)), int(m.group(3)), int(m.group(4)), int(m.group(5)))
        m = re.search(r'^prefill reps: (\d+) tokens, \d+ warm runs: median ([0-9.]+) tok/s', l)
        if m: r['pp'] = float(m.group(2))
        m = re.search(r'^launches per decode step: (\d+)', l)
        if m: r['launches'] = int(m.group(1))
    return r

w(f'# Probe window summary ({os.path.basename(O)}){" - TEST (partial model, numbers meaningless)" if TEST else ""}')
w()
if calib:
    w(f'Calibration (xtx prof-calib): DRAM read {calib.get("read_gbs")} GB/s, WMMA f16 {calib.get("wmma_tflops")} TFLOP/s, no-op kernel chain in a '
      f'hipGraph {calib.get("noop_graph_us")} us/launch (eager {calib.get("noop_eager_us")}), sclk {calib.get("sclk_mhz")} MHz.')
else:
    w('Calibration: none (profiles use the profiler defaults).')
w()

# ------------------------------------------------------------------------------------------------ probe 1
p1 = sorted(glob.glob(f'{O}/prof_p1_*.json'), key=lambda p: int(re.search(r'p1_(\d+)', p).group(1)))
P1 = {}
w('## Probe 1: cost of each extra verify row (MTP rounds with 0 / 1 / 2 drafts = verify of 1 / 2 / 3 tokens)')
w()
if not p1: w('no probe-1 profile.')
for p in p1:
    d = int(re.search(r'p1_(\d+)', p).group(1))
    prof = load(p)
    if not prof: w(f'### depth {d}: profile unreadable'); continue
    nums = stdout_nums(f'{O}/p1_{d}.txt')
    ceil = prof['method']['read_ceiling_gbs']; bnd = prof['method']['boundary_us']
    plain_sites = seg_sites(prof, lambda l: l in ('decode step', 'decode step A', 'decode step B'))
    pa = agg(plain_sites)
    rounds = {}
    for nd in (0, 1, 2, 3):
        si = seg_sites(prof, lambda l, nd=nd: l == f'q4 mtp{nd} round')
        if si:
            rounds[nd] = {'all': agg(si), 'verify': agg([s for s in si if s['phase'] == 'verify']), 'info': seg_info(prof, f'q4 mtp{nd} round')}
    P1[d] = {'prof': prof, 'plain': pa, 'rounds': rounds, 'nums': nums, 'plain_sites': plain_sites}
    w(f'### depth {d} (prompt {d} tokens)')
    w()
    pm = tot(pa, 0) / 1e3
    line = f'plain step: attributed {pm:.3f} ms, {tot(pa, 1):.0f} launches'
    if 'plain_ms' in nums: line += f'; unprofiled wall {nums["plain_ms"]:.3f} ms/token'
    w(line + '.')
    for k in ('mtp1', 'mtp2'):
        if k in nums:
            v = nums[k]; w(f'{k.upper()} unprofiled: {v["ms_tok"]:.3f} ms/token, {v["tpr"]:.2f} tokens/round -> round ~{v["ms_tok"] * v["tpr"]:.3f} ms (acceptance {v["acc"]:.1f} %).')
    w()
    if not rounds: w('no profiled rounds.'); w(); continue
    w('| nd (verify B) | round ms (attributed) | launches | drafts ms | verify ms | ingest ms | replay ms | tail ms |')
    w('|---|---|---|---|---|---|---|---|')
    for nd, r in sorted(rounds.items()):
        a = r['all']
        w(f'| {nd} ({nd + 1}) | {tot(a, 0) / 1e3:.3f} | {tot(a, 1):.0f} | {a.get("MTP draft step", [0])[0] / 1e3:.3f} | {tot(r["verify"], 0) / 1e3:.3f} | '
          f'{a.get("ingest", [0])[0] / 1e3:.3f} | {a.get("GDN replay", [0])[0] / 1e3:.3f} | {a.get("round tail", [0])[0] / 1e3:.3f} |')
    w()
    nds = sorted(rounds)
    w('Verify phase by op family, us per round, and the increment per extra verified token:')
    w()
    hdr = '| family | ' + ' | '.join(f'B={nd + 1}' for nd in nds) + ' | ' + ' | '.join(f'd(B{a + 1}->B{b + 1})' for a, b in zip(nds, nds[1:])) + ' | mean d / token |'
    w(hdr); w('|' + '---|' * (2 * len(nds) + 1))
    fams = [f for f in FAM_ORDER if any(f in rounds[nd]['verify'] for nd in nds)]
    inc = {}
    for f in fams + ['TOTAL']:
        vals = [(tot(rounds[nd]['verify'], 0) if f == 'TOTAL' else rounds[nd]['verify'].get(f, [0])[0]) for nd in nds]
        ds = [(b - a) / (nb - na) for (a, b, na, nb) in zip(vals, vals[1:], nds, nds[1:])]
        m = sum(ds) / len(ds) if ds else 0.0
        inc[f] = m
        w(f'| {f} | ' + ' | '.join(f'{v:.1f}' for v in vals) + ' | ' + ' | '.join(f'{x:+.1f}' for x in ds) + f' | {m:+.1f} |')
    w()
    if len(nds) >= 2:
        lo, hi = nds[0], nds[-1]
        vl, vh = rounds[lo]['verify'], rounds[hi]['verify']
        k = hi - lo
        dl = (tot(vh, 1) - tot(vl, 1)) / k
        db = (tot(vh, 2) - tot(vl, 2)) / k
        dex = (vh.get('experts', [0, 0, 0])[2] - vl.get('experts', [0, 0, 0])[2]) / k
        dround = (tot(rounds[hi]['all'], 0) - tot(rounds[lo]['all'], 0)) / k
        ddraft = (rounds[hi]['all'].get('MTP draft step', [0])[0] - rounds[lo]['all'].get('MTP draft step', [0])[0]) / k
        ding = (rounds[hi]['all'].get('ingest', [0])[0] - rounds[lo]['all'].get('ingest', [0])[0]) / k
        drep = (rounds[hi]['all'].get('GDN replay', [0])[0] - rounds[lo]['all'].get('GDN replay', [0])[0]) / k
        addr = sum(inc.get(f, 0) for f in ('attn per-token (prep/QSA/fdx/merge)', 'PLE', 'hc mixers', 'embed / io', 'norms'))
        nonexp = inc['TOTAL'] - inc.get('experts', 0)
        w(f'Per extra draft (nd {lo} -> {hi}, mean): round {dround / 1e3:+.3f} ms = draft step {ddraft / 1e3:.3f} + verify {inc["TOTAL"] / 1e3:.3f} + ingest {ding / 1e3:.3f} '
          f'+ GDN replay {drep / 1e3:.3f} ms (+ rest {(dround - ddraft - inc["TOTAL"] - ding - drep) / 1e3:.3f}).')
        w(f'- verify launches per extra token {dl:+.0f} (x boundary {bnd:.2f} us = {dl * bnd / 1e3:.3f} ms of launch boundaries)')
        w(f'- bytes per extra token (annotated: distinct routed experts, attention K/V, indexer): {db / 1e6:+.1f} MB, of which experts {dex / 1e6:+.1f} MB '
          f'-> unavoidable at the {ceil:.0f} GB/s read ceiling: {db / ceil / 1e6:.3f} ms (experts {dex / ceil / 1e6:.3f} ms)')
        w(f'- experts {inc.get("experts", 0) / 1e3:+.3f} ms per extra token; everything else {nonexp / 1e3:+.3f} ms, of which the per-token loops / mixers '
          f'addressed by review item 1 (attention per-token + QSA, PLE, hc mixers, embedding) {addr / 1e3:+.3f} ms')
        verdict = 'NOT worth it (< 0.3 ms per extra token)' if addr < 300 else 'worth a prototype (>= 0.3 ms per extra token)'
        w(f'- **verdict item 1 at depth {d}: {verdict}**')
        P1[d]['inc'] = {'round': dround, 'addr': addr, 'experts': inc.get('experts', 0), 'verify': inc['TOTAL'], 'bytes_ms': db / ceil / 1e6}
    w()
    w('Plain step by op family (attributed us, launches):')
    w()
    w('| family | us | launches | share |'); w('|---|---|---|---|')
    T = tot(pa, 0) or 1
    for f in FAM_ORDER:
        if f in pa: w(f'| {f} | {pa[f][0]:.1f} | {pa[f][1]:.0f} | {100 * pa[f][0] / T:.1f} % |')
    w()

# ------------------------------------------------------------------------------------------------ probe 4
if P4:
    w('## Probe 4: kernel-boundary fusion potential')
    w()
    bnd_c = calib.get('noop_graph_us')
    for d, P in sorted(P1.items()):
        prof = P['prof']
        bnd = bnd_c or prof['method']['boundary_us']
        floor = prof['method'].get('latency_floor_us', 0)
        ps = P['plain_sites']
        launches = sum(s['per_call'] for s in ps)
        plain_us = sum(s['per_call'] * s['us']['mean'] for s in ps)
        gaps = [seg_info(prof, l) for l in ('decode step A', 'decode step B', 'decode step')]
        gap_txt = ', '.join(f'{g["label"]} gap before p50 {g["gap_before_p50_us"]:.1f} us' for g in gaps if g)
        w(f'### depth {d}: plain step {plain_us / 1e3:.3f} ms attributed, {launches:.0f} launches, boundary {bnd:.2f} us (no-op chain in a graph) '
          f'-> {launches * bnd / 1e3:.3f} ms of boundaries ({100 * launches * bnd / max(plain_us, 1):.1f} %); latency floor (median small kernel) {floor:.2f} us; {gap_txt}')
        w()
        r2 = P['rounds'].get(2) or P['rounds'].get(max(P['rounds'])) if P['rounds'] else None
        rsites = seg_sites(prof, lambda l: l == f'q4 mtp{max(P["rounds"])} round') if P['rounds'] else []
        round_us = sum(s['per_call'] * s['us']['mean'] for s in rsites)
        def cnt(sites, roles, phases=None):
            n = t = 0.0
            for s in sites:
                if s['role'] in roles and (phases is None or s['phase'] in phases):
                    n += s['per_call']; t += s['per_call'] * s['us']['mean']
            return n, t
        cands = [('hc_pre into the preceding down / wo / ssm_out GEMV', ('hc_pre',), -1),
                 ('idx_score into idx_prep', ('idx_score',), 0),
                 ('attention merge into the split attention (short depth)', ('attn_merge',), 0)]
        w(f'| candidate | launches / plain step | saved ms / step (boundary .. whole launch) | launches / MTP{max(P["rounds"]) if P["rounds"] else "?"} round | saved ms / round | % of round |')
        w('|---|---|---|---|---|---|')
        for name, roles, adj in cands:
            n, t = cnt(ps, roles)
            nr, tr = cnt(rsites, roles)
            # hc_pre: the first mixer of the step follows the embedding, not a GEMV
            n2 = max(n + adj, 0); nr2 = max(nr + adj, 0) if nr else 0
            mt = t / n if n else 0; mtr = tr / nr if nr else 0
            lo, hi = n2 * bnd / 1e3, n2 * mt / 1e3
            lor, hir = nr2 * bnd / 1e3, nr2 * mtr / 1e3
            pr = f'{100 * lor / max(round_us / 1e3, 1e-9):.1f} .. {100 * hir / max(round_us / 1e3, 1e-9):.1f} %' if round_us else '-'
            w(f'| {name} | {n2:.0f} | {lo:.3f} .. {hi:.3f} | {nr2:.0f} | {lor:.3f} .. {hir:.3f} | {pr} |')
        w()
        w('Lower bound = launches x the no-op boundary; upper bound = the whole attributed time of the removed launch (its work '
          'disappears into the producer, which is optimistic: hc_pre needs the complete GEMV output, i.e. a grid-wide ticket).')
        w()

# ------------------------------------------------------------------------------------------------ probe 8
w('## Probe 8: prefill profile (one ubatch per depth)')
w()
p8 = load(f'{O}/prof_p8.json')
DENSE = {'hc_down', 'hc_up', 'attn_qkv', 'attn_out', 'gdn_qkvz', 'gdn_ab', 'gdn_out', 'router', 'idx_proj', 'ple_kv', 'shexp_gate_up', 'shexp_down',
         'mtp_eh', 'lm_head'}
def pfam(s):
    r, q, lt = s['role'], s['quant'], s['ltype']
    if lt == 'mtp' or s['layer'] >= 40: return 'MTP ingest'
    if r in ('moe_gate_up', 'moe_down'): return f'MoE grouped GEMM {q}'
    if r in ('moe_route', 'moe_act', 'router') or s['kernel'] in ('moe_count', 'moe_scan', 'moe_scatter') or lt == 'moe': return 'MoE routing / act / router'
    if r.startswith('shexp'): return 'shared expert GEMM'
    if r in ('attn_qkv', 'attn_out'): return 'attention GEMMs'
    if r in ('attn', 'attn_merge', 'attn_prep'): return 'attention core (fattn / merge / prep)'
    if r.startswith('idx'): return 'QSA indexer'
    if r.startswith('gdn'): return 'GDN (GEMMs + scan + norm)' if r not in ('gdn_qkvz', 'gdn_ab', 'gdn_out') else 'GDN GEMMs'
    if r.startswith('hc_'): return 'hc mixers'
    if r.startswith('ple'): return 'PLE'
    if r in ('lm_head', 'argmax'): return 'head (last token)'
    if 'norm' in r: return 'norms'
    return 'embed / other'
if not p8:
    w('no probe-8 profile.')
else:
    peak = calib.get('wmma_tflops') or p8['method']['wmma_peak_tflops']
    ceil = p8['method']['read_ceiling_gbs']
    segs = [s['label'] for s in p8['segments'] if s['label'].startswith('prefill ub ')]
    want = ['d2k', 'd32k'] if not TEST else ['d0', 'd2k']
    nums = stdout_nums(f'{O}/p8.txt')
    if 'pp' in nums: w(f'warm prefill (unprofiled) median {nums["pp"]:.1f} tok/s over the whole prompt.')
    host = p8.get('host', {}).get('ple_gather_prefill')
    if host: w(f'PLE host gather (overlapped with the GPU): {host["n"]} calls, mean {host["mean_us"]:.0f} us.')
    w(f'Peaks: WMMA f16 measured {peak} TFLOP/s (nominal 123), DRAM read {ceil} GB/s.')
    w()
    for tag in want:
        lab = next((l for l in segs if l.endswith(' ' + tag)), None)
        if not lab: w(f'### {tag}: no segment (have: {", ".join(segs)})'); w(); continue
        info = seg_info(p8, lab)
        sites = [s for s in p8['sites'] if s['seg'] == lab]
        calls = max(info['calls'], 1)
        u = int(re.search(r'ub (\d+)', lab).group(1))
        fams = {}
        for s in sites:
            f = pfam(s)
            n_per = s['n'] / calls
            us = s['us']['mean'] * n_per
            fl = s['flops'] * (s['ntok'] if s['role'] in DENSE else 1) * n_per
            by = s['bytes'] * n_per
            a = fams.setdefault(f, [0.0, 0.0, 0.0, 0.0, 0.0])
            a[0] += us; a[1] += fl; a[2] += by; a[3] += n_per
            if s['role'] in ('moe_gate_up',) and s.get('experts_per_call'): a[4] = s['experts_per_call']
        T = sum(a[0] for a in fams.values())
        w(f'### {lab} ({calls} call(s); {T / 1e3:.2f} ms attributed per ubatch -> {u / T * 1e6:.0f} tok/s for this ubatch)')
        w()
        w('| family | ms | share | launches | TFLOP/s | % of WMMA peak | GB/s | gap to peak (ms) |'); w('|---|---|---|---|---|---|---|---|')
        rows = []
        for f, a in sorted(fams.items(), key=lambda x: -x[1][0]):
            tf = a[1] / a[0] / 1e6 if a[0] else 0
            ideal = a[1] / (peak * 1e12) * 1e6 if a[1] else 0   # us at the WMMA peak (compute only)
            gap = (a[0] - ideal) / 1e3 if a[1] else float('nan')
            rows.append((f, a, tf, gap))
            gbs = a[2] / a[0] / 1e3 if a[0] and a[2] else 0
            w(f'| {f} | {a[0] / 1e3:.3f} | {100 * a[0] / T:.1f} % | {a[3]:.0f} | {tf:.1f} | {100 * tf / peak:.0f} % | {gbs:.0f} | {gap:.3f} |' if a[1] else
              f'| {f} | {a[0] / 1e3:.3f} | {100 * a[0] / T:.1f} % | {a[3]:.0f} | - | - | {gbs:.0f} | - |')
        w()
        moe = [(f, a, tf) for f, a, tf, g in rows if f.startswith('MoE grouped')]
        dense_best = max((tf for f, a, tf, g in rows if f in ('attention GEMMs', 'GDN GEMMs', 'shared expert GEMM')), default=0)
        gaps = sorted(((g, f) for f, a, tf, g in rows if g == g and tf >= 1.0), reverse=True)   # compute families (>= 1 TFLOP/s)
        if gaps: w(f'Largest gap to the WMMA peak among the compute families: {gaps[0][1]} ({gaps[0][0]:.3f} ms per ubatch); next: ' + ', '.join(f'{f} {g:.3f}' for g, f in gaps[1:3]))
        if moe:
            mt = sum(a[0] for f, a, tf in moe); mf = sum(a[1] for f, a, tf in moe)
            ex = [a[4] for f, a, tf in moe if a[4]]
            rows_pe = 8 * u / ex[0] if ex else 8 * u / 256
            w(f'MoE grouped GEMMs: {mt / 1e3:.3f} ms ({100 * mt / T:.1f} %), {mf / mt / 1e6:.1f} TFLOP/s; ~{rows_pe:.0f} routed rows per expert '
              f'({ex[0] if ex else "~256"} experts with rows; {rows_pe / 64:.2f} x the 64-row M tile per expert: each expert weight tile is dequantised '
              f'once per M tile it serves, ~{max(1.0, rows_pe / 64):.1f} times per ubatch, for {min(rows_pe, 64):.0f} rows on average).')
            if dense_best > 0:
                at = mf / (dense_best * 1e12) * 1e6
                w(f'If every MoE GEMM ran at the best dense-GEMM rate of this ubatch ({dense_best:.1f} TFLOP/s): {at / 1e3:.3f} ms, saving '
                  f'{(mt - at) / 1e3:.3f} ms = {100 * (mt - at) / T:.1f} % of the ubatch (estimate; bigger M tiles need more rows per expert, '
                  f'i.e. a bigger ubatch: at ub {u} the routing gives ~{rows_pe:.0f} rows per expert).')
        w()

open(f'{O}/summary.md', 'w').write('\n'.join(md) + '\n')
print('\n'.join(md))

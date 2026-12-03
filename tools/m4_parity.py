"""Greedy parity for M4.
  fetch   XTX_LOG OUT_DIR URL [N]  : for every '=== prompt' section of an `xtx generate` log, request the same prompt ids
                                     from a llama-server (/completion, greedy, ignore_eos, N tokens, n_probs 2) -> OUT_DIR/<name>.json
  compare PLAIN_LOG MTP_LOG REF_DIR: xtx plain greedy (generate --margins, no MTP) vs xtx MTP greedy (must be identical)
                                     and xtx vs llama.cpp (first divergence, near-tie analysis, identical fraction)
Near-tie at a divergence: llama's top-1 minus top-2 probability < 0.1, or xtx's token is llama's top-2."""
import json, math, os, re, sys, urllib.request

STEP = re.compile(r'step (\d+): top1 (\d+) \(([-\d.]+), p ([\d.]+)\) top2 (\d+) \(([-\d.]+), p ([\d.]+)\) gap ([-\d.]+)')


def sections(path):
    out, cur = {}, None
    for l in open(path, errors='replace'):
        l = l.rstrip('\n')
        if l.startswith('=== prompt '):
            cur = os.path.basename(l.split()[2].rstrip(':'))
            out[cur] = {'steps': [], 'ids': None, 'prompt': None, 'decode': ''}
        elif cur:
            s = out[cur]
            m = STEP.search(l)
            if m:
                s['steps'].append(dict(t1=int(m[2]), p1=float(m[4]), t2=int(m[5]), p2=float(m[7]), gap=float(m[8])))
            elif l.startswith('generated ids:'):
                s['ids'] = [int(x) for x in l.split(':', 1)[1].split()]
            elif l.startswith('prompt ids:'):
                s['prompt'] = [int(x) for x in l.split(':', 1)[1].split()]
            elif l.startswith('decode:'):
                s['decode'] = l
    return out


def fetch(log, odir, url, n=256):
    os.makedirs(odir, exist_ok=True)
    for name, s in sections(log).items():
        body = {'prompt': s['prompt'], 'n_predict': n, 'temperature': 0, 'top_k': 1, 'ignore_eos': True, 'n_probs': 2,
                'cache_prompt': False, 'return_tokens': True, 'stream': False, 'samplers': ['top_k']}
        try:
            req = urllib.request.Request(url + '/completion', json.dumps(body).encode(), {'Content-Type': 'application/json'})
            r = json.loads(urllib.request.urlopen(req, timeout=3600).read())
        except Exception as e:
            r = {'error': repr(e)[:300]}
        json.dump(r, open(os.path.join(odir, name + '.json'), 'w'))
        print(f'{name}: {len(s["prompt"] or [])} prompt ids -> {"error" if "error" in r else len(r.get("tokens") or [])} tokens', flush=True)


def ref_parse(r):
    probs = r.get('completion_probabilities') or []
    ids = r.get('tokens') or [e.get('id') for e in probs]
    tops = []
    for e in probs:
        t = e.get('top_logprobs') or e.get('top_probs') or e.get('probs') or []
        row = []
        for c in t[:2]:
            p = c.get('prob', math.exp(c['logprob']) if 'logprob' in c else None)
            row.append((c.get('id'), p))
        tops.append(row)
    return ids, tops


def compare(plain_log, mtp_log, rdir):
    P, M = sections(plain_log), sections(mtp_log)
    mtp_ok = mtp_n = 0
    print('== xtx MTP greedy vs xtx non-MTP greedy (exact identity required)')
    for name, s in P.items():
        m = M.get(name)
        if not m or s['ids'] is None or m['ids'] is None:
            print(f'{name}: MISSING (plain {s["ids"] is not None}, mtp {m is not None and m["ids"] is not None})'); continue
        mtp_n += 1
        if s['ids'] == m['ids']:
            mtp_ok += 1; print(f'{name}: IDENTICAL ({len(s["ids"])} tokens)')
        else:
            n = min(len(s['ids']), len(m['ids'])); k = next((i for i in range(n) if s['ids'][i] != m['ids'][i]), n)
            print(f'{name}: DIFFERENT at token {k} (plain {s["ids"][k] if k < len(s["ids"]) else "-"}, mtp {m["ids"][k] if k < len(m["ids"]) else "-"}; lengths {len(s["ids"])}/{len(m["ids"])})')
    print(f'MTP-vs-plain identity: {mtp_ok}/{mtp_n} prompts identical' + ('' if mtp_ok == mtp_n else '  <-- NOT ACHIEVED'))
    print('== xtx (non-MTP) vs llama.cpp greedy')
    tot = same = full = 0
    for name, s in P.items():
        f = os.path.join(rdir, name + '.json')
        if not os.path.exists(f) or s['ids'] is None:
            print(f'{name}: no reference'); continue
        r = json.load(open(f))
        if 'error' in r:
            print(f'{name}: reference error {r["error"]}'); continue
        ri, rt = ref_parse(r)
        xi = s['ids']
        n = min(len(xi), len(ri))
        k = next((i for i in range(n) if xi[i] != ri[i]), n)
        eq = sum(1 for i in range(n) if xi[i] == ri[i])
        tot += n; same += k
        if k == n:
            full += 1; print(f'{name}: IDENTICAL for all {n} tokens'); continue
        lt = rt[k] if k < len(rt) else []
        x = s['steps'][k] if k < len(s['steps']) else None
        lp = ' '.join(f'{i}:{p:.3f}' for i, p in lt if p is not None)
        tied = (len(lt) == 2 and lt[0][1] is not None and lt[1][1] is not None and lt[0][1] - lt[1][1] < 0.1) or (len(lt) == 2 and xi[k] == lt[1][0]) \
            or (x is not None and x['p1'] - x['p2'] < 0.1)
        print(f'{name}: first divergence at token {k} of {n} (prefix {100 * k / n:.0f}%, positionwise equal {100 * eq / n:.0f}%): '
              f'xtx {xi[k]} vs llama {ri[k]}; llama top2 [{lp}]' + (f'; xtx top1 {x["t1"]} p {x["p1"]:.3f} top2 {x["t2"]} p {x["p2"]:.3f}' if x else '')
              + ('  NEAR-TIE' if tied else '  NOT a near-tie'))
    if tot:
        print(f'xtx-vs-llama: {full} prompts fully identical; identical prefix tokens {same}/{tot} = {100 * same / tot:.1f}%')


if __name__ == '__main__':
    if sys.argv[1] == 'fetch':
        fetch(sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5]) if len(sys.argv) > 5 else 256)
    else:
        compare(sys.argv[2], sys.argv[3], sys.argv[4])

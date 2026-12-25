"""PP/TG vs depth against a llama-server (or xtx serve), same protocol as `xtx depth-bench`: per depth D fill D tokens (cache_prompt), then WARMUP + REPS requests = cached D-token
prefix + a different CHUNK of new tokens (PP at depth D, from the server's timings) + GEN greedy tokens
(TG = (predicted_n - 1) / predicted_ms), draft acceptance from timings.draft_n / draft_n_accepted when present.
Token ids: --ids FILE (JSON array written by `xtx depth-bench --dump-ids`, so both engines get IDENTICAL ids), or
--filler-text F1[,F2] (real text tokenised by the server's /tokenize in 400000-character chunks, add_special false), or the synthetic LCG ids of `xtx depth-bench` without --filler-text.
usage: python3 tools/llama_depth.py --url http://localhost:18080 [--ids F | --filler-text F] [--depths 0,65536,126976]
       [--chunk 2048] [--gen 128] [--reps 5] [--warmup 1] [--label L] [--json OUT] [--save-gen GEN.json]"""
import argparse, glob, json, pathlib, statistics, threading, urllib.request

ap = argparse.ArgumentParser()
ap.add_argument('--url', default='http://localhost:18080')
ap.add_argument('--depths', default='0,65536,126976')
ap.add_argument('--chunk', type=int, default=2048)
ap.add_argument('--gen', type=int, default=128)
ap.add_argument('--reps', type=int, default=5)
ap.add_argument('--warmup', type=int, default=1)
ap.add_argument('--ids')
ap.add_argument('--filler-text')
ap.add_argument('--label', default='llama.cpp')
ap.add_argument('--json')
ap.add_argument('--warm-pass', action='store_true', help='after the reps, send the same chunks again (1 token): prefill speed with the data of the text in RAM (pp_warm)')
ap.add_argument('--save-gen', help='JSON {"<depth>": [[generated ids of each rep, warmup first]]} for xtx depth-bench --forced-gen')
a = ap.parse_args()
depths = [int(x) for x in a.depths.split(',')]
need = max(depths) + (a.reps + a.warmup + 2) * a.chunk


def filler(n):  # identical to src/gen.rs filler(): ids 200 .. 150199 (no special tokens in that range)
    s, v, M = 0x9E3779B97F4A7C15, [], (1 << 64) - 1
    while len(v) < n:
        s = (s * 6364136223846793005 + 1442695040888963407) & M
        v.append(200 + (s >> 33) % 150000)
    return v


def post(path, body, timeout=14400):
    req = urllib.request.Request(a.url + path, json.dumps(body).encode(), {'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


# GPU telemetry: sclk MHz, power W, temp C sampled while a request runs
_vram = glob.glob('/sys/class/drm/card*/device/mem_info_vram_used')   # first AMD GPU with a VRAM counter
HW = (glob.glob(str(pathlib.Path(_vram[0]).parent / 'hwmon/hwmon*')) or [None])[0] if _vram else None


def rd(p):
    try:
        return int(open(p).read())
    except Exception:
        return None


class Tel:
    def __enter__(self):
        self.rows, self.stop = [], threading.Event()
        def loop():
            while not self.stop.is_set():
                if HW:
                    self.rows.append((rd(HW + '/freq1_input'), rd(HW + '/power1_average'), rd(HW + '/temp1_input')))
                self.stop.wait(0.15)
        self.th = threading.Thread(target=loop, daemon=True); self.th.start(); return self
    def __exit__(self, *x):
        self.stop.set(); self.th.join()
    def s(self):
        f = [r[0] / 1e6 for r in self.rows if r[0]]; p = [r[1] / 1e6 for r in self.rows if r[1]]; t = [r[2] / 1e3 for r in self.rows if r[2]]
        return f'sclk {statistics.mean(f):.0f} MHz, {statistics.mean(p):.0f} W, {max(t):.0f} C' if f and p and t else 'no telemetry'


def run(prompt, n):
    with Tel() as tel:
        r = post('/completion', {'prompt': prompt, 'n_predict': n, 'temperature': 0, 'top_k': 1, 'ignore_eos': True,
                                 'cache_prompt': True, 'stream': False, 'samplers': ['top_k'], 'return_tokens': True})
        t = r['timings']
    run.last_tokens = r.get('tokens') or []
    pp = t['prompt_n'] / t['prompt_ms'] * 1000 if t['prompt_n'] and t['prompt_ms'] else None
    tg = (t['predicted_n'] - 1) / t['predicted_ms'] * 1000 if t['predicted_n'] > 1 else None
    acc = t['draft_n_accepted'] / t['draft_n'] if t.get('draft_n') else None
    return t, pp, tg, acc, tel.s()


if a.ids:
    toks = json.load(open(a.ids))
elif a.filler_text:
    toks = []
    for f in a.filler_text.split(','):
        text = open(f, encoding='utf-8', errors='replace').read()
        for i in range(0, len(text), 400_000):
            toks += post('/tokenize', {'content': text[i:i + 400_000], 'add_special': False})['tokens']
        if len(toks) >= need:
            break
else:
    toks = filler(need)
assert len(toks) >= need, f'{len(toks)} ids < {need} needed'
print(f'[{a.label}] ids: {len(toks)} ({"file " + a.ids if a.ids else "text" if a.filler_text else "synthetic"}), first 5 {toks[:5]}', flush=True)
out = {'label': a.label, 'depths': {}}
gens = {}
med = statistics.median
for d in depths:
    prefix = toks[:d]
    if d:
        t, pp, _, _, tl = run(prefix, 1)
        print(f'  depth {d}: fill {t["prompt_n"]} tokens at {pp:.0f} tok/s (cache {t["cache_n"]}; {tl})', flush=True)
    pps, tgs, accs = [], [], []
    for i in range(a.warmup + a.reps):
        off = d + (i + 1) * a.chunk
        t, pp, tg, acc, tl = run(prefix + toks[off:off + a.chunk], a.gen)
        gens.setdefault(str(d), []).append(run.last_tokens)
        print(f'  d={d} rep {i}{" (warmup)" if i < a.warmup else ""}: pp {pp:.0f} tok/s, tg {tg:.1f} tok/s'
              f'{"" if acc is None else f", draft acceptance {100 * acc:.1f}%"} (cache {t["cache_n"]}, new {t["prompt_n"]}, '
              f'predicted {t["predicted_n"]}; {tl})', flush=True)
        if i >= a.warmup:
            pps.append(pp); tgs.append(tg)
            if acc is not None:
                accs.append(acc)
    acc_s = f', acceptance {100 * med(accs):.1f}% (min {100 * min(accs):.1f} max {100 * max(accs):.1f})' if accs else ''
    print(f'RESULT {a.label} depth {d}: PP {med(pps):.0f} tok/s (min {min(pps):.0f} max {max(pps):.0f}), '
          f'TG {med(tgs):.1f} tok/s (min {min(tgs):.1f} max {max(tgs):.1f}){acc_s}', flush=True)
    out['depths'][d] = {'pp': pps, 'tg': tgs, 'acc': accs}
    if a.warm_pass:
        warm = []
        for i in range(a.warmup + a.reps):
            off = d + (i + 1) * a.chunk
            t, pp, _, _, tl = run(prefix + toks[off:off + a.chunk], 1)
            ok = t['prompt_n'] >= a.chunk // 2 and i >= a.warmup   # a prompt-cache hit on the chunk is not a prefill speed
            print(f'  d={d} warm pass {i}: pp {pp or 0:.0f} tok/s (cache {t["cache_n"]}, new {t["prompt_n"]}{"" if ok else ", not used"}; {tl})', flush=True)
            if ok:
                warm.append(pp)
        if warm:
            print(f'WARM {a.label} depth {d}: PP {med(warm):.0f} tok/s (min {min(warm):.0f} max {max(warm):.0f})', flush=True)
        out['depths'][d]['pp_warm'] = warm
if a.json:
    json.dump(out, open(a.json, 'w'), indent=1)
if a.save_gen:
    json.dump(gens, open(a.save_gen, 'w'))

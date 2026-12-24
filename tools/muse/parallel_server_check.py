#!/usr/bin/env python3
"""Requests at the same time (HTTP only):
  parallel_server_check.py --url URL --out F.json [--ref F.json] [--parallel N]   texts of 15 chats and of 4 conversations with long prompts
  parallel_server_check.py --url URL --speed N                                    tokens per second with 1 .. N requests at the same time
--ref: the --out file of a server with one slot (--parallel 1). In the exact mode (XTX_DENSE_VERIFY=exact) and with the same prefill
chunks (--prefill-chunk = -ub) the texts must be equal. Exit status 1: a text is different."""
import json, sys, threading, time, urllib.request

a = sys.argv[1:]
opt = lambda n, d=None: a[a.index(n) + 1] if n in a else d
U = opt("--url", "http://127.0.0.1:8094")
if ":8080" in U: sys.exit("port 8080 is the service port")
def ask(b):
    r = json.load(urllib.request.urlopen(urllib.request.Request(U + "/v1/chat/completions", json.dumps(b).encode(), {"Content-Type": "application/json"}), timeout=900))
    return r["choices"][0]["message"], r["timings"]
def run(jobs, n):
    """jobs: functions; n at the same time, in order"""
    q, lock, out, err = list(enumerate(jobs)), threading.Lock(), [None] * len(jobs), []
    def work():
        while True:
            with lock:
                if not q or err: return
                i, f = q.pop(0)
            try: out[i] = f()
            except Exception as x: err.append(x)
    ts = [threading.Thread(target=work) for _ in range(n)]
    for t in ts: t.start()
    for t in ts: t.join()
    if err: raise err[0]
    return out


u = lambda s: {"role": "user", "content": s}
P = {"code": "Write a Python class for an LRU cache with get, put and delete. Add type hints and docstrings.", "prose": "Write a short story about a lighthouse keeper who finds a radio.",
     "italian": "Spiegami la differenza tra RAM e VRAM.", "json": "Give the 6 largest cities of Italy with their inhabitants as a JSON array.", "math": "A train goes 180 km in 1.5 hours and then 100 km in 2 hours. What is its mean speed? Show each step."}
if "--speed" in a:
    for n in range(1, int(opt("--speed")) + 1):
        ps = (list(P.values()) * 3)[:3 * n]
        t0 = time.time()
        r = run([lambda p=p: ask({"messages": [u(p)], "max_tokens": 400, "temperature": 0, "reasoning_effort": "low"})[1] for p in ps], n)
        dt = time.time() - t0
        tok = sum(t["predicted_n"] for t in r)
        print(f"{n} at the same time: {tok} tokens in {dt:.1f} s = {tok / dt:.1f} tok/s in total, {sum(t['predicted_per_second'] for t in r) / len(r):.1f} per request", flush=True)
    sys.exit()
MODES = {"greedy": {"temperature": 0}, "sampled": {"temperature": 1.0, "top_k": 64, "top_p": 0.95, "seed": 7}, "penalties": {"temperature": 0.8, "seed": 11, "repeat_penalty": 1.1, "repeat_last_n": 128, "presence_penalty": 0.3}}
doc, q4 = open("docs/models/muse-glimmer.md").read(), open("docs/models/qwen4.md").read()
TEXTS = [doc[:36000], q4[:20000], doc[-12000:], q4[-26000:]]
def chat(p, mo): return lambda: ask({"messages": [u(p)], "max_tokens": 300, "reasoning_effort": "low", **mo})[0]
def conv(t):
    def f():
        ms, out = [u(t + "\n\nWhat is the subject of this text?")], []
        for nxt in ("Give one number from the text and say what it is.", "Write the numbers from 1 to 30.", None):
            m, tm = ask({"messages": ms, "max_tokens": 120, "temperature": 0, "reasoning_effort": "low"})
            out.append([m.get("reasoning_content"), m.get("content"), tm["cache_n"]])
            ms += [{"role": "assistant", "content": m.get("content") or "-"}, u(nxt or "")]
        return out
    return f
jobs = {**{f"{m} {n}": chat(p, mo) for m, mo in MODES.items() for n, p in P.items()}, **{f"conversation {i}": conv(t) for i, t in enumerate(TEXTS)}}
t0 = time.time()
res = dict(zip(jobs, run(list(jobs.values()), int(opt("--parallel", "3")))))
print(f"{len(jobs)} jobs in {time.time() - t0:.1f} s; tokens from the cache per turn:", {k: [t[2] for t in v] for k, v in res.items() if k.startswith("conv")})
if opt("--out"): json.dump(res, open(opt("--out"), "w"), indent=1)
if opt("--ref"):
    ref, bad = json.load(open(opt("--ref"))), []
    for k, v in res.items():
        x, y = ([[t[:2] for t in z] for z in (ref[k], v)] if k.startswith("conv") else (ref[k], v))
        if x != y: bad.append(k)
    print(f"{'FAIL' if bad else 'PASS'}: {len(res) - len(bad)} of {len(res)} equal {bad}")
    sys.exit(bool(bad))

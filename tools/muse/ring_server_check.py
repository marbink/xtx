#!/usr/bin/env python3
"""Prompt cache check of `xtx serve` for Muse with KV rings (HTTP only).

  ring_server_check.py --url http://127.0.0.1:8094 --out NEW.json [--ref OLD.json] [--exact NAME] [--skip NAME]

Sends a fixed sequence of greedy chats that uses each path of the prompt cache: a cold prompt, the same prompt again, a next
turn, another conversation, the return to the first one, an edit in the middle, a shared system prompt. --ref: the --out file
of a server without rings (XTX_DENSE_KV_RING=off): the tokens must be equal up to a near tie (the reference gives the two
tokens less than 0.3 difference in log probability: the length of the cached prefix changes the chunks of the prefill, and
so the last bits of the KV cache). --exact NAME: log probabilities and tokens of this request must be bit-exact. --skip NAME:
do not send this request (without `other`, the request `return` uses a device snapshot and not the host RAM).
Source of the long texts: the documents of this repository."""
import json
import sys
import time
import urllib.request


def main():
    a = sys.argv[1:]
    def opt(n, d=None): return a[a.index(n) + 1] if n in a else d
    url = opt("--url", "http://127.0.0.1:8094")
    if ":8080" in url: sys.exit("port 8080 is the service port: use another one")
    doc = open("docs/models/muse-glimmer.md").read()
    A, B, S = doc[:36000], open("docs/models/qwen4.md").read()[:20000], doc[-9000:]
    q = lambda t, s: {"role": "user", "content": t + "\n\n" + s}
    u = lambda s: {"role": "user", "content": s}
    y = {"role": "system", "content": "You answer questions about this text.\n" + S}
    out = []

    def ask(name, msgs, n=48):
        if name == opt("--skip"): return
        body = json.dumps({"messages": msgs, "temperature": 0, "max_tokens": n, "logprobs": True, "top_logprobs": 5}).encode()
        t = time.time()
        r = json.load(urllib.request.urlopen(urllib.request.Request(url + "/v1/chat/completions", data=body, headers={"Content-Type": "application/json"}), timeout=600))
        m, tm = r["choices"][0]["message"], r.get("timings", {})
        text = (m.get("reasoning_content") or "") + "|" + (m.get("content") or "")
        lp = [(t["token"], t["logprob"], {x["token"]: x["logprob"] for x in t["top_logprobs"]}) for t in ((r["choices"][0].get("logprobs") or {}).get("content") or [])]
        out.append({"name": name, "text": text, "lp": lp, "cache_n": tm.get("cache_n"), "prompt_n": tm.get("prompt_n"), "prompt_ms": tm.get("prompt_ms"), "s": time.time() - t})
        print(f"{name:14} cache {tm.get('cache_n')} prompt {tm.get('prompt_n')} in {tm.get('prompt_ms', 0):.0f} ms  {text[:70]!r}", flush=True)

    a1 = [q(A, "Name the main parts of this design.")]
    a2 = a1 + [{"role": "assistant", "content": "The core, the models, the kernels and the tools."}, u("Which of these has the server?")]
    a3 = a2 + [{"role": "assistant", "content": "The core has the server."}, u("Write a list of the numbers from 1 to 40.")]
    b1 = [q(B, "What does this program do?")]
    ask("cold", a1)
    ask("repeat", a1)
    ask("turn2", a2)
    ask("turn3", a3, 200)
    ask("other", b1)
    ask("return", a3 + [{"role": "assistant", "content": "Done."}, u("Say hello in Italian.")])
    ask("turn2-again", a2)
    ask("edit-middle", [q(A[:20000] + "\nEDITED.\n" + A[20000:], "Name the main parts of this design.")])
    ask("system-1", [y, u("What is the subject?")])
    ask("system-2", [y, u("Give one detail of the text.")])
    ask("short", [u("What is the capital of France?")])
    ask("system-3", [y, u("Is there a table in the text?")])
    json.dump(out, open(opt("--out", "/dev/null"), "w"), indent=1)
    if opt("--ref"):
        new, bad = {n["name"]: n for n in out}, 0
        for r in json.load(open(opt("--ref"))):
            n = new.get(r["name"])
            if not n: continue
            if not r["lp"] or not n["lp"]: sys.exit("no log probabilities in the answer")
            k = next((i for i, (x, y) in enumerate(zip(r["lp"], n["lp"])) if x[0] != y[0]), None)
            d = max(abs(x[1] - y[1]) for x, y in list(zip(r["lp"], n["lp"]))[:k])  if k != 0 else 0.0
            msg, ok = f"{len(r['lp'])} tokens equal", len(r["lp"]) == len(n["lp"])
            if k is not None:
                gap = r["lp"][k][1] - r["lp"][k][2].get(n["lp"][k][0], -99)
                msg, ok = f"token {k}: {r['lp'][k][0]!r} -> {n['lp'][k][0]!r}, gap {gap:.3f}", gap < 0.3
            if r["name"] == opt("--exact"): ok = ok and k is None and d == 0
            bad += not ok
            print(f"{'PASS' if ok else 'FAIL'} {r['name']:14} {msg}; largest log probability difference before it {d:.4f}")
        sys.exit(bad > 0)


main()

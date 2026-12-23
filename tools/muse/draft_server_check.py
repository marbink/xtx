#!/usr/bin/env python3
"""A server with drafts must give the same texts as a server without drafts (HTTP only):
  draft_server_check.py --url URL --out F.json [--ref F.json]
Greedy and sampled (fixed seed, with and without penalties) chats, tool calls and a JSON schema. The decode speed of each
request is in the output. Exit status 1: a text is different."""
import json, sys, urllib.request

a = sys.argv[1:]
opt = lambda n, d=None: a[a.index(n) + 1] if n in a else d
U = opt("--url", "http://127.0.0.1:8094")
if ":8080" in U: sys.exit("port 8080 is the service port")
T = [{"type": "function", "function": {"name": "write_file", "description": "Write a text file", "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}, "overwrite": {"type": "boolean"}}, "required": ["path", "content"]}}}]
S = {"response_format": {"type": "json_schema", "json_schema": {"name": "r", "schema": {"type": "array", "items": {"type": "object", "properties": {"city": {"type": "string"}, "inhabitants": {"type": "integer"}}, "required": ["city", "inhabitants"]}}}}}
P = {"code": "Write a Python class for an LRU cache with get, put and delete. Add type hints and docstrings.", "prose": "Write a short story about a lighthouse keeper who finds a radio.",
     "italian": "Spiegami la differenza tra RAM e VRAM.", "tool": "Write the file fib.py with a function that gives the first n Fibonacci numbers, with a docstring and a test.", "schema": "Give the 6 largest cities of Italy with their inhabitants."}
MODES = {"greedy": {"temperature": 0}, "sampled": {"temperature": 1.0, "top_k": 64, "top_p": 0.95, "seed": 7}, "penalties": {"temperature": 0.8, "seed": 11, "repeat_penalty": 1.1, "repeat_last_n": 128, "presence_penalty": 0.3}}
out, tot = [], [0, 0]
for m, mo in MODES.items():
    for n, p in P.items():
        b = {"messages": [{"role": "user", "content": p}], "max_tokens": 400, "reasoning_effort": "low", **mo, **({"tools": T} if n == "tool" else S if n == "schema" else {})}
        r = json.load(urllib.request.urlopen(urllib.request.Request(U + "/v1/chat/completions", json.dumps(b).encode(), {"Content-Type": "application/json"}), timeout=600))
        c, t = r["choices"][0]["message"], r["timings"]
        out.append({"name": f"{m} {n}", "msg": [c.get("reasoning_content"), c.get("content"), [x["function"] for x in c.get("tool_calls") or []]]})
        tot[0] += t["predicted_n"]; tot[1] += t["predicted_ms"]
        print(f"{m:10} {n:8} {t['predicted_n']:4} tokens {t['predicted_per_second']:6.1f} tok/s, drafts {t.get('draft_n_accepted', 0)} of {t.get('draft_n', 0)}", flush=True)
print(f"TOTAL {tot[0] / tot[1] * 1000:.1f} tok/s")
if opt("--out"): json.dump(out, open(opt("--out"), "w"), indent=1)
if opt("--ref"):
    bad = [n["name"] for r, n in zip(json.load(open(opt("--ref"))), out) if r != n]
    print(f"{'FAIL' if bad else 'PASS'}: {len(out) - len(bad)} of {len(out)} messages equal {bad}")
    sys.exit(bool(bad))

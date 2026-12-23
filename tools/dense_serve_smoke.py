#!/usr/bin/env python3
"""Smoke test of a running `xtx serve` (HTTP only, no GPU access of its own). Used for the dense model (stage 3).

  dense_serve_smoke.py --url http://127.0.0.1:8093 --ref GEN.json [--repo DIR] [--out DIR] [--strip REGEX] [--tools]

--strip: the message headers in the GEN.json text of a model with an output parser (the server text is then reasoning +
content). --tools: the model has tool calls (default: a request with tools must get 400).

GEN.json: the output of `xtx generate ... --chat --out-json GEN.json --last-dec 1` for the same prompts, with the same
chat date (XTX_CHAT_DATE) and the same number of tokens (--n 64): the greedy reference of the server.
Checks (each prints PASS / FAIL / INFO; exit 1 when a required check fails):
  health      GET /health is 200, GET /v1/models names a model
  greedy      chat, temperature 0, max_tokens 64: the content equals the `generate` text of each prompt
  stream      the same request with "stream": the concatenated deltas equal the non-stream content
  completion  POST /completion and /v1/completions (prompt text): status 200, a non-empty text
  stop        a stop string from the middle of the greedy text: finish "stop", the text ends before it
  seed        sampled request (temperature 0.8, seed 1234) two times: the same text; another seed: INFO only
  cancel      a stream request closed after a few chunks; the next greedy request gives the reference text again
  tools       a request with tools: refused with 400, or with --tools status 200
  context     a prompt longer than the context: 400 exceed_context_size_error
  cache       the same conversation prefix two times: INFO (timings.cache_n of the second request)
"""
import json
import os
import re
import socket
import sys
import time
import urllib.error
import urllib.request

FAILS = []


def say(tag, name, msg):
    print(f"[{tag}] {name}: {msg}", flush=True)
    if tag == "FAIL": FAILS.append(name)


def text_of(m): return (m.get("reasoning_content") or "") + (m.get("content") or "")


def post(url, body, timeout=300):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read().decode())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read().decode() or "{}")


def get(url):
    with urllib.request.urlopen(url, timeout=60) as r:
        return r.status, r.read().decode()


def stream(url, body, max_chunks=None):
    """SSE request: returns (content, finish_reason, chunks); closes the connection after max_chunks chunks"""
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    out, fin, n = [], None, 0
    r = urllib.request.urlopen(req, timeout=300)
    try:
        for line in r:
            line = line.decode().strip()
            if not line.startswith("data:"): continue
            d = line[5:].strip()
            if d == "[DONE]": break
            j = json.loads(d)
            ch = j.get("choices", [{}])[0]
            out.append(text_of(ch.get("delta", {})))
            fin = ch.get("finish_reason") or fin
            n += 1
            if max_chunks and n >= max_chunks: break
    finally:
        r.close()
    return "".join(out), fin, n


def chat(base, text, **kw):
    b = {"messages": [{"role": "user", "content": text}], "temperature": 0, "max_tokens": 64}
    b.update(kw)
    return post(base + "/v1/chat/completions", b)


def main():
    a = sys.argv[1:]
    def opt(n, d=None): return a[a.index(n) + 1] if n in a else d
    base, ref_p, repo = opt("--url", "http://127.0.0.1:8093"), opt("--ref"), opt("--repo", ".")
    if not ref_p: sys.exit(__doc__)
    if ":8080" in base: sys.exit("port 8080 is the service port: use another one")
    ref = json.load(open(ref_p))
    prompts = []
    for r in ref:
        path = r["name"][3:] if r["name"].startswith("/w/") else r["name"]
        prompts.append((os.path.basename(path), open(os.path.join(repo, path)).read(), re.sub(opt("--strip"), "", r["content"]) if opt("--strip") else r["content"]))

    st, body = get(base + "/health")
    say("PASS" if st == 200 else "FAIL", "health", f"/health {st} {body.strip()[:80]}")
    st, body = get(base + "/v1/models")
    say("PASS" if st == 200 and "id" in body else "FAIL", "health", f"/v1/models {st} {body.strip()[:120]}")

    greedy = {}
    for name, text, want in prompts:
        st, j = chat(base, text)
        got = j.get("choices", [{}])[0].get("message", {}) if st == 200 else {}
        greedy[name] = got = text_of(got)
        ok = st == 200 and got.strip() == want.strip()
        say("PASS" if ok else "FAIL", "greedy", f"{name}: {'equal to generate' if ok else f'status {st}, got {got[:120]!r}, want {want[:120]!r}'}"
            f" (finish {j.get('choices', [{}])[0].get('finish_reason')}, {j.get('usage', {})})")

    name, text, want = prompts[0]
    s, fin, n = stream(base + "/v1/chat/completions", {"messages": [{"role": "user", "content": text}], "temperature": 0, "max_tokens": 64, "stream": True})
    say("PASS" if s.strip() == greedy[name].strip() and n > 1 else "FAIL", "stream", f"{n} chunks, finish {fin}, equal to non-stream: {s.strip() == greedy[name].strip()}")

    st, j = post(base + "/completion", {"prompt": "The capital of France is", "n_predict": 16, "temperature": 0})
    say("PASS" if st == 200 and j.get("content") else "FAIL", "completion", f"/completion {st}: {j.get('content', j)!r:.120} (prompt tokens {j.get('tokens_evaluated', j.get('timings', {}).get('prompt_n'))})")
    st, j = post(base + "/v1/completions", {"prompt": "The capital of France is", "max_tokens": 16, "temperature": 0})
    say("PASS" if st == 200 and j.get("choices", [{}])[0].get("text") else "FAIL", "completion", f"/v1/completions {st}: {j.get('choices', [{}])[0].get('text', j)!r:.120}")

    g = greedy[name].strip()
    words = [w for w in g.split() if len(w) >= 4 and g.index(w) > 10]
    if words:
        w = words[len(words) // 2]
        st, j = chat(base, text, stop=[w])
        c = j.get("choices", [{}])[0]
        got = text_of(c.get("message", {}))
        ok = st == 200 and c.get("finish_reason") == "stop" and w not in got and g.startswith(got.strip()) and len(got.strip()) < len(g)
        say("PASS" if ok else "FAIL", "stop", f"stop {w!r}: finish {c.get('finish_reason')}, {len(got)} chars of {len(g)}")
    else:
        say("INFO", "stop", "no stop word found in the greedy text: not checked")

    samp = dict(temperature=0.8, top_k=40, top_p=0.95, seed=1234, max_tokens=48)
    r1 = chat(base, text, **samp)[1].get("choices", [{}])[0].get("message", {})
    r2 = chat(base, text, **samp)[1].get("choices", [{}])[0].get("message", {})
    r1, r2 = text_of(r1), text_of(r2)
    say("PASS" if r1 and r1 == r2 else "FAIL", "seed", f"seed 1234 two times: {'same text' if r1 == r2 else 'DIFFERENT'} ({r1!r:.80})")
    r3 = chat(base, text, **dict(samp, seed=999))[1].get("choices", [{}])[0].get("message", {})
    r3 = text_of(r3)
    say("INFO", "seed", f"seed 999 {'differs' if r3 != r1 else 'gives the same text'} ({r3!r:.80}); greedy differs from seed 1234: {r1 != greedy[name]}")

    try:
        s, fin, n = stream(base + "/v1/chat/completions", {"messages": [{"role": "user", "content": "Count from 1 to 500, one number per line."}],
                           "temperature": 0, "max_tokens": 1500, "stream": True}, max_chunks=5)
        say("PASS" if n == 5 else "FAIL", "cancel", f"closed the stream after {n} chunks")
    except (OSError, socket.error) as e:
        say("FAIL", "cancel", f"stream error {e}")
    time.sleep(1)
    st, j = chat(base, text)
    got = text_of(j.get("choices", [{}])[0].get("message", {}))
    say("PASS" if st == 200 and got.strip() == want.strip() else "FAIL", "cancel", f"next greedy request after the cancel: {'equal to generate' if got.strip() == want.strip() else repr(got[:120])}")

    tools = [{"type": "function", "function": {"name": "get_weather", "description": "weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}}]
    st, j = chat(base, "What is the weather in Paris?", tools=tools)
    say("PASS" if (st == 200 if "--tools" in a else st == 400 and "tool" in json.dumps(j).lower()) else "FAIL", "tools", f"status {st}: {json.dumps(j)[:160]}")

    st, j = post(base + "/completion", {"prompt": "word " * 12000, "n_predict": 4})
    say("PASS" if st == 400 and "exceed" in json.dumps(j) else "FAIL", "context", f"status {st}: {json.dumps(j)[:160]}")

    sysmsg = "You are a careful assistant. " * 120
    conv = lambda q: {"messages": [{"role": "system", "content": sysmsg}, {"role": "user", "content": q}], "temperature": 0, "max_tokens": 8}
    post(base + "/v1/chat/completions", conv("Name one colour."))
    st, j = post(base + "/v1/chat/completions", conv("Name one animal."))
    say("INFO", "cache", f"second request with the same prefix: status {st}, timings {j.get('timings', {})}")

    print(f"SERVE SMOKE {'PASS' if not FAILS else 'FAIL'}" + (f": {sorted(set(FAILS))}" if FAILS else ""))
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()

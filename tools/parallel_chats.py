#!/usr/bin/env python3
"""Long conversations at the same time (README table "Several long conversations"): first token and total speed of the follow-up turns.

parallel_chats.py URL N KTOK TEXT_FILE... [--turns 2] [--gen 256]
  N conversations with about KTOK thousand tokens of the text files; all send their request at the same time. Turn 0 reads the
  text, each later turn adds one short question. Works with xtx serve and llama-server. `read again` = prompt tokens that the
  server computed: about 280 in xtx (answer end and question), much more when the conversation was not in the cache.
"""
import argparse, json, threading, time, urllib.request

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("url"); ap.add_argument("n", type=int); ap.add_argument("ktok", type=float); ap.add_argument("text", nargs="+")
ap.add_argument("--turns", type=int, default=2); ap.add_argument("--gen", type=int, default=256)
a = ap.parse_args()
ASK = ["Which part is the most technical? Explain it.", "List ten facts from the document.", "Write a short critique of the text.", "Explain the last section in detail."]


def post(path, body, timeout=1800):
    r = urllib.request.Request(a.url.rstrip("/") + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    return urllib.request.urlopen(r, timeout=timeout)


def chat(msgs):
    t0, first, text, usage, tm = time.time(), 0.0, "", {}, {}
    body = dict(messages=msgs, max_tokens=a.gen, temperature=0, ignore_eos=True, stream=True, stream_options=dict(include_usage=True),
                chat_template_kwargs=dict(enable_thinking=False))
    for line in post("/v1/chat/completions", body):
        if not line.startswith(b"data: {"): continue
        j = json.loads(line[6:]); usage = j.get("usage") or usage; tm = j.get("timings") or tm
        for c in j.get("choices", []):
            if c["delta"].get("content"): first = first or time.time() - t0; text += c["delta"]["content"]
    return text, first, usage.get("completion_tokens", 0), tm.get("prompt_n")


corpus = "".join(open(f, errors="replace").read() for f in a.text)
want, convs = int(a.ktok * 1000), []
for i in range(a.n):
    o = len(corpus) * i // a.n
    t = (corpus[o:] + corpus[:o])[:want * 5]
    n = len(json.load(post("/tokenize", dict(content=t)))["tokens"])
    if n < want: raise SystemExit(f"the text files have only {n} tokens, {want} are necessary")
    convs.append([dict(role="user", content=f"Document {i}:\n{t[:len(t) * want // n]}\n\nSummarize the main topics of this document.")])
tok = wall = 0
for turn in range(a.turns + 1):
    res = [None] * a.n
    def run(i): res[i] = chat(convs[i])
    th = [threading.Thread(target=run, args=(i,)) for i in range(a.n)]
    t0 = time.time(); [x.start() for x in th]; [x.join() for x in th]; w = time.time() - t0
    if None in res: raise SystemExit("a request failed")
    n = sum(r[2] for r in res)
    print(f"turn {turn}: {w:.1f} s, total {n / w:.1f} tok/s, first token {' '.join(f'{r[1]:.2f}' for r in res)} s, read again {' '.join(str(r[3]) for r in res)}", flush=True)
    if turn: tok += n; wall += w
    for i, r in enumerate(res): convs[i] += [dict(role="assistant", content=r[0]), dict(role="user", content=ASK[turn % 4])]
if wall: print(f"{a.n} x {a.ktok:g}k, follow-up turns: {tok / wall:.1f} tok/s")

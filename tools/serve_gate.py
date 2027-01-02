#!/usr/bin/env python3
"""Client and verdict of the server speed gate (tools/serve_gate.sh, docs/TESTING.md "Server speed gate").

  serve_gate.py run URL OUT.json --text FILE[,FILE] --depths 4096,32768 [--par 2,3] [--images icon,earth,page] [--quick]
  serve_gate.py compare BASELINE.json RUN.json...      verdict: the median of the runs (server starts) against the baseline
  serve_gate.py baseline OUT.json LABEL RUN.json...    write the baseline: median, smallest and largest value of each metric

Metrics (*_ms: lower is better; *_tps, *_cps: higher is better). All texts are greedy and the same in each run:
  short.*        the prompts of tools/m4_prompts and tools/q6_prompts, one at a time
  d<N>.*         a prompt of N tokens: cold_ttft_ms = text that the server did not read before; ttft_ms / pp_tps = the same text again,
                 without the prompt cache; tg_tps = decode; next_ttft_ms = the next turn of the conversation
  par<N>.*       N conversations of 8000 tokens at the same time: read_ms = the last first token of the turn that reads the
                 texts; ttft_ms and tg_tps (all together) = the next turns, which arrive in another order each time
  join.*         a new prompt of 8000 tokens arrives during an answer: ttft_ms of the new prompt; cps (characters per second)
                 and gap_ms (longest pause) of the answer until then
  img.<NAME>.*   new_ms = first token with a new image; again_ms = the same request; question_ms = another question; tg_tps
  img.join.*     as join, with an image in place of the text (no cps: the time is too short)
The files hold numbers and hashes only, no text.
"""
import hashlib, json, os, statistics as st, sys, threading, time, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
ASK = ["Summarize the main topics of this document.", "Which part is the most technical? Explain it.", "List ten facts from the document.",
       "Write a short critique of the text.", "Explain the last section in detail."]
PAR_TOK = 8000


def post(url, path, body):
    r = urllib.request.Request(url + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    return urllib.request.urlopen(r, timeout=1800)


def chat(url, msgs, n, seen=None):
    """one greedy request of exactly n tokens; seen: list that gets (time, characters) of each part as it arrives"""
    body = dict(messages=msgs, max_tokens=n, temperature=0, ignore_eos=True, stream=True, stream_options=dict(include_usage=True),
                chat_template_kwargs=dict(enable_thinking=False))
    t0, first, text, tm = time.time(), None, "", {}
    with post(url, "/v1/chat/completions", body) as r:
        for l in r:
            if not l.startswith(b"data: {"):
                continue
            j = json.loads(l[6:])
            if "error" in j:
                raise RuntimeError(j["error"])
            tm = j.get("timings") or tm
            for c in j.get("choices", []):
                d = c["delta"].get("content") or c["delta"].get("reasoning_content")
                if d:
                    now = time.time()
                    first = first or now
                    text += d
                    if seen is not None:
                        seen.append((now, len(d)))
    if not first or tm.get("predicted_n") != n:
        raise RuntimeError(f"bad answer: {tm.get('predicted_n')} tokens of {n}")
    return dict(ttft=(first - t0) * 1e3, text=text, t=tm)


def tg(rs):   # tokens per second of some answers, without their first tokens
    return sum(r["t"]["predicted_n"] - 1 for r in rs) / sum(r["t"]["predicted_ms"] for r in rs) * 1e3


def together(fs):
    res = [None] * len(fs)
    def go(i):
        res[i] = fs[i]()
    th = [threading.Thread(target=go, args=(i,)) for i in range(len(fs))]
    t0 = time.time()
    for t in th: t.start()
    for t in th: t.join()
    if None in res:
        raise RuntimeError("a request failed")
    return res, time.time() - t0


def user(s):
    return dict(role="user", content=s)


class Run:
    def __init__(self, url, files):
        self.url, self.m, self.h = url, {}, hashlib.sha256()
        self.corpus = "".join(open(f, errors="replace").read() for f in files)
        self.off = 0

    def put(self, k, v):
        self.m[k] = round(v, 2)
        print(f"  {k:24} {v:10.1f}", flush=True)

    def doc(self, tok):
        """the next `tok` tokens of the text files (each part is used once)"""
        part = self.corpus[self.off:self.off + tok * 6]
        n = len(json.load(post(self.url, "/tokenize", dict(content=part)))["tokens"])
        if n < tok:
            raise SystemExit(f"CORPUS is too short: {n} tokens at character {self.off}, {tok} are necessary")
        part = part[:len(part) * tok // n]
        self.off += len(part)
        return part

    def short(self):
        fs = [os.path.join(HERE, d, f) for d in ("m4_prompts", "q6_prompts") for f in sorted(os.listdir(os.path.join(HERE, d))) if f.endswith(".txt")]
        rs = [chat(self.url, [user(open(f).read())], 200) for f in fs]
        for r in rs: self.h.update(r["text"].encode())
        self.put("short.ttft_ms", st.median(r["ttft"] for r in rs))
        self.put("short.tg_tps", tg(rs))

    def depth(self, n):
        d, rs = self.doc(n), []
        for i in range(4):   # the run number in front: no prompt cache
            msgs = [user(f"Copy {i}.\n{d}\n\n{ASK[i]}")]
            rs.append(chat(self.url, msgs, 200))
        nx = chat(self.url, msgs + [dict(role="assistant", content=rs[-1]["text"]), user(ASK[4])], 200)
        for r in rs + [nx]: self.h.update(r["text"].encode())
        w = rs[1:]
        self.put(f"d{n}.cold_ttft_ms", rs[0]["ttft"])
        self.put(f"d{n}.ttft_ms", st.median(r["ttft"] for r in w))
        self.put(f"d{n}.pp_tps", st.median(r["t"]["prompt_n"] / r["t"]["prompt_ms"] * 1e3 for r in w))
        self.put(f"d{n}.tg_tps", tg(rs + [nx]))
        self.put(f"d{n}.next_ttft_ms", nx["ttft"])

    def par(self, n):
        conv = [[user(f"Document {i}:\n{self.doc(PAR_TOK)}\n\n{ASK[0]}")] for i in range(n)]
        tok = wall = 0; first = []
        for turn in range(4):
            # fixed arrival order, 30 ms apart, another one in each turn: a server that gives a conversation a new slot must keep its text
            def ask(i, c, late=turn): time.sleep(0.03 * ((i + late) % n)); return chat(self.url, c, 200)
            rs, w = together([lambda i=i, c=c: ask(i, c) for i, c in enumerate(conv)])
            if turn:
                tok += 200 * n; wall += w; first += [r["ttft"] for r in rs]
            else:
                self.put(f"par{n}.read_ms", max(r["ttft"] for r in rs))
            for c, r in zip(conv, rs): c += [dict(role="assistant", content=r["text"]), user(ASK[turn + 1])]
        self.put(f"par{n}.ttft_ms", st.median(first))
        self.put(f"par{n}.tg_tps", tok / wall)

    def join(self, name, reqs):
        """reqs: the requests that arrive during an answer, one answer for each"""
        ttft, cps, gap = [], [], []
        for i, msgs in enumerate(reqs):
            seen, res = [], {}
            a = threading.Thread(target=lambda: res.update(chat(self.url, [user(f"Write a long story number {i} about a lighthouse keeper.")], 1200, seen)))
            a.start()
            while a.is_alive() and sum(c for _, c in seen) < 600: time.sleep(0.002)
            t0 = time.time(); r = chat(self.url, msgs, 16); t1 = t0 + r["ttft"] / 1e3
            a.join()
            if not res: raise RuntimeError("a request failed")
            if seen[-1][0] < t1: raise RuntimeError("join: the first answer ended before the first token of the second")
            t = [t0] + [x for x, _ in seen if t0 < x < t1] + [t1]
            ttft.append(r["ttft"]); cps.append(sum(c for x, c in seen if t0 < x < t1) / (t1 - t0)); gap.append(max(b - a for a, b in zip(t, t[1:])) * 1e3)
        for k, v in (("ttft_ms", ttft), ("cps", cps), ("gap_ms", gap)):
            if k != "cps" or min(ttft) > 1000: self.put(f"{name}.{k}", st.median(v))   # (a short time has too few characters)

    def images(self, names, join):
        sys.path.insert(0, os.path.join(HERE, "vision"))
        from bench import part
        im = lambda n, k: part(n, b"%d" % k)   # bytes after the end of the file: a new file with the same picture
        tx = lambda s: dict(type="text", text=s)
        for n in names:
            new, again, qs = [], [], []
            for i in range(4):
                c = [tx(f"Run {i} {n}."), im(n, i)]
                a = [chat(self.url, [user(c + [tx("Say hello.")])], 4) for _ in range(2)]
                q = chat(self.url, [user(c + [tx("Describe this image in 200 words.")])], 200)
                if i: new.append(a[0]["ttft"]); again.append(a[1]["ttft"]); qs.append(q)   # (the first one: warm-up)
                self.h.update(q["text"].encode())
            for k, v in (("new_ms", st.median(new)), ("again_ms", st.median(again)), ("question_ms", st.median(q["ttft"] for q in qs)), ("tg_tps", tg(qs))):
                self.put(f"img.{n}.{k}", v)
        if join: self.join("img.join", [[user([tx(f"Visit {i}."), im(names[-1], 10 + i), tx("Say hello.")])] for i in range(3)])


def run(a):
    o = lambda k, d="": a[a.index(k) + 1] if k in a else d
    r = Run(a[0].rstrip("/"), o("--text").split(","))
    depths, pars = ([int(x) for x in o(k).split(",") if x] for k in ("--depths", "--par"))
    img, quick = [x for x in o("--images").split(",") if x], "--quick" in a
    chat(r.url, [user("Say hello.")], 8)
    # the quick part is the start of the full run: the server has the same history, so the numbers can be compared
    r.short(); r.depth(depths[0])
    if pars: r.par(pars[-1])
    if pars: r.join("join", [[user(f"{r.doc(PAR_TOK)}\n\n{ASK[0]}")] for _ in range(3)])
    if img: r.images(img[1:2] or img, True)
    hq = r.h.hexdigest()[:12]
    if not quick:
        for d in depths[1:]: r.depth(d)
        for p in pars[:-1]: r.par(p)
        if len(img) > 1: r.images([n for n in img if n != img[1]], False)
    json.dump(dict(m=r.m, text_quick=hq, text="" if quick else r.h.hexdigest()[:12]), open(a[1], "w"), indent=1)


def pct(a, b): return (b / a - 1) * 100 if a else 0.0


def merge(files):
    js = [json.load(open(f)) for f in files]
    ks = [k for k in js[0]["m"] if all(k in j["m"] for j in js)]
    return {k: sorted(j["m"][k] for j in js) for k in ks}, js


def baseline(out, label, files):
    v, js = merge(files)
    for k in ("text_quick", "text"):
        if len({j[k] for j in js}) > 1: print(f"note: {k} is not the same in all starts")
    d = dict(schema="xtx-serve-gate/1", label=label, starts=len(files), text_quick=js[0]["text_quick"], text=js[0]["text"],
             metrics={k: [round(st.median(x), 2), x[0], x[-1]] for k, x in v.items()})
    s = json.dumps(d, indent=1)
    import re
    open(out, "w").write(re.sub(r"\[\s+([^\]]*?)\s+\]", lambda m: "[" + re.sub(r"\s+", " ", m[1]) + "]", s) + "\n")
    print(f"baseline written: {out} ({len(v)} metrics, {len(files)} starts)")


def limit(k, b):
    """percent that a metric can be worse: 1.5 x the spread of the baseline starts, at least 3 %; first tokens at least 5 %"""
    return max(5.0 if k.endswith("_ms") else 3.0, 1.5 * (b[2] - b[1]) / b[0] * 100)


def compare(base, files):
    if not os.path.exists(base): print(f"no baseline {base}: write it with --write-baseline"); return 2
    B = json.load(open(base)); v, js = merge(files); fail = warn = 0
    print(f"baseline {B['label']} ({B['starts']} starts) against {len(files)} starts\n{'metric':24} {'baseline':>10} {'now':>10} {'change':>8} {'limit':>7}")
    for k, x in v.items():
        b = B["metrics"].get(k)
        if not b: print(f"{k:24} {'-':>10} {st.median(x):10.1f}  not in the baseline"); continue
        now = st.median(x); low = k.endswith("_ms"); c = pct(b[0], now); worse = c if low else -c; lim = limit(k, b)
        s = ""
        if worse > lim and not (low and now - b[0] < 5):   # (less than 5 ms: the resolution of the client)
            if "cold" in k or k.endswith("gap_ms"): s = "WARN"; warn += 1   # disk and single events: never a failure
            else: s = "FAIL"; fail += 1
        elif -worse > lim: s = "better"
        print(f"{k:24} {b[0]:10.1f} {now:10.1f} {c:+7.1f}% {lim:6.1f}% {s}")
    miss = [k for k in B["metrics"] if k not in v]
    if miss and js[0]["text"]: print("FAIL: not measured: " + " ".join(miss)); fail += 1
    t = "text" if js[0]["text"] else "text_quick"
    same = {j[t] for j in js} == {B[t]}
    print("answers of the single requests: " + ("the same text as the baseline" if same else "DIFFERENT text: decode speeds with drafts depend on the text; see the identity gate"))
    print(f"SERVER SPEED GATE {'FAIL' if fail else 'PASS'}: {len(v)} metrics, {fail} worse, {warn} warnings")
    return 1 if fail else 0


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[:1] == ["run"] and len(a) > 2: run(a[1:])
    elif a[:1] == ["baseline"] and len(a) > 3: baseline(a[1], a[2], a[3:])
    elif a[:1] == ["compare"] and len(a) > 2: sys.exit(compare(a[1], a[2:]))
    else: sys.exit(__doc__)

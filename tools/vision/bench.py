#!/usr/bin/env python3
"""Vision test client (tools/vision/README.md): speed and answers of a running server with image input (xtx serve or llama-server).

  bench.py run URL OUT.json [--reps 5]     measure: for each image, REPS times: a new image (time to the first token), the same request again,
                                           a different question about the same image, 200 tokens of text (decode); then the questions
  bench.py compare A.json B.json           two results side by side; the questions with a different score
  bench.py encoder LOG PREFIX REF [--update]   the output of `xtx vit-test`: encode times, and the hash of the rows of each image against REF
"""
import base64, hashlib, json, os, re, statistics as st, sys, time, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
IMAGES = ["icon", "shapes", "chart", "lines", "earth", "table", "invoice", "tetons", "page"]   # from few to many tokens


def path(n):
    return next(p for e in ("png", "jpg") if os.path.exists(p := f"{HERE}/images/{n}.{e}"))


def part(name, tail=b""):
    """the image as a message part; bytes after the end of the file change nothing in the picture, but the server sees a new file"""
    p = path(name)
    mime = "image/png" if p.endswith("png") else "image/jpeg"
    return {"type": "image_url", "image_url": {"url": f"data:{mime};base64," + base64.b64encode(open(p, "rb").read() + tail).decode()}}


def post(url, content, n):
    b = {"messages": [{"role": "user", "content": content}], "max_tokens": n, "temperature": 0, "stream": True, "stream_options": {"include_usage": True},
         "timings_per_token": False, "chat_template_kwargs": {"enable_thinking": False}}
    t0, first, text, last = time.time(), None, "", {}
    with urllib.request.urlopen(urllib.request.Request(url + "/v1/chat/completions", json.dumps(b).encode(), {"Content-Type": "application/json"}), timeout=600) as r:
        for l in r:
            if not l.startswith(b"data: ") or l.strip() == b"data: [DONE]":
                continue
            j = json.loads(l[6:])
            if "error" in j:
                raise RuntimeError(j["error"])
            d = (j.get("choices") or [{}])[0].get("delta", {}).get("content")
            if d:
                first = first or time.time()
                text += d
            last.update({k: j[k] for k in ("usage", "timings") if j.get(k)})
    return {"ttft": ((first or time.time()) - t0) * 1e3, "text": text, "tokens": last.get("usage", {}).get("prompt_tokens"), "t": last.get("timings", {})}


def right(text, answers):
    n = lambda s: re.sub(r"\s+", " ", s.lower().replace(",", "")).strip()
    return any(re.search(r"(?<![\w.])" + re.escape(n(a)) + r"(?!\w)(?!\.\d)", n(text)) if a[0].isalnum() else a in text for a in answers)


def run(url, out, reps):
    tx = lambda s: {"type": "text", "text": s}
    q = json.load(open(HERE + "/questions.json"))
    assert set(q) == set(IMAGES)
    post(url, [tx("Say hello.")], 8)
    post(url, [part("icon", os.urandom(8)), tx("Say hello.")], 8)
    res = {"speed": {}, "answers": []}
    print(f"{'image':8} {'tokens':>6} {'new ms':>8} {'again ms':>9} {'question ms':>12} {'decode':>7}", flush=True)
    for n in IMAGES:
        r = {"new": [], "again": [], "question": [], "decode": []}
        for i in range(reps):
            img, mark = part(n, os.urandom(8)), tx(f"Run {os.urandom(4).hex()}.")   # (new text in front: no reuse of the prompt either)
            a = post(url, [mark, img, tx("Say hello.")], 4)
            b = post(url, [mark, img, tx("Say hello.")], 4)
            c = post(url, [mark, img, tx("Describe this image in 200 words.")], 200)
            r["tokens"] = a["tokens"]
            for k, v in (("new", a["ttft"]), ("again", b["ttft"]), ("question", c["ttft"]), ("decode", c["t"].get("predicted_per_second"))):
                if v:
                    r[k].append(round(v, 1))
        res["speed"][n] = r
        m = {k: st.median(r[k]) if r[k] else 0 for k in ("new", "again", "question", "decode")}
        print(f"{n:8} {r['tokens']:6} {m['new']:8.0f} {m['again']:9.0f} {m['question']:12.0f} {m['decode']:7.0f}", flush=True)
    for n in IMAGES:
        for s, a in q[n]:
            t = post(url, [part(n), tx(s + "\nAnswer with only the answer, as short as possible.")], 48)["text"].strip()
            res["answers"].append({"image": n, "q": s, "a": a, "text": t, "ok": right(t, a)})
    json.dump(res, open(out, "w"), indent=1)
    show(res)


def score(r):
    x = r["answers"]
    return sum(a["ok"] for a in x), len(x)


def show(r):
    for n in IMAGES:
        x = [a for a in r["answers"] if a["image"] == n]
        print(f"{n:8} {sum(a['ok'] for a in x):3} of {len(x):3}   " + "; ".join(f"{a['q']} {a['text'][:40]!r}" for a in x if not a["ok"]))
    print("answers: %d of %d right" % score(r))


def compare(fa, fb):
    A, B = json.load(open(fa)), json.load(open(fb))
    print(f"A = {fa}\nB = {fb}\n{'image':8} {'tokens':>11}   " + "".join(f"{k:>26}" for k in ("new ms", "again ms", "question ms", "decode tok/s")))
    for n in IMAGES:
        a, b = A["speed"][n], B["speed"][n]
        l = f"{n:8} {a['tokens']:5} {b['tokens']:5}   "
        for k in ("new", "again", "question", "decode"):
            x, y = (st.median(v[k]) if v[k] else 0 for v in (a, b))
            l += f"{x:9.0f} {y:7.0f} {100 * (y / x - 1) if x else 0:+7.1f}%"
        print(l)
    print("answers: A %d of %d, B %d of %d" % (score(A) + score(B)))
    for a, b in zip(A["answers"], B["answers"]):
        assert a["q"] == b["q"] and a["image"] == b["image"]
        if a["ok"] != b["ok"]:
            print(f"  {'better' if b['ok'] else 'WORSE '} {a['image']}: {a['q']}  A {a['text'][:50]!r}  B {b['text'][:50]!r}")


def encoder(log, prefix, ref, update):
    new = {}
    for l in open(log):
        if m := re.match(r"image (\d+) (\d+) (\d+) grid .* tokens (\d+) decode\+resize (\d+) ms, encode ([\d ]+) ms  (\S+)", l):
            n = os.path.basename(m[7]).split(".")[0]
            ms = [int(x) for x in m[6].split()]
            new[n] = {"tokens": int(m[4]), "sha256": hashlib.sha256(open(f"{prefix}{m[1]}.rows", "rb").read()).hexdigest()[:16]}
            print(f"{n:8} {m[2]:>5} x {m[3]:<5} tokens {m[4]:>5}  file + resize {m[5]:>4} ms  encode {st.median(ms):5.0f} ms  (runs {m[6]})")
        elif "differs" in l:
            sys.exit("FAIL: " + l)
    if sorted(new) != sorted(IMAGES):
        sys.exit(f"FAIL: images missing in {log}")
    if update:
        json.dump(new, open(ref, "w"), indent=1)
        return print("reference written:", ref)
    bad = [n for n, v in json.load(open(ref)).items() if v != new[n]]
    print("ENCODER " + ("FAIL: different rows for " + " ".join(bad) if bad else f"PASS: the rows of the {len(new)} images are bit-identical to the reference"))
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[:1] == ["run"] and len(a) >= 3:
        run(a[1].rstrip("/"), a[2], int(a[a.index("--reps") + 1]) if "--reps" in a else 5)
    elif a[:1] == ["compare"] and len(a) == 3:
        compare(a[1], a[2])
    elif a[:1] == ["encoder"] and len(a) >= 4:
        encoder(a[1], a[2], a[3], "--update" in a)
    else:
        sys.exit(__doc__)

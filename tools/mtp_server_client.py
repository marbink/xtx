#!/usr/bin/env python3
"""Client of tools/mtp_server_check.sh (host Python 3, standard library only).

  mtp_server_client.py --port P --out F.json [--n 96] [--conc 1] [--cats a,b] [--suite tools/mtp_prompts/prompts.jsonl]
      sends every suite prompt at temperature 0 (messages -> /v1/chat/completions, raw text and raw gate files ->
      /v1/completions, *.chat.txt / *.nothink.txt gate files -> one user turn with reasoning on / off), --conc requests at
      the same time, and writes the outputs and the server timings (draft_n, draft_n_accepted) to F.json
  mtp_server_client.py --compare REF.json F1.json [F2.json ..]
      compares the greedy outputs (content, reasoning, tool call names and arguments, completion text) of every file with
      REF.json; prints one line per file and the acceptance of the speculative passes. Exit 1 if an output differs.
"""
import concurrent.futures
import json
import os
import sys
import time
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mtp_prompts  # noqa: E402


def requests_of(suite, cats, n):
    out = []
    for e in mtp_prompts.load_suite(suite):
        if cats and e["cat"] not in cats:
            continue
        if e["kind"] == "messages":
            body, path = mtp_prompts.expand_body(e), "/v1/chat/completions"
        elif e["kind"] == "raw":
            body, path = {"prompt": e["raw"]}, "/v1/completions"
        else:
            text = open(e["file"], encoding="utf-8").read()
            if e["file"].endswith(".chat.txt"):
                body, path = {"messages": [{"role": "user", "content": text}]}, "/v1/chat/completions"
            elif e["file"].endswith(".nothink.txt"):
                body = {"messages": [{"role": "user", "content": text}], "chat_template_kwargs": {"enable_thinking": False}}
                path = "/v1/chat/completions"
            else:
                body, path = {"prompt": text}, "/v1/completions"
        body.update({"temperature": 0, "max_tokens": n, "stream": False, "seed": 0})
        out.append((e["id"], e["cat"], path, body))
    return out


def send(port, path, body):
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=600) as r:
        j = json.loads(r.read())
    ms = 1e3 * (time.time() - t0)
    c = j["choices"][0]
    m = c.get("message") or {}
    calls = [{"name": t["function"]["name"], "arguments": t["function"]["arguments"]} for t in (m.get("tool_calls") or [])]
    return {"content": m.get("content"), "reasoning": m.get("reasoning_content"), "tool_calls": calls, "text": c.get("text"),
            "finish": c.get("finish_reason"), "timings": j.get("timings", {}), "ms": ms}


def run(a):
    reqs = requests_of(a["suite"], [c for c in a["cats"].split(",") if c], int(a["n"]))
    conc = int(a["conc"])
    res = {}
    t0 = time.time()
    with concurrent.futures.ThreadPoolExecutor(max_workers=conc) as ex:
        futs = {ex.submit(send, a["port"], p, b): (i, c) for i, c, p, b in reqs}
        for f in concurrent.futures.as_completed(futs):
            i, c = futs[f]
            try:
                res[i] = dict(f.result(), cat=c)
            except Exception as err:  # noqa: BLE001
                res[i] = {"error": str(err), "cat": c}
    wall = time.time() - t0
    errs = [i for i, r in res.items() if "error" in r]
    json.dump({"conc": conc, "n": int(a["n"]), "wall_s": wall, "order": [r[0] for r in reqs], "results": res}, open(a["out"], "w"), indent=1, ensure_ascii=False)
    print(f"  {os.path.basename(a['out'])}: {len(reqs)} requests, conc {conc}, {wall:.1f} s, errors {len(errs)}")
    if errs:
        print("  errors: " + ", ".join(f"{i}: {res[i]['error'][:80]}" for i in errs[:5]), file=sys.stderr)
        sys.exit(2)


def key(r):
    return json.dumps({k: r.get(k) for k in ("content", "reasoning", "tool_calls", "text")}, sort_keys=True, ensure_ascii=False)


def compare(ref, files):
    R = json.load(open(ref))["results"]
    bad = 0
    print(f"reference {os.path.basename(ref)}: {len(R)} prompts")
    for f in files:
        if os.path.abspath(f) == os.path.abspath(ref):
            continue
        j = json.load(open(f))
        res = j["results"]
        diff = [i for i in R if i in res and key(res[i]) != key(R[i])]
        miss = [i for i in R if i not in res]
        dn = sum(r.get("timings", {}).get("draft_n", 0) for r in res.values())
        da = sum(r.get("timings", {}).get("draft_n_accepted", 0) for r in res.values())
        gen = sum(r.get("timings", {}).get("predicted_n", 0) for r in res.values())
        acc = f", drafts accepted {da}/{dn} = {100.0 * da / dn:.1f} %" if dn else ""
        verdict = "IDENTICAL" if not diff and not miss else "DIFFERENT"
        print(f"{os.path.basename(f):18s} conc {j['conc']}: {verdict} ({len(R) - len(diff) - len(miss)}/{len(R)}), "
              f"{j['wall_s']:.1f} s, {gen} tokens{acc}")
        for i in diff[:8]:
            a, b = key(R[i]), key(res[i])
            p = next((k for k in range(min(len(a), len(b))) if a[k] != b[k]), min(len(a), len(b)))
            print(f"    {i} ({R[i].get('cat')}): first difference at char {p}: ref ...{a[max(0, p - 30):p + 30]!r} / this ...{b[max(0, p - 30):p + 30]!r}")
        if diff or miss:
            bad = 1
    print("SERVER CHECK PASS: all greedy outputs identical" if not bad else "SERVER CHECK FAIL: greedy outputs differ")
    return bad


def main():
    a = sys.argv[1:]
    if not a or a[0] in ("-h", "--help"):
        print(__doc__)
        return 0
    if a[0] == "--compare":
        return compare(a[1], a[2:])
    o = {"suite": "tools/mtp_prompts/prompts.jsonl", "n": "96", "conc": "1", "cats": "", "port": None, "out": None}
    i = 0
    while i < len(a):
        o[a[i].lstrip("-")] = a[i + 1]
        i += 2
    if not o["port"] or not o["out"]:
        sys.exit("--port and --out are required")
    run(o)
    return 0


if __name__ == "__main__":
    sys.exit(main())

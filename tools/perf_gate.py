#!/usr/bin/env python3
"""Tier 3 performance gate: parse xtx decode-bench logs into JSON and compare them with a stored baseline.

  perf_gate.py parse OUT.json LOG...      logs named *d<depth>_r<round>.txt (one decode-bench run each)
  perf_gate.py compare RESULT.json BASELINE.json [--fail PCT] [--warn PCT]
  perf_gate.py show RESULT.json

Metrics per depth (median over the rounds; noise = (max - min) / median):
  pp_cold   cold prefill of the prompt (tok/s; the first prefill of the process)
  pp_warm   median of the warm prefill repetitions (tok/s)
  tg_plain  plain greedy decode, 128 tokens (tok/s)
  tg_mtp2   MTP2 speculative decode, 128 tokens (tok/s; decode-bench drafts on its own generated text: acceptance at long
            depth is not that of real traffic)
  ttft_s    time to first token = the cold prefill time printed by decode-bench (s; lower is better)
Checks: a throughput median below baseline by more than --fail % (default 3) fails, more than --warn % (default 1.5)
warns; ttft_s the same in the other direction. pp_cold / ttft_s at depths <= 8192 are reported but never fail (the first
prefill of a process includes one-time warm-up and varies by +-30 %). The greedy output hash per depth and the MTP2
identity line must match (a change means the numerics changed: rebaseline only if that is intended).
Exit: 0 pass (warnings allowed), 1 fail, 2 bad input. No dependency outside the standard library.
"""
import json
import re
import statistics
import sys

METRICS = ["pp_cold", "pp_warm", "tg_plain", "tg_mtp2", "ttft_s"]
LOWER_IS_BETTER = {"ttft_s"}


def parse_log(txt):
    r = {}
    m = re.search(r"^prefill: (\d+) tokens in ([\d.]+) s \(([\d.]+) tok/s", txt, re.M)
    if m: r["prompt_tokens"], r["ttft_s"], r["pp_cold"] = int(m.group(1)), float(m.group(2)), float(m.group(3))
    m = re.search(r"^prefill reps:.*median ([\d.]+) tok/s", txt, re.M)
    if m: r["pp_warm"] = float(m.group(1))
    m = re.search(r"^decode \d+ tokens after.*-> ([\d.]+) tok/s", txt, re.M)
    if m: r["tg_plain"] = float(m.group(1))
    m = re.search(r"^MTP2 decode \d+ tokens.*-> ([\d.]+) tok/s(?:; acceptance \d+/\d+ = ([\d.]+) %)?", txt, re.M)
    if m:
        r["tg_mtp2"] = float(m.group(1))
        if m.group(2): r["mtp2_acc_pct"] = float(m.group(2))
    m = re.search(r"^generated: (.*)$", txt, re.M)
    if m:
        import hashlib
        r["gen_hash"] = hashlib.md5((m.group(0) + "\n").encode()).hexdigest()[:8]
    r["mtp2_identical"] = bool(re.search(r"^MTP2 identity vs plain greedy.*IDENTICAL", txt, re.M))
    m = re.search(r"^VRAM: (\d+) MB used by this process", txt, re.M)
    if m: r["vram_mb"] = int(m.group(1))
    return r


def cmd_parse(out, logs):
    runs = {}
    for p in logs:
        m = re.search(r"d(\d+)_r(\d+)\.txt$", p)
        if not m: sys.exit(f"log name {p} does not match *d<depth>_r<round>.txt")
        runs.setdefault(int(m.group(1)), {})[int(m.group(2))] = parse_log(open(p, errors="replace").read())
    res = {"depths": {}}
    for d in sorted(runs):
        rr = [runs[d][k] for k in sorted(runs[d])]
        e = {"rounds": rr, "median": {}, "noise_pct": {}}
        for k in METRICS:
            v = [x[k] for x in rr if k in x]
            if not v: continue
            med = statistics.median(v)
            e["median"][k] = round(med, 4)
            e["noise_pct"][k] = round(100 * (max(v) - min(v)) / med, 2) if med else 0.0
        e["gen_hash"] = sorted({x.get("gen_hash", "?") for x in rr})
        e["mtp2_identical"] = all(x.get("mtp2_identical") for x in rr)
        res["depths"][str(d)] = e
    json.dump(res, open(out, "w"), indent=1)
    show(res)


def show(res):
    print(f"{'depth':>7} | " + " | ".join(f"{k:>16}" for k in METRICS) + " | gen hash")
    for d, e in res["depths"].items():
        cells = []
        for k in METRICS:
            if k in e["median"]: cells.append(f"{e['median'][k]:9.2f} +-{e['noise_pct'][k]:4.1f}%")
            else: cells.append(f"{'-':>16}")
        print(f"{d:>7} | " + " | ".join(cells) + f" | {','.join(e['gen_hash'])}{'' if e['mtp2_identical'] else ' MTP2 NOT IDENTICAL'}")


def cmd_compare(res_p, base_p, fail, warn):
    res, base = json.load(open(res_p)), json.load(open(base_p))
    worst = 0  # 0 pass, 1 warn, 2 fail
    print(f"{'depth':>7} {'metric':>9} {'baseline':>10} {'now':>10} {'delta':>8}  verdict")
    for d, b in base["depths"].items():
        e = res["depths"].get(d)
        if e is None:
            print(f"{d:>7} missing in the result: FAIL"); worst = 2; continue
        for k in METRICS:
            if k not in b["median"] or k not in e["median"]: continue
            bv, nv = b["median"][k], e["median"][k]
            delta = 100 * (nv - bv) / bv
            loss = delta if k in LOWER_IS_BETTER else -delta
            info_only = k in ("pp_cold", "ttft_s") and int(d) <= 8192
            v = "ok"
            if loss > fail: v = "info (cold, short)" if info_only else "FAIL"
            elif loss > warn: v = "info (cold, short)" if info_only else "warn"
            worst = max(worst, {"FAIL": 2, "warn": 1}.get(v, 0))
            print(f"{d:>7} {k:>9} {bv:10.2f} {nv:10.2f} {delta:+7.2f}%  {v}")
        if b.get("gen_hash") and e.get("gen_hash") != b["gen_hash"]:
            print(f"{d:>7} greedy output hash {e.get('gen_hash')} != baseline {b['gen_hash']}: FAIL (numerics changed; rebaseline only if intended)"); worst = 2
        if not e.get("mtp2_identical", False):
            print(f"{d:>7} MTP2 output differs from plain greedy: FAIL"); worst = 2
    print({0: "PERF GATE PASS", 1: "PERF GATE PASS with warnings", 2: "PERF GATE FAIL"}[worst] + f" (fail below -{fail}%, warn below -{warn}%)")
    return 1 if worst == 2 else 0


def main():
    a = sys.argv[1:]
    if not a: sys.exit(__doc__)
    if a[0] == "parse" and len(a) >= 3: return cmd_parse(a[1], a[2:])
    if a[0] == "show": return show(json.load(open(a[1])))
    if a[0] == "compare" and len(a) >= 3:
        fail = float(a[a.index("--fail") + 1]) if "--fail" in a else 3.0
        warn = float(a[a.index("--warn") + 1]) if "--warn" in a else 1.5
        sys.exit(cmd_compare(a[1], a[2], fail, warn))
    sys.exit(__doc__)


if __name__ == "__main__":
    main()

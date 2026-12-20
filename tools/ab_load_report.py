#!/usr/bin/env python3
"""Report of tools/ab_load.sh: median (shown) and best round (gate) over the rounds of the ref-r*.json and new-r*.json files of bench_concurrent.py.
Exit 1 when the aggregate tg of a scenario drops more than 3 % or a parity check fails."""
import glob, json, statistics as st, sys

FAIL, WARN = -3.0, -1.5
d = sys.argv[1]
def load(tag): return [json.load(open(f)) for f in sorted(glob.glob(f"{d}/{tag}-r*.json"))]
ref, new = load("ref"), load("new")
if not ref or not new:
    print("no result files"); sys.exit(2)
def med(rs, getter, f=None):
    v = []
    for r in rs:
        try: v.append(float(getter(r)))
        except (KeyError, TypeError): pass
    return (f or st.median)(v) if v else 0.0
def pct(a, b): return 100.0 * (b - a) / a if a else 0.0
rc = 0
print(f"rounds: ref {len(ref)}, new {len(new)} (medians)")
print(f"{'metric':44s} {'ref':>9s} {'new':>9s} {'delta':>8s}")
def row(name, g, higher_better=True, gate=False):
    global rc
    a, b = med(ref, g), med(new, g)
    p = pct(a, b)
    # gated rows: compare the best round of each tree (the shared-prefix scenario is bimodal: a prefix-cache hit or not)
    bad = pct(med(ref, g, max), med(new, g, max)) if gate else (p if higher_better else -p)
    flag = ""
    if gate and bad < FAIL: flag = "  FAIL"; rc = max(rc, 1)
    elif gate and bad < WARN: flag = "  warn"
    print(f"{name:44s} {a:9.2f} {b:9.2f} {p:+7.2f}%{flag}")
row("single-user mean tg (tok/s)", lambda r: r["single_user_summary"]["mean_tg_tps"], True, True)
row("single-user mean TTFT (ms)", lambda r: r["single_user_summary"]["mean_ttft_ms"], False)
for sc in ref[0]["concurrent"]:
    c = lambda r, k, sc=sc: r["concurrent"][sc][k]
    row(f"{sc} aggregate tg (tok/s)", lambda r, sc=sc: c(r, "agg_wall_tg_tps"), True, True)
    row(f"{sc} per-stream tg mean", lambda r, sc=sc: c(r, "per_stream_tg_tps")["mean"], True)
    row(f"{sc} TTFT max (ms)", lambda r, sc=sc: c(r, "per_stream_ttft_ms")["max"], False)
    row(f"{sc} ITL p95 max (ms)", lambda r, sc=sc: c(r, "per_stream_itl_p95_ms")["max"], False)
for tag, rs in (("ref", ref), ("new", new)):
    bad = [(i, sc) for i, r in enumerate(rs) for sc, v in r["concurrent"].items() if not v["parity_ok"]]
    err = [i for i, r in enumerate(rs) if r["post_check"]["engine_errors"] or r["post_check"]["total_errors"]]
    su = [i for i, r in enumerate(rs) if not r["single_user_summary"]["all_ok"]]
    print(f"{tag}: parity failures {bad or 'none'}; engine errors in rounds {err or 'none'}; single-user not ok {su or 'none'}")
    if bad or err or su: rc = max(rc, 1) if tag == "new" else rc
print("RESULT:", "FAIL" if rc else "PASS")
sys.exit(rc)

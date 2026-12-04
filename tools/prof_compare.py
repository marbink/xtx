#!/usr/bin/env python3
"""Compare two xtx profiles (xtx-prof/1 JSON written by --profile / XTX_PROFILE).

  tools/prof_compare.py A.json B.json [--top 25] [--seg LABEL] [--min-us 0.5] [--json OUT]

Prints: identity (build, ROCm runtime, GPU, env) side by side, method constants (d0, boundary, ceilings), clocks and
power (whole run and per segment), then per segment the attributed / unprofiled ms per call, per-phase deltas and
per-kernel deltas sorted by absolute impact (us per call; launches per call x time). Positive delta = B slower.
Segments are matched by label; kernels by (phase, kernel name) summed over layers (--by role: by (phase, layer type/role)).
"""
import argparse
import json
import sys


def load(p):
    v = json.load(open(p))
    if not str(v.get("schema", "")).startswith("xtx-prof/"):
        sys.exit(f"{p}: not an xtx profile (schema {v.get('schema')})")
    return v


def fmt(x, n=3):
    return "-" if x is None else f"{x:.{n}f}"


def ident_rows(a, b):
    def flat(d, pre=""):
        out = {}
        for k, v in (d or {}).items():
            if isinstance(v, dict):
                out.update(flat(v, pre + k + "."))
            else:
                out[pre + k] = v
        return out
    fa, fb = flat(a.get("identity")), flat(b.get("identity"))
    rows = []
    for k in sorted(set(fa) | set(fb)):
        va, vb = fa.get(k), fb.get(k)
        rows.append((k, va, vb, "" if va == vb else "  <-- differs"))
    return rows


BY = "kernel"


def kern_key(s):
    return (s["phase"], s["kernel"] if BY == "kernel" else f'{s["ltype"]}/{s["role"]}')


def site_table(v, seg):
    """(phase, kernel) -> [us per call, launches per call, bytes per call] summed over layers (sites)"""
    t = {}
    for s in v.get("sites", []):
        if s["seg"] != seg:
            continue
        k = kern_key(s)
        us = s["us"]["mean"] * s["per_call"]
        e = t.setdefault(k, [0.0, 0.0, 0.0])
        e[0] += us
        e[1] += s["per_call"]
        e[2] += s.get("bytes", 0.0)
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--top", type=int, default=25)
    ap.add_argument("--seg", action="append", help="only these segment labels (repeatable)")
    ap.add_argument("--min-us", type=float, default=0.5, help="hide kernel deltas below this (us per call)")
    ap.add_argument("--json", help="also write the deltas as JSON")
    ap.add_argument("--by", choices=["kernel", "role"], default="kernel",
                    help="match launches by kernel name (default) or by layer type/role (when B swaps kernels, e.g. fdw -> fdx)")
    o = ap.parse_args()
    global BY
    BY = o.by
    A, B = load(o.a), load(o.b)
    res = {"a": o.a, "b": o.b, "segments": []}
    print(f"A = {o.a}\nB = {o.b}\n")
    print("-- identity")
    for k, va, vb, d in ident_rows(A, B):
        print(f"   {k:34s} A {str(va)[:46]:46s} B {str(vb)[:46]}{d}")
    ma, mb = A["method"], B["method"]
    print("\n-- method")
    for k in ("kind", "d0_us", "boundary_us", "noop_attributed_us", "read_ceiling_gbs", "read_ceiling_src", "wmma_peak_tflops", "latency_floor_us", "dropped_words"):
        print(f"   {k:22s} A {str(ma.get(k)):40s} B {mb.get(k)}")
    ta, tb = A["telemetry"]["all"], B["telemetry"]["all"]
    print("\n-- clocks / power (whole run)")
    for k in ("sclk_mhz", "sclk_p10", "sclk_p90", "mclk_mhz", "power_w", "busy_pct", "samples"):
        print(f"   {k:12s} A {str(ta.get(k)):10s} B {tb.get(k)}")
    sa = {s["label"]: s for s in A["segments"]}
    sb = {s["label"]: s for s in B["segments"]}
    common = [l for l in sa if l in sb and (not o.seg or l in o.seg)]
    only = sorted(set(sa) ^ set(sb))
    if only:
        print(f"\n(segments in one profile only: {', '.join(only)})")
    print("\n-- segments (ms per call)            attributed A -> B (delta)      unprofiled A -> B (delta)     sclk A/B MHz   power A/B W")
    for l in common:
        x, y = sa[l], sb[l]
        da = y["attributed_ms_per_call"] - x["attributed_ms_per_call"]
        du = (y["unprof_ms_per_call"] - x["unprof_ms_per_call"]) if x.get("unprof_ms_per_call") and y.get("unprof_ms_per_call") else None
        tx, ty = x.get("telemetry") or {}, y.get("telemetry") or {}
        print(f"   {l[:34]:34s} {fmt(x['attributed_ms_per_call'])} -> {fmt(y['attributed_ms_per_call'])} ({da:+.3f}, {100*da/max(x['attributed_ms_per_call'],1e-9):+.1f}%)"
              f"   {fmt(x.get('unprof_ms_per_call'))} -> {fmt(y.get('unprof_ms_per_call'))} ({'-' if du is None else f'{du:+.3f}'})"
              f"   {tx.get('sclk_mhz', '-')}/{ty.get('sclk_mhz', '-')}   {tx.get('power_w', '-')}/{ty.get('power_w', '-')}")
    for l in common:
        x, y = sa[l], sb[l]
        rec = {"seg": l, "attributed_ms": [x["attributed_ms_per_call"], y["attributed_ms_per_call"]],
               "unprof_ms": [x.get("unprof_ms_per_call"), y.get("unprof_ms_per_call")], "phases": [], "kernels": []}
        print(f"\n== {l}: attributed {fmt(x['attributed_ms_per_call'])} -> {fmt(y['attributed_ms_per_call'])} ms per call; launches {x['launches_per_call']} -> {y['launches_per_call']}")
        pa = {p["name"]: p for p in A["phases"].get(l, [])}
        pb = {p["name"]: p for p in B["phases"].get(l, [])}
        ph = []
        for n in set(pa) | set(pb):
            ua, ub = pa.get(n, {}).get("us", 0.0), pb.get(n, {}).get("us", 0.0)
            ph.append((ub - ua, n, ua, ub, pa.get(n, {}).get("gbs"), pb.get(n, {}).get("gbs"), pa.get(n, {}).get("launches"), pb.get(n, {}).get("launches")))
        ph.sort(key=lambda r: -abs(r[0]))
        print("   phase            us A      us B     delta    GB/s A/B      launches A/B")
        for d, n, ua, ub, ga, gb, la, lb in ph:
            print(f"   {n[:14]:14s} {ua:8.1f}  {ub:8.1f}  {d:+8.1f}    {ga}/{gb}    {la}/{lb}")
            rec["phases"].append({"phase": n, "us": [ua, ub], "delta_us": d})
        ka, kb = site_table(A, l), site_table(B, l)
        rows = []
        for k in set(ka) | set(kb):
            ea, eb = ka.get(k, [0.0, 0.0, 0.0]), kb.get(k, [0.0, 0.0, 0.0])
            rows.append((eb[0] - ea[0], k, ea, eb))
        rows.sort(key=lambda r: -abs(r[0]))
        print(f"   top kernel deltas (us per call, summed over layers; |delta| >= {o.min_us})")
        shown = 0
        for d, (phase, kern), ea, eb in rows:
            if abs(d) < o.min_us or shown >= o.top:
                continue
            shown += 1
            gba = ea[2] / ea[0] / 1e3 if ea[0] > 0 else 0.0
            gbb = eb[2] / eb[0] / 1e3 if eb[0] > 0 else 0.0
            print(f"   {d:+8.2f}  {ea[0]:8.2f} -> {eb[0]:8.2f}  x{ea[1]:.0f}/{eb[1]:.0f}  {gba:5.0f}/{gbb:5.0f} GB/s  {phase[:12]:12s} {kern}")
            rec["kernels"].append({"phase": phase, "kernel": kern, "us": [ea[0], eb[0]], "delta_us": d, "launches": [ea[1], eb[1]]})
        if shown == 0:
            print("   (none)")
        res["segments"].append(rec)
    an_a = {(x["kind"], x.get("seg"), x.get("kernel")) for x in A.get("anomalies", [])}
    new = [x for x in B.get("anomalies", []) if (x["kind"], x.get("seg"), x.get("kernel")) not in an_a and x.get("severity") == "warn"]
    print(f"\n-- warn anomalies in B not in A: {len(new)}")
    for x in new[:30]:
        print(f"   [{x['kind']}] {x.get('seg')} {x.get('kernel', '')}: {x.get('detail')}")
    if o.json:
        json.dump(res, open(o.json, "w"), indent=1)


if __name__ == "__main__":
    main()

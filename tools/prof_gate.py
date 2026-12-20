#!/usr/bin/env python3
"""Tier 4 profile regression check: per-group GPU time from an xtx profile (decode-bench --profile, schema xtx-prof/1).

  prof_gate.py extract PROFILE.json RUNLOG.txt OUT.json   group the profile (one run)
  prof_gate.py merge OUT.json RUN1.json RUN2.json ...      median over runs + noise per group (max - min)
  prof_gate.py compare RESULT.json BASELINE.json [--rel PCT] [--abs-decode MS] [--abs-prefill MS]
  prof_gate.py show RESULT.json

Sections (units):
  prefill   one profiled 4096-token prefill, ms per prefill (segments "prefill ub ...")
  decode    plain greedy decode, ms per token (segments "decode step A" + "decode step B")
  mtp2      MTP2 verify round with 2 drafts, ms per round (segment "q4 mtp2 round")
Groups come from the role tag of each launch (src/core/prof.rs Op::new(role)); a second table groups by kernel family (kernel
name prefix). Each group time is the sum of its launch times, and every launch time includes one launch boundary (the
profiler's method). Extra rows: "boundaries" = launches x calibrated boundary (already inside the groups, information
only) and "idle" = unprofiled wall time - sum of launch times (host gaps and idle GPU; plain decode and prefill only).
The MoE group holds the routed AND the shared experts: on this build the shared expert is fused into the routed
expert kernels (gemvfau1_* / gemvfu1_*: "__q8_0" suffix = the fused shared expert), so the two cannot be separated.
compare: a group regresses when it is slower than the baseline by more than --rel % (default 5) AND more than the
absolute limit of its section (default 0.05 ms for decode / mtp2, 1.0 ms for prefill). Exit 0 pass, 1 regression.
"""
import json
import re
import statistics
import sys

ROLE_GROUPS = [
    ("MoE routed+shared", ("moe_", "router", "expert")),
    ("QSA indexer+topk", ("idx_",)),
    ("attention", ("attn", "kv_", "fattn")),
    ("GDN", ("gdn",)),
    ("hc mixer+norms", ("hc_", "norm", "rope")),
    ("LM head", ("lm_head",)),
    ("MTP head", ("mtp_",)),
    ("PLE", ("ple_",)),
    ("sampling/accept", ("argmax", "spec_", "q4_spec", "sample")),
]
KERNEL_FAMILIES = [
    ("GEMV (quant weights)", ("gemv",)),
    ("GEMM/WMMA (prefill)", ("gemm", "wmma", "pk_")),
    ("hc mixer", ("q4_mixer", "q4_hc", "q4b_hc", "hc_")),
    ("GDN", ("gdn",)),
    ("attention", ("fdx", "fattn", "attn_", "q4_kv", "q4b_kv")),
    ("QSA indexer", ("q4_idx", "q4v_idx", "q4b_idx", "idx_")),
    ("MoE route/act", ("moe_", "q4v_ab")),
    ("PLE", ("q4_ple", "ple")),
    ("argmax/sampling", ("argmax", "spec_", "q4_spec", "sample")),
]
SECTIONS = {"prefill": r"^prefill ub ", "decode": r"^decode step ", "mtp2": r"^q4 mtp2 round"}


def classify(name, table):
    n = name.lower()
    for g, pre in table:
        if any(n.startswith(p) or p in n for p in pre):
            return g
    return "other"


def extract(prof_p, log_p, out_p):
    v = json.load(open(prof_p))
    log = open(log_p, errors="replace").read()
    bnd = v["method"]["boundary_us"]
    segs = {s["label"]: s for s in v["segments"]}
    res = {"git": v.get("identity", {}).get("build", {}).get("git", "?")[:10], "boundary_us": bnd,
           "clock": v.get("telemetry", {}).get("all"), "sections": {}}
    for sec, rx in SECTIONS.items():
        labels = [l for l in segs if re.search(rx, l)]
        if not labels:
            continue
        units = max(segs[l]["calls"] for l in labels) if sec != "prefill" else 1
        grp, fam = {}, {}
        tot = launches = 0.0
        for l in labels:
            c = segs[l]["calls"]
            for r in v["roles"].get(l, []):
                g = classify(r["role"], ROLE_GROUPS)
                grp[g] = grp.get(g, 0.0) + r["us"] * c / units / 1e3
            for k in v["kernels"].get(l, []):
                f = classify(k["name"], KERNEL_FAMILIES)
                fam[f] = fam.get(f, 0.0) + k["us"] * c / units / 1e3
                tot += k["us"] * c / units / 1e3
                launches += k["launches"] * c / units
        e = {"unit": "ms per prefill" if sec == "prefill" else ("ms per token" if sec == "decode" else "ms per round"),
             "attributed_ms": tot, "launches": launches, "groups": grp, "families": fam,
             "extra": {"boundaries": launches * bnd / 1e3}}
        if sec == "decode":
            m = re.search(r"^decode \(profiled\):.*unprofiled wall ([\d.]+)\)", log, re.M)
            if m: e["extra"]["idle"] = float(m.group(1)) - tot; e["unprof_wall_ms"] = float(m.group(1))
        if sec == "prefill":
            for l, s in segs.items():
                if re.match(r"^prefill \d+$", l) and s.get("unprof_ms_per_call"):
                    e["extra"]["idle"] = s["unprof_ms_per_call"] - tot; e["unprof_wall_ms"] = s["unprof_ms_per_call"]
        res["sections"][sec] = e
    json.dump(res, open(out_p, "w"), indent=1)
    show(res)


def merge(out_p, runs_p):
    runs = [json.load(open(p)) for p in runs_p]
    res = {"runs": len(runs), "git": runs[0]["git"], "boundary_us": statistics.median(r["boundary_us"] for r in runs),
           "clock": [r.get("clock") for r in runs], "sections": {}}
    for sec in runs[0]["sections"]:
        e = {"unit": runs[0]["sections"][sec]["unit"]}
        for key in ("groups", "families", "extra"):
            names = sorted({n for r in runs for n in r["sections"].get(sec, {}).get(key, {})})
            e[key] = {}
            for n in names:
                vals = [r["sections"][sec][key].get(n, 0.0) for r in runs if sec in r["sections"]]
                e[key][n] = {"ms": statistics.median(vals), "noise_ms": max(vals) - min(vals), "values": [round(x, 4) for x in vals]}
        vals = [r["sections"][sec]["attributed_ms"] for r in runs if sec in r["sections"]]
        e["attributed_ms"] = {"ms": statistics.median(vals), "noise_ms": max(vals) - min(vals), "values": [round(x, 4) for x in vals]}
        res["sections"][sec] = e
    json.dump(res, open(out_p, "w"), indent=1)
    show(res)


def val(x):
    return x["ms"] if isinstance(x, dict) else x


def show(res, base=None):
    for sec, e in res["sections"].items():
        tot = val(e["attributed_ms"])
        print(f"\n[{sec}] {e['unit']}: sum of launches {tot:.3f} ms" + (f", unprofiled wall {e['unprof_wall_ms']:.3f} ms" if "unprof_wall_ms" in e else ""))
        for key in ("groups", "families", "extra"):
            print(f"  {'by role group' if key == 'groups' else 'by kernel family' if key == 'families' else 'extra (not part of the sum)'}:")
            for n, x in sorted(e[key].items(), key=lambda kv: -val(kv[1])):
                noise = f" noise {x['noise_ms']:.3f}" if isinstance(x, dict) else ""
                print(f"    {n:<24} {val(x):9.3f} ms {100 * val(x) / tot if tot else 0:5.1f} %{noise}")


def compare(res_p, base_p, rel, abs_dec, abs_pre):
    res, base = json.load(open(res_p)), json.load(open(base_p))
    bad = []
    print(f"{'section':<8} {'group':<26} {'base ms':>9} {'now ms':>9} {'delta ms':>9} {'delta %':>8} {'% total':>8}  verdict")
    for sec, b in base["sections"].items():
        e = res["sections"].get(sec)
        if not e:
            print(f"{sec:<8} missing in the result"); bad.append(sec); continue
        lim = abs_pre if sec == "prefill" else abs_dec
        tot = val(e["attributed_ms"])
        rows = [("groups", n) for n in b["groups"]] + [("families", n) for n in b["families"]] + [("extra", n) for n in b["extra"]] + [(None, "TOTAL")]
        for key, n in rows:
            bv = val(b["attributed_ms"]) if key is None else val(b[key][n])
            nv = val(e["attributed_ms"]) if key is None else val(e[key].get(n, 0.0))
            d = nv - bv
            pct = 100 * d / bv if bv else 0.0
            info = key == "extra" and n == "boundaries"
            v = "REGRESSION" if (d > lim and pct > rel and not info) else ("faster" if (-d > lim and -pct > rel) else "ok")
            if v == "REGRESSION": bad.append(f"{sec}/{n}")
            label = n if key != "families" else "kernel: " + n
            print(f"{sec:<8} {label:<26} {bv:9.3f} {nv:9.3f} {d:+9.3f} {pct:+7.1f}% {100 * nv / tot if tot else 0:7.1f}%  {v}")
    if bad:
        print(f"PROFILE CHECK FAIL: {len(bad)} group(s) slower by > {rel} % and > {abs_dec} ms (decode/mtp2) / {abs_pre} ms (prefill): {', '.join(bad)}")
        return 1
    print(f"PROFILE CHECK PASS: no group slower by > {rel} % and > {abs_dec} ms (decode/mtp2) / {abs_pre} ms (prefill)")
    return 0


def main():
    a = sys.argv[1:]
    opt = lambda k, d: float(a[a.index(k) + 1]) if k in a else d
    if a[:1] == ["extract"] and len(a) == 4: return extract(a[1], a[2], a[3])
    if a[:1] == ["merge"] and len(a) >= 3: return merge(a[1], a[2:])
    if a[:1] == ["show"]: return show(json.load(open(a[1])))
    if a[:1] == ["compare"] and len(a) >= 3:
        sys.exit(compare(a[1], a[2], opt("--rel", 5.0), opt("--abs-decode", 0.05), opt("--abs-prefill", 1.0)))
    sys.exit(__doc__)


if __name__ == "__main__":
    main()

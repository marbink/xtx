#!/usr/bin/env python3
"""Group a dense decode profile (xtx decode-bench --profile F.json, src/core/prof.rs) by kind of work.

Usage: tools/prof_dense.py PROFILE.json --depth D [--win 2048] [--kv-key-bytes 1024] [--peak 917] [--json OUT.json]

Input: the sites of the segment "decode step" (role, layer kind, quant, kernel, mean us per launch, weight bytes).
Groups: GEMV per quant type (all weight roles except the LM head), GEMV per role, LM head, attention of the window
("local") and global layers (split kernel and merge kernel), small kernels (norms, QK-norm, RoPE + KV store, quant of the
activations, add, SwiGLU, embedding, soft cap, argmax), and the time outside the attributed launches.
Times: "attributed" = kernel + one launch boundary per launch (the profiler method). The attention bytes are computed
here: one key costs kv-key-bytes (K and V f16 of all KV heads; for example 2 heads x 128 x 2 B x 2 = 1024 B), a window layer
reads min(depth, win) keys, a global layer depth keys. GB/s = bytes / attributed time; % = of the peak (917 GB/s).
Output: a text table (stdout) and, with --json, the numbers.
"""
import json, sys
from collections import defaultdict


def main():
    a = sys.argv[1:]
    if not a or a[0].startswith("-"):
        sys.exit(__doc__)
    def opt(n, d=None):
        return a[a.index(n) + 1] if n in a else d
    prof = json.load(open(a[0]))
    depth = float(opt("--depth", "0"))
    win = float(opt("--win", "2048"))
    kvb = float(opt("--kv-key-bytes", "1024"))
    peak = float(opt("--peak", "917"))
    seg = [s for s in prof["segments"] if s["label"] == "decode step"]
    if not seg:
        sys.exit("no segment 'decode step' in the profile")
    seg = seg[0]
    bnd = prof["method"]["boundary_us"]
    sites = [s for s in prof["sites"] if s["seg"] == "decode step"]
    g = defaultdict(lambda: {"us": 0.0, "bytes": 0.0, "launches": 0.0})

    def add(key, s, b):
        x = g[key]
        x["us"] += s["us"]["mean"] * s["per_call"]
        x["bytes"] += b * s["per_call"]
        x["launches"] += s["per_call"]

    small = {"norm", "qk_norm", "rope_kv", "quant", "add", "swiglu", "embed", "softcap", "argmax", "norm_add_norm_q8", "swiglu_q8",
             "qk_norm_rope_kv"}
    for s in sites:
        r, k = s["role"], s["kernel"]
        if r.startswith("attn_") and r not in ("attn_local", "attn_global") or r.startswith("ffn_"):
            add(("gemv quant", s["quant"]), s, s["bytes"])
            add(("gemv role", r), s, s["bytes"])
        elif r == "lm_head":
            add(("lm head", "q4_k gemv"), s, s["bytes"])
        elif r in ("attn_local", "attn_global"):
            keys = min(depth, win) if r == "attn_local" else depth
            merge = "merge" in k
            add((r, "merge" if merge else "split"), s, 0 if merge else keys * kvb)
        elif r in small:
            add(("small", r), s, s["bytes"])
        else:
            add(("other", r or k), s, s["bytes"])
    tot_att = sum(x["us"] for x in g.values())
    unprof = (seg.get("unprof_ms_per_call") or 0) * 1e3
    profd = (seg.get("prof_ms_per_call") or 0) * 1e3
    launches = sum(x["launches"] for x in g.values())
    print(f"decode step at depth {depth:.0f}: {launches:.0f} launches, attributed {tot_att / 1e3:.3f} ms (kernel + one boundary each; "
          f"boundary {bnd} us -> {launches * bnd / 1e3:.3f} ms of boundaries), profiled wall {profd / 1e3:.3f} ms, unprofiled {unprof / 1e3:.3f} ms")
    print(f"{'group':<14} {'item':<14} {'launch':>7} {'ms':>8} {'share':>6} {'MB':>9} {'GB/s':>7} {'% peak':>7} {'us/launch':>10}")
    rows = []
    for (grp, item), x in sorted(g.items(), key=lambda kv: (kv[0][0], -kv[1]["us"])):
        gbs = x["bytes"] / x["us"] / 1e3 if x["us"] > 0 else 0
        rows.append({"group": grp, "item": item, **{k: round(v, 3) for k, v in x.items()}, "gbs": round(gbs, 1)})
        print(f"{grp:<14} {item:<14} {x['launches']:>7.0f} {x['us'] / 1e3:>8.3f} {100 * x['us'] / tot_att:>5.1f}% {x['bytes'] / 1e6:>9.1f} {gbs:>7.0f} {100 * gbs / peak:>6.0f}% {x['us'] / max(x['launches'], 1):>10.2f}")
    sums = defaultdict(lambda: [0.0, 0.0, 0.0])
    for (grp, _), x in g.items():
        sums[grp][0] += x["us"]; sums[grp][1] += x["bytes"]; sums[grp][2] += x["launches"]
    print("totals per group (the 'gemv role' rows repeat the 'gemv quant' rows):")
    for grp, (us, b, n) in sorted(sums.items(), key=lambda kv: -kv[1][0]):
        if grp == "gemv role":
            continue
        print(f"  {grp:<14} {n:>6.0f} launches {us / 1e3:>8.3f} ms {b / 1e6:>9.1f} MB {b / us / 1e3 if us else 0:>6.0f} GB/s")
    wb = sums["gemv quant"][1] + sums["lm head"][1]
    print(f"weight bytes per step {wb / 1e9:.3f} GB: floor at {peak:.0f} GB/s = {wb / peak / 1e6:.2f} ms; the GEMVs and the LM head take "
          f"{(sums['gemv quant'][0] + sums['lm head'][0]) / 1e3:.3f} ms ({wb / (sums['gemv quant'][0] + sums['lm head'][0]) / 1e3:.0f} GB/s)")
    if unprof > 0:
        print(f"outside the attributed launches (unprofiled - attributed + boundaries): the profiled attribution adds one stamp per launch; "
              f"unprofiled {unprof / 1e3:.3f} ms vs attributed {tot_att / 1e3:.3f} ms")
    if opt("--json"):
        json.dump({"depth": depth, "launches": launches, "attributed_us": tot_att, "unprof_us": unprof, "prof_us": profd, "boundary_us": bnd, "rows": rows},
                  open(opt("--json"), "w"), indent=1)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Compare two bench_suite summary.json files side-by-side."""
import json
import sys


def fmt_delta(a, b):
    if not a or not b:
        return "n/a"
    pct = 100.0 * (b - a) / a
    return f"{pct:+.2f}%"


def main():
    if len(sys.argv) != 3:
        print("usage: bench_compare.py <base_summary.json> <new_summary.json>", file=sys.stderr)
        sys.exit(2)
    base = json.load(open(sys.argv[1]))
    new = json.load(open(sys.argv[2]))

    print(f"Base: {base.get('tag')} ({base.get('git_sha')})  vs  New: {new.get('tag')} ({new.get('git_sha')})\n")
    print("| Metric | Base | New | Delta |")
    print("| --- | ---: | ---: | ---: |")

    for d in ("4096", "32768", "98304"):
        ba = base.get("prefill", {}).get(d, {})
        na = new.get("prefill", {}).get(d, {})
        if ba or na:
            bv, nv = ba.get("warm_median_tps", 0), na.get("warm_median_tps", 0)
            print(f"| Warm PP {int(d)//1024}k (tok/s) | {bv:.1f} | {nv:.1f} | {fmt_delta(bv, nv)} |")

    for k in ("prose", "code", "reason", "json"):
        ba = base.get("tg_short", {}).get(k, {})
        na = new.get("tg_short", {}).get(k, {})
        if ba or na:
            bp, np_ = ba.get("plain_tps", 0), na.get("plain_tps", 0)
            bm, nm = ba.get("mtp2_tps", 0), na.get("mtp2_tps", 0)
            print(f"| TG {k} plain (tok/s) | {bp:.1f} | {np_:.1f} | {fmt_delta(bp, np_)} |")
            print(f"| TG {k} MTP2 (tok/s) | {bm:.1f} ({ba.get('mtp2_acc_pct', 0):.1f}%) | {nm:.1f} ({na.get('mtp2_acc_pct', 0):.1f}%) | {fmt_delta(bm, nm)} |")

    for d in ("32768", "98304"):
        ba = base.get("tg_long", {}).get(d, {})
        na = new.get("tg_long", {}).get(d, {})
        if ba or na:
            bp, np_ = ba.get("plain_tps", 0), na.get("plain_tps", 0)
            bm, nm = ba.get("mtp2_tps", 0), na.get("mtp2_tps", 0)
            print(f"| TG {int(d)//1024}k plain (tok/s) | {bp:.1f} | {np_:.1f} | {fmt_delta(bp, np_)} |")
            print(f"| TG {int(d)//1024}k MTP2 (tok/s) | {bm:.1f} ({ba.get('mtp2_acc_pct', 0):.1f}%) | {nm:.1f} ({na.get('mtp2_acc_pct', 0):.1f}%) | {fmt_delta(bm, nm)} |")

    bm = base.get("multiturn", {})
    nm = new.get("multiturn", {})
    if bm or nm:
        bv, nv = bm.get("agg_tg_tps", 0), nm.get("agg_tg_tps", 0)
        print(f"| Multi-turn 6-req TG (tok/s) | {bv:.1f} ({bm.get('agg_draft_acc_pct', 0):.1f}%) | {nv:.1f} ({nm.get('agg_draft_acc_pct', 0):.1f}%) | {fmt_delta(bv, nv)} |")


if __name__ == "__main__":
    main()

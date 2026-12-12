#!/usr/bin/env python3
"""Per-kernel code-generation statistics from gfx1100 assembly dumps (tools/isa_dump.sh).

  tools/isa_stats.py DIR                 table: kernel, VGPR, SGPR, spills, scratch bytes, LDS bytes, instructions
  tools/isa_stats.py A_DIR B_DIR [--min-delta 5] [--grep PATTERN]
                                         kernels that differ, B against A (positive = B larger / worse for VGPR, spills, scratch)
"""
import argparse
import glob
import os
import re
import sys


def parse(d):
    out = {}
    for f in sorted(glob.glob(os.path.join(d, "*.s"))):
        txt = open(f, errors="replace").read()
        # instructions per function: lines between "name:" label and ".Lfunc_end"
        counts = {}
        for m in re.finditer(r"^([A-Za-z_][\w$.]*):\s+;\s+@\S+\n(.*?)^\.Lfunc_end\d+:", txt, re.S | re.M):
            body = m.group(2)
            counts[m.group(1)] = sum(1 for ln in body.splitlines() if re.match(r"\s+[vsgdbf]\w*_\w+|\s+(s_|v_|ds_|global_|buffer_|scratch_|flat_)", ln))
        for m in re.finditer(r"^  - \.agpr_count:.*?\.name:\s+(\S+)\n(.*?)(?=^  - \.agpr_count|\Z)", txt, re.S | re.M):
            pass
        # kernel metadata blocks: ".name: X" ... ".vgpr_count: N" within one entry
        for blk in re.split(r"\n  - ", txt.split("amdhsa.kernels:")[-1]):
            nm = re.search(r"\.name:\s+(\S+)", blk)
            if not nm:
                continue
            g = lambda key: int((re.search(r"\." + key + r":\s+(\d+)", blk) or [0, 0])[1])
            out[nm.group(1)] = dict(vgpr=g("vgpr_count"), sgpr=g("sgpr_count"), spill=g("vgpr_spill_count"),
                                    scratch=g("private_segment_fixed_size"), lds=g("group_segment_fixed_size"),
                                    ins=counts.get(nm.group(1), 0), file=os.path.basename(f))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b", nargs="?")
    ap.add_argument("--min-delta", type=int, default=5, help="show a kernel when |d instructions| or d spills / VGPR is at least this (default 5)")
    ap.add_argument("--grep", default="")
    a = ap.parse_args()
    A = parse(a.a)
    if not A:
        sys.exit(f"{a.a}: no kernels found")
    if not a.b:
        print(f"{'kernel':<44} {'vgpr':>5} {'sgpr':>5} {'spill':>6} {'scratch':>8} {'lds':>7} {'instr':>7}")
        for k, v in A.items():
            if a.grep and not re.search(a.grep, k):
                continue
            print(f"{k:<44} {v['vgpr']:>5} {v['sgpr']:>5} {v['spill']:>6} {v['scratch']:>8} {v['lds']:>7} {v['ins']:>7}")
        return
    B = parse(a.b)
    print(f"{'kernel':<40} {'vgpr':>11} {'spill':>11} {'scratch':>13} {'instr':>15} {'d instr %':>9}")
    nd = 0
    rows = []
    for k in sorted(set(A) | set(B)):
        if a.grep and not re.search(a.grep, k):
            continue
        x, y = A.get(k), B.get(k)
        if not x or not y:
            rows.append((1e9, f"{k:<40} only in {'A' if x else 'B'}"))
            continue
        dv, ds, di = y["vgpr"] - x["vgpr"], y["spill"] - x["spill"], y["ins"] - x["ins"]
        if abs(di) < a.min_delta and abs(dv) < a.min_delta and ds == 0 and y["scratch"] == x["scratch"]:
            continue
        pct = 100.0 * di / x["ins"] if x["ins"] else 0.0
        rows.append((abs(di) + 10 * abs(ds), f"{k:<40} {x['vgpr']:>4}>{y['vgpr']:<4} {x['spill']:>4}>{y['spill']:<5} {x['scratch']:>5}>{y['scratch']:<6} {x['ins']:>6}>{y['ins']:<7} {pct:>+8.1f}%"))
        nd += 1
    for _, r in sorted(rows, reverse=True):
        print(r)
    print(f"{len(A)} kernels in A, {len(B)} in B, {nd} differ")


if __name__ == "__main__":
    main()

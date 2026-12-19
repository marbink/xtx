#!/usr/bin/env python3
"""A/B table of two builds (tools/ab_compare.sh). Inputs: the perf.json of each build (tools/perf_gate.py parse, the same
rounds and depths, measured alternately) and optionally the KL JSON of the new build against the reference build.

  ab_compare.py REF.json NEW.json [--kl KL.json] [--ident IDENT.json] [--fail PCT] [--warn PCT] [--cold-warn PCT]

One table per depth: median of the rounds for each build, delta % (new against reference; + is better for throughput,
for ttft_s and mtp2_ms_round a lower value is better and the sign is that of the value), the noise of each build
((max - min) / median of its rounds, %), and a verdict:
  pp_warm, tg_plain, mtp2_ms_round   FAIL when worse by more than --fail % (default 3) and by more than the noise of both
                                     builds; WARN when worse by more than --warn % (default 1.5)
  tg_mtp2                            the same rule when the greedy output of the two builds is identical; when it is not,
                                     acceptance and tok/s depend on the text (decode-bench drafts on its own text): info
  pp_cold, ttft_s                    WARN only, worse by more than --cold-warn % (default 10)
  mtp2_acc_pct, mtp2_tpr             info
Exit: 0 pass (warnings allowed), 1 FAIL, 2 bad input.
"""
import json
import sys

ROWS = [("pp_cold", "tok/s"), ("pp_warm", "tok/s"), ("tg_plain", "tok/s"), ("tg_mtp2", "tok/s"), ("ttft_s", "s"),
        ("mtp2_ms_round", "ms"), ("mtp2_acc_pct", "%"), ("mtp2_tpr", "tok")]
LOWER = {"ttft_s", "mtp2_ms_round"}
GATED = {"pp_warm", "tg_plain", "mtp2_ms_round"}
COLD = {"pp_cold", "ttft_s"}


def main():
    a = sys.argv[1:]
    if len(a) < 2: print(__doc__, file=sys.stderr); return 2
    def opt(n, d):
        return a[a.index(n) + 1] if n in a else d
    fail, warn, cold = float(opt("--fail", 3)), float(opt("--warn", 1.5)), float(opt("--cold-warn", 10))
    try:
        r, n = json.load(open(a[0])), json.load(open(a[1]))
        kl = json.load(open(opt("--kl", ""))) if "--kl" in a else None
        ident = json.load(open(opt("--ident", ""))) if "--ident" in a else None
    except (OSError, ValueError) as e:
        print(f"ab_compare: {e}", file=sys.stderr); return 2
    worst = 0
    print(f"reference: {r.get('git', '?')}  {r.get('tree', '')}")
    print(f"new:       {n.get('git', '?')}  {n.get('tree', '')}")
    print(f"settings:  decode-bench --mtp 2 --n 128 --pp-reps 3 --ub 2048 --ctx 133120 {r.get('bench_args', '')}, token file md5 "
          f"{r.get('ids_md5', '?')}, {r.get('rounds', '?')} alternating rounds (reference first in each round), env {r.get('env') or 'default'}")
    if r.get("ids_md5") != n.get("ids_md5") or r.get("bench_args") != n.get("bench_args") or r.get("env") != n.get("env"):
        print("ERROR: the two builds were not measured with the same settings"); return 2
    for d in sorted(set(r["depths"]) & set(n["depths"]), key=int):
        er, en = r["depths"][d], n["depths"][d]
        same_text = er.get("gen_hash") == en.get("gen_hash") and len(er.get("gen_hash", [])) == 1
        print(f"\ndepth {d}: greedy output hash ref {','.join(er.get('gen_hash', []))} new {','.join(en.get('gen_hash', []))}"
              f" ({'identical' if same_text else 'DIFFERENT: the numerics differ'}); MTP2 = plain greedy: ref "
              f"{'yes' if er.get('mtp2_identical') else 'NO'}, new {'yes' if en.get('mtp2_identical') else 'NO'}")
        print(f"  {'metric':<14} {'unit':>5} {'reference':>10} {'new':>10} {'delta':>8} {'noise ref':>9} {'noise new':>9}  verdict")
        for k, unit in ROWS:
            if k not in er["median"] or k not in en["median"]: continue
            bv, nv = er["median"][k], en["median"][k]
            delta = 100 * (nv - bv) / bv if bv else 0.0
            loss = delta if k in LOWER else -delta
            nzr, nzn = er["noise_pct"].get(k, 0.0), en["noise_pct"].get(k, 0.0)
            noise = max(nzr, nzn)
            gated = k in GATED or (k == "tg_mtp2" and same_text)
            if k in COLD: v = "warn (cold)" if loss > cold else "ok (cold: warn only)"
            elif gated:
                v = "FAIL" if loss > fail and loss > noise else "warn" if loss > warn else "ok"
                if v == "ok" and abs(delta) <= noise and abs(delta) > 0.5: v = "ok (inside noise)"
                if v == "ok" and -loss > max(warn, noise): v = "better"
            else: v = "info" + ("" if k != "tg_mtp2" else " (texts differ)")
            worst = max(worst, {"FAIL": 2, "warn": 1, "warn (cold)": 1}.get(v, 0))
            print(f"  {k:<14} {unit:>5} {bv:10.2f} {nv:10.2f} {delta:+7.2f}% {nzr:8.1f}% {nzn:8.1f}%  {v}")
    if kl:
        print(f"\nlogits at 4096 tokens (last {kl.get('positions', '?')} positions, new against reference): KL mean {kl['kl_mean']:.6f}, "
              f"max {kl['kl_max']:.5f}, top-1 {kl['top1_pct']:.1f} %, NLL {kl['nll_ref']:.4f} -> {kl['nll_cur']:.4f}; "
              f"bit-identical: {'yes' if kl.get('bit_identical') else 'no'}")
        if kl["kl_mean"] > 0.002 or kl["top1_pct"] < 98.0:
            print("  KL above the limit of tools/kl_gate.sh (0.002) or top-1 below 98 %: the numerics changed (FAIL)"); worst = 2
    if ident:
        print(f"identity gate hash (21 prompts, run A): reference {ident.get('ref')}, new {ident.get('new')}"
              f" ({'identical' if ident.get('ref') == ident.get('new') else 'DIFFERENT'})")
        if ident.get("ref") != ident.get("new"): worst = max(worst, 1)
    print("\n" + {0: "A/B PASS", 1: "A/B PASS with warnings", 2: "A/B FAIL"}[worst] +
          f" (pp_warm / tg_plain / MTP2 ms per round: fail below -{fail}% and outside the noise, warn below -{warn}%; cold: warn below -{cold}%)")
    print({0: "what to do: nothing; the new build is as fast as the reference.",
           1: "what to do: run again with more rounds (--rounds 5) for the values that warn; if they stay, run tools/prof_gate.sh on both builds.",
           2: "what to do: run again one time. If it fails again: tools/trace_gate.sh check --ref-tree and tools/kernel_resources.py compare "
              "name the changed kernels; tools/prof_compare.py names the slower group."}[worst])
    return 1 if worst == 2 else 0


if __name__ == "__main__":
    sys.exit(main())

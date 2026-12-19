#!/usr/bin/env python3
"""Compare the MTP suite results of two builds (tools/mtp_gate.sh result directories), or summarise one.

  mtp_compare.py A_DIR B_DIR [--boot 2000] [--tf-fail 3] [--tf-warn 1.5] [--ms-fail 3] [--ms-warn 1.5] [--ms-config m2]
  mtp_compare.py --single DIR

A is the baseline (for example the reference build), B the candidate. All differences are B relative to A, paired by
prompt (or long-context window). Confidence intervals: bootstrap over the prompts (resample the prompts with
replacement, recompute the ratio of sums of both builds on the same sample), 95 % percentile interval.

Checks and verdict:
  FAIL  a verify row of the speculative path differs from a plain decode step (XTX_CHECK run) in A or B
  FAIL  a speculative output (any generate configuration) differs from the plain greedy output of the same build
  FAIL  teacher-forced tokens/round (same text for both builds): the 95 % CI of the difference is entirely below
        -TF_FAIL % (default 3), for MTP2 or MTPa3, all short prompts together
  WARN  teacher-forced tokens/round: point estimate below -TF_WARN % (default 1.5) overall, or in a category / long tier
        whose CI is entirely below -TF_FAIL %
  FAIL  ms per round of the generate configuration MS_CONFIG (default m2: fixed 2 drafts, no n-gram drafts, so the round
        has the same work in both builds) is more than MS_FAIL % (default 3) worse and the CI excludes 0
  WARN  ms per round more than MS_WARN % (default 1.5) worse
  FAIL  the server check of A or B found different greedy outputs
  WARN  the teacher-forced self check (B on its own text) does not give the same counters as the generated run: the
        teacher-forced numbers are then not exactly comparable with the generated numbers of the other build
Generated-mode acceptance and tokens/round (each build on its own text) are printed for information only: the texts
differ when the numerics differ, so these numbers mix the drafter quality with the text.
Exit: 0 PASS or WARN, 1 FAIL, 2 missing or broken input.
"""
import json
import os
import random
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mtp_prompts import parse_gen  # noqa: E402

CONFIGS = ["g2", "m2", "a3", "m3a"]
TF_PAIR = {"MTP2": "m2", "MTPa3": "m3a"}  # teacher-forced mode of spec-tf -> generate configuration with the same drafter


# ------------------------------------------------------------------------------------------- loading
def load(d):
    if not os.path.isdir(d):
        sys.exit(f"no directory {d}")
    r = {"dir": os.path.realpath(d), "meta": {}, "cat": {}, "gen": {}, "tf": {}, "corpus": None, "server": None}
    if os.path.exists(f"{d}/meta.json"):
        r["meta"] = json.load(open(f"{d}/meta.json"))
    if os.path.exists(f"{d}/prompts/index.json"):
        r["cat"] = {x["id"]: x["cat"] for x in json.load(open(f"{d}/prompts/index.json"))}
    for f in sorted(os.listdir(d)):
        m = re.fullmatch(r"(gen|long)_([a-z0-9]+)\.txt", f)
        if m:
            recs = [x for x in parse_gen(f"{d}/{f}") if x["id"] != "_warmup"]
            r["gen"][(m.group(1), m.group(2))] = {x["id"]: x for x in recs}
    for tag in ("ref", "self"):
        for part in ("short", "long"):
            p = f"{d}/tf_{tag}/{part}"
            if not os.path.exists(f"{p}/manifest.json"):
                continue
            man = json.load(open(f"{p}/manifest.json"))
            items = {}
            for it in man["items"]:
                jf = f"{p}/{it['file'][:-4]}.json"
                if not os.path.exists(jf):
                    continue
                res = json.load(open(jf))["results"]
                items[it["id"]] = {x["mode"]: x for x in res}
            src = open(f"{d}/tf_{tag}/source.txt").read().strip() if os.path.exists(f"{d}/tf_{tag}/source.txt") else ""
            r["tf"][(tag, part)] = {"source": os.path.realpath(src) if src else "", "source_md5": man.get("source_md5"), "n": man["n"], "items": items}
    if os.path.exists(f"{d}/corpus.json"):
        r["corpus"] = json.load(open(f"{d}/corpus.json"))
    if os.path.exists(f"{d}/server/summary.txt"):
        s = open(f"{d}/server/summary.txt").read()
        r["server"] = {"pass": "SERVER CHECK PASS" in s, "text": s}
    return r


def cat_of(r, i):
    if i in r["cat"]:
        return r["cat"][i]
    m = re.match(r"(long\d+)_w\d+$", i)
    return m.group(1) if m else "gate" if i.startswith("gate_") else "?"


# ------------------------------------------------------------------------------------------- metrics
def gm(x):
    """generate record -> (rounds, drafted, accepted, ms of decode, ngram rounds)"""
    return (x["rounds"], x["drafted"], x["accepted"], 1e3 * x["dec_s"], x.get("ng_rounds", 0))


def tm(x):
    """spec-tf result -> same tuple (ms: median timed run, rounds * mean ms/round)"""
    return (x["rounds"], x["drafted"], x["accepted"], x["rounds"] * x["ms_round_mean"], sum(p["rounds"] for p in x.get("per_nd", []) if p.get("ngram")))


def agg(rows):
    R = sum(x[0] for x in rows)
    D = sum(x[1] for x in rows)
    A = sum(x[2] for x in rows)
    M = sum(x[3] for x in rows)
    return {"acc": 100.0 * A / D if D else float("nan"), "tpr": 1 + A / R if R else float("nan"), "ms": M / R if R else float("nan"),
            "ng": 100.0 * sum(x[4] for x in rows) / R if R else 0.0, "toks": (R + A) / (M / 1e3) if M else float("nan")}


def paired(pa, pb, nboot, seed=1):
    """pa, pb: lists of tuples (same order). Point estimates and bootstrap CIs of: acceptance difference (pp),
    tokens/round difference (%), ms/round difference (%)"""
    def diff(ia):
        a, b = agg([pa[i] for i in ia]), agg([pb[i] for i in ia])
        return (b["acc"] - a["acc"], 100.0 * (b["tpr"] / a["tpr"] - 1), 100.0 * (b["ms"] / a["ms"] - 1) if a["ms"] else float("nan"))
    n = len(pa)
    point = diff(range(n))
    rnd = random.Random(seed)
    bs = [diff([rnd.randrange(n) for _ in range(n)]) for _ in range(nboot)] if n > 1 else []
    ci = []
    for k in range(3):
        v = sorted(x[k] for x in bs if x[k] == x[k])
        ci.append((v[int(0.025 * len(v))], v[min(len(v) - 1, int(0.975 * len(v)))]) if v else (float("nan"), float("nan")))
    return point, ci


def fmt_ci(p, ci, unit):
    if ci[0] != ci[0]:
        return f"{p:+6.2f}{unit} [n/a]"
    return f"{p:+6.2f}{unit} [{ci[0]:+.2f}, {ci[1]:+.2f}]"


# ------------------------------------------------------------------------------------------- invariants
def invariants(r, label):
    fails, notes = [], []
    for part in ("gen", "long"):
        chk = r["gen"].get((part, "check"))
        if chk is None:
            continue
        bad = [i for i, x in chk.items() if "verify" not in x or x["verify"][0] == 0 or x["verify"][1] != 0]
        tot = sum(x.get("verify", [0, 0])[0] for x in chk.values())
        if bad:
            fails.append(f"{label}: {part} check: verify rows differ from plain decode (or were not compared) in {len(bad)} prompts: "
                         + ", ".join(f"{i} {chk[i].get('verify')}" for i in bad[:6]))
        else:
            notes.append(f"{label}: {part} check: {len(chk)} prompts, {tot} verify rows compared, 0 differing")
        for (p2, cfg), recs in r["gen"].items():
            if p2 != part or cfg == "check":
                continue
            diff = [i for i, x in recs.items() if i in chk and "plain_ids" in chk[i] and x["gen_ids"] != chk[i]["plain_ids"][:len(x["gen_ids"])]]
            if diff:
                fails.append(f"{label}: {part}_{cfg}: speculative output differs from the plain greedy output in {len(diff)} prompts: {', '.join(diff[:6])}")
            else:
                notes.append(f"{label}: {part}_{cfg}: {len(recs)} outputs equal the plain greedy output")
    if r["server"] is not None:
        (notes if r["server"]["pass"] else fails).append(f"{label}: server check {'PASS' if r['server']['pass'] else 'FAIL'}")
    for (tag, part), t in r["tf"].items():
        nid = [i for i, m in t["items"].items() if any(not x.get("runs_identical", True) for x in m.values())]
        if nid:
            fails.append(f"{label}: tf_{tag}/{part}: teacher-forced runs not identical (nondeterminism) in {', '.join(nid[:6])}")
    return fails, notes


def self_check(r, label):
    """the teacher-forced counters on the build's own check text must equal its generated counters"""
    t = r["tf"].get(("self", "short"))
    if not t:
        return None, []
    out, warns = [], []
    for mode, cfg in TF_PAIR.items():
        g = r["gen"].get(("gen", cfg))
        if not g:
            continue
        ok = bad = 0
        for i, m in t["items"].items():
            if mode in m and i in g:
                if (g[i]["rounds"], g[i]["drafted"], g[i]["accepted"]) == (m[mode]["rounds"], m[mode]["drafted"], m[mode]["accepted"]):
                    ok += 1
                else:
                    bad += 1
                    if bad <= 3:
                        out.append(f"    {i} {mode}: generated {g[i]['rounds']}/{g[i]['drafted']}/{g[i]['accepted']} vs teacher-forced "
                                   f"{m[mode]['rounds']}/{m[mode]['drafted']}/{m[mode]['accepted']} (rounds/drafted/accepted)")
        out.insert(0, f"{label}: self check {mode} vs gen_{cfg}: {ok} prompts exact, {bad} differ")
        if bad:
            warns.append(f"{label}: teacher-forced self check: {bad} prompts of {mode} do not give the generated counters")
    return out, warns


# ------------------------------------------------------------------------------------------- tables
def table_single(r, part, cfg):
    g = r["gen"].get((part, cfg))
    if not g:
        return
    cats = {}
    for i, x in g.items():
        cats.setdefault(cat_of(r, i), []).append(gm(x))
    print(f"\n{part}_{cfg}: {len(g)} prompts")
    print(f"  {'category':14s} {'n':>3s} {'accept %':>9s} {'tok/round':>9s} {'ms/round':>9s} {'tok/s':>7s} {'n-gram %':>8s}")
    for c in sorted(cats) + ["ALL"]:
        rows = [y for v in cats.values() for y in v] if c == "ALL" else cats[c]
        a = agg(rows)
        print(f"  {c:14s} {len(rows):3d} {a['acc']:9.1f} {a['tpr']:9.3f} {a['ms']:9.3f} {a['toks']:7.1f} {a['ng']:8.1f}")


def table_pair(title, A, B, pa, pb, nboot, show_ms=True):
    """pa / pb: id -> tuple; rows by category + ALL; returns {cat: (point, ci, n)}"""
    ids = [i for i in pa if i in pb]
    cats = {}
    for i in ids:
        cats.setdefault(cat_of(A, i), []).append(i)
    print(f"\n{title}: {len(ids)} paired prompts")
    hdr = f"  {'category':14s} {'n':>3s} {'acc A':>6s} {'acc B':>6s} {'d acc (pp) [95% CI]':>24s} {'t/r A':>6s} {'t/r B':>6s} {'d t/r (%) [95% CI]':>24s}"
    if show_ms:
        hdr += f" {'ms/r A':>7s} {'ms/r B':>7s} {'d ms/r (%) [95% CI]':>24s}"
    print(hdr)
    out = {}
    order = sorted(cats) + (["ALL"] if len(cats) > 1 else [])
    for c in order:
        sel = ids if c == "ALL" else cats[c]
        la, lb = [pa[i] for i in sel], [pb[i] for i in sel]
        a, b = agg(la), agg(lb)
        p, ci = paired(la, lb, nboot)
        out[c] = (p, ci, len(sel))
        line = f"  {c:14s} {len(sel):3d} {a['acc']:6.1f} {b['acc']:6.1f} {fmt_ci(p[0], ci[0], ''):>24s} {a['tpr']:6.3f} {b['tpr']:6.3f} {fmt_ci(p[1], ci[1], ''):>24s}"
        if show_ms:
            line += f" {a['ms']:7.3f} {b['ms']:7.3f} {fmt_ci(p[2], ci[2], ''):>24s}"
        print(line)
    if not order:
        print("  (no common prompts)")
    return out


def single(d):
    r = load(d)
    m = r["meta"]
    print(f"MTP suite result {r['dir']}: build {m.get('git', '?')} (bin {m.get('bin_md5', '?')}), n {m.get('n')}/{m.get('nl')}, {m.get('render', '')}")
    fails, notes = invariants(r, "this build")
    for (part, cfg) in sorted(r["gen"]):
        if cfg != "check":
            table_single(r, part, cfg)
    for (tag, part), t in sorted(r["tf"].items()):
        rows = {mode: [tm(x[mode]) for x in t["items"].values() if mode in x] for mode in TF_PAIR}
        for mode, rr in rows.items():
            if rr:
                a = agg(rr)
                print(f"\ntf_{tag}/{part} {mode} (text of {t['source']}): {len(rr)} prompts, acceptance {a['acc']:.1f} %, "
                      f"{a['tpr']:.3f} tokens/round, {a['ms']:.3f} ms/round")
    sc, warns = self_check(r, "this build")
    for line in sc or []:
        print(line)
    if r["corpus"]:
        corpus_table(r["corpus"], None)
    print()
    for x in notes:
        print("ok:   " + x)
    for x in warns:
        print("WARN: " + x)
    for x in fails:
        print("FAIL: " + x)
    print("MTP SUITE: " + ("FAIL" if fails else "PASS") + f" ({d})")
    return 1 if fails else 0


def corpus_rows(cj):
    """spec-tf corpus JSON -> {mode: {tier: [tuples]}} with windows grouped by tier (4 windows of 256 per tier)"""
    out = {}
    for x in cj["results"]:
        if x["mode"] not in TF_PAIR:
            continue
        tier = (x["depth"] + 1023) // 1024
        out.setdefault(x["mode"], {}).setdefault(tier, []).append((x["depth"], tm(x)))
    # label each tier by its deepest window
    return {m: {max(d for d, _ in v): v for v in t.values()} for m, t in out.items()}


def corpus_table(ca, cb, nboot=2000):
    ra = corpus_rows(ca)
    rb = corpus_rows(cb) if cb else None
    print("\ncorpus (teacher-forced, fixed synthetic text, windows of 256 tokens):")
    for mode in sorted(ra):
        for tier in sorted(ra[mode]):
            la = [x[1] for x in sorted(ra[mode][tier])]
            a = agg(la)
            line = f"  {mode:6s} depth ~{tier:6d}: A acc {a['acc']:5.1f} % t/r {a['tpr']:.3f} ms/r {a['ms']:.3f}"
            if rb and mode in rb and tier in rb[mode]:
                lb = [x[1] for x in sorted(rb[mode][tier])]
                if len(lb) == len(la):
                    b = agg(lb)
                    p, ci = paired(la, lb, nboot)
                    line += f" | B acc {b['acc']:5.1f} % t/r {b['tpr']:.3f} ms/r {b['ms']:.3f} | d t/r {fmt_ci(p[1], ci[1], '%')}, d ms/r {fmt_ci(p[2], ci[2], '%')}"
            print(line)


def compare(da, db, o):
    A, B = load(da), load(db)
    nb = int(o["boot"])
    tf_fail, tf_warn, ms_fail, ms_warn = (float(o[k]) for k in ("tf-fail", "tf-warn", "ms-fail", "ms-warn"))
    print(f"A = {A['dir']} (build {A['meta'].get('git', '?')}, bin {A['meta'].get('bin_md5', '?')})")
    print(f"B = {B['dir']} (build {B['meta'].get('git', '?')}, bin {B['meta'].get('bin_md5', '?')})")
    fails, warns, notes = [], [], []
    for r, lab in ((A, "A"), (B, "B")):
        f, n = invariants(r, lab)
        fails += f
        notes += n
    # prompt identity (the renderer and the tokenizer should give both builds the same prompt tokens)
    for part in ("gen", "long"):
        ca, cb = A["gen"].get((part, "check")), B["gen"].get((part, "check"))
        if ca and cb:
            d = [i for i in ca if i in cb and ca[i].get("prompt_md5") != cb[i].get("prompt_md5")]
            if d:
                warns.append(f"{part}: prompt tokens differ between A and B for {len(d)} prompts ({', '.join(d[:5])}): generated-mode pairs are not on the same prompt")
            same = sum(1 for i in ca if i in cb and ca[i].get("plain_ids") == cb[i].get("plain_ids"))
            notes.append(f"{part}: greedy texts identical in A and B for {same}/{len([i for i in ca if i in cb])} prompts (numerics changes make them differ)")
    # 1) generated mode (information; ms/round rule)
    print("\n=== generated mode: each build on its own greedy text (acceptance and tokens/round confounded by the text) ===")
    for part in ("gen", "long"):
        for cfg in CONFIGS:
            ga, gb = A["gen"].get((part, cfg)), B["gen"].get((part, cfg))
            if not ga or not gb:
                continue
            res = table_pair(f"{part}_{cfg}", A, B, {i: gm(x) for i, x in ga.items()}, {i: gm(x) for i, x in gb.items()}, nb)
            if part == "gen" and cfg == o["ms-config"] and "ALL" in res:
                p, ci, n = res["ALL"]
                if p[2] > ms_fail and ci[2][0] > 0:
                    fails.append(f"ms/round of gen_{cfg} is {p[2]:+.2f} % (CI {ci[2][0]:+.2f}..{ci[2][1]:+.2f}): worse than {ms_fail} %")
                elif p[2] > ms_warn:
                    warns.append(f"ms/round of gen_{cfg} is {p[2]:+.2f} % (CI {ci[2][0]:+.2f}..{ci[2][1]:+.2f})")
                else:
                    notes.append(f"ms/round of gen_{cfg}: {p[2]:+.2f} % (CI {ci[2][0]:+.2f}..{ci[2][1]:+.2f})")
    # 2) teacher-forced: one build on the other build's text vs that build's generated counters
    print("\n=== teacher-forced: both builds on the SAME text (the other build's plain greedy text) ===")
    did_tf = False
    for X, Y, xl, yl in ((B, A, "B", "A"), (A, B, "A", "B")):
        for part in ("short", "long"):
            t = X["tf"].get(("ref", part))
            if not t or t["source"] != Y["dir"]:
                continue
            gpart = "gen" if part == "short" else "long"
            for mode, cfg in TF_PAIR.items():
                g = Y["gen"].get((gpart, cfg))
                if not g:
                    continue
                py = {i: gm(x) for i, x in g.items()}
                px = {i: tm(m[mode]) for i, m in t["items"].items() if mode in m}
                # always print and judge as B relative to A
                pa, pb = (py, px) if xl == "B" else (px, py)
                did_tf = True
                res = table_pair(f"tf {part} {mode}: {xl} teacher-forced on the text of {yl} vs {yl} generated ({gpart}_{cfg})", A, B, pa, pb, nb, show_ms=False)
                for c, (p, ci, n) in res.items():
                    tag = f"tf {part} {mode} {c}"
                    overall = c == "ALL" or len(res) == 1
                    if overall and part == "short" and ci[1][1] < -tf_fail:
                        fails.append(f"{tag}: tokens/round {p[1]:+.2f} % (CI {ci[1][0]:+.2f}..{ci[1][1]:+.2f}) entirely below -{tf_fail} %")
                    elif overall and p[1] < -tf_warn:
                        warns.append(f"{tag}: tokens/round {p[1]:+.2f} % (CI {ci[1][0]:+.2f}..{ci[1][1]:+.2f}) below -{tf_warn} %")
                    elif not overall and ci[1][1] < -tf_fail:
                        warns.append(f"{tag}: tokens/round {p[1]:+.2f} % (CI {ci[1][0]:+.2f}..{ci[1][1]:+.2f}) entirely below -{tf_fail} % in this category")
                    elif overall:
                        notes.append(f"{tag}: tokens/round {p[1]:+.2f} % (CI {ci[1][0]:+.2f}..{ci[1][1]:+.2f}), acceptance {p[0]:+.2f} pp")
                # how close the teacher-forced build's own greedy choice is to the other build's text
                agree = [(m["plain"]["argmax_agree"], m["plain"]["n"]) for m in t["items"].values() if "plain" in m]
                if agree and mode == "MTP2":
                    notes.append(f"tf {part}: {xl}'s plain greedy argmax equals {yl}'s text at {100.0 * sum(a for a, _ in agree) / sum(n for _, n in agree):.2f} % of the positions")
    if not did_tf:
        msg = ("no teacher-forced pair: run the tf mode of a build that has `xtx spec-tf` with --tf-ref pointing to the other "
               "result directory (for example: tools/mtp_gate.sh --tf-ref A_DIR --out B_DIR)")
        warns.append(msg)
    for r, lab in ((A, "A"), (B, "B")):
        sc, w = self_check(r, lab)
        if sc:
            print("\n" + "\n".join(sc))
            warns += w
    if A["corpus"] or B["corpus"]:
        if A["corpus"] and B["corpus"]:
            corpus_table(A["corpus"], B["corpus"], nb)
        else:
            corpus_table(A["corpus"] or B["corpus"], None)
            notes.append(f"corpus: only {'A' if A['corpus'] else 'B'} has teacher-forced corpus results (the other build has no spec-tf or did not run it)")
    print()
    for x in notes:
        print("ok:   " + x)
    for x in warns:
        print("WARN: " + x)
    for x in fails:
        print("FAIL: " + x)
    v = "FAIL" if fails else "WARN" if warns else "PASS"
    print(f"MTP VERDICT: {v} ({len(fails)} failures, {len(warns)} warnings)")
    return 1 if fails else 0


def main():
    a = sys.argv[1:]
    if not a or a[0] in ("-h", "--help"):
        print(__doc__)
        return 0
    if a[0] == "--single":
        return single(a[1])
    o = {"boot": "2000", "tf-fail": "3", "tf-warn": "1.5", "ms-fail": "3", "ms-warn": "1.5", "ms-config": "m2"}
    pos = []
    i = 0
    while i < len(a):
        if a[i].startswith("--"):
            o[a[i][2:]] = a[i + 1]
            i += 2
        else:
            pos.append(a[i])
            i += 1
    if len(pos) != 2:
        print(__doc__)
        return 2
    return compare(pos[0], pos[1], o)


if __name__ == "__main__":
    sys.exit(main())

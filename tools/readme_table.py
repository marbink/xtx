#!/usr/bin/env python3
"""Turn the results of tools/readme_bench.sh into the benchmark tables of README.md (no GPU).

usage: python3 tools/readme_table.py DIR... [--update README.md]
  DIR       run directories of tools/readme_bench.sh: <model>_<engine>_<depth>.json (tools/llama_depth.py output; engine xp = xtx
            plain, xm = xtx with drafts, lp = llama.cpp plain, lm = llama.cpp with drafts) and meta.json (VRAM, flags, revisions).
            A later directory replaces the equal rows of an earlier one.
  --update  put the rows in the table of each model (between "<!-- @model NAME begin -->" and "<!-- @model NAME end -->") in the part of
            the file between "<!-- readme-table begin -->" and "<!-- readme-table end -->"; rows without a new measurement do not change
One table for each model, one row for each test, medians of the measured requests. Prompt: a new 2048-token chunk after a cached prefix of D
tokens; "text already in RAM": the same chunks a second time, only for a model with a table on the disk and only without --update;
decode: 128 greedy tokens after it; VRAM: the peak of the server process (the device counter during the run minus the value before
the server start), the largest value of the plain runs of the model, for each context size (-c).
"""
import json, os, re, statistics, sys

# (result prefix, table name, manifest name, the kind of speculative decoding): each row ends with the marker of its model, so that the removal of a model
# (tools/model_manifest.py strip) deletes its rows
MODELS = []
MODELS.append(("qwen4", "Qwen4-35B-A3B (UD-IQ3_XXS)", "qwen4", "MTP"))  # @model qwen4
MODELS.append(("muse", "Muse-Glimmer-1.5-30B (UD-IQ3_XXS)", "muse", "DFlash2"))  # @model muse
BEGIN, END = "<!-- readme-table begin -->", "<!-- readme-table end -->"


HEAD = ["| Test | xtx | llama.cpp | Speedup |", "| --- | ---: | ---: | ---: |"]


def med(d, model, eng, depth, key):
    f = os.path.join(d, f"{model}_{eng}_{depth}.json")
    if not os.path.exists(f):
        return None
    v = json.load(open(f))["depths"].get(str(depth), {}).get(key) or []
    v = [x for x in v if x is not None]
    return statistics.median(v) if v else None


def row(name, x, l, fmt, ratio=True):
    if x is None and l is None:
        return {}
    f = lambda v: fmt.format(v) if v is not None else "—"
    return {name: f"| {name} | **{f(x)}** | {f(l)} | {f'{x / l:.2f}x' if ratio and x is not None and l else '—'} |"}


def rows(d, model, spec, full):
    """row name -> table line, for one run directory"""
    meta = json.load(open(os.path.join(d, "meta.json"))) if os.path.exists(os.path.join(d, "meta.json")) else {}
    depths = {int(m[1]) for f in os.listdir(d) if (m := re.fullmatch(model + r"_[xl][pm]_(\d+)\.json", f))}
    out = {}
    for what, x, l, key in [("Prompt", "xp", "lp", "pp"), ("Prompt, text already in RAM", "xp", "lp", "pp_warm"),
                            ("Decode", "xp", "lp", "tg"), (f"Decode with {spec}", "xm", "lm", "tg")]:
        if key == "pp_warm" and not full:
            continue
        for dp in depths:
            out |= row(f"{what}, {dp // 1024}k", med(d, model, x, dp, key), med(d, model, l, dp, key), "{:.0f}")
    v = [max([r["server"] / 1024 for k, r in meta.get("vram", {}).get(model, {}).items() if k.startswith(e)], default=None) for e in ("xp_", "lp_")]
    c = re.search(r"-c (\d+)", meta.get("flags", {}).get(model, {}).get("xtx", ""))
    return out | row(f"VRAM in GiB, {int(c[1]) // 1024}k context" if c else "VRAM in GiB", *v, "{:.1f}", False)


def order(name):
    """the tests in a fixed order, then the depth"""
    k = ["Prompt, text", "Prompt", "Decode with", "Decode", "VRAM"]
    n = re.search(r"(\d+)k", name)
    return [1, 0, 3, 2, 4][next(i for i, p in enumerate(k) if name.startswith(p))], int(n[1]) if n else 0


def section(name, r):
    return [f"### {name}", "", *HEAD, *(r[k] for k in sorted(r, key=order))]


def main():
    a = sys.argv[1:]
    upd = a[a.index("--update") + 1] if "--update" in a else None
    dirs = a[:a.index("--update")] if upd else a
    if not dirs or dirs[0].startswith("-"):
        sys.exit(__doc__)
    s = open(upd).read() if upd else ""
    if upd and (BEGIN not in s or END not in s):
        sys.exit(f"{upd}: no {BEGIN} / {END} markers")
    for model, name, mark, spec in MODELS:
        new = {}
        for d in dirs:
            new |= rows(d, model, spec, not upd)
        if not new:
            continue
        if upd:
            b, e = f"<!-- @model {mark} begin -->", f"<!-- @model {mark} end -->"
            i = s.index(b, s.index(BEGIN)) + len(b)
            j = s.index(e, i)
            old = {l.split("|")[1].strip(): l for l in s[i:j].splitlines() if l.startswith("| ") and l not in HEAD}
            new = old | new
            s = s[:i] + "\n" + "\n".join(section(name, new)) + "\n" + s[j:]
        print("\n".join(section(name, new)) + "\n")
    if upd:
        open(upd, "w").write(s)
        print(f"updated {upd}")


if __name__ == "__main__":
    main()

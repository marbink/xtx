#!/usr/bin/env python3
"""Turn the results of tools/readme_bench.sh into the benchmark tables of README.md (no GPU).

usage: python3 tools/readme_table.py DIR [--update README.md]
  DIR       a run directory of tools/readme_bench.sh: <model>_<engine>_<depth>.json (tools/llama_depth.py output; engine xp = xtx
            plain, xm = xtx with drafts, lp = llama.cpp plain, lm = llama.cpp with drafts) and meta.json (VRAM, -ub, revisions)
  --update  replace the table of each model of DIR (between "<!-- @model NAME begin -->" and "<!-- @model NAME end -->") in the part of
            the file between "<!-- readme-table begin -->" and "<!-- readme-table end -->"; the other models do not change
One table for each model, one row for each test, medians of the measured requests. Prompt: a new 2048-token chunk after a cached prefix of D
tokens; "text already in RAM": the same chunks a second time, only for a model with a table on the disk and only without --update;
decode: 128 greedy tokens after it; VRAM: the peak of the server process (the device counter during the run minus the value before
the server start), the largest value of the plain runs of the model.
"""
import json, os, statistics, sys

# (result prefix, table name, manifest name, the kind of speculative decoding): each row ends with the marker of its model, so that the removal of a model
# (tools/model_manifest.py strip) deletes its rows
MODELS = []
MODELS.append(("qwen4", "Qwen4-35B-A3B (UD-IQ3_XXS)", "qwen4", "MTP"))  # @model qwen4
MODELS.append(("muse", "Muse-Glimmer-1.5-30B (UD-IQ3_XXS)", "muse", "DFlash2"))  # @model muse
BEGIN, END = "<!-- readme-table begin -->", "<!-- readme-table end -->"


def med(d, model, eng, depth, key):
    f = os.path.join(d, f"{model}_{eng}_{depth}.json")
    if not os.path.exists(f):
        return None
    v = json.load(open(f))["depths"].get(str(depth), {}).get(key) or []
    v = [x for x in v if x is not None]
    return statistics.median(v) if v else None


def row(name, x, l, fmt, ratio=True):
    if x is None and l is None:
        return []
    f = lambda v: fmt.format(v) if v is not None else "—"
    return [f"| {name} | **{f(x)}** | {f(l)} | {f'{x / l:.2f}x' if ratio and x is not None and l else '—'} |"]


def tables(d, full):
    """model marker -> the lines of its section"""
    meta = json.load(open(os.path.join(d, "meta.json"))) if os.path.exists(os.path.join(d, "meta.json")) else {}
    out = {}
    for model, name, mark, spec in MODELS:
        depths = sorted({int(f.rsplit("_", 1)[1][:-5]) for f in os.listdir(d)
                         if f.startswith(model + "_") and f.endswith(".json") and f.rsplit("_", 1)[1][:-5].isdigit()} - {512, 1024, 2048})
        if not depths:
            continue
        t = [f"### {name}", "", "| Test | xtx | llama.cpp | Speedup |", "| --- | ---: | ---: | ---: |"]
        for what, x, l, key, fmt in [("Prompt", "xp", "lp", "pp", "{:.0f}"), ("Prompt, text already in RAM", "xp", "lp", "pp_warm", "{:.0f}"),
                                     ("Decode", "xp", "lp", "tg", "{:.0f}"), (f"Decode with {spec}", "xm", "lm", "tg", "{:.0f}")]:
            if key == "pp_warm" and not full:
                continue
            for dp in depths:
                t += row(f"{what}, {dp // 1024}k", med(d, model, x, dp, key), med(d, model, l, dp, key), fmt)
        v = {e: max([x["server"] / 1024 for k, x in meta.get("vram", {}).get(model, {}).items() if k.startswith(e)], default=None) for e in ("xp_", "lp_")}
        out[mark] = t + row("VRAM (GiB)", v["xp_"], v["lp_"], "{:.1f}", False)
    return out


def main():
    a = sys.argv[1:]
    if not a or a[0].startswith("-"):
        sys.exit(__doc__)
    t = tables(a[0], "--update" not in a)
    if "--update" in a:
        f = a[a.index("--update") + 1]
        s = open(f).read()
        if BEGIN not in s or END not in s:
            sys.exit(f"{f}: no {BEGIN} / {END} markers")
        for m, lines in t.items():
            b, e = f"<!-- @model {m} begin -->", f"<!-- @model {m} end -->"
            i = s.index(b, s.index(BEGIN)) + len(b)
            s = s[:i] + "\n" + "\n".join(lines) + "\n" + s[s.index(e, i):]
        open(f, "w").write(s)
        print(f"updated {f}")
    for lines in t.values():
        print("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()

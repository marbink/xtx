#!/usr/bin/env python3
"""Turn the results of tools/readme_bench.sh into the benchmark table of README.md (no GPU).

usage: python3 tools/readme_table.py DIR [--update README.md]
  DIR       a run directory of tools/readme_bench.sh: <model>_<engine>_<depth>.json (tools/llama_depth.py output; engine xp = xtx
            plain, xm = xtx with drafts, lp = llama.cpp plain, lm = llama.cpp with drafts) and meta.json (VRAM, -ub, revisions)
  --update  replace the lines between "<!-- readme-table begin -->" and "<!-- readme-table end -->" in the file
Each cell: xtx / llama.cpp (ratio xtx / llama.cpp), medians of the measured requests. Prefill: a new 2048-token chunk after a
cached prefix of D tokens (warm: the same chunks a second time, only for a model with a table on the disk); decode: 128 greedy tokens after it; VRAM: the peak of the server process in MiB (the device
counter during the run minus the value before the server start), the largest value of the plain runs of the model.
"""
import json, os, statistics, sys

# (result prefix, table name, manifest name): each row ends with the marker of its model, so that the removal of a model
# (tools/model_manifest.py strip) deletes its rows
MODELS = []
MODELS.append(("qwen4", "Qwen4-35B-A3B UD-IQ3_XXS", "qwen4"))  # @model qwen4
MODELS.append(("muse", "Muse-Glimmer-1.5-30B UD-IQ3_XXS", "muse"))  # @model muse
BEGIN, END = "<!-- readme-table begin -->", "<!-- readme-table end -->"


def med(d, model, eng, depth, key):
    f = os.path.join(d, f"{model}_{eng}_{depth}.json")
    if not os.path.exists(f):
        return None
    v = json.load(open(f))["depths"].get(str(depth), {}).get(key) or []
    v = [x for x in v if x is not None]
    return statistics.median(v) if v else None


def cell(x, l, fmt):
    if x is None and l is None:
        return "—"
    xs = fmt.format(x) if x is not None else "—"
    ls = fmt.format(l) if l is not None else "—"
    r = f" ({x / l:.2f}x)" if x is not None and l else ""
    return f"{xs} / {ls}{r}"


def depth_name(d):
    return f"{d // 1024}k"


def rows(d):
    meta = json.load(open(os.path.join(d, "meta.json"))) if os.path.exists(os.path.join(d, "meta.json")) else {}
    vram = meta.get("vram", {})
    out = ["| Model | Depth | Prefill, new text (tok/s) | Prefill, warm (tok/s) | Decode (tok/s) | Decode with drafts (tok/s) | VRAM (MiB) |",
           "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for model, name, mark in MODELS:
        depths = sorted({int(f.rsplit("_", 1)[1][:-5]) for f in os.listdir(d)
                         if f.startswith(model + "_") and f.endswith(".json") and f.rsplit("_", 1)[1][:-5].isdigit()})
        if not depths:
            continue
        mv = vram.get(model, {})
        vx = max([v["server"] for t, v in mv.items() if t.startswith("xp_")], default=None)
        vl = max([v["server"] for t, v in mv.items() if t.startswith("lp_")], default=None)
        for i, dp in enumerate(depths):
            pp = cell(med(d, model, "xp", dp, "pp"), med(d, model, "lp", dp, "pp"), "{:.0f}")
            pw = cell(med(d, model, "xp", dp, "pp_warm"), med(d, model, "lp", dp, "pp_warm"), "{:.0f}")
            tg = cell(med(d, model, "xp", dp, "tg"), med(d, model, "lp", dp, "tg"), "{:.1f}")
            mt = cell(med(d, model, "xm", dp, "tg"), med(d, model, "lm", dp, "tg"), "{:.1f}")
            vr = cell(vx, vl, "{:.0f}") if i == 0 else ""
            out.append(f"| {name if i == 0 else ''} | {depth_name(dp)} | {pp} | {pw} | {tg} | {mt} | {vr} | <!-- @model {mark} -->")
    return out


def main():
    a = sys.argv[1:]
    if not a or a[0].startswith("-"):
        sys.exit(__doc__)
    d = a[0]
    t = rows(d)
    if "--update" in a:
        f = a[a.index("--update") + 1]
        s = open(f).read()
        if BEGIN not in s or END not in s:
            sys.exit(f"{f}: no {BEGIN} / {END} markers")
        i, j = s.index(BEGIN) + len(BEGIN), s.index(END)
        open(f, "w").write(s[:i] + "\n" + "\n".join(t) + "\n" + s[j:])
        print(f"updated {f}")
    print("\n".join(t))


if __name__ == "__main__":
    main()

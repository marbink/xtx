#!/usr/bin/env python3
"""Turn the results of tools/readme_bench.sh into the benchmark tables of README.md (no GPU).

usage: python3 tools/readme_table.py DIR... [--update README.md]
  DIR       run directories of tools/readme_bench.sh: <model>_<engine>_<depth>.json (tools/llama_depth.py output; engine xp = xtx
            plain, xm = xtx with drafts, lp = llama.cpp plain, lm = llama.cpp with drafts) and meta.json (VRAM, flags, revisions).
            A later directory replaces the equal rows of an earlier one.
  --update  put the rows in the table of each model (between "<!-- @model NAME begin -->" and "<!-- @model NAME end -->") in the part of
            the file between "<!-- readme-table begin -->" and "<!-- readme-table end -->"; rows without a new measurement do not change
One table for each model, one row for each context depth D, medians of the measured requests. Prompt: a new 2048-token chunk after a cached
prefix of D tokens; "Prompt in RAM": the same chunks a second time, only for a model with a table on the disk and only without --update;
decode: 128 greedy tokens after it. Below the table: the range of the speedups, and the VRAM for each context size (-c): the peak of the
server process (the device counter during the run minus the value before the server start), the largest value of the plain runs.
"""
import json, os, re, statistics, sys

# (result prefix, table name, manifest name, the kind of speculative decoding): each row ends with the marker of its model, so that the removal of a model
# (tools/model_manifest.py strip) deletes its rows
MODELS = []
MODELS.append(("qwen4", "Qwen4-35B-A3B (UD-IQ3_XXS)", "qwen4", "MTP"))  # @model qwen4
MODELS.append(("muse", "Muse-Glimmer-1.5-30B (UD-IQ3_XXS)", "muse", "DFlash2"))  # @model muse
BEGIN, END = "<!-- readme-table begin -->", "<!-- readme-table end -->"


# the columns: xtx, llama.cpp for each test (engine, key of the result)
COLS = [("xp", "pp"), ("lp", "pp"), ("xp", "tg"), ("lp", "tg"), ("xm", "tg"), ("lm", "tg"), ("xp", "pp_warm"), ("lp", "pp_warm")]


def med(d, model, eng, depth, key):
    f = os.path.join(d, f"{model}_{eng}_{depth}.json")
    if not os.path.exists(f):
        return None
    v = json.load(open(f))["depths"].get(str(depth), {}).get(key) or []
    v = [x for x in v if x is not None]
    return statistics.median(v) if v else None


def measure(d, model, full):
    """({depth: {column: value}}, {context: (xtx GiB, llama.cpp GiB)}) of one run directory"""
    meta = json.load(open(os.path.join(d, "meta.json"))) if os.path.exists(os.path.join(d, "meta.json")) else {}
    cells = {}
    for f in os.listdir(d):
        m = re.fullmatch(model + r"_([xl][pm])_(\d+)\.json", f)
        for i, (eng, key) in enumerate(COLS):
            if m and m[1] == eng and (full or key != "pp_warm") and (v := med(d, model, eng, int(m[2]), key)):
                cells.setdefault(int(m[2]) // 1024, {})[i] = f"{v:.0f}"
    v = [max([r["server"] / 1024 for k, r in meta.get("vram", {}).get(model, {}).items() if k.startswith(e)], default=None) for e in ("xp_", "lp_")]
    c = re.search(r"-c (\d+)", meta.get("flags", {}).get(model, {}).get("xtx", ""))
    return cells, {int(c[1]) // 1024: tuple(x and f"{x:.1f}" for x in v)} if c else {}


def parse(lines):
    """the values of a table that section() wrote"""
    cells, vram = {}, {}
    for l in lines:
        if m := re.match(r"\| (\d+)k \|(.*)\|$", l):
            v = [x.strip(" *") for x in m[2].split("|")]
            cells[int(m[1])] = {i: x for i, x in enumerate(v) if x != "—"}
        for x, y, c in re.findall(r"([\d.]+) GiB \(llama\.cpp ([\d.]+)\) with a (\d+)k context", l):
            vram[int(c)] = (x, y)
    return cells, vram


def section(name, spec, cells, vram):
    cols = [i for i in range(len(COLS)) if any(i in r for r in cells.values())]
    names = ["Prompt", "Decode", spec, "Prompt in RAM"]
    t = [f"### {name}", "", "| Context | " + " | ".join(f"{names[i // 2]}<br>{'llama.cpp' if i % 2 else 'xtx'}" for i in cols) + " |",
         "| ---: |" + " ---: |" * len(cols)]
    for dp, r in sorted(cells.items()):
        t.append(f"| {dp}k | " + " | ".join("—" if i not in r else r[i] if i % 2 else f"**{r[i]}**" for i in cols) + " |")
    gain = []
    for k, what in enumerate(names):
        q = [f"{int(r[2 * k]) / int(r[2 * k + 1]):.1f}" for r in cells.values() if 2 * k in r and 2 * k + 1 in r]
        if q:
            lo, hi = min(q, key=float), max(q, key=float)
            gain.append(f"{what} {lo}x" + (f" to {hi}x" if hi != lo else ""))
    t += ["", "Speedup: " + ", ".join(gain) + ".  "] if gain else [""]
    if vram:
        t.append("VRAM: " + ", ".join(f"{x} GiB (llama.cpp {y}) with a {c}k context" for c, (x, y) in sorted(vram.items())) + ".")
    return t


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
        new = [measure(d, model, not upd) for d in dirs]
        if not any(c for c, _ in new):
            continue
        cells, vram = {}, {}
        if upd:
            b, e = f"<!-- @model {mark} begin -->", f"<!-- @model {mark} end -->"
            i = s.index(b, s.index(BEGIN)) + len(b)
            j = s.index(e, i)
            cells, vram = parse(s[i:j].splitlines())
        for c, v in new:
            for dp, r in c.items():
                cells.setdefault(dp, {}).update(r)
            for k, q in v.items():  # an engine without a new measurement keeps its value
                vram[k] = tuple(n or o for n, o in zip(q, vram.get(k, (None, None))))
        vram = {k: v for k, v in vram.items() if None not in v}
        t = "\n".join(section(name, spec, cells, vram)) + "\n"
        if upd:
            s = s[:i] + "\n" + t + s[j:]
        print(t)
    if upd:
        open(upd, "w").write(s)
        print(f"updated {upd}")


if __name__ == "__main__":
    main()

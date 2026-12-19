#!/usr/bin/env python3
"""Launch trace tool (XTX_LAUNCH_TRACE, src/trace.rs; tools/trace_gate.sh; docs/TESTING.md "Refactor safety").

  trace_compare.py summarize TRACE OUT.json       write the summary (hashes, per-kernel counts of each segment and graph)
  trace_compare.py compare A B [--max-lines N]    A = reference, B = new. Each side is a raw trace (.txt) or a summary
                                                  (.json). With a summary the tool uses the full trace that the summary
                                                  names (field "full_trace", a local file under out/) when it exists and
                                                  has the same hash; else it compares hashes and per-kernel counts only.
  trace_compare.py show A                         print the summary of one trace

Model of a trace:
  - graph: the L / M / S lines between `C id` and `E id n`, in capture order (= node order of the linear graph)
  - run stream: the operations after the first segment label, in issue order; a replay `G id` is expanded to the nodes
    of graph id (this is the order of execution on the GPU). The operations before the first label (model load,
    weight upload) are the setup: only counted.
  - segment instance: the run stream from one `S label` line to the next. For each label the instances are grouped by
    content (variants). The most frequent variant is the steady state of the label (for example the graph replay of a
    decode step, not the first eager step). The focus labels are: decode step (A/B), q4 mtp2 round, prefill ub 2048 d0
    and d2k (the two prefill chunks of a 4096-token prompt).
  An operation is compared on: kind, kernel name, grid, block, dynamic LDS and the non-address argument values (the
  addresses are not in the trace). The hash of an operation list is md5 over its lines.
Verdict (compare): IDENTICAL when the graph contents, the steady-state instance of every label, the full run stream and
the kernel counts agree. The run stream hash also covers the number of rounds; that number changes when the numerics
change (other accepted drafts), so the tool says when only the stream differs.
Exit: 0 identical, 1 different, 2 bad input. Standard library only.
"""
import collections
import difflib
import hashlib
import json
import os
import re
import sys

SCHEMA = "xtx-launch-trace/1"
FOCUS = [r"^decode step( [AB])?$", r"^q4 mtp2 round$", r"^prefill ub 2048 d0$", r"^prefill ub 2048 d2k$"]


def h8(lines):
    return hashlib.md5("\n".join(lines).encode()).hexdigest()[:12]


def kname(op):
    p = op.split(" ")
    return p[1] if p[0] == "L" else f"[{p[0]} {p[1]}]"


def khash(ops):
    """per kernel: short hash of its launches in order (names the changed kernel when only a summary is stored)"""
    by = collections.defaultdict(list)
    for o in ops:
        if o[0] in "LMY": by[kname(o)].append(o)
    return {k: hashlib.md5("\n".join(v).encode()).hexdigest()[:6] for k, v in sorted(by.items())}


def parse_trace(path):
    """raw trace -> model dict"""
    graphs, order, ctx = {}, [], {}
    cap = None
    last_seg = "(setup)"
    setup = collections.Counter()
    stream = []  # (op, origin) origin = graph id or 0 (eager)
    started = False
    nlines = 0
    for ln in open(path, errors="replace"):
        ln = ln.rstrip("\n")
        if not ln or ln.startswith("#"):
            continue
        nlines += 1
        t = ln[0]
        if t == "C":
            cap = int(ln.split()[1]); graphs[cap] = []; order.append(cap); ctx[cap] = last_seg; continue
        if t == "E":
            p = ln.split()
            gid, n = int(p[1]), int(p[2])
            if cap != gid: raise ValueError(f"{path}: capture end {gid} without begin")
            got = sum(1 for o in graphs[gid] if o[0] in "LM")
            if got != n: raise ValueError(f"{path}: graph {gid}: {got} nodes recorded, end line says {n}")
            cap = None; continue
        if cap is not None:
            if t in "LMS": graphs[cap].append(ln)
            continue  # a host sync inside a capture is not possible; ignore defensively
        if t == "G":
            gid = int(ln.split()[1])
            if gid not in graphs: raise ValueError(f"{path}: replay of unknown graph {gid}")
            if started: stream.extend((o, gid) for o in graphs[gid])
            else:
                for o in graphs[gid]:
                    if o[0] == "S": started = True
                    if started: stream.append((o, gid))
                    else: setup[o.split(" ")[0]] += 1
            continue
        if t == "S": started = True; last_seg = ln[2:]
        if not started:
            setup[t] += 1; continue
        stream.append((ln, 0))
    if not nlines: raise ValueError(f"{path}: empty trace")
    return build_model(graphs, order, stream, setup, os.path.basename(path), ctx)


def build_model(graphs, order, stream, setup, name, ctx):
    m = {"schema": SCHEMA, "source": name, "setup": dict(setup)}
    ops = [o for o, _ in stream]
    m["run"] = {"n": len(ops), "hash": h8(ops),
                "kernels": dict(sorted(collections.Counter(kname(o) for o in ops if o[0] in "LMY").items()))}
    m["graphs"] = []
    for i, gid in enumerate(order):
        nodes = graphs[gid]
        labs = [o[2:] for o in nodes if o[0] == "S"]
        m["graphs"].append({"index": i, "id": gid, "label": " + ".join(labs) or f"(captured in: {ctx.get(gid, '?')})",
                            "n": sum(1 for o in nodes if o[0] in "LM"), "hash": h8(nodes), "ops": nodes})
    # segment instances
    inst = collections.OrderedDict()
    cur = None
    for o, g in stream:
        if o[0] == "S":
            cur = [o[2:], []]
            inst.setdefault(cur[0], []).append(cur[1])
            continue
        cur[1].append(o)
    labels = collections.OrderedDict()
    for lab, lst in inst.items():
        var = collections.OrderedDict()
        for ops_ in lst:
            k = h8(ops_)
            if k not in var: var[k] = {"hash": k, "count": 0, "n": len(ops_), "ops": ops_}
            var[k]["count"] += 1
        vs = list(var.values())
        steady = max(vs, key=lambda v: v["count"])  # first seen wins a tie (max keeps the first maximum)
        labels[lab] = {"instances": len(lst), "variants": [{k: v[k] for k in ("hash", "count", "n")} for v in vs],
                       "steady": steady["hash"], "ops": steady["ops"],
                       "kernels": dict(sorted(collections.Counter(kname(o) for o in steady["ops"] if o[0] in "LMY").items())),
                       "khash": khash(steady["ops"])}
    m["labels"] = labels
    return m


def write_summary(m, out, full_trace=None):
    """summary without the operation lists (small, readable git diffs: one line per kernel count table)"""
    s = json.loads(json.dumps(m))
    for g in s["graphs"]:
        ops = g.pop("ops")
        g["kernels"] = dict(sorted(collections.Counter(kname(o) for o in ops if o[0] in "LM").items()))
        g["khash"] = khash(ops)
    for v in s["labels"].values(): del v["ops"]
    if full_trace: s["full_trace"] = full_trace
    with open(out, "w") as f: f.write(dumps(s) + "\n")


def dumps(o, ind=0):
    """JSON with one line per flat object (count tables, variants, graphs): short and readable in a git diff"""
    flat = lambda x: not isinstance(x, (dict, list)) or (isinstance(x, dict) and all(not isinstance(v, (dict, list)) for v in x.values()))
    if isinstance(o, dict) and not all(flat(v) for v in o.values()) or isinstance(o, list) and not all(flat(v) for v in o):
        pad = " " * (ind + 1)
        if isinstance(o, dict):
            items = [f"{pad}{json.dumps(k)}: {dumps(v, ind + 1)}" for k, v in o.items()]
            return "{\n" + ",\n".join(items) + "\n" + " " * ind + "}"
        return "[\n" + ",\n".join(pad + dumps(v, ind + 1) for v in o) + "\n" + " " * ind + "]"
    if isinstance(o, dict) and len(o) > 1 and any(isinstance(v, dict) for v in o.values()):
        pad = " " * (ind + 1)
        return "{\n" + ",\n".join(f"{pad}{json.dumps(k)}: {json.dumps(v)}" for k, v in o.items()) + "\n" + " " * ind + "}"
    return json.dumps(o)


def load(path):
    if path.endswith(".json"):
        s = json.load(open(path))
        if s.get("schema") != SCHEMA: raise ValueError(f"{path}: schema {s.get('schema')} != {SCHEMA}")
        ft = s.get("full_trace")
        # a relative path is relative to the repository root (the parent of tools/)
        if ft and not os.path.isabs(ft): ft = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ft)
        if ft and os.path.exists(ft):
            m = parse_trace(ft)
            if m["run"]["hash"] == s["run"]["hash"] and [g["hash"] for g in m["graphs"]] == [g["hash"] for g in s["graphs"]]:
                m["source"] = f"{os.path.basename(path)} (operation lists from {s['full_trace']})"
                return m
            print(f"note: {ft} does not match {path}: counts only", file=sys.stderr)
        for g in s["graphs"]: g["ops"] = None
        for v in s["labels"].values(): v["ops"] = None
        s["source"] = f"{os.path.basename(path)} (summary only: hashes and counts)"
        return s
    return parse_trace(path)


def focus_labels(labels):
    out = []
    for pat in FOCUS:
        out += [l for l in labels if re.match(pat, l) and l not in out]
    return out


def show(m):
    print(f"trace {m['source']}: setup {sum(m['setup'].values())} operations, run stream {m['run']['n']} operations (hash {m['run']['hash']}), "
          f"{len(m['graphs'])} graphs, {len(m['labels'])} segment labels")
    print(f"  {'segment label':<28} {'inst':>5} {'var':>4} {'ops':>6}  steady hash")
    for lab, v in m["labels"].items():
        st = next(x for x in v["variants"] if x["hash"] == v["steady"])
        print(f"  {lab:<28} {v['instances']:>5} {len(v['variants']):>4} {st['n']:>6}  {v['steady']}{'   <- focus' if lab in focus_labels(m['labels']) else ''}")
    print(f"  {'graph (capture order)':<28} {'nodes':>6}  hash")
    for g in m["graphs"]:
        print(f"  #{g['index']:<3} {g['label'][:23]:<24} {g['n']:>6}  {g['hash']}")


# ------------------------------------------------------------------------------------------------ diff of two op lists
def fields(op):
    p = op.split(" ")
    if p[0] == "L": return {"kind": "L", "name": p[1], "grid": p[2], "block": p[3], "shm": p[4], "args": p[5] if len(p) > 5 else ""}
    return {"kind": p[0], "name": " ".join(p[:2]), "rest": " ".join(p[2:])}


def param_change(a, b):
    fa, fb = fields(a), fields(b)
    if fa["kind"] != fb["kind"] or fa["name"] != fb["name"]: return None
    if fa["kind"] != "L": return f"{fa['name']}: {fa['rest']} -> {fb['rest']}"
    ch = []
    for k in ("grid", "block", "shm"):
        if fa[k] != fb[k]: ch.append(f"{k} {fa[k]} -> {fb[k]}")
    if fa["args"] != fb["args"]:
        aa, ab = fa["args"].split(","), fb["args"].split(",")
        if len(aa) != len(ab): ch.append(f"argument count {len(aa)} -> {len(ab)}")
        else: ch.append("args " + ", ".join(f"#{i} {x} -> {y}" for i, (x, y) in enumerate(zip(aa, ab)) if x != y))
    return f"{fa['name']}: " + "; ".join(ch)


def diff_ops(a, b, maxl):
    """readable diff of two op lists; returns (lines, stats)"""
    out, st = [], collections.Counter()
    sm = difflib.SequenceMatcher(None, a, b, autojunk=False)
    added, removed = [], []
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal": continue
        if tag == "replace" and i2 - i1 == j2 - j1 and all(param_change(a[i], b[j1 + i - i1]) for i in range(i1, i2)):
            for i in range(i1, i2):
                st["changed"] += 1; out.append(f"    changed  @{i:<5} {param_change(a[i], b[j1 + i - i1])}")
            continue
        for i in range(i1, i2): removed.append((i, a[i]))
        for j in range(j1, j2): added.append((j, b[j]))
    # moved: the same operation removed in one place and added in another
    ra = collections.Counter(o for _, o in removed); aa = collections.Counter(o for _, o in added)
    mv = ra & aa
    for o, c in mv.items():
        st["moved"] += c; out.append(f"    moved    x{c} {o[:150]}")
    left = mv.copy()
    for i, o in removed:
        if left[o] > 0: left[o] -= 1; continue
        st["removed"] += 1; out.append(f"    removed  @{i:<5} {o[:150]}")
    left = mv.copy()
    for j, o in added:
        if left[o] > 0: left[o] -= 1; continue
        st["added"] += 1; out.append(f"    added    @{j:<5} {o[:150]}")
    if len(out) > maxl: out = out[:maxl] + [f"    ... {len(out) - maxl} more lines (--max-lines)"]
    return out, st


def kh_diff(x, y):
    """summary only: the kernels whose ordered launches differ (grid, block, LDS, arguments or order)"""
    ka = x.get("khash") or (khash(x["ops"]) if x.get("ops") else {})
    kb = y.get("khash") or (khash(y["ops"]) if y.get("ops") else {})
    ch = [k for k in sorted(set(ka) & set(kb)) if ka[k] != kb[k]]
    if ch: print("    kernels with changed launches (grid, block, LDS, arguments or order): " + ", ".join(ch[:30]) + (" ..." if len(ch) > 30 else ""))
    print("    (summary only: use the local full trace of the reference or --ref-tree for each changed operation)")


def gkern(g):
    if g.get("kernels") is not None: return g["kernels"]
    return collections.Counter(kname(o) for o in g["ops"] if o[0] in "LM")


def count_table(ca, cb, indent="    "):
    rows = []
    for k in sorted(set(ca) | set(cb)):
        x, y = ca.get(k, 0), cb.get(k, 0)
        if x != y: rows.append(f"{indent}{k:<44} {x:>7} -> {y:<7} ({y - x:+d})")
    return rows


def compare(a, b, maxl):
    diff = False
    print(f"reference: {a['source']}  run {a['run']['n']} ops (hash {a['run']['hash']}), {len(a['graphs'])} graphs")
    print(f"new:       {b['source']}  run {b['run']['n']} ops (hash {b['run']['hash']}), {len(b['graphs'])} graphs")
    # focus labels first, then the others
    la, lb = a["labels"], b["labels"]
    labs = focus_labels(list(la) + [l for l in lb if l not in la])
    labs += [l for l in list(la) + list(lb) if l not in labs]
    labs = list(dict.fromkeys(labs))
    print("\nsegments (steady-state instance):")
    for lab in labs:
        x, y = la.get(lab), lb.get(lab)
        tag = " (focus)" if lab in focus_labels([lab]) else ""
        if x is None or y is None:
            diff = True; print(f"  {lab}{tag}: only in {'new' if x is None else 'reference'}"); continue
        nx = next(v["n"] for v in x["variants"] if v["hash"] == x["steady"]); ny = next(v["n"] for v in y["variants"] if v["hash"] == y["steady"])
        same = x["steady"] == y["steady"]
        info = f"instances {x['instances']} -> {y['instances']}, variants {len(x['variants'])} -> {len(y['variants'])}"
        if same:
            print(f"  {lab}{tag}: identical ({nx} ops; {info})"); continue
        diff = True
        print(f"  {lab}{tag}: DIFFERENT ({nx} -> {ny} ops; {info})")
        rows = count_table(x["kernels"], y["kernels"])
        if rows: print("    launches per kernel:"); print("\n".join("  " + r for r in rows))
        if x.get("ops") is not None and y.get("ops") is not None:
            lines, st = diff_ops(x["ops"], y["ops"], maxl)
            print(f"    {st['added']} added, {st['removed']} removed, {st['moved']} moved, {st['changed']} changed parameters")
            print("\n".join(lines))
        else:
            kh_diff(x, y)
    print("\ngraphs (capture order):")
    ga, gb = a["graphs"], b["graphs"]
    if len(ga) != len(gb):
        diff = True; print(f"  number of captured graphs {len(ga)} -> {len(gb)}")
    for i in range(max(len(ga), len(gb))):
        x = ga[i] if i < len(ga) else None; y = gb[i] if i < len(gb) else None
        if x is None or y is None:
            diff = True; z = x or y; print(f"  #{i} {z['label']}: only in {'new' if x is None else 'reference'} ({z['n']} nodes)"); continue
        if x["hash"] == y["hash"]:
            print(f"  #{i} {x['label']}: identical ({x['n']} nodes)"); continue
        diff = True
        print(f"  #{i} {x['label']} -> {y['label']}: DIFFERENT ({x['n']} -> {y['n']} nodes)")
        rows = count_table(gkern(x), gkern(y))
        if rows: print("    nodes per kernel:"); print("\n".join("  " + r for r in rows))
        if x.get("ops") is not None and y.get("ops") is not None:
            lines, st = diff_ops(x["ops"], y["ops"], maxl)
            print(f"    {st['added']} added, {st['removed']} removed, {st['moved']} moved, {st['changed']} changed parameters")
            print("\n".join(lines))
        else:
            kh_diff(x, y)
    print("\nrun stream (all operations after the first segment label, graph replays expanded):")
    rows = count_table(a["run"]["kernels"], b["run"]["kernels"], "  ")
    if a["run"]["hash"] == b["run"]["hash"]:
        print(f"  identical ({a['run']['n']} ops)")
    else:
        diff = True
        only_rounds = all(la.get(l, {}).get("steady") == lb.get(l, {}).get("steady") for l in labs) and \
            [g["hash"] for g in ga] == [g["hash"] for g in gb]
        print(f"  DIFFERENT ({a['run']['n']} -> {b['run']['n']} ops)" + (
            ": the graphs and all steady-state segments are identical, so the difference is in the number or the order of the"
            " instances (for example other accepted drafts after a numerics change: run the identity gate)" if only_rounds else ""))
    if rows: print("  operations per kernel (count before -> after):"); print("\n".join(rows))
    print("\nTRACE " + ("DIFFERENT" if diff else "IDENTICAL"))
    return 1 if diff else 0


def main():
    a = sys.argv[1:]
    maxl = 60
    if "--max-lines" in a:
        i = a.index("--max-lines"); maxl = int(a[i + 1]); del a[i:i + 2]
    try:
        if len(a) >= 3 and a[0] == "summarize":
            m = parse_trace(a[1]); write_summary(m, a[2], a[3] if len(a) > 3 else None); show(m); return 0
        if len(a) == 2 and a[0] == "show":
            show(load(a[1])); return 0
        if len(a) == 3 and a[0] == "compare":
            return compare(load(a[1]), load(a[2]), maxl)
    except (ValueError, OSError, KeyError) as e:
        print(f"trace_compare: {e}", file=sys.stderr); return 2
    print(__doc__, file=sys.stderr); return 2


if __name__ == "__main__":
    sys.exit(main())

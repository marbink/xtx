#!/usr/bin/env python3
"""Launch trace tool (XTX_LAUNCH_TRACE, src/core/trace.rs; tools/trace_gate.sh; docs/TESTING.md "Refactor safety").

  trace_compare.py summarize TRACE OUT.json [FULL] [--run NAME] [--focus RE,..] [--mode full|graphs]
        write the summary (hashes, per-kernel counts of each segment and graph). FULL = the path of the local full trace
        that the summary names. With --run the summary is one entry of a multi-run reference (schema 2, key NAME): the
        other entries of OUT.json stay; a schema-1 OUT.json becomes entry "decode". --focus / --mode are stored in the
        entry (defaults: the table RUN_FOCUS / RUN_MODE below). Without --run: a schema-1 file (one run).
  trace_compare.py compare A B [--run NAME] [--graphs-only | --full] [--focus RE,..] [--max-lines N]
        A = reference, B = new. Each side is a raw trace (.txt) or a summary (.json). A schema-2 summary gives the entry of
        --run (default "decode"); a schema-1 summary is the run "decode". With a summary the tool uses the full trace that
        the entry names (field "full_trace", a local file under out/) when it exists and has the same hash; else it compares
        hashes and per-kernel counts only. --graphs-only (or "mode": "graphs" in the reference entry, or RUN_MODE of --run
        for a raw reference): see below. --full: the full comparison also for such a run.
  trace_compare.py show A [--run NAME]            print the summary of one trace (all entries of a schema-2 file without --run)
  trace_compare.py runs FILE                      list the entries of a reference file and its size

Model of a trace:
  - graph: the L / M / S lines between `C id` and `E id n`, in capture order (= node order of the linear graph)
  - run stream: the operations after the first segment label, in issue order; a replay `G id` is expanded to the nodes
    of graph id (this is the order of execution on the GPU). The operations before the first label (model load,
    weight upload) are the setup: only counted.
  - segment instance: the run stream from one `S label` line to the next. For each label the instances are grouped by
    content (variants). The most frequent variant is the steady state of the label (for example the graph replay of a
    decode step, not the first eager step). The focus labels of each run (RUN_FOCUS) are listed first.
  - request: the run stream from one `R n slot` line (start of a server request, src/models/qwen4/serve.rs) to the next. For each
    request the tool counts the segment instances per label (decode steps, MTP rounds, prefill chunks). R lines are not
    operations: they are not in any hash, so a trace without them (an older build) has the same hashes.
  An operation is compared on: kind, kernel name, grid, block, dynamic LDS and the non-address argument values (the
  addresses are not in the trace). The hash of an operation list is md5 over its lines.
Verdict (compare, full mode): IDENTICAL when the graph contents, the steady-state instance of every label, the full run
stream, the per-request segment counts and the kernel counts agree. The run stream hash also covers the number of rounds;
that number changes when the numerics change (other accepted drafts), so the tool says when only the stream differs.
Graphs-only mode (for runs where host timing can change the number of steps, for example a server): the verdict uses
only the captured graphs (as a multiset: another capture order is information) and the per-request segment counts (when
both traces have request lines). The segments and the run stream are printed as information.
Exit: 0 identical, 1 different, 2 bad input. Standard library only.
"""
import collections
import difflib
import hashlib
import json
import os
import re
import sys

SCHEMA = "xtx-launch-trace/1"     # one run (an entry of a schema-2 file has the same fields)
SCHEMA2 = "xtx-launch-trace/2"    # {"schema", "runs": {name: entry}}
FOCUS = [r"^decode step( [AB])?$", r"^q4 mtp2 round$", r"^prefill ub 2048 d0$", r"^prefill ub 2048 d2k$"]
# focus labels of each trace run of tools/trace_gate.sh (default: FOCUS)
RUN_FOCUS = {
    "decode": FOCUS,
    "decode-pleoff": FOCUS,
    "batch": [r"^batch step( [AB])?$", r"^decode step( [AB])?$", r"^prefill ub \d+ d0$"],
    "batch-sampled": [r"^batch step( [AB])?$", r"^decode step( [AB])?$", r"^prefill ub \d+ d0$"],
    "ngram": [r"^q4 mtp\d round$", r"^decode step( [AB])?$", r"^prefill ub \d+ d0$"],
    "server-off1": [r"^decode step( [AB])?$", r"^batch step( [AB])?$", r"^prefill ub \d+ d0$"],
    "server-on1": [r"^q4 mtp\d round$", r"^decode step( [AB])?$", r"^batch step( [AB])?$", r"^prefill ub \d+ d0$"],
    # the runs of the dense profiles (tools/profiles/<model>.sh)
    "dense-decode": [r"^decode step$", r"^prefill ub \d+ d0$", r"^prefill ub \d+ d2k$"],
    "dense-gen": [r"^decode step$", r"^prefill ub \d+ d0$"],
}
# compare mode of each run (the reference entry stores it; --graphs-only forces "graphs")
RUN_MODE = {"server-off1": "graphs", "server-on1": "graphs", "server-off3": "graphs", "server-on3": "graphs"}
SIZE_LIMIT = 195000               # bytes; the privacy hook refuses files above 200 KB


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
    reqs = []  # (request number, slot, index in the run stream)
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
        if t == "R":
            if cap is None:
                p = ln.split()
                reqs.append((int(p[1]), int(p[2]) if len(p) > 2 else 0, len(stream)))
            continue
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
    return build_model(graphs, order, stream, setup, os.path.basename(path), ctx, reqs)


def request_counts(stream, reqs):
    """per request: segment instances per label (sorted dict) and the operation count"""
    out = []
    for i, (num, slot, start) in enumerate(reqs):
        end = reqs[i + 1][2] if i + 1 < len(reqs) else len(stream)
        c = collections.Counter(o[2:] for o, _ in stream[start:end] if o[0] == "S")
        out.append({"req": num, "slot": slot, "ops": sum(1 for o, _ in stream[start:end] if o[0] != "S"),
                    "segs": ", ".join(f"{k}: {v}" for k, v in sorted(c.items()))})
    return out


def build_model(graphs, order, stream, setup, name, ctx, reqs=()):
    m = {"schema": SCHEMA, "source": name, "setup": dict(setup)}
    if reqs: m["requests"] = request_counts(stream, list(reqs))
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


def summary_of(m, full_trace=None, focus=None, mode=None):
    """summary dict of a parsed trace, without the operation lists (one line per kernel count table in the file). A graph
    with the same content as an earlier graph stores only "same_as" (its index) instead of the count tables."""
    s = json.loads(json.dumps(m))
    first = {}
    for g in s["graphs"]:
        ops = g.pop("ops")
        if g["hash"] in first:
            g["same_as"] = first[g["hash"]]; continue
        first[g["hash"]] = g["index"]
        g["kernels"] = dict(sorted(collections.Counter(kname(o) for o in ops if o[0] in "LM").items()))
        g["khash"] = khash(ops)
    for v in s["labels"].values(): del v["ops"]
    if full_trace: s["full_trace"] = full_trace
    if focus: s["focus"] = focus
    if mode and mode != "full": s["mode"] = mode
    return s


def compact(e, level):
    """make an entry smaller: level 1 drops the per-kernel launch hashes (khash), level 2 also the per-kernel count
    tables of the graphs and segments (the hashes, node counts and per-request counts stay)"""
    for g in e.get("graphs", []):
        g.pop("khash", None)
        if level >= 2: g.pop("kernels", None)
    for v in e.get("labels", {}).values():
        v.pop("khash", None)
        if level >= 2: v.pop("kernels", None)
    e["compact"] = level


def write_summary(m, out, full_trace=None):
    """schema-1 summary file (one run)"""
    with open(out, "w") as f: f.write(dumps(summary_of(m, full_trace)) + "\n")


def read_runs(path):
    """the entries of a reference file: {name: entry}; a schema-1 file is the entry "decode" """
    if not os.path.exists(path): return {}
    s = json.load(open(path))
    if s.get("schema") == SCHEMA2: return s["runs"]
    if s.get("schema") == SCHEMA: return {"decode": s}
    raise ValueError(f"{path}: schema {s.get('schema')} is not {SCHEMA} or {SCHEMA2}")


def write_runs(path, runs):
    """write a schema-2 file; when it is larger than SIZE_LIMIT, compact the largest entries other than "decode" first"""
    def text(): return dumps({"schema": SCHEMA2, "runs": runs}) + "\n"
    t = text()
    for level in (1, 2):
        for name in sorted((n for n in runs if n != "decode"), key=lambda n: -len(dumps(runs[n]))):
            if len(t.encode()) <= SIZE_LIMIT: break
            if runs[name].get("compact", 0) < level:
                compact(runs[name], level); t = text()
                print(f"note: {path} entry {name} compacted to level {level} (file size limit {SIZE_LIMIT} bytes)", file=sys.stderr)
    if len(t.encode()) > SIZE_LIMIT: print(f"warning: {path} has {len(t.encode())} bytes (> {SIZE_LIMIT})", file=sys.stderr)
    with open(path, "w") as f: f.write(t)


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


def load(path, run="decode"):
    if path.endswith(".json"):
        runs = read_runs(path)
        if not runs: raise ValueError(f"{path}: no such file")
        if run not in runs: raise ValueError(f"{path}: no entry for run '{run}' (entries: {', '.join(runs)})")
        s = runs[run]
        ft = s.get("full_trace")
        # a relative path is relative to the repository root (the parent of tools/)
        if ft and not os.path.isabs(ft): ft = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ft)
        if ft and os.path.exists(ft):
            m = parse_trace(ft)
            if m["run"]["hash"] == s["run"]["hash"] and [g["hash"] for g in m["graphs"]] == [g["hash"] for g in s["graphs"]]:
                m["source"] = f"{os.path.basename(path)}[{run}] (operation lists from {s['full_trace']})"
                for k in ("focus", "mode"):
                    if k in s: m[k] = s[k]
                return m
            print(f"note: {ft} does not match {path}[{run}]: counts only", file=sys.stderr)
        for g in s["graphs"]:
            g["ops"] = None
            if "same_as" in g:
                src = s["graphs"][g["same_as"]]
                for k in ("kernels", "khash"):
                    if k in src: g[k] = src[k]
        for v in s["labels"].values(): v["ops"] = None
        s["source"] = f"{os.path.basename(path)}[{run}] (summary only: hashes and counts)"
        return s
    return parse_trace(path)


def focus_labels(labels, focus=None):
    out = []
    for pat in focus or FOCUS:
        out += [l for l in labels if re.match(pat, l) and l not in out]
    return out


def show(m, focus=None):
    focus = focus or m.get("focus")
    print(f"trace {m['source']}: setup {sum(m['setup'].values())} operations, run stream {m['run']['n']} operations (hash {m['run']['hash']}), "
          f"{len(m['graphs'])} graphs, {len(m['labels'])} segment labels")
    print(f"  {'segment label':<28} {'inst':>5} {'var':>4} {'ops':>6}  steady hash")
    for lab, v in m["labels"].items():
        st = next(x for x in v["variants"] if x["hash"] == v["steady"])
        print(f"  {lab:<28} {v['instances']:>5} {len(v['variants']):>4} {st['n']:>6}  {v['steady']}{'   <- focus' if lab in focus_labels(m['labels'], focus) else ''}")
    print(f"  {'graph (capture order)':<28} {'nodes':>6}  hash")
    for g in m["graphs"]:
        print(f"  #{g['index']:<3} {g['label'][:23]:<24} {g['n']:>6}  {g['hash']}" + (f"  (= #{g['same_as']})" if "same_as" in g else ""))
    if m.get("requests"):
        print(f"  requests: {len(m['requests'])} (segment instances per label of each request)")
        for r in m["requests"][:200]:
            print(f"    request {r['req']:<4} slot {r['slot']}  {r['ops']:>6} ops  {r['segs']}")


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
    if g.get("ops") is None: return None  # compact summary: no count table
    return collections.Counter(kname(o) for o in g["ops"] if o[0] in "LM")


def count_table(ca, cb, indent="    "):
    if ca is None or cb is None: return [f"{indent}(compact summary: no per-kernel counts)"]
    rows = []
    for k in sorted(set(ca) | set(cb)):
        x, y = ca.get(k, 0), cb.get(k, 0)
        if x != y: rows.append(f"{indent}{k:<44} {x:>7} -> {y:<7} ({y - x:+d})")
    return rows


def op_diff(x, y, maxl):
    """per-operation diff when both sides have the operation lists, else the names of the changed kernels"""
    if x.get("ops") is not None and y.get("ops") is not None:
        lines, st = diff_ops(x["ops"], y["ops"], maxl)
        print(f"    {st['added']} added, {st['removed']} removed, {st['moved']} moved, {st['changed']} changed parameters")
        print("\n".join(lines))
    else:
        kh_diff(x, y)


def cmp_segments(a, b, maxl, focus, info_only):
    """steady-state instance of every label; returns True when a label differs"""
    diff = False
    la, lb = a["labels"], b["labels"]
    labs = focus_labels(list(la) + [l for l in lb if l not in la], focus)
    labs += [l for l in list(la) + list(lb) if l not in labs]
    labs = list(dict.fromkeys(labs))
    print("\nsegments (steady-state instance)" + (" [information only: graphs-only mode]" if info_only else "") + ":")
    for lab in labs:
        x, y = la.get(lab), lb.get(lab)
        tag = " (focus)" if lab in focus_labels([lab], focus) else ""
        if x is None or y is None:
            diff = True; print(f"  {lab}{tag}: only in {'new' if x is None else 'reference'}"); continue
        nx = next(v["n"] for v in x["variants"] if v["hash"] == x["steady"]); ny = next(v["n"] for v in y["variants"] if v["hash"] == y["steady"])
        info = f"instances {x['instances']} -> {y['instances']}, variants {len(x['variants'])} -> {len(y['variants'])}"
        if x["steady"] == y["steady"]:
            print(f"  {lab}{tag}: identical ({nx} ops; {info})"); continue
        diff = True
        print(f"  {lab}{tag}: DIFFERENT ({nx} -> {ny} ops; {info})")
        if x.get("kernels") is not None and y.get("kernels") is not None:
            rows = count_table(x["kernels"], y["kernels"])
            if rows: print("    launches per kernel:"); print("\n".join("  " + r for r in rows))
        op_diff(x, y, maxl)
    return diff, labs


def cmp_graphs_ordered(ga, gb, maxl):
    diff = False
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
        op_diff(x, y, maxl)
    return diff


def cmp_graphs_multiset(ga, gb, maxl):
    """graphs-only mode: the graphs as a multiset of contents (the capture order is information)"""
    ca = collections.Counter(g["hash"] for g in ga); cb = collections.Counter(g["hash"] for g in gb)
    if [g["hash"] for g in ga] == [g["hash"] for g in gb]:
        print(f"  all {len(ga)} graphs identical, same capture order"); return False
    if ca == cb:
        print(f"  all {len(ga)} graphs identical as a set; the capture order differs (information: lazy captures follow the requests)")
        return False
    ra = [g for g in ga if ca[g["hash"]] > cb.get(g["hash"], 0)]
    rb = [g for g in gb if cb[g["hash"]] > ca.get(g["hash"], 0)]
    print(f"  graphs {len(ga)} -> {len(gb)}; {len(ra)} only in the reference, {len(rb)} only in the new trace")
    if len(ra) == len(rb):  # pair them in capture order for a readable diff
        for x, y in zip(ra, rb):
            print(f"  ref #{x['index']} {x['label']} -> new #{y['index']} {y['label']}: DIFFERENT ({x['n']} -> {y['n']} nodes)")
            rows = count_table(gkern(x), gkern(y))
            if rows: print("    nodes per kernel:"); print("\n".join("  " + r for r in rows))
            op_diff(x, y, maxl)
    else:
        for g in ra: print(f"  only in reference: #{g['index']} {g['label']} ({g['n']} nodes, hash {g['hash']})")
        for g in rb: print(f"  only in new:       #{g['index']} {g['label']} ({g['n']} nodes, hash {g['hash']})")
    return True


def cmp_requests(a, b, maxl):
    """per-request segment counts; returns (compared, differs)"""
    ra, rb = a.get("requests"), b.get("requests")
    if not ra and not rb: return False, False
    if not ra or not rb:
        print(f"\nrequests: only the {'new' if not ra else 'reference'} trace has request lines (R): not compared (an older build?)")
        return False, False
    print(f"\nrequests (segment instances per label of each request): {len(ra)} -> {len(rb)}")
    bad = 0
    if len(ra) != len(rb): print(f"  number of requests {len(ra)} -> {len(rb)}"); bad += 1
    for x, y in zip(ra, rb):
        if x["segs"] != y["segs"] or x["slot"] != y["slot"]:
            bad += 1
            if bad <= maxl: print(f"  request {x['req']} (slot {x['slot']} -> {y['slot']}): DIFFERENT\n    ref: {x['segs']}\n    new: {y['segs']}")
        elif x["ops"] != y["ops"]:
            print(f"  request {x['req']}: same segment counts, operations {x['ops']} -> {y['ops']} (information)")
    if not bad: print(f"  identical segment counts in all {len(ra)} requests")
    return True, bad > 0


def compare(a, b, maxl, focus=None, mode=None):
    """mode: "full" or "graphs" (None: the mode of the reference entry, else full)"""
    focus = focus or a.get("focus") or b.get("focus")
    graphs_only = (mode or a.get("mode") or "full") == "graphs"
    diff = False
    print(f"reference: {a['source']}  run {a['run']['n']} ops (hash {a['run']['hash']}), {len(a['graphs'])} graphs")
    print(f"new:       {b['source']}  run {b['run']['n']} ops (hash {b['run']['hash']}), {len(b['graphs'])} graphs")
    if graphs_only: print("mode: graphs only (the verdict uses the graphs and the per-request segment counts)")
    seg_diff, labs = cmp_segments(a, b, maxl, focus, graphs_only)
    if not graphs_only: diff |= seg_diff
    print("\ngraphs (capture order):")
    ga, gb = a["graphs"], b["graphs"]
    diff |= cmp_graphs_multiset(ga, gb, maxl) if graphs_only else cmp_graphs_ordered(ga, gb, maxl)
    _, rq_diff = cmp_requests(a, b, maxl)
    diff |= rq_diff
    la, lb = a["labels"], b["labels"]
    print("\nrun stream (all operations after the first segment label, graph replays expanded)" + (" [information only]" if graphs_only else "") + ":")
    rows = count_table(a["run"]["kernels"], b["run"]["kernels"], "  ")
    if a["run"]["hash"] == b["run"]["hash"]:
        print(f"  identical ({a['run']['n']} ops)")
    else:
        if not graphs_only: diff = True
        only_rounds = all(la.get(l, {}).get("steady") == lb.get(l, {}).get("steady") for l in labs) and \
            [g["hash"] for g in ga] == [g["hash"] for g in gb]
        print(f"  DIFFERENT ({a['run']['n']} -> {b['run']['n']} ops)" + (
            ": the graphs and all steady-state segments are identical, so the difference is in the number or the order of the"
            " instances (for example other accepted drafts after a numerics change: run the identity gate)" if only_rounds else ""))
    if rows: print("  operations per kernel (count before -> after):"); print("\n".join(rows))
    print("\nTRACE " + ("DIFFERENT" if diff else "IDENTICAL") + (" (graphs-only mode)" if graphs_only else ""))
    return 1 if diff else 0


def main():
    a = sys.argv[1:]
    def take(flag, default=None, has_value=True):
        if flag not in a: return default
        i = a.index(flag)
        if not has_value: del a[i]; return True
        v = a[i + 1]; del a[i:i + 2]; return v
    try:
        maxl = int(take("--max-lines", "60"))
        run = take("--run")
        focus = take("--focus")
        focus = focus.split(",") if focus else None
        mode = take("--mode")
        graphs_only = take("--graphs-only", False, False)
        full = take("--full", False, False)
        if len(a) >= 3 and a[0] == "summarize":
            m = parse_trace(a[1])
            full = a[3] if len(a) > 3 else None
            if run is None:
                write_summary(m, a[2], full); show(m); return 0
            runs = read_runs(a[2])
            runs[run] = summary_of(m, full, focus or RUN_FOCUS.get(run), mode or RUN_MODE.get(run, "full"))
            write_runs(a[2], runs)
            show(m, focus or RUN_FOCUS.get(run)); return 0
        if len(a) == 2 and a[0] == "show":
            if a[1].endswith(".json") and run is None:
                for name in read_runs(a[1]):
                    print(f"== run {name}"); show(load(a[1], name))
                return 0
            show(load(a[1], run or "decode"), focus); return 0
        if len(a) == 2 and a[0] == "runs":
            for name, e in read_runs(a[1]).items():
                print(f"  {name:<16} {len(dumps(e)):>7} bytes, {len(e['graphs'])} graphs, {len(e['labels'])} labels, "
                      f"{len(e.get('requests', []))} requests, mode {e.get('mode', 'full')}, compact {e.get('compact', 0)}")
            print(f"  file: {os.path.getsize(a[1])} bytes (limit {SIZE_LIMIT})"); return 0
        if len(a) == 3 and a[0] == "compare":
            r = run or "decode"
            cmode = "full" if full else "graphs" if graphs_only else None
            if cmode is None and run and not a[1].endswith(".json"): cmode = RUN_MODE.get(run)  # raw reference: the mode of the run
            return compare(load(a[1], r), load(a[2], r), maxl, focus or (RUN_FOCUS.get(run) if run else None), cmode)
    except (ValueError, OSError, KeyError, IndexError) as e:
        print(f"trace_compare: {e}", file=sys.stderr); return 2
    print(__doc__, file=sys.stderr); return 2


if __name__ == "__main__":
    sys.exit(main())

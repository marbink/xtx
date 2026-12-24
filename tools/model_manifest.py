#!/usr/bin/env python3
"""Model manifests (manifests/<name>.manifest): what belongs to one model, for tools/model_remove_check.sh and
tools/model_lint.sh. No GPU, no container.

  model_manifest.py show NAME                 print the parsed manifest and the files and marker lines it selects
  model_manifest.py strip NAME [--root DIR]   delete everything of the model in DIR (default: the repository): the paths,
                                              the marker lines and blocks, the `lines` patterns. Changes files: use it in
                                              a temporary worktree only (model_remove_check.sh does).
  model_manifest.py scan NAME [--root DIR]    list the references to the model names in the tracked files of DIR:
                                              FAIL = in code, WARN = in a source comment, INFO = in docs (*.md),
                                              data files and tools/model_lint.allow entries. Exit 1 when a FAIL line
                                              is found.
  model_manifest.py refs NAME --root DIR     after strip: the model files (*.md) of the manifest paths may not be named
                                              by a remaining tracked file of DIR (a link to a deleted file). Exit 1 if one is.
  model_manifest.py envdoc                    for each manifest with `docfile`: every XTX_* variable that only the code of
                                              the model reads (string literals in the .rs files of its src/ paths, and in
                                              no other src file) must be named in the docfile. Exit 1 on a violation.
  model_manifest.py lint [--list]             the model-name check of model_lint.sh: for each manifest with `lint strict`,
                                              a line of a shared file that names the model must carry its marker (family
                                              files) or be in tools/model_lint.allow; core and generic kernel files may not
                                              carry markers. Exit 1 on a violation.

Manifest lines ("#" starts a comment; the first word is the key):
  model NAME          the model name (the file name without .manifest)
  arch A              the GGUF architecture of its registry entry
  names REGEX         Python regex of the model names (used by scan and lint, on code lines)
  lint strict|none    strict: model_lint enforces the marker rule for the names
  path P              a file or directory (ends with /) of the model, relative to the repository root
  marker NAME         lines that end with "@model NAME" (Markdown: "<!-- @model NAME -->") (with the /// doc comments and #[...] attributes right above
                      them) and blocks "@model NAME begin" ... "@model NAME end" in shared files
  lines FILE REGEX    lines of a shared file that belong to the model (for files without a comment syntax at the line end)
  registry FILE TEXT  the registry line (must be a marker line or a `lines` match; checked by `show`)
  docfile P           the model file (docs/models/<name>.md): its environment variables are checked by envdoc (list
                      it also as a path, so that the removal deletes it)
  doc TEXT            a documentation section to update by hand when the model goes (not changed by strip)
  shared TEXT         a shared part that the model uses and that stays (information)
"""
import os
import re
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_EXT = (".rs", ".hip", ".h", ".py", ".sh", ".list", ".toml")
# shared files of a model family: model lines are allowed there with the marker
FAMILY = ("src/models/mod.rs", "src/models/dense/", "kernels/models/dense/common/", "src/testsuite/mod.rs")
# core and generic kernels: no model line, no marker (only allow-list entries)
CORE = ("src/core/", "kernels/core/", "kernels/lib/", "src/main.rs", "src/testsuite/")


def parse(name, root=ROOT):
    path = os.path.join(root, "manifests", name + ".manifest")
    if not os.path.exists(path):
        sys.exit(f"no manifest {path}")
    m = {"model": name, "arch": "", "names": None, "lint": "none", "path": [], "marker": [], "lines": [], "registry": [],
         "doc": [], "shared": [], "docfile": []}
    for raw in open(path, encoding="utf-8"):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        key, _, val = line.partition(" ")
        val = val.strip()
        if key in ("model", "arch", "lint"):
            m[key] = val
        elif key == "names":
            m["names"] = val
        elif key in ("path", "marker", "doc", "shared", "docfile"):
            m[key].append(val)
        elif key in ("lines", "registry"):
            f, _, rest = val.partition(" ")
            m[key].append((f, rest.strip()))
        else:
            sys.exit(f"{path}: unknown key {key}")
    if m["model"] != name:
        sys.exit(f"{path}: model {m['model']} != file name {name}")
    return m


def manifests(root=ROOT):
    d = os.path.join(root, "manifests")
    return sorted(f[:-9] for f in os.listdir(d) if f.endswith(".manifest")) if os.path.isdir(d) else []


def tracked(root):
    out = subprocess.run(["git", "-C", root, "ls-files", "--cached", "--others", "--exclude-standard"], capture_output=True, text=True, check=True).stdout.split("\n")
    return [f for f in out if f and os.path.isfile(os.path.join(root, f))]


def in_paths(f, paths):
    return any(f == p or (p.endswith("/") and f.startswith(p)) for p in paths)


def marker_re(n):
    return re.compile(r"@model\s+" + re.escape(n) + r"(\s+(begin|end))?\s*(-->)?\s*$")


def owned_lines(lines, m):
    """indices of the lines that belong to the model (marker lines, blocks)"""
    own = set()
    for n in m["marker"]:
        mr = marker_re(n)
        start = None
        for i, l in enumerate(lines):
            g = mr.search(l.rstrip("\n"))
            if not g:
                continue
            if g.group(2) == "begin":
                start = i
            elif g.group(2) == "end":
                if start is None:
                    raise SystemExit(f"@model {n} end without begin (line {i + 1})")
                own.update(range(start, i + 1))
                start = None
            elif start is None:
                own.add(i)
                # the doc comments and attributes right above a marker line belong to it (Rust)
                j = i - 1
                while j >= 0 and lines[j].lstrip().startswith(("///", "#[")) and j not in own:
                    own.add(j)
                    j -= 1
        if start is not None:
            raise SystemExit(f"@model {n} begin without end (line {start + 1})")
    return own


def file_lines(m, rel, lines):
    own = owned_lines(lines, m)
    for f, rx in m["lines"]:
        if f == rel:
            r = re.compile(rx)
            own.update(i for i, l in enumerate(lines) if r.search(l))
    return own


def read(p):
    with open(p, encoding="utf-8", errors="surrogateescape") as fh:
        return fh.readlines()


def strip(m, root):
    gone = []
    for p in m["path"]:
        a = os.path.join(root, p)
        if os.path.isdir(a):
            subprocess.run(["rm", "-rf", a], check=True)
            gone.append(p)
        elif os.path.exists(a):
            os.remove(a)
            gone.append(p)
        else:
            print(f"  note: path {p} does not exist")
    changed = []
    for f in tracked(root):
        if in_paths(f, m["path"]) or f.startswith("manifests/") or not f.endswith(SRC_EXT + (".md", ".json")):
            continue
        lines = read(os.path.join(root, f))
        own = file_lines(m, f, lines)
        if own:
            with open(os.path.join(root, f), "w", encoding="utf-8", errors="surrogateescape") as fh:
                fh.writelines(l for i, l in enumerate(lines) if i not in own)
            changed.append((f, len(own)))
    mf = os.path.join(root, "manifests", m["model"] + ".manifest")
    if os.path.exists(mf):
        os.remove(mf)
    return gone, changed


def code_part(f, line):
    """the code of a line without its comment (None: the whole line is a comment)"""
    s = line.strip()
    if f.endswith((".rs", ".hip", ".h")):
        if s.startswith(("//", "*", "/*")):
            return None
        i = line.find("//")
        return line if i < 0 else line[:i]
    if f.endswith((".py", ".sh", ".list", ".toml")):
        if s.startswith("#"):
            return None
        i = line.find(" #")
        return line if i < 0 else line[:i]
    return line


def scan(m, root):
    rx = re.compile(m["names"])
    allow = allow_entries(root)
    fail, warn, info = [], [], []
    for f in tracked(root):
        if f.startswith("manifests/"):
            continue
        try:
            lines = read(os.path.join(root, f))
        except (UnicodeDecodeError, IsADirectoryError):
            continue
        src = f.endswith(SRC_EXT)
        for i, l in enumerate(lines):
            if not rx.search(l):
                continue
            row = f"{f}:{i + 1}: {l.strip()[:160]}"
            if not src:
                info.append(row)
                continue
            c = code_part(f, l)
            if c is not None and rx.search(c) and any(af == f and at in l for af, at in allow):
                info.append(row + "  (allow-listed)")
            else:
                (fail if c is not None and rx.search(c) else warn).append(row)
    return fail, warn, info


def allow_entries(root):
    p = os.path.join(root, "tools", "model_lint.allow")
    out = []
    if os.path.exists(p):
        for l in open(p, encoding="utf-8"):
            if l.lstrip().startswith("#") or ":" not in l:
                continue
            l = re.sub(r"\s+#.*$", "", l.rstrip("\n"))
            f, _, t = l.partition(":")
            out.append((f, t))
    return out


def lint(root, listing):
    allow = allow_entries(root)
    viol = []
    files = [f for f in tracked(root) if (f.startswith(("src/", "kernels/"))) and f.endswith((".rs", ".hip", ".h"))
             and not f.endswith("unicode_data.rs")]
    for name in manifests(root):
        m = parse(name, root)
        if m["lint"] != "strict":
            continue
        rx = re.compile(m["names"])
        ok = 0
        others = [parse(o, root) for o in manifests(root) if o != name]
        for f in files:
            if in_paths(f, m["path"]) or any(in_paths(f, o["path"]) for o in others):
                continue
            family = f.startswith(FAMILY)
            if not family and not f.startswith(CORE):
                continue
            lines = read(os.path.join(root, f))
            own = file_lines(m, f, lines)
            for i, l in enumerate(lines):
                if i in own:
                    # allowed in a core file: the declaration of a generic module file that only this model uses now (a path of it)
                    d = re.match(r"\s*(?:pub(?:\([a-z]+\))? )?mod (\w+);", l)
                    if d and os.path.join(os.path.dirname(f), d.group(1) + ".rs") in m["path"]:
                        continue
                    if not family:
                        viol.append(f"{f}:{i + 1}: @model {name} marker in a core / generic file: {l.strip()[:120]}")
                    else:
                        ok += 1
                    continue
                c = code_part(f, l)
                if c is None or not rx.search(c):
                    continue
                if any(af == f and at in l for af, at in allow):
                    continue
                viol.append(f"{f}:{i + 1}: names {name} without the marker: {l.strip()[:120]}")
        if listing:
            print(f"model {name}: {ok} marker lines in family files")
    return viol


def refs(m, root):
    """remaining references to the deleted model files (*.md paths of the manifest)"""
    docs = [p for p in m["path"] if p.endswith(".md")]
    out = []
    for f in tracked(root):
        try:
            lines = read(os.path.join(root, f))
        except (UnicodeDecodeError, IsADirectoryError):
            continue
        for i, l in enumerate(lines):
            for p in docs:
                # the path, or the path relative to docs/ (links inside docs/)
                if p in l or (p.startswith("docs/") and p[5:] in l):
                    out.append(f"{f}:{i + 1}: {l.strip()[:160]}")
    return out


ENV_RX = re.compile(r'"(XTX_[A-Z0-9_]+)')


def envdoc(root):
    viol = []
    rs = [f for f in tracked(root) if f.startswith("src/") and f.endswith(".rs")]
    for name in manifests(root):
        m = parse(name, root)
        if not m["docfile"]:
            continue
        code = [p for p in m["path"] if p.startswith("src/")]
        own, other = set(), set()
        for f in rs:
            names = set(ENV_RX.findall("".join(read(os.path.join(root, f)))))
            (own if in_paths(f, code) else other).update(names)
        text = "".join(open(os.path.join(root, d), encoding="utf-8").read() for d in m["docfile"] if os.path.exists(os.path.join(root, d)))
        for d in m["docfile"]:
            if not os.path.exists(os.path.join(root, d)):
                viol.append(f"{name}: docfile {d} does not exist")
        for v in sorted(own - other):
            if f"`{v}`" not in text:
                viol.append(f"{name}: {v} (read only by the model code) is not documented in {', '.join(m['docfile'])}")
        print(f"model {name}: {len(own - other)} model-specific XTX_* variables, {len([v for v in own - other if f'`{v}`' in text])} documented")
    return viol


def main():
    a = sys.argv[1:]
    if not a or a[0] in ("-h", "--help"):
        print(__doc__)
        return 0
    root = ROOT
    if "--root" in a:
        root = os.path.abspath(a[a.index("--root") + 1])
    cmd = a[0]
    if cmd == "envdoc":
        v = envdoc(root)
        for x in v:
            print("  " + x)
        print(f"model variables: {len(v)} undocumented")
        return 1 if v else 0
    if cmd == "lint":
        v = lint(root, "--list" in a)
        for x in v:
            print("  " + x)
        print(f"model names: {len(v)} violation(s) ({', '.join(n for n in manifests(root) if parse(n, root)['lint'] == 'strict')} strict)")
        return 1 if v else 0
    if len(a) < 2:
        sys.exit("usage: model_manifest.py show|strip|scan NAME [--root DIR]")
    # the manifest of the repository of this tool (strip deletes the copy in DIR; scan runs after strip)
    m = parse(a[1], ROOT if cmd in ("strip", "scan", "refs") else root)
    if cmd == "show":
        for k in ("model", "arch", "names", "lint"):
            print(f"{k:9}{m[k]}")
        for p in m["path"]:
            n = sum(1 for f in tracked(root) if in_paths(f, [p]))
            print(f"path     {p}  ({n} tracked files)")
        tot = 0
        for f in tracked(root):
            if in_paths(f, m["path"]) or not f.endswith(SRC_EXT + (".md", ".json")):
                continue
            own = file_lines(m, f, read(os.path.join(root, f)))
            if own:
                print(f"lines    {f}: {len(own)}")
                tot += len(own)
        print(f"         {tot} lines in shared files")
        for f, t in m["registry"]:
            lines = read(os.path.join(root, f))
            own = file_lines(m, f, lines)
            hit = [i for i, l in enumerate(lines) if t in l]
            st = "ok" if hit and all(i in own for i in hit) else "NOT MARKED"
            print(f"registry {f}: {t}  {st}")
            if st != "ok":
                return 1
        for k in ("doc", "shared"):
            for x in m[k]:
                print(f"{k:9}{x}")
        return 0
    if cmd == "strip":
        gone, changed = strip(m, root)
        for p in gone:
            print(f"deleted  {p}")
        for f, n in changed:
            print(f"stripped {f}: {n} lines")
        return 0
    if cmd == "refs":
        r = refs(m, root)
        for x in r:
            print(f"FAIL {x}")
        print(f"links to the deleted model files of {m['model']}: {len(r)}")
        return 1 if r else 0
    if cmd == "scan":
        fail, warn, info = scan(m, root)
        for tag, rows in (("FAIL", fail), ("WARN", warn), ("INFO", info)):
            for r in rows:
                print(f"{tag} {r}")
        print(f"references to {m['model']}: {len(fail)} in code (FAIL), {len(warn)} in source comments (WARN), {len(info)} in docs and data (INFO)")
        return 1 if fail else 0
    sys.exit(f"unknown command {cmd}")


if __name__ == "__main__":
    sys.exit(main())

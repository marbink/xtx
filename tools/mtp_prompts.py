#!/usr/bin/env python3
"""Helper of the MTP regression suite (tools/mtp_gate.sh, tools/mtp_server_check.sh). Host Python 3, standard library only.

Suite format: tools/mtp_prompts/prompts.jsonl, one JSON object per line:
  id     unique name (letters, digits, '_')
  cat    category: gate, prose, chat, code, structured, tools, math, multilingual, translation, copy, summary,
         repetitive, multiturn
  and exactly one of:
  file      an identity-gate prompt file (tools/m4_prompts, tools/q6_prompts). `xtx generate --auto-chat` renders it by
            its name (*.chat.txt: one chat turn, *.nothink.txt: chat turn with reasoning off, else raw text), exactly as
            tools/ident_gate.sh does.
  raw       raw text; the model continues it (no chat template).
  messages  an OpenAI chat request body (messages, optional tools and chat_template_kwargs). It is rendered with the full
            Qwen4 chat template by `xtx chat4` (the same renderer as the server).
A content string can contain {{doc:SEED:WORDS}}: synth_doc(SEED, WORDS) replaces it (a deterministic synthetic text).
The long-context prompts are built from the same synthetic text (synth_doc(LONG_SEED, ...)).

Subcommands (paths are host paths):
  paras OUT                                write OUT/paras.json, the paragraphs of the long synthetic text
  cases SUITE OUT [--long 4096,34816,130000] [--windows 4,4,3] [--steps 512,1024,1024] [--corpus 131584]
                  [--cats a,b]             write OUT/chat4_cases.json (input of `xtx chat4 --cases`) and OUT/index.json;
                                           the long prompts need OUT/paras.ids (`xtx tokenize --cases OUT/paras.json`)
  materialize SUITE OUT WREL               read OUT/chat4.out, write OUT/p/NNN_<id>.<ext>, OUT/short.list, OUT/long.list
                                           (container paths /w/WREL/p/..) and OUT/corpus.ids
  parse-gen LOG [--ids]                    per-prompt records of an `xtx generate` log as JSON
  tfprep LOG OUT N                         spec-tf token files from a check log: prompt ids + plain greedy ids, and
                                           OUT/manifest.json (prompt length per file); needs N + 9 plain ids per prompt
"""
import hashlib
import json
import os
import random
import re
import shutil
import sys

LONG_SEED = 100
LONG_QUESTION = ("Summarise the last three entries of the chronicle above in one paragraph, then name the three people "
                 "who appear most often in the whole text.")

# ------------------------------------------------------------------------------------------- synthetic documents
_FIRST = ["Ada", "Bruno", "Clara", "Dmitri", "Elena", "Farid", "Greta", "Hugo", "Ines", "Jonas", "Keiko", "Lorenz", "Mira",
          "Nils", "Odile", "Pavel", "Quinn", "Rosa", "Sven", "Tamsin", "Ugo", "Vera", "Wim", "Xenia", "Yusuf", "Zora"]
_LAST = ["Albrecht", "Brandt", "Castell", "Dunmore", "Eberle", "Falk", "Gorski", "Hallam", "Ivers", "Jansen", "Kessler",
         "Lindqvist", "Moreau", "Novak", "Orsini", "Petrov", "Quast", "Rinaldi", "Sato", "Thorne", "Ullmann", "Varga"]
_TOWN = ["Brennholt", "Calvara", "Dunmere", "Eskby", "Fallowmoor", "Greywater", "Halden", "Istrova", "Kelmscar",
         "Lornach", "Marrow Bay", "Northwick", "Oldenfurt", "Pellcross", "Quarry End", "Ravensholm"]
_TRADE = ["miller", "cooper", "ferryman", "schoolteacher", "clockmaker", "weaver", "surveyor", "baker", "glassblower",
          "harbour pilot", "bookbinder", "blacksmith", "apothecary", "shepherd", "printer", "stonemason"]
_GOOD = ["barley", "salt", "wool", "lamp oil", "rye flour", "dried fish", "copper wire", "linen", "slate", "honey",
         "candles", "iron nails", "apples", "peat", "cheese", "tar"]
_MONTH = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November",
          "December"]
_SEASON = ["spring", "summer", "autumn", "winter"]
_EVENT = [
    "opened a workshop next to the old {place}",
    "was elected to the town council after a close vote",
    "repaired the {place} after the storm of the previous week",
    "travelled to {town2} to buy {good} for the winter",
    "found a box of old letters behind a wall of the {place}",
    "argued with the council about the price of {good}",
    "taught the children of the {place} to read the river charts",
    "built a new bridge over the mill stream with six helpers",
    "lost a cart of {good} when the ice on the lake broke",
    "won the yearly contest of the {trade}s with a perfect piece",
    "wrote down the rules of the market in a green ledger",
    "rescued two fishermen when their boat hit the rocks near {town2}",
    "started a reading circle that met every Thursday at the {place}",
    "planted a row of lime trees along the road to {town2}",
    "measured the depth of the harbour and drew a new map",
    "left for {town2} and did not return for three years",
]
_CONSEQ = [
    "The people of {town} talked about it for weeks",
    "Prices at the market rose for the rest of the {season}",
    "Many families came from {town2} to see it",
    "The council recorded the matter in its minutes",
    "Nobody remembered a similar case in living memory",
    "The decision was changed again a year later",
    "It was the first time that a {trade} had done such a thing",
    "Some called it foolish, others called it brave",
]
_PLACE = ["chapel", "mill", "harbour wall", "market hall", "school", "lighthouse", "granary", "toll house", "bathhouse",
          "printing shop", "ferry landing", "watch tower"]
_SAY = ["We will need more {good} before the {season} ends", "The road to {town2} is closed again", "I counted {n} crates this morning",
        "Nobody has seen the ferryman since Tuesday", "The council meets at the {place} tonight", "Write it in the ledger, please",
        "The river is higher than last year", "My father knew the old {trade} of {town2}"]


def _fill(r, s, town):
    return s.format(place=r.choice(_PLACE), town=town, town2=r.choice([t for t in _TOWN if t != town]), good=r.choice(_GOOD),
                    trade=r.choice(_TRADE), season=r.choice(_SEASON), n=r.randint(3, 400))


def _person(r):
    return f"{r.choice(_FIRST)} {r.choice(_LAST)}"


def _paragraph(r, year):
    town = r.choice(_TOWN)
    k = r.random()
    if k < 0.45:  # chronicle entry
        p = _person(r)
        s = [f"In the {r.choice(_SEASON)} of {year}, {p}, a {r.choice(_TRADE)} from {town}, {_fill(r, r.choice(_EVENT), town)}.",
             _fill(r, r.choice(_CONSEQ), town) + "."]
        if r.random() < 0.6:
            s.append(f"{p.split()[0]} later said that the work at the {r.choice(_PLACE)} had been the hardest task of that year.")
        return " ".join(s)
    if k < 0.65:  # dialogue
        a, b = _person(r), _person(r)
        return (f"\"{_fill(r, r.choice(_SAY), town)},\" said {a} at the {r.choice(_PLACE)} of {town}. "
                f"\"{_fill(r, r.choice(_SAY), town)},\" {b} replied. \"Then we must tell the council before {r.choice(_MONTH)}.\"")
    if k < 0.80:  # ledger
        rows = [f"{r.randint(2, 90)} sacks of {g} at {r.randint(1, 40)}.{r.randint(0, 99):02d} coins"
                for g in r.sample(_GOOD, r.randint(3, 6))]
        return f"Ledger of {town}, {r.choice(_MONTH)} {year}: " + "; ".join(rows) + ". Checked by " + _person(r) + "."
    if k < 0.90:  # station log
        return " ".join(f"Pump station {r.randint(1, 12)} at {town}: pressure {r.uniform(1, 6):.1f} bar, flow "
                        f"{r.randint(20, 400)} l/s, status {r.choice(['normal', 'normal', 'maintenance', 'alarm cleared'])}."
                        for _ in range(r.randint(2, 4)))
    # weather note
    return (f"Weather at {town} in {r.choice(_MONTH)} {year}: {r.choice(['rain', 'fog', 'snow', 'clear skies', 'strong wind'])} "
            f"for {r.randint(2, 20)} days, the river at {r.uniform(0.5, 4.5):.2f} m, {r.randint(0, 30)} ships in the harbour.")


def synth_paras(seed, words):
    """paragraphs of a deterministic synthetic chronicle with at least `words` words"""
    r = random.Random(seed)
    out, n, year = [], 0, 1820 + seed % 50
    while n < words:
        if r.random() < 0.08:
            year += 1
            p = f"Entry {len(out) + 1}. The year {year}."
        else:
            p = _paragraph(r, year)
        out.append(p)
        n += len(p.split())
    return out


def synth_doc(seed, words):
    return "\n\n".join(synth_paras(seed, words))


def expand(s):
    return re.sub(r"\{\{doc:(\d+):(\d+)\}\}", lambda m: synth_doc(int(m.group(1)), int(m.group(2))), s)


def expand_body(e):
    """the OpenAI request body of a suite entry with messages (placeholders expanded, id/cat removed)"""
    b = json.loads(json.dumps({k: v for k, v in e.items() if k not in ("id", "cat")}))
    for m in b["messages"]:
        if isinstance(m.get("content"), str):
            m["content"] = expand(m["content"])
    return b


def load_suite(path):
    out = []
    with open(path, encoding="utf-8") as f:
        for ln, line in enumerate(f, 1):
            if not line.strip():
                continue
            e = json.loads(line)
            kinds = [k for k in ("file", "raw", "messages") if k in e]
            if len(kinds) != 1 or not re.fullmatch(r"[A-Za-z0-9_]+", e.get("id", "")) or "cat" not in e:
                sys.exit(f"{path}:{ln}: need id, cat and exactly one of file/raw/messages")
            e["kind"] = kinds[0]
            out.append(e)
    ids = [e["id"] for e in out]
    if len(ids) != len(set(ids)):
        sys.exit(f"{path}: duplicate ids")
    return out


# ------------------------------------------------------------------------------------------- render steps
LONG_WORDS = 125000
WARMUP = "tools/m4_prompts/c01_sky.nothink.txt"


def cmd_paras(out):
    os.makedirs(out, exist_ok=True)
    json.dump(synth_paras(LONG_SEED, LONG_WORDS), open(f"{out}/paras.json", "w"))


def _ilist(s):
    return [int(x) for x in s.split(",") if x]


def cmd_cases(suite, out, args):
    opt = {"--long": "", "--windows": "4,4,3", "--steps": "512,1024,1024", "--corpus": "131584", "--cats": ""}
    i = 0
    while i < len(args):
        opt[args[i]] = args[i + 1]
        i += 2
    ents = load_suite(suite)
    cats = [c for c in opt["--cats"].split(",") if c]
    if cats:
        ents = [e for e in ents if e["cat"] in cats]
    cases, index = [], []
    # warmup prompt first in every list (graph capture and first-use costs; dropped by the parsers)
    index.append({"id": "_warmup", "cat": "_warmup", "kind": "file", "src": WARMUP})
    for e in ents:
        rec = {"id": e["id"], "cat": e["cat"], "kind": e["kind"]}
        if e["kind"] == "file":
            rec["src"] = e["file"]
        elif e["kind"] == "messages":
            rec["case"] = len(cases)
            cases.append(expand_body(e))
        index.append(rec)
    longs = _ilist(opt["--long"])
    if longs or opt["--corpus"] != "0":
        pids = [len(json.loads(l)) for l in open(f"{out}/paras.ids") if l.startswith("[")]
        paras = json.load(open(f"{out}/paras.json"))
        assert len(pids) == len(paras), "paras.ids does not match paras.json"
        sep = 1  # "\n\n" between paragraphs: about one token

        def cut(target):  # paragraphs whose token sum (+ separators) is at most target
            n, k = 0, 0
            while k < len(paras) and n + pids[k] + sep <= target:
                n += pids[k] + sep
                k += 1
            if k == len(paras):
                sys.exit(f"long text too short for {target} tokens (raise LONG_WORDS)")
            return "\n\n".join(paras[:k])
        wins, steps = _ilist(opt["--windows"]), _ilist(opt["--steps"])
        overhead = 80  # template + question tokens, measured with chat4 (about 70)
        for t, d in enumerate(longs):
            k, s = wins[min(t, len(wins) - 1)], steps[min(t, len(steps) - 1)]
            for w in range(k):
                target = d - (k - 1 - w) * s
                rec = {"id": f"long{d}_w{w}", "cat": f"long{d}", "kind": "messages", "long": True, "target": target, "case": len(cases)}
                cases.append({"messages": [{"role": "user", "content": cut(target - overhead) + "\n\n" + LONG_QUESTION}],
                              "chat_template_kwargs": {"enable_thinking": False}})
                index.append(rec)
        if opt["--corpus"] != "0":
            index.append({"id": "_corpus", "cat": "_corpus", "kind": "messages", "corpus": True, "case": len(cases)})
            cases.append({"messages": [{"role": "user", "content": cut(int(opt["--corpus"]))}], "chat_template_kwargs": {"enable_thinking": False}})
    json.dump(cases, open(f"{out}/chat4_cases.json", "w"), ensure_ascii=False)
    json.dump(index, open(f"{out}/index.json", "w"), indent=1)


def cmd_materialize(suite, out, wrel):
    index = json.load(open(f"{out}/index.json"))
    ents = {e["id"]: e for e in load_suite(suite)}
    rendered = [json.loads(l) for l in open(f"{out}/chat4.out") if l.startswith("{")]
    shutil.rmtree(f"{out}/p", ignore_errors=True)
    os.makedirs(f"{out}/p")
    short, long_ = [], []
    for n, rec in enumerate(index):
        name = f"{n:03d}_{rec['id']}"
        if rec["kind"] == "file":
            src = rec["src"]
            ext = ".chat.txt" if src.endswith(".chat.txt") else ".nothink.txt" if src.endswith(".nothink.txt") else ".txt"
            shutil.copyfile(src, f"{out}/p/{name}{ext}")
        elif rec["kind"] == "raw":
            ext = ".raw.txt"
            open(f"{out}/p/{name}{ext}", "w", encoding="utf-8").write(ents[rec["id"]]["raw"])
        else:
            r = rendered[rec["case"]]
            if "error" in r:
                sys.exit(f"chat4 failed on {rec['id']}: {r['error']}")
            rec["prompt_tokens"] = len(r["prompt_tokens"])
            if rec.get("corpus"):
                open(f"{out}/corpus.ids", "w").write(" ".join(map(str, r["prompt_tokens"])) + "\n")
                continue
            ext = ".raw.txt"  # rendered chat text: raw for generate (special tokens are parsed)
            open(f"{out}/p/{name}{ext}", "w", encoding="utf-8").write(r["prompt"])
        rec["file"] = f"p/{name}{ext}"
        if rec["id"] == "_warmup":
            short.append(rec["file"])
            long_.append(rec["file"])
        elif rec.get("long"):
            long_.append(rec["file"])
        else:
            short.append(rec["file"])
    for fn, lst in (("short.list", short), ("long.list", long_)):
        open(f"{out}/{fn}", "w").write(",".join(f"/w/{wrel}/{x}" for x in lst) + "\n")
    json.dump(index, open(f"{out}/index.json", "w"), indent=1)
    h = hashlib.md5()
    for x in short + long_:
        h.update(open(f"{out}/{x}", "rb").read())
    print(f"rendered {len(short) - 1} short and {max(len(long_) - 1, 0)} long prompts, md5 {h.hexdigest()[:12]}")


# ------------------------------------------------------------------------------------------- log parsing
_ID_RE = re.compile(r"/p/\d+_([A-Za-z0-9_]+?)\.")


def pid_of(path):
    m = _ID_RE.search(path)
    return m.group(1) if m else os.path.basename(path).split(".")[0]


def _ids(line):
    return [int(x) for x in line.split(":", 1)[1].split()]


def parse_gen(path, keep_ids=False):
    """records of an `xtx generate` log, in order (the warmup prompt included, id '_warmup')"""
    recs, cur, plain = [], None, None
    for line in open(path, encoding="utf-8", errors="replace"):
        line = line.rstrip("\n")
        if line.startswith("plain ids:"):
            plain = _ids(line)  # printed before the '=== prompt' line of the same prompt
        elif line.startswith("=== prompt "):
            m = re.match(r"=== prompt (.*): (\d+) tokens", line)
            cur = {"path": m.group(1), "id": pid_of(m.group(1)), "ntok": int(m.group(2))}
            if plain is not None:
                cur["plain_ids"] = plain
                plain = None
            recs.append(cur)
        elif cur is None:
            continue
        elif line.startswith("prompt ids:"):
            ids = _ids(line)
            cur["prompt_md5"] = hashlib.md5(" ".join(map(str, ids)).encode()).hexdigest()[:12]
            if keep_ids:
                cur["prompt_ids"] = ids
        elif line.startswith("verify logits rows vs decode steps:"):
            m = re.search(r"(\d+) compared, (\d+) differing", line)
            cur["verify"] = [int(m.group(1)), int(m.group(2))]
        elif line.startswith("MTP: "):
            m = re.match(r"MTP: (\d+) rounds, drafted (\d+), accepted (\d+)", line)
            cur.update(rounds=int(m.group(1)), drafted=int(m.group(2)), accepted=int(m.group(3)))
        elif line.startswith("n-gram: "):
            m = re.match(r"n-gram: (\d+) of (\d+) rounds", line)
            cur["ng_rounds"] = int(m.group(1))
        elif line.startswith("generated ids:"):
            g = _ids(line)
            cur["gen_md5"] = hashlib.md5(" ".join(map(str, g)).encode()).hexdigest()[:12]
            cur["gen_ids"] = g
        elif line.startswith("decode: "):
            m = re.match(r"decode: (\d+) tokens after the first in ([\d.]+) s", line)
            cur["dec_tokens"], cur["dec_s"] = int(m.group(1)), float(m.group(2))
        elif line.startswith("prefill: "):
            m = re.match(r"prefill: (\d+) tokens in ([\d.]+) s", line)
            cur["prefill_s"] = float(m.group(2))
    if not keep_ids:
        for r in recs:
            if "gen_ids" in r:
                r["gen_len"] = len(r["gen_ids"])
    return recs


def cmd_tfprep(log, out, n):
    os.makedirs(out, exist_ok=True)
    man = []
    for r in parse_gen(log, keep_ids=True):
        if r["id"] == "_warmup":
            continue
        pl = r.get("plain_ids")
        if not pl or len(pl) < n + 9:
            sys.exit(f"{log}: prompt {r['id']}: {len(pl or [])} plain ids, {n + 9} needed (the check run needs --n >= N + 9)")
        fn = f"{len(man):03d}_{r['id']}.ids"
        open(f"{out}/{fn}", "w").write(" ".join(map(str, r["prompt_ids"] + pl)) + "\n")
        man.append({"id": r["id"], "file": fn, "prompt_len": len(r["prompt_ids"]), "text_len": len(pl), "prompt_md5": r["prompt_md5"]})
    json.dump({"source": log, "source_md5": hashlib.md5(open(log, "rb").read()).hexdigest()[:12], "n": n, "items": man},
              open(f"{out}/manifest.json", "w"), indent=1)
    print(f"{len(man)} token files in {out}")


def main():
    a = sys.argv[1:]
    if not a or a[0] in ("-h", "--help"):
        print(__doc__)
        return
    c = a[0]
    if c == "paras":
        cmd_paras(a[1])
    elif c == "cases":
        cmd_cases(a[1], a[2], a[3:])
    elif c == "materialize":
        cmd_materialize(a[1], a[2], a[3])
    elif c == "parse-gen":
        json.dump(parse_gen(a[1], "--ids" in a), sys.stdout, indent=1)
    elif c == "tfprep":
        cmd_tfprep(a[1], a[2], int(a[3]))
    else:
        sys.exit(f"unknown subcommand {c}")


if __name__ == "__main__":
    main()

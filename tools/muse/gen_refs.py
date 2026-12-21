#!/usr/bin/env python3
"""Teacher-forced logits and greedy references of Muse-Glimmer-1.5-30B (GGUF arch `muse-glimmer`) from the reference
llama.cpp build ($LLAMA_BIN). Default: on the CPU (tools/llama_ref.sh passes no GPU device to its container; this script
removes NGL; the model needs about 13 GB of host RAM). LLAMA_REF_GPU=1: on the GPU with full offload (NGL=99, about 14
GB of VRAM; only when nothing else uses the GPU: never at the same time as xtx).

  tools/muse/gen_refs.py ids    out/muse_ref/kl/ids.txt: BOS + the tokens of the fixed text of tools/dense_gen_lib.py, made by
                          the xtx tokenizer (`xtx tokenize --add-bos`, checked against llama.cpp upstream in stage 1). Run it
                          where ./target/release/xtx runs (the dev container, no GPU needed). Writes the file only when it
                          is not there (the GPU run and the reference must use the same ids).
                          Also out/muse_ref/greedy_prompts.json: the prompts of the greedy reference (the chat prompt of
                          out/muse_ref/chat_ids.txt when it is there, and the raw prompts of tools/dense_gen_lib.py with
                          BOS), written once.
  tools/muse/gen_refs.py greedy [--n 64]   the greedy reference: llama_ref.sh gen (the prompt in ubatches of 512, then N greedy
                          tokens) per prompt of greedy_prompts.json -> tools/ref/muse/greedy_ref.json (the format of
                          tools/ref/llama32/greedy_ref.json: prompt ids, greedy ids, the top-1 / top-2 gap of every step).
                          Run on the host, as kl.
  tools/muse/gen_refs.py tiny   a small first run: the first 3 KL ids (llama_ref.sh run) -> out/muse_ref/tiny/
  tools/muse/gen_refs.py kl     the reference: llama_ref.sh run (one token per decode, n_ctx 512, f16 KV) over the ids; writes
                          out/muse_ref/kl/logits.f32 (the last 64 positions, 64 x 202048 f32, about 52 MB; local, not in
                          git) and tools/ref/muse/kl_ref.json (per position the top-1 id and the top-5 (id, logit), the
                          mean next-token NLL). Run on the host from the repository root (needs out/llama_ref_probe).
Environment: MUSE_MODEL = the container path of the GGUF (default below), XTX = the xtx binary (default ./target/release/xtx).
Regenerate only on purpose (a new reference build or model file)."""
import json
import math
import os
import shutil
import struct
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dense_gen_lib import KL_TEXT, RAW  # noqa: E402  (the same fixed text and raw prompts as the other dense models)

MODEL = os.environ.get("MUSE_MODEL", "/models/unsloth/Muse-Glimmer-1.5-30B-GGUF/Muse-Glimmer-1.5-30B-UD-IQ3_XXS.gguf")
V = 202048
BOS = 200000
LAST = 64
DIR = "out/muse_ref/kl"


def xtx_tok(path):
    xtx = os.environ.get("XTX", "./target/release/xtx")
    r = subprocess.run([xtx, "tokenize", MODEL, "--file", path, "--add-bos"], capture_output=True, text=True)
    if r.returncode != 0:
        sys.exit("xtx tokenize failed: " + r.stderr[-1500:])
    ids = [int(x) for x in r.stdout.split()]
    assert ids and ids[0] == BOS, ids[:3]
    return ids


def ref_env():
    """the environment of tools/llama_ref.sh: CPU (no NGL) unless LLAMA_REF_GPU=1 (NGL=99, full offload)"""
    env = dict(os.environ, XTX_MODEL=MODEL)
    env.pop("NGL", None)
    if os.environ.get("LLAMA_REF_GPU") == "1":
        env["NGL"] = "99"
    return env


def where():
    return "GPU (NGL 99)" if os.environ.get("LLAMA_REF_GPU") == "1" else "CPU"


def tiny_cmd():
    ids = [int(x) for x in open(f"{DIR}/ids.txt").read().split()][:3]
    tmp = "out/muse_ref/tiny"
    shutil.rmtree(tmp, ignore_errors=True)
    r = subprocess.run(["tools/llama_ref.sh", "run", tmp, "-", *map(str, ids)], capture_output=True, text=True, env=ref_env())
    print(r.stdout[-2000:], r.stderr[-3000:])
    if r.returncode != 0:
        sys.exit(f"llama_ref.sh run failed ({r.returncode})")
    for i in range(3):
        b = open(f"{tmp}/t{i}/logits.f32", "rb").read()
        assert len(b) == 4 * V, (i, len(b))
        row = struct.unpack(f"{V}f", b)
        assert all(math.isfinite(x) for x in row), f"token {i}: a logit is not finite"
    print(f"tiny: {len(ids)} tokens, logits finite")


def ids_cmd():
    path = f"{DIR}/ids.txt"
    os.makedirs(DIR, exist_ok=True)
    if os.path.exists(path):
        print(f"{path} exists: kept ({len(open(path).read().split())} ids)")
    else:
        txt = "out/muse_ref/kl_text.txt"
        open(txt, "w").write(KL_TEXT)
        ids = xtx_tok(txt)
        assert len(ids) <= 512, len(ids)
        open(path, "w").write(" ".join(map(str, ids)) + "\n")
        print(f"wrote {path}: {len(ids)} ids")
    gp = "out/muse_ref/greedy_prompts.json"
    if os.path.exists(gp) or not os.path.exists("out/muse_ref/chat_ids.txt"):
        return
    prompts = [{"name": "chat0", "prompt_ids": [int(x) for x in open("out/muse_ref/chat_ids.txt").read().split()]}]
    for k, t in enumerate(RAW):
        open("out/muse_ref/raw.txt", "w").write(t)
        prompts.append({"name": f"raw{k}", "prompt_ids": xtx_tok("out/muse_ref/raw.txt")})
    json.dump({"prompts": prompts}, open(gp, "w"))
    print(f"wrote {gp}: {[(p['name'], len(p['prompt_ids'])) for p in prompts]}")


def greedy_cmd():
    import re
    n = int(sys.argv[sys.argv.index("--n") + 1]) if "--n" in sys.argv else 64
    env = ref_env()
    res = []
    for p in json.load(open("out/muse_ref/greedy_prompts.json"))["prompts"]:
        r = subprocess.run(["tools/llama_ref.sh", "gen", str(n), *map(str, p["prompt_ids"])], capture_output=True, text=True, env=env)
        open(f"out/muse_ref/greedy_{p['name']}.log", "w").write(r.stdout + r.stderr)
        if r.returncode != 0:
            sys.exit(f"llama_ref.sh gen failed ({r.returncode}) for {p['name']}: " + r.stderr[-1500:])
        steps = []
        for l in r.stdout.splitlines():
            m = re.match(r"step (\d+): top1 (\d+) \(([-\d.]+), p ([\d.]+)\) top2 (\d+) \(([-\d.]+), p [\d.]+\) gap ([-\d.]+)", l)
            if m:
                steps.append({"top1": int(m.group(2)), "gap": float(m.group(7))})
        gen = [int(x) for x in re.search(r"generated ids:(.*)", r.stdout).group(1).split()]
        assert len(gen) == len(steps), (p["name"], len(gen), len(steps))
        res.append({"name": p["name"], "prompt_ids": p["prompt_ids"], "ids": gen, "min_gap": min(s["gap"] for s in steps),
                    "gaps": [round(s["gap"], 3) for s in steps]})
        print(f"{p['name']}: {len(gen)} tokens, min gap {res[-1]['min_gap']:.3f}")
    os.makedirs("tools/ref/muse", exist_ok=True)
    with open("tools/ref/muse/greedy_ref.json", "w") as fh:
        json.dump({"generator": f"tools/muse/gen_refs.py (tools/llama_ref.sh gen: reference llama.cpp build, {where()}, f16 KV, flash attention)",
                   "n": n, "prompts": res}, fh, indent=0)
        fh.write("\n")


def kl_cmd():
    ids = [int(x) for x in open(f"{DIR}/ids.txt").read().split()]
    assert len(ids) <= 512, len(ids)
    env = ref_env()
    tmp = "out/muse_ref/kl_run"
    shutil.rmtree(tmp, ignore_errors=True)
    r = subprocess.run(["tools/llama_ref.sh", "run", tmp, "-", *map(str, ids)], capture_output=True, text=True, env=env)
    open("out/muse_ref/kl_run.log", "w").write(r.stdout + r.stderr)
    if r.returncode != 0:
        sys.exit(f"llama_ref.sh run failed ({r.returncode}): " + r.stderr[-1500:])
    first = len(ids) - LAST
    rows = []
    with open(f"{DIR}/logits.f32", "wb") as fh:
        for i in range(first, len(ids)):
            b = open(f"{tmp}/t{i}/logits.f32", "rb").read()
            assert len(b) == 4 * V, (i, len(b))
            fh.write(b)
            rows.append(struct.unpack(f"{V}f", b))
    shutil.rmtree(tmp, ignore_errors=True)
    top1, top5, nll = [], [], []
    for k, row in enumerate(rows):
        assert all(math.isfinite(x) for x in row), f"position {first + k}: a logit is not finite"
        order = sorted(range(V), key=lambda j: -row[j])[:5]
        top1.append(order[0])
        top5.append([[j, round(row[j], 4)] for j in order])
        if first + k + 1 < len(ids):
            mx = row[order[0]]
            lz = mx + math.log(sum(math.exp(x - mx) for x in row))
            nll.append(lz - row[ids[first + k + 1]])
    os.makedirs("tools/ref/muse", exist_ok=True)
    with open("tools/ref/muse/kl_ref.json", "w") as fh:
        json.dump({"generator": f"tools/muse/gen_refs.py (tools/llama_ref.sh run: reference llama.cpp build, {where()}, f16 KV, one token per decode)",
                   "ids": ids, "positions": LAST, "nll": sum(nll) / len(nll), "top1": top1, "top5": top5}, fh, indent=0)
        fh.write("\n")
    print(f"kl: {len(ids)} ids, last {LAST} positions, NLL {sum(nll) / len(nll):.4f}")


if __name__ == "__main__":
    {"ids": ids_cmd, "tiny": tiny_cmd, "kl": kl_cmd, "greedy": greedy_cmd}.get(sys.argv[1] if len(sys.argv) > 1 else "", lambda: sys.exit(__doc__))()

#!/usr/bin/env python3
"""Teacher-forced logits reference of Muse-Glimmer-1.5-30B (GGUF arch `muse-glimmer`) from the reference llama.cpp build
($LLAMA_BIN) on the CPU: tools/llama_ref.sh passes no GPU device to its container (and this script removes NGL), so no
VRAM is used. The model needs about 13 GB of host RAM: run it on a quiet host only (docs/REFACTOR_PLAN.md 11.2).

  gen_muse_refs.py ids    out/muse_ref/kl/ids.txt: BOS + the tokens of the fixed text of tools/gen_dense_refs.py, made by
                          the xtx tokenizer (`xtx tokenize --add-bos`, checked against llama.cpp upstream in stage 1). Run it
                          where ./target/release/xtx runs (the dev container, no GPU needed). Writes the file only when it
                          is not there (the GPU run and the reference must use the same ids).
  gen_muse_refs.py kl     the reference: llama_ref.sh run (one token per decode, n_ctx 512, f16 KV) over the ids; writes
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

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gen_dense_refs import KL_TEXT  # noqa: E402  (the same fixed text as the Llama reference)

MODEL = os.environ.get("MUSE_MODEL", "/models/unsloth/Muse-Glimmer-1.5-30B-GGUF/Muse-Glimmer-1.5-30B-UD-IQ3_XXS.gguf")
V = 202048
BOS = 200000
LAST = 64
DIR = "out/muse_ref/kl"


def ids_cmd():
    path = f"{DIR}/ids.txt"
    if os.path.exists(path):
        print(f"{path} exists: kept ({len(open(path).read().split())} ids)")
        return
    os.makedirs(DIR, exist_ok=True)
    txt = "out/muse_ref/kl_text.txt"
    open(txt, "w").write(KL_TEXT)
    xtx = os.environ.get("XTX", "./target/release/xtx")
    r = subprocess.run([xtx, "tokenize", MODEL, "--file", txt, "--add-bos"], capture_output=True, text=True)
    if r.returncode != 0:
        sys.exit("xtx tokenize failed: " + r.stderr[-1500:])
    ids = [int(x) for x in r.stdout.split()]
    assert ids and ids[0] == BOS and len(ids) <= 512, (len(ids), ids[:3])
    open(path, "w").write(" ".join(map(str, ids)) + "\n")
    print(f"wrote {path}: {len(ids)} ids")


def kl_cmd():
    ids = [int(x) for x in open(f"{DIR}/ids.txt").read().split()]
    assert len(ids) <= 512, len(ids)
    env = dict(os.environ, XTX_MODEL=MODEL)
    env.pop("NGL", None)  # never the GPU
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
        json.dump({"generator": "tools/gen_muse_refs.py (tools/llama_ref.sh run: reference llama.cpp build, CPU, f16 KV, one token per decode)",
                   "ids": ids, "positions": LAST, "nll": sum(nll) / len(nll), "top1": top1, "top5": top5}, fh, indent=0)
        fh.write("\n")
    print(f"kl: {len(ids)} ids, last {LAST} positions, NLL {sum(nll) / len(nll):.4f}")


if __name__ == "__main__":
    {"ids": ids_cmd, "kl": kl_cmd}.get(sys.argv[1] if len(sys.argv) > 1 else "", lambda: sys.exit(__doc__))()

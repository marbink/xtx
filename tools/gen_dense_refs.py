#!/usr/bin/env python3
"""Greedy-text and logits references of the dense validation model (Llama-3.2-1B-Instruct Q8_0, GGUF arch `llama`) from the
reference llama.cpp build ($LLAMA_BIN) on the CPU: tools/llama_ref.sh passes no GPU device to its container (and this script
sets no NGL), so no VRAM is used.

  tools/ref/llama32/greedy_ref.json  per prompt: prompt ids (chat prompts from tests/ref/llama32_chat_cases.json, raw prompts
                                     tokenized by the reference), the greedy ids (N tokens or up to an end-of-generation
                                     token), the decoded text and the top-1 / top-2 gap of each step (small gaps: a
                                     different but correct build can pick the other token there)
  tools/ref/llama32/kl_ref.json      teacher-forced logits of a fixed English text (BOS + about 300 tokens), decoded one
                                     token at a time: per position of the last 64 the top-1 id and the top-5 (id, logit),
                                     and the mean next-token NLL of those positions
  out/dense_ref/kl/logits.f32        the full logits of the last 64 positions (64 x 128256 f32, about 33 MB; local, not in
                                     git), ids in out/dense_ref/kl/ids.txt: the format of tools/kl_compare.py (with --vocab)
Run on the host from the repository root (needs out/llama_ref_probe: tools/llama_ref.sh build):
  DENSE_MODEL=/models/<container path of the GGUF> python3 tools/gen_dense_refs.py [--n 64]
Regenerate only on purpose (a new reference build or model file)."""
import json
import math
import os
import re
import shutil
import struct
import subprocess
import sys

MODEL = os.environ.get("DENSE_MODEL", "/models/bartowski/Llama-3.2-1B-Instruct-GGUF/Llama-3.2-1B-Instruct-Q8_0.gguf")
V = 128256
BOS = 128000
LAST = 64

# chat prompts: indices into tests/ref/llama32_chat_cases.json (rendered and tokenized by llama.cpp upstream, with BOS)
CHAT = [0, 1, 3, 8, 16]
RAW = [
    "The capital of France is",
    "def fibonacci(n):\n    \"\"\"Return the n-th Fibonacci number.\"\"\"\n",
    "Here is a list of the planets of the solar system, in order from the sun:\n1.",
]
# a fixed text for the teacher-forced logits (written for this file; no outside source)
KL_TEXT = (
    "A small engine that runs one model well can be simpler than a general framework. It knows the shapes of every "
    "matrix at compile time, so the compiler can unroll the loops and keep the values in registers. The cost is that "
    "a second model needs new code. This project tries to keep that cost low: the core gives the quantised matrix "
    "kernels, the attention templates, the sampler, the paged cache and the server, and each model gives its own "
    "forward pass. To show that the split works, a second model is added that is very different from the first one. "
    "It has no mixture of experts, no recurrent layers and no draft head. Its attention heads are smaller, its "
    "tokenizer splits numbers in groups of three digits, and its chat template starts every turn with a header. If "
    "the second model can be added without a change to the core, the split is good. If not, the core must change, "
    "and each change must keep the first model exactly as it was: the same kernels, the same launches and the same "
    "output. The tests that prove this need no GPU for most steps. They compare the code of each kernel, the place "
    "of each weight in memory and the names that the core uses. Only the last steps run the model on the GPU, and "
    "they compare the text that it writes with the text of a reference build."
)


def ref(*args):
    env = dict(os.environ, XTX_MODEL=MODEL)
    env.pop("NGL", None)
    r = subprocess.run(["tools/llama_ref.sh", *[str(a) for a in args]], capture_output=True, text=True, env=env)
    if r.returncode != 0:
        sys.exit(f"llama_ref.sh {args[0]} failed ({r.returncode}): " + r.stderr[-1500:])
    return r.stdout


def tok(text):
    return [int(x) for x in ref("tok", text).split()]


def pieces_decoder():
    """token id -> bytes, from the upstream oracle's piece list (special tokens as their text)"""
    env = dict(os.environ, XTX_Q4_MODEL=MODEL)
    r = subprocess.run(["tools/llama_chat_oracle_up.sh", "pieces"], capture_output=True, text=True, env=env)
    pc = {}
    for l in r.stdout.splitlines():
        p = l.split()
        if len(p) >= 2 and p[0].isdigit():
            pc[int(p[0])] = bytes.fromhex(p[2]) if len(p) > 2 else b""
    return lambda ids: b"".join(pc[i] for i in ids).decode("utf-8", "replace")


def greedy(ids, n):
    out = ref("gen", n, *ids)
    steps = []
    for l in out.splitlines():
        m = re.match(r"step (\d+): top1 (\d+) \(([-\d.]+), p ([\d.]+)\) top2 (\d+) \(([-\d.]+), p [\d.]+\) gap ([-\d.]+)", l)
        if m:
            steps.append({"top1": int(m.group(2)), "top2": int(m.group(5)), "gap": float(m.group(7))})
    gen = [int(x) for x in re.search(r"generated ids:(.*)", out).group(1).split()]
    return gen, steps


def main():
    n = int(sys.argv[sys.argv.index("--n") + 1]) if "--n" in sys.argv else 64
    os.makedirs("tools/ref/llama32", exist_ok=True)
    detok = pieces_decoder()
    cases = json.load(open("tests/ref/llama32_chat_cases.json"))["cases"]
    prompts = [(f"chat{i}", cases[i]["prompt_tokens"]) for i in CHAT] + [(f"raw{k}", [BOS] + tok(t)) for k, t in enumerate(RAW)]
    res = []
    for name, ids in prompts:
        gen, steps = greedy(ids, n)
        res.append({"name": name, "prompt_ids": ids, "ids": gen, "text": detok(gen), "min_gap": min(s["gap"] for s in steps),
                    "gaps": [round(s["gap"], 3) for s in steps]})
        print(f"{name}: {len(gen)} tokens, min gap {res[-1]['min_gap']:.3f}: {res[-1]['text'][:70]!r}")
    with open("tools/ref/llama32/greedy_ref.json", "w") as fh:
        json.dump({"generator": "tools/gen_dense_refs.py (tools/llama_ref.sh gen: reference llama.cpp build, CPU, f16 KV, flash attention)",
                   "n": n, "prompts": res}, fh, ensure_ascii=False, indent=0)
        fh.write("\n")
    # teacher-forced logits, one token at a time (tools/llama_ref.sh run: n_ctx 512)
    ids = [BOS] + tok(KL_TEXT)
    assert len(ids) <= 512, len(ids)
    tmp = "out/dense_ref/kl_run"
    shutil.rmtree(tmp, ignore_errors=True)
    ref("run", tmp, "-", *ids)
    os.makedirs("out/dense_ref/kl", exist_ok=True)
    first = len(ids) - LAST
    rows = []
    with open("out/dense_ref/kl/logits.f32", "wb") as fh:
        for i in range(first, len(ids)):
            b = open(f"{tmp}/t{i}/logits.f32", "rb").read()
            assert len(b) == 4 * V
            fh.write(b)
            rows.append(struct.unpack(f"{V}f", b))
    open("out/dense_ref/kl/ids.txt", "w").write(" ".join(map(str, ids)) + "\n")
    shutil.rmtree(tmp, ignore_errors=True)
    top1, top5, nll = [], [], []
    for k, r in enumerate(rows):
        order = sorted(range(V), key=lambda j: -r[j])[:5]
        top1.append(order[0])
        top5.append([[j, round(r[j], 4)] for j in order])
        if first + k + 1 < len(ids):
            mx = r[order[0]]
            lz = mx + math.log(sum(math.exp(x - mx) for x in r))
            nll.append(lz - r[ids[first + k + 1]])
    with open("tools/ref/llama32/kl_ref.json", "w") as fh:
        json.dump({"generator": "tools/gen_dense_refs.py (tools/llama_ref.sh run: reference llama.cpp build, CPU, f16 KV, one token per decode)",
                   "ids": ids, "positions": LAST, "nll": sum(nll) / len(nll), "top1": top1, "top5": top5}, fh, indent=0)
        fh.write("\n")
    print(f"kl: {len(ids)} ids, last {LAST} positions, NLL {sum(nll) / len(nll):.4f}")


if __name__ == "__main__":
    main()

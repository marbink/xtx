#!/usr/bin/env python3
"""Shared parts of the dense model generators (tools/<model>/gen_fixtures.py, tools/<model>/gen_refs.py): the base texts
of the tokenizer fixtures, the llama.cpp upstream oracle call (tools/llama_chat_oracle_up.sh, CPU only, vocabulary
only), and the fixed text and raw prompts of the greedy and KL references. Set MODEL (the container path of the GGUF)
before oracle()."""
import json
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gen_text_fixtures import TEXTS as BASE_TEXTS  # noqa: E402,F401

MODEL = ""


def oracle(*args):
    env = dict(os.environ, XTX_Q4_MODEL=MODEL)
    r = subprocess.run(["tools/llama_chat_oracle_up.sh", *args], capture_output=True, text=True, env=env)
    if r.returncode not in (0, 2):
        sys.exit("oracle failed: " + r.stderr[-2000:])
    return r.stdout


def lines_json(out):
    return [json.loads(l) for l in out.splitlines() if l.strip().startswith(("[", "{"))]


# raw prompts of the greedy references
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

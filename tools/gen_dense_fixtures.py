#!/usr/bin/env python3
"""Generate the tokenizer and chat-template fixtures of the dense validation model (Llama-3.2-1B-Instruct, GGUF arch
`llama`, pre-tokenizer `llama-bpe`) from llama.cpp upstream master (tools/llama_chat_oracle_up.sh: CPU only, vocabulary
only, no GPU device in the container):
  tests/ref/llama32_tokenizer_cases.json  texts and their token ids (add_special false, parse_special true), the BOS / EOS
                                          ids and the end-of-generation ids of the vocabulary (oracle "pieces")
  tests/ref/llama32_chat_cases.json       request bodies and the oracle's apply output: prompt text, generation prompt,
                                          prompt token ids (with BOS), prefill tokens, tool grammar summary (or the error)
The Llama 3 template writes the current date when `date_string` is not given (strftime_now). Every body here gives
chat_template_kwargs.date_string, so the fixtures do not depend on the date.
Run on the host from the repository root (needs the oracle build: tools/llama_chat_oracle_up.sh build):
  DENSE_MODEL=/models/<path of the Llama-3.2-1B-Instruct-Q8_0.gguf in the container> python3 tools/gen_dense_fixtures.py
Regenerate only on purpose (a template or vocabulary change); the tests compare xtx against these files."""
import hashlib
import json
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gen_text_fixtures import TEXTS as BASE_TEXTS  # noqa: E402

MODEL = os.environ.get("DENSE_MODEL", "/models/bartowski/Llama-3.2-1B-Instruct-GGUF/Llama-3.2-1B-Instruct-Q8_0.gguf")

# llama-bpe (LLAMA3 regex) edge cases: digit groups of 1 to 3, marks outside letter runs, case-insensitive contractions,
# special tokens of the Llama 3 vocabulary, whitespace runs before a non-space, ZWJ / ZWNJ
EXTRA_TEXTS = [
    "1 12 123 1234 12345 1234567 0000 3.141592653589793 -0.5e-10", "Arabic-Indic ١٢٣٤ superscript ²³ fraction ½",
    "x'S x'T x'RE x'Ve x'LL x'D x'm 'x ''' don't' 's", "é café ǟ ôo", "नमस्ते दुनिया",
    "<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\nhi<|eot_id|>", "<|python_tag|>{\"name\": \"f\"}<|eom_id|>",
    "<|reserved_special_token_5|><|finetune_right_pad_id|><|end_of_text|>", "not special: <|begin_of_text <|eot_id <start_header_id|>",
    "\r\n\r\n  \n\t x", "a  b   c    d", "   ", "\t\t", "ZWJ a‍b ZWNJ a‌b", "Hello world", " ?!... ;;\n\n", "...\r\n",
    "trailing spaces   ", "  　 x", "CamelCase123abc ABC123def", "ééé 123é é123",
]
TEXTS = BASE_TEXTS + EXTRA_TEXTS

D = {"date_string": "26 Jul 2024"}
S = {"role": "system", "content": "You are a helpful assistant."}
U = {"role": "user", "content": "What is the weather in Paris?"}
W = {"type": "function", "function": {"name": "get_weather", "description": "Get the weather for a city",
     "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}}, "required": ["city"]}}}
TC = {"id": "c1", "type": "function", "function": {"name": "get_weather", "arguments": {"city": "Paris"}}}
BODIES = [
    {"messages": [U]},
    {"messages": [S, U]},
    {"messages": [{"role": "system", "content": "  padded system \n"}, {"role": "user", "content": "\n  padded user  \n"}]},
    {"messages": [S, U, {"role": "assistant", "content": "It is sunny."}, {"role": "user", "content": "And tomorrow?"}]},
    {"messages": [U, {"role": "assistant", "content": "Partial answ"}]},
    {"messages": [U, {"role": "assistant", "content": "Ends with space "}]},
    {"messages": [{"role": "user", "content": [{"type": "text", "text": "part one "}, {"type": "text", "text": "part two"}]}]},
    {"messages": [{"role": "developer", "content": "Be brief."}, U]},
    {"messages": [S, {"role": "user", "content": "Unicode: è 日本 \U0001F600 and \"quotes\" and \\ backslash"}]},
    {"messages": [S, U], "add_generation_prompt": False},
    {"messages": [S, {"role": "user", "content": "quoted special <|eot_id|> and <|start_header_id|> text"}]},
    {"messages": [S, U], "tools": [W]},
    {"messages": [U], "tools": [W]},
    {"messages": [S, U, {"role": "assistant", "content": "", "tool_calls": [TC]}, {"role": "tool", "tool_call_id": "c1", "content": "Sunny, 21 C"}], "tools": [W]},
    {"messages": [S, U, {"role": "assistant", "content": "", "tool_calls": [{"id": "c2", "type": "function", "function": {"name": "get_weather", "arguments": "{\"city\": \"Rome\", \"days\": 2}"}}]},
                  {"role": "tool", "tool_call_id": "c2", "content": "Rain"}], "tools": [W]},
    {"messages": [S, U], "tools": [W], "chat_template_kwargs": {"tools_in_user_message": False}},
    {"messages": [S, U], "chat_template_kwargs": {"date_string": "01 Jan 2030"}},
    {"messages": [{"role": "user", "content": "a"}, {"role": "user", "content": "b"}]},
    {"messages": [U, {"role": "assistant", "content": "a"}, {"role": "assistant", "content": "b"}]},
    {"messages": []},
]
for _b in BODIES:  # a fixed date for every body (see the docstring)
    _b.setdefault("chat_template_kwargs", {})
    for _k, _v in D.items():
        _b["chat_template_kwargs"].setdefault(_k, _v)


def oracle(*args):
    env = dict(os.environ, XTX_Q4_MODEL=MODEL)
    r = subprocess.run(["tools/llama_chat_oracle_up.sh", *args], capture_output=True, text=True, env=env)
    if r.returncode not in (0, 2):
        sys.exit("oracle failed: " + r.stderr[-2000:])
    return r.stdout


def lines_json(out):
    return [json.loads(l) for l in out.splitlines() if l.strip().startswith(("[", "{"))]


def main():
    os.makedirs("out/fixtures", exist_ok=True)
    json.dump(TEXTS, open("out/fixtures/dense_texts.json", "w"))
    ids = lines_json(oracle("tokenize", "out/fixtures/dense_texts.json"))
    assert len(ids) == len(TEXTS), (len(ids), len(TEXTS))
    eog = []
    for l in oracle("pieces").splitlines():
        p = l.split()
        if len(p) >= 2 and p[0].isdigit() and p[1] == "1":
            eog.append(int(p[0]))
    with open("tests/ref/llama32_tokenizer_cases.json", "w") as fh:
        json.dump({"generator": "tools/gen_dense_fixtures.py (llama.cpp upstream master, common_tokenize parse_special)",
                   "model": "Llama-3.2-1B-Instruct-Q8_0.gguf (bartowski)", "pre": "llama-bpe", "bos": 128000, "eos": 128009, "eog_ids": eog,
                   "cases": [{"text": t, "ids": i} for t, i in zip(TEXTS, ids)]}, fh, ensure_ascii=False, indent=0)
        fh.write("\n")
    json.dump(BODIES, open("out/fixtures/dense_bodies.json", "w"))
    ref = lines_json(oracle("apply-cases", "out/fixtures/dense_bodies.json"))
    assert len(ref) == len(BODIES), (len(ref), len(BODIES))
    cases = []
    for b, r in zip(BODIES, ref):
        c = {"body": b}
        if "error" in r:
            c["error"] = r["error"]
        else:
            for k in ("prompt", "generation_prompt", "prompt_tokens", "prefill", "format"):
                c[k] = r[k]
            # the tool grammar itself is not part of stage 1 (docs/REFACTOR_PLAN.md, P6 design): keep a summary
            c["grammar_sha256"] = hashlib.sha256(r["grammar"].encode()).hexdigest()[:16] if r["grammar"] else ""
            c["grammar_lazy"] = r["lazy"]
            c["triggers"] = [t["value"] for t in r["triggers"]]
        cases.append(c)
    with open("tests/ref/llama32_chat_cases.json", "w") as fh:
        json.dump({"generator": "tools/gen_dense_fixtures.py (llama.cpp upstream master, oaicompat_chat_params_parse)", "cases": cases},
                  fh, ensure_ascii=False, indent=0)
        fh.write("\n")
    print(f"wrote {len(TEXTS)} tokenizer cases ({len(eog)} eog ids), {len(cases)} chat cases ({sum('error' in c for c in cases)} errors)")


if __name__ == "__main__":
    main()

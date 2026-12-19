#!/usr/bin/env python3
"""Generate the tokenizer and chat-template fixtures of the Tier 0 tests from llama.cpp upstream master (an independent
implementation: tools/llama_chat_oracle_up.sh, CPU and vocabulary only, no GPU):
  tests/ref/tokenizer_cases.json  texts and their token ids (add_special false, parse_special true)
  tests/ref/chat4_cases.json      request bodies and the oracle's apply output: prompt text, generation prompt, prompt
                                  token ids, grammar prefill tokens (or the error)
Run on the host from the repository root (needs the oracle build: tools/llama_chat_oracle_up.sh build):
  python3 tools/gen_text_fixtures.py
Regenerate only on purpose (a template or vocabulary change); the tests compare xtx against these files."""
import json
import os
import subprocess
import sys

TEXTS = [
    "Hello world", "Hello, world! How are you?", "  leading and trailing spaces  ", "tabs\tand\nnewlines\r\nCRLF\n\n\n",
    "2026-12-18 12:34:56.789 numbers 1234567890 3.14159 -42 1e10", "I'm, you're, they've, he'll, we'd, it's, DON'T, 'quoted'",
    "def fib(n):\n    return n if n < 2 else fib(n - 1) + fib(n - 2)\n", "fn main() { println!(\"{}\", 1 << 40); }",
    "SELECT * FROM t WHERE a <> 'x' AND b >= 3;", "<div class=\"x\">&amp; &lt;tag&gt;</div>", "{\"key\": [1, 2, {\"n\": null}], \"ok\": true}",
    "Ciao, perché è già così? Über straße, naïve café, Ångström", "Привет, как дела? Добро пожаловать.", "日本語のテキストと漢字、ひらがな、カタカナ。",
    "中文文本测试：你好，世界！", "한국어 텍스트입니다.", "مرحبا بالعالم", "שלום עולם", "हिन्दी पाठ", "ภาษาไทย",
    "emoji 😀🎉👍🏽 family 👨‍👩‍👧 flags 🇮🇹🇯🇵", "combining é à ö and zero​width", "math ∑∫√∞ ≤ ≥ ≠ → ⇒ ∀x∃y",
    "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa", "!!!???...,,,;;;:::---___===+++",
    "URL https://example.com/path?q=1&r=two#frag and mail at example dot org", "    indented\n\t\tdouble tab\n \n",
    "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n", "text <think>reasoning</think> answer", "<|endoftext|>after end",
    "<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>",
    "not special: <|im_start without close, <think, </tool_call", " nbsp em space　ideographic space",
    "MiXeD CaSe WoRdS ALLCAPS lowercase camelCaseIdentifier snake_case_name kebab-case-name", "x", "", " ", "\n",
]

S = {"role": "system", "content": "You are a helpful assistant."}
U = {"role": "user", "content": "What is the weather in Paris?"}
W = {"type": "function", "function": {"name": "get_weather", "description": "Get the weather for a city",
     "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}}, "required": ["city"]}}}
TC = {"id": "c1", "type": "function", "function": {"name": "get_weather", "arguments": {"city": "Paris"}}}
BODIES = [
    {"messages": [U]},
    {"messages": [S, U]},
    {"messages": [S, U], "chat_template_kwargs": {"enable_thinking": False}},
    {"messages": [S, U], "reasoning_effort": "low"},
    {"messages": [S, U], "reasoning_effort": "high"},
    {"messages": [S, U], "reasoning_effort": "none"},
    {"messages": [S, U], "reasoning_effort": "medium"},
    {"messages": [S, U], "tools": [W]},
    {"messages": [S, U], "tools": [W], "tool_choice": "required"},
    {"messages": [S, U], "tools": [W], "tool_choice": "none"},
    {"messages": [S, U, {"role": "assistant", "content": "", "reasoning_content": "Need the tool.", "tool_calls": [TC]},
                  {"role": "tool", "tool_call_id": "c1", "content": "Sunny, 21 C"}], "tools": [W]},
    {"messages": [S, U, {"role": "assistant", "content": "It is sunny.", "reasoning_content": "Easy."}, {"role": "user", "content": "And tomorrow?"}]},
    {"messages": [S, U, {"role": "assistant", "content": "It is sunny.", "reasoning_content": "Easy."}, {"role": "user", "content": "And tomorrow?"}],
     "chat_template_kwargs": {"preserve_reasoning": False}},
    {"messages": [U, {"role": "assistant", "content": "Partial answ"}]},
    {"messages": [U, {"role": "assistant", "content": "", "reasoning_content": "Thinking so far"}]},
    {"messages": [{"role": "user", "content": [{"type": "text", "text": "part one "}, {"type": "text", "text": "part two"}]}]},
    {"messages": [{"role": "developer", "content": "Be brief."}, U]},
    {"messages": [S, U, {"role": "assistant", "content": "", "tool_calls": [TC, {"id": "c2", "type": "function", "function": {"name": "get_weather", "arguments": "{\"city\": \"Rome\", \"days\": 2}"}}]},
                  {"role": "tool", "tool_call_id": "c2", "content": "Rain"}, {"role": "tool", "tool_call_id": "c1", "content": "Sun"}], "tools": [W]},
    {"messages": [S, {"role": "user", "content": "Unicode: è 日本 😀 and \"quotes\" and \\ backslash"}]},
    {"messages": [S, U], "add_generation_prompt": False},
    {"messages": [{"role": "robot", "content": "x"}]},
    {"messages": [U, {"role": "assistant", "content": "a"}, {"role": "assistant", "content": "b"}]},
]


def oracle(*args):
    r = subprocess.run(["tools/llama_chat_oracle_up.sh", *args], capture_output=True, text=True)
    if r.returncode not in (0, 2):
        sys.exit("oracle failed: " + r.stderr[-2000:])
    return [json.loads(l) for l in r.stdout.splitlines() if l.strip().startswith(("[", "{"))]


def main():
    os.makedirs("out/fixtures", exist_ok=True)
    json.dump(TEXTS, open("out/fixtures/texts.json", "w"))
    ids = oracle("tokenize", "out/fixtures/texts.json")
    assert len(ids) == len(TEXTS), (len(ids), len(TEXTS))
    with open("tests/ref/tokenizer_cases.json", "w") as fh:
        json.dump({"generator": "tools/gen_text_fixtures.py (llama.cpp upstream master, common_tokenize parse_special)",
                   "cases": [{"text": t, "ids": i} for t, i in zip(TEXTS, ids)]}, fh, ensure_ascii=False, indent=0)
        fh.write("\n")
    json.dump(BODIES, open("out/fixtures/bodies.json", "w"))
    ref = oracle("apply-cases", "out/fixtures/bodies.json")
    assert len(ref) == len(BODIES), (len(ref), len(BODIES))
    cases = []
    for b, r in zip(BODIES, ref):
        c = {"body": b}
        if "error" in r:
            c["error"] = r["error"]
        else:
            for k in ("prompt", "generation_prompt", "prompt_tokens", "prefill"):
                c[k] = r[k]
        cases.append(c)
    with open("tests/ref/chat4_cases.json", "w") as fh:
        json.dump({"generator": "tools/gen_text_fixtures.py (llama.cpp upstream master, oaicompat_chat_params_parse)", "cases": cases},
                  fh, ensure_ascii=False, indent=0)
        fh.write("\n")
    print(f"wrote {len(TEXTS)} tokenizer cases, {len(cases)} chat cases ({sum('error' in c for c in cases)} errors)")


if __name__ == "__main__":
    main()

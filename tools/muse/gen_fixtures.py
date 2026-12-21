#!/usr/bin/env python3
"""Generate the tokenizer and chat-template fixtures of Muse-Glimmer-1.5-30B (GGUF arch `muse-glimmer`, pre-tokenizer
`inkling2` = llama.cpp LLAMA_VOCAB_PRE_TYPE_GPT4O) from llama.cpp upstream master (tools/llama_chat_oracle_up.sh: CPU
only, vocabulary only, no GPU device in the container):
  tests/ref/muse/tokenizer_cases.json  texts and their token ids (add_special false, parse_special true), the BOS / EOS
                                       ids and the end-of-generation ids of the vocabulary (oracle "pieces")
  tests/ref/muse/chat_cases.json       request bodies and the oracle's apply output: prompt text, generation prompt,
                                       prompt token ids (with BOS), prefill tokens, tool grammar summary (or the error)
The template writes the current date when `current_date` is not given (strftime_now). Every body here gives
chat_template_kwargs.current_date, so the fixtures do not depend on the date.
Run on the host from the repository root (needs the oracle build: tools/llama_chat_oracle_up.sh build):
  MUSE_MODEL=/models/<path of the Muse-Glimmer GGUF in the container> python3 tools/muse/gen_fixtures.py
Regenerate only on purpose (a template or vocabulary change); the tests compare xtx against these files."""
import hashlib
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import dense_gen_lib as gdf  # noqa: E402

gdf.MODEL = os.environ.get("MUSE_MODEL", "/models/unsloth/Muse-Glimmer-1.5-30B-GGUF/Muse-Glimmer-1.5-30B-UD-IQ3_XXS.gguf")

# GPT4O regex edge cases: case runs (ASCII and not ASCII), marks, digit groups, contractions after a case run, slashes after
# punctuation, white space of all kinds (NBSP, NEL, ideographic space, \v, \f, 0x1C), the special tokens of the vocabulary
EXTRA_TEXTS = [
    "HELLOworld helloWorld HelloWorld XMLHttpRequest iPhone eBay ABC DEF", "ÉCOLEécole école ÉCOLE Straße STRASSE ǅungla",
    "DON'T don't Don'T I'M you'RE we'Ve THEY'LL it'S x'D 'tis ''", "1 12 123 1234 12345 1234567 3.14159 -0.5e-10 ١٢٣٤ ²³ ½",
    "é café ño ́x á̂b", "a/b//c\n/ !?/\n\n/x ...\r\n// /", "x y\u0085z　w\u000bq\u000cr\u001cs",
    "日本語のテキスト 中文 한국어 Ελληνικά Русский текст", "<|begin_of_text|><|start|>system<|message|>hi<|eot|>",
    "<|start|>assistant to=self<|message|>think<|eom|><|start|>assistant to=user<|message|>ok<|eot|>",
    "<|image_start|><|patch|><|image_end|><|reserved_special_token_5|><|finetune_right_pad|><|end_of_text|>",
    "not special: < |start|> <|start <start|> <image> < image>", "\r\n\r\n  \n\t x", "a  b   c    d", "   ", "\t\t", "trailing   ",
    "emoji 😀👍🏽 🇮🇹 ‍zwj", "<atem:function_calls>\n<atem:invoke name=\"get_weather\">\n<atem:parameter name=\"city\">Paris</atem:parameter>",
    "def f(x):\n    return x**2  # comment\n\tif x != 0: pass", "CamelCase123abc ABC123def __init__ snake_case kebab-case",
]
TEXTS = gdf.BASE_TEXTS + EXTRA_TEXTS

DATE = "2026-12-21"
S = {"role": "system", "content": "You are a helpful assistant."}
U = {"role": "user", "content": "What is the weather in Paris?"}
W = {"type": "function", "function": {"name": "get_weather", "description": "Get the weather for a city",
     "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}}, "required": ["city"]}}}
TC = {"id": "c1", "type": "function", "function": {"name": "get_weather", "arguments": {"city": "Paris"}}}
TC2 = {"id": "c2", "type": "function", "function": {"name": "get_weather",
       "arguments": "{\"city\": \"Rome <|x|>\", \"days\": 2, \"hourly\": true, \"unit\": null, \"tags\": [\"a\", 1], \"ratio\": 0.5}"}}
BODIES = [
    {"messages": [U]},
    {"messages": [S, U]},
    {"messages": [{"role": "developer", "content": "Be brief."}, U]},
    {"messages": [{"role": "system", "content": "Reasoning effort: low. Answer in French."}, U]},
    {"messages": [{"role": "system", "content": "Use reasoning strength: 3 here."}, U]},
    {"messages": [{"role": "system", "content": "  padded system \n"}, {"role": "user", "content": "\n  padded user  \n"}]},
    {"messages": [S, U, {"role": "assistant", "content": "It is sunny."}, {"role": "user", "content": "And tomorrow?"}]},
    {"messages": [S, U, {"role": "assistant", "content": "It is sunny.", "reasoning_content": "Check the forecast."}, {"role": "user", "content": "Thanks"}]},
    {"messages": [U, {"role": "assistant", "content": "", "reasoning_content": "Only thinking."}, {"role": "user", "content": "Go on"}]},
    {"messages": [U, {"role": "assistant", "content": "Partial answ"}]},
    {"messages": [U, {"role": "assistant", "content": "", "reasoning_content": "Partial thought"}]},
    {"messages": [U, {"role": "assistant", "content": "Ends with space ", "reasoning_content": "Thought."}]},
    {"messages": [S, {"role": "user", "content": "quoted special <|eot|> and <|start|>x and <image> and <video> text"}]},
    {"messages": [{"role": "user", "content": [{"type": "text", "text": "part one "}, {"type": "text", "text": "part two"}]}]},
    {"messages": [S, {"role": "user", "content": "Unicode: è 日本 \U0001F600 and \"quotes\" and \\ backslash\r\nline"}]},
    {"messages": [S, U], "chat_template_kwargs": {"reasoning_effort": "low"}},
    {"messages": [S, U], "chat_template_kwargs": {"reasoning_effort": "medium"}},
    {"messages": [S, U], "chat_template_kwargs": {"reasoning_effort": "high"}},
    {"messages": [S, U], "chat_template_kwargs": {"reasoning_effort": "max"}},
    {"messages": [S, U], "reasoning_effort": "low"},
    {"messages": [S, U], "reasoning_effort": "none"},
    {"messages": [S, U], "chat_template_kwargs": {"cutoff_date": "2025-01-01"}},
    {"messages": [S, U], "add_generation_prompt": False},
    {"messages": [{"role": "user", "content": "a"}, {"role": "user", "content": "b"}]},
    {"messages": [U, {"role": "assistant", "content": "a"}, {"role": "assistant", "content": "b"}, {"role": "user", "content": "c"}]},
    {"messages": [U, {"role": "assistant", "content": "", "tool_calls": [TC]}, {"role": "tool", "tool_call_id": "c1", "content": "Sunny, 21 C"}]},
    {"messages": [U, {"role": "assistant", "content": "Let me check.", "tool_calls": [TC2]}, {"role": "tool", "tool_call_id": "c2", "content": "Rain"},
                  {"role": "assistant", "content": "It rains."}, {"role": "user", "content": "ok"}]},
    {"messages": [U, {"role": "assistant", "content": "", "tool_calls": [TC, TC2]}, {"role": "tool", "tool_call_id": "c1", "content": "Sun"},
                  {"role": "tool", "tool_call_id": "c2", "content": "Rain"}]},
    {"messages": [U, {"role": "assistant", "content": "", "tool_calls": [TC]}, {"role": "tool", "name": "get_weather", "content": "x"}]},
    {"messages": [S, {"role": "system", "content": "second system"}, U]},
    {"messages": []},
    {"messages": [S, U], "tools": [W]},
    {"messages": [U, {"role": "assistant", "content": "", "tool_calls": [TC]}, {"role": "tool", "tool_call_id": "c1", "content": "Sunny"}], "tools": [W]},
]
for _b in BODIES:  # a fixed date for every body (see the docstring)
    _b.setdefault("chat_template_kwargs", {}).setdefault("current_date", DATE)


def main():
    os.makedirs("out/fixtures", exist_ok=True)
    json.dump(TEXTS, open("out/fixtures/muse_texts.json", "w"))
    ids = gdf.lines_json(gdf.oracle("tokenize", "out/fixtures/muse_texts.json"))
    assert len(ids) == len(TEXTS), (len(ids), len(TEXTS))
    eog = []
    for l in gdf.oracle("pieces").splitlines():
        p = l.split()
        if len(p) >= 2 and p[0].isdigit() and p[1] == "1":
            eog.append(int(p[0]))
    with open("tests/ref/muse/tokenizer_cases.json", "w") as fh:
        json.dump({"generator": "tools/muse/gen_fixtures.py (llama.cpp upstream master, common_tokenize parse_special)",
                   "model": "Muse-Glimmer-1.5-30B-UD-IQ3_XXS.gguf (unsloth)", "pre": "inkling2", "bos": 200000, "eos": 200001, "eog_ids": eog,
                   "cases": [{"text": t, "ids": i} for t, i in zip(TEXTS, ids)]}, fh, ensure_ascii=False, indent=0)
        fh.write("\n")
    json.dump(BODIES, open("out/fixtures/muse_bodies.json", "w"))
    ref = gdf.lines_json(gdf.oracle("apply-cases", "out/fixtures/muse_bodies.json"))
    assert len(ref) == len(BODIES), (len(ref), len(BODIES))
    cases = []
    for b, r in zip(BODIES, ref):
        c = {"body": b}
        if "error" in r:
            c["error"] = r["error"]
        else:
            for k in ("prompt", "generation_prompt", "prompt_tokens", "prefill", "format"):
                c[k] = r[k]
            c["grammar_sha256"] = hashlib.sha256(r["grammar"].encode()).hexdigest()[:16] if r["grammar"] else ""
            c["grammar_lazy"] = r["lazy"]
            c["triggers"] = [t["value"] for t in r["triggers"]]
        cases.append(c)
    with open("tests/ref/muse/chat_cases.json", "w") as fh:
        json.dump({"generator": "tools/muse/gen_fixtures.py (llama.cpp upstream master, oaicompat_chat_params_parse)", "cases": cases},
                  fh, ensure_ascii=False, indent=0)
        fh.write("\n")
    print(f"wrote {len(TEXTS)} tokenizer cases ({len(eog)} eog ids), {len(cases)} chat cases ({sum('error' in c for c in cases)} errors)")


if __name__ == "__main__":
    main()

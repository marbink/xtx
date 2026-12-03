"""Check xtx's tokenizer and chat-template rendering against llama.cpp (a running llama-server of the reference build:
/tokenize with parse_special and /apply-template). Only synthetic test strings are sent.
Run on the host: python3 tools/check_chat.py [--url http://localhost:8080]"""
import json, subprocess, sys, urllib.request
URL = sys.argv[sys.argv.index('--url') + 1] if '--url' in sys.argv else 'http://localhost:8080'
MODEL = '/models/unsloth/Qwen3.6-35B-A3B-MTP-GGUF/Qwen3.6-35B-A3B-UD-IQ3_XXS.gguf'

def post(path, body):
    req = urllib.request.Request(URL + path, json.dumps(body).encode(), {'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read())

def xtx(cmd, cases):
    open('out/cases.json', 'w').write(json.dumps(cases))
    r = subprocess.run(['./run.sh', './target/release/xtx', cmd, MODEL, '--cases', 'out/cases.json'], capture_output=True, text=True)
    if r.returncode:
        sys.exit(r.stderr)
    return [json.loads(l) for l in r.stdout.splitlines() if l.strip()]

TEXTS = [
    "Hello world", "The capital of France is Paris. The capital of Italy is", "  leading spaces and   multiple   spaces  ",
    "tabs\tand\nnewlines\r\n\r\nand trailing   \n", "Numbers: 1234567890, 3.14159, -42, 1e-9, 0x1F", "don't won't I'm you're we've they'll she'd DON'T",
    "Unicode: café naïve résumé Ångström façade", "日本語のテキストと中文文本和한국어", "Emoji 😀🎉👍🏽 and symbols ©®™ € £ ¥",
    "Combining: é ä ñ कि हिन्दी", "Arabic: مرحبا بالعالم and Hebrew: שלום עולם",
    "def f(x):\n    return x**2  # comment\n\nprint(f(3))\n", "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>\n",
    "<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>", "a<|endoftext|>b<|im_end|>",
    "URL: https://example.com/path?q=1&r=two#frag and email test@example.org", "Mixed123abc ABC123 _under_score__ CamelCaseWord",
    "!!!??? ... --- *** ### $$$ %%% ^^^", "   \n   \n\n\t\t x", "Ελληνικά, Русский текст, Türkçe, Tiếng Việt", " nbsp em　ideo",
    "x" * 300, "{\"json\": [1, 2, {\"a\": null}], \"b\": true}", "line1\n\n\nline2\n \n line3", "'s 'S 'll 'LL 're 've 'm 'd 'x",
]
ok = True
xt = xtx('tokenize', TEXTS)
for t, ids in zip(TEXTS, xt):
    ref = post('/tokenize', {'content': t, 'add_special': False, 'parse_special': True})['tokens']
    good = ids == ref
    ok &= good
    print(f'tokenize {"OK  " if good else "DIFF"} {len(ref):4d} tokens  {t[:50]!r}' + ('' if good else f'\n   xtx {ids}\n   ref {ref}'))

TOOLS = [{"type": "function", "function": {"name": "get_weather", "description": "Get the weather (°C) for a city",
          "parameters": {"type": "object", "properties": {"city": {"type": "string", "description": "City name"},
                                                           "days": {"type": "integer"}}, "required": ["city"]}}},
         {"type": "function", "function": {"name": "search", "description": "Search \"docs\"\nmultiline", "parameters": {"type": "object", "properties": {"q": {"type": "string"}}}}}]
U = lambda c: {"role": "user", "content": c}
A = lambda c, **k: dict({"role": "assistant", "content": c}, **k)
TC = lambda n, args: {"type": "function", "function": {"name": n, "arguments": json.dumps(args)}}
CHATS = [
    {"messages": [U("Hi there")]},
    {"messages": [U("Hi there")], "chat_template_kwargs": {"enable_thinking": False}},
    {"messages": [{"role": "system", "content": "  Be brief. "}, U("What is 2+2?")]},
    {"messages": [{"role": "system", "content": "S1"}, {"role": "developer", "content": "S2"}, U("Q")]},
    {"messages": [{"role": "developer", "content": "Dev only"}, U("Q")]},
    {"messages": [U("Q1"), A("<think>\nR\n</think>\n\nC"), U("Q2")]},
    {"messages": [U("Q1"), A("C", reasoning_content="R2"), U("Q2")]},
    {"messages": [U("Q1"), A("C", reasoning_content="R2"), U("Q2")], "chat_template_kwargs": {"preserve_reasoning": False}},
    {"messages": [U("Q1"), A("<think>\nR\n</think>\n\nC")]},
    {"messages": [U("Q1"), A("C", reasoning_content="R2")]},
    {"messages": [U("Q1"), A("", reasoning_content="partial reasoning")]},
    {"messages": [{"role": "system", "content": "  Be brief. "}, U("Weather in Paris?"),
                  A("<think>\nNeed tool.\n</think>\n\nLet me check.", tool_calls=[TC("get_weather", {"city": "Paris", "days": 2, "opts": {"unit": "C", "x": [1, 2.5, True, None]}, "flag": False, "r": 1.0})]),
                  {"role": "tool", "content": "{\"temp\": 21}"}, U("Thanks, and Rome?")], "tools": TOOLS},
    {"messages": [U("Q1"), A("", tool_calls=[TC("f", {}), TC("g", {"a": "x"})]), {"role": "tool", "content": "r1"}, {"role": "tool", "content": "r2"}], "tools": TOOLS},
    {"messages": [U("Q1"), A(None, tool_calls=[TC("search", {"q": "naïve \"quoted\"\nnl"})]), {"role": "tool", "content": "res"}], "tools": TOOLS,
     "chat_template_kwargs": {"enable_thinking": False}},
    {"messages": [U([{"type": "text", "text": "part1 "}, {"type": "text", "text": "part2"}])]},
    {"messages": [U("<tool_response>\nx\n</tool_response>"), A("ok"), U("real question")]},
    {"messages": [U("Q"), A("A1"), U("Q2"), A("A2"), U("Q3")], "tools": TOOLS},
]
xc = xtx('chat-render', CHATS)
for i, (c, r) in enumerate(zip(CHATS, xc)):
    try:
        ref = post('/apply-template', c)['prompt']
    except Exception as e:
        ref = f'SERVER ERROR {e}'
    good = r == ref
    ok &= good
    print(f'template case {i:2d} {"OK  " if good else "DIFF"} {len(ref):5d} chars' + ('' if good else f'\n   xtx {r!r}\n   ref {ref!r}'))
    if good:  # tokenisation of the rendered prompt too
        ids = xtx('tokenize', [r])[0]
        rt = post('/tokenize', {'content': r, 'add_special': False, 'parse_special': True})['tokens']
        ok &= ids == rt
        if ids != rt:
            print('   tokens DIFF')
print('ALL OK' if ok else 'SOME DIFFER')

#!/usr/bin/env python3
"""Tool calls and output parser of Muse-Glimmer (src/models/dense/muse/tools.rs) against llama.cpp upstream master (the oracle
tools/llama_chat_oracle_up.sh: CPU and vocabulary only; xtx muse-parse and grammar-test: no GPU). Run from the repository root:
  python3 tools/muse/check_tools.py [--write]     (--write: write tests/ref/muse/tool_cases.json from the llama.cpp results)
Checks per request body: the prompt text, the grammar text, the prefill tokens, error or no error. Per generated text: the
message after each token and the final message. Per text with tools: the allowed-token set at each step.
The bodies of OWN have a
different grammar in xtx (tools.rs gbnf). Exit status 0: all are equal, except the texts of LENIENT (llama.cpp gives an error, xtx gives a message)."""
import json, os, subprocess, sys

MODEL = os.environ.get("MUSE_MODEL", "/models/unsloth/Muse-Glimmer-1.5-30B-GGUF/Muse-Glimmer-1.5-30B-UD-IQ3_XXS.gguf")
ENV = {**os.environ, "XTX_Q4_MODEL": MODEL}
D = "out/muse_tc"
os.makedirs(D, exist_ok=True)


def sh(*cmd):
    r = subprocess.run(cmd, capture_output=True, text=True, env=ENV)
    if r.returncode not in (0, 2): sys.exit(f"{cmd}: {r.stderr[-1500:]}")
    return r.stdout
def dump(name, v):
    p = f"{D}/{name}"
    with open(p, "w") as f: f.write(v if isinstance(v, str) else json.dumps(v))
    return p
def jl(s): return [json.loads(x) for x in s.splitlines() if x.startswith("{")]
def fn(name, props=None, req=(), **kw):
    f = {"name": name, **kw}
    if props is not None: f["parameters"] = {"type": "object", "properties": props, **({"required": list(req)} if req else {})}
    return {"type": "function", "function": f}


U = {"role": "user", "content": "What is the weather in Paris?"}
W = fn("get_weather", {"city": {"type": "string"}, "days": {"type": "integer"}}, ["city"], description="Get the weather <|x|> \"now\" è")
R = fn("run", {"cmd": {"type": "string"}, "timeout": {"type": "number"}, "env": {"type": "object", "additionalProperties": {"type": "string"}},
               "args": {"type": "array", "items": {"type": "string"}}, "dry": {"type": "boolean"}, "u": {"type": "string", "enum": ["c", "f"]}}, ["cmd", "dry"])
X = fn("mixed", {"a": {"type": ["string", "number"]}, "b": {"type": ["integer", "null"]}, "c": {"anyOf": [{"type": "string"}, {"type": "object"}]},
                 "d": {"$ref": "#/$defs/P"}, "e": True, "a\"b]": {"type": "integer", "minimum": 1, "maximum": 7}})
X["function"]["parameters"]["$defs"] = {"P": {"type": "object", "properties": {"x": {"type": "integer"}}, "required": ["x"]}}
N = fn("now")
O = fn("only_int", {"n": {"type": "integer"}})
AP = fn("ap", {"s": {"type": "string"}}); AP["function"]["parameters"]["additionalProperties"] = True
E0 = fn("empty", {}); P0 = fn("p0"); P0["function"]["parameters"] = {}
KW = {"chat_template_kwargs": {"current_date": "2026-12-21"}}
def body(tools=None, msgs=None, **kw): return {"messages": msgs or [U], **KW, **({"tools": tools} if tools is not None else {}), **kw}
SYS = {"role": "system", "content": "Be brief."}
TC = {"id": "c1", "type": "function", "function": {"name": "get_weather", "arguments": "{\"city\": \"Rome\"}"}}
HIST = [SYS, U, {"role": "assistant", "content": "Checking.", "reasoning_content": "Hm", "tool_calls": [TC]}, {"role": "tool", "tool_call_id": "c1", "content": "Sun"}]
CONT = [U, {"role": "assistant", "content": "Part", "reasoning_content": "Th"}]
CONTR = [U, {"role": "assistant", "content": "", "reasoning_content": "Th"}]
BODIES = {
    "plain": body(), "empty list": body([]), "one": body([W]), "sys": body([W], [SYS, U]), "hist": body([W, R], HIST), "all": body([W, R, X, N, O, AP, E0, P0]),
    "now": body([N]), "int": body([O]), "mixed": body([X]), "run": body([R]), "none": body([W], tool_choice="none"), "required": body([W, N], tool_choice="required"),
    "serial": body([W, N], parallel_tool_calls=False), "named": body([W, N, R], tool_choice={"type": "function", "function": {"name": "now"}}),
    "bad choice": body([W], tool_choice={"type": "function", "function": {"name": "zz"}}), "bad choice 2": body([W], tool_choice="maybe"),
    "bad type": body([{"type": "namespace", "name": "x"}]), "required serial": body([W], tool_choice="required", parallel_tool_calls=False),
    "cont": body(msgs=CONT), "cont self": body(msgs=CONTR), "cont tools": body([W], CONT), "cont self tools": body([W], CONTR),
    "allowed": body([W, N, R], tool_choice={"type": "allowed_tools", "allowed_tools": {"mode": "auto", "tools": [{"type": "function", "function": {"name": "now"}}]}}),
    "none parts": body([W], [{"role": "user", "content": [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]}], tool_choice="none"),
    "none hist": body([W, R], HIST, tool_choice="none"), "none cont": body([W], CONT, tool_choice="none"), "none no gen": body([W], tool_choice="none", add_generation_prompt=False),
    "null tools": body(tools=None, tool_choice="auto"),
}
PS = {"type": "object", "properties": {"name": {"type": "string"}, "age": {"type": "integer"}, "tags": {"type": "array", "items": {"enum": ["a", "b"]}}}, "required": ["name", "age"]}
def js(schema=None, ty="json_schema"): return {"response_format": {"type": ty, **({"json_schema": {"name": "x", "strict": True, "schema": schema}} if ty == "json_schema" else {"schema": schema} if schema else {})}}
BODIES |= {"schema": body(**js(PS)), "schema array": body(**js({"type": "array", "items": PS, "maxItems": 3})), "schema {}": body(**js({})), "json_object": body(**js(ty="json_object")),
           "json_object schema": body(**js(PS, "json_object")), "schema text": body(response_format={"type": "text"}), "schema bad": body(response_format={"type": "xml"}),
           "schema enum": body(**js({"enum": ["yes", "no"]})), "schema cont": body(msgs=[U, {"role": "assistant", "content": "{\"name\": \"A", "reasoning_content": "Th"}], **js(PS)),
           "schema none": body([W], tool_choice="none", **js(PS)), "schema tools": body([W], **js(PS)), "schema required": body([W], tool_choice="required", **js(PS))}
OWN = ("schema tools", "schema required", "named", "allowed", "required", "required serial")  # the grammar of xtx is different on purpose (tools.rs gbnf)
M, E, S = "<|message|>", "<|eom|>", "<|start|>assistant"
def call(name, *args): return f"{S} to={name}{M}<atem:function_calls>\n<atem:invoke name=\"{name}\">\n" + "".join(f"<atem:parameter name=\"{k}\">{v}</atem:parameter>\n" for k, v in args) + "</atem:invoke>\n</atem:function_calls>"
def first(s): return s[len(S):]
w = call("get_weather", ("city", "Paris \"x\"\n\tè \\ 日本 😀"), ("days", "3"))
TEXTS = [
    ("plain", f" to=self{M}Think  {E}{S} to=user{M} Hello\n"), ("plain", f" to=self{M}A{E}{S} to=self{M}B{E}{S} to=commentary{M}C{E}{S} to=user{M}D"),
    ("plain", f"{M}Hi"), ("plain", f" to=self{M}Cut off"), ("plain", f" to=user{M}< |eom|> <atem:function_calls>"),
    ("cont", "ial more"), ("cont self", f"ought{E}{S} to=user{M}Done"), ("cont tools", "ial more"), ("cont self tools", f"ought{E}{w}"),
    ("one", first(w)), ("one", f" to=self{M}T{E}{S} to=commentary{M}Let me look.{E}{w}"), ("one", f" to=user{M}No tool is necessary."),
    ("one", f" to=user{M}Wait{E}{w}"), ("one", first(call("get_weather"))), ("one", first(call("get_weather", ("days", "1"), ("days", "-2")))),
    ("one", first(call("get_weather", ("city", "a &amp; b <x> </atem:par </atem:invoke>")))), ("one", first(call("get_weather", ("city", "")))),
    ("one", first(w)[:-60]), ("one", first(w)[:-35]), ("one", first(w)[:-10]), ("one", first(w)[:60]), ("one", first(w) + E),
    ("none", f" to=self{M}T{E}{S} to=user{M}Hi"),
    ("all", first(call("run", ("cmd", "ls -l | wc\n"), ("timeout", "-1.5e3"), ("env", "{\"A\": \"</atem:x\", \"B\": \"è\"}"), ("args", "[\"a\", \"b\"]"), ("dry", "true"), ("u", "c"))) + E + call("now") + E + call("empty") + E + call("p0")),
    ("mixed", first(call("mixed", ("a", "12"), ("b", "null"), ("c", "{\"k\": 1}"), ("d", "{\"x\": 4}"), ("a\"b]", "5"), ("e", "\"free\"")))),
    ("required", f" to=self{M}T{E}{w}{E}{call('now')}"), ("serial", first(w)), ("named", first(call("now"))), ("int", first(call("only_int", ("n", "42")))),
    ("schema", f" to=self{M}T{E}{S} to=user{M}{{\"name\": \"Zoë \\\"x\", \"age\": 3}}"), ("schema", f"{M}```json\n{{\"name\": \"`a` \", \"age\": 3, \"tags\": [\"a\", \"b\"]}}\n```"),
    ("schema", f" to=user{M}{{\"name\": \"cut"), ("schema array", f" to=user{M}[{{\"name\": \"A\", \"age\": 1}}]"), ("json_object", f" to=user{M}{{\"a\": [1, 2.5, null, {{}}]}}"),
    ("schema enum", f" to=user{M}\"yes\""), ("schema cont", "nn\", \"age\": 7}"),
]
LENIENT = [("schema tools", first(w)), ("schema tools", f" to=user{M}{{\"name\": \"A\", \"age\": 1}}"), ("plain", f" to=foo{M}x"), ("plain", "Hello"), ("none", first(w)), ("required", f" to=self{M}T{E}{S} to=commentary{M}C{E}{w}")]

bad = []
def eq(what, a, b):
    if a != b:
        i = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b))) if isinstance(a, (str, list)) and isinstance(b, (str, list)) else 0
        bad.append(what)
        print(f"DIFF {what} at {i}:\n   xtx {str(a[max(0, i - 60):i + 160] if isinstance(a, str) else a[i:i + 2] if isinstance(a, list) else a)!r}\n   ref {str(b[max(0, i - 60):i + 160] if isinstance(b, str) else b[i:i + 2] if isinstance(b, list) else b)!r}")


names = list(BODIES)
ref = jl(sh("tools/llama_chat_oracle_up.sh", "apply-cases", dump("bodies.json", [BODIES[n] for n in names])))
got = jl(sh("./run.sh", "./target/release/xtx", "muse-parse", MODEL, "--cases", dump("cases.json", [{"body": BODIES[n]} for n in names])))
assert len(ref) == len(got) == len(names), (len(ref), len(got), len(names))
for n, r, g in zip(names, ref, got):
    eq(f"body {n}: error", "error" in g, "error" in r)
    if "error" in r or "error" in g:
        print(f"  body {n}: ref {r.get('error', '-')[:90]!r}, xtx {g.get('error', '-')[:90]!r}")
        continue
    if n in OWN: r["grammar"] = g["grammar"]  # the token sets below use the grammar of xtx in both engines
    for k in ("prompt", "grammar", "prefill"): eq(f"body {n}: {k}", g[k], r[k])
by = dict(zip(names, ref))
got = jl(sh("./run.sh", "./target/release/xtx", "muse-parse", MODEL, "--cases", dump("cases.json", [{"body": BODIES[n], "text": t} for n, t in TEXTS + LENIENT])))
keys = ("reasoning_content", "content", "tool_calls")
pick = lambda m: {k: m[k] for k in keys} if "error" not in m else m
steps, fixture = 0, []
for (n, t), g in zip(TEXTS, got):
    r = [pick(m) for m in jl(sh("tools/llama_chat_oracle_up.sh", "parse", dump("body.json", BODIES[n]), dump("text.txt", t), "stream"))]
    steps += len(r)
    fixture.append({"body": n, "text": t, "final": r[-1]})
    eq(f"text {n} {t[:50]!r}: steps", [pick(m) for m in g["steps"]], r[:-1])
    eq(f"text {n} {t[:50]!r}: final", pick(g["final"]), r[-1])
for (n, t), g in zip(LENIENT, got[len(TEXTS):]): print(f"  lenient {n} {t[:40]!r}: {json.dumps(pick(g['final']))}")
ids = {t: json.loads(x) for t, x in zip([t for _, t in TEXTS], sh("tools/llama_chat_oracle_up.sh", "tokenize", dump("texts.json", [t for _, t in TEXTS])).splitlines())}
masks = 0
for n in {n for n, _ in TEXTS if by[n].get("grammar")}:
    spec = dump("mask.json", {"grammar": by[n]["grammar"], "prefill": by[n]["prefill"], "seqs": [ids[t] for m, t in TEXTS if m == n]})
    a = [x for x in sh("tools/llama_chat_oracle_up.sh", "mask", spec).splitlines() if x.startswith("seq")]
    b = [x for x in sh("./run.sh", "./target/release/xtx", "grammar-test", MODEL, "--spec", spec).splitlines() if x.startswith("seq")]
    masks += len(a)
    eq(f"masks {n}", b, a)
    for x in a:
        if "rejected" in x or "threw" in x: print(f"  {n}: {x}")
if "--write" in sys.argv and not bad:
    keep = ("one", "all", "serial", "schema", "json_object")
    used = {c["body"] for c in fixture} | set(keep)
    with open("tests/ref/muse/tool_cases.json", "w") as f:
        json.dump({"generator": "tools/muse/check_tools.py --write (llama.cpp upstream master)", "bodies": {n: BODIES[n] for n in names if n in used},
                   "grammars": {n: by[n]["grammar"] for n in keep}, "texts": fixture}, f, ensure_ascii=False, indent=0)
        f.write("\n")
print(f"{len(names)} bodies, {len(TEXTS)} texts ({steps} parser states), {masks} token sets: {'ALL EQUAL' if not bad else f'{len(bad)} DIFFERENT'}")
sys.exit(1 if bad else 0)

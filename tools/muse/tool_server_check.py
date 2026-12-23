#!/usr/bin/env python3
"""Tool calls, response_format and separate reasoning of a running `xtx serve` with Muse-Glimmer (HTTP only):
  python3 tools/muse/tool_server_check.py --url http://127.0.0.1:8094 [--samples 8]
Each case: the expected tools are called, the arguments are JSON with the required names and types, no message header in the
text. Greedy cases: the stream gives the same message. Then sampled requests (temperature 1). Exit status 0: all correct."""
import json, re, sys, urllib.request

a = sys.argv[1:]
opt = lambda n, d: a[a.index(n) + 1] if n in a else d
URL, N = opt("--url", "http://127.0.0.1:8094"), int(opt("--samples", "8"))
if ":8080" in URL: sys.exit("port 8080 is the service port")
PY = {"string": str, "integer": int, "number": (int, float), "boolean": bool, "array": list, "object": dict}
def fn(name, desc, props, req): return {"type": "function", "function": {"name": name, "description": desc, "parameters": {"type": "object", "properties": props, "required": req}}}
T = [fn("get_weather", "Current weather of one city", {"city": {"type": "string"}, "days": {"type": "integer", "description": "forecast days"}}, ["city"]),
     fn("write_file", "Write a text file", {"path": {"type": "string"}, "content": {"type": "string"}, "overwrite": {"type": "boolean"}}, ["path", "content"]),
     fn("create_event", "Create a calendar event", {"title": {"type": "string"}, "start": {"type": "string", "description": "ISO 8601"}, "minutes": {"type": "integer"},
        "guests": {"type": "array", "items": {"type": "string"}}, "options": {"type": "object", "properties": {"remind": {"type": "boolean"}, "color": {"type": "string"}}}}, ["title", "start", "guests"])]
BY = {t["function"]["name"]: t["function"]["parameters"] for t in T}
bad = []


def req(b, stream=False):
    b = {"temperature": 0, "max_tokens": 3000, "reasoning_effort": "low", **b, "stream": stream}
    r = urllib.request.urlopen(urllib.request.Request(URL + "/v1/chat/completions", json.dumps(b).encode(), {"Content-Type": "application/json"}), timeout=600)
    if not stream:
        j = json.loads(r.read()); c = j["choices"][0]; m = c["message"]
        return m.get("reasoning_content") or "", m.get("content") or "", [(t["function"]["name"], t["function"]["arguments"]) for t in m.get("tool_calls") or []], c["finish_reason"], j["timings"], m
    rs, ct, calls, fin = "", "", [], None
    for l in r:
        l = l.decode().strip()
        if not l.startswith("data:") or l.endswith("[DONE]"): continue
        for c in json.loads(l[5:]).get("choices", []):
            d = c["delta"]; rs += d.get("reasoning_content") or ""; ct += d.get("content") or ""; fin = c["finish_reason"] or fin
            for t in d.get("tool_calls") or []:
                while len(calls) <= t["index"]: calls.append(["", ""])
                calls[t["index"]][0] += t["function"].get("name") or ""; calls[t["index"]][1] += t["function"].get("arguments") or ""
    return rs, ct, [tuple(c) for c in calls], fin


def check(r, want):
    """errors of a message; want: the tool names in any order, [] = no call and a text"""
    rs, ct, calls, fin = r[:4]
    e = []
    if sorted(c[0] for c in calls) != sorted(want): e.append(f"calls {[c[0] for c in calls]}, expected {want}")
    if fin != ("tool_calls" if want else "stop"): e.append(f"finish {fin}")
    if not want and not ct.strip(): e.append("no text")
    for t, bad_text in (rs, r"<\|| to=(self|user|commentary)|[\ufdd0-\ufdef]"), (ct, r"<\||<atem:| to=(self|user|commentary)|[\ufdd0-\ufdef]"):   # the reasoning can quote the markup
        x = re.search(bad_text, t)
        if x: e.append(f"a header or markup in the text: {t[max(0, x.start() - 80):x.end() + 40]!r}")
    for n, s in calls:
        try: v = json.loads(s)
        except ValueError: e.append(f"{n}: arguments are not JSON: {s[:120]}"); continue
        p = BY[n]
        e += [f"{n}: no {k}" for k in p["required"] if k not in v]
        e += [f"{n}.{k}: {type(x).__name__}, expected {p['properties'].get(k, {}).get('type')}" for k, x in v.items() if k not in p["properties"] or not isinstance(x, PY[p["properties"][k]["type"]])]
    return e
def report(name, e, r):
    if e: bad.append(name)
    print(f"[{'FAIL' if e else 'PASS'}] {name}: {'; '.join(e) or ', '.join(f'{n}({s[:150]})' for n, s in r[2]) or r[1][:110]!r} | reasoning {len(r[0])} chars", flush=True)


U = lambda t: {"role": "user", "content": t}
W = "What is the weather in Paris right now?"
CODE = "Write the file demo.html with exactly these two lines:\n<a href=\"x\">1 < 2 && 'q'</a>\n<b>C:\\\\temp</b> end"
CASES = [
    ("no tools", {"messages": [U("Name the capital of Italy in one short sentence.")]}, []),
    ("one call", {"messages": [U(W)], "tools": T}, ["get_weather"]),
    ("two calls", {"messages": [U("Compare the weather in Paris and in Rome now. Ask for both cities at the same time.")], "tools": T}, ["get_weather"] * 2),
    ("typed arguments", {"messages": [U("Create the event 'Review' on 2027-01-15 at 10:00, 45 minutes, guests anna and luca, with a reminder and the color red.")], "tools": T}, ["create_event"]),
    ("text argument", {"messages": [U(CODE)], "tools": T}, ["write_file"]),
    ("no call necessary", {"messages": [U("What is 12 * 12? Answer with the number only.")], "tools": T}, []),
    ("required", {"messages": [U(W)], "tools": T, "tool_choice": "required", "parallel_tool_calls": False}, ["get_weather"]),
    ("required, 2 tools fit", {"messages": [U("Save the text hello in a.txt.")], "tools": T, "tool_choice": "required"}, ["write_file"]),
    ("named", {"messages": [U("Hello!")], "tools": T, "tool_choice": {"type": "function", "function": {"name": "get_weather"}}, "parallel_tool_calls": False}, ["get_weather"]),
    ("none", {"messages": [U(W)], "tools": T, "tool_choice": "none"}, []),
]
for name, b, want in CASES:
    r = req(b)
    e = check(r, want)
    if req(b, True) != r[:4]: e.append("the stream gives a different message")
    if name == "text argument" and r[2] and json.loads(r[2][0][1]).get("content", "").rstrip("\n") != CODE.split("\n", 1)[1]: e.append(f"content changed: {r[2][0][1]}")
    report(name, e, r)
    print(f"       {r[4]['predicted_n']} tokens, {r[4]['predicted_per_second']:.1f} tok/s")
    if name == "two calls" and not e:   # the results go back, the model answers
        m = r[5]
        res = [{"role": "tool", "tool_call_id": t["id"], "content": json.dumps({"temp_c": 7 if "Paris" in t["function"]["arguments"] else 15, "sky": "rain"})} for t in m["tool_calls"]]
        r = req({"messages": b["messages"] + [m] + res, "tools": T})
        e = check(r, [])
        if not ("7" in r[1] and "15" in r[1]): e.append(f"the answer does not use the results: {r[1]!r}")
        report("answer after the results", e, r)
        print(f"       prompt {r[4]['prompt_n']} new, {r[4]['cache_n']} from the cache")
PERSON = {"type": "object", "properties": {"name": {"type": "string"}, "born": {"type": "integer"}, "fields": {"type": "array", "items": {"enum": ["physics", "chemistry", "music"]}}}, "required": ["name", "born", "fields"], "additionalProperties": False}
def rf(schema): return {"response_format": {"type": "json_schema", "json_schema": {"name": "r", "strict": True, "schema": schema}}}
def person(v): return "Curie" in v.get("name", "") and v.get("born") == 1867 and set(v["fields"]) == {"physics", "chemistry"}
Q = [U("Who was Marie Curie? Give the name, the year of birth and the fields of her Nobel prizes.")]
FORMATS = [("schema", {"messages": Q, **rf(PERSON)}, person), ("schema enum", {"messages": [U("Is 91 a prime number?")], **rf({"enum": ["yes", "no"]})}, lambda v: v == "no"),
           ("json_object", {"messages": [U("Give the capitals of Italy and France as a JSON object, country to capital.")], "response_format": {"type": "json_object"}}, lambda v: isinstance(v, dict) and "Rome" in str(v) and "Paris" in str(v)),
           ("schema, tools", {"messages": Q, "tools": T, **rf(PERSON)}, person)]
def json_case(name, b, ok, stream):
    r = req(b)
    e = check(r, [])
    try:
        if not ok(json.loads(r[1])): e.append(f"wrong value {r[1]!r}")
    except (ValueError, AttributeError, KeyError) as x: e.append(f"{type(x).__name__}: {x}")
    if stream and req(b, True) != r[:4]: e.append("the stream gives a different message")
    report(name, e, r)
for c in FORMATS: json_case(*c, True)
name, b, want = "schema, tools, a call", {"messages": [U(W)], "tools": T, **rf(PERSON)}, ["get_weather"]
r = req(b)
report(name, check(r, want), r)
for i in range(N // 3):
    name, b, ok = FORMATS[i % 3]
    json_case(f"sampled {i} {name}", {**b, "temperature": 1.0, "seed": 300 + i}, ok, False)
for i in range(N):
    name, b, want = [c for c in CASES if c[2]][i % 7]
    r = req({**b, "temperature": 1.0, "seed": 100 + i, "reasoning_effort": "low"})
    report(f"sampled {i} {name}", check(r, want), r)
print(f"MUSE TOOL CHECK {'PASS' if not bad else 'FAIL: ' + ', '.join(bad)}")
sys.exit(1 if bad else 0)

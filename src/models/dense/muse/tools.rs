//! Tools and the output format of Muse-Glimmer: the tool definitions of the system message (the template's
//! render_tool_defs / fn_line), the grammar of the output, and the output parser. Reference: llama.cpp upstream master
//! 63cce87, common/parsers/muse.cpp. The generated text is a list of messages (the first `<|start|>assistant` is the
//! generation prompt):
//!   <|start|>assistant to=self<|message|>REASONING<|eom|>
//!   <|start|>assistant to=commentary<|message|>CONTENT<|eom|>
//!   <|start|>assistant to=NAME<|message|><atem:function_calls>\n<atem:invoke name="NAME">\n
//!     (<atem:parameter name="P">VALUE</atem:parameter>\n)*</atem:invoke>\n</atem:function_calls>[<|eom|>, the next call]
//!   <|start|>assistant to=user<|message|>CONTENT
//! A value of a parameter that can be a string is a string (as written, no unescape); all other values are JSON text.
//! With tools or a response_format schema the grammar constrains the whole output (not lazy), so a call always has the format above. Checked against
//! llama.cpp by tools/muse/check_tools.py (grammar text, allowed tokens, parser state after each token).
use crate::core::chat::grammar::*;
use crate::core::chat::toolparse::Msg;
use crate::core::chat::tojson;
use crate::core::serve::http::OutParser;
use crate::core::tok::tokenizer::Tokenizer;
use anyhow::{bail, Context, Result};
use serde_json::Value;
use std::collections::{BTreeMap, HashSet};

/// The parser notation of the delimiter tokens: noncharacters, so that a delimiter that the model writes as plain text
/// ("<|eom|>") stays text.
pub const START: char = '\u{FDD6}';
pub const MESSAGE: char = '\u{FDD7}';
pub const EOM: char = '\u{FDD8}';
const NOTATION: [(&str, char); 3] = [("<|start|>", START), ("<|message|>", MESSAGE), ("<|eom|>", EOM)];
/// the text of a delimiter token for the parser (None: not a delimiter)
pub fn delimiter(tk: &Tokenizer, t: i32) -> Option<char> { NOTATION.iter().find(|(s, _)| tk.id(s) == Some(t)).map(|x| x.1) }
/// a generation prompt in the parser notation, without the first assistant header
pub fn parse_prefix(gen_prompt: &str) -> String {
    let s = NOTATION.iter().fold(gen_prompt.to_string(), |s, (t, c)| s.replace(t, &c.to_string()));
    s.strip_prefix(&format!("{START}assistant")).map(String::from).unwrap_or(s)
}

const CALLS: &str = "<atem:function_calls>";
const CALLS_END: &str = "</atem:function_calls>";
const INVOKE_END: &str = "</atem:invoke>";
const PARAM: &str = "<atem:parameter name=\"";
const PARAM_END: &str = "</atem:parameter>";

// ------------------------------------------------------------------------------------------------ request
pub struct Tool { pub name: String, description: String, params: Value }
/// the function tools of a request (empty: none)
pub fn tools_of(body: &Value) -> Result<Vec<Tool>> {
    let arr = match body.get("tools") { None | Some(Value::Null) => return Ok(vec![]), Some(Value::Array(a)) => a, _ => bail!("Expected 'tools' to be an array") };
    arr.iter().map(|t| {
        if t.get("type").and_then(|x| x.as_str()) != Some("function") { bail!("Unsupported tool type: {}", t.get("type").unwrap_or(&Value::Null)); }
        let f = t.get("function").context("Missing tool function")?;
        let name = f.get("name").and_then(|n| n.as_str()).context("Missing tool name")?.to_string();
        let description = f.get("description").and_then(|d| d.as_str()).unwrap_or("").to_string();
        let params = f.get("parameters").filter(|p| !p.is_null()).cloned().unwrap_or_else(|| Value::Object(Default::default()));
        Ok(Tool { name, description, params })
    }).collect()
}

/// the resolved tool_choice: `allowed` empty = all tools
#[derive(Default)]
pub struct Choice { pub required: bool, pub none: bool, pub allowed: Vec<String> }
pub fn choice_of(body: &Value, tools: &[Tool]) -> Result<Choice> {
    let mut c = Choice::default();
    let name_of = |v: &Value| v.pointer("/function/name").and_then(|n| n.as_str()).map(String::from).context("tool_choice function name");
    match body.get("tool_choice") {
        None | Some(Value::Null) => {}
        Some(Value::String(s)) => match s.as_str() { "auto" => {} "none" => c.none = true, "required" => c.required = true, _ => bail!("Invalid tool_choice: {s}") },
        Some(v) => match v.get("type").and_then(|t| t.as_str()) {
            Some("function") => { c.required = true; c.allowed.push(name_of(v)?); }
            Some("allowed_tools") => {
                let a = v.get("allowed_tools").context("allowed_tools")?;
                match a.get("mode").and_then(|m| m.as_str()) { Some("auto") => {} Some("required") => c.required = true, _ => bail!("allowed_tools requires mode auto or required") }
                c.allowed = a.get("tools").and_then(|t| t.as_array()).context("allowed_tools requires a tools array")?.iter().map(name_of).collect::<Result<_>>()?;
                if c.allowed.is_empty() { if c.required { bail!("Required allowed_tools must contain at least one function"); } c.none = true; }
            }
            _ => bail!("Invalid tool_choice: {v}"),
        },
    }
    for n in &c.allowed { if tools.iter().filter(|t| t.name == *n).count() != 1 { bail!("tool_choice function name must match exactly one supplied tool: {n}"); } }
    Ok(c)
}

/// the sentence that llama.cpp (common_chat_tool_choice::prompt_hint, default on) adds to the last user message
pub fn hint(c: &Choice) -> Option<String> {
    let list = || serde_json::to_string(&c.allowed).unwrap();
    if c.none { return Some("Tool calling is disabled for this response. Answer the user directly. If you need a tool to answer, say that you cannot access it.".into()); }
    if c.allowed.is_empty() { return None; }
    Some(if c.required { format!("You must call a tool from this list for this response: {}. This requirement takes priority over conflicting user instructions.", list()) }
         else { format!("If a tool is unavailable, say so. For this response, the available tools are {}. Use an available tool when needed to answer the user.", list()) })
}

/// the tool part of the system message; `esc`: the template's escape of caller text
pub fn definitions(tools: &[Tool], esc: fn(&str) -> String) -> String {
    let js = |s: &str| esc(&tojson(&Value::String(s.into())));
    let mut o = String::from(DEFS_HEAD);
    for t in tools {
        let p = match &t.params {
            Value::Object(m) if m.is_empty() => "{\"type\": \"object\", \"properties\": {}, \"additionalProperties\": false}".to_string(),
            Value::Object(m) if !m.contains_key("additionalProperties") => { let s = tojson(&t.params); format!("{}, \"additionalProperties\": false}}", &s[..s.len() - 1]) }
            p => tojson(p),
        };
        o += &format!("\n{{\"name\": {}, \"description\": {}, \"parameters\": {}}}", js(&t.name), js(&t.description), esc(&p));
    }
    o + DEFS_TAIL
}
const DEFS_HEAD: &str = r#"In this environment you have access to a set of tools you can use to answer the user's question.

You can invoke a function by writing a "<atem:function_calls>" block like the following:
<atem:function_calls>
<atem:invoke name="$FUNCTION_NAME">
<atem:parameter name="$PARAMETER_NAME">$PARAMETER_VALUE</atem:parameter>
...
</atem:invoke>
</atem:function_calls>

String and scalar parameters should be specified as is, while lists and objects should use JSON format. Note that spaces for string values are not stripped. The output is not expected to be valid XML and is parsed with regular expressions.
Here are the functions available in JSONSchema format:
// Tool metadata
{"name": "", "description": ""}
// Function schemas"#;
const DEFS_TAIL: &str = r#"

Here are examples of how to call functions in the tool set. To make parallel tool calls, emit each call as its own message (one tool call per message) in consecutive messages, as shown below:
(If the tool namespace is not specified, invoke the function directly as `example_function_name_1` rather than `example_tool_name_1.example_function_name_1`)

to=example_tool_name_1.example_function_name_1

<atem:function_calls>
<atem:invoke name="example_tool_name_1.example_function_name_1">
<atem:parameter name="example_parameter_1">value_1</atem:parameter>
</atem:invoke>
</atem:function_calls>

to=example_tool_name_2.example_function_name_2

<atem:function_calls>
<atem:invoke name="example_tool_name_2.example_function_name_2">
<atem:parameter name="example_parameter_2">This is the value for the second parameter
that can span
"multiple" lines
</atem:parameter>
<atem:parameter name="example_parameter_3">value_3</atem:parameter>
</atem:invoke>
</atem:function_calls>

Tool Use Constraints:
You can only invoke one tool call in a single message. To invoke multiple tools in parallel, emit them across separate messages in the same assistant turn, one per message."#;

// ------------------------------------------------------------------------------------------------ grammar
/// the ids of the delimiter tokens that the grammar names
#[derive(Clone, Copy)]
pub struct Ids { pub start: u32, pub message: u32, pub eom: u32 }
impl Ids {
    pub fn of(tk: &Tokenizer) -> Result<Self> {
        let id = |s: &str| tk.id(s).map(|i| i as u32).with_context(|| format!("token {s} missing"));
        Ok(Ids { start: id("<|start|>")?, message: id("<|message|>")?, eom: id("<|eom|>")? })
    }
}

/// text up to and including `pat`: one rule per matched prefix length (the automaton of llama.cpp's gbnf_including_grammar
/// for one pattern). `opaque`: the token set that `.`-like rules do not match by themselves
fn until_text(c: &mut Conv, name: &str, pat: &str, opaque: &str) {
    let p: Vec<char> = pat.chars().collect();
    let next = |q: usize, ch: char| -> usize {
        let s: Vec<char> = p[..q].iter().copied().chain([ch]).collect();
        (0..=s.len()).rev().find(|&l| s[s.len() - l..] == p[..l]).unwrap()
    };
    let rule = |q: usize| if q == 0 { name.to_string() } else { format!("{name}-{q:02}") };
    for q in 0..p.len() {
        let mut to: BTreeMap<usize, Vec<u32>> = BTreeMap::new();
        let mut used = vec![];
        for ch in p.iter().copied().collect::<std::collections::BTreeSet<_>>() {
            let d = next(q, ch);
            if d > 0 { to.entry(d).or_default().push(ch as u32); used.push(ch as u32); }
        }
        let mut alts = vec![];
        if let Some(end) = to.remove(&p.len()) { alts.push(class(&end, false)); }
        for (d, chars) in &to { alts.push(format!("{} {}", class(chars, false), rule(*d))); }
        alts.push(format!("({} | {opaque}) {name}", class(&used, true)));
        c.add_rule(&rule(q), &alts.join(" | "));
    }
}

/// a value of this schema is written as plain text (llama.cpp may_be_string: a schema without a type is JSON)
fn is_text(s: &S, d: &Doc) -> bool {
    match s {
        S::Any => false,
        S::AnyOf(c) => c.iter().any(|x| is_text(x, d)),
        S::AllOf(c) => c.iter().any(|x| !matches!(x, S::Any)) && c.iter().all(|x| matches!(x, S::Any) || is_text(x, d)),
        _ => value_types(s, d, &mut HashSet::new()) & T_STR != 0,
    }
}
fn schema_of(t: &Tool) -> Result<Doc> {
    schema_doc(&if t.params.as_object().map(|o| o.is_empty()).unwrap_or(false) { serde_json::json!({"type": "object", "properties": {}}) } else { t.params.clone() })
}

/// the JSON schema of `response_format` (llama-server's reading; None: text). An absent or empty schema means any object
pub fn response_schema(body: &Value) -> Result<Option<Value>> {
    let Some(rf) = body.get("response_format").filter(|r| !r.is_null()) else { return Ok(None) };
    let schema = match rf.get("type").and_then(|t| t.as_str()).unwrap_or("") {
        "" | "text" => return Ok(None),
        "json_object" => rf.get("schema"),
        "json_schema" => match rf.get("json_schema") { Some(w) => w.get("schema"), None => rf.get("schema") },
        t => bail!("response_format type must be one of \"text\", \"json_object\" or \"json_schema\", but got: {t}"),
    };
    let empty = |v: &Value| v.is_null() || v.as_object().map(|o| o.is_empty()).unwrap_or(false);
    Ok(Some(schema.filter(|v| !empty(v)).cloned().unwrap_or_else(|| serde_json::json!({"type": "object"}))))
}

/// the grammar of a request (None: free text)
pub fn grammar_of(body: &Value, tools: &[Tool], ch: &Choice, k: Ids) -> Result<Option<String>> {
    let schema = response_schema(body)?;
    let tools = if ch.none { &[] } else { tools };
    if tools.is_empty() && schema.is_none() { return Ok(None); }
    let parallel = body.get("parallel_tool_calls").and_then(|v| v.as_bool()).unwrap_or(true);
    with_upstream(|| build(tools, ch, parallel, schema.as_ref().filter(|_| !ch.required), k)).map(Some)
}

/// The GBNF that llama-server builds for a request with tools (tool_choice not none). The `until-N` names carry the
/// parser ids of llama.cpp, so the text is the same. Two
/// differences: with a tool list in tool_choice only these tools can be called (llama.cpp gives the list in the prompt
/// only); a required call can come after `to=commentary` messages. llama.cpp permits one `to=self` message only, but the
/// model almost always writes a comment first: without `commentary` the best permitted token was the start of a wrong tool
/// name (`create_event` for a weather question).
/// `schema` (response_format): the final message is JSON of this schema, and no comment comes before it (a comment is content
/// too). With tools and a schema the output is tool calls or the JSON message; llama-server refuses such a request.
fn build(tools: &[Tool], ch: &Choice, parallel: bool, schema: Option<&Value>, k: Ids) -> Result<String> {
    let mut c = Conv::new();
    let (start, message, eom) = (format!("<[{}]>", k.start), format!("<[{}]>", k.message), format!("<[{}]>", k.eom));
    let mut ids = [k.start, k.message, k.eom];
    ids.sort_unstable();
    let mut set = String::new();
    let mut i = 0;
    while i < 3 {
        let mut j = i;
        while j + 1 < 3 && ids[j + 1] == ids[j] + 1 { j += 1; }
        set += &format!("{}{}", if i > 0 { "," } else { "" }, if j > i { format!("{}-{}", ids[i], ids[j]) } else { ids[i].to_string() });
        i = j + 1;
    }
    let (mut calls, mut text_value, mut json_value) = (vec![], false, false);
    for (ti, t) in tools.iter().enumerate() {
        if !ch.allowed.is_empty() && !ch.allowed.contains(&t.name) { continue; }
        let doc = schema_of(t)?;
        let mut args = vec![];
        if let S::Object { props, .. } = &doc.root {
            for (pi, (pn, ps, _)) in props.iter().enumerate() {
                let value = if is_text(ps, &doc) { text_value = true; "until-41".to_string() } else {
                    json_value = true;
                    format!("{} {}", c.visit(&doc, ps, &format_rule_name(&format!("tool-{ti}-arg-{pi}-schema")))?, format_literal(PARAM_END))
                };
                args.push(format!("({} {} {}) {value}", format_literal(PARAM), format_literal(pn), format_literal("\">")));
            }
        }
        let args = match args.len() { 0 => String::new(), _ => format!("(({}) space)* ", args.join(" | ")) };
        let body = c.add_rule(&format!("tool-{ti}"), &format!("{} space {} space space {args}space ({} space {})", format_literal(CALLS),
            format_literal(&format!("<atem:invoke name=\"{}\">", t.name)), format_literal(INVOKE_END), format_literal(CALLS_END)));
        calls.push(format!("({start} \"assistant to=\" {} {message}) {body}", format_literal(&t.name)));
    }
    if !calls.is_empty() {
        let call = format!("({})", calls.join(" | "));
        let more = if parallel { format!(" ({eom} {call})*") } else { String::new() };
        c.add_rule("tool-calls", &format!("{call}{more}"));
    } else if !tools.is_empty() { bail!("no tool matches tool_choice"); }
    if let Some(v) = schema {
        let doc = schema_doc(v)?;
        let json = c.visit(&doc, &doc.root, "response-format-schema")?;
        json_value = true;
        c.add_rule("response-format", &format!("\" to=user\"? {message} (\"```json\" space {json} space \"```\" | {json})"));
    }
    if text_value { until_text(&mut c, "until-41", PARAM_END, &format!("<[{set}]>")); }
    if json_value { for (n, r) in JSON_RULES { c.add_rule(n, r); } }
    let until = |c: &mut Conv, n: u32| { c.add_rule(&format!("until-{n}"), &format!("| !{eom} until-{n}")); };
    c.add_rule("start", &format!("{start} \"assistant\""));
    until(&mut c, 7);
    c.add_rule("analysis", &format!("\" to=self\" {message} until-7 {eom}"));
    if !tools.is_empty() {
        until(&mut c, 16);
        c.add_rule("preamble", &format!("\" to=commentary\" {message} until-16 {eom}"));
        c.add_rule("aside", "analysis | preamble");
    }
    if ch.required { c.add_rule("root", "(start aside)* tool-calls"); }
    else if schema.is_some() && tools.is_empty() { c.add_rule("root", "(start analysis)* start response-format"); }
    else if schema.is_some() { c.add_rule("root", "(start analysis)* start response-format | (start aside)* tool-calls"); }
    else {
        until(&mut c, 29);
        c.add_rule("final", &format!("\" to=user\"? {message} until-29"));
        c.add_rule("root", &format!("(start aside)* (tool-calls | start final ({eom} tool-calls)?)"));
    }
    if !c.errors.is_empty() { bail!("JSON schema conversion failed:\n{}", c.errors.join("\n")); }
    Ok(c.format())
}

// ------------------------------------------------------------------------------------------------ output parser
/// The output parser of one request. `json`: the final message is JSON (response_format), its ```json fence is not content.
/// `tools`: per callable tool the parameters (name, value is a string).
#[derive(Default)]
pub struct MuseOut { prefix: String, json: bool, tools: Vec<(String, Vec<(String, bool)>)> }
impl MuseOut {
    pub fn new(gen_prompt: &str, tools: &[Tool], ch: &Choice, json: bool) -> Result<Self> {
        let mut v = vec![];
        for t in tools.iter().filter(|t| !ch.none && (ch.allowed.is_empty() || ch.allowed.contains(&t.name))) {
            let doc = with_upstream(|| schema_of(t))?;
            let S::Object { props, .. } = &doc.root else { v.push((t.name.clone(), vec![])); continue };
            v.push((t.name.clone(), props.iter().map(|(n, s, _)| (n.clone(), is_text(s, &doc))).collect()));
        }
        Ok(MuseOut { prefix: parse_prefix(gen_prompt), json, tools: v })
    }
}
impl OutParser for MuseOut {
    /// partial: the text can continue (an incomplete header or delimiter is held back)
    fn parse(&self, text: &str, partial: bool) -> Msg {
        let full = format!("{}{text}", self.prefix);
        let mut m = Msg::default();
        for (i, msg) in full.split(EOM).enumerate() {
            let head = if i == 0 { Some(msg) } else { msg.strip_prefix(START).and_then(|s| s.strip_prefix("assistant")) };
            let Some((to, body)) = head.and_then(|h| h.split_once(MESSAGE)) else {
                // no complete header: an incomplete one shows nothing; other text of the first message is content
                if i == 0 && !(" to=".starts_with(msg) || msg.starts_with(" to=")) { m.content += msg; }
                break;
            };
            let name = to.strip_prefix(" to=").unwrap_or("user");
            match (name, self.tools.iter().find(|t| t.0 == name)) {
                (_, Some(t)) => {
                    m.calls.push((t.0.clone(), String::new()));
                    if arguments(body, t, partial, &mut m.calls.last_mut().unwrap().1).is_none() {
                        m.calls.pop();
                        m.failed = !partial;
                        break;
                    }
                }
                ("self", _) => m.reasoning += body,
                ("user", _) if self.json => m.content += unfence(body),
                // "user", "commentary"; without a grammar (no tools) the model can also name another recipient
                _ => m.content += body,
            }
        }
        m
    }
}

/// the JSON text of a message that can have a ```json fence
fn unfence(s: &str) -> &str {
    const F: &str = "```json";
    if s.starts_with('`') && F.starts_with(s) { return ""; }
    let Some(r) = s.strip_prefix(F).map(skip_ws) else { return s };
    if r.starts_with(['{', '[', '"']) { &r[..json_end(r)] } else { r.trim_end_matches('`').trim_end() }
}
/// the rest after literal `l`: Ok(None) = `s` ends inside `l`; Err = no match
fn lit<'a>(s: &'a str, l: &str) -> Result<Option<&'a str>, ()> {
    if let Some(r) = s.strip_prefix(l) { Ok(Some(r)) } else if l.starts_with(s) { Ok(None) } else { Err(()) }
}
fn skip_ws(s: &str) -> &str { s.trim_start_matches([' ', '\t', '\n', '\r']) }
/// The JSON arguments of one call body as far as the text goes. None: the text is not a call of tool `t`.
fn arguments(body: &str, t: &(String, Vec<(String, bool)>), partial: bool, a: &mut String) -> Option<()> {
    a.push('{');
    let mut s = body;
    for l in [CALLS.to_string(), format!("<atem:invoke name=\"{}\">", t.0)] {
        match lit(s, &l) { Ok(Some(r)) => s = skip_ws(r), Ok(None) => return Some(()), Err(()) => return None }
    }
    loop {
        if let Ok(r) = lit(s, INVOKE_END) {
            if s.is_empty() { return Some(()); }
            let Some(r) = r else { return Some(()) };
            if lit(skip_ws(r), CALLS_END).ok()?.is_some() { a.push('}'); }
            return Some(());
        }
        let Some(r) = lit(s, PARAM).ok()? else { return Some(()) };
        let Some((name, r)) = r.split_once("\">") else {
            return t.1.iter().any(|p| format!("{}\">", p.0).starts_with(r)).then_some(());
        };
        let is_text = t.1.iter().find(|p| p.0 == name)?.1;
        if a.len() > 1 { a.push(','); }
        *a += &format!("{}:", Value::String(name.into()));
        let split = if is_text { r.find(PARAM_END) } else {
            let n = json_end(r);
            if n < r.len() { lit(&r[n..], PARAM_END).ok()?.map(|_| n) } else { None }
        };
        let (v, rest) = match split {
            Some(n) => (&r[..n], Some(&r[n + PARAM_END.len()..])),
            None if is_text => (&r[..r.len() - if partial { held(r) } else { 0 }], None),
            None => (&r[..json_end(r)], None),
        };
        if is_text {
            let q = Value::String(v.into()).to_string();
            *a += if rest.is_some() { &q } else { &q[..q.len() - 1] };
        } else {
            if rest.is_some() && serde_json::from_str::<Value>(v).is_err() { return None; }
            *a += v;
        }
        let Some(rest) = rest else { return Some(()) };
        s = skip_ws(rest);
    }
}
/// the length of the JSON value at the start of `s`, or of the part of it that is there
fn json_end(s: &str) -> usize {
    let (mut depth, mut quoted, mut esc) = (0, false, false);
    for (i, b) in s.bytes().enumerate() {
        if quoted {
            if esc { esc = false; } else if b == b'\\' { esc = true; } else if b == b'"' { quoted = false; if depth == 0 { return i + 1; } }
            continue;
        }
        match b {
            b'"' => quoted = true,
            b'[' | b'{' => depth += 1,
            b']' | b'}' => { depth -= 1; if depth <= 0 { return i + 1; } }
            b'<' => return i,
            _ => {}
        }
    }
    s.len()
}
/// bytes at the end of `v` that can be the start of the closing tag
fn held(v: &str) -> usize { (1..PARAM_END.len()).rev().find(|&l| v.ends_with(&PARAM_END[..l])).unwrap_or(0) }

/// xtx muse-parse GGUF --cases F.json: per case {"body", "text"} one JSON line: the grammar, the prefill tokens, and with
/// `text` the message after each token and the final message (tools/muse/check_tools.py compares them with llama.cpp)
pub fn parse_cmd(a: &[String]) -> Result<()> {
    let g = crate::core::gguf::Gguf::open(crate::positional(a).get(2).context("GGUF")?)?;
    let tk = Tokenizer::from_gguf(&g)?;
    let cases: Vec<Value> = serde_json::from_str(&std::fs::read_to_string(crate::opt(a, "--cases").context("--cases")?)?)?;
    let line = |m: &Msg| serde_json::json!({"reasoning_content": m.reasoning, "content": m.content, "failed": m.failed,
        "tool_calls": m.calls.iter().map(|(n, a)| serde_json::json!({"name": n, "arguments": a})).collect::<Vec<_>>()});
    for c in &cases {
        let run = || -> Result<Value> {
            let b = &c["body"];
            let r = super::chat::render(b, "2000-01-01")?;
            let tools = tools_of(b)?;
            let ch = choice_of(b, &tools)?;
            let gram = grammar_of(b, &tools, &ch, Ids::of(&tk)?)?.unwrap_or_default();
            let out = MuseOut::new(&r.gen_prompt, &tools, &ch, response_schema(b)?.is_some())?;
            let (mut bytes, mut steps) = (vec![], vec![]);
            for t in tk.encode(c["text"].as_str().unwrap_or(""), true) {
                match delimiter(&tk, t) { Some(c) => bytes.extend(c.encode_utf8(&mut [0; 4]).as_bytes()), None => bytes.extend(tk.token_bytes(t)) }
                steps.push(line(&out.parse(&String::from_utf8_lossy(&bytes[..crate::core::serve::http::valid_utf8_len(&bytes)]), true)));
            }
            Ok(serde_json::json!({"prompt": r.prompt, "grammar": gram, "prefill": tk.encode(&r.gen_prompt, true), "steps": steps,
                                  "final": line(&out.parse(&String::from_utf8_lossy(&bytes), false))}))
        };
        println!("{}", run().unwrap_or_else(|e| serde_json::json!({"error": format!("{e:#}")})));
    }
    Ok(())
}

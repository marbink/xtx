//! Chat prompt rendering for Qwen3.6 (qwen35moe): a hand-written equivalent of the GGUF's Jinja template
//! (tokenizer.chat_template, Unsloth variant with developer role / tool-call fixes) plus the input normalisation that
//! llama-server applies before rendering (common/chat.cpp, common/arg.cpp of the reference llama.cpp build):
//!   - preserve_thinking = true (llama-server default preserve_reasoning=true): every assistant turn keeps its
//!     <think> block, not only those after the last user query;
//!   - enable_thinking is always defined (default true); false -> empty think block in the generation prompt;
//!   - tool-call `arguments` given as a JSON string are parsed into an object;
//!   - a trailing assistant message is a continuation (prefill): messages[:-1] rendered without generation prompt,
//!     then "<|im_start|>assistant\n<think>\n" + reasoning [+ "\n</think>\n\n" + content].
//! Supported content: strings, typed parts with text/image/video, null. Checked against llama-server
//! /apply-template by tools/check_chat.py. Input = the OpenAI-style request body {messages, tools, chat_template_kwargs}.
use anyhow::{bail, Result};
use serde_json::Value;

const TOOLS_HEAD: &str = "# Tools\n\nYou have access to the following functions:\n\n<tools>";
const TOOLS_TAIL: &str = "\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n- Required parameters MUST be specified\n- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n</IMPORTANT>";

/// Python json.dumps(v, ensure_ascii=False) (separators ", " and ": "), as the template engine's tojson
pub fn tojson(v: &Value) -> String {
    match v {
        Value::Null => "null".into(),
        Value::Bool(b) => b.to_string(),
        Value::Number(n) => num_str(n),
        Value::String(s) => serde_json::to_string(s).unwrap(),
        Value::Array(a) => format!("[{}]", a.iter().map(tojson).collect::<Vec<_>>().join(", ")),
        Value::Object(o) => format!("{{{}}}", o.iter().map(|(k, v)| format!("{}: {}", serde_json::to_string(k).unwrap(), tojson(v))).collect::<Vec<_>>().join(", ")),
    }
}
fn num_str(n: &serde_json::Number) -> String {
    if let Some(i) = n.as_i64() { return i.to_string(); }
    if let Some(u) = n.as_u64() { return u.to_string(); }
    let f = n.as_f64().unwrap();
    if f.fract() == 0.0 && f.abs() < 1e16 { format!("{f:.1}") } else { format!("{f}") }
}
/// Jinja `| string` of a scalar (Python str())
fn py_str(v: &Value) -> String {
    match v {
        Value::Null => "None".into(),
        Value::Bool(b) => if *b { "True".into() } else { "False".into() },
        Value::Number(n) => num_str(n),
        Value::String(s) => s.clone(),
        _ => tojson(v),
    }
}
fn is_ws(c: char) -> bool { c.is_whitespace() || ('\x1c'..='\x1f').contains(&c) }
fn trim(s: &str) -> String { s.trim_matches(is_ws).to_string() }

fn render_content(c: Option<&Value>, is_system: bool) -> Result<String> {
    Ok(match c {
        None | Some(Value::Null) => String::new(),
        Some(Value::String(s)) => s.clone(),
        Some(Value::Array(items)) => {
            let mut o = String::new();
            for it in items {
                let has = |k: &str| it.get(k).is_some();
                let ty = it.get("type").and_then(|t| t.as_str()).unwrap_or("");
                if has("image") || has("image_url") || ty == "image" {
                    if is_system { bail!("System message cannot contain images."); }
                    o += "<|vision_start|><|image_pad|><|vision_end|>";
                } else if has("video") || ty == "video" {
                    if is_system { bail!("System message cannot contain videos."); }
                    o += "<|vision_start|><|video_pad|><|vision_end|>";
                } else if let Some(t) = it.get("text") {
                    o += &py_str(t);
                } else { bail!("Unexpected item type in content."); }
            }
            o
        }
        _ => bail!("Unexpected content type."),
    })
}

fn role(m: &Value) -> &str { m.get("role").and_then(|r| r.as_str()).unwrap_or("") }

/// Render the prompt for a request body. `add_generation_prompt` is ignored when the last message is an assistant
/// message (continuation, as llama-server).
pub fn render(body: &Value, add_generation_prompt: bool) -> Result<String> {
    let mut msgs: Vec<Value> = body.get("messages").and_then(|m| m.as_array()).cloned().unwrap_or_default();
    if msgs.is_empty() { bail!("No messages provided."); }
    let kw = body.get("chat_template_kwargs");
    let enable_thinking = kw.and_then(|k| k.get("enable_thinking")).and_then(|v| v.as_bool()).unwrap_or(true);
    let preserve = kw.and_then(|k| k.get("preserve_reasoning")).and_then(|v| v.as_bool()).unwrap_or(true);
    // normalisation: developer -> system, tool-call arguments string -> object, drop empty reasoning_content
    for m in msgs.iter_mut() {
        if role(m) == "developer" { m["role"] = "system".into(); }
        if let Some(tcs) = m.get_mut("tool_calls").and_then(|t| t.as_array_mut()) {
            for tc in tcs {
                if let Some(f) = tc.get_mut("function") {
                    if let Some(Value::String(s)) = f.get("arguments") { let v: Value = serde_json::from_str(s)?; f["arguments"] = v; }
                }
            }
        }
        if m.get("reasoning_content").map(|r| r.as_str() == Some("")).unwrap_or(false) { m.as_object_mut().unwrap().remove("reasoning_content"); }
    }
    let cont = if role(msgs.last().unwrap()) == "assistant" { msgs.pop() } else { None };
    let mut out = String::new();
    if !msgs.is_empty() { out = render_template(&msgs, body.get("tools"), cont.is_none() && add_generation_prompt, enable_thinking, preserve)?; }
    if let Some(m) = cont {
        let reasoning = m.get("reasoning_content").and_then(|r| r.as_str()).unwrap_or("").to_string();
        let content = render_content(m.get("content"), false)?;
        out += "<|im_start|>assistant\n<think>\n";
        out += &reasoning;
        if !(content.is_empty() && !reasoning.is_empty()) { out += "\n</think>\n\n"; out += &content; }
    }
    Ok(out)
}

fn render_template(msgs: &[Value], tools: Option<&Value>, add_gen: bool, enable_thinking: bool, preserve: bool) -> Result<String> {
    let mut o = String::new();
    let mut num_sys = 0;
    let mut merged = String::new();
    let is_sys = |m: &Value| role(m) == "system" || role(m) == "developer";
    if is_sys(&msgs[0]) {
        let first = trim(&render_content(msgs[0].get("content"), true)?);
        if msgs.len() > 1 && is_sys(&msgs[1]) {
            merged = format!("{first}\n{}", trim(&render_content(msgs[1].get("content"), true)?));
            num_sys = 2;
        } else { merged = first; num_sys = 1; }
    }
    match tools.and_then(|t| t.as_array()).filter(|t| !t.is_empty()) {
        Some(ts) => {
            o += "<|im_start|>system\n";
            o += TOOLS_HEAD;
            for t in ts { o += "\n"; o += &tojson(t); }
            o += "\n</tools>";
            o += TOOLS_TAIL;
            if !merged.is_empty() { o += "\n\n"; o += &merged; }
            o += "<|im_end|>\n";
        }
        None => if !merged.is_empty() { o += &format!("<|im_start|>system\n{merged}<|im_end|>\n"); },
    }
    // last user query that is not a tool response
    let mut last_q = msgs.len() as i64 - 1;
    for (i, m) in msgs.iter().enumerate().rev() {
        if role(m) == "user" {
            let c = trim(&render_content(m.get("content"), false)?);
            if !(c.starts_with("<tool_response>") && c.ends_with("</tool_response>")) { last_q = i as i64; break; }
        }
    }
    for (i, m) in msgs.iter().enumerate() {
        let r = role(m);
        if i < num_sys || r == "system" || r == "developer" { continue; }
        let mut content = trim(&render_content(m.get("content"), false)?);
        match r {
            "user" => o += &format!("<|im_start|>user\n{content}<|im_end|>\n"),
            "assistant" => {
                let mut reasoning = String::new();
                if let Some(Value::String(rc)) = m.get("reasoning_content") { reasoning = rc.clone(); }
                else if content.contains("</think>") {
                    let before = content.split("</think>").next().unwrap().trim_end_matches('\n');
                    reasoning = before.rsplit("<think>").next().unwrap().trim_start_matches('\n').to_string();
                    content = content.rsplit("</think>").next().unwrap().trim_start_matches('\n').to_string();
                }
                let reasoning = trim(&reasoning);
                if preserve || i as i64 > last_q {
                    o += &format!("<|im_start|>assistant\n<think>\n{reasoning}\n</think>\n\n{content}");
                } else {
                    o += &format!("<|im_start|>assistant\n{content}");
                }
                if let Some(tcs) = m.get("tool_calls").and_then(|t| t.as_array()).filter(|t| !t.is_empty()) {
                    for (j, tc) in tcs.iter().enumerate() {
                        let tc = tc.get("function").unwrap_or(tc);
                        let name = tc.get("name").map(py_str).unwrap_or_default();
                        if j == 0 {
                            if !trim(&content).is_empty() { o += &format!("\n\n<tool_call>\n<function={name}>\n"); }
                            else { o += &format!("<tool_call>\n<function={name}>\n"); }
                        } else { o += &format!("\n<tool_call>\n<function={name}>\n"); }
                        if let Some(Value::Object(args)) = tc.get("arguments") {
                            for (k, v) in args {
                                let vs = if v.is_object() || v.is_array() { tojson(v) } else { py_str(v) };
                                o += &format!("<parameter={k}>\n{vs}\n</parameter>\n");
                            }
                        }
                        o += "</function>\n</tool_call>";
                    }
                }
                o += "<|im_end|>\n";
            }
            "tool" => {
                if i > 0 && role(&msgs[i - 1]) != "tool" { o += "<|im_start|>user"; }
                o += &format!("\n<tool_response>\n{content}\n</tool_response>");
                if i + 1 == msgs.len() || role(&msgs[i + 1]) != "tool" { o += "<|im_end|>\n"; }
            }
            _ => {}
        }
    }
    if add_gen {
        o += "<|im_start|>assistant\n";
        o += if enable_thinking { "<think>\n" } else { "<think>\n\n</think>\n\n" };
    }
    Ok(o)
}

// ------------------------------------------------------------------------------------------------ tool text protection
// Reference llama-server (server-common.cpp "tool text" handling): special-token strings inside tool results and
// tool-call arguments (all protected strings), and the control-token strings inside assistant text, stay ordinary text:
// they are wrapped in two marks (U+FDD0 / U+FDD1) before the template runs, and the marked strings are tokenized
// without special tokens, cut after their first character (so no piece holds a whole one). A client's own marks are
// dropped first. Without this a "<|im_end|>" or "</tool_call>" quoted in a tool result would become a real token.
pub const MARK_OPEN: char = '\u{FDD0}';
pub const MARK_CLOSE: char = '\u{FDD1}';

pub struct Protect { pub all: Vec<String>, pub ctrl: Vec<String> }

impl Protect {
    /// server_tool_text_protected: CONTROL / UNKNOWN token texts, plus USER_DEFINED ones the template uses (all);
    /// CONTROL / UNKNOWN only (ctrl). Whitespace-only texts skipped; longest first, then lexicographic.
    pub fn new(tk: &crate::tokenizer::Tokenizer, template: &str) -> Self {
        let mut all = vec![]; let mut ctrl = vec![];
        for (i, t) in tk.tokens.iter().enumerate() {
            let ty = tk.types[i];
            let special = ty == 3 || ty == 2;
            if t.trim_matches([' ', '\t', '\r', '\n']).is_empty() { continue; }
            if special { all.push(t.clone()); ctrl.push(t.clone()); } else if ty == 4 && template.contains(t.as_str()) { all.push(t.clone()); }
        }
        let ord = |v: &mut Vec<String>| { v.sort_by(|a, b| b.len().cmp(&a.len()).then(a.cmp(b))); v.dedup(); };
        ord(&mut all); ord(&mut ctrl);
        Protect { all, ctrl }
    }
    fn at(list: &[String], s: &str, i: usize) -> usize { list.iter().find(|p| s[i..].starts_with(p.as_str())).map(|p| p.len()).unwrap_or(0) }
    pub(crate) fn mark(list: &[String], s: &str) -> String {
        let mut o = String::with_capacity(s.len());
        let mut i = 0;
        while i < s.len() {
            let l = Self::at(list, s, i);
            if l > 0 { o.push(MARK_OPEN); o += &s[i..i + l]; o.push(MARK_CLOSE); i += l; }
            else { let c = s[i..].chars().next().unwrap(); o.push(c); i += c.len_utf8(); }
        }
        o
    }
    pub(crate) fn strip(v: &mut Value) {
        match v {
            Value::String(s) => if s.contains([MARK_OPEN, MARK_CLOSE]) { *s = s.replace([MARK_OPEN, MARK_CLOSE], ""); },
            Value::Array(a) => a.iter_mut().for_each(Self::strip),
            Value::Object(o) => {
                // keys too (Qwen4 renders tool-call argument keys): rebuilt in order only when one holds a mark
                if o.keys().any(|k| k.contains([MARK_OPEN, MARK_CLOSE])) {
                    *o = std::mem::take(o).into_iter().map(|(k, v)| (k.replace([MARK_OPEN, MARK_CLOSE], ""), v)).collect();
                }
                o.values_mut().for_each(Self::strip)
            }
            _ => {}
        }
    }
    fn mark_strings(list: &[String], v: &mut Value) {
        match v {
            Value::String(s) => *s = Self::mark(list, s),
            Value::Array(a) => a.iter_mut().for_each(|x| Self::mark_strings(list, x)),
            Value::Object(o) => o.values_mut().for_each(|x| Self::mark_strings(list, x)),
            _ => {}
        }
    }
    /// the request body with the protected strings marked (tool_text_inputs, mode MARK)
    pub fn body(&self, body: &Value) -> Value {
        let mut b = body.clone();
        if let Some(t) = b.get_mut("tools") { Self::strip(t); }
        if let Some(ms) = b.get_mut("messages").and_then(|m| m.as_array_mut()) {
            for m in ms.iter_mut() {
                Self::strip(m);
                let r = role(m).to_string();
                let text_parts = |m: &mut Value, list: &[String]| {
                    match m.get_mut("content") {
                        Some(Value::String(s)) => *s = Self::mark(list, s),
                        Some(Value::Array(items)) => for it in items { if let Some(Value::String(t)) = it.get_mut("text") { *t = Self::mark(list, t); } },
                        _ => {}
                    }
                };
                if r == "tool" || r == "function" { text_parts(m, &self.all); }
                else if r == "assistant" {
                    text_parts(m, &self.ctrl);
                    if let Some(Value::String(s)) = m.get_mut("reasoning_content") { *s = Self::mark(&self.ctrl, s); }
                    if let Some(tcs) = m.get_mut("tool_calls").and_then(|t| t.as_array_mut()) {
                        for tc in tcs {
                            if let Some(a) = tc.get_mut("function").and_then(|f| f.get_mut("arguments")) {
                                match a { Value::String(s) => *s = Self::mark(&self.all, s), x => Self::mark_strings(&self.all, x) }
                            }
                        }
                    }
                }
            }
        }
        b
    }
    /// tool_text_tokenize: the marked prompt -> ids (marked strings as ordinary text, cut after their first character)
    pub fn encode(&self, tk: &crate::tokenizer::Tokenizer, prompt: &str) -> Vec<i32> {
        let mut out = vec![];
        let mut rest = prompt;
        while let Some(o) = rest.find(MARK_OPEN) {
            out.extend(tk.encode(&rest[..o], true));
            let b = o + MARK_OPEN.len_utf8();
            let e = rest[b..].find(MARK_CLOSE).map(|x| b + x).unwrap_or(rest.len());
            let s = &rest[b..e];
            let mut last = 0; let mut i = 0;
            while i < s.len() {
                if Self::at(&self.all, s, i) > 0 {
                    let cut = i + s[i..].chars().next().unwrap().len_utf8();
                    out.extend(tk.encode(&s[last..cut], false));
                    last = cut; i = cut;
                } else { i += s[i..].chars().next().unwrap().len_utf8(); }
            }
            out.extend(tk.encode(&s[last..], false));
            rest = if e < rest.len() { &rest[e + MARK_CLOSE.len_utf8()..] } else { "" };
        }
        out.extend(tk.encode(rest, true));
        out
    }
}
/// the prompt text without marks
pub fn unmark(s: &str) -> String { s.replace([MARK_OPEN, MARK_CLOSE], "") }

//! Llama 3.x chat template (the tokenizer.chat_template of Llama-3.2-1B-Instruct), written by hand as the Qwen4 template
//! in models/qwen4/chat.rs, plus the request normalisation of llama-server (llama.cpp upstream oaicompat_chat_params_parse
//! and common_chat_msgs_parse_oaicompat):
//!   - `developer` -> `system`; content parts: the text parts joined with "\n"; null content -> "";
//!   - tool-call `arguments` given as a JSON string are parsed into an object;
//!   - a trailing assistant message is a continuation: the messages before it without a generation prompt, then the
//!     assistant header and its content as is (not trimmed, no <|eot_id|>); two trailing assistant messages or a trailing
//!     assistant message with tool calls are errors;
//!   - `date_string` from chat_template_kwargs, else today as "%d %b %Y" (the template's strftime_now); tools in the first
//!     user message unless chat_template_kwargs.tools_in_user_message is false.
//! The prompt text never holds the BOS: the prompt tokens are BOS + the text tokens (Tokenizer::encode_prompt), as
//! llama-server tokenizes with add_special. Checked against llama.cpp upstream by tests/ref/llama32_chat_cases.json
//! (tools/gen_dense_fixtures.py). The tool grammar and the JSON tool-call parser are not written yet
//! (docs/REFACTOR_PLAN.md 10.9): `chat_setup` refuses a request with tools.
use crate::core::chat::{tojson, ChatFormat};
use crate::core::serve::http::{bad, ChatSetup};
use crate::core::tok::tokenizer::Tokenizer;
use anyhow::{bail, Result};
use serde_json::Value;

const HEADER_ASSISTANT: &str = "<|start_header_id|>assistant<|end_header_id|>\n\n";
const EOT: &str = "<|eot_id|>";
const FORMAT_LINE: &str = "Respond in the format {\"name\": function name, \"parameters\": dictionary of argument name and its value}.";

/// the rendered prompt text (without BOS) and the generation prompt (the assistant header, plus the content of a continuation)
#[derive(Debug, Clone, PartialEq)]
pub struct Rendered { pub prompt: String, pub gen_prompt: String }

/// Python str.strip() (Jinja `trim`)
fn trim(s: &str) -> &str { s.trim_matches(|c: char| c.is_whitespace() || ('\x1c'..='\x1f').contains(&c)) }

/// Python json.dumps(v, indent=n) with ensure_ascii off (Jinja `tojson(indent=n)`): "," and ": " separators, one item per line
fn tojson_indent(v: &Value, n: usize, level: usize) -> String {
    let pad = |l: usize| " ".repeat(n * l);
    match v {
        Value::Array(a) if !a.is_empty() => format!("[\n{}\n{}]", a.iter().map(|x| format!("{}{}", pad(level + 1), tojson_indent(x, n, level + 1))).collect::<Vec<_>>().join(",\n"), pad(level)),
        Value::Object(o) if !o.is_empty() => format!("{{\n{}\n{}}}", o.iter().map(|(k, x)| format!("{}{}: {}", pad(level + 1), serde_json::to_string(k).unwrap(), tojson_indent(x, n, level + 1))).collect::<Vec<_>>().join(",\n"), pad(level)),
        _ => tojson(v),
    }
}

/// message content as llama-server gives it to the template: a string, the text parts joined with "\n", or ""
fn content(m: &Value) -> Result<String> {
    Ok(match m.get("content") {
        None | Some(Value::Null) => String::new(),
        Some(Value::String(s)) => s.clone(),
        Some(Value::Array(parts)) => {
            let mut t = vec![];
            for p in parts {
                match (p.get("type").and_then(|x| x.as_str()), p.get("text")) {
                    (Some("text"), Some(Value::String(s))) => t.push(s.as_str()),
                    _ => bail!("unsupported content part (only text parts): {p}"),
                }
            }
            t.join("\n")
        }
        Some(c) => bail!("invalid message content {c}"),
    })
}
fn role(m: &Value) -> &str { m.get("role").and_then(|r| r.as_str()).unwrap_or("") }
fn tool_calls(m: &Value) -> Option<&Vec<Value>> { m.get("tool_calls").and_then(|t| t.as_array()).filter(|t| !t.is_empty()) }

/// Render a request body (OpenAI chat JSON: messages, tools, add_generation_prompt, chat_template_kwargs). `today`: the
/// date of the system header when the request gives no date_string.
pub fn render(body: &Value, today: &str) -> Result<Rendered> {
    let mut msgs: Vec<Value> = match body.get("messages") { Some(Value::Array(a)) => a.clone(), _ => bail!("'messages' is required") };
    for m in msgs.iter_mut() {
        if role(m) == "developer" { m["role"] = "system".into(); }
        if let Some(tcs) = m.get_mut("tool_calls").and_then(|t| t.as_array_mut()) {
            for tc in tcs {
                if let Some(f) = tc.get_mut("function") {
                    if let Some(Value::String(s)) = f.get("arguments") { let v: Value = serde_json::from_str(s)?; f["arguments"] = v; }
                }
            }
        }
    }
    let kw = body.get("chat_template_kwargs");
    let date = match kw.and_then(|k| k.get("date_string")) { None => today.to_string(), Some(Value::String(s)) => s.clone(), Some(v) => bail!("date_string must be a string, got {v}") };
    let in_user = kw.and_then(|k| k.get("tools_in_user_message")).and_then(|v| v.as_bool()).unwrap_or(true);
    let tools = body.get("tools").and_then(|t| t.as_array()).filter(|t| !t.is_empty());
    let add_gen = body.get("add_generation_prompt").and_then(|v| v.as_bool()).unwrap_or(true);
    // continuation (llama-server prefill_assistant)
    let cont = if msgs.last().map(|m| role(m) == "assistant").unwrap_or(false) {
        if msgs.len() >= 2 && role(&msgs[msgs.len() - 2]) == "assistant" { bail!("Cannot have 2 or more assistant messages at the end of the list."); }
        let m = msgs.pop().unwrap();
        if tool_calls(&m).is_some() { bail!("Cannot continue an assistant message that contains tool calls."); }
        Some(content(&m)?)
    } else { None };
    let mut o = template(&msgs, tools, in_user, &date, add_gen && cont.is_none())?;
    let gen_prompt = match cont {
        Some(c) => { o += HEADER_ASSISTANT; o += &c; format!("{HEADER_ASSISTANT}{c}") }
        None => HEADER_ASSISTANT.to_string(),
    };
    Ok(Rendered { prompt: o, gen_prompt })
}

fn template(msgs: &[Value], tools: Option<&Vec<Value>>, in_user: bool, date: &str, add_gen: bool) -> Result<String> {
    let mut msgs = msgs;
    let mut system = String::new();
    if msgs.first().map(|m| role(m) == "system").unwrap_or(false) { system = trim(&content(&msgs[0])?).to_string(); msgs = &msgs[1..]; }
    let mut o = String::from("<|start_header_id|>system<|end_header_id|>\n\n");
    if tools.is_some() { o += "Environment: ipython\n"; }
    o += "Cutting Knowledge Date: December 2023\n";
    o += &format!("Today Date: {date}\n\n");
    let tool_list = |o: &mut String, ts: &[Value]| for t in ts { *o += &tojson_indent(t, 4, 0); *o += "\n\n"; };
    if let (Some(ts), false) = (tools, in_user) {
        o += "You have access to the following functions. To call a function, please respond with JSON for a function call.";
        o += FORMAT_LINE;
        o += "Do not use variables.\n\n";
        tool_list(&mut o, ts);
    }
    o += &system;
    o += EOT;
    if let (Some(ts), true) = (tools, in_user) {
        let Some(first) = msgs.first() else { bail!("Cannot put tools in the first user message when there's no first user message!") };
        let first = trim(&content(first)?).to_string();
        msgs = &msgs[1..];
        o += "<|start_header_id|>user<|end_header_id|>\n\n";
        o += "Given the following functions, please respond with a JSON for a function call ";
        o += "with its proper arguments that best answers the given prompt.\n\n";
        o += FORMAT_LINE;
        o += "Do not use variables.\n\n";
        tool_list(&mut o, ts);
        o += &first;
        o += EOT;
    }
    for m in msgs {
        let r = role(m);
        if let Some(tcs) = tool_calls(m) {
            if tcs.len() != 1 { bail!("This model only supports single tool-calls at once!"); }
            let f = tcs[0].get("function").unwrap_or(&tcs[0]);
            let name = f.get("name").and_then(|n| n.as_str()).unwrap_or("");
            o += HEADER_ASSISTANT;
            o += &format!("{{\"name\": \"{name}\", \"parameters\": {}}}", tojson(f.get("arguments").unwrap_or(&Value::Null)));
            o += EOT;
        } else if r == "tool" || r == "ipython" {
            // a string is iterable in the template: it is written as a JSON string
            o += "<|start_header_id|>ipython<|end_header_id|>\n\n";
            o += &tojson(&Value::String(content(m)?));
            o += EOT;
        } else {
            o += &format!("<|start_header_id|>{r}<|end_header_id|>\n\n{}{EOT}", trim(&content(m)?));
        }
    }
    if add_gen { o += HEADER_ASSISTANT; }
    Ok(o)
}

/// today in local time as "%d %b %Y" in the C locale (llama.cpp's strftime_now: std::localtime + std::put_time)
pub fn today() -> String { today_fmt("%d %b %Y") }

/// today in local time in a strftime format (C locale). XTX_CHAT_DATE, when set, is returned as is (a fixed date for
/// tests: the server and `generate --chat` render the same prompt; give it in the format of the model's template)
pub fn today_fmt(fmt: &str) -> String {
    if let Ok(d) = std::env::var("XTX_CHAT_DATE") { if !d.is_empty() { return d; } }
    let fmt = std::ffi::CString::new(fmt).unwrap_or_default();
    extern "C" {
        fn time(t: *mut i64) -> i64;
        fn localtime_r(t: *const i64, tm: *mut u8) -> *mut u8;
        fn strftime(s: *mut u8, max: usize, fmt: *const u8, tm: *const u8) -> usize;
    }
    let mut tm = [0u64; 16]; // struct tm (56 bytes on glibc x86-64), 8-byte aligned
    let mut buf = [0u8; 64];
    unsafe {
        let t = time(std::ptr::null_mut());
        if localtime_r(&t, tm.as_mut_ptr() as *mut u8).is_null() { return "26 Jul 2024".into(); }
        let n = strftime(buf.as_mut_ptr(), buf.len(), fmt.as_ptr() as *const u8, tm.as_ptr() as *const u8);
        String::from_utf8_lossy(&buf[..n]).into_owned()
    }
}

/// The Llama 3 chat format of the server (core::chat::ChatFormat).
pub struct LlamaChat;
impl ChatFormat for LlamaChat {
    fn chat_setup(&self, tk: &Tokenizer, b: &Value) -> Result<(ChatSetup, bool)> {
        if b.get("tools").and_then(|t| t.as_array()).map(|t| !t.is_empty()).unwrap_or(false) {
            return Err(bad("tools: tool calls are not supported for this model yet"));
        }
        let r = render(b, &today()).map_err(|e| bad(format!("{e:#}")))?;
        Ok((ChatSetup { prompt: tk.encode_prompt(&r.prompt), thinking: false, info: None, grammar: None, q4_prefix: None }, false))
    }
}

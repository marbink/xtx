//! Muse-Glimmer chat template (the tokenizer.chat_template of Muse-Glimmer-1.5-30B), written by hand as the Llama 3
//! template in chat.rs, plus the request normalisation of llama-server (llama.cpp upstream oaicompat_chat_params_parse,
//! common_chat_msgs_parse_oaicompat and common_chat_params_init_muse_glimmer):
//!   - one system message: a fixed introduction, "Knowledge cutoff: " (`cutoff_date`, default 2026-02-28), "Current date: "
//!     (`current_date`, default today as %Y-%m-%d; null or "" removes the line), the instructions of a first system or
//!     developer message ("reasoning effort" becomes "reasoning strength"), "Reasoning strength: N." (N of
//!     `reasoning_effort`: low 8, medium 32, high 256, xhigh 512, default xhigh; not written when the instructions
//!     already hold "reasoning strength:"), the list of valid recipients;
//!   - `reasoning_effort` comes from chat_template_kwargs; a top-level `reasoning_effort` replaces it ("none" and "off"
//!     remove it); another value than the four levels is an error;
//!   - every message is `<|start|>ROLE<|message|>TEXT<|eot|>`; caller text is escaped ("<|" -> "< |", "<image>",
//!     "<video>"); an assistant message is a `to=self` message with its reasoning (ends with <|eom|>) and a `to=user`
//!     message with its content (ends with <|eot|>), or one `to=NAME` message per tool call (ATEM markup);
//!   - `developer` -> `system`; content parts: the text parts joined without a separator; null content -> "";
//!     tool-call `arguments` given as a JSON string are parsed into an object;
//!   - a trailing assistant message is a continuation: the messages before it without a generation prompt, then
//!     `<|start|>assistant to=self<|message|>` + reasoning, and when the content is not empty `<|eom|><|start|>assistant
//!     to=user<|message|>` + content (both not escaped); two trailing assistant messages or a trailing assistant message
//!     with tool calls are errors.
//! The generation prompt is `<|start|>assistant`: the model writes ` to=RECIPIENT<|message|>` itself. The prompt text never
//! holds the BOS: the prompt tokens are BOS + the text tokens (Tokenizer::encode_prompt). Checked against llama.cpp upstream
//! by tests/ref/muse/chat_cases.json (tools/muse/gen_fixtures.py). The tool definitions, the grammar and the output parser
//! are in tools.rs. Not written yet: the response-format line (a JSON-schema `response_format` is refused).
use super::tools;
use crate::core::chat::grammar::ToolGrammar;
use crate::core::chat::{tojson, ChatFormat};
use crate::core::serve::http::{bad, ChatSetup};
use crate::core::tok::tokenizer::Tokenizer;
use anyhow::{bail, Result};
use serde_json::Value;

pub use super::super::chat::Rendered;

/// the generation prompt of a request without a continuation
pub const GEN_PROMPT: &str = "<|start|>assistant";
const INTRO: &str = "You are an open source large language model trained by Meta Superintelligence Labs";
const CUTOFF: &str = "2026-02-28";
/// reasoning_effort -> the number of the "Reasoning strength" line (the template's reasoning_effort_map)
pub const EFFORTS: [(&str, u32); 4] = [("low", 8), ("medium", 32), ("high", 256), ("xhigh", 512)];
const RECIPIENTS: &str = "Use the appropriate recipient for each message:\n\n- \"self\": private reasoning and tool planning.\n\
- \"commentary\": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.\n\
- \"user\": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.\n\
\n# Valid recipients: \"self\", \"commentary\", \"user\".";

/// the template's esc: caller text cannot form a special token or a media placeholder
fn esc(s: &str) -> String { s.replace("<|", "< |").replace("<image>", "< image>").replace("<video>", "< video>") }
fn esc_header(s: &str) -> String { esc(s).replace(['\r', '\n'], " ") }
fn esc_attr(s: &str) -> String {
    esc_header(s).replace('&', "&amp;").replace('"', "&quot;").replace('\'', "&#39;").replace('<', "&lt;").replace('>', "&gt;")
}
/// Jinja `| string` of a scalar argument value (strings as is, numbers as JSON)
fn scalar(v: &Value) -> String { match v { Value::String(s) => s.clone(), _ => tojson(v) } }

/// message content as the template gets it from llama-server: a string, or the text parts (each escaped by the template;
/// the raw text is returned here and escaped by the caller); other part types are refused
fn content(m: &Value) -> Result<String> {
    Ok(match m.get("content") {
        None | Some(Value::Null) => String::new(),
        Some(Value::String(s)) => s.clone(),
        Some(Value::Array(parts)) => {
            let mut t = String::new();
            for p in parts {
                match (p.get("type").and_then(|x| x.as_str()), p.get("text")) {
                    (Some("text"), Some(Value::String(s))) => t += s,
                    _ => bail!("unsupported content part (only text parts): {p}"),
                }
            }
            t
        }
        Some(c) => bail!("invalid message content {c}"),
    })
}
fn role(m: &Value) -> &str { m.get("role").and_then(|r| r.as_str()).unwrap_or("") }
fn tool_calls(m: &Value) -> Option<&Vec<Value>> { m.get("tool_calls").and_then(|t| t.as_array()).filter(|t| !t.is_empty()) }
fn reasoning(m: &Value) -> String {
    for k in ["reasoning_content", "reasoning"] {
        if let Some(Value::String(s)) = m.get(k) { if !s.is_empty() { return s.clone(); } }
    }
    String::new()
}

/// the reasoning strength of a request (kwargs, then the top-level field)
fn effort(body: &Value) -> Result<u32> {
    let mut e = body.get("chat_template_kwargs").and_then(|k| k.get("reasoning_effort")).cloned();
    if let Some(Value::String(s)) = body.get("reasoning_effort") {
        if s == "none" || s == "off" { e = None; } else if !s.is_empty() { e = Some(Value::String(s.clone())); }
    }
    // default('xhigh', true): also for a false value
    let name = match &e {
        None | Some(Value::Null) | Some(Value::Bool(false)) => "xhigh".to_string(),
        Some(Value::String(s)) if s.is_empty() => "xhigh".to_string(),
        Some(Value::String(s)) => s.clone(),
        Some(v) => tojson(v),
    };
    match (&e, EFFORTS.iter().find(|x| x.0 == name)) {
        (Some(Value::String(_)) | None | Some(Value::Null) | Some(Value::Bool(false)), Some(x)) => Ok(x.1),
        _ => bail!("Unsupported reasoning_effort: {name}. Expected one of: low, medium, high, xhigh."),
    }
}

/// Render a request body (OpenAI chat JSON: messages, add_generation_prompt, reasoning_effort, chat_template_kwargs).
/// `today`: the current date (%Y-%m-%d) when the request gives no current_date.
pub fn render(body: &Value, today: &str) -> Result<Rendered> {
    let tools = tools::tools_of(body)?;
    if body.get("response_format").and_then(|r| r.get("type")).and_then(|t| t.as_str()) == Some("json_schema") {
        bail!("response_format: json_schema is not supported for this chat format yet");
    }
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
    let strength = effort(body)?;
    let cutoff = match kw.and_then(|k| k.get("cutoff_date")) { None => CUTOFF.to_string(), Some(v) => scalar(v) };
    let date = match kw.and_then(|k| k.get("current_date")) { None => today.to_string(), Some(Value::Null) => String::new(), Some(v) => scalar(v) };
    let add_gen = body.get("add_generation_prompt").and_then(|v| v.as_bool()).unwrap_or(true);
    // continuation (llama-server prefill_assistant, COMMON_CHAT_CONTINUATION_AUTO)
    let cont = if msgs.last().map(|m| role(m) == "assistant").unwrap_or(false) {
        if msgs.len() >= 2 && role(&msgs[msgs.len() - 2]) == "assistant" { bail!("Cannot have 2 or more assistant messages at the end of the list."); }
        let m = msgs.pop().unwrap();
        if tool_calls(&m).is_some() { bail!("Cannot continue an assistant message that contains tool calls."); }
        let mut g = format!("<|start|>assistant to=self<|message|>{}", reasoning(&m));
        let c = content(&m)?;
        if !c.is_empty() { g += "<|eom|><|start|>assistant to=user<|message|>"; g += &c; }
        Some(g)
    } else { None };
    if let (true, Some(h)) = (add_gen && cont.is_none() && !tools.is_empty(), tools::hint(&tools::choice_of(body, &tools)?)) {
        if let Some(m) = msgs.iter_mut().rev().find(|m| role(m) == "user") {
            let c = content(m)?;
            m["content"] = if c.is_empty() { h } else { format!("{c}\n\n{h}") }.into();
        }
    }
    let mut o = template(&msgs, &tools, &cutoff, &date, strength, add_gen && cont.is_none())?;
    let gen_prompt = match cont { Some(g) => { o += &g; g } None => GEN_PROMPT.to_string() };
    Ok(Rendered { prompt: o, gen_prompt })
}

fn template(msgs: &[Value], tools: &[tools::Tool], cutoff: &str, date: &str, strength: u32, add_gen: bool) -> Result<String> {
    let all = msgs;
    let mut rest = msgs;
    let mut instructions = String::new();
    if rest.first().map(|m| role(m) == "system").unwrap_or(false) {
        instructions = esc(&content(&rest[0])?).replace("Reasoning effort", "Reasoning strength").replace("Reasoning Effort", "Reasoning Strength")
            .replace("reasoning effort", "reasoning strength").replace("REASONING EFFORT", "REASONING STRENGTH");
        rest = &rest[1..];
    }
    let mut parts = vec![INTRO.to_string(), format!("Knowledge cutoff: {cutoff}.")];
    if !date.is_empty() { parts.push(format!("Current date: {date}.")); }
    if !instructions.is_empty() { parts.push(instructions.clone()); }
    if !tools.is_empty() { parts.push(tools::definitions(tools, esc)); }
    if !instructions.to_lowercase().contains("reasoning strength:") { parts.push(format!("Reasoning strength: {strength}.")); }
    parts.push(match tools.first() {
        None => RECIPIENTS.to_string(),
        Some(t) => RECIPIENTS.replace("- \"user\":", "- \"tool\" or \"[tool name]\": the name of the tool to call.\n- \"user\":")
            .replace("\"commentary\", \"user\".", &format!("\"commentary\", \"[func_name] (e.g., {})\", \"user\".", esc_header(&t.name))),
    });
    let mut o = format!("<|start|>system<|message|>{}<|eot|>", parts.join("\n\n"));
    for (i, m) in rest.iter().enumerate() {
        let r = role(m);
        let last = i + 1 == rest.len();
        let end_token = if !last && role(&rest[i + 1]) == r { "<|eom|>" } else { "<|eot|>" };
        match r {
            "system" => { o += &format!("<|start|>system<|message|>{}<|eot|>", esc(&content(m)?)); }
            "user" => { o += &format!("<|start|>user<|message|>{}<|eot|>", esc(&content(m)?)); }
            "tool" => {
                let mut name = m.get("name").and_then(|n| n.as_str()).unwrap_or("").to_string();
                if name.is_empty() {
                    let id = m.get("tool_call_id").and_then(|n| n.as_str());
                    name = id.unwrap_or("").to_string();
                    for tc in all.iter().filter_map(tool_calls).flatten() {
                        if id.is_some() && tc.get("id").and_then(|x| x.as_str()) == id {
                            name = tc.pointer("/function/name").and_then(|x| x.as_str()).unwrap_or("").to_string();
                        }
                    }
                }
                if name.is_empty() { bail!("tool message has no name and no matching tool_call_id"); }
                o += &format!("<|start|>tool {}<|message|><tool_output name=\"{}\">\n{}\n</tool_output><|eot|>", esc_header(&name), esc_attr(&name), esc(&content(m)?));
            }
            "assistant" => {
                let rs = reasoning(m);
                if !rs.is_empty() { o += &format!("<|start|>assistant to=self<|message|>{}<|eom|>", esc(&rs)); }
                let body = esc(&content(m)?);
                if let Some(tcs) = tool_calls(m) {
                    if !body.is_empty() { o += &format!("<|start|>assistant to=commentary<|message|>{body}<|eom|>"); }
                    for (j, tc) in tcs.iter().enumerate() {
                        let f = tc.get("function").unwrap_or(tc);
                        let name = f.get("name").and_then(|n| n.as_str()).unwrap_or("");
                        o += &format!("<|start|>assistant to={}<|message|>{}{}", esc_header(name), atem(name, f.get("arguments"))?,
                                      if j + 1 == tcs.len() { end_token } else { "<|eom|>" });
                    }
                } else if !body.is_empty() || rs.is_empty() {
                    o += &format!("<|start|>assistant to=user<|message|>{body}<|eot|>");
                }
            }
            _ => {}
        }
    }
    if add_gen { o += GEN_PROMPT; }
    Ok(o)
}

/// the template's render_atem: one tool call in ATEM markup (arguments must be an object)
fn atem(name: &str, args: Option<&Value>) -> Result<String> {
    let Some(Value::Object(args)) = args else {
        bail!("This chat template requires tool_call.function.arguments to be a dict (mapping).");
    };
    let mut o = format!("<atem:function_calls>\n<atem:invoke name=\"{}\">\n", esc_attr(name));
    for (k, v) in args {
        let val = match v {
            Value::Bool(b) => b.to_string(),
            Value::Null => "null".into(),
            Value::Object(_) | Value::Array(_) => esc(&tojson(v)),
            _ => esc(&scalar(v)),
        };
        o += &format!("<atem:parameter name=\"{}\">{val}</atem:parameter>\n", esc_attr(k));
    }
    o += "</atem:invoke>\n</atem:function_calls>";
    Ok(o)
}

/// The Muse-Glimmer chat format of the server (core::chat::ChatFormat).
pub struct MuseChat;
impl ChatFormat for MuseChat {
    fn chat_setup(&self, tk: &Tokenizer, b: &Value) -> Result<(ChatSetup, bool)> {
        setup(tk, b).map(|cs| (cs, false)).map_err(|e| bad(format!("{e:#}")))
    }
}

fn setup(tk: &Tokenizer, b: &Value) -> Result<ChatSetup> {
    let r = render(b, &today())?;
    let tools = tools::tools_of(b)?;
    let choice = tools::choice_of(b, &tools)?;
    let grammar = if tools.is_empty() || choice.none { None } else {
        let parallel = b.get("parallel_tool_calls").and_then(|v| v.as_bool()).unwrap_or(true);
        let mut g = ToolGrammar::new(&tools::gbnf(&tools, &choice, parallel, tools::Ids::of(tk)?)?, -1)?;
        g.awaiting = false; // the grammar starts at the generation prompt
        for t in tk.encode(&r.gen_prompt, true) { g.g.accept_piece(t, &tk.token_bytes(t))?; }
        Some(g)
    };
    let out = tools::MuseOut::new(&r.gen_prompt, &tools, &choice)?;
    Ok(ChatSetup { prompt: tk.encode_prompt(&r.prompt), thinking: false, info: None, grammar, q4_prefix: None, out: Some(Box::new(out)) })
}

/// today as "%Y-%m-%d" (the Muse template's strftime_now format; XTX_CHAT_DATE wins, see chat::today_fmt)
pub fn today() -> String { super::super::chat::today_fmt("%Y-%m-%d") }

/// the dense chat format entry of muse-glimmer (models/dense/chat.rs FORMATS)
pub static CHAT: super::super::chat::DenseChat = super::super::chat::DenseChat { arch: "muse-glimmer", fmt: &MuseChat, render, date: today, delimiter: tools::delimiter,
    msg_start: |tk| tk.id("<|start|>") };

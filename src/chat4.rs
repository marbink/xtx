//! Qwen4 chat path as llama-server upstream master serves it (tools/server/server-common.cpp
//! oaicompat_chat_params_parse, common/chat.cpp, common/parsers/qwen3-coder.cpp with compact think):
//!   - the GGUF's Jinja template (tokenizer.chat_template, Qwen4) written out by hand: system block
//!     "Reasoning effort is set to {effort}." (+ tools), then every message as its own block, assistant turns as
//!     "<think>{reasoning|trim}</think>{content|trim}{tool calls}", tool results reordered by tool_call_id within a run of
//!     text-only tool messages when every id resolves, generation prompt "<|im_start|>assistant\n<think>" (+ "</think>"
//!     when the effort is off);
//!   - server inputs: enable_thinking (default true), chat_template_kwargs, top-level reasoning_effort ("none" / "off" ->
//!     thinking off; "minimal" / "medium" / "max" -> 400 naming the supported levels low, high, xhigh; others passed to
//!     the template, which accepts xhigh, high, low, off), preserve_reasoning default true (-> preserve_thinking),
//!     tool-call arguments given as a JSON string parsed into an object, a trailing assistant message continued
//!     (generation prompt "<|im_start|>assistant\n<think>" + reasoning [+ "</think>" + content]);
//!   - no tool-text protection: upstream tokenizes the whole prompt with parse_special (unlike the Qwen3.6 reference).
//! The grammar (non-lazy, prefilled with the generation-prompt tokens) comes from grammar4.rs, the output parser is
//! toolparse.rs in its Qwen4 mode. Checked against the upstream oracle by tools/check_q4_chat.py.
use crate::chat::tojson;
use crate::grammar4::{parse_tool_choice, tool_call_gbnf4, Choice, Toks4};
use anyhow::{bail, Context, Result};
use serde_json::{Map, Value};

pub struct Applied {
    pub prompt: String,
    /// generation prompt (the part of the prompt the output parser and the grammar prefill start from)
    pub gen_prompt: String,
    /// the output starts inside <think> (thinking on, or a reasoning continuation)
    pub thinking: bool,
    /// what the output parser sees before the generated text (it parses generation prompt + output, the generation
    /// prompt's "<|im_start|>assistant\n<think>" consumed): reasoning [+ </think> + content] of a continuation, or
    /// </think> when the effort is off; in the parser's token notation (toolparse::QWEN4), parsed with thinking = true
    pub parse_prefix: String,
    pub grammar: Option<String>,
    pub choice_none: bool,
    /// tools tool_choice allows (empty = all)
    pub allowed: Vec<String>,
    pub parallel: bool,
}

fn ws(c: char) -> bool { matches!(c, ' ' | '\t' | '\n' | '\r' | '\x0b' | '\x0c') }
fn trim(s: &str) -> &str { s.trim_matches(ws) }
fn role(m: &Value) -> &str { m.get("role").and_then(|r| r.as_str()).unwrap_or("") }

fn render_content(c: Option<&Value>) -> Result<String> {
    Ok(match c {
        None | Some(Value::Null) => String::new(),
        Some(Value::String(s)) => s.clone(),
        Some(Value::Array(items)) => {
            let mut o = String::new();
            for it in items {
                match it {
                    Value::String(s) => o += s,
                    _ => match it.get("type").and_then(|t| t.as_str()) {
                        Some("text") => if let Some(t) = it.get("text") { if let Some(s) = t.as_str() { o += s } else if !t.is_null() { o += &tojson(t) } },
                        Some(t) => bail!("Unexpected content part type {t}. Supported types are text."),
                        None => bail!("Unexpected content part type."),
                    },
                }
            }
            o
        }
        Some(v) => tojson(v),
    })
}
fn render_reasoning(r: &Value) -> String {
    match r {
        Value::String(s) => s.clone(),
        Value::Array(items) => items.iter().map(|it| match it {
            Value::String(s) => s.clone(),
            _ if matches!(it.get("type").and_then(|t| t.as_str()), None | Some("text")) && it.get("type").map(|t| t.is_null() || t.is_string()).unwrap_or(true) =>
                it.get("text").and_then(|t| t.as_str()).unwrap_or("").to_string(),
            _ => tojson(it),
        }).collect(),
        Value::Null => String::new(),
        v => tojson(v),
    }
}

/// the tools as the server passes them to the template: {"type": "function", "function": {name, description, parameters}}
fn norm_tools(tools: &[Value]) -> Result<Vec<Value>> {
    let mut out = vec![];
    for t in tools {
        if t.get("type").and_then(|x| x.as_str()) != Some("function") { bail!("Failed to parse tools: Unsupported tool type"); }
        let f = t.get("function").context("Failed to parse tools: Missing tool function")?;
        let name = f.get("name").and_then(|n| n.as_str()).context("Failed to parse tools: missing name")?;
        let mut fm = Map::new();
        fm.insert("name".into(), name.into());
        fm.insert("description".into(), f.get("description").cloned().unwrap_or(Value::String(String::new())));
        fm.insert("parameters".into(), f.get("parameters").cloned().unwrap_or(Value::Object(Map::new())));
        let mut tm = Map::new();
        tm.insert("type".into(), "function".into());
        tm.insert("function".into(), Value::Object(fm));
        out.push(Value::Object(tm));
    }
    Ok(out)
}

/// message normalisation of the server (common_chat_msgs_parse_oaicompat + to_json_oaicompat + func_args_not_string)
fn norm_msgs(msgs: &[Value]) -> Result<Vec<Value>> {
    let mut out = vec![];
    for m in msgs {
        let r = m.get("role").and_then(|x| x.as_str()).context("Missing 'role' in message")?;
        let has_tc = m.get("tool_calls").map(|t| !t.is_null()).unwrap_or(false);
        let content = m.get("content");
        if content.map(|c| c.is_null()).unwrap_or(true) && !has_tc { bail!("Expected 'content' or 'tool_calls'"); }
        let mut o = m.as_object().cloned().unwrap_or_default();
        o.insert("role".into(), (if r == "developer" { "system" } else { r }).into());
        match content {
            None | Some(Value::Null) => { o.insert("content".into(), "".into()); }
            Some(Value::String(_)) | Some(Value::Array(_)) => {}
            Some(_) => bail!("Invalid 'content' type"),
        }
        if let Some(Value::String(s)) = m.get("reasoning_content") { if s.is_empty() { o.remove("reasoning_content"); } }
        if has_tc {
            let tcs = m["tool_calls"].as_array().context("Expected 'tool_calls' to be an array")?;
            let mut v = vec![];
            for tc in tcs {
                let f = tc.get("function").context("Missing tool call function")?;
                let name = f.get("name").and_then(|n| n.as_str()).context("Missing tool call name")?;
                let args = match f.get("arguments") {
                    Some(Value::String(s)) => serde_json::from_str::<Value>(s).map_err(|e| anyhow::anyhow!("Failed to parse tool call arguments as JSON: {e}"))?,
                    Some(a) => a.clone(),
                    None => bail!("Missing tool call arguments"),
                };
                let mut fm = Map::new();
                fm.insert("name".into(), name.into());
                fm.insert("arguments".into(), args);
                let mut tm = Map::new();
                tm.insert("type".into(), "function".into());
                tm.insert("function".into(), Value::Object(fm));
                if let Some(id) = tc.get("id").and_then(|i| i.as_str()) { if !id.is_empty() { tm.insert("id".into(), id.into()); } }
                v.push(Value::Object(tm));
            }
            if v.is_empty() { o.remove("tool_calls"); } else { o.insert("tool_calls".into(), Value::Array(v)); }
        }
        out.push(Value::Object(o));
    }
    Ok(out)
}

fn render_tool_calls(tcs: &[Value]) -> Result<String> {
    let mut o = String::new();
    for tc in tcs {
        let f = tc.get("function").unwrap_or(tc);
        let name = f.get("name").and_then(|n| n.as_str()).unwrap_or("");
        o += &format!("<tool_call>\n<function={name}>\n");
        match f.get("arguments") {
            Some(Value::Object(a)) => for (k, v) in a {
                o += &format!("<parameter={k}>\n");
                if let Value::String(s) = v { o += s } else { o += &tojson(v) }
                o += "\n</parameter>\n";
            },
            None | Some(Value::Null) => {}
            Some(Value::String(s)) if trim(s).is_empty() => {}
            _ => bail!("Unexpected argument types. Expected dict."),
        }
        o += "</function>\n</tool_call>";
    }
    Ok(o)
}

/// the template body (messages already normalised)
fn template(msgs: &[Value], tools: &[Value], effort: &str, preserve: bool, add_gen: bool) -> Result<String> {
    let mut o = format!("<|im_start|>system\nReasoning effort is set to {effort}.");
    if !tools.is_empty() {
        o += "\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n";
        for t in tools { o += &tojson(t); o.push('\n'); }
        o += "</tools>\n\nIf you choose to call a function, use exactly this format:\n<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n</tool_call>";
    }
    o += "<|im_end|>\n";
    // tool-result runs: sorted by the position of their tool_call_id in the preceding assistant turn when all resolve
    let mut ordered: Vec<&Value> = vec![];
    let mut call_ids: Vec<String> = vec![];
    let mut pending: Vec<(usize, &Value)> = vec![];
    let mut unresolved = false;
    fn flush<'v>(pending: &mut Vec<(usize, &'v Value)>, unresolved: bool, ordered: &mut Vec<&'v Value>) {
        if !unresolved { pending.sort_by_key(|p| p.0); }
        ordered.extend(pending.drain(..).map(|p| p.1));
    }
    for m in msgs {
        if role(m) != "tool" {
            flush(&mut pending, unresolved, &mut ordered);
            unresolved = false;
            if role(m) == "assistant" {
                call_ids = m.get("tool_calls").and_then(|t| t.as_array()).map(|a| a.iter().filter_map(|c| c.get("id").filter(|i| !i.is_null())
                    .map(|i| i.as_str().map(|s| s.to_string()).unwrap_or_else(|| tojson(i)))).collect()).unwrap_or_default();
            }
            ordered.push(m);
        } else {
            match m.get("content") {
                Some(Value::Array(parts)) => if parts.iter().any(|p| !p.is_string() && p.get("type").and_then(|t| t.as_str()) != Some("text")) { unresolved = true; },
                Some(Value::String(_)) | Some(Value::Null) | None => {}
                Some(_) => unresolved = true,
            }
            let cid = m.get("tool_call_id").and_then(|c| c.as_str());
            let pos = cid.and_then(|c| call_ids.iter().position(|x| x == c));
            if pos.is_none() { unresolved = true; }
            pending.push((pos.unwrap_or(usize::MAX), m));
        }
    }
    flush(&mut pending, unresolved, &mut ordered);
    let last_user = if preserve { None } else { ordered.iter().rposition(|m| role(m) == "user") };
    for (i, m) in ordered.iter().enumerate() {
        match role(m) {
            "system" | "user" => { o += &format!("<|im_start|>{}\n{}<|im_end|>\n", role(m), render_content(m.get("content"))?); }
            "assistant" => {
                let reasoning = if last_user.map(|l| i < l).unwrap_or(false) { String::new() }
                    else if let Some(r) = m.get("reasoning_content") { trim(&render_reasoning(r)).to_string() }
                    else if let Some(r) = m.get("reasoning") { trim(&render_reasoning(r)).to_string() }
                    else { String::new() };
                let content = render_content(m.get("content"))?;
                o += "<|im_start|>assistant\n<think>";
                o += &reasoning;
                o += "</think>";
                o += trim(&content);
                if let Some(tcs) = m.get("tool_calls").and_then(|t| t.as_array()) { o += &render_tool_calls(tcs)?; }
                o += "<|im_end|>\n";
            }
            "tool" => { o += &format!("<|im_start|>tool\n{}\n<|im_end|>\n", render_content(m.get("content"))?); }
            r => bail!("Unexpected message role {r}. Supported roles are system, developer, user, assistant and tool."),
        }
    }
    if add_gen { o += "<|im_start|>assistant\n<think>"; if effort == "off" { o += "</think>"; } }
    Ok(o)
}

/// the whole conversation of a request body rendered with thinking off and no generation prompt (every assistant turn
/// as "<|im_start|>assistant\n<think></think>{content}{tool calls}<|im_end|>"); the n-gram probe (src/ngram.rs) appends
/// the recorded reply as the last message
pub fn render_conversation(msgs: &[Value], tools: &[Value]) -> Result<String> {
    template(&norm_msgs(msgs)?, &norm_tools(tools)?, "off", true, false)
}

/// the server's request handling up to the prompt, the generation prompt and the grammar
pub fn apply(body: &Value, k: &Toks4) -> Result<Applied> {
    let msgs = body.get("messages").and_then(|m| m.as_array()).context("'messages' is required")?;
    let tools_in: Vec<Value> = match body.get("tools") { None | Some(Value::Null) => vec![], Some(Value::Array(a)) => a.clone(), Some(_) => bail!("Expected 'tools' to be an array") };
    let tools = norm_tools(&tools_in)?;
    let choice: Choice = parse_tool_choice(body, &tools_in)?;
    let parallel = body.get("parallel_tool_calls").and_then(|v| v.as_bool()).unwrap_or(true);
    let mut add_gen = body.get("add_generation_prompt").and_then(|v| v.as_bool()).unwrap_or(true);
    let mut msgs = norm_msgs(msgs)?;
    let mut cont: Option<Value> = None;
    if msgs.last().map(|m| role(m) == "assistant").unwrap_or(false) {
        if msgs.len() >= 2 && role(&msgs[msgs.len() - 2]) == "assistant" { bail!("Cannot have 2 or more assistant messages at the end of the list."); }
        if msgs.last().unwrap().get("tool_calls").is_some() { bail!("Cannot continue an assistant message that contains tool calls."); }
        add_gen = false;
        cont = msgs.pop();
    }
    // template variables
    let kw = body.get("chat_template_kwargs").and_then(|k| k.as_object()).cloned().unwrap_or_default();
    let mut enable_thinking = true;
    match kw.get("enable_thinking") {
        Some(Value::Bool(b)) => enable_thinking = *b,
        Some(Value::String(_)) => bail!("invalid type for \"enable_thinking\" (expected boolean, got string)"),
        _ => {}
    }
    let mut effort_kw: Option<Value> = kw.get("reasoning_effort").cloned();
    if let Some(re) = body.get("reasoning_effort") {
        let re = re.as_str().unwrap_or("");
        if re == "none" || re == "off" { enable_thinking = false; effort_kw = None; }
        else if !re.is_empty() {
            if ["minimal", "medium", "max"].contains(&re) { bail!("reasoning_effort \"{re}\" is not supported by the chat template, supported levels: low, high, xhigh"); }
            effort_kw = Some(Value::String(re.into()));
        }
    }
    let effort_kw = effort_kw.filter(|v| !v.is_null());
    if let Some(e) = &effort_kw {
        let ok = e.as_str().map(|s| ["xhigh", "high", "low", "off"].contains(&s)).unwrap_or(false);
        if !ok { bail!("Unexpected reasoning effort {}. Supported efforts are xhigh, high, low and off.", e.as_str().map(|s| s.to_string()).unwrap_or_else(|| tojson(e))); }
    }
    let re = effort_kw.as_ref().and_then(|e| e.as_str());
    let effort = if enable_thinking {
        if re == Some("off") { bail!("Conflicting thinking settings: enable_thinking=true with reasoning_effort=off."); }
        re.unwrap_or("high")
    } else {
        if let Some(r) = re { if r != "off" { bail!("Conflicting thinking settings: enable_thinking=false with reasoning_effort={r}."); } }
        "off"
    };
    let preserve = match (kw.get("preserve_reasoning"), kw.get("preserve_thinking")) {
        (Some(Value::Bool(b)), _) => *b,
        (_, Some(Value::Bool(b))) => *b,
        (_, Some(Value::Null)) | (_, None) => true,
        (_, Some(v)) => bail!("Unexpected preserve_thinking {}. Expected true, false or none.", tojson(v)),
    };
    let mut prompt = template(&msgs, &tools, effort, preserve, add_gen)?;
    let (gen_prompt, thinking) = match &cont {
        Some(m) => {
            let reasoning = m.get("reasoning_content").and_then(|r| r.as_str()).unwrap_or("").to_string();
            let content = render_content(m.get("content"))?;
            let reasoning_only = !reasoning.is_empty() && content.is_empty();
            let mut g = format!("<|im_start|>assistant\n<think>{reasoning}");
            if !reasoning_only { g += "</think>"; g += &content; }
            (g, reasoning_only)
        }
        None => {
            // independent of add_generation_prompt (the server derives it from the template)
            (format!("<|im_start|>assistant\n<think>{}", if effort == "off" { "</think>" } else { "" }), effort != "off")
        }
    };
    if cont.is_some() { prompt += &gen_prompt; }
    let te = "\u{FDD5}";
    let parse_prefix = match &cont {
        Some(m) => {
            let reasoning = m.get("reasoning_content").and_then(|r| r.as_str()).unwrap_or("").to_string();
            if thinking { reasoning } else { format!("{reasoning}{te}{}", render_content(m.get("content"))?) }
        }
        None => if thinking { String::new() } else { te.to_string() },
    };
    let grammar = if !tools.is_empty() && !choice.none {
        Some(tool_call_gbnf4(&Value::Array(tools_in.clone()), &choice, parallel, k)?)
    } else { None };
    Ok(Applied { prompt, gen_prompt, thinking, parse_prefix, grammar, choice_none: choice.none, allowed: choice.allowed, parallel })
}

/// prefill tokens of the grammar (common_sampler_init): the generation prompt tokenized without BOS, with special
/// tokens; a first token whose piece starts with whitespace is skipped when the generation prompt does not
pub fn prefill_tokens(tk: &crate::tokenizer::Tokenizer, gen_prompt: &str) -> Vec<i32> {
    let ids = tk.encode(gen_prompt, true);
    let mut out = vec![];
    for (i, &t) in ids.iter().enumerate() {
        let p = tk.token_bytes(t);
        if i == 0 && p.first().map(|c| c.is_ascii_whitespace()).unwrap_or(false) && !gen_prompt.starts_with(|c: char| c.is_ascii_whitespace()) { continue; }
        out.push(t);
    }
    out
}

/// xtx chat4 --model M --cases BODIES.json: per request body one JSON line {prompt, prompt_tokens, generation_prompt,
/// prefill, grammar, lazy} or {error} (the fields of the oracle's `apply`)
pub fn cmd(a: &[String]) -> Result<()> {
    use crate::opt;
    let g = crate::gguf::Gguf::open(opt(a, "--model").context("--model")?)?;
    let tk = crate::tokenizer::Tokenizer::from_gguf(&g)?;
    let k = Toks4::from_tokenizer(&tk)?;
    let cases: Vec<Value> = serde_json::from_str(&std::fs::read_to_string(opt(a, "--cases").context("--cases")?)?)?;
    for c in &cases {
        let line = match apply(c, &k) {
            Ok(ap) => serde_json::json!({
                "prompt": ap.prompt, "prompt_tokens": tk.encode(&ap.prompt, true), "generation_prompt": ap.gen_prompt,
                "prefill": prefill_tokens(&tk, &ap.gen_prompt), "grammar": ap.grammar.unwrap_or_default(), "lazy": false, "thinking": ap.thinking }),
            Err(e) => serde_json::json!({"error": e.to_string()}),
        };
        println!("{line}");
    }
    Ok(())
}

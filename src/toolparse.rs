//! Chat output parser equivalent to llama-server's PEG parser for the Qwen3.5 / Qwen3-Coder format (llama.cpp
//! common/parsers/qwen3-coder.cpp + common/chat-peg-parser.cpp mapper), in both modes llama-server uses:
//!   partial (while streaming, after every token: a suffix that may still become a delimiter is held back) and final
//!   (common_chat_session::finish: the whole text). Checked state by state against the reference parser fed token by
//!   token (tools/parse_check.py, oracle tools/llama_chat_oracle.sh parse ... stream).
//! Grammar of the generated text (generation prompt "<|im_start|>assistant\n<think>\n" when thinking):
//!   [reasoning until "\n</think>" | "</think>" | "<tool_call>"] content until ("\n\n" | "\n" | "") "<tool_call>"
//!   ("<tool_call>\n<function=NAME>\n" (required args in any order) (optional args)* "</function>\n</tool_call>" space)*
//!   arg = "<parameter=NAME>\n" value "\n</parameter>\n"; string params: raw text -> JSON string, others: JSON text.
//! Arguments are built like the mapper does: {"k":"escaped string","n":<raw json>}.
use serde_json::Value;

#[derive(Clone, Copy, PartialEq, Debug)]
enum Kind { Str, Json, Mixed }
struct Param { name: String, kind: Kind, required: bool, types: u8 }
struct Tool { name: String, params: Vec<Param> }
pub struct ToolsInfo { tools: Vec<Tool>, parallel: bool }

impl ToolsInfo {
    /// from the request's tools (None: no tools or tool_choice none, no tool-call parsing)
    pub fn from_request(body: &Value) -> Option<ToolsInfo> {
        let tools = body.get("tools")?.as_array().filter(|a| !a.is_empty())?;
        if body.get("tool_choice").and_then(|v| v.as_str()) == Some("none") { return None; }
        let parallel = body.get("parallel_tool_calls").and_then(|v| v.as_bool()).unwrap_or(true);
        let mut out = vec![];
        for t in tools {
            let Some(f) = t.get("function") else { continue };
            let Some(name) = f.get("name").and_then(|n| n.as_str()) else { continue };
            let params = crate::grammar::param_kinds(f.get("parameters")).unwrap_or_default().into_iter()
                .map(|(n, k, r, ty)| Param { name: n, kind: match k { 0 => Kind::Str, 1 => Kind::Json, _ => Kind::Mixed }, required: r, types: ty }).collect();
            out.push(Tool { name: name.to_string(), params });
        }
        Some(ToolsInfo { tools: out, parallel })
    }
}

#[derive(Default, Debug, Clone, PartialEq)]
pub struct Msg { pub reasoning: String, pub content: String, pub calls: Vec<(String, String)>, pub failed: bool }

/// length of the longest suffix of s that is a proper prefix of one of the delimiters (partial-mode hold back)
fn hold(s: &str, delims: &[&str]) -> usize {
    let b = s.as_bytes();
    let mut best = 0;
    for d in delims {
        let db = d.as_bytes();
        for l in (1..db.len()).rev() { if l <= b.len() && b[b.len() - l..] == db[..l] { best = best.max(l); break; } }
    }
    best
}
/// earliest occurrence of any delimiter: (index, delimiter)
fn find_first<'d>(s: &str, delims: &[&'d str]) -> Option<(usize, &'d str)> {
    delims.iter().filter_map(|d| s.find(d).map(|i| (i, *d))).min_by_key(|x| (x.0, std::cmp::Reverse(x.1.len())))
}
fn json_str_body(s: &str) -> String { let j = serde_json::to_string(s).unwrap(); j[1..j.len() - 1].to_string() }
/// parse_space of the PEG builder: JSON whitespace
fn skip_ws(s: &str) -> &str { s.trim_start_matches([' ', '\t', '\n', '\r']) }

enum Lit { Full(usize), Partial, No }
/// match literal l at the start of s: Full(len) | Partial (s is a proper prefix of l, only at the end of input) | No
fn lit(s: &str, l: &str) -> Lit { if s.starts_with(l) { Lit::Full(l.len()) } else if !s.is_empty() && l.starts_with(s) { Lit::Partial } else if s.is_empty() { Lit::Partial } else { Lit::No } }

const ARG_END: &str = "\n</parameter>\n";

/// could the incomplete text v still become a JSON value of the mixed parameter's non-string types?
/// (type bits as grammar.rs: 1 null, 2 bool, 4 number, 8 integer, 32 array, 64 object)
fn json_prefix(v: &str, ty: u8) -> bool {
    if v.is_empty() { return true; }
    if (ty & 64 != 0 && v.starts_with('{')) || (ty & 32 != 0 && v.starts_with('[')) { return true; }
    if ty & 2 != 0 && ("true".starts_with(v) || "false".starts_with(v)) { return true; }
    if ty & 1 != 0 && "null".starts_with(v) { return true; }
    if ty & 12 != 0 {
        // prefix of -?(0|[1-9][0-9]*)(\.[0-9]+)?([eE][+-]?[0-9]+)?
        let b = v.as_bytes(); let mut i = 0;
        if b[i] == b'-' { i += 1; if i == b.len() { return true; } }
        if b[i] == b'0' { i += 1; } else if b[i].is_ascii_digit() { while i < b.len() && b[i].is_ascii_digit() { i += 1; } } else { return false; }
        if i == b.len() { return true; }
        if b[i] == b'.' { i += 1; while i < b.len() && b[i].is_ascii_digit() { i += 1; } if i == b.len() { return true; } }
        if b[i] == b'e' || b[i] == b'E' { i += 1; if i < b.len() && (b[i] == b'+' || b[i] == b'-') { i += 1; } while i < b.len() && b[i].is_ascii_digit() { i += 1; } }
        return i == b.len();
    }
    false
}

/// does the JSON text v (complete) parse as one of the mixed types (object, array, number, bool, null)?
fn json_ok(v: &str) -> bool { serde_json::from_str::<Value>(v).map(|x| !x.is_string()).unwrap_or(false) }

/// parse tool calls starting at s (which starts with "<tool_call>"); Err(()) = the text does not match the grammar
fn parse_calls(mut s: &str, info: &ToolsInfo, partial: bool, calls: &mut Vec<(String, String)>) -> Result<(), ()> {
    let mut first = true;
    loop {
        if !first {
            if !info.parallel || s.is_empty() { return Ok(()); }
            match lit(s, "<tool_call>") { Lit::Full(_) => {}, Lit::Partial => return Ok(()), Lit::No => return Ok(()) }
        }
        first = false;
        // "<tool_call>\n<function=NAME>\n"
        for l in ["<tool_call>", "\n", "<function="] {
            match lit(s, l) { Lit::Full(n) => s = &s[n..], Lit::Partial => return Ok(()), Lit::No => return Err(()) }
        }
        let Some(tool) = info.tools.iter().filter(|t| s.starts_with(&format!("{}>", t.name))).max_by_key(|t| t.name.len()) else {
            return if info.tools.iter().any(|t| format!("{}>", t.name).starts_with(s)) { Ok(()) } else { Err(()) };
        };
        s = &s[tool.name.len() + 1..];
        match lit(s, "\n") { Lit::Full(n) => s = &s[n..], Lit::Partial => return Ok(()), Lit::No => return Err(()) }
        let mut args = String::from("{");
        calls.push((tool.name.clone(), args.clone()));
        let ci = calls.len() - 1;
        let mut seen_req: Vec<bool> = tool.params.iter().map(|_| false).collect();
        let mut in_optional = false;
        loop {
            // "</function>\n" closes the call (all required args present)
            if s.starts_with("</function>") || (!s.is_empty() && "</function>".starts_with(s) && !"<parameter=".starts_with(s)) {
                if tool.params.iter().zip(&seen_req).any(|(p, &sn)| p.required && !sn) { return if partial && s.len() < "</function>".len() { Ok(()) } else { Err(()) }; }
                match lit(s, "</function>\n") { Lit::Full(n) => s = &s[n..], Lit::Partial => return Ok(()), Lit::No => return Err(()) }
                args.push('}');
                calls[ci].1 = args.clone();
                match lit(s, "</tool_call>") { Lit::Full(n) => s = &s[n..], Lit::Partial => return Ok(()), Lit::No => return Err(()) }
                s = skip_ws(s);
                break;
            }
            match lit(s, "<parameter=") { Lit::Full(n) => s = &s[n..], Lit::Partial => return Ok(()), Lit::No => return Err(()) }
            let Some((pi, p)) = tool.params.iter().enumerate().filter(|(_, p)| s.starts_with(&format!("{}>\n", p.name))).max_by_key(|(_, p)| p.name.len()) else {
                return if tool.params.iter().any(|p| format!("{}>\n", p.name).starts_with(s)) { Ok(()) } else { Err(()) };
            };
            // required args first (each once, any order), then optional ones (any, repeated)
            if p.required { if in_optional || seen_req[pi] { return Err(()); } seen_req[pi] = true; }
            else { if tool.params.iter().zip(&seen_req).any(|(q, &sn)| q.required && !sn) { return Err(()); } in_optional = true; }
            s = &s[p.name.len() + 2..];
            if args.len() > 1 { args.push(','); }
            args += &serde_json::to_string(&p.name).unwrap();
            args.push(':');
            let end = s.find(ARG_END);
            let raw_all = match end { Some(e) => &s[..e], None => s };
            let kind = match p.kind { Kind::Mixed => if end.is_some() && json_ok(raw_all.trim()) { Kind::Json } else if end.is_some() { Kind::Str } else { Kind::Str }, k => k };
            match end {
                Some(e) => {
                    let v = &s[..e];
                    if kind == Kind::Str { args.push('"'); args += &json_str_body(v); args.push('"'); } else { args += v.trim(); }
                    s = &s[e + ARG_END.len()..];
                    calls[ci].1 = args.clone();
                }
                None => {
                    // incomplete value: stream what cannot be part of the closing tag
                    // JSON-typed values never include a partial closing tag; a raw string does in the final parse
                    let keep = if partial || p.kind != Kind::Str { s.len() - hold(s, &[ARG_END]) } else { s.len() };
                    let v = &s[..keep];
                    let mut a = args.clone();
                    // a mixed-type value is typed only once complete (atomic JSON alternative or the raw string)
                    if p.kind == Kind::Mixed && json_prefix(v, p.types) {} else if kind == Kind::Str || p.kind == Kind::Mixed { a.push('"'); a += &json_str_body(v); } else { a += v; }
                    calls[ci].1 = a;
                    return Ok(());
                }
            }
        }
    }
}

/// parse the generated text. thinking: the prompt ended inside <think> (generation prompt "...<think>\n").
/// partial: streaming state (hold back possible delimiter prefixes); otherwise the final parse.
pub fn parse_msg(text: &str, thinking: bool, info: Option<&ToolsInfo>, partial: bool) -> Msg {
    let mut m = Msg::default();
    let mut rest: &str = skip_ws(text);
    if thinking {
        const TE: [&str; 3] = ["\n</think>", "</think>", "<tool_call>"];
        match find_first(rest, &TE) {
            Some((i, d)) => {
                m.reasoning = rest[..i].to_string();
                rest = if d == "<tool_call>" { &rest[i..] } else { skip_ws(&rest[i + d.len()..]) };
            }
            None => {
                let k = if partial { rest.len() - hold(rest, &TE) } else { rest.len() };
                m.reasoning = rest[..k].to_string();
                return m;
            }
        }
    }
    let Some(info) = info else {
        m.content = rest.to_string();
        return m;
    };
    const CE: [&str; 3] = ["\n\n<tool_call>", "\n<tool_call>", "<tool_call>"];
    match find_first(rest, &CE) {
        None => {
            let k = if partial { rest.len() - hold(rest, &CE) } else { rest.len() };
            m.content = rest[..k].to_string();
        }
        Some((i, d)) => {
            m.content = rest[..i].to_string();
            let calls_text = &rest[i + d.len() - "<tool_call>".len()..];
            let mut calls = vec![];
            // partial: what was parsed before a mismatch is kept; final: a mismatch drops the calls
            if parse_calls(calls_text, info, partial, &mut calls).is_ok() || partial { m.calls = calls; } else { m.failed = true; }
        }
    }
    m
}

/// xtx parse-stream --body REQUEST.json --text F: the message after every token (same lines as the oracle's
/// `parse BODY TEXT stream`), then the final parse
pub fn stream_cmd(a: &[String]) -> anyhow::Result<()> {
    use crate::opt;
    use anyhow::Context;
    let g = crate::gguf::Gguf::open(opt(a, "--model").context("--model")?)?;
    let tk = crate::tokenizer::Tokenizer::from_gguf(&g)?;
    let body: Value = serde_json::from_str(&std::fs::read_to_string(opt(a, "--body").context("--body")?)?)?;
    let text = std::fs::read_to_string(opt(a, "--text").context("--text")?)?;
    let prompt = crate::chat::render(&body, true)?;
    let thinking = prompt.ends_with("<think>\n");
    let info = ToolsInfo::from_request(&body);
    let ids = tk.encode(&text, true);
    let mut bytes = vec![];
    let line = |m: &Msg| {
        let t: Vec<Value> = m.calls.iter().map(|(n, a)| serde_json::json!([n, a])).collect();
        println!("{}", serde_json::json!({"r": m.reasoning, "c": m.content, "t": t}));
    };
    for &t in &ids {
        bytes.extend(tk.token_bytes(t));
        let s = String::from_utf8_lossy(&bytes[..crate::server::valid_utf8_len(&bytes)]).into_owned();
        line(&parse_msg(&s, thinking, info.as_ref(), true));
    }
    // llama-server's finish() after streaming keeps the last partial message when the final parse fails
    let fin = parse_msg(&String::from_utf8_lossy(&bytes), thinking, info.as_ref(), false);
    if fin.failed { let mut last = parse_msg(&String::from_utf8_lossy(&bytes), thinking, info.as_ref(), true); last.failed = true; line(&last); } else { line(&fin); }
    Ok(())
}

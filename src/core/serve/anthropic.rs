//! Anthropic's Messages API (POST /v1/messages, /v1/messages/count_tokens) on top of the chat-completions path: `to_chat`
//! (images become image_url parts when the server has an encoder)
//! turns the request into a chat-completions body, http.rs runs it like any other chat request, and `from_chat` /
//! `Events` turn the answer back. Not supported by the engine and therefore handled here: images and binary documents
//! become a text note, server-side tools (web_search_... etc.) are dropped (400 when nothing else is offered), and
//! thinking budgets are ignored (the effort is passed on).
use serde_json::{json, Value};

fn s<'a>(v: &'a Value, k: &str) -> &'a str { v.get(k).and_then(|x| x.as_str()).unwrap_or("") }
fn arr(v: &Value) -> &[Value] { v.as_array().map_or(&[], |a| &a[..]) }

/// request fields that mean the same in both APIs (the rest are xtx's / llama-server's own names, accepted as extras)
const SAME: [&str; 14] = ["max_tokens", "temperature", "top_p", "top_k", "min_p", "presence_penalty", "frequency_penalty", "repeat_penalty", "seed", "stream",
    "chat_template_kwargs", "parallel_tool_calls", "ignore_eos", "xtx_draft_learn"];

/// the text of a string or of a list of content blocks (text blocks joined by a newline)
fn text_of(c: &Value) -> Result<String, String> {
    match c {
        Value::String(t) => Ok(t.clone()),
        Value::Null => Ok(String::new()),
        Value::Array(a) => {
            let mut o: Vec<String> = vec![];
            for b in a { if let Some(t) = block_text(b)? { o.push(t); } }
            Ok(o.join("\n"))
        }
        _ => Err("content must be a string or an array of content blocks".into()),
    }
}
/// the content of a user message or a tool result: a string, or chat-completions parts when the model takes images and there are some
fn content_of(c: &Value) -> Result<Value, String> {
    if !crate::core::serve::media::on() || !arr(c).iter().any(|b| s(b, "type") == "image") { return Ok(json!(text_of(c)?)); }
    let (mut o, mut text): (Vec<Value>, bool) = (vec![], false);
    for b in arr(c) {
        if s(b, "type") == "image" {
            let src = &b["source"];
            let url = match s(src, "type") {
                "base64" => format!("data:{};base64,{}", s(src, "media_type"), s(src, "data")),
                "url" => s(src, "url").to_string(),
                t => return Err(format!("image source type {t:?} is not supported")),
            };
            o.push(json!({"type": "image_url", "image_url": {"url": url}}));
            text = false;
        } else if let Some(t) = block_text(b)? {
            o.push(json!({"type": "text", "text": if text { format!("\n{t}") } else { t }}));
            text = true;
        }
    }
    Ok(Value::Array(o))
}
/// one user / tool-result block as text (None: a block without text for the model)
fn block_text(b: &Value) -> Result<Option<String>, String> {
    Ok(match s(b, "type") {
        "text" => Some(s(b, "text").to_string()),
        "image" => Some("[image omitted: this model cannot see images]".into()),
        "document" => {
            let src = &b["source"];
            Some(match s(src, "type") { "text" => s(src, "data").to_string(), "content" => text_of(&src["content"])?, _ => "[document omitted: this model reads text only]".into() })
        }
        "search_result" => Some(format!("{}\n{}\n{}", s(b, "title"), s(b, "source"), text_of(&b["content"])?)),
        "tool_reference" => Some(format!("[tool loaded: {}]", s(b, "tool_name"))),
        "" => return Err("content block without a type".into()),
        _ => None,
    })
}

fn push_msg(m: &Value, out: &mut Vec<Value>) -> Result<(), String> {
    let role = s(m, "role");
    let content = &m["content"];
    match role {
        "assistant" => {
            if content.is_string() { out.push(json!({"role": "assistant", "content": content})); return Ok(()); }
            let (mut text, mut think, mut calls) = (String::new(), String::new(), vec![]);
            for b in arr(content) {
                match s(b, "type") {
                    "text" => text += s(b, "text"),
                    "thinking" => think += s(b, "thinking"),
                    "tool_use" => {
                        let input = if b["input"].is_object() { b["input"].clone() } else { json!({}) };
                        calls.push(json!({"id": s(b, "id"), "type": "function", "function": {"name": s(b, "name"), "arguments": input}}));
                    }
                    _ => {}
                }
            }
            let mut o = json!({"role": "assistant", "content": text});
            if !think.is_empty() { o["reasoning_content"] = json!(think); }
            if !calls.is_empty() { o["tool_calls"] = json!(calls); }
            out.push(o);
        }
        "user" | "system" => {
            if role == "system" || !content.is_array() { out.push(json!({"role": role, "content": text_of(content)?})); return Ok(()); }
            // the results answer the calls of the turn before, so they come first
            let mut n = 0;
            for b in arr(content).iter().filter(|b| s(b, "type") == "tool_result") {
                let mut t = content_of(&b["content"])?;
                if b["is_error"] == json!(true) {
                    let note = "[The tool call failed]\n";
                    match &mut t {
                        Value::Array(p) => p.insert(0, json!({"type": "text", "text": note})),
                        x => *x = json!(format!("{note}{}", x.as_str().unwrap_or(""))),
                    }
                }
                out.push(json!({"role": "tool", "tool_call_id": s(b, "tool_use_id"), "content": t}));
                n += 1;
            }
            let rest: Vec<Value> = arr(content).iter().filter(|b| s(b, "type") != "tool_result").cloned().collect();
            if !rest.is_empty() || n == 0 { out.push(json!({"role": "user", "content": content_of(&Value::Array(rest))?})); }
        }
        r => return Err(format!("messages: unexpected role {r:?}")),
    }
    Ok(())
}

/// the chat-completions body of a Messages request (Err: the message of a 400)
pub(crate) fn to_chat(r: &Value, efforts: &[&str]) -> Result<Value, String> {
    let list = r.get("messages").and_then(|m| m.as_array()).ok_or("messages: Field required")?;
    if list.is_empty() { return Err("messages: at least one message is required".into()); }
    let mut msgs = vec![];
    let sys = match &r["system"] {
        Value::String(t) => t.clone(),
        // Claude Code's billing line differs per request and would defeat the prompt cache
        v => arr(v).iter().map(|b| s(b, "text")).filter(|t| !t.is_empty() && !t.starts_with("x-anthropic-billing-header")).collect::<Vec<_>>().join("\n\n"),
    };
    if !sys.is_empty() { msgs.push(json!({"role": "system", "content": sys})); }
    for m in list { push_msg(m, &mut msgs)?; }
    let mut o = json!({"messages": msgs, "stream_options": {"include_usage": true}});
    for k in SAME { if let Some(v) = r.get(k).filter(|v| !v.is_null()) { o[k] = v.clone(); } }
    if let Some(v) = r.get("stop_sequences").filter(|v| v.is_array()) { o["stop"] = v.clone(); }
    let all = arr(&r["tools"]);
    let tools: Vec<Value> = all.iter().filter(|t| t.get("input_schema").is_some()).map(|t| json!({"type": "function", "function": {
        "name": s(t, "name"), "description": s(t, "description"), "parameters": t["input_schema"]}})).collect();
    if tools.is_empty() && !all.is_empty() { return Err(format!("tools: server tool {:?} is not supported by this server", s(&all[0], "type"))); }
    if !tools.is_empty() {
        o["tools"] = json!(tools);
        let c = &r["tool_choice"];
        match s(c, "type") {
            "any" => o["tool_choice"] = json!("required"),
            "none" => o["tool_choice"] = json!("none"),
            "tool" => o["tool_choice"] = json!({"type": "function", "function": {"name": s(c, "name")}}),
            _ => {}
        }
        if c["disable_parallel_tool_use"] == true { o["parallel_tool_calls"] = json!(false); }
    }
    if s(&r["thinking"], "type") == "disabled" {
        if !o["chat_template_kwargs"].is_object() { o["chat_template_kwargs"] = json!({}); }
        o["chat_template_kwargs"]["enable_thinking"] = json!(false);
    }
    if o["chat_template_kwargs"]["enable_thinking"] != false {
        let e = r.get("reasoning_effort").or_else(|| r.pointer("/output_config/effort")).and_then(|e| e.as_str());
        // a level that the template does not have: the nearest one (medium: the next higher)
        if let Some(e) = e { o["reasoning_effort"] = json!(match e { e if efforts.contains(&e) => e, "minimal" => "low", "medium" => "high", "max" => "xhigh", e => e }); }
    }
    if o["chat_template_kwargs"].is_null() { o.as_object_mut().unwrap().remove("chat_template_kwargs"); }
    Ok(o)
}

/// (HTTP status, body) of an error in Anthropic's shape, from the OpenAI-style error body
pub(crate) fn error(code: u16, body: &str) -> (u16, String) {
    let v: Value = serde_json::from_str(body).unwrap_or(Value::Null);
    let e = &v["error"];
    let mut msg = e["message"].as_str().unwrap_or("request failed").to_string();
    // the wording clients look for to compact the conversation
    if s(e, "type") == "exceed_context_size_error" { msg = format!("prompt is too long: {} tokens > {} maximum", e["n_prompt_tokens"], e["n_ctx"]); }
    let (code, ty) = match code { 400 => (400, "invalid_request_error"), 404 => (404, "not_found_error"), 503 => (529, "overloaded_error"), c => (c, "api_error") };
    (code, json!({"type": "error", "error": {"type": ty, "message": msg}}).to_string())
}

fn msg_id(id: &str) -> String { format!("msg_{}", id.trim_start_matches("chatcmpl-")) }
fn tool_id(id: &Value) -> String { format!("toolu_{}", id.as_str().unwrap_or("")) }
/// (stop_reason, stop_sequence) from the finish reason and the matched stop string (`stop_word`, set by SlotResponder)
fn stop_of(finish: &str, v: &Value) -> (&'static str, Value) {
    let w = s(v, "stop_word");
    match finish {
        "tool_calls" => ("tool_use", Value::Null),
        "length" => ("max_tokens", Value::Null),
        _ if !w.is_empty() => ("stop_sequence", json!(w)),
        _ => ("end_turn", Value::Null),
    }
}
fn usage_of(u: &Value) -> Value {
    let n = |v: &Value| v.as_u64().unwrap_or(0);
    let (p, c) = (n(&u["prompt_tokens"]), n(&u["prompt_tokens_details"]["cached_tokens"]));
    json!({"input_tokens": p.saturating_sub(c), "cache_creation_input_tokens": 0, "cache_read_input_tokens": c, "output_tokens": n(&u["completion_tokens"])})
}

/// the text a trailing assistant message already holds (the engine repeats it, the Messages API does not)
#[derive(Default)]
pub(crate) struct Skip { think: String, text: String }
impl Skip {
    pub(crate) fn of(chat: &Value) -> Skip {
        match arr(&chat["messages"]).last() {
            Some(m) if s(m, "role") == "assistant" => Skip { think: s(m, "reasoning_content").into(), text: s(m, "content").into() },
            _ => Skip::default(),
        }
    }
    fn cut<'t>(left: &mut String, t: &'t str) -> &'t str {
        let n: usize = left.chars().zip(t.chars()).take_while(|(a, b)| a == b).map(|(a, _)| a.len_utf8()).sum();
        if n < t.len() { left.clear(); } else { left.drain(..n); }
        &t[n..]
    }
}

/// the Messages answer of a whole chat-completions answer
pub(crate) fn from_chat(body: &str, mut skip: Skip) -> String {
    let v: Value = serde_json::from_str(body).unwrap_or(Value::Null);
    let (ch, mut content) = (&v["choices"][0], vec![]);
    let m = &ch["message"];
    let (think, text) = (Skip::cut(&mut skip.think, s(m, "reasoning_content")), Skip::cut(&mut skip.text, s(m, "content")));
    if !think.is_empty() { content.push(json!({"type": "thinking", "thinking": think, "signature": ""})); }
    if !text.is_empty() { content.push(json!({"type": "text", "text": text})); }
    for c in arr(&m["tool_calls"]) {
        let input: Value = serde_json::from_str(s(&c["function"], "arguments")).unwrap_or_else(|_| json!({}));
        content.push(json!({"type": "tool_use", "id": tool_id(&c["id"]), "name": c["function"]["name"], "input": input}));
    }
    let (reason, seq) = stop_of(s(ch, "finish_reason"), &v);
    json!({"id": msg_id(s(&v, "id")), "type": "message", "role": "assistant", "model": v["model"], "content": content,
        "stop_reason": reason, "stop_sequence": seq, "usage": usage_of(&v["usage"])}).to_string()
}

#[derive(Clone, Copy, PartialEq)]
enum Block { Think, Text, Tool(u64) }

/// a streamed answer: chat-completion chunks in, server-sent Messages events out
pub(crate) struct Events { open: Option<Block>, index: usize, finish: String, last: Value, skip: Skip }
impl Events {
    pub(crate) fn new(skip: Skip) -> Events { Events { open: None, index: 0, finish: "stop".into(), last: Value::Null, skip } }
    fn ev(v: Value) -> String { format!("event: {}\ndata: {v}\n\n", s(&v, "type")) }
    /// message_start, sent as soon as the request is accepted (a long prompt takes many seconds)
    pub(crate) fn start(id: &str, model: &str, prompt_tokens: usize) -> String {
        Self::ev(json!({"type": "message_start", "message": {"id": msg_id(id), "type": "message", "role": "assistant", "model": model, "content": [],
            "stop_reason": null, "stop_sequence": null,
            "usage": {"input_tokens": prompt_tokens, "cache_creation_input_tokens": 0, "cache_read_input_tokens": 0, "output_tokens": 0}}}))
    }
    pub(crate) fn ping() -> String { Self::ev(json!({"type": "ping"})) }
    fn close(&mut self, o: &mut String) {
        if self.open.take().is_some() { *o += &Self::ev(json!({"type": "content_block_stop", "index": self.index})); self.index += 1; }
    }
    fn open(&mut self, b: Block, block: Value, o: &mut String) {
        if self.open == Some(b) { return; }
        self.close(o);
        self.open = Some(b);
        *o += &Self::ev(json!({"type": "content_block_start", "index": self.index, "content_block": block}));
    }
    fn delta(&self, d: Value, o: &mut String) { *o += &Self::ev(json!({"type": "content_block_delta", "index": self.index, "delta": d})); }
    pub(crate) fn chunk(&mut self, c: &str) -> String {
        let mut o = String::new();
        let Ok(v) = serde_json::from_str::<Value>(c) else { return o };
        let d = &v["choices"][0]["delta"];
        let t = Skip::cut(&mut self.skip.think, s(d, "reasoning_content"));
        if !t.is_empty() {
            self.open(Block::Think, json!({"type": "thinking", "thinking": "", "signature": ""}), &mut o);
            self.delta(json!({"type": "thinking_delta", "thinking": t}), &mut o);
        }
        let t = Skip::cut(&mut self.skip.text, s(d, "content"));
        if !t.is_empty() {
            self.open(Block::Text, json!({"type": "text", "text": ""}), &mut o);
            self.delta(json!({"type": "text_delta", "text": t}), &mut o);
        }
        for c in arr(&d["tool_calls"]) {
            let f = &c["function"];
            self.open(Block::Tool(c["index"].as_u64().unwrap_or(0)), json!({"type": "tool_use", "id": tool_id(&c["id"]), "name": f["name"], "input": {}}), &mut o);
            if !s(f, "arguments").is_empty() { self.delta(json!({"type": "input_json_delta", "partial_json": s(f, "arguments")}), &mut o); }
        }
        if let Some(f) = v["choices"][0]["finish_reason"].as_str() { self.finish = f.into(); }
        if v.get("usage").is_some() { self.last = v; }
        o
    }
    /// the closing events; `code` / `body` as in Out::Done
    pub(crate) fn done(&mut self, code: u16, body: &str) -> String {
        if code != 200 { return Self::ev(serde_json::from_str(&error(code, body).1).unwrap()); }
        let mut o = String::new();
        self.close(&mut o);
        let (reason, seq) = stop_of(&self.finish, &self.last);
        o += &Self::ev(json!({"type": "message_delta", "delta": {"stop_reason": reason, "stop_sequence": seq}, "usage": usage_of(&self.last["usage"])}));
        o + &Self::ev(json!({"type": "message_stop"}))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    const E3: &[&str] = &["low", "high", "xhigh"];
    fn chat3(r: &Value) -> Result<Value, String> { to_chat(r, E3) }
    fn evs(t: &str) -> Vec<Value> { t.split("\n\n").filter(|x| !x.is_empty()).map(|x| serde_json::from_str(x.split_once("data: ").unwrap().1).unwrap()).collect() }

    #[test]
    fn anthropic_request_keeps_order_and_history() {
        let r = json!({"max_tokens": 5, "stop_sequences": ["X"], "thinking": {"type": "adaptive"}, "output_config": {"effort": "medium"},
            "system": [{"type": "text", "text": "x-anthropic-billing-header: cch=1"}, {"type": "text", "text": "A"}, {"type": "text", "text": "B"}],
            "tools": [{"name": "f", "description": "d", "input_schema": {"type": "object"}}, {"type": "web_search_20250305", "name": "web_search"}],
            "tool_choice": {"type": "any", "disable_parallel_tool_use": true},
            "messages": [{"role": "user", "content": "hi"},
                {"role": "assistant", "content": [{"type": "thinking", "thinking": "T", "signature": ""}, {"type": "text", "text": "ok"}, {"type": "tool_use", "id": "c1", "name": "f", "input": {"b": 1, "a": 2}}]},
                {"role": "user", "content": [{"type": "text", "text": "next"}, {"type": "tool_result", "tool_use_id": "c1", "content": [{"type": "text", "text": "R"}, {"type": "image"}]}]}]});
        let o = chat3(&r).unwrap();
        assert_eq!(o["messages"], json!([{"role": "system", "content": "A\n\nB"}, {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "ok", "reasoning_content": "T", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "f", "arguments": {"b": 1, "a": 2}}}]},
            {"role": "tool", "tool_call_id": "c1", "content": "R\n[image omitted: this model cannot see images]"}, {"role": "user", "content": "next"}]));
        assert!(o["messages"][2].to_string().contains(r#"{"b":1,"a":2}"#));
        assert_eq!((o["tools"].as_array().unwrap().len(), &o["tool_choice"], &o["parallel_tool_calls"], &o["reasoning_effort"], &o["stop"]),
            (1, &json!("required"), &json!(false), &json!("high"), &json!(["X"])));
        assert!(o.get("chat_template_kwargs").is_none());
    }

    #[test]
    fn anthropic_effort_uses_the_levels_of_the_model() {
        let run = |e: &str, l: &[&str]| to_chat(&json!({"messages": [{"role": "user", "content": "x"}], "output_config": {"effort": e}}), l).unwrap()["reasoning_effort"].clone();
        let e4 = &["low", "medium", "high", "xhigh"];
        for (e, a, b) in [("minimal", "low", "low"), ("low", "low", "low"), ("medium", "high", "medium"), ("high", "high", "high"), ("max", "xhigh", "xhigh")] {
            assert_eq!((run(e, E3), run(e, e4)), (json!(a), json!(b)), "{e}");
        }
    }

    #[test]
    fn anthropic_failed_tool_result_says_so() {
        let run = |e: Value| {
            let mut b = json!({"type": "tool_result", "tool_use_id": "c1", "content": "no such file"});
            if !e.is_null() { b["is_error"] = e; }
            chat3(&json!({"messages": [{"role": "user", "content": [b]}]})).unwrap()["messages"][0].clone()
        };
        assert_eq!(run(json!(true)), json!({"role": "tool", "tool_call_id": "c1", "content": "[The tool call failed]\nno such file"}));
        for e in [json!(false), Value::Null] { assert_eq!(run(e)["content"], "no such file"); }
    }

    #[test]
    fn anthropic_request_errors_and_thinking_off() {
        assert!(chat3(&json!({})).is_err() && chat3(&json!({"messages": []})).is_err());
        assert!(chat3(&json!({"messages": [{"role": "robot", "content": "x"}]})).is_err());
        assert!(chat3(&json!({"messages": [{"role": "user", "content": "x"}], "tools": [{"type": "web_search_20250305", "name": "w"}]})).is_err());
        let o = chat3(&json!({"messages": [{"role": "user", "content": "x"}], "thinking": {"type": "disabled"}, "output_config": {"effort": "max"}})).unwrap();
        assert_eq!(o["chat_template_kwargs"], json!({"enable_thinking": false}));
        assert!(o.get("reasoning_effort").is_none());
        let (c, b) = error(400, r#"{"error":{"type":"exceed_context_size_error","message":"m","n_prompt_tokens":9,"n_ctx":8}}"#);
        assert_eq!((c, b.contains("prompt is too long: 9 tokens > 8 maximum")), (400, true));
        assert_eq!(error(503, "{}").0, 529);
    }

    #[test]
    fn anthropic_stream_blocks_are_ordered_and_closed() {
        let mut e = Events::new(Skip::default());
        let mut t = String::new();
        for d in [json!({"role": "assistant", "content": null}), json!({"reasoning_content": "a"}), json!({"content": "b"}),
            json!({"tool_calls": [{"index": 0, "id": "i", "function": {"name": "f"}}]}), json!({"tool_calls": [{"index": 0, "function": {"arguments": "{}"}}]}),
            json!({"tool_calls": [{"index": 1, "id": "j", "function": {"name": "g", "arguments": "{\"x\":1}"}}]})] {
            t += &e.chunk(&json!({"choices": [{"finish_reason": null, "delta": d}]}).to_string());
        }
        t += &e.chunk(&json!({"choices": [{"finish_reason": "tool_calls", "delta": {}}]}).to_string());
        t += &e.chunk(&json!({"choices": [], "usage": {"prompt_tokens": 10, "completion_tokens": 3, "prompt_tokens_details": {"cached_tokens": 8}}}).to_string());
        t += &e.done(200, "");
        let v = evs(&t);
        let kinds: Vec<String> = v.iter().map(|x| format!("{}{}", s(x, "type").replace("content_block_", ""), x["index"].as_u64().map(|i| i.to_string()).unwrap_or_default())).collect();
        assert_eq!(kinds.join(" "), "start0 delta0 stop0 start1 delta1 stop1 start2 delta2 stop2 start3 delta3 stop3 message_delta message_stop");
        assert_eq!(v[6]["content_block"], json!({"type": "tool_use", "id": "toolu_i", "name": "f", "input": {}}));
        assert_eq!(v[12]["delta"]["stop_reason"], "tool_use");
        assert_eq!(v[12]["usage"], json!({"input_tokens": 2, "cache_creation_input_tokens": 0, "cache_read_input_tokens": 8, "output_tokens": 3}));
    }

    #[test]
    fn anthropic_prefill_is_not_repeated() {
        let sk = || Skip { think: String::new(), text: "Žába ".into() };
        let mut e = Events::new(sk());
        let t: String = ["Žá", "ba s", "káče"].iter().map(|x| e.chunk(&json!({"choices": [{"delta": {"content": x}}]}).to_string())).collect();
        let got: String = evs(&t).iter().map(|x| s(&x["delta"], "text").to_string()).collect();
        assert_eq!(got, "skáče");
        let v: Value = serde_json::from_str(&from_chat(&json!({"stop_word": "Q", "choices": [{"finish_reason": "stop", "message": {"content": "Žába skáče"}}]}).to_string(), sk())).unwrap();
        assert_eq!((&v["content"][0]["text"], &v["stop_reason"], &v["stop_sequence"]), (&json!("skáče"), &json!("stop_sequence"), &json!("Q")));
    }
}

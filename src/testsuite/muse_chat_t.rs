//! Tier 0: the Muse-Glimmer chat format (models/dense/muse_chat.rs) against llama.cpp upstream's rendering of the same
//! request bodies (tests/ref/muse_chat_cases.json, tools/gen_muse_fixtures.py): prompt text, generation prompt and error
//! cases need no model; prompt token ids (BOS + text) and the prefill tokens are checked with the real vocabulary
//! (model-gated, $XTX_MUSE_MODEL). Bodies with `tools` are refused by xtx (tool definitions not written yet).
use super::util::repo;
use crate::models::dense::muse_chat::{render, MuseChat, GEN_PROMPT};
use serde_json::{json, Value};

fn cases() -> Vec<Value> {
    let f: Value = serde_json::from_str(&std::fs::read_to_string(repo("tests/ref/muse_chat_cases.json")).unwrap()).unwrap();
    f["cases"].as_array().unwrap().clone()
}
fn has_tools(b: &Value) -> bool { b.get("tools").and_then(|t| t.as_array()).map(|t| !t.is_empty()).unwrap_or(false) }

#[test]
fn muse_prompt_text_matches_llama_cpp() {
    let mut bad = vec![];
    let cs = cases();
    let mut compared = 0;
    for (i, c) in cs.iter().enumerate() {
        let r = render(&c["body"], "2000-01-01");
        if has_tools(&c["body"]) {
            if r.is_ok() { bad.push(format!("case {i}: a body with tools must be refused (not written yet)")); }
            continue;
        }
        match (r, c.get("error")) {
            (Ok(_), Some(e)) => bad.push(format!("case {i}: xtx accepted, llama.cpp: {e}")),
            (Err(e), None) => bad.push(format!("case {i}: xtx error {e:#}, llama.cpp accepted")),
            (Err(_), Some(_)) => {}
            (Ok(r), None) => {
                compared += 1;
                if r.prompt != c["prompt"].as_str().unwrap() { bad.push(format!("case {i}: prompt\n xtx {:?}\n ref {:?}", r.prompt, c["prompt"])); }
                if r.gen_prompt != c["generation_prompt"].as_str().unwrap() { bad.push(format!("case {i}: generation prompt xtx {:?} ref {:?}", r.gen_prompt, c["generation_prompt"])); }
            }
        }
    }
    assert!(bad.is_empty(), "{} of {} cases differ:\n{}", bad.len(), cs.len(), bad.join("\n"));
    assert!(compared >= 28, "{compared} cases compared");
}

#[test]
fn muse_date_effort_and_errors() {
    let u = json!({"role": "user", "content": "x"});
    // today's date when the request gives none; null or "" remove the line
    assert!(render(&json!({"messages": [u]}), "2031-03-02").unwrap().prompt.contains("\n\nCurrent date: 2031-03-02.\n\n"));
    for d in [Value::Null, json!("")] {
        let p = render(&json!({"messages": [u], "chat_template_kwargs": {"current_date": d}}), "2031-03-02").unwrap().prompt;
        assert!(!p.contains("Current date"), "{p:?}");
    }
    let d = crate::models::dense::chat::today_fmt("%Y-%m-%d");
    assert!(d.len() == 10 && d.as_bytes()[4] == b'-' && d.as_bytes()[7] == b'-', "{d:?}");
    // reasoning effort: kwargs, top-level override, "none" -> default, a bad value is an error
    let strength = |b: Value| { let p = render(&b, "d").unwrap().prompt; p.split("Reasoning strength: ").nth(1).unwrap().split('.').next().unwrap().to_string() };
    assert_eq!(strength(json!({"messages": [u]})), "512");
    assert_eq!(strength(json!({"messages": [u], "chat_template_kwargs": {"reasoning_effort": "medium"}})), "32");
    assert_eq!(strength(json!({"messages": [u], "chat_template_kwargs": {"reasoning_effort": "medium"}, "reasoning_effort": "high"})), "256");
    assert_eq!(strength(json!({"messages": [u], "chat_template_kwargs": {"reasoning_effort": "low"}, "reasoning_effort": "off"})), "512");
    assert!(render(&json!({"messages": [u], "reasoning_effort": "max"}), "d").is_err());
    assert!(render(&json!({"messages": [u], "chat_template_kwargs": {"reasoning_effort": 3}}), "d").is_err());
    // generation prompt, no BOS text in the prompt
    let r = render(&json!({"messages": [u]}), "d").unwrap();
    assert!(r.prompt.ends_with(GEN_PROMPT) && r.gen_prompt == GEN_PROMPT && !r.prompt.contains("<|begin_of_text|>"));
    // refused: tools, a JSON-schema response format, image parts, 2 trailing assistant messages, a continued tool call,
    // a tool message without a name, arguments that are not an object
    let a = json!({"role": "assistant", "content": "a"});
    let tc = json!({"id": "c", "type": "function", "function": {"name": "f", "arguments": {}}});
    for b in [json!({"messages": [u], "tools": [{"type": "function", "function": {"name": "f"}}]}),
              json!({"messages": [u], "response_format": {"type": "json_schema", "json_schema": {"schema": {}}}}),
              json!({"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "x"}}]}]}),
              json!({"messages": [u, a, a]}),
              json!({"messages": [u, {"role": "assistant", "tool_calls": [tc]}]}),
              json!({"messages": [u, {"role": "tool", "content": "r"}]}),
              json!({"messages": [u, {"role": "assistant", "tool_calls": [{"function": {"name": "f", "arguments": "[1]"}}]}, u]})] {
        assert!(render(&b, "d").is_err(), "{b}");
    }
}

#[test]
fn muse_prompt_tokens_match_llama_cpp() {
    let Some(tk) = super::tok_t::real_muse() else { return };
    use crate::core::chat::ChatFormat;
    let mut bad = vec![];
    for (i, c) in cases().iter().enumerate() {
        if c.get("error").is_some() || has_tools(&c["body"]) { continue; }
        let r = render(&c["body"], "2000-01-01").unwrap();
        let ids = |k: &str| -> Vec<i32> { c[k].as_array().unwrap().iter().map(|x| x.as_i64().unwrap() as i32).collect() };
        if tk.encode_prompt(&r.prompt) != ids("prompt_tokens") { bad.push(format!("case {i}: prompt tokens")); }
        if tk.encode(&r.gen_prompt, true) != ids("prefill") { bad.push(format!("case {i}: prefill tokens")); }
        let (cs, forced) = MuseChat.chat_setup(tk, &c["body"]).unwrap();
        if cs.prompt != ids("prompt_tokens") || forced || cs.grammar.is_some() || cs.q4_prefix.is_some() { bad.push(format!("case {i}: chat_setup")); }
    }
    assert!(bad.is_empty(), "{}", bad.join("\n"));
    let with_tools = cases().into_iter().find(|c| has_tools(&c["body"])).unwrap();
    assert!(MuseChat.chat_setup(tk, &with_tools["body"]).is_err());
}

/// the content text of `xtx serve` (models/dense/serve.rs server_text, the reference of the serve smoke test): the
/// Muse-Glimmer special tokens are control tokens (GGUF type 3), so llama.cpp renders them as nothing without `special`;
/// the recipient text around them stays (no output parser yet)
#[test]
fn muse_server_text_hides_control_tokens() {
    let Some(tk) = super::tok_t::real_muse() else { return };
    let ids = tk.encode(" to=self<|message|>Think.<|eom|><|start|>assistant to=user<|message|>Paris.", true);
    for s in ["<|message|>", "<|eom|>", "<|start|>"] {
        let id = tk.encode(s, true);
        assert_eq!(id.len(), 1, "{s} is one token");
        assert_eq!(tk.types[id[0] as usize], 3, "{s} is a control token");
    }
    assert_eq!(crate::models::dense::serve::server_text(&tk, &ids), " to=selfThink.assistant to=userParis.");
}

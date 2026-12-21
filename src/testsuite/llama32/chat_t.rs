//! Tier 0: the Llama 3 chat format (models/dense/llama/chat.rs) against llama.cpp upstream's rendering of the same request bodies
//! (tests/ref/llama32/chat_cases.json, tools/llama32/gen_fixtures.py): prompt text, generation prompt and error cases need no
//! model; prompt token ids (BOS + text) and the grammar prefill tokens are checked with the real vocabulary (model-gated).
use super::super::util::repo;
use crate::models::dense::llama::chat::{render, today, LlamaChat};
use serde_json::{json, Value};

fn cases() -> Vec<Value> {
    let f: Value = serde_json::from_str(&std::fs::read_to_string(repo("tests/ref/llama32/chat_cases.json")).unwrap()).unwrap();
    f["cases"].as_array().unwrap().clone()
}

#[test]
fn llama3_prompt_text_matches_llama_cpp() {
    let mut bad = vec![];
    let cs = cases();
    for (i, c) in cs.iter().enumerate() {
        match (render(&c["body"], "01 Jan 2000"), c.get("error")) {
            (Ok(_), Some(e)) => bad.push(format!("case {i}: xtx accepted, llama.cpp: {e}")),
            (Err(e), None) => bad.push(format!("case {i}: xtx error {e:#}, llama.cpp accepted")),
            (Err(_), Some(_)) => {}
            (Ok(r), None) => {
                if r.prompt != c["prompt"].as_str().unwrap() { bad.push(format!("case {i}: prompt\n xtx {:?}\n ref {:?}", r.prompt, c["prompt"])); }
                if r.gen_prompt != c["generation_prompt"].as_str().unwrap() { bad.push(format!("case {i}: generation prompt xtx {:?} ref {:?}", r.gen_prompt, c["generation_prompt"])); }
            }
        }
    }
    assert!(bad.is_empty(), "{} of {} cases differ:\n{}", bad.len(), cs.len(), bad.join("\n"));
}

#[test]
fn llama3_date_and_kwargs() {
    let b = json!({"messages": [{"role": "user", "content": "x"}]});
    assert!(render(&b, "02 Mar 2031").unwrap().prompt.contains("Today Date: 02 Mar 2031\n\n"));
    let d = today();
    assert!(d.len() == 11 && d.as_bytes()[2] == b' ' && d.as_bytes()[6] == b' ', "{d:?}");
    assert!(render(&json!({"messages": [], "chat_template_kwargs": {"date_string": 5}}), &d).is_err());
    assert!(render(&json!({"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "x"}}]}]}), &d).is_err());
    // tools with no first user message
    assert!(render(&json!({"messages": [], "tools": [{"type": "function", "function": {"name": "f"}}]}), &d).is_err());
    // more than one tool call in one message
    let tc = json!({"type": "function", "function": {"name": "f", "arguments": {}}});
    assert!(render(&json!({"messages": [{"role": "user", "content": "x"}, {"role": "assistant", "tool_calls": [tc, tc]}, {"role": "user", "content": "y"}]}), &d).is_err());
}

#[test]
fn llama3_prompt_tokens_match_llama_cpp() {
    let Some(tk) = super::real() else { return };
    let mut bad = vec![];
    for (i, c) in cases().iter().enumerate() {
        if c.get("error").is_some() { continue; }
        let r = render(&c["body"], "01 Jan 2000").unwrap();
        let ids = |k: &str| -> Vec<i32> { c[k].as_array().unwrap().iter().map(|x| x.as_i64().unwrap() as i32).collect() };
        if tk.encode_prompt(&r.prompt) != ids("prompt_tokens") { bad.push(format!("case {i}: prompt tokens")); }
        if tk.encode(&r.gen_prompt, true) != ids("prefill") { bad.push(format!("case {i}: prefill tokens")); }
        // the server path (ChatFormat) gives the same prompt tokens for a request without tools
        if c["body"].get("tools").is_none() {
            use crate::core::chat::ChatFormat;
            let (cs, forced) = LlamaChat.chat_setup(tk, &c["body"]).unwrap();
            if cs.prompt != ids("prompt_tokens") || forced || cs.thinking || cs.grammar.is_some() || cs.q4_prefix.is_some() { bad.push(format!("case {i}: chat_setup")); }
        }
    }
    assert!(bad.is_empty(), "{}", bad.join("\n"));
    // a request with tools is refused by the server path (no tool grammar yet)
    use crate::core::chat::ChatFormat;
    let with_tools = cases().into_iter().find(|c| c["body"].get("tools").is_some() && c.get("error").is_none()).unwrap();
    assert!(LlamaChat.chat_setup(tk, &with_tools["body"]).is_err());
}

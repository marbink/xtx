//! Tier 0: the Muse-Glimmer chat format (models/dense/muse/chat.rs) against llama.cpp upstream's rendering of the same
//! request bodies (tests/ref/muse/chat_cases.json, tools/muse/gen_fixtures.py): prompt text, generation prompt and error
//! cases need no model; prompt token ids (BOS + text) and the prefill tokens are checked with the real vocabulary
//! (model-gated, $XTX_MUSE_MODEL). The output format (grammar text and parser, tools.rs) against tests/ref/muse/tool_cases.json
//! (tools/muse/check_tools.py --write).
use super::super::util::repo;
use crate::models::dense::muse::chat::{render, MuseChat, GEN_PROMPT};
use serde_json::{json, Value};

fn cases() -> Vec<Value> {
    let f: Value = serde_json::from_str(&std::fs::read_to_string(repo("tests/ref/muse/chat_cases.json")).unwrap()).unwrap();
    f["cases"].as_array().unwrap().clone()
}

#[test]
fn muse_prompt_text_matches_llama_cpp() {
    let mut bad = vec![];
    let cs = cases();
    let mut compared = 0;
    for (i, c) in cs.iter().enumerate() {
        let r = render(&c["body"], "2000-01-01");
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
    assert!(compared >= 30, "{compared} cases compared");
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
    let d = crate::models::dense::muse::chat::today();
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
    // refused: a tool that is not a function, image parts, 2 trailing assistant messages, a continued tool call,
    // a tool message without a name, arguments that are not an object
    let a = json!({"role": "assistant", "content": "a"});
    let tc = json!({"id": "c", "type": "function", "function": {"name": "f", "arguments": {}}});
    for b in [json!({"messages": [u], "tools": [{"type": "namespace", "name": "f"}]}),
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
    let Some(tk) = super::real() else { return };
    use crate::core::chat::ChatFormat;
    let mut bad = vec![];
    for (i, c) in cases().iter().enumerate() {
        if c.get("error").is_some() { continue; }
        let r = render(&c["body"], "2000-01-01").unwrap();
        let ids = |k: &str| -> Vec<i32> { c[k].as_array().unwrap().iter().map(|x| x.as_i64().unwrap() as i32).collect() };
        if tk.encode_prompt(&r.prompt) != ids("prompt_tokens") { bad.push(format!("case {i}: prompt tokens")); }
        if tk.encode(&r.gen_prompt, true) != ids("prefill") { bad.push(format!("case {i}: prefill tokens")); }
        let (cs, forced) = MuseChat.chat_setup(tk, &c["body"]).unwrap();
        if cs.prompt != ids("prompt_tokens") || forced || cs.grammar.is_some() != (c["grammar_sha256"] != "") || cs.out.is_none() { bad.push(format!("case {i}: chat_setup")); }
    }
    assert!(bad.is_empty(), "{}", bad.join("\n"));
}

/// the output format against llama.cpp: grammar text, final message; streaming: the message grows only (each partial
/// message is a prefix of the next one) and it never shows a delimiter
#[test]
fn muse_output_format_matches_llama_cpp() {
    use crate::core::serve::http::OutParser;
    use crate::models::dense::muse::tools::*;
    let f: Value = serde_json::from_str(&std::fs::read_to_string(repo("tests/ref/muse/tool_cases.json")).unwrap()).unwrap();
    let setup = |n: &str| { let b = &f["bodies"][n]; let t = tools_of(b).unwrap(); let c = choice_of(b, &t).unwrap(); (b, t, c) };
    let k = Ids { start: 200022, message: 200023, eom: 200007 };
    for (n, g) in f["grammars"].as_object().unwrap() {
        let (b, t, c) = setup(n);
        assert!(grammar_of(b, &t, &c, k).unwrap().unwrap() == g.as_str().unwrap(), "grammar of {n}");
    }
    // required: a comment can come before the call, a final text cannot replace it; only the named tool
    let (b, t, _) = setup("required");
    let named = choice_of(&json!({"tool_choice": {"type": "function", "function": {"name": "now"}}}), &t).unwrap();
    let g = grammar_of(b, &t, &named, k).unwrap().unwrap();
    assert!(g.contains("root ::= (start aside)* tool-calls\n") && g.contains("\"now\"") && !g.contains("get_weather") && b["tool_choice"] == "required");
    // response_format with tools: a call or the JSON message; with a required call the schema has no effect
    let mut b = f["bodies"]["one"].clone();
    b["response_format"] = json!({"type": "json_object"});
    let g = |c: &Choice| grammar_of(&b, &t, c, k).unwrap().unwrap();
    assert!(g(&Choice::default()).contains("root ::= (start analysis)* start response-format | (start aside)* tool-calls\n"));
    assert!(!g(&Choice { required: true, ..Default::default() }).contains("response-format"));
    assert!(!g(&Choice { none: true, ..Default::default() }).contains("tool-calls"));
    assert!(response_schema(&json!({"response_format": {"type": "xml"}})).is_err() && response_schema(&json!({"response_format": {"type": "text"}})).unwrap().is_none());
    for c in f["texts"].as_array().unwrap() {
        let (b, t, ch) = setup(c["body"].as_str().unwrap());
        let p = MuseOut::new(&render(b, "d").unwrap().gen_prompt, &t, &ch, response_schema(b).unwrap().is_some()).unwrap();
        let text = parse_prefix(c["text"].as_str().unwrap());
        let m = p.parse(&text, false);
        let calls: Vec<Value> = m.calls.iter().map(|(n, a)| json!({"name": n, "arguments": a})).collect();
        assert_eq!(json!({"reasoning_content": m.reasoning, "content": m.content, "tool_calls": calls}), c["final"], "{text:?}");
        let mut prev = p.parse("", true);
        for end in (1..=text.len()).filter(|&i| text.is_char_boundary(i)) {
            let m = p.parse(&text[..end], true);
            assert!(!m.failed && m.reasoning.starts_with(&prev.reasoning) && m.content.starts_with(&prev.content) && m.calls.len() >= prev.calls.len(), "{:?}", &text[..end]);
            for (a, b) in prev.calls.iter().zip(&m.calls) { assert!(a.0 == b.0 && b.1.starts_with(&a.1), "{a:?} {b:?}"); }
            assert!(!m.content.contains([START, MESSAGE, EOM]) && !m.reasoning.contains([START, MESSAGE, EOM]));
            prev = m;
        }
    }
    // no tools and no grammar: an unknown recipient or a text without a header is content
    let p = MuseOut::default();
    assert_eq!(p.parse(&parse_prefix(" to=foo<|message|>x"), false).content, "x");
    assert_eq!(p.parse("Hello", false).content, "Hello");
    // a call whose value is not JSON is an error, not a call with a bad argument
    let (_, t, c) = setup("one");
    let m = MuseOut::new(GEN_PROMPT, &t, &c, false).unwrap().parse(&parse_prefix(" to=get_weather<|message|><atem:function_calls>\n<atem:invoke name=\"get_weather\">\n<atem:parameter name=\"days\">x</atem:parameter>"), false);
    assert!(m.failed && m.calls.is_empty());
}

/// the content text of `xtx serve` (models/dense/serve.rs server_text, the reference of the serve smoke test): the
/// Muse-Glimmer special tokens are control tokens (GGUF type 3), so llama.cpp renders them as nothing without `special`
/// (the /completion path; a chat request goes through the output parser)
#[test]
fn muse_server_text_hides_control_tokens() {
    let Some(tk) = super::real() else { return };
    let ids = tk.encode(" to=self<|message|>Think.<|eom|><|start|>assistant to=user<|message|>Paris.", true);
    for s in ["<|message|>", "<|eom|>", "<|start|>"] {
        let id = tk.encode(s, true);
        assert_eq!(id.len(), 1, "{s} is one token");
        assert_eq!(tk.types[id[0] as usize], 3, "{s} is a control token");
    }
    assert_eq!(crate::models::dense::serve::server_text(&tk, &ids), " to=selfThink.assistant to=userParis.");
}

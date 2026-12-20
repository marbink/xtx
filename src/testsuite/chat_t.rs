//! Tier 0: Qwen4 chat-template rendering (chat4.rs) against llama.cpp upstream master's rendering of the same request
//! bodies (tests/ref/chat4_cases.json, tools/gen_text_fixtures.py): prompt text, generation prompt and error cases
//! need no model (the template is written out by hand in chat4.rs); prompt token ids and grammar prefill tokens are
//! checked with the real vocabulary (model-gated).
use super::util::repo;
use crate::models::qwen4::chat;
use crate::models::qwen4::grammar::Toks4;
use serde_json::Value;

fn cases() -> Vec<Value> {
    let f: Value = serde_json::from_str(&std::fs::read_to_string(repo("tests/ref/chat4_cases.json")).unwrap()).unwrap();
    f["cases"].as_array().unwrap().clone()
}

/// token ids only matter for the grammar text, which these tests do not compare
const TOKS: Toks4 = Toks4 { tc: 1, tce: 2, think: 3, think_end: 4 };

#[test]
fn chat4_prompt_text_matches_llama_cpp() {
    let mut bad = vec![];
    let cs = cases();
    for (i, c) in cs.iter().enumerate() {
        match (chat::apply(&c["body"], &TOKS), c.get("error")) {
            (Ok(_), Some(e)) => bad.push(format!("case {i}: xtx accepted, llama.cpp: {e}")),
            (Err(e), None) => bad.push(format!("case {i}: xtx error {e:#}, llama.cpp accepted")),
            (Err(_), Some(_)) => {}
            (Ok(ap), None) => {
                if ap.prompt != c["prompt"].as_str().unwrap() { bad.push(format!("case {i}: prompt\n xtx {:?}\n ref {:?}", ap.prompt, c["prompt"])); }
                if ap.gen_prompt != c["generation_prompt"].as_str().unwrap() { bad.push(format!("case {i}: generation prompt xtx {:?} ref {:?}", ap.gen_prompt, c["generation_prompt"])); }
                // without tool-text protection the marked text is the prompt
                assert_eq!(ap.marked, ap.prompt);
            }
        }
    }
    assert!(bad.is_empty(), "{} of {} cases differ:\n{}", bad.len(), cs.len(), bad.join("\n"));
}

#[test]
fn chat4_prompt_tokens_match_llama_cpp() {
    let Some(tk) = super::tok_t::real() else { return };
    let k = Toks4::from_tokenizer(tk).unwrap();
    for (i, c) in cases().iter().enumerate() {
        if c.get("error").is_some() { continue; }
        let ap = chat::apply(&c["body"], &k).unwrap();
        let ids = |v: &Value| -> Vec<i32> { v.as_array().unwrap().iter().map(|x| x.as_i64().unwrap() as i32).collect() };
        assert_eq!(tk.encode(&ap.prompt, true), ids(&c["prompt_tokens"]), "case {i}: prompt tokens");
        assert_eq!(chat::prefill_tokens(tk, &ap.gen_prompt), ids(&c["prefill"]), "case {i}: grammar prefill tokens");
    }
}

#[test]
fn chat4_render_is_deterministic_and_prefix_stable() {
    // appending a turn keeps the earlier prompt as a prefix (minus the generation prompt): the prompt cache relies on it
    let c = cases();
    let b1 = &c[11]["body"]; // system, user, assistant, user
    let mut b0 = b1.clone();
    let msgs = b0["messages"].as_array_mut().unwrap();
    msgs.truncate(2);
    let p0 = chat::apply(&b0, &TOKS).unwrap();
    let p1 = chat::apply(b1, &TOKS).unwrap();
    let head = p0.prompt.strip_suffix(&p0.gen_prompt).unwrap();
    assert!(p1.prompt.starts_with(head), "history is not a prefix");
    assert_eq!(chat::apply(b1, &TOKS).unwrap().prompt, p1.prompt);
}

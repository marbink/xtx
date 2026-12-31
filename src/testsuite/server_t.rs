//! Tier 0: OpenAI-compatible request parsing and response JSON shapes of `xtx serve` (server.rs), without a model:
//! request field parsing / validation, error bodies, streaming deltas (reasoning, content, tool calls) and the exact
//! keys of every response kind (chat stream / non-stream, OpenAI text, llama-server native), as clients parse them.
//! Included from server.rs (#[cfg(test)] #[path] mod) because the types under test are private to that module.
use super::*;
use crate::core::chat::toolparse::ToolsInfo;
use std::sync::mpsc::channel;

fn defaults() -> Sampling { Sampling { temp: 0.8, top_k: 40, top_p: 0.95, min_p: 0.05, rep: 1.0, freq: 0.0, pres: 0.0, last_n: 64, seed: 1 } }
fn status(e: anyhow::Error) -> (u16, Value) { let (c, b) = error_response(&e); (c, serde_json::from_str(&b).unwrap()) }

#[test]
fn sampling_fields_parse_and_validate() {
    let d = defaults();
    let s = sampling_of(&json!({}), &d).unwrap();
    assert_eq!((s.temp, s.top_k, s.top_p, s.min_p, s.last_n), (0.8, 40, 0.95, 0.05, 64));
    let s = sampling_of(&json!({"temperature": 0, "top_k": 5, "top_p": 0.5, "min_p": null, "repeat_penalty": 1.1, "frequency_penalty": 0.2,
                                "presence_penalty": 0.3, "repeat_last_n": -1, "seed": 42}), &d).unwrap();
    assert_eq!((s.temp, s.top_k, s.top_p, s.min_p, s.rep, s.freq, s.pres, s.last_n, s.seed), (0.0, 5, 0.5, 0.05, 1.1, 0.2, 0.3, -1, 42));
    // seed -1 / 0xFFFFFFFF = random (llama.cpp LLAMA_DEFAULT_SEED)
    assert_ne!(sampling_of(&json!({"seed": -1}), &d).unwrap().seed, u64::MAX);
    for bad in [json!({"temperature": "hot"}), json!({"top_k": [1]}), json!({"repeat_last_n": -2})] {
        let (code, body) = status(sampling_of(&bad, &d).unwrap_err());
        assert_eq!(code, 400, "{bad}");
        assert_eq!(body["error"]["type"], "invalid_request_error");
        assert_eq!(body["error"]["code"], 400);
        assert!(body["error"]["message"].is_string());
    }
}

#[test]
fn request_fields_stop_max_tokens_logprobs() {
    assert_eq!(stops_of(&json!({"stop": "x"})), vec!["x"]);
    assert_eq!(stops_of(&json!({"stop": ["a", 3, "b"]})), vec!["a", "b"]);
    assert!(stops_of(&json!({})).is_empty());
    let chat = ["max_completion_tokens", "max_tokens", "n_predict"];
    assert_eq!(max_new_of(&json!({"max_tokens": 7}), &chat), 7);
    assert_eq!(max_new_of(&json!({"max_completion_tokens": 3, "max_tokens": 7}), &chat), 3);
    assert_eq!(max_new_of(&json!({"max_tokens": -1}), &chat), usize::MAX);
    assert_eq!(max_new_of(&json!({}), &chat), usize::MAX);
    // chat: logprobs bool + top_logprobs (default 20, capped at 100)
    assert_eq!(n_probs_of(&json!({}), true).unwrap(), 0);
    assert_eq!(n_probs_of(&json!({"logprobs": true}), true).unwrap(), 20);
    assert_eq!(n_probs_of(&json!({"logprobs": true, "top_logprobs": 500}), true).unwrap(), 100);
    assert_eq!(status(n_probs_of(&json!({"top_logprobs": 3}), true).unwrap_err()).0, 400);
    assert_eq!(status(n_probs_of(&json!({"logprobs": true, "stream": true, "tools": [{}]}), true).unwrap_err()).0, 400);
    // native / OpenAI text: n_probs or logprobs as a count
    assert_eq!(n_probs_of(&json!({"n_probs": 5}), false).unwrap(), 5);
    assert_eq!(n_probs_of(&json!({"logprobs": 2}), false).unwrap(), 2);
    // a plain error is a 500 with the same shape
    let (code, body) = status(anyhow::anyhow!("boom"));
    assert_eq!(code, 500);
    assert!(body["error"]["message"].as_str().unwrap().contains("boom"));
}

#[test]
fn timings_json_keys() {
    let t = Timing { prompt_n: 10, cache_n: 4, prompt_ms: 20.0, gen_n: 5, gen_ms: 50.0, draft_n: 6, draft_acc: 3 };
    let v = t.json();
    for k in ["cache_n", "prompt_n", "prompt_ms", "prompt_per_token_ms", "prompt_per_second", "predicted_n", "predicted_ms", "predicted_per_token_ms",
              "predicted_per_second", "draft_n", "draft_n_accepted"] { assert!(v.get(k).is_some(), "timings.{k}"); }
    assert_eq!(v["prompt_per_second"], 500.0);
    assert_eq!(v["predicted_per_token_ms"], 10.0);
    let z = Timing { prompt_n: 0, cache_n: 0, prompt_ms: 0.0, gen_n: 0, gen_ms: 0.0, draft_n: 0, draft_acc: 0 }.json();
    assert_eq!(z["prompt_per_second"], 0.0);
    assert!(z.get("draft_n").is_none());
}

fn msg(r: &str, c: &str, calls: &[(&str, &str)]) -> Msg {
    Msg { reasoning: r.into(), content: c.into(), calls: calls.iter().map(|(a, b)| (a.to_string(), b.to_string())).collect(), failed: false }
}

#[test]
fn streaming_diffs_rebuild_the_final_message() {
    // a growing message: reasoning, then content, then two tool calls with growing arguments
    let steps = vec![msg("", "", &[]), msg("Let", "", &[]), msg("Let me think", "", &[]), msg("Let me think", "The", &[]), msg("Let me think", "The answer", &[]),
                     msg("Let me think", "The answer", &[("get_weather", "")]), msg("Let me think", "The answer", &[("get_weather", "{\"city\":")]),
                     msg("Let me think", "The answer", &[("get_weather", "{\"city\": \"Paris\"}")]),
                     msg("Let me think", "The answer", &[("get_weather", "{\"city\": \"Paris\"}"), ("search", "{}")])];
    let mut ids = vec![];
    let (mut r, mut c) = (String::new(), String::new());
    let mut calls: Vec<(String, String, String)> = vec![]; // id, name, args
    for w in steps.windows(2) {
        for d in diffs(&w[0], &w[1], &mut ids) {
            let o = d.as_object().unwrap();
            assert_eq!(o.len(), 1, "one field per delta: {d}");
            if let Some(x) = d.get("reasoning_content") { r += x.as_str().unwrap(); }
            if let Some(x) = d.get("content") { c += x.as_str().unwrap(); }
            if let Some(tc) = d.get("tool_calls") {
                let tc = &tc[0];
                let i = tc["index"].as_u64().unwrap() as usize;
                if i == calls.len() {
                    // a new call: id, type and name come first
                    assert_eq!(tc["type"], "function");
                    assert_eq!(tc["id"].as_str().unwrap().len(), 32);
                    calls.push((tc["id"].as_str().unwrap().into(), tc["function"]["name"].as_str().unwrap().into(), String::new()));
                } else {
                    assert!(tc.get("id").is_none(), "id repeated on a continuation delta");
                }
                if let Some(a) = tc["function"].get("arguments") { calls[i].2 += a.as_str().unwrap(); }
            }
        }
    }
    let fin = steps.last().unwrap();
    assert_eq!((r.as_str(), c.as_str()), (fin.reasoning.as_str(), fin.content.as_str()));
    assert_eq!(calls.iter().map(|x| (x.1.clone(), x.2.clone())).collect::<Vec<_>>(), fin.calls);
    assert_eq!(calls.iter().map(|x| x.0.clone()).collect::<Vec<_>>(), ids[..2].to_vec());
}

fn tok() -> &'static Tokenizer { crate::testsuite::tok_t::synth_static() }
fn req(_stream: bool) -> GenReq { GenReq { prompt: vec![1; 12], held: vec![], samp: defaults(), max_new: 64, stops: vec![], ignore_eos: false, n_probs: 0, test_delay_ms: 0, learn: true, q4text: true } }
fn out(toks: usize, text: &str, finish: &'static str, probs: Vec<TokProb>) -> GenOut {
    GenOut { toks: vec![5; toks], text: text.into(), finish, stop_word: String::new(), probs,
             t: Timing { prompt_n: 8, cache_n: 4, prompt_ms: 10.0, gen_n: toks, gen_ms: 20.0, draft_n: 0, draft_acc: 0 } }
}
fn chat_resp(stream: bool, include_usage: bool, tools: bool, tx: Sender<Out>) -> SlotResponder {
    let info = if tools { ToolsInfo::from_request_q4(&json!({"tools": [{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}}]})) } else { None };
    let cs = ChatSetup { prompt: vec![], held: vec![], thinking: true, info, grammar: None, q4_prefix: Some(String::new()), out: None };
    SlotResponder { stream, tx, req: req(stream), grammar: None, id: "chatcmpl-test".into(), created: 1700000000, model: "m".into(),
                    mode: RespMode::Chat { cs, include_usage, prev: Msg::default(), ids: vec![], first: true } }
}
fn drain(rx: &Receiver<Out>) -> (Vec<Value>, Option<(u16, String)>) {
    let (mut chunks, mut done) = (vec![], None);
    while let Ok(o) = rx.try_recv() { match o { Out::Chunk(s) => chunks.push(serde_json::from_str(&s).unwrap()), Out::Done(c, b) => done = Some((c, b)) } }
    (chunks, done)
}
fn keys(v: &Value) -> Vec<String> { let mut k: Vec<String> = v.as_object().unwrap().keys().cloned().collect(); k.sort(); k }
/// Qwen4 output notation: U+FDD5 = </think>, U+FDD2 / U+FDD3 = <tool_call> / </tool_call>
const TEXT: &str = "Think a bit\u{FDD5}It is sunny.";
const TOOL_TEXT: &str = "Check\u{FDD5}\u{FDD2}\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n\u{FDD3}";

#[test]
fn chat_stream_chunk_shapes() {
    for include_usage in [false, true] {
        let (tx, rx) = channel();
        let mut r = chat_resp(true, include_usage, false, tx);
        let tk = tok();
        let mut n = 0;
        for end in (1..=TEXT.len()).filter(|&i| TEXT.is_char_boundary(i)) {
            n += 1;
            assert!(r.on_step(tk, 0, Step { text: &TEXT[..end], probs: &[], n_tokens: n }));
        }
        r.on_finish(tk, 0, &out(n, TEXT, "stop", vec![]));
        let (chunks, done) = drain(&rx);
        assert_eq!(done, Some((200, String::new())), "stream ends with an empty Done");
        assert_eq!(chunks[0]["choices"][0]["delta"], json!({"role": "assistant", "content": null}), "first delta announces the role");
        let (mut reasoning, mut content) = (String::new(), String::new());
        let last = chunks.len() - 1 - include_usage as usize;
        for (i, c) in chunks.iter().enumerate() {
            assert_eq!(c["object"], "chat.completion.chunk");
            assert_eq!((c["id"].as_str(), c["created"].as_u64(), c["model"].as_str()), (Some("chatcmpl-test"), Some(1700000000), Some("m")));
            if i > last { continue; }
            assert_eq!(keys(c), ["choices", "created", "id", "model", "object", "system_fingerprint"].iter().map(|s| s.to_string()).chain((i == last && !include_usage).then(|| "timings".to_string())).collect::<Vec<_>>().tap_sort());
            let ch = &c["choices"][0];
            assert_eq!(ch["index"], 0);
            if i < last { assert!(ch["finish_reason"].is_null()); } else { assert_eq!(ch["finish_reason"], "stop"); assert_eq!(ch["delta"], json!({})); }
            if let Some(x) = ch["delta"].get("reasoning_content") { reasoning += x.as_str().unwrap(); }
            if let Some(x) = ch["delta"].get("content").and_then(|x| x.as_str()) { content += x; }
        }
        assert_eq!((reasoning.as_str(), content.as_str()), ("Think a bit", "It is sunny."));
        if include_usage {
            let u = chunks.last().unwrap();
            assert_eq!(u["choices"], json!([]));
            assert_eq!(u["usage"], json!({"completion_tokens": n, "prompt_tokens": 12, "total_tokens": n + 12, "prompt_tokens_details": {"cached_tokens": 4}}));
            assert!(u.get("timings").is_some());
        }
    }
}

trait TapSort { fn tap_sort(self) -> Self; }
impl TapSort for Vec<String> { fn tap_sort(mut self) -> Self { self.sort(); self } }

#[test]
fn chat_non_stream_shapes_and_tool_calls() {
    let tk = tok();
    // plain answer with reasoning
    let (tx, rx) = channel();
    chat_resp(false, false, false, tx).on_finish(tk, 0, &out(9, TEXT, "stop", vec![]));
    let (chunks, done) = drain(&rx);
    assert!(chunks.is_empty());
    let (code, body) = done.unwrap();
    assert_eq!(code, 200);
    let v: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(keys(&v), ["choices", "created", "id", "model", "object", "system_fingerprint", "timings", "usage"]);
    assert_eq!(v["object"], "chat.completion");
    assert_eq!(v["choices"][0]["message"], json!({"role": "assistant", "content": "It is sunny.", "reasoning_content": "Think a bit"}));
    assert_eq!(v["choices"][0]["finish_reason"], "stop");
    assert_eq!(v["usage"]["total_tokens"], 21);
    // length limit
    let (tx, rx) = channel();
    chat_resp(false, false, false, tx).on_finish(tk, 0, &out(64, "Think", "length", vec![]));
    let v: Value = serde_json::from_str(&drain(&rx).1.unwrap().1).unwrap();
    assert_eq!(v["choices"][0]["finish_reason"], "length");
    // tool call: finish_reason tool_calls, arguments a JSON string, id present
    let (tx, rx) = channel();
    chat_resp(false, false, true, tx).on_finish(tk, 0, &out(20, TOOL_TEXT, "stop", vec![]));
    let v: Value = serde_json::from_str(&drain(&rx).1.unwrap().1).unwrap();
    let ch = &v["choices"][0];
    assert_eq!(ch["finish_reason"], "tool_calls");
    let tc = &ch["message"]["tool_calls"][0];
    assert_eq!((tc["type"].as_str(), tc["function"]["name"].as_str()), (Some("function"), Some("get_weather")));
    assert!(tc["id"].is_string());
    let args: Value = serde_json::from_str(tc["function"]["arguments"].as_str().unwrap()).unwrap();
    assert_eq!(args, json!({"city": "Paris"}));
    // the same output streamed: the deltas rebuild the same call
    let (tx, rx) = channel();
    let mut r = chat_resp(true, false, true, tx);
    let mut n = 0;
    for end in (1..=TOOL_TEXT.len()).filter(|&i| TOOL_TEXT.is_char_boundary(i)) { n += 1; r.on_step(tk, 0, Step { text: &TOOL_TEXT[..end], probs: &[], n_tokens: n }); }
    r.on_finish(tk, 0, &out(n, TOOL_TEXT, "stop", vec![]));
    let (chunks, _) = drain(&rx);
    let (mut name, mut a) = (String::new(), String::new());
    for c in &chunks {
        if let Some(t) = c["choices"][0]["delta"].get("tool_calls") {
            if let Some(nm) = t[0]["function"].get("name") { name += nm.as_str().unwrap(); }
            if let Some(x) = t[0]["function"].get("arguments") { a += x.as_str().unwrap(); }
        }
    }
    assert_eq!(name, "get_weather");
    assert_eq!(serde_json::from_str::<Value>(&a).unwrap(), json!({"city": "Paris"}));
    assert_eq!(chunks.last().unwrap()["choices"][0]["finish_reason"], "tool_calls");
}

#[test]
fn text_completion_shapes_oai_and_native() {
    let tk = tok();
    for (oai, stream) in [(true, false), (true, true), (false, false), (false, true)] {
        let (tx, rx) = channel();
        let mut r = SlotResponder { stream, tx, req: req(stream), grammar: None, id: "cmpl-test".into(), created: 1, model: "m".into(), mode: RespMode::Text { oai, sent: 0 } };
        if stream { r.on_step(tk, 2, Step { text: "Hel", probs: &[], n_tokens: 1 }); r.on_step(tk, 2, Step { text: "Hello", probs: &[], n_tokens: 2 }); }
        let probs = vec![TokProb { id: 104, lp: -0.5, top: vec![(104, -0.5), (105, -1.0)] }];
        r.on_finish(tk, 2, &out(2, "Hello", "stop", if stream { vec![] } else { probs }));
        let (chunks, done) = drain(&rx);
        let (code, body) = done.unwrap();
        assert_eq!(code, 200);
        let fin: Value = if stream { assert!(body.is_empty()); chunks.last().unwrap().clone() } else { serde_json::from_str(&body).unwrap() };
        let mut text: String = if stream { chunks[..chunks.len() - 1].iter().map(|c| if oai { c["choices"][0]["text"].as_str().unwrap().to_string() } else { c["content"].as_str().unwrap().to_string() }).collect() } else { String::new() };
        if oai {
            assert_eq!(fin["object"], "text_completion");
            assert_eq!(fin["choices"][0]["finish_reason"], "stop");
            assert_eq!(keys(&fin["usage"]), ["completion_tokens", "prompt_tokens", "total_tokens"]);
            text += fin["choices"][0]["text"].as_str().unwrap();
            if !stream { assert_eq!(fin["choices"][0]["logprobs"]["content"][0]["top_logprobs"].as_array().unwrap().len(), 2); }
        } else {
            for k in ["content", "tokens", "id_slot", "stop", "model", "tokens_predicted", "tokens_evaluated", "tokens_cached", "stop_type", "stopping_word", "truncated", "timings"] {
                assert!(fin.get(k).is_some(), "native.{k}");
            }
            assert_eq!((fin["stop"].as_bool(), fin["id_slot"].as_u64(), fin["stop_type"].as_str()), (Some(true), Some(2), Some("eos")));
            text += fin["content"].as_str().unwrap();
            if !stream {
                let p = &fin["completion_probabilities"][0];
                assert_eq!(keys(p), ["bytes", "id", "logprob", "token", "top_logprobs"]);
                assert_eq!(p["id"], 104);
            }
        }
        assert_eq!(text, "Hello", "oai {oai} stream {stream}");
    }
}

#[test]
fn log_softmax_row_probs() {
    let row = [1.0f32, 3.0, 2.0, 3.0, -1e30];
    let p = row_probs(&row, 2, 3);
    let lz = row.iter().map(|&x| (x as f64 - 3.0).exp()).sum::<f64>().ln() + 3.0;
    assert!((p.lp as f64 - (2.0 - lz)).abs() < 1e-5);
    assert_eq!(p.top.len(), 3);
    assert!(p.top.windows(2).all(|w| w[0].1 >= w[1].1));
    assert_eq!([p.top[0].0, p.top[1].0].iter().copied().collect::<std::collections::BTreeSet<_>>(), [1, 3].into());
    let total: f64 = row.iter().map(|&x| (x as f64 - lz).exp()).sum();
    assert!((total - 1.0).abs() < 1e-6);
}

//! `xtx serve`: OpenAI-compatible HTTP server mirroring llama-server --jinja -np 1 (reference build behaviour) on top of
//! the MTP engine.
//! Endpoints: POST /v1/chat/completions (stream / non-stream, tools -> tool_calls with the llama-server tool-call grammar,
//! reasoning_content, logprobs), POST /completion (llama-server native), POST /v1/completions (OpenAI text), POST
//! /v1/messages, /v1/messages/count_tokens (Anthropic, anthropic.rs), /tokenize, /detokenize, /apply-template, GET /health (503 while loading), /v1/models, /props, /slots.
//! Threads: one per connection (HTTP/1.1, Connection: close); the model runs on the main thread and serves jobs in
//! arrival order (a single slot, like -np 1: later requests wait). A request whose client disconnects is cancelled
//! (between prefill pieces / speculative rounds, or before it starts).
//! Tool calls: the lazy grammar of llama-server (grammar.rs) is enforced on every emitted token once <tool_call> is
//! generated; a token the grammar rejects is resampled from its row with the grammar mask on the device and the
//! speculative round is cut there (Model::spec_fixup), so drafts never carry a token the grammar rejects.
//! Prompt cache: device snapshots of the recurrent state (a fixed pool allocated at load), the KV cache of the current
//! sequence stays on the device; a diverging prompt saves the current sequence to host RAM within --cache-ram MB (LRU).
//! Opt 10: anchor snapshots (end of the system/tools message, divergence points, optional intervals) taken during the
//! prefill, so that a request sharing only a prefix with the device sequence resumes from the longest live snapshot at or
//! before the divergence; snapshots are keyed by their token prefix (live while the device KV holds it).
use super::{anthropic, stats};
use crate::core::chat;
use crate::core::gguf::{Gguf, Val};
use crate::core::chat::grammar::ToolGrammar;
use crate::core::shared::spec::Sampling;
use crate::core::tok::tokenizer::Tokenizer;
use crate::core::chat::toolparse::{parse_msg, Msg, ToolsInfo};
use crate::{flag, opt};
use anyhow::{bail, Context, Result};
use serde_json::{json, Value};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpStream;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicUsize, Ordering};
use std::sync::mpsc::{channel, Receiver, RecvTimeoutError, Sender};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

pub(crate) enum Out { Chunk(String), Done(u16, String) }
#[derive(Clone, Copy, PartialEq)]
pub(crate) enum Kind { Chat, Native, OaiText, DvReload, DvReset, Prof }
pub(crate) struct PreparedJob { pub(crate) resp: SlotResponder, pub(crate) force_tc: bool }
/// t_in: when the HTTP thread queued it (queue wait of /stats)
pub(crate) struct Job { pub(crate) kind: Kind, pub(crate) body: Value, pub(crate) prepared: Option<PreparedJob>, pub(crate) tx: Sender<Out>, pub(crate) cancel: Arc<AtomicBool>, pub(crate) t_in: Instant }

pub(crate) const LOADING: u8 = 0; pub(crate) const READY: u8 = 1; pub(crate) const FATAL: u8 = 2;
pub(crate) struct Shared {
    pub(crate) tk: OnceLock<Tokenizer>, pub(crate) chat: OnceLock<Arc<dyn crate::core::chat::ChatFormat>>, pub(crate) model_name: String, pub(crate) ctx: usize, pub(crate) np: usize, pub(crate) info: Mutex<Value>, pub(crate) state: AtomicU8,
    pub(crate) queued: AtomicUsize, pub(crate) active_slots: AtomicUsize, pub(crate) busy: AtomicBool, pub(crate) defaults: Sampling,
    /// Per-slot state snapshot for GET /slots
    pub(crate) slots_info: Mutex<Value>,
    /// Opt 6: GET /draft-vocab (aggregates only, updated by the engine thread)
    pub(crate) dv: Mutex<Value>,
    /// profiler status (GET /profile), updated by the engine thread
    pub(crate) prof: Mutex<Value>,
    /// GET /stats, /stats.json: per-request ring and engine numbers (src/core/serve/stats.rs)
    pub(crate) stats: stats::Stats,
    /// the model's switches for /stats: (name, effective value, default)
    pub(crate) flags: fn() -> Vec<(&'static str, String, &'static str)>,
}


/// SIGTERM / SIGINT: the engine thread saves the draft-vocabulary state (if any) and exits between requests
pub(crate) static STOP: AtomicBool = AtomicBool::new(false);
pub(crate) extern "C" fn on_signal(_: i32) { STOP.store(true, Ordering::SeqCst); }
extern "C" { pub(crate) fn signal(signum: i32, handler: extern "C" fn(i32)) -> usize; }

fn now_s() -> u64 { SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_secs() }
fn rand_id(n: usize) -> String {
    static CTR: AtomicUsize = AtomicUsize::new(0);
    let mut s = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos() as u64 ^ 0x9E3779B97F4A7C15 ^ ((CTR.fetch_add(1, Ordering::Relaxed) as u64) << 40);
    const A: &[u8] = b"0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz";
    (0..n).map(|_| { s ^= s << 13; s ^= s >> 7; s ^= s << 17; A[(s % 62) as usize] as char }).collect()
}

// ------------------------------------------------------------------------------------------------ HTTP
const MAX_BODY: usize = 256 << 20;
fn read_req(st: &mut TcpStream) -> Result<(String, String, Vec<u8>)> {
    st.set_read_timeout(Some(Duration::from_secs(600)))?;
    let mut r = BufReader::new(st.try_clone()?);
    let mut line = String::new();
    r.read_line(&mut line)?;
    let mut it = line.split_whitespace();
    let method = it.next().unwrap_or("").to_string();
    let path = it.next().unwrap_or("").split('?').next().unwrap_or("").to_string();
    let (mut len, mut chunked) = (0usize, false);
    loop {
        let mut l = String::new();
        if r.read_line(&mut l)? == 0 { break; }
        let l = l.trim_end();
        if l.is_empty() { break; }
        if let Some((k, v)) = l.split_once(':') {
            let k = k.trim();
            if k.eq_ignore_ascii_case("content-length") { len = v.trim().parse().unwrap_or(0); }
            if k.eq_ignore_ascii_case("transfer-encoding") && v.to_ascii_lowercase().contains("chunked") { chunked = true; }
        }
    }
    let mut body = vec![];
    if chunked {
        loop {
            let mut l = String::new();
            r.read_line(&mut l)?;
            let n = usize::from_str_radix(l.trim().split(';').next().unwrap_or("0"), 16).unwrap_or(0);
            if n == 0 { let mut e = String::new(); let _ = r.read_line(&mut e); break; }
            if n > MAX_BODY - body.len() { bail!("request body too large"); }
            let o = body.len(); body.resize(o + n, 0); r.read_exact(&mut body[o..])?;
            let mut crlf = [0u8; 2]; r.read_exact(&mut crlf)?;
        }
    } else {
        if len > MAX_BODY { bail!("request body too large"); }
        body = vec![0u8; len];
        r.read_exact(&mut body)?;
    }
    Ok((method, path, body))
}
fn respond(st: &mut TcpStream, code: u16, body: &str) -> Result<()> {
    let reason = match code { 200 => "OK", 400 => "Bad Request", 404 => "Not Found", 500 => "Internal Server Error", 501 => "Not Implemented", 503 => "Service Unavailable", _ => "Error" };
    write!(st, "HTTP/1.1 {code} {reason}\r\nContent-Type: application/json; charset=utf-8\r\nContent-Length: {}\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n{body}", body.len())?;
    st.flush()?;
    Ok(())
}
/// a non-JSON body (the /stats page)
fn respond_ct(st: &mut TcpStream, ct: &str, body: &str) -> Result<()> {
    write!(st, "HTTP/1.1 200 OK\r\nContent-Type: {ct}\r\nContent-Length: {}\r\nCache-Control: no-cache\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n{body}", body.len())?;
    st.flush()?;
    Ok(())
}
fn err_json(code: u16, msg: &str, ty: &str) -> String { json!({"error": {"code": code, "message": msg, "type": ty}}).to_string() }
pub(crate) fn err_of(code: u16, msg: &str) -> String {
    err_json(code, msg, match code { 400 => "invalid_request_error", 404 => "not_found_error", 501 => "not_supported_error", 503 => "unavailable_error", _ => "server_error" })
}
/// the peer closed the connection (EOF) or reset it
fn client_gone(st: &TcpStream) -> bool {
    if st.set_nonblocking(true).is_err() { return true; }
    let mut b = [0u8; 1];
    let r = match st.peek(&mut b) { Ok(0) => true, Ok(_) => false, Err(e) => e.kind() != std::io::ErrorKind::WouldBlock };
    let _ = st.set_nonblocking(false);
    r
}

pub(crate) fn handle_conn(mut st: TcpStream, tx: Sender<Job>, sh: Arc<Shared>) -> Result<()> {
    let (method, path, body) = match read_req(&mut st) { Ok(x) => x, Err(e) => return respond(&mut st, 400, &err_of(400, &format!("{e}"))) };
    if method == "OPTIONS" {
        write!(st, "HTTP/1.1 200 OK\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Headers: *\r\nAccess-Control-Allow-Methods: GET, POST\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")?;
        return Ok(());
    }
    let state = sh.state.load(Ordering::SeqCst);
    let parse = || -> std::result::Result<Value, String> { if body.is_empty() { Ok(json!({})) } else { serde_json::from_slice(&body).map_err(|e| e.to_string()) } };
    match (method.as_str(), path.as_str()) {
        ("GET", "/health") | ("GET", "/v1/health") => match state {
            LOADING => respond(&mut st, 503, &err_json(503, "Loading model", "unavailable_error")),
            FATAL => respond(&mut st, 500, &err_json(500, "GPU error: the server must be restarted", "server_error")),
            _ => { let mut v = json!({"status": "ok"}); v["xtx"] = sh.info.lock().unwrap().clone(); respond(&mut st, 200, &v.to_string()) }
        },
        ("GET", "/v1/models") | ("GET", "/models") => respond(&mut st, 200, &json!({"object": "list", "data": [{"id": sh.model_name, "object": "model",
            "created": now_s(), "owned_by": "xtx", "meta": {"n_ctx_train": sh.ctx}}], "models": [{"name": sh.model_name, "model": sh.model_name}]}).to_string()),
        ("GET", "/props") => {
            let d = &sh.defaults;
            respond(&mut st, 200, &json!({"default_generation_settings": {"n_ctx": sh.ctx, "params": {"temperature": d.temp, "top_k": d.top_k, "top_p": d.top_p,
                "min_p": d.min_p, "repeat_penalty": d.rep, "repeat_last_n": d.last_n,
                "presence_penalty": d.pres, "frequency_penalty": d.freq}}, "total_slots": sh.np, "model_alias": sh.model_name,
                "chat_template_caps": {"supports_parallel_tool_calls": true, "supports_tool_calls": true, "supports_tools": true, "supports_preserve_reasoning": true},
                "modalities": {"vision": crate::core::serve::media::on(), "audio": false}, "is_sleeping": false, "build_info": "xtx"}).to_string())
        }
        ("GET", "/slots") => {
            let cached = sh.slots_info.lock().unwrap().clone();
            let q = sh.queued.load(Ordering::SeqCst);
            let v = if let Value::Array(mut arr) = cached {
                if !arr.is_empty() {
                    if let Some(first) = arr.first_mut().and_then(|x| x.as_object_mut()) {
                        first.insert("n_queued".into(), json!(q));
                    }
                    Value::Array(arr)
                } else {
                    json!([{"id": 0, "n_ctx": sh.ctx, "state": if sh.busy.load(Ordering::SeqCst) { "processing" } else { "idle" },
                        "speculative": true, "is_processing": sh.busy.load(Ordering::SeqCst),
                        "n_queued": q, "prompt_cache": sh.info.lock().unwrap().get("prompt_cache").cloned().unwrap_or(json!({}))}])
                }
            } else { cached };
            respond(&mut st, 200, &v.to_string())
        }
        ("GET", "/draft-vocab") => respond(&mut st, 200, &sh.dv.lock().unwrap().to_string()),
        ("GET", "/profile") => respond(&mut st, 200, &sh.prof.lock().unwrap().to_string()),
        // statistics page and its data (aggregates only, read-only; answered by this HTTP thread)
        ("GET", "/stats") | ("GET", "/stats/") => respond_ct(&mut st, "text/html; charset=utf-8", stats::PAGE),
        ("GET", "/stats.json") => respond(&mut st, 200, &sh.stats.json(&sh).to_string()),
        ("POST", "/profile") => {
            // {"action": "start", "file": NAME, "requests": N, "seconds": S} | {"action": "stop"} (writes the JSON) | {"action": "status"}
            if state != READY { return respond(&mut st, 503, &err_json(503, "Loading model", "unavailable_error")); }
            let b = match parse() { Ok(b) => b, Err(e) => return respond(&mut st, 400, &err_of(400, &e)) };
            let (otx, orx): (Sender<Out>, Receiver<Out>) = channel();
            sh.queued.fetch_add(1, Ordering::SeqCst);
            if tx.send(Job { kind: Kind::Prof, body: b, prepared: None, tx: otx, cancel: Arc::new(AtomicBool::new(false)), t_in: Instant::now() }).is_err() { return respond(&mut st, 503, &err_of(503, "server is shutting down")); }
            loop {
                match orx.recv() { Ok(Out::Done(code, body)) => return respond(&mut st, code, &body), Ok(_) => continue, Err(_) => return Ok(()) }
            }
        }
        ("POST", "/draft-vocab/reload") | ("POST", "/draft-vocab/reset") => {
            if state != READY { return respond(&mut st, 503, &err_json(503, "Loading model", "unavailable_error")); }
            let b = match parse() { Ok(b) => b, Err(e) => return respond(&mut st, 400, &err_of(400, &e)) };
            let (otx, orx): (Sender<Out>, Receiver<Out>) = channel();
            sh.queued.fetch_add(1, Ordering::SeqCst);
            let kind = if path.ends_with("reload") { Kind::DvReload } else { Kind::DvReset };
            if tx.send(Job { kind, body: b, prepared: None, tx: otx, cancel: Arc::new(AtomicBool::new(false)), t_in: Instant::now() }).is_err() { return respond(&mut st, 503, &err_of(503, "server is shutting down")); }
            loop {
                match orx.recv() { Ok(Out::Done(code, body)) => return respond(&mut st, code, &body), Ok(_) => continue, Err(_) => return Ok(()) }
            }
        }
        ("POST", "/tokenize") | ("POST", "/detokenize") | ("POST", "/apply-template") => {
            let Some(tk) = sh.tk.get() else { return respond(&mut st, 503, &err_json(503, "Loading model", "unavailable_error")) };
            let b = match parse() { Ok(b) => b, Err(e) => return respond(&mut st, 400, &err_of(400, &e)) };
            match path.as_str() {
                "/tokenize" => {
                    let text = b.get("content").and_then(|c| c.as_str()).unwrap_or("");
                    let ids = tk.encode(text, b.get("parse_special").and_then(|v| v.as_bool()).unwrap_or(true));
                    if b.get("with_pieces").and_then(|v| v.as_bool()).unwrap_or(false) {
                        let t: Vec<Value> = ids.iter().map(|&i| json!({"id": i, "piece": String::from_utf8_lossy(&tk.token_bytes(i))})).collect();
                        respond(&mut st, 200, &json!({"tokens": t}).to_string())
                    } else { respond(&mut st, 200, &json!({"tokens": ids}).to_string()) }
                }
                "/detokenize" => {
                    let ids: Vec<i32> = b.get("tokens").and_then(|t| t.as_array()).map(|a| a.iter().filter_map(|x| x.as_i64().map(|v| v as i32)).collect()).unwrap_or_default();
                    if ids.iter().any(|&i| i < 0 || i as usize >= tk.n_vocab()) { return respond(&mut st, 400, &err_of(400, "token id out of range")); }
                    respond(&mut st, 200, &json!({"content": tk.decode(&ids)}).to_string())
                }
                _ => match chat::render(&b, true) { Ok(p) => respond(&mut st, 200, &json!({"prompt": p}).to_string()), Err(e) => respond(&mut st, 400, &err_of(400, &format!("{e}"))) },
            }
        }
        ("POST", "/v1/messages/count_tokens") => {
            let mut fail = |code: u16, body: &str| { let (c, b) = anthropic::error(code, body); respond(&mut st, c, &b) };
            let (Some(tk), Some(prep)) = (sh.tk.get(), sh.chat.get()) else { return fail(503, &err_of(503, "Loading model")) };
            let b = match parse().and_then(|b| anthropic::to_chat(&b, prep.efforts())) { Ok(b) => b, Err(e) => return fail(400, &err_of(400, &e)) };
            match prep.chat_setup(tk, &b) {
                Ok((cs, _)) => respond(&mut st, 200, &json!({"input_tokens": cs.prompt.len()}).to_string()),
                Err(e) => { let (c, b) = error_response(&e); fail(c, &b) }
            }
        }
        ("POST", "/v1/messages") | ("POST", "/v1/chat/completions") | ("POST", "/chat/completions") | ("POST", "/completion") | ("POST", "/completions") | ("POST", "/v1/completions") => {
            let anth = path == "/v1/messages";
            // errors in the shape of the API that was asked
            let respond = |st: &mut TcpStream, code: u16, body: &str| -> Result<()> {
                if anth && code != 200 { let (c, b) = anthropic::error(code, body); respond(st, c, &b) } else { respond(st, code, body) }
            };
            if state == LOADING { return respond(&mut st, 503, &err_json(503, "Loading model", "unavailable_error")); }
            if state == FATAL { return respond(&mut st, 500, &err_json(500, "GPU error: the server must be restarted", "server_error")); }
            let t_in = Instant::now();
            let b = match parse().and_then(|b| if anth { anthropic::to_chat(&b, sh.chat.get().map_or(&[][..], |c| c.efforts())) } else { Ok(b) }) { Ok(b) => b, Err(e) => return respond(&mut st, 400, &err_of(400, &e)) };
            let stream = b.get("stream").and_then(|v| v.as_bool()).unwrap_or(false);
            let kind = if anth || path.contains("chat") { Kind::Chat } else if path == "/v1/completions" || path == "/completions" { Kind::OaiText } else { Kind::Native };
            let (otx, orx): (Sender<Out>, Receiver<Out>) = channel();
            let cancel = Arc::new(AtomicBool::new(false));
            let mut skip = if anth { anthropic::Skip::of(&b) } else { Default::default() };
            let mut n_prompt = 0;
            let job = if let (Some(tk), Some(prep_ctx)) = (sh.tk.get(), sh.chat.get()) {
                let mut force_tc = false;
                let prep = SlotResponder::prepare(kind, &b, &sh, tk, otx.clone(), &mut |v| {
                    let (cs, ftc) = prep_ctx.chat_setup(tk, v)?;
                    force_tc = ftc;
                    Ok(cs)
                });
                let resp = match prep {
                    Ok(r) => r,
                    Err(err) => {
                        let (code, err_body) = error_response(&err);
                        let ms = t_in.elapsed().as_secs_f64() * 1e3;
                        sh.stats.push(stats::Rec::new(kind_name(kind), code, false, ms, ms, "", stats::GenRec::default()));
                        return respond(&mut st, code, &err_body);
                    }
                };
                let p = resp.req.prompt.len();
                n_prompt = p;
                if p == 0 {
                    let ms = t_in.elapsed().as_secs_f64() * 1e3;
                    sh.stats.push(stats::Rec::new(kind_name(kind), 400, false, ms, ms, "", stats::GenRec::default()));
                    return respond(&mut st, 400, &err_of(400, "empty prompt"));
                }
                if p >= sh.ctx {
                    let msg = format!("request ({p} tokens) exceeds the available context size ({} tokens), try increasing it", sh.ctx);
                    let v = json!({"error": {"code": 400, "message": msg, "type": "exceed_context_size_error", "n_prompt_tokens": p, "n_ctx": sh.ctx}});
                    let ms = t_in.elapsed().as_secs_f64() * 1e3;
                    sh.stats.push(stats::Rec::new(kind_name(kind), 400, false, ms, ms, "", stats::GenRec::default()));
                    return respond(&mut st, 400, &v.to_string());
                }
                if let Some(bad_id) = crate::core::serve::media::bad_id(&resp.req.prompt, &resp.req.held, tk.n_vocab()) {
                    let ms = t_in.elapsed().as_secs_f64() * 1e3;
                    sh.stats.push(stats::Rec::new(kind_name(kind), 400, false, ms, ms, "", stats::GenRec::default()));
                    return respond(&mut st, 400, &err_of(400, &format!("invalid token id {bad_id} in prompt")));
                }
                if client_gone(&st) {
                    let ms = t_in.elapsed().as_secs_f64() * 1e3;
                    sh.stats.push(stats::Rec::new(kind_name(kind), 200, true, ms, ms, "", stats::GenRec::default()));
                    return Ok(());
                }
                Job { kind, body: Value::Null, prepared: Some(PreparedJob { resp, force_tc }), tx: otx, cancel: cancel.clone(), t_in }
            } else {
                Job { kind, body: b, prepared: None, tx: otx, cancel: cancel.clone(), t_in }
            };
            sh.queued.fetch_add(1, Ordering::SeqCst);
            if tx.send(job).is_err() {
                sh.queued.fetch_sub(1, Ordering::SeqCst);
                return respond(&mut st, 503, &err_of(503, "server is shutting down"));
            }
            if anth && stream {
                // message_start goes out at once and pings follow while the prompt is read, so clients do not time out
                let mut ev = anthropic::Events::new(skip);
                let mut idle = 0;
                let mut out = format!("HTTP/1.1 200 OK\r\nContent-Type: text/event-stream; charset=utf-8\r\nCache-Control: no-cache\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n{}",
                    anthropic::Events::start(&rand_id(24), &sh.model_name, n_prompt));
                loop {
                    if !out.is_empty() {
                        if st.write_all(out.as_bytes()).and_then(|_| st.flush()).is_err() { cancel.store(true, Ordering::SeqCst); return Ok(()); }
                        idle = 0;
                    }
                    out = match orx.recv_timeout(Duration::from_millis(250)) {
                        Ok(Out::Chunk(c)) => ev.chunk(&c),
                        Ok(Out::Done(code, body)) => { let _ = st.write_all(ev.done(code, &body).as_bytes()); let _ = st.flush(); return Ok(()); }
                        Err(RecvTimeoutError::Timeout) => {
                            if client_gone(&st) { cancel.store(true, Ordering::SeqCst); return Ok(()); }
                            idle += 1;
                            if idle >= 40 { anthropic::Events::ping() } else { String::new() }
                        }
                        Err(RecvTimeoutError::Disconnected) => { let _ = st.write_all(ev.done(500, &err_of(500, "the engine stopped")).as_bytes()); return Ok(()); }
                    };
                }
            }
            let mut started = false;
            loop {
                match orx.recv_timeout(Duration::from_millis(250)) {
                    Ok(Out::Chunk(c)) => {
                        let w = (|| -> std::io::Result<()> {
                            if !started { write!(st, "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n")?; }
                            st.write_all(format!("data: {c}\n\n").as_bytes())?;
                            st.flush()
                        })();
                        started = true;
                        if w.is_err() { cancel.store(true, Ordering::SeqCst); return Ok(()); }
                    }
                    Ok(Out::Done(code, body)) => {
                        if started { if code == 200 && stream { let _ = st.write_all(b"data: [DONE]\n\n"); } else if code != 200 { let _ = st.write_all(format!("error: {body}\n\n").as_bytes()); } let _ = st.flush(); }
                        else if anth && code == 200 { respond(&mut st, code, &anthropic::from_chat(&body, std::mem::take(&mut skip)))?; }
                        else { respond(&mut st, code, &body)?; }
                        return Ok(());
                    }
                    Err(RecvTimeoutError::Timeout) => { if client_gone(&st) { cancel.store(true, Ordering::SeqCst); return Ok(()); } }
                    Err(RecvTimeoutError::Disconnected) => return Ok(()),
                }
            }
        }
        _ => respond(&mut st, 404, &err_of(404, "File Not Found")),
    }
}

// ------------------------------------------------------------------------------------------------ engine
/// Opt 10: why a device snapshot was taken (eviction priority and statistics). End = the last prompt token of a request
/// (continuation of the conversation); Head = end of the first message (system + tools); Branch = the point where the
/// request left the previous sequence (a prefix shared by >= 2 sequences); Interval = every --anchor-interval tokens.
#[derive(Clone, Copy, PartialEq, Debug)]
pub(crate) enum SnapKind { End, Head, Branch, Interval }
impl SnapKind {
    pub(crate) fn name(self) -> &'static str { match self { SnapKind::End => "end", SnapKind::Head => "head", SnapKind::Branch => "branch", SnapKind::Interval => "interval" } }
    pub(crate) fn anchor(self) -> bool { matches!(self, SnapKind::Head | SnapKind::Branch) }
    pub(crate) fn rank(self) -> u8 { match self { SnapKind::Head => 3, SnapKind::Branch => 2, SnapKind::Interval => 1, SnapKind::End => 0 } }
}
/// a device snapshot slot of the prompt cache (allocated once at load). `toks` = the token prefix whose recurrent state it
/// holds (pos tokens); it is usable while the device KV holds that prefix, i.e. while toks is a prefix of `cur` (live)
/// Opt 10 anchor policy (--anchors, --anchor-*)
#[derive(Clone, Copy)]
pub(crate) struct AnchorCfg { pub(crate) on: bool, pub(crate) head_min: usize, pub(crate) branch_min: usize, pub(crate) interval: usize, pub(crate) save_min: usize,
    /// recurrent-state snapshots in pinned host RAM (--snapshots-host)
    pub(crate) host_snaps: usize }
/// Opt 10 prompt-cache counters (GET /slots, /health "prompt_cache")
#[derive(Default)]
pub(crate) struct CacheStats {
    pub(crate) requests: u64, pub(crate) prompt_tokens: u64, pub(crate) cache_tokens: u64, pub(crate) prefill_tokens: u64,
    pub(crate) hit_end: u64, pub(crate) hit_anchor: u64, pub(crate) hit_host: u64, pub(crate) miss: u64, pub(crate) anchor_tokens: u64,
    pub(crate) taken: [u64; 4], pub(crate) host_saves: u64, pub(crate) host_restores: u64, pub(crate) evicted_live: u64,
    pub(crate) snap_ms: f64, pub(crate) save_ms: f64, pub(crate) restore_ms: f64,
    /// host-RAM entries dropped to make room (LRU)
    pub(crate) host_evicted: u64,
}
impl CacheStats {
    /// where the last prepare resumed from (/stats): the hit counter that moved between two readings
    pub(crate) fn src_since(&self, b: [u64; 4]) -> &'static str {
        let a = [self.hit_end, self.hit_anchor, self.hit_host, self.miss];
        ["end", "anchor", "host", "miss"].into_iter().zip(a.iter().zip(b)).find(|(_, (x, y))| **x > *y).map(|(n, _)| n).unwrap_or("")
    }
    pub(crate) fn hits(&self) -> [u64; 4] { [self.hit_end, self.hit_anchor, self.hit_host, self.miss] }
}
pub(crate) fn kind_name(k: Kind) -> &'static str { match k { Kind::Chat => "chat", Kind::Native => "completion", Kind::OaiText => "oai_text", _ => "admin" } }

pub(crate) struct Timing { pub(crate) prompt_n: usize, pub(crate) cache_n: usize, pub(crate) prompt_ms: f64, pub(crate) gen_n: usize, pub(crate) gen_ms: f64, pub(crate) draft_n: u64, pub(crate) draft_acc: u64 }
impl Timing {
    fn json(&self) -> Value {
        let mut v = json!({"cache_n": self.cache_n, "prompt_n": self.prompt_n, "prompt_ms": self.prompt_ms,
            "prompt_per_token_ms": if self.prompt_n > 0 { self.prompt_ms / self.prompt_n as f64 } else { 0.0 },
            "prompt_per_second": if self.prompt_ms > 0.0 { 1e3 * self.prompt_n as f64 / self.prompt_ms } else { 0.0 },
            "predicted_n": self.gen_n, "predicted_ms": self.gen_ms,
            "predicted_per_token_ms": if self.gen_n > 0 { self.gen_ms / self.gen_n as f64 } else { 0.0 },
            "predicted_per_second": if self.gen_ms > 0.0 { 1e3 * self.gen_n as f64 / self.gen_ms } else { 0.0 }});
        if self.draft_n > 0 { v["draft_n"] = json!(self.draft_n); v["draft_n_accepted"] = json!(self.draft_acc); }
        v
    }
}

/// llama-server error kinds raised by a job
#[derive(Debug)]
pub(crate) struct ReqError { pub(crate) code: u16, pub(crate) ty: &'static str, pub(crate) msg: String, pub(crate) extra: Value }
impl std::fmt::Display for ReqError { fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result { write!(f, "{}", self.msg) } }
impl std::error::Error for ReqError {}
pub(crate) fn bad(msg: impl Into<String>) -> anyhow::Error { anyhow::Error::new(ReqError { code: 400, ty: "invalid_request_error", msg: msg.into(), extra: json!({}) }) }

/// q4text: the text keeps the special-token delimiters in the notation of the model's parser (ServePrep::push_text; chat only)
pub(crate) struct GenReq { pub(crate) prompt: Vec<i32>, pub(crate) held: Vec<crate::core::serve::media::Held>, pub(crate) samp: Sampling, pub(crate) max_new: usize, pub(crate) stops: Vec<String>, pub(crate) ignore_eos: bool, pub(crate) n_probs: usize, pub(crate) test_delay_ms: u64, pub(crate) learn: bool, pub(crate) q4text: bool }

/// what a chat request becomes before generation (model specific: Qwen3.6 = chat.rs + the lazy grammar, Qwen4 =
/// chat4.rs + the non-lazy upstream grammar, already prefilled)
/// out: the model's own output parser (None: the parsers below)
pub(crate) struct ChatSetup { pub(crate) prompt: Vec<i32>, pub(crate) held: Vec<crate::core::serve::media::Held>, pub(crate) thinking: bool, pub(crate) info: Option<ToolsInfo>, pub(crate) grammar: Option<ToolGrammar>, pub(crate) q4_prefix: Option<String>, pub(crate) out: Option<Box<dyn OutParser>> }
/// The output parser of a chat format: the generated text (ServePrep::push_text with `special`) -> the message. `partial`:
/// the text can continue (streaming).
pub trait OutParser: Send { fn parse(&self, text: &str, partial: bool) -> Msg; }
impl ChatSetup {
    fn parse(&self, text: &str, partial: bool) -> Msg {
        if let Some(p) = &self.out { return p.parse(text, partial); }
        match &self.q4_prefix {
            None => parse_msg(text, self.thinking, self.info.as_ref(), partial),
            Some(pre) => crate::core::chat::toolparse::parse_fmt(&format!("{pre}{text}"), true, self.info.as_ref(), partial, &crate::core::chat::toolparse::QWEN4).untext(),
        }
    }
}
/// the engine side of the request handlers (implemented by the engine of each model, behind `dyn`)
pub(crate) trait Eng<'a> {
    fn tk(&self) -> &'a Tokenizer;
    fn sh(&self) -> &Arc<Shared>;
    fn count_cancel(&mut self);
    fn chat_setup(&mut self, b: &Value) -> Result<ChatSetup>;
    fn gen(&mut self, r: &GenReq, g: Option<ToolGrammar>, cancel: &AtomicBool, on_step: &mut dyn FnMut(Step) -> bool) -> Result<GenOut>;
}
#[derive(Clone)]
pub(crate) struct TokProb { pub(crate) id: i32, pub(crate) lp: f32, pub(crate) top: Vec<(i32, f32)> }
pub(crate) struct GenOut { pub(crate) toks: Vec<i32>, pub(crate) text: String, pub(crate) finish: &'static str, pub(crate) stop_word: String, pub(crate) t: Timing, pub(crate) probs: Vec<TokProb> }
/// what the job callback sees after each step: text so far (stop-string hold back applied), new token probs
pub(crate) struct Step<'s> { pub(crate) text: &'s str, pub(crate) probs: &'s [TokProb], pub(crate) n_tokens: usize }

pub(crate) fn lcp(a: &[i32], b: &[i32]) -> usize { a.iter().zip(b).take_while(|(x, y)| x == y).count() }

/// log-softmax of a logits row: the token's log-probability and the top n
pub(crate) fn row_probs(row: &[f32], tok: i32, n: usize) -> TokProb {
    let mx = row.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let z: f64 = row.iter().map(|&v| ((v - mx) as f64).exp()).sum();
    let lz = z.ln() as f32 + mx;
    let mut idx: Vec<usize> = (0..row.len()).collect();
    let k = n.min(row.len());
    if k > 0 { idx.select_nth_unstable_by(k - 1, |&a, &b| row[b].partial_cmp(&row[a]).unwrap_or(std::cmp::Ordering::Equal)); }
    let mut top: Vec<(i32, f32)> = idx[..k].iter().map(|&i| (i as i32, row[i] - lz)).collect();
    top.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    TokProb { id: tok, lp: row[tok as usize] - lz, top }
}

/// length of the longest suffix of text that is a proper prefix of the stop string
pub(crate) fn partial_stop(text: &str, stop: &str) -> usize {
    let (t, s) = (text.as_bytes(), stop.as_bytes());
    for l in (1..s.len().min(t.len() + 1)).rev() { if t[t.len() - l..] == s[..l] && text.is_char_boundary(text.len() - l) { return l; } }
    0
}

/// earliest stop string in `text` that ends after byte `old_len` (text[..old_len] was searched before and held none);
/// equals the earliest match in the whole text under that condition
pub(crate) fn first_stop<'s>(text: &str, old_len: usize, stops: &'s [String]) -> Option<(usize, &'s String)> {
    let max_stop = stops.iter().map(|s| s.len()).max().unwrap_or(0);
    let mut from = old_len.min(text.len()).saturating_sub(max_stop.saturating_sub(1));
    while !text.is_char_boundary(from) { from -= 1; }
    stops.iter().filter(|s| !s.is_empty()).filter_map(|s| text[from..].find(s.as_str()).map(|i| (from + i, s))).min_by_key(|x| x.0)
}

/// incremental lossy UTF-8 decoder: `text` = the decode of bytes[..done]; feed() decodes the new bytes up to the last
/// complete sequence (an incomplete trailing sequence waits for more bytes; invalid bytes become U+FFFD as in
/// String::from_utf8_lossy). Prefix-stable: text only ever grows, and after the last feed text + the lossy decode of
/// the remaining bytes == String::from_utf8_lossy(all bytes).
#[derive(Default)]
pub(crate) struct Utf8Inc { pub(crate) text: String, pub(crate) done: usize }
impl Utf8Inc {
    pub(crate) fn feed(&mut self, bytes: &[u8]) {
        loop {
            match std::str::from_utf8(&bytes[self.done..]) {
                Ok(s) => { self.text.push_str(s); self.done = bytes.len(); return; }
                Err(e) => {
                    let v = e.valid_up_to();
                    self.text.push_str(std::str::from_utf8(&bytes[self.done..self.done + v]).unwrap());
                    match e.error_len() {
                        Some(l) => { self.text.push('\u{FFFD}'); self.done += v + l; }
                        None => { self.done += v; return; }
                    }
                }
            }
        }
    }
}

pub fn valid_utf8_len(b: &[u8]) -> usize {
    match std::str::from_utf8(b) { Ok(_) => b.len(), Err(e) => if e.error_len().is_none() { e.valid_up_to() } else { b.len() } }
}

fn sampling_of(b: &Value, d: &Sampling) -> Result<Sampling> {
    let f = |k: &str, dv: f32| -> Result<f32> { match b.get(k) { None | Some(Value::Null) => Ok(dv), Some(v) => v.as_f64().map(|x| x as f32).ok_or_else(|| bad(format!("\"{k}\" must be a number"))) } };
    let i = |k: &str, dv: i32| -> Result<i32> { match b.get(k) { None | Some(Value::Null) => Ok(dv), Some(v) => v.as_f64().map(|x| x as i32).ok_or_else(|| bad(format!("\"{k}\" must be a number"))) } };
    let seed = b.get("seed").and_then(|v| v.as_i64()).filter(|&s| s >= 0 && s != 0xFFFF_FFFF).map(|s| s as u64)
        .unwrap_or_else(|| SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos() as u64);
    let s = Sampling { temp: f("temperature", d.temp)?, top_k: i("top_k", d.top_k)?, top_p: f("top_p", d.top_p)?, min_p: f("min_p", d.min_p)?,
        rep: f("repeat_penalty", d.rep)?, freq: f("frequency_penalty", d.freq)?, pres: f("presence_penalty", d.pres)?, last_n: i("repeat_last_n", d.last_n)?, seed };
    for (n, v) in [("temperature", s.temp), ("top_p", s.top_p), ("min_p", s.min_p), ("repeat_penalty", s.rep), ("frequency_penalty", s.freq), ("presence_penalty", s.pres)] {
        if !v.is_finite() { return Err(bad(format!("{n} must be finite"))); }
    }
    // llama.cpp: repeat_last_n -1 = the whole context, 0 = penalties off, < -1 rejected
    if s.last_n < -1 { return Err(bad("repeat_last_n must be >= -1")); }
    Ok(s)
}
/// test hook: sleep per speculative round (makes cancellation testable on fast partial models), capped at 1 s
fn test_delay(b: &Value) -> u64 { b.get("xtx_test_delay_ms").and_then(|v| v.as_u64()).unwrap_or(0).min(1000) }
/// Opt 6 evaluation hook: "xtx_draft_learn": false = this request is not counted by the adaptive draft vocabulary
fn learn_of(b: &Value) -> bool { b.get("xtx_draft_learn").and_then(|v| v.as_bool()).unwrap_or(true) }
fn stops_of(b: &Value) -> Vec<String> {
    match b.get("stop") { Some(Value::String(s)) => vec![s.clone()], Some(Value::Array(a)) => a.iter().filter_map(|x| x.as_str().map(|s| s.to_string())).collect(), _ => vec![] }
}
fn max_new_of(b: &Value, keys: &[&str]) -> usize {
    keys.iter().find_map(|k| b.get(*k).and_then(|v| v.as_i64())).filter(|&v| v >= 0).map(|v| v as usize).unwrap_or(usize::MAX)
}
fn n_probs_of(b: &Value, chat: bool) -> Result<usize> {
    if chat {
        if b.get("logprobs").and_then(|v| v.as_bool()).unwrap_or(false) {
            if b.get("tools").map(|t| t.as_array().map(|a| !a.is_empty()).unwrap_or(false)).unwrap_or(false) && b.get("stream").and_then(|v| v.as_bool()).unwrap_or(false) {
                return Err(bad("logprobs is not supported with tools + stream"));
            }
            return Ok(b.get("top_logprobs").and_then(|v| v.as_u64()).unwrap_or(20).min(100) as usize);
        }
        if b.get("top_logprobs").map(|v| !v.is_null()).unwrap_or(false) { return Err(bad("top_logprobs requires logprobs to be set to true")); }
        return Ok(0);
    }
    Ok(b.get("n_probs").or_else(|| b.get("logprobs")).and_then(|v| v.as_u64()).unwrap_or(0).min(100) as usize)
}
fn probs_json(tk: &Tokenizer, ps: &[TokProb]) -> Value {
    let tj = |id: i32, lp: f32| { let b = tk.token_bytes(id); json!({"id": id, "token": String::from_utf8_lossy(&b[..valid_utf8_len(&b)]), "bytes": b, "logprob": lp}) };
    Value::Array(ps.iter().map(|p| { let mut v = tj(p.id, p.lp); v["top_logprobs"] = Value::Array(p.top.iter().map(|&(i, l)| tj(i, l)).collect()); v }).collect())
}

/// streaming deltas between two parsed messages (common_chat_msg_diff::compute_diffs + server_chat_msg_diff_to_json)
fn diffs(prev: &Msg, cur: &Msg, ids: &mut Vec<String>) -> Vec<Value> {
    let mut out = vec![];
    let suffix = |a: &str, b: &str| -> String { if b.starts_with(a) { b[a.len()..].to_string() } else { b.to_string() } };
    if prev.reasoning != cur.reasoning { out.push(json!({"reasoning_content": suffix(&prev.reasoning, &cur.reasoning)})); }
    if prev.content != cur.content { out.push(json!({"content": suffix(&prev.content, &cur.content)})); }
    while ids.len() < cur.calls.len() { ids.push(rand_id(32)); }
    if !prev.calls.is_empty() && cur.calls.len() >= prev.calls.len() {
        let i = prev.calls.len() - 1;
        let (pa, ca) = (&prev.calls[i], &cur.calls[i]);
        let ad = suffix(&pa.1, &ca.1);
        if !ad.is_empty() || pa.0 != ca.0 {
            let mut tc = json!({"index": i});
            let mut f = json!({});
            if pa.0 != ca.0 { tc["id"] = json!(ids[i]); tc["type"] = json!("function"); f["name"] = json!(ca.0); }
            if !ad.is_empty() { f["arguments"] = json!(ad); }
            tc["function"] = f;
            out.push(json!({"tool_calls": [tc]}));
        }
    }
    for i in prev.calls.len()..cur.calls.len() {
        let (n, a) = &cur.calls[i];
        let mut f = json!({"name": n});
        if !a.is_empty() { f["arguments"] = json!(a); }
        out.push(json!({"tool_calls": [{"index": i, "id": ids[i], "type": "function", "function": f}]}));
    }
    out
}

pub(crate) enum RespMode {
    Chat { cs: ChatSetup, include_usage: bool, prev: Msg, ids: Vec<String>, first: bool },
    Text { oai: bool, sent: usize },
}

pub(crate) struct SlotResponder {
    pub(crate) stream: bool,
    pub(crate) tx: Sender<Out>,
    pub(crate) req: GenReq,
    pub(crate) grammar: Option<ToolGrammar>,
    pub(crate) id: String,
    pub(crate) created: u64,
    pub(crate) model: String,
    pub(crate) mode: RespMode,
}

impl SlotResponder {
    pub(crate) fn prepare(kind: Kind, b: &Value, sh: &Arc<Shared>, tk: &Tokenizer, tx: Sender<Out>,
                          chat_setup: &mut dyn FnMut(&Value) -> Result<ChatSetup>) -> Result<Self> {
        let stream = b.get("stream").and_then(|v| v.as_bool()).unwrap_or(false);
        let stops = stops_of(b);
        let samp = sampling_of(b, &sh.defaults)?;
        let ignore_eos = b.get("ignore_eos").and_then(|v| v.as_bool()).unwrap_or(false);
        let test_delay_ms = test_delay(b);
        let learn = learn_of(b);
        let model = sh.model_name.clone();
        let created = now_s();
        if kind == Kind::Chat {
            if !b.get("messages").map(|m| m.is_array()).unwrap_or(false) { return Err(bad("'messages' is required")); }
            if let Some(t) = b.get("tools") { if !t.is_array() && !t.is_null() { return Err(bad("Expected 'tools' to be an array")); } }
            let mut cs = chat_setup(b)?;
            let grammar = cs.grammar.take();
            let max_new = max_new_of(b, &["max_completion_tokens", "max_tokens", "n_predict"]);
            let n_probs = n_probs_of(b, true)?;
            let req = GenReq {
                prompt: std::mem::take(&mut cs.prompt), held: std::mem::take(&mut cs.held), samp, max_new, stops, ignore_eos, n_probs, test_delay_ms, learn,
                q4text: cs.q4_prefix.is_some() || cs.out.is_some(),
            };
            let include_usage = b.pointer("/stream_options/include_usage").and_then(|v| v.as_bool()).unwrap_or(false);
            Ok(SlotResponder {
                stream, tx, req, grammar, id: format!("chatcmpl-{}", rand_id(32)), created, model,
                mode: RespMode::Chat { cs, include_usage, prev: Msg::default(), ids: vec![], first: true },
            })
        } else {
            let prompt = prompt_of_tk(tk, b)?;
            let max_new = max_new_of(b, &["n_predict", "max_tokens"]);
            let req = GenReq {
                prompt, held: vec![], samp, max_new, stops, ignore_eos, n_probs: n_probs_of(b, false)?, test_delay_ms, learn, q4text: false,
            };
            let oai = kind == Kind::OaiText;
            Ok(SlotResponder {
                stream, tx, req, grammar: None, id: format!("cmpl-{}", rand_id(32)), created, model,
                mode: RespMode::Text { oai, sent: 0 },
            })
        }
    }

    pub(crate) fn on_step(&mut self, tk: &Tokenizer, slot_id: usize, s: Step) -> bool {
        if !self.stream { return true; }
        match &mut self.mode {
            RespMode::Chat { cs, prev, ids, first, .. } => {
                let mut sent = true;
                let msg = cs.parse(s.text, true);
                let mut ds = diffs(prev, &msg, ids);
                if *first && s.n_tokens > 0 { ds.insert(0, json!({"role": "assistant", "content": null})); *first = false; }
                let n = ds.len();
                for (k, d) in ds.into_iter().enumerate() {
                    let mut c = json!({"choices": [{"finish_reason": Value::Null, "index": 0, "delta": d}], "created": self.created,
                        "id": self.id, "model": self.model, "system_fingerprint": "xtx", "object": "chat.completion.chunk"});
                    if k + 1 == n && !s.probs.is_empty() { c["choices"][0]["logprobs"] = json!({"content": probs_json(tk, s.probs)}); }
                    sent &= self.tx.send(Out::Chunk(c.to_string())).is_ok();
                }
                *prev = msg;
                sent
            }
            RespMode::Text { oai, sent } => {
                if s.text.len() <= *sent { return true; }
                let d = &s.text[*sent..];
                *sent = s.text.len();
                let v = if *oai {
                    json!({"choices": [{"text": d, "index": 0, "logprobs": null, "finish_reason": null}], "created": self.created, "model": self.model, "object": "text_completion", "id": self.id})
                } else {
                    let mut v = json!({"content": d, "stop": false, "id_slot": slot_id});
                    if !s.probs.is_empty() { v["completion_probabilities"] = probs_json(tk, s.probs); }
                    v
                };
                self.tx.send(Out::Chunk(v.to_string())).is_ok()
            }
        }
    }

    pub(crate) fn on_finish(&mut self, tk: &Tokenizer, slot_id: usize, res: &GenOut) {
        if res.finish == "cancelled" { return; }
        let prompt_len = self.req.prompt.len();
        match &mut self.mode {
            RespMode::Chat { cs, include_usage, prev, ids, first } => {
                let chunk = |delta: Value, finish: Value| json!({"choices": [{"finish_reason": finish, "index": 0, "delta": delta}], "created": self.created,
                    "id": self.id, "model": self.model, "system_fingerprint": "xtx", "object": "chat.completion.chunk"});
                let fin = cs.parse(&res.text, false);
                let msg = if fin.failed && self.stream { let mut l = cs.parse(&res.text, true); l.failed = true; l } else { fin };
                let finish = if res.finish == "length" { "length" } else if !msg.calls.is_empty() { "tool_calls" } else { "stop" };
                while ids.len() < msg.calls.len() { ids.push(rand_id(32)); }
                let usage = json!({"completion_tokens": res.toks.len(), "prompt_tokens": prompt_len, "total_tokens": res.toks.len() + prompt_len,
                                   "prompt_tokens_details": {"cached_tokens": res.t.cache_n}});
                if self.stream {
                    if *first { self.tx.send(Out::Chunk(chunk(json!({"role": "assistant", "content": null}), Value::Null).to_string())).ok(); }
                    for d in diffs(prev, &msg, ids) { self.tx.send(Out::Chunk(chunk(d, Value::Null).to_string())).ok(); }
                    let mut last = chunk(json!({}), json!(finish));
                    if *include_usage {
                        self.tx.send(Out::Chunk(last.to_string())).ok();
                        last = json!({"choices": [], "created": self.created, "id": self.id, "model": self.model, "system_fingerprint": "xtx", "object": "chat.completion.chunk", "usage": usage});
                    }
                    last["timings"] = res.t.json();
                    if !res.stop_word.is_empty() { last["stop_word"] = json!(res.stop_word); }
                    self.tx.send(Out::Chunk(last.to_string())).ok();
                    self.tx.send(Out::Done(200, String::new())).ok();
                } else {
                    let mut m = json!({"role": "assistant", "content": msg.content});
                    if !msg.reasoning.is_empty() { m["reasoning_content"] = json!(msg.reasoning); }
                    if !msg.calls.is_empty() {
                        m["tool_calls"] = Value::Array(msg.calls.iter().enumerate().map(|(i, (n, a))| json!({"type": "function", "function": {"name": n, "arguments": a}, "id": ids[i]})).collect());
                    }
                    let mut choice = json!({"finish_reason": finish, "index": 0, "message": m});
                    if !res.probs.is_empty() { choice["logprobs"] = json!({"content": probs_json(tk, &res.probs)}); }
                    let mut v = json!({"choices": [choice], "created": self.created, "model": self.model, "system_fingerprint": "xtx", "object": "chat.completion", "usage": usage, "id": self.id, "timings": res.t.json()});
                    if !res.stop_word.is_empty() { v["stop_word"] = json!(res.stop_word); }
                    self.tx.send(Out::Done(200, v.to_string())).ok();
                }
            }
            RespMode::Text { oai, sent } => {
                let rest = if self.stream { res.text.get(*sent..).unwrap_or("").to_string() } else { res.text.clone() };
                let finish = if res.finish == "length" { "length" } else { "stop" };
                let v = if *oai {
                    let mut c = json!({"text": rest, "index": 0, "logprobs": null, "finish_reason": finish});
                    if !res.probs.is_empty() && !self.stream { c["logprobs"] = json!({"content": probs_json(tk, &res.probs)}); }
                    json!({"choices": [c], "created": self.created, "model": self.model, "system_fingerprint": "xtx", "object": "text_completion", "id": self.id,
                           "usage": {"completion_tokens": res.toks.len(), "prompt_tokens": prompt_len, "total_tokens": res.toks.len() + prompt_len}, "timings": res.t.json()})
                } else {
                    let mut v = json!({"content": rest, "tokens": if self.stream { json!([]) } else { json!(res.toks) }, "id_slot": slot_id, "stop": true, "model": self.model,
                        "tokens_predicted": res.toks.len(), "tokens_evaluated": prompt_len, "tokens_cached": res.t.cache_n,
                        "stop_type": if res.finish == "length" { "limit" } else if !res.stop_word.is_empty() { "word" } else { "eos" }, "stopping_word": res.stop_word,
                        "truncated": false, "timings": res.t.json()});
                    if !res.probs.is_empty() && !self.stream { v["completion_probabilities"] = probs_json(tk, &res.probs); }
                    v
                };
                if self.stream { self.tx.send(Out::Chunk(v.to_string())).ok(); self.tx.send(Out::Done(200, String::new())).ok(); }
                else { self.tx.send(Out::Done(200, v.to_string())).ok(); }
            }
        }
    }
}

pub(crate) fn error_response(err: &anyhow::Error) -> (u16, String) {
    match err.downcast_ref::<ReqError>() {
        Some(re) => {
            let mut v = json!({"error": {"code": re.code, "message": re.msg, "type": re.ty}});
            if let Value::Object(x) = &re.extra {
                for (k, val) in x { v["error"][k] = val.clone(); }
            }
            (re.code, v.to_string())
        }
        None => (500, err_of(500, &format!("{err:#}"))),
    }
}

pub(crate) fn run_prepared_job<'a>(e: &mut dyn Eng<'a>, mut resp: SlotResponder, cancel: &AtomicBool) -> Result<()> {
    let tk = e.tk();
    let req = std::mem::replace(&mut resp.req, GenReq { prompt: vec![], held: vec![], samp: Sampling::default(), max_new: 0, stops: vec![], ignore_eos: false, n_probs: 0, test_delay_ms: 0, learn: true, q4text: false });
    let grammar = resp.grammar.take();
    let res = e.gen(&req, grammar, cancel, &mut |s| resp.on_step(tk, 0, s))?;
    resp.req.prompt = req.prompt;
    resp.req.held = req.held;
    if res.finish == "cancelled" { e.count_cancel(); return Ok(()); }
    resp.on_finish(tk, 0, &res);
    Ok(())
}

pub(crate) fn chat_job<'a>(e: &mut dyn Eng<'a>, b: &Value, tx: &Sender<Out>, cancel: &AtomicBool) -> Result<()> {
    let sh = e.sh().clone();
    let tk = e.tk();
    let mut resp = SlotResponder::prepare(Kind::Chat, b, &sh, tk, tx.clone(), &mut |v| e.chat_setup(v))?;
    let req = std::mem::replace(&mut resp.req, GenReq { prompt: vec![], held: vec![], samp: Sampling::default(), max_new: 0, stops: vec![], ignore_eos: false, n_probs: 0, test_delay_ms: 0, learn: true, q4text: false });
    let grammar = resp.grammar.take();
    let res = e.gen(&req, grammar, cancel, &mut |s| resp.on_step(tk, 0, s))?;
    resp.req.prompt = req.prompt;
    resp.req.held = req.held;
    if res.finish == "cancelled" { e.count_cancel(); return Ok(()); }
    resp.on_finish(tk, 0, &res);
    Ok(())
}

/// the prompt of a completion request: strings and token ids, as llama-server tokenizes them (add_special: a BOS once
/// before a leading string when the vocabulary adds one; the first model's vocabulary does not)
pub(crate) fn prompt_of_tk(tk: &Tokenizer, b: &Value) -> Result<Vec<i32>> {
    let lead_str = match b.get("prompt") {
        Some(Value::String(_)) => true,
        Some(Value::Array(a)) => matches!(a.first(), Some(Value::String(_))) || matches!(a.first(), Some(Value::Array(i)) if matches!(i.first(), Some(Value::String(_)))),
        _ => false,
    };
    let mut prompt: Vec<i32> = if lead_str { tk.bos.filter(|_| tk.add_bos).into_iter().collect() } else { vec![] };
    let mut add = |v: &Value| -> Result<()> {
        match v {
            Value::String(s) => prompt.extend(tk.encode(s, true)),
            Value::Number(n) => { let t = n.as_i64().unwrap_or(-1); if t < 0 || t as usize >= tk.n_vocab() { return Err(bad(format!("invalid token id {t}"))); } prompt.push(t as i32) }
            _ => return Err(bad("\"prompt\" must be a string, token ids or an array of them")),
        }
        Ok(())
    };
    match b.get("prompt") {
        Some(Value::Array(a)) => for x in a { if let Value::Array(inner) = x { for y in inner { add(y)? } } else { add(x)? } },
        Some(v) => add(v)?,
        None => return Err(bad("\"prompt\" is required")),
    }
    Ok(prompt)
}

pub(crate) fn completion_job<'a>(e: &mut dyn Eng<'a>, b: &Value, tx: &Sender<Out>, cancel: &AtomicBool, oai: bool) -> Result<()> {
    let sh = e.sh().clone();
    let tk = e.tk();
    let kind = if oai { Kind::OaiText } else { Kind::Native };
    let mut resp = SlotResponder::prepare(kind, b, &sh, tk, tx.clone(), &mut |_| bail!("unused"))?;
    let req = std::mem::replace(&mut resp.req, GenReq { prompt: vec![], held: vec![], samp: Sampling::default(), max_new: 0, stops: vec![], ignore_eos: false, n_probs: 0, test_delay_ms: 0, learn: true, q4text: false });
    let res = e.gen(&req, None, cancel, &mut |s| resp.on_step(tk, 0, s))?;
    resp.req.prompt = req.prompt;
    resp.req.held = req.held;
    if res.finish == "cancelled" { e.count_cancel(); return Ok(()); }
    resp.on_finish(tk, 0, &res);
    Ok(())
}


/// Qwen4 draft count: --spec-draft-n-max N (default 3, paired with --mtp-adaptive on), 0 with --spec-type none
fn nd_q4(a: &[String]) -> Result<usize> {
    if argv(a, &["--spec-type"]).as_deref() == Some("none") { return Ok(0); }
    Ok(argv(a, &["--spec-draft-n-max", "--mtp", "--draft-max", "--draft"]).map(|v| v.parse()).transpose()?.unwrap_or(3))
}

// ------------------------------------------------------------------------------------------------ CLI
pub const SERVE_HELP: &str = "xtx serve: OpenAI-compatible server (llama-server --jinja -np 1 semantics). Flags (llama-server spelling accepted):
  -m, --model PATH            GGUF (Qwen4-35B-A3B qwen4exp; or the first positional argument; env LLAMA_ARG_MODEL)
  --host ADDR                 bind address (default 0.0.0.0; env LLAMA_ARG_HOST)
  --port N                    port (default 8080; env LLAMA_ARG_PORT)
  -a, --alias NAME            model name reported by /v1/models and responses (default: file name; env LLAMA_ARG_ALIAS)
  -c, --ctx-size, --ctx N     context size, multiple of 256 (default 131072)
  -ub, --ubatch-size, --ub N  prefill ubatch (default 2048)
  -b, --batch-size N          accepted, prefill uses -ub
  --spec-draft-n-max, --mtp N MTP draft tokens per round, 0..4 (default 3); --spec-type draft-mtp|none
  --mtp-adaptive off|on|step  Opt 7 draft count per round (default {MTPD}): on = the next round's nd in [--mtp-min, n-max]
                              maximises expected tokens per modelled round cost from moving averages of the per-depth
                              acceptance of this request (deterministic; outputs never change); off = always n-max
  --mtp-min N                 smallest draft count of the adaptive policy (default 2 when max >= 2)
  --mtp-cost C0,C1,CPOS       round cost model in ms: C0 + C1 * drafts + CPOS * position/1024 (default 5.55,1.00,0.011
                              with compact draft head, 5.55,1.45,0.011 with full head); --mtp-alpha / --mtp-relax / --mtp-prior
                              tune the moving averages (0.15 / 0.05 / 0.70)
  --cache-ram MB              host RAM for the prompt cache (default 1024; 0 = off; Qwen4: pinned at load)
  --snapshots N               device prompt-cache snapshots (default 4, ~71 MB each on the full model, allocated at load,
                              counted in --budget-mb)
  --snapshots-host N          snapshots in pinned host RAM (default 0; ~76 MB each; needs --kv-cold-tokens): a snapshot that
                              leaves the device while its pages are cached goes there instead of into --cache-ram with K/V
  --anchors on|off            Opt 10 anchor snapshots (default on): the prefill also stops for a snapshot of the recurrent
                              state at the end of the first message (system + tools), at the point where the request left
                              the previous sequence, and every --anchor-interval tokens; a later request that shares the
                              prefix resumes there instead of re-prefilling it. A sequence left >= --anchor-save-min tokens
                              before its end is kept in host RAM (--cache-ram) first. Stats: /slots, /health prompt_cache
  --anchor-head-min N         smallest first message worth an anchor (default 512 tokens)
  --anchor-branch-min N       smallest distance from the resume point for a divergence anchor (default 512)
  --anchor-interval N         anchors every N absolute positions (0 = off; the default depends on the model)
  --anchor-save-min N         tokens past the divergence that make the left sequence worth a host save (default 2048)
  --budget-mb MB              VRAM guard for the model + buffers (default 22000): load fails above it
  --vram-limit-mb MB          refuse to start if the whole device uses more than MB after load (default 0 = off)
  --draft-vocab N             MTP draft steps use only N vocabulary rows of the LM head (default 0 = all, as llama.cpp;
                              env XTX_ARG_DRAFT_VOCAB; the Docker image sets 32768).
                              Verification always uses the full head: outputs are unchanged, only acceptance and speed
                              change. Without --draft-vocab-file: the first N token ids
  --draft-vocab-file F        ranked token-id list (u32 LE, `xtx draft-vocab --out`): the top N ids; their head rows are
                              copied into a compact matrix at load (N x 1680 bytes) and draft argmaxes mapped back
  --draft-full-steps K        the first K draft steps of a round keep the full head (hybrid; default 0)
  --draft-adaptive on|off     Opt 6 (default on when --draft-vocab N > 0): the server counts the ids it emits (+ new prompt
                              tokens, weighted) with exponential decay and re-ranks the top N between requests; the compact
                              head is re-gathered on the device in place (~ms, no VRAM growth, same graphs). Ranking:
                              priority ids (special / digits / JSON / tool-call / template), then decayed count + seed prior
                              (seed = --draft-vocab-file ranking if given, else id order). off: static Opt 5 behaviour
  --draft-halflife TOKENS     half-life of the counts in counted tokens (default 262144)
  --draft-rebuild-every TOKENS  re-rank after this many generated tokens (default 1024; checked between requests)
  --draft-prompt-weight W     weight of new (not cached) prompt tokens in the counts (default 0.25; 0 = generated only)
  --draft-prior TOKENS        weight of the seed ranking in pseudo-tokens (default 4096)
  --draft-cov-drop F          also re-rank early when the coverage since the last re-rank falls F below the reference (0 = off)
  --draft-vocab-state PATH    persist the aggregate counts (u32 id -> f32 count, nothing else) atomically every
                              --draft-state-every TOKENS (default 65536 counted tokens) and at SIGTERM/SIGINT; loaded at
                              start. Suggested: a mounted directory, e.g. /state/draft_vocab.counts (tools/xtx_serve.sh). Env
                              XTX_ARG_DRAFT_VOCAB_STATE (the Docker image sets /state/draft_vocab.counts)
  -np, --parallel N            concurrent slots in 1..=4 (default 1)
  --kv-pool-tokens N          paged KV pool capacity in tokens (multiple of 64; default ctx for -np 1, 163840 for -np >= 2 at ctx 131072)
  --kv-cold-tokens N          K/V pages behind the pool in pinned host RAM (default XTX_KV_COLD_TOKENS, else 0 = off; multiple of 8192, both <= 524288)
  --kv-cold-slots N           VRAM copies of cold 4-key pools per layer, taken from the pool while a live conversation has cold pages (default 8192)
  --kv-cold-group N           prompt rows per promote round (default 128)
  --prefill-chunk N           prefill chunk size while decode slots wait (default 1024, clamped 64..=ub)
  --kv-type f16|q8_0          KV cache type for both K and V (default hybrid: -ctk f16 -ctv q8_0); q8_0 = llama.cpp
                              q8_0 blocks (32 dims, f16 scale). -ctk/--cache-type-k and -ctv/--cache-type-v set K and V separately
  --kv-rot on|off             Hadamard rotation of quantised K/V as llama.cpp (default on; env LLAMA_ATTN_ROT_DISABLE=1 = off)
  --jinja, -ngl N, -fa on, -lm dio      accepted for compatibility (xtx always behaves so)
  --log-requests              one line per request (sizes, finish, drafts; never content)
  --profile F.json            integrated profiler from load on (also env XTX_PROFILE); --profile-requests N / --profile-seconds S
                              end the session and write F.json (+ .txt), else POST /profile {\"action\": \"stop\"} or SIGTERM.
                              POST /profile {\"action\": \"start\", \"file\": NAME.json, \"requests\": N, \"seconds\": S} starts one at
                              runtime (file under --profile-dir, default the directory of --profile or .); GET /profile = status
  --temp, --top-k, --top-p, --min-p, --repeat-penalty, --repeat-last-n, --presence-penalty, --frequency-penalty
                              sampling defaults (else GGUF general.sampling.*, else llama.cpp defaults; Qwen3.6 and Qwen4)
Endpoints: /v1/chat/completions, /v1/messages, /v1/messages/count_tokens, /completion, /v1/completions, /tokenize, /detokenize, /apply-template, /health, /v1/models, /props, /slots,
  GET /draft-vocab (adaptive draft vocabulary aggregates: n, coverage of the last 4096 generated tokens, rebuilds, last/max
  rebuild ms, half-life, counts), POST /draft-vocab/reload {\"file\": PATH} (ranked u32 id list as the new seed, re-rank now),
  POST /draft-vocab/reset (forget the counts, re-rank from the seed). Request field \"xtx_draft_learn\": false = not counted.";

/// Opt 7: draft-count policy of `xtx serve` when --mtp-adaptive is not given (env XTX_MTP_ADAPTIVE also applies)
pub(crate) const MTP_ADAPTIVE_DEFAULT: &str = "on";

pub(crate) fn argv(a: &[String], names: &[&str]) -> Option<String> {
    for (i, x) in a.iter().enumerate() { if names.contains(&x.as_str()) { return a.get(i + 1).cloned(); } }
    None
}
fn gguf_f(g: &Gguf, k: &str) -> Option<f32> { match g.kv.get(k) { Some(Val::F(x)) => Some(*x as f32), Some(Val::U(x)) => Some(*x as f32), Some(Val::I(x)) => Some(*x as f32), _ => None } }

/// sampling defaults of requests that do not set a field (llama-server): flags > GGUF general.sampling.* > llama.cpp defaults
pub(crate) fn sampling_defaults(a: &[String], g: &Gguf) -> Sampling {
    let fs = |names: &[&str], key: &str, d: f32| -> f32 { argv(a, names).and_then(|v| v.parse().ok()).or_else(|| gguf_f(g, key)).unwrap_or(d) };
    Sampling { temp: fs(&["--temp"], "general.sampling.temp", 0.8), top_k: fs(&["--top-k"], "general.sampling.top_k", 40.0) as i32,
        top_p: fs(&["--top-p"], "general.sampling.top_p", 0.95), min_p: fs(&["--min-p"], "general.sampling.min_p", 0.05),
        rep: fs(&["--repeat-penalty"], "general.sampling.penalty_repeat", 1.0),
        freq: fs(&["--frequency-penalty"], "general.sampling.penalty_freq", 0.0), pres: fs(&["--presence-penalty"], "general.sampling.penalty_present", 0.0),
        last_n: fs(&["--repeat-last-n"], "general.sampling.penalty_last_n", 64.0) as i32, seed: 0 }
}

/// The parsed `xtx serve` flags that every model engine takes (the model reads its own extra flags from the arguments).
pub struct ServeCfg {
    pub path: String, pub host: String, pub port: u16, pub ctx: usize, pub ub: usize, pub cache_ram: usize, pub nsnap: usize,
    pub budget: usize, pub vram_limit: usize, pub nd: usize, pub log: bool, pub(crate) ac: AnchorCfg, pub np: usize,
    pub kv_pool: usize, pub prefill_chunk: usize,
}
/// xtx serve [-m] <gguf> [flags]   (see SERVE_HELP): parse the flags; None after --help. `main` then gives the result to
/// the serve function of the model's registry entry (core::engine::ModelEntry).
pub fn serve_cfg(a: &[String]) -> Result<Option<ServeCfg>> {
    if flag(a, "--help") || flag(a, "-h") { println!("{}", SERVE_HELP.replace("{MTPD}", MTP_ADAPTIVE_DEFAULT)); return Ok(None); }
    let path = argv(a, &["-m", "--model"]).or_else(|| a.get(2).filter(|s| !s.starts_with('-')).cloned())
        .or_else(|| std::env::var("LLAMA_ARG_MODEL").ok().filter(|s| !s.is_empty())).context("model path (-m or env LLAMA_ARG_MODEL)")?;
    let host = argv(a, &["--host"]).or_else(|| std::env::var("LLAMA_ARG_HOST").ok()).unwrap_or_else(|| "0.0.0.0".into());
    let port: u16 = argv(a, &["--port"]).or_else(|| std::env::var("LLAMA_ARG_PORT").ok()).map(|v| v.parse()).transpose()?.unwrap_or(8080);
    let num = |names: &[&str], d: usize| -> Result<usize> { Ok(argv(a, names).map(|v| v.parse()).transpose().with_context(|| format!("{names:?}"))?.unwrap_or(d)) };
    let ctx = num(&["-c", "--ctx-size", "--ctx"], 131072)?;
    let ub = num(&["-ub", "--ubatch-size", "--ub"], 2048)?;
    let nd = num(&["--spec-draft-n-max", "--mtp", "--draft-max", "--draft"], 3)?;
    let cache_ram = num(&["--cache-ram", "-cram"], 1024)?;
    let nsnap = num(&["--snapshots"], 4)?;
    let onoff = |n: &str, d: bool| -> Result<bool> { match argv(a, &[n]).as_deref() { None => Ok(d), Some("on") => Ok(true), Some("off") => Ok(false), Some(x) => bail!("{n} {x}: on|off") } };
    let ac = AnchorCfg { on: onoff("--anchors", true)?, head_min: num(&["--anchor-head-min"], 512)?, branch_min: num(&["--anchor-branch-min"], 512)?,
                         interval: num(&["--anchor-interval"], 0)?, save_min: num(&["--anchor-save-min"], 2048)?, host_snaps: num(&["--snapshots-host"], 0)? };
    let budget = num(&["--budget-mb"], 22000)?;
    let vram_limit = num(&["--vram-limit-mb"], 0)?;
    let np = num(&["-np", "--parallel"], 1)?;
    if !(1..=4).contains(&np) { bail!("-np / --parallel must be in 1..=4 (got {np})"); }
    let default_pool = if np == 1 { ctx } else if ctx >= 131072 { 163840.max(ctx) } else { (ctx * np).min(163840).div_ceil(64) * 64 };
    let kv_pool = num(&["--kv-pool-tokens"], default_pool)?;
    let cold_env = std::env::var("XTX_KV_COLD_TOKENS").ok().filter(|v| !v.is_empty()).map(|v| v.parse()).transpose().context("XTX_KV_COLD_TOKENS")?;
    let cold = num(&["--kv-cold-tokens"], cold_env.unwrap_or(0))?;
    let cold_slots = num(&["--kv-cold-slots"], 8192)?;
    let cold_group = num(&["--kv-cold-group"], 128)?;
    if ac.host_snaps > 0 && (cold == 0 || np < 2 || nsnap == 0) { bail!("--snapshots-host needs --kv-cold-tokens, -np >= 2 and --snapshots >= 1"); }
    if cold > 0 { crate::core::kvpool::tier::set_cfg(crate::core::kvpool::tier::ColdCfg { tokens: cold, slots: cold_slots, group: cold_group }); }
    if kv_pool % 64 != 0 || (np >= 2 && kv_pool + cold < ctx + if cold > 0 { cold_slots * 4 } else { 0 }) {
        bail!("--kv-pool-tokens ({kv_pool}) must be a multiple of 64 and, with -np >= 2, >= ctx ({ctx}); with --kv-cold-tokens, the sum of both >= ctx + 4 * --kv-cold-slots");
    }
    let prefill_chunk = num(&["--prefill-chunk"], 1024)?.clamp(64, ub.max(64));
    if let Some(t) = argv(a, &["--spec-type"]) { if t != "draft-mtp" && t != "none" { bail!("--spec-type {t}: only draft-mtp (MTP head) is supported"); } }
    let _nd = if argv(a, &["--spec-type"]).as_deref() == Some("none") { 0 } else { nd };
    let log = flag(a, "--log-requests") || flag(a, "--log-prompts");
    Ok(Some(ServeCfg { path, host, port, ctx, ub, cache_ram, nsnap, budget, vram_limit, nd: nd_q4(a)?, log, ac, np, kv_pool, prefill_chunk }))
}

/// xtx parse-test --cases FILE: JSON array of {text, thinking, tools, parallel} -> parsed message per line (final parse)
pub fn parse_cmd(a: &[String]) -> Result<()> {
    let cases: Vec<Value> = serde_json::from_str(&std::fs::read_to_string(opt(a, "--cases").context("--cases")?)?)?;
    for c in cases {
        let body = json!({"tools": c.get("tools").cloned().unwrap_or(Value::Null), "parallel_tool_calls": c["parallel"].as_bool().unwrap_or(true)});
        let info = ToolsInfo::from_request(&body);
        let p = parse_msg(c["text"].as_str().unwrap_or(""), c["thinking"].as_bool().unwrap_or(false), info.as_ref(), false);
        println!("{}", json!({"reasoning": p.reasoning, "content": p.content, "calls": p.calls}));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    /// the incremental decode + tail stop search against the pre-Opt-7 code (whole text rebuilt and searched every round):
    /// random token byte pieces (ASCII, multi-byte UTF-8 split across pieces, stop strings split across pieces; valid
    /// UTF-8 overall), stops of 1..6 bytes incl. multi-byte ones; per round: stop position + word, streamed (held back)
    /// text, final text
    #[test]
    fn stop_search_incremental_equals_full() {
        let stops_sets: Vec<Vec<String>> = vec![vec!["</s>".into(), "\n\n".into()], vec!["é!".into(), "x".into(), "ab€c".into()],
                                                vec!["STOP".into(), "".into()], vec![]];
        let alphabet = ["a", "b", "c", "x", "!", "\n", "é", "€", "<", "/", "s", ">", "S", "T", "O", "P", " ", "日本"];
        let mut seed = 0x1234_5678_9abc_def0u64;
        let mut rnd = |m: usize| { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; (seed % m as u64) as usize };
        let mut checked = 0;
        for case in 0..4000 {
            let stops = &stops_sets[case % stops_sets.len()];
            // a valid UTF-8 text cut into random byte pieces ("tokens"), several pieces per round
            let mut full = String::new();
            for _ in 0..rnd(60) + 1 { full.push_str(alphabet[rnd(alphabet.len())]); }
            let b = full.as_bytes();
            let mut cuts = vec![0];
            while *cuts.last().unwrap() < b.len() { let c = (cuts.last().unwrap() + 1 + rnd(4)).min(b.len()); cuts.push(c); }
            let (mut bytes, mut dec) = (vec![], Utf8Inc::default());
            let (mut old_res, mut new_res) = (None, None);
            let mut i = 1;
            while i < cuts.len() {
                let j = (i + rnd(3) + 1).min(cuts.len());
                bytes.extend_from_slice(&b[cuts[i - 1]..cuts[j - 1]]);
                i = j;
                // old
                let t_old = String::from_utf8_lossy(&bytes[..valid_utf8_len(&bytes)]).into_owned();
                let o = stops.iter().filter(|s| !s.is_empty()).filter_map(|s| t_old.find(s.as_str()).map(|i| (i, s.clone()))).min_by_key(|x| x.0);
                // new
                let ol = dec.text.len();
                dec.feed(&bytes);
                assert_eq!(dec.text, t_old, "decoded text");
                let n = first_stop(&dec.text, ol, stops).map(|(c, w)| (c, w.clone()));
                assert_eq!(n, o, "stop match");
                let ho = stops.iter().map(|s| partial_stop(&t_old, s)).max().unwrap_or(0);
                let hn = stops.iter().map(|s| partial_stop(&dec.text, s)).max().unwrap_or(0);
                assert_eq!(ho, hn);
                checked += 1;
                if o.is_some() { old_res = o; new_res = n; break; }
            }
            assert_eq!(old_res, new_res);
            let mut fin = String::from_utf8_lossy(&bytes).into_owned();
            if let Some((c, _)) = &new_res { fin.truncate(*c); }
            let mut fin_new = dec.text.clone();
            if let Some((c, _)) = &new_res { fin_new.truncate(*c); }
            assert_eq!(fin, fin_new);
        }
        assert!(checked > 10000);
    }
    #[test]
    fn utf8_inc_invalid_bytes() {
        let b: &[u8] = &[b'a', 0xFF, b'b', 0xE2, 0x82, 0xAC, 0xC3];
        let mut d = Utf8Inc::default();
        d.feed(&b[..5]);
        assert_eq!(d.text, "a\u{FFFD}b");
        d.feed(b);
        assert_eq!(d.text, "a\u{FFFD}b€");
        assert_eq!(format!("{}{}", d.text, String::from_utf8_lossy(&b[d.done..])), String::from_utf8_lossy(b));
    }
}

// Tier 0 tests of the request parsing and response JSON shapes (docs/TESTING.md)
#[cfg(test)]
#[path = "../../testsuite/server_t.rs"]
mod server_t;

//! `xtx serve`: OpenAI-compatible HTTP server mirroring llama-server --jinja -np 1 (reference build behaviour) on top of
//! the MTP engine.
//! Endpoints: POST /v1/chat/completions (stream / non-stream, tools -> tool_calls with the llama-server tool-call grammar,
//! reasoning_content, logprobs), POST /completion (llama-server native), POST /v1/completions (OpenAI text), POST
//! /tokenize, /detokenize, /apply-template, GET /health (503 while loading), /v1/models, /props, /slots.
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
use crate::chat;
use crate::gen::Spec;
use crate::gguf::{Gguf, Val};
use crate::grammar::{GVocab, ToolGrammar};
use crate::hip::{DevBuf, Hip};
use std::ffi::c_void;
use crate::model::spec::Sampling;
use crate::model::{Model, GSTATE, RING};
use crate::tokenizer::Tokenizer;
use crate::toolparse::{parse_msg, Msg, ToolsInfo};
use crate::{flag, opt};
use anyhow::{bail, Context, Result};
use serde_json::{json, Value};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicUsize, Ordering};
use std::sync::mpsc::{channel, Receiver, RecvTimeoutError, Sender};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

enum Out { Chunk(String), Done(u16, String) }
#[derive(Clone, Copy, PartialEq)]
enum Kind { Chat, Native, OaiText, DvReload, DvReset, Prof }
/// t_in: when the HTTP thread queued it (queue wait of /stats)
struct Job { kind: Kind, body: Value, tx: Sender<Out>, cancel: Arc<AtomicBool>, t_in: Instant }

const LOADING: u8 = 0; const READY: u8 = 1; const FATAL: u8 = 2;
struct Shared {
    tk: OnceLock<Tokenizer>, model_name: String, ctx: usize, info: Mutex<Value>, state: AtomicU8,
    queued: AtomicUsize, busy: AtomicBool, defaults: Sampling,
    /// Opt 6: GET /draft-vocab (aggregates only, updated by the engine thread)
    dv: Mutex<Value>,
    /// profiler status (GET /profile), updated by the engine thread
    prof: Mutex<Value>,
    /// GET /stats, /stats.json: per-request ring and engine numbers (src/stats.rs)
    stats: stats::Stats,
}

#[path = "stats.rs"]
mod stats;

/// SIGTERM / SIGINT: the engine thread saves the draft-vocabulary state (if any) and exits between requests
static STOP: AtomicBool = AtomicBool::new(false);
extern "C" fn on_signal(_: i32) { STOP.store(true, Ordering::SeqCst); }
extern "C" { fn signal(signum: i32, handler: extern "C" fn(i32)) -> usize; }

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
            if body.len() + n > MAX_BODY { bail!("request body too large"); }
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
fn err_of(code: u16, msg: &str) -> String {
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

fn handle_conn(mut st: TcpStream, tx: Sender<Job>, sh: Arc<Shared>) -> Result<()> {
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
                "presence_penalty": d.pres, "frequency_penalty": d.freq}}, "total_slots": 1, "model_alias": sh.model_name,
                "chat_template_caps": {"supports_parallel_tool_calls": true, "supports_tool_calls": true, "supports_tools": true, "supports_preserve_reasoning": true},
                "is_sleeping": false, "build_info": "xtx"}).to_string())
        }
        ("GET", "/slots") => respond(&mut st, 200, &json!([{"id": 0, "n_ctx": sh.ctx, "speculative": true, "is_processing": sh.busy.load(Ordering::SeqCst),
            "n_queued": sh.queued.load(Ordering::SeqCst), "prompt_cache": sh.info.lock().unwrap().get("prompt_cache").cloned().unwrap_or(json!({}))}]).to_string()),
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
            if tx.send(Job { kind: Kind::Prof, body: b, tx: otx, cancel: Arc::new(AtomicBool::new(false)), t_in: Instant::now() }).is_err() { return respond(&mut st, 503, &err_of(503, "server is shutting down")); }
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
            if tx.send(Job { kind, body: b, tx: otx, cancel: Arc::new(AtomicBool::new(false)), t_in: Instant::now() }).is_err() { return respond(&mut st, 503, &err_of(503, "server is shutting down")); }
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
        ("POST", "/v1/chat/completions") | ("POST", "/chat/completions") | ("POST", "/completion") | ("POST", "/completions") | ("POST", "/v1/completions") => {
            if state == LOADING { return respond(&mut st, 503, &err_json(503, "Loading model", "unavailable_error")); }
            if state == FATAL { return respond(&mut st, 500, &err_json(500, "GPU error: the server must be restarted", "server_error")); }
            let b = match parse() { Ok(b) => b, Err(e) => return respond(&mut st, 400, &err_of(400, &e)) };
            let stream = b.get("stream").and_then(|v| v.as_bool()).unwrap_or(false);
            let kind = if path.contains("chat") { Kind::Chat } else if path == "/v1/completions" || path == "/completions" { Kind::OaiText } else { Kind::Native };
            let (otx, orx): (Sender<Out>, Receiver<Out>) = channel();
            let cancel = Arc::new(AtomicBool::new(false));
            sh.queued.fetch_add(1, Ordering::SeqCst);
            if tx.send(Job { kind, body: b, tx: otx, cancel: cancel.clone(), t_in: Instant::now() }).is_err() { return respond(&mut st, 503, &err_of(503, "server is shutting down")); }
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
enum SnapKind { End, Head, Branch, Interval }
impl SnapKind {
    fn name(self) -> &'static str { match self { SnapKind::End => "end", SnapKind::Head => "head", SnapKind::Branch => "branch", SnapKind::Interval => "interval" } }
    fn anchor(self) -> bool { matches!(self, SnapKind::Head | SnapKind::Branch) }
    fn rank(self) -> u8 { match self { SnapKind::Head => 3, SnapKind::Branch => 2, SnapKind::Interval => 1, SnapKind::End => 0 } }
}
/// a device snapshot slot of the prompt cache (allocated once at load). `toks` = the token prefix whose recurrent state it
/// holds (pos tokens); it is usable while the device KV holds that prefix, i.e. while toks is a prefix of `cur` (live)
struct DevSnap { pos: usize, valid: bool, conv: DevBuf, state: DevBuf, pend: Vec<u8>, used: u64, toks: Vec<i32>, kind: SnapKind }
/// Opt 10 anchor policy (--anchors, --anchor-*)
struct AnchorCfg { on: bool, head_min: usize, branch_min: usize, interval: usize, save_min: usize }
/// Opt 10 prompt-cache counters (GET /slots, /health "prompt_cache")
#[derive(Default)]
struct CacheStats {
    requests: u64, prompt_tokens: u64, cache_tokens: u64, prefill_tokens: u64,
    hit_end: u64, hit_anchor: u64, hit_host: u64, miss: u64, anchor_tokens: u64,
    taken: [u64; 4], host_saves: u64, host_restores: u64, evicted_live: u64,
    snap_ms: f64, save_ms: f64, restore_ms: f64,
    /// host-RAM entries dropped to make room (LRU)
    host_evicted: u64,
}
impl CacheStats {
    /// where the last prepare resumed from (/stats): the hit counter that moved between two readings
    fn src_since(&self, b: [u64; 4]) -> &'static str {
        let a = [self.hit_end, self.hit_anchor, self.hit_host, self.miss];
        ["end", "anchor", "host", "miss"].into_iter().zip(a.iter().zip(b)).find(|(_, (x, y))| **x > *y).map(|(n, _)| n).unwrap_or("")
    }
    fn hits(&self) -> [u64; 4] { [self.hit_end, self.hit_anchor, self.hit_host, self.miss] }
}
fn kind_name(k: Kind) -> &'static str { match k { Kind::Chat => "chat", Kind::Native => "completion", Kind::OaiText => "oai_text", _ => "admin" } }
struct HostEntry { toks: Vec<i32>, conv: Vec<u8>, state: Vec<u8>, pend: Vec<u8>, kv: Vec<u8>, used: u64 }
impl HostEntry { fn bytes(&self) -> usize { self.conv.len() + self.state.len() + self.pend.len() + self.kv.len() } }

struct Timing { prompt_n: usize, cache_n: usize, prompt_ms: f64, gen_n: usize, gen_ms: f64, draft_n: u64, draft_acc: u64 }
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
struct ReqError { code: u16, ty: &'static str, msg: String, extra: Value }
impl std::fmt::Display for ReqError { fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result { write!(f, "{}", self.msg) } }
impl std::error::Error for ReqError {}
fn bad(msg: impl Into<String>) -> anyhow::Error { anyhow::Error::new(ReqError { code: 400, ty: "invalid_request_error", msg: msg.into(), extra: json!({}) }) }

struct Engine<'a, 'g> {
    m: &'a Model<'g>, h: &'a Hip, tk: &'a Tokenizer, spec: Spec, gv: GVocab, trigger: i32, protect: chat::Protect,
    cur: Vec<i32>, snaps: Vec<DevSnap>, host: Vec<HostEntry>, host_budget: usize, clock: u64, eog: Vec<i32>,
    /// Opt 10: anchor snapshots (policy, <|im_start|> id, counters, device MB per snapshot)
    ac: AnchorCfg, im_start: Option<i32>, cs: CacheStats, snap_mb: f64,
    /// pinned host staging buffer for the host prompt cache copies (None with --cache-ram 0)
    stage: Option<(DevBuf, [crate::hip::Event; 2])>,
    vram_base: usize, vram_peak: usize, total: usize, sh: Arc<Shared>, log: bool,
    n_req: u64, n_fixups: u64, n_rollbacks: u64, n_cancel: u64, n_err: u64,
    /// Opt 6: adaptive draft vocabulary (None: full head or the static Opt 5 head)
    dv: Option<crate::adapt::Adapt>,
    /// profiler session: (file, stop after N requests, stop at this time, requests so far, started), directory for /profile files
    prof: Option<(String, usize, Option<Instant>, usize, Instant)>, prof_dir: String, cmd: Vec<String>,
    /// this request's numbers for /stats (host integers, set by generate)
    rec: stats::GenRec,
}

/// q4text: the text keeps the Qwen4 special-token delimiters as the parser's notation (toolparse::q4_push; chat only)
struct GenReq { prompt: Vec<i32>, samp: Sampling, max_new: usize, stops: Vec<String>, ignore_eos: bool, n_probs: usize, test_delay_ms: u64, learn: bool, q4text: bool }

/// what a chat request becomes before generation (model specific: Qwen3.6 = chat.rs + the lazy grammar, Qwen4 =
/// chat4.rs + the non-lazy upstream grammar, already prefilled)
struct ChatSetup { prompt: Vec<i32>, thinking: bool, info: Option<ToolsInfo>, grammar: Option<ToolGrammar>, q4_prefix: Option<String> }
impl ChatSetup {
    fn parse(&self, text: &str, partial: bool) -> Msg {
        match &self.q4_prefix {
            None => parse_msg(text, self.thinking, self.info.as_ref(), partial),
            Some(pre) => crate::toolparse::parse_fmt(&format!("{pre}{text}"), true, self.info.as_ref(), partial, &crate::toolparse::QWEN4).untext(),
        }
    }
}
/// the engine side of the request handlers (Qwen3.6: Engine, Qwen4: q4srv::Engine4)
trait Eng<'a> {
    fn tk(&self) -> &'a Tokenizer;
    fn sh(&self) -> &Arc<Shared>;
    fn count_cancel(&mut self);
    fn chat_setup(&mut self, b: &Value) -> Result<ChatSetup>;
    fn gen(&mut self, r: &GenReq, g: Option<ToolGrammar>, cancel: &AtomicBool, on_step: &mut dyn FnMut(Step) -> bool) -> Result<GenOut>;
}
impl<'a, 'g> Eng<'a> for Engine<'a, 'g> {
    fn tk(&self) -> &'a Tokenizer { self.tk }
    fn sh(&self) -> &Arc<Shared> { &self.sh }
    fn count_cancel(&mut self) { self.n_cancel += 1; }
    fn chat_setup(&mut self, b: &Value) -> Result<ChatSetup> {
        let gbnf = crate::grammar::request_gbnf(b).map_err(|x| bad(format!("{x:#}")))?;
        // tool text protection (as llama-server): special-token strings quoted in tool results / arguments stay text
        let marked = chat::render(&self.protect.body(b), true).map_err(|x| bad(format!("{x:#}")))?;
        let prompt = self.protect.encode(self.tk, &marked);
        let prompt_text = chat::unmark(&marked);
        let thinking = prompt_thinking(&prompt_text);
        let info = ToolsInfo::from_request(b);
        let mut grammar = match &gbnf { Some(g) => Some(ToolGrammar::new(g, self.trigger)?), None => None };
        // test hook (partial models never emit <tool_call>): grammar active from the first token
        if b.get("xtx_test_grammar_active").and_then(|v| v.as_bool()).unwrap_or(false) { if let Some(g) = grammar.as_mut() { g.awaiting = false; } }
        Ok(ChatSetup { prompt, thinking, info, grammar, q4_prefix: None })
    }
    fn gen(&mut self, r: &GenReq, g: Option<ToolGrammar>, cancel: &AtomicBool, on_step: &mut dyn FnMut(Step) -> bool) -> Result<GenOut> {
        self.generate(r, g, cancel, on_step)
    }
}
#[derive(Clone)]
struct TokProb { id: i32, lp: f32, top: Vec<(i32, f32)> }
struct GenOut { toks: Vec<i32>, text: String, finish: &'static str, stop_word: String, t: Timing, probs: Vec<TokProb> }
/// what the job callback sees after each step: text so far (stop-string hold back applied), new token probs
struct Step<'s> { text: &'s str, probs: &'s [TokProb], n_tokens: usize }

fn lcp(a: &[i32], b: &[i32]) -> usize { a.iter().zip(b).take_while(|(x, y)| x == y).count() }

/// log-softmax of a logits row: the token's log-probability and the top n
fn row_probs(row: &[f32], tok: i32, n: usize) -> TokProb {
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

/// device segments (ptr, bytes, output index) -> host vectors, through the pinned staging buffer when there is one
/// (pageable hipMemcpy d2h ran at ~1 GB/s): pieces of up to half the buffer, double-buffered (the DMA of piece i
/// overlaps the host copy-out of piece i-1)
pub(crate) fn d2h_segs(h: &Hip, stage: Option<&(DevBuf, [crate::hip::Event; 2])>, segs: &[(*mut c_void, usize, usize)], outs: &mut [&mut Vec<u8>]) -> Result<()> {
    let Some((st, ev)) = stage else {
        for &(dp, len, k) in segs { let v = &mut *outs[k]; let o = v.len(); v.resize(o + len, 0); h.d2h_ptr(&mut v[o..], dp)?; }
        return Ok(());
    };
    let half = st.bytes / 2;
    let pieces: Vec<(*mut c_void, usize, usize)> = segs.iter().flat_map(|&(dp, len, k)| (0..len).step_by(half)
        .map(move |o| (unsafe { (dp as *mut u8).add(o) } as *mut c_void, (len - o).min(half), k))).collect();
    let hb = |i: usize| unsafe { (st.ptr as *mut u8).add((i % 2) * half) };
    for i in 0..=pieces.len() {
        if i < pieces.len() { h.d2h_async(hb(i) as *mut c_void, pieces[i].0, pieces[i].1)?; h.record(&ev[i % 2])?; }
        if i > 0 {
            let (_, n, k) = pieces[i - 1];
            h.event_sync(&ev[(i - 1) % 2])?;
            outs[k].extend_from_slice(unsafe { std::slice::from_raw_parts(hb(i - 1), n) });
        }
    }
    Ok(())
}
pub(crate) fn h2d_staged(h: &Hip, stage: Option<&(DevBuf, [crate::hip::Event; 2])>, dp: *mut c_void, src: &[u8]) -> Result<()> {
    let Some((st, _)) = stage else { return h.h2d_ptr(dp, src); };
    for (k, c) in src.chunks(st.bytes).enumerate() {
        let buf = unsafe { std::slice::from_raw_parts_mut(st.ptr as *mut u8, c.len()) };
        buf.copy_from_slice(c);
        h.h2d_ptr(unsafe { (dp as *mut u8).add(k * st.bytes) } as *mut c_void, buf)?;
    }
    Ok(())
}

impl<'a, 'g> Engine<'a, 'g> {
    fn d2h_segments(&self, segs: &[(*mut c_void, usize, usize)], outs: &mut [&mut Vec<u8>]) -> Result<()> { d2h_segs(self.h, self.stage.as_ref(), segs, outs) }
    fn h2d_staged(&self, dp: *mut c_void, src: &[u8]) -> Result<()> { h2d_staged(self.h, self.stage.as_ref(), dp, src) }
    fn kv_copy(&self, pos: usize, host: Option<&mut Vec<u8>>, src: Option<&[u8]>) -> Result<()> {
        // KV of positions [0, pos) of every KV layer and kv head (format-dependent regions, Model::kv_regions)
        let mut off = 0;
        let mut hv = host;
        for (dp, len) in self.m.kv_regions(pos) {
            if let Some(v) = hv.as_deref_mut() { self.d2h_segments(&[(dp, len, 0)], &mut [v])?; }
            if let Some(s) = src { self.h2d_staged(dp, &s[off..off + len])?; off += len; }
        }
        Ok(())
    }
    fn host_bytes(&self) -> usize { self.host.iter().map(|e| e.bytes()).sum() }
    fn save_to_host(&mut self) -> Result<()> {
        // the longest valid device snapshot of the current sequence
        let Some(si) = (0..self.snaps.len()).filter(|&i| self.live(i)).max_by_key(|&i| self.snaps[i].pos) else { return Ok(()) };
        let pos = self.snaps[si].pos;
        if std::env::var("XTX_DEBUG_CACHE").is_ok() { println!("save_to_host: snapshot pos {pos}, cur {}, host entries {}", self.cur.len(), self.host.len()); }
        if pos < 512 || pos > self.cur.len() || self.host.iter().any(|e| e.toks.len() == pos && e.toks[..] == self.cur[..pos]) { return Ok(()); }
        let need = self.m.kv_regions(pos).iter().map(|r| r.1).sum::<usize>() + self.snaps[si].state.bytes + self.snaps[si].conv.bytes + 8192;
        if need > self.host_budget { if self.log { println!("prompt cache: {pos} tokens need {} MB > --cache-ram", need >> 20); } return Ok(()); }
        while self.host_bytes() + need > self.host_budget {
            let i = (0..self.host.len()).min_by_key(|&i| self.host[i].used).unwrap();
            self.host.remove(i);
            self.cs.host_evicted += 1;
        }
        let t0 = Instant::now();
        self.h.sync()?;
        // one pipelined pass over the KV regions [0, pos), the snapshot's conv ring and state
        let s = &self.snaps[si];
        let mut segs: Vec<(*mut c_void, usize, usize)> = self.m.kv_regions(pos).into_iter().map(|(dp, len)| (dp, len, 0)).collect();
        segs.push((s.conv.ptr, s.conv.bytes, 1)); segs.push((s.state.ptr, s.state.bytes, 2));
        let (mut kv, mut conv, mut state) = (Vec::with_capacity(need), Vec::with_capacity(s.conv.bytes), Vec::with_capacity(s.state.bytes));
        self.d2h_segments(&segs, &mut [&mut kv, &mut conv, &mut state])?;
        self.clock += 1;
        self.host.push(HostEntry { toks: self.cur[..pos].to_vec(), conv, state, pend: s.pend.clone(), kv, used: self.clock });
        self.cs.host_saves += 1; self.cs.save_ms += t0.elapsed().as_secs_f64() * 1e3;
        if self.log { println!("prompt cache: saved {pos} tokens to host RAM ({} MB; {} entries, {} MB of {} MB)", need >> 20, self.host.len(), self.host_bytes() >> 20, self.host_budget >> 20); }
        Ok(())
    }
    /// a snapshot is live while the device KV holds its token prefix (its toks are a prefix of `cur`)
    fn live(&self, i: usize) -> bool { let s = &self.snaps[i]; s.valid && s.pos <= self.cur.len() && s.toks[..] == self.cur[..s.pos] }
    /// the pool slot to overwrite (Opt 10 eviction order): never used, dead (the device left its prefix; dead Head/Branch
    /// anchors after dead End snapshots: a host restore of a sequence through them revives them), Interval anchors
    /// and End snapshots that a longer live snapshot extends (oldest first), Head/Branch anchors beyond half of the pool
    /// (LRU; every request whose prompt passes through an anchor refreshes it), then the rest by LRU
    fn snap_slot(&self) -> usize {
        let n = self.snaps.len();
        let live: Vec<bool> = (0..n).map(|i| self.live(i)).collect();
        let n_anchor = (0..n).filter(|&i| live[i] && self.snaps[i].kind.anchor()).count();
        let top = (0..n).filter(|&i| live[i]).map(|i| self.snaps[i].pos).max().unwrap_or(0);
        let tier = |i: usize| -> u8 {
            let s = &self.snaps[i];
            if !s.valid { return 0; }
            if !live[i] { return if s.kind.anchor() { 2 } else { 1 }; }
            let dom = s.pos < top;
            match s.kind {
                SnapKind::Interval => if dom { 3 } else { 6 },
                SnapKind::End => if dom { 4 } else { 6 },
                _ => if n_anchor > (n / 2).max(1) { 5 } else { 7 },
            }
        };
        (0..n).min_by_key(|&i| (tier(i), self.snaps[i].used, self.snaps[i].pos)).unwrap()
    }
    /// snapshot the recurrent state after `cur` (= the first `pos` prompt tokens, all prefilled)
    fn take_snapshot(&mut self, pos: usize, kind: SnapKind) -> Result<()> {
        if self.snaps.is_empty() { return Ok(()); }
        debug_assert_eq!(self.cur.len(), pos);
        self.clock += 1;
        if let Some(i) = (0..self.snaps.len()).find(|&i| self.snaps[i].pos == pos && self.live(i)) {
            if kind.rank() > self.snaps[i].kind.rank() { self.snaps[i].kind = kind; }
            self.snaps[i].used = self.clock;
            return Ok(());
        }
        let t0 = Instant::now();
        let pend = if self.m.has_mtp() { self.m.read_pend(self.h)? } else { vec![] };
        let i = self.snap_slot();
        if self.live(i) { self.cs.evicted_live += 1; }
        self.m.snapshot_into(self.h, &self.snaps[i].conv, &self.snaps[i].state)?;
        let toks = self.cur[..pos].to_vec();
        let s = &mut self.snaps[i];
        s.pos = pos; s.pend = pend; s.used = self.clock; s.valid = true; s.toks = toks; s.kind = kind;
        if kind != SnapKind::End { self.cs.taken[kind.rank() as usize] += 1; }
        self.cs.snap_ms += t0.elapsed().as_secs_f64() * 1e3;
        if std::env::var("XTX_DEBUG_CACHE").is_ok() { println!("snapshot: {} at {pos} into slot {i}", kind.name()); }
        Ok(())
    }
    /// Opt 10: where the prefill of prompt[reused..p-1] stops for an anchor snapshot (sorted, distinct, inside the range):
    /// the 2nd <|im_start|> (end of the system/tools message), the divergence point from the previous sequence (l0), and
    /// every --anchor-interval tokens (absolute positions)
    fn anchor_cuts(&self, prompt: &[i32], reused: usize, l0: usize) -> Vec<(usize, SnapKind)> {
        let end = prompt.len() - 1;
        let mut v: Vec<(usize, SnapKind)> = vec![];
        if !self.ac.on || self.snaps.len() < 2 { return v; }
        if let Some(im) = self.im_start {
            if let Some(hp) = prompt.iter().enumerate().filter(|(_, &t)| t == im).map(|(i, _)| i).nth(1) {
                if hp >= self.ac.head_min && hp > reused && hp < end { v.push((hp, SnapKind::Head)); }
            }
        }
        if l0 >= reused + self.ac.branch_min.max(1) && l0 < end { v.push((l0, SnapKind::Branch)); }
        if self.ac.interval > 0 {
            let mut k = (reused / self.ac.interval + 1) * self.ac.interval;
            while k < end { v.push((k, SnapKind::Interval)); k += self.ac.interval; }
        }
        v.sort_by_key(|&(pos, k)| (pos, std::cmp::Reverse(k.rank())));
        v.dedup_by_key(|x| x.0);
        v
    }
    fn cache_info(&self) -> Value {
        let c = &self.cs;
        let pool: Vec<Value> = (0..self.snaps.len()).filter(|&i| self.snaps[i].valid)
            .map(|i| json!({"pos": self.snaps[i].pos, "kind": self.snaps[i].kind.name(), "live": self.live(i)})).collect();
        json!({"anchors": self.ac.on, "anchor_head_min": self.ac.head_min, "anchor_branch_min": self.ac.branch_min, "anchor_interval": self.ac.interval,
            "anchor_save_min": self.ac.save_min, "snapshots": self.snaps.len(), "snapshot_mb": (self.snap_mb * 10.0).round() / 10.0,
            "requests": c.requests, "prompt_tokens": c.prompt_tokens, "cache_tokens": c.cache_tokens, "prefill_tokens": c.prefill_tokens,
            "reuse_rate": if c.prompt_tokens > 0 { c.cache_tokens as f64 / c.prompt_tokens as f64 } else { 0.0 },
            "hits": {"end": c.hit_end, "anchor": c.hit_anchor, "host": c.hit_host, "miss": c.miss}, "anchor_hit_tokens": c.anchor_tokens,
            "anchors_taken": {"head": c.taken[3], "branch": c.taken[2], "interval": c.taken[1]},
            "host_saves": c.host_saves, "host_restores": c.host_restores, "host_entries": self.host.len(), "host_mb": self.host_bytes() >> 20,
            "evicted_live": c.evicted_live, "snapshot_ms": (c.snap_ms * 10.0).round() / 10.0, "host_save_ms": c.save_ms.round(), "host_restore_ms": c.restore_ms.round(),
            "pool": pool})
    }
    fn invalidate(&mut self) { for s in self.snaps.iter_mut() { s.valid = false; } }
    /// forget the device sequence (after an error: the next request starts from a clean state)
    fn reset_all(&mut self) -> Result<()> { self.invalidate(); self.cur.clear(); self.m.reset(self.h) }

    /// bring the device to a state that holds a prefix of `prompt` (< prompt.len()); returns (the reused length, the
    /// common prefix with the previous device sequence)
    fn prepare(&mut self, prompt: &[i32]) -> Result<(usize, usize)> {
        let p = prompt.len();
        let l = lcp(prompt, &self.cur).min(p - 1);
        self.clock += 1;
        // every live snapshot on the prompt's path counts as used (LRU: a shared head anchor stays warm)
        for i in 0..self.snaps.len() { if self.snaps[i].pos <= l && self.live(i) { self.snaps[i].used = self.clock; } }
        let dev = (0..self.snaps.len()).filter(|&i| self.snaps[i].pos > 0 && self.snaps[i].pos <= l && self.live(i)).max_by_key(|&i| self.snaps[i].pos)
            .map(|i| (i, self.snaps[i].pos));
        let dpos = dev.map(|d| d.1).unwrap_or(0);
        // Opt 10: the device is about to leave its sequence well before its end: keep that sequence in host RAM (KV +
        // state of its longest live snapshot) so that a return to it (parent agent after a sub-agent, other branch) is a
        // restore instead of a re-prefill
        if self.ac.on {
            let tip = (0..self.snaps.len()).filter(|&i| self.live(i)).map(|i| self.snaps[i].pos).max().unwrap_or(0);
            if tip > l && tip - l >= self.ac.save_min { self.save_to_host()?; }
        }
        // (after the save: it may evict host entries, so indices are taken only now)
        let hostc = self.host.iter().enumerate().filter(|(_, e)| e.toks.len() < p && prompt[..e.toks.len()] == e.toks[..]).max_by_key(|(_, e)| e.toks.len())
            .map(|(_, e)| e.toks.len());
        if let Some(hpos) = hostc.filter(|&hp| hp > dpos + 256) {
            if !self.snaps.is_empty() {
                self.save_to_host()?;
                let t0 = Instant::now();
                // the entry may have been evicted by that save (LRU): then fall through to the device / miss path
                if let Some(hi) = self.host.iter().position(|e| e.toks.len() == hpos && prompt[..hpos] == e.toks[..]) {
                self.m.reset(self.h)?;
                // the device KV [0, hpos) becomes the entry's; snapshots whose prefix it holds stay live
                self.cur = prompt[..hpos].to_vec();
                // stage the recurrent state through a pool slot (no allocation), which then is a valid snapshot at hpos
                let si = self.snap_slot();
                {
                    let e = &self.host[hi];
                    self.h2d_staged(self.snaps[si].conv.ptr, &e.conv)?; self.h2d_staged(self.snaps[si].state.ptr, &e.state)?;
                    self.m.restore_from(self.h, &self.snaps[si].conv, &self.snaps[si].state)?;
                    self.m.set_pos(self.h, hpos)?;
                    if self.m.has_mtp() { self.m.write_pend(self.h, &e.pend)?; }
                }
                let kv = std::mem::take(&mut self.host[hi].kv);
                self.kv_copy(hpos, None, Some(&kv))?;
                self.clock += 1;
                self.host[hi].kv = kv; self.host[hi].used = self.clock;
                let pend = self.host[hi].pend.clone();
                let toks = self.cur.clone();
                let s = &mut self.snaps[si];
                s.pos = hpos; s.pend = pend; s.used = self.clock; s.valid = true; s.toks = toks; s.kind = SnapKind::End;
                self.cs.hit_host += 1; self.cs.host_restores += 1; self.cs.restore_ms += t0.elapsed().as_secs_f64() * 1e3;
                if self.log { println!("prompt cache: restored {hpos} tokens from host RAM"); }
                return Ok((hpos, l));
                }
            }
        }
        if let Some((i, pos)) = dev {
            let s = &self.snaps[i];
            self.m.restore_from(self.h, &s.conv, &s.state)?;
            self.m.set_pos(self.h, pos)?;
            if self.m.has_mtp() { self.m.write_pend(self.h, &s.pend.clone())?; }
            self.clock += 1;
            self.snaps[i].used = self.clock;
            if self.snaps[i].kind == SnapKind::End { self.cs.hit_end += 1; } else { self.cs.hit_anchor += 1; self.cs.anchor_tokens += pos as u64; }
            if self.log && self.snaps[i].kind != SnapKind::End { println!("prompt cache: resumed at a {} anchor, {pos} tokens (common prefix {l})", self.snaps[i].kind.name()); }
            // KV past pos is overwritten by this prompt: snapshots beyond it stop being live when `cur` changes
            self.cur.truncate(pos);
            return Ok((pos, l));
        }
        if l < 512 { self.save_to_host()?; }
        self.m.reset(self.h)?;
        // (Opt 10: snapshots stay in the pool keyed by their prefix: a later host restore can make them live again)
        if !self.ac.on { self.invalidate(); }
        self.cur.clear();
        self.cs.miss += 1;
        Ok((0, l))
    }

    /// correct a token the grammar rejects: resample the row with the grammar mask (device); returns the new token
    fn grammar_resample(&mut self, g: &ToolGrammar, row: Option<usize>, pos: usize) -> Result<i32> {
        let bits = g.mask(&self.gv);
        if !bits.iter().any(|&b| b != 0) { bail!("tool-call grammar allows no token"); }
        let t = self.m.masked_sample(self.h, self.m.logits_row(row), &bits, pos as i32)?;
        self.n_fixups += 1;
        Ok(t)
    }

    fn generate(&mut self, r: &GenReq, mut grammar: Option<ToolGrammar>, cancel: &AtomicBool, on_step: &mut dyn FnMut(Step) -> bool) -> Result<GenOut> {
        let (m, h) = (self.m, self.h);
        let p = r.prompt.len();
        if p == 0 { return Err(bad("empty prompt")); }
        if p >= m.ctx {
            return Err(anyhow::Error::new(ReqError { code: 400, ty: "exceed_context_size_error",
                msg: format!("request ({p} tokens) exceeds the available context size ({} tokens), try increasing it", m.ctx),
                extra: json!({"n_prompt_tokens": p, "n_ctx": m.ctx}) }));
        }
        if let Some(&bad_id) = r.prompt.iter().find(|&&t| t < 0 || t as usize >= self.tk.n_vocab()) { return Err(bad(format!("invalid token id {bad_id} in prompt"))); }
        let t0 = Instant::now();
        self.rec = stats::GenRec::default();
        let (reused, l0) = self.prepare(&r.prompt)?;
        self.cs.requests += 1; self.cs.prompt_tokens += p as u64; self.cs.cache_tokens += reused as u64; self.cs.prefill_tokens += (p - reused) as u64;
        // prefill up to the last prompt token in pieces (cancellable), snapshot there (prefix reuse), then the last token;
        // Opt 10: the prefill also stops at the anchor positions for a snapshot (prefill results do not depend on the split)
        if reused < p - 1 {
            let cuts = self.anchor_cuts(&r.prompt, reused, l0);
            let mut at = reused;
            for (c, kind) in cuts.into_iter().chain([(p - 1, SnapKind::End)]) {
                for piece in r.prompt[at..c].chunks(4 * m.ub.max(1)) {
                    if cancel.load(Ordering::SeqCst) { return Ok(self.cancelled(p, reused)); }
                    m.prefill(h, piece, None)?;
                }
                self.cur.extend_from_slice(&r.prompt[at..c]);
                at = c;
                self.take_snapshot(c, kind)?;
            }
        }
        m.prefill(h, &r.prompt[p - 1..], None)?;
        self.cur.push(r.prompt[p - 1]);
        m.set_sampling(h, &r.samp)?;
        let mut first = m.spec_start(h, &r.prompt)?;
        let mut probs: Vec<TokProb> = vec![];
        if r.n_probs > 0 { probs.push(row_probs(&m.read_row(h, None)?, first, r.n_probs)); }
        if let Some(g) = grammar.as_mut() {
            if !g.allows(&self.gv, first) {
                first = self.grammar_resample(g, None, p)?;
                m.set_pending(h, first)?;
                if let Some(pr) = probs.last_mut() { pr.id = first; }
            }
            g.accept(&self.gv, first)?;
        }
        let prompt_ms = t0.elapsed().as_secs_f64() * 1e3;
        m.reset_stats(h)?;
        let t1 = Instant::now();
        let stops: Vec<i32> = if r.ignore_eos { vec![] } else { self.eog.clone() };
        let mut out: Vec<i32> = vec![];
        let mut all: Vec<i32> = vec![first];
        let mut bytes: Vec<u8> = vec![];
        let mut finish = "length";
        let mut stop_word = String::new();
        let mut pending = vec![first];
        let mut pos = p;
        let mut stop_cut: Option<usize> = None;
        // incremental text (prefix-stable lossy UTF-8 decode of the token bytes, see Utf8Inc) and stop-string search over
        // the tail that can hold a new match only (a match found earlier would have stopped generation)
        let mut dec = Utf8Inc::default();
        let mut n_probs_sent = 0usize;
        self.spec.pol.reset();
        self.spec.pol.reset_stats();
        let mut t_round_end: Option<Instant> = None;
        'outer: loop {
            for &t in &pending {
                if stops.contains(&t) { finish = "stop"; break 'outer; }
                out.push(t);
                bytes.extend(self.tk.token_bytes(t));
                if out.len() >= r.max_new { break; }
            }
            let old_len = dec.text.len();
            dec.feed(&bytes);
            let text_now = dec.text.as_str();
            if let Some((cut, w)) = first_stop(text_now, old_len, &r.stops) {
                stop_cut = Some(cut); stop_word = w.clone(); finish = "stop"; break;
            }
            if out.len() >= r.max_new { break; }
            // only EOG can follow a complete tool-call grammar: stop here (llama.cpp samples the EOG token next)
            if grammar.as_ref().map(|g| !g.awaiting && g.g.finished()).unwrap_or(false) { finish = "stop"; break; }
            // hold back text that may become a stop string (streaming)
            let hold = r.stops.iter().map(|s| partial_stop(text_now, s)).max().unwrap_or(0);
            if !on_step(Step { text: &text_now[..text_now.len() - hold], probs: &probs[n_probs_sent..], n_tokens: out.len() }) || cancel.load(Ordering::SeqCst) {
                finish = "cancelled"; break;
            }
            n_probs_sent = probs.len();
            if pos >= m.ctx { break; }
            if r.test_delay_ms > 0 { std::thread::sleep(Duration::from_millis(r.test_delay_ms)); }
            let nd = self.spec.next_nd(pos, m.ctx).unwrap_or(0);
            if crate::prof::on() { if let Some(t) = t_round_end { crate::prof::host_ms("serve: host between rounds (stop / text / grammar / probs)", t.elapsed().as_secs_f64() * 1e3); } }
            let (na, mut em) = self.spec.round(m, h, nd)?;
            self.spec.pol.observe(nd, na);
            if nd > 0 { self.rec.sp.round(false, nd, na); }
            let rows: Vec<Vec<f32>> = if r.n_probs > 0 { (0..=na).map(|k| m.read_row(h, Some(k))).collect::<Result<_>>()? } else { vec![] };
            let mut keep = na;
            if let Some(g) = grammar.as_mut() {
                for k in 0..em.len() {
                    if g.allows(&self.gv, em[k]) {
                        g.accept(&self.gv, em[k])?;
                        // a complete call ends generation (only EOG may follow, llama.cpp samples it next): the rest of the
                        // round is dropped like rejected drafts (no resampling, so MTP stops exactly where MTP 0 stops)
                        if !g.awaiting && g.g.finished() && k + 1 < em.len() {
                            if k < na { m.spec_fixup(h, nd, na, k, em[k])?; }
                            em.truncate(k + 1); keep = k;
                            break;
                        }
                        continue;
                    }
                    let t = self.grammar_resample(g, Some(k), pos + k)?;
                    if k < na { self.n_rollbacks += 1; }
                    m.spec_fixup(h, nd, na, k, t)?;
                    em[k] = t; em.truncate(k + 1); keep = k;
                    g.accept(&self.gv, t)?;
                    break;
                }
            }
            if r.n_probs > 0 { for (k, &t) in em.iter().enumerate() { probs.push(row_probs(&rows[k], t, r.n_probs)); } }
            if crate::prof::on() { t_round_end = Some(Instant::now()); }
            pos += keep + 1;
            all.extend_from_slice(&em);
            pending = em;
        }
        h.sync()?;
        let gen_ms = t1.elapsed().as_secs_f64() * 1e3;
        // tokens committed to the KV / state: everything but the last emitted one
        self.cur.extend_from_slice(&all[..all.len() - 1]);
        let (dr, ac) = m.spec_stats(h)?;
        // Opt 6: count the emitted ids and the new prompt tokens (host side, ids already here; nothing is stored but counts)
        if let Some(dv) = self.dv.as_mut() { dv.observe_prompt(&r.prompt[reused..], r.learn); dv.observe_gen(&all, r.learn); }
        let used = self.total - h.mem_info()?.0;
        self.vram_peak = self.vram_peak.max(used);
        let mut text = String::from_utf8_lossy(&bytes).into_owned();
        if let Some(c) = stop_cut { text.truncate(c); }
        probs.truncate(out.len());
        if crate::prof::on() {
            crate::prof::push_note("serve_requests", json!({"prompt_n": p - reused, "cache_n": reused, "prompt_ms": prompt_ms, "gen_n": out.len(), "gen_ms": gen_ms,
                "draft_n": dr, "draft_acc": ac, "finish": finish}));
        }
        if self.log { println!("request: prompt {p} tokens (reused {reused}), generated {} tokens, finish {finish}, drafted {dr} accepted {ac}{}, grammar {}",
                               out.len(), if self.spec.pol.on() { format!(", rounds per nd {}", self.spec.pol.hist_str()) } else { String::new() }, match &grammar { None => "off", Some(g) if g.awaiting => "not triggered", _ => "active" }); }
        let t = Timing { prompt_n: p - reused, cache_n: reused, prompt_ms, gen_n: out.len(), gen_ms, draft_n: dr, draft_acc: ac };
        self.rec.fin(p, &t, finish);
        Ok(GenOut { toks: out.clone(), text, finish, stop_word, probs, t })
    }
    /// profiler control (engine thread): start a session (file under prof_dir, stop after `requests` requests or `seconds`)
    fn prof_start(&mut self, file: &str, requests: usize, seconds: f64) -> Result<String> {
        if self.prof.is_some() { bail!("a profiler session is already running"); }
        if file.is_empty() || file.contains('/') || file.contains("..") || !file.ends_with(".json") { bail!("file: a plain NAME.json (written under {})", self.prof_dir); }
        let path = format!("{}/{file}", self.prof_dir.trim_end_matches('/'));
        crate::prof::init(self.h, &path, &self.cmd)?;
        crate::prof::note("serve", json!({"requests_limit": requests, "seconds_limit": seconds,
            "reference": "no unprofiled reference for the same requests: compare with an unprofiled replay; expected stamp overhead per segment = launches x d0 (segments[].expected_stamp_overhead_ms)"}));
        crate::prof::enable(true);
        crate::prof::gap_label("serve");
        let until = if seconds > 0.0 { Some(Instant::now() + Duration::from_secs_f64(seconds)) } else { None };
        self.prof = Some((path.clone(), requests, until, 0, Instant::now()));
        self.prof_status();
        Ok(path)
    }
    fn prof_stop(&mut self) -> Result<String> {
        let Some((path, ..)) = self.prof.take() else { bail!("no profiler session running") };
        crate::prof::finish(self.h)?;
        self.prof_status();
        *self.sh.prof.lock().unwrap() = json!({"running": false, "last_file": path});
        Ok(path)
    }
    fn prof_status(&self) {
        let v = match &self.prof {
            Some((f, n, until, done, t0)) => json!({"running": true, "file": f, "requests_limit": n, "requests_done": done, "elapsed_s": t0.elapsed().as_secs_f64(),
                                                     "seconds_left": until.map(|u| u.saturating_duration_since(Instant::now()).as_secs_f64())}),
            None => json!({"running": false}),
        };
        *self.sh.prof.lock().unwrap() = v;
    }
    /// after a request / on idle: count it, harvest, stop when the request count or the time window is reached
    fn prof_tick(&mut self, request_done: bool) {
        let Some(p) = self.prof.as_mut() else { return };
        if request_done { p.3 += 1; let _ = crate::prof::harvest(self.h); }
        let done = (p.1 > 0 && p.3 >= p.1) || p.2.map(|u| Instant::now() >= u).unwrap_or(false);
        if done { match self.prof_stop() { Ok(f) => println!("profiler: written {f}"), Err(e) => println!("profiler: stop failed: {e:#}") } } else { self.prof_status(); }
    }
    fn prof_admin(&mut self, b: &Value) -> (u16, String) {
        let r = match b.get("action").and_then(|v| v.as_str()).unwrap_or("status") {
            "start" => self.prof_start(b.get("file").and_then(|v| v.as_str()).unwrap_or(""), b.get("requests").and_then(|v| v.as_u64()).unwrap_or(0) as usize,
                                       b.get("seconds").and_then(|v| v.as_f64()).unwrap_or(0.0)).map(|f| json!({"started": f})),
            "stop" => self.prof_stop().map(|f| json!({"written": f})),
            "status" => Ok(self.sh.prof.lock().unwrap().clone()),
            x => Err(anyhow::anyhow!("action {x}: start | stop | status")),
        };
        match r { Ok(v) => (200, v.to_string()), Err(e) => (400, err_of(400, &format!("{e:#}"))) }
    }
    /// Opt 6: re-rank and re-gather the compact draft head (between requests); returns the stall in ms
    fn dv_rebuild(&mut self, why: &str) -> Result<f64> {
        let Some(dv) = self.dv.as_mut() else { return Ok(0.0) };
        let t0 = Instant::now();
        let set = dv.rank_top();
        let rank_ms = t0.elapsed().as_secs_f64() * 1e3;
        self.m.regather_draft(self.h, &set)?;
        let ms = t0.elapsed().as_secs_f64() * 1e3;
        dv.install(set, ms, rank_ms);
        dv.rebuilds += 1;
        if self.log { println!("draft vocab: rebuild #{} ({why}) in {ms:.2} ms (ranking {rank_ms:.2} ms)", dv.rebuilds); }
        Ok(ms)
    }
    /// between requests: rebuild / save when due, publish the aggregates
    fn dv_maintain(&mut self) {
        let Some(dv) = self.dv.as_mut() else { return };
        if dv.want_rebuild() { if let Err(e) = self.dv_rebuild("interval") { println!("draft vocab: rebuild failed: {e:#}"); } }
        let dv = self.dv.as_mut().unwrap();
        if dv.want_save() { if let Err(e) = dv.save() { println!("draft vocab: state not saved: {e:#}"); } }
        *self.sh.dv.lock().unwrap() = dv.info();
    }
    fn dv_admin(&mut self, kind: Kind, b: &Value) -> (u16, String) {
        if self.dv.is_none() { return (400, err_of(400, "the adaptive draft vocabulary is off (--draft-vocab N with --draft-adaptive on)")); }
        let r = (|| -> Result<()> {
            if kind == Kind::DvReload {
                let f = b.get("file").and_then(|v| v.as_str()).ok_or_else(|| bad("\"file\" (ranked u32 id list) is required"))?;
                let ids = crate::dvocab::load_ids(f).map_err(|e| bad(format!("{e:#}")))?;
                self.dv.as_mut().unwrap().set_seed(Some((&ids, f.to_string())));
                self.dv_rebuild("reload")?;
            } else {
                self.dv.as_mut().unwrap().reset_counts();
                self.dv_rebuild("reset")?;
            }
            Ok(())
        })();
        let info = self.dv.as_ref().unwrap().info();
        *self.sh.dv.lock().unwrap() = info.clone();
        match r {
            Ok(()) => (200, info.to_string()),
            Err(e) => match e.downcast_ref::<ReqError>() { Some(re) => (re.code, err_of(re.code, &re.msg)), None => (500, err_of(500, &format!("{e:#}"))) },
        }
    }
    fn cancelled(&mut self, p: usize, reused: usize) -> GenOut {
        // the prompt was only partly prefilled: `cur` holds the completed segments (the KV of [0, cur.len()) is intact and
        // every request restores a snapshot before it runs, so the half-run live state is never used)
        if !self.ac.on { self.invalidate(); self.cur.clear(); }
        let t = Timing { prompt_n: p - reused, cache_n: reused, prompt_ms: 0.0, gen_n: 0, gen_ms: 0.0, draft_n: 0, draft_acc: 0 };
        self.rec.fin(p, &t, "cancelled");
        GenOut { toks: vec![], text: String::new(), finish: "cancelled", stop_word: String::new(), probs: vec![], t }
    }
}

/// length of the longest suffix of text that is a proper prefix of the stop string
fn partial_stop(text: &str, stop: &str) -> usize {
    let (t, s) = (text.as_bytes(), stop.as_bytes());
    for l in (1..s.len().min(t.len() + 1)).rev() { if t[t.len() - l..] == s[..l] && text.is_char_boundary(text.len() - l) { return l; } }
    0
}

/// earliest stop string in `text` that ends after byte `old_len` (text[..old_len] was searched before and held none);
/// equals the earliest match in the whole text under that condition
fn first_stop<'s>(text: &str, old_len: usize, stops: &'s [String]) -> Option<(usize, &'s String)> {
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
struct Utf8Inc { text: String, done: usize }
impl Utf8Inc {
    fn feed(&mut self, bytes: &[u8]) {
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

/// thinking: the prompt ends inside an open <think> block of the assistant turn
fn prompt_thinking(prompt: &str) -> bool {
    let tail = prompt.rsplit("<|im_start|>assistant\n").next().unwrap_or("");
    prompt.contains("<|im_start|>assistant\n") && tail.contains("<think>") && !tail.contains("</think>")
}

fn chat_job<'a>(e: &mut dyn Eng<'a>, b: &Value, tx: &Sender<Out>, cancel: &AtomicBool) -> Result<()> {
    let stream = b.get("stream").and_then(|v| v.as_bool()).unwrap_or(false);
    if !b.get("messages").map(|m| m.is_array()).unwrap_or(false) { return Err(bad("'messages' is required")); }
    if let Some(t) = b.get("tools") { if !t.is_array() && !t.is_null() { return Err(bad("Expected 'tools' to be an array")); } }
    let mut cs = e.chat_setup(b)?;
    let grammar = cs.grammar.take();
    let max_new = max_new_of(b, &["max_completion_tokens", "max_tokens", "n_predict"]);
    let n_probs = n_probs_of(b, true)?;
    let req = GenReq { prompt: std::mem::take(&mut cs.prompt), samp: sampling_of(b, &e.sh().defaults)?, max_new, stops: stops_of(b), ignore_eos: b.get("ignore_eos").and_then(|v| v.as_bool()).unwrap_or(false), n_probs, test_delay_ms: test_delay(b), learn: learn_of(b),
                       q4text: cs.q4_prefix.is_some() };
    let id = format!("chatcmpl-{}", rand_id(32));
    let model = e.sh().model_name.clone();
    let created = now_s();
    let include_usage = b.pointer("/stream_options/include_usage").and_then(|v| v.as_bool()).unwrap_or(false);
    let chunk = |delta: Value, finish: Value| json!({"choices": [{"finish_reason": finish, "index": 0, "delta": delta}], "created": created, "id": id,
        "model": model, "system_fingerprint": "xtx", "object": "chat.completion.chunk"});
    let mut prev = Msg::default();
    let mut ids: Vec<String> = vec![];
    let mut first = true;
    let tk = e.tk();
    let res = e.gen(&req, grammar, cancel, &mut |s| {
        if !stream { return true; }
        let mut sent = true;
        let msg = cs.parse(s.text, true);
        let mut ds = diffs(&prev, &msg, &mut ids);
        if first && s.n_tokens > 0 { ds.insert(0, json!({"role": "assistant", "content": null})); first = false; }
        let n = ds.len();
        for (k, d) in ds.into_iter().enumerate() {
            let mut c = chunk(d, Value::Null);
            if k + 1 == n && !s.probs.is_empty() { c["choices"][0]["logprobs"] = json!({"content": probs_json(tk, s.probs)}); }
            sent &= tx.send(Out::Chunk(c.to_string())).is_ok();
        }
        prev = msg;
        sent
    })?;
    if res.finish == "cancelled" { e.count_cancel(); return Ok(()); }
    let fin = cs.parse(&res.text, false);
    let msg = if fin.failed && stream { let mut l = cs.parse(&res.text, true); l.failed = true; l } else { fin };
    let finish = if res.finish == "length" { "length" } else if !msg.calls.is_empty() { "tool_calls" } else { "stop" };
    while ids.len() < msg.calls.len() { ids.push(rand_id(32)); }
    let usage = json!({"completion_tokens": res.toks.len(), "prompt_tokens": req.prompt.len(), "total_tokens": res.toks.len() + req.prompt.len(),
                       "prompt_tokens_details": {"cached_tokens": res.t.cache_n}});
    if stream {
        if first { tx.send(Out::Chunk(chunk(json!({"role": "assistant", "content": null}), Value::Null).to_string())).ok(); }
        for d in diffs(&prev, &msg, &mut ids) { tx.send(Out::Chunk(chunk(d, Value::Null).to_string())).ok(); }
        let mut last = chunk(json!({}), json!(finish));
        if include_usage {
            tx.send(Out::Chunk(last.to_string())).ok();
            last = json!({"choices": [], "created": created, "id": id, "model": model, "system_fingerprint": "xtx", "object": "chat.completion.chunk", "usage": usage});
        }
        last["timings"] = res.t.json();
        tx.send(Out::Chunk(last.to_string())).ok();
        tx.send(Out::Done(200, String::new())).ok();
    } else {
        let mut m = json!({"role": "assistant", "content": msg.content});
        if !msg.reasoning.is_empty() { m["reasoning_content"] = json!(msg.reasoning); }
        if !msg.calls.is_empty() {
            m["tool_calls"] = Value::Array(msg.calls.iter().enumerate().map(|(i, (n, a))| json!({"type": "function", "function": {"name": n, "arguments": a}, "id": ids[i]})).collect());
        }
        let mut choice = json!({"finish_reason": finish, "index": 0, "message": m});
        if !res.probs.is_empty() { choice["logprobs"] = json!({"content": probs_json(tk, &res.probs)}); }
        let v = json!({"choices": [choice], "created": created, "model": model, "system_fingerprint": "xtx", "object": "chat.completion", "usage": usage, "id": id, "timings": res.t.json()});
        tx.send(Out::Done(200, v.to_string())).ok();
    }
    Ok(())
}

fn prompt_of<'a>(e: &dyn Eng<'a>, b: &Value) -> Result<Vec<i32>> {
    let mut prompt = vec![];
    let mut add = |v: &Value| -> Result<()> {
        match v {
            Value::String(s) => prompt.extend(e.tk().encode(s, true)),
            Value::Number(n) => { let t = n.as_i64().unwrap_or(-1); if t < 0 || t as usize >= e.tk().n_vocab() { return Err(bad(format!("invalid token id {t}"))); } prompt.push(t as i32) }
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

fn completion_job<'a>(e: &mut dyn Eng<'a>, b: &Value, tx: &Sender<Out>, cancel: &AtomicBool, oai: bool) -> Result<()> {
    let prompt = prompt_of(e, b)?;
    let max_new = max_new_of(b, &["n_predict", "max_tokens"]);
    let ignore_eos = b.get("ignore_eos").and_then(|v| v.as_bool()).unwrap_or(false);
    let req = GenReq { prompt, samp: sampling_of(b, &e.sh().defaults)?, max_new, stops: stops_of(b), ignore_eos, n_probs: n_probs_of(b, false)?, test_delay_ms: test_delay(b), learn: learn_of(b), q4text: false };
    let stream = b.get("stream").and_then(|v| v.as_bool()).unwrap_or(false);
    let (id, created, model) = (format!("cmpl-{}", rand_id(32)), now_s(), e.sh().model_name.clone());
    let mut sent = 0usize;
    let tk = e.tk();
    let res = e.gen(&req, None, cancel, &mut |s| {
        if !stream || s.text.len() <= sent { return true; }
        let d = &s.text[sent..];
        sent = s.text.len();
        let v = if oai { json!({"choices": [{"text": d, "index": 0, "logprobs": null, "finish_reason": null}], "created": created, "model": model, "object": "text_completion", "id": id}) }
                else { let mut v = json!({"content": d, "stop": false, "id_slot": 0}); if !s.probs.is_empty() { v["completion_probabilities"] = probs_json(tk, s.probs); } v };
        tx.send(Out::Chunk(v.to_string())).is_ok()
    })?;
    if res.finish == "cancelled" { e.count_cancel(); return Ok(()); }
    let rest = if stream { res.text.get(sent..).unwrap_or("").to_string() } else { res.text.clone() };
    let finish = if res.finish == "length" { "length" } else { "stop" };
    let v = if oai {
        let mut c = json!({"text": rest, "index": 0, "logprobs": null, "finish_reason": finish});
        if !res.probs.is_empty() && !stream { c["logprobs"] = json!({"content": probs_json(tk, &res.probs)}); }
        json!({"choices": [c], "created": created, "model": model, "system_fingerprint": "xtx", "object": "text_completion", "id": id,
               "usage": {"completion_tokens": res.toks.len(), "prompt_tokens": req.prompt.len(), "total_tokens": res.toks.len() + req.prompt.len()}, "timings": res.t.json()})
    } else {
        let mut v = json!({"content": rest, "tokens": if stream { json!([]) } else { json!(res.toks) }, "id_slot": 0, "stop": true, "model": model,
            "tokens_predicted": res.toks.len(), "tokens_evaluated": req.prompt.len(), "tokens_cached": res.t.cache_n,
            "stop_type": if res.finish == "length" { "limit" } else if !res.stop_word.is_empty() { "word" } else { "eos" }, "stopping_word": res.stop_word,
            "truncated": false, "timings": res.t.json()});
        if !res.probs.is_empty() && !stream { v["completion_probabilities"] = probs_json(tk, &res.probs); }
        v
    };
    if stream { tx.send(Out::Chunk(v.to_string())).ok(); tx.send(Out::Done(200, String::new())).ok(); } else { tx.send(Out::Done(200, v.to_string())).ok(); }
    Ok(())
}

#[path = "server4.rs"]
mod q4srv;

/// Qwen4 draft count: --spec-draft-n-max N (default 2), 0 with --spec-type none
fn nd_q4(a: &[String]) -> Result<usize> {
    if argv(a, &["--spec-type"]).as_deref() == Some("none") { return Ok(0); }
    Ok(argv(a, &["--spec-draft-n-max", "--mtp", "--draft-max", "--draft"]).map(|v| v.parse()).transpose()?.unwrap_or(2))
}

// ------------------------------------------------------------------------------------------------ CLI
pub const SERVE_HELP: &str = "xtx serve: OpenAI-compatible server (llama-server --jinja -np 1 semantics). Flags (llama-server spelling accepted):
  -m, --model PATH            GGUF (Qwen3.6-35B-A3B qwen35moe; or the first positional argument; env LLAMA_ARG_MODEL)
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
  --mtp-min N                 smallest draft count of the adaptive policy (default 1)
  --mtp-cost C0,C1,CPOS       round cost model in ms: C0 + C1 * drafts + CPOS * position/1024 (default 5.0,1.3,0.05 with
                              the full draft head, 5.0,0.85,0.05 with --draft-vocab; --mtp-cost-compact for the latter
                              only); --mtp-alpha / --mtp-relax / --mtp-prior
                              tune the moving averages (0.15 / 0.05 / 0.8)
  --cache-ram MB              host RAM for the prompt cache (default 1024; 0 = off; Qwen4: pinned at load)
  --snapshots N               device prompt-cache snapshots (default 4, ~71 MB each on the full model, allocated at load,
                              counted in --budget-mb)
  --anchors on|off            Opt 10 anchor snapshots (default on): the prefill also stops for a snapshot of the recurrent
                              state at the end of the first message (system + tools), at the point where the request left
                              the previous sequence, and every --anchor-interval tokens; a later request that shares the
                              prefix resumes there instead of re-prefilling it. A sequence left >= --anchor-save-min tokens
                              before its end is kept in host RAM (--cache-ram) first. Stats: /slots, /health prompt_cache
  --anchor-head-min N         smallest first message worth an anchor (default 512 tokens)
  --anchor-branch-min N       smallest distance from the resume point for a divergence anchor (default 512)
  --anchor-interval N         anchors every N absolute positions (default 0 = off)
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
  -np, --parallel 1           only 1 slot is supported (requests queue)
  --kv-type f16|q8_0          KV cache type of K and V (default f16); q8_0 = llama.cpp q8_0 blocks (32 dims, f16 scale),
                              ~53% of the f16 VRAM. -ctk/--cache-type-k and -ctv/--cache-type-v set K and V separately
  --kv-rot on|off             Hadamard rotation of quantised K/V as llama.cpp (default on; env LLAMA_ATTN_ROT_DISABLE=1 = off)
  --jinja, -ngl N, -fa on, -lm dio      accepted for compatibility (xtx always behaves so)
  --log-requests              one line per request (sizes, finish, drafts; never content)
  --profile F.json            integrated profiler from load on (also env XTX_PROFILE); --profile-requests N / --profile-seconds S
                              end the session and write F.json (+ .txt), else POST /profile {\"action\": \"stop\"} or SIGTERM.
                              POST /profile {\"action\": \"start\", \"file\": NAME.json, \"requests\": N, \"seconds\": S} starts one at
                              runtime (file under --profile-dir, default the directory of --profile or .); GET /profile = status
  --temp, --top-k, --top-p, --min-p, --repeat-penalty, --repeat-last-n, --presence-penalty, --frequency-penalty
                              sampling defaults (else GGUF general.sampling.*, else llama.cpp defaults; Qwen3.6 and Qwen4)
Endpoints: /v1/chat/completions, /completion, /v1/completions, /tokenize, /detokenize, /apply-template, /health, /v1/models, /props, /slots,
  GET /draft-vocab (adaptive draft vocabulary aggregates: n, coverage of the last 4096 generated tokens, rebuilds, last/max
  rebuild ms, half-life, counts), POST /draft-vocab/reload {\"file\": PATH} (ranked u32 id list as the new seed, re-rank now),
  POST /draft-vocab/reset (forget the counts, re-rank from the seed). Request field \"xtx_draft_learn\": false = not counted.";

/// Opt 7: draft-count policy of `xtx serve` when --mtp-adaptive is not given (env XTX_MTP_ADAPTIVE also applies)
const MTP_ADAPTIVE_DEFAULT: &str = "off";

fn argv(a: &[String], names: &[&str]) -> Option<String> {
    for (i, x) in a.iter().enumerate() { if names.contains(&x.as_str()) { return a.get(i + 1).cloned(); } }
    None
}
fn gguf_f(g: &Gguf, k: &str) -> Option<f32> { match g.kv.get(k) { Some(Val::F(x)) => Some(*x as f32), Some(Val::U(x)) => Some(*x as f32), Some(Val::I(x)) => Some(*x as f32), _ => None } }

/// sampling defaults of requests that do not set a field (llama-server): flags > GGUF general.sampling.* > llama.cpp defaults
fn sampling_defaults(a: &[String], g: &Gguf) -> Sampling {
    let fs = |names: &[&str], key: &str, d: f32| -> f32 { argv(a, names).and_then(|v| v.parse().ok()).or_else(|| gguf_f(g, key)).unwrap_or(d) };
    Sampling { temp: fs(&["--temp"], "general.sampling.temp", 0.8), top_k: fs(&["--top-k"], "general.sampling.top_k", 40.0) as i32,
        top_p: fs(&["--top-p"], "general.sampling.top_p", 0.95), min_p: fs(&["--min-p"], "general.sampling.min_p", 0.05),
        rep: fs(&["--repeat-penalty"], "general.sampling.penalty_repeat", 1.0),
        freq: fs(&["--frequency-penalty"], "general.sampling.penalty_freq", 0.0), pres: fs(&["--presence-penalty"], "general.sampling.penalty_present", 0.0),
        last_n: fs(&["--repeat-last-n"], "general.sampling.penalty_last_n", 64.0) as i32, seed: 0 }
}

/// xtx serve [-m] <gguf> [flags]   (see SERVE_HELP)
pub fn serve(a: &[String], _pos_model: &str) -> Result<()> {
    if flag(a, "--help") || flag(a, "-h") { println!("{}", SERVE_HELP.replace("{MTPD}", MTP_ADAPTIVE_DEFAULT)); return Ok(()); }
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
                         interval: num(&["--anchor-interval"], 0)?, save_min: num(&["--anchor-save-min"], 2048)? };
    let budget = num(&["--budget-mb"], 22000)?;
    let vram_limit = num(&["--vram-limit-mb"], 0)?;
    if num(&["-np", "--parallel"], 1)? != 1 { bail!("xtx serves one slot (-np 1)"); }
    if let Some(t) = argv(a, &["--spec-type"]) { if t != "draft-mtp" && t != "none" { bail!("--spec-type {t}: only draft-mtp (MTP head) is supported"); } }
    let nd = if argv(a, &["--spec-type"]).as_deref() == Some("none") { 0 } else { nd };
    let log = flag(a, "--log-requests") || flag(a, "--log-prompts");
    let g = Gguf::open(&path)?;
    // Qwen4 (qwen4exp): its own engine behind the same HTTP layer and request handlers (src/server4.rs)
    if g.get_s("general.architecture") == Some("qwen4exp") { drop(g); return q4srv::serve(a, &path, host, port, ctx, ub, cache_ram, nsnap, budget, vram_limit, nd_q4(a)?, log, ac); }
    let tk = Tokenizer::from_gguf(&g)?;
    let name = argv(a, &["-a", "--alias"]).or_else(|| std::env::var("LLAMA_ARG_ALIAS").ok().filter(|s| !s.is_empty())).unwrap_or_else(|| std::path::Path::new(&path).file_name().unwrap().to_string_lossy().into_owned());
    let defaults = sampling_defaults(a, &g);
    let sh = Arc::new(Shared { tk: OnceLock::new(), model_name: name, ctx, info: Mutex::new(json!({})), state: AtomicU8::new(LOADING),
        queued: AtomicUsize::new(0), busy: AtomicBool::new(false), defaults, dv: Mutex::new(json!({"enabled": false})), prof: Mutex::new(json!({"running": false})),
        stats: stats::Stats::new() });
    let _ = sh.tk.set(Tokenizer::from_gguf(&g)?);
    // listen first: /health answers 503 "Loading model" while the weights upload
    let (jtx, jrx): (Sender<Job>, Receiver<Job>) = channel();
    let listener = TcpListener::bind((host.as_str(), port)).with_context(|| format!("bind {host}:{port}"))?;
    {
        let sh = sh.clone();
        std::thread::spawn(move || {
            for st in listener.incoming().flatten() {
                let (tx, sh) = (jtx.clone(), sh.clone());
                std::thread::spawn(move || { let _ = handle_conn(st, tx, sh); });
            }
        });
    }
    println!("xtx serve: listening on {host}:{port}, loading {path}");
    let h = Hip::new()?;
    let (free0, total) = h.mem_info()?;
    println!("VRAM before load: device used {} MB of {} MB (all processes)", (total - free0) >> 20, total >> 20);
    // --layers / --vocab-limit: partial model for functional tests only (garbage text)
    let layers = opt(a, "--layers").map(|v| v.split(',').map(|x| x.parse().unwrap()).collect());
    let vl = opt(a, "--vocab-limit").map(|v| v.parse().unwrap());
    let m = Model::new_full(&h, &g, layers, ctx, flag(a, "--stream"), budget, ub, nd + 1, vl)?;
    // Opt 6: adaptive draft vocabulary (default on with --draft-vocab N > 0) or the static Opt 5 setting
    let dvn: usize = match argv(a, &["--draft-vocab"]).or_else(|| std::env::var("XTX_ARG_DRAFT_VOCAB").ok().filter(|s| !s.is_empty())) {
        Some(v) => v.parse().context("--draft-vocab / XTX_ARG_DRAFT_VOCAB")?, None => 0 };
    let adaptive = match argv(a, &["--draft-adaptive"]).as_deref() { None | Some("on") => true, Some("off") => false, Some(x) => bail!("--draft-adaptive {x}: on|off") };
    let mut dv: Option<crate::adapt::Adapt> = None;
    if dvn > 0 && dvn < m.c.vocab && adaptive && nd > 0 {
        let fnum = |n: &str, d: f64| -> Result<f64> { Ok(argv(a, &[n]).map(|v| v.parse::<f64>()).transpose().with_context(|| n.to_string())?.unwrap_or(d)) };
        let d = crate::adapt::Cfg::default();
        let cfg = crate::adapt::Cfg { n: dvn, adaptive: true, halflife: fnum("--draft-halflife", d.halflife)?.max(1.0),
            rebuild_every: fnum("--draft-rebuild-every", d.rebuild_every)?.max(1.0), prompt_w: fnum("--draft-prompt-weight", d.prompt_w)?,
            prior: fnum("--draft-prior", d.prior)?, cov_drop: fnum("--draft-cov-drop", d.cov_drop)?,
            save_every: fnum("--draft-state-every", d.save_every)?.max(1.0), state: argv(a, &["--draft-vocab-state"])
                .or_else(|| std::env::var("XTX_ARG_DRAFT_VOCAB_STATE").ok().filter(|s| !s.is_empty())) };
        let seed = argv(a, &["--draft-vocab-file"]).map(|f| crate::dvocab::load_ids(&f).map(|v| (v, f))).transpose()?;
        let mut ad = crate::adapt::Adapt::new(cfg, m.c.vocab, crate::adapt::builtin_prio(&tk, m.c.vocab), seed.as_ref().map(|(v, f)| (&v[..], f.clone())));
        if let Some(sp) = ad.cfg.state.clone() {
            match ad.load(&sp) {
                Ok(true) => println!("draft vocab: state loaded from {sp} ({} distinct ids, {:.0} counted tokens)", ad.distinct(), ad.clock),
                Ok(false) => println!("draft vocab: no state at {sp} yet (cold start)"),
                Err(e) => println!("draft vocab: state {sp} ignored: {e:#}"),
            }
        }
        let t0 = Instant::now();
        let set = ad.rank_top();
        let rank_ms = t0.elapsed().as_secs_f64() * 1e3;
        let fs: usize = num(&["--draft-full-steps"], 0)?;
        let bytes = m.set_draft_vocab(&h, dvn, Some(&set.iter().map(|&x| x as u32).collect::<Vec<u32>>()), fs)?;
        ad.install(set, 0.0, rank_ms);   // (load-time gather: not a rebuild stall)
        println!("draft vocabulary: adaptive top {dvn} (seed {}, {} priority ids), compact head {:.1} MB, half-life {} tokens, re-rank every {} generated tokens, prompt weight {}; load set fnv {:016x}",
                 ad.seed_name, ad.info()["priority_ids"], bytes as f64 / 1e6, ad.cfg.halflife, ad.cfg.rebuild_every, ad.cfg.prompt_w, crate::adapt::set_hash(&ad.set));
        *sh.dv.lock().unwrap() = ad.info();
        dv = Some(ad);
    } else {
        m.draft_vocab_args(&h, a)?;
        if dvn > 0 { *sh.dv.lock().unwrap() = json!({"enabled": true, "adaptive": false, "n": dvn, "ranked_file": argv(a, &["--draft-vocab-file"])}); }
    }
    let compact = m.dhead.borrow().is_some() || m.draft_vocab.get() > 0;
    let spec = Spec::new(&m, &h, nd)?.with_policy(a, MTP_ADAPTIVE_DEFAULT, compact)?;
    let mut spec = spec;
    println!("mtp draft count: {}", spec.pol.describe());
    // capture the round graphs now so that their memory is part of the load-time figure (Opt 7: every nd the policy uses)
    if spec.graphs {
        m.reset(&h)?;
        if spec.pol.on() { for k in (0..=nd).rev() { let _ = spec.round(&m, &h, k); } } else { let _ = spec.round(&m, &h, nd); let _ = spec.round(&m, &h, 0); }
        m.reset(&h)?;
    }
    // the prompt-cache snapshot pool: fixed device memory, allocated here once (never freed or reallocated)
    // (Opt 10: the pool counts against --budget-mb; fewer slots than asked if the model plan leaves no room)
    let snap_bytes = m.n_gdn.max(1) * (RING * 8192 + GSTATE) * 4;
    let room = budget.saturating_sub(m.plan_mb) << 20;
    let nsnap = if nsnap * snap_bytes > room { let k = room / snap_bytes; println!("prompt cache: --snapshots {nsnap} does not fit --budget-mb {budget} (model ~{} MB): {k} snapshots", m.plan_mb); k } else { nsnap };
    let mut snaps = vec![];
    for _ in 0..nsnap {
        snaps.push(DevSnap { pos: 0, valid: false, conv: h.alloc(m.n_gdn.max(1) * RING * 8192 * 4)?, state: h.alloc(m.n_gdn.max(1) * GSTATE * 4)?, pend: vec![], used: 0,
                             toks: vec![], kind: SnapKind::End });
    }
    let snap_mb = snap_bytes as f64 / 1048576.0;
    println!("prompt cache: {nsnap} device snapshots x {snap_mb:.1} MB ({} GDN layers: conv ring + delta-rule state), anchors {}{}", m.n_gdn,
             if ac.on { "on" } else { "off" }, if ac.on { format!(" (head >= {}, branch >= {}, interval {}, host save >= {} tokens)", ac.head_min, ac.branch_min, ac.interval, ac.save_min) } else { String::new() });
    let used_load = total - h.mem_info()?.0;
    println!("VRAM after load: device used {} MB, xtx {} MB (incl. {nsnap} prompt-cache snapshots)", used_load >> 20, (used_load - (total - free0)) >> 20);
    if vram_limit > 0 && (used_load >> 20) > vram_limit { bail!("device VRAM after load {} MB > --vram-limit-mb {vram_limit}", used_load >> 20); }
    let eog = tk.eog_ids();
    let gv = GVocab::new(tk.pieces(), &eog);
    let trigger = tk.id("<tool_call>").context("vocabulary has no <tool_call> token")?;
    let e_pol = spec.pol.describe();
    *sh.info.lock().unwrap() = json!({"vram_before_load_mb": (total - free0) >> 20, "vram_after_load_mb": used_load >> 20,
        "xtx_vram_after_load_mb": (used_load - (total - free0)) >> 20, "mtp": nd, "ctx": ctx, "ub": ub, "snapshots": nsnap, "snapshot_mb": (snap_mb * 10.0).round() / 10.0, "cache_ram_mb": cache_ram,
        "kv_type_k": crate::prefill::KvFmt::name(m.kv.kq8), "kv_type_v": crate::prefill::KvFmt::name(m.kv.vq8), "kv_rot": m.kv.krot || m.kv.vrot,
        "decode_attn": m.pk.dec_attn,
        "draft_vocab": m.dhead.borrow().as_ref().map(|d| d.n).unwrap_or(m.draft_vocab.get()), "draft_vocab_ranked": m.dhead.borrow().is_some(),
        "draft_full_steps": m.draft_full_steps.get(), "draft_vocab_adaptive": dv.is_some(), "mtp_adaptive": e_pol});
    let protect = chat::Protect::new(&tk, g.get_s("tokenizer.chat_template").unwrap_or(""));
    let im_start = tk.id("<|im_start|>");
    let mut e = Engine { m: &m, h: &h, tk: &tk, spec, gv, trigger, protect, cur: vec![], snaps, host: vec![], host_budget: cache_ram << 20, clock: 0, eog,
        ac, im_start, cs: CacheStats::default(), snap_mb, stage: if cache_ram > 0 { Some((h.host_pinned(32 << 20)?, [h.event()?, h.event()?])) } else { None },
        vram_base: total - free0, vram_peak: used_load, total, sh: sh.clone(), log, n_req: 0, n_fixups: 0, n_rollbacks: 0, n_cancel: 0, n_err: 0, dv,
        prof: None, prof_dir: argv(a, &["--profile-dir"]).unwrap_or_else(|| crate::prof::path_from(a).and_then(|p| std::path::Path::new(&p).parent().map(|d| d.to_string_lossy().into_owned())).filter(|d| !d.is_empty()).unwrap_or_else(|| ".".into())),
        cmd: a.to_vec(), rec: stats::GenRec::default() };
    // --profile F (or XTX_PROFILE): profile from now on; --profile-requests N / --profile-seconds S end the session (else
    // POST /profile {"action": "stop"} or the shutdown writes it)
    if let Some(pp) = crate::prof::path_from(a) {
        let file = std::path::Path::new(&pp).file_name().map(|f| f.to_string_lossy().into_owned()).unwrap_or_default();
        let nreq = num(&["--profile-requests"], 0)?;
        let secs: f64 = argv(a, &["--profile-seconds"]).map(|v| v.parse()).transpose()?.unwrap_or(0.0);
        let f = e.prof_start(&file, nreq, secs)?;
        println!("profiler: session started ({f}; requests {nreq}, seconds {secs})");
    }
    unsafe { signal(15, on_signal); signal(2, on_signal); }
    *sh.stats.cfg.lock().unwrap() = json!({"arch": "qwen35moe", "ctx": ctx, "ub": ub, "mtp": nd, "mtp_policy": e.spec.pol.describe(), "cache_ram_mb": cache_ram,
        "snapshots": nsnap, "anchors": e.ac.on, "kv": m.kv.describe(), "ngram": false});
    sh.stats.loaded();
    sh.state.store(READY, Ordering::SeqCst);
    println!("xtx serve: ready (ctx {ctx}, ub {ub}, mtp {nd}, KV {}, prompt cache: {nsnap} device snapshots + {cache_ram} MB host RAM)", m.kv.describe());
    let shutdown = |e: &mut Engine| -> ! {
        if e.prof.is_some() { match e.prof_stop() { Ok(f) => println!("profiler: written {f}"), Err(x) => println!("profiler: not written: {x:#}") } }
        if let Some(dv) = e.dv.as_mut() { if dv.cfg.state.is_some() { match dv.save() { Ok(()) => println!("draft vocab: state saved"), Err(x) => println!("draft vocab: state not saved: {x:#}") } } }
        println!("xtx serve: stopping (signal)");
        std::process::exit(0);
    };
    loop {
        if STOP.load(Ordering::SeqCst) { shutdown(&mut e); }
        let job = match jrx.recv_timeout(Duration::from_millis(250)) { Ok(j) => j, Err(RecvTimeoutError::Timeout) => { e.prof_tick(false); continue } Err(RecvTimeoutError::Disconnected) => break };
        sh.queued.fetch_sub(1, Ordering::SeqCst);
        if job.kind == Kind::Prof {
            let (code, body) = e.prof_admin(&job.body);
            job.tx.send(Out::Done(code, body)).ok();
            continue;
        }
        if matches!(job.kind, Kind::DvReload | Kind::DvReset) {
            let (code, body) = e.dv_admin(job.kind, &job.body);
            job.tx.send(Out::Done(code, body)).ok();
            continue;
        }
        let queue_ms = job.t_in.elapsed().as_secs_f64() * 1e3;
        if job.cancel.load(Ordering::SeqCst) {
            e.n_cancel += 1;
            sh.stats.push(stats::Rec::new(kind_name(job.kind), 200, true, queue_ms, queue_ms, "", stats::GenRec::default()));
            continue;
        }
        sh.busy.store(true, Ordering::SeqCst);
        e.n_req += 1;
        e.rec = stats::GenRec::default();
        let (hits0, mut status) = (e.cs.hits(), 200u16);
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| match job.kind {
            Kind::Chat => chat_job(&mut e as &mut dyn Eng, &job.body, &job.tx, &job.cancel),
            Kind::Native => completion_job(&mut e as &mut dyn Eng, &job.body, &job.tx, &job.cancel, false),
            Kind::OaiText => completion_job(&mut e as &mut dyn Eng, &job.body, &job.tx, &job.cancel, true),
            Kind::DvReload | Kind::DvReset | Kind::Prof => Ok(()),
        }));
        let r = match r { Ok(r) => r, Err(p) => Err(anyhow::anyhow!("internal error: {}", p.downcast_ref::<String>().cloned().or_else(|| p.downcast_ref::<&str>().map(|s| s.to_string())).unwrap_or_default())) };
        if let Err(err) = r {
            let (code, body) = match err.downcast_ref::<ReqError>() {
                Some(re) => { let mut v = json!({"error": {"code": re.code, "message": re.msg, "type": re.ty}}); if let Value::Object(x) = &re.extra { for (k, val) in x { v["error"][k] = val.clone(); } } (re.code, v.to_string()) }
                None => (500, err_of(500, &format!("{err:#}"))),
            };
            status = code;
            if code == 500 {
                e.n_err += 1;
                println!("request error: {err:#}");
                // never reuse a sequence a failed request may have left half-written; a GPU that does not answer is fatal
                if e.reset_all().is_err() || h.sync().is_err() {
                    sh.state.store(FATAL, Ordering::SeqCst);
                    job.tx.send(Out::Done(500, body)).ok();
                    println!("xtx serve: GPU unusable after the error, exiting (restart the container)");
                    std::thread::sleep(Duration::from_millis(500));
                    std::process::exit(3);
                }
            }
            job.tx.send(Out::Done(code, body)).ok();
        }
        sh.stats.push(stats::Rec::new(kind_name(job.kind), status, false, queue_ms, job.t_in.elapsed().as_secs_f64() * 1e3, e.cs.src_since(hits0), e.rec));
        e.dv_maintain();
        e.prof_tick(true);
        sh.busy.store(false, Ordering::SeqCst);
        let now = total - h.mem_info().map(|x| x.0).unwrap_or(0);
        e.vram_peak = e.vram_peak.max(now);
        let mut info = sh.info.lock().unwrap();
        info["vram_now_mb"] = json!(now >> 20);
        info["vram_peak_mb"] = json!(e.vram_peak >> 20);
        info["xtx_vram_now_mb"] = json!(now.saturating_sub(e.vram_base) >> 20);
        info["xtx_vram_peak_mb"] = json!(e.vram_peak.saturating_sub(e.vram_base) >> 20);
        info["host_cache_mb"] = json!(e.host_bytes() >> 20);
        info["prompt_cache"] = e.cache_info();
        info["requests"] = json!(e.n_req); info["cancelled"] = json!(e.n_cancel); info["errors"] = json!(e.n_err); info["grammar_fixups"] = json!(e.n_fixups); info["grammar_rollbacks"] = json!(e.n_rollbacks);
        *sh.stats.eng.lock().unwrap() = json!({"ctx_used": e.cur.len(), "host_entries": e.host.len(), "host_evicted": e.cs.host_evicted});
    }
    Ok(())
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

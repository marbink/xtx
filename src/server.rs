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
use crate::chat;
use crate::gen::Spec;
use crate::gguf::{Gguf, Val};
use crate::grammar::{GVocab, ToolGrammar};
use crate::hip::{DevBuf, Hip};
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
enum Kind { Chat, Native, OaiText, DvReload, DvReset }
struct Job { kind: Kind, body: Value, tx: Sender<Out>, cancel: Arc<AtomicBool> }

const LOADING: u8 = 0; const READY: u8 = 1; const FATAL: u8 = 2;
struct Shared {
    tk: OnceLock<Tokenizer>, model_name: String, ctx: usize, info: Mutex<Value>, state: AtomicU8,
    queued: AtomicUsize, busy: AtomicBool, defaults: Sampling,
    /// Opt 6: GET /draft-vocab (aggregates only, updated by the engine thread)
    dv: Mutex<Value>,
}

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
                "min_p": d.min_p, "repeat_penalty": d.rep, "repeat_last_n": d.last_n}}, "total_slots": 1, "model_alias": sh.model_name,
                "chat_template_caps": {"supports_parallel_tool_calls": true, "supports_tool_calls": true, "supports_tools": true, "supports_preserve_reasoning": true},
                "is_sleeping": false, "build_info": "xtx"}).to_string())
        }
        ("GET", "/slots") => respond(&mut st, 200, &json!([{"id": 0, "n_ctx": sh.ctx, "speculative": true, "is_processing": sh.busy.load(Ordering::SeqCst),
            "n_queued": sh.queued.load(Ordering::SeqCst)}]).to_string()),
        ("GET", "/draft-vocab") => respond(&mut st, 200, &sh.dv.lock().unwrap().to_string()),
        ("POST", "/draft-vocab/reload") | ("POST", "/draft-vocab/reset") => {
            if state != READY { return respond(&mut st, 503, &err_json(503, "Loading model", "unavailable_error")); }
            let b = match parse() { Ok(b) => b, Err(e) => return respond(&mut st, 400, &err_of(400, &e)) };
            let (otx, orx): (Sender<Out>, Receiver<Out>) = channel();
            sh.queued.fetch_add(1, Ordering::SeqCst);
            let kind = if path.ends_with("reload") { Kind::DvReload } else { Kind::DvReset };
            if tx.send(Job { kind, body: b, tx: otx, cancel: Arc::new(AtomicBool::new(false)) }).is_err() { return respond(&mut st, 503, &err_of(503, "server is shutting down")); }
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
            if tx.send(Job { kind, body: b, tx: otx, cancel: cancel.clone() }).is_err() { return respond(&mut st, 503, &err_of(503, "server is shutting down")); }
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
/// a device snapshot slot of the prompt cache (allocated once at load)
struct DevSnap { pos: usize, valid: bool, conv: DevBuf, state: DevBuf, pend: Vec<u8>, used: u64 }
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
    vram_base: usize, vram_peak: usize, total: usize, sh: Arc<Shared>, log: bool,
    n_req: u64, n_fixups: u64, n_rollbacks: u64, n_cancel: u64, n_err: u64,
    /// Opt 6: adaptive draft vocabulary (None: full head or the static Opt 5 head)
    dv: Option<crate::adapt::Adapt>,
}

struct GenReq { prompt: Vec<i32>, samp: Sampling, max_new: usize, stops: Vec<String>, ignore_eos: bool, n_probs: usize, test_delay_ms: u64, learn: bool }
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

impl<'a, 'g> Engine<'a, 'g> {
    fn kv_copy(&self, pos: usize, host: Option<&mut Vec<u8>>, src: Option<&[u8]>) -> Result<()> {
        // KV of positions [0, pos) of every KV layer and kv head (format-dependent regions, Model::kv_regions)
        let mut off = 0;
        let mut hv = host;
        for (dp, len) in self.m.kv_regions(pos) {
            if let Some(v) = hv.as_deref_mut() { let o = v.len(); v.resize(o + len, 0); self.h.d2h_ptr(&mut v[o..], dp)?; }
            if let Some(s) = src { self.h.h2d_ptr(dp, &s[off..off + len])?; off += len; }
        }
        Ok(())
    }
    fn host_bytes(&self) -> usize { self.host.iter().map(|e| e.bytes()).sum() }
    fn save_to_host(&mut self) -> Result<()> {
        // the longest valid device snapshot of the current sequence
        let Some(si) = (0..self.snaps.len()).filter(|&i| self.snaps[i].valid).max_by_key(|&i| self.snaps[i].pos) else { return Ok(()) };
        let pos = self.snaps[si].pos;
        if std::env::var("XTX_DEBUG_CACHE").is_ok() { println!("save_to_host: snapshot pos {pos}, cur {}, host entries {}", self.cur.len(), self.host.len()); }
        if pos < 512 || pos > self.cur.len() || self.host.iter().any(|e| e.toks.len() == pos && e.toks[..] == self.cur[..pos]) { return Ok(()); }
        let need = self.m.kv_regions(pos).iter().map(|r| r.1).sum::<usize>() + self.snaps[si].state.bytes + self.snaps[si].conv.bytes + 8192;
        if need > self.host_budget { if self.log { println!("prompt cache: {pos} tokens need {} MB > --cache-ram", need >> 20); } return Ok(()); }
        while self.host_bytes() + need > self.host_budget {
            let i = (0..self.host.len()).min_by_key(|&i| self.host[i].used).unwrap();
            self.host.remove(i);
        }
        let mut kv = Vec::with_capacity(need);
        self.h.sync()?;
        self.kv_copy(pos, Some(&mut kv), None)?;
        let s = &self.snaps[si];
        let mut conv = vec![0u8; s.conv.bytes]; self.h.d2h(&mut conv, &s.conv)?;
        let mut state = vec![0u8; s.state.bytes]; self.h.d2h(&mut state, &s.state)?;
        self.clock += 1;
        self.host.push(HostEntry { toks: self.cur[..pos].to_vec(), conv, state, pend: s.pend.clone(), kv, used: self.clock });
        if self.log { println!("prompt cache: saved {pos} tokens to host RAM ({} MB; {} entries, {} MB of {} MB)", need >> 20, self.host.len(), self.host_bytes() >> 20, self.host_budget >> 20); }
        Ok(())
    }
    /// LRU slot of the pool (an invalid one first)
    fn snap_slot(&self) -> usize { (0..self.snaps.len()).min_by_key(|&i| (self.snaps[i].valid, self.snaps[i].used)).unwrap() }
    fn take_snapshot(&mut self, pos: usize) -> Result<()> {
        if self.snaps.is_empty() { return Ok(()); }
        self.clock += 1;
        let pend = if self.m.has_mtp() { self.m.read_pend(self.h)? } else { vec![] };
        let i = self.snap_slot();
        self.m.snapshot_into(self.h, &self.snaps[i].conv, &self.snaps[i].state)?;
        let s = &mut self.snaps[i];
        s.pos = pos; s.pend = pend; s.used = self.clock; s.valid = true;
        Ok(())
    }
    fn invalidate(&mut self) { for s in self.snaps.iter_mut() { s.valid = false; } }
    /// forget the device sequence (after an error: the next request starts from a clean state)
    fn reset_all(&mut self) -> Result<()> { self.invalidate(); self.cur.clear(); self.m.reset(self.h) }

    /// bring the device to a state that holds a prefix of `prompt` (< prompt.len()); returns the reused length
    fn prepare(&mut self, prompt: &[i32]) -> Result<usize> {
        let p = prompt.len();
        let l = lcp(prompt, &self.cur).min(p - 1);
        let dev = self.snaps.iter().enumerate().filter(|(_, s)| s.valid && s.pos <= l && s.pos > 0).max_by_key(|(_, s)| s.pos).map(|(i, s)| (i, s.pos));
        let hostc = self.host.iter().enumerate().filter(|(_, e)| e.toks.len() < p && prompt[..e.toks.len()] == e.toks[..]).max_by_key(|(_, e)| e.toks.len())
            .map(|(i, e)| (i, e.toks.len()));
        let dpos = dev.map(|d| d.1).unwrap_or(0);
        if let Some((hi, hpos)) = hostc.filter(|&(_, hp)| hp > dpos + 256) {
            if !self.snaps.is_empty() {
                self.save_to_host()?;
                let hi = self.host.iter().position(|e| e.toks.len() == hpos && prompt[..hpos] == e.toks[..]).unwrap_or(hi);
                self.m.reset(self.h)?;
                self.invalidate();
                // stage the recurrent state through a pool slot (no allocation), which then is a valid snapshot at hpos
                let si = self.snap_slot();
                {
                    let e = &self.host[hi];
                    self.h.h2d(&self.snaps[si].conv, &e.conv)?; self.h.h2d(&self.snaps[si].state, &e.state)?;
                    self.m.restore_from(self.h, &self.snaps[si].conv, &self.snaps[si].state)?;
                    self.m.set_pos(self.h, hpos)?;
                    if self.m.has_mtp() { self.m.write_pend(self.h, &e.pend)?; }
                }
                let kv = std::mem::take(&mut self.host[hi].kv);
                self.kv_copy(hpos, None, Some(&kv))?;
                self.clock += 1;
                self.host[hi].kv = kv; self.host[hi].used = self.clock;
                let pend = self.host[hi].pend.clone();
                let s = &mut self.snaps[si];
                s.pos = hpos; s.pend = pend; s.used = self.clock; s.valid = true;
                self.cur = prompt[..hpos].to_vec();
                if self.log { println!("prompt cache: restored {hpos} tokens from host RAM"); }
                return Ok(hpos);
            }
        }
        if let Some((i, pos)) = dev {
            let s = &self.snaps[i];
            self.m.restore_from(self.h, &s.conv, &s.state)?;
            self.m.set_pos(self.h, pos)?;
            if self.m.has_mtp() { self.m.write_pend(self.h, &s.pend.clone())?; }
            self.clock += 1;
            self.snaps[i].used = self.clock;
            for s in self.snaps.iter_mut() { if s.pos > pos { s.valid = false; } }
            self.cur.truncate(pos);
            return Ok(pos);
        }
        if l < 512 { self.save_to_host()?; }
        self.m.reset(self.h)?;
        self.invalidate();
        self.cur.clear();
        Ok(0)
    }

    /// correct a token the grammar rejects: resample the row with the grammar mask (device); returns the new token
    fn grammar_resample(&mut self, g: &ToolGrammar, row: Option<usize>, pos: usize) -> Result<i32> {
        let bits = g.mask(&self.gv);
        if !bits.iter().any(|&b| b != 0) { bail!("tool-call grammar allows no token"); }
        let t = self.m.masked_sample(self.h, self.m.logits_row(row), &bits, pos as i32)?;
        self.n_fixups += 1;
        Ok(t)
    }

    fn generate(&mut self, r: &GenReq, mut grammar: Option<ToolGrammar>, cancel: &AtomicBool, mut on_step: impl FnMut(Step) -> bool) -> Result<GenOut> {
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
        let reused = self.prepare(&r.prompt)?;
        // prefill up to the last prompt token in pieces (cancellable), snapshot there (prefix reuse), then the last token
        if reused < p - 1 {
            for piece in r.prompt[reused..p - 1].chunks(4 * m.ub.max(1)) {
                if cancel.load(Ordering::SeqCst) { return Ok(self.cancelled(p, reused)); }
                m.prefill(h, piece, None)?;
            }
            self.cur.extend_from_slice(&r.prompt[reused..p - 1]);
            self.take_snapshot(p - 1)?;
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
        let mut n_probs_sent = 0usize;
        'outer: loop {
            for &t in &pending {
                if stops.contains(&t) { finish = "stop"; break 'outer; }
                out.push(t);
                bytes.extend(self.tk.token_bytes(t));
                if out.len() >= r.max_new { break; }
            }
            let text_now = String::from_utf8_lossy(&bytes[..valid_utf8_len(&bytes)]).into_owned();
            if let Some((cut, w)) = r.stops.iter().filter(|s| !s.is_empty()).filter_map(|s| text_now.find(s.as_str()).map(|i| (i, s))).min_by_key(|x| x.0) {
                stop_cut = Some(cut); stop_word = w.clone(); finish = "stop"; break;
            }
            if out.len() >= r.max_new { break; }
            // only EOG can follow a complete tool-call grammar: stop here (llama.cpp samples the EOG token next)
            if grammar.as_ref().map(|g| !g.awaiting && g.g.finished()).unwrap_or(false) { finish = "stop"; break; }
            // hold back text that may become a stop string (streaming)
            let hold = r.stops.iter().map(|s| partial_stop(&text_now, s)).max().unwrap_or(0);
            if !on_step(Step { text: &text_now[..text_now.len() - hold], probs: &probs[n_probs_sent..], n_tokens: out.len() }) || cancel.load(Ordering::SeqCst) {
                finish = "cancelled"; break;
            }
            n_probs_sent = probs.len();
            if pos >= m.ctx { break; }
            if r.test_delay_ms > 0 { std::thread::sleep(Duration::from_millis(r.test_delay_ms)); }
            let nd = if pos + self.spec.nd + 1 <= m.ctx { self.spec.nd } else { 0 };
            let (na, mut em) = self.spec.round(m, h, nd)?;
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
        if self.log { println!("request: prompt {p} tokens (reused {reused}), generated {} tokens, finish {finish}, drafted {dr} accepted {ac}, grammar {}",
                               out.len(), match &grammar { None => "off", Some(g) if g.awaiting => "not triggered", _ => "active" }); }
        Ok(GenOut { toks: out.clone(), text, finish, stop_word, probs,
            t: Timing { prompt_n: p - reused, cache_n: reused, prompt_ms, gen_n: out.len(), gen_ms, draft_n: dr, draft_acc: ac } })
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
        // the prompt was only partly prefilled: the device sequence no longer matches `cur`
        self.invalidate();
        self.cur.clear();
        GenOut { toks: vec![], text: String::new(), finish: "cancelled", stop_word: String::new(), probs: vec![],
                 t: Timing { prompt_n: p - reused, cache_n: reused, prompt_ms: 0.0, gen_n: 0, gen_ms: 0.0, draft_n: 0, draft_acc: 0 } }
    }
}

/// length of the longest suffix of text that is a proper prefix of the stop string
fn partial_stop(text: &str, stop: &str) -> usize {
    let (t, s) = (text.as_bytes(), stop.as_bytes());
    for l in (1..s.len().min(t.len() + 1)).rev() { if t[t.len() - l..] == s[..l] && text.is_char_boundary(text.len() - l) { return l; } }
    0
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

fn chat_job(e: &mut Engine, b: &Value, tx: &Sender<Out>, cancel: &AtomicBool) -> Result<()> {
    let stream = b.get("stream").and_then(|v| v.as_bool()).unwrap_or(false);
    if !b.get("messages").map(|m| m.is_array()).unwrap_or(false) { return Err(bad("'messages' is required")); }
    if let Some(t) = b.get("tools") { if !t.is_array() && !t.is_null() { return Err(bad("Expected 'tools' to be an array")); } }
    let gbnf = crate::grammar::request_gbnf(b).map_err(|x| bad(format!("{x:#}")))?;
    // tool text protection (as llama-server): special-token strings quoted in tool results / arguments stay text
    let marked = chat::render(&e.protect.body(b), true).map_err(|x| bad(format!("{x:#}")))?;
    let prompt = e.protect.encode(e.tk, &marked);
    let prompt_text = chat::unmark(&marked);
    let thinking = prompt_thinking(&prompt_text);
    let info = ToolsInfo::from_request(b);
    let mut grammar = match &gbnf { Some(g) => Some(ToolGrammar::new(g, e.trigger)?), None => None };
    // test hook (partial models never emit <tool_call>): grammar active from the first token
    if b.get("xtx_test_grammar_active").and_then(|v| v.as_bool()).unwrap_or(false) { if let Some(g) = grammar.as_mut() { g.awaiting = false; } }
    let max_new = max_new_of(b, &["max_completion_tokens", "max_tokens", "n_predict"]);
    let n_probs = n_probs_of(b, true)?;
    let req = GenReq { prompt, samp: sampling_of(b, &e.sh.defaults)?, max_new, stops: stops_of(b), ignore_eos: b.get("ignore_eos").and_then(|v| v.as_bool()).unwrap_or(false), n_probs, test_delay_ms: test_delay(b), learn: learn_of(b) };
    let id = format!("chatcmpl-{}", rand_id(32));
    let model = e.sh.model_name.clone();
    let created = now_s();
    let include_usage = b.pointer("/stream_options/include_usage").and_then(|v| v.as_bool()).unwrap_or(false);
    let chunk = |delta: Value, finish: Value| json!({"choices": [{"finish_reason": finish, "index": 0, "delta": delta}], "created": created, "id": id,
        "model": model, "system_fingerprint": "xtx", "object": "chat.completion.chunk"});
    let mut prev = Msg::default();
    let mut ids: Vec<String> = vec![];
    let mut first = true;
    let tk = e.tk;
    let res = e.generate(&req, grammar, cancel, |s| {
        if !stream { return true; }
        let mut sent = true;
        let msg = parse_msg(s.text, thinking, info.as_ref(), true);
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
    if res.finish == "cancelled" { e.n_cancel += 1; return Ok(()); }
    let fin = parse_msg(&res.text, thinking, info.as_ref(), false);
    let msg = if fin.failed && stream { let mut l = parse_msg(&res.text, thinking, info.as_ref(), true); l.failed = true; l } else { fin };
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
        if !res.probs.is_empty() { choice["logprobs"] = json!({"content": probs_json(e.tk, &res.probs)}); }
        let v = json!({"choices": [choice], "created": created, "model": model, "system_fingerprint": "xtx", "object": "chat.completion", "usage": usage, "id": id, "timings": res.t.json()});
        tx.send(Out::Done(200, v.to_string())).ok();
    }
    Ok(())
}

fn prompt_of(e: &Engine, b: &Value) -> Result<Vec<i32>> {
    let mut prompt = vec![];
    let mut add = |v: &Value| -> Result<()> {
        match v {
            Value::String(s) => prompt.extend(e.tk.encode(s, true)),
            Value::Number(n) => { let t = n.as_i64().unwrap_or(-1); if t < 0 || t as usize >= e.tk.n_vocab() { return Err(bad(format!("invalid token id {t}"))); } prompt.push(t as i32) }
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

fn completion_job(e: &mut Engine, b: &Value, tx: &Sender<Out>, cancel: &AtomicBool, oai: bool) -> Result<()> {
    let prompt = prompt_of(e, b)?;
    let max_new = max_new_of(b, &["n_predict", "max_tokens"]);
    let ignore_eos = b.get("ignore_eos").and_then(|v| v.as_bool()).unwrap_or(false);
    let req = GenReq { prompt, samp: sampling_of(b, &e.sh.defaults)?, max_new, stops: stops_of(b), ignore_eos, n_probs: n_probs_of(b, false)?, test_delay_ms: test_delay(b), learn: learn_of(b) };
    let stream = b.get("stream").and_then(|v| v.as_bool()).unwrap_or(false);
    let (id, created, model) = (format!("cmpl-{}", rand_id(32)), now_s(), e.sh.model_name.clone());
    let mut sent = 0usize;
    let tk = e.tk;
    let res = e.generate(&req, None, cancel, |s| {
        if !stream || s.text.len() <= sent { return true; }
        let d = &s.text[sent..];
        sent = s.text.len();
        let v = if oai { json!({"choices": [{"text": d, "index": 0, "logprobs": null, "finish_reason": null}], "created": created, "model": model, "object": "text_completion", "id": id}) }
                else { let mut v = json!({"content": d, "stop": false, "id_slot": 0}); if !s.probs.is_empty() { v["completion_probabilities"] = probs_json(tk, s.probs); } v };
        tx.send(Out::Chunk(v.to_string())).is_ok()
    })?;
    if res.finish == "cancelled" { e.n_cancel += 1; return Ok(()); }
    let rest = if stream { res.text.get(sent..).unwrap_or("").to_string() } else { res.text.clone() };
    let finish = if res.finish == "length" { "length" } else { "stop" };
    let v = if oai {
        let mut c = json!({"text": rest, "index": 0, "logprobs": null, "finish_reason": finish});
        if !res.probs.is_empty() && !stream { c["logprobs"] = json!({"content": probs_json(e.tk, &res.probs)}); }
        json!({"choices": [c], "created": created, "model": model, "system_fingerprint": "xtx", "object": "text_completion", "id": id,
               "usage": {"completion_tokens": res.toks.len(), "prompt_tokens": req.prompt.len(), "total_tokens": res.toks.len() + req.prompt.len()}, "timings": res.t.json()})
    } else {
        let mut v = json!({"content": rest, "tokens": if stream { json!([]) } else { json!(res.toks) }, "id_slot": 0, "stop": true, "model": model,
            "tokens_predicted": res.toks.len(), "tokens_evaluated": req.prompt.len(), "tokens_cached": res.t.cache_n,
            "stop_type": if res.finish == "length" { "limit" } else if !res.stop_word.is_empty() { "word" } else { "eos" }, "stopping_word": res.stop_word,
            "truncated": false, "timings": res.t.json()});
        if !res.probs.is_empty() && !stream { v["completion_probabilities"] = probs_json(e.tk, &res.probs); }
        v
    };
    if stream { tx.send(Out::Chunk(v.to_string())).ok(); tx.send(Out::Done(200, String::new())).ok(); } else { tx.send(Out::Done(200, v.to_string())).ok(); }
    Ok(())
}

// ------------------------------------------------------------------------------------------------ CLI
pub const SERVE_HELP: &str = "xtx serve: OpenAI-compatible server (llama-server --jinja -np 1 semantics). Flags (llama-server spelling accepted):
  -m, --model PATH            GGUF (Qwen3.6-35B-A3B qwen35moe; or the first positional argument)
  --host ADDR                 bind address (default 0.0.0.0; env LLAMA_ARG_HOST)
  --port N                    port (default 8080; env LLAMA_ARG_PORT)
  -a, --alias NAME            model name reported by /v1/models and responses (default: file name)
  -c, --ctx-size, --ctx N     context size, multiple of 256 (default 131072)
  -ub, --ubatch-size, --ub N  prefill ubatch (default 2048)
  -b, --batch-size N          accepted, prefill uses -ub
  --spec-draft-n-max, --mtp N MTP draft tokens per round, 0..4 (default 3); --spec-type draft-mtp|none
  --cache-ram MB              host RAM for the prompt cache (default 1024; 0 = off)
  --snapshots N               device prompt-cache snapshots (default 2, ~76 MB each, allocated at load)
  --budget-mb MB              VRAM guard for the model + buffers (default 22000): load fails above it
  --vram-limit-mb MB          refuse to start if the whole device uses more than MB after load (default 0 = off)
  --draft-vocab N             MTP draft steps use only N vocabulary rows of the LM head (default 0 = all, as llama.cpp).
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
                              start. Suggested: a mounted directory, e.g. /state/draft_vocab.counts (tools/xtx_serve.sh)
  -np, --parallel 1           only 1 slot is supported (requests queue)
  --kv-type f16|q8_0          KV cache type of K and V (default f16); q8_0 = llama.cpp q8_0 blocks (32 dims, f16 scale),
                              ~53% of the f16 VRAM. -ctk/--cache-type-k and -ctv/--cache-type-v set K and V separately
  --kv-rot on|off             Hadamard rotation of quantised K/V as llama.cpp (default on; env LLAMA_ATTN_ROT_DISABLE=1 = off)
  --jinja, -ngl N, -fa on, -lm dio      accepted for compatibility (xtx always behaves so)
  --log-requests              one line per request (sizes, finish, drafts; never content)
  --temp, --top-k, --top-p, --min-p, --repeat-penalty, --repeat-last-n   sampling defaults (else GGUF general.sampling.*, else llama.cpp defaults)
Endpoints: /v1/chat/completions, /completion, /v1/completions, /tokenize, /detokenize, /apply-template, /health, /v1/models, /props, /slots,
  GET /draft-vocab (adaptive draft vocabulary aggregates: n, coverage of the last 4096 generated tokens, rebuilds, last/max
  rebuild ms, half-life, counts), POST /draft-vocab/reload {\"file\": PATH} (ranked u32 id list as the new seed, re-rank now),
  POST /draft-vocab/reset (forget the counts, re-rank from the seed). Request field \"xtx_draft_learn\": false = not counted.";

fn argv(a: &[String], names: &[&str]) -> Option<String> {
    for (i, x) in a.iter().enumerate() { if names.contains(&x.as_str()) { return a.get(i + 1).cloned(); } }
    None
}
fn gguf_f(g: &Gguf, k: &str) -> Option<f32> { match g.kv.get(k) { Some(Val::F(x)) => Some(*x as f32), Some(Val::U(x)) => Some(*x as f32), Some(Val::I(x)) => Some(*x as f32), _ => None } }

/// xtx serve [-m] <gguf> [flags]   (see SERVE_HELP)
pub fn serve(a: &[String], _pos_model: &str) -> Result<()> {
    if flag(a, "--help") || flag(a, "-h") { println!("{SERVE_HELP}"); return Ok(()); }
    let path = argv(a, &["-m", "--model"]).or_else(|| a.get(2).filter(|s| !s.starts_with('-')).cloned()).context("model path (-m)")?;
    let host = argv(a, &["--host"]).or_else(|| std::env::var("LLAMA_ARG_HOST").ok()).unwrap_or_else(|| "0.0.0.0".into());
    let port: u16 = argv(a, &["--port"]).or_else(|| std::env::var("LLAMA_ARG_PORT").ok()).map(|v| v.parse()).transpose()?.unwrap_or(8080);
    let num = |names: &[&str], d: usize| -> Result<usize> { Ok(argv(a, names).map(|v| v.parse()).transpose().with_context(|| format!("{names:?}"))?.unwrap_or(d)) };
    let ctx = num(&["-c", "--ctx-size", "--ctx"], 131072)?;
    let ub = num(&["-ub", "--ubatch-size", "--ub"], 2048)?;
    let nd = num(&["--spec-draft-n-max", "--mtp", "--draft-max", "--draft"], 3)?;
    let cache_ram = num(&["--cache-ram", "-cram"], 1024)?;
    let nsnap = num(&["--snapshots"], 2)?;
    let budget = num(&["--budget-mb"], 22000)?;
    let vram_limit = num(&["--vram-limit-mb"], 0)?;
    if num(&["-np", "--parallel"], 1)? != 1 { bail!("xtx serves one slot (-np 1)"); }
    if let Some(t) = argv(a, &["--spec-type"]) { if t != "draft-mtp" && t != "none" { bail!("--spec-type {t}: only draft-mtp (MTP head) is supported"); } }
    let nd = if argv(a, &["--spec-type"]).as_deref() == Some("none") { 0 } else { nd };
    let log = flag(a, "--log-requests") || flag(a, "--log-prompts");
    let g = Gguf::open(&path)?;
    let tk = Tokenizer::from_gguf(&g)?;
    let name = argv(a, &["-a", "--alias"]).unwrap_or_else(|| std::path::Path::new(&path).file_name().unwrap().to_string_lossy().into_owned());
    // sampling defaults: flags > GGUF general.sampling.* > llama.cpp defaults
    let fs = |names: &[&str], key: &str, d: f32| -> f32 { argv(a, names).and_then(|v| v.parse().ok()).or_else(|| gguf_f(&g, key)).unwrap_or(d) };
    let defaults = Sampling { temp: fs(&["--temp"], "general.sampling.temp", 0.8), top_k: fs(&["--top-k"], "general.sampling.top_k", 40.0) as i32,
        top_p: fs(&["--top-p"], "general.sampling.top_p", 0.95), min_p: fs(&["--min-p"], "general.sampling.min_p", 0.05),
        rep: fs(&["--repeat-penalty"], "general.sampling.penalty_repeat", 1.0), freq: 0.0, pres: 0.0,
        last_n: fs(&["--repeat-last-n"], "general.sampling.penalty_last_n", 64.0) as i32, seed: 0 };
    let sh = Arc::new(Shared { tk: OnceLock::new(), model_name: name, ctx, info: Mutex::new(json!({})), state: AtomicU8::new(LOADING),
        queued: AtomicUsize::new(0), busy: AtomicBool::new(false), defaults, dv: Mutex::new(json!({"enabled": false})) });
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
    let dvn: usize = num(&["--draft-vocab"], 0)?;
    let adaptive = match argv(a, &["--draft-adaptive"]).as_deref() { None | Some("on") => true, Some("off") => false, Some(x) => bail!("--draft-adaptive {x}: on|off") };
    let mut dv: Option<crate::adapt::Adapt> = None;
    if dvn > 0 && dvn < m.c.vocab && adaptive && nd > 0 {
        let fnum = |n: &str, d: f64| -> Result<f64> { Ok(argv(a, &[n]).map(|v| v.parse::<f64>()).transpose().with_context(|| n.to_string())?.unwrap_or(d)) };
        let d = crate::adapt::Cfg::default();
        let cfg = crate::adapt::Cfg { n: dvn, adaptive: true, halflife: fnum("--draft-halflife", d.halflife)?.max(1.0),
            rebuild_every: fnum("--draft-rebuild-every", d.rebuild_every)?.max(1.0), prompt_w: fnum("--draft-prompt-weight", d.prompt_w)?,
            prior: fnum("--draft-prior", d.prior)?, cov_drop: fnum("--draft-cov-drop", d.cov_drop)?,
            save_every: fnum("--draft-state-every", d.save_every)?.max(1.0), state: argv(a, &["--draft-vocab-state"]) };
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
    let mut spec = Spec::new(&m, &h, nd)?;
    // capture the round graphs now so that their memory is part of the load-time figure
    if spec.graphs { m.reset(&h)?; let _ = spec.round(&m, &h, nd); let _ = spec.round(&m, &h, 0); m.reset(&h)?; }
    // the prompt-cache snapshot pool: fixed device memory, allocated here once (never freed or reallocated)
    let mut snaps = vec![];
    for _ in 0..nsnap {
        snaps.push(DevSnap { pos: 0, valid: false, conv: h.alloc(m.n_gdn.max(1) * RING * 8192 * 4)?, state: h.alloc(m.n_gdn.max(1) * GSTATE * 4)?, pend: vec![], used: 0 });
    }
    let used_load = total - h.mem_info()?.0;
    println!("VRAM after load: device used {} MB, xtx {} MB (incl. {nsnap} prompt-cache snapshots)", used_load >> 20, (used_load - (total - free0)) >> 20);
    if vram_limit > 0 && (used_load >> 20) > vram_limit { bail!("device VRAM after load {} MB > --vram-limit-mb {vram_limit}", used_load >> 20); }
    let eog = tk.eog_ids();
    let gv = GVocab::new(tk.pieces(), &eog);
    let trigger = tk.id("<tool_call>").context("vocabulary has no <tool_call> token")?;
    *sh.info.lock().unwrap() = json!({"vram_before_load_mb": (total - free0) >> 20, "vram_after_load_mb": used_load >> 20,
        "xtx_vram_after_load_mb": (used_load - (total - free0)) >> 20, "mtp": nd, "ctx": ctx, "ub": ub, "snapshots": nsnap, "cache_ram_mb": cache_ram,
        "kv_type_k": crate::prefill::KvFmt::name(m.kv.kq8), "kv_type_v": crate::prefill::KvFmt::name(m.kv.vq8), "kv_rot": m.kv.krot || m.kv.vrot,
        "decode_attn": m.pk.dec_attn,
        "draft_vocab": m.dhead.borrow().as_ref().map(|d| d.n).unwrap_or(m.draft_vocab.get()), "draft_vocab_ranked": m.dhead.borrow().is_some(),
        "draft_full_steps": m.draft_full_steps.get(), "draft_vocab_adaptive": dv.is_some()});
    let protect = chat::Protect::new(&tk, g.get_s("tokenizer.chat_template").unwrap_or(""));
    let mut e = Engine { m: &m, h: &h, tk: &tk, spec, gv, trigger, protect, cur: vec![], snaps, host: vec![], host_budget: cache_ram << 20, clock: 0, eog,
        vram_base: total - free0, vram_peak: used_load, total, sh: sh.clone(), log, n_req: 0, n_fixups: 0, n_rollbacks: 0, n_cancel: 0, n_err: 0, dv };
    unsafe { signal(15, on_signal); signal(2, on_signal); }
    sh.state.store(READY, Ordering::SeqCst);
    println!("xtx serve: ready (ctx {ctx}, ub {ub}, mtp {nd}, KV {}, prompt cache: {nsnap} device snapshots + {cache_ram} MB host RAM)", m.kv.describe());
    let shutdown = |e: &mut Engine| -> ! {
        if let Some(dv) = e.dv.as_mut() { if dv.cfg.state.is_some() { match dv.save() { Ok(()) => println!("draft vocab: state saved"), Err(x) => println!("draft vocab: state not saved: {x:#}") } } }
        println!("xtx serve: stopping (signal)");
        std::process::exit(0);
    };
    loop {
        if STOP.load(Ordering::SeqCst) { shutdown(&mut e); }
        let job = match jrx.recv_timeout(Duration::from_millis(250)) { Ok(j) => j, Err(RecvTimeoutError::Timeout) => continue, Err(RecvTimeoutError::Disconnected) => break };
        sh.queued.fetch_sub(1, Ordering::SeqCst);
        if matches!(job.kind, Kind::DvReload | Kind::DvReset) {
            let (code, body) = e.dv_admin(job.kind, &job.body);
            job.tx.send(Out::Done(code, body)).ok();
            continue;
        }
        if job.cancel.load(Ordering::SeqCst) { e.n_cancel += 1; continue; }
        sh.busy.store(true, Ordering::SeqCst);
        e.n_req += 1;
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| match job.kind {
            Kind::Chat => chat_job(&mut e, &job.body, &job.tx, &job.cancel),
            Kind::Native => completion_job(&mut e, &job.body, &job.tx, &job.cancel, false),
            Kind::OaiText => completion_job(&mut e, &job.body, &job.tx, &job.cancel, true),
            Kind::DvReload | Kind::DvReset => Ok(()),
        }));
        let r = match r { Ok(r) => r, Err(p) => Err(anyhow::anyhow!("internal error: {}", p.downcast_ref::<String>().cloned().or_else(|| p.downcast_ref::<&str>().map(|s| s.to_string())).unwrap_or_default())) };
        if let Err(err) = r {
            let (code, body) = match err.downcast_ref::<ReqError>() {
                Some(re) => { let mut v = json!({"error": {"code": re.code, "message": re.msg, "type": re.ty}}); if let Value::Object(x) = &re.extra { for (k, val) in x { v["error"][k] = val.clone(); } } (re.code, v.to_string()) }
                None => (500, err_of(500, &format!("{err:#}"))),
            };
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
        e.dv_maintain();
        sh.busy.store(false, Ordering::SeqCst);
        let now = total - h.mem_info().map(|x| x.0).unwrap_or(0);
        e.vram_peak = e.vram_peak.max(now);
        let mut info = sh.info.lock().unwrap();
        info["vram_now_mb"] = json!(now >> 20);
        info["vram_peak_mb"] = json!(e.vram_peak >> 20);
        info["xtx_vram_now_mb"] = json!(now.saturating_sub(e.vram_base) >> 20);
        info["xtx_vram_peak_mb"] = json!(e.vram_peak.saturating_sub(e.vram_base) >> 20);
        info["host_cache_mb"] = json!(e.host_bytes() >> 20);
        info["requests"] = json!(e.n_req); info["cancelled"] = json!(e.n_cancel); info["errors"] = json!(e.n_err); info["grammar_fixups"] = json!(e.n_fixups); info["grammar_rollbacks"] = json!(e.n_rollbacks);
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

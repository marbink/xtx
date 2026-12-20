//! `xtx serve` statistics: GET /stats (one self-contained HTML page, src/stats.html) and GET /stats.json (aggregates only,
//! never prompt or response text). The engine thread pushes one small fixed-size record per finished request into a
//! bounded ring (RING_CAP records, behind a Mutex taken once per request); during the generation it only adds integers to
//! a per-request accumulator in the engine (GenRec). Everything else (percentiles, sysfs / procfs reads, the profile
//! kernel table) is computed by the HTTP thread that answers /stats.json, never on the engine thread.
use serde_json::{json, Value};
use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

/// records kept (the last RING_CAP requests); the JSON carries them as compact columns
pub const RING_CAP: usize = 1000;
/// full records in the "last" table
pub const LAST_N: usize = 20;
/// kernels per profile segment in the diagnostics table
const TOP_KERNELS: usize = 12;
pub const PAGE: &str = include_str!("stats.html");

/// speculative rounds of one request: index 0 = MTP drafts, 1 = n-gram drafts (Qwen4 XTX_Q4_NGRAM)
#[derive(Clone, Copy, Default, Debug, PartialEq)]
pub struct SpecAcc {
    pub rounds: [u32; 2],
    pub drafted: [u32; 2],
    pub accepted: [u32; 2],
    /// rounds per accepted draft count (0..=7)
    pub acc_hist: [[u32; 8]; 2],
    /// MTP rounds per draft count chosen (the draft-count policy / gate decisions)
    pub nd_hist: [u32; 8],
}
impl SpecAcc {
    /// one verify round: nd drafts, na accepted (host integers only)
    #[inline]
    pub fn round(&mut self, ngram: bool, nd: usize, na: usize) {
        let i = ngram as usize;
        self.rounds[i] += 1;
        self.drafted[i] += nd as u32;
        self.accepted[i] += na as u32;
        self.acc_hist[i][na.min(7)] += 1;
        if !ngram { self.nd_hist[nd.min(7)] += 1; }
    }
    fn add(&mut self, o: &SpecAcc) {
        for i in 0..2 {
            self.rounds[i] += o.rounds[i]; self.drafted[i] += o.drafted[i]; self.accepted[i] += o.accepted[i];
            for k in 0..8 { self.acc_hist[i][k] += o.acc_hist[i][k]; }
        }
        for k in 0..8 { self.nd_hist[k] += o.nd_hist[k]; }
    }
    fn total_rounds(&self) -> u32 { self.rounds[0] + self.rounds[1] }
    fn json(&self) -> Value {
        let one = |i: usize| json!({"rounds": self.rounds[i], "drafted": self.drafted[i], "accepted": self.accepted[i],
            "accept_pct": pct(self.accepted[i] as f64, self.drafted[i] as f64),
            "tokens_per_round": if self.rounds[i] > 0 { json!(r2((self.accepted[i] + self.rounds[i]) as f64 / self.rounds[i] as f64)) } else { Value::Null },
            "acc_hist": self.acc_hist[i]});
        let r = self.total_rounds();
        json!({"mtp": one(0), "ngram": one(1), "ngram_round_pct": pct(self.rounds[1] as f64, r as f64), "nd_hist": self.nd_hist,
               "tokens_per_round": if r > 0 { json!(r2((self.accepted[0] + self.accepted[1] + r) as f64 / r as f64)) } else { Value::Null }})
    }
}

/// what the engine knows about the request it just ran (reset at the start of each generation)
#[derive(Clone, Copy, Default, Debug)]
pub struct GenRec {
    pub done: bool,
    pub prompt_tot: u32, pub new_n: u32, pub cache_n: u32, pub gen_n: u32,
    pub prompt_ms: f32, pub gen_ms: f32,
    pub draft_n: u32, pub draft_acc: u32,
    pub finish: &'static str,
    pub sp: SpecAcc,
}
impl GenRec {
    pub fn fin(&mut self, prompt_tot: usize, t: &super::http::Timing, finish: &'static str) {
        self.done = true;
        self.prompt_tot = prompt_tot as u32; self.new_n = t.prompt_n as u32; self.cache_n = t.cache_n as u32; self.gen_n = t.gen_n as u32;
        self.prompt_ms = t.prompt_ms as f32; self.gen_ms = t.gen_ms as f32; self.draft_n = t.draft_n as u32; self.draft_acc = t.draft_acc as u32;
        self.finish = finish;
    }
}

/// one finished request (fixed size, no text)
#[derive(Clone, Copy, Debug)]
pub struct Rec {
    pub id: u64, pub t_end: f64, pub kind: &'static str,
    /// HTTP status of the job (200, 4xx, 5xx); cancelled = the client left
    pub status: u16, pub cancelled: bool,
    pub queue_ms: f32, pub total_ms: f32,
    /// where the prompt cache resumed from: end | anchor | host | miss | "" (no generation)
    pub cache_src: &'static str,
    pub g: GenRec,
}
impl Rec {
    pub fn new(kind: &'static str, status: u16, cancelled: bool, queue_ms: f64, total_ms: f64, cache_src: &'static str, g: GenRec) -> Rec {
        Rec { id: 0, t_end: unix_f(), kind, status, cancelled: cancelled || g.finish == "cancelled", queue_ms: queue_ms as f32, total_ms: total_ms as f32, cache_src, g }
    }
    fn pp_tps(&self) -> Option<f64> { (self.g.prompt_ms > 0.0 && self.g.new_n > 0).then(|| 1e3 * self.g.new_n as f64 / self.g.prompt_ms as f64) }
    fn tg_tps(&self) -> Option<f64> { (self.g.gen_ms > 0.0 && self.g.gen_n > 1).then(|| 1e3 * self.g.gen_n as f64 / self.g.gen_ms as f64) }
    fn ttft_ms(&self) -> Option<f64> { (self.g.done && self.g.prompt_ms > 0.0).then(|| self.queue_ms as f64 + self.g.prompt_ms as f64) }
    fn round_ms(&self) -> Option<f64> { let r = self.g.sp.total_rounds(); (r > 0 && self.g.gen_ms > 0.0).then(|| self.g.gen_ms as f64 / r as f64) }
    fn reuse_pct(&self) -> Option<f64> { (self.g.prompt_tot > 0).then(|| 100.0 * self.g.cache_n as f64 / self.g.prompt_tot as f64) }
    fn ok(&self) -> bool { self.status == 200 && !self.cancelled }
    fn json(&self) -> Value {
        json!({"id": self.id, "t": r2(self.t_end), "kind": self.kind, "status": self.status, "cancelled": self.cancelled, "finish": self.g.finish,
            "queue_ms": r1(self.queue_ms as f64), "prompt_ms": r1(self.g.prompt_ms as f64), "gen_ms": r1(self.g.gen_ms as f64), "total_ms": r1(self.total_ms as f64),
            "ttft_ms": self.ttft_ms().map(r1), "pp_tps": self.pp_tps().map(r1), "tg_tps": self.tg_tps().map(r2),
            "prompt_n": self.g.prompt_tot, "new_n": self.g.new_n, "cache_n": self.g.cache_n, "reuse_pct": self.reuse_pct().map(r1), "gen_n": self.g.gen_n,
            "cache_src": self.cache_src, "draft_n": self.g.draft_n, "draft_acc": self.g.draft_acc, "rounds": self.g.sp.total_rounds(), "round_ms": self.round_ms().map(r2)})
    }
}

#[derive(Default)]
pub struct Ring {
    buf: VecDeque<Rec>,
    next_id: u64,
    /// since start: requests, ok, cancelled, 4xx, 5xx, prompt tokens, reused tokens, generated tokens
    pub n: [u64; 8],
    /// since start: speculative rounds (all requests)
    pub sp_all: SpecAcc,
}
impl Ring {
    pub fn push(&mut self, mut r: Rec) {
        r.id = self.next_id; self.next_id += 1;
        self.n[0] += 1;
        if r.cancelled { self.n[2] += 1; } else if r.status >= 500 { self.n[4] += 1; } else if r.status >= 400 { self.n[3] += 1; } else { self.n[1] += 1; }
        self.n[5] += r.g.prompt_tot as u64; self.n[6] += r.g.cache_n as u64; self.n[7] += r.g.gen_n as u64;
        self.sp_all.add(&r.g.sp);
        if self.buf.len() == RING_CAP { self.buf.pop_front(); }
        self.buf.push_back(r);
    }
    #[cfg(test)]
    pub fn len(&self) -> usize { self.buf.len() }
    /// aggregates over the ring, per-request columns for the charts, the last LAST_N records
    pub fn json(&self) -> Value {
        let ok: Vec<&Rec> = self.buf.iter().filter(|r| r.ok() && r.g.done).collect();
        let col = |f: &dyn Fn(&Rec) -> Option<f64>| -> Vec<f64> { ok.iter().filter_map(|r| f(r)).collect() };
        let mut fin = serde_json::Map::new();
        for r in &self.buf {
            let k = if r.cancelled { "cancelled" } else if r.status != 200 { "error" } else if r.g.finish.is_empty() { "none" } else { r.g.finish };
            let e = fin.entry(k).or_insert(json!(0)); *e = json!(e.as_u64().unwrap_or(0) + 1);
        }
        let mut src = serde_json::Map::new();
        for r in ok.iter().filter(|r| !r.cache_src.is_empty()) { let e = src.entry(r.cache_src).or_insert(json!(0)); *e = json!(e.as_u64().unwrap_or(0) + 1); }
        let mut sp = SpecAcc::default();
        for r in &ok { sp.add(&r.g.sp); }
        let (pt, ct): (u64, u64) = ok.iter().fold((0, 0), |a, r| (a.0 + r.g.prompt_tot as u64, a.1 + r.g.cache_n as u64));
        let hits: Vec<f64> = ok.iter().filter(|r| r.g.cache_n > 0).map(|r| r.g.cache_n as f64).collect();
        let summary = json!({"window": self.buf.len(), "ok": ok.len(),
            "pp_tps": dist(col(&|r| r.pp_tps())), "tg_tps": dist(col(&|r| r.tg_tps())), "ttft_ms": dist(col(&|r| r.ttft_ms())),
            "queue_ms": dist(col(&|r| Some(r.queue_ms as f64))), "prompt_ms": dist(col(&|r| Some(r.g.prompt_ms as f64))),
            "total_ms": dist(col(&|r| Some(r.total_ms as f64))),
            "prompt_n": dist(col(&|r| Some(r.g.prompt_tot as f64))), "new_n": dist(col(&|r| Some(r.g.new_n as f64))),
            "cache_n": dist(col(&|r| Some(r.g.cache_n as f64))), "gen_n": dist(col(&|r| Some(r.g.gen_n as f64))),
            "reuse_pct": pct(ct as f64, pt as f64), "reused_prefix_mean": if hits.is_empty() { Value::Null } else { json!(r1(hits.iter().sum::<f64>() / hits.len() as f64)) },
            "finish": fin, "cache_src": src});
        let mut spec = sp.json();
        spec["round_ms"] = dist(col(&|r| r.round_ms()));
        let dev: (u64, u64) = ok.iter().fold((0, 0), |a, r| (a.0 + r.g.draft_n as u64, a.1 + r.g.draft_acc as u64));
        spec["device_counters"] = json!({"draft_n": dev.0, "draft_acc": dev.1, "accept_pct": pct(dev.1 as f64, dev.0 as f64)});
        spec["since_start"] = self.sp_all.json();
        // columns over every record (null where a value does not exist, e.g. an error)
        let c = |f: &dyn Fn(&Rec) -> Option<f64>| -> Value { Value::Array(self.buf.iter().map(|r| f(r).map(|x| json!(r2(x))).unwrap_or(Value::Null)).collect()) };
        let series = json!({
            "id": self.buf.iter().map(|r| r.id).collect::<Vec<_>>(), "t": c(&|r| Some(r.t_end)),
            "status": self.buf.iter().map(|r| if r.cancelled { 0 } else { r.status }).collect::<Vec<_>>(),
            "pp_tps": c(&|r| r.pp_tps()), "tg_tps": c(&|r| r.tg_tps()), "ttft_ms": c(&|r| r.ttft_ms()), "queue_ms": c(&|r| Some(r.queue_ms as f64)), "total_ms": c(&|r| Some(r.total_ms as f64)),
            "prompt_ms": c(&|r| r.g.done.then_some(r.g.prompt_ms as f64)), "prompt_n": c(&|r| r.g.done.then_some(r.g.prompt_tot as f64)),
            "new_n": c(&|r| r.g.done.then_some(r.g.new_n as f64)), "cache_n": c(&|r| r.g.done.then_some(r.g.cache_n as f64)),
            "gen_n": c(&|r| r.g.done.then_some(r.g.gen_n as f64)), "reuse_pct": c(&|r| if r.g.done { r.reuse_pct() } else { None }),
            "mtp_accept_pct": c(&|r| (r.g.sp.drafted[0] > 0).then(|| 100.0 * r.g.sp.accepted[0] as f64 / r.g.sp.drafted[0] as f64)),
            "tokens_per_round": c(&|r| { let n = r.g.sp.total_rounds(); (n > 0).then(|| (r.g.sp.accepted[0] + r.g.sp.accepted[1] + n) as f64 / n as f64) }),
            "round_ms": c(&|r| r.round_ms())});
        let last: Vec<Value> = self.buf.iter().rev().take(LAST_N).map(|r| r.json()).collect();
        let n = &self.n;
        json!({"totals": {"requests": n[0], "ok": n[1], "cancelled": n[2], "client_errors": n[3], "errors": n[4], "prompt_tokens": n[5],
                          "cache_tokens": n[6], "gen_tokens": n[7], "reuse_pct": pct(n[6] as f64, n[5] as f64)},
               "summary": summary, "spec": spec, "series": series, "last": last})
    }
}

/// shared between the engine thread (push, set_eng) and the HTTP threads (json)
pub struct Stats {
    pub t0: Instant,
    load_ms: AtomicU64,
    pub ring: Mutex<Ring>,
    /// engine-side numbers published between requests (context in use, host cache pages, ...)
    pub eng: Mutex<Value>,
    /// the server configuration (flags), set once at load
    pub cfg: Mutex<Value>,
    /// parsed kernel table of the last profile file: (path, mtime, table)
    prof_cache: Mutex<Option<(String, SystemTime, Value)>>,
    build: std::sync::OnceLock<Value>,
}
impl Default for Stats { fn default() -> Self { Stats::new() } }
impl Stats {
    pub fn new() -> Stats {
        Stats { t0: Instant::now(), load_ms: AtomicU64::new(0), ring: Mutex::new(Ring::default()), eng: Mutex::new(json!({})), cfg: Mutex::new(json!({})),
                prof_cache: Mutex::new(None), build: std::sync::OnceLock::new() }
    }
    pub fn loaded(&self) { self.load_ms.store(self.t0.elapsed().as_millis() as u64, Ordering::Relaxed); }
    pub fn push(&self, r: Rec) { self.ring.lock().unwrap().push(r); }
    /// the whole /stats.json document (HTTP thread)
    pub fn json(&self, sh: &super::http::Shared) -> Value {
        let mut v = self.ring.lock().unwrap().json();
        let state = match sh.state.load(Ordering::SeqCst) { super::http::LOADING => "loading", super::http::READY => "ready", _ => "fatal" };
        let info = sh.info.lock().unwrap().clone();
        let load_ms = self.load_ms.load(Ordering::Relaxed);
        v["schema"] = json!("xtx-stats/1");
        v["now"] = json!(r2(unix_f()));
        v["server"] = json!({"model": sh.model_name, "state": state, "uptime_s": r1(self.t0.elapsed().as_secs_f64()),
            "load_s": if load_ms > 0 { json!(load_ms as f64 / 1e3) } else { Value::Null }, "busy": sh.busy.load(Ordering::SeqCst),
            "queued": sh.queued.load(Ordering::SeqCst), "np": sh.np, "active_slots": sh.active_slots.load(Ordering::SeqCst),
            "ctx": sh.ctx, "ring_cap": RING_CAP});
        v["config"] = self.cfg.lock().unwrap().clone();
        v["build"] = self.build.get_or_init(build_info).clone();
        v["switches"] = switches();
        let gpu_list = gpus();
        let eng = self.eng.lock().unwrap().clone();
        let mut mem = json!({"ctx": sh.ctx, "ctx_used": eng.get("ctx_used").cloned().unwrap_or(Value::Null), "rss_mb": proc_kb("VmRSS:") >> 10,
            "rss_anon_mb": proc_kb("RssAnon:") >> 10, "vm_hwm_mb": proc_kb("VmHWM:") >> 10});
        for k in ["vram_before_load_mb", "vram_after_load_mb", "xtx_vram_after_load_mb", "vram_now_mb", "vram_peak_mb", "xtx_vram_now_mb", "xtx_vram_peak_mb",
                  "host_cache_mb", "rss_anon_after_load_mb", "cache_ram_mb"] {
            if let Some(x) = info.get(k) { mem[k] = x.clone(); }
        }
        if let Some(g0) = gpu_list.get(0) {
            for k in ["vram_total_mb", "vram_used_mb", "vram_free_mb"] {
                if let Some(x) = g0.get(k).filter(|x| !x.is_null()) { mem[k] = x.clone(); }
            }
        }
        if let Value::Object(hr) = host_ram() {
            for (k, x) in hr {
                if !x.is_null() { mem[k] = x; }
            }
        }
        v["memory"] = mem;
        if let Some(kp) = eng.get("kv_pool").filter(|x| !x.is_null()) {
            v["kv_pool"] = kp.clone();
        }
        let mut cache = info.get("prompt_cache").cloned().unwrap_or(json!({}));
        if let Value::Object(e) = &eng { for (k, x) in e { if k.starts_with("host_") || k.starts_with("cache_") { cache[k] = x.clone(); } } }
        v["cache"] = cache;
        v["engine"] = json!({"requests": info.get("requests"), "cancelled": info.get("cancelled"), "errors": info.get("errors"),
            "grammar_fixups": info.get("grammar_fixups"), "grammar_rollbacks": info.get("grammar_rollbacks"), "ngram": info.get("ngram"),
            "kv_type_k": info.get("kv_type_k"), "kv_type_v": info.get("kv_type_v"), "decode_attn": info.get("decode_attn"), "mtp_adaptive": info.get("mtp_adaptive"),
            "draft_vocab": info.get("draft_vocab"), "kv_kb_per_token": info.get("kv_kb_per_token")});
        v["gpu"] = gpu_list;
        let prof = sh.prof.lock().unwrap().clone();
        v["profile"] = json!({"status": prof, "kernels": self.prof_kernels(&prof)});
        v
    }
    /// top kernels per segment of the last written profile (parsed once per file, on the HTTP thread)
    fn prof_kernels(&self, st: &Value) -> Value {
        let Some(path) = st.get("last_file").and_then(|p| p.as_str()) else { return Value::Null };
        let Ok(mt) = std::fs::metadata(path).and_then(|m| m.modified()) else { return Value::Null };
        let mut c = self.prof_cache.lock().unwrap();
        if let Some((p, t, v)) = c.as_ref() { if p == path && *t == mt { return v.clone(); } }
        let v = std::fs::read(path).ok().and_then(|b| serde_json::from_slice::<Value>(&b).ok()).map(|j| kernel_table(&j, path)).unwrap_or(Value::Null);
        *c = Some((path.to_string(), mt, v.clone()));
        v
    }
}

/// {file, segments: [{seg, kernels: [{name, us, share, launches, gbs}]}]} from a profile JSON ("kernels": seg -> sorted list)
pub fn kernel_table(j: &Value, path: &str) -> Value {
    let Some(o) = j.get("kernels").and_then(|k| k.as_object()) else { return Value::Null };
    let segs: Vec<Value> = o.iter().map(|(seg, l)| {
        let ks: Vec<Value> = l.as_array().map(|a| a.iter().take(TOP_KERNELS).map(|k| json!({"name": k.get("name"), "us": k.get("us"), "share": k.get("share"),
            "launches": k.get("launches"), "gbs": k.get("gbs")})).collect()).unwrap_or_default();
        json!({"seg": seg, "kernels": ks})
    }).collect();
    json!({"file": std::path::Path::new(path).file_name().map(|f| f.to_string_lossy().into_owned()), "segments": segs})
}

// ------------------------------------------------------------------------------------------------ helpers
fn unix_f() -> f64 { SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs_f64()).unwrap_or(0.0) }
fn r1(x: f64) -> f64 { (x * 10.0).round() / 10.0 }
fn r2(x: f64) -> f64 { (x * 100.0).round() / 100.0 }
fn pct(a: f64, b: f64) -> Value { if b > 0.0 { json!(r1(100.0 * a / b)) } else { Value::Null } }
/// nearest-rank percentile of a sorted slice
fn pctl(s: &[f64], q: f64) -> f64 { s[((q * s.len() as f64).ceil() as usize).clamp(1, s.len()) - 1] }
/// {n, mean, p50, p95, p90, max} of the values (null fields when empty)
pub fn dist(mut v: Vec<f64>) -> Value {
    v.retain(|x| x.is_finite());
    if v.is_empty() { return json!({"n": 0}); }
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    json!({"n": v.len(), "mean": r2(v.iter().sum::<f64>() / v.len() as f64), "p50": r2(pctl(&v, 0.5)), "p90": r2(pctl(&v, 0.9)),
           "p95": r2(pctl(&v, 0.95)), "min": r2(v[0]), "max": r2(v[v.len() - 1])})
}
fn proc_kb(key: &str) -> u64 {
    std::fs::read_to_string("/proc/self/status").ok().and_then(|s| s.lines().find(|l| l.starts_with(key))
        .and_then(|l| l.split_whitespace().nth(1)).and_then(|v| v.parse().ok())).unwrap_or(0)
}
fn parse_meminfo(s: &str) -> Value {
    let get = |key: &str| -> Option<u64> {
        s.lines().find(|l| l.starts_with(key)).and_then(|l| l.split_whitespace().nth(1)).and_then(|v| v.parse::<u64>().ok())
    };
    let total = get("MemTotal:");
    let free = get("MemFree:");
    let available = get("MemAvailable:").or(free);
    let cached = get("Cached:");
    let swap_tot = get("SwapTotal:");
    let swap_free = get("SwapFree:");
    let used = total.zip(available).map(|(t, a)| t.saturating_sub(a));
    let swap_used = swap_tot.zip(swap_free).map(|(t, f)| t.saturating_sub(f));
    json!({
        "ram_total_mb": total.map(|x| x >> 10),
        "ram_used_mb": used.map(|x| x >> 10),
        "ram_available_mb": available.map(|x| x >> 10),
        "ram_free_mb": free.map(|x| x >> 10),
        "ram_cached_mb": cached.map(|x| x >> 10),
        "swap_total_mb": swap_tot.map(|x| x >> 10),
        "swap_used_mb": swap_used.map(|x| x >> 10),
    })
}
fn host_ram() -> Value {
    std::fs::read_to_string("/proc/meminfo").map(|s| parse_meminfo(&s)).unwrap_or_else(|_| json!({}))
}
fn rd(p: &std::path::Path) -> Option<u64> { std::fs::read_to_string(p).ok().and_then(|s| s.trim().parse().ok()) }
fn rds(p: &std::path::Path) -> Option<String> { std::fs::read_to_string(p).ok().map(|s| s.trim().to_string()) }

/// every DRM card with VRAM counters (largest VRAM first): VRAM, busy %, hwmon temperatures / power / clocks / fan
pub fn gpus() -> Value {
    let mut v: Vec<(u64, Value)> = vec![];
    let Ok(rd_dir) = std::fs::read_dir("/sys/class/drm") else { return json!([]) };
    for e in rd_dir.flatten() {
        let name = e.file_name().to_string_lossy().into_owned();
        if !name.starts_with("card") || name.contains('-') { continue; }
        let d = e.path().join("device");
        let Some(total) = rd(&d.join("mem_info_vram_total")) else { continue };
        let used = rd(&d.join("mem_info_vram_used"));
        let free = used.map(|u| total.saturating_sub(u));
        let mut g = json!({"card": name, "vram_total_mb": total >> 20, "vram_used_mb": used.map(|x| x >> 20),
                           "vram_free_mb": free.map(|x| x >> 20), "busy_pct": rd(&d.join("gpu_busy_percent"))});
        if let Some(hw) = std::fs::read_dir(d.join("hwmon")).ok().and_then(|mut i| i.next()).and_then(|x| x.ok()).map(|x| x.path()) {
            let mut temps = serde_json::Map::new();
            for i in 1..=4 {
                if let Some(t) = rd(&hw.join(format!("temp{i}_input"))) {
                    let l = rds(&hw.join(format!("temp{i}_label"))).unwrap_or_else(|| format!("temp{i}"));
                    temps.insert(l, json!(t as f64 / 1e3));
                }
            }
            g["temp_c"] = Value::Object(temps);
            g["power_w"] = json!(rd(&hw.join("power1_average")).or_else(|| rd(&hw.join("power1_input"))).map(|x| r1(x as f64 / 1e6)));
            g["power_cap_w"] = json!(rd(&hw.join("power1_cap")).map(|x| r1(x as f64 / 1e6)));
            g["sclk_mhz"] = json!(rd(&hw.join("freq1_input")).map(|x| x / 1_000_000));
            g["mclk_mhz"] = json!(rd(&hw.join("freq2_input")).map(|x| x / 1_000_000));
            g["fan_rpm"] = json!(rd(&hw.join("fan1_input")));
        }
        v.push((total, g));
    }
    v.sort_by(|a, b| b.0.cmp(&a.0));
    Value::Array(v.into_iter().map(|x| x.1).collect())
}

/// the optimisation switches: every XTX_* variable set in the process environment, plus the effective value of the
/// important ones (same parsing and defaults as the code that reads them)
pub fn switches() -> Value {
    let mut set: Vec<(String, String)> = std::env::vars().filter(|(k, _)| k.starts_with("XTX_")).collect();
    set.sort();
    let env = |k: &str| std::env::var(k).ok();
    let onoff = |k: &str| -> (String, &'static str) { (if env(k).map(|v| v != "0").unwrap_or(true) { "on" } else { "off" }.to_string(), "on") };
    let flag_s = |b: bool| -> (String, &'static str) { (if b { "on" } else { "off" }.to_string(), "on") };
    let mut eff = vec![];
    // q4model.rs wmmaf: XTX_Q4_WMMAF (parse, default 2), XTX_Q4_WMMAF_MASK (default 7)
    eff.push(("XTX_Q4_WMMAF", (env("XTX_Q4_WMMAF").and_then(|v| v.parse::<i64>().ok()).unwrap_or(2).to_string(), "2")));
    eff.push(("XTX_Q4_WMMAF_MASK", (env("XTX_Q4_WMMAF_MASK").and_then(|v| v.parse::<i64>().ok()).unwrap_or(7).to_string(), "7")));
    // q4model.rs pfsel_min: unparsable = off (exact mask path everywhere), default 2048
    let pfsel = crate::models::qwen4::model::pfsel_min();
    eff.push(("XTX_Q4_PFSEL", (if pfsel == usize::MAX { "off".into() } else { pfsel.to_string() }, "2048")));
    eff.push(("XTX_Q4_FDXFUSE", flag_s(crate::models::qwen4::big4::fdxfuse_on())));
    eff.push(("XTX_Q4_IDX_WMMA", (crate::models::qwen4::big4::idx_wmma_mode().to_string(), "1")));
    eff.push(("XTX_Q4_GDN_PRE8H", flag_s(crate::models::qwen4::big4::gdn_pre8h_on())));
    eff.push(("XTX_Q4_GDN_WY", flag_s(crate::models::qwen4::big4::gdn_wy_on())));
    eff.push(("XTX_Q4_HC_F16", flag_s(crate::models::qwen4::big4::hc_f16_on())));
    eff.push(("XTX_Q4_MOE_PERSIST", flag_s(crate::models::qwen4::big4::moe_persist_on())));
    eff.push(("XTX_Q4_MOE_LPT", flag_s(crate::models::qwen4::big4::moe_lpt_on())));
    let f16epi = crate::core::prefill::f16epi_mask();
    eff.push(("XTX_Q4_F16EPI", (match f16epi { 0 => "off".into(), 7 => "all".into(), m => m.to_string() }, "all")));
    eff.push(("XTX_Q4_SWIGLU_EPI", onoff("XTX_Q4_SWIGLU_EPI")));
    eff.push(("XTX_Q4_QSAFUSE", flag_s(crate::models::qwen4::model::qsafuse_on())));
    eff.push(("XTX_Q4_INGEST_TRIM", onoff("XTX_Q4_INGEST_TRIM")));
    eff.push(("XTX_Q4_PLE_PIPE", onoff("XTX_Q4_PLE_PIPE")));
    eff.push(("XTX_Q4_PLE_PF", flag_s(crate::models::qwen4::ple::ple_pf_on())));
    eff.push(("XTX_Q4_LAST_DEC", onoff("XTX_Q4_LAST_DEC")));
    eff.push(("XTX_Q4_IC", onoff("XTX_Q4_IC")));
    // ngdraft.rs from_env: on unless "0" or empty (--ngram forces it on: see config.ngram)
    eff.push(("XTX_Q4_NGRAM", (if env("XTX_Q4_NGRAM").map(|v| v != "0" && !v.is_empty()).unwrap_or(true) { "on" } else { "off" }.to_string(), "on")));
    eff.push(("XTX_Q4_SUFFIX", flag_s(crate::core::spec::ngdraft::suffix_on())));
    eff.push(("XTX_Q4_SUFFIX_MINEXT", (env("XTX_Q4_SUFFIX_MINEXT").and_then(|v| v.parse::<usize>().ok()).unwrap_or(8).to_string(), "8")));
    // prefill.rs: XTX_GDN_CHUNK (default on) with XTX_GDN_CHUNK_MIN (default 64)
    eff.push(("XTX_GDN_CHUNK", (if env("XTX_GDN_CHUNK").map(|v| v != "0").unwrap_or(true) {
        format!("on (min {})", env("XTX_GDN_CHUNK_MIN").and_then(|v| v.parse::<usize>().ok()).unwrap_or(64)) } else { "off".into() }, "on (min 64)")));
    eff.push(("XTX_Q4_PAGED_KV", (if crate::core::kvpool::paged_kv_on() { "on" } else { "off" }.to_string(), "off")));
    eff.push(("XTX_Q4_BATCH_MTP", flag_s(crate::models::qwen4::model::batch_mtp_on())));
    eff.push(("XTX_Q4_ADMIT_GUARD", flag_s(crate::models::qwen4::serve::admit_guard_on())));
    eff.push(("XTX_Q4_DEC_PER_CHUNK", (crate::models::qwen4::serve::decode_per_chunk().to_string(), "4")));
    let eff: Vec<Value> = eff.into_iter().map(|(k, (v, d))| json!({"name": k, "value": v, "default": d, "set": env(k).is_some()})).collect();
    json!({"set": set.into_iter().map(|(k, v)| json!({"name": k, "value": v})).collect::<Vec<_>>(), "effective": eff})
}

/// FNV-1a 64 (binary identity)
fn fnv(b: &[u8]) -> String { let mut h: u64 = 0xcbf29ce484222325; for &x in b { h ^= x as u64; h = h.wrapping_mul(0x100000001b3); } format!("{h:016x}") }
/// git commit of the working directory (.git/HEAD, read at runtime: no build-time stamp exists), binary mtime and hash
fn build_info() -> Value {
    let head = std::fs::read_to_string(".git/HEAD").unwrap_or_default();
    let head = head.trim();
    let git = if let Some(r) = head.strip_prefix("ref: ") {
        std::fs::read_to_string(format!(".git/{r}")).ok().map(|s| s.trim().to_string()).or_else(|| std::fs::read_to_string(".git/packed-refs").ok()
            .and_then(|p| p.lines().find(|l| l.ends_with(r)).and_then(|l| l.split(' ').next()).map(|s| s.to_string())))
    } else if head.is_empty() { None } else { Some(head.to_string()) };
    let exe = std::fs::metadata("/proc/self/exe").ok();
    json!({"version": env!("CARGO_PKG_VERSION"), "git": git.map(|g| g.chars().take(12).collect::<String>()),
        "git_source": "runtime .git/HEAD of the working directory (may differ from the build if the tree changed)",
        "binary_mtime": exe.and_then(|m| m.modified().ok()).and_then(|t| t.duration_since(UNIX_EPOCH).ok()).map(|d| d.as_secs()),
        "binary_fnv": std::fs::read("/proc/self/exe").map(|b| fnv(&b)).unwrap_or_default(),
        "build_id_env": std::env::var("XTX_BUILD_ID").ok()})
}

#[cfg(test)]
mod tests {
    use super::*;
    fn rec(new_n: u32, gen_n: u32, status: u16) -> Rec {
        let mut g = GenRec { done: status == 200, prompt_tot: new_n + 100, new_n, cache_n: 100, gen_n, prompt_ms: 100.0, gen_ms: 1000.0, finish: "stop", ..Default::default() };
        g.sp.round(false, 3, 2); g.sp.round(false, 3, 3); g.sp.round(true, 4, 1);
        Rec::new("chat", status, false, 5.0, 1200.0, "end", g)
    }
    #[test]
    fn ring_is_bounded_and_counts() {
        let mut r = Ring::default();
        for i in 0..(RING_CAP + 50) { r.push(rec(1000, 50, if i % 10 == 0 { 500 } else { 200 })); }
        assert_eq!(r.len(), RING_CAP);
        assert_eq!(r.n[0], (RING_CAP + 50) as u64);
        assert_eq!(r.n[4], ((RING_CAP + 50) / 10) as u64);
        let j = r.json();
        assert_eq!(j["series"]["id"].as_array().unwrap().len(), RING_CAP);
        assert_eq!(j["series"]["id"][0], json!(50));
        assert_eq!(j["last"].as_array().unwrap().len(), LAST_N);
        assert_eq!(j["summary"]["pp_tps"]["p50"], json!(10000.0));
        assert_eq!(j["summary"]["tg_tps"]["p95"], json!(50.0));
        assert_eq!(j["summary"]["ttft_ms"]["p50"], json!(105.0));
        assert_eq!(j["spec"]["mtp"]["accept_pct"], json!(83.3));
        assert_eq!(j["spec"]["mtp"]["acc_hist"], json!([0, 0, 1 * 900, 900, 0, 0, 0, 0]));
        assert_eq!(j["spec"]["ngram"]["drafted"], json!(4 * 900));
        assert_eq!(j["spec"]["nd_hist"][3], json!(1800));
        assert_eq!(j["summary"]["finish"]["error"], json!(100));
        // no text field anywhere in a record
        let s = j.to_string();
        assert!(!s.contains("content") && !s.contains("prompt\":"));
    }
    #[test]
    fn dist_percentiles() {
        let d = dist((1..=100).map(|x| x as f64).collect());
        assert_eq!(d["p50"], json!(50.0)); assert_eq!(d["p95"], json!(95.0)); assert_eq!(d["max"], json!(100.0));
        assert_eq!(dist(vec![])["n"], json!(0));
    }
    #[test]
    fn kernel_table_top() {
        let j = json!({"kernels": {"q4 decode": (0..30).map(|i| json!({"name": format!("k{i}"), "us": 30 - i, "share": 0.01, "launches": 1, "gbs": 0, "bytes": 1})).collect::<Vec<_>>()}});
        let t = kernel_table(&j, "/x/y/p.json");
        assert_eq!(t["file"], json!("p.json"));
        assert_eq!(t["segments"][0]["kernels"].as_array().unwrap().len(), TOP_KERNELS);
        assert!(t["segments"][0]["kernels"][0].get("bytes").is_none());
    }
    #[test]
    fn switches_report_current_defaults() {
        let s = switches();
        let eff = s["effective"].as_array().unwrap();
        let find = |k: &str| eff.iter().find(|e| e["name"] == k).unwrap_or_else(|| panic!("missing switch {k}"));
        assert_eq!(find("XTX_Q4_PFSEL")["default"], json!("2048"));
        assert_eq!(find("XTX_Q4_F16EPI")["default"], json!("all"));
        assert_eq!(find("XTX_Q4_IDX_WMMA")["default"], json!("1"));
        assert_eq!(find("XTX_Q4_SUFFIX_MINEXT")["default"], json!("8"));
        assert_eq!(find("XTX_Q4_PAGED_KV")["default"], json!("off"));
        for k in ["XTX_Q4_FDXFUSE", "XTX_Q4_GDN_PRE8H", "XTX_Q4_GDN_WY", "XTX_Q4_HC_F16", "XTX_Q4_MOE_PERSIST", "XTX_Q4_MOE_LPT", "XTX_Q4_QSAFUSE", "XTX_Q4_PLE_PIPE", "XTX_Q4_PLE_PF", "XTX_Q4_LAST_DEC", "XTX_Q4_SUFFIX"] {
            assert_eq!(find(k)["default"], json!("on"));
        }
    }
    #[test]
    fn meminfo_parses_host_ram_and_swap() {
        let sample = "\
MemTotal:       16309000 kB
MemFree:          884264 kB
MemAvailable:    8783736 kB
Buffers:           26072 kB
Cached:         11156544 kB
SwapTotal:      29360120 kB
SwapFree:       16788072 kB
";
        let v = parse_meminfo(sample);
        assert_eq!(v["ram_total_mb"], json!(16309000u64 >> 10));
        assert_eq!(v["ram_available_mb"], json!(8783736u64 >> 10));
        assert_eq!(v["ram_used_mb"], json!((16309000u64 - 8783736) >> 10));
        assert_eq!(v["ram_free_mb"], json!(884264u64 >> 10));
        assert_eq!(v["ram_cached_mb"], json!(11156544u64 >> 10));
        assert_eq!(v["swap_total_mb"], json!(29360120u64 >> 10));
        assert_eq!(v["swap_used_mb"], json!((29360120u64 - 16788072) >> 10));

        let no_avail = "MemTotal:       1048576 kB\nMemFree:         262144 kB\n";
        let v2 = parse_meminfo(no_avail);
        assert_eq!(v2["ram_available_mb"], json!(256));
        assert_eq!(v2["ram_used_mb"], json!(768));
    }

    /// /stats.json "effective": the list of switches, their effective values and defaults (plan step 2.3 keeps it identical
    /// when the switches move into the options structs). Only with no XTX_* variable in the test environment.
    #[test]
    fn stats_effective_switches_default_list() {
        if std::env::vars().any(|(k, _)| k.starts_with("XTX_")) { eprintln!("SKIPPED: XTX_* variables are set"); return; }
        let got: Vec<String> = switches()["effective"].as_array().unwrap().iter()
            .map(|e| format!("{}={}|{}|{}", e["name"].as_str().unwrap(), e["value"].as_str().unwrap(), e["default"].as_str().unwrap(), e["set"])).collect();
        let want = EFFECTIVE_DEFAULT;
        assert_eq!(got, want, "effective switch list: {got:#?}");
    }
    const EFFECTIVE_DEFAULT: &[&str] = &[
        "XTX_Q4_WMMAF=2|2|false",
        "XTX_Q4_WMMAF_MASK=7|7|false",
        "XTX_Q4_PFSEL=2048|2048|false",
        "XTX_Q4_FDXFUSE=on|on|false",
        "XTX_Q4_IDX_WMMA=1|1|false",
        "XTX_Q4_GDN_PRE8H=on|on|false",
        "XTX_Q4_GDN_WY=on|on|false",
        "XTX_Q4_HC_F16=on|on|false",
        "XTX_Q4_MOE_PERSIST=on|on|false",
        "XTX_Q4_MOE_LPT=on|on|false",
        "XTX_Q4_F16EPI=all|all|false",
        "XTX_Q4_SWIGLU_EPI=on|on|false",
        "XTX_Q4_QSAFUSE=on|on|false",
        "XTX_Q4_INGEST_TRIM=on|on|false",
        "XTX_Q4_PLE_PIPE=on|on|false",
        "XTX_Q4_PLE_PF=on|on|false",
        "XTX_Q4_LAST_DEC=on|on|false",
        "XTX_Q4_IC=on|on|false",
        "XTX_Q4_NGRAM=on|on|false",
        "XTX_Q4_SUFFIX=on|on|false",
        "XTX_Q4_SUFFIX_MINEXT=8|8|false",
        "XTX_GDN_CHUNK=on (min 64)|on (min 64)|false",
        "XTX_Q4_PAGED_KV=off|off|false",
        "XTX_Q4_BATCH_MTP=on|on|false",
        "XTX_Q4_ADMIT_GUARD=on|on|false",
        "XTX_Q4_DEC_PER_CHUNK=4|4|false",
    ];
}

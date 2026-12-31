//! Qwen4 (qwen4exp) behind `xtx serve`: the glue between the generic server engine (core::serve: `Engine<M>`, the
//! scheduler, the prompt cache, the HTTP layer) and `Q4`. It holds the chat setup of the model (`Q4PrepCtx`: template,
//! tool grammar, tool-call parser notation) and the load sequence of `serve()`: model, decode graphs, draft head and
//! adaptive draft vocabulary, speculative drivers, snapshot pool and pinned host pages (the order and the sizes of the
//! allocations are part of the launch trace and the VRAM plan, so they stay here, unchanged). The trait impls that the
//! engine needs are in serve_impl.rs.
use crate::core::serve::http::*;
use crate::core::serve::stats;
use crate::core::serve::boot::{alloc_prompt_cache, spawn_listener};
use crate::core::serve::cache::HPAGE;
use crate::core::serve::engine::{rss_anon_mb, Engine, ServeModel};
use crate::models::qwen4::ENTRY;
use crate::core::chat::grammar::{GVocab, ToolGrammar};
use crate::core::hip::Hip;
use crate::core::engine::{BatchRound, BatchStep, SpecDecode, SpecRound};
use crate::core::tok::tokenizer::Tokenizer;
use crate::core::chat::toolparse::ToolsInfo;
use crate::{flag, opt};
use anyhow::{bail, Context, Result};
use serde_json::{json, Value};
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicUsize, Ordering};
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Instant;
use crate::models::qwen4::grammar::Toks4;
use crate::models::qwen4::model::{batch_mtp_on, BatchDecoder, BatchSpec, Decoder, Spec as Spec4, Q4};
use std::collections::VecDeque;


fn fnv_bytes2(a: &[u8], b: &[u8]) -> u64 {
    let mut h: u64 = 14695981039346656037;
    for &x in a { h ^= x as u64; h = h.wrapping_mul(1099511628211); }
    h ^= 0xff;
    h = h.wrapping_mul(1099511628211);
    for &x in b { h ^= x as u64; h = h.wrapping_mul(1099511628211); }
    h
}

pub struct Q4PrepCtx {
    pub(crate) k: Toks4,
    pub(crate) gv: GVocab,
    pub(crate) protect: crate::core::chat::Protect,
    gbnf_cache: crate::models::qwen4::chat::GbnfCache,
    gram_cache: Mutex<VecDeque<(u64, String, String, ToolGrammar)>>,
}

impl Q4PrepCtx {
    pub(crate) fn new(k: Toks4, gv: GVocab, protect: crate::core::chat::Protect) -> Self {
        Self {
            k,
            gv,
            protect,
            gbnf_cache: Mutex::new(VecDeque::new()),
            gram_cache: Mutex::new(VecDeque::new()),
        }
    }
}

/// the first image, video or audio part of the messages of a request
fn media_part(b: &Value) -> Option<&'static str> {
    b.get("messages")?.as_array()?.iter().filter_map(|m| m.get("content")?.as_array()).flatten().find_map(|p| {
        let ty = p.get("type").and_then(|t| t.as_str()).unwrap_or("");
        [("image", ["image", "image_url", "input_image"]), ("video", ["video", "video_url", "input_video"]), ("audio", ["audio", "audio_url", "input_audio"])]
            .into_iter().find(|(_, k)| k.iter().any(|k| ty == *k || p.get(*k).is_some())).map(|(n, _)| n)
    })
}

/// The Qwen4 chat format (core::chat::ChatFormat): chat.rs template + grammar.rs tool grammar + toolparse Qwen4 notation
impl crate::core::chat::ChatFormat for Q4PrepCtx {
    fn chat_setup(&self, tk: &Tokenizer, b: &Value) -> Result<(ChatSetup, bool)> {
        // without a vision encoder the template would put a placeholder in the prompt and the model would invent the image
        let (mut held, mut swapped) = (vec![], None);
        match media_part(b) {
            None => {}
            Some("image") if crate::core::serve::media::on() => {
                let (c, im) = crate::models::qwen4::vision::store::take_images(b).map_err(|x| bad(format!("{x:#}")))?;
                if let Some(m) = media_part(&c) { return Err(bad(format!("{m} input is not supported"))); }
                held = im; swapped = Some(c);
            }
            Some(m) => return Err(bad(format!("{m} input is not supported: this server reads text only"))),
        }
        let b = swapped.as_ref().unwrap_or(b);
        // test hook (partial models never emit <tool_call>): tool_choice required (the prompt does not depend on it) and
        // the first token forced to <tool_call> (generate)
        let forced;
        let mut ftc = false;
        let b = if b.get("xtx_test_grammar_active").and_then(|v| v.as_bool()).unwrap_or(false) && b.get("tools").is_some() {
            ftc = true;
            let mut c = b.clone(); c["tool_choice"] = json!("required"); forced = c; &forced
        } else { b };
        // tool-text protection (as the Qwen3.6 path): special-token strings inside tool results / assistant text / history
        // tool calls stay ordinary text
        let ap = crate::models::qwen4::chat::apply_protected_cached(b, &self.k, Some(&self.protect), &self.gbnf_cache).map_err(|x| bad(format!("{x:#}")))?;
        let prompt = if held.is_empty() { self.protect.encode(tk, &ap.marked) } else { crate::models::qwen4::vision::store::encode_prompt(&self.protect, tk, &ap.marked, &held)? };
        let info = if ap.choice_none { None } else { ToolsInfo::from_request_q4(b).map(|i| i.retain(&ap.allowed)) };
        let grammar = match &ap.grammar {
            Some(gb) => {
                let h = fnv_bytes2(gb.as_bytes(), ap.gen_prompt.as_bytes());
                let hit = {
                    let mut guard = self.gram_cache.lock().unwrap();
                    if let Some(pos) = guard.iter().position(|e| e.0 == h && e.1 == *gb && e.2 == ap.gen_prompt) {
                        let entry = guard.remove(pos).unwrap();
                        let res = entry.3.clone();
                        guard.push_front(entry);
                        Some(res)
                    } else {
                        None
                    }
                };
                match hit {
                    Some(g) => Some(g),
                    None => {
                        let mut g = ToolGrammar::new(gb, -1).map_err(|x| bad(format!("{x:#}")))?;
                        g.awaiting = false;
                        for t in crate::models::qwen4::chat::prefill_tokens(tk, &ap.gen_prompt) { g.accept(&self.gv, t)?; }
                        let mut guard = self.gram_cache.lock().unwrap();
                        if !guard.iter().any(|e| e.0 == h && e.1 == *gb && e.2 == ap.gen_prompt) {
                            if guard.len() >= 16 { guard.pop_back(); }
                            guard.push_front((h, gb.clone(), ap.gen_prompt.clone(), g.clone()));
                        }
                        Some(g)
                    }
                }
            }
            None => None,
        };
        Ok((ChatSetup { prompt, held, thinking: true, info, grammar, q4_prefix: Some(ap.parse_prefix), out: None }, ftc))
    }
}

/// `xtx serve` of the registry entry (core::engine::ModelEntry::serve)
pub(crate) fn serve_entry(a: &[String], c: &ServeCfg) -> Result<()> {
    serve(a, &c.path, c.host.clone(), c.port, c.ctx, c.ub, c.cache_ram, c.nsnap, c.budget, c.vram_limit, c.nd, c.log, c.ac, c.np, c.kv_pool, c.prefill_chunk)
}
#[allow(clippy::too_many_arguments)]
pub(crate) fn serve(a: &[String], path: &str, host: String, port: u16, ctx: usize, ub: usize, cache_ram: usize, nsnap: usize, budget: usize,
                    vram_limit: usize, nd: usize, log: bool, ac: AnchorCfg, np: usize, kv_pool: usize, prefill_chunk: usize) -> Result<()> {
    // host prompt cache: large blocks always mmapped (no dynamic threshold), so a freed entry goes back to the OS and the
    // resident host memory follows the cache's own accounting (glibc M_MMAP_THRESHOLD = -3)
    extern "C" { fn mallopt(param: i32, value: i32) -> i32; }
    unsafe { mallopt(-3, 1 << 20); }
    let g = crate::models::qwen4::cmd::open(a, path)?;
    let tk = Tokenizer::from_gguf(&g)?;
    let k = Toks4::from_tokenizer(&tk)?;
    let name = argv(a, &["-a", "--alias"]).or_else(|| std::env::var("LLAMA_ARG_ALIAS").ok().filter(|s| !s.is_empty())).unwrap_or_else(|| std::path::Path::new(path).file_name().unwrap().to_string_lossy().into_owned());
    // sampling defaults of requests that leave a field out (llama-server): flags > GGUF general.sampling.* > llama.cpp
    let defaults = sampling_defaults(a, &g);
    println!("sampling defaults: temperature {}, top_k {}, top_p {}, min_p {}, repeat_penalty {} (last {}), presence {}, frequency {}",
             defaults.temp, defaults.top_k, defaults.top_p, defaults.min_p, defaults.rep, defaults.last_n, defaults.pres, defaults.freq);
    let sh = Arc::new(Shared { tk: OnceLock::new(), chat: OnceLock::new(), model_name: name, ctx, np, info: Mutex::new(json!({})), state: AtomicU8::new(LOADING),
        queued: AtomicUsize::new(0), active_slots: AtomicUsize::new(0), busy: AtomicBool::new(false), defaults, slots_info: Mutex::new(json!([])),
        dv: Mutex::new(json!({"enabled": false})), prof: Mutex::new(json!({"running": false})), stats: stats::Stats::new(),
        flags: crate::models::qwen4::opts::effective_flags });
    let _ = sh.tk.set(Tokenizer::from_gguf(&g)?);
    let (jtx, jrx): (Sender<Job>, Receiver<Job>) = channel();
    spawn_listener(&host, port, &sh, jtx)?;
    println!("xtx serve ({}): listening on {host}:{port}, loading {path}", <Q4 as ServeModel>::NAME);
    let h = Hip::new()?;
    let (free0, total) = h.mem_info()?;
    println!("VRAM before load: device used {} MB of {} MB (all processes)", (total - free0) >> 20, total >> 20);
    let layers = opt(a, "--layers").map(|v| v.split(',').map(|x| x.parse().unwrap()).collect());
    let multi_mode = !(np == 1 && kv_pool == ctx);
    // the vision file comes into the page cache while the weights load; an error shows up at the real load
    if let Some(f) = argv(a, &["--mmproj"]) {
        std::thread::spawn(move || { if let Ok(mut f) = std::fs::File::open(f) { let _ = std::io::copy(&mut f, &mut std::io::sink()); } });
    }
    #[allow(unused_mut)]
    let mut m = if !multi_mode {
        Q4::new(&h, &g, path, layers, ctx, flag(a, "--stream"), budget, ub, crate::models::qwen4::cmd::ple_mode(a)?, nd > 0)?
    } else {
        Q4::new_with_slots(&h, &g, path, layers, ctx, flag(a, "--stream"), budget, ub, crate::models::qwen4::cmd::ple_mode(a)?, nd > 0, np, kv_pool)?
    };
    if let Some(f) = argv(a, &["--mmproj"]) {
        let n: u32 = argv(a, &["--image-max-tokens"]).map(|v| v.parse()).transpose().context("--image-max-tokens")?.unwrap_or(1024);
        let t = Instant::now();
        crate::models::qwen4::vision::store::init(&f, n, ctx)?;
        m.set_vision(&h, &f, n)?;
        crate::core::serve::media::enable();
        println!("vision: {f}, at most {n} tokens per image, loaded in {:.1} s", t.elapsed().as_secs_f64());
    }
    let graphs = !m.stream && !flag(a, "--no-graph");
    let mut dec = Decoder::new(&m, &h, graphs)?;
    if crate::models::qwen4::opts::opts().last_dec {
        let tw = Instant::now();
        let ndg = dec.warmup(&m, &h)?;
        if ndg > 0 { println!("decode: pre-captured {ndg} hipGraphs in {:.0} ms", tw.elapsed().as_secs_f64() * 1e3); }
    }
    let bdec = if multi_mode {
        let mut bd = BatchDecoder::new(&m, &h, graphs)?;
        let tw = Instant::now();
        let nbg = bd.warmup(&m, &h)? + m.cold_graphs(|| bd.warmup(&m, &h))?;
        if nbg > 0 { println!("batch decode: pre-captured {nbg} hipGraphs (np={np}) in {:.0} ms", tw.elapsed().as_secs_f64() * 1e3); }
        Some(bd)
    } else { None };
    let dv_prompt = crate::models::qwen4::model::draft_prompt(a)?;
    let dvn: usize = match argv(a, &["--draft-vocab"]).or_else(|| std::env::var("XTX_ARG_DRAFT_VOCAB").ok().filter(|s| !s.is_empty())) {
        Some(v) => v.parse().context("--draft-vocab / XTX_ARG_DRAFT_VOCAB")?,
        None => crate::models::qwen4::model::DRAFT_VOCAB_DEF,
    };
    let adaptive = match argv(a, &["--draft-adaptive"]).as_deref() { None | Some("on") => true, Some("off") => false, Some(x) => bail!("--draft-adaptive {x}: on|off") };
    let mut dv: Option<crate::core::spec::adapt::Adapt> = None;
    let spec = if nd > 0 {
        let dh = if dvn > 0 && dvn < m.vocab() && adaptive {
            let (mut ad, order, rank_ms) = crate::core::spec::adapt::start_from_args(a, &tk, m.vocab(), dvn)?;
            let mut set: Vec<i32> = order.iter().map(|&x| x as i32).collect();
            set.sort_unstable();
            let fs: usize = argv(a, &["--draft-full-steps"]).map(|v| v.parse()).transpose()?.unwrap_or(0);
            let dh = if dv_prompt { m.draft_head_mixed(&h, dvn, Some(&order), fs)? } else { m.draft_head(&h, dvn, Some(&order), fs)? };
            let bytes = dh.as_ref().map(|x| x.bytes).unwrap_or(0);
            ad.install(set, 0.0, rank_ms);
            println!("draft vocabulary: adaptive top {dvn} (prompt_mix={}, seed {}, {} priority ids), compact head {:.1} MB, half-life {} tokens, re-rank every {} gen tokens; load set fnv {:016x}",
                     dv_prompt as u8, ad.seed_name, ad.info()["priority_ids"], bytes as f64 / 1e6, ad.cfg.halflife, ad.cfg.rebuild_every, crate::core::spec::adapt::set_hash(&ad.set));
            *sh.dv.lock().unwrap() = ad.info();
            dv = Some(ad);
            dh
        } else {
            let dh = m.draft_head_args(&h, a)?;
            if dvn > 0 { *sh.dv.lock().unwrap() = json!({"enabled": true, "adaptive": false, "n": dvn, "prompt_mix": dv_prompt, "ranked_file": argv(a, &["--draft-vocab-file"])}); }
            dh
        };
        let mut sp = Spec4::new(&m, &h, nd, graphs)?.with_draft(dh)?.with_policy(a, MTP_ADAPTIVE_DEFAULT)?.with_ngram(a)?.with_tool_depth(k.tc as i32, k.tce as i32);
        let tw = Instant::now();
        let ngr = sp.warmup(&m, &h)? + m.cold_graphs(|| sp.warmup(&m, &h))?;
        println!("mtp: {nd} drafts per round ({}), pre-captured {ngr} hipGraphs in {:.0} ms", sp.pol.describe(), tw.elapsed().as_secs_f64() * 1e3);
        Some(sp)
    } else { None };
    let bspec = if multi_mode && np >= 2 && nd > 0 && m.has_mtp() && batch_mtp_on() {
        let mut bs = BatchSpec::new(&m, &h, graphs)?;
        let tw = Instant::now();
        let dh = spec.as_ref().and_then(|s| s.dh.as_ref());
        let nbsg = bs.warmup(&m, &h, dh)? + m.cold_graphs(|| bs.warmup(&m, &h, dh))?;
        if nbsg > 0 { println!("batch mtp: pre-captured {nbsg} hipGraphs (np={np}) in {:.0} ms", tw.elapsed().as_secs_f64() * 1e3); }
        Some(bs)
    } else { None };
    let (pc, nsnap, snap_mb, kv_tok) = alloc_prompt_cache(&m, &h, m.page_bytes(), m.plan_mb, budget, nsnap, cache_ram, ac, tk.id("<|im_start|>"), log,
        "GDN conv + state, PLE ring, MTP row", "KV + indexer caches")?;
    let used_load = total - h.mem_info()?.0;
    println!("VRAM after load: device used {} MB, xtx {} MB", used_load >> 20, (used_load - (total - free0)) >> 20);
    if vram_limit > 0 && (used_load >> 20) > vram_limit { bail!("device VRAM after load {} MB > --vram-limit-mb {vram_limit}", used_load >> 20); }
    let eog = tk.eog_ids();
    let gv = GVocab::new(tk.pieces(), &eog);
    *sh.info.lock().unwrap() = json!({"model": ENTRY.family, "vram_before_load_mb": (total - free0) >> 20, "vram_after_load_mb": used_load >> 20,
        "xtx_vram_after_load_mb": (used_load - (total - free0)) >> 20, "mtp": nd, "ctx": ctx, "np": np, "kv_pool": kv_pool, "prefill_chunk": prefill_chunk, "ub": ub, "snapshots": nsnap,
        "snapshot_mb": (snap_mb * 10.0).round() / 10.0, "cache_ram_mb": cache_ram, "kv_kb_per_token": (kv_tok / 102.4).round() / 10.0,
        "draft_vocab": spec.as_ref().and_then(|s| s.dh.as_ref()).map(|d| d.n).unwrap_or(0), "draft_vocab_adaptive": dv.is_some(),
        "draft_vocab_prompt": dv_prompt, "mtp_adaptive": spec.as_ref().map(|s| s.pol.describe()),
        "kv": m.kv.describe(),
        "sampling": "llama.cpp chain (penalties, top_k, top_p, min_p, temperature); greedy path at temperature 0"});
    let protect = crate::core::chat::Protect::new(&tk, g.get_s("tokenizer.chat_template").unwrap_or(""));
    let prep = Arc::new(Q4PrepCtx::new(k, gv, protect));
    let _ = sh.chat.set(prep.clone());
    let mut e = Engine::new(&m, &h, &tk, prep, spec, dec, ub, pc, eog, sh.clone(), log, total - free0, used_load, total, dv, dv_prompt);
    e.rss_base = rss_anon_mb();
    sh.info.lock().unwrap()["rss_anon_after_load_mb"] = json!(e.rss_base);
    // the weights are on the device: free their page cache for the PLE rows (a failure costs only RAM)
    if !m.stream { if let Err(e) = g.release_weights(path) { println!("weights: page cache not released: {e:#}"); } }
    unsafe { signal(15, on_signal); signal(2, on_signal); }
    *sh.stats.cfg.lock().unwrap() = json!({"arch": ENTRY.arch, "ctx": ctx, "np": np, "kv_pool": kv_pool, "prefill_chunk": prefill_chunk,
        "ub": ub, "mtp": nd, "mtp_policy": e.spec.as_ref().map(|s| s.pol.describe()),
        "kv": m.kv.describe(), "cache_ram_mb": cache_ram, "snapshots": nsnap, "anchors": e.pc.ac.on, "ngram": e.spec.as_ref().map(|s| s.ng.is_some()).unwrap_or(false),
        "ngram_desc": e.spec.as_ref().and_then(|s| s.ng.as_ref()).map(|n| n.describe()), "host_page_mb": HPAGE >> 20});
    sh.stats.loaded();
    sh.state.store(READY, Ordering::SeqCst);
    println!("xtx serve ({}): ready (ctx {ctx}, np {np}, kv_pool {kv_pool}, ub {ub}, chunk {prefill_chunk}, mtp {nd}, prompt cache: {nsnap} device snapshots)", <Q4 as ServeModel>::NAME);
    if let Some(bd) = bdec {
        return e.run_multi(&jrx, np, prefill_chunk, bd, bspec);
    }
    e.run_single(&jrx)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn media_parts_are_found_in_messages_only() {
        let m = |c: Value| json!({"messages": [{"role": "system", "content": "s"}, {"role": "user", "content": c}]});
        assert_eq!(media_part(&m(json!([{"type": "text", "text": "a"}, {"type": "image_url", "image_url": {"url": "data:x"}}]))), Some("image"));
        assert_eq!(media_part(&m(json!([{"video": "x"}]))), Some("video"));
        assert_eq!(media_part(&m(json!([{"type": "input_audio", "input_audio": {}}]))), Some("audio"));
        assert_eq!(media_part(&m(json!([{"type": "text", "text": "image_url"}]))), None);
        assert_eq!(media_part(&m(json!("image"))), None);
    }

    #[test]
    fn cached_gbnf_and_tool_grammar_match_fresh_build() {
        let k = Toks4 { tc: 0, tce: 1, think: 2, think_end: 3 };
        let body = json!({
            "messages": [{"role": "user", "content": "read file"}],
            "tools": [{
                "type": "function",
                "function": {
                    "name": "read_file",
                    "description": "Read a file",
                    "parameters": {
                        "type": "object",
                        "properties": {"path": {"type": "string"}},
                        "required": ["path"]
                    }
                }
            }]
        });
        let cache = crate::models::qwen4::chat::GbnfCache::default();
        let fresh = crate::models::qwen4::chat::apply_protected(&body, &k, None).unwrap();
        let hit1 = crate::models::qwen4::chat::apply_protected_cached(&body, &k, None, &cache).unwrap();
        let hit2 = crate::models::qwen4::chat::apply_protected_cached(&body, &k, None, &cache).unwrap();
        assert_eq!(hit1.grammar, fresh.grammar);
        assert_eq!(hit2.grammar, fresh.grammar);

        let gb = fresh.grammar.unwrap();
        let mut pieces: Vec<Vec<u8>> = vec![
            b"<tool_call>".to_vec(),
            b"</tool_call>".to_vec(),
            b"<think>".to_vec(),
            b"</think>".to_vec(),
            b"\n".to_vec(),
            b"<function=read_file>".to_vec(),
            b"<parameter=path>".to_vec(),
            b"hi".to_vec(),
            b"<|im_end|>".to_vec(),
        ];
        while pieces.len() < 32 {
            pieces.push(format!("t{}", pieces.len()).into_bytes());
        }
        let gv = GVocab::new(pieces, &[8]);
        let mut g_fresh = ToolGrammar::new(&gb, -1).unwrap();
        g_fresh.awaiting = false;
        for &tok in &[4, 0, 4] {
            if g_fresh.allows(&gv, tok) {
                g_fresh.accept(&gv, tok).unwrap();
            }
        }
        let g_cloned = g_fresh.clone();
        assert_eq!(g_fresh.mask(&gv), g_cloned.mask(&gv));
        for tok in 0..gv.n() as i32 {
            assert_eq!(g_fresh.allows(&gv, tok), g_cloned.allows(&gv, tok));
        }
    }
}

//! `xtx ngram-probe`: offline prompt-lookup (n-gram) drafting potential on recorded agent traffic (docs/QWEN4.md 20,
//! probe 2). CPU only (tokenizer + chat template, no GPU).
//!
//! Input: a replay set (JSON {tools, items[{messages, recorded, session, ..}]}, the file of tools/replay_diag.py). Every
//! item is rendered with the Qwen4 template (thinking off, as the replay requests) with its recorded reply appended, and
//! tokenized once (the template's message blocks are delimited by special tokens, so this equals the per-block
//! tokenization). An assistant output = the tokens after "</think>" of an assistant block up to and including its
//! "<|im_end|>". Sets: `recorded` = the recorded reply of every item (context = everything before it); `history` = every
//! assistant turn of the longest item per session (the agent's earlier outputs, context = everything before each).
//!
//! Per output position i (context = prompt + output[..i]) and n-gram size k: the most recent earlier occurrence of the
//! last k context tokens; proposal = the up to D tokens that followed it; accepted = the longest prefix of the proposal
//! equal to output[i..]. Rounds (greedy decoding replayed on the reference output): at a position with a proposal, one
//! verify of 1 + len(proposal) rows emits accepted + 1 tokens; elsewhere MTP2 (or plain decode) emits the token.
//!
//! PRIVACY: prints / writes AGGREGATES ONLY (counts, rates, histograms, model speedups); never text, token ids, tool names.
use crate::opt;
use anyhow::{bail, Context, Result};
use serde_json::{json, Value};
use std::collections::HashMap;

/// statistics of one (k, D) configuration over a set of outputs
#[derive(Default, Clone)]
struct St {
    pos: u64, matched: u64, acc_sum: u64, hist: Vec<u64>,
    // position classes: 0 = text (before the first <tool_call> of the turn), 1 = tool call part
    cls_pos: [u64; 2], cls_matched: [u64; 2], cls_acc: [u64; 2],
    // rounds (hybrid: n-gram round where a proposal exists, else the fallback emits one token)
    ng_rounds: u64, ng_rows: u64, ng_emitted: u64, ng_acc: u64, acc_ge3_tokens: u64, fallback_tokens: u64, out_tokens: u64,
    // modelled time (ms) of the hybrids with MTP2: gated (online: n-gram round when an EMA of the accepted length of recent
    // proposals, scored after the fact, predicts more tokens per ms than MTP2) and oracle (when the actual acceptance does)
    t_gated: f64, t_oracle: f64, t_gk: f64,
}

/// cost model (ms): plain verify of one row, MTP2 per emitted token, each extra verify row
#[derive(Clone, Copy)]
struct Cost { plain: f64, mtp_tok: f64, row: f64 }

struct Cfg { k: usize, d: usize, backoff: bool }

/// the most recent earlier occurrence of every k-gram (k <= 4, packed in a u128), maintained while the context grows
struct Idx { k: usize, map: HashMap<u128, usize>, upto: usize }
fn key(g: &[i32]) -> u128 { g.iter().fold(0u128, |a, &t| (a << 32) | t as u32 as u128) }
impl Idx {
    fn new(k: usize) -> Self { Idx { k, map: HashMap::new(), upto: 0 } }
    /// index every k-gram that ends at a position <= len - 2 of ctx (the query gram ending at len - 1 is not its own match)
    fn advance(&mut self, ctx: &[i32], len: usize) {
        while self.upto + self.k + 1 <= len {
            self.map.insert(key(&ctx[self.upto..self.upto + self.k]), self.upto);
            self.upto += 1;
        }
    }
    /// continuation index of the most recent earlier match of the last k tokens of ctx[..len]
    fn query(&self, ctx: &[i32], len: usize) -> Option<usize> {
        if len < self.k + 1 { return None; }
        self.map.get(&key(&ctx[len - self.k..len])).map(|&j| j + self.k)
    }
}

pub fn cmd(a: &[String]) -> Result<()> {
    let g = crate::core::gguf::Gguf::open(opt(a, "--model").context("--model GGUF (tokenizer)")?)?;
    let tk = crate::core::tok::tokenizer::Tokenizer::from_gguf(&g)?;
    let set: Value = serde_json::from_str(&std::fs::read_to_string(opt(a, "--set").context("--set REPLAY.json")?)?)?;
    let tools = set.get("tools").and_then(|t| t.as_array()).cloned().unwrap_or_default();
    let items = set.get("items").and_then(|t| t.as_array()).context("replay set: no items")?;
    let limit: usize = opt(a, "--limit").map(|v| v.parse()).transpose()?.unwrap_or(0);
    let items: Vec<&Value> = items.iter().take(if limit > 0 { limit } else { usize::MAX }).collect();
    let ks: Vec<usize> = opt(a, "--k").unwrap_or("2,3,4").split(',').map(|x| x.parse()).collect::<Result<_, _>>()?;
    let ds: Vec<usize> = opt(a, "--d").unwrap_or("4,8").split(',').map(|x| x.parse()).collect::<Result<_, _>>()?;
    if ks.iter().any(|&k| k == 0 || k > 4) || ds.iter().any(|&d| d == 0 || d > 64) { bail!("--k 1..4, --d 1..64"); }
    let f = |n: &str, d: f64| -> Result<f64> { Ok(opt(a, n).map(|v| v.parse()).transpose()?.unwrap_or(d)) };
    // cost model (ms; defaults: 2k-depth full-GPU windows, docs/QWEN4.md 13.1 / 15 and the probe-1 claim)
    let (t_plain, t_mtp2, tpr, row) = (f("--t-plain", 6.6)?, f("--t-mtp2", 10.0)?, f("--mtp-tpr", 2.59)?, f("--row", 1.6)?);
    let id = |s: &str| tk.id(s).with_context(|| format!("tokenizer: no token {s}"));
    let (im_start, im_end, think_end, tc) = (id("<|im_start|>")?, id("<|im_end|>")?, id("</think>")?, id("<tool_call>")?);
    let asst: Vec<i32> = tk.encode("<|im_start|>assistant\n<think>", true);
    if asst.first() != Some(&im_start) { bail!("tokenizer: unexpected assistant header tokenization"); }

    let cost = Cost { plain: t_plain, mtp_tok: t_mtp2 / tpr, row };
    let mut cfgs: Vec<Cfg> = vec![];
    for &d in &ds { for &k in &ks { cfgs.push(Cfg { k, d, backoff: false }); } cfgs.push(Cfg { k: *ks.iter().max().unwrap(), d, backoff: true }); }
    // set name -> per-config stats (+ by turn type)
    let mut res: HashMap<String, Vec<St>> = HashMap::new();
    let mut nturns: HashMap<String, u64> = HashMap::new();
    let mut errors = 0u64;
    // longest item per session (history set)
    let mut longest: HashMap<String, usize> = HashMap::new();
    for (i, it) in items.iter().enumerate() {
        let s = it.get("session").map(|v| v.to_string()).unwrap_or_default();
        let n = it.get("messages").and_then(|m| m.as_array()).map(|m| m.len()).unwrap_or(0);
        let e = longest.entry(s).or_insert(i);
        if items[*e].get("messages").and_then(|m| m.as_array()).map(|m| m.len()).unwrap_or(0) < n { *e = i; }
    }
    let hist_items: std::collections::HashSet<usize> = if crate::flag(a, "--no-history") { Default::default() } else { longest.values().copied().collect() };
    let t0 = std::time::Instant::now();
    for (ii, it) in items.iter().enumerate() {
        let mut msgs = it.get("messages").and_then(|m| m.as_array()).cloned().context("item without messages")?;
        let rec = it.get("recorded").context("item without recorded")?;
        let mut r = serde_json::Map::new();
        r.insert("role".into(), "assistant".into());
        r.insert("content".into(), rec.get("content").cloned().unwrap_or(Value::String(String::new())));
        if let Some(t) = rec.get("tool_calls") { if t.as_array().map(|x| !x.is_empty()).unwrap_or(false) { r.insert("tool_calls".into(), t.clone()); } }
        msgs.push(Value::Object(r));
        let text = match crate::models::qwen4::chat::render_conversation(&msgs, &tools) { Ok(t) => t, Err(_) => { errors += 1; continue; } };
        let ids = tk.encode(&text, true);
        drop(text);
        // assistant output spans [s, e] (s after </think>, e = <|im_end|>)
        let mut spans = vec![];
        let mut i = 0;
        while i + asst.len() <= ids.len() {
            if ids[i..i + asst.len()] == asst[..] {
                let mut s = i + asst.len();
                while s < ids.len() && ids[s] != think_end && ids[s] != im_end { s += 1; }
                if s < ids.len() && ids[s] == think_end {
                    let mut e = s + 1;
                    while e < ids.len() && ids[e] != im_end { e += 1; }
                    if e < ids.len() { spans.push((s + 1, e)); i = e; continue; }
                }
            }
            i += 1;
        }
        let Some(&last) = spans.last() else { errors += 1; continue };
        let hist = hist_items.contains(&ii);
        let need: Vec<(usize, usize)> = if hist { spans.clone() } else { vec![last] };
        for (ci, c) in cfgs.iter().enumerate() {
            let props = proposals(&ids, &need, c, &ks);
            for (si, &(s, e)) in need.iter().enumerate() {
                let out_len = e + 1 - s;
                let call = ids[s..=e].contains(&tc);
                let first_tc = ids[s..=e].iter().position(|&t| t == tc).unwrap_or(out_len);
                let mut sets: Vec<&str> = vec![];
                if (s, e) == last { sets.push("recorded"); }
                if hist { sets.push("history"); }
                for name in sets {
                    for key in [name.to_string(), format!("{name}/{}", if call { "call turns" } else { "text turns" })] {
                        if ci == 0 { *nturns.entry(key.clone()).or_insert(0) += 1; }
                        let v = res.entry(key).or_insert_with(|| cfgs.iter().map(|c| St { hist: vec![0; c.d + 1], ..Default::default() }).collect());
                        stats(&ids, s, e, first_tc, &props[si], &mut v[ci], cost);
                    }
                }
            }
        }
    }
    let secs = t0.elapsed().as_secs_f64();
    let hwm = std::fs::read_to_string("/proc/self/status").ok().and_then(|s| s.lines().find(|l| l.starts_with("VmHWM")).map(|l| l.split_whitespace().nth(1).unwrap_or("0").to_string())).unwrap_or_default();
    // ---------------------------------------------------------------- report (aggregates only)
    let base_mtp = t_mtp2 / tpr;   // ms per token of MTP2
    println!("ngram-probe: {} items, {} render errors, {:.1} s, peak RSS {hwm} kB; cost model: plain step {t_plain} ms, MTP2 round {t_mtp2} ms at {tpr} tokens/round ({:.3} ms/token), +{row} ms per extra verify row",
             items.len(), errors, secs, base_mtp);
    let mut out_j = serde_json::Map::new();
    let mut names: Vec<&String> = res.keys().collect();
    names.sort();
    for name in names {
        let v = &res[name];
        println!("\n== {name}: {} turns, {} output tokens", nturns[name], v[0].out_tokens);
        println!("{:>8} {:>3} {:>8} {:>9} {:>8} {:>8} {:>9} {:>9} {:>7} {:>9} {:>9} {:>7} {:>7} {:>7}  histogram of accepted length 0..D (% of matched positions)",
                 "k", "D", "match %", "mean acc", "txt m%", "call m%", "cov>=3 %", "tok/rnd", "ng tok%", "vs plain", "vs MTP2", "gated", "oracle", "gate-k");
        let mut rows = vec![];
        for (ci, c) in cfgs.iter().enumerate() {
            let s = &v[ci];
            let pct = |x: u64, y: u64| if y > 0 { 100.0 * x as f64 / y as f64 } else { 0.0 };
            let mean_acc = if s.matched > 0 { s.acc_sum as f64 / s.matched as f64 } else { 0.0 };
            // hybrid with MTP2 (n-gram round where a proposal exists, MTP2 elsewhere at its mean rate) and n-gram alone
            let t_ng = s.ng_rounds as f64 * t_plain + s.ng_rows as f64 * row;
            let t_h = t_ng + s.fallback_tokens as f64 * base_mtp;
            let t_p = t_ng + s.fallback_tokens as f64 * t_plain;
            let n = s.out_tokens as f64;
            let sp_mtp = if t_h > 0.0 { (n * base_mtp) / t_h } else { 0.0 };
            let sp_plain = if t_p > 0.0 { (n * t_plain) / t_p } else { 0.0 };
            let sp_g = if s.t_gated > 0.0 { n * base_mtp / s.t_gated } else { 0.0 };
            let sp_o = if s.t_oracle > 0.0 { n * base_mtp / s.t_oracle } else { 0.0 };
            let sp_gk = if s.t_gk > 0.0 { n * base_mtp / s.t_gk } else { 0.0 };
            let tpr_ng = if s.ng_rounds > 0 { s.ng_emitted as f64 / s.ng_rounds as f64 } else { 0.0 };
            let hist: Vec<f64> = s.hist.iter().map(|&x| (pct(x, s.matched) * 10.0).round() / 10.0).collect();
            let kl = if c.backoff { format!("{}..{}", ks.iter().max().unwrap(), ks.iter().min().unwrap()) } else { c.k.to_string() };
            println!("{:>8} {:>3} {:>8.1} {:>9.2} {:>8.1} {:>8.1} {:>9.1} {:>9.2} {:>7.1} {:>9.3} {:>9.3} {:>7.3} {:>7.3} {:>7.3}  {:?}", kl, c.d, pct(s.matched, s.pos), mean_acc,
                     pct(s.cls_matched[0], s.cls_pos[0]), pct(s.cls_matched[1], s.cls_pos[1]), pct(s.acc_ge3_tokens, s.out_tokens), tpr_ng,
                     pct(s.ng_emitted, s.out_tokens), sp_plain, sp_mtp, sp_g, sp_o, sp_gk, hist);
            rows.push(json!({"k": kl, "D": c.d, "positions": s.pos, "match_rate": pct(s.matched, s.pos) / 100.0, "mean_accepted_given_match": mean_acc,
                "hist_accepted": s.hist, "text_positions": s.cls_pos[0], "text_match_rate": pct(s.cls_matched[0], s.cls_pos[0]) / 100.0,
                "text_mean_acc": if s.cls_matched[0] > 0 { s.cls_acc[0] as f64 / s.cls_matched[0] as f64 } else { 0.0 },
                "call_positions": s.cls_pos[1], "call_match_rate": pct(s.cls_matched[1], s.cls_pos[1]) / 100.0,
                "call_mean_acc": if s.cls_matched[1] > 0 { s.cls_acc[1] as f64 / s.cls_matched[1] as f64 } else { 0.0 },
                "covered_by_rounds_acc_ge3": pct(s.acc_ge3_tokens, s.out_tokens) / 100.0, "ngram_rounds": s.ng_rounds, "ngram_rows": s.ng_rows,
                "ngram_tokens_per_round": tpr_ng, "ngram_emitted_share": pct(s.ng_emitted, s.out_tokens) / 100.0,
                "speedup_vs_plain_ngram_only": sp_plain, "speedup_vs_mtp2_hybrid": sp_mtp, "speedup_vs_mtp2_gated": sp_g, "speedup_vs_mtp2_oracle": sp_o, "speedup_vs_mtp2_gate_per_order": sp_gk}));
        }
        out_j.insert(name.clone(), json!({"turns": nturns[name], "output_tokens": v[0].out_tokens, "configs": rows}));
    }
    println!("\ncolumns: match % = positions with a proposal; mean acc = mean accepted length given a proposal; txt / call m% = match rate at");
    println!("positions before / from the first <tool_call> of the turn; cov>=3 = share of output tokens that are accepted drafts of rounds");
    println!("accepting >= 3; tok/rnd = tokens emitted per n-gram round (accepted + 1); ng tok% = share of output emitted by n-gram rounds;");
    println!("vs plain = n-gram rounds + plain decode elsewhere, vs MTP2 = n-gram rounds + MTP2 elsewhere (time model above); gated =");
    println!("n-gram round only when an EMA (0.3) of the accepted length of recent proposals (scored after the fact) predicts more");
    println!("tokens per ms than MTP2, else MTP2; oracle = the same rule with the actual acceptance (upper bound). Speedups: output");
    println!("tokens per modelled ms relative to MTP2 alone (n-gram: +0 ms lookup, verify of 1 + L rows; MTP2 at its mean rate).");
    if let Some(p) = opt(a, "--json") {
        std::fs::write(p, serde_json::to_string_pretty(&json!({"items": items.len(), "render_errors": errors,
            "cost_model": {"t_plain_ms": t_plain, "t_mtp2_round_ms": t_mtp2, "mtp2_tokens_per_round": tpr, "row_ms": row}, "sets": out_j}))?)?;
    }
    Ok(())
}

/// proposals (start, len in ids) at every position of the spans, one pass over the token stream
fn proposals(ids: &[i32], spans: &[(usize, usize)], c: &Cfg, ks: &[usize]) -> Vec<Vec<Option<(usize, usize)>>> {
    let kk: Vec<usize> = if c.backoff { let mut v = ks.to_vec(); v.sort_unstable_by(|a, b| b.cmp(a)); v } else { vec![c.k] };
    let mut idx: Vec<Idx> = kk.iter().map(|&k| Idx::new(k)).collect();
    let mut out = vec![];
    for &(s, e) in spans {
        let mut v = Vec::with_capacity(e + 1 - s);
        for len in s..=e {
            let mut p = None;
            for x in idx.iter_mut() {
                x.advance(ids, len);
                if p.is_none() {
                    if let Some(j) = x.query(ids, len) { let l = c.d.min(len - j); if l > 0 { p = Some((j, l)); } }
                }
            }
            v.push(p);
        }
        out.push(v);
    }
    out
}

/// one output span ids[s..=e] with its proposals: per-position statistics and the round replay
fn stats(ids: &[i32], s: usize, e: usize, first_tc: usize, props: &[Option<(usize, usize)>], st: &mut St, c: Cost) {
    let n = e + 1 - s;
    let accepted = |j: usize, l: usize, i: usize| -> usize { (0..l).take_while(|&t| i + t < n && ids[j + t] == ids[s + i + t]).count() };
    for i in 0..n {
        let cl = (i >= first_tc) as usize;
        st.pos += 1;
        st.cls_pos[cl] += 1;
        if let Some((j, l)) = props[i] {
            let acc = accepted(j, l, i);
            st.matched += 1; st.acc_sum += acc as u64; st.hist[acc] += 1;
            st.cls_matched[cl] += 1; st.cls_acc[cl] += acc as u64;
        }
    }
    st.out_tokens += n as u64;
    let mut i = 0;
    while i < n {
        if let Some((j, l)) = props[i] {
            let acc = accepted(j, l, i);
            let em = (acc + 1).min(n - i);
            st.ng_rounds += 1; st.ng_rows += l as u64; st.ng_emitted += em as u64; st.ng_acc += acc as u64;
            if acc >= 3 { st.acc_ge3_tokens += acc as u64; }
            i += em;
        } else {
            st.fallback_tokens += 1;
            i += 1;
        }
    }
    // gated / oracle hybrids (MTP2 elsewhere, at its mean cost per token)
    let worth = |acc: f64, l: usize| (acc + 1.0) / (c.plain + c.row * l as f64) > 1.0 / c.mtp_tok;
    // per-order gate (OPT-13): one EMA per match order (suffix match length at the proposal, capped at 4)
    {
        let (mut i, mut t) = (0usize, 0f64);
        let mut ema = [1.0f64; 5];
        while i < n {
            if let Some((j, l)) = props[i] {
                let acc = accepted(j, l, i);
                let ord = (1..=4usize).take_while(|&q| s + i >= q && j >= q && ids[j - q] == ids[s + i - q]).count().clamp(1, 4);
                let use_ng = worth(ema[ord], l);
                ema[ord] = 0.7 * ema[ord] + 0.3 * acc as f64;
                if use_ng { t += c.plain + c.row * l as f64; i += (acc + 1).min(n - i); continue; }
            }
            t += c.mtp_tok;
            i += 1;
        }
        st.t_gk += t;
    }
    for oracle in [false, true] {
        let (mut i, mut t, mut ema) = (0usize, 0f64, 1.0f64);
        while i < n {
            if let Some((j, l)) = props[i] {
                let acc = accepted(j, l, i);
                let use_ng = if oracle { worth(acc as f64, l) } else { worth(ema, l) };
                ema = 0.7 * ema + 0.3 * acc as f64;
                if use_ng { t += c.plain + c.row * l as f64; i += (acc + 1).min(n - i); continue; }
            }
            t += c.mtp_tok;
            i += 1;
        }
        if oracle { st.t_oracle += t; } else { st.t_gated += t; }
    }
}

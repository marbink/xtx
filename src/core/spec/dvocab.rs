//! Opt 5: frequency-ranked draft vocabulary for the MTP draft head (--draft-vocab-file) and its offline coverage.
//!
//! xtx draft-vocab <gguf> --count F1,F2 [--prio-cases CASES.json] [--out IDS.bin] [--counts-out COUNTS.bin]
//!                 [--cover name=kind:path,..] [--ns 8192,16384,..] [--block 4096] [--blend]
//! --count: text files tokenised BY PATH (as depth-bench --filler-text); only aggregate numbers are printed.
//! Ranking (written to --out as little-endian u32, the whole vocabulary): priority ids first (every special/control
//! token, the tokens of the chat template / tool-call format rendered for the --prio-cases conversations, digits and
//! JSON punctuation), then the counted ids by count (ties: lower id), then the unseen ids in id order.
//! Coverage (fraction of target tokens inside the top N, and of 3-token windows entirely inside = a fully acceptable
//! MTP3 round) for the rankings: "first" (ids 0..N, the pre-Opt-5 --draft-vocab), "heldout" (priority + counts of the
//! even blocks of --count only) and "final" (priority + all counts). Sources (kind):
//!   heldout     the odd blocks (--block tokens) of the --count stream (only meaningful for the "heldout" ranking)
//!   gen:FILE    "generated ids:" lines of xtx generate output
//!   json:FILE   token id lists: {"<key>": [[ids], ..]} (depth-bench / llama_depth.py --save-gen) or [[ids], ..]
//!   cases:FILE  JSON list of chat bodies whose last message is an assistant message: the tokens of that assistant
//!               turn as the template renders it after the generation prompt (= what the model emits)
use crate::core::chat;
use crate::core::gguf::Gguf;
use crate::core::tok::tokenizer::Tokenizer;
use crate::{flag, opt};
use anyhow::{bail, Context, Result};
use serde_json::{json, Value};

/// ranked id list (little-endian u32)
pub fn load_ids(path: &str) -> Result<Vec<u32>> {
    let b = std::fs::read(path).with_context(|| format!("read draft vocabulary {path}"))?;
    if b.len() % 4 != 0 || b.is_empty() { bail!("{path}: not a u32 id list"); }
    Ok(b.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect())
}

/// strings whose tokens are always in the draft vocabulary: digits, JSON punctuation / indentation, tool-call tags
pub(crate) const PRIO_TEXT: &[&str] = &[
    "0 1 2 3 4 5 6 7 8 9 0123456789 10 100 1000 -1 0.5 1e-3",
    "{\"a\": 1, \"b\": [1, 2, 3], \"c\": {\"d\": \"e\"}, \"f\": null, \"g\": true, \"h\": false}",
    "{\n  \"a\": 1,\n  \"b\": [\n    {\n      \"c\": \"d\"\n    }\n  ]\n}\n",
    "{\n    \"x\": \"y\",\n    \"z\": [],\n    \"w\": {}\n}",
    "[{\"x\": 1}, {\"y\": 2}]", "\"\": \"\", \"},\n\"}]}\"}}\"]}",
    "<tool_call>\n<function=name>\n<parameter=arg>\nvalue\n</parameter>\n</function>\n</tool_call>",
    "<think>\n\n</think>\n\n", "\n</think>\n\n", "<tool_response>\n{}\n</tool_response>",
];

pub(crate) fn ids_of_json(v: &Value, out: &mut Vec<Vec<i32>>) {
    match v {
        Value::Array(a) if a.iter().all(|x| x.is_number()) => out.push(a.iter().map(|x| x.as_i64().unwrap_or(-1) as i32).collect()),
        Value::Array(a) => for x in a { ids_of_json(x, out) },
        Value::Object(o) => for x in o.values() { ids_of_json(x, out) },
        _ => {}
    }
}

/// assistant-turn targets of chat cases (see module doc)
pub(crate) fn case_targets(tk: &Tokenizer, path: &str) -> Result<Vec<Vec<i32>>> {
    let cases: Vec<Value> = serde_json::from_str(&std::fs::read_to_string(path)?)?;
    let mut out = vec![];
    for c in cases {
        let msgs = c["messages"].as_array().context("messages")?.clone();
        if msgs.last().and_then(|m| m["role"].as_str()) != Some("assistant") { bail!("{path}: last message must be the assistant target"); }
        let mut pre = c.clone();
        pre["messages"] = Value::Array(msgs[..msgs.len() - 1].to_vec());
        let p = chat::render(&pre, true)?;
        let mut full = c.clone();
        let mut m2 = msgs.clone();
        m2.push(json!({"role": "user", "content": "ok"}));
        full["messages"] = Value::Array(m2);
        let f = chat::render(&full, false)?;
        let Some(rest) = f.strip_prefix(p.as_str()) else { bail!("{path}: rendered conversation does not extend the generation prompt") };
        let end = rest.find("<|im_end|>").context("no <|im_end|> after the target")? + "<|im_end|>".len();
        out.push(tk.encode(&rest[..end], true));
    }
    Ok(out)
}

/// token stream of text files (depth-bench tokenisation: 400000-character chunks, special tokens parsed)
pub(crate) fn file_tokens(tk: &Tokenizer, files: &str) -> Result<Vec<i32>> {
    let mut v = vec![];
    for f in files.split(',') {
        let b = std::fs::read(f).with_context(|| format!("read {f}"))?;
        let text = String::from_utf8_lossy(&b);
        let chars: Vec<char> = text.chars().collect();
        for c in chars.chunks(400_000) { v.extend(tk.encode(&c.iter().collect::<String>(), true)); }
    }
    Ok(v)
}

/// priority ids, then the counted ids by count, then the rest in id order. blend: after the priority ids, take the
/// counted list and the id-order list alternately (1:1, duplicates skipped): the id order (= BPE merge order of the
/// tokenizer's own training data) is a general-text prior for text unlike the counted files
fn ranking(vocab: usize, prio: &[i32], counts: &[u64], blend: bool) -> Vec<u32> {
    let mut seen = vec![false; vocab];
    let mut r: Vec<u32> = vec![];
    for &i in prio { if (i as usize) < vocab && !seen[i as usize] { seen[i as usize] = true; r.push(i as u32); } }
    let mut by: Vec<u32> = (0..vocab as u32).filter(|&i| !seen[i as usize] && counts[i as usize] > 0).collect();
    by.sort_by(|&a, &b| counts[b as usize].cmp(&counts[a as usize]).then(a.cmp(&b)));
    let (mut ia, mut ib) = (by.into_iter(), 0..vocab as u32);
    let mut turn = false;
    while r.len() < vocab {
        let next = if blend && turn { ib.next() } else { ia.next().or_else(|| ib.next()) };
        turn = !turn;
        let Some(i) = next else { continue };
        if !seen[i as usize] { seen[i as usize] = true; r.push(i); }
    }
    r
}

pub fn cmd(a: &[String], path: &str) -> Result<()> {
    let g = Gguf::open(path)?;
    let tk = Tokenizer::from_gguf(&g)?;
    let vocab = g.tensor("output.weight")?.dims[1] as usize;
    let block: usize = opt(a, "--block").map(|v| v.parse()).transpose()?.unwrap_or(4096);
    // priority ids
    let mut prio: Vec<i32> = (0..vocab as i32).filter(|&i| tk.is_special(i)).collect();
    let nspecial = prio.len();
    for s in PRIO_TEXT { prio.extend(tk.encode(s, true)); }
    if let Some(f) = opt(a, "--prio-cases") {
        let cases: Vec<Value> = serde_json::from_str(&std::fs::read_to_string(f)?)?;
        for c in &cases { prio.extend(tk.encode(&chat::render(c, false)?, true)); }
        for t in case_targets(&tk, f)? { prio.extend(t); }
    }
    let nprio = { let mut s = prio.clone(); s.sort(); s.dedup(); s.len() };
    println!("priority ids: {nprio} distinct ({nspecial} special tokens + digits / JSON / tool-call format{})",
             if opt(a, "--prio-cases").is_some() { " + rendered --prio-cases conversations" } else { "" });
    // counts (all, even blocks) + held-out stream (odd blocks); never printed
    let (mut all, mut even) = (vec![0u64; vocab], vec![0u64; vocab]);
    let mut held: Vec<i32> = vec![];
    if let Some(files) = opt(a, "--count") {
        let toks = file_tokens(&tk, files)?;
        for (bi, b) in toks.chunks(block).enumerate() {
            for &t in b { if (t as usize) < vocab { all[t as usize] += 1; if bi % 2 == 0 { even[t as usize] += 1; } } }
            if bi % 2 == 1 { held.extend_from_slice(b); }
        }
        let distinct = all.iter().filter(|&&c| c > 0).count();
        println!("counted: {} tokens from {} file(s) (by path), {distinct} distinct ids; held-out stream {} tokens ({}-token odd blocks)",
                 toks.len(), files.split(',').count(), held.len(), block);
        let mut cs: Vec<u64> = all.iter().copied().filter(|&c| c > 0).collect();
        cs.sort_unstable_by(|x, y| y.cmp(x));
        let tot: u64 = cs.iter().sum();
        for n in [1024usize, 4096, 8192, 16384, 32768] {
            let s: u64 = cs.iter().take(n).sum();
            println!("  in-sample mass of the {n} most frequent counted ids: {:.2}%", 100.0 * s as f64 / tot.max(1) as f64);
        }
    }
    let blend = flag(a, "--blend");
    let r_final = ranking(vocab, &prio, &all, blend);
    let r_held = ranking(vocab, &prio, &even, false);
    let r_heldb = ranking(vocab, &prio, &even, true);
    let r_first: Vec<u32> = (0..vocab as u32).collect();
    if let Some(o) = opt(a, "--out") {
        std::fs::write(o, r_final.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>())?;
        println!("wrote {o}: {} ranked ids (u32 LE)", r_final.len());
    }
    // --out-heldout: the ranking from the even blocks only (Opt 6 simulation: a seed that has not seen the odd blocks)
    if let Some(o) = opt(a, "--out-heldout") {
        std::fs::write(o, r_held.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>())?;
        println!("wrote {o}: held-out ranking (even blocks)");
    }
    if let Some(o) = opt(a, "--counts-out") {
        std::fs::write(o, all.iter().flat_map(|&x| (x.min(u32::MAX as u64) as u32).to_le_bytes()).collect::<Vec<u8>>())?;
    }
    // coverage
    let ns: Vec<usize> = opt(a, "--ns").unwrap_or("8192,16384,32768,49152,65536,98304").split(',').map(|v| v.parse().unwrap()).collect();
    let Some(cv) = opt(a, "--cover") else { return Ok(()) };
    let mut sources: Vec<(String, Vec<Vec<i32>>)> = vec![];
    for spec in cv.split(',') {
        let (name, src) = spec.split_once('=').context("--cover name=kind:path")?;
        let seqs = if src == "heldout" { held.chunks(block).map(|c| c.to_vec()).collect() } else {
            let (kind, p) = src.split_once(':').context("kind:path")?;
            match kind {
                "gen" => std::fs::read_to_string(p)?.lines().filter_map(|l| l.strip_prefix("generated ids: "))
                    .map(|l| l.split_whitespace().map(|x| x.parse().unwrap()).collect()).collect(),
                "json" => { let mut o = vec![]; ids_of_json(&serde_json::from_str(&std::fs::read_to_string(p)?)?, &mut o); o }
                "cases" => case_targets(&tk, p)?,
                k => bail!("unknown coverage source kind {k}"),
            }
        };
        sources.push((name.to_string(), seqs));
    }
    println!("\ncoverage: % of target tokens inside the top N  [% of 3-token windows entirely inside]");
    print!("{:13} {:22} {:>8}", "ranking", "source", "tokens");
    for n in &ns { print!(" {:>15}", format!("N={}k", n / 1024)); }
    println!();
    for (rname, r) in [("first", &r_first), ("heldout", &r_held), ("heldout+blend", &r_heldb), (if blend { "final+blend" } else { "final" }, &r_final)] {
        let mut rank = vec![u32::MAX; vocab];
        for (i, &id) in r.iter().enumerate() { rank[id as usize] = i as u32; }
        for (sname, seqs) in &sources {
            if sname == "heldout" && rname.starts_with("final") { continue; }   // in-sample for that ranking
            let ntok: usize = seqs.iter().map(|s| s.len()).sum();
            print!("{rname:13} {sname:22} {ntok:>8}");
            for &n in &ns {
                let inn = |t: i32| (t as usize) < vocab && (rank[t as usize] as usize) < n;
                let c: usize = seqs.iter().map(|s| s.iter().filter(|&&t| inn(t)).count()).sum();
                let (mut w, mut wi) = (0usize, 0usize);
                for s in seqs { for x in s.windows(3) { w += 1; wi += x.iter().all(|&t| inn(t)) as usize; } }
                print!(" {:>15}", format!("{:.2} [{:.1}]", 100.0 * c as f64 / ntok.max(1) as f64, 100.0 * wi as f64 / w.max(1) as f64));
            }
            println!();
        }
    }
    if flag(a, "--verbose") { println!("(sources: {})", sources.iter().map(|(n, s)| format!("{n}: {} sequences", s.len())).collect::<Vec<_>>().join(", ")); }
    Ok(())
}

/// The device side of the adaptive draft vocabulary: the model owns the reduced draft head `SpecDecode::Draft`; the ranking
/// (adapt.rs, this file) only gives ids. These calls run between requests (cold path); they upload ids, not tokens.
pub trait DraftVocab: crate::core::engine::SpecDecode {
    /// the draft head learns the prompt tokens of this request (when the head mixes the prompt into its vocabulary)
    fn draft_prompt(&self, h: &crate::core::hip::Hip, d: Option<&mut Self::Draft>, prompt: &[i32]) -> Result<()>;
    /// install the sorted id set on the device (the regather of the head rows)
    fn draft_set(&self, h: &crate::core::hip::Hip, d: Option<&mut Self::Draft>, ids: &[i32]) -> Result<()>;
    /// the ranked ids that the prompt mix starts from
    fn draft_set_base(&self, d: Option<&mut Self::Draft>, base: Vec<u32>);
}

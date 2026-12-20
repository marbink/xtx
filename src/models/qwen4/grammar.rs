//! Qwen4 tool-call grammar, as llama.cpp upstream master builds it for the Qwen4 template (common/parsers/qwen3-coder.cpp
//! with compact think, common/peg-parser.cpp build_grammar / gbnf_ac_grammar). The grammar is NOT lazy: tool_choice auto
//! scans the whole output with a token-level trigger automaton (`root ::= trigger`), tool_choice required (or a named
//! function) constrains the whole output from the generation prompt on. Special tokens appear as token rules (<[id]>),
//! which makes them "opaque" for the matcher (grammar.rs). The sampler feeds the generation-prompt tokens to the grammar
//! before the first sampled token (common/sampling.cpp prefill). Checked against the upstream oracle
//! (tools/llama_chat_oracle_up.sh apply / mask, tools/check_q4_chat.py).
use crate::core::chat::grammar::*;
use anyhow::{bail, Context, Result};
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

/// the special-token ids the grammar names
#[derive(Clone, Copy, Debug)]
pub struct Toks4 { pub tc: u32, pub tce: u32, pub think: u32, pub think_end: u32 }
impl Toks4 {
    pub fn from_tokenizer(tk: &crate::core::tok::tokenizer::Tokenizer) -> Result<Self> {
        let id = |s: &str| tk.id(s).map(|i| i as u32).with_context(|| format!("token {s} missing"));
        Ok(Toks4 { tc: id("<tool_call>")?, tce: id("</tool_call>")?, think: id("<think>")?, think_end: id("</think>")? })
    }
}

/// a trie symbol (common_trie::symbol): code points sort before tokens
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
enum Sym { C(u32), T(u32) }

/// Aho-Corasick automaton over code points and tokens (common/trie.cpp): states numbered in trie insertion order
struct Ac { ch: Vec<BTreeMap<Sym, usize>>, pat: Vec<i32>, fail: Vec<usize>, mat: Vec<i32>, alpha: BTreeSet<Sym> }
impl Ac {
    fn new(pats: &[Vec<Sym>]) -> Ac {
        let mut ch: Vec<BTreeMap<Sym, usize>> = vec![BTreeMap::new()];
        let mut pat = vec![-1i32];
        for (pi, p) in pats.iter().enumerate() {
            let mut q = 0;
            for &s in p {
                q = match ch[q].get(&s) { Some(&n) => n, None => { ch.push(BTreeMap::new()); pat.push(-1); let n = ch.len() - 1; ch[q].insert(s, n); n } };
            }
            if pat[q] < 0 { pat[q] = pi as i32; }
        }
        let n = ch.len();
        let mut fail = vec![0usize; n];
        let mut order = vec![];
        let mut queue = std::collections::VecDeque::from([0usize]);
        while let Some(u) = queue.pop_front() {
            order.push(u);
            for (s, &v) in &ch[u] {
                if u != 0 {
                    let mut f = fail[u];
                    while f != 0 && !ch[f].contains_key(s) { f = fail[f]; }
                    fail[v] = ch[f].get(s).copied().filter(|&x| x != v).unwrap_or(0);
                }
                queue.push_back(v);
            }
        }
        let mut mat = vec![-1i32; n];
        for &u in &order { mat[u] = if pat[u] >= 0 { pat[u] } else if u != 0 { mat[fail[u]] } else { -1 }; }
        let alpha = ch.iter().flat_map(|m| m.keys().copied()).collect();
        Ac { ch, pat, fail, mat, alpha }
    }
    fn next(&self, mut q: usize, s: Sym) -> usize {
        while q != 0 && !self.ch[q].contains_key(&s) { q = self.fail[q]; }
        self.ch[q].get(&s).copied().unwrap_or(0)
    }
    fn term(&self, q: usize) -> bool { self.mat[q] >= 0 }
}

/// <[1,5-9]> with consecutive ids collapsed (gbnf_token_set)
fn tokset(ids: &[u32], neg: bool) -> String {
    let mut s = String::from(if neg { "!<[" } else { "<[" });
    let mut i = 0;
    while i < ids.len() {
        let mut j = i;
        while j + 1 < ids.len() && ids[j + 1] == ids[j] + 1 { j += 1; }
        if i > 0 { s.push(','); }
        s += &ids[i].to_string();
        if j > i { s += &format!("-{}", ids[j]); }
        i = j + 1;
    }
    s + "]>"
}

#[derive(Default, Clone)]
struct Syms { chars: Vec<u32>, toks: Vec<u32> }
impl Syms {
    fn add(&mut self, s: Sym) { match s { Sym::C(c) => self.chars.push(c), Sym::T(t) => self.toks.push(t) } }
    fn alts(&self, next: &str) -> Vec<String> {
        let tail = if next.is_empty() { String::new() } else { format!(" {next}") };
        let mut v = vec![];
        if !self.chars.is_empty() { v.push(format!("{}{tail}", class(&self.chars, false))); }
        if !self.toks.is_empty() { v.push(format!("{}{tail}", tokset(&self.toks, false))); }
        v
    }
}

enum AcKind<'r> { Excluding, Including { rests: &'r [String], optional: bool } }

/// gbnf_ac_grammar + gbnf_excluding_grammar / gbnf_including_grammar
fn ac_grammar(c: &mut Conv, prefix: &str, pats: &[Vec<Sym>], opaque: &BTreeSet<u32>, kind: AcKind) -> String {
    let ac = Ac::new(pats);
    let token_only = ac.alpha.iter().all(|s| matches!(s, Sym::T(_)));
    let name = |q: usize| -> String { if q == 0 { prefix.to_string() } else { format!("{prefix}-{q:02}") } };
    for q in 0..ac.ch.len() {
        if ac.term(q) { continue; }
        let mut buckets: BTreeMap<usize, Syms> = BTreeMap::new();
        let mut completing_to: BTreeMap<usize, Syms> = BTreeMap::new();
        let mut specific = Syms::default();
        for &s in &ac.alpha {
            let d = ac.next(q, s);
            if ac.term(d) { completing_to.entry(d).or_default().add(s); specific.add(s); }
            else if d != 0 { buckets.entry(d).or_default().add(s); specific.add(s); }
        }
        let mut fallback = if token_only { tokset(&specific.toks, true) } else {
            let mut f = if specific.chars.is_empty() { ".".to_string() } else { class(&specific.chars, true) };
            let others: Vec<u32> = opaque.iter().copied().filter(|t| !specific.toks.contains(t)).collect();
            if !others.is_empty() { f = format!("({f} | {})", tokset(&others, false)); }
            f
        };
        fallback += &format!(" {}", name(0));
        let rhs = match &kind {
            AcKind::Excluding => {
                let mut r = String::from("|");
                for (d, s) in &buckets { for a in s.alts(&name(*d)) { r += &format!(" {a} |"); } }
                r + " " + &fallback
            }
            AcKind::Including { rests, optional } => {
                let mut alts = vec![];
                let mut terminating = Syms::default();
                for (&d, s) in &completing_to {
                    let mut ra: Vec<String> = vec![];
                    let mut terminal = false;
                    let mut st = d;
                    while st != 0 {
                        let p = ac.pat[st];
                        if p >= 0 {
                            let r = &rests[p as usize];
                            if r.is_empty() { terminal = true; } else if !ra.contains(r) { ra.push(r.clone()); }
                        }
                        st = ac.fail[st];
                    }
                    if !ra.is_empty() {
                        let nx = if ra.len() == 1 { ra[0].clone() } else { format!("({})", ra.join(" | ")) };
                        alts.extend(s.alts(&nx));
                    }
                    if terminal { terminating.chars.extend(&s.chars); terminating.toks.extend(&s.toks); }
                }
                alts.extend(terminating.alts(""));
                for (d, s) in &buckets { alts.extend(s.alts(&name(*d))); }
                alts.push(fallback);
                format!("{}{}", if *optional { "| " } else { "" }, alts.join(" | "))
            }
        };
        c.add_rule(&name(q), &rhs);
    }
    name(0)
}

fn chars(s: &str) -> Vec<Sym> { s.chars().map(|c| Sym::C(c as u32)).collect() }

/// PEG arena ids of the `until` parsers the GBNF rule names carry (upstream: fixed for xml-arg-string and the reasoning
/// body, the content one depends on the parsers built for the tools)
const XML_UNTIL_ID: usize = 32;
const THINK_UNTIL_ID: usize = 8;

/// resolved tool_choice (common_chat_tool_choice_parse_oaicompat): mode + allowed tool names (empty = all)
pub struct Choice { pub required: bool, pub none: bool, pub allowed: Vec<String> }

pub fn parse_tool_choice(body: &Value, tools: &[Value]) -> Result<Choice> {
    let tc = body.get("tool_choice").cloned().unwrap_or(Value::String("auto".into()));
    let mut ch = Choice { required: false, none: false, allowed: vec![] };
    match &tc {
        Value::String(s) if s == "auto" => return Ok(ch),
        Value::String(s) if s == "none" => { ch.none = true; return Ok(ch); }
        Value::String(s) if s == "required" => { ch.required = true; return Ok(ch); }
        _ => {}
    }
    match tc.get("type").and_then(|t| t.as_str()) {
        Some("function") => {
            ch.required = true;
            ch.allowed.push(tc.get("function").and_then(|f| f.get("name")).and_then(|n| n.as_str()).context("tool_choice function name")?.to_string());
        }
        Some("allowed_tools") => {
            let a = tc.get("allowed_tools").context("allowed_tools")?;
            let mode = a.get("mode").and_then(|m| m.as_str()).unwrap_or("");
            let list = a.get("tools").and_then(|t| t.as_array());
            if (mode != "auto" && mode != "required") || list.is_none() { bail!("allowed_tools requires mode auto or required and a tools array"); }
            ch.required = mode == "required";
            for t in list.unwrap() {
                if t.get("type").and_then(|x| x.as_str()) != Some("function") { bail!("allowed_tools entries must have type function"); }
                ch.allowed.push(t.get("function").and_then(|f| f.get("name")).and_then(|n| n.as_str()).context("allowed_tools function name")?.to_string());
            }
            if ch.allowed.is_empty() {
                if ch.required { bail!("Required allowed_tools must contain at least one function"); }
                ch.none = true; ch.required = false;
            }
        }
        _ => bail!("Invalid tool_choice: {}", serde_json::to_string(&tc).unwrap()),
    }
    for n in &ch.allowed {
        let k = tools.iter().filter(|t| t.get("function").and_then(|f| f.get("name")).and_then(|x| x.as_str()) == Some(n.as_str())).count();
        if n.is_empty() || k != 1 { bail!("tool_choice function name must match exactly one supplied tool: {n}"); }
    }
    Ok(ch)
}

/// The GBNF llama-server (upstream master) builds for a Qwen4 chat request with tools (tool_choice not none).
pub fn tool_call_gbnf4(tools: &Value, ch: &Choice, parallel: bool, k: &Toks4) -> Result<String> {
    with_upstream(|| build(tools, ch, parallel, k))
}

/// PEG arena nodes of permute() over n required arguments (n = 2..=COMMON_CHAT_MAX_PERMUTE; 1 or more: a sequence)
const PERMUTE_NODES: [usize; 7] = [0, 0, 18, 47, 112, 257, 578];
/// arena nodes of the shared JSON parsers, created on first use: json-number, json-bool, json-null, the whole json()
const JN_NUM: usize = 24; const JN_BOOL: usize = 6; const JN_NULL: usize = 4; const JN_ALL: usize = 85;

fn build(tools: &Value, ch: &Choice, parallel: bool, k: &Toks4) -> Result<String> {
    // arena id of the content `until` (named by the required-mode grammar): the parser nodes created before it, counted
    // per construct as qwen3-coder.cpp builds them (measured against the oracle, QWEN4.md 14)
    let mut cid = 63 + parallel as usize;
    let (mut j_num, mut j_bool, mut j_null, mut j_all) = (false, false, false, false);
    let arr = tools.as_array().context("Expected 'tools' to be an array")?;
    let mut c = Conv::new();
    let mut opaque: BTreeSet<u32> = [k.tc, k.tce].into();
    if ch.required { opaque.insert(k.think); opaque.insert(k.think_end); }
    let mut need_xml = false;
    let mut json_full = false;
    let mut json_some: HashSet<&str> = HashSet::new();
    let mut tool_names = vec![];
    for (ti, tool) in arr.iter().enumerate() {
        if tool.get("type").and_then(|t| t.as_str()) != Some("function") { bail!("Unsupported tool type"); }
        let f = tool.get("function").context("Missing tool function")?;
        let name = f.get("name").and_then(|n| n.as_str()).context("Missing tool name")?.to_string();
        if !ch.allowed.is_empty() && !ch.allowed.contains(&name) { continue; }
        let params = match f.get("parameters") { Some(p) if !p.is_null() && !(p.is_object() && p.as_object().unwrap().is_empty()) => p.clone(),
                                                 _ => serde_json::json!({"type": "object", "properties": {}}) };
        let doc = schema_doc(&params)?;
        let mut req = vec![]; let mut opt = vec![];
        cid += 22;
        if let S::Object { props, .. } = &doc.root {
            for (pi, (pn, ps, preq)) in props.iter().enumerate() {
                let rn = format_rule_name(&format!("tool-{ti}-arg-{pi}"));
                let open = format!("(\"<parameter=\" {} \">\\n\")", format_literal(pn));
                let ty = value_types(ps, &doc, &mut HashSet::new());
                let mut all = |n: &mut usize| { if !j_all { *n += JN_ALL - if j_num { JN_NUM } else { 0 } - if j_bool { JN_BOOL } else { 0 } - if j_null { JN_NULL } else { 0 }; j_all = true; j_num = true; j_bool = true; j_null = true; } };
                if ty & T_STR == 0 { cid += 18; all(&mut cid); }
                else if ty == T_STR { cid += 14; }
                else {
                    let alts = [T_OBJ, T_ARR, T_NUM | T_INT, T_BOOL, T_NULL].iter().filter(|&&b| ty & b != 0).count();
                    cid += 22 + 2 * (alts - 1);
                    if ty & (T_OBJ | T_ARR) != 0 { all(&mut cid); }
                    if ty & (T_NUM | T_INT) != 0 && !j_num { cid += JN_NUM; j_num = true; }
                    if ty & T_BOOL != 0 && !j_bool { cid += JN_BOOL; j_bool = true; }
                    if ty & T_NULL != 0 && !j_null { cid += JN_NULL; j_null = true; }
                }
                let body = if ty & T_STR == 0 {
                    json_full = true;
                    let sr = c.visit(&doc, ps, &format!("{rn}-schema"))?;
                    format!("{open} {sr} {}", format_literal("\n</parameter>\n"))
                } else {
                    need_xml = true;
                    if ty != T_STR {
                        if ty & (T_OBJ | T_ARR) != 0 { json_full = true; }
                        if ty & (T_NUM | T_INT) != 0 { json_some.insert("json-number"); }
                        if ty & T_BOOL != 0 { json_some.insert("json-bool"); }
                        if ty & T_NULL != 0 { json_some.insert("json-null"); }
                    }
                    format!("{open} xml-arg-string")
                };
                c.add_rule(&rn, &body);
                if *preq { req.push(rn); } else { opt.push(rn); }
            }
        }
        // required arguments in any order (permute, <= 6), then any optional ones repeated
        let prefix = format_rule_name(&format!("tool-{ti}-args"));
        let mut parts: Vec<(String, bool)> = vec![];
        if req.len() == 1 || req.len() > 6 { parts.push((req.join(" "), true)); }
        else if !req.is_empty() {
            fn perm(c: &mut Conv, req: &[String], rem: u32, prefix: &str, memo: &mut HashMap<u32, String>) -> String {
                if let Some(r) = memo.get(&rem) { return r.clone(); }
                let mut alts = vec![];
                for (i, r) in req.iter().enumerate() {
                    let bit = 1u32 << i;
                    if rem & bit != 0 {
                        let rest = rem & !bit;
                        if rest == 0 { alts.push(r.clone()); } else { let rr = perm(c, req, rest, prefix, memo); alts.push(format!("{r} {rr}")); }
                    }
                }
                let name = c.add_rule(&format!("{prefix}-{rem}"), &alts.join(" | "));
                memo.insert(rem, name.clone());
                name
            }
            let full = (1u32 << req.len()) - 1;
            let r = perm(&mut c, &req, full, &prefix, &mut HashMap::new());
            parts.push((r, false));
        }
        if !opt.is_empty() { parts.push((format!("({})*", opt.join(" | ")), false)); cid += 3; }
        cid += PERMUTE_NODES.get(req.len()).copied().unwrap_or(0);
        let args = match parts.len() {
            0 => String::new(),
            1 if !parts[0].1 && req.len() >= 2 => parts[0].0.clone(),
            1 if parts[0].1 => format!("({})", parts[0].0),
            _ => format!("({})", parts.iter().map(|p| p.0.clone()).collect::<Vec<_>>().join(" ")),
        };
        let open = format!("(\"<function=\" {} \">\")", format_literal(&name));
        let rule = if args.is_empty() { format!("{open} \"\\n\" \"</function>\\n\"") } else { format!("{open} \"\\n\" {args} \"</function>\\n\"") };
        tool_names.push(c.add_rule(&format!("tool-{ti}"), &rule));
    }
    if tool_names.is_empty() { bail!("no tool matches tool_choice"); }
    if need_xml {
        let u = ac_grammar(&mut c, &format!("until-{XML_UNTIL_ID}"), &[chars("\n</parameter>\n")], &opaque,
                           AcKind::Including { rests: &[String::new()], optional: false });
        c.add_rule("xml-arg-string", &u);
    }
    if json_full { for (n, r) in JSON_RULES { c.add_rule(n, r); } }
    else { for (n, r) in JSON_RULES { if json_some.contains(n) { c.add_rule(n, r); } } }
    let choice = format!("({})", tool_names.join(" | "));
    let body = format!("{choice} {} space", tokset(&[k.tce], false));
    if parallel { c.add_rule("tool-call", &format!("{} \"\\n\" {body}", tokset(&[k.tc], false))); }
    let more = if parallel { " tool-call*" } else { "" };
    if ch.required {
        c.add_rule("tool-calls", &format!("{} \"\\n\" {body}{more}", tokset(&[k.tc], false)));
        let te = Sym::T(k.think_end); let tc = Sym::T(k.tc); let nl = Sym::C(10);
        let ru = ac_grammar(&mut c, &format!("until-{THINK_UNTIL_ID}"), &[vec![nl, te], vec![te], vec![tc]], &opaque, AcKind::Excluding);
        let cu = ac_grammar(&mut c, &format!("until-{cid}"), &[vec![nl, nl, tc], vec![nl, tc], vec![tc]], &opaque, AcKind::Excluding);
        let think = tokset(&[k.think], false); let tend = tokset(&[k.think_end], false);
        c.add_rule("root", &format!("\"<|im_start|>assistant\\n\" ({think} space {ru} (\"\\n\" {tend} | {tend} | ))? space {cu} space (tool-calls)"));
    } else {
        c.add_rule("tool-calls-rest", &format!("\"\\n\" {body}{more}"));
        let t = ac_grammar(&mut c, "trigger", &[vec![Sym::T(k.tc)]], &opaque, AcKind::Including { rests: &["tool-calls-rest".to_string()], optional: true });
        c.add_rule("root", &t);
    }
    if !c.errors.is_empty() { bail!("JSON schema conversion failed:\n{}", c.errors.join("\n")); }
    Ok(c.format())
}

//! Tool-call grammar of llama-server --jinja for the Qwen3.5 / Qwen3-Coder XML tool-call format (Qwen3.6 template),
//! reproduced from llama.cpp (common/parsers/qwen3-coder.cpp, common/json-schema.cpp,
//! common/json-schema-to-grammar.cpp, common/peg-parser.cpp build_grammar, src/llama-grammar.cpp):
//!   1. `tool_call_gbnf`: the GBNF text llama-server derives from the request's tools (lazy grammar, root =
//!      tool-call-root, triggered by the <tool_call> token). Checked string-identical against the reference
//!      libllama-common by tools/grammar_check.py (oracle: tools/llama_chat_oracle.sh).
//!   2. `Grammar`: GBNF parser + the pushdown-stack matcher of llama-grammar.cpp (advance_stack, accept, the
//!      candidate rejection over the whole vocabulary). Left factoring of llama.cpp is an optimisation that
//!      does not change the accepted language and is not reproduced. Allowed-token sets checked against the
//!      reference sampler by `xtx grammar-test` + the oracle's `mask` mode.
//!   3. `ToolGrammar`: the lazy wrapper (awaiting the trigger token, then every emitted token must be accepted).
use anyhow::{bail, Context, Result};
use serde_json::Value;
use std::collections::{BTreeMap, HashMap, HashSet};

const RECURSIVE_LIMIT: usize = 128;
thread_local! {
    /// llama.cpp master behaviour of the JSON-schema code (Qwen4 path): boolean schemas (true = any, false = error) and
    /// build_repetition with min > max. Off: the reference build used for Qwen3.6 (grammars stay byte-identical).
    static UPSTREAM: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}
fn upstream() -> bool { UPSTREAM.with(|u| u.get()) }
/// run f with the llama.cpp master JSON-schema behaviour
pub fn with_upstream<T>(f: impl FnOnce() -> T) -> T { UPSTREAM.with(|u| u.set(true)); let r = f(); UPSTREAM.with(|u| u.set(false)); r }

// ================================================================================================ schema (json-schema.cpp)
#[derive(Clone, Copy, PartialEq, Debug)]
pub(crate) enum Fmt { None, Date, Time, DateTime, Uuid }

#[derive(Clone, Debug)]
pub(crate) enum S {
    Any,
    Ref(String),
    AnyOf(Vec<S>),
    AllOf(Vec<S>),
    Const(Value),
    Enum(Vec<Value>),
    Null,
    Bool,
    Number,
    Integer { min: i64, max: i64 },
    Str { pattern: String, fmt: Fmt, min_len: i64, max_len: i64 },
    Array { items: Box<S>, min: i64, max: i64 },
    Tuple(Vec<S>),
    Object { props: Vec<(String, S, bool)>, add: Option<Box<S>> },
}

pub(crate) struct Doc { pub(crate) root: S, refs: HashMap<String, Option<S>> }

struct SBuild<'a> { root: &'a Value, refs: HashMap<String, Option<S>>, depth: usize }

fn is_int(v: &Value) -> bool { v.as_i64().is_some() || v.as_u64().is_some() }

impl<'a> SBuild<'a> {
    fn fail<T>(path: &str, msg: &str) -> Result<T> { bail!("JSON schema error at {path}: {msg}") }
    fn get_count(s: &Value, key: &str, path: &str, def: i64) -> Result<i64> {
        match s.get(key) {
            None => Ok(def),
            Some(v) => match v.as_i64() { Some(x) if is_int(v) && x >= 0 && x <= i32::MAX as i64 => Ok(x), _ => Self::fail(path, &format!("{key} must be a non-negative integer")) },
        }
    }
    fn get_bound(s: &Value, key: &str, path: &str, round_up: bool) -> Result<i64> {
        let v = &s[key];
        if let Some(i) = v.as_i64() { return Ok(i); }
        if let Some(u) = v.as_u64() { return Ok(u as i64); }
        match v.as_f64() { Some(d) => Ok(if round_up { d.ceil() } else { d.floor() } as i64), None => Self::fail(path, &format!("{key} must be a number")) }
    }
    fn get_format(s: &Value, path: &str) -> Result<Fmt> {
        let Some(v) = s.get("format") else { return Ok(Fmt::None) };
        let Some(f) = v.as_str() else { return Self::fail(path, "format must be a string") };
        Ok(match f {
            "date" => Fmt::Date, "time" => Fmt::Time, "date-time" => Fmt::DateTime,
            _ if f == "uuid" || (f.len() == 5 && f.starts_with("uuid") && (b'1'..=b'5').contains(&f.as_bytes()[4])) => Fmt::Uuid,
            _ => Fmt::None,
        })
    }
    fn resolve(&self, r: &str, path: &str) -> Result<&'a Value> {
        let mut t: &'a Value = self.root;
        let toks: Vec<&str> = r[1..].split('/').collect();
        for sel in toks.iter().skip(1) {
            if let Some(o) = t.as_object().filter(|o| o.contains_key(*sel)) { t = &o[*sel]; }
            else if let Some(a) = t.as_array() {
                let idx: usize = sel.parse().unwrap_or(a.len());
                if idx >= a.len() { return Self::fail(path, &format!("cannot resolve $ref {r}, {sel} is out of range")); }
                t = &a[idx];
            } else { return Self::fail(path, &format!("cannot resolve $ref {r}, {sel} not found")); }
        }
        Ok(t)
    }
    fn build_ref(&mut self, v: &Value, path: &str) -> Result<S> {
        let Some(r) = v.as_str() else { return Self::fail(path, "$ref must be a string") };
        if !r.starts_with("#/") { return Self::fail(path, &format!("unsupported $ref {r}, only references into the same document are supported")); }
        if !self.refs.contains_key(r) {
            self.refs.insert(r.to_string(), None);
            let target = self.resolve(r, path)?;
            let n = self.build(target, r)?;
            self.refs.insert(r.to_string(), Some(n));
        }
        Ok(S::Ref(r.to_string()))
    }
    fn alts(&mut self, v: &Value, path: &str, all: bool) -> Result<S> {
        let Some(a) = v.as_array() else { return Self::fail(path, "must be an array of schemas") };
        if a.is_empty() { return Self::fail(path, "must not be empty"); }
        let mut c = vec![];
        for (i, x) in a.iter().enumerate() { c.push(self.build(x, &format!("{path}/{i}"))?); }
        Ok(if all { S::AllOf(c) } else { S::AnyOf(c) })
    }
    fn object(&mut self, s: &Value, path: &str) -> Result<S> {
        let mut req = HashSet::new();
        if let Some(a) = s.get("required").and_then(|r| r.as_array()) { for n in a { if let Some(n) = n.as_str() { req.insert(n.to_string()); } } }
        let mut props = vec![];
        if let Some(p) = s.get("properties") {
            let Some(o) = p.as_object() else { return Self::fail(path, "properties must be an object") };
            for (name, ps) in o { let n = self.build(ps, &format!("{path}/properties/{name}"))?; props.push((name.clone(), n, req.contains(name))); }
        }
        let add = if let Some(a) = s.get("additionalProperties") {
            match a {
                Value::Bool(true) => Some(Box::new(S::Any)),
                Value::Bool(false) => None,
                Value::Object(_) => Some(Box::new(self.build(a, &format!("{path}/additionalProperties"))?)),
                _ => return Self::fail(path, "additionalProperties must be a boolean or a schema"),
            }
        } else if s.get("properties").is_none() { Some(Box::new(S::Any)) } else { None };
        Ok(S::Object { props, add })
    }
    fn array(&mut self, s: &Value, path: &str) -> Result<S> {
        let items = if s.get("items").is_some() || s.get("prefixItems").is_some() {
            let key = if s.get("items").is_some() { "items" } else { "prefixItems" };
            let it = &s[key];
            if let Some(a) = it.as_array() {
                let mut v = vec![];
                for (i, x) in a.iter().enumerate() { v.push(self.build(x, &format!("{path}/{key}/{i}"))?); }
                return Ok(S::Tuple(v));
            }
            self.build(it, &format!("{path}/{key}"))?
        } else { S::Any };
        Ok(S::Array { items: Box::new(items), min: Self::get_count(s, "minItems", path, 0)?, max: Self::get_count(s, "maxItems", path, -1)? })
    }
    fn string(s: &Value, path: &str) -> Result<S> {
        let pattern = match s.get("pattern") { None => String::new(), Some(Value::String(p)) => p.clone(), Some(_) => return Self::fail(path, "pattern must be a string") };
        Ok(S::Str { pattern, fmt: Self::get_format(s, path)?, min_len: Self::get_count(s, "minLength", path, 0)?, max_len: Self::get_count(s, "maxLength", path, -1)? })
    }
    fn integer(s: &Value, path: &str) -> Result<S> {
        let mut min = i64::MIN; let mut max = i64::MAX;
        if s.get("minimum").is_some() { min = Self::get_bound(s, "minimum", path, true)?; }
        else if s.get("exclusiveMinimum").is_some() { min = Self::get_bound(s, "exclusiveMinimum", path, false)?.wrapping_add(1); }
        if s.get("maximum").is_some() { max = Self::get_bound(s, "maximum", path, false)?; }
        else if s.get("exclusiveMaximum").is_some() { max = Self::get_bound(s, "exclusiveMaximum", path, true)?.wrapping_sub(1); }
        Ok(S::Integer { min, max })
    }
    fn build(&mut self, s: &Value, path: &str) -> Result<S> {
        self.depth += 1;
        if self.depth > RECURSIVE_LIMIT { bail!("JSON schema is nested more than {RECURSIVE_LIMIT} levels deep"); }
        let r = self.build_impl(s, path);
        self.depth -= 1;
        r
    }
    fn build_impl(&mut self, s: &Value, path: &str) -> Result<S> {
        if upstream() {
            if let Some(b) = s.as_bool() { return if b { Ok(S::Any) } else { Self::fail(path, "false schema is not supported") }; }
        }
        if !s.is_object() { return Self::fail(path, "schema must be an object"); }
        if let Some(r) = s.get("$ref") { return self.build_ref(r, path); }
        if s.get("oneOf").is_some() || s.get("anyOf").is_some() {
            let key = if s.get("oneOf").is_some() { "oneOf" } else { "anyOf" };
            return self.alts(&s[key], &format!("{path}/{key}"), false);
        }
        let ty = s.get("type").cloned().unwrap_or(Value::Null);
        if let Value::Array(ts) = &ty {
            if ts.is_empty() { return Self::fail(path, "type must not be empty"); }
            let mut c = vec![];
            for (i, t) in ts.iter().enumerate() {
                let mut alt = s.clone();
                alt["type"] = t.clone();
                c.push(self.build(&alt, &format!("{path}/type/{i}"))?);
            }
            return Ok(S::AnyOf(c));
        }
        if let Some(c) = s.get("const") { return Ok(S::Const(c.clone())); }
        if let Some(e) = s.get("enum") {
            match e.as_array() { Some(a) if !a.is_empty() => return Ok(S::Enum(a.clone())), _ => return Self::fail(path, "enum must be a non-empty array") }
        }
        if !ty.is_null() && !ty.is_string() { return Self::fail(path, "type must be a string or an array of strings"); }
        let tn = ty.as_str().unwrap_or("");
        let has_props = s.get("properties").is_some() || s.get("additionalProperties").map(|a| a != &Value::Bool(true)).unwrap_or(false);
        if tn.is_empty() {
            if has_props { return self.object(s, path); }
            if let Some(a) = s.get("allOf") { return self.alts(a, &format!("{path}/allOf"), true); }
            if s.get("items").is_some() || s.get("prefixItems").is_some() { return self.array(s, path); }
            if s.get("pattern").is_some() || s.get("minLength").is_some() || s.get("maxLength").is_some() || Self::get_format(s, path)? != Fmt::None {
                return Self::string(s, path);
            }
            return Ok(S::Any);
        }
        match tn {
            "object" => { if !has_props { if let Some(a) = s.get("allOf") { return self.alts(a, &format!("{path}/allOf"), true); } } self.object(s, path) }
            "string" => { if let Some(a) = s.get("allOf") { return self.alts(a, &format!("{path}/allOf"), true); } Self::string(s, path) }
            "array" => self.array(s, path),
            "integer" => Self::integer(s, path),
            "number" => Ok(S::Number),
            "boolean" => Ok(S::Bool),
            "null" => Ok(S::Null),
            _ => Self::fail(path, &format!("unrecognized type {tn}")),
        }
    }
}

pub(crate) fn schema_doc(v: &Value) -> Result<Doc> {
    let mut b = SBuild { root: v, refs: HashMap::new(), depth: 0 };
    let root = b.build(v, "#")?;
    Ok(Doc { root, refs: b.refs })
}

// value types (bit set)
pub(crate) const T_NULL: u8 = 1; pub(crate) const T_BOOL: u8 = 2; pub(crate) const T_NUM: u8 = 4; pub(crate) const T_INT: u8 = 8; pub(crate) const T_STR: u8 = 16; pub(crate) const T_ARR: u8 = 32; pub(crate) const T_OBJ: u8 = 64;
const T_ALL: u8 = 127;
fn json_type(v: &Value) -> u8 {
    match v { Value::Null => T_NULL, Value::Bool(_) => T_BOOL, Value::Number(_) if is_int(v) => T_INT, Value::Number(_) => T_NUM,
              Value::String(_) => T_STR, Value::Array(_) => T_ARR, Value::Object(_) => T_OBJ }
}
pub(crate) fn value_types(s: &S, d: &Doc, vis: &mut HashSet<String>) -> u8 {
    match s {
        S::Any => T_ALL, S::Null => T_NULL, S::Bool => T_BOOL, S::Number => T_NUM | T_INT, S::Integer { .. } => T_INT, S::Str { .. } => T_STR,
        S::Array { .. } | S::Tuple(_) => T_ARR, S::Object { .. } => T_OBJ, S::Const(v) => json_type(v),
        S::Enum(vs) => vs.iter().fold(0, |a, v| a | json_type(v)),
        S::Ref(r) => {
            let Some(Some(t)) = d.refs.get(r) else { return 0 };
            if !vis.insert(r.clone()) { return 0; }
            let x = value_types(t, d, vis); vis.remove(r); x
        }
        S::AnyOf(c) => c.iter().fold(0, |a, x| a | value_types(x, d, vis)),
        S::AllOf(c) => c.iter().fold(T_ALL, |a, x| a & value_types(x, d, vis)),
    }
}

// ================================================================================================ converter (json-schema-to-grammar.cpp)
const SPACE_RULE: &str = "| \" \" | \"\\n\"{1,2} [ \\t]{0,20}";

fn primitive(name: &str) -> Option<(&'static str, &'static [&'static str])> {
    Some(match name {
        "boolean" => ("(\"true\" | \"false\")", &[]),
        "decimal-part" => ("[0-9]{1,16}", &[]),
        "integral-part" => ("[0] | [1-9] [0-9]{0,15}", &[]),
        "number" => ("(\"-\"? integral-part) (\".\" decimal-part)? ([eE] [-+]? integral-part)?", &["integral-part", "decimal-part"]),
        "integer" => ("(\"-\"? integral-part)", &["integral-part"]),
        "value" => ("object | array | string | number | boolean | null", &["object", "array", "string", "number", "boolean", "null"]),
        "object" => ("\"{\" space ( string \":\" space value (\",\" space string \":\" space value)* )? space \"}\"", &["string", "value"]),
        "array" => ("\"[\" space ( value (\",\" space value)* )? space \"]\"", &["value"]),
        "uuid" => ("\"\\\"\" [0-9a-fA-F]{8} \"-\" [0-9a-fA-F]{4} \"-\" [0-9a-fA-F]{4} \"-\" [0-9a-fA-F]{4} \"-\" [0-9a-fA-F]{12} \"\\\"\"", &[]),
        "char" => ("[^\"\\\\\\x7F\\x00-\\x1F] | [\\\\] ([\"\\\\bfnrt] | \"u\" [0-9a-fA-F]{4})", &[]),
        "string" => ("\"\\\"\" char* \"\\\"\"", &["char"]),
        "null" => ("\"null\"", &[]),
        _ => return None,
    })
}
fn format_rule(name: &str) -> Option<(&'static str, &'static [&'static str])> {
    Some(match name {
        "date" => ("[0-9]{4} \"-\" ( \"0\" [1-9] | \"1\" [0-2] ) \"-\" ( \"0\" [1-9] | [1-2] [0-9] | \"3\" [0-1] )", &[]),
        "time" => ("([01] [0-9] | \"2\" [0-3]) \":\" [0-5] [0-9] \":\" [0-5] [0-9] ( \".\" [0-9]{3} )? ( \"Z\" | ( \"+\" | \"-\" ) ( [01] [0-9] | \"2\" [0-3] ) \":\" [0-5] [0-9] )", &[]),
        "date-time" => ("date \"T\" time", &["date", "time"]),
        "date-string" => ("\"\\\"\" date \"\\\"\"", &["date"]),
        "time-string" => ("\"\\\"\" time \"\\\"\"", &["time"]),
        "date-time-string" => ("\"\\\"\" date-time \"\\\"\"", &["date-time"]),
        _ => return None,
    })
}
fn is_reserved(name: &str) -> bool { name == "root" || primitive(name).is_some() || format_rule(name).is_some() }

/// gbnf literal: "..." with \r \n " \\ escaped
pub fn format_literal(s: &str) -> String {
    let mut o = String::from("\"");
    for c in s.chars() {
        match c { '\r' => o += "\\r", '\n' => o += "\\n", '"' => o += "\\\"", '\\' => o += "\\\\", _ => o.push(c) }
    }
    o.push('"');
    o
}
/// [^a-zA-Z0-9-]+ -> "-"
pub(crate) fn format_rule_name(name: &str) -> String {
    let mut o = String::new(); let mut inv = false;
    for c in name.bytes() {
        if c.is_ascii_alphanumeric() || c == b'-' { o.push(c as char); inv = false; } else if !inv { o.push('-'); inv = true; }
    }
    o
}
/// nlohmann json dump (compact, UTF-8 kept): serde_json's compact form matches for strings/ints/bools/null
fn json_dump(v: &Value) -> String { serde_json::to_string(v).unwrap() }

fn build_repetition(item: &str, min: i64, mut max: i64, sep: &str) -> String {
    if upstream() && min > max { max = min; }
    let has_max = max != i32::MAX as i64;
    if max == 0 { return String::new(); }
    if min == 0 && max == 1 { return format!("{item}?"); }
    if sep.is_empty() {
        if min == 1 && !has_max { return format!("{item}+"); }
        if min == 0 && !has_max { return format!("{item}*"); }
        return format!("{item}{{{min},{}}}", if has_max { max.to_string() } else { String::new() });
    }
    let mut r = format!("{item} {}", build_repetition(&format!("({sep} {item})"), if min == 0 { 0 } else { min - 1 }, if has_max { max - 1 } else { max }, ""));
    if min == 0 { r = format!("({r})?"); }
    r
}

fn build_min_max_int(mut min: i64, max: i64, out: &mut String, decimals_left: i64, top: bool) -> Result<()> {
    let has_min = min != i64::MIN; let has_max = max != i64::MAX;
    fn digit_range(out: &mut String, from: u8, to: u8) { out.push('['); if from == to { out.push(from as char); } else { out.push(from as char); out.push('-'); out.push(to as char); } out.push(']'); }
    fn more_digits(out: &mut String, min_d: i64, max_d: i64) {
        out.push_str("[0-9]");
        if min_d == max_d && min_d == 1 { return; }
        out.push('{'); out.push_str(&min_d.to_string());
        if max_d != min_d { out.push(','); if max_d != i32::MAX as i64 { out.push_str(&max_d.to_string()); } }
        out.push('}');
    }
    fn uniform_range(out: &mut String, from: &[u8], to: &[u8]) {
        let mut i = 0;
        while i < from.len() && i < to.len() && from[i] == to[i] { i += 1; }
        if i > 0 { out.push('"'); out.push_str(std::str::from_utf8(&from[..i]).unwrap()); out.push('"'); }
        if i < from.len() && i < to.len() {
            if i > 0 { out.push(' '); }
            let sub_len = from.len() - i - 1;
            if sub_len > 0 {
                let from_sub = &from[i + 1..]; let to_sub = &to[i + 1..];
                let zeros = vec![b'0'; sub_len]; let nines = vec![b'9'; sub_len];
                let mut to_reached = false;
                out.push('(');
                if from_sub == &zeros[..] {
                    digit_range(out, from[i], to[i] - 1); out.push(' '); more_digits(out, sub_len as i64, sub_len as i64);
                } else {
                    out.push('['); out.push(from[i] as char); out.push_str("] ");
                    out.push('('); uniform_range(out, from_sub, &nines); out.push(')');
                    if from[i] < to[i] - 1 {
                        out.push_str(" | ");
                        if to_sub == &nines[..] { digit_range(out, from[i] + 1, to[i]); to_reached = true; } else { digit_range(out, from[i] + 1, to[i] - 1); }
                        out.push(' '); more_digits(out, sub_len as i64, sub_len as i64);
                    }
                }
                if !to_reached { out.push_str(" | "); digit_range(out, to[i], to[i]); out.push(' '); uniform_range(out, &zeros, to_sub); }
                out.push(')');
            } else {
                out.push('['); out.push(from[i] as char); out.push('-'); out.push(to[i] as char); out.push(']');
            }
        }
    }
    if has_min && has_max {
        if min < 0 && max < 0 {
            out.push_str("\"-\" ("); build_min_max_int(-max, -min, out, decimals_left, true)?; out.push(')');
            return Ok(());
        }
        if min < 0 {
            out.push_str("\"-\" ("); build_min_max_int(0, -min, out, decimals_left, true)?; out.push_str(") | ");
            min = 0;
        }
        let mut min_s = min.to_string().into_bytes();
        let max_s = max.to_string().into_bytes();
        for digits in min_s.len()..max_s.len() {
            uniform_range(out, &min_s, &vec![b'9'; digits]);
            min_s = format!("1{}", "0".repeat(digits)).into_bytes();
            out.push_str(" | ");
        }
        uniform_range(out, &min_s, &max_s);
        return Ok(());
    }
    let less = (decimals_left - 1).max(1);
    if has_min {
        if min < 0 {
            out.push_str("\"-\" ("); build_min_max_int(i64::MIN, -min, out, decimals_left, false)?; out.push_str(") | [0] | [1-9] ");
            more_digits(out, 0, decimals_left - 1);
        } else if min == 0 {
            if top { out.push_str("[0] | [1-9] "); more_digits(out, 0, less); } else { more_digits(out, 1, decimals_left); }
        } else if min <= 9 {
            let c = b'0' + min as u8;
            let rs = if top { b'1' } else { b'0' };
            if c > rs { digit_range(out, rs, c - 1); out.push(' '); more_digits(out, 1, less); out.push_str(" | "); }
            digit_range(out, c, b'9'); out.push(' '); more_digits(out, 0, less);
        } else {
            let min_s = min.to_string().into_bytes();
            let len = min_s.len() as i64;
            let c = min_s[0];
            if c > b'1' { digit_range(out, if top { b'1' } else { b'0' }, c - 1); out.push(' '); more_digits(out, len, less); out.push_str(" | "); }
            digit_range(out, c, c); out.push_str(" (");
            build_min_max_int(std::str::from_utf8(&min_s[1..]).unwrap().parse::<i64>().unwrap_or(0), i64::MAX, out, less, false)?;
            out.push(')');
            if c < b'9' { out.push_str(" | "); digit_range(out, c + 1, b'9'); out.push(' '); more_digits(out, len - 1, less); }
        }
        return Ok(());
    }
    if has_max {
        if max >= 0 {
            if top { out.push_str("\"-\" [1-9] "); more_digits(out, 0, less); out.push_str(" | "); }
            build_min_max_int(0, max, out, decimals_left, true)?;
        } else {
            out.push_str("\"-\" ("); build_min_max_int(-max, i64::MAX, out, decimals_left, false)?; out.push(')');
        }
        return Ok(());
    }
    bail!("At least one of min_value or max_value must be set")
}

/// length of a GBNF escape at s[pos] (keep in sync with parse_char), 0 if none
fn gbnf_escape_length(p: &[u8], pos: usize) -> usize {
    if pos + 1 >= p.len() || p[pos] != b'\\' { return 0; }
    let nhex = match p[pos + 1] { b'x' => 2, b'u' => 4, b'U' => 8, b't' | b'r' | b'n' | b'\\' | b'"' | b'[' | b']' | b'-' => return 2, _ => return 0 };
    if pos + 2 + nhex > p.len() { return 0; }
    if !p[pos + 2..pos + 2 + nhex].iter().all(|h| h.is_ascii_hexdigit()) { return 0; }
    2 + nhex
}

enum PatErr { Unsupported(String), Invalid(String) }

pub(crate) struct Conv { rules: BTreeMap<String, String>, resolving: HashSet<String>, pub(crate) errors: Vec<String>, depth: usize }

impl Conv {
    pub(crate) fn new() -> Self { let mut rules = BTreeMap::new(); rules.insert("space".to_string(), SPACE_RULE.to_string()); Conv { rules, resolving: HashSet::new(), errors: vec![], depth: 0 } }
    pub(crate) fn add_rule(&mut self, name: &str, rule: &str) -> String {
        let esc = format_rule_name(name);
        if self.rules.get(&esc).map(|r| r == rule).unwrap_or(true) { self.rules.insert(esc.clone(), rule.to_string()); return esc; }
        let mut i = 0;
        while self.rules.get(&format!("{esc}{i}")).map(|r| r != rule).unwrap_or(false) { i += 1; }
        let key = format!("{esc}{i}");
        self.rules.insert(key.clone(), rule.to_string());
        key
    }
    fn add_primitive(&mut self, name: &str, rule: (&'static str, &'static [&'static str])) -> String {
        let n = self.add_rule(name, rule.0);
        for dep in rule.1 {
            let Some(r) = primitive(dep).or_else(|| format_rule(dep)) else { self.errors.push(format!("Rule {dep} not known")); continue };
            if !self.rules.contains_key(*dep) { self.add_primitive(dep, r); }
        }
        n
    }
    fn visit_primitive(&mut self, rule_name: &str, ty: &str) -> String { self.add_primitive(if rule_name == "root" { "root" } else { ty }, primitive(ty).unwrap()) }
    fn union(&mut self, d: &Doc, name: &str, alts: &[S]) -> Result<String> {
        let mut v = vec![];
        for (i, a) in alts.iter().enumerate() { v.push(self.visit(d, a, &format!("{name}{}{i}", if name.is_empty() { "alternative-" } else { "-" }))?); }
        Ok(v.join(" | "))
    }
    fn not_strings(&mut self, strings: &[String]) -> Result<String> {
        // trie over code points, children ordered by code point
        struct Node { ch: BTreeMap<u32, usize>, pat: bool }
        let mut nodes = vec![Node { ch: BTreeMap::new(), pat: false }];
        for s in strings {
            let mut cur = 0;
            for c in s.chars() {
                let nx = match nodes[cur].ch.get(&(c as u32)) { Some(&n) => n, None => { nodes.push(Node { ch: BTreeMap::new(), pat: false }); let n = nodes.len() - 1; nodes[cur].ch.insert(c as u32, n); n } };
                cur = nx;
            }
            nodes[cur].pat = true;
        }
        let char_rule = self.add_primitive("char", primitive("char").unwrap());
        let mut out = String::from("[\"] ( ");
        fn visit(nodes: &[Node], idx: usize, depth: usize, out: &mut String, cr: &str) -> Result<()> {
            if depth >= RECURSIVE_LIMIT { bail!("JSON schema property name is longer than {RECURSIVE_LIMIT} chars"); }
            let mut rejects = String::new(); let mut first = true;
            for (&cpt, &child) in &nodes[idx].ch {
                let c = char::from_u32(cpt).unwrap();
                rejects.push(c);
                if first { first = false; } else { out.push_str(" | "); }
                out.push('['); out.push(c); out.push(']');
                if !nodes[child].ch.is_empty() { out.push_str(" ("); visit(nodes, child, depth + 1, out, cr)?; out.push(')'); } else { out.push(' '); out.push_str(cr); out.push('+'); }
            }
            if !nodes[idx].ch.is_empty() { out.push_str(" | [^\""); out.push_str(&rejects); out.push_str("] "); out.push_str(cr); out.push('*'); }
            Ok(())
        }
        visit(&nodes, 0, 0, &mut out, &char_rule)?;
        out.push_str(" )");
        if !nodes[0].pat { out.push('?'); }
        out.push_str(" [\"]");
        Ok(out)
    }
    fn resolve_ref(&mut self, d: &Doc, r: &str) -> Result<String> {
        let frag = match r.find('#') { Some(i) => &r[i + 1..], None => r };
        let mut ref_name = format!("ref{}", format_rule_name(frag));
        if !self.rules.contains_key(&ref_name) && !self.resolving.contains(r) {
            let Some(Some(t)) = d.refs.get(r) else { self.errors.push(format!("Unresolved $ref {r}")); return Ok(String::new()) };
            self.resolving.insert(r.to_string());
            ref_name = self.visit(d, t, &ref_name)?;
            self.resolving.remove(r);
        }
        Ok(ref_name)
    }
    fn object_rule(&mut self, d: &Doc, props: &[(String, &S)], required: &HashSet<String>, name: &str, add: Option<&S>) -> Result<String> {
        let sep = if name.is_empty() { "" } else { "-" };
        let mut req = vec![]; let mut opt = vec![];
        let mut kv: HashMap<String, String> = HashMap::new();
        let mut names = vec![];
        for (pn, ps) in props {
            let pr = self.visit(d, ps, &format!("{name}{sep}{pn}"))?;
            let k = self.add_rule(&format!("{name}{sep}{pn}-kv"), &format!("{} space \":\" space {pr}", format_literal(&json_dump(&Value::String(pn.clone())))));
            kv.insert(pn.clone(), k);
            if required.contains(pn) { req.push(pn.clone()); } else { opt.push(pn.clone()); }
            names.push(pn.clone());
        }
        if let Some(a) = add {
            let sub = format!("{name}{sep}additional");
            let vr = if !matches!(a, S::Any) { self.visit(d, a, &format!("{sub}-value"))? } else { self.add_primitive("value", primitive("value").unwrap()) };
            let kr = if names.is_empty() { self.add_primitive("string", primitive("string").unwrap()) } else { let ns = self.not_strings(&names)?; self.add_rule(&format!("{sub}-k"), &ns) };
            let k = self.add_rule(&format!("{sub}-kv"), &format!("{kr} \":\" space {vr}"));
            kv.insert("*".into(), k);
            opt.push("*".into());
        }
        if req.is_empty() && opt.is_empty() { return Ok("\"{\" space \"}\"".into()); }
        let mut rule = String::from("\"{\" space ");
        for (i, r) in req.iter().enumerate() { if i > 0 { rule += " \",\" space "; } rule += &kv[r]; }
        if !opt.is_empty() {
            rule += " (";
            if !req.is_empty() { rule += " \",\" space ( "; }
            fn rec(c: &mut Conv, ks: &[String], first_opt: bool, kv: &HashMap<String, String>, name: &str, sep: &str) -> String {
                if ks.is_empty() { return String::new(); }
                let k = &ks[0];
                let kvn = &kv[k];
                let comma = format!("( \",\" space {kvn} )");
                let mut res = if first_opt { format!("{comma}{}", if k == "*" { "*" } else { "?" }) } else { format!("{kvn}{}", if k == "*" { format!(" {comma}*") } else { String::new() }) };
                if ks.len() > 1 {
                    let inner = rec(c, &ks[1..], true, kv, name, sep);
                    res += " ";
                    res += &c.add_rule(&format!("{name}{sep}{k}-rest"), &inner);
                }
                res
            }
            for i in 0..opt.len() { if i > 0 { rule += " | "; } rule += &rec(self, &opt[i..], false, &kv, name, sep); }
            if !req.is_empty() { rule += " )"; }
            rule += " )?";
        }
        rule += " space \"}\"";
        Ok(rule)
    }
    fn all_of(&mut self, d: &Doc, children: &[S], name: &str, rule_name: &str) -> Result<String> {
        let mut required = HashSet::new();
        let mut props: Vec<(String, &S)> = vec![];
        let mut enum_values: BTreeMap<String, usize> = BTreeMap::new();
        let mut leaves: Vec<&S> = vec![];
        fn add<'s>(d: &'s Doc, c: &'s S, is_req: bool, depth: usize, props: &mut Vec<(String, &'s S)>, required: &mut HashSet<String>,
                   enums: &mut BTreeMap<String, usize>, leaves: &mut Vec<&'s S>) -> Result<()> {
            if depth >= RECURSIVE_LIMIT { bail!("JSON schema is nested more than {RECURSIVE_LIMIT} levels deep"); }
            match c {
                S::Ref(r) => { if let Some(Some(t)) = d.refs.get(r) { add(d, t, is_req, depth + 1, props, required, enums, leaves)?; } }
                S::Object { props: ps, .. } => { for (n, s, _) in ps { props.push((n.clone(), s)); if is_req { required.insert(n.clone()); } } }
                S::Enum(vs) => { for v in vs { *enums.entry(format_literal(&json_dump(v))).or_insert(0) += 1; } }
                _ => { if is_req && !matches!(c, S::Any) { leaves.push(c); } }
            }
            Ok(())
        }
        for ch in children {
            if let S::AnyOf(alts) = ch { for a in alts { add(d, a, false, 0, &mut props, &mut required, &mut enum_values, &mut leaves)?; } }
            else { add(d, ch, true, 0, &mut props, &mut required, &mut enum_values, &mut leaves)?; }
        }
        if !enum_values.is_empty() {
            let inter: Vec<String> = enum_values.iter().filter(|(_, &n)| n == children.len()).map(|(k, _)| k.clone()).collect();
            if !inter.is_empty() { return Ok(self.add_rule(rule_name, &format!("({})", inter.join(" | ")))); }
        }
        if props.is_empty() && !leaves.is_empty() {
            if leaves.len() == 1 { let l = leaves[0].clone(); return self.visit(d, &l, name); }
            let mut all_num = true; let mut any_int = false; let mut lo = i64::MIN; let mut hi = i64::MAX;
            for l in &leaves {
                match l { S::Integer { min, max } => { any_int = true; lo = lo.max(*min); hi = hi.min(*max); } S::Number => {} _ => all_num = false }
            }
            if all_num {
                if lo > hi { bail!("allOf has an empty numeric range"); }
                if any_int { return self.visit(d, &S::Integer { min: lo, max: hi }, name); }
                let l = leaves[0].clone();
                return self.visit(d, &l, name);
            }
        }
        let r = self.object_rule(d, &props, &required, name, None)?;
        Ok(self.add_rule(rule_name, &r))
    }
    fn visit_pattern(&mut self, pattern: &str, name: &str) -> String {
        let snap = self.rules.clone();
        match self.pattern_to_rule(pattern, name) {
            Ok(r) => r,
            Err(PatErr::Unsupported(_)) => { self.rules = snap; let s = self.add_primitive("string", primitive("string").unwrap()); self.add_rule(name, &s) }
            Err(PatErr::Invalid(e)) => { self.rules = snap; self.errors.push(format!("Invalid pattern {pattern}: {e}")); String::new() }
        }
    }
    fn pattern_to_rule(&mut self, pattern: &str, name: &str) -> std::result::Result<String, PatErr> {
        let pb = pattern.as_bytes();
        if pb.len() < 2 || pb[0] != b'^' || pb[pb.len() - 1] != b'$' { return Err(PatErr::Unsupported("not anchored".into())); }
        let sub: Vec<u8> = pb[1..pb.len() - 1].to_vec();
        let mut sub_ids: HashMap<String, String> = HashMap::new();
        let mut i = 0usize; let mut depth = 0usize;
        let to_rule = |ls: &(String, bool)| if ls.1 { format!("\"{}\"", ls.0) } else { ls.0.clone() };
        fn is_nonlit(c: u8) -> bool { b"|.()[]{}*+?^$".contains(&c) }
        fn transform(c: &mut Conv, sub: &[u8], i: &mut usize, depth: &mut usize, name: &str, sub_ids: &mut HashMap<String, String>,
                     to_rule: &dyn Fn(&(String, bool)) -> String) -> std::result::Result<(String, bool), PatErr> {
            let len = sub.len();
            let mut seq: Vec<(String, bool)> = vec![];
            let join = |seq: &Vec<(String, bool)>| -> (String, bool) {
                let mut ret: Vec<(String, bool)> = vec![]; let mut lit = String::new();
                for it in seq { if it.1 { lit += &it.0; } else { if !lit.is_empty() { ret.push((std::mem::take(&mut lit), true)); } ret.push(it.clone()); } }
                if !lit.is_empty() { ret.push((lit, true)); }
                (ret.iter().map(to_rule).collect::<Vec<_>>().join(" "), false)
            };
            while *i < len {
                let ch = sub[*i];
                if ch == b'.' { seq.push((c.add_rule("dot", "[^\\x0A\\x0D]"), false)); *i += 1; }
                else if ch == b'(' {
                    *i += 1;
                    if *i < len && sub[*i] == b'?' { if *i + 1 < len && sub[*i + 1] == b':' { *i += 2; } else { return Err(PatErr::Unsupported("group".into())); } }
                    *depth += 1;
                    if *depth > RECURSIVE_LIMIT { return Err(PatErr::Unsupported("deep".into())); }
                    let t = transform(c, sub, i, depth, name, sub_ids, to_rule)?;
                    seq.push((format!("({})", to_rule(&t)), false));
                } else if ch == b')' {
                    *i += 1;
                    if *depth == 0 { return Err(PatErr::Invalid("unbalanced parentheses".into())); }
                    *depth -= 1;
                    return Ok(join(&seq));
                } else if ch == b'^' || ch == b'$' { return Err(PatErr::Unsupported("anchor".into())); }
                else if ch == b'[' {
                    let mut sq = vec![b'['];
                    *i += 1;
                    while *i < len && sub[*i] != b']' {
                        if sub[*i] == b'\\' {
                            let el = gbnf_escape_length(sub, *i);
                            if el == 0 { return Err(PatErr::Unsupported("escape".into())); }
                            sq.extend_from_slice(&sub[*i..*i + el]); *i += el;
                        } else { sq.push(sub[*i]); *i += 1; }
                    }
                    if *i >= len { return Err(PatErr::Invalid("unterminated character class".into())); }
                    sq.push(b']'); *i += 1;
                    seq.push((String::from_utf8_lossy(&sq).into_owned(), false));
                } else if ch == b'|' { seq.push(("|".into(), false)); *i += 1; }
                else if ch == b'*' || ch == b'+' || ch == b'?' {
                    let Some(last) = seq.last_mut() else { return Err(PatErr::Invalid("nothing to repeat".into())) };
                    *last = (format!("{}{}", to_rule(last), ch as char), false);
                    *i += 1;
                } else if ch == b'{' {
                    let mut cb = vec![b'{'];
                    *i += 1;
                    while *i < len && sub[*i] != b'}' { cb.push(sub[*i]); *i += 1; }
                    if *i >= len { return Err(PatErr::Unsupported("curly".into())); }
                    cb.push(b'}'); *i += 1;
                    let inner = String::from_utf8_lossy(&cb[1..cb.len() - 1]).into_owned();
                    let nums: Vec<&str> = inner.split(',').collect();
                    let (mut mn, mut mx) = (0i64, i32::MAX as i64);
                    let pi = |s: &str| s.trim().parse::<i32>().map(|v| v as i64).map_err(|_| PatErr::Unsupported("num".into()));
                    if nums.len() == 1 { mn = pi(nums[0])?; mx = mn; }
                    else if nums.len() == 2 { if !nums[0].is_empty() { mn = pi(nums[0])?; } if !nums[1].is_empty() { mx = pi(nums[1])?; } }
                    else { return Err(PatErr::Unsupported("curly values".into())); }
                    if seq.is_empty() { return Err(PatErr::Invalid("nothing to repeat".into())); }
                    let (sub_s, is_lit) = seq.last().cloned().unwrap();
                    let item = if is_lit { format!("\"{sub_s}\"") } else {
                        let n = sub_ids.len();
                        match sub_ids.get(&sub_s) { Some(id) => id.clone(), None => { let id = c.add_rule(&format!("{name}-{}", n + 1), &sub_s); sub_ids.insert(sub_s.clone(), id.clone()); id } }
                    };
                    *seq.last_mut().unwrap() = (build_repetition(&item, mn, mx, ""), false);
                } else {
                    let mut lit = String::new();
                    while *i < len {
                        if sub[*i] == b'\\' {
                            if *i == len - 1 { return Err(PatErr::Invalid("trailing backslash".into())); }
                            let nx = sub[*i + 1];
                            if b"^$.[]()|{}*+?".contains(&nx) { *i += 1; lit.push(sub[*i] as char); *i += 1; }
                            else {
                                let el = gbnf_escape_length(sub, *i);
                                if el == 0 { return Err(PatErr::Unsupported("escape".into())); }
                                lit += &String::from_utf8_lossy(&sub[*i..*i + el]); *i += el;
                            }
                        } else if sub[*i] == b'"' { lit += "\\\""; *i += 1; }
                        else if !is_nonlit(sub[*i]) && (*i == len - 1 || lit.is_empty() || sub[*i + 1] == b'.' || !is_nonlit(sub[*i + 1])) {
                            // one UTF-8 byte at a time, like the C++ char loop
                            let st = *i; *i += 1;
                            while *i < len && (sub[*i] & 0xC0) == 0x80 { *i += 1; }
                            lit += &String::from_utf8_lossy(&sub[st..*i]);
                        } else { break; }
                    }
                    if lit.is_empty() { return Err(PatErr::Unsupported("character".into())); }
                    seq.push((lit, true));
                }
            }
            Ok(join(&seq))
        }
        let t = transform(self, &sub, &mut i, &mut depth, name, &mut sub_ids, &to_rule)?;
        let rule = to_rule(&t);
        if depth != 0 { return Err(PatErr::Invalid("unbalanced parentheses".into())); }
        Ok(self.add_rule(name, &format!("\"\\\"\" ({rule}) \"\\\"\"")))
    }
    pub(crate) fn visit(&mut self, d: &Doc, s: &S, name: &str) -> Result<String> {
        self.depth += 1;
        if self.depth > RECURSIVE_LIMIT { bail!("JSON schema is nested more than {RECURSIVE_LIMIT} levels deep"); }
        let r = self.visit_impl(d, s, name);
        self.depth -= 1;
        r
    }
    fn visit_impl(&mut self, d: &Doc, s: &S, name: &str) -> Result<String> {
        let rule_name = if is_reserved(name) { format!("{name}-") } else if name.is_empty() { "root".to_string() } else { name.to_string() };
        let sub_name = format!("{name}{}", if name.is_empty() { "" } else { "-" });
        Ok(match s {
            S::Ref(r) => { let x = self.resolve_ref(d, r)?; self.add_rule(&rule_name, &x) }
            S::AnyOf(c) => { let x = self.union(d, name, c)?; self.add_rule(&rule_name, &x) }
            S::AllOf(c) => self.all_of(d, c, name, &rule_name)?,
            S::Const(v) => self.add_rule(&rule_name, &format_literal(&json_dump(v))),
            S::Enum(vs) => { let x = vs.iter().map(|v| format_literal(&json_dump(v))).collect::<Vec<_>>().join(" | "); self.add_rule(&rule_name, &format!("({x})")) }
            S::Object { props, add } => {
                if props.is_empty() && matches!(add.as_deref(), Some(S::Any)) {
                    let o = self.add_primitive("object", primitive("object").unwrap());
                    return Ok(self.add_rule(&rule_name, &o));
                }
                let ps: Vec<(String, &S)> = props.iter().map(|(n, s, _)| (n.clone(), s)).collect();
                let req: HashSet<String> = props.iter().filter(|p| p.2).map(|p| p.0.clone()).collect();
                let r = self.object_rule(d, &ps, &req, name, add.as_deref())?;
                self.add_rule(&rule_name, &r)
            }
            S::Tuple(items) => {
                let mut r = String::from("\"[\" space ");
                for (i, it) in items.iter().enumerate() { if i > 0 { r += " \",\" space "; } r += &self.visit(d, it, &format!("{sub_name}tuple-{i}"))?; }
                r += " space \"]\"";
                self.add_rule(&rule_name, &r)
            }
            S::Array { items, min, max } => {
                if matches!(**items, S::Any) && *min == 0 && *max < 0 { return Ok(self.visit_primitive(&rule_name, "array")); }
                let ir = self.visit(d, items, &format!("{sub_name}item"))?;
                let mx = if *max < 0 { i32::MAX as i64 } else { *max };
                self.add_rule(&rule_name, &format!("\"[\" space {} space \"]\"", build_repetition(&ir, *min, mx, "\",\" space")))
            }
            S::Str { pattern, fmt, min_len, max_len } => {
                if !pattern.is_empty() { return Ok(self.visit_pattern(pattern, &rule_name)); }
                if *fmt == Fmt::Uuid { return Ok(self.visit_primitive(&rule_name, "uuid")); }
                if *fmt != Fmt::None {
                    let pn = format!("{}-string", match fmt { Fmt::Date => "date", Fmt::Time => "time", _ => "date-time" });
                    let p = self.add_primitive(&pn, format_rule(&pn).unwrap());
                    return Ok(self.add_rule(&rule_name, &p));
                }
                if *min_len > 0 || *max_len >= 0 {
                    let cr = self.add_primitive("char", primitive("char").unwrap());
                    let mx = if *max_len < 0 { i32::MAX as i64 } else { *max_len };
                    return Ok(self.add_rule(&rule_name, &format!("\"\\\"\" {} \"\\\"\"", build_repetition(&cr, *min_len, mx, ""))));
                }
                self.visit_primitive(&rule_name, "string")
            }
            S::Integer { min, max } => {
                if *min == i64::MIN && *max == i64::MAX { return Ok(self.visit_primitive(&rule_name, "integer")); }
                let mut o = String::from("(");
                build_min_max_int(*min, *max, &mut o, 16, true)?;
                o.push(')');
                self.add_rule(&rule_name, &o)
            }
            S::Number => self.visit_primitive(&rule_name, "number"),
            S::Bool => self.visit_primitive(&rule_name, "boolean"),
            S::Null => self.visit_primitive(&rule_name, "null"),
            S::Any => { let v = self.add_primitive("value", primitive("value").unwrap()); self.add_rule(&rule_name, &v) }
        })
    }
    pub(crate) fn format(&self) -> String { self.rules.iter().map(|(k, v)| format!("{k} ::= {v}\n")).collect() }
}

// ================================================================================================ the Qwen3-Coder tool-call grammar
pub(crate) const JSON_RULES: [(&str, &str); 7] = [
    ("json-array", "\"[\" space (\"]\" | json-value (space \",\" space json-value)* space \"]\")"),
    ("json-bool", "\"true\" | \"false\""),
    ("json-null", "\"null\""),
    ("json-number", "\"-\"? (\"0\" | [1-9] [0-9]*) (\".\" [0-9]+)? ((\"e\" | \"E\") [+-]? [0-9]+)?"),
    ("json-object", "\"{\" space (\"}\" | json-string space \":\" space json-value (space \",\" space json-string space \":\" space json-value)* space \"}\")"),
    ("json-string", "\"\\\"\" ( [^\"\\\\] | \"\\\\\" ( [\"\\\\/ bfnrt] | \"u\" [0-9a-fA-F]{4} ) )* \"\\\"\""),
    ("json-value", "json-object | json-array | json-string | json-number | json-bool | json-null"),
];
/// id of the `ac` parser node of xml-arg-string in llama.cpp's PEG arena (fixed: the parsers created before
/// it do not depend on the tools); the GBNF rule names carry it
const AC_ID: usize = 28;
const ARG_END: &str = "\n</parameter>\n";

/// gbnf char class element (peg-parser.cpp gbnf_escape_char_class)
fn esc_class(c: u32) -> String {
    match c {
        0x2d | 0x5d | 0x5b | 0x5c => format!("\\{}", char::from_u32(c).unwrap()),
        0x0a => "\\n".into(), 0x09 => "\\t".into(), 0x0d => "\\r".into(),
        0x20..=0x7e => char::from_u32(c).unwrap().to_string(),
        _ if c <= 0xff => format!("\\x{c:02X}"),
        _ if c <= 0xffff => format!("\\u{c:04X}"),
        _ => format!("\\U{c:08X}"),
    }
}
pub(crate) fn class(chars: &[u32], neg: bool) -> String { format!("[{}{}]", if neg { "^" } else { "" }, chars.iter().map(|&c| esc_class(c)).collect::<String>()) }

/// "everything up to and including the first occurrence of `delim`" (gbnf_including_grammar with one delimiter: the
/// Aho-Corasick automaton of one string = KMP)
fn including_grammar(c: &mut Conv, prefix: &str, delim: &str) -> String {
    let s: Vec<u32> = delim.chars().map(|c| c as u32).collect();
    let n = s.len();
    // failure function
    let mut fail = vec![0usize; n + 1];
    for q in 1..n { let mut f = fail[q]; while f > 0 && s[f] != s[q] { f = fail[f]; } fail[q + 1] = if s[f] == s[q] && q > 0 { f + 1 } else { 0 }; }
    let next = |mut q: usize, ch: u32| -> usize { loop { if q < n && s[q] == ch { return q + 1; } if q == 0 { return 0; } q = fail[q]; } };
    let alphabet: Vec<u32> = { let mut a: Vec<u32> = s.clone(); a.sort(); a.dedup(); a };
    let name = |q: usize| -> String { if q == 0 { prefix.to_string() } else { format!("{prefix}-{q:02}") } };
    for q in 0..n {
        let mut buckets: BTreeMap<usize, Vec<u32>> = BTreeMap::new();
        let mut completing = vec![]; let mut specific = vec![];
        for &ch in &alphabet {
            let d = next(q, ch);
            if d == n { completing.push(ch); specific.push(ch); } else if d != 0 { buckets.entry(d).or_default().push(ch); specific.push(ch); }
        }
        let mut alts = vec![];
        if !completing.is_empty() { alts.push(class(&completing, false)); }
        for (d, chars) in &buckets { alts.push(format!("{} {}", class(chars, false), name(*d))); }
        alts.push(format!("{} {}", class(&specific, true), name(0)));
        c.add_rule(&name(q), &alts.join(" | "));
    }
    name(0)
}

/// The GBNF llama-server builds for an OpenAI `tools` array with the Qwen3.6 template (tool_choice auto: lazy,
/// root = tool-call-root; `required`: min one call). Err for requests llama-server rejects (bad tools / schemas).
pub fn tool_call_gbnf(tools: &Value, parallel: bool, required: bool) -> Result<String> {
    let arr = tools.as_array().context("Expected 'tools' to be an array")?;
    let mut c = Conv::new();
    let mut need_xml = false;
    let mut json_full = false;
    let mut json_some: HashSet<&str> = HashSet::new();
    let mut tool_names = vec![];
    for (ti, tool) in arr.iter().enumerate() {
        if tool.get("type").and_then(|t| t.as_str()) != Some("function") { bail!("Unsupported tool type"); }
        let f = tool.get("function").context("Missing tool function")?;
        let name = f.get("name").and_then(|n| n.as_str()).context("Missing tool name")?.to_string();
        let params = match f.get("parameters") { Some(p) if !p.is_null() && !(p.is_object() && p.as_object().unwrap().is_empty()) => p.clone(),
                                                 _ => serde_json::json!({"type": "object", "properties": {}}) };
        let doc = schema_doc(&params)?;
        let mut req = vec![]; let mut opt = vec![];
        if let S::Object { props, .. } = &doc.root {
            for (pi, (pn, ps, preq)) in props.iter().enumerate() {
                let rn = format_rule_name(&format!("tool-{ti}-arg-{pi}"));
                let open = format!("(\"<parameter=\" {} \">\\n\")", format_literal(pn));
                let ty = value_types(ps, &doc, &mut HashSet::new());
                let body = if ty & T_STR == 0 {
                    // JSON value constrained by the schema (p.schema(p.json(), ...): json-value & co. become reachable)
                    json_full = true;
                    let sr = c.visit(&doc, ps, &format!("{rn}-schema"))?;
                    format!("{open} {sr} {}", format_literal(ARG_END))
                } else if ty == T_STR {
                    need_xml = true;
                    format!("{open} xml-arg-string")
                } else {
                    need_xml = true;
                    if ty & (T_OBJ | T_ARR) != 0 { json_full = true; }
                    if ty & (T_NUM | T_INT) != 0 { json_some.insert("json-number"); }
                    if ty & T_BOOL != 0 { json_some.insert("json-bool"); }
                    if ty & T_NULL != 0 { json_some.insert("json-null"); }
                    format!("{open} xml-arg-string")
                };
                c.add_rule(&rn, &body);
                if *preq { req.push(rn); } else { opt.push(rn); }
            }
        }
        // arguments: required ones in any order (permute, <= 6), then any optional ones repeated
        let prefix = format_rule_name(&format!("tool-{ti}-args"));
        let mut parts: Vec<(String, bool)> = vec![]; // (gbnf, is_sequence)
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
        if !opt.is_empty() { parts.push((format!("({})*", opt.join(" | ")), false)); }
        let args = match parts.len() {
            0 => String::new(),
            1 if !parts[0].1 && req.len() >= 2 => parts[0].0.clone(),       // rule reference
            1 if parts[0].1 => format!("({})", parts[0].0),                    // sequence of required args
            _ => format!("({})", parts.iter().map(|p| p.0.clone()).collect::<Vec<_>>().join(" ")),
        };
        let open = format!("(\"<function=\" {} \">\\n\")", format_literal(&name));
        let rule = if args.is_empty() { format!("{open} \"</function>\\n\"") } else { format!("{open} {args} \"</function>\\n\"") };
        let tn = c.add_rule(&format!("tool-{ti}"), &rule);
        tool_names.push(tn);
    }
    if need_xml {
        let ac = including_grammar(&mut c, &format!("ac-{AC_ID}"), ARG_END);
        c.add_rule("xml-arg-string", &ac);
    }
    if json_full { for (n, r) in JSON_RULES { c.add_rule(n, r); } }
    else { for (n, r) in JSON_RULES { if json_some.contains(n) { c.add_rule(n, r); } } }
    let choice = format!("({})", tool_names.join(" | "));
    c.add_rule("tool-call", &format!("\"<tool_call>\\n\" {choice} \"</tool_call>\" space"));
    let root = match (parallel, required) {
        (true, false) => "(tool-call tool-call*)?", (true, true) => "(tool-call tool-call*)", (false, false) => "tool-call?", (false, true) => "tool-call",
    };
    c.add_rule("tool-call-root", root);
    c.add_rule("root", "tool-call-root");
    if !c.errors.is_empty() { bail!("JSON schema conversion failed:\n{}", c.errors.join("\n")); }
    Ok(c.format())
}

// ================================================================================================ GBNF parser + matcher (llama-grammar.cpp)
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
enum Ty { End, Alt, RuleRef, Char, CharNot, CharRngUpper, CharAlt, CharAny, Token, TokenNot, TokenAlt, TokenRngUpper }
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
struct El { ty: Ty, v: u32 }
/// position of an element: (rule, index)
type Pos = (u32, u32);
type Stack = Vec<Pos>;

#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct Partial { value: u32, n_remain: i32 }

/// decode_utf8 of llama-grammar.cpp: code points of `src` (stops at a NUL byte) continuing `p`, with a terminating 0
fn decode_utf8(src: &[u8], p: Partial) -> (Vec<u32>, Partial) {
    const LOOKUP: [i32; 16] = [1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 2, 2, 3, 4];
    let mut cps = Vec::with_capacity(src.len() + 1);
    let mut i = 0usize;
    let at = |i: usize| -> u8 { if i < src.len() { src[i] } else { 0 } };
    let mut value = p.value; let mut n_remain = p.n_remain;
    while at(i) != 0 && n_remain > 0 {
        let nb = at(i);
        if nb >> 6 != 2 { cps.push(0); return (cps, Partial { value: 0, n_remain: -1 }); }
        value = (value << 6) + (nb as u32 & 0x3f); i += 1; n_remain -= 1;
    }
    if p.n_remain > 0 && n_remain == 0 { cps.push(value); }
    while at(i) != 0 {
        let fb = at(i);
        n_remain = LOOKUP[(fb >> 4) as usize] - 1;
        if n_remain < 0 { cps.clear(); cps.push(0); return (cps, Partial { value: 0, n_remain }); }
        let mask = (1u32 << (7 - n_remain)) - 1;
        value = fb as u32 & mask;
        i += 1;
        while at(i) != 0 && n_remain > 0 { value = (value << 6) + (at(i) as u32 & 0x3f); i += 1; n_remain -= 1; }
        if n_remain == 0 { cps.push(value); }
    }
    cps.push(0);
    (cps, Partial { value, n_remain })
}

struct Parser { syms: HashMap<String, u32>, rules: Vec<Vec<El>> }

fn is_word(c: u8) -> bool { c.is_ascii_alphanumeric() || c == b'-' }

impl Parser {
    fn at(s: &[u8], i: usize) -> u8 { if i < s.len() { s[i] } else { 0 } }
    fn space(s: &[u8], mut i: usize, nl: bool) -> usize {
        loop {
            let c = Self::at(s, i);
            if c == b'#' { while Self::at(s, i) != 0 && Self::at(s, i) != b'\r' && Self::at(s, i) != b'\n' { i += 1; } }
            else if c == b' ' || c == b'\t' || (nl && (c == b'\r' || c == b'\n')) { i += 1; } else { return i; }
        }
    }
    fn name(s: &[u8], i: usize) -> Result<usize> { let mut j = i; while is_word(Self::at(s, j)) { j += 1; } if j == i { bail!("expecting name at {i}"); } Ok(j) }
    fn int(s: &[u8], i: usize) -> Result<usize> { let mut j = i; while Self::at(s, j).is_ascii_digit() { j += 1; } if j == i { bail!("expecting integer at {i}"); } Ok(j) }
    fn hex(s: &[u8], i: usize, n: usize) -> Result<(u32, usize)> {
        let mut v = 0u32; let mut j = i;
        while j < i + n && Self::at(s, j) != 0 {
            let c = Self::at(s, j);
            let d = match c { b'a'..=b'f' => c - b'a' + 10, b'A'..=b'F' => c - b'A' + 10, b'0'..=b'9' => c - b'0', _ => break };
            v = (v << 4) + d as u32; j += 1;
        }
        if j != i + n { bail!("expecting {n} hex chars"); }
        Ok((v, j))
    }
    fn chr(s: &[u8], i: usize) -> Result<(u32, usize)> {
        let c = Self::at(s, i);
        if c == b'\\' {
            return match Self::at(s, i + 1) {
                b'x' => Self::hex(s, i + 2, 2), b'u' => Self::hex(s, i + 2, 4), b'U' => Self::hex(s, i + 2, 8),
                b't' => Ok((9, i + 2)), b'r' => Ok((13, i + 2)), b'n' => Ok((10, i + 2)),
                c2 @ (b'\\' | b'"' | b'[' | b']' | b'-') => Ok((c2 as u32, i + 2)),
                _ => bail!("unknown escape at {i}"),
            };
        }
        if c == 0 { bail!("unexpected end of input"); }
        // decode_utf8 (single code point, may overrun at NUL)
        const L: [usize; 16] = [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 3, 4];
        let len = L[(c >> 4) as usize];
        let mut v = (c & ((1u16 << (8 - len)) - 1) as u8) as u32;
        let mut j = i + 1;
        while j < i + len && Self::at(s, j) != 0 { v = (v << 6) + (Self::at(s, j) as u32 & 0x3f); j += 1; }
        Ok((v, j))
    }
    fn sym(&mut self, name: &str) -> u32 { let n = self.syms.len() as u32; *self.syms.entry(name.to_string()).or_insert(n) }
    fn gen_sym(&mut self, base: &str) -> u32 { let n = self.syms.len() as u32; self.syms.insert(format!("{base}_{n}"), n); n }
    fn add_rule(&mut self, id: u32, r: Vec<El>) { if self.rules.len() <= id as usize { self.rules.resize(id as usize + 1, vec![]); } self.rules[id as usize] = r; }
    fn alternates(&mut self, s: &[u8], i: usize, rn: &str, id: u32, nested: bool, depth: u32) -> Result<usize> {
        let mut rule = vec![];
        let mut p = self.sequence(s, i, rn, &mut rule, nested, depth)?;
        while Self::at(s, p) == b'|' {
            rule.push(El { ty: Ty::Alt, v: 0 });
            p = Self::space(s, p + 1, true);
            p = self.sequence(s, p, rn, &mut rule, nested, depth)?;
        }
        rule.push(El { ty: Ty::End, v: 0 });
        self.add_rule(id, rule);
        Ok(p)
    }
    fn sequence(&mut self, s: &[u8], i: usize, rn: &str, rule: &mut Vec<El>, nested: bool, depth: u32) -> Result<usize> {
        let mut last = rule.len();
        let mut p = i;
        let mut n_prev: u64 = 1;
        let reps = |this: &mut Parser, rule: &mut Vec<El>, last: usize, n_prev: &mut u64, mn: u64, mx: u64| -> Result<()> {
            let no_max = mx == u64::MAX;
            if last == rule.len() { bail!("expecting preceding item to */+/?/{{"); }
            let prev: Vec<El> = rule[last..].to_vec();
            let total = if !no_max && mx > 0 { mx } else if mn > 0 { mn } else { 1 };
            if *n_prev * total > 2000 { bail!("too many repetitions"); }
            if mn == 0 { rule.truncate(last); } else { for _ in 1..mn { rule.extend_from_slice(&prev); } }
            let mut last_rec = 0u32;
            let n_opt = if no_max { 1 } else { mx - mn };
            for k in 0..n_opt {
                let mut rec = prev.clone();
                let rid = this.gen_sym(rn);
                if k > 0 || no_max { rec.push(El { ty: Ty::RuleRef, v: if no_max { rid } else { last_rec } }); }
                rec.push(El { ty: Ty::Alt, v: 0 });
                rec.push(El { ty: Ty::End, v: 0 });
                this.add_rule(rid, rec);
                last_rec = rid;
            }
            if n_opt > 0 { rule.push(El { ty: Ty::RuleRef, v: last_rec }); }
            *n_prev *= total;
            Ok(())
        };
        while Self::at(s, p) != 0 {
            let c = Self::at(s, p);
            if c == b'"' {
                p += 1; last = rule.len(); n_prev = 1;
                while Self::at(s, p) != b'"' {
                    if Self::at(s, p) == 0 { bail!("unexpected end of input"); }
                    let (v, q) = Self::chr(s, p)?; p = q;
                    rule.push(El { ty: Ty::Char, v });
                }
                p = Self::space(s, p + 1, nested);
            } else if c == b'[' {
                p += 1;
                let mut st = Ty::Char;
                if Self::at(s, p) == b'^' { p += 1; st = Ty::CharNot; }
                last = rule.len(); n_prev = 1;
                while Self::at(s, p) != b']' {
                    if Self::at(s, p) == 0 { bail!("unexpected end of input"); }
                    let (v, q) = Self::chr(s, p)?; p = q;
                    let ty = if last < rule.len() { Ty::CharAlt } else { st };
                    rule.push(El { ty, v });
                    if Self::at(s, p) == b'-' && Self::at(s, p + 1) != b']' {
                        if Self::at(s, p + 1) == 0 { bail!("unexpected end of input"); }
                        let (e, q) = Self::chr(s, p + 1)?; p = q;
                        rule.push(El { ty: Ty::CharRngUpper, v: e });
                    }
                }
                p = Self::space(s, p + 1, nested);
            } else if c == b'<' || c == b'!' {
                let mut ty = Ty::Token;
                if c == b'!' { ty = Ty::TokenNot; p += 1; }
                if Self::at(s, p) != b'<' || Self::at(s, p + 1) != b'[' { bail!("only <[id,...]> token sets are supported"); }
                // <[id,id-id,...]> (llama-grammar.cpp parse_token): first TOKEN / TOKEN_NOT, then TOKEN_ALT, ranges
                // with TOKEN_RNG_UPPER
                last = rule.len(); n_prev = 1;
                let start = rule.len();
                let mut q = p + 2;
                loop {
                    let e = Self::int(s, q)?;
                    let id: u32 = std::str::from_utf8(&s[q..e])?.parse()?;
                    rule.push(El { ty: if rule.len() == start { ty } else { Ty::TokenAlt }, v: id });
                    q = e;
                    if Self::at(s, q) == b'-' {
                        let e2 = Self::int(s, q + 1)?;
                        let hi: u32 = std::str::from_utf8(&s[q + 1..e2])?.parse()?;
                        if hi < id { bail!("invalid token range at {q}"); }
                        rule.push(El { ty: Ty::TokenRngUpper, v: hi });
                        q = e2;
                    }
                    if Self::at(s, q) != b',' { break; }
                    q += 1;
                }
                if Self::at(s, q) != b']' || Self::at(s, q + 1) != b'>' { bail!("expecting ]> at {q}"); }
                p = Self::space(s, q + 2, nested);
            } else if is_word(c) {
                let e = Self::name(s, p)?;
                let id = self.sym(std::str::from_utf8(&s[p..e])?);
                p = Self::space(s, e, nested);
                last = rule.len(); n_prev = 1;
                rule.push(El { ty: Ty::RuleRef, v: id });
            } else if c == b'(' {
                if depth >= 256 { bail!("grammar recursion depth limit exceeded"); }
                p = Self::space(s, p + 1, true);
                let before = self.syms.len() as u64;
                let sub = self.gen_sym(rn);
                p = self.alternates(s, p, rn, sub, true, depth + 1)?;
                n_prev = (self.syms.len() as u64 - before).max(1);
                last = rule.len();
                rule.push(El { ty: Ty::RuleRef, v: sub });
                if Self::at(s, p) != b')' { bail!("expecting ')' at {p}"); }
                p = Self::space(s, p + 1, nested);
            } else if c == b'.' {
                last = rule.len(); n_prev = 1;
                rule.push(El { ty: Ty::CharAny, v: 0 });
                p = Self::space(s, p + 1, nested);
            } else if c == b'*' { p = Self::space(s, p + 1, nested); reps(self, rule, last, &mut n_prev, 0, u64::MAX)?; }
            else if c == b'+' { p = Self::space(s, p + 1, nested); reps(self, rule, last, &mut n_prev, 1, u64::MAX)?; }
            else if c == b'?' { p = Self::space(s, p + 1, nested); reps(self, rule, last, &mut n_prev, 0, 1)?; }
            else if c == b'{' {
                p = Self::space(s, p + 1, nested);
                if !Self::at(s, p).is_ascii_digit() { bail!("expecting an int at {p}"); }
                let e = Self::int(s, p)?;
                let mn: u64 = std::str::from_utf8(&s[p..e])?.parse()?;
                p = Self::space(s, e, nested);
                let mut mx = u64::MAX;
                if Self::at(s, p) == b'}' { mx = mn; p = Self::space(s, p + 1, nested); }
                else if Self::at(s, p) == b',' {
                    p = Self::space(s, p + 1, nested);
                    if Self::at(s, p).is_ascii_digit() { let e = Self::int(s, p)?; mx = std::str::from_utf8(&s[p..e])?.parse()?; p = Self::space(s, e, nested); }
                    if Self::at(s, p) != b'}' { bail!("expecting '}}' at {p}"); }
                    p = Self::space(s, p + 1, nested);
                } else { bail!("expecting ',' at {p}"); }
                if mn > 2000 { bail!("number of repetitions exceeds sane defaults"); }
                if mx != u64::MAX && mx > 2000 { mx = u64::MAX; }
                reps(self, rule, last, &mut n_prev, mn, mx)?;
            } else { break; }
        }
        Ok(p)
    }
    fn parse(src: &str) -> Result<Parser> {
        let s = src.as_bytes();
        let mut ps = Parser { syms: HashMap::new(), rules: vec![] };
        let mut p = Self::space(s, 0, true);
        while Self::at(s, p) != 0 {
            let e = Self::name(s, p)?;
            let q = Self::space(s, e, false);
            let id = ps.sym(std::str::from_utf8(&s[p..e])?);
            let name = std::str::from_utf8(&s[p..e])?.to_string();
            if !(Self::at(s, q) == b':' && Self::at(s, q + 1) == b':' && Self::at(s, q + 2) == b'=') { bail!("expecting ::= at {q}"); }
            let q = Self::space(s, q + 3, true);
            let mut q = ps.alternates(s, q, &name, id, false, 0)?;
            if Self::at(s, q) == b'\r' { q += if Self::at(s, q + 1) == b'\n' { 2 } else { 1 }; }
            else if Self::at(s, q) == b'\n' { q += 1; }
            else if Self::at(s, q) != 0 { bail!("expecting newline or end at {q}"); }
            p = Self::space(s, q, true);
        }
        for r in &ps.rules {
            if r.is_empty() { bail!("Undefined rule"); }
            for e in r { if e.ty == Ty::RuleRef && (e.v as usize >= ps.rules.len() || ps.rules[e.v as usize].is_empty()) { bail!("Undefined rule identifier"); } }
        }
        Ok(ps)
    }
}

/// a parsed grammar with its current set of pushdown stacks (llama_grammar without the lazy part)
#[derive(Clone)]
pub struct Grammar { rules: std::sync::Arc<Vec<Vec<El>>>, stacks: Vec<Stack>, partial: Partial, opaque: std::sync::Arc<Vec<(u32, u32)>> }

impl Grammar {
    pub fn new(src: &str, root: &str) -> Result<Self> {
        let ps = Parser::parse(src)?;
        let &start = ps.syms.get(root).with_context(|| format!("grammar does not contain a '{root}' symbol"))?;
        let rules = std::sync::Arc::new(ps.rules);
        let mut stacks = vec![];
        let r = &rules[start as usize];
        let mut i = 0usize;
        loop {
            let mut st = vec![];
            if !matches!(r[i].ty, Ty::End | Ty::Alt) { st.push((start, i as u32)); }
            advance(&rules, st, &mut stacks);
            while !matches!(r[i].ty, Ty::End | Ty::Alt) { i += 1; }
            if r[i].ty == Ty::Alt { i += 1; } else { break; }
        }
        let opaque = std::sync::Arc::new(opaque_tokens(&rules));
        Ok(Grammar { rules, stacks, partial: Partial::default(), opaque })
    }
    fn el(&self, p: Pos) -> El { self.rules[p.0 as usize][p.1 as usize] }
    /// llama_grammar_is_opaque: a token named by a token rule (never matches char rules)
    pub fn is_opaque(&self, id: i32) -> bool {
        let id = id as u32;
        let k = self.opaque.partition_point(|r| r.0 <= id);
        k > 0 && self.opaque[k - 1].1 >= id
    }
    pub fn has_tokens(&self) -> bool { !self.opaque.is_empty() }
    pub fn can_end(&self) -> bool { self.stacks.iter().any(|s| s.is_empty()) }
    /// only EOG can follow (every stack is complete)
    pub fn finished(&self) -> bool { !self.stacks.is_empty() && self.stacks.iter().all(|s| s.is_empty()) }
    /// llama_grammar_accept_token (not a token-typed grammar element: all chars of the piece)
    pub fn accept_piece(&mut self, token: i32, piece: &[u8]) -> Result<()> {
        let (cps, part) = decode_utf8(piece, self.partial);
        // a token grammar (llama.cpp master): the mask rejects a piece that does not continue a partial character
        if self.has_tokens() && part.n_remain < 0 { bail!("Invalid UTF-8 continuation in piece ({token})"); }
        let opaque = self.is_opaque(token);
        let mut new: Vec<Stack> = vec![];
        for st in &self.stacks {
            if st.is_empty() { continue; }
            let top = self.el(*st.last().unwrap());
            if matches!(top.ty, Ty::Token | Ty::TokenNot) {
                let (ok, nx) = match_token(&self.rules, *st.last().unwrap(), token);
                if ok {
                    let mut ns = st[..st.len() - 1].to_vec();
                    if !matches!(self.el(nx).ty, Ty::End | Ty::Alt) { ns.push(nx); }
                    advance(&self.rules, ns, &mut new);
                }
                continue;
            }
            if opaque { continue; }
            let mut cur = vec![st.clone()];
            for &c in &cps[..cps.len() - 1] {
                let mut next = vec![];
                for s in &cur { accept_chr(&self.rules, s, c, &mut next); }
                cur = next;
                if cur.is_empty() { break; }
            }
            for s in cur { if !new.contains(&s) { new.push(s); } }
        }
        self.stacks = new;
        self.partial = part;
        if self.stacks.is_empty() { bail!("Unexpected empty grammar stack after accepting piece ({token})"); }
        Ok(())
    }
    /// indices of the candidates (decoded pieces) that no stack accepts (llama_grammar_reject_candidates)
    fn reject(&self, cands: &[Cand]) -> Vec<u32> {
        struct Level { stacks: Vec<Stack>, i: usize, cur: Vec<u32>, rejects: Vec<u32> }
        let mut levels = vec![Level { stacks: self.stacks.clone(), i: 0, cur: (0..cands.len() as u32).collect(), rejects: vec![] }];
        loop {
            let nl = levels.len();
            let lv = levels.last_mut().unwrap();
            if lv.i == lv.stacks.len() || lv.cur.is_empty() {
                if nl == 1 { break; }
                let cur = std::mem::take(&mut lv.cur);
                levels.pop();
                let parent = levels.last_mut().unwrap();
                parent.rejects.extend(cur);
                parent.cur = std::mem::take(&mut parent.rejects);
                parent.i += 1;
                continue;
            }
            let depth = nl - 1;
            let st = lv.stacks[lv.i].clone();
            let mut rejects = vec![]; let mut next = vec![]; let mut next_stacks = vec![];
            if !reject_step(&self.rules, &st, cands, depth, &lv.cur, &mut rejects, &mut next, &mut next_stacks) {
                lv.cur = rejects; lv.i += 1; continue;
            }
            lv.rejects = rejects;
            levels.push(Level { stacks: next_stacks, i: 0, cur: next, rejects: vec![] });
        }
        std::mem::take(&mut levels[0].cur)
    }
}

struct Cand<'a> { cps: &'a [u32], partial: Partial, id: i32, opaque: bool }

fn is_end(e: El) -> bool { matches!(e.ty, Ty::End | Ty::Alt) }

/// llama_grammar_match_token: (token in the set == positive, position after the set)
fn match_token(rules: &[Vec<El>], p: Pos, token: i32) -> (bool, Pos) {
    let r = &rules[p.0 as usize];
    let mut i = p.1 as usize;
    let positive = r[i].ty == Ty::Token;
    let id = token as u32;
    let mut found = false;
    loop {
        if r[i + 1].ty == Ty::TokenRngUpper { found = found || (r[i].v <= id && id <= r[i + 1].v); i += 2; }
        else { found = found || r[i].v == id; i += 1; }
        if r[i].ty != Ty::TokenAlt { break; }
    }
    (found == positive, (p.0, i as u32))
}
/// llama_grammar_opaque_tokens: every id a token rule names, merged into sorted inclusive ranges
fn opaque_tokens(rules: &[Vec<El>]) -> Vec<(u32, u32)> {
    let mut v = vec![];
    for r in rules {
        for i in 0..r.len() {
            if matches!(r[i].ty, Ty::Token | Ty::TokenNot | Ty::TokenAlt) {
                let hi = if i + 1 < r.len() && r[i + 1].ty == Ty::TokenRngUpper { r[i + 1].v } else { r[i].v };
                v.push((r[i].v, hi));
            }
        }
    }
    v.sort();
    let mut m: Vec<(u32, u32)> = vec![];
    for x in v { match m.last_mut() { Some(l) if x.0 as u64 <= l.1 as u64 + 1 => l.1 = l.1.max(x.1), _ => m.push(x) } }
    m
}

/// llama_grammar_advance_stack: expand rule references until every stack ends at a terminal (or is empty)
fn advance(rules: &[Vec<El>], stack: Stack, out: &mut Vec<Stack>) {
    let mut todo = vec![stack];
    let mut seen: HashSet<Stack> = HashSet::new();
    while let Some(cur) = todo.pop() {
        if !seen.insert(cur.clone()) { continue; }
        let Some(&top) = cur.last() else { if !out.contains(&cur) { out.push(cur); } continue };
        let e = rules[top.0 as usize][top.1 as usize];
        match e.ty {
            Ty::RuleRef => {
                let r = &rules[e.v as usize];
                let mut sp = 0usize;
                loop {
                    let mut ns = cur[..cur.len() - 1].to_vec();
                    if !is_end(rules[top.0 as usize][top.1 as usize + 1]) { ns.push((top.0, top.1 + 1)); }
                    if !is_end(r[sp]) { ns.push((e.v, sp as u32)); }
                    todo.push(ns);
                    while !is_end(r[sp]) { sp += 1; }
                    if r[sp].ty == Ty::Alt { sp += 1; } else { break; }
                }
            }
            Ty::Char | Ty::CharNot | Ty::CharAny | Ty::Token | Ty::TokenNot => { if !out.contains(&cur) { out.push(cur); } }
            _ => panic!("grammar: stack left on a non-terminal element"),
        }
    }
}

/// llama_grammar_match_char: (matched, position after the char class)
fn match_char(rules: &[Vec<El>], p: Pos, c: u32) -> (bool, Pos) {
    let r = &rules[p.0 as usize];
    let mut i = p.1 as usize;
    let pos_char = matches!(r[i].ty, Ty::Char | Ty::CharAny);
    let mut found = false;
    loop {
        if r[i + 1].ty == Ty::CharRngUpper { found = found || (r[i].v <= c && c <= r[i + 1].v); i += 2; }
        else if r[i].ty == Ty::CharAny { found = true; i += 1; }
        else { found = found || r[i].v == c; i += 1; }
        if r[i].ty != Ty::CharAlt { break; }
    }
    (found == pos_char, (p.0, i as u32))
}
fn match_partial(rules: &[Vec<El>], p: Pos, pu: Partial) -> bool {
    let r = &rules[p.0 as usize];
    let mut i = p.1 as usize;
    let pos_char = matches!(r[i].ty, Ty::Char | Ty::CharAny);
    let (pv, nr) = (pu.value, pu.n_remain);
    if nr < 0 || (nr == 1 && pv < 2) { return false; }
    let mut low = pv << (nr * 6);
    let high = low | ((1u32 << (nr * 6)) - 1);
    if low == 0 { if nr == 2 { low = 1 << 11; } else if nr == 3 { low = 1 << 16; } }
    loop {
        if r[i + 1].ty == Ty::CharRngUpper { if r[i].v <= high && low <= r[i + 1].v { return pos_char; } i += 2; }
        else if r[i].ty == Ty::CharAny { return true; }
        else { if low <= r[i].v && r[i].v <= high { return pos_char; } i += 1; }
        if r[i].ty != Ty::CharAlt { break; }
    }
    !pos_char
}
fn accept_chr(rules: &[Vec<El>], st: &Stack, c: u32, out: &mut Vec<Stack>) {
    let Some(&top) = st.last() else { return };
    let e = rules[top.0 as usize][top.1 as usize];
    if matches!(e.ty, Ty::Token | Ty::TokenNot) { return; }
    let (ok, after) = match_char(rules, top, c);
    if ok {
        let mut ns = st[..st.len() - 1].to_vec();
        if !is_end(rules[after.0 as usize][after.1 as usize]) { ns.push(after); }
        advance(rules, ns, out);
    }
}
#[allow(clippy::too_many_arguments)]
fn reject_step(rules: &[Vec<El>], st: &Stack, cands: &[Cand], depth: usize, cur: &[u32], rejects: &mut Vec<u32>, next: &mut Vec<u32>, next_stacks: &mut Vec<Stack>) -> bool {
    let Some(&top) = st.last() else {
        for &i in cur { let t = &cands[i as usize]; if t.cps[depth] != 0 || t.partial.n_remain != 0 { rejects.push(i); } }
        return false;
    };
    let e = rules[top.0 as usize][top.1 as usize];
    if matches!(e.ty, Ty::Token | Ty::TokenNot) {
        for &i in cur {
            let t = &cands[i as usize];
            if depth > 0 {
                // char rules already consumed part of this token: accept only if they consumed all of it
                if t.cps[depth] != 0 || t.partial.n_remain != 0 { rejects.push(i); }
            } else if t.partial.n_remain < 0 || !match_token(rules, top, t.id).0 { rejects.push(i); }
        }
        return false;
    }
    for &i in cur {
        let t = &cands[i as usize];
        if t.opaque { rejects.push(i); }
        else if t.cps[depth] == 0 { if t.partial.n_remain != 0 && !match_partial(rules, top, t.partial) { rejects.push(i); } }
        else if match_char(rules, top, t.cps[depth]).0 { next.push(i); } else { rejects.push(i); }
    }
    let after = match_char(rules, top, 0).1;
    let mut sa = st[..st.len() - 1].to_vec();
    if !is_end(rules[after.0 as usize][after.1 as usize]) { sa.push(after); }
    advance(rules, sa, next_stacks);
    true
}

// ================================================================================================ vocabulary + lazy tool grammar
/// token pieces as the grammar sees them (llama_vocab::token_to_piece with special tokens rendered) and EOG flags
pub struct GVocab { pieces: Vec<Vec<u8>>, dec: Vec<(Vec<u32>, Partial)>, pub eog: Vec<bool> }
impl GVocab {
    pub fn new(pieces: Vec<Vec<u8>>, eog_ids: &[i32]) -> Self {
        let dec = pieces.iter().map(|p| decode_utf8(p, Partial::default())).collect();
        let mut eog = vec![false; pieces.len()];
        for &e in eog_ids { if (e as usize) < eog.len() { eog[e as usize] = true; } }
        GVocab { pieces, dec, eog }
    }
    pub fn n(&self) -> usize { self.pieces.len() }
}

/// lazy tool-call grammar (llama_grammar with lazy = true and one trigger token)
#[derive(Clone)]
pub struct ToolGrammar { pub g: Grammar, pub awaiting: bool, trigger: i32 }

impl ToolGrammar {
    pub fn new(gbnf: &str, trigger: i32) -> Result<Self> { Ok(ToolGrammar { g: Grammar::new(gbnf, "root")?, awaiting: true, trigger }) }
    /// llama_grammar_accept_impl
    pub fn accept(&mut self, v: &GVocab, tok: i32) -> Result<()> {
        if self.awaiting {
            if tok == self.trigger { self.awaiting = false; return self.g.accept_piece(tok, &v.pieces[tok as usize]); }
            return Ok(());
        }
        if v.eog[tok as usize] { if self.g.can_end() { return Ok(()); } bail!("grammar: end of generation inside a tool call"); }
        self.g.accept_piece(tok, &v.pieces[tok as usize])
    }
    /// whether the grammar sampler would keep this token (llama_grammar_apply_impl on a single candidate)
    pub fn allows(&self, v: &GVocab, tok: i32) -> bool {
        if self.awaiting { return true; }
        let t = tok as usize;
        if v.eog[t] { return self.g.can_end(); }
        let p = &v.pieces[t];
        if p.is_empty() || p[0] == 0 { return false; }
        let dec = if self.g.partial.n_remain == 0 && self.g.partial.value == 0 { v.dec[t].clone() } else { decode_utf8(p, self.g.partial) };
        self.g.reject(&[Cand { cps: &dec.0, partial: dec.1, id: tok, opaque: self.g.is_opaque(tok) }]).is_empty()
    }
    /// allowed-token bit set over the whole vocabulary (bit i of word i/32)
    pub fn mask(&self, v: &GVocab) -> Vec<u32> {
        let n = v.n();
        let mut bits = vec![0u32; n.div_ceil(32)];
        if self.awaiting { for b in bits.iter_mut() { *b = !0; } return bits; }
        let can_end = self.g.can_end();
        let plain = self.g.partial.n_remain == 0 && self.g.partial.value == 0;
        let owned: Vec<(Vec<u32>, Partial)> = if plain { vec![] } else { (0..n).map(|t| decode_utf8(&v.pieces[t], self.g.partial)).collect() };
        let mut cands = vec![];
        let mut ids = vec![];
        for t in 0..n {
            if v.eog[t] { if can_end { bits[t / 32] |= 1 << (t % 32); } continue; }
            let p = &v.pieces[t];
            if p.is_empty() || p[0] == 0 { continue; }
            let d = if plain { &v.dec[t] } else { &owned[t] };
            cands.push(Cand { cps: &d.0, partial: d.1, id: t as i32, opaque: self.g.is_opaque(t as i32) });
            ids.push(t);
        }
        let rej = self.g.reject(&cands);
        let mut ok = vec![true; cands.len()];
        for r in rej { ok[r as usize] = false; }
        for (k, &t) in ids.iter().enumerate() { if ok[k] { bits[t / 32] |= 1 << (t % 32); } }
        bits
    }
}

// ================================================================================================ request -> grammar, CLI checks
pub enum ToolChoice { Auto, None, Required }
/// tool_choice as llama-server reads it (a non-string value falls back to "auto")
pub fn tool_choice(body: &Value) -> Result<ToolChoice> {
    match body.get("tool_choice").and_then(|v| v.as_str()).unwrap_or("auto") {
        "auto" => Ok(ToolChoice::Auto), "none" => Ok(ToolChoice::None), "required" => Ok(ToolChoice::Required),
        x => bail!("Invalid tool_choice: {x}"),
    }
}
/// the tool-call grammar of a chat request (None: no tools or tool_choice none); parallel_tool_calls defaults to the
/// template capability (true for Qwen3.6, as llama-server /props reports)
pub fn request_gbnf(body: &Value) -> Result<Option<String>> {
    let tools = body.get("tools").filter(|t| t.as_array().map(|a| !a.is_empty()).unwrap_or(false));
    let Some(tools) = tools else { return Ok(None) };
    let tc = tool_choice(body)?;
    if matches!(tc, ToolChoice::None) { return Ok(None); }
    let parallel = body.get("parallel_tool_calls").and_then(|v| v.as_bool()).unwrap_or(true);
    Ok(Some(tool_call_gbnf(tools, parallel, matches!(tc, ToolChoice::Required))?))
}

pub(crate) fn fnv(v: &[i32]) -> u64 {
    let mut h: u64 = 1469598103934665603;
    for &t in v { for b in 0..4 { h ^= ((t >> (8 * b)) & 0xff) as u64; h = h.wrapping_mul(1099511628211); } }
    h
}

/// xtx grammar-dump --body REQUEST.json             GBNF of the request's tool-call grammar
/// xtx grammar-test <gguf> --pieces LLAMA_PIECES     token pieces / EOG flags vs the oracle's `pieces` dump
/// xtx grammar-test <gguf> --spec SPEC.json           allowed-token count/hash per step (same output as the oracle's `mask`)
pub fn cmd(a: &[String]) -> Result<()> {
    use crate::opt;
    if a[1] == "grammar-dump" {
        let body: Value = serde_json::from_str(&std::fs::read_to_string(opt(a, "--body").context("--body")?)?)?;
        match request_gbnf(&body)? { Some(g) => print!("{g}"), None => println!("(no grammar)") }
        return Ok(());
    }
    let g = crate::gguf::Gguf::open(&a[2])?;
    let tk = crate::tokenizer::Tokenizer::from_gguf(&g)?;
    let v = GVocab::new(tk.pieces(), &tk.eog_ids());
    if let Some(f) = opt(a, "--pieces") {
        let txt = std::fs::read_to_string(f)?;
        let (mut n, mut bad_piece, mut bad_eog) = (0, 0, 0);
        for l in txt.lines() {
            let mut it = l.split(' ');
            let (Some(id), Some(eog)) = (it.next(), it.next()) else { continue };
            let hex = it.next().unwrap_or("");
            let id: usize = id.parse()?;
            let bytes: Vec<u8> = (0..hex.len() / 2).map(|i| u8::from_str_radix(&hex[2 * i..2 * i + 2], 16).unwrap()).collect();
            n += 1;
            if id >= v.n() || v.pieces[id] != bytes { bad_piece += 1; if bad_piece <= 5 { println!("piece differs: token {id}"); } }
            if id < v.n() && v.eog[id] != (eog == "1") { bad_eog += 1; println!("eog differs: token {id}"); }
        }
        println!("pieces: {n} tokens compared, {bad_piece} pieces differ, {bad_eog} EOG flags differ (xtx vocab {})", v.n());
        return Ok(());
    }
    let spec: Value = serde_json::from_str(&std::fs::read_to_string(opt(a, "--spec").context("--spec or --pieces")?)?)?;
    let gbnf = spec["grammar"].as_str().context("grammar")?;
    let lazy = spec["lazy"].as_bool().unwrap_or(false);
    let trig = spec["trigger_tokens"].as_array().and_then(|t| t.first()).and_then(|t| t.as_i64()).unwrap_or(-1) as i32;
    let t0 = std::time::Instant::now();
    let mut nmask = 0;
    for (si, seq) in spec["seqs"].as_array().context("seqs")?.iter().enumerate() {
        let mut tg = ToolGrammar::new(gbnf, trig)?;
        tg.awaiting = lazy;
        // generation-prompt tokens fed to a non-lazy grammar first (common_sampler_init prefill, Qwen4 path)
        for t in spec["prefill"].as_array().map(|v| v.as_slice()).unwrap_or(&[]) { tg.accept(&v, t.as_i64().unwrap() as i32)?; }
        let seq: Vec<i32> = seq.as_array().unwrap().iter().map(|x| x.as_i64().unwrap() as i32).collect();
        for k in 0..=seq.len() {
            let bits = tg.mask(&v); nmask += 1;
            let ok: Vec<i32> = (0..v.n() as i32).filter(|&t| bits[t as usize / 32] >> (t % 32) & 1 == 1).collect();
            print!("seq {si} step {k} count {} hash {:016x}", ok.len(), fnv(&ok));
            if ok.len() <= 64 { print!(" ids"); for t in &ok { print!(" {t}"); } }
            println!();
            if k == seq.len() { break; }
            let t = seq[k];
            // the single-token check must agree with the mask
            if tg.allows(&v, t) != ok.binary_search(&t).is_ok() { println!("seq {si} step {k} token {t}: allows() disagrees with mask()"); }
            if ok.binary_search(&t).is_err() { println!("seq {si} step {k} token {t} rejected"); break; }
            if let Err(e) = tg.accept(&v, t) { println!("seq {si} step {k} accept threw: {e}"); break; }
        }
    }
    eprintln!("{nmask} masks in {:.1} ms ({:.2} ms per full-vocabulary mask)", t0.elapsed().as_secs_f64() * 1e3, t0.elapsed().as_secs_f64() * 1e3 / nmask.max(1) as f64);
    Ok(())
}

/// parameters of a tool for the output parser: (name, kind 0 = string only / 1 = JSON without string / 2 = mixed, required)
pub fn param_kinds(params: Option<&Value>) -> Result<Vec<(String, u8, bool, u8)>> {
    let p = match params { Some(p) if !p.is_null() && !(p.is_object() && p.as_object().unwrap().is_empty()) => p.clone(),
                           _ => serde_json::json!({"type": "object", "properties": {}}) };
    let doc = schema_doc(&p)?;
    let mut out = vec![];
    if let S::Object { props, .. } = &doc.root {
        for (n, s, r) in props {
            let t = value_types(s, &doc, &mut HashSet::new());
            out.push((n.clone(), if t & T_STR == 0 { 1 } else if t == T_STR { 0 } else { 2 }, *r, t));
        }
    }
    Ok(out)
}

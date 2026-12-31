//! The images of the server: content -> image number (for the cell ids of core::serve::media), size in cells, and the rows of the
//! encoder. Numbers are never reused, so equal ids mean equal content for the life of the process. The rows of the last images
//! stay in host memory; a request keeps its own images alive (`Held`).
use super::prep::{self, Pixels};
use super::Config;
use crate::core::chat::{Protect, MARK_CLOSE, MARK_OPEN};
use crate::core::serve::media::{self, Held};
use crate::core::tok::tokenizer::Tokenizer;
use anyhow::{bail, Context, Result};
use serde_json::{json, Value};
use std::collections::{HashMap, VecDeque};
use std::hash::{Hash, Hasher};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock, Weak};

/// images whose rows stay in host memory after their request (8 MB each at 1024 tokens)
const KEEP: usize = 24;

/// decoded pictures that wait for the encoder: beyond this many bytes only the file is kept and decoded again when needed
const WAITING: usize = 256 << 20;
static WAIT: AtomicUsize = AtomicUsize::new(0);
struct Waiting { px: Pixels, bytes: usize }
impl Waiting {
    fn new(px: Pixels) -> Option<Waiting> {
        let bytes = (px.grid.nx * px.grid.ny) as usize * 32 * 32 * 12;
        if WAIT.fetch_add(bytes, Ordering::SeqCst) + bytes > WAITING { WAIT.fetch_sub(bytes, Ordering::SeqCst); return None; }
        Some(Waiting { px, bytes })
    }
}
impl Drop for Waiting { fn drop(&mut self) { WAIT.fetch_sub(self.bytes, Ordering::SeqCst); } }

pub struct Image { raw: Vec<u8>, px: Mutex<Option<Waiting>>, rows: OnceLock<Arc<Vec<f32>>> }
struct Entry { nx: usize, ny: usize, image: Weak<Image> }
struct Store { cfg: Config, max_tokens: u32, ctx: usize, by_key: HashMap<(u64, u64, usize), usize>, all: Vec<Entry>, recent: VecDeque<(usize, Arc<Image>)> }
static STORE: OnceLock<Mutex<Store>> = OnceLock::new();

pub fn init(mmproj: &str, max_tokens: u32, ctx: usize) -> Result<()> {
    let cfg = Config::from_file(mmproj)?;
    if max_tokens as usize > media::MAX_CELLS || max_tokens < 64 { bail!("--image-max-tokens: 64 to {}", media::MAX_CELLS); }
    let _ = STORE.set(Mutex::new(Store { cfg, max_tokens, ctx, by_key: HashMap::new(), all: vec![], recent: VecDeque::new() }));
    Ok(())
}
fn store() -> Result<&'static Mutex<Store>> { STORE.get().context("no image encoder") }

fn key(raw: &[u8]) -> (u64, u64, usize) {
    let h = |salt: u64| { let mut s = std::hash::DefaultHasher::new(); (salt, raw).hash(&mut s); s.finish() };
    (h(0x7874_7869), h(0x6d67_3031), raw.len())
}
/// one image at a time, so that many requests cannot fill the host memory with decoded pictures
fn decode(cfg: &Config, max: u32, raw: &[u8]) -> Result<Pixels> {
    static ONE: Mutex<()> = Mutex::new(());
    let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
    let (rgb, w, h) = prep::decode(raw)?;
    if w.max(h) as u64 > 200 * w.min(h) as u64 { bail!("image of {w} x {h} pixels: the aspect ratio must be at most 200"); }
    prep::preprocess(cfg, &rgb, w, h, max)
}

/// the number of the image with this content; a new one is decoded here (in the thread of the request), for its size
fn add(raw: Vec<u8>) -> Result<Held> {
    let st = store()?;
    let k = key(&raw);
    let (cfg, max) = {
        let mut g = st.lock().unwrap();
        if let Some(&i) = g.by_key.get(&k) { return Ok(g.hold(i, || Image { raw, px: Mutex::new(None), rows: OnceLock::new() })); }
        (g.cfg.clone(), g.max_tokens)
    };
    let px = decode(&cfg, max, &raw)?;
    let (nx, ny) = (px.grid.nx as usize, px.grid.ny as usize);
    if nx * ny > media::MAX_CELLS || nx > 127 || ny > 127 { bail!("image of {nx} x {ny} cells is too large"); }
    let mut g = st.lock().unwrap();
    let i = match g.by_key.get(&k) {
        Some(&i) => i,
        None => {
            let i = g.all.len();
            if i >= media::MAX_IMAGES { bail!("too many images since the start of the server"); }
            g.all.push(Entry { nx, ny, image: Weak::new() });
            g.by_key.insert(k, i);
            i
        }
    };
    Ok(g.hold(i, || Image { raw, px: Mutex::new(Waiting::new(px)), rows: OnceLock::new() }))
}
impl Store {
    fn hold(&mut self, i: usize, new: impl FnOnce() -> Image) -> Held {
        let im = self.all[i].image.upgrade().unwrap_or_else(|| { let a = Arc::new(new()); self.all[i].image = Arc::downgrade(&a); a });
        self.recent.retain(|e| e.0 != i);
        self.recent.push_back((i, im.clone()));
        while self.recent.len() > KEEP { self.recent.pop_front(); }
        Held { image: i, _keep: im }
    }
}

/// (nx, ny) of the image of a cell id
pub fn grid_of(t: i32) -> Option<(usize, usize)> {
    let g = STORE.get()?.lock().unwrap();
    g.all.get(media::image_of(t)).map(|e| (e.nx, e.ny))
}

/// the rows of image `i`, from `encode` the first time
pub fn rows(i: usize, encode: impl FnOnce(&Pixels) -> Result<Vec<f32>>) -> Result<Arc<Vec<f32>>> {
    let (im, cfg, max, cells) = {
        let g = store()?.lock().unwrap();
        let e = g.all.get(i).context("unknown image")?;
        (e.image.upgrade().context("the image was dropped before its request ended")?, g.cfg.clone(), g.max_tokens, e.nx * e.ny)
    };
    if let Some(r) = im.rows.get() { return Ok(r.clone()); }
    let px = im.px.lock().unwrap().take();
    let redo;
    let px = match &px { Some(p) => &p.px, None => { redo = decode(&cfg, max, &im.raw)?; &redo } };
    let t = std::time::Instant::now();
    let r = Arc::new(encode(px)?);
    if r.len() != cells * super::EMBD { bail!("image encoder: {} values for {cells} cells", r.len()); }
    if let Some(x) = r.iter().find(|x| !x.is_finite()) { bail!("image encoder: {x} in the output"); }
    println!("vision: image {i}, {} x {} cells in {:.0} ms", px.grid.nx, px.grid.ny, t.elapsed().as_secs_f64() * 1e3);
    let _ = im.rows.set(r.clone());
    Ok(r)
}

/// private-use characters around the number of an image in the rendered prompt (removed from all text of the request)
const OPEN: char = '\u{F8E0}';
const CLOSE: char = '\u{F8E1}';

/// The request without its images: every image part becomes a text part with a mark, so the template, the reordering of tool
/// results and the protection of tool text work as for text. Returns the images in the order of the marks.
pub fn take_images(b: &Value) -> Result<(Value, Vec<Held>)> {
    let mut held = vec![];
    let (ctx, mut cells) = (store()?.lock().unwrap().ctx, 0);
    let o = b.as_object().context("request body")?;
    let mut c = serde_json::Map::new();
    for (k, v) in o { if k != "messages" { c.insert(k.clone(), clean(v)); } }
    let mut msgs = vec![];
    for m in b["messages"].as_array().context("'messages' is required")? {
        let mut n = serde_json::Map::new();
        for (k, v) in m.as_object().context("message")? {
            let v = match v {
                Value::Array(parts) if k == "content" => Value::Array(parts.iter().map(|p| {
                    let Some(url) = image_url(p) else { return Ok(clean(p)) };
                    if matches!(m["role"].as_str(), Some("system" | "developer")) { bail!("System message cannot contain images."); }
                    let im = add(data_url(url)?)?;
                    cells += grid_of(media::cell(im.image, 0)).map_or(0, |g| g.0 * g.1);
                    if cells > ctx { bail!("the images of the request need more than the context of {ctx} tokens"); }
                    held.push(im);
                    Ok(json!({"type": "text", "text": format!("{OPEN}{}{CLOSE}", held.len() - 1)}))
                }).collect::<Result<_>>()?),
                v => clean(v),
            };
            n.insert(k.clone(), v);
        }
        msgs.push(Value::Object(n));
    }
    c.insert("messages".into(), Value::Array(msgs));
    Ok((Value::Object(c), held))
}
fn clean(v: &Value) -> Value {
    match v {
        // also as JSON escapes: the arguments of tool calls are parsed later
        Value::String(s) if s.contains([OPEN, CLOSE]) || s.contains("\\u") => {
            let mut t = s.replace([OPEN, CLOSE], "");
            // again until nothing changes: a removed escape can join the halves of another one
            loop {
            let n = t.len();
            for e in ["\\uf8e0", "\\uF8E0", "\\uF8e0", "\\uf8E0", "\\uf8e1", "\\uF8E1", "\\uF8e1", "\\uf8E1"] { t = t.replace(e, ""); }
            if t.len() == n { break; }
            }
            json!(t)
        }
        Value::Array(a) => Value::Array(a.iter().map(clean).collect()),
        Value::Object(o) => Value::Object(o.iter().map(|(k, v)| (clean(&json!(k)).as_str().unwrap_or("").to_string(), clean(v))).collect()),
        v => v.clone(),
    }
}
fn image_url(p: &Value) -> Option<&str> {
    ["image_url", "image", "input_image"].iter().find_map(|k| p.get(*k)).and_then(|u| u.as_str().or_else(|| u.get("url").and_then(|u| u.as_str())))
}
/// the bytes of a data: URL (or of bare base64). Remote addresses are not fetched.
fn data_url(u: &str) -> Result<Vec<u8>> {
    let d = match u.strip_prefix("data:") {
        Some(r) => { let (h, d) = r.split_once(',').context("image: data URL without data")?; if !h.ends_with(";base64") { bail!("image: only base64 data URLs"); } d }
        None if u.contains("://") => bail!("image: remote URLs are not fetched, send the image as a base64 data URL"),
        None => u,
    };
    base64(d.as_bytes()).context("image: invalid base64")
}
fn base64(d: &[u8]) -> Option<Vec<u8>> {
    let mut o = Vec::with_capacity(d.len() / 4 * 3 + 3);
    let (mut acc, mut n, mut pad) = (0u32, 0u32, false);
    for &c in d {
        let v = match c {
            b'A'..=b'Z' => c - b'A', b'a'..=b'z' => c - b'a' + 26, b'0'..=b'9' => c - b'0' + 52,
            b'+' | b'-' => 62, b'/' | b'_' => 63,
            b'=' => { pad = true; continue }
            b' ' | b'\n' | b'\r' | b'\t' => continue,
            _ => return None,
        };
        if pad { return None; }
        acc = acc << 6 | v as u32; n += 1;
        if n == 4 { o.extend_from_slice(&acc.to_be_bytes()[1..]); acc = 0; n = 0; }
    }
    match n { 0 => {} 2 => o.push((acc >> 4) as u8), 3 => { o.push((acc >> 10) as u8); o.push((acc >> 2) as u8); } _ => return None }
    Some(o)
}

/// a prompt with marks split into (text, number of the image after it); text inside protection marks stays inside its own pair
fn split_marks(marked: &str) -> Result<Vec<(String, Option<usize>)>> {
    let (mut out, mut rest, mut inside) = (vec![], marked, false);
    loop {
        let cut = rest.find(OPEN);
        let seg = &rest[..cut.unwrap_or(rest.len())];
        let mut t = String::new();
        if inside { t.push(MARK_OPEN); }
        t += seg;
        if let Some(i) = seg.rfind([MARK_OPEN, MARK_CLOSE]) { inside = seg[i..].starts_with(MARK_OPEN); }
        if inside { t.push(MARK_CLOSE); }
        let Some(c) = cut else { out.push((t, None)); return Ok(out) };
        let r = &rest[c + OPEN.len_utf8()..];
        let e = r.find(CLOSE).context("image mark")?;
        out.push((t, Some(r[..e].parse().context("image mark")?)));
        rest = &r[e + CLOSE.len_utf8()..];
    }
}
/// the token ids of a rendered prompt: `<|vision_start|>`, the cells, `<|vision_end|>` at every mark
pub fn encode_prompt(protect: &Protect, tk: &Tokenizer, marked: &str, held: &[Held]) -> Result<Vec<i32>> {
    let (vs, ve) = (tk.id("<|vision_start|>").context("no <|vision_start|>")?, tk.id("<|vision_end|>").context("no <|vision_end|>")?);
    let mut out = vec![];
    for (t, im) in split_marks(marked)? {
        out.extend(protect.encode(tk, &t));
        if let Some(k) = im {
            let i = held.get(k).context("image mark")?.image;
            let (nx, ny) = grid_of(media::cell(i, 0)).context("unknown image")?;
            out.push(vs as i32);
            out.extend((0..nx * ny).map(|c| media::cell(i, c)));
            out.push(ve as i32);
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn b64() {
        assert_eq!(base64(b"aGVsbG8=").unwrap(), b"hello");
        assert_eq!(base64(b"aGVs\nbG8h").unwrap(), b"hello!");
        assert_eq!(base64(b"aA").unwrap(), b"h");
        assert!(base64(b"a").is_none() && base64(b"a*bc").is_none() && base64(b"aA==aA").is_none());
        assert!(data_url("https://x/y.png").is_err() && data_url("data:image/png,xx").is_err());
    }
    #[test]
    fn marks() {
        let p = format!("a{OPEN}0{CLOSE}b{MARK_OPEN}c{OPEN}1{CLOSE}d{MARK_CLOSE}e");
        let s = split_marks(&p).unwrap();
        assert_eq!(s, vec![("a".into(), Some(0)), (format!("b{MARK_OPEN}c{MARK_CLOSE}"), Some(1)), (format!("{MARK_OPEN}d{MARK_CLOSE}e"), None)]);
        assert_eq!(clean(&json!({"a": [format!("x{OPEN}9{CLOSE}")]})), json!({"a": ["x9"]}));
        assert_eq!(clean(&json!({format!("k{OPEN}0{CLOSE}"): "\\u\\uf8e0f8e0"})), json!({"k0": ""}));
    }
}

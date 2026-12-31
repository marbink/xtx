//! Image files -> the input of the tower: decoding (PNG, JPEG, WebP, GIF), the "smart resize" target size, a Pillow-exact bicubic
//! resize and the normalisation, as llama.cpp's mtmd does it for `qwen3vl_merger`.
//
// Ported from Crimson (crates/vision), MIT License, Copyright (c) 2026 Maggus407:
// Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation
// files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy,
// modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the
// Software is furnished to do so, subject to the following conditions: The above copyright notice and this permission notice
// shall be included in all copies or substantial portions of the Software. THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY
// OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR
// PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR
// THE USE OR OTHER DEALINGS IN THE SOFTWARE.
use crate::core::gguf::{Gguf, Val};
use anyhow::{bail, Context, Result};
use image::{DynamicImage, ImageDecoder, ImageFormat, ImageReader, Limits};

// ---- hyper-parameters of the mmproj file: anything but the expected tower is refused
#[derive(Debug, Clone, PartialEq)]
pub struct Config {
    pub patch: usize,
    /// 2 x 2 patches per embedding
    pub merge: usize,
    pub width: usize,
    pub ff: usize,
    pub layers: usize,
    pub heads: usize,
    pub head_dim: usize,
    /// n_embd of the language model
    pub proj: usize,
    /// the learned position table is pos_side x pos_side
    pub pos_side: usize,
    pub eps: f32,
    pub mean: [f32; 3],
    pub std: [f32; 3],
}

/// Fewest embeddings of an image (llama.cpp: 8); the most that this build uses by default.
pub const MIN_TOKENS: u32 = 8;
pub const MAX_TOKENS: u32 = 1024;
/// Most cells of one side of the grid (the language model packs the cell offsets in 7 bits).
pub const MAX_SIDE: u32 = 127;

fn floats3(g: &Gguf, k: &str) -> Result<[f32; 3]> {
    let Some(Val::Arr(a)) = g.kv.get(k) else { bail!("mmproj: missing array {k}") };
    let v: Vec<f32> = a.iter().filter_map(|x| match x { Val::F(x) => Some(*x as f32), Val::U(x) => Some(*x as f32), Val::I(x) => Some(*x as f32), _ => None }).collect();
    v.try_into().map_err(|_| anyhow::anyhow!("mmproj: {k}: expected 3 floats"))
}

impl Config {
    pub fn from_file(path: &str) -> Result<Config> { Config::from_gguf(&Gguf::open(path)?) }
    pub fn from_gguf(g: &Gguf) -> Result<Config> {
        let (arch, pt) = (g.get_s("general.architecture").unwrap_or(""), g.get_s("clip.projector_type").unwrap_or(""));
        if arch != "clip" || pt != "qwen3vl_merger" { bail!("unsupported mmproj: architecture {arch}, projector {pt}"); }
        let u = |k: &str| -> Result<usize> { Ok(g.get_u(k).with_context(|| format!("mmproj: missing {k}"))? as usize) };
        let (width, heads) = (u("clip.vision.embedding_length")?, u("clip.vision.attention.head_count")?);
        if heads == 0 { bail!("mmproj: no attention heads"); }
        let c = Config {
            patch: u("clip.vision.patch_size")?, merge: u("clip.vision.spatial_merge_size")?, width, ff: u("clip.vision.feed_forward_length")?,
            layers: u("clip.vision.block_count")?, heads, head_dim: width / heads, proj: u("clip.vision.projection_dim")?,
            pos_side: (*g.tensor("v.position_embd.weight")?.dims.get(1).unwrap_or(&0) as f64).sqrt() as usize,
            eps: g.get_f("clip.vision.attention.layer_norm_epsilon").context("mmproj: missing the LayerNorm epsilon")? as f32,
            mean: floats3(g, "clip.vision.image_mean")?, std: floats3(g, "clip.vision.image_std")?,
        };
        let gelu = matches!(g.kv.get("clip.use_gelu"), Some(Val::B(true)));
        let deep = matches!(g.kv.get("clip.vision.is_deepstack_layers"), Some(Val::Arr(a)) if a.iter().any(|v| matches!(v, Val::B(true))));
        let extra = ["v.pre_ln.weight", "v.class_embd", "v.blk.0.attn_q.weight"].iter().any(|n| g.tensor(n).is_ok());
        if (c.patch, c.merge, c.width, c.ff, c.layers, c.heads, c.proj, c.pos_side) != (16, 2, 1152, 4304, 27, 16, 2048, 48) || !gelu || deep || extra {
            bail!("not the Qwen4-35B-A3B vision tower: {c:?}, gelu {gelu}, deepstack {deep}");
        }
        Ok(c)
    }
    /// pixels per embedding side: 32
    pub fn align(&self) -> usize { self.patch * self.merge }
}

// ---- geometry: the patch grid of the tower and the cells that the language model sees
/// An image as the language model sees it: `nx x ny` embeddings, row-major.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Grid { pub nx: u32, pub ny: u32 }

impl Grid {
    pub fn tokens(self) -> u32 { self.nx * self.ny }
}


/// `(py, px)` of patch `t` in merge order on a grid `pw` patches wide: groups of 2 × 2 row-major, inside a
/// group (dy, dx) = (0,0) (0,1) (1,0) (1,1).
pub fn patch_yx(t: usize, pw: usize) -> (usize, usize) {
    let (b, r) = (t / 4, t % 4);
    (2 * (b / (pw / 2)) + r / 2, 2 * (b % (pw / 2)) + r % 2)
}

/// The cos / sin table of one patch for `pairs` rotations per head: pair j < pairs / 2 turns by `y · s^j`,
/// pair pairs / 2 + j by `x · s^j`, `s = 10000^(-2 / pairs)`, the angles built by repeated f32
/// multiplication as ggml does (`GGML_ROPE_TYPE_VISION`).
pub fn rope_2d(y: usize, x: usize, pairs: usize) -> Vec<(f32, f32)> {
    let scale = 10000f32.powf(-2.0 / pairs as f32);
    let mut out = Vec::with_capacity(pairs);
    for p in [y, x] {
        let mut th = p as f32;
        for _ in 0..pairs / 2 {
            out.push((th.cos(), th.sin()));
            th *= scale;
        }
    }
    out
}

/// The learned position table (`side × side` rows of `d` floats, row = `side · y + x`) resized to a grid of
/// `pw × ph` patches: as is when the grid is `side × side`, else bilinear with aligned corners
/// (`ggml_interpolate`, f32 arithmetic).
pub struct PosTable<'a> {
    pub table: &'a [f32],
    pub side: usize,
    pub d: usize,
    pub pw: usize,
    pub ph: usize,
}

impl PosTable<'_> {
    fn tap(&self, i: usize, n_out: usize) -> (usize, usize, f32) {
        let s = self.side;
        let f = if n_out > 1 {
            (n_out - 1) as f32 / (s - 1) as f32
        } else {
            n_out as f32 / s as f32
        };
        let v = i as f32 / f;
        let i0 = (v.floor() as i64).clamp(0, s as i64 - 1) as usize;
        let i1 = (v.floor() as i64 + 1).clamp(0, s as i64 - 1) as usize;
        (i0, i1, (v - i0 as f32).clamp(0.0, 1.0))
    }

    /// Adds the position row of patch `(py, px)` to `out` (`d` floats).
    pub fn add(&self, py: usize, px: usize, out: &mut [f32]) {
        let (s, d) = (self.side, self.d);
        if self.pw == s && self.ph == s {
            let r = &self.table[(py * s + px) * d..][..d];
            out.iter_mut().zip(r).for_each(|(o, v)| *o += v);
            return;
        }
        let (x0, x1, dx) = self.tap(px, self.pw);
        let (y0, y1, dy) = self.tap(py, self.ph);
        let at = |y: usize, x: usize, i: usize| self.table[(y * s + x) * d + i];
        for (i, o) in out.iter_mut().enumerate() {
            *o += at(y0, x0, i) * (1.0 - dx) * (1.0 - dy)
                + at(y0, x1, i) * dx * (1.0 - dy)
                + at(y1, x0, i) * (1.0 - dx) * dy
                + at(y1, x1, i) * dx * dy;
        }
    }
}

// ---- decoding and preprocessing
/// Most pixels of an accepted image, and most memory of its decoder.
const MAX_PIXELS: u64 = 64_000_000;
const MAX_ALLOC: u64 = 600 << 20;

/// An image file as RGB8 (row-major), with its size: PNG, JPEG (EXIF orientation applied), WebP, GIF (first frame); a
/// transparent image is laid on white.
pub fn decode(bytes: &[u8]) -> Result<(Vec<u8>, u32, u32)> {
    let mut rd = ImageReader::new(std::io::Cursor::new(bytes)).with_guessed_format().context("image")?;
    match rd.format() {
        Some(ImageFormat::Png | ImageFormat::Jpeg | ImageFormat::WebP | ImageFormat::Gif) => {}
        Some(f) => bail!("image format {f:?} is not supported (PNG, JPEG, WebP, GIF)"),
        None => bail!("unknown image format (PNG, JPEG, WebP, GIF)"),
    }
    let mut lim = Limits::default();
    lim.max_alloc = Some(MAX_ALLOC);
    rd.limits(lim);
    let mut dec = rd.into_decoder().context("cannot read the image")?;
    let (w, h) = dec.dimensions();
    if w == 0 || h == 0 { bail!("empty image"); }
    if w as u64 * h as u64 > MAX_PIXELS { bail!("image of {w} x {h} pixels is too large (limit {} megapixels)", MAX_PIXELS / 1_000_000); }
    let ori = dec.orientation().ok();
    let mut im = DynamicImage::from_decoder(dec).context("cannot decode the image")?;
    if let Some(o) = ori { im.apply_orientation(o); }
    let (w, h) = (im.width(), im.height());
    if !im.color().has_alpha() { return Ok((im.into_rgb8().into_raw(), w, h)); }
    let a = im.into_rgba8().into_raw();
    let mut out = Vec::with_capacity(a.len() / 4 * 3);
    for p in a.chunks_exact(4) {
        let al = p[3] as u32;
        for c in 0..3 { out.push(((p[c] as u32 * al + 255 * (255 - al) + 127) / 255) as u8); }
    }
    Ok((out, w, h))
}


/// Target size in pixels, using the same f32 operations as llama.cpp. Both sides
/// are multiples of `align`. Rounding both sides up or down can put the actual
/// embedding count outside the requested range.
pub fn target_size(w: u32, h: u32, align: u32, min_tokens: u32, max_tokens: u32) -> (u32, u32) {
    assert!(w > 0 && h > 0, "empty image");
    let a = align as f32;
    let (min_px, max_px) = (min_tokens * align * align, max_tokens * align * align);
    // round half to even, as Python's round()
    let round = |x: f32| ((x / a).round_ties_even() as i32 * align as i32).max(align as i32) as u32;
    let (mut wb, mut hb) = (round(w as f32), round(h as f32));
    if hb * wb > max_px {
        let beta = (h as f32 * w as f32 / max_px as f32).sqrt();
        let floor = |x: f32| (((x / a).floor() as i32) * align as i32).max(align as i32) as u32;
        hb = floor(h as f32 / beta);
        wb = floor(w as f32 / beta);
    } else if hb * wb < min_px {
        let beta = (min_px as f32 / (h as f32 * w as f32)).sqrt();
        let ceil = |x: f32| ((x / a).ceil() as i32 * align as i32) as u32;
        hb = ceil(h as f32 * beta);
        wb = ceil(w as f32 * beta);
    }
    (wb, hb)
}

/// Keep the compatible resize whenever it fits. On overshoot, fit the original
/// aspect ratio to the maximum area in cells and round both axes down. Return
/// `None` if even a single cell on the short side would exceed the budget.
pub fn capped_target_size(
    w: u32,
    h: u32,
    align: u32,
    min_tokens: u32,
    max_tokens: u32,
) -> Option<(u32, u32)> {
    let (wo, ho) = target_size(w, h, align, min_tokens, max_tokens);
    let budget = u64::from(max_tokens);
    if u64::from(wo / align) * u64::from(ho / align) <= budget {
        return Some((wo, ho));
    }
    // nx / ny = w / h and nx * ny = budget. Integer roots avoid an extra
    // cell from floating-point rounding at an exact square.
    let axis = |a, b| (budget * u64::from(a) / u64::from(b)).isqrt() as u32;
    let (nx, ny) = (axis(w, h), axis(h, w));
    if nx == 0 || ny == 0 {
        return None;
    }
    Some((nx * align, ny * align))
}

const PRECISION_BITS: u32 = 32 - 8 - 2;

/// Pillow's bicubic kernel (a = −0.5).
fn bicubic(x: f64) -> f64 {
    const A: f64 = -0.5;
    let x = x.abs();
    if x < 1.0 {
        ((A + 2.0) * x - (A + 3.0)) * x * x + 1.0
    } else if x < 2.0 {
        (((x - 5.0) * x + 8.0) * x - 4.0) * A
    } else {
        0.0
    }
}

/// Filter of one axis: per output pixel the first input pixel, the count, and `ksize` fixed-point weights.
struct Taps {
    ksize: usize,
    bounds: Vec<(usize, usize)>,
    weights: Vec<i32>,
}

fn taps(n_in: usize, n_out: usize) -> Taps {
    let scale = n_in as f64 / n_out as f64;
    let filterscale = scale.max(1.0);
    let support = 2.0 * filterscale;
    let ksize = support.ceil() as usize * 2 + 1;
    let mut bounds = Vec::with_capacity(n_out);
    let mut weights = vec![0i32; n_out * ksize];
    let mut pre = vec![0f64; ksize];
    for xx in 0..n_out {
        let center = (xx as f64 + 0.5) * scale;
        let ss = 1.0 / filterscale;
        let xmin = ((center - support + 0.5) as i64).max(0) as usize;
        let xmax = ((center + support + 0.5) as i64).min(n_in as i64) as usize;
        let n = xmax - xmin;
        let mut ww = 0.0;
        for (x, p) in pre[..n].iter_mut().enumerate() {
            *p = bicubic((x as f64 + xmin as f64 - center + 0.5) * ss);
            ww += *p;
        }
        for (x, p) in pre[..n].iter().enumerate() {
            let w = if ww != 0.0 { p / ww } else { *p };
            // Pillow adds ±0.5 and truncates toward zero
            let r = w * (1u32 << PRECISION_BITS) as f64 + if w < 0.0 { -0.5 } else { 0.5 };
            weights[xx * ksize + x] = r as i32;
        }
        bounds.push((xmin, n));
    }
    Taps {
        ksize,
        bounds,
        weights,
    }
}

fn clip8(v: i32) -> u8 {
    (v >> PRECISION_BITS).clamp(0, 255) as u8
}

/// `f(first row, rows)` on bands of the rows of `out`, each `row` values wide, on up to 8 threads. Small images stay on this thread.
fn bands<T: Send>(out: &mut [T], row: usize, f: impl Fn(usize, &mut [T]) + Sync) {
    let nt = if out.len() < 1 << 18 { 1 } else { std::thread::available_parallelism().map_or(4, |n| n.get()).min(8) };
    let c = (out.len() / row.max(1)).div_ceil(nt).max(1);
    if nt == 1 { return f(0, out); }
    std::thread::scope(|s| for (i, o) in out.chunks_mut(c * row).enumerate() {
        let f = &f;
        s.spawn(move || f(i * c, o));
    });
}

fn horizontal(src: &[u8], w: usize, h: usize, wo: usize) -> Vec<u8> {
    let t = taps(w, wo);
    let mut out = vec![0u8; wo * h * 3];
    bands(&mut out, wo * 3, |y0, o| for (row, orow) in src[y0 * w * 3..].chunks_exact(w * 3).zip(o.chunks_exact_mut(wo * 3)) {
        for (xx, o) in orow.chunks_exact_mut(3).enumerate() {
            let (xmin, n) = t.bounds[xx];
            let k = &t.weights[xx * t.ksize..][..n];
            let mut ss = [1i32 << (PRECISION_BITS - 1); 3];
            for (p, &kw) in row[xmin * 3..].chunks_exact(3).zip(k) {
                for c in 0..3 { ss[c] = ss[c].wrapping_add(p[c] as i32 * kw); }
            }
            for c in 0..3 { o[c] = clip8(ss[c]); }
        }
    });
    out
}

fn vertical(src: &[u8], w: usize, h: usize, ho: usize) -> Vec<u8> {
    let t = taps(h, ho);
    let row = w * 3;
    let mut out = vec![0u8; row * ho];
    bands(&mut out, row, |y0, o| {
        let mut acc = vec![0i32; row];
        for (i, orow) in o.chunks_exact_mut(row).enumerate() {
            let yy = y0 + i;
            let (ymin, n) = t.bounds[yy];
            acc.fill(1 << (PRECISION_BITS - 1));
            for (y, &kw) in t.weights[yy * t.ksize..][..n].iter().enumerate() {
                for (a, &s) in acc.iter_mut().zip(&src[(ymin + y) * row..][..row]) { *a = a.wrapping_add(s as i32 * kw); }
            }
            for (o, &a) in orow.iter_mut().zip(&acc) { *o = clip8(a); }
        }
    });
    out
}

/// Bicubic resize of an RGB8 image (`w × h`, row-major) to `wo × ho`: horizontal pass, then vertical.
pub fn resize(rgb: &[u8], w: usize, h: usize, wo: usize, ho: usize) -> Vec<u8> {
    assert_eq!(rgb.len(), w * h * 3, "RGB8 buffer size");
    match (w != wo, h != ho) {
        (false, false) => rgb.to_vec(),
        (true, false) => horizontal(rgb, w, h, wo),
        (false, true) => vertical(rgb, w, h, ho),
        (true, true) => vertical(&horizontal(rgb, w, h, wo), wo, h, ho),
    }
}

/// The tower's input: normalised pixels, `[y][x][c]` (RGB interleaved), size `32 nx × 32 ny`.
#[derive(Debug, Clone)]
pub struct Pixels {
    pub grid: Grid,
    pub w: usize,
    pub h: usize,
    pub data: Vec<f32>,
}


/// `capped_target_size` with both sides of the grid at most `MAX_SIDE` cells: an extreme aspect ratio is squeezed along its
/// long side (never an error).
pub fn grid_target_size(w: u32, h: u32, align: u32, min_tokens: u32, max_tokens: u32) -> (u32, u32) {
    if let Some((x, y)) = capped_target_size(w, h, align, min_tokens, max_tokens) {
        if x / align <= MAX_SIDE && y / align <= MAX_SIDE { return (x, y); }
    }
    let long = MAX_SIDE.min(max_tokens);
    let short = |a: u32, b: u32| ((a as f64 / b as f64 * long as f64).round() as u32).clamp(1, (max_tokens / long).max(1));
    if w >= h { (long * align, short(h, w) * align) } else { (short(w, h) * align, long * align) }
}

/// Resizes and normalises an RGB8 image for the tower.
pub fn preprocess(cfg: &Config, rgb: &[u8], w: u32, h: u32, max_tokens: u32) -> Result<Pixels> {
    if w == 0 || h == 0 || rgb.len() != w as usize * h as usize * 3 { bail!("image: {} bytes for {w} x {h} pixels", rgb.len()); }
    if max_tokens < MIN_TOKENS { bail!("at least {MIN_TOKENS} image tokens are required"); }
    let align = cfg.align() as u32;
    let (wo, ho) = grid_target_size(w, h, align, MIN_TOKENS, max_tokens);
    let r = resize(rgb, w as usize, h as usize, wo as usize, ho as usize);
    let mut data = vec![0f32; r.len()];
    let row = wo as usize * 3;
    bands(&mut data, row, |y0, d| for (o, p) in d.chunks_exact_mut(3).zip(r[y0 * row..].chunks_exact(3)) {
        for c in 0..3 { o[c] = (p[c] as f32 / 255.0 - cfg.mean[c]) / cfg.std[c]; }
    });
    Ok(Pixels { grid: Grid { nx: wo / align, ny: ho / align }, w: wo as usize, h: ho as usize, data })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sizes() {
        // no change at 48 × 48 patches
        assert_eq!(target_size(768, 768, 32, 8, 4096), (768, 768));
        // rounding to the nearest multiple; 620 / 32 = 19.375
        assert_eq!(target_size(1000, 620, 32, 8, 4096), (992, 608));
        // half to even: 16 / 32 = 0.5 → 0 → clamped to one cell; 48 / 32 = 1.5 → 2
        assert_eq!(target_size(48, 4000, 32, 1, 4096).0, 64);
        // the route's setting: exactly one megapixel budget
        assert_eq!(target_size(1920, 1080, 32, 1024, 1024), (1344, 768));
        // upscaled to the minimum
        assert_eq!(target_size(100, 60, 32, 8, 4096), (128, 96));
    }

    #[test]
    fn image_token_boundary() {
        for (w, h, regular) in [
            (1360, 768, (1376, 800)),
            (1361, 768, (1344, 768)),
            (1280, 720, (1376, 800)),
            (1920, 1080, (1344, 768)),
        ] {
            assert_eq!(target_size(w, h, 32, 1024, 1024), regular);
            assert_eq!(capped_target_size(w, h, 32, 1024, 1024), Some((1344, 768)));
            assert_eq!(capped_target_size(h, w, 32, 1024, 1024), Some((768, 1344)));
        }
    }

    #[test]
    fn strict_budget_respects_existing_grids_and_extreme_aspects() {
        assert_eq!(
            capped_target_size(1024, 1, 32, 1024, 1024),
            Some((32768, 32))
        );
        assert_eq!(capped_target_size(1025, 1, 32, 1024, 1024), None);
        assert_eq!(capped_target_size(1, 1025, 32, 1024, 1024), None);
        for max in [8, 63, 64, 65, 1023, 1024, 1025, 4096] {
            for min in [8, max] {
                for w in 1..=2048 {
                    let regular = target_size(w, 768, 32, min, max);
                    let Some((x, y)) = capped_target_size(w, 768, 32, min, max) else {
                        assert!(regular.0 / 32 * (regular.1 / 32) > max);
                        assert!(768 > w * max);
                        continue;
                    };
                    assert_eq!((x % 32, y % 32), (0, 0));
                    assert!((1..=max).contains(&(x / 32 * (y / 32))));
                    if regular.0 / 32 * (regular.1 / 32) <= max {
                        assert_eq!((x, y), regular);
                    }
                }
            }
        }
    }

    #[test]
    fn identity_and_flat() {
        let img: Vec<u8> = (0..64 * 32 * 3).map(|i| (i * 7 % 256) as u8).collect();
        assert_eq!(resize(&img, 64, 32, 64, 32), img);
        // a flat image stays flat under any resize (weights sum to one)
        let flat = vec![200u8; 50 * 30 * 3];
        assert!(resize(&flat, 50, 30, 96, 64).iter().all(|&v| v == 200));
        assert!(resize(&flat, 50, 30, 32, 32).iter().all(|&v| v == 200));
    }

    #[test]
    fn grid_sides() {
        for (w, h) in [(10000, 10), (10, 10000), (5000, 100), (100, 5000), (1, 1), (4000, 3000), (3, 9000), (1920, 1080)] {
            let (x, y) = grid_target_size(w, h, 32, 8, 1024);
            assert!(x % 32 == 0 && y % 32 == 0 && x > 0 && y > 0 && x / 32 <= 127 && y / 32 <= 127 && x / 32 * (y / 32) <= 1024, "{w} x {h}: {x} x {y}");
        }
    }

    #[test]
    fn decode_formats() {
        // half-transparent black on white, PNG
        let mut b = std::io::Cursor::new(vec![]);
        image::RgbaImage::from_pixel(3, 2, image::Rgba([0, 0, 0, 128])).write_to(&mut b, ImageFormat::Png).unwrap();
        let (rgb, w, h) = decode(b.get_ref()).unwrap();
        assert_eq!((w, h, rgb.len(), rgb[0]), (3, 2, 18, 127));
        for f in [ImageFormat::Jpeg, ImageFormat::WebP, ImageFormat::Gif] {
            let mut b = std::io::Cursor::new(vec![]);
            image::DynamicImage::ImageRgb8(image::RgbImage::from_pixel(5, 4, image::Rgb([250, 250, 250]))).write_to(&mut b, f).unwrap();
            let (rgb, w, h) = decode(b.get_ref()).unwrap();
            assert_eq!((w, h, rgb.len()), (5, 4, 60));
            assert!(rgb.iter().all(|&v| v > 240));
        }
        // JPEG with EXIF orientation 6 (rotate by 90 degrees): the sides swap
        let mut b = std::io::Cursor::new(vec![]);
        image::RgbImage::new(8, 4).write_to(&mut b, ImageFormat::Jpeg).unwrap();
        let j = b.into_inner();
        let tiff: &[u8] = &[b'M', b'M', 0, 42, 0, 0, 0, 8, 0, 1, 1, 0x12, 0, 3, 0, 0, 0, 1, 0, 6, 0, 0, 0, 0, 0, 0];
        let mut e = vec![0xff, 0xd8, 0xff, 0xe1, 0, (tiff.len() + 8) as u8];
        e.extend(b"Exif\0\0"); e.extend(tiff); e.extend(&j[2..]);
        let (_, w, h) = decode(&e).unwrap();
        assert_eq!((w, h), (4, 8));
        assert!(decode(b"not an image").is_err());
        assert!(decode(b"").is_err());
        fn send_sync<T: Send + Sync>() {}
        send_sync::<Pixels>();
    }
}

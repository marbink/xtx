//! Shared test helpers: deterministic RNG, f16 / bf16 conversion, a GGUF v3 writer for synthetic files, temp dirs.
use std::path::{Path, PathBuf};

/// xorshift64* (deterministic, no dependency)
pub struct Rng(pub u64);
impl Rng {
    pub fn new(seed: u64) -> Self { Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1) }
    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    pub fn below(&mut self, n: usize) -> usize { (self.next_u64() % n as u64) as usize }
    /// uniform in [-1, 1)
    pub fn f32(&mut self) -> f32 { ((self.next_u64() >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0 }
    pub fn bytes(&mut self, n: usize) -> Vec<u8> { (0..n).map(|_| self.next_u64() as u8).collect() }
}

pub fn f16_to_f32(h: u16) -> f32 {
    let s = ((h >> 15) as u32) << 31;
    let e = ((h >> 10) & 0x1f) as u32;
    let m = (h & 0x3ff) as u32;
    let bits = match (e, m) {
        (0, 0) => s,
        (0, _) => { // subnormal: value = m * 2^-24
            let v = m as f32 * (1.0 / 16_777_216.0);
            return if s != 0 { -v } else { v };
        }
        (31, 0) => s | 0x7f80_0000,
        (31, _) => s | 0x7fc0_0000 | (m << 13),
        _ => s | ((e + 112) << 23) | (m << 13),
    };
    f32::from_bits(bits)
}

/// round to nearest even (as the GPU's v_cvt_f16_f32 and numpy)
pub fn f32_to_f16(x: f32) -> u16 {
    let b = x.to_bits();
    let s = ((b >> 16) & 0x8000) as u16;
    let e = ((b >> 23) & 0xff) as i32;
    let m = b & 0x7f_ffff;
    if e == 255 { return s | 0x7c00 | if m != 0 { 0x200 } else { 0 }; }
    let e16 = e - 127 + 15;
    if e16 >= 31 { return s | 0x7c00; }
    if e16 <= 0 {
        if e16 < -10 { return s; }
        let m = m | 0x80_0000;
        let shift = (14 - e16) as u32;
        let mut r = m >> shift;
        let rem = m & ((1 << shift) - 1);
        let half = 1 << (shift - 1);
        if rem > half || (rem == half && (r & 1) == 1) { r += 1; }
        return s | r as u16;
    }
    let mut r = ((e16 as u32) << 10) | (m >> 13);
    let rem = m & 0x1fff;
    if rem > 0x1000 || (rem == 0x1000 && (r & 1) == 1) { r += 1; }
    s | r as u16
}

pub fn bf16_to_f32(h: u16) -> f32 { f32::from_bits((h as u32) << 16) }

// ------------------------------------------------------------------------------------------------------------------
// GGUF v3 writer

#[derive(Clone)]
pub enum KV { U8(u8), I8(i8), U16(u16), I16(i16), U32(u32), I32(i32), F32(f32), Bool(bool), Str(String), U64(u64), I64(i64), F64(f64), ArrStr(Vec<String>), ArrI32(Vec<i32>), ArrU32(Vec<u32>), ArrU64(Vec<u64>), ArrF32(Vec<f32>), ArrBool(Vec<bool>) }

pub struct GgufWriter { pub kv: Vec<(String, KV)>, pub tensors: Vec<(String, Vec<u64>, u32, Vec<u8>)>, pub align: usize }

impl GgufWriter {
    pub fn new() -> Self { GgufWriter { kv: vec![], tensors: vec![], align: 32 } }
    pub fn kv(mut self, k: &str, v: KV) -> Self { self.kv.push((k.to_string(), v)); self }
    /// tensor with raw data; type id = ggml type id
    pub fn tensor(mut self, name: &str, dims: &[u64], type_id: u32, data: Vec<u8>) -> Self { self.tensors.push((name.to_string(), dims.to_vec(), type_id, data)); self }
    pub fn bytes(&self) -> Vec<u8> {
        let mut b = Vec::new();
        let s = |b: &mut Vec<u8>, x: &str| { b.extend((x.len() as u64).to_le_bytes()); b.extend(x.as_bytes()); };
        b.extend(b"GGUF"); b.extend(3u32.to_le_bytes());
        b.extend((self.tensors.len() as u64).to_le_bytes()); b.extend((self.kv.len() as u64).to_le_bytes());
        for (k, v) in &self.kv {
            s(&mut b, k);
            match v {
                KV::U8(x) => { b.extend(0u32.to_le_bytes()); b.push(*x); }
                KV::I8(x) => { b.extend(1u32.to_le_bytes()); b.push(*x as u8); }
                KV::U16(x) => { b.extend(2u32.to_le_bytes()); b.extend(x.to_le_bytes()); }
                KV::I16(x) => { b.extend(3u32.to_le_bytes()); b.extend(x.to_le_bytes()); }
                KV::U32(x) => { b.extend(4u32.to_le_bytes()); b.extend(x.to_le_bytes()); }
                KV::I32(x) => { b.extend(5u32.to_le_bytes()); b.extend(x.to_le_bytes()); }
                KV::F32(x) => { b.extend(6u32.to_le_bytes()); b.extend(x.to_le_bytes()); }
                KV::Bool(x) => { b.extend(7u32.to_le_bytes()); b.push(*x as u8); }
                KV::Str(x) => { b.extend(8u32.to_le_bytes()); s(&mut b, x); }
                KV::U64(x) => { b.extend(10u32.to_le_bytes()); b.extend(x.to_le_bytes()); }
                KV::I64(x) => { b.extend(11u32.to_le_bytes()); b.extend(x.to_le_bytes()); }
                KV::F64(x) => { b.extend(12u32.to_le_bytes()); b.extend(x.to_le_bytes()); }
                KV::ArrStr(a) => { b.extend(9u32.to_le_bytes()); b.extend(8u32.to_le_bytes()); b.extend((a.len() as u64).to_le_bytes()); for x in a { s(&mut b, x); } }
                KV::ArrI32(a) => { b.extend(9u32.to_le_bytes()); b.extend(5u32.to_le_bytes()); b.extend((a.len() as u64).to_le_bytes()); for x in a { b.extend(x.to_le_bytes()); } }
                KV::ArrU32(a) => { b.extend(9u32.to_le_bytes()); b.extend(4u32.to_le_bytes()); b.extend((a.len() as u64).to_le_bytes()); for x in a { b.extend(x.to_le_bytes()); } }
                KV::ArrU64(a) => { b.extend(9u32.to_le_bytes()); b.extend(10u32.to_le_bytes()); b.extend((a.len() as u64).to_le_bytes()); for x in a { b.extend(x.to_le_bytes()); } }
                KV::ArrF32(a) => { b.extend(9u32.to_le_bytes()); b.extend(6u32.to_le_bytes()); b.extend((a.len() as u64).to_le_bytes()); for x in a { b.extend(x.to_le_bytes()); } }
                KV::ArrBool(a) => { b.extend(9u32.to_le_bytes()); b.extend(7u32.to_le_bytes()); b.extend((a.len() as u64).to_le_bytes()); for x in a { b.push(*x as u8); } }
            }
        }
        // tensor infos: offsets relative to the data start, each tensor aligned
        let mut off = 0usize;
        let mut offs = vec![];
        for (_, _, _, d) in &self.tensors { offs.push(off); off = (off + d.len()).div_ceil(self.align) * self.align; }
        for ((n, dims, t, _), o) in self.tensors.iter().zip(&offs) {
            s(&mut b, n); b.extend((dims.len() as u32).to_le_bytes());
            for d in dims { b.extend(d.to_le_bytes()); }
            b.extend(t.to_le_bytes()); b.extend((*o as u64).to_le_bytes());
        }
        while b.len() % self.align != 0 { b.push(0); }
        let start = b.len();
        for ((_, _, _, d), o) in self.tensors.iter().zip(&offs) {
            b.resize(start + o, 0);
            b.extend(d);
        }
        b
    }
    pub fn write(&self, p: &Path) { std::fs::write(p, self.bytes()).unwrap(); }
}

/// a fresh directory under the cargo target dir (or the OS temp dir), removed on drop
pub struct TempDir(pub PathBuf);
impl TempDir {
    pub fn new(tag: &str) -> Self {
        static N: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let base = std::env::var("CARGO_TARGET_TMPDIR").map(PathBuf::from).unwrap_or_else(|_| std::env::temp_dir());
        let p = base.join(format!("xtx-test-{tag}-{}-{}", std::process::id(), N.fetch_add(1, std::sync::atomic::Ordering::Relaxed)));
        let _ = std::fs::remove_dir_all(&p);
        std::fs::create_dir_all(&p).unwrap();
        TempDir(p)
    }
    pub fn path(&self, f: &str) -> PathBuf { self.0.join(f) }
    pub fn s(&self, f: &str) -> String { self.path(f).to_string_lossy().into_owned() }
}
impl Drop for TempDir { fn drop(&mut self) { let _ = std::fs::remove_dir_all(&self.0); } }

/// the Qwen4 GGUF used by the model-gated tests: $XTX_Q4_MODEL or the dev container default; None (test skipped with a
/// note) when absent
pub fn model_path() -> Option<String> {
    let p = std::env::var("XTX_Q4_MODEL").unwrap_or_else(|_| "/models/unsloth/Qwen4-35B-A3B-GGUF/UD-IQ3_XXS/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf".into());
    if Path::new(&p).exists() { Some(p) } else { eprintln!("SKIPPED (model-gated): {p} not found (set XTX_Q4_MODEL)"); None }
}

/// path of a file in the repository (tests run with the package root as the working directory)
pub fn repo(p: &str) -> PathBuf { Path::new(env!("CARGO_MANIFEST_DIR")).join(p) }

pub fn hex_decode(s: &str) -> Vec<u8> { (0..s.len() / 2).map(|i| u8::from_str_radix(&s[2 * i..2 * i + 2], 16).unwrap()).collect() }

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn f16_roundtrip_all_finite_values() {
        // every finite f16 converts to f32 and back to the same bits (exhaustive, 63488 values)
        for h in 0u16..=0xffff {
            if (h >> 10) & 0x1f == 31 { continue; }
            let f = f16_to_f32(h);
            let back = f32_to_f16(f);
            assert!(back == h || (f == 0.0 && (back & 0x7fff) == 0), "h={h:#06x} f={f} back={back:#06x}");
        }
        // rounding: halfway cases go to even
        assert_eq!(f32_to_f16(1.0 + 1.0 / 2048.0), 0x3c00);
        assert_eq!(f32_to_f16(1.0 + 3.0 / 2048.0), 0x3c02);
        assert_eq!(f32_to_f16(65520.0), 0x7c00);
        assert_eq!(f32_to_f16(1e-8), 0);
    }
}

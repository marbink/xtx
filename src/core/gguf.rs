//! Minimal GGUF v3 reader (mmap). Only what the engine needs: metadata + tensor directory.
//! Split models (llama.cpp gguf-split naming `<prefix>-00001-of-0000N.gguf`) are opened as one: the metadata comes from
//! the first split, the tensors of every split are merged into one directory (TensorInfo::file = split index). Extra
//! shards (llama.cpp `--shard` / `--ple`: a GGUF holding only `per_layer_token_embd.weight`) can be appended and replace
//! a tensor of the same name, as llama.cpp's loader does.
use anyhow::{bail, Context, Result};
use memmap2::{Mmap, UncheckedAdvice};
use std::collections::HashMap;
use std::fs::File;
use std::os::fd::AsRawFd;

/// the per-layer (n-gram hash) embedding table of qwen4exp, usually alone in the last split
pub const PLE_TABLE: &str = "per_layer_token_embd.weight";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum QType {
    F32, F16, BF16, Q8_0, Q2K, Q3K, Q4K, Q5K, Q6K,
    IQ1S, IQ1M, IQ2XXS, IQ2XS, IQ2S, IQ3XXS, IQ3S, IQ4NL, IQ4XS, NVFP4,
}

impl QType {
    pub fn from_id(id: u32) -> Result<Self> {
        Ok(match id {
            0 => Self::F32, 1 => Self::F16, 30 => Self::BF16, 8 => Self::Q8_0,
            10 => Self::Q2K, 11 => Self::Q3K, 12 => Self::Q4K, 13 => Self::Q5K, 14 => Self::Q6K,
            19 => Self::IQ1S, 29 => Self::IQ1M, 16 => Self::IQ2XXS, 17 => Self::IQ2XS, 22 => Self::IQ2S,
            18 => Self::IQ3XXS, 21 => Self::IQ3S, 20 => Self::IQ4NL, 23 => Self::IQ4XS, 40 => Self::NVFP4,
            _ => bail!("unsupported ggml type id {id}"),
        })
    }
    /// suffix of the HIP kernels for this type (dequant_<k>, gemv_<k>_t<tpr>), None if no kernel yet
    pub fn kname(self) -> Option<&'static str> {
        Some(match self {
            Self::Q8_0 => "q8_0", Self::Q2K => "q2_k", Self::Q3K => "q3_k", Self::Q6K => "q6_k",
            Self::IQ2S => "iq2_s", Self::IQ3S => "iq3_s", Self::IQ4XS => "iq4_xs", Self::F32 => "f32", Self::BF16 => "bf16",
            Self::IQ3XXS => "iq3_xxs", Self::Q4K => "q4_k", Self::IQ4NL => "iq4_nl", Self::F16 => "f16", Self::Q5K => "q5_k",
            _ => return None,
        })
    }
    /// (elements per block, bytes per block)
    pub fn block(self) -> (usize, usize) {
        match self {
            Self::F32 => (1, 4), Self::F16 | Self::BF16 => (1, 2), Self::Q8_0 => (32, 34),
            Self::Q2K => (256, 84), Self::Q3K => (256, 110), Self::Q4K => (256, 144),
            Self::Q5K => (256, 176), Self::Q6K => (256, 210),
            Self::IQ1S => (256, 50), Self::IQ1M => (256, 56), Self::IQ2XXS => (256, 66),
            Self::IQ2XS => (256, 74), Self::IQ2S => (256, 82), Self::IQ3XXS => (256, 98),
            Self::IQ3S => (256, 110), Self::IQ4NL => (32, 18), Self::IQ4XS => (256, 136),
            Self::NVFP4 => (64, 36),
        }
    }
}

#[derive(Debug, Clone)]
pub enum Val {
    U(u64), I(i64), F(f64), B(bool), S(String), Arr(Vec<Val>),
}

#[derive(Debug, Clone)]
pub struct TensorInfo {
    pub name: String,
    pub dims: Vec<u64>,
    pub qtype: QType,
    pub offset: u64, // relative to data start
    pub file: usize, // 0 = the file given to open(), 1.. = further splits / extra shards (Gguf::extra[file - 1])
}

impl TensorInfo {
    pub fn n_elems(&self) -> u64 { self.dims.iter().product() }
    pub fn n_bytes(&self) -> u64 {
        let (be, bb) = self.qtype.block();
        self.n_elems() / be as u64 * bb as u64
    }
}

pub struct Gguf {
    pub mmap: Mmap,
    pub kv: HashMap<String, Val>,
    pub tensors: Vec<TensorInfo>,
    pub index: HashMap<String, usize>,
    pub data_start: usize,
    /// further split files and extra shards: (path, mmap, data start)
    pub extra: Vec<(String, Mmap, usize)>,
    /// split files declared by split.count that were not found (llama.cpp accepts a missing split only when it holds
    /// the per-layer embedding table alone; see Gguf::open)
    pub missing: Vec<String>,
}

/// one parsed file: metadata, tensor directory (file index 0), mmap, data start
fn parse(path: &str) -> Result<(Mmap, HashMap<String, Val>, Vec<TensorInfo>, usize)> {
    let f = File::open(path).with_context(|| format!("open {path}"))?;
    let mmap = unsafe { Mmap::map(&f)? };
    let mut c = Cur { b: &mmap, p: 0 };
    if c.take(4)? != b"GGUF" { bail!("{path}: not a GGUF file"); }
    let ver = c.u32()?; if ver != 3 { bail!("{path}: GGUF version {ver} unsupported"); }
    let nt = c.u64()? as usize; let nkv = c.u64()? as usize;
    let mut kv = HashMap::new();
    for _ in 0..nkv {
        let k = c.string()?; let t = c.u32()?; kv.insert(k, c.val(t)?);
    }
    let mut tensors = Vec::with_capacity(nt);
    for _ in 0..nt {
        let name = c.string()?; let nd = c.u32()? as usize;
        let mut dims = Vec::new(); for _ in 0..nd { dims.push(c.u64()?); }
        let qt = QType::from_id(c.u32()?).with_context(|| format!("tensor {name}"))?;
        let offset = c.u64()?;
        tensors.push(TensorInfo { name, dims, qtype: qt, offset, file: 0 });
    }
    let align = match kv.get("general.alignment") { Some(Val::U(a)) => *a as usize, _ => 32 };
    let data_start = (c.p + align - 1) / align * align;
    Ok((mmap, kv, tensors, data_start))
}

/// `general.architecture` of a GGUF file: reads the metadata only up to that key (usually the first one), not the
/// tensor directory (the model registry uses it to pick the model of a command)
pub fn read_arch(path: &str) -> Result<String> {
    let f = File::open(path).with_context(|| format!("open {path}"))?;
    let mmap = unsafe { Mmap::map(&f)? };
    let mut c = Cur { b: &mmap, p: 0 };
    if c.take(4)? != b"GGUF" { bail!("{path}: not a GGUF file"); }
    let ver = c.u32()?; if ver != 3 { bail!("{path}: GGUF version {ver} unsupported"); }
    let _nt = c.u64()?; let nkv = c.u64()? as usize;
    for _ in 0..nkv {
        let k = c.string()?; let t = c.u32()?; let v = c.val(t)?;
        if k == "general.architecture" { if let Val::S(s) = v { return Ok(s); } bail!("{path}: general.architecture is not a string"); }
    }
    bail!("{path}: no general.architecture")
}

/// path of split `idx` (0-based) of `n` for a split path, llama.cpp naming: <prefix>-%05d-of-%05d.gguf
pub fn split_path(path: &str, idx: usize, n: usize) -> Option<String> {
    let tail = format!("-of-{n:05}.gguf");
    let stem = path.strip_suffix(&tail)?;
    let (prefix, num) = stem.rsplit_once('-')?;
    if num.len() != 5 || !num.bytes().all(|b| b.is_ascii_digit()) { return None; }
    Some(format!("{prefix}-{:05}{tail}", idx + 1))
}

struct Cur<'a> { b: &'a [u8], p: usize }
impl<'a> Cur<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        if self.p + n > self.b.len() { bail!("gguf truncated"); }
        let s = &self.b[self.p..self.p + n]; self.p += n; Ok(s)
    }
    fn u32(&mut self) -> Result<u32> { Ok(u32::from_le_bytes(self.take(4)?.try_into()?)) }
    fn u64(&mut self) -> Result<u64> { Ok(u64::from_le_bytes(self.take(8)?.try_into()?)) }
    fn string(&mut self) -> Result<String> {
        let n = self.u64()? as usize;
        Ok(String::from_utf8_lossy(self.take(n)?).into_owned())
    }
    fn val(&mut self, t: u32) -> Result<Val> {
        Ok(match t {
            0 => Val::U(self.take(1)?[0] as u64),
            1 => Val::I(self.take(1)?[0] as i8 as i64),
            2 => Val::U(u16::from_le_bytes(self.take(2)?.try_into()?) as u64),
            3 => Val::I(i16::from_le_bytes(self.take(2)?.try_into()?) as i64),
            4 => Val::U(self.u32()? as u64),
            5 => Val::I(self.u32()? as i32 as i64),
            6 => Val::F(f32::from_le_bytes(self.take(4)?.try_into()?) as f64),
            7 => Val::B(self.take(1)?[0] != 0),
            8 => Val::S(self.string()?),
            9 => {
                let et = self.u32()?; let n = self.u64()? as usize;
                let mut v = Vec::with_capacity(n.min(1 << 20));
                for _ in 0..n { v.push(self.val(et)?); }
                Val::Arr(v)
            }
            10 => Val::U(self.u64()?),
            11 => Val::I(self.u64()? as i64),
            12 => Val::F(f64::from_le_bytes(self.take(8)?.try_into()?)),
            _ => bail!("bad gguf value type {t}"),
        })
    }
}

impl Gguf {
    /// Open a GGUF; for split.count > 1 (path = the first split) the other splits are opened from the same directory.
    pub fn open(path: &str) -> Result<Self> { Self::open_with(path, &[]) }

    /// Open with extra shards appended after the splits (llama.cpp --shard / --ple). A PLE-only shard
    /// (one tensor, per_layer_token_embd.weight) replaces the model's tensor of that name and makes a missing split
    /// acceptable, as in llama.cpp.
    pub fn open_with(path: &str, shards: &[String]) -> Result<Self> {
        let (mmap, kv, tensors, data_start) = parse(path)?;
        let mut g = Self { mmap, kv, tensors, index: HashMap::new(), data_start, extra: vec![], missing: vec![] };
        let n_split = g.get_u("split.count").unwrap_or(1) as usize;
        if n_split > 1 {
            if g.get_u("split.no").unwrap_or(0) != 0 { bail!("{path}: load the model with its first split"); }
            for i in 1..n_split {
                let sp = split_path(path, i, n_split).with_context(|| format!("{path}: split name does not follow <prefix>-NNNNN-of-NNNNN.gguf"))?;
                if !std::path::Path::new(&sp).exists() { g.missing.push(sp); continue; }
                g.append(&sp, Some(i))?;
            }
        }
        for sh in shards { g.append(sh, None)?; }
        g.index = g.tensors.iter().enumerate().map(|(i, t)| (t.name.clone(), i)).collect();
        if g.index.len() != g.tensors.len() { bail!("duplicated tensor names across the model files"); }
        if n_split > 1 {
            let declared = g.get_u("split.tensors.count").unwrap_or(0) as usize;
            let (n, m) = (g.tensors.len(), g.missing.len());
            // complete; or one split missing whose only tensor was the PLE table (absent: PLE off, or given as a shard)
            let ok = (m == 0 && (n == declared || !shards.is_empty())) || (m == 1 && (n + 1 == declared || n == declared));
            if !ok { bail!("{path}: incomplete model: missing splits {:?}, {n} of {declared} tensors found", g.missing); }
        }
        Ok(g)
    }

    /// add the tensors of another file: split number `split`, or None = an extra shard (a PLE-only shard replaces the
    /// model's table)
    fn append(&mut self, path: &str, split: Option<usize>) -> Result<()> {
        let shard = split.is_none();
        let (mmap, kv, tensors, data_start) = parse(path)?;
        let file = self.extra.len() + 1;
        let ple_only = tensors.len() == 1 && tensors[0].name == PLE_TABLE;
        if let Some(want) = split {
            let no = match kv.get("split.no") { Some(Val::U(n)) => *n as usize, _ => bail!("{path}: no split.no") };
            if no != want { bail!("{path}: split.no {no}, expected {want}"); }
        }
        for mut t in tensors {
            if let Some(i) = self.tensors.iter().position(|o| o.name == t.name) {
                if !(shard && ple_only) { bail!("tensor {} is duplicated ({path})", t.name); }
                self.tensors.remove(i);
            }
            t.file = file;
            self.tensors.push(t);
        }
        self.extra.push((path.to_string(), mmap, data_start));
        Ok(())
    }

    pub fn tensor(&self, name: &str) -> Result<&TensorInfo> {
        Ok(&self.tensors[*self.index.get(name).with_context(|| format!("no tensor {name}"))?])
    }
    pub fn bytes(&self, t: &TensorInfo) -> &[u8] {
        let (m, ds) = if t.file == 0 { (&self.mmap, self.data_start) } else { let e = &self.extra[t.file - 1]; (&e.1, e.2) };
        let s = ds + t.offset as usize;
        &m[s..s + t.n_bytes() as usize]
    }
    /// Open files for `read_tensor`, one per split (index = TensorInfo::file).
    pub fn open_files(&self, first: &str) -> Result<Vec<File>> {
        std::iter::once(first).chain(self.extra.iter().map(|e| e.0.as_str())).map(|p| File::open(p).with_context(|| format!("open {p}"))).collect()
    }
    /// The same bytes as `bytes(t)[from..from + buf.len()]`, read from the file instead of through the mapping: on ZFS every
    /// mapped page stays in the page cache on top of the ARC, so a load through the mapping fills the host memory with the
    /// whole weight file and makes the kernel reclaim memory while other processes use the GPU.
    pub fn read_tensor(&self, files: &[File], t: &TensorInfo, from: usize, buf: &mut [u8]) -> Result<()> {
        use std::os::unix::fs::FileExt;
        if from.checked_add(buf.len()).is_none_or(|e| e > t.n_bytes() as usize) { bail!("read past the end of tensor {}", t.name); }
        let ds = if t.file == 0 { self.data_start } else { self.extra[t.file - 1].2 };
        files[t.file].read_exact_at(buf, (ds + t.offset as usize + from) as u64).with_context(|| format!("read tensor {}", t.name))
    }
    /// Give the page-cache copy of the weights back to the OS after the upload to the device: every file except the one
    /// with the PLE table (its rows are read at run time). The mappings stay valid: a later access reads the file again.
    /// `first`: the path of file 0. Returns the number of released files.
    pub fn release_weights(&self, first: &str) -> Result<usize> {
        extern "C" { fn posix_fadvise(fd: i32, offset: i64, len: i64, advice: i32) -> i32; }
        const POSIX_FADV_DONTNEED: i32 = 4;
        let ple = self.tensors.iter().find(|t| t.name == PLE_TABLE).map(|t| t.file);
        let files = std::iter::once((first, &self.mmap)).chain(self.extra.iter().map(|e| (e.0.as_str(), &e.1)));
        let mut n = 0;
        for (_, (path, map)) in files.enumerate().filter(|(i, _)| Some(*i) != ple) {
            // SAFETY: a shared read-only file mapping; DONTNEED only drops the page-table entries, the data stays in the file
            unsafe { map.unchecked_advise(UncheckedAdvice::DontNeed) }.with_context(|| format!("madvise {path}"))?;
            let f = File::open(path).with_context(|| format!("open {path}"))?;
            let r = unsafe { posix_fadvise(f.as_raw_fd(), 0, 0, POSIX_FADV_DONTNEED) };
            if r != 0 { bail!("posix_fadvise {path}: error {r}"); }
            n += 1;
        }
        Ok(n)
    }
    /// path of the file holding tensor t
    pub fn file_path<'a>(&'a self, t: &TensorInfo, first: &'a str) -> &'a str { if t.file == 0 { first } else { &self.extra[t.file - 1].0 } }
    pub fn get_f(&self, k: &str) -> Option<f64> { match self.kv.get(k) { Some(Val::F(x)) => Some(*x), Some(Val::U(x)) => Some(*x as f64), Some(Val::I(x)) => Some(*x as f64), _ => None } }
    /// unsigned integer array (bool arrays as 0/1)
    pub fn get_arr_u(&self, k: &str) -> Option<Vec<u64>> {
        match self.kv.get(k) {
            Some(Val::Arr(v)) => v.iter().map(|x| match x { Val::U(u) => Some(*u), Val::I(i) => Some(*i as u64), Val::B(b) => Some(*b as u64), _ => None }).collect(),
            _ => None,
        }
    }
    pub fn get_u(&self, k: &str) -> Option<u64> { match self.kv.get(k) { Some(Val::U(x)) => Some(*x), Some(Val::I(x)) => Some(*x as u64), _ => None } }
    pub fn get_s(&self, k: &str) -> Option<&str> { match self.kv.get(k) { Some(Val::S(s)) => Some(s), _ => None } }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn weights_read_equals_the_mapping() {
        let mk = |tag: &str, n: usize| {
            let p = std::env::temp_dir().join(format!("xtx-read-tensor-{}-{tag}", std::process::id()));
            std::fs::write(&p, (0..n).map(|i| (i * 31 % 251) as u8 ^ tag.len() as u8).collect::<Vec<u8>>()).unwrap();
            let m = unsafe { Mmap::map(&File::open(&p).unwrap()).unwrap() };
            (p.to_str().unwrap().to_string(), m)
        };
        let ((p0, m0), (p1, m1)) = (mk("a", 9000), mk("bb", 7000));
        let t = |offset, file| TensorInfo { name: "t".into(), dims: vec![1000], qtype: QType::from_id(0).unwrap(), offset, file };
        let g = Gguf { mmap: m0, kv: HashMap::new(), tensors: vec![t(64, 0), t(32, 1)], index: HashMap::new(), data_start: 96, extra: vec![(p1.clone(), m1, 128)], missing: vec![] };
        let f = g.open_files(&p0).unwrap();
        for t in &g.tensors {
            for (o, n) in [(0, 4000), (1, 17), (3999, 1), (1234, 2000)] {
                let mut b = vec![0u8; n];
                g.read_tensor(&f, t, o, &mut b).unwrap();
                assert_eq!(b, g.bytes(t)[o..o + n]);
            }
            assert!(g.read_tensor(&f, t, 3999, &mut [0u8; 2]).is_err());
        }
        for p in [p0, p1] { std::fs::remove_file(p).unwrap(); }
    }
}

//! Minimal GGUF v3 reader (mmap). Only what the engine needs: metadata + tensor directory.
use anyhow::{bail, Context, Result};
use memmap2::Mmap;
use std::collections::HashMap;
use std::fs::File;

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
            Self::IQ3XXS => "iq3_xxs", Self::Q4K => "q4_k", Self::IQ4NL => "iq4_nl", Self::F16 => "f16",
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
    pub fn open(path: &str) -> Result<Self> {
        let f = File::open(path).with_context(|| format!("open {path}"))?;
        let mmap = unsafe { Mmap::map(&f)? };
        let mut c = Cur { b: &mmap, p: 0 };
        if c.take(4)? != b"GGUF" { bail!("not a GGUF file"); }
        let ver = c.u32()?; if ver != 3 { bail!("GGUF version {ver} unsupported"); }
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
            tensors.push(TensorInfo { name, dims, qtype: qt, offset });
        }
        let align = match kv.get("general.alignment") { Some(Val::U(a)) => *a as usize, _ => 32 };
        let data_start = (c.p + align - 1) / align * align;
        let index = tensors.iter().enumerate().map(|(i, t)| (t.name.clone(), i)).collect();
        Ok(Self { mmap, kv, tensors, index, data_start })
    }
    pub fn tensor(&self, name: &str) -> Result<&TensorInfo> {
        Ok(&self.tensors[*self.index.get(name).with_context(|| format!("no tensor {name}"))?])
    }
    pub fn bytes(&self, t: &TensorInfo) -> &[u8] {
        let s = self.data_start + t.offset as usize;
        &self.mmap[s..s + t.n_bytes() as usize]
    }
    pub fn get_u(&self, k: &str) -> Option<u64> { match self.kv.get(k) { Some(Val::U(x)) => Some(*x), Some(Val::I(x)) => Some(*x as u64), _ => None } }
    pub fn get_s(&self, k: &str) -> Option<&str> { match self.kv.get(k) { Some(Val::S(s)) => Some(s), _ => None } }
}

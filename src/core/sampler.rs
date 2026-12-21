//! The device sampler of one sequence (one slot, one logits row) for a model without its own sampler state: the core
//! kernels of kernels/core/sample.hip (`sample_b`: the llama.cpp chain with penalties, top-k, top-p, min-p, temperature
//! and a seeded RNG per position; `mask_logits`: the grammar mask; `hist_push`: the penalty-history ring). The model
//! gives its logits row, its device token and position and its host copy of the token; the parameter layout (16 floats)
//! and the buffers are those of the first model's sampler, so a request gives the same tokens on both paths.
use crate::core::hip::{Args, DevBuf, Hip, Kernel, Module};
use crate::core::shared::spec::{sample_wgs, Sampling};
use anyhow::{bail, Context, Result};
use std::ffi::c_void;

/// candidates of the sampled selection in sample_b (SCAND in kernels/core/sample.hip)
const SCAND: usize = 1024;

pub struct DevSampler {
    _m: Module,
    sample_b: Kernel, mask: Kernel, push: Kernel,
    /// parameters (sp) and the parameters of the grammar resample (spfix: no penalties, RNG stream 1)
    sp: DevBuf, spfix: DevBuf,
    /// penalty history ring (hmask + 1 entries) and its count at hmask + 1
    hist: DevBuf, hmask: usize,
    pcnt: DevBuf, gpart: DevBuf, gcnt: DevBuf, mbits: DevBuf, fpos: DevBuf, fout: DevBuf,
    /// the input token of a decode step / the last prompt token (the window entry not yet in the ring)
    vt1: DevBuf,
    g: u32, n: usize,
}

fn f32s(v: &[f32]) -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() }

impl DevSampler {
    /// sampler of a `n`-token vocabulary for a context of `ctx` tokens (the history ring is ctx rounded up to a power of two)
    pub fn new(h: &Hip, n: usize, ctx: usize) -> Result<Self> {
        let m = h.load_module(&std::fs::read("kernels/sample.hsaco").context("kernels/sample.hsaco (run ./build.sh)")?)?;
        let g = sample_wgs(n);
        let ring = ctx.next_power_of_two();
        let z = |b: usize| -> Result<DevBuf> { let x = h.alloc(b)?; h.memset(&x, 0)?; Ok(x) };
        let s = DevSampler {
            sample_b: h.kernel(&m, "sample_b")?, mask: h.kernel(&m, "mask_logits")?, push: h.kernel(&m, "hist_push")?, _m: m,
            sp: z(64)?, spfix: z(64)?, hist: z((ring + 2) * 4)?, hmask: ring - 1, pcnt: z(n * 4)?,
            gpart: z(g as usize * (2 * SCAND + 1) * 4)?, gcnt: z(4)?, mbits: z(n.div_ceil(32) * 4)?, fpos: z(16)?, fout: z(16)?, vt1: z(64)?,
            g, n,
        };
        s.reset(h)?;
        Ok(s)
    }
    /// greedy parameters, empty history
    pub fn reset(&self, h: &Hip) -> Result<()> {
        h.sync()?;
        h.memset(&self.hist, 0)?;
        let mut v = [0f32; 16];
        v[0] = 1.0; // greedy
        v[5] = 1.0; // repeat penalty 1 (off)
        h.h2d(&self.sp, &f32s(&v))?;
        v[11] = f32::from_bits(1);
        h.h2d(&self.spfix, &f32s(&v))
    }
    /// the parameters of the next generation (llama-server semantics); returns whether the sampler runs (not greedy, or
    /// greedy with penalties). Pure greedy keeps the model's argmax.
    pub fn set(&self, h: &Hip, s: &Sampling) -> Result<bool> {
        let pen = (s.rep != 1.0 || s.freq != 0.0 || s.pres != 0.0) && s.last_n != 0;
        let on = !s.greedy() || pen;
        let ring = self.hmask as i32 + 1;
        let win = if s.last_n < 0 { ring } else { s.last_n.min(ring) };
        let mut v = [0f32; 16];
        v[..12].copy_from_slice(&[if s.greedy() { 1.0 } else { 0.0 }, s.temp, s.top_k as f32, s.top_p, s.min_p, s.rep, s.freq, s.pres,
                                  win as f32, f32::from_bits(s.seed as u32), f32::from_bits((s.seed >> 32) as u32), 0.0]);
        h.sync()?;
        h.h2d(&self.sp, &f32s(&v))?;
        let mut vf = v; vf[5] = 1.0; vf[6] = 0.0; vf[7] = 0.0; vf[8] = 0.0; vf[11] = f32::from_bits(1);
        h.h2d(&self.spfix, &f32s(&vf))?;
        Ok(on)
    }
    /// penalty history = the last ring-size tokens of `toks`
    pub fn set_hist(&self, h: &Hip, toks: &[i32]) -> Result<()> {
        let tail = &toks[toks.len().saturating_sub(self.hmask + 1)..];
        h.sync()?;
        if !tail.is_empty() { h.h2d(&self.hist, &tail.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>())?; }
        h.h2d_at(&self.hist, (self.hmask + 1) * 4, &(tail.len() as i32).to_le_bytes())
    }
    fn run_sample(&self, h: &Hip, logits: *mut c_void, pos: *mut c_void, tok: *mut c_void) -> Result<()> {
        h.run(&self.sample_b, (self.g, 1, 1), 1024, &mut Args::new().ptr(logits).i32(self.n as i32).ptr(self.sp.ptr).ptr(self.hist.ptr).i32(self.hmask as i32)
            .ptr(self.vt1.ptr).ptr(pos).ptr(tok).ptr(self.pcnt.ptr).ptr(self.gpart.ptr).ptr(self.gcnt.ptr))?;
        h.run(&self.push, (1, 1, 1), 32, &mut Args::new().ptr(self.vt1.ptr).ptr(std::ptr::null_mut()).i32(1).ptr(self.hist.ptr).i32(self.hmask as i32))
    }
    /// after the prompt (its last token evaluated, `logits` = its row, `pos` = the prompt length): the first token
    /// (window = the prompt) -> `tok` and the host copy `htok`; history = the prompt. Returns the token (synchronises).
    pub fn sample_first(&self, h: &Hip, logits: *mut c_void, pos: *mut c_void, tok: *mut c_void, htok: *mut c_void, prompt: &[i32]) -> Result<i32> {
        let last = *prompt.last().context("empty prompt")?;
        self.set_hist(h, &prompt[..prompt.len() - 1])?;
        h.h2d(&self.vt1, &last.to_le_bytes())?;
        self.run_sample(h, logits, pos, tok)?;
        h.d2h_async(htok, tok, 4)?;
        h.stream_sync()?;
        let t = unsafe { *(htok as *const i32) };
        if !(0..self.n as i32).contains(&t) { bail!("sampled token {t} outside the vocabulary"); }
        Ok(t)
    }
    /// plain decode, before the step: keep its input token `tok` for the penalty window
    pub fn pre(&self, h: &Hip, tok: *mut c_void) -> Result<()> { h.d2d_async(self.vt1.ptr, tok, 4) }
    /// plain decode, after the step (`pos` = the position of the new token): sample `logits` -> `tok` and `htok`, history
    /// += the input token
    pub fn sample(&self, h: &Hip, logits: *mut c_void, pos: *mut c_void, tok: *mut c_void, htok: *mut c_void) -> Result<()> {
        self.run_sample(h, logits, pos, tok)?;
        h.d2h_async(htok, tok, 4)
    }
    /// grammar resample: tokens whose bit is clear get -inf in `logits` (in place), then the chain without penalties
    /// (RNG stream 1) at position `pos`; returns the token (synchronises)
    pub fn masked(&self, h: &Hip, logits: *mut c_void, bits: &[u32], pos: usize) -> Result<i32> {
        let n = self.n;
        if bits.len() < n.div_ceil(32) { bail!("grammar mask: {} words < {}", bits.len(), n.div_ceil(32)); }
        h.sync()?;
        h.h2d(&self.mbits, &bits[..n.div_ceil(32)].iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>())?;
        h.h2d(&self.fpos, &(pos as i32).to_le_bytes())?;
        h.run(&self.mask, (n.div_ceil(256) as u32, 1, 1), 256, &mut Args::new().ptr(logits).ptr(self.mbits.ptr).i32(n as i32))?;
        h.run(&self.sample_b, (self.g, 1, 1), 1024, &mut Args::new().ptr(logits).i32(n as i32).ptr(self.spfix.ptr).ptr(self.hist.ptr).i32(self.hmask as i32)
            .ptr(self.vt1.ptr).ptr(self.fpos.ptr).ptr(self.fout.ptr).ptr(self.pcnt.ptr).ptr(self.gpart.ptr).ptr(self.gcnt.ptr))?;
        h.sync()?;
        let mut v = [0u8; 4];
        h.d2h(&mut v, &self.fout)?;
        let t = i32::from_le_bytes(v);
        if !(0..n as i32).contains(&t) { bail!("masked sample: token {t} outside the vocabulary"); }
        Ok(t)
    }
}

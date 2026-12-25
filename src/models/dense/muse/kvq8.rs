//! The q8_0 V cache of the global layers of Muse-Glimmer (`-ctv q8_0`; with `-ctk q8_0` also the K cache; code object `dense_muse_kvq8`, layout in
//! kernels/models/dense/muse/vq8.h). The window layers and the drafter stay f16: they are small.
use super::super::kernels::AttnArgs;
use super::kernels::PRE_NW;
use super::spec::AttnT;
use crate::core::hip::{Args, Hip, Kernel, Module};
use anyhow::{bail, Context, Result};
use std::ffi::c_void;

type P = *mut c_void;
fn fbits(v: f32) -> i64 { v.to_bits() as i64 }
/// bytes of V (or K) for one key and KV head: 128 int8 and 4 f16 scales
#[cfg(test)]
pub const ROW: usize = 136;
/// in the table of the KV caches (SpecKernels::kv_move): the V cache (bit 62) and the K cache (bit 61) of a global layer are q8_0
pub fn tab_bits(hp: &super::super::hparams::Hp) -> u64 { (hp.vq8 as u64) << 62 | (hp.kq8 as u64) << 61 }

pub struct KvQ8 { _m: Module, store: Kernel, dec: Kernel, ver: Kernel, pre: Kernel, tree: Kernel, merge: Kernel, merge_h: Kernel, pub mv: Kernel,
    /// K q8_0: Q gets the same rotation as K
    rotq: Option<Kernel> }

/// Q (rotated in place for a q8_0 K cache), K and V of t rows (f32, row stride `stride`) and the caches of a global layer. slots: per row the sequence (`pos` then has the position of each
/// row), or null: positions from pos[0] of one sequence. to: per row the position in the cache, or null (its position)
pub struct Store { pub q: P, pub q_stride: usize, pub n_head: usize, pub k: P, pub v: P, pub stride: usize, pub kc: P, pub vc: P, pub kv_ctx: usize, pub pos: P, pub slots: P, pub to: P, pub n_kv: usize, pub t: usize }

impl KvQ8 {
    pub fn load(h: &Hip, kq8: bool) -> Result<Self> {
        let m = h.load_module(&std::fs::read("kernels/dense_muse_kvq8.hsaco").context("kernels/dense_muse_kvq8.hsaco (run ./build.sh)")?)?;
        let k = |n: &str| h.kernel(&m, n);
        let ka = |n: &str| h.kernel(&m, &format!("{n}{}", if kq8 { "_k" } else { "" }));
        Ok(KvQ8 { store: ka("dn_kvq8_store")?, dec: ka("dn_kvq8_dec")?, ver: ka("dn_kvq8_ver")?, pre: ka("dn_kvq8_pre")?, tree: ka("dn_kvq8_tree")?,
                  rotq: if kq8 { Some(k("dn_kvq8_rotq")?) } else { None },
                  merge: k("dn_kvq8_merge")?, merge_h: k("dn_kvq8_merge_h")?, mv: k("dn_kvq8_move")?, _m: m })
    }
    pub fn store(&self, h: &Hip, a: &Store) -> Result<()> {
        if let Some(r) = self.rotq.as_ref().filter(|_| a.n_head > 0) { h.run(r, (a.n_head as u32, a.t as u32, 1), 128, &mut Args::new().ptr(a.q).i32(a.q_stride as i32))?; }
        h.run(&self.store, (a.n_kv as u32, a.t as u32, 1), 128, &mut Args::new().ptr(a.k).ptr(a.v).i32(a.stride as i32).ptr(a.kc).ptr(a.vc).i32(a.kv_ctx as i32)
            .ptr(a.pos).ptr(a.slots).ptr(a.to))
    }
    /// MuseKernels::attn_dec
    pub fn attn_dec(&self, h: &Hip, a: &AttnArgs) -> Result<()> {
        if a.ns == 0 || a.win != 0 || a.gate.is_null() { bail!("dn_kvq8_dec: {} splits, window {}, gate {:?}", a.ns, a.win, a.gate); }
        h.run(&self.dec, (a.n_kv as u32, a.ns as u32, 1), 128, &mut Args::new().ptr(a.q).ptr(a.kc).ptr(a.vc).i32(a.kv_ctx as i32)
            .i32(0).ptr(a.pos).i64(fbits(a.scale)).ptr(a.op).ptr(a.ml))?;
        self.merged(h, false, a.n_kv * 16, 1, (a.op, a.ml, a.gate, a.out), a.ns)
    }
    /// MuseKernels::attn_rows
    pub fn attn_rows(&self, h: &Hip, a: &AttnArgs, q_stride: usize, t: usize, slot: P, tree: Option<(P, P)>) -> Result<()> {
        if a.ns == 0 || t == 0 || a.win != 0 || a.gate.is_null() || a.kv_ctx < 64 || q_stride % 4 != 0 { bail!("dn_kvq8_pre: {} splits, {t} tokens, window {}, kv_ctx {}", a.ns, a.win, a.kv_ctx); }
        let mut args = Args::new().ptr(a.q).i32(q_stride as i32).ptr(a.kc).ptr(a.vc).i32(a.kv_ctx as i32).i32(0).ptr(a.pos).i64(fbits(a.scale))
            .ptr(a.op).ptr(a.ml).i32(t as i32).ptr(slot);
        if let Some((tpos, anc)) = tree { args = args.ptr(tpos).ptr(anc); }
        h.run(if tree.is_some() { &self.tree } else { &self.pre }, (a.n_kv as u32, a.ns as u32, t.div_ceil(PRE_NW) as u32), PRE_NW as u32 * 32, &mut args)?;
        self.merged(h, true, a.n_kv * 16, t, (a.op, a.ml, a.gate, a.out), a.ns)
    }
    /// SpecKernels::attn of the target
    pub fn attn_ver(&self, h: &Hip, a: &AttnT, f16_out: bool) -> Result<()> {
        if a.t == 0 || a.ns == 0 || a.win != 0 || a.gate.is_null() { bail!("dn_kvq8_ver: {} tokens, {} splits, window {}", a.t, a.ns, a.win); }
        h.run(&self.ver, (a.n_kv as u32, a.ns as u32, a.t as u32), 128, &mut Args::new().ptr(a.q).i32(a.q_stride as i32).ptr(a.kc).ptr(a.vc).i32(a.kv_ctx as i32)
            .i32(0).ptr(a.pos).i64(fbits(a.scale)).ptr(a.op).ptr(a.ml).ptr(a.slot).i32(0))?;
        self.merged(h, f16_out, a.n_kv * 16, a.t, (a.op, a.ml, a.gate, a.out), a.ns)
    }
    fn merged(&self, h: &Hip, f16_out: bool, heads: usize, t: usize, (op, ml, gate, out): (P, P, P, P), ns: usize) -> Result<()> {
        h.run(if f16_out { &self.merge_h } else { &self.merge }, (heads as u32, t as u32, 1), 128, &mut Args::new().ptr(op).ptr(ml).ptr(gate).ptr(out).i32(ns as i32))
    }
}

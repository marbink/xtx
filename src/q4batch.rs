//! Multi-slot batched decode driver (`BatchMeta`, `BatchDecoder`) for Qwen4 (M2).
//!
//! Executes `B = 1..=max_slots` independent active sequences concurrently across all 40 trunk layers
//! and the LM head, reading per-slot recurrent state (`conv`, `state`, `pring`, `idxr`, `smp.sp`,
//! `smp.hist`, and `PagedKv` `bt[slot]`) via constant device pointers in `BatchMeta` so `hipGraph`s
//! captured once for each `(B, sampled)` stay valid across arbitrary slot schedules.
use super::*;
use crate::hip::Event;
use crate::kvpool::MAX_SLOTS;
use std::collections::HashMap;
use std::mem::offset_of;

/// XTX_Q4_BATCH_MTP (default on): enable concurrent multi-slot batched MTP speculative decoding (`BatchSpec`, `S=1..=4`).
pub fn batch_mtp_on() -> bool {
    static B: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *B.get_or_init(|| std::env::var("XTX_Q4_BATCH_MTP").map(|v| v != "0").unwrap_or(true))
}

/// Optional override `XTX_Q4_BATCH_MTP_ND=1|2` for concurrent batched MTP draft count.
pub fn batch_mtp_nd() -> Option<usize> {
    static V: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        std::env::var("XTX_Q4_BATCH_MTP_ND")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|&v| (1..=2).contains(&v))
    })
}

/// Descriptor of one active sequence's next decode token for `BatchDecoder::step`.
pub struct BatchSlotReq<'a> {
    pub slot: usize,
    pub tok: i32,
    pub pos: usize,
    pub seq: &'a [i32],
    pub sampled: bool,
}

/// Descriptor of one active sequence's speculative round for `BatchSpec::round`.
pub struct BatchSpecReq<'a> {
    pub slot: usize,
    pub pending: i32,
    pub pos: usize,
    pub hist: &'a [i32],
    pub sampled: bool,
}

/// Per-slot result returned by `BatchSpec::round`.
pub struct BatchSpecOut {
    pub emitted: Vec<i32>,
    pub next: i32,
    pub nacc: usize,
    pub tok_off: usize,
}

/// Pinned + device batch metadata layout read by multi-slot kernels (`272` bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BatchMetaHost {
    pub tok: [i32; q4spec::BMAX],
    pub pos_of: [i32; q4spec::BMAX],
    pub rng_pos: [i32; q4spec::BMAX],
    pub slot_of: [i32; q4spec::BMAX],
    pub slot_ids: [i32; MAX_SLOTS],
    pub tok_off: [i32; MAX_SLOTS],
    pub tok_cnt: [i32; MAX_SLOTS],
    pub par: [i32; MAX_SLOTS],
    pub dpos: [[i32; MAX_SLOTS]; 3],
    pub dtok: [i32; MAX_SLOTS],
    pub nacc: [i32; MAX_SLOTS],
}

impl Default for BatchMetaHost {
    fn default() -> Self {
        Self {
            tok: [0; q4spec::BMAX],
            pos_of: [0; q4spec::BMAX],
            rng_pos: [0; q4spec::BMAX],
            slot_of: [0; q4spec::BMAX],
            slot_ids: [0; MAX_SLOTS],
            tok_off: [0; MAX_SLOTS],
            tok_cnt: [0; MAX_SLOTS],
            par: [0; MAX_SLOTS],
            dpos: [[0; MAX_SLOTS]; 3],
            dtok: [0; MAX_SLOTS],
            nacc: [0; MAX_SLOTS],
        }
    }
}

impl BatchMetaHost {
    /// Validate plain 1-token-per-slot batch requests (`1..=max_slots`) and populate host metadata.
    pub fn from_plain(reqs: &[BatchSlotReq], max_slots: usize, ctx: usize, vocab: usize) -> Result<Self> {
        let b = reqs.len();
        if b == 0 { bail!("BatchMeta: empty batch"); }
        let cap = max_slots.min(MAX_SLOTS).min(q4spec::BMAX);
        if b > cap { bail!("BatchMeta: batch size {b} > limit {cap}"); }
        let mut seen = [false; MAX_SLOTS];
        let mut m = Self::default();
        for (t, r) in reqs.iter().enumerate() {
            if r.slot >= max_slots || r.slot >= MAX_SLOTS {
                bail!("BatchMeta: slot {} >= max_slots {}", r.slot, max_slots.min(MAX_SLOTS));
            }
            if seen[r.slot] {
                bail!("BatchMeta: duplicate slot {} in batch", r.slot);
            }
            seen[r.slot] = true;
            if r.pos >= ctx {
                bail!("BatchMeta: slot {} pos {} >= ctx {ctx}", r.slot, r.pos);
            }
            if r.tok < 0 || (r.tok as usize) >= vocab {
                bail!("BatchMeta: slot {} tok {} outside vocab [0, {vocab})", r.slot, r.tok);
            }
            m.tok[t] = r.tok;
            m.pos_of[t] = r.pos as i32;
            m.rng_pos[t] = (r.pos + 1) as i32;
            m.slot_of[t] = r.slot as i32;
            m.slot_ids[t] = r.slot as i32;
            m.tok_off[t] = t as i32;
            m.tok_cnt[t] = 1;
            m.par[t] = 0;
        }
        Ok(m)
    }

    /// Validate multi-slot speculative requests (`1..=max_slots`, `nd in 1..=2`, `S * (1 + nd) <= BMAX`).
    pub fn from_spec(reqs: &[BatchSpecReq], nd: usize, slot_par: &[i32; MAX_SLOTS], max_slots: usize, ctx: usize, vocab: usize) -> Result<(Self, usize)> {
        let ns = reqs.len();
        if ns == 0 { bail!("BatchMeta::from_spec: empty batch"); }
        let cap = max_slots.min(MAX_SLOTS);
        if ns > cap { bail!("BatchMeta::from_spec: slots {ns} > limit {cap}"); }
        if nd == 0 || nd > 2 {
            bail!("BatchMeta::from_spec: nd {nd} must be in 1..=2");
        }
        let per_slot = 1 + nd;
        let nb = ns * per_slot;
        if nb > q4spec::BMAX {
            bail!("BatchMeta::from_spec: ns={ns} * (1 + nd={nd}) = {nb} > BMAX {}", q4spec::BMAX);
        }
        let mut seen = [false; MAX_SLOTS];
        let mut m = Self::default();
        for (s, r) in reqs.iter().enumerate() {
            if r.slot >= max_slots || r.slot >= MAX_SLOTS {
                bail!("BatchMeta::from_spec: slot {} >= max_slots {cap}", r.slot);
            }
            if seen[r.slot] {
                bail!("BatchMeta::from_spec: duplicate slot {} in batch", r.slot);
            }
            seen[r.slot] = true;
            if r.pos + nd >= ctx {
                bail!("BatchMeta::from_spec: slot {} pos {} + nd {nd} >= ctx {ctx}", r.slot, r.pos);
            }
            if r.pending < 0 || (r.pending as usize) >= vocab {
                bail!("BatchMeta::from_spec: slot {} pending {} outside vocab [0, {vocab})", r.slot, r.pending);
            }
            if r.hist.len() != r.pos {
                bail!("BatchMeta::from_spec: slot {} hist.len() {} != pos {}", r.slot, r.hist.len(), r.pos);
            }
            let off = s * per_slot;
            m.tok[off] = r.pending;
            m.slot_ids[s] = r.slot as i32;
            m.tok_off[s] = off as i32;
            m.tok_cnt[s] = per_slot as i32;
            m.par[s] = slot_par[r.slot];
            for k in 0..=nd {
                m.pos_of[off + k] = (r.pos + k) as i32;
                m.rng_pos[off + k] = (r.pos + k + 1) as i32;
                m.slot_of[off + k] = r.slot as i32;
            }
            for k in 0..nd {
                m.dpos[k][s] = (r.pos + k) as i32;
            }
        }
        Ok((m, nb))
    }
}

/// Fixed device + host-mapped buffers for `BatchMetaHost` and emitted token IDs.
pub struct BatchMeta {
    pub dev: DevBuf,
    pub pinned: DevBuf,
    pub hout: DevBuf,
    pub htok: DevBuf,
}

impl BatchMeta {
    pub fn new(h: &Hip) -> Result<Self> {
        let bytes = std::mem::size_of::<BatchMetaHost>();
        let dev = h.alloc(bytes)?;
        h.memset(&dev, 0)?;
        let pinned = h.host_alloc(bytes)?;
        unsafe { std::ptr::write_bytes(pinned.ptr as *mut u8, 0, bytes); }
        let hout = h.host_alloc(64)?;
        unsafe { std::ptr::write_bytes(hout.ptr as *mut u8, 0, 64); }
        let htok = h.host_alloc(64)?;
        unsafe { std::ptr::write_bytes(htok.ptr as *mut u8, 0, 64); }
        Ok(BatchMeta { dev, pinned, hout, htok })
    }

    pub fn tok_ptr(&self) -> *mut c_void { p(self.dev.ptr, offset_of!(BatchMetaHost, tok)) }
    pub fn pos_of_ptr(&self) -> *mut c_void { p(self.dev.ptr, offset_of!(BatchMetaHost, pos_of)) }
    pub fn rng_pos_ptr(&self) -> *mut c_void { p(self.dev.ptr, offset_of!(BatchMetaHost, rng_pos)) }
    pub fn slot_of_ptr(&self) -> *mut c_void { p(self.dev.ptr, offset_of!(BatchMetaHost, slot_of)) }
    pub fn slot_ids_ptr(&self) -> *mut c_void { p(self.dev.ptr, offset_of!(BatchMetaHost, slot_ids)) }
    pub fn tok_off_ptr(&self) -> *mut c_void { p(self.dev.ptr, offset_of!(BatchMetaHost, tok_off)) }
    pub fn tok_cnt_ptr(&self) -> *mut c_void { p(self.dev.ptr, offset_of!(BatchMetaHost, tok_cnt)) }
    pub fn par_ptr(&self) -> *mut c_void { p(self.dev.ptr, offset_of!(BatchMetaHost, par)) }
    pub fn dpos_ptr(&self, step: usize) -> *mut c_void {
        p(self.dev.ptr, offset_of!(BatchMetaHost, dpos) + step * MAX_SLOTS * 4)
    }
    pub fn dtok_ptr(&self) -> *mut c_void { p(self.dev.ptr, offset_of!(BatchMetaHost, dtok)) }
    pub fn nacc_ptr(&self) -> *mut c_void { p(self.dev.ptr, offset_of!(BatchMetaHost, nacc)) }
    pub fn hout_ptr(&self) -> *mut c_void { self.hout.ptr }
    pub fn htok_ptr(&self) -> *mut c_void { self.htok.ptr }

    pub fn upload_async(&self, h: &Hip, host: &BatchMetaHost) -> Result<()> {
        let words = std::mem::size_of::<BatchMetaHost>() / 4;
        let src = host as *const BatchMetaHost as *const u32;
        let dst = self.pinned.ptr as *mut u32;
        unsafe {
            for i in 0..words {
                std::ptr::write_volatile(dst.add(i), *src.add(i));
            }
        }
        std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
        h.h2d_async(self.dev.ptr, self.pinned.ptr, std::mem::size_of::<BatchMetaHost>())
    }

    pub fn read_out(&self, b: usize) -> Vec<i32> {
        let p = self.hout.ptr as *const i32;
        (0..b).map(|i| unsafe { std::ptr::read_volatile(p.add(i)) }).collect()
    }

    pub fn read_toks(&self, nb: usize) -> Vec<i32> {
        let p = self.htok.ptr as *const i32;
        (0..nb).map(|i| unsafe { std::ptr::read_volatile(p.add(i)) }).collect()
    }

    pub fn read_spec_out(&self, ns: usize) -> (Vec<i32>, Vec<i32>) {
        let p = self.hout.ptr as *const i32;
        let nexts = (0..ns).map(|s| unsafe { std::ptr::read_volatile(p.add(s)) }).collect();
        let naccs = (0..ns).map(|s| unsafe { std::ptr::read_volatile(p.add(MAX_SLOTS + s)) }).collect();
        (nexts, naccs)
    }

    pub fn destroy(self, h: &Hip) -> Result<()> {
        h.sync()?;
        h.free(self.dev)
    }
}

impl<'g> Q4<'g> {
    #[allow(clippy::too_many_arguments)]
    fn batch_attn_ms(&self, h: &Hip, base: *mut c_void, ly: &Layer, nb: usize, pos_ptr: *mut c_void,
                     slot_ptr: *mut c_void, theta_scale: f32) -> Result<()> {
        let (b, vb) = (&self.b, self.vb());
        let pg = self.paged.as_ref().context("BatchDecoder requires paged KV pool")?;
        let u = nb as u32;
        let kvl = ly.kv_idx;
        let (kcl, vcl) = (p(b.kc.ptr, kvl * self.hp.n_head_kv * self.kv.hsk(self.kv_ctx)),
                          p(b.vc.ptr, kvl * self.hp.n_head_kv * self.kv.hsv(self.kv_ctx)));
        let va = vb.va.as_ref().context("BatchDecoder requires VAtt")?;
        let qscale = 1.0 / (self.hp.head_dim as f32).sqrt();
        if self.qsa {
            let raw_base = self.slot_idxr(0, kvl);
            let pool = p(b.idxp.ptr, kvl * self.kv_ctx / 4 * 256);
            let fuse = qsafuse_on() && !self.kv.vq4;
            if ly.idx.nrows != 640 || ly.idx.k != D { bail!("batch_attn_ms: indexer [2048 -> 640] expected"); }
            {
                let _o = prof::op(|| wop("idx_proj", &ly.idx).lt("qsa").tok(nb));
                let n = self.ks.gemvfb_raw(h, ly.idx.q.unwrap(), p(base, ly.idx.off), ly.idx.k, ly.idx.nrows, vb.mf.ptr, vb.iproj.ptr, nb, D, 640)?;
                self.launches.set(self.launches.get() + n);
            }
            if fuse {
                let _o = prof::op(|| Op::new("attn_prep").tok(nb));
                self.launches.set(self.launches.get() + 1);
                self.run(h, &pg.k.q4_attn_idx_prep_ms, (19, u, 1), 512, &mut Args::new()
                    .buf(&vb.proj).i32(ly.qkv.nrows as i32).ptr(p(base, ly.qn)).ptr(p(base, ly.kn)).ptr(kcl).ptr(vcl)
                    .ptr(pos_ptr).buf(&vb.q16).i64(fb(qscale)).i64(fb(self.eps)).i64(fb(theta_scale)).i32(self.hp.n_rot as i32)
                    .i64(self.kv.hsk(self.kv_ctx) as i64).i64(self.kv.hsv(self.kv_ctx) as i64).buf(&vb.iproj)
                    .ptr(p(base, ly.ikn)).ptr(p(base, ly.iqn)).ptr(raw_base).i64(self.idxr_slot_elems() as i64).ptr(pool)
                    .buf(&vb.qidx).i32(self.kv_ctx as i32).i32(self.kv.kq8 as i32).i32(self.kv.vq8 as i32)
                    .i32(self.kv.krot as i32).i32(self.kv.vrot as i32).buf(&pg.bt_dev).ptr(slot_ptr).i32(pg.max_pages as i32))?;
            } else {
                let _o = prof::op(|| Op::new("attn_prep").tok(nb));
                self.launches.set(self.launches.get() + 1);
                self.run(h, &pg.k.attn_prep_ms, (18, u, 1), 256, &mut Args::new()
                    .buf(&vb.proj).i32(ly.qkv.nrows as i32).ptr(p(base, ly.qn)).ptr(p(base, ly.kn)).ptr(kcl).ptr(vcl)
                    .ptr(pos_ptr).i32(self.kv_ctx as i32).buf(&vb.q16).i64(fb(qscale)).i64(fb(self.eps))
                    .i64(fb(theta_scale)).i32(self.hp.n_rot as i32).i64(self.kv.hsk(self.kv_ctx) as i64).i64(self.kv.hsv(self.kv_ctx) as i64)
                    .i32(self.kv.kq8 as i32).i32(self.kv.vq8 as i32).i32(self.kv.krot as i32).i32(self.kv.vrot as i32)
                    .buf(&pg.bt_dev).ptr(slot_ptr).i32(pg.max_pages as i32))?;
                let _o = prof::op(|| Op::new("idx_prep").lt("qsa").tok(nb));
                self.run(h, &pg.k.q4_idx_prep_ms, (u, 1, 1), 512, &mut Args::new()
                    .buf(&vb.iproj).ptr(p(base, ly.ikn)).ptr(p(base, ly.iqn)).ptr(raw_base).i64(self.idxr_slot_elems() as i64)
                    .ptr(pool).ptr(pos_ptr).ptr(slot_ptr).buf(&vb.qidx).i64(fb(self.eps))
                    .i64(fb(theta_scale)).i32(self.hp.n_rot as i32).buf(&pg.bt_dev).i32(pg.max_pages as i32))?;
            }
            let topk = self.hp.idx_top_k / self.hp.kpool;
            let score_gx = (q4spec::vscore_g() / u).max(96);
            {
                let _o = prof::op(|| Op::new("idx_score").lt("qsa").tok(nb));
                self.run(h, &pg.k.q4_idx_score_ms, (score_gx, u, 1), 256, &mut Args::new()
                    .ptr(pool).buf(&vb.qidx).ptr(pos_ptr).ptr(slot_ptr)
                    .buf(&va.scores).i32(va.lds as i32).i32(topk as i32).buf(&pg.bt_dev).i32(pg.max_pages as i32))?;
            }
            {
                let _o = prof::op(|| Op::new("idx_select").lt("qsa").tok(nb));
                self.run(h, &pg.k.q4_idx_select3_ms, (u, 1, 1), 1024, &mut Args::new()
                    .buf(&va.scores).i32(va.lds as i32).ptr(pos_ptr).ptr(slot_ptr)
                    .i32(topk as i32).buf(&va.sel).i32(q4spec::SELS as i32).buf(&pg.bt_dev).i32(pg.max_pages as i32))?;
            }
            let nsp = qsa_nsp();
            let selp = p(va.sel.ptr, 4);
            let per_key = (self.hp.n_head_kv * (self.kv.hsk(1) + self.kv.hsv(1))) as u64;
            let _o = prof::op(|| Op::new("attn").kv_sep(per_key, nb, crate::model::ATT_FPK, selp));
            self.launches.set(self.launches.get() + 1);
            self.pk.fdxs_sel(h, self.kv, vb.q16.ptr, kcl, vcl, self.kv.hsk(self.kv_ctx), self.kv.hsv(self.kv_ctx),
                             self.kv_ctx, nb, selp, q4spec::SELS, va.sel.ptr, q4spec::SELS, nsp, va.po.ptr, va.pml.ptr,
                             att_pf(base, &ly.wo, nsp))?;
            let _o = prof::op(|| Op::new("attn_merge").tok(nb));
            self.run(h, &self.pk.merge_bs, (16, u, 1), 256, &mut Args::new()
                .buf(&va.po).buf(&va.pml).i32(nsp as i32).ptr(selp).i32(q4spec::SELS as i32)
                .buf(&vb.proj).i32(ly.qkv.nrows as i32).buf(&vb.of).ptr(null()).buf(&vb.oq).buf(&vb.od)
                .i32(self.kv.vrot as i32))
        } else {
            let _o = prof::op(|| Op::new("attn_prep").tok(nb));
            self.launches.set(self.launches.get() + 1);
            self.run(h, &pg.k.attn_prep_ms, (18, u, 1), 256, &mut Args::new()
                .buf(&vb.proj).i32(ly.qkv.nrows as i32).ptr(p(base, ly.qn)).ptr(p(base, ly.kn)).ptr(kcl).ptr(vcl)
                .ptr(pos_ptr).i32(self.kv_ctx as i32).buf(&vb.q16).i64(fb(qscale)).i64(fb(self.eps))
                .i64(fb(theta_scale)).i32(self.hp.n_rot as i32).i64(self.kv.hsk(self.kv_ctx) as i64).i64(self.kv.hsv(self.kv_ctx) as i64)
                .i32(self.kv.kq8 as i32).i32(self.kv.vq8 as i32).i32(self.kv.krot as i32).i32(self.kv.vrot as i32)
                .buf(&pg.bt_dev).ptr(slot_ptr).i32(pg.max_pages as i32))?;
            let pf = att_pf(base, &ly.wo, self.nsplit);
            let per_key = (self.hp.n_head_kv * (self.kv.hsk(1) + self.kv.hsv(1))) as u64;
            let _o = prof::op(|| Op::new("attn").kv(per_key, nb, crate::model::ATT_FPK, pos_ptr));
            self.run(h, &pg.k.fdx_ms[self.kv.tag()], (u + pf.2, 2, self.nsplit as u32), 128, &mut Args::new()
                .buf(&vb.q16).ptr(kcl).ptr(vcl).i64(self.kv.hsk(self.kv_ctx) as i64).i64(self.kv.hsv(self.kv_ctx) as i64)
                .i32(self.kv_ctx as i32).i32(nb as i32).ptr(pos_ptr).ptr(slot_ptr).i32(pg.max_pages as i32)
                .i32(self.nsplit as i32).buf(&va.po).buf(&va.pml).ptr(pf.0).i64(pf.1).buf(&pg.bt_dev))?;
            let _o = prof::op(|| Op::new("attn_merge").tok(nb));
            self.run(h, &self.pk.merge_bs, (16, u, 1), 256, &mut Args::new()
                .buf(&va.po).buf(&va.pml).i32(self.nsplit as i32).ptr(pos_ptr).i32(1)
                .buf(&vb.proj).i32(ly.qkv.nrows as i32).buf(&vb.of).ptr(null()).buf(&vb.oq).buf(&vb.od)
                .i32(self.kv.vrot as i32))
        }
    }

    pub(crate) fn batch_step_part(&self, h: &Hip, meta: &BatchMeta, nb: usize, part: u32, sampled: bool) -> Result<()> {
        self.batch_verify_part(h, meta, nb, nb, part, sampled, false, false)
    }

    /// Batched multi-slot forward + verify / decode tail (`ns` active slots, `nb` total tokens).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn batch_verify_part(&self, h: &Hip, meta: &BatchMeta, ns: usize, nb: usize, part: u32, sampled: bool,
                                    spec_mode: bool, ingest_mtp: bool) -> Result<()> {
        let (b, vb) = (&self.b, self.vb());
        let pg = self.paged.as_ref().context("BatchDecoder requires paged KV pool")?;
        if ns == 0 || ns > self.max_slots || nb == 0 || nb > q4spec::BMAX {
            bail!("batch_verify_part: ns={ns} nb={nb} invalid (max_slots={} BMAX={})", self.max_slots, q4spec::BMAX);
        }
        let nl = self.hp.n_layer();
        let u = nb as u32;
        let split = if self.ple.is_some() {
            self.run_layers.iter().position(|&l| l >= self.ple_layer).unwrap_or(self.run_layers.len())
        } else {
            self.run_layers.len()
        };
        let _ph = prof::phase("decode");
        if part != 2 {
            prof::seg(h, if part == 0 { "batch step" } else { "batch step A" });
            let eb = self.block(h, nl + 1)?;
            let _o = prof::op(|| Op::new("embed").tok(nb));
            self.run(h, &pg.k.q4_embed_ms, (u, 1, 1), 64, &mut Args::new()
                .ptr(p(eb, self.embd.off)).ptr(meta.tok_ptr()).buf(&vb.r).i32(self.hp.n_vocab as i32).buf(&b.err))?;
        } else {
            prof::seg(h, "batch step B");
        }
        let _nt = crate::model::NtOn::new(&self.ks.nt);
        let _nr = q4_ic().then(|| crate::model::NtRole::new(&self.ks.ntrole, "w"));
        let theta_scale = (self.hp.rope_base as f32).powf(-2.0 / self.hp.n_rot as f32);
        let range = match part {
            1 => 0..split,
            2 => split..self.run_layers.len(),
            _ => 0..self.run_layers.len(),
        };
        for ri in range {
            let il = self.run_layers[ri];
            let ly = &self.layers[il];
            let base = self.block(h, il)?;
            let _l = prof::layer(il as i32, if ly.attn { "attn" } else { "gdn" });
            let na = if ri > 0 { 9 } else { 0 };
            if let Some(pl) = &ly.ple {
                self.mixer_v(h, base, &ly.mix_a, nb, vb.li_a.ptr, vb.r.ptr, na, vb.y.ptr, vb.ysh.ptr, 8 * D, vb.wts.ptr, vb.li_f.ptr, true, None)?;
                let _o = prof::op(|| Op::new("ple_deq").lt("ple").tok(nb));
                self.run(h, &pg.k.q4_ple_deq_ms, (u, 1, 1), 64, &mut Args::new().buf(&vb.hrows).buf(&vb.pe))?;
                let _o = prof::op(|| wop("ple_kv", &pl.kv).lt("ple").tok(nb));
                let qt = pl.kv.q.context("ple_kv QType missing")?;
                let n = self.ks.gemvfb_raw(h, qt, p(base, pl.kv.off), pl.kv.k, pl.kv.nrows, vb.pe.ptr, vb.pkv.ptr, nb, D, HD + D)?;
                self.launches.set(self.launches.get() + n);
                let _o = prof::op(|| Op::new("ple_block").lt("ple").tok(nb));
                self.run(h, &pg.k.q4_ple_block_ms, (HC as u32, u, 1), 256, &mut Args::new()
                    .buf(&vb.r).buf(&vb.pkv).ptr(p(base, pl.nk)).ptr(p(base, pl.nq)).ptr(p(base, pl.nc)).ptr(p(base, pl.cw))
                    .buf(&b.pring).ptr(meta.pos_of_ptr()).ptr(meta.slot_of_ptr()).i64(fb(self.eps)))?;
                self.mixer_v(h, base, &ly.mix_a, nb, vb.li_a.ptr, vb.r.ptr, 0, null(), null(), 0, null(), null(), false, None)?;
            } else {
                self.mixer_v(h, base, &ly.mix_a, nb, vb.li_a.ptr, vb.r.ptr, na, vb.y.ptr, vb.ysh.ptr, 8 * D, vb.wts.ptr, vb.li_f.ptr, false, None)?;
            }
            if ly.attn {
                let _o = prof::op(|| wop("attn_qkv", &ly.qkv).tok(nb));
                self.gemvb(h, base, &ly.qkv, vb.mq.ptr, vb.md.ptr, vb.proj.ptr, nb, D)?;
                self.batch_attn_ms(h, base, ly, nb, meta.pos_of_ptr(), meta.slot_of_ptr(), theta_scale)?;
                let _o = prof::op(|| wop("attn_out", &ly.wo).tok(nb));
                self.gemvb(h, base, &ly.wo, vb.oq.ptr, vb.od.ptr, vb.ya.ptr, nb, ly.wo.k)?;
            } else {
                let _o = prof::op(|| {
                    let o = wop("gdn_qkvz", &ly.qkvz).tok(nb);
                    o.bytes(o.bytes + wbytes(&ly.ab)).flops(o.flops + 2.0 * (ly.ab.nrows * ly.ab.k) as f64)
                });
                self.gemvb(h, base, &ly.qkvz, vb.mq.ptr, vb.md.ptr, vb.proj.ptr, nb, D)?;
                if ly.ab.q != Some(QType::Q8_0) || ly.ab.k != D || ly.ab.nrows != 64 {
                    bail!("batch_step: ssm_beta_alpha Q8_0 [2048 -> 64] expected");
                }
                let gi = ly.gdn_idx;
                let _o = prof::op(|| Op::new("gdn").bytes(GDN_STATE_BYTES * nb as u64).tok(nb));
                let sav_ptr = if spec_mode { p(vb.sav.ptr, gi * sz(q4spec::BMAX * q4spec::SAV)) } else { null() };
                self.run(h, &pg.k.gdn_bw_q4_abv_ms, (32, ns as u32, 1), 1024, &mut Args::new()
                    .buf(&vb.proj).ptr(p(base, ly.ab.off)).buf(&vb.mq).buf(&vb.md)
                    .ptr(p(base, ly.convw)).ptr(p(base, ly.dt)).ptr(p(base, ly.ssm_a)).ptr(p(base, ly.ssm_norm))
                    .ptr(p(b.conv.ptr, gi * sz(RING * 8192))).i64(self.conv_slot_floats() as i64)
                    .ptr(p(b.state.ptr, gi * sz(self.gstride))).i64(self.state_slot_floats() as i64).i64(GSTATE as i64)
                    .ptr(meta.slot_ids_ptr()).ptr(meta.tok_off_ptr()).ptr(meta.tok_cnt_ptr())
                    .ptr(meta.pos_of_ptr()).ptr(meta.par_ptr()).ptr(null()).buf(&vb.oq).buf(&vb.od)
                    .ptr(sav_ptr).i64(fb(self.eps)).i32(if spec_mode { 0 } else { 1 }))?;
                let _o = prof::op(|| wop("gdn_out", &ly.ssm_out).tok(nb));
                self.gemvb(h, base, &ly.ssm_out, vb.oq.ptr, vb.od.ptr, vb.ya.ptr, nb, ly.ssm_out.k)?;
            }
            let routed = self.mixer_v(h, base, &ly.mix_f, nb, vb.li_f.ptr, vb.r.ptr, 1, vb.ya.ptr, null(), D, null(), vb.li_a.ptr, false, Some(ly))?;
            self.moe_v(h, base, ly, nb, routed)?;
        }
        if part == 1 { return Ok(()); }
        let hb = self.block(h, nl)?;
        let pend = !self.run_layers.is_empty();
        self.mixer_v(h, hb, &self.head_mix, nb, vb.li_a.ptr, vb.r.ptr, if pend { 9 } else { 0 }, vb.y.ptr, vb.ysh.ptr, 8 * D, vb.wts.ptr, vb.li_f.ptr, false, None)?;
        let _o = prof::op(|| wop("lm_head", &self.head).lt("head").tok(nb));
        let _nr = crate::model::NtRole::new(&self.ks.ntrole, "head");
        self.gemvb(h, hb, &self.head, vb.mq.ptr, vb.md.ptr, vb.logits.ptr, nb, D)?;
        drop(_nr);
        if sampled {
            let sm = &self.smp;
            let _o = prof::op(|| Op::new("sample").lt("head").tok(nb));
            self.run(h, &pg.k.sample_b_ms, (sm.g, u, 1), 1024, &mut Args::new()
                .buf(&vb.logits).i32(self.vocab() as i32).buf(&sm.sp)
                .buf(&sm.hist).i64(self.hist_slot_i32s() as i64).i32(sm.hmask as i32)
                .ptr(meta.tok_ptr()).ptr(meta.rng_pos_ptr()).ptr(meta.slot_of_ptr())
                .buf(&vb.st).buf(&sm.pcnt).buf(&sm.gpart).buf(&sm.gcnt))?;
            if !spec_mode {
                self.run(h, &pg.k.q4_hist_push_ms, (1, 1, 1), 32, &mut Args::new()
                    .ptr(meta.tok_ptr()).ptr(meta.slot_of_ptr()).i32(nb as i32)
                    .buf(&sm.hist).i64(self.hist_slot_i32s() as i64).i32(sm.hmask as i32))?;
            }
        } else {
            let _o = prof::op(|| Op::new("argmax").lt("head").tok(nb));
            if q4spec::argmax_mb_on() {
                self.run(h, &vb.k.argmax_rows_mb, (64, u, 1), 256, &mut Args::new()
                    .buf(&vb.logits).i32(self.vocab() as i32).buf(&vb.st).buf(&vb.apart).buf(&vb.acnt))?;
            } else {
                self.run(h, &vb.k.argmax_rows, (u, 1, 1), 1024, &mut Args::new()
                    .buf(&vb.logits).i32(self.vocab() as i32).buf(&vb.st))?;
            }
        }
        if spec_mode {
            return self.batch_spec_tail_ms(h, meta, ns, nb, sampled);
        }
        if ingest_mtp && self.mtp.is_some() {
            self.batch_mtp_ingest_ms(h, meta, nb)?;
            self.run(h, &pg.k.q4_update_pend_ms, (ns as u32, 1, 1), 256, &mut Args::new()
                .buf(&vb.r).ptr(meta.slot_ids_ptr()).ptr(meta.tok_off_ptr()).ptr(null())
                .i32(ns as i32).buf(&vb.pend))?;
        }
        self.run(h, &vb.k.copy_n, (1, 1, 1), 32, &mut Args::new().buf(&vb.st).ptr(meta.hout_ptr()).i32(nb as i32))
    }

    fn batch_spec_tail_ms(&self, h: &Hip, meta: &BatchMeta, ns: usize, nb: usize, sampled: bool) -> Result<()> {
        let (b, vb, sm) = (&self.b, self.vb(), &self.smp);
        let pg = self.paged.as_ref().context("BatchSpec requires paged KV pool")?;
        self.run(h, &pg.k.spec_accept_ms, (1, 1, 1), 32, &mut Args::new()
            .ptr(meta.tok_ptr()).buf(&vb.st).ptr(meta.tok_off_ptr()).ptr(meta.tok_cnt_ptr())
            .i32(ns as i32).ptr(meta.nacc_ptr()).ptr(meta.dtok_ptr()))?;
        if sampled {
            self.run(h, &pg.k.q4_hist_push_acc_ms, (1, 1, 1), 32, &mut Args::new()
                .ptr(meta.tok_ptr()).ptr(meta.slot_ids_ptr()).ptr(meta.tok_off_ptr()).ptr(meta.nacc_ptr())
                .i32(ns as i32).buf(&sm.hist).i64(self.hist_slot_i32s() as i64).i32(sm.hmask as i32))?;
        }
        self.batch_mtp_ingest_ms(h, meta, nb)?;
        if self.n_gdn > 0 {
            self.run(h, &pg.k.gdn_replay_ms, (32, self.n_gdn as u32, ns as u32), 256, &mut Args::new()
                .buf(&b.state).i64(self.state_slot_floats() as i64).i64(self.gstride as i64).i64(GSTATE as i64)
                .ptr(meta.slot_ids_ptr()).ptr(meta.tok_off_ptr()).ptr(meta.tok_cnt_ptr())
                .ptr(meta.par_ptr()).ptr(meta.nacc_ptr()).buf(&vb.sav).i64((q4spec::BMAX * q4spec::SAV) as i64))?;
        }
        self.run(h, &pg.k.q4_update_pend_ms, (ns as u32, 1, 1), 256, &mut Args::new()
            .buf(&vb.r).ptr(meta.slot_ids_ptr()).ptr(meta.tok_off_ptr()).ptr(meta.nacc_ptr())
            .i32(ns as i32).buf(&vb.pend))?;
        self.run(h, &vb.k.copy_n, (1, 1, 1), 32, &mut Args::new().ptr(meta.dtok_ptr()).ptr(meta.hout_ptr()).i32((2 * MAX_SLOTS) as i32))
    }

    pub(crate) fn batch_mtp_draft_step_ms(&self, h: &Hip, meta: &BatchMeta, ns: usize, step: usize,
                                          dh: Option<&q4spec::DHead>) -> Result<()> {
        let (b, vb, mw) = (&self.b, self.vb(), self.mtp.as_ref().context("BatchSpec requires MTP weights")?);
        let pg = self.paged.as_ref().context("BatchSpec requires paged KV pool")?;
        let nl = self.hp.n_layer();
        let ly = &self.layers[nl];
        let eb = self.block(h, nl + 1)?;
        let mb = self.block(h, nl + 2)?;
        let hb = self.block(h, nl)?;
        let theta_scale = (self.hp.rope_base as f32).powf(-2.0 / self.hp.n_rot as f32);
        let _nm = (!q4spec::mtp_nt()).then(|| crate::model::NtRole::new(&self.ks.ntrole, "head"));
        let _o = prof::op(|| Op::new("mtp_in").tok(ns));
        self.run(h, &pg.k.q4_mtp_in_draft_ms, (ns as u32, 2 * HC as u32, 1), 256, &mut Args::new()
            .ptr(p(eb, self.embd.off)).ptr(meta.tok_ptr()).ptr(meta.tok_off_ptr()).ptr(meta.dtok_ptr())
            .ptr(meta.slot_ids_ptr()).buf(&vb.pend).buf(&vb.mrv)
            .ptr(p(mb, mw.enorm)).ptr(p(mb, mw.hnorm)).i64(fb(self.eps)).buf(&vb.cq).buf(&vb.cd)
            .i32(if step == 0 { 0 } else { 1 }).i32(self.hp.n_vocab as i32).buf(&b.err))?;
        let _o = prof::op(|| wop("mtp_eh", &mw.eh).tok(HC * ns));
        self.gemvb(h, mb, &mw.eh, vb.cq.ptr, vb.cd.ptr, vb.mrv.ptr, HC * ns, 2 * D)?;
        self.mixer_v(h, mb, &ly.mix_a, ns, vb.li_a.ptr, vb.mrv.ptr, 0, null(), null(), 0, null(), null(), false, None)?;
        let _o = prof::op(|| wop("attn_qkv", &ly.qkv).tok(ns));
        self.gemvb(h, mb, &ly.qkv, vb.mq.ptr, vb.md.ptr, vb.proj.ptr, ns, D)?;
        self.batch_attn_ms(h, mb, ly, ns, meta.dpos_ptr(step), meta.slot_ids_ptr(), theta_scale)?;
        let _o = prof::op(|| wop("attn_out", &ly.wo).tok(ns));
        self.gemvb(h, mb, &ly.wo, vb.oq.ptr, vb.od.ptr, vb.ya.ptr, ns, ly.wo.k)?;
        let routed = self.mixer_v(h, mb, &ly.mix_f, ns, vb.li_f.ptr, vb.mrv.ptr, 1, vb.ya.ptr, null(), D, null(), vb.li_a.ptr, false, Some(ly))?;
        self.moe_v(h, mb, ly, ns, routed)?;
        self.mixer_v(h, mb, &mw.head_mix, ns, vb.li_a.ptr, vb.mrv.ptr, 9, vb.y.ptr, vb.ysh.ptr, 8 * D, vb.wts.ptr, vb.li_f.ptr, false, None)?;
        let (base, head, map) = match dh.filter(|d| step >= d.full_steps) {
            Some(d) => (d.w.as_ref().map(|w| w.ptr).unwrap_or(hb), &d.mat, d.map.as_ref().map(|m| m.ptr).unwrap_or(null())),
            None => (hb, &self.head, null()),
        };
        let _o = prof::op(|| wop("lm_head", head).lt("head").tok(ns));
        let _nr = crate::model::NtRole::new(&self.ks.ntrole, "head");
        self.gemvb(h, base, head, vb.mq.ptr, vb.md.ptr, vb.logits.ptr, ns, D)?;
        drop(_nr);
        let g = head.nrows.div_ceil(1024).clamp(1, 64) as u32;
        self.run(h, &pg.k.q4_argmax_rows_map_ms, (g, ns as u32, 1), 256, &mut Args::new()
            .buf(&vb.logits).i32(head.nrows as i32).ptr(map).ptr(meta.tok_off_ptr()).i32((step + 1) as i32)
            .ptr(meta.tok_ptr()).ptr(meta.dtok_ptr()).buf(&vb.apart).buf(&vb.acnt))
    }

    pub(crate) fn batch_mtp_ingest_ms(&self, h: &Hip, meta: &BatchMeta, nb: usize) -> Result<()> {
        let (b, vb, mw) = (&self.b, self.vb(), self.mtp.as_ref().context("BatchSpec requires MTP weights")?);
        let pg = self.paged.as_ref().context("BatchSpec requires paged KV pool")?;
        let nl = self.hp.n_layer();
        let ly = &self.layers[nl];
        let eb = self.block(h, nl + 1)?;
        let mb = self.block(h, nl + 2)?;
        let u = nb as u32;
        let _ph = prof::phase("ingest");
        let _nm = (!q4spec::mtp_nt()).then(|| crate::model::NtRole::new(&self.ks.ntrole, "head"));
        let _o = prof::op(|| Op::new("mtp_in").tok(nb));
        self.run(h, &pg.k.q4_mtp_in_ingest_ms, (u, 2 * HC as u32, 1), 256, &mut Args::new()
            .ptr(p(eb, self.embd.off)).ptr(meta.tok_ptr()).ptr(meta.slot_of_ptr()).buf(&vb.pend).buf(&vb.r)
            .ptr(p(mb, mw.enorm)).ptr(p(mb, mw.hnorm)).i64(fb(self.eps)).buf(&vb.cq).buf(&vb.cd)
            .i32(self.hp.n_vocab as i32).buf(&b.err))?;
        self.gemvb(h, mb, &mw.eh, vb.cq.ptr, vb.cd.ptr, vb.mrv.ptr, HC * nb, 2 * D)?;
        self.mixer_v(h, mb, &ly.mix_a, nb, vb.li_a.ptr, vb.mrv.ptr, 0, null(), null(), 0, null(), null(), false, None)?;
        let kvl = ly.kv_idx;
        let (kcl, vcl) = (p(b.kc.ptr, kvl * self.hp.n_head_kv * self.kv.hsk(self.kv_ctx)),
                          p(b.vc.ptr, kvl * self.hp.n_head_kv * self.kv.hsv(self.kv_ctx)));
        let theta_scale = (self.hp.rope_base as f32).powf(-2.0 / self.hp.n_rot as f32);
        let qscale = 1.0 / (self.hp.head_dim as f32).sqrt();
        let (hd, nh, nkv) = (self.hp.head_dim, self.hp.n_head, self.hp.n_head_kv);
        let (q0, nkvr) = (nh * 2 * hd, 2 * nkv * hd);
        let trimmed = ly.qkv.q.is_some_and(|qt| {
            let (be, _) = qt.block();
            hd == 256 && nh == 16 && nkv == 2 && q0 + nkvr == ly.qkv.nrows && ly.qkv.k % be == 0
                && (!self.qsa || (ly.idx.nrows == 640 && ly.idx.k == D && ly.idx.q.is_some()))
        });
        if trimmed {
            let qt = ly.qkv.q.unwrap();
            let (be, bb) = qt.block();
            let kv = Mat { off: ly.qkv.off + q0 * (ly.qkv.k / be * bb), nrows: nkvr, ..ly.qkv };
            let _o = prof::op(|| wop("attn_qkv", &kv).tok(nb));
            let n = self.ks.gemvb_raw(h, qt, p(mb, kv.off), kv.k, kv.nrows, vb.mq.ptr, vb.md.ptr, p(vb.proj.ptr, sz(q0)), nb, D, ly.qkv.nrows)?;
            self.launches.set(self.launches.get() + n);
            if !self.qsa {
                self.launches.set(self.launches.get() + 1);
                return self.run(h, &pg.k.attn_prep_ms, (18, u, 1), 256, &mut Args::new()
                    .buf(&vb.proj).i32(ly.qkv.nrows as i32).ptr(p(mb, ly.qn)).ptr(p(mb, ly.kn)).ptr(kcl).ptr(vcl)
                    .ptr(meta.pos_of_ptr()).i32(self.kv_ctx as i32).buf(&vb.q16).i64(fb(qscale)).i64(fb(self.eps))
                    .i64(fb(theta_scale)).i32(self.hp.n_rot as i32).i64(self.kv.hsk(self.kv_ctx) as i64).i64(self.kv.hsv(self.kv_ctx) as i64)
                    .i32(self.kv.kq8 as i32).i32(self.kv.vq8 as i32).i32(self.kv.krot as i32).i32(self.kv.vrot as i32)
                    .buf(&pg.bt_dev).ptr(meta.slot_of_ptr()).i32(pg.max_pages as i32));
            }
            let idx = Mat { nrows: q4spec::IDX_KR, ..ly.idx };
            {
                let _o = prof::op(|| wop("idx_proj", &idx).lt("qsa").tok(nb));
                let n = self.ks.gemvfb_raw(h, idx.q.unwrap(), p(mb, idx.off), idx.k, idx.nrows, vb.mf.ptr, vb.iproj.ptr, nb, D, 640)?;
                self.launches.set(self.launches.get() + n);
            }
            let raw_base = self.slot_idxr(0, kvl);
            let pool = p(b.idxp.ptr, kvl * self.kv_ctx / 4 * 256);
            if qsafuse_on() && !self.kv.vq4 {
                self.launches.set(self.launches.get() + 1);
                return self.run(h, &pg.k.q4_ingest_kv_idx_prep_ms, (3, u, 1), 512, &mut Args::new()
                    .buf(&vb.proj).i32(ly.qkv.nrows as i32).ptr(p(mb, ly.qn)).ptr(p(mb, ly.kn)).ptr(kcl).ptr(vcl)
                    .ptr(meta.pos_of_ptr()).buf(&vb.q16).i64(fb(qscale)).i64(fb(self.eps)).i64(fb(theta_scale)).i32(self.hp.n_rot as i32)
                    .i64(self.kv.hsk(self.kv_ctx) as i64).i64(self.kv.hsv(self.kv_ctx) as i64).buf(&vb.iproj)
                    .ptr(p(mb, ly.ikn)).ptr(p(mb, ly.iqn)).ptr(raw_base).i64(self.idxr_slot_elems() as i64).ptr(pool)
                    .buf(&vb.qidx).i32(self.kv_ctx as i32).i32(self.kv.kq8 as i32).i32(self.kv.vq8 as i32)
                    .i32(self.kv.krot as i32).i32(self.kv.vrot as i32).buf(&pg.bt_dev).ptr(meta.slot_of_ptr()).i32(pg.max_pages as i32));
            }
            self.launches.set(self.launches.get() + 1);
            self.run(h, &pg.k.attn_prep_ms, (18, u, 1), 256, &mut Args::new()
                .buf(&vb.proj).i32(ly.qkv.nrows as i32).ptr(p(mb, ly.qn)).ptr(p(mb, ly.kn)).ptr(kcl).ptr(vcl)
                .ptr(meta.pos_of_ptr()).i32(self.kv_ctx as i32).buf(&vb.q16).i64(fb(qscale)).i64(fb(self.eps))
                .i64(fb(theta_scale)).i32(self.hp.n_rot as i32).i64(self.kv.hsk(self.kv_ctx) as i64).i64(self.kv.hsv(self.kv_ctx) as i64)
                .i32(self.kv.kq8 as i32).i32(self.kv.vq8 as i32).i32(self.kv.krot as i32).i32(self.kv.vrot as i32)
                .buf(&pg.bt_dev).ptr(meta.slot_of_ptr()).i32(pg.max_pages as i32))?;
            self.run(h, &pg.k.q4_idx_prep_ms, (u, 1, 1), 512, &mut Args::new()
                .buf(&vb.iproj).ptr(p(mb, ly.ikn)).ptr(p(mb, ly.iqn)).ptr(raw_base).i64(self.idxr_slot_elems() as i64)
                .ptr(pool).ptr(meta.pos_of_ptr()).ptr(meta.slot_of_ptr()).buf(&vb.qidx).i64(fb(self.eps))
                .i64(fb(theta_scale)).i32(self.hp.n_rot as i32).buf(&pg.bt_dev).i32(pg.max_pages as i32))
        } else {
            self.gemvb(h, mb, &ly.qkv, vb.mq.ptr, vb.md.ptr, vb.proj.ptr, nb, D)?;
            self.launches.set(self.launches.get() + 1);
            if self.qsa {
                let n = self.ks.gemvfb_raw(h, ly.idx.q.unwrap(), p(mb, ly.idx.off), ly.idx.k, ly.idx.nrows, vb.mf.ptr, vb.iproj.ptr, nb, D, 640)?;
                self.launches.set(self.launches.get() + n);
                let raw_base = self.slot_idxr(0, kvl);
                let pool = p(b.idxp.ptr, kvl * self.kv_ctx / 4 * 256);
                self.run(h, &pg.k.q4_attn_idx_prep_ms, (19, u, 1), 512, &mut Args::new()
                    .buf(&vb.proj).i32(ly.qkv.nrows as i32).ptr(p(mb, ly.qn)).ptr(p(mb, ly.kn)).ptr(kcl).ptr(vcl)
                    .ptr(meta.pos_of_ptr()).buf(&vb.q16).i64(fb(qscale)).i64(fb(self.eps)).i64(fb(theta_scale)).i32(self.hp.n_rot as i32)
                    .i64(self.kv.hsk(self.kv_ctx) as i64).i64(self.kv.hsv(self.kv_ctx) as i64).buf(&vb.iproj)
                    .ptr(p(mb, ly.ikn)).ptr(p(mb, ly.iqn)).ptr(raw_base).i64(self.idxr_slot_elems() as i64).ptr(pool)
                    .buf(&vb.qidx).i32(self.kv_ctx as i32).i32(self.kv.kq8 as i32).i32(self.kv.vq8 as i32)
                    .i32(self.kv.krot as i32).i32(self.kv.vrot as i32).buf(&pg.bt_dev).ptr(meta.slot_of_ptr()).i32(pg.max_pages as i32))
            } else {
                self.run(h, &pg.k.attn_prep_ms, (18, u, 1), 256, &mut Args::new()
                    .buf(&vb.proj).i32(ly.qkv.nrows as i32).ptr(p(mb, ly.qn)).ptr(p(mb, ly.kn)).ptr(kcl).ptr(vcl)
                    .ptr(meta.pos_of_ptr()).i32(self.kv_ctx as i32).buf(&vb.q16).i64(fb(qscale)).i64(fb(self.eps))
                    .i64(fb(theta_scale)).i32(self.hp.n_rot as i32).i64(self.kv.hsk(self.kv_ctx) as i64).i64(self.kv.hsv(self.kv_ctx) as i64)
                    .i32(self.kv.kq8 as i32).i32(self.kv.vq8 as i32).i32(self.kv.krot as i32).i32(self.kv.vrot as i32)
                    .buf(&pg.bt_dev).ptr(meta.slot_of_ptr()).i32(pg.max_pages as i32))
            }
        }
    }
}

/// Multi-slot decode driver with pre-captured `(B, sampled, ingest_mtp)` `hipGraph`s and concurrent PLE gather overlap.
pub struct BatchDecoder {
    meta: BatchMeta,
    ga: HashMap<usize, Graph>,
    gb: HashMap<(usize, bool, bool), Graph>,
    graphs: bool,
}

impl BatchDecoder {
    pub fn new(m: &Q4, h: &Hip, graphs: bool) -> Result<Self> {
        if m.paged.is_none() { bail!("BatchDecoder requires paged KV pool"); }
        if m.vb.is_none() { bail!("BatchDecoder requires VBufs allocation"); }
        Ok(BatchDecoder {
            meta: BatchMeta::new(h)?,
            ga: HashMap::new(),
            gb: HashMap::new(),
            graphs: graphs && !m.stream,
        })
    }

    fn ensure(&mut self, m: &Q4, h: &Hip, nb: usize, sampled: bool, ingest_mtp: bool) -> Result<()> {
        if !self.graphs { return Ok(()); }
        let cap = |part: u32| -> Result<Graph> {
            h.begin_capture()?;
            let r = m.batch_verify_part(h, &self.meta, nb, nb, part, sampled, false, ingest_mtp);
            let g = h.end_capture()?;
            if let Err(e) = r { let _ = h.graph_destroy(g); return Err(e); }
            Ok(g)
        };
        if m.ple_on() {
            if !self.ga.contains_key(&nb) { self.ga.insert(nb, cap(1)?); }
            if !self.gb.contains_key(&(nb, sampled, ingest_mtp)) { self.gb.insert((nb, sampled, ingest_mtp), cap(2)?); }
        } else if !self.gb.contains_key(&(nb, sampled, ingest_mtp)) {
            self.gb.insert((nb, sampled, ingest_mtp), cap(0)?);
        }
        Ok(())
    }

    /// Pre-capture `hipGraph`s for `B = 1..=m.max_slots` across greedy/sampled and optional MTP ingest modes.
    pub fn warmup(&mut self, m: &Q4, h: &Hip) -> Result<usize> {
        if !self.graphs { return Ok(0); }
        let mut n = 0usize;
        let ingests: &[bool] = if m.has_mtp() && batch_mtp_on() { &[false, true] } else { &[false] };
        for nb in 1..=m.max_slots {
            for &sampled in &[false, true] {
                for &ingest_mtp in ingests {
                    let had_a = self.ga.contains_key(&nb);
                    let had_b = self.gb.contains_key(&(nb, sampled, ingest_mtp));
                    self.ensure(m, h, nb, sampled, ingest_mtp)?;
                    if m.ple_on() && !had_a && self.ga.contains_key(&nb) { n += 1; }
                    if !had_b && self.gb.contains_key(&(nb, sampled, ingest_mtp)) { n += 1; }
                }
            }
        }
        Ok(n)
    }

    /// Execute one batched decode step for all active slot requests without MTP ingest.
    pub fn step(&mut self, m: &Q4, h: &Hip, reqs: &[BatchSlotReq]) -> Result<Vec<i32>> {
        self.step_opt(m, h, reqs, false)
    }

    /// Execute one batched decode step with optional MTP KV/pend ingest for multi-slot transition into `BatchSpec`.
    pub fn step_opt(&mut self, m: &Q4, h: &Hip, reqs: &[BatchSlotReq], ingest_mtp: bool) -> Result<Vec<i32>> {
        let nb = reqs.len();
        let bm = BatchMetaHost::from_plain(reqs, m.max_slots, m.ctx, m.vocab())?;
        if m.ple_on() && reqs.iter().any(|r| r.seq.is_empty()) {
            bail!("BatchDecoder: non-empty seq required when PLE is enabled");
        }
        for r in reqs {
            m.ensure_pages(h, r.slot, r.pos + 1)?;
        }
        let sampled = reqs.iter().any(|r| r.sampled);
        let ingest = ingest_mtp && m.has_mtp();
        self.ensure(m, h, nb, sampled, ingest)?;
        self.meta.upload_async(h, &bm)?;
        if !m.ple_on() {
            match self.gb.get(&(nb, sampled, ingest)) {
                Some(g) => h.graph_launch(g)?,
                None => m.batch_verify_part(h, &self.meta, nb, nb, 0, sampled, false, ingest)?,
            }
        } else {
            match self.ga.get(&nb) {
                Some(g) => h.graph_launch(g)?,
                None => m.batch_verify_part(h, &self.meta, nb, nb, 1, false, false, false)?,
            }
            let seqs: Vec<&[i32]> = reqs.iter().map(|r| r.seq).collect();
            let dst = unsafe { std::slice::from_raw_parts_mut(m.vb().hrows.ptr as *mut u8, nb * 16 * PLE_ROW) };
            m.ple.as_ref().unwrap().gather_batch(&m.hp, &seqs, dst)?;
            match self.gb.get(&(nb, sampled, ingest)) {
                Some(g) => h.graph_launch(g)?,
                None => m.batch_verify_part(h, &self.meta, nb, nb, 2, sampled, false, ingest)?,
            }
        }
        h.stream_sync()?;
        Ok(self.meta.read_out(nb))
    }

    pub fn destroy(self, h: &Hip) -> Result<()> {
        h.sync()?;
        for (_, g) in self.ga { h.graph_destroy(g)?; }
        for (_, g) in self.gb { h.graph_destroy(g)?; }
        self.meta.destroy(h)
    }
}

/// Batched speculative decode driver (`S = 1..=4`, `B <= 8`, zero VRAM overhead).
pub struct BatchSpec {
    meta: BatchMeta,
    ev: Event,
    gd: HashMap<(usize, usize), Graph>,
    gva: HashMap<(usize, usize), Graph>,
    gvb: HashMap<(usize, usize, bool), Graph>,
    graphs: bool,
    slot_par: [i32; MAX_SLOTS],
    last_tok_off: [usize; MAX_SLOTS],
    last_nd: [usize; MAX_SLOTS],
}

impl BatchSpec {
    pub fn new(m: &Q4, h: &Hip, graphs: bool) -> Result<Self> {
        if m.paged.is_none() { bail!("BatchSpec requires paged KV pool"); }
        if !m.has_mtp() { bail!("BatchSpec requires MTP weights"); }
        if m.vb.is_none() { bail!("BatchSpec requires VBufs allocation"); }
        Ok(BatchSpec {
            meta: BatchMeta::new(h)?,
            ev: h.event()?,
            gd: HashMap::new(),
            gva: HashMap::new(),
            gvb: HashMap::new(),
            graphs: graphs && !m.stream,
            slot_par: [0; MAX_SLOTS],
            last_tok_off: [0; MAX_SLOTS],
            last_nd: [0; MAX_SLOTS],
        })
    }

    pub fn sync_slot_bank0(&mut self, m: &Q4, h: &Hip, slot: usize) -> Result<()> {
        if slot < MAX_SLOTS && self.slot_par[slot] != 0 {
            m.sync_slot_gdn_bank0(h, slot)?;
            self.slot_par[slot] = 0;
        }
        Ok(())
    }

    pub fn reset_slot_par(&mut self, slot: usize) {
        if slot < MAX_SLOTS {
            self.slot_par[slot] = 0;
        }
    }

    fn draft_part(m: &Q4, h: &Hip, meta: &BatchMeta, ns: usize, nd: usize, dh: Option<&q4spec::DHead>) -> Result<()> {
        let nb = ns * (1 + nd);
        let _nt = crate::model::NtOn::new(&m.ks.nt);
        let _nr = q4_ic().then(|| crate::model::NtRole::new(&m.ks.ntrole, "w"));
        for step in 0..nd {
            m.batch_mtp_draft_step_ms(h, meta, ns, step, dh)?;
        }
        m.run(h, &m.vb().k.copy_n, (1, 1, 1), 32, &mut Args::new()
            .ptr(meta.tok_ptr()).ptr(meta.htok_ptr()).i32(nb as i32))
    }

    fn ensure(&mut self, m: &Q4, h: &Hip, ns: usize, nd: usize, sampled: bool, dh: Option<&q4spec::DHead>) -> Result<()> {
        if !self.graphs { return Ok(()); }
        let nb = ns * (1 + nd);
        if !self.gd.contains_key(&(ns, nd)) {
            h.begin_capture()?;
            let r = Self::draft_part(m, h, &self.meta, ns, nd, dh);
            let g = h.end_capture()?;
            if let Err(e) = r { let _ = h.graph_destroy(g); return Err(e); }
            self.gd.insert((ns, nd), g);
        }
        let cap_v = |part: u32| -> Result<Graph> {
            h.begin_capture()?;
            let r = m.batch_verify_part(h, &self.meta, ns, nb, part, sampled, true, false);
            let g = h.end_capture()?;
            if let Err(e) = r { let _ = h.graph_destroy(g); return Err(e); }
            Ok(g)
        };
        if m.ple_on() {
            if !self.gva.contains_key(&(ns, nd)) { self.gva.insert((ns, nd), cap_v(1)?); }
            if !self.gvb.contains_key(&(ns, nd, sampled)) { self.gvb.insert((ns, nd, sampled), cap_v(2)?); }
        } else if !self.gvb.contains_key(&(ns, nd, sampled)) {
            self.gvb.insert((ns, nd, sampled), cap_v(0)?);
        }
        Ok(())
    }

    /// Pre-capture `hipGraph`s for valid `(ns, nd)` pairs (`ns = 1..=cap`, `nd in 1..=2`, `ns*(1+nd) <= BMAX`).
    pub fn warmup(&mut self, m: &Q4, h: &Hip, dh: Option<&q4spec::DHead>) -> Result<usize> {
        if !self.graphs { return Ok(0); }
        let mut n = 0usize;
        let cap = m.max_slots.min(MAX_SLOTS);
        for ns in 1..=cap {
            for nd in 1..=2 {
                if ns * (1 + nd) > q4spec::BMAX { continue; }
                for &sampled in &[false, true] {
                    let had_d = self.gd.contains_key(&(ns, nd));
                    let had_a = self.gva.contains_key(&(ns, nd));
                    let had_b = self.gvb.contains_key(&(ns, nd, sampled));
                    self.ensure(m, h, ns, nd, sampled, dh)?;
                    if !had_d && self.gd.contains_key(&(ns, nd)) { n += 1; }
                    if m.ple_on() && !had_a && self.gva.contains_key(&(ns, nd)) { n += 1; }
                    if !had_b && self.gvb.contains_key(&(ns, nd, sampled)) { n += 1; }
                }
            }
        }
        Ok(n)
    }

    /// Execute one batched draft + verify + ingest speculative round across `reqs`.
    pub fn round(&mut self, m: &Q4, h: &Hip, reqs: &[BatchSpecReq], nd: usize, dh: Option<&q4spec::DHead>) -> Result<Vec<BatchSpecOut>> {
        let (bm, nb) = BatchMetaHost::from_spec(reqs, nd, &self.slot_par, m.max_slots, m.ctx, m.vocab())?;
        for r in reqs {
            m.ensure_pages(h, r.slot, r.pos + 1 + nd)?;
        }
        let ns = reqs.len();
        let sampled = reqs.iter().any(|r| r.sampled);
        self.ensure(m, h, ns, nd, sampled, dh)?;
        self.meta.upload_async(h, &bm)?;
        match self.gd.get(&(ns, nd)) {
            Some(g) => h.graph_launch(g)?,
            None => Self::draft_part(m, h, &self.meta, ns, nd, dh)?,
        }
        let vt = if m.ple_on() {
            h.record(&self.ev)?;
            match self.gva.get(&(ns, nd)) {
                Some(g) => h.graph_launch(g)?,
                None => m.batch_verify_part(h, &self.meta, ns, nb, 1, false, true, false)?,
            }
            h.event_sync(&self.ev)?;
            let vt = self.meta.read_toks(nb);
            let ple = m.ple.as_ref().unwrap();
            let per = 16 * PLE_ROW;
            let per_slot = 1 + nd;
            let np = m.hp.ple_ngram.saturating_sub(1);
            let dst = unsafe { std::slice::from_raw_parts_mut(m.vb().hrows.ptr as *mut u8, nb * per) };
            let mut sb = [0i32; 32];
            for (s, r) in reqs.iter().enumerate() {
                let off = s * per_slot;
                let tail = &r.hist[r.hist.len().saturating_sub(np)..];
                if tail.len() + per_slot > sb.len() {
                    bail!("BatchSpec PLE gather: {} + {per_slot} > {}", tail.len(), sb.len());
                }
                sb[..tail.len()].copy_from_slice(tail);
                sb[tail.len()..tail.len() + per_slot].copy_from_slice(&vt[off..off + per_slot]);
                ple.gather_many(&m.hp, &sb[..tail.len() + per_slot], tail.len(), per_slot, &mut dst[off * per..(off + per_slot) * per])?;
            }
            match self.gvb.get(&(ns, nd, sampled)) {
                Some(g) => h.graph_launch(g)?,
                None => m.batch_verify_part(h, &self.meta, ns, nb, 2, sampled, true, false)?,
            }
            h.stream_sync()?;
            vt
        } else {
            match self.gvb.get(&(ns, nd, sampled)) {
                Some(g) => h.graph_launch(g)?,
                None => m.batch_verify_part(h, &self.meta, ns, nb, 0, sampled, true, false)?,
            }
            h.stream_sync()?;
            self.meta.read_toks(nb)
        };
        let (nexts, naccs) = self.meta.read_spec_out(ns);
        let per_slot = 1 + nd;
        let mut outs = Vec::with_capacity(ns);
        for (s, r) in reqs.iter().enumerate() {
            let off = s * per_slot;
            let n = (naccs[s] as usize).min(nd);
            self.slot_par[r.slot] ^= 1;
            self.last_tok_off[r.slot] = off;
            self.last_nd[r.slot] = nd;
            outs.push(BatchSpecOut {
                emitted: vt[off..=off + n].to_vec(),
                next: nexts[s],
                nacc: n,
                tok_off: off,
            });
        }
        Ok(outs)
    }

    /// Rewind GDN bank + pending hidden row + penalty history count when grammar rejects draft token `k_keep < n_acc`.
    pub fn fixup_slot(&mut self, m: &Q4, h: &Hip, slot: usize, n_acc: usize, k_keep: usize, sampled: bool) -> Result<()> {
        if k_keep >= n_acc { return Ok(()); }
        let pg = m.paged.as_ref().context("BatchSpec requires paged KV pool")?;
        let (b, vb) = (&m.b, m.vb());
        let mut bm = BatchMetaHost::default();
        bm.slot_ids[0] = slot as i32;
        bm.tok_off[0] = self.last_tok_off[slot] as i32;
        bm.tok_cnt[0] = (1 + self.last_nd[slot]) as i32;
        bm.par[0] = 1 - self.slot_par[slot];
        bm.nacc[0] = k_keep as i32;
        self.meta.upload_async(h, &bm)?;
        if m.n_gdn > 0 {
            m.run(h, &pg.k.gdn_replay_ms, (32, m.n_gdn as u32, 1), 256, &mut Args::new()
                .buf(&b.state).i64(m.state_slot_floats() as i64).i64(m.gstride as i64).i64(GSTATE as i64)
                .ptr(self.meta.slot_ids_ptr()).ptr(self.meta.tok_off_ptr()).ptr(self.meta.tok_cnt_ptr())
                .ptr(self.meta.par_ptr()).ptr(self.meta.nacc_ptr()).buf(&vb.sav).i64((q4spec::BMAX * q4spec::SAV) as i64))?;
        }
        m.run(h, &pg.k.q4_update_pend_ms, (1, 1, 1), 256, &mut Args::new()
            .buf(&vb.r).ptr(self.meta.slot_ids_ptr()).ptr(self.meta.tok_off_ptr()).ptr(self.meta.nacc_ptr())
            .i32(1).buf(&vb.pend))?;
        if sampled {
            m.rewind_hist_slot(h, slot, n_acc - k_keep)?;
        }
        h.stream_sync()
    }

    pub fn destroy(self, h: &Hip) -> Result<()> {
        h.sync()?;
        for (_, g) in self.gd { h.graph_destroy(g)?; }
        for (_, g) in self.gva { h.graph_destroy(g)?; }
        for (_, g) in self.gvb { h.graph_destroy(g)?; }
        self.meta.destroy(h)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn batch_meta_host_layout_and_valid_batches() {
        assert_eq!(std::mem::size_of::<BatchMetaHost>(), 272);
        assert_eq!(offset_of!(BatchMetaHost, tok), 0);
        assert_eq!(offset_of!(BatchMetaHost, pos_of), 32);
        assert_eq!(offset_of!(BatchMetaHost, rng_pos), 64);
        assert_eq!(offset_of!(BatchMetaHost, slot_of), 96);
        assert_eq!(offset_of!(BatchMetaHost, slot_ids), 128);
        assert_eq!(offset_of!(BatchMetaHost, tok_off), 144);
        assert_eq!(offset_of!(BatchMetaHost, tok_cnt), 160);
        assert_eq!(offset_of!(BatchMetaHost, par), 176);
        assert_eq!(offset_of!(BatchMetaHost, dpos), 192);
        assert_eq!(offset_of!(BatchMetaHost, dtok), 240);
        assert_eq!(offset_of!(BatchMetaHost, nacc), 256);
        assert_eq!(offset_of!(BatchMetaHost, tok), 0);
        assert_eq!(offset_of!(BatchMetaHost, pos_of), 32);
        assert_eq!(offset_of!(BatchMetaHost, rng_pos), 64);
        assert_eq!(offset_of!(BatchMetaHost, slot_of), 96);
        assert_eq!(offset_of!(BatchMetaHost, slot_ids), 128);
        assert_eq!(offset_of!(BatchMetaHost, tok_off), 144);
        assert_eq!(offset_of!(BatchMetaHost, tok_cnt), 160);
        assert_eq!(offset_of!(BatchMetaHost, par), 176);

        let reqs = [
            BatchSlotReq { slot: 3, tok: 101, pos: 500, seq: &[], sampled: false },
            BatchSlotReq { slot: 0, tok: 202, pos: 32768, seq: &[], sampled: true },
        ];
        let bm = BatchMetaHost::from_plain(&reqs, 4, 131072, 248320).unwrap();
        assert_eq!(&bm.tok[..2], &[101, 202]);
        assert_eq!(&bm.pos_of[..2], &[500, 32768]);
        assert_eq!(&bm.rng_pos[..2], &[501, 32769]);
        assert_eq!(&bm.slot_of[..2], &[3, 0]);
        assert_eq!(&bm.slot_ids[..2], &[3, 0]);
        assert_eq!(&bm.tok_off[..2], &[0, 1]);
        assert_eq!(&bm.tok_cnt[..2], &[1, 1]);
        assert_eq!(&bm.par[..2], &[0, 0]);
    }

    #[test]
    fn batch_meta_host_validation_rejects_invalid() {
        assert!(BatchMetaHost::from_plain(&[], 3, 1024, 1000).is_err());

        let too_many = [
            BatchSlotReq { slot: 0, tok: 1, pos: 0, seq: &[], sampled: false },
            BatchSlotReq { slot: 1, tok: 2, pos: 0, seq: &[], sampled: false },
            BatchSlotReq { slot: 2, tok: 3, pos: 0, seq: &[], sampled: false },
        ];
        assert!(BatchMetaHost::from_plain(&too_many, 2, 1024, 1000).is_err());

        let dup_slot = [
            BatchSlotReq { slot: 1, tok: 1, pos: 10, seq: &[], sampled: false },
            BatchSlotReq { slot: 1, tok: 2, pos: 20, seq: &[], sampled: false },
        ];
        assert!(BatchMetaHost::from_plain(&dup_slot, 3, 1024, 1000).is_err());

        let oob_slot = [BatchSlotReq { slot: 3, tok: 1, pos: 0, seq: &[], sampled: false }];
        assert!(BatchMetaHost::from_plain(&oob_slot, 3, 1024, 1000).is_err());

        let oob_pos = [BatchSlotReq { slot: 0, tok: 1, pos: 1024, seq: &[], sampled: false }];
        assert!(BatchMetaHost::from_plain(&oob_pos, 3, 1024, 1000).is_err());

        let bad_tok_neg = [BatchSlotReq { slot: 0, tok: -1, pos: 0, seq: &[], sampled: false }];
        assert!(BatchMetaHost::from_plain(&bad_tok_neg, 3, 1024, 1000).is_err());

        let bad_tok_hi = [BatchSlotReq { slot: 0, tok: 1000, pos: 0, seq: &[], sampled: false }];
        assert!(BatchMetaHost::from_plain(&bad_tok_hi, 3, 1024, 1000).is_err());
    }

    #[test]
    fn batch_meta_host_from_spec_validation() {
        let h200 = vec![1; 200];
        let h300 = vec![2; 300];
        let h400 = vec![3; 400];
        let h500 = vec![4; 500];
        let par = [1, 0, 1, 0];

        let r2 = [
            BatchSpecReq { slot: 2, pending: 42, pos: 200, hist: &h200, sampled: false },
            BatchSpecReq { slot: 0, pending: 99, pos: 300, hist: &h300, sampled: true },
        ];
        let (m2, nb2) = BatchMetaHost::from_spec(&r2, 2, &par, 3, 131072, 248320).unwrap();
        assert_eq!(nb2, 6);
        assert_eq!(&m2.slot_ids[..2], &[2, 0]);
        assert_eq!(&m2.tok_off[..2], &[0, 3]);
        assert_eq!(&m2.tok_cnt[..2], &[3, 3]);
        assert_eq!(&m2.par[..2], &[1, 1]);
        assert_eq!(m2.tok[0], 42);
        assert_eq!(m2.tok[3], 99);
        assert_eq!(&m2.pos_of[..6], &[200, 201, 202, 300, 301, 302]);
        assert_eq!(&m2.rng_pos[..6], &[201, 202, 203, 301, 302, 303]);
        assert_eq!(&m2.slot_of[..6], &[2, 2, 2, 0, 0, 0]);
        assert_eq!(&m2.dpos[0][..2], &[200, 300]);
        assert_eq!(&m2.dpos[1][..2], &[201, 301]);

        let r1_nd2 = [BatchSpecReq { slot: 2, pending: 42, pos: 200, hist: &h200, sampled: false }];
        let (m1_2, nb1_2) = BatchMetaHost::from_spec(&r1_nd2, 2, &par, 3, 131072, 248320).unwrap();
        assert_eq!(nb1_2, 3);
        assert_eq!(m1_2.slot_ids[0], 2);
        assert_eq!(m1_2.tok_off[0], 0);
        assert_eq!(m1_2.tok_cnt[0], 3);
        assert_eq!(m1_2.par[0], 1);
        assert_eq!(m1_2.tok[0], 42);
        assert_eq!(&m1_2.pos_of[..3], &[200, 201, 202]);
        assert_eq!(&m1_2.rng_pos[..3], &[201, 202, 203]);
        assert_eq!(&m1_2.slot_of[..3], &[2, 2, 2]);
        assert_eq!(m1_2.dpos[0][0], 200);
        assert_eq!(m1_2.dpos[1][0], 201);

        let r1_nd1 = [BatchSpecReq { slot: 2, pending: 42, pos: 200, hist: &h200, sampled: true }];
        let (m1_1, nb1_1) = BatchMetaHost::from_spec(&r1_nd1, 1, &par, 3, 131072, 248320).unwrap();
        assert_eq!(nb1_1, 2);
        assert_eq!(m1_1.slot_ids[0], 2);
        assert_eq!(m1_1.tok_cnt[0], 2);
        assert_eq!(&m1_1.pos_of[..2], &[200, 201]);
        assert_eq!(&m1_1.slot_of[..2], &[2, 2]);
        assert_eq!(m1_1.dpos[0][0], 200);

        let r3 = [
            BatchSpecReq { slot: 0, pending: 10, pos: 200, hist: &h200, sampled: false },
            BatchSpecReq { slot: 1, pending: 20, pos: 300, hist: &h300, sampled: false },
            BatchSpecReq { slot: 2, pending: 30, pos: 400, hist: &h400, sampled: false },
        ];
        let (m3, nb3) = BatchMetaHost::from_spec(&r3, 1, &par, 3, 131072, 248320).unwrap();
        assert_eq!(nb3, 6);
        assert_eq!(&m3.tok_off[..3], &[0, 2, 4]);
        assert_eq!(&m3.tok_cnt[..3], &[2, 2, 2]);
        assert_eq!(&m3.par[..3], &[1, 0, 1]);

        let r4 = [
            BatchSpecReq { slot: 0, pending: 10, pos: 200, hist: &h200, sampled: false },
            BatchSpecReq { slot: 1, pending: 20, pos: 300, hist: &h300, sampled: false },
            BatchSpecReq { slot: 2, pending: 30, pos: 400, hist: &h400, sampled: false },
            BatchSpecReq { slot: 3, pending: 40, pos: 500, hist: &h500, sampled: false },
        ];
        let (_, nb4) = BatchMetaHost::from_spec(&r4, 1, &par, 4, 131072, 248320).unwrap();
        assert_eq!(nb4, 8);

        assert!(BatchMetaHost::from_spec(&r2, 0, &par, 4, 1024, 1000).is_err());
        assert!(BatchMetaHost::from_spec(&r2, 3, &par, 4, 1024, 1000).is_err());
        assert!(BatchMetaHost::from_spec(&r3, 2, &par, 3, 1024, 1000).is_err());

        let oob_pos = [
            BatchSpecReq { slot: 0, pending: 1, pos: 1022, hist: &vec![0; 1022], sampled: false },
        ];
        assert!(BatchMetaHost::from_spec(&oob_pos, 2, &par, 3, 1024, 1000).is_err());

        let bad_hist = [
            BatchSpecReq { slot: 0, pending: 1, pos: 201, hist: &h200, sampled: false },
        ];
        assert!(BatchMetaHost::from_spec(&bad_hist, 1, &par, 3, 1024, 1000).is_err());

        let dup = [
            BatchSpecReq { slot: 1, pending: 1, pos: 200, hist: &h200, sampled: false },
            BatchSpecReq { slot: 1, pending: 2, pos: 300, hist: &h300, sampled: false },
        ];
        assert!(BatchMetaHost::from_spec(&dup, 1, &par, 3, 1024, 1000).is_err());
    }
}

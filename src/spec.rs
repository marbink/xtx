//! MTP speculative decoding (M4): batched verify of B = drafts + 1 tokens through the main model with kernels that
//! reproduce batch-1 decode bit for bit, MTP (nextn) draft steps, device-side sampling / acceptance / rollback.
//!
//! One round (fixed launch list, captured once as a hipGraph per B):
//!   1. N draft steps of the MTP block (batch 1): input (token vt[i], h = pending target h for i = 0, else the MTP's own
//!      h of step i-1) at position dpos (= pos + i), greedy argmax -> vt[i+1]   (llama.cpp draft-mtp semantics)
//!   2. verify: main model over vt[0..B) at positions pos.., GDN state read from slot par, written to slot 1-par,
//!      per-token GDN update operands saved; logits [B][vocab], output-normed h rows
//!   3. sample every row (greedy or the llama.cpp sampler chain) -> st[0..B)
//!   4. accept: n = leading drafts equal to the previous row's sample; emitted tokens = st[0..=n]
//!   5. MTP ingest: KV of the MTP block for vt[0..B) paired with the target h of the previous position
//!   6. GDN replay (only if n < B-1): state after token n from the base slot; 7. finish: pos += n+1, par ^= 1, ...
//! KV caches need no rollback: entries past the accepted position are overwritten before any query can see them
//! (causal mask by position); the conv ring has 8 slots so the rejected tokens never overwrite a needed column.
use super::*;
use crate::hip::Graph;
use crate::prof::{self, Op};

pub struct SK {
    _m: Module,
    resid_norm_b: Kernel, gdn_b: Kernel, gdn_bw: Kernel, gdn_replay: Kernel, moe_act_b: Kernel, mtp_in_q6: Kernel, mtp_in_q8: Kernel,
    copy_f: Kernel, sample_b: Kernel, accept: Kernel, finish: Kernel, argmax: Kernel, mask: Kernel, force: Kernel,
}

/// batched decode buffers (B <= bmax tokens) + speculative control state
pub struct SBufs {
    pub bmax: usize,
    k: SK,
    x: DevBuf, hf: DevBuf, hq: DevBuf, hd: DevBuf, proj: DevBuf, ab: DevBuf, oq: DevBuf, od: DevBuf, of: DevBuf, y: DevBuf,
    router: DevBuf, ids: DevBuf, wts: DevBuf, gu: DevBuf, gus: DevBuf, aq: DevBuf, ad: DevBuf, aqs: DevBuf, ads: DevBuf,
    yr: DevBuf, ysh: DevBuf, q16: DevBuf, po: DevBuf, pml: DevBuf, pub logits: DevBuf, st: DevBuf, pub vt: DevBuf, th: DevBuf,
    sav: DevBuf, nacc: DevBuf, res: DevBuf, stats: DevBuf, dpos: DevBuf, pub pend: DevBuf, hist: DevBuf, sp: DevBuf,
    cq: DevBuf, cd: DevBuf,
    /// Anomaly 2: multi-workgroup greedy sample_b: partial (value, index) per (row, workgroup) and per-row tickets
    gpart: DevBuf, gcnt: DevBuf, pub sample_g: u32,
    /// dev only (XTX_DEV_FLUSH_MB=N): an N MB streaming read that flushes the Infinity Cache, after verify (emulates the
    /// full model's verify traffic on partial models) or, with XTX_DEV_FLUSH_AT=replay, in the gdn_replay slot (emulates
    /// a 130 MB GDN replay)
    flush: Option<(DevBuf, Kernel)>,
    /// penalty history ring (hmask + 1 entries, a power of two >= ctx, + count) and the per-row occurrence counters of
    /// sample_b (bmax x vocab ints, kept zero by the kernel)
    hmask: usize, pcnt: DevBuf,
    /// grammar fix-up: allowed-token bits, resampled token, RNG position, sampling parameters without penalties
    mbits: DevBuf, fout: DevBuf, fpos: DevBuf, spfix: DevBuf,
    /// forced continuation (set_forced): token ids, (count, position of the first)
    fseq: std::cell::RefCell<Option<(DevBuf, usize, usize)>>,
}

/// identity of a captured round graph (see Model::round_key)
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RoundKey { pub nd: usize, first_n: usize, full_steps: usize, head: (usize, usize, usize), forced: (usize, usize, usize), prof: u32 }

/// Opt 8: the round result (accepted count + emitted ids) lives in host-pinned mapped memory; XTX_PINNED_RES=0 restores the
/// device buffer + hipMemcpy readback (same values)
fn pinned_res() -> bool {
    static P: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *P.get_or_init(|| std::env::var("XTX_PINNED_RES").map(|v| v != "0").unwrap_or(true))
}

const SAV: usize = 32 * 258; // floats per (token, GDN layer) of saved update operands

impl SBufs {
    /// ring size of the penalty history for a context of ctx tokens
    pub fn hring(ctx: usize) -> usize { ctx.next_power_of_two().max(64) }
    pub fn bytes(bm: usize, nsplit: usize, vocab: usize, n_gdn: usize, ctx: usize) -> usize {
        let f = 4;
        bm * (32 * 2049 * f + 4 + 2048 * f * 4 + 2048 + 64 * f + 12288 * f + 64 * f + 4096 * (1 + 4 + 4) + 257 * f + 8 * 4 + 9 * f + 8 * 1024 * f
              + 1024 * f + 8 * 512 + 8 * 16 * f + 512 + 16 * f + 8 * 2048 * f + 2048 * f + 4096 * 2 + nsplit * 16 * 258 * f
              + vocab * f + 4 + 4 + 2048 * f + 4096 + 128 * f + n_gdn * SAV * f) + 4096 * 4 + vocab.div_ceil(32) * 4 + 1024
              + (Self::hring(ctx) + 1) * 4 + bm * vocab * 4
    }
    pub fn new(h: &Hip, bm: usize, nsplit: usize, vocab: usize, n_gdn: usize, ctx: usize) -> Result<Self> {
        let m = h.load_module(&std::fs::read("kernels/model.hsaco")?)?;
        let kk = |n: &str| h.kernel(&m, n);
        let k = SK {
            resid_norm_b: kk("resid_norm_b")?, gdn_b: kk("gdn_b")?, gdn_bw: kk("gdn_bw")?, gdn_replay: kk("gdn_replay")?, moe_act_b: kk("moe_act_b")?,
            mtp_in_q6: kk("mtp_in_q6_k")?, mtp_in_q8: kk("mtp_in_q8_0")?, copy_f: kk("copy_f")?, sample_b: kk("sample_b")?,
            accept: kk("spec_accept")?, finish: kk("spec_finish")?, argmax: kk("argmax_step")?, mask: kk("mask_logits")?,
            force: kk("force_st")?, _m: m,
        };
        let mut k = k;
        if let Some(im) = crate::model::ic_module(h)? {
            // Infinity Cache study: GDN state traffic of verify (state) / of the replay (replay) non-temporal
            if crate::model::ic_nt("state") { k.gdn_b = h.kernel(&im, "gdn_b")?; k.gdn_bw = h.kernel(&im, "gdn_bw")?; }
            if crate::model::ic_nt("replay") { k.gdn_replay = h.kernel(&im, "gdn_replay")?; }
            std::mem::forget(im);
        }
        let a = |n: usize| h.alloc(n);
        let f = 4;
        Ok(Self {
            bmax: bm, k,
            x: a(bm * 2048 * f)?, hf: a(bm * 2048 * f)?, hq: a(bm * 2048)?, hd: a(bm * 64 * f)?, proj: a(bm * 12288 * f)?,
            ab: a(bm * 64 * f)?, oq: a(bm * 4096)?, od: a(bm * 128 * f)?, of: a(bm * 4096 * f)?, y: a(bm * 2048 * f)?,
            router: a(bm * 257 * f)?, ids: a(bm * 8 * 4)?, wts: a(bm * 9 * f)?, gu: a(bm * 8 * 1024 * f)?, gus: a(bm * 1024 * f)?,
            aq: a(bm * 8 * 512)?, ad: a(bm * 8 * 16 * f)?, aqs: a(bm * 512)?, ads: a(bm * 16 * f)?, yr: a(bm * 8 * 2048 * f)?,
            ysh: a(bm * 2048 * f)?, q16: a(bm * 4096 * 2)?, po: a(bm * nsplit * 16 * 256 * f)?, pml: a(bm * nsplit * 16 * 2 * f)?,
            logits: a(bm * vocab * f)?, st: a(bm * 4)?, vt: a(bm * 4)?, th: a(bm * 2048 * f)?,
            sav: a(n_gdn.max(1) * bm * SAV * f)?, nacc: a(4)?, res: if pinned_res() { h.host_alloc((bm + 1) * 4)? } else { a((bm + 1) * 4)? }, stats: a(8)?, dpos: a(4)?,
            pend: a(2048 * f)?, hist: a((Self::hring(ctx) + 1) * 4)?, sp: a(16 * f)?, cq: a(bm * 4096)?, cd: a(bm * 128 * f)?,
            mbits: a(vocab.div_ceil(32) * 4)?, fout: a(4)?, fpos: a(4)?, spfix: a(16 * f)?, fseq: std::cell::RefCell::new(None),
            hmask: Self::hring(ctx) - 1, pcnt: { let c = a(bm * vocab * 4)?; h.memset(&c, 0)?; c },
            gpart: a(bm * sample_wgs(vocab) as usize * (2 * 1024 + 1) * 4)?, gcnt: { let c = a(bm.max(1) * 4)?; h.memset(&c, 0)?; c }, sample_g: sample_wgs(vocab),
            flush: match std::env::var("XTX_DEV_FLUSH_MB").ok().and_then(|v| v.parse::<usize>().ok()) {
                Some(mb) if mb > 0 => {
                    // XTX_DEV_FLUSH_NT=1: the read is non-temporal (anom_stream_nt: emulates a verify with XTX_NT=1)
                    let nt = std::env::var("XTX_DEV_FLUSH_NT").map(|v| v == "1").unwrap_or(false);
                    let gm = h.load_module(&std::fs::read(if nt { "kernels/anom.hsaco" } else { "kernels/gemv.hsaco" })?)?;
                    let k = h.kernel(&gm, if nt { "anom_stream_nt" } else { "read_bw" })?;
                    std::mem::forget(gm);
                    let b = a(mb << 20)?; h.memset(&b, 1)?;
                    println!("spec: dev flush of {mb} MB per round (XTX_DEV_FLUSH_MB, XTX_DEV_FLUSH_AT={})", std::env::var("XTX_DEV_FLUSH_AT").unwrap_or_default());
                    Some((b, k))
                }
                _ => None,
            },
        })
    }
    pub fn reset(&self, h: &Hip) -> Result<()> {
        for b in [&self.pend, &self.hist, &self.stats, &self.nacc, &self.dpos, &self.vt] { h.memset(b, 0)?; }
        Ok(())
    }
}

/// sampling parameters (OpenAI / llama-server semantics); temperature <= 0 = greedy
#[derive(Clone, Copy, Debug)]
pub struct Sampling { pub temp: f32, pub top_k: i32, pub top_p: f32, pub min_p: f32, pub rep: f32, pub freq: f32, pub pres: f32, pub last_n: i32, pub seed: u64 }
impl Default for Sampling {
    fn default() -> Self { Sampling { temp: 0.0, top_k: 40, top_p: 0.95, min_p: 0.05, rep: 1.0, freq: 0.0, pres: 0.0, last_n: 64, seed: 0 } }
}
impl Sampling {
    pub fn greedy(&self) -> bool { self.temp <= 0.0 || self.top_k == 1 }
}

/// Anomaly 2: workgroups per row of sample_b (greedy rows reduce in parallel): ~16k logits per workgroup, at most 32;
/// XTX_ANOM_OFF containing "sample" = 1 (the single-workgroup argmax of dd576c4, same tokens)
pub fn sample_wgs(vocab: usize) -> u32 {
    if crate::anom::off("sample") { return 1; }
    // XTX_SAMPLE_WGS=G: force G (dev checks on partial models, whose 16k vocabulary gives G = 1)
    if let Some(g) = std::env::var("XTX_SAMPLE_WGS").ok().and_then(|v| v.parse::<u32>().ok()) { return g.clamp(1, 32); }
    vocab.div_ceil(16384).clamp(1, 32) as u32
}

fn flush_at_replay() -> bool { std::env::var("XTX_DEV_FLUSH_AT").map(|v| v == "replay").unwrap_or(false) }

fn i32s(v: &[i32]) -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() }

impl<'g> Model<'g> {
    fn sbufs(&self) -> &SBufs { self.sb.as_ref().expect("model built without --mtp buffers") }

    /// dense GEMV over nb tokens (rows of x: xtok elements), y rows of m.nrows floats
    #[allow(clippy::too_many_arguments)]
    fn gemvb(&self, h: &Hip, base: *mut c_void, m: &Mat, xq: *mut c_void, xd: *mut c_void, y: *mut c_void, nb: usize, xtok: usize) -> Result<()> {
        let n = self.ks.gemvb_raw(h, m.q.unwrap(), p(base, m.off), m.k, m.nrows, xq, xd, y, nb, xtok, m.nrows)?;
        self.launches.set(self.launches.get() + n);
        Ok(())
    }
    fn gemvfb(&self, h: &Hip, base: *mut c_void, m: &Mat, x: *mut c_void, y: *mut c_void, nb: usize) -> Result<()> {
        let n = self.ks.gemvfb_raw(h, m.q.unwrap(), p(base, m.off), m.k, m.nrows, x, y, nb, 2048, m.nrows)?;
        self.launches.set(self.launches.get() + n);
        Ok(())
    }
    fn rnb(&self, h: &Hip, nb: usize, ya: *mut c_void, ysh: *mut c_void, wts: *mut c_void, na: i32, nw_off: usize) -> Result<()> {
        self.rnb_to(h, nb, ya, ysh, wts, na, nw_off, self.sbufs().hf.ptr)
    }
    /// resid_norm_b with the normed f32 rows written to `hf`
    #[allow(clippy::too_many_arguments)]
    fn rnb_to(&self, h: &Hip, nb: usize, ya: *mut c_void, ysh: *mut c_void, wts: *mut c_void, na: i32, nw_off: usize, hf: *mut c_void) -> Result<()> {
        let sb = self.sbufs();
        self.run(h, &sb.k.resid_norm_b, (nb as u32, 1, 1), 256, &mut Args::new().buf(&sb.x).ptr(ya).ptr(ysh).ptr(wts).i32(na)
            .ptr(p(self.b.smalls.ptr, nw_off)).ptr(hf).buf(&sb.hq).buf(&sb.hd).i64(fb(self.c.eps)))
    }

    /// one decoder block over nb tokens in sb (input: sb.hf/hq/hd = attn-normed rows, sb.x = residual), positions
    /// from posp; ends with the residual + `next_norm` applied (sb.x, sb.hf, sb.hq).
    #[allow(clippy::too_many_arguments)]
    /// `ab_done`: the GDN ssm_alpha/beta rows were computed by the previous layer's norm9_ab; `next_ab`: compute the next
    /// GDN layer's (block base, layer) in the end-of-layer kernel
    #[allow(clippy::too_many_arguments)]
    /// `hf_end`: where the end-of-layer norm writes its f32 rows (sb.hf; sb.th for the last verify layer)
    /// `pf_ri`: run-layer position of a main-model layer (Opt 9 prefetch fork/join), None for the MTP block
    fn layer_b(&self, h: &Hip, ly: &Layer, base: *mut c_void, nb: usize, posp: *mut c_void, post_norm: usize, next_norm: usize,
               ab_done: bool, next_ab: Option<(*mut c_void, &Layer)>, hf_end: *mut c_void, pf_ri: Option<usize>) -> Result<()> {
        let (b, c, sb, pk) = (&self.b, &self.c, self.sbufs(), &self.pk);
        let null = crate::qk::null();
        let u = nb as u32;
        if let Some(ri) = pf_ri { self.pf_join(h, ri)?; }
        if ly.attn {
            let _o = prof::op(|| wop("attn_qkv", &ly.qkv, nb));
            let _nr = NtRole::new(&self.ks.ntrole, "wproj");
            self.gemvb(h, base, &ly.qkv, sb.hq.ptr, sb.hd.ptr, sb.proj.ptr, nb, 2048)?;
            if let Some(ri) = pf_ri { self.pf_fork(h, ri)?; }
            let (kcl, vcl) = self.kv_layer(ly.kv_idx);
            let theta_scale = c.rope_base.powf(-2.0 / c.n_rot as f32);
            self.launches.set(self.launches.get() + 3);
            let _o = prof::op(|| Op::new("attn_prep").tok(nb));
            pk.prep(h, self.kv, sb.proj.ptr, 9216, p(base, ly.qn), p(base, ly.kn), kcl, vcl, posp, self.ctx, nb, sb.q16.ptr,
                    1.0 / (c.hd as f32).sqrt(), c.eps, theta_scale, c.n_rot)?;
            let _o = prof::op(|| Op::new("attn").kv(self.kv_per_key(), nb, ATT_FPK, posp));
            pk.fdq(h, self.kv, sb.q16.ptr, kcl, vcl, self.ctx, nb, posp, self.nsplit, sb.po.ptr, sb.pml.ptr)?;
            let _o = prof::op(|| Op::new("attn_merge").tok(nb));
            h.run(&pk.merge_b, (16, u, 1), 256, &mut Args::new().buf(&sb.po).buf(&sb.pml).i32(self.nsplit as i32).ptr(posp)
                .buf(&sb.proj).i32(9216).ptr(null).ptr(null).buf(&sb.oq).buf(&sb.od).i32(self.kv.vrot as i32))?;
            let _o = prof::op(|| wop("attn_out", &ly.wo, nb));
            let _nr = NtRole::new(&self.ks.ntrole, "wout");
            self.gemvb(h, base, &ly.wo, sb.oq.ptr, sb.od.ptr, sb.y.ptr, nb, 4096)?;
        } else {
            let _o = prof::op(|| wop("gdn_qkvz", &ly.qkvz, nb));
            let _nr = NtRole::new(&self.ks.ntrole, "wproj");
            self.gemvb(h, base, &ly.qkvz, sb.hq.ptr, sb.hd.ptr, sb.proj.ptr, nb, 2048)?;
            if let Some(ri) = pf_ri { self.pf_fork(h, ri)?; }
            let _o = prof::op(|| wop("gdn_ab", &ly.ab, nb));
            if !ab_done { self.gemvfb(h, base, &ly.ab, sb.hf.ptr, sb.ab.ptr, nb)?; }
            let gi = ly.gdn_idx;
            // Opt 3: gdn_bw (1024-thread workgroups, cooperative prologue; bit-identical to gdn_b)
            let old = opt3_off("gdnb");
            let args = Args::new().buf(&sb.proj).buf(&sb.ab).ptr(p(base, ly.convw))
                .ptr(p(base, ly.dt)).ptr(p(base, ly.ssm_a)).ptr(p(base, ly.ssm_norm))
                .ptr(p(b.conv.ptr, gi * sz(RING * 8192))).ptr(p(b.state.ptr, gi * sz(2 * GSTATE))).buf(&b.par).i64(GSTATE as i64)
                .ptr(posp).i32(nb as i32).buf(&sb.of).buf(&sb.oq).buf(&sb.od).ptr(p(sb.sav.ptr, gi * sz(sb.bmax * SAV))).i64(fb(c.eps));
            let _o = prof::op(|| Op::new("gdn").bytes(GDN_STATE_BYTES + (nb * SAV * 4) as u64).tok(nb));
            if old { self.run(h, &sb.k.gdn_b, (32, 1, 1), 256, &mut { args })?; }
            else { self.run(h, &sb.k.gdn_bw, (32, 1, 1), 1024, &mut args.i32(0))?; }
            let _o = prof::op(|| wop("gdn_out", &ly.ssm_out, nb));
            let _nr = NtRole::new(&self.ks.ntrole, "wout");
            self.gemvb(h, base, &ly.ssm_out, sb.oq.ptr, sb.od.ptr, sb.y.ptr, nb, 4096)?;
        }
        // residual + post-attention norm, MoE router + routing
        let _o = prof::op(|| wop("router", &ly.router, nb).lt("moe"));
        if opt2_off("router") {
            self.rnb(h, nb, sb.y.ptr, null, null, 1, post_norm)?;
            self.gemvfb(h, base, &ly.router, sb.hf.ptr, sb.router.ptr, nb)?;
            self.run(h, &pk.route, (u.div_ceil(8), 1, 1), 256, &mut Args::new().buf(&sb.router).i32(257).buf(&sb.ids).buf(&sb.wts).i32(nb as i32))?;
        } else {
            self.norm_router(h, nb, sb.x.ptr, sb.y.ptr, post_norm, sb.hf.ptr, sb.hq.ptr, sb.hd.ptr, base, &ly.router, sb.router.ptr,
                             sb.ids.ptr, sb.wts.ptr)?;
        }
        let ga = |m: &Mat, xs: usize| GemvArgs { w: p(base, m.off), k: m.k, nrows: m.nrows, expert_stride: m.estride, ids: sb.ids.ptr, nslots: 8 * nb, x_stride: xs };
        // Opt 9: swiglu + q8 (moe_act_b) as the epilogue of the gate/up launch where a fused kernel exists
        let _o = prof::op(|| eop("moe_gate_up", &ly.gu, sb.ids.ptr, 8 * nb, Some(&ly.gu_sh), nb));
        let _nr = NtRole::new(&self.ks.ntrole, "wexp");
        let fused = if opt9_off("act") { None } else {
            self.ks.gemv_moe_shared_act(h, ly.gu.q.unwrap(), &ga(&ly.gu, 2048), sb.hq.ptr, sb.hd.ptr, sb.gu.ptr, 3,
                ly.gu_sh.q.unwrap(), p(base, ly.gu_sh.off), ly.gu_sh.k, ly.gu_sh.nrows, sb.hq.ptr, sb.hd.ptr, sb.gus.ptr, nb, 2048,
                ly.gu_sh.nrows, sb.aq.ptr, sb.ad.ptr, sb.aqs.ptr, sb.ads.ptr, p(b.amx.ptr, AMX_CNT_ACT))?
        };
        if let Some(n) = fused { self.launches.set(self.launches.get() + n); } else {
            let n = self.ks.gemv_moe_shared(h, ly.gu.q.unwrap(), &ga(&ly.gu, 2048), sb.hq.ptr, sb.hd.ptr, sb.gu.ptr, 3,
                ly.gu_sh.q.unwrap(), p(base, ly.gu_sh.off), ly.gu_sh.k, ly.gu_sh.nrows, sb.hq.ptr, sb.hd.ptr, sb.gus.ptr, nb, 2048, ly.gu_sh.nrows)?;
            self.launches.set(self.launches.get() + n);
            let _o = prof::op(|| Op::new("moe_act").lt("moe").tok(nb));
            self.run(h, &sb.k.moe_act_b, (9, 2, u), 256, &mut Args::new().buf(&sb.gu).buf(&sb.gus).buf(&sb.aq).buf(&sb.ad).buf(&sb.aqs).buf(&sb.ads))?;
        }
        let _o = prof::op(|| eop("moe_down", &ly.down, sb.ids.ptr, 8 * nb, Some(&ly.down_sh), nb));
        let _nr = NtRole::new(&self.ks.ntrole, "wexp");
        let n = self.ks.gemv_moe_shared(h, ly.down.q.unwrap(), &ga(&ly.down, 512), sb.aq.ptr, sb.ad.ptr, sb.yr.ptr, 0,
            ly.down_sh.q.unwrap(), p(base, ly.down_sh.off), ly.down_sh.k, ly.down_sh.nrows, sb.aqs.ptr, sb.ads.ptr, sb.ysh.ptr, nb, 512, ly.down_sh.nrows)?;
        self.launches.set(self.launches.get() + n);
        let _o = prof::op(|| match next_ab { Some((_, nly)) => wop("combine_norm_ab", &nly.ab, nb).lt("moe"), None => Op::new("combine_norm").lt("moe").tok(nb) });
        match next_ab {
            Some((nbase, nly)) => self.norm9_ab(h, nb, sb.x.ptr, sb.yr.ptr, sb.ysh.ptr, sb.wts.ptr, next_norm, sb.hf.ptr, sb.hq.ptr, sb.hd.ptr,
                                                nbase, &nly.ab, sb.ab.ptr),
            None => self.rnb_to(h, nb, sb.yr.ptr, sb.ysh.ptr, sb.wts.ptr, 9, next_norm, hf_end),
        }
    }

    /// main-model forward of vt[0..nb) at positions pos.. (verify): logits -> sb.logits rows, h rows -> sb.th
    pub fn verify(&self, h: &Hip, nb: usize) -> Result<()> {
        let (b, sb) = (&self.b, self.sbufs());
        let null = crate::qk::null();
        let nl = self.c.n_layer;
        let base = self.block(h, nl + 1)?;
        let ek = if self.g.tensor("token_embd.weight")?.qtype == QType::Q6K { &self.pk.embed_q6 } else { &self.pk.embed_q8 };
        let _ph = prof::phase("verify");
        let _o = prof::op(|| Op::new("embed").tok(nb));
        self.run(h, ek, (nb as u32, 1, 1), 64, &mut Args::new().ptr(p(base, self.embd.off)).buf(&sb.vt).buf(&sb.x))?;
        let _o = prof::op(|| Op::new("norm").tok(nb));
        self.rnb(h, nb, null, null, null, 0, self.norm_attn[self.first_layer])?;
        let mut ab_done = false;
        let _nt = crate::model::NtOn::new(&self.ks.nt);
        for (ri, &il) in self.run_layers.iter().enumerate() {
            let base = self.block(h, il)?;
            let _l = prof::layer(il as i32, if self.layers[il].attn { "attn" } else { "gdn" });
            let next = if ri + 1 < self.run_layers.len() { self.norm_attn[self.run_layers[ri + 1]] } else { self.norm_out };
            let next_ab = self.next_gdn(h, ri)?;
            // the last layer's output norm goes straight to th (the target h rows of the round; was a copy_f of hf)
            let hf_end = if ri + 1 == self.run_layers.len() { sb.th.ptr } else { sb.hf.ptr };
            self.layer_b(h, &self.layers[il], base, nb, b.pos.ptr, self.norm_post[il], next, ab_done, next_ab, hf_end, Some(ri))?;
            route_dump(h, 0, il, sb.ids.ptr, nb)?;
            ab_done = next_ab.is_some();
        }
        let base = self.block(h, nl)?;
        let _ph = prof::phase("lm-head");
        let _o = prof::op(|| wop("lm_head", &self.head, nb).lt("head"));
        let _nr = NtRole::new(&self.ks.ntrole, "head");
        self.gemvb(h, base, &self.head, sb.hq.ptr, sb.hd.ptr, sb.logits.ptr, nb, 2048)
    }

    /// MTP draft step i: token vt[i] at position dpos -> greedy draft vt[i+1], dpos += 1; MTP h -> sb.hf row 0
    fn draft_step(&self, h: &Hip, i: usize) -> Result<()> {
        let (sb, m) = (self.sbufs(), self.mtp.as_ref().unwrap());
        let null = crate::qk::null();
        let nl = self.c.n_layer;
        let be = self.block(h, nl + 1)?;
        let mk = if self.g.tensor("token_embd.weight")?.qtype == QType::Q6K { &sb.k.mtp_in_q6 } else { &sb.k.mtp_in_q8 };
        let h0 = if i == 0 { sb.pend.ptr } else { sb.hf.ptr };
        let _ph = prof::phase(prof::DRAFT[i.min(5)]);
        let _l = prof::layer(nl as i32, "mtp");
        let _o = prof::op(|| Op::new("mtp_in"));
        self.run(h, mk, (1, 1, 1), 256, &mut Args::new().ptr(p(be, self.embd.off)).ptr(p(sb.vt.ptr, 4 * i)).ptr(h0).ptr(null)
            .ptr(p(self.b.smalls.ptr, m.enorm)).ptr(p(self.b.smalls.ptr, m.hnorm)).i64(fb(self.c.eps)).buf(&sb.cq).buf(&sb.cd).ptr(null))?;
        let base = self.block(h, nl + 2)?;
        let _o = prof::op(|| wop("mtp_eh", &m.eh, 1));
        self.gemvb(h, base, &m.eh, sb.cq.ptr, sb.cd.ptr, sb.x.ptr, 1, 4096)?;
        let _o = prof::op(|| Op::new("norm"));
        self.rnb(h, 1, null, null, null, 0, m.attn_norm)?;
        self.layer_b(h, &m.ly, base, 1, sb.dpos.ptr, m.post_norm, m.head_norm, false, None, sb.hf.ptr, None)?;
        let reduced = i >= self.draft_full_steps.get();
        drop(_l);
        // Opt 5: compact head of the ranked draft vocabulary (argmax row -> token id through the map)
        if let (true, Some(dh)) = (reduced, self.dhead.borrow().as_ref()) {
            let _o = prof::op(|| wop("lm_head", &dh.mat, 1).lt("head"));
            let _nr = NtRole::new(&self.ks.ntrole, "head");
            self.gemvb(h, dh.w.ptr, &dh.mat, sb.hq.ptr, sb.hd.ptr, sb.logits.ptr, 1, 2048)?;
            let _o = prof::op(|| Op::new("argmax").lt("head"));
            return self.argmax_map(h, sb.logits.ptr, dh.n, p(sb.vt.ptr, 4 * (i + 1)), sb.dpos.ptr, crate::qk::null(), dh.map.ptr);
        }
        let base = self.block(h, nl)?;
        let dv = match self.draft_vocab.get() { 0 => self.c.vocab, v if reduced => v.min(self.c.vocab), _ => self.c.vocab };
        let head = Mat { nrows: dv, ..self.head };
        let _o = prof::op(|| wop("lm_head", &head, 1).lt("head"));
        let _nr = NtRole::new(&self.ks.ntrole, "head");
        self.gemvb(h, base, &head, sb.hq.ptr, sb.hd.ptr, sb.logits.ptr, 1, 2048)?;
        let _o = prof::op(|| Op::new("argmax").lt("head"));
        self.argmax(h, sb.logits.ptr, dv, p(sb.vt.ptr, 4 * (i + 1)), sb.dpos.ptr, crate::qk::null())
    }

    /// Opt 7 trace: k draft steps from the current round state (vt[0] pending, dpos = pos) -> the drafts vt[1..=k];
    /// dpos is reset to pos, so an ordinary round can follow (the MTP KV entries the steps wrote at pos.. are rewritten
    /// by that round's own draft steps / ingest before any query reads them, as for rejected drafts)
    pub fn draft_only(&self, h: &Hip, k: usize) -> Result<Vec<i32>> {
        let sb = self.sbufs();
        for i in 0..k { self.draft_step(h, i)?; }
        h.sync()?;
        let mut v = vec![0u8; (k + 1) * 4];
        h.d2h(&mut v, &sb.vt)?;
        let pos = self.read_i32(h, "pos")?;
        h.h2d(&sb.dpos, &pos.to_le_bytes())?;
        Ok(v.chunks_exact(4).skip(1).map(|c| i32::from_le_bytes(c.try_into().unwrap())).collect())
    }

    /// MTP KV of vt[0..nb) at positions pos.. paired with (pend, th rows): only the attention K/V are needed
    fn mtp_ingest(&self, h: &Hip, nb: usize) -> Result<()> {
        let (b, c, sb, m) = (&self.b, &self.c, self.sbufs(), self.mtp.as_ref().unwrap());
        let null = crate::qk::null();
        let nl = c.n_layer;
        let be = self.block(h, nl + 1)?;
        let mk = if self.g.tensor("token_embd.weight")?.qtype == QType::Q6K { &sb.k.mtp_in_q6 } else { &sb.k.mtp_in_q8 };
        let _ph = prof::phase("ingest");
        let _l = prof::layer(nl as i32, "mtp");
        let _o = prof::op(|| Op::new("mtp_in").tok(nb));
        self.run(h, mk, (nb as u32, 1, 1), 256, &mut Args::new().ptr(p(be, self.embd.off)).buf(&sb.vt).buf(&sb.pend).buf(&sb.th)
            .ptr(p(b.smalls.ptr, m.enorm)).ptr(p(b.smalls.ptr, m.hnorm)).i64(fb(c.eps)).buf(&sb.cq).buf(&sb.cd).ptr(null))?;
        let base = self.block(h, nl + 2)?;
        let _o = prof::op(|| wop("mtp_eh", &m.eh, nb));
        self.gemvb(h, base, &m.eh, sb.cq.ptr, sb.cd.ptr, sb.x.ptr, nb, 4096)?;
        let _o = prof::op(|| Op::new("norm").tok(nb));
        self.rnb(h, nb, null, null, null, 0, m.attn_norm)?;
        let _o = prof::op(|| wop("attn_qkv", &m.ly.qkv, nb));
        let _nr = NtRole::new(&self.ks.ntrole, "wproj");
        self.gemvb(h, base, &m.ly.qkv, sb.hq.ptr, sb.hd.ptr, sb.proj.ptr, nb, 2048)?;
        let (kcl, vcl) = self.kv_layer(m.ly.kv_idx);
        let theta_scale = c.rope_base.powf(-2.0 / c.n_rot as f32);
        self.launches.set(self.launches.get() + 1);
        let _o = prof::op(|| Op::new("attn_prep").tok(nb));
        self.pk.prep(h, self.kv, sb.proj.ptr, 9216, p(base, m.ly.qn), p(base, m.ly.kn), kcl, vcl, b.pos.ptr, self.ctx, nb, sb.q16.ptr,
                     1.0 / (c.hd as f32).sqrt(), c.eps, theta_scale, c.n_rot)
    }

    /// MTP KV for a prefill chunk of u tokens (pb.tok at positions pos.., target h rows in pb.hf); pend <- last h row.
    /// Called by prefill() after the main model's chunk and before pos advances.
    pub(crate) fn mtp_prefill_chunk(&self, h: &Hip, u: usize) -> Result<()> {
        let (b, c, sb, m, pb, pk) = (&self.b, &self.c, self.sbufs(), self.mtp.as_ref().unwrap(), self.pb.as_ref().unwrap(), &self.pk);
        let null = crate::qk::null();
        let nl = c.n_layer;
        let be = self.block(h, nl + 1)?;
        let mk = if self.g.tensor("token_embd.weight")?.qtype == QType::Q6K { &sb.k.mtp_in_q6 } else { &sb.k.mtp_in_q8 };
        let _l = prof::layer(nl as i32, "mtp");
        let _o = prof::op(|| Op::new("mtp_in").tok(u));
        self.run(h, mk, (u as u32, 1, 1), 256, &mut Args::new().ptr(p(be, self.embd.off)).buf(&pb.tok).buf(&sb.pend).buf(&pb.hf)
            .ptr(p(b.smalls.ptr, m.enorm)).ptr(p(b.smalls.ptr, m.hnorm)).i64(fb(c.eps)).ptr(null).ptr(null).buf(&pb.q16))?;
        let _o = prof::op(|| Op::new("copy_pend"));
        self.run(h, &sb.k.copy_f, (1, 1, 1), 256, &mut Args::new().ptr(p(pb.hf.ptr, (u - 1) * 2048 * 4)).buf(&sb.pend).i32(2048).ptr(null).ptr(null))?;
        let base = self.block(h, nl + 2)?;
        let bm = if u >= 512 { 128 } else { 64 };
        self.launches.set(self.launches.get() + 2);
        let _o = prof::op(|| wop("mtp_eh", &m.eh, u));
        pk.gemm(h, m.eh.q.unwrap(), p(base, m.eh.off), 0, m.eh.k, m.eh.nrows, pb.q16.ptr, 4096, null, pb.y.ptr, 2048, u, null, null, 0, bm)?;
        let _o = prof::op(|| Op::new("norm").tok(u));
        self.run(h, &pk.rn_b, (u as u32, 1, 1), 256, &mut Args::new().buf(&pb.y).ptr(null).ptr(null).ptr(null).ptr(null).ptr(null)
            .ptr(p(b.smalls.ptr, m.attn_norm)).buf(&pb.hf).buf(&pb.h16).i64(fb(c.eps)))?;
        let _o = prof::op(|| wop("attn_qkv", &m.ly.qkv, u));
        let _nr = NtRole::new(&self.ks.ntrole, "wproj");
        pk.gemm(h, m.ly.qkv.q.unwrap(), p(base, m.ly.qkv.off), 0, m.ly.qkv.k, m.ly.qkv.nrows, pb.h16.ptr, 2048, null, pb.proj.ptr, m.ly.qkv.nrows, u, null, null, 0, bm)?;
        let (kcl, vcl) = self.kv_layer(m.ly.kv_idx);
        let theta_scale = c.rope_base.powf(-2.0 / c.n_rot as f32);
        self.launches.set(self.launches.get() + 1);
        let _o = prof::op(|| Op::new("attn_prep").tok(u));
        pk.prep(h, self.kv, pb.proj.ptr, 9216, p(base, m.ly.qn), p(base, m.ly.kn), kcl, vcl, b.pos.ptr, self.ctx, u, pb.q16.ptr,
                1.0 / (c.hd as f32).sqrt(), c.eps, theta_scale, c.n_rot)
    }

    /// one speculative round with `nd` drafts (B = nd + 1); see the module comment. Eager launches (also captured).
    pub fn spec_round(&self, h: &Hip, nd: usize) -> Result<()> { self.spec_round_x(h, nd, None) }
    /// `forced`: test mode, use these draft tokens instead of the MTP drafts (eager only)
    pub fn spec_round_x(&self, h: &Hip, nd: usize, forced: Option<&[i32]>) -> Result<()> {
        let nb = nd + 1;
        let (b, sb) = (&self.b, self.sbufs());
        let null = crate::qk::null();
        if nb > sb.bmax { bail!("B {nb} > bmax {}", sb.bmax); }
        if prof::on() { prof::seg(h, &self.round_label(nd)); }
        match forced {
            Some(d) => { h.sync()?; h.h2d_at(&sb.vt, 4, &i32s(&d[..nd]))?; }
            None => {
                if nd > 0 && self.mtp.is_none() { bail!("drafts need the MTP block"); }
                for i in 0..nd { self.draft_step(h, i)?; }
            }
        }
        self.verify(h, nb)?;
        if !flush_at_replay() { self.dev_flush(h)?; }
        let _ph = prof::phase("sample");
        let _o = prof::op(|| Op::new("sample").tok(nb));
        self.run(h, &sb.k.sample_b, (sb.sample_g, nb as u32, 1), 1024, &mut Args::new().buf(&sb.logits).i32(self.c.vocab as i32).buf(&sb.sp)
            .buf(&sb.hist).i32(sb.hmask as i32).buf(&sb.vt).buf(&b.pos).buf(&sb.st).buf(&sb.pcnt).buf(&sb.gpart).buf(&sb.gcnt))?;
        if let Some((fb_, nf, base)) = sb.fseq.borrow().as_ref() {
            let _o = prof::op(|| Op::new("force"));
            self.run(h, &sb.k.force, (1, 1, 1), 32, &mut Args::new().buf(&sb.st).i32(nb as i32).buf(fb_).i32(*nf as i32).i32(*base as i32).buf(&b.pos))?;
        }
        let _o = prof::op(|| Op::new("accept"));
        self.run(h, &sb.k.accept, (1, 1, 1), 32, &mut Args::new().buf(&sb.vt).buf(&sb.st).i32(nb as i32).buf(&sb.nacc).buf(&sb.res).buf(&sb.stats))?;
        // Anomaly 1: gdn_replay (up to 130 MB of GDN state through the Infinity Cache) before the MTP ingest, so the MTP
        // weights the ingest reads (mtp_eh, attn_qkv: 24 MB) are still cached for the next round's draft 0. The two kernels
        // are independent (GDN state / MTP KV). XTX_ANOM_OFF=order: dd576c4's order.
        let order = !crate::anom::off("order");
        if self.mtp.is_some() && !order { self.mtp_ingest(h, nb)?; }
        if nb > 1 && self.n_gdn > 0 {
            let _ph = prof::phase("gdn replay");
            let _o = prof::op(|| Op::new("gdn_replay").lt("gdn").tok(nb).bytes((self.n_gdn as u64) * (8 * GSTATE as u64 + (nb * SAV * 4) as u64)));
            self.run(h, &sb.k.gdn_replay, (32, self.n_gdn as u32, 1), 256, &mut Args::new().buf(&b.state).i64((2 * GSTATE) as i64)
                .i64(GSTATE as i64).buf(&b.par).buf(&sb.nacc).i32(nb as i32).buf(&sb.sav).i64((sb.bmax * SAV) as i64))?;
        }
        if flush_at_replay() { self.dev_flush(h)?; }
        if self.mtp.is_some() && order { self.mtp_ingest(h, nb)?; }
        let _o = prof::op(|| Op::new("finish"));
        self.run(h, &sb.k.finish, (1, 1, 1), 256, &mut Args::new().buf(&sb.th).buf(&sb.pend).buf(&sb.vt).buf(&sb.st).buf(&sb.nacc)
            .buf(&b.pos).buf(&sb.dpos).buf(&b.par).buf(&sb.hist).i32(sb.hmask as i32))?;
        Ok(())
    }

    fn dev_flush(&self, h: &Hip) -> Result<()> {
        let sb = self.sbufs();
        if let Some((fb_, k)) = &sb.flush {
            let _ph = prof::phase("dev flush");
            let _o = prof::op(|| Op::new("dev_flush"));
            // anom_stream_nt has no tail: grid = n16 / (1024 x iterations), <= 1536 (a power-of-two MB size divides)
            let q = fb_.bytes / 16 / 1024;
            let g = q / (1..=q).find(|i| q % i == 0 && q / i <= 1536).unwrap();
            self.run(h, k, (g as u32, 1, 1), 256, &mut Args::new().buf(fb_).i64((fb_.bytes / 16) as i64).buf(&sb.gcnt))?;
        }
        Ok(())
    }

    /// everything a captured round graph depends on besides device-side scalars: the draft count, the draft-vocabulary
    /// configuration (first-N limit, compact head buffers and size, full-head steps) and the forced-continuation buffer
    /// (spec_round_x adds the force kernel only when one is set). A graph may only be replayed while this is unchanged.
    /// profiler segment label of a round with nd drafts ("round nd 3", "round nd 3 h32k" with a compact draft head)
    pub fn round_label(&self, nd: usize) -> String {
        let dh = self.dhead.borrow().as_ref().map(|d| d.n);
        format!("round nd {nd}{}", dh.map(|n| format!(" h{}k", n / 1024)).unwrap_or_default())
    }
    pub fn round_key(&self, nd: usize) -> RoundKey {
        let dh = self.dhead.borrow();
        RoundKey { nd, first_n: self.draft_vocab.get(), full_steps: self.draft_full_steps.get(),
                   head: dh.as_ref().map(|d| (d.w.ptr as usize, d.map.ptr as usize, d.n)).unwrap_or_default(),
                   forced: self.sbufs().fseq.borrow().as_ref().map(|f| (f.0.ptr as usize, f.1, f.2)).unwrap_or_default(),
                   // a graph captured with profiler stamps is replayed only while profiling (and vice versa)
                   prof: prof::session_key() }
    }
    pub fn capture_round(&self, h: &Hip, nd: usize) -> Result<Graph> {
        h.sync()?;
        let l0 = self.launches.get();
        h.begin_capture()?;
        let r = self.spec_round(h, nd);
        let g = h.end_capture();
        r?;
        println!("captured speculative round graph: {nd} drafts, {} kernel launches", self.launches.get() - l0);
        g
    }

    /// result of the last round: (n accepted drafts, emitted tokens st[0..=n])
    pub fn round_result(&self, h: &Hip, nd: usize) -> Result<(usize, Vec<i32>)> {
        let sb = self.sbufs();
        let r: Vec<i32> = if pinned_res() {
            // host-mapped result (Opt 8): wait for the stream, read the bytes spec_accept wrote (no blit copy kernel)
            h.stream_sync()?;
            (0..nd + 2).map(|i| unsafe { std::ptr::read_volatile((sb.res.ptr as *const i32).add(i)) }).collect()
        } else {
            let mut v = vec![0u8; (nd + 2) * 4];
            h.d2h(&mut v, &sb.res)?;
            v.chunks_exact(4).map(|c| i32::from_le_bytes(c.try_into().unwrap())).collect()
        };
        let n = r[0] as usize;
        Ok((n, r[1..2 + n].to_vec()))
    }
    /// (drafted, accepted) counters since the last reset_stats
    pub fn spec_stats(&self, h: &Hip) -> Result<(u64, u64)> {
        let mut v = [0u8; 8];
        h.d2h(&mut v, &self.sbufs().stats)?;
        Ok((i32::from_le_bytes(v[0..4].try_into().unwrap()) as u64, i32::from_le_bytes(v[4..8].try_into().unwrap()) as u64))
    }
    pub fn reset_stats(&self, h: &Hip) -> Result<()> { h.sync()?; h.memset(&self.sbufs().stats, 0) }

    pub fn set_sampling(&self, h: &Hip, s: &Sampling) -> Result<()> {
        let v: [f32; 12] = [if s.greedy() { 1.0 } else { 0.0 }, s.temp, s.top_k as f32, s.top_p, s.min_p, s.rep, s.freq, s.pres,
                            (if s.last_n < 0 { self.sbufs().hmask as i32 + 1 } else { s.last_n.min(self.sbufs().hmask as i32 + 1) }) as f32, f32::from_bits(s.seed as u32), f32::from_bits((s.seed >> 32) as u32), 0.0];
        h.sync()?;
        h.h2d(&self.sbufs().sp, &v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>())?;
        // the grammar fix-up resamples a row whose penalties were already applied in place by sample_b
        let mut vf = v; vf[5] = 1.0; vf[6] = 0.0; vf[7] = 0.0; vf[8] = 0.0;
        h.h2d(&self.sbufs().spfix, &vf.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>())
    }
    /// device address of a logits row: None = the prefill / step logits (first token), Some(r) = verify row r
    pub fn logits_row(&self, r: Option<usize>) -> *mut c_void {
        match r { None => self.b.logits.ptr, Some(r) => p(self.sbufs().logits.ptr, r * self.c.vocab * 4) }
    }
    /// read one logits row (vocab floats)
    pub fn read_row(&self, h: &Hip, r: Option<usize>) -> Result<Vec<f32>> {
        let mut v = vec![0u8; self.c.vocab * 4];
        h.sync()?;
        h.d2h_ptr(&mut v, self.logits_row(r))?;
        Ok(v.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect())
    }
    /// grammar resample (llama.cpp: grammar applied to the logits, then the sampler chain again): tokens whose bit is
    /// clear in `bits` get -inf, then the configured sampler on that row (penalties already applied). RNG position pos.
    pub fn masked_sample(&self, h: &Hip, row: *mut c_void, bits: &[u32], pos: i32) -> Result<i32> {
        let sb = self.sbufs();
        let n = self.c.vocab;
        h.sync()?;
        h.h2d(&sb.mbits, &bits[..n.div_ceil(32)].iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>())?;
        h.h2d(&sb.fpos, &pos.to_le_bytes())?;
        prof::seg(h, "grammar resample");
        let _ph = prof::phase("sample");
        h.run(&sb.k.mask, (n.div_ceil(256) as u32, 1, 1), 256, &mut Args::new().ptr(row).buf(&sb.mbits).i32(n as i32))?;
        h.run(&sb.k.sample_b, (sb.sample_g, 1, 1), 1024, &mut Args::new().ptr(row).i32(n as i32).buf(&sb.spfix).buf(&sb.hist).i32(sb.hmask as i32).buf(&sb.vt)
            .buf(&sb.fpos).buf(&sb.fout).buf(&sb.pcnt).buf(&sb.gpart).buf(&sb.gcnt))?;
        h.sync()?;
        let mut v = [0u8; 4];
        h.d2h(&mut v, &sb.fout)?;
        Ok(i32::from_le_bytes(v))
    }
    /// replace the pending token (vt[0]) after spec_start or a round (grammar correction of the last emitted token)
    pub fn set_pending(&self, h: &Hip, tok: i32) -> Result<()> { h.sync()?; h.h2d_at(&self.sbufs().vt, 0, &tok.to_le_bytes()) }
    /// grammar correction after a round of `nd` drafts that accepted n: keep only k (< n) accepted drafts, i.e. commit
    /// vt[0..=k] and make `tok` the pending token. GDN state recomputed from the round's base slot (gdn_replay with
    /// nacc = k), pos/dpos/history/pending h rewound; KV and conv entries past the new position are stale and get
    /// overwritten before any query reads them (same argument as for rejected drafts).
    pub fn spec_fixup(&self, h: &Hip, nd: usize, n: usize, k: usize, tok: i32) -> Result<()> {
        let (b, sb) = (&self.b, self.sbufs());
        if k >= n { return self.set_pending(h, tok); }
        h.sync()?;
        let rd = |bf: &DevBuf, off: usize| -> Result<i32> { let mut v = [0u8; 4]; h.d2h_ptr(&mut v, p(bf.ptr, off))?; Ok(i32::from_le_bytes(v)) };
        let wr = |bf: &DevBuf, off: usize, x: i32| -> Result<()> { h.h2d_ptr(p(bf.ptr, off), &x.to_le_bytes()) };
        let back = (n - k) as i32;
        prof::seg(h, "fixup");
        let _ph = prof::phase("gdn replay");
        if self.n_gdn > 0 {
            let par_new = rd(&b.par, 0)?;
            wr(&b.par, 0, 1 - par_new)?;
            wr(&sb.nacc, 0, k as i32)?;
            h.run(&sb.k.gdn_replay, (32, self.n_gdn as u32, 1), 256, &mut Args::new().buf(&b.state).i64((2 * GSTATE) as i64)
                .i64(GSTATE as i64).buf(&b.par).buf(&sb.nacc).i32((nd + 1) as i32).buf(&sb.sav).i64((sb.bmax * SAV) as i64))?;
            h.sync()?;
            wr(&b.par, 0, par_new)?;
        }
        h.d2d_raw(sb.pend.ptr, p(sb.th.ptr, k * 2048 * 4), 2048 * 4)?;
        let pos = rd(&b.pos, 0)? - back;
        wr(&b.pos, 0, pos)?;
        wr(&sb.dpos, 0, pos)?;
        wr(&sb.hist, (sb.hmask + 1) * 4, rd(&sb.hist, (sb.hmask + 1) * 4)? - back)?;
        wr(&sb.stats, 4, rd(&sb.stats, 4)? - back)?;
        wr(&sb.vt, 0, tok)
    }
    /// penalty history = the last ring-size tokens of toks (entry i at ring index i, count = their number)
    fn set_hist(&self, h: &Hip, toks: &[i32]) -> Result<()> {
        let sb = self.sbufs();
        let tail = &toks[toks.len().saturating_sub(sb.hmask + 1)..];
        if !tail.is_empty() { h.h2d(&sb.hist, &i32s(tail))?; }
        h.h2d_ptr(p(sb.hist.ptr, (sb.hmask + 1) * 4), &(tail.len() as i32).to_le_bytes())
    }

    /// after prefill(prompt): sample the first token from the prefill logits (penalty history = the prompt), then set up
    /// the round state: vt[0] = that token, dpos = pos, history = prompt. Returns the token.
    pub fn spec_start(&self, h: &Hip, prompt: &[i32]) -> Result<i32> {
        let (b, sb) = (&self.b, self.sbufs());
        h.sync()?;
        let last = *prompt.last().context("empty prompt")?;
        self.set_hist(h, &prompt[..prompt.len() - 1])?;
        h.h2d(&sb.vt, &last.to_le_bytes())?;
        // b.pos = P after prefill; the RNG counter uses pos + row, here P (the position of the sampled token)
        prof::seg(h, "spec start");
        let _ph = prof::phase("sample");
        self.run(h, &sb.k.sample_b, (sb.sample_g, 1, 1), 1024, &mut Args::new().buf(&b.logits).i32(self.c.vocab as i32).buf(&sb.sp)
            .buf(&sb.hist).i32(sb.hmask as i32).buf(&sb.vt).buf(&b.pos).buf(&sb.st).buf(&sb.pcnt).buf(&sb.gpart).buf(&sb.gcnt))?;
        h.sync()?;
        let mut v = [0u8; 4];
        h.d2h(&mut v, &sb.st)?;
        let t = i32::from_le_bytes(v);
        self.set_hist(h, prompt)?;
        h.h2d(&sb.vt, &t.to_le_bytes())?;
        let pos = self.pos(h)?;
        h.h2d(&sb.dpos, &(pos as i32).to_le_bytes())?;
        Ok(t)
    }

    /// forced continuation for acceptance measurements: the target's emitted tokens become `toks` (toks[0] at position
    /// `base`); None switches it off. Rounds must be eager or captured after this call.
    pub fn set_forced(&self, h: &Hip, f: Option<(&[i32], usize)>) -> Result<()> {
        let sb = self.sbufs();
        if let Some((d, _, _)) = sb.fseq.borrow_mut().take() { h.sync()?; h.free(d)?; }
        *sb.fseq.borrow_mut() = match f {
            None => None,
            Some((t, base)) => { let d = h.alloc(t.len().max(1) * 4)?; h.h2d(&d, &i32s(t))?; Some((d, t.len(), base)) }
        };
        Ok(())
    }
    pub fn read_pend(&self, h: &Hip) -> Result<Vec<u8>> { let mut v = vec![0u8; 2048 * 4]; h.d2h(&mut v, &self.sbufs().pend)?; Ok(v) }
    pub fn write_pend(&self, h: &Hip, v: &[u8]) -> Result<()> { h.h2d(&self.sbufs().pend, v) }
    pub fn zero_pend(&self, h: &Hip) -> Result<()> { h.memset(&self.sbufs().pend, 0) }
    pub fn has_mtp(&self) -> bool { self.mtp.is_some() }
}

/// dev check (partial models fit in ~1.1 GiB): greedy decode with step() vs speculative rounds, bitwise.
/// xtx spec-check <gguf> --layers 2,3 --vocab-limit 32768 --mtp 3 --tokens .. --n 40 [--force]
pub fn spec_check(a: &[String], path: &str) -> Result<()> {
    use crate::{flag, opt};
    let toks: Vec<i32> = opt(a, "--tokens").context("--tokens a,b,c")?.split(',').map(|x| x.parse().unwrap()).collect();
    let g = Gguf::open(path)?;
    let h = Hip::new()?;
    let (layers, ctx, budget) = crate::model_opts(a);
    let nd: usize = opt(a, "--mtp").map(|v| v.parse().unwrap()).unwrap_or(3);
    let n: usize = opt(a, "--n").map(|v| v.parse().unwrap()).unwrap_or(40);
    let vl = opt(a, "--vocab-limit").map(|v| v.parse().unwrap());
    let m = Model::new_full(&h, &g, layers, ctx, flag(a, "--stream"), budget, toks.len().min(2048), nd + 1, vl)?;
    m.draft_vocab_args(&h, a)?;
    let vocab = m.c.vocab;
    // --profile F / XTX_PROFILE: the correctness loop below runs with the profiler ON (segments " [check]"; every logit
    // row must still be bit-identical to the unprofiled step() reference), --bench adds profiled replays of each graph
    let profiling = match prof::path_from(a) { Some(pp) => { prof::init(&h, &pp, a)?; true } None => false };
    let (free, total) = h.mem_info()?;
    println!("VRAM after load: used by all processes {} MB of {} MB", (total - free) >> 20, total >> 20);
    // reference: prefill + step()
    m.reset(&h)?;
    m.prefill(&h, &toks, None)?;
    let mut ref_toks = vec![m.read_i32(&h, "tok")?];
    let mut ref_logits = vec![];
    for _ in 0..n {
        m.step(&h, None)?;
        h.sync()?;
        ref_logits.push(m.logits(&h)?);
        ref_toks.push(m.read_i32(&h, "tok")?);
    }
    println!("reference tokens: {:?}", ref_toks);
    // --dump-logits FILE: the step() reference logits (n rows), for bitwise comparisons between builds / XTX_OPT2_OFF
    if let Some(f) = opt(a, "--dump-logits") {
        std::fs::write(f, ref_logits.iter().flatten().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>())?;
    }
    // Opt 6: --regather-every R: the compact draft head (needs --draft-vocab N --draft-vocab-file F) is re-gathered on the
    // device every R rounds, alternating between its initial ids and a pseudo-random set of N ids (exactness of the
    // gather first: host-gathered bytes == device-gathered bytes); --graph: rounds replay one captured graph (the
    // re-gather must be visible to the graph). Tokens / logit rows must stay identical to the reference.
    let regather: usize = opt(a, "--regather-every").map(|v| v.parse().unwrap()).unwrap_or(0);
    let mut sets: Vec<Vec<i32>> = vec![];
    if regather > 0 {
        let (n, w0) = {
            let dh = m.dhead.borrow();
            let dh = dh.as_ref().context("--regather-every needs --draft-vocab N --draft-vocab-file F")?;
            let mut v = vec![0u8; dh.n * 4]; h.d2h(&mut v, &dh.map)?;
            sets.push(v.chunks_exact(4).map(|c| i32::from_le_bytes(c.try_into().unwrap())).collect());
            let mut w = vec![0u8; dh.w.bytes]; h.d2h(&mut w, &dh.w)?;
            (dh.n, w)
        };
        let mut s = 0x2545F4914F6CDD1Du64;
        let mut seen = vec![false; vocab];
        let mut alt: Vec<i32> = vec![];
        while alt.len() < n { s ^= s << 13; s ^= s >> 7; s ^= s << 17; let i = (s % vocab as u64) as usize; if !std::mem::replace(&mut seen[i], true) { alt.push(i as i32); } }
        // --regather-perm: the same ids in reverse row order instead (drafts must then equal the initial set's drafts)
        if flag(a, "--regather-perm") { alt = sets[0].iter().rev().copied().collect(); }
        sets.push(alt);
        m.regather_draft(&h, &sets[1])?;
        m.regather_draft(&h, &sets[0])?;
        let dh = m.dhead.borrow();
        let mut w1 = vec![0u8; dh.as_ref().unwrap().w.bytes]; h.d2h(&mut w1, &dh.as_ref().unwrap().w)?;
        println!("regather: device gather of the initial ids == host gather: {} ({} bytes); switching every {regather} rounds", w0 == w1, w0.len());
    }
    let mut graph: Option<crate::gen::Spec> = if flag(a, "--graph") { Some(crate::gen::Spec::new(&m, &h, nd)?) } else { None };
    // Opt 7: --vary-nd 3,1,0,2: the draft count of round r is list[r % len] (each <= --mtp; graph cache keyed by nd);
    // --revocab-at R: at round R the draft-vocabulary flags are applied again (new compact-head buffers: a captured
    // graph of the old configuration must not be replayed)
    let vary: Vec<usize> = opt(a, "--vary-nd").map(|v| v.split(',').map(|x| x.parse().unwrap()).collect()).unwrap_or_default();
    if vary.iter().any(|&x| x > nd) { bail!("--vary-nd values must be <= --mtp {nd}"); }
    let revocab: usize = opt(a, "--revocab-at").map(|v| v.parse().unwrap()).unwrap_or(0);
    let mut n_regather = 0usize;
    if profiling { prof::set_suffix(" [check]"); prof::enable(true); prof::gap_label("check"); }
    for mode in 0..if flag(a, "--force") { 2 } else { 1 } {
        m.reset(&h)?;
        m.set_sampling(&h, &Sampling::default())?;
        m.prefill(&h, &toks, None)?;
        let first = m.spec_start(&h, &toks)?;
        let mut out = vec![first];
        let mut worst = 0f32; let mut nbad = 0; let mut rounds = 0; let mut hist = [0usize; 6];
        let mut seed = 12345u64;
        let mut nfix = 0usize;
        let mut drafts: Vec<i32> = vec![];
        while out.len() <= n {
            let k = out.len() - 1; // index into ref_logits of the row-0 prediction
            let nd = if vary.is_empty() { nd } else { vary[rounds % vary.len()] };
            if revocab > 0 && rounds == revocab && mode == 0 { m.draft_vocab_args(&h, a)?; println!("round {rounds}: draft vocabulary re-applied (new buffers)"); }
            let forced: Option<Vec<i32>> = if mode == 1 {
                // drafts = reference continuation with a random number of correct tokens, then garbage
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let good = ((seed >> 33) % (nd as u64 + 1)) as usize;
                Some((0..nd).map(|i| if i < good { *ref_toks.get(k + 1 + i).unwrap_or(&7) } else { 11 + i as i32 }).collect())
            } else { None };
            if regather > 0 && mode == 0 && rounds > 0 && rounds % regather == 0 {
                n_regather += 1;
                m.regather_draft(&h, &sets[n_regather % 2])?;
            }
            let (na, mut em) = match (graph.as_mut(), &forced) {
                (Some(sp), None) => sp.round(&m, &h, nd)?,
                _ => { m.spec_round_x(&h, nd, forced.as_deref())?; h.sync()?; m.round_result(&h, nd)? }
            };
            h.sync()?;
            if mode == 0 {   // the round's MTP drafts (vt[1..=nd] are untouched by spec_finish)
                let mut v = vec![0u8; (nd + 1) * 4];
                h.d2h_ptr(&mut v, m.sbufs().vt.ptr)?;
                drafts.extend(v.chunks_exact(4).skip(1).map(|c| i32::from_le_bytes(c.try_into().unwrap())));
            }
            // --fixup: roll back to k < n accepted drafts with the same token (grammar fix-up path); the rows of the
            // dropped drafts are verified again by the next round and must stay bit-identical to the reference
            let fixed = if flag(a, "--fixup") && na > 0 && (seed >> 20) % 2 == 0 {
                let k = ((seed >> 24) as usize) % na;
                m.spec_fixup(&h, nd, na, k, em[k])?;
                em.truncate(k + 1);
                nfix += 1;
                Some(k)
            } else { None };
            let na = fixed.unwrap_or(na);
            hist[na] += 1; rounds += 1;
            // logits rows 0..=na vs reference
            let mut lg = vec![0u8; (na + 1) * vocab * 4];
            h.d2h(&mut lg, &m.sbufs().logits)?;
            for r in 0..=na {
                if k + r >= ref_logits.len() { break; }
                let row: Vec<f32> = lg[r * vocab * 4..(r + 1) * vocab * 4].chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
                let d = row.iter().zip(&ref_logits[k + r]).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
                if d != 0.0 { nbad += 1; if flag(a, "--verbose") { println!("  round {rounds} pos-index {} row {r} of n={na}: max |d| {d:e}", k + r); } }
                worst = worst.max(d);
            }
            out.extend(em);
        }
        out.truncate(n + 1);
        let same = out == ref_toks[..out.len()];
        let (dr, ac) = m.spec_stats(&h)?;
        println!("mode {}: tokens {:?}", if mode == 0 { "mtp-drafts" } else { "forced-drafts" }, out);
        println!("mode {}: {} rounds, accepted histogram {:?}, drafted {dr} accepted {ac}; tokens identical: {same}; logit rows not bit-identical: {nbad}, max |diff| {worst:e}{}",
                 if mode == 0 { "mtp-drafts" } else { "forced-drafts" }, rounds, &hist[..nd + 1],
                 graph.as_ref().map(|g| format!(", graph captures {}", g.captures)).unwrap_or_default());
        if mode == 0 { println!("mode mtp-drafts: draft ids {:?}", drafts); }
        if mode == 0 && regather > 0 { println!("mode mtp-drafts: {n_regather} draft-head re-gathers{}", if graph.is_some() { " (captured round graph)" } else { "" }); }
        if flag(a, "--fixup") { println!("mode {}: {nfix} grammar-style roll-backs (spec_fixup with k < n)", if mode == 0 { "mtp-drafts" } else { "forced-drafts" }); }
        m.reset_stats(&h)?;
    }
    if profiling { prof::harvest(&h)?; prof::enable(false); prof::set_suffix(""); }
    if flag(a, "--bench") && !m.stream {
        // per-call GPU time: plain decode step (graph) vs rounds with 0..nd drafts (graphs), 100 calls each
        let (e0, e1) = (h.event()?, h.event()?);
        let l0 = m.launches.get();
        let gstep = { h.begin_capture()?; m.step(&h, None)?; h.end_capture()? };
        println!("captured decode step graph: {} kernel launches", m.launches.get() - l0);
        let wmax = (m.ctx.saturating_sub(toks.len() + 110 * 5) / 5).max(10);   // positions stay inside the context
        let mut time = |f: &mut dyn FnMut() -> Result<()>| -> Result<f64> {
            // warm-up: >= 10 calls and >= 300 ms of back-to-back work, so the timed calls run at load clocks (Opt 8:
            // the first bench item of a window could otherwise be measured on a GPU still ramping up)
            let t0 = std::time::Instant::now(); let mut nw = 0;
            while nw < 10 || (t0.elapsed().as_secs_f64() < 0.3 && nw < wmax) { f()?; nw += 1; if nw % 20 == 0 { h.sync()?; } }
            h.record(&e0)?; for _ in 0..100 { f()?; } h.record(&e1)?;
            Ok(h.elapsed(&e0, &e1)? as f64 / 100.0)
        };
        m.reset(&h)?; m.prefill(&h, &toks, None)?;
        let ts = time(&mut || h.graph_launch(&gstep))?;
        println!("bench: decode step {ts:.3} ms");
        // profiler: the same graph captured with stamps, warm-up, then 100 back-to-back replays (hip events) harvested
        let mut ptime = |label: &str, unprof: f64, g: &Graph| -> Result<f64> {
            let t0 = std::time::Instant::now(); let mut nw = 0;
            while nw < 10 || (t0.elapsed().as_secs_f64() < 0.3 && nw < wmax) { h.graph_launch(g)?; nw += 1; if nw % 20 == 0 { h.sync()?; } }
            prof::discard(&h)?;
            prof::gap_label("b2b");
            h.record(&e0)?; for _ in 0..100 { h.graph_launch(g)?; } h.record(&e1)?;
            let ms = h.elapsed(&e0, &e1)? as f64 / 100.0;
            prof::harvest(&h)?;
            prof::seg_ref(label, unprof, "spec-check --bench: hip events, 100 back-to-back graph replays without the profiler");
            prof::seg_prof_ms(label, ms);
            println!("bench (profiled): {label} {ms:.3} ms per call (unprofiled {unprof:.3}, x{:.3})", ms / unprof);
            Ok(ms)
        };
        let mut eager = serde_json::Map::new();
        if profiling {
            m.reset(&h)?; m.prefill(&h, &toks, None)?;
            prof::enable(true);
            let gp = { h.begin_capture()?; m.step(&h, None)?; h.end_capture()? };
            ptime("decode step", ts, &gp)?;
            prof::enable(false);
            h.graph_destroy(gp)?;
            // eager vs graph (no profiler): the same step launched eagerly
            m.reset(&h)?; m.prefill(&h, &toks, None)?;
            for _ in 0..10 { m.step(&h, None)?; }
            h.record(&e0)?; for _ in 0..50 { m.step(&h, None)?; } h.record(&e1)?;
            let te = h.elapsed(&e0, &e1)? as f64 / 50.0;
            println!("bench: decode step eager {te:.3} ms vs graph {ts:.3} ms (x{:.3})", te / ts);
            eager.insert("decode step".into(), serde_json::json!({"graph_ms": ts, "eager_ms": te}));
        }
        for k in 0..=nd {
            m.reset(&h)?; m.prefill(&h, &toks, None)?; m.spec_start(&h, &toks)?;
            let g = m.capture_round(&h, k)?;
            let tr = time(&mut || h.graph_launch(&g))?;
            println!("bench: round with {k} drafts (B={}) {tr:.3} ms = {:.2} x step", k + 1, tr / ts);
            if profiling {
                h.graph_destroy(g)?;
                m.reset(&h)?; m.prefill(&h, &toks, None)?; m.spec_start(&h, &toks)?;
                prof::enable(true);
                let gp = m.capture_round(&h, k)?;
                ptime(&m.round_label(k), tr, &gp)?;
                prof::enable(false);
                h.graph_destroy(gp)?;
                m.reset(&h)?; m.prefill(&h, &toks, None)?; m.spec_start(&h, &toks)?;
                for _ in 0..5 { m.spec_round(&h, k)?; }
                h.record(&e0)?; for _ in 0..30 { m.spec_round(&h, k)?; } h.record(&e1)?;
                let te = h.elapsed(&e0, &e1)? as f64 / 30.0;
                println!("bench: round with {k} drafts eager {te:.3} ms vs graph {tr:.3} ms (x{:.3})", te / tr);
                eager.insert(m.round_label(k), serde_json::json!({"graph_ms": tr, "eager_ms": te}));
            }
        }
        if profiling { prof::note("eager_vs_graph", serde_json::Value::Object(eager)); }
        // Opt 8: the generation loop as Spec::run drives it (graph launch, then the blocking result readback that the
        // host needs before the next round): wall time per round incl. launch + sync + copy latency, nd = max drafts
        if nd > 0 {
            m.reset(&h)?; m.prefill(&h, &toks, None)?; m.spec_start(&h, &toks)?;
            let g = m.capture_round(&h, nd)?;
            let mut walls = vec![];
            for _ in 0..3 {
                for _ in 0..10 { h.graph_launch(&g)?; m.round_result(&h, nd)?; }
                let t0 = std::time::Instant::now();
                for _ in 0..100 { h.graph_launch(&g)?; m.round_result(&h, nd)?; }
                walls.push(t0.elapsed().as_secs_f64() * 10.0);
            }
            walls.sort_by(|a, b| a.partial_cmp(b).unwrap());
            println!("bench: loop round with {nd} drafts + readback {:.3} ms wall (median of 3 x 100; min {:.3})", walls[1], walls[0]);
            if profiling {
                // the same loop profiled: the GPU idle time before each round (gaps "loop+readback") = host round trip
                h.graph_destroy(g)?;
                m.reset(&h)?; m.prefill(&h, &toks, None)?; m.spec_start(&h, &toks)?;
                prof::enable(true);
                let gp = m.capture_round(&h, nd)?;
                for _ in 0..10 { h.graph_launch(&gp)?; m.round_result(&h, nd)?; }
                prof::discard(&h)?;
                prof::gap_label("loop+readback");
                let t0 = std::time::Instant::now();
                for _ in 0..100 {
                    let t1 = std::time::Instant::now();
                    h.graph_launch(&gp)?;
                    let t2 = std::time::Instant::now();
                    m.round_result(&h, nd)?;
                    prof::host_ms("loop: graph launch call", (t2 - t1).as_secs_f64() * 1e3);
                    prof::host_ms("loop: result wait + read", t2.elapsed().as_secs_f64() * 1e3);
                }
                let w = t0.elapsed().as_secs_f64() * 10.0;
                prof::harvest(&h)?;
                prof::enable(false);
                prof::note("loop_round_wall_ms", serde_json::json!({"unprofiled_median": walls[1], "profiled": w, "nd": nd}));
                println!("bench (profiled): loop round with {nd} drafts + readback {w:.3} ms wall (unprofiled {:.3})", walls[1]);
                h.graph_destroy(gp)?;
            }
            m.reset(&h)?; m.prefill(&h, &toks, None)?;
            let mut walls = vec![];
            for _ in 0..3 {
                for _ in 0..10 { h.graph_launch(&gstep)?; m.read_i32(&h, "tok")?; }
                let t0 = std::time::Instant::now();
                for _ in 0..100 { h.graph_launch(&gstep)?; m.read_i32(&h, "tok")?; }
                walls.push(t0.elapsed().as_secs_f64() * 10.0);
            }
            walls.sort_by(|a, b| a.partial_cmp(b).unwrap());
            println!("bench: loop decode step + readback {:.3} ms wall (median of 3 x 100; min {:.3})", walls[1], walls[0]);
        }
    }
    let (free, total) = h.mem_info()?;
    println!("VRAM at end: used by all processes {} MB of {} MB", (total - free) >> 20, total >> 20);
    if profiling { prof::finish(&h)?; }
    Ok(())
}

/// bitwise check: batched dense GEMV (NB 2..5) vs the batch-1 kernel, per token. xtx gemvb-test <gguf> <tensor>..
pub fn gemvb_test(a: &[String], path: &str) -> Result<()> {
    let g = Gguf::open(path)?;
    let h = Hip::new()?;
    let ks = QKernels::load(&h)?;
    let names: Vec<&str> = a.iter().skip(3).filter(|s| !s.starts_with("--")).map(|s| s.as_str()).collect();
    let mut seed = 1u64;
    for name in names {
        let t = g.tensor(name)?;
        let (k, nrows) = (t.dims[0] as usize, t.dims[1] as usize);
        let w = h.alloc(t.n_bytes() as usize)?; h.h2d(&w, g.bytes(t))?;
        let nb = 5;
        if t.dims.len() > 2 && t.dims[2] > 1 {
            expert_test(&h, &ks, name, t.qtype, w.ptr, k, nrows, t.dims[2] as usize, t.n_bytes() as usize / t.dims[2] as usize, &mut seed)?;
            continue;
        }
        let x: Vec<f32> = (0..nb * k).map(|_| { seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); ((seed >> 40) as f32 / 16777216.0 - 0.5) * 0.2 }).collect();
        let dx = h.alloc(x.len() * 4)?; h.h2d(&dx, crate::as_bytes(&x))?;
        let xq = ks.alloc_xq(&h, x.len())?;
        ks.quantize(&h, &dx, &xq)?;
        let y1 = h.alloc(nb * nrows * 4)?; let y2 = h.alloc(nb * nrows * 4)?;
        let float = crate::qk::is_float(t.qtype);
        let off = |pp: *mut c_void, bytes: usize| unsafe { (pp as *mut u8).add(bytes) as *mut c_void };
        for nbt in 2..=nb {
            for bt in 0..nbt {
                if float { ks.gemvfb_raw(&h, t.qtype, w.ptr, k, nrows, off(dx.ptr, bt * k * 4), off(y1.ptr, bt * nrows * 4), 1, k, nrows)?; }
                else { ks.gemvb_raw(&h, t.qtype, w.ptr, k, nrows, off(xq.q.ptr, bt * k), off(xq.d.ptr, bt * k / 32 * 4), off(y1.ptr, bt * nrows * 4), 1, k, nrows)?; }
            }
            if float { ks.gemvfb_raw(&h, t.qtype, w.ptr, k, nrows, dx.ptr, y2.ptr, nbt, k, nrows)?; }
            else { ks.gemvb_raw(&h, t.qtype, w.ptr, k, nrows, xq.q.ptr, xq.d.ptr, y2.ptr, nbt, k, nrows)?; }
            h.sync()?;
            let (mut v1, mut v2) = (vec![0u8; nbt * nrows * 4], vec![0u8; nbt * nrows * 4]);
            h.d2h(&mut v1, &y1)?; h.d2h(&mut v2, &y2)?;
            let f = |v: &[u8]| v.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect::<Vec<f32>>();
            let (a1, a2) = (f(&v1), f(&v2));
            let nd = a1.iter().zip(&a2).filter(|(p, q)| p.to_bits() != q.to_bits()).count();
            let md = a1.iter().zip(&a2).map(|(p, q)| (p - q).abs()).fold(0f32, f32::max);
            println!("{name} {:?} K={k} rows={nrows} cfg={:?} NB={nbt}: {} of {} values differ (max |d| {md:e})", t.qtype, QKernels::default_cfg(t.qtype, k), nd, a1.len());
        }
    }
    Ok(())
}

/// routed-expert GEMV over the 8 x NB slots of NB tokens: the dedup kernel (verify, NB >= 2) vs the batch-1 slot kernel
/// (decode), bitwise per slot; ids with experts shared between tokens (2 and 3 tokens on the same expert)
#[allow(clippy::too_many_arguments)]
fn expert_test(h: &Hip, ks: &QKernels, name: &str, q: QType, w: *mut c_void, k: usize, nrows: usize, ne: usize, es: usize, seed: &mut u64) -> Result<()> {
    let nb = 5;
    let mut rnd = || { *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); *seed >> 33 };
    let x: Vec<f32> = (0..nb * k).map(|_| ((rnd() >> 7) as f32 / 16777216.0 - 0.5) * 0.2).collect();
    let dx = h.alloc(x.len() * 4)?; h.h2d(&dx, crate::as_bytes(&x))?;
    let xq = ks.alloc_xq(h, x.len())?;
    ks.quantize(h, &dx, &xq)?;
    let cfg = QKernels::default_cfg(q, k);
    for nbt in 2..=nb {
        // token t: experts {0, 1, 2 (t < 3), ...} so experts 0 / 1 are shared by all tokens, 2 by three, the rest random
        let mut ids = vec![];
        for t in 0..nbt {
            let mut v: Vec<i32> = vec![0, 1];
            if t < 3 { v.push(2); }
            while v.len() < 8 { let e = 3 + (rnd() as usize % (ne - 3)) as i32; if !v.contains(&e) { v.push(e); } }
            ids.extend(v);
        }
        let did = h.alloc(ids.len() * 4)?; h.h2d(&did, &i32s(&ids))?;
        let ns = 8 * nbt;
        let (y1, y2) = (h.alloc(ns * nrows * 4)?, h.alloc(ns * nrows * 4)?);
        let ga = GemvArgs { w, k, nrows, expert_stride: es, ids: did.ptr, nslots: ns, x_stride: k };
        ks.gemv_raw_sh(h, q, cfg, &ga, xq.q.ptr, xq.d.ptr, y1.ptr, 3)?;
        ks.gemv_dedup(h, q, cfg, &ga, xq.q.ptr, xq.d.ptr, y2.ptr, 3, nbt)?;
        h.sync()?;
        let (mut v1, mut v2) = (vec![0u8; ns * nrows * 4], vec![0u8; ns * nrows * 4]);
        h.d2h(&mut v1, &y1)?; h.d2h(&mut v2, &y2)?;
        let nd = v1.chunks_exact(4).zip(v2.chunks_exact(4)).filter(|(a, b)| a != b).count();
        println!("{name} {q:?} experts K={k} rows={nrows} cfg={cfg:?} NB={nbt} (dedup vs slot kernel): {nd} of {} values differ", ns * nrows);
    }
    Ok(())
}

/// sample_b penalty test (no model): random logits rows, a wrapped penalty ring and verify tokens, windows from 1 to
/// beyond the ring; the penalised logits (greedy mode leaves them in place) are compared with a host reference of
/// llama.cpp's penalties sampler (each distinct token of the window once: repeat, then frequency * count + presence),
/// the greedy pick with the host argmax, and the occurrence counters must be zero again. xtx sample-test
pub fn sample_test(_a: &[String]) -> Result<()> {
    let h = Hip::new()?;
    let md = h.load_module(&std::fs::read("kernels/model.hsaco")?)?;
    let k = h.kernel(&md, "sample_b")?;
    let (n, nb, ring) = (248320usize, 4usize, 4096usize);
    let mut s = 0x9E3779B97F4A7C15u64;
    let mut rnd = |m: u64| { s ^= s << 13; s ^= s >> 7; s ^= s << 17; s % m };
    let (rep, fpen, ppen) = (1.3f32, 0.2f32, 0.4f32);
    let lg: Vec<f32> = (0..nb * n).map(|_| (rnd(20000) as f32 - 10000.0) / 1000.0).collect();
    let hc = 5000usize;   // wrapped: entries hc-ring..hc are live
    let mut ringv = vec![0i32; ring + 1];
    let mut seq = vec![];   // committed tokens in order (global index g -> ring[g & (ring-1)])
    for g in 0..hc { let t = if rnd(4) == 0 { rnd(n as u64) } else { rnd(3000) } as i32; seq.push(t); ringv[g & (ring - 1)] = t; }
    ringv[ring] = hc as i32;
    let vt: Vec<i32> = (0..nb).map(|_| rnd(3000) as i32).collect();
    let (dl, dh, dv, dp, dout, dc, dsp) = (h.alloc(nb * n * 4)?, h.alloc((ring + 1) * 4)?, h.alloc(nb * 4)?, h.alloc(4)?, h.alloc(nb * 4)?, h.alloc(nb * n * 4)?, h.alloc(16 * 4)?);
    h.h2d(&dh, &i32s(&ringv))?; h.h2d(&dv, &i32s(&vt))?; h.h2d(&dp, &i32s(&[7]))?; h.memset(&dc, 0)?;
    let (gp, gc) = (h.alloc(nb * 32 * 2049 * 4)?, h.alloc(nb * 4)?); h.memset(&gc, 0)?;
    let mut bad = 0;
    // Anomaly 2: --ref DIR = the sample_b of another build (DIR/kernels/model.hsaco, dd576c4 signature: grid (rows), no
    // gpart/gcnt): picks compared row by row over random rows (planted maximum ties, -inf runs) for greedy, greedy with
    // penalties and several sampled settings and seeds; GPU time per call of both (graph of 20 calls, best of 5)
    if let Some(dir) = crate::opt(_a, "--ref") {
        let mr = h.load_module(&std::fs::read(format!("{dir}/kernels/model.hsaco"))?)?;
        let kr = h.kernel(&mr, "sample_b")?;
        let (dout2, dl2) = (h.alloc(nb * 4)?, h.alloc(nb * n * 4)?);
        let settings: [(&str, [f32; 9]); 6] = [
            ("greedy", [1.0, 0.0, 40.0, 0.95, 0.05, 1.0, 0.0, 0.0, 64.0]),
            ("greedy+penalties", [1.0, 0.0, 40.0, 0.95, 0.05, 1.1, 0.1, 0.2, 64.0]),
            ("t0.8 k40 p0.95 m0.05", [0.0, 0.8, 40.0, 0.95, 0.05, 1.0, 0.0, 0.0, 64.0]),
            ("t1.0 k0 p1 m0", [0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 64.0]),
            ("t0.6 k20 p0.9 m0.1 pen", [0.0, 0.6, 20.0, 0.9, 0.1, 1.1, 0.0, 0.0, 64.0]),
            ("t0.7 k1", [0.0, 0.7, 1.0, 0.95, 0.05, 1.0, 0.0, 0.0, 64.0]),
        ];
        let mut tot_diff = 0;
        for (name, st) in &settings {
            let mut diff = 0; let mut rows = 0; let mut rr = 0; let mut dfine = 0;
            for trial in 0..24u32 {
                // logits: continuous random values (trials 0..11) or values on a 0.001 grid (trials 12..23: many exact ties,
                // also at the K-th key, where dd576c4's own pick depends on the atomic order); planted ties of the maximum
                // and of the 4th value in every other trial; a -inf run
                let coarse = trial >= 12;
                let mut l: Vec<f32> = (0..nb * n).map(|_| if coarse { (rnd(20000) as f32 - 10000.0) / 1000.0 }
                                                       else { rnd(1 << 30) as f32 / (1u64 << 30) as f32 * 20.0 - 10.0 }).collect();
                for r in 0..nb {
                    let row = &mut l[r * n..(r + 1) * n];
                    if trial % 2 == 0 { for (q, val) in [(0, 12.5f32), (0, 12.5), (1, 12.0), (2, 11.5), (3, 11.0), (3, 11.0)] { let _ = q; row[rnd(n as u64) as usize] = val; } }
                    let s0 = rnd(n as u64 - 1000) as usize; for x in &mut row[s0..s0 + 1000] { *x = f32::NEG_INFINITY; }
                }
                let lb: Vec<u8> = l.iter().flat_map(|x| x.to_le_bytes()).collect();
                let mut sp = [0f32; 16]; sp[..9].copy_from_slice(st); sp[9] = f32::from_bits(trial * 7919 + 1); sp[11] = f32::from_bits(trial);
                h.h2d(&dsp, &sp.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>())?;
                h.h2d(&dl, &lb)?; h.h2d(&dl2, &lb)?;
                h.run(&k, (sample_wgs(n), nb as u32, 1), 1024, &mut Args::new().buf(&dl).i32(n as i32).buf(&dsp).buf(&dh).i32((ring - 1) as i32).buf(&dv).buf(&dp).buf(&dout).buf(&dc)
                    .buf(&gp).buf(&gc))?;
                h.run(&kr, (nb as u32, 1, 1), 1024, &mut Args::new().buf(&dl2).i32(n as i32).buf(&dsp).buf(&dh).i32((ring - 1) as i32).buf(&dv).buf(&dp).buf(&dout2).buf(&dc))?;
                h.sync()?;
                let (mut x, mut y) = (vec![0u8; nb * 4], vec![0u8; nb * 4]); h.d2h(&mut x, &dout)?; h.d2h(&mut y, &dout2)?;
                let dd = x.chunks(4).zip(y.chunks(4)).filter(|(p, q)| p != q).count();
                diff += dd; rows += nb; if !coarse { dfine += dd; }
                // the reference against itself (a second run on fresh logits): its own run-to-run differences
                h.h2d(&dl2, &lb)?;
                h.run(&kr, (nb as u32, 1, 1), 1024, &mut Args::new().buf(&dl2).i32(n as i32).buf(&dsp).buf(&dh).i32((ring - 1) as i32).buf(&dv).buf(&dp).buf(&dout).buf(&dc))?;
                h.sync()?;
                h.d2h(&mut x, &dout)?;
                rr += x.chunks(4).zip(y.chunks(4)).filter(|(p, q)| p != q).count();
            }
            let tn = crate::anom::graph_us_pub(&h, 20, &|_| h.run(&k, (sample_wgs(n), nb as u32, 1), 1024, &mut Args::new().buf(&dl).i32(n as i32).buf(&dsp).buf(&dh)
                .i32((ring - 1) as i32).buf(&dv).buf(&dp).buf(&dout).buf(&dc).buf(&gp).buf(&gc)))?;
            let tr = crate::anom::graph_us_pub(&h, 20, &|_| h.run(&kr, (nb as u32, 1, 1), 1024, &mut Args::new().buf(&dl2).i32(n as i32).buf(&dsp).buf(&dh)
                .i32((ring - 1) as i32).buf(&dv).buf(&dp).buf(&dout2).buf(&dc)))?;
            println!("sample-test vs {dir}: {name:24} {rows} rows, differing picks {diff} (continuous logits {dfine}; ref vs ref {rr}); {nb} rows x {n}: new {tn:.2} us, ref {tr:.2} us per call (G {})", sample_wgs(n));
            // top_k 1 never reaches the sampled path (Sampling::greedy() sets the greedy flag); here its planted tie of
            // the maximum is a tie at the K-th key, where dd576c4 keeps whichever tied logit its atomic counter sees first
            if !name.ends_with("k1") { tot_diff += dfine; }
        }
        if tot_diff > 0 { bad += 1; }
    }
    for &win in &[0usize, 1, 64, 65, 100, 1000, 4096, 4100, 9999] {
        h.h2d(&dl, &lg.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>())?;
        let sp: [f32; 16] = [1.0, 0.0, 40.0, 1.0, 0.0, rep, fpen, ppen, win as f32, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        h.h2d(&dsp, &sp.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>())?;
        h.run(&k, (sample_wgs(n), nb as u32, 1), 1024, &mut Args::new().buf(&dl).i32(n as i32).buf(&dsp).buf(&dh).i32((ring - 1) as i32).buf(&dv).buf(&dp).buf(&dout).buf(&dc)
            .buf(&gp).buf(&gc))?;
        h.sync()?;
        let mut got = vec![0u8; nb * n * 4]; h.d2h(&mut got, &dl)?;
        let got: Vec<f32> = got.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
        let mut picks = vec![0u8; nb * 4]; h.d2h(&mut picks, &dout)?;
        let mut cz = vec![0u8; nb * n * 4]; h.d2h(&mut cz, &dc)?;
        let nonzero = cz.iter().filter(|&&b| b != 0).count();
        let (mut maxd, mut nd, mut npen) = (0f32, 0usize, 0usize);
        for r in 0..nb {
            // window: last `win` of (live ring entries, vt[0..=r])
            let mut w: Vec<i32> = seq[hc - ring.min(hc)..].to_vec();
            w.extend_from_slice(&vt[..=r]);
            let w = &w[w.len().saturating_sub(win)..];
            let mut cnt = std::collections::HashMap::new();
            for &t in w { *cnt.entry(t).or_insert(0usize) += 1; }
            let mut want = lg[r * n..(r + 1) * n].to_vec();
            for (&t, &c) in &cnt {
                let mut l = want[t as usize];
                l = if l <= 0.0 { l * rep } else { l / rep };
                l -= c as f32 * fpen + ppen;
                want[t as usize] = l;
            }
            npen += cnt.len();
            for i in 0..n { let d = (got[r * n + i] - want[i]).abs(); if d > 2e-6 * want[i].abs().max(1.0) { nd += 1; } maxd = maxd.max(d); }
            let am = want.iter().enumerate().fold((0usize, f32::NEG_INFINITY), |b, (i, &x)| if x > b.1 { (i, x) } else { b }).0;
            if i32::from_le_bytes(picks[r * 4..r * 4 + 4].try_into().unwrap()) as usize != am { nd += 1; }
        }
        println!("window {win:>5}: {npen} penalised (row, token) pairs, {nd} values/picks differ from the host reference (max |d| {maxd:e}), counters non-zero after: {nonzero} bytes");
        if nd > 0 || nonzero > 0 { bad += 1; }
    }
    println!("sample-test: {}", if bad == 0 { "PASS" } else { "FAIL" });
    if bad > 0 { bail!("sample-test failed"); }
    Ok(())
}

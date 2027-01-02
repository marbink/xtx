//! The multi-slot scheduler of the generic server engine: slot phases (prefill pieces, last-token evaluation, decode,
//! recompute, swapped out), admission against the KV pool, shortest-remaining-prefill-first scheduling with decode steps
//! between prefill chunks, batched speculative rounds and batched decode steps, swap out and in through the host-RAM
//! cache or by recompute, per-slot grammar fix-up, stop strings, telemetry for /slots and /stats. The drivers of the
//! batched graphs are the model's (`BatchStep`, `BatchRound`); everything else is here and generic over the model.
use crate::core::chat::ChatFormat;
use crate::core::hip::Hip;
use crate::core::engine::{BatchRound, BatchStep, SlotReq, SpecReq, SpecRound};
use crate::core::serve::engine::{masked_argmax, rss_anon_mb, Engine, ServeModel, ServePrep, ServeSpec};
use crate::core::serve::cache::HPAGE;
use crate::core::serve::policy::{admission_pick_index, branch_lcp};
use crate::core::serve::http::*;
use crate::core::serve::stats;
use crate::core::tok::tokenizer::Tokenizer;
use anyhow::{bail, Context, Result};
use serde_json::{json, Value};
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, RecvTimeoutError};
use std::sync::Arc;
use std::time::{Duration, Instant};

#[derive(Clone)]
pub(crate) enum ResumePhase {
    Prefilling { at: usize, cuts: Vec<(usize, SnapKind)>, cut_idx: usize },
    EvalLast,
    Decoding { pending: i32 },
}

impl ResumePhase {
    pub(crate) fn into_phase(self) -> SlotPhase {
        match self {
            ResumePhase::Prefilling { at, cuts, cut_idx } => SlotPhase::Prefilling { at, cuts, cut_idx },
            ResumePhase::EvalLast => SlotPhase::EvalLast,
            ResumePhase::Decoding { pending } => SlotPhase::Decoding { pending },
        }
    }
}

pub(crate) enum SwapBacking {
    HostRam { pages: Vec<usize>, kv_bytes: usize, state_bytes: usize, mtp_valid: bool },
    Recompute,
}

pub(crate) enum SlotPhase {
    Prefilling { at: usize, cuts: Vec<(usize, SnapKind)>, cut_idx: usize },
    EvalLast,
    Decoding { pending: i32 },
    Recomputing { at: usize, resume: Box<ResumePhase> },
    SwappedOut {
        backing: SwapBacking,
        resume: Box<ResumePhase>,
        min_resume_pages: usize,
        swapped_at: u64,
    },
}

pub(crate) struct ActiveSlot {
    kind: Kind,
    resp: SlotResponder,
    cancel: Arc<AtomicBool>,
    t_in: Instant,
    t_req: Instant,
    t_gen: Option<Instant>,
    prep_ms: f64,
    save0: f64,
    snap0: f64,
    rest0: f64,
    hits0: [u64; 4],
    prepared: bool,
    reused: usize,
    samp: bool,
    mtp_valid: bool,
    force_tc: bool,
    seq: Vec<i32>,
    out: Vec<i32>,
    bytes: Vec<u8>,
    probs: Vec<TokProb>,
    n_probs_sent: usize,
    utf8: Utf8Inc,
    stop_word: String,
    stop_cut: Option<usize>,
    rec: stats::GenRec,
    draft_n: u64,
    draft_acc: u64,
    phase: SlotPhase,
}

impl ActiveSlot {
    pub(crate) fn is_swapped(&self) -> bool {
        matches!(self.phase, SlotPhase::SwappedOut { .. })
    }
    pub(crate) fn swapped_mb(&self) -> usize {
        match &self.phase {
            SlotPhase::SwappedOut { backing: SwapBacking::HostRam { pages, .. }, .. } => (pages.len() * HPAGE) >> 20,
            _ => 0,
        }
    }
    pub(crate) fn take_swap_hpages(&mut self) -> Vec<usize> {
        match &mut self.phase {
            SlotPhase::SwappedOut { backing: SwapBacking::HostRam { pages, .. }, .. } => std::mem::take(pages),
            _ => vec![],
        }
    }
}

pub(crate) fn process_emitted<P: ServePrep>(slot: &mut ActiveSlot, new_toks: &[i32], tk: &Tokenizer, prep: &P, eog: &[i32],
                   ctx: usize, test_max_new: usize, slot_id: usize) -> Option<&'static str> {
    let stops: &[i32] = if slot.resp.req.ignore_eos { &[] } else { eog };
    let max_new = slot.resp.req.max_new.min(test_max_new);
    let mut eog_hit = false;
    for &t in new_toks {
        if stops.contains(&t) { eog_hit = true; break; }
        slot.out.push(t);
        prep.push_text(tk, slot.resp.req.q4text, t, &mut slot.bytes);
        if slot.out.len() >= max_new { break; }
    }
    let old_len = slot.utf8.text.len();
    slot.utf8.feed(&slot.bytes);
    if eog_hit { return Some("stop"); }
    let text_now = slot.utf8.text.as_str();
    if let Some((cut, w)) = first_stop(text_now, old_len, &slot.resp.req.stops) {
        slot.stop_cut = Some(cut);
        slot.stop_word = w.clone();
        return Some("stop");
    }
    if slot.out.len() >= max_new { return Some("length"); }
    if slot.resp.grammar.as_ref().map(|g| g.g.finished()).unwrap_or(false) { return Some("stop"); }
    let hold = slot.resp.req.stops.iter().map(|s| partial_stop(text_now, s)).max().unwrap_or(0);
    let ok = slot.resp.on_step(tk, slot_id, Step {
        text: &text_now[..text_now.len() - hold],
        probs: &slot.probs[slot.n_probs_sent..],
        n_tokens: slot.out.len(),
    });
    slot.n_probs_sent = slot.probs.len();
    if !ok || slot.cancel.load(Ordering::SeqCst) { return Some("cancelled"); }
    if slot.seq.len() + 1 >= ctx { return Some("length"); }
    None
}

/// longest wait for the GPU before the process exits
pub(crate) const EXIT_WAIT: Duration = Duration::from_secs(3);

pub(crate) fn check_stop_sig(h: &Hip, dv: &mut Option<crate::core::spec::adapt::Adapt>) {
    if STOP.load(Ordering::SeqCst) {
        if let Some(dv) = dv.as_mut() {
            if dv.cfg.state.is_some() {
                match dv.save() { Ok(()) => println!("draft vocab: state saved"), Err(x) => println!("draft vocab: state not saved: {x:#}") }
            }
        }
        println!("xtx serve: stopping (signal)");
        if !h.drain(EXIT_WAIT) { println!("xtx serve: the GPU did not become idle"); }
        std::process::exit(0);
    }
}

pub(crate) fn publish_telemetry<'a, M: ServeModel>(e: &mut Engine<'a, M>, slots: &[Option<ActiveSlot>], slot0_in_spec: bool,
                             swap_out_count: u64, swap_in_count: u64, recompute_count: u64, batch_hist: &[u64; 5]) {
    let active_cnt = slots.iter().filter(|s| s.is_some()).count();
    let swapped_cnt = slots.iter().filter(|s| s.as_ref().map(|sl| sl.is_swapped()).unwrap_or(false)).count();
    e.sh.active_slots.store(active_cnt, Ordering::SeqCst);
    e.sh.busy.store(active_cnt > 0, Ordering::SeqCst);
    let mut sl_arr = Vec::with_capacity(slots.len());
    let mut ctx_used = 0usize;
    let q = e.sh.queued.load(Ordering::SeqCst);
    for (s, sl_opt) in slots.iter().enumerate() {
        let (pv, ps) = e.m.slot_page_counts(s);
        if let Some(sl) = sl_opt {
            ctx_used = ctx_used.max(sl.seq.len());
            let tg_tps = sl.t_gen.map(|tg| {
                let dt = tg.elapsed().as_secs_f64();
                if dt > 0.0 && !sl.out.is_empty() { (10.0 * sl.out.len() as f64 / dt).round() / 10.0 } else { 0.0 }
            }).unwrap_or(0.0);
            let st_str = match &sl.phase {
                SlotPhase::Prefilling {..} | SlotPhase::EvalLast => "prefilling",
                SlotPhase::Recomputing {..} => "recomputing",
                SlotPhase::Decoding {..} => "decoding",
                SlotPhase::SwappedOut {..} => "swapped_out",
            };
            let is_sw = sl.is_swapped();
            sl_arr.push(json!({"id": s, "n_ctx": e.m.ctx(), "state": st_str, "is_processing": !is_sw, "n_ctx_used": sl.seq.len(),
                "pages_vram": pv, "pages_shared": ps, "swapped_mb": sl.swapped_mb(), "tg_tps": tg_tps,
                "speculative": s == 0 && slot0_in_spec && !is_sw, "n_queued": if s == 0 { q } else { 0 }}));
        } else {
            sl_arr.push(json!({"id": s, "n_ctx": e.m.ctx(), "state": "idle", "is_processing": false, "n_ctx_used": 0,
                "pages_vram": pv, "pages_shared": ps, "swapped_mb": 0, "tg_tps": 0.0,
                "speculative": false, "n_queued": if s == 0 { q } else { 0 }}));
        }
    }
    *e.sh.slots_info.lock().unwrap() = Value::Array(sl_arr);
    let now = e.total - e.h.mem_info().map(|x| x.0).unwrap_or(0);
    e.vram_peak = e.vram_peak.max(now);
    let mut info = e.sh.info.lock().unwrap();
    info["vram_now_mb"] = json!(now >> 20);
    info["vram_peak_mb"] = json!(e.vram_peak >> 20);
    info["xtx_vram_now_mb"] = json!(now.saturating_sub(e.vram_base) >> 20);
    info["xtx_vram_peak_mb"] = json!(e.vram_peak.saturating_sub(e.vram_base) >> 20);
    info["host_cache_mb"] = json!(e.pc.host_bytes() >> 20);
    let rss = rss_anon_mb();
    info["rss_anon_mb"] = json!(rss);
    info["rss_anon_growth_mb"] = json!(rss as i64 - e.rss_base as i64);
    info["prompt_cache"] = e.pc.cache_info(e.m);
    info["requests"] = json!(e.n_req); info["cancelled"] = json!(e.n_cancel); info["errors"] = json!(e.n_err);
    info["grammar_fixups"] = json!(e.n_fixups); info["grammar_rollbacks"] = json!(e.n_rollbacks);
    if let Some(tot) = e.spec.as_ref().and_then(|s| s.ngram_tot()) {
        info["ngram"] = json!({"ng_rounds": tot[0], "mtp_rounds": tot[1], "ng_tokens": tot[2], "mtp_tokens": tot[3]});
    }
    drop(info);
    let mut eng_v = json!({"ctx_used": if active_cnt > 0 { ctx_used } else { e.pc.cur.len() }, "host_entries": e.pc.host.len(),
        "host_evicted": e.pc.cs.host_evicted, "host_pages_used": e.pc.hpages.len() - e.pc.hfree.len(),
        "host_pages_free": e.pc.hfree.len(), "host_pages_max": e.pc.host_pages_max});
    if let Some(st) = e.m.paged_stats() {
        eng_v["kv_pool"] = json!({
            "total_pages": st.total_pages,
            "active_pages": st.active_pages,
            "used_pages": st.active_pages,
            "shared_pages": st.shared_pages,
            "cached_pages": st.cached_pages,
            "free_pages": st.free_pages,
            "page_tokens": crate::core::kvpool::PAGE_TOKENS,
            "active_slots": active_cnt,
            "swapped_slots": swapped_cnt,
            "max_slots": slots.len(),
            "swap_out_count": swap_out_count,
            "swap_in_count": swap_in_count,
            "recompute_count": recompute_count,
            "batch_hist": &batch_hist[1..=slots.len().min(4)],
        });
    }
    *e.sh.stats.eng.lock().unwrap() = eng_v;
}

impl<'a, M: ServeModel> Engine<'a, M> {
    pub(crate) fn exit_slot0_spec(&mut self, slots: &mut [Option<ActiveSlot>], slot0_in_spec: &mut bool) -> Result<()> {
        if *slot0_in_spec {
            if let Some(s0) = slots[0].as_mut() {
                if let Ok((dr, ac)) = self.m.spec_stats(self.h) {
                    s0.draft_n += dr;
                    s0.draft_acc += ac;
                }
                s0.mtp_valid = self.m.has_mtp();
            }
            self.m.spec_end(self.h)?;
            *slot0_in_spec = false;
        }
        Ok(())
    }

    pub(crate) fn finish_slot<S: BatchRound<M>>(&mut self, slots: &mut [Option<ActiveSlot>], s: usize, finish: &'static str,
                   slot0_in_spec: &mut bool, bspec: Option<&mut S>) -> Result<()> {
        if s == 0 && *slot0_in_spec {
            self.exit_slot0_spec(slots, slot0_in_spec)?;
        }
        if let Some(bs) = bspec {
            bs.reset_slot_par(s);
        }
        let Some(mut slot) = slots[s].take() else { return Ok(()); };
        let freed_hp = slot.take_swap_hpages();
        if !freed_hp.is_empty() {
            self.pc.hfree.extend(freed_hp);
        }
        let queue_ms = slot.t_req.saturating_duration_since(slot.t_in).as_secs_f64() * 1e3;
        let total_ms = slot.t_in.elapsed().as_secs_f64() * 1e3;
        if finish == "cancelled" {
            self.n_cancel += 1;
            self.sh.stats.push(stats::Rec::new(kind_name(slot.kind), 200, true, queue_ms, total_ms, "", slot.rec));
        } else {
            let p = slot.resp.req.prompt.len();
            let gen_ms = slot.t_gen.map(|tg| tg.elapsed().as_secs_f64() * 1e3).unwrap_or(0.0);
            let mut text = String::from_utf8_lossy(&slot.bytes).into_owned();
            if let Some(c) = slot.stop_cut { text.truncate(c); }
            slot.probs.truncate(slot.out.len());
            if let Some(sp) = self.spec.as_mut() {
                sp.record_response(&slot.out);
            }
            if let Some(dv) = self.dv.as_mut() {
                dv.observe_prompt(&slot.resp.req.prompt[slot.reused..], slot.resp.req.learn);
                dv.observe_gen(&slot.out, slot.resp.req.learn);
            }
            if self.log {
                if let Ok(Some(l)) = self.m.tier_line(self.h) { println!("{l}"); }
                println!("request(slot {s}): prompt {p} tokens (reused {}), generated {} tokens, finish {finish}, drafted {} accepted {}, grammar {}, {}; \
                          prompt {:.1} ms (save {:.1}, restore {:.1}; snapshots {:.1})",
                         slot.reused, slot.out.len(), slot.draft_n, slot.draft_acc,
                         if slot.resp.grammar.is_some() { "on" } else { "off" },
                         if slot.samp { "sampled" } else { "greedy" },
                         slot.prep_ms, self.pc.cs.save_ms - slot.save0, self.pc.cs.restore_ms - slot.rest0, self.pc.cs.snap_ms - slot.snap0);
            }
            let t = Timing { prompt_n: p - slot.reused, cache_n: slot.reused, prompt_ms: slot.prep_ms,
                gen_n: slot.out.len(), gen_ms, draft_n: slot.draft_n, draft_acc: slot.draft_acc };
            slot.rec.fin(p, &t, finish);
            slot.resp.on_finish(self.tk, s, &GenOut { toks: slot.out.clone(), text, finish, stop_word: slot.stop_word.clone(), t, probs: slot.probs.clone() });
            let src = if slot.prepared { self.pc.cs.src_since(slot.hits0) } else { "" };
            self.sh.stats.push(stats::Rec::new(kind_name(slot.kind), 200, false, queue_ms, total_ms, src, slot.rec));
            if slot.seq.len() >= 64 { self.m.register_full_pages(s, &slot.seq); }
            if !slot.seq.is_empty() { self.pc.cur = slot.seq; }
        }
        self.m.reset_slot(self.h, s)?;
        if !*slot0_in_spec && slots.iter().all(|x| x.is_none()) {
            self.dv_maintain();
        }
        Ok(())
    }

    pub(crate) fn prepare_active_slot(&mut self, slots: &mut [Option<ActiveSlot>], s: usize) -> Result<()> {
        if slots[s].as_ref().map(|sl| sl.prepared).unwrap_or(true) { return Ok(()); }
        let prompt = slots[s].as_ref().unwrap().resp.req.prompt.clone();
        let p = prompt.len();
        let l0 = branch_lcp(
            &prompt,
            slots.iter().enumerate()
                .filter(|&(oi, _)| oi != s)
                .filter_map(|(_, o)| o.as_ref().map(|os| os.resp.req.prompt.as_slice()))
                .chain(self.pc.snaps.iter().filter(|sn| sn.valid).map(|sn| sn.toks.as_slice()))
                .chain(self.pc.hs.token_lists())
                .chain(self.pc.host.iter().map(|e| e.toks.as_slice())),
        );
        let hits0 = self.pc.cs.hits();
        let (save0, snap0, rest0) = (self.pc.cs.save_ms, self.pc.cs.snap_ms, self.pc.cs.restore_ms);
        if crate::core::trace::on() { crate::core::trace::request(s); }
        let t_req = Instant::now();
        self.pc.busy = slots.iter().map(|o| o.as_ref().is_some_and(|sl| sl.prepared)).collect();
        let reused = self.pc.prepare_slot(self.m, self.h, s, &prompt, l0)?;
        self.m.set_layout(self.h, s, &prompt)?;
        self.pc.cs.requests += 1;
        self.pc.cs.prompt_tokens += p as u64;
        self.pc.cs.cache_tokens += reused as u64;
        self.pc.cs.prefill_tokens += (p - reused) as u64;
        let samp_cfg = slots[s].as_ref().unwrap().resp.req.samp;
        let samp = self.m.set_sampling_slot(self.h, s, &samp_cfg)?;
        let cuts = if reused < p - 1 { self.pc.anchor_cuts(&prompt, reused, l0) } else { vec![] };
        let sl = slots[s].as_mut().unwrap();
        sl.t_req = t_req;
        sl.hits0 = hits0;
        sl.save0 = save0;
        sl.snap0 = snap0;
        sl.rest0 = rest0;
        sl.reused = reused;
        sl.samp = samp;
        sl.seq = prompt[..reused].to_vec();
        sl.prepared = true;
        sl.phase = if reused < p - 1 {
            SlotPhase::Prefilling { at: reused, cuts, cut_idx: 0 }
        } else {
            SlotPhase::EvalLast
        };
        Ok(())
    }

    pub(crate) fn pick_victim_slot(&self, slots: &[Option<ActiveSlot>], exclude: Option<usize>) -> Option<usize> {
        let candidate = |require_reclaimable: bool| -> Option<usize> {
            (0..slots.len())
                .filter_map(|s| {
                    if Some(s) == exclude { return None; }
                    let sl = slots[s].as_ref()?;
                    if !sl.prepared || sl.is_swapped() { return None; }
                    let has_pages = if require_reclaimable {
                        self.m.slot_reclaimable_pages(s) > 0
                    } else {
                        self.m.slot_page_counts(s).0 > 0
                    };
                    if !has_pages { return None; }
                    let tier = match &sl.phase {
                        SlotPhase::Prefilling { .. } | SlotPhase::Recomputing { .. } => if s > 0 { 0u8 } else { 1 },
                        SlotPhase::EvalLast | SlotPhase::Decoding { .. } => {
                            if s > 0 && sl.out.len() >= 4 { 2 } else if s > 0 { 3 } else { 4 }
                        }
                        SlotPhase::SwappedOut { .. } => return None,
                    };
                    Some((tier, std::cmp::Reverse(s)))
                })
                .min()
                .map(|(_, std::cmp::Reverse(s))| s)
        };
        candidate(true).or_else(|| candidate(false))
    }

    pub(crate) fn swap_out_slot<S: BatchRound<M>>(&mut self, slots: &mut [Option<ActiveSlot>], v: usize, slot0_in_spec: &mut bool,
                     swap_out_count: &mut u64, recompute_count: &mut u64, bspec: Option<&mut S>) -> Result<()> {
        if v == 0 && *slot0_in_spec {
            self.exit_slot0_spec(slots, slot0_in_spec)?;
        }
        if let Some(bs) = bspec {
            bs.sync_slot_bank0(self.m, self.h, v)?;
        }
        let (seq, prompt_len, prev_phase, was_mtp_valid) = match slots[v].as_mut() {
            Some(sl) if sl.prepared && !sl.is_swapped() => {
                let prev = std::mem::replace(&mut sl.phase, SlotPhase::EvalLast);
                (sl.seq.clone(), sl.resp.req.prompt.len(), prev, sl.mtp_valid)
            }
            _ => return Ok(()),
        };
        let (resume, is_recomputing, valid_vram_len) = match prev_phase {
            SlotPhase::Prefilling { at, cuts, cut_idx } => (ResumePhase::Prefilling { at, cuts, cut_idx }, false, seq.len()),
            SlotPhase::EvalLast => (ResumePhase::EvalLast, false, seq.len()),
            SlotPhase::Decoding { pending } => (ResumePhase::Decoding { pending }, false, seq.len()),
            SlotPhase::Recomputing { at, resume } => (*resume, true, at),
            SlotPhase::SwappedOut { .. } => unreachable!(),
        };
        let seq_len = seq.len();
        let min_resume_pages = prompt_len.max(seq_len + 1).min(self.m.ctx()).div_ceil(crate::core::kvpool::PAGE_TOKENS);
        let kv_regions = if !is_recomputing && seq_len > 0 { self.m.kv_regions_slot(v, seq_len) } else { vec![] };
        let state_regions = if !is_recomputing && seq_len > 0 { self.m.state_regions_slot(v) } else { vec![] };
        let kv_bytes: usize = kv_regions.iter().map(|r| r.1).sum();
        let state_bytes: usize = state_regions.iter().map(|r| r.1).sum();
        let need_hpages = (kv_bytes + state_bytes).div_ceil(HPAGE);
        let use_host_ram = !is_recomputing && seq_len > 0 && need_hpages > 0 && need_hpages <= self.pc.reclaimable_host_pages();
        if use_host_ram {
            let t0 = Instant::now();
            let pages = self.pc.take_pages(need_hpages)?;
            let mut regions = kv_regions;
            regions.extend(state_regions);
            let copy_res = (|| -> Result<()> {
                for (dp, hp, n) in self.pc.pages_pieces(&pages, &regions)? {
                    if self.m.tiered() { self.h.copy_auto_async(hp, dp, n)?; } else { self.h.d2h_async(hp, dp, n)?; }
                }
                self.h.stream_sync()
            })();
            if let Err(err) = copy_res {
                self.pc.hfree.extend(pages);
                return Err(err);
            }
            self.m.register_full_pages(v, &seq);
            self.m.reset_slot(self.h, v)?;
            self.pc.clock += 1;
            let sl = slots[v].as_mut().unwrap();
            sl.mtp_valid = false;
            sl.phase = SlotPhase::SwappedOut {
                backing: SwapBacking::HostRam { pages, kv_bytes, state_bytes, mtp_valid: was_mtp_valid },
                resume: Box::new(resume),
                min_resume_pages,
                swapped_at: self.pc.clock,
            };
            *swap_out_count += 1;
            if self.log {
                println!("swap out(slot {v}): {seq_len} tokens -> host RAM ({} MB, {need_hpages} pages) in {:.1} ms",
                         need_hpages * HPAGE >> 20, t0.elapsed().as_secs_f64() * 1e3);
            }
        } else {
            if valid_vram_len >= crate::core::kvpool::PAGE_TOKENS {
                self.m.register_full_pages(v, &seq[..valid_vram_len]);
            }
            self.m.reset_slot(self.h, v)?;
            self.pc.clock += 1;
            let sl = slots[v].as_mut().unwrap();
            sl.mtp_valid = false;
            sl.phase = SlotPhase::SwappedOut {
                backing: SwapBacking::Recompute,
                resume: Box::new(resume),
                min_resume_pages,
                swapped_at: self.pc.clock,
            };
            *swap_out_count += 1;
            *recompute_count += 1;
            if self.log {
                println!("swap out(slot {v}): {seq_len} tokens -> recompute fallback");
            }
        }
        Ok(())
    }

    pub(crate) fn swap_in_slot(&mut self, slots: &mut [Option<ActiveSlot>], s: usize, swap_in_count: &mut u64) -> Result<()> {
        let (backing, resume, seq, samp_cfg) = match slots[s].as_mut() {
            Some(sl) if sl.is_swapped() => {
                let ph = std::mem::replace(&mut sl.phase, SlotPhase::EvalLast);
                match ph {
                    SlotPhase::SwappedOut { backing, resume, .. } => (backing, resume, sl.seq.clone(), sl.resp.req.samp),
                    _ => unreachable!(),
                }
            }
            _ => return Ok(()),
        };
        let seq_len = seq.len();
        self.m.set_layout(self.h, s, &slots[s].as_ref().unwrap().resp.req.prompt)?;
        match backing {
            SwapBacking::HostRam { pages, kv_bytes, state_bytes, mtp_valid } => {
                let t0 = Instant::now();
                let restore_res = (|| -> Result<()> {
                    self.m.reset_slot(self.h, s)?;
                    if seq_len > 0 {
                        self.m.ensure_pages(self.h, s, seq_len)?;
                    }
                    let mut regions = if seq_len > 0 { self.m.kv_regions_slot(s, seq_len) } else { vec![] };
                    let sregs = if seq_len > 0 { self.m.state_regions_slot(s) } else { vec![] };
                    let kvb: usize = regions.iter().map(|r| r.1).sum();
                    let stb: usize = sregs.iter().map(|r| r.1).sum();
                    if kvb != kv_bytes || stb != state_bytes {
                        bail!("swap in(slot {s}): mismatch {kvb} + {stb} != {kv_bytes} + {state_bytes}");
                    }
                    regions.extend(sregs);
                    for (dp, hp, n) in self.pc.pages_pieces(&pages, &regions)? {
                        if self.m.tiered() { self.h.copy_auto_async(dp, hp, n)?; } else { self.h.h2d_async(dp, hp, n)?; }
                    }
                    self.h.stream_sync()
                })();
                self.pc.hfree.extend(pages);
                restore_res?;
                if seq_len >= crate::core::kvpool::PAGE_TOKENS {
                    self.m.register_full_pages(s, &seq);
                }
                let samp_on = self.m.set_sampling_slot(self.h, s, &samp_cfg)?;
                if samp_on && matches!(*resume, ResumePhase::Decoding { .. }) {
                    self.m.set_hist_slot(self.h, s, &seq)?;
                }
                let sl = slots[s].as_mut().unwrap();
                sl.samp = samp_on;
                sl.mtp_valid = mtp_valid && self.m.has_mtp();
                sl.phase = resume.into_phase();
                *swap_in_count += 1;
                if self.log {
                    println!("swap in(slot {s}): restored {seq_len} tokens from host RAM in {:.1} ms", t0.elapsed().as_secs_f64() * 1e3);
                }
            }
            SwapBacking::Recompute => {
                self.m.reset_slot(self.h, s)?;
                let reused = if seq_len > 0 { self.pc.restore_prefix_recompute(self.m, self.h, s, &seq)? } else { 0 };
                if reused >= seq_len {
                    let samp_on = self.m.set_sampling_slot(self.h, s, &samp_cfg)?;
                    if samp_on && matches!(*resume, ResumePhase::Decoding { .. }) {
                        self.m.set_hist_slot(self.h, s, &seq)?;
                    }
                    let sl = slots[s].as_mut().unwrap();
                    sl.samp = samp_on;
                    sl.mtp_valid = self.m.has_mtp();
                    sl.phase = resume.into_phase();
                } else {
                    let sl = slots[s].as_mut().unwrap();
                    sl.mtp_valid = false;
                    sl.phase = SlotPhase::Recomputing { at: reused, resume };
                }
                *swap_in_count += 1;
                if self.log {
                    println!("swap in(slot {s}): recompute from {reused}/{seq_len} tokens");
                }
            }
        }
        Ok(())
    }

    pub(crate) fn run_multi<B: BatchStep<M>, S: BatchRound<M>>(&mut self, jrx: &Receiver<Job>, np: usize, prefill_chunk: usize, mut bdec: B, mut bspec: Option<S>) -> Result<()> {
        let mut slots: Vec<Option<ActiveSlot>> = (0..np).map(|_| None).collect();
        let mut pending: VecDeque<Job> = VecDeque::new();
        let mut slot0_in_spec = false;
        let mut batch_hist = [0u64; 5];
        let (mut swap_out_count, mut swap_in_count, mut recompute_count) = (0u64, 0u64, 0u64);
        let mut head_skips: usize = 0;
        const MAX_HEAD_SKIPS: usize = 2;
        let mut dec_burst_rem: usize = 0;
        let dec_per_chunk = self.opts.dec_per_chunk;
        let mut last_pub = Instant::now();
        publish_telemetry(self, &slots, slot0_in_spec, swap_out_count, swap_in_count, recompute_count, &batch_hist);

        loop {
            check_stop_sig(self.h, &mut self.dv);
            let idle = slots.iter().all(|s| s.is_none()) && pending.is_empty();
            // a request that arrives during a step of idle work is taken right after it
            if idle && !self.m.idle_work(self.h)? {
                match jrx.recv_timeout(Duration::from_millis(250)) {
                    Ok(j) => pending.push_back(j),
                    Err(RecvTimeoutError::Timeout) => continue,
                    Err(RecvTimeoutError::Disconnected) => break,
                }
            }
            while let Ok(j) = jrx.try_recv() {
                pending.push_back(j);
            }

            // Handle admin jobs & cancellations first
            let mut deferred = VecDeque::new();
            while let Some(job) = pending.pop_front() {
                if job.kind == Kind::Prof {
                    self.sh.queued.fetch_sub(1, Ordering::SeqCst);
                    job.tx.send(Out::Done(501, err_of(501, &format!("live /profile is not supported for {}", M::NAME)))).ok();
                    continue;
                }
                if matches!(job.kind, Kind::DvReload | Kind::DvReset) {
                    self.sh.queued.fetch_sub(1, Ordering::SeqCst);
                    if slot0_in_spec {
                        let _ = self.exit_slot0_spec(&mut slots, &mut slot0_in_spec);
                    }
                    let (code, body) = self.dv_admin(job.kind, &job.body);
                    job.tx.send(Out::Done(code, body)).ok();
                    continue;
                }
                if job.cancel.load(Ordering::SeqCst) {
                    self.sh.queued.fetch_sub(1, Ordering::SeqCst);
                    let queue_ms = job.t_in.elapsed().as_secs_f64() * 1e3;
                    self.n_cancel += 1;
                    self.sh.stats.push(stats::Rec::new(kind_name(job.kind), 200, true, queue_ms, queue_ms, "", stats::GenRec::default()));
                    continue;
                }
                deferred.push_back(job);
            }
            pending = deferred;

            // Check cancellations of active slots
            let mut state_changed = false;
            for s in 0..np {
                if slots[s].as_ref().map(|sl| sl.cancel.load(Ordering::SeqCst)).unwrap_or(false) {
                    self.finish_slot(&mut slots, s, "cancelled", &mut slot0_in_spec, bspec.as_mut())?;
                    state_changed = true;
                }
            }

            // Resume SwappedOut slots BEFORE admitting new pending jobs
            loop {
                let any_resident = slots.iter().any(|x| x.as_ref().map(|sl| !sl.is_swapped()).unwrap_or(false));
                let headroom = if any_resident { 4 } else { 0 };
                let next_swapped = (0..np).filter_map(|s| {
                    let sl = slots[s].as_ref()?;
                    match &sl.phase {
                        SlotPhase::SwappedOut { min_resume_pages, swapped_at, .. } => Some((*swapped_at, *min_resume_pages, s)),
                        _ => None,
                    }
                }).min();
                let Some((_, min_p, s)) = next_swapped else { break; };
                if self.m.available_pages() >= min_p + headroom {
                    if slot0_in_spec {
                        self.exit_slot0_spec(&mut slots, &mut slot0_in_spec)?;
                    }
                    self.swap_in_slot(&mut slots, s, &mut swap_in_count)?;
                    state_changed = true;
                } else {
                    break;
                }
            }

            // Admit pending jobs into lowest idle slot (do not admit while any slot is SwappedOut)
            let any_swapped = slots.iter().any(|x| x.as_ref().map(|sl| sl.is_swapped()).unwrap_or(false));
            if !any_swapped && (0..np).any(|i| slots[i].is_none()) && !pending.is_empty() {
                let mut i = 0usize;
                while i < pending.len() {
                    if pending[i].prepared.is_none() {
                        let job = &mut pending[i];
                        let mut slot_ftc = false;
                        let prep_res = SlotResponder::prepare(job.kind, &job.body, &self.sh, self.tk, job.tx.clone(), &mut |b| {
                            let (cs, ftc) = self.prep.chat_setup(self.tk, b)?;
                            slot_ftc = ftc;
                            Ok(cs)
                        });
                        match prep_res {
                            Ok(resp) => {
                                job.body = Value::Null;
                                job.prepared = Some(PreparedJob { resp, force_tc: slot_ftc });
                            }
                            Err(err) => {
                                let bad_job = pending.remove(i).unwrap();
                                self.sh.queued.fetch_sub(1, Ordering::SeqCst);
                                let (code, body) = error_response(&err);
                                bad_job.tx.send(Out::Done(code, body)).ok();
                                let ms = bad_job.t_in.elapsed().as_secs_f64() * 1e3;
                                self.sh.stats.push(stats::Rec::new(kind_name(bad_job.kind), code, false, ms, ms, "", stats::GenRec::default()));
                                continue;
                            }
                        }
                    }
                    let p = pending[i].prepared.as_ref().unwrap().resp.req.prompt.len();
                    let err_msg: Option<(u16, String)> = if p == 0 {
                        Some((400, err_of(400, "empty prompt")))
                    } else if p >= self.m.ctx() {
                        let msg = format!("request ({p} tokens) exceeds the available context size ({} tokens), try increasing it", self.m.ctx());
                        let v = json!({"error": {"code": 400, "message": msg, "type": "exceed_context_size_error", "n_prompt_tokens": p, "n_ctx": self.m.ctx()}});
                        Some((400, v.to_string()))
                    } else if let Some(bad_id) = pending[i].prepared.as_ref().map(|j| &j.resp.req).and_then(|r| crate::core::serve::media::bad_id(&r.prompt, &r.held, self.tk.n_vocab())) {
                        Some((400, err_of(400, &format!("invalid token id {bad_id} in prompt"))))
                    } else if (p + 1).div_ceil(crate::core::kvpool::PAGE_TOKENS) > self.m.total_pages() {
                        Some((503, err_of(503, "insufficient KV pool capacity")))
                    } else {
                        None
                    };
                    if let Some((code, body)) = err_msg {
                        let bad_job = pending.remove(i).unwrap();
                        self.sh.queued.fetch_sub(1, Ordering::SeqCst);
                        bad_job.tx.send(Out::Done(code, body)).ok();
                        let ms = bad_job.t_in.elapsed().as_secs_f64() * 1e3;
                        self.sh.stats.push(stats::Rec::new(kind_name(bad_job.kind), code, false, ms, ms, "", stats::GenRec::default()));
                        continue;
                    }
                    i += 1;
                }
            }
            while !any_swapped {
                let Some(s) = (0..np).find(|&i| slots[i].is_none()) else { break; };
                if pending.is_empty() { break; }
                let any_resident = slots.iter().any(|x| x.as_ref().map(|sl| !sl.is_swapped()).unwrap_or(false));
                let committed_future_pages: usize = slots.iter().enumerate().filter_map(|(i, opt)| {
                    let sl = opt.as_ref()?;
                    if sl.is_swapped() { return None; }
                    let held = self.m.slot_page_counts(i).0;
                    let target_toks = if !sl.prepared {
                        sl.resp.req.prompt.len()
                    } else {
                        match sl.phase {
                            SlotPhase::Prefilling { .. } | SlotPhase::EvalLast => sl.resp.req.prompt.len(),
                            SlotPhase::Recomputing { .. } => sl.seq.len().max(sl.resp.req.prompt.len()),
                            SlotPhase::Decoding { .. } => sl.seq.len() + 256,
                            SlotPhase::SwappedOut { .. } => return None,
                        }
                    };
                    let target_pages = target_toks.min(self.m.ctx()).div_ceil(crate::core::kvpool::PAGE_TOKENS);
                    Some(target_pages.saturating_sub(held))
                }).sum();
                let raw_avail = self.m.available_pages();
                let effective_avail = raw_avail.saturating_sub(committed_future_pages);
                let pending_needs: Vec<usize> = pending.iter().map(|j| {
                    let prompt = &j.prepared.as_ref().unwrap().resp.req.prompt;
                    let p = prompt.len();
                    (p + 1).div_ceil(crate::core::kvpool::PAGE_TOKENS).saturating_sub(self.pc.live_shared_prefix_pages(self.m, prompt))
                }).collect();
                let Some((pick_idx, skipped)) = admission_pick_index(
                    &pending_needs, any_resident, effective_avail, head_skips, MAX_HEAD_SKIPS, self.opts.admit_guard, raw_avail
                ) else { break; };
                let job = pending.remove(pick_idx).unwrap();
                self.sh.queued.fetch_sub(1, Ordering::SeqCst);
                if skipped { head_skips += 1; } else { head_skips = 0; }
                let pj = job.prepared.unwrap();
                let p = pj.resp.req.prompt.len();
                if s > 0 && slot0_in_spec {
                    self.exit_slot0_spec(&mut slots, &mut slot0_in_spec)?;
                }
                self.n_req += 1;
                slots[s] = Some(ActiveSlot {
                    kind: job.kind, resp: pj.resp, cancel: job.cancel, t_in: job.t_in, t_req: job.t_in, t_gen: None, prep_ms: 0.0,
                    save0: 0.0, snap0: 0.0, rest0: 0.0, hits0: [0; 4],
                    prepared: false, reused: 0, samp: false, mtp_valid: false, force_tc: pj.force_tc,
                    seq: Vec::with_capacity(p + 16), out: Vec::new(), bytes: Vec::new(), probs: Vec::new(),
                    n_probs_sent: 0, utf8: Utf8Inc::default(), stop_word: String::new(), stop_cut: None,
                    rec: stats::GenRec::default(), draft_n: 0, draft_acc: 0,
                    phase: SlotPhase::EvalLast,
                });
                state_changed = true;
            }

            if slots.iter().all(|s| s.is_none()) {
                if state_changed || last_pub.elapsed() >= Duration::from_millis(100) {
                    publish_telemetry(self, &slots, slot0_in_spec, swap_out_count, swap_in_count, recompute_count, &batch_hist);
                    last_pub = Instant::now();
                }
                continue;
            }

            let other_resident = slots[1..].iter().any(|x| x.as_ref().map(|sl| !sl.is_swapped()).unwrap_or(false));
            let solo_slot0 = slots[0].as_ref().map(|sl| !sl.is_swapped()).unwrap_or(false) && !other_resident;
            let mut fatal_step: Option<anyhow::Error> = None;

            let step_res = (|| -> Result<()> {
                if solo_slot0 {
                    dec_burst_rem = 0;
                    if let Some(bs) = bspec.as_mut() { bs.sync_slot_bank0(self.m, self.h, 0)?; }
                    if !slots[0].as_ref().unwrap().prepared {
                        self.prepare_active_slot(&mut slots, 0)?;
                        state_changed = true;
                    }
                    enum SoloAct { Prefill, Recompute, EvalLast, SpecDecode, PlainDecode }
                    let act = match &slots[0].as_ref().unwrap().phase {
                        SlotPhase::Prefilling {..} => SoloAct::Prefill,
                        SlotPhase::Recomputing {..} => SoloAct::Recompute,
                        SlotPhase::EvalLast => SoloAct::EvalLast,
                        SlotPhase::Decoding {..} => if self.spec.is_some() && slots[0].as_ref().unwrap().mtp_valid {
                            SoloAct::SpecDecode
                        } else {
                            SoloAct::PlainDecode
                        },
                        SlotPhase::SwappedOut {..} => unreachable!(),
                    };
                    match act {
                        SoloAct::Prefill => {
                            let (prompt, at, cuts, cut_idx) = {
                                let sl = slots[0].as_ref().unwrap();
                                match &sl.phase {
                                    SlotPhase::Prefilling { at, cuts, cut_idx } => (sl.resp.req.prompt.clone(), *at, cuts.clone(), *cut_idx),
                                    _ => unreachable!(),
                                }
                            };
                            let p = prompt.len();
                            let (target, kind_opt) = if cut_idx < cuts.len() { (cuts[cut_idx].0, Some(cuts[cut_idx].1)) } else { (p - 1, None) };
                            let end = (at + 4 * self.ub.max(1)).min(target);
                            self.m.prefill_ahead(&prompt, end, p - 1);
                            self.m.prefill_slot(self.h, 0, at, &prompt[..at], &prompt[at..end], false)?;
                            {
                                let sl = slots[0].as_mut().unwrap();
                                sl.seq.extend_from_slice(&prompt[at..end]);
                                self.m.register_full_pages(0, &sl.seq);
                                let next_idx = if end == target && kind_opt.is_some() { cut_idx + 1 } else { cut_idx };
                                sl.phase = if end >= p - 1 {
                                    SlotPhase::EvalLast
                                } else {
                                    SlotPhase::Prefilling { at: end, cuts, cut_idx: next_idx }
                                };
                            }
                            if end == target {
                                let kind = kind_opt.unwrap_or(SnapKind::End);
                                self.pc.take_snapshot_slot(self.m, self.h, 0, &prompt[..end], kind)?;
                                self.pc.cur = prompt[..end].to_vec();
                            }
                        }
                        SoloAct::Recompute => {
                            let (seq, at, resume) = {
                                let sl = slots[0].as_ref().unwrap();
                                match &sl.phase {
                                    SlotPhase::Recomputing { at, resume } => (sl.seq.clone(), *at, resume.clone()),
                                    _ => unreachable!(),
                                }
                            };
                            let target = seq.len();
                            let end = (at + 4 * self.ub.max(1)).min(target);
                            if end > at {
                                self.m.prefill_slot(self.h, 0, at, &seq[..at], &seq[at..end], false)?;
                                self.m.register_full_pages(0, &seq[..end]);
                            }
                            let samp_cfg = slots[0].as_ref().unwrap().resp.req.samp;
                            if end >= target {
                                let samp_on = self.m.set_sampling_slot(self.h, 0, &samp_cfg)?;
                                if samp_on && matches!(*resume, ResumePhase::Decoding { .. }) {
                                    self.m.set_hist_slot(self.h, 0, &seq)?;
                                }
                                let sl = slots[0].as_mut().unwrap();
                                sl.samp = samp_on;
                                sl.mtp_valid = false;
                                sl.phase = resume.into_phase();
                            } else {
                                slots[0].as_mut().unwrap().phase = SlotPhase::Recomputing { at: end, resume };
                            }
                        }
                        SoloAct::EvalLast => {
                            let prompt = slots[0].as_ref().unwrap().resp.req.prompt.clone();
                            let p = prompt.len();
                            let samp = slots[0].as_ref().unwrap().samp;
                            let n_probs = slots[0].as_ref().unwrap().resp.req.n_probs;
                            if self.opts.last_dec {
                                self.m.set_pos(self.h, p - 1)?;
                                self.m.set_token(self.h, prompt[p - 1])?;
                                self.dec.step(self.m, self.h, &prompt)?;
                                if self.m.has_mtp() { self.m.ingest_last_tok(self.h, prompt[p - 1], p - 1)?; } else { self.h.stream_sync()?; }
                            } else {
                                self.m.prefill_slot(self.h, 0, p - 1, &prompt[..p - 1], &prompt[p - 1..], true)?;
                            }
                            let mut first = if samp { self.m.sample_first_slot(self.h, 0, &prompt)? } else { self.m.read_tok(self.h)? };
                            let mut row0: Option<Vec<f32>> = if n_probs > 0 { Some(self.m.logits(self.h)?) } else { None };
                            {
                                let sl = slots[0].as_mut().unwrap();
                                sl.seq = prompt.clone();
                                self.m.register_full_pages(0, &sl.seq);
                                sl.prep_ms = sl.t_req.elapsed().as_secs_f64() * 1e3;
                                sl.t_gen = Some(Instant::now());
                                if std::mem::take(&mut sl.force_tc) {
                                    if let Some(g) = sl.resp.grammar.as_ref() {
                                        if first != self.prep.tool_token() && g.allows(&self.prep.gv(), self.prep.tool_token()) {
                                            first = self.prep.tool_token();
                                            self.m.set_token(self.h, first)?;
                                            self.n_fixups += 1;
                                        }
                                    }
                                }
                                if let Some(g) = sl.resp.grammar.as_mut() {
                                    if !g.allows(&self.prep.gv(), first) {
                                        if row0.is_none() && !samp { row0 = Some(self.m.logits(self.h)?); }
                                        let r0 = row0.clone();
                                        let bits = g.mask(&self.prep.gv());
                                        self.n_fixups += 1;
                                        first = if samp {
                                            if !bits.iter().any(|&b| b != 0) { bail!("tool-call grammar allows no token"); }
                                            self.m.masked_sample_slot(self.h, 0, None, &bits, p)?
                                        } else {
                                            masked_argmax(r0.as_ref().unwrap(), &bits).context("tool-call grammar allows no token")?
                                        };
                                        self.m.set_token(self.h, first)?;
                                    }
                                    g.accept(&self.prep.gv(), first)?;
                                }
                                if n_probs > 0 { sl.probs.push(row_probs(row0.as_ref().unwrap(), first, n_probs)); }
                            }
                            if self.dv_prompt {
                                if let Some(sp) = self.spec.as_mut() { self.m.draft_prompt(self.h, sp.draft_mut(), &prompt)?; }
                            }
                            self.pc.cur = prompt;
                            let sl = slots[0].as_mut().unwrap();
                            let fin = process_emitted(sl, &[first], self.tk, &*self.prep, &self.eog, self.m.ctx(), self.opts.test_max_new, 0);
                            if let Some(f) = fin {
                                self.finish_slot(&mut slots, 0, f, &mut slot0_in_spec, bspec.as_mut())?;
                                state_changed = true;
                            } else {
                                sl.phase = SlotPhase::Decoding { pending: first };
                                sl.mtp_valid = self.spec.is_some();
                                state_changed = true;
                            }
                        }
                        SoloAct::SpecDecode => {
                            let (pending_tok, n_probs, seq_snap, delay_ms) = {
                                let sl = slots[0].as_ref().unwrap();
                                match sl.phase {
                                    SlotPhase::Decoding { pending } => (pending, sl.resp.req.n_probs, sl.seq.clone(), sl.resp.req.test_delay_ms),
                                    _ => unreachable!(),
                                }
                            };
                            if delay_ms > 0 { std::thread::sleep(Duration::from_millis(delay_ms)); }
                            if !slot0_in_spec {
                                self.m.set_token(self.h, pending_tok)?;
                                self.m.set_pos(self.h, seq_snap.len())?;
                                self.m.spec_start(self.h)?;
                                if let Some(sp) = self.spec.as_mut() {
                                    sp.begin_request();
                                }
                                self.dec.clear();
                                slot0_in_spec = true;
                            }
                            let (em, mut nx, nd, last_ng) = {
                                let sp = self.spec.as_mut().unwrap();
                                let (em, nx) = sp.round(self.m, self.h, &seq_snap, pending_tok, None)?;
                                (em, nx, sp.last_nd(), sp.last_ng())
                            };
                            let n = em.len() - 1;
                            let mut new_emit = vec![];
                            let mut committed = em.len();
                            let mut rows: Vec<Vec<f32>> = vec![];
                            if n_probs > 0 { for k in 0..=n { rows.push(self.m.verify_logits(self.h, k)?); } }
                            let row = |k: usize, rows: &Vec<Vec<f32>>| -> Result<Vec<f32>> {
                                if k < rows.len() { Ok(rows[k].clone()) } else { self.m.verify_logits(self.h, k) }
                            };
                            let samp = slots[0].as_ref().unwrap().samp;
                            let mut fixups = 0u64;
                            let mut rollbacks = 0u64;
                            let mut fin = None;
                            {
                                let sl = slots[0].as_mut().unwrap();
                                sl.rec.sp.round(last_ng, nd, n);
                                let mut done_gram = false;
                                if let Some(g) = sl.resp.grammar.as_mut() {
                                    for k in 1..=n {
                                        if g.allows(&self.prep.gv(), em[k]) {
                                            g.accept(&self.prep.gv(), em[k])?;
                                            new_emit.push(em[k]);
                                            if g.g.finished() { committed = k + 1; done_gram = true; break; }
                                            continue;
                                        }
                                        let t = if samp {
                                            let bits = g.mask(&self.prep.gv());
                                            fixups += 1;
                                            if !bits.iter().any(|&b| b != 0) { bail!("tool-call grammar allows no token"); }
                                            self.m.masked_sample_slot(self.h, 0, Some(k - 1), &bits, sl.seq.len() + k)?
                                        } else {
                                            let rk = row(k - 1, &rows)?;
                                            let bits = g.mask(&self.prep.gv());
                                            fixups += 1;
                                            masked_argmax(&rk, &bits).context("tool-call grammar allows no token")?
                                        };
                                        self.m.spec_fixup(self.h, nd, n, k - 1, t)?;
                                        rollbacks += 1;
                                        g.accept(&self.prep.gv(), t)?;
                                        new_emit.push(t);
                                        committed = k; nx = t; done_gram = true;
                                        break;
                                    }
                                    if !done_gram {
                                        if !g.allows(&self.prep.gv(), nx) {
                                            let bits = g.mask(&self.prep.gv());
                                            fixups += 1;
                                            nx = if samp {
                                                if !bits.iter().any(|&b| b != 0) { bail!("tool-call grammar allows no token"); }
                                                self.m.masked_sample_slot(self.h, 0, Some(n), &bits, sl.seq.len() + n + 1)?
                                            } else {
                                                let rn = row(n, &rows)?;
                                                masked_argmax(&rn, &bits).context("tool-call grammar allows no token")?
                                            };
                                            self.m.spec_fixup(self.h, nd, n, n, nx)?;
                                        }
                                        g.accept(&self.prep.gv(), nx)?;
                                        new_emit.push(nx);
                                    }
                                } else {
                                    new_emit.extend_from_slice(&em[1..]);
                                    new_emit.push(nx);
                                }
                                if n_probs > 0 {
                                    for (j, &t) in new_emit.iter().enumerate() { sl.probs.push(row_probs(&rows[j.min(n)], t, n_probs)); }
                                }
                                sl.seq.extend_from_slice(&em[..committed]);
                                self.m.register_full_pages(0, &sl.seq);
                                fin = process_emitted(sl, &new_emit, self.tk, &*self.prep, &self.eog, self.m.ctx(), self.opts.test_max_new, 0).or(fin);
                            }
                            self.n_fixups += fixups;
                            self.n_rollbacks += rollbacks;
                            if let Some(f) = fin {
                                self.finish_slot(&mut slots, 0, f, &mut slot0_in_spec, bspec.as_mut())?;
                                state_changed = true;
                            } else {
                                slots[0].as_mut().unwrap().phase = SlotPhase::Decoding { pending: nx };
                            }
                        }
                        SoloAct::PlainDecode => {
                            // Single slot whose draft state is invalid (returned from two or more slots): step with the batch driver, one request
                            let mut req_tok = 0i32;
                            let mut req_pos = 0usize;
                            let mut req_samp = false;
                            {
                                let sl = slots[0].as_mut().unwrap();
                                if sl.resp.req.test_delay_ms > 0 { std::thread::sleep(Duration::from_millis(sl.resp.req.test_delay_ms)); }
                                if let SlotPhase::Decoding { pending } = sl.phase {
                                    sl.seq.push(pending);
                                    req_tok = pending;
                                    req_pos = sl.seq.len() - 1;
                                    req_samp = sl.samp;
                                }
                            }
                            let seq_ref = &slots[0].as_ref().unwrap().seq;
                            let mut nxt = bdec.step(self.m, self.h, &[SlotReq { slot: 0, tok: req_tok, pos: req_pos, seq: seq_ref, sampled: req_samp }])?;
                            batch_hist[1] += 1;
                            let mut tok = nxt.pop().unwrap();
                            let n_probs = slots[0].as_ref().unwrap().resp.req.n_probs;
                            let row: Option<Vec<f32>> = if n_probs > 0 { Some(self.m.verify_logits(self.h, 0)?) } else { None };
                            let mut fixups = 0u64;
                            let fin = {
                                let sl = slots[0].as_mut().unwrap();
                                if sl.seq.len().is_multiple_of(64) { self.m.register_full_pages(0, &sl.seq); }
                                if let Some(g) = sl.resp.grammar.as_mut() {
                                    if !g.allows(&self.prep.gv(), tok) {
                                        fixups += 1;
                                        tok = if req_samp {
                                            let bits = g.mask(&self.prep.gv());
                                            if !bits.iter().any(|&b| b != 0) { bail!("tool-call grammar allows no token"); }
                                            self.m.masked_sample_slot(self.h, 0, Some(0), &bits, sl.seq.len())?
                                        } else {
                                            let r1 = if let Some(ref rw) = row { rw.clone() } else { self.m.verify_logits(self.h, 0)? };
                                            let bits = g.mask(&self.prep.gv());
                                            masked_argmax(&r1, &bits).context("tool-call grammar allows no token")?
                                        };
                                    }
                                    g.accept(&self.prep.gv(), tok)?;
                                }
                                if let Some(ref rw) = row { sl.probs.push(row_probs(rw, tok, n_probs)); }
                                process_emitted(sl, &[tok], self.tk, &*self.prep, &self.eog, self.m.ctx(), self.opts.test_max_new, 0)
                            };
                            self.n_fixups += fixups;
                            if let Some(f) = fin {
                                self.finish_slot(&mut slots, 0, f, &mut slot0_in_spec, bspec.as_mut())?;
                                state_changed = true;
                            } else {
                                slots[0].as_mut().unwrap().phase = SlotPhase::Decoding { pending: tok };
                            }
                        }
                    }
                } else {
                    // Multi-slot path
                    if slot0_in_spec {
                        self.exit_slot0_spec(&mut slots, &mut slot0_in_spec)?;
                    }
                    // 1) Pick Prefilling, Recomputing, or unprepared slot with smallest remaining tokens (SRPF)
                    let any_dec = slots.iter().flatten().any(|sl| {
                        sl.prepared && !sl.is_swapped() && matches!(sl.phase, SlotPhase::EvalLast | SlotPhase::Decoding {..})
                    });
                    if !any_dec {
                        dec_burst_rem = 0;
                    }
                    let mut ran_pf_gpu = false;
                    if dec_burst_rem == 0 {
                        let prefill_s = (0..np).filter_map(|s| {
                            let sl = slots[s].as_ref()?;
                            if sl.is_swapped() { return None; }
                            let rem = if !sl.prepared {
                                sl.resp.req.prompt.len()
                            } else {
                                match &sl.phase {
                                    SlotPhase::Prefilling { at, .. } => sl.resp.req.prompt.len().saturating_sub(1).saturating_sub(*at),
                                    SlotPhase::Recomputing { at, .. } => sl.seq.len().saturating_sub(*at),
                                    _ => return None,
                                }
                            };
                            Some((rem, s))
                        }).min().map(|x| x.1);

                        if let Some(ps) = prefill_s {
                            if !slots[ps].as_ref().unwrap().prepared {
                                let any_other_resident = (0..np).any(|i| i != ps && slots[i].as_ref().map(|sl| !sl.is_swapped()).unwrap_or(false));
                                if self.m.available_pages() < 16 && any_other_resident && !any_dec {
                                    while self.m.available_pages() < 16 {
                                        let Some(v) = self.pick_victim_slot(&slots, Some(ps)) else { break; };
                                        self.swap_out_slot(&mut slots, v, &mut slot0_in_spec, &mut swap_out_count, &mut recompute_count, bspec.as_mut())?;
                                        state_changed = true;
                                    }
                                }
                                if self.m.available_pages() >= 16 || !any_other_resident {
                                    self.prepare_active_slot(&mut slots, ps)?;
                                    state_changed = true;
                                }
                            }
                            if slots[ps].as_ref().map(|sl| sl.prepared && !sl.is_swapped()).unwrap_or(false) {
                                enum PfKind {
                                    Prefill { prompt: Vec<i32>, at: usize, cuts: Vec<(usize, SnapKind)>, cut_idx: usize },
                                    Recompute { seq: Vec<i32>, at: usize, resume: Box<ResumePhase> },
                                }
                                let work = match &slots[ps].as_ref().unwrap().phase {
                                    SlotPhase::Prefilling { at, cuts, cut_idx } => Some(PfKind::Prefill {
                                        prompt: slots[ps].as_ref().unwrap().resp.req.prompt.clone(),
                                        at: *at,
                                        cuts: cuts.clone(),
                                        cut_idx: *cut_idx,
                                    }),
                                    SlotPhase::Recomputing { at, resume } => Some(PfKind::Recompute {
                                        seq: slots[ps].as_ref().unwrap().seq.clone(),
                                        at: *at,
                                        resume: resume.clone(),
                                    }),
                                    _ => None,
                                };
                                if let Some(w) = work {
                                    let chunk = if any_dec { prefill_chunk } else { self.ub.max(1) };
                                    let (end, need) = match &w {
                                        PfKind::Prefill { prompt, at, cuts, cut_idx } => {
                                            let p = prompt.len();
                                            let target = if *cut_idx < cuts.len() { cuts[*cut_idx].0 } else { p - 1 };
                                            let end = (*at + chunk).min(target);
                                            let need = end.div_ceil(crate::core::kvpool::PAGE_TOKENS).saturating_sub(self.m.slot_page_counts(ps).0);
                                            (end, need)
                                        }
                                        PfKind::Recompute { seq, at, .. } => {
                                            let end = (*at + chunk).min(seq.len());
                                            let need = end.div_ceil(crate::core::kvpool::PAGE_TOKENS).saturating_sub(self.m.slot_page_counts(ps).0);
                                            (end, need)
                                        }
                                    };
                                    if need > self.m.available_pages() {
                                        let any_other_resident = (0..np).any(|i| i != ps && slots[i].as_ref().map(|sl| !sl.is_swapped()).unwrap_or(false));
                                        if self.m.slot_page_counts(ps).0 > 0 && any_other_resident {
                                            self.swap_out_slot(&mut slots, ps, &mut slot0_in_spec, &mut swap_out_count, &mut recompute_count, bspec.as_mut())?;
                                            state_changed = true;
                                        } else {
                                            while need > self.m.available_pages() {
                                                let Some(v) = self.pick_victim_slot(&slots, Some(ps)) else { break; };
                                                self.swap_out_slot(&mut slots, v, &mut slot0_in_spec, &mut swap_out_count, &mut recompute_count, bspec.as_mut())?;
                                                state_changed = true;
                                            }
                                        }
                                    }
                                    if slots[ps].as_ref().map(|sl| !sl.is_swapped()).unwrap_or(false) && need <= self.m.available_pages() {
                                        match w {
                                            PfKind::Prefill { prompt, at, cuts, cut_idx } => {
                                                let p = prompt.len();
                                                let (target, kind_opt) = if cut_idx < cuts.len() { (cuts[cut_idx].0, Some(cuts[cut_idx].1)) } else { (p - 1, None) };
                                                if end > at {
                                                    self.m.prefill_ahead(&prompt, end, p - 1);
                                                    self.m.prefill_slot(self.h, ps, at, &prompt[..at], &prompt[at..end], false)?;
                                                    ran_pf_gpu = true;
                                                }
                                                {
                                                    let sl = slots[ps].as_mut().unwrap();
                                                    sl.seq.extend_from_slice(&prompt[at..end]);
                                                    self.m.register_full_pages(ps, &sl.seq);
                                                    let next_idx = if end == target && kind_opt.is_some() { cut_idx + 1 } else { cut_idx };
                                                    sl.phase = if end >= p - 1 {
                                                        SlotPhase::EvalLast
                                                    } else {
                                                        SlotPhase::Prefilling { at: end, cuts, cut_idx: next_idx }
                                                    };
                                                }
                                                if end == target {
                                                    let kind = kind_opt.unwrap_or(SnapKind::End);
                                                    self.pc.take_snapshot_slot(self.m, self.h, ps, &prompt[..end], kind)?;
                                                    self.pc.cur = prompt[..end].to_vec();
                                                }
                                            }
                                            PfKind::Recompute { seq, at, resume } => {
                                                let target = seq.len();
                                                if end > at {
                                                    self.m.prefill_slot(self.h, ps, at, &seq[..at], &seq[at..end], false)?;
                                                    self.m.register_full_pages(ps, &seq[..end]);
                                                    ran_pf_gpu = true;
                                                }
                                                if end >= target {
                                                    let samp_cfg = slots[ps].as_ref().unwrap().resp.req.samp;
                                                    let samp_on = self.m.set_sampling_slot(self.h, ps, &samp_cfg)?;
                                                    if samp_on && matches!(*resume, ResumePhase::Decoding { .. }) {
                                                        self.m.set_hist_slot(self.h, ps, &seq)?;
                                                    }
                                                    let sl = slots[ps].as_mut().unwrap();
                                                    sl.samp = samp_on;
                                                    sl.mtp_valid = self.m.has_mtp();
                                                    sl.phase = resume.into_phase();
                                                } else {
                                                    slots[ps].as_mut().unwrap().phase = SlotPhase::Recomputing { at: end, resume };
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                    if ran_pf_gpu && any_dec {
                        dec_burst_rem = dec_per_chunk;
                    }

                    // 2) Simultaneous batched decode / speculative verify across ALL prepared EvalLast + Decoding slots
                    let mut dec_slots: Vec<usize> = Vec::with_capacity(np);
                    for s in 0..np {
                        let Some(sl) = slots[s].as_ref() else { continue; };
                        if !sl.prepared || sl.is_swapped() { continue; }
                        if matches!(sl.phase, SlotPhase::EvalLast | SlotPhase::Decoding {..}) {
                            dec_slots.push(s);
                        }
                    }
                    let (mut spec_slots, plain_slots): (Vec<usize>, Vec<usize>) = dec_slots.iter().copied().partition(|&s| {
                        let sl = slots[s].as_ref().unwrap();
                        matches!(sl.phase, SlotPhase::Decoding { .. }) && sl.mtp_valid
                    });
                    let max_cli = self.spec.as_ref().map(|s| s.max_draft()).unwrap_or(0).min(2);
                    let mut ran_bspec = false;
                    if bspec.is_some() && plain_slots.is_empty() && !spec_slots.is_empty() && max_cli >= 1 {
                        let max_bmax = (<M::Spec as ServeSpec<M>>::BMAX / spec_slots.len()).saturating_sub(1).min(2);
                        let def_nd = if spec_slots.len() <= 2 { 2 } else { 1 };
                        let mut nd_batch = M::batch_mtp_nd().unwrap_or(def_nd).min(max_bmax).min(max_cli);
                        for &s in &spec_slots {
                            let avail = self.m.ctx().saturating_sub(slots[s].as_ref().unwrap().seq.len() + 1);
                            nd_batch = nd_batch.min(avail);
                        }
                        if nd_batch >= 1 {
                            let calc_spec_need = |ss: &[usize], sls: &[Option<ActiveSlot>], nd_v: usize| -> usize {
                                ss.iter().map(|&s| {
                                    let sl = sls[s].as_ref().unwrap();
                                    (sl.seq.len() + 1 + nd_v).div_ceil(crate::core::kvpool::PAGE_TOKENS)
                                        .saturating_sub(self.m.slot_page_counts(s).0)
                                }).sum()
                            };
                            while !spec_slots.is_empty() && calc_spec_need(&spec_slots, &slots, nd_batch) > self.m.available_pages() {
                                if nd_batch > 1 {
                                    nd_batch = 1;
                                    continue;
                                }
                                let Some(v) = self.pick_victim_slot(&slots, None) else { break; };
                                self.swap_out_slot(&mut slots, v, &mut slot0_in_spec, &mut swap_out_count, &mut recompute_count, bspec.as_mut())?;
                                spec_slots.retain(|&s| s != v);
                                dec_slots.retain(|&s| s != v);
                                state_changed = true;
                            }
                            if !spec_slots.is_empty() && calc_spec_need(&spec_slots, &slots, nd_batch) <= self.m.available_pages() {
                                let max_d = spec_slots.iter().map(|&s| slots[s].as_ref().unwrap().resp.req.test_delay_ms).max().unwrap_or(0);
                                if max_d > 0 { std::thread::sleep(Duration::from_millis(max_d)); }
                                let outs = {
                                    let spec_reqs: Vec<SpecReq> = spec_slots.iter().map(|&s| {
                                        let sl = slots[s].as_ref().unwrap();
                                        let SlotPhase::Decoding { pending } = sl.phase else { unreachable!() };
                                        SpecReq { slot: s, pending, pos: sl.seq.len(), hist: &sl.seq, sampled: sl.samp }
                                    }).collect();
                                    let dh = self.spec.as_ref().and_then(|s| s.draft());
                                    bspec.as_mut().unwrap().round(self.m, self.h, &spec_reqs, nd_batch, dh)?
                                };
                                batch_hist[spec_slots.len().min(4)] += 1;
                                ran_bspec = true;
                                for (&s, out) in spec_slots.iter().zip(outs.into_iter()) {
                                    let n = out.nacc;
                                    let tok_off = out.tok_off;
                                    let mut nx = out.next;
                                    let (n_probs, samp) = {
                                        let sl = slots[s].as_ref().unwrap();
                                        (sl.resp.req.n_probs, sl.samp)
                                    };
                                    let mut rows: Vec<Vec<f32>> = Vec::new();
                                    if n_probs > 0 {
                                        for k in 0..=n { rows.push(self.m.verify_logits(self.h, tok_off + k)?); }
                                    }
                                    let row = |k: usize, rows: &Vec<Vec<f32>>| -> Result<Vec<f32>> {
                                        if k < rows.len() { Ok(rows[k].clone()) } else { self.m.verify_logits(self.h, tok_off + k) }
                                    };
                                    let mut new_emit = Vec::with_capacity(n + 1);
                                    let mut committed = out.emitted.len();
                                    let mut fixups = 0u64;
                                    let mut rollbacks = 0u64;
                                    let mut pending_fixup: Option<(usize, usize)> = None;
                                    let fin = {
                                        let sl = slots[s].as_mut().unwrap();
                                        sl.rec.sp.round(false, out.nd, n);
                                        sl.draft_n += out.nd as u64;
                                        sl.draft_acc += n as u64;
                                        let mut done_gram = false;
                                        if let Some(g) = sl.resp.grammar.as_mut() {
                                            for k in 1..=n {
                                                if g.allows(&self.prep.gv(), out.emitted[k]) {
                                                    g.accept(&self.prep.gv(), out.emitted[k])?;
                                                    new_emit.push(out.emitted[k]);
                                                    if g.g.finished() { committed = k + 1; done_gram = true; break; }
                                                    continue;
                                                }
                                                let t = if samp {
                                                    let bits = g.mask(&self.prep.gv());
                                                    fixups += 1;
                                                    if !bits.iter().any(|&b| b != 0) { bail!("tool-call grammar allows no token"); }
                                                    self.m.masked_sample_slot(self.h, s, Some(tok_off + k - 1), &bits, sl.seq.len() + k)?
                                                } else {
                                                    let rk = row(k - 1, &rows)?;
                                                    let bits = g.mask(&self.prep.gv());
                                                    fixups += 1;
                                                    masked_argmax(&rk, &bits).context("tool-call grammar allows no token")?
                                                };
                                                pending_fixup = Some((n, k - 1));
                                                rollbacks += 1;
                                                g.accept(&self.prep.gv(), t)?;
                                                new_emit.push(t);
                                                committed = k;
                                                nx = t;
                                                done_gram = true;
                                                break;
                                            }
                                            if !done_gram {
                                                if !g.allows(&self.prep.gv(), nx) {
                                                    let bits = g.mask(&self.prep.gv());
                                                    fixups += 1;
                                                    nx = if samp {
                                                        if !bits.iter().any(|&b| b != 0) { bail!("tool-call grammar allows no token"); }
                                                        self.m.masked_sample_slot(self.h, s, Some(tok_off + n), &bits, sl.seq.len() + n + 1)?
                                                    } else {
                                                        let rn = row(n, &rows)?;
                                                        masked_argmax(&rn, &bits).context("tool-call grammar allows no token")?
                                                    };
                                                }
                                                g.accept(&self.prep.gv(), nx)?;
                                                new_emit.push(nx);
                                            }
                                        } else {
                                            new_emit.extend_from_slice(&out.emitted[1..]);
                                            new_emit.push(nx);
                                        }
                                        if n_probs > 0 {
                                            for (j, &t) in new_emit.iter().enumerate() {
                                                sl.probs.push(row_probs(&rows[j.min(n)], t, n_probs));
                                            }
                                        }
                                        sl.seq.extend_from_slice(&out.emitted[..committed]);
                                        self.m.register_full_pages(s, &sl.seq);
                                        process_emitted(sl, &new_emit, self.tk, &*self.prep, &self.eog, self.m.ctx(), self.opts.test_max_new, s)
                                    };
                                    self.n_fixups += fixups;
                                    self.n_rollbacks += rollbacks;
                                    if let Some((n_a, k_k)) = pending_fixup {
                                        bspec.as_mut().unwrap().fixup_slot(self.m, self.h, s, n_a, k_k, samp)?;
                                    }
                                    if let Some(f) = fin {
                                        self.finish_slot(&mut slots, s, f, &mut slot0_in_spec, bspec.as_mut())?;
                                        state_changed = true;
                                    } else {
                                        slots[s].as_mut().unwrap().phase = SlotPhase::Decoding { pending: nx };
                                    }
                                }
                            }
                        }
                    }
                    if !ran_bspec {
                        let calc_need = |ds: &[usize], sls: &[Option<ActiveSlot>]| -> usize {
                            ds.iter().map(|&s| {
                                let sl = sls[s].as_ref().unwrap();
                                let next_len = match sl.phase {
                                    SlotPhase::EvalLast => sl.resp.req.prompt.len(),
                                    SlotPhase::Decoding { .. } => sl.seq.len() + 1,
                                    _ => 0,
                                };
                                next_len.div_ceil(crate::core::kvpool::PAGE_TOKENS).saturating_sub(self.m.slot_page_counts(s).0)
                            }).sum()
                        };
                        while !dec_slots.is_empty() && calc_need(&dec_slots, &slots) > self.m.available_pages() {
                            let Some(v) = self.pick_victim_slot(&slots, None) else { break; };
                            self.swap_out_slot(&mut slots, v, &mut slot0_in_spec, &mut swap_out_count, &mut recompute_count, bspec.as_mut())?;
                            dec_slots.retain(|&s| s != v);
                            state_changed = true;
                        }
                        if let Some(bs) = bspec.as_mut() {
                            for &s in &dec_slots { bs.sync_slot_bank0(self.m, self.h, s)?; }
                        }
                        let mut was_eval: Vec<bool> = Vec::with_capacity(dec_slots.len());
                        for &s in &dec_slots {
                            let sl = slots[s].as_mut().unwrap();
                            match sl.phase {
                                SlotPhase::EvalLast => {
                                    let p = sl.resp.req.prompt.len();
                                    if sl.samp { self.m.set_hist_slot(self.h, s, &sl.resp.req.prompt[..p - 1])?; }
                                    sl.seq.push(sl.resp.req.prompt[p - 1]);
                                    was_eval.push(true);
                                }
                                SlotPhase::Decoding { pending } => {
                                    sl.seq.push(pending);
                                    was_eval.push(false);
                                }
                                _ => unreachable!(),
                            }
                        }
                        if !dec_slots.is_empty() {
                            let max_d = dec_slots.iter().map(|&s| slots[s].as_ref().unwrap().resp.req.test_delay_ms).max().unwrap_or(0);
                            if max_d > 0 { std::thread::sleep(Duration::from_millis(max_d)); }
                            let ingest_mtp = bspec.is_some();
                            let nxt = {
                                let reqs: Vec<SlotReq> = dec_slots.iter().map(|&s| {
                                    let sl = slots[s].as_ref().unwrap();
                                    SlotReq {
                                        slot: s,
                                        tok: *sl.seq.last().unwrap(),
                                        pos: sl.seq.len() - 1,
                                        seq: &sl.seq,
                                        sampled: sl.samp,
                                    }
                                }).collect();
                                bdec.step_opt(self.m, self.h, &reqs, ingest_mtp)?
                            };
                            batch_hist[dec_slots.len().min(4)] += 1;
                            for (row_idx, &s) in dec_slots.iter().enumerate() {
                                let is_ev = was_eval[row_idx];
                                let mut tok = nxt[row_idx];
                                let (n_probs, samp) = {
                                    let sl = slots[s].as_ref().unwrap();
                                    (sl.resp.req.n_probs, sl.samp)
                                };
                                let row: Option<Vec<f32>> = if n_probs > 0 { Some(self.m.verify_logits(self.h, row_idx)?) } else { None };
                                let mut fixups = 0u64;
                                let fin = {
                                    let sl = slots[s].as_mut().unwrap();
                                    sl.mtp_valid = ingest_mtp && (is_ev || sl.mtp_valid);
                                    if sl.seq.len().is_multiple_of(64) { self.m.register_full_pages(s, &sl.seq); }
                                    if is_ev {
                                        sl.prep_ms = sl.t_req.elapsed().as_secs_f64() * 1e3;
                                        sl.t_gen = Some(Instant::now());
                                        self.pc.cur = sl.seq.clone();
                                        if std::mem::take(&mut sl.force_tc) {
                                            if let Some(g) = sl.resp.grammar.as_ref() {
                                                if tok != self.prep.tool_token() && g.allows(&self.prep.gv(), self.prep.tool_token()) {
                                                    tok = self.prep.tool_token();
                                                    fixups += 1;
                                                }
                                            }
                                        }
                                        state_changed = true;
                                    }
                                    if let Some(g) = sl.resp.grammar.as_mut() {
                                        if !g.allows(&self.prep.gv(), tok) {
                                            fixups += 1;
                                            tok = if samp {
                                                let bits = g.mask(&self.prep.gv());
                                                if !bits.iter().any(|&b| b != 0) { bail!("tool-call grammar allows no token"); }
                                                self.m.masked_sample_slot(self.h, s, Some(row_idx), &bits, sl.seq.len())?
                                            } else {
                                                let rw = if let Some(ref r1) = row { r1.clone() } else { self.m.verify_logits(self.h, row_idx)? };
                                                let bits = g.mask(&self.prep.gv());
                                                masked_argmax(&rw, &bits).context("tool-call grammar allows no token")?
                                            };
                                        }
                                        g.accept(&self.prep.gv(), tok)?;
                                    }
                                    if let Some(ref rw) = row { sl.probs.push(row_probs(rw, tok, n_probs)); }
                                    process_emitted(sl, &[tok], self.tk, &*self.prep, &self.eog, self.m.ctx(), self.opts.test_max_new, s)
                                };
                                self.n_fixups += fixups;
                                if let Some(f) = fin {
                                    self.finish_slot(&mut slots, s, f, &mut slot0_in_spec, bspec.as_mut())?;
                                    state_changed = true;
                                } else {
                                    slots[s].as_mut().unwrap().phase = SlotPhase::Decoding { pending: tok };
                                }
                            }
                        }
                    }
                    if ran_bspec || !dec_slots.is_empty() {
                        dec_burst_rem = dec_burst_rem.saturating_sub(1);
                    }
                }
                Ok(())
            })();

            if let Err(err) = step_res {
                fatal_step = Some(err);
            }
            if let Some(err) = fatal_step {
                self.n_err += 1;
                println!("request error (multi-slot): {err:#}");
                let body = err_of(500, &format!("{err:#}"));
                for sl_opt in &mut slots {
                    if let Some(mut sl) = sl_opt.take() {
                        let freed_hp = sl.take_swap_hpages();
                        if !freed_hp.is_empty() { self.pc.hfree.extend(freed_hp); }
                        sl.resp.tx.send(Out::Done(500, body.clone())).ok();
                    }
                }
                self.sh.state.store(FATAL, Ordering::SeqCst);
                println!("xtx serve: GPU unusable after the error, exiting (restart the container)");
                std::thread::sleep(Duration::from_millis(500));
                self.h.drain(EXIT_WAIT);
                std::process::exit(3);
            }

            if state_changed || slots.iter().all(|s| s.is_none()) || last_pub.elapsed() >= Duration::from_millis(100) {
                publish_telemetry(self, &slots, slot0_in_spec, swap_out_count, swap_in_count, recompute_count, &batch_hist);
                last_pub = Instant::now();
            }
        }
        bdec.destroy(self.h)?;
        if let Some(bs) = bspec { bs.destroy(self.h)?; }
        Ok(())
    }
}


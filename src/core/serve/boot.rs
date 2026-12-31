//! Start-up helpers of a model's `serve` function that do not depend on the model: the HTTP listener thread and the
//! allocation of the prompt cache (device snapshots, then the pinned host pages). The model calls them at the place in
//! its load sequence where the old inline code was, so the order of the allocations is unchanged.
use crate::core::hip::{DevBuf, Hip};
use crate::core::serve::cache::{PromptCache, PromptKv, Snap, HPAGE};
use crate::core::serve::hsnap::{HostSnaps, STAMP};
use crate::core::serve::http::{handle_conn, AnchorCfg, Job, Shared, SnapKind};
use anyhow::{Context, Result};
use std::net::TcpListener;
use std::sync::mpsc::Sender;
use std::sync::Arc;
use std::time::Instant;

/// Bind `host:port` and accept connections on a thread (one thread per connection); jobs go to `jtx`.
pub(crate) fn spawn_listener(host: &str, port: u16, sh: &Arc<Shared>, jtx: Sender<Job>) -> Result<()> {
    let listener = TcpListener::bind((host, port)).with_context(|| format!("bind {host}:{port}"))?;
    let sh = sh.clone();
    std::thread::spawn(move || {
        for st in listener.incoming().flatten() {
            let (tx, sh) = (jtx.clone(), sh.clone());
            std::thread::spawn(move || { let _ = handle_conn(st, tx, sh); });
        }
    });
    Ok(())
}

/// Allocate the device snapshot pool (as many as fit in `budget` MB after the model plan `plan_mb`) and the pinned host
/// pages of the RAM cache. `page_b`: bytes of one KV page (0 without a paged pool); `snap_desc` and `kv_desc` name the
/// model's state and cache regions in the log line. Returns the cache, the snapshot count, MB per snapshot and the KV
/// bytes per token.
#[allow(clippy::too_many_arguments)]
pub(crate) fn alloc_prompt_cache<M: PromptKv>(m: &M, h: &Hip, page_b: usize, plan_mb: usize, budget: usize, nsnap: usize, cache_ram: usize, ac: AnchorCfg,
                                              im_start: Option<i32>, log: bool, snap_desc: &str, kv_desc: &str) -> Result<(PromptCache, usize, f64, f64)> {
    let snap_bytes: usize = m.state_regions().iter().map(|r| r.1).sum();
    let snap_total_bytes = snap_bytes + page_b;
    let room = budget.saturating_sub(plan_mb) << 20;
    let nsnap = if nsnap * snap_total_bytes > room { let k = room / snap_total_bytes.max(1); println!("prompt cache: --snapshots {nsnap} does not fit --budget-mb {budget}: {k}"); k } else { nsnap };
    let mut snaps = vec![];
    for _ in 0..nsnap {
        let tail_kv = if page_b > 0 { Some(h.alloc(page_b)?) } else { None };
        snaps.push(Snap { pos: 0, valid: false, buf: h.alloc(snap_bytes)?, tail_kv, toks: vec![], used: 0, kind: SnapKind::End });
    }
    let snap_mb = snap_bytes as f64 / 1048576.0;
    let kv_tok = m.kv_regions(1024).iter().map(|r| r.1).sum::<usize>() as f64 / 1024.0;
    println!("prompt cache: {nsnap} device snapshots x {snap_mb:.1} MB = {:.1} MB VRAM ({snap_desc}); host RAM cache {cache_ram} MB \
              ({kv_desc} {:.1} KB per token + {snap_mb:.1} MB state per entry); anchors {}", nsnap as f64 * snap_mb, kv_tok / 1024.0,
             if ac.on { "on" } else { "off" });
    // host prompt cache pages: at most --cache-ram MB minus 1/64 (the token lists: 4 B per token, < 1/64 of the >= 256 B
    // per token of the pages), so the allocated pages + the token lists stay <= --cache-ram MB (hard cap)
    let host_pages_max = if cache_ram > 0 && kv_tok >= 256.0 { ((cache_ram << 20) - ((cache_ram << 20) >> 6)) / HPAGE } else { 0 };
    let t = Instant::now();
    let hpages: Vec<DevBuf> = (0..host_pages_max).map(|_| h.host_pinned(HPAGE)).collect::<Result<_>>()?;
    if host_pages_max > 0 { println!("prompt cache: {} MB of pinned host RAM ({host_pages_max} pages) in {:.0} ms", host_pages_max * HPAGE >> 20, t.elapsed().as_secs_f64() * 1e3); }
    let mut hs = HostSnaps::default();
    if ac.host_snaps > 0 {
        if !(m.tiered() && m.paged()) { anyhow::bail!("--snapshots-host: this model has no K/V tiers"); }
        let t = Instant::now();
        let bufs: Vec<DevBuf> = (0..ac.host_snaps).map(|_| h.host_pinned(snap_total_bytes + STAMP)).collect::<Result<_>>()?;
        hs = HostSnaps::new(bufs, snap_total_bytes);
        println!("prompt cache: {} host snapshots, {} MB of pinned host RAM in {:.0} ms", hs.len(), hs.bytes() >> 20, t.elapsed().as_secs_f64() * 1e3);
    }
    let mut pc = PromptCache::new(snaps, hpages, host_pages_max, cache_ram << 20, ac, im_start, snap_mb, log);
    pc.hs = hs;
    Ok((pc, nsnap, snap_mb, kv_tok))
}

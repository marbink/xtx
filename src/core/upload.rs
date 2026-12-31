//! Weight upload with overlapped disk reads and device copies: reader threads fill a ring of pinned buffers while the device
//! copies the buffers that are full. The order of the copies does not matter, each one has its own destination.
use crate::core::gguf::Gguf;
use crate::core::hip::{DevBuf, Event, Hip};
use anyhow::{anyhow, Context, Result};
use std::collections::VecDeque;
use std::ffi::c_void;
use std::fs::File;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::mpsc::{channel, TryRecvError};
use std::sync::Mutex;

/// size of one pinned buffer, buffers of the ring, reader threads
const CHUNK: usize = 16 << 20;
const RING: usize = 8;
const READERS: usize = 6;

/// `len` bytes of tensor `tensor` from byte `from` on go to the device address `dst`
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Piece { pub dst: usize, pub tensor: usize, pub from: usize, pub len: usize }

/// The pieces cut and packed into buffers of at most `chunk` bytes, in order.
fn pack(pieces: &[Piece], chunk: usize) -> Vec<Vec<Piece>> {
    let (mut out, mut cur, mut fill) = (vec![], vec![], 0);
    for p in pieces {
        let mut o = 0;
        while o < p.len {
            if fill == chunk { out.push(std::mem::take(&mut cur)); fill = 0; }
            let n = (p.len - o).min(chunk - fill);
            cur.push(Piece { dst: p.dst + o, tensor: p.tensor, from: p.from + o, len: n });
            o += n;
            // the next piece starts at a multiple of 64 bytes of the buffer
            fill = (fill + n).next_multiple_of(64).min(chunk);
        }
    }
    if !cur.is_empty() { out.push(cur); }
    out
}
/// offsets of the pieces of one buffer
fn offsets(job: &[Piece]) -> impl Iterator<Item = (usize, &Piece)> {
    let mut o = 0;
    job.iter().map(move |p| { let at = o; o = (o + p.len).next_multiple_of(64); (at, p) })
}

/// Reads all the pieces from the model files and copies them to the device; returns after the last copy.
pub fn upload(h: &Hip, g: &Gguf, files: &[File], pieces: &[Piece]) -> Result<()> {
    let jobs = pack(pieces, CHUNK);
    let ring: Vec<DevBuf> = (0..RING.min(jobs.len())).map(|_| h.host_pinned(CHUNK)).collect::<Result<_>>()?;
    let evs: Vec<Event> = ring.iter().map(|_| h.event()).collect::<Result<_>>()?;
    let host: Vec<usize> = ring.iter().map(|b| b.ptr as usize).collect();
    let (next, stop) = (AtomicUsize::new(0), AtomicBool::new(false));
    let (free_tx, free_rx) = channel::<usize>();
    let free_rx = Mutex::new(free_rx);
    for b in 0..ring.len() { free_tx.send(b).unwrap(); }
    let (full_tx, full_rx) = channel::<(usize, usize, Result<()>)>();
    let res = std::thread::scope(|s| -> Result<()> {
        // dropped on every way out of this closure, so that waiting readers end
        let free_tx = free_tx;
        for _ in 0..READERS.min(ring.len()) {
            let (full_tx, free_rx, next, stop, jobs, host) = (full_tx.clone(), &free_rx, &next, &stop, &jobs, &host);
            s.spawn(move || loop {
                let Ok(b) = free_rx.lock().unwrap().recv() else { return };
                let i = next.fetch_add(1, Ordering::SeqCst);
                if i >= jobs.len() || stop.load(Ordering::SeqCst) { return; }
                let r = offsets(&jobs[i]).try_for_each(|(o, p)| {
                    // SAFETY: buffer `b` belongs to this thread until it is sent on, and `pack` keeps every piece inside CHUNK
                    let dst = unsafe { std::slice::from_raw_parts_mut((host[b] + o) as *mut u8, p.len) };
                    g.read_tensor(files, &g.tensors[p.tensor], p.from, dst)
                });
                if full_tx.send((i, b, r)).is_err() { return; }
            });
        }
        drop(full_tx);
        let mut busy: VecDeque<usize> = VecDeque::new();
        let mut run = || -> Result<()> {
            for _ in 0..jobs.len() {
                let (i, b, r) = loop {
                    match full_rx.try_recv() {
                        Ok(x) => break x,
                        Err(TryRecvError::Disconnected) => return Err(anyhow!("the readers of the weights ended early")),
                        // nothing is read yet: give the oldest copied buffer back, or wait for a reader
                        Err(TryRecvError::Empty) => match busy.pop_front() {
                            Some(b) => { h.event_sync(&evs[b])?; let _ = free_tx.send(b); }
                            None => break full_rx.recv().context("the readers of the weights ended early")?,
                        },
                    }
                };
                r?;
                for (o, p) in offsets(&jobs[i]) { h.h2d_async(p.dst as *mut c_void, (host[b] + o) as *mut c_void, p.len)?; }
                h.record(&evs[b])?;
                busy.push_back(b);
                while let Some(&b) = busy.front() {
                    if !h.event_done(&evs[b])? { break; }
                    busy.pop_front();
                    let _ = free_tx.send(b);
                }
            }
            Ok(())
        };
        let r = run();
        stop.store(true, Ordering::SeqCst);
        r
    });
    // the copies must be over before the buffers go away, also after an error
    let sync = h.stream_sync();
    for b in ring { h.host_free(b)?; }
    res.and(sync)
}

/// `XTX_VERIFY_LOAD=1`: reads every piece back from the device and compares it with the file; returns the bytes compared.
pub fn verify(h: &Hip, g: &Gguf, files: &[File], pieces: &[Piece]) -> Result<usize> {
    let (mut a, mut b, mut total) = (vec![0u8; CHUNK], vec![0u8; CHUNK], 0);
    for job in pack(pieces, CHUNK) {
        for p in &job {
            g.read_tensor(files, &g.tensors[p.tensor], p.from, &mut a[..p.len])?;
            h.d2h_ptr(&mut b[..p.len], p.dst as *mut c_void)?;
            if a[..p.len] != b[..p.len] { return Err(anyhow!("tensor {} differs on the device (from byte {})", g.tensors[p.tensor].name, p.from)); }
            total += p.len;
        }
    }
    Ok(total)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn pack_covers_every_byte_once() {
        let ps = [(1000, 0, 0, 10), (5000, 1, 7, 300), (9000, 2, 0, 64), (20000, 3, 1, 0), (30000, 4, 0, 259)].map(|(dst, tensor, from, len)| Piece { dst, tensor, from, len });
        for chunk in [64, 128, 192, 1024] {
            let jobs = pack(&ps, chunk);
            let mut seen = std::collections::BTreeMap::new();
            for j in &jobs {
                let mut end = 0;
                for (o, p) in offsets(j) {
                    assert!(o >= end && o % 64 == 0 && o + p.len <= chunk);
                    end = o + p.len;
                    for k in 0..p.len { assert!(seen.insert(p.dst + k, (p.tensor, p.from + k)).is_none()); }
                }
            }
            assert_eq!(seen.len(), ps.iter().map(|p| p.len).sum::<usize>());
            for p in ps { for k in 0..p.len { assert_eq!(seen[&(p.dst + k)], (p.tensor, p.from + k)); } }
        }
    }
}

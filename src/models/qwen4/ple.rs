//! Qwen4 PLE host gather (docs/QWEN4.md section 5): the 16 table rows of a token (72-byte IQ4_NL rows of a 10.7 GiB
//! table in the second split) are read with buffered pread, so the page cache keeps the hot rows. Every row is first
//! tried with preadv2(RWF_NOWAIT) (served only if the page is cached: ~1 us, no blocking); the misses go to a pool of
//! reader threads that issue blocking preads in parallel (queue depth = the number of misses, <= 16). No mmap faults
//! (kernel readahead made a cold fault cost ~9.5 ms per token in ple-bench).
use crate::core::gguf::{Gguf, PLE_TABLE};
use crate::models::qwen4::hparams::Hp;
use anyhow::{bail, Context, Result};
use std::os::unix::io::AsRawFd;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::{Arc, Mutex};

#[repr(C)]
struct IoVec { base: *mut u8, len: usize }
extern "C" {
    fn preadv2(fd: i32, iov: *const IoVec, iovcnt: i32, offset: i64, flags: i32) -> isize;
    fn pread(fd: i32, buf: *mut u8, count: usize, offset: i64) -> isize;
    fn posix_fadvise(fd: i32, offset: i64, len: i64, advice: i32) -> i32;
}
const RWF_NOWAIT: i32 = 0x8;
const POSIX_FADV_DONTNEED: i32 = 4;

/// XTX_Q4_PLE_PF (default on, 0 = off): parallel + within-chunk deduplicated + offset-sorted
/// work-stealing prefill PLE gather with Layer-0 overlap and pinned async H2D.
pub fn ple_pf_on() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("XTX_Q4_PLE_PF").map(|v| v != "0").unwrap_or(true))
}

struct StealWork {
    items: Vec<(i64, usize)>,
    next: AtomicUsize,
}

enum Job {
    One { off: i64, dst: usize, len: usize },
    Steal { work: Arc<StealWork>, len: usize },
}

pub struct Gather {
    file: std::fs::File,
    base: u64,
    pub row_bytes: usize,
    pub nrows: u64,
    pub table_bytes: u64,
    jobs: Vec<Sender<Job>>,
    done: Mutex<Receiver<Result<(), String>>>,
    rr: AtomicUsize,
    nowait: std::sync::atomic::AtomicBool,
    /// rows served from the page cache (RWF_NOWAIT) / read by the pool
    pub hits: AtomicU64,
    pub misses: AtomicU64,
}

impl Gather {
    pub fn new(g: &Gguf, path: &str, hp: &Hp) -> Result<Self> {
        let t = g.tensor(PLE_TABLE).context("no PLE table")?;
        if t.qtype != crate::core::gguf::QType::IQ4NL || t.dims[0] as usize != hp.ple_dim { bail!("PLE table: IQ4_NL [{}, n] expected", hp.ple_dim); }
        let row_bytes = hp.ple_dim / 32 * 18;
        let fp = g.file_path(t, path).to_string();
        let base = if t.file == 0 { g.data_start } else { g.extra[t.file - 1].2 } as u64 + t.offset;
        let file = std::fs::File::open(&fp).with_context(|| format!("open {fp}"))?;
        let nt: usize = std::env::var("XTX_PLE_THREADS").ok().and_then(|v| v.parse().ok()).unwrap_or(16).max(1);
        let (dtx, drx) = channel::<Result<(), String>>();
        let mut jobs = vec![];
        for _ in 0..nt {
            let (tx, rx) = channel::<Job>();
            let fd = file.as_raw_fd();
            let dtx = dtx.clone();
            std::thread::spawn(move || {
                for j in rx {
                    match j {
                        Job::One { off, dst, len } => {
                            let r = unsafe { pread(fd, dst as *mut u8, len, off) };
                            let _ = dtx.send(if r == len as isize { Ok(()) } else { Err(format!("PLE pread at {} returned {r}", off)) });
                        }
                        Job::Steal { work, len } => {
                            let n = work.items.len();
                            let mut err = None;
                            loop {
                                let i0 = work.next.fetch_add(32, Ordering::Relaxed);
                                if i0 >= n { break; }
                                let i1 = (i0 + 32).min(n);
                                for &(off, dst) in &work.items[i0..i1] {
                                    let r = unsafe { pread(fd, dst as *mut u8, len, off) };
                                    if r != len as isize && err.is_none() {
                                        err = Some(format!("PLE pread at {off} returned {r}"));
                                    }
                                }
                            }
                            let _ = dtx.send(match err { Some(e) => Err(e), None => Ok(()) });
                        }
                    }
                }
            });
            jobs.push(tx);
        }
        println!("q4: PLE table {} rows x {row_bytes} B in {fp} (offset {base}), host gather: preadv2 RWF_NOWAIT + {nt} reader threads",
                 t.dims[1]);
        Ok(Gather { file, base, row_bytes, nrows: t.dims[1], table_bytes: t.n_bytes(), jobs, done: Mutex::new(drx),
                    rr: AtomicUsize::new(0), nowait: std::sync::atomic::AtomicBool::new(true), hits: AtomicU64::new(0), misses: AtomicU64::new(0) })
    }

    /// Non-blocking submit of one token's PLE rows (last token of `seq` -> `dst`, `heads * row_bytes`).
    /// Cached rows complete inline via `preadv2(RWF_NOWAIT)`; misses are enqueued on the reader pool.
    /// Returns the number of pool jobs submitted (caller must pass the sum to `wait_submitted`).
    pub fn submit_token(&self, hp: &Hp, seq: &[i32], dst: &mut [u8]) -> Result<usize> {
        let n = seq.len();
        let np = hp.ple_ngram - 1;
        let (mut prev, mut rbuf) = ([0i64; 8], [0u32; 64]);
        for k in 0..np { let i = n as i64 - 1 - np as i64 + k as i64; prev[k] = if i < 0 { -1 } else { seq[i as usize] as i64 }; }
        let rows = &mut rbuf[..hp.ple_heads()];
        hp.ple_rows_into(seq[n - 1] as i64, &prev[..np], rows);
        let rb = self.row_bytes;
        if dst.len() < rows.len() * rb { bail!("PLE gather buffer too small"); }
        let fd = self.file.as_raw_fd();
        let mut pending = 0usize;
        for (h, &r) in rows.iter().enumerate() {
            if r as u64 >= self.nrows {
                let _ = self.wait_submitted(pending);
                bail!("PLE row {r} out of range");
            }
            let off = (self.base + r as u64 * rb as u64) as i64;
            let d = &mut dst[h * rb..(h + 1) * rb];
            if self.nowait.load(Ordering::Relaxed) {
                let iov = IoVec { base: d.as_mut_ptr(), len: rb };
                let got = unsafe { preadv2(fd, &iov, 1, off, RWF_NOWAIT) };
                if got == rb as isize { self.hits.fetch_add(1, Ordering::Relaxed); continue; }
                if got < 0 {
                    let e = std::io::Error::last_os_error().raw_os_error().unwrap_or(0);
                    if e != 11 { self.nowait.store(false, Ordering::Relaxed); }   // EAGAIN = not cached; anything else: unsupported
                }
            }
            self.misses.fetch_add(1, Ordering::Relaxed);
            let slot = self.rr.fetch_add(1, Ordering::Relaxed) % self.jobs.len();
            if self.jobs[slot].send(Job::One { off, dst: d.as_mut_ptr() as usize, len: rb }).is_err() {
                let _ = self.wait_submitted(pending);
                bail!("PLE reader gone");
            }
            pending += 1;
        }
        Ok(pending)
    }

    /// Wait for `pending` jobs previously returned by `submit_token`.
    pub fn wait_submitted(&self, pending: usize) -> Result<()> {
        if pending == 0 { return Ok(()); }
        let done = self.done.lock().unwrap();
        let mut first_err: Option<String> = None;
        for _ in 0..pending {
            match done.recv() {
                Ok(Ok(())) => {}
                Ok(Err(e)) => { if first_err.is_none() { first_err = Some(e); } }
                Err(_) => { if first_err.is_none() { first_err = Some("PLE reader gone".into()); } }
            }
        }
        match first_err { Some(e) => Err(anyhow::Error::msg(e)), None => Ok(()) }
    }

    /// rows of the last token of `seq` (its n-gram history = the preceding tokens of seq) -> dst (heads x row_bytes)
    pub fn gather(&self, hp: &Hp, seq: &[i32], dst: &mut [u8]) -> Result<()> {
        let pending = self.submit_token(hp, seq, dst)?;
        self.wait_submitted(pending)
    }

    /// rows of the tokens seq[start..start + n] (each with its own history in seq) -> dst (n x heads x row_bytes); all
    /// misses of the batch are read in parallel by the pool (queue depth up to 16 x n)
    pub fn gather_many(&self, hp: &Hp, seq: &[i32], start: usize, n: usize, dst: &mut [u8]) -> Result<()> {
        let rb = self.row_bytes;
        let per = 16 * rb;
        if dst.len() < n * per { bail!("PLE gather buffer too small"); }
        let mut pending = 0usize;
        for i in 0..n {
            match self.submit_token(hp, &seq[..start + i + 1], &mut dst[i * per..(i + 1) * per]) {
                Ok(p) => pending += p,
                Err(e) => { let _ = self.wait_submitted(pending); return Err(e); }
            }
        }
        self.wait_submitted(pending)
    }

    /// Gather the final token's PLE rows for `seqs.len()` independent sequences concurrently via the reader pool.
    pub fn gather_batch(&self, hp: &Hp, seqs: &[&[i32]], dst: &mut [u8]) -> Result<()> {
        let rb = self.row_bytes;
        let per = 16 * rb;
        if dst.len() < seqs.len() * per { bail!("PLE gather buffer too small"); }
        let mut pending = 0usize;
        for (i, seq) in seqs.iter().enumerate() {
            match self.submit_token(hp, seq, &mut dst[i * per..(i + 1) * per]) {
                Ok(p) => pending += p,
                Err(e) => { let _ = self.wait_submitted(pending); return Err(e); }
            }
        }
        self.wait_submitted(pending)
    }

    /// Parallel + within-chunk deduplicated + offset-sorted work-stealing gather for prefill chunks (bit-identical to `gather_many`).
    pub fn gather_many_fast(&self, hp: &Hp, seq: &[i32], start: usize, n: usize, dst: &mut [u8]) -> Result<()> {
        if n < 32 || !ple_pf_on() {
            return self.gather_many(hp, seq, start, n, dst);
        }
        let rb = self.row_bytes;
        let nh = hp.ple_heads();
        let per = 16 * rb;
        if dst.len() < n * per { bail!("PLE gather buffer too small"); }
        let np = hp.ple_ngram - 1;
        let total = n * nh;
        let cap = (total * 2).next_power_of_two();
        let mask = cap - 1;
        let mut tab = vec![(u32::MAX, 0u32); cap];
        let mut items: Vec<(i64, usize)> = Vec::with_capacity(total);
        let mut dups: Vec<(u32, u32)> = Vec::new();
        let dst_base = dst.as_mut_ptr() as usize;
        let (mut prev, mut rbuf) = ([0i64; 8], [0u32; 64]);
        for i in 0..n {
            let e = start + i + 1;
            for k in 0..np { let j = e as i64 - 1 - np as i64 + k as i64; prev[k] = if j < 0 { -1 } else { seq[j as usize] as i64 }; }
            let rows = &mut rbuf[..nh];
            hp.ple_rows_into(seq[e - 1] as i64, &prev[..np], rows);
            let tok_off = i * per;
            for (hh, &r) in rows.iter().enumerate() {
                if r as u64 >= self.nrows { bail!("PLE row {r} out of range"); }
                let dst_off = (tok_off + hh * rb) as u32;
                let mut hidx = (r.wrapping_mul(0x9e37_79b1) as usize) & mask;
                loop {
                    let (k, first_off) = tab[hidx];
                    if k == u32::MAX {
                        tab[hidx] = (r, dst_off);
                        let off = (self.base + r as u64 * rb as u64) as i64;
                        items.push((off, dst_base + dst_off as usize));
                        break;
                    }
                    if k == r {
                        dups.push((dst_off, first_off));
                        break;
                    }
                    hidx = (hidx + 1) & mask;
                }
            }
        }
        items.sort_unstable_by_key(|x| x.0);
        let nt = self.jobs.len().min(items.len().div_ceil(32));
        let work = Arc::new(StealWork { items, next: AtomicUsize::new(0) });
        let mut sent = 0usize;
        for wi in 0..nt {
            if self.jobs[wi].send(Job::Steal { work: Arc::clone(&work), len: rb }).is_err() {
                let _ = self.wait_submitted(sent);
                bail!("PLE reader gone");
            }
            sent += 1;
        }
        self.wait_submitted(sent)?;
        for (dst_off, src_off) in dups {
            let (d, s) = (dst_off as usize, src_off as usize);
            dst.copy_within(s..s + rb, d);
        }
        Ok(())
    }

    /// drop the table's pages from the page cache (POSIX_FADV_DONTNEED; read-only file, no privileges needed) so the next
    /// gathers are cold
    pub fn evict(&self) -> Result<()> {
        let r = unsafe { posix_fadvise(self.file.as_raw_fd(), self.base as i64, self.table_bytes as i64, POSIX_FADV_DONTNEED) };
        if r != 0 { bail!("posix_fadvise DONTNEED failed: {r}"); }
        Ok(())
    }
    pub fn stats(&self) -> (u64, u64) { (self.hits.load(Ordering::Relaxed), self.misses.load(Ordering::Relaxed)) }
    pub fn reset_stats(&self) { self.hits.store(0, Ordering::Relaxed); self.misses.store(0, Ordering::Relaxed); }
}

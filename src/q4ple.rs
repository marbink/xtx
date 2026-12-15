//! Qwen4 PLE host gather (docs/QWEN4.md section 5): the 16 table rows of a token (72-byte IQ4_NL rows of a 10.7 GiB
//! table in the second split) are read with buffered pread, so the page cache keeps the hot rows. Every row is first
//! tried with preadv2(RWF_NOWAIT) (served only if the page is cached: ~1 us, no blocking); the misses go to a pool of
//! reader threads that issue blocking preads in parallel (queue depth = the number of misses, <= 16). No mmap faults
//! (kernel readahead made a cold fault cost ~9.5 ms per token in ple-bench).
use crate::gguf::{Gguf, PLE_TABLE};
use crate::qwen4::Hp;
use anyhow::{bail, Context, Result};
use std::os::unix::io::AsRawFd;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::Mutex;

#[repr(C)]
struct IoVec { base: *mut u8, len: usize }
extern "C" {
    fn preadv2(fd: i32, iov: *const IoVec, iovcnt: i32, offset: i64, flags: i32) -> isize;
    fn pread(fd: i32, buf: *mut u8, count: usize, offset: i64) -> isize;
    fn posix_fadvise(fd: i32, offset: i64, len: i64, advice: i32) -> i32;
}
const RWF_NOWAIT: i32 = 0x8;
const POSIX_FADV_DONTNEED: i32 = 4;

struct Job { off: i64, dst: usize, len: usize }

pub struct Gather {
    file: std::fs::File,
    base: u64,
    pub row_bytes: usize,
    pub nrows: u64,
    pub table_bytes: u64,
    jobs: Vec<Sender<Job>>,
    done: Mutex<Receiver<Result<(), String>>>,
    nowait: std::sync::atomic::AtomicBool,
    /// rows served from the page cache (RWF_NOWAIT) / read by the pool
    pub hits: AtomicU64,
    pub misses: AtomicU64,
}

impl Gather {
    pub fn new(g: &Gguf, path: &str, hp: &Hp) -> Result<Self> {
        let t = g.tensor(PLE_TABLE).context("no PLE table")?;
        if t.qtype != crate::gguf::QType::IQ4NL || t.dims[0] as usize != hp.ple_dim { bail!("PLE table: IQ4_NL [{}, n] expected", hp.ple_dim); }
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
                    let r = unsafe { pread(fd, j.dst as *mut u8, j.len, j.off) };
                    let _ = dtx.send(if r == j.len as isize { Ok(()) } else { Err(format!("PLE pread at {} returned {r}", j.off)) });
                }
            });
            jobs.push(tx);
        }
        println!("q4: PLE table {} rows x {row_bytes} B in {fp} (offset {base}), host gather: preadv2 RWF_NOWAIT + {nt} reader threads",
                 t.dims[1]);
        Ok(Gather { file, base, row_bytes, nrows: t.dims[1], table_bytes: t.n_bytes(), jobs, done: Mutex::new(drx),
                    nowait: std::sync::atomic::AtomicBool::new(true), hits: AtomicU64::new(0), misses: AtomicU64::new(0) })
    }

    /// rows of the last token of `seq` (its n-gram history = the preceding tokens of seq) -> dst (heads x row_bytes)
    pub fn gather(&self, hp: &Hp, seq: &[i32], dst: &mut [u8]) -> Result<()> {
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
            if r as u64 >= self.nrows { bail!("PLE row {r} out of range"); }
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
            self.jobs[pending % self.jobs.len()].send(Job { off, dst: d.as_mut_ptr() as usize, len: rb }).map_err(|_| anyhow::anyhow!("PLE reader gone"))?;
            pending += 1;
        }
        let done = self.done.lock().unwrap();
        for _ in 0..pending { done.recv()?.map_err(anyhow::Error::msg)?; }
        Ok(())
    }

    /// rows of the tokens seq[start..start + n] (each with its own history in seq) -> dst (n x heads x row_bytes); all
    /// misses of the batch are read in parallel by the pool (queue depth up to 16 x n)
    pub fn gather_many(&self, hp: &Hp, seq: &[i32], start: usize, n: usize, dst: &mut [u8]) -> Result<()> {
        let rb = self.row_bytes;
        let per = 16 * rb;
        if dst.len() < n * per { bail!("PLE gather buffer too small"); }
        let fd = self.file.as_raw_fd();
        let np = hp.ple_ngram - 1;
        let mut pending = 0usize;
        for i in 0..n {
            let e = start + i + 1;
            let (mut prev, mut rbuf) = ([0i64; 8], [0u32; 64]);
            for k in 0..np { let j = e as i64 - 1 - np as i64 + k as i64; prev[k] = if j < 0 { -1 } else { seq[j as usize] as i64 }; }
            let rows = &mut rbuf[..hp.ple_heads()];
            hp.ple_rows_into(seq[e - 1] as i64, &prev[..np], rows);
            for (hh, &r) in rows.iter().enumerate() {
                if r as u64 >= self.nrows { bail!("PLE row {r} out of range"); }
                let off = (self.base + r as u64 * rb as u64) as i64;
                let d = &mut dst[i * per + hh * rb..i * per + (hh + 1) * rb];
                if self.nowait.load(Ordering::Relaxed) {
                    let iov = IoVec { base: d.as_mut_ptr(), len: rb };
                    let got = unsafe { preadv2(fd, &iov, 1, off, RWF_NOWAIT) };
                    if got == rb as isize { self.hits.fetch_add(1, Ordering::Relaxed); continue; }
                    if got < 0 {
                        let er = std::io::Error::last_os_error().raw_os_error().unwrap_or(0);
                        if er != 11 { self.nowait.store(false, Ordering::Relaxed); }
                    }
                }
                self.misses.fetch_add(1, Ordering::Relaxed);
                self.jobs[pending % self.jobs.len()].send(Job { off, dst: d.as_mut_ptr() as usize, len: rb }).map_err(|_| anyhow::anyhow!("PLE reader gone"))?;
                pending += 1;
            }
        }
        let done = self.done.lock().unwrap();
        for _ in 0..pending { done.recv()?.map_err(anyhow::Error::msg)?; }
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

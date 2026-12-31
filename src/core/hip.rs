//! Thin runtime binding to libamdhip64 (dlopen): no link-time ROCm dependency, kernels are loaded as code objects.
#![allow(unused_unsafe)]
use anyhow::{bail, Context, Result};
use libloading::{Library, Symbol};
use std::ffi::{c_char, c_int, c_uint, c_void, CStr, CString};
use std::ptr::null_mut;

type Err = c_int;
pub struct Hip { lib: Library, pub stream: *mut c_void, pad: Option<(Module, Kernel, DevBuf)> }
/// instantiated graph; `seg` / `words`: profiler segment and stamp-log words per replay (profiled captures only)
/// `tid`: launch-trace id of the capture (src/core/trace.rs; 0 = not traced)
pub struct Graph { exec: *mut c_void, seg: Option<u32>, words: u64, tid: u32 }
pub struct Module(*mut c_void);
/// kernel handle + its name (profiler attribution)
#[derive(Clone, Copy)]
pub struct Kernel(*mut c_void, pub &'static str);
pub struct DevBuf { pub ptr: *mut c_void, pub bytes: usize }
pub struct Event(*mut c_void);

// W3 (roadmap section 17): the address of each entry point is looked up (dlsym) once per call site, then cached (one process loads
// one libamdhip64; the Library lives as long as the Hip)
macro_rules! sym { ($s:expr, $n:literal, $t:ty) => { unsafe {
    static P: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let mut a = P.load(std::sync::atomic::Ordering::Relaxed);
    if a == 0 { let f: Symbol<$t> = $s.lib.get($n)?; a = *f as usize; P.store(a, std::sync::atomic::Ordering::Relaxed); }
    std::mem::transmute::<usize, $t>(a)
} } }

/// Kernel argument list: every argument is stored in its own 8-byte slot (HIP reads the real size from the code
/// object metadata; little-endian, so a 4-byte int in a u64 slot is read correctly).
/// Fixed capacity (ARGS_MAX), no heap allocation per launch (W3).
const ARGS_MAX: usize = 48;
pub struct Args { vals: [u64; ARGS_MAX], n: usize }
impl Default for Args { fn default() -> Self { Args { vals: [0; ARGS_MAX], n: 0 } } }
impl Args {
    pub fn new() -> Self { Self::default() }
    fn push(mut self, v: u64) -> Self { assert!(self.n < ARGS_MAX, "more than {ARGS_MAX} kernel arguments"); self.vals[self.n] = v; self.n += 1; self }
    pub fn ptr(self, p: *mut c_void) -> Self { self.push(p as u64) }
    pub fn buf(self, b: &DevBuf) -> Self { self.ptr(b.ptr) }
    pub fn i32(self, v: i32) -> Self { self.push(v as u32 as u64) }
    pub fn i64(self, v: i64) -> Self { self.push(v as u64) }
    /// pointers to the argument slots (hipModuleLaunchKernel's kernelParams) and their count
    fn ptrs(&mut self) -> ([*mut c_void; ARGS_MAX], usize) {
        let mut p = [null_mut(); ARGS_MAX];
        for (d, v) in p.iter_mut().zip(self.vals[..self.n].iter_mut()) { *d = v as *mut u64 as *mut c_void; }
        (p, self.n)
    }
}

/// `f` in a thread of its own: its result, or false when it takes longer than `max`
fn finishes_within(max: std::time::Duration, f: impl FnOnce() -> bool + Send + 'static) -> bool {
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || { let _ = tx.send(f()); });
    rx.recv_timeout(max).unwrap_or(false)
}

/// a second stream (`Hip::side`); it lives as long as the process
pub struct Side(*mut c_void);

impl Hip {
    pub fn new() -> Result<Self> {
        let lib = unsafe { Library::new("libamdhip64.so").or_else(|_| Library::new("libamdhip64.so.7"))? };
        let mut h = Self { lib, stream: null_mut(), pad: None };
        h.check(unsafe { (sym!(h, b"hipInit\0", unsafe extern "C" fn(c_uint) -> Err))(0) }, "hipInit")?;
        h.check(unsafe { (sym!(h, b"hipSetDevice\0", unsafe extern "C" fn(c_int) -> Err))(0) }, "hipSetDevice")?;
        // one blocking stream for all launches and events (hipGraph capture needs a non-null stream; synchronous
        // hipMemcpy on the null stream still orders against it)
        let mut st = null_mut();
        match crate::core::opts::opts().stream_prio {
            // Opt 8 experiment: XTX_STREAM_PRIO=P creates the stream with priority P (HIP: lower = higher priority,
            // range from hipDeviceGetStreamPriorityRange, typically -1..0)
            Some(p) => h.check(unsafe { (sym!(h, b"hipStreamCreateWithPriority\0", unsafe extern "C" fn(*mut *mut c_void, c_uint, c_int) -> Err))(&mut st, 0, p) }, "hipStreamCreateWithPriority")?,
            None => h.check(unsafe { (sym!(h, b"hipStreamCreate\0", unsafe extern "C" fn(*mut *mut c_void) -> Err))(&mut st) }, "hipStreamCreate")?,
        }
        h.stream = st;
        crate::core::trace::init();
        // Opt 8 probe: XTX_PAD_NOOP=1 launches a no-op kernel after every kernel (graphs included), so the change of a
        // graph's time / its extra launches = the marginal cost of one dependent kernel boundary at the real clocks
        if crate::core::opts::opts().pad_noop {
            let m = h.load_module(&std::fs::read("kernels/prof.hsaco")?)?;
            let k = h.kernel(&m, "xtx_noop")?;
            let b = h.alloc(64)?;
            h.pad = Some((m, k, b));
        }
        Ok(h)
    }
    pub fn check(&self, e: Err, what: &str) -> Result<()> {
        if e == 0 { return Ok(()); }
        let f = sym!(self, b"hipGetErrorString\0", unsafe extern "C" fn(Err) -> *const c_char);
        let s = unsafe { CStr::from_ptr(f(e)) }.to_string_lossy().into_owned();
        bail!("{what}: hip error {e}: {s}")
    }
    pub fn alloc(&self, bytes: usize) -> Result<DevBuf> {
        let mut p = null_mut();
        self.check(unsafe { (sym!(self, b"hipMalloc\0", unsafe extern "C" fn(*mut *mut c_void, usize) -> Err))(&mut p, bytes.max(4)) }, "hipMalloc")?;
        Ok(DevBuf { ptr: p, bytes })
    }
    /// One address range of `areas` equal areas; each area is a list of (bytes in VRAM, bytes in pinned host memory) that follow
    /// each other. Kernels and copies use it like one buffer. Mapped once, never unmapped (HIP virtual memory).
    pub fn alloc_split(&self, areas: usize, parts: &[(usize, usize)]) -> Result<DevBuf> {
        #[repr(C)] #[derive(Clone, Copy)] struct Loc { kind: c_int, id: c_int }
        // hipMemAllocationProp (hip_runtime_api.h): type, requestedHandleType, location, win32HandleMetaData, compress, gdr, usage, reserved
        #[repr(C)] struct Prop { ty: c_int, handle: c_int, loc: Loc, win: *mut c_void, compress: u8, gdr: u8, usage: u16, reserved: [u8; 4] }
        #[repr(C)] struct Acc { loc: Loc, flags: c_int }
        let area: usize = parts.iter().map(|x| x.0 + x.1).sum();
        let mut va = null_mut();
        self.check(unsafe { (sym!(self, b"hipMemAddressReserve\0", unsafe extern "C" fn(*mut *mut c_void, usize, usize, *mut c_void, u64) -> Err))(&mut va, area * areas, 0, null_mut(), 0) }, "hipMemAddressReserve")?;
        let map = |at: *mut c_void, n: usize, host: bool| -> Result<()> {
            if n == 0 { return Ok(()); }
            let pr = Prop { ty: 1, handle: 0, loc: Loc { kind: if host { 2 } else { 1 }, id: 0 }, win: null_mut(), compress: 0, gdr: 0, usage: 0, reserved: [0; 4] };
            let ac = Acc { loc: Loc { kind: 1, id: 0 }, flags: 3 };
            let mut hd: *mut c_void = null_mut();
            self.check(unsafe { (sym!(self, b"hipMemCreate\0", unsafe extern "C" fn(*mut *mut c_void, usize, *const Prop, u64) -> Err))(&mut hd, n, &pr, 0) }, "hipMemCreate")?;
            self.check(unsafe { (sym!(self, b"hipMemMap\0", unsafe extern "C" fn(*mut c_void, usize, usize, *mut c_void, u64) -> Err))(at, n, 0, hd, 0) }, "hipMemMap")?;
            self.check(unsafe { (sym!(self, b"hipMemSetAccess\0", unsafe extern "C" fn(*mut c_void, usize, *const Acc, usize) -> Err))(at, n, &ac, 1) }, "hipMemSetAccess")
        };
        let mut o = 0;
        for _ in 0..areas { for &(v, c) in parts {
            map(unsafe { (va as *mut u8).add(o) as _ }, v, false)?;
            map(unsafe { (va as *mut u8).add(o + v) as _ }, c, true).with_context(|| format!("pinning {} MB of host RAM for the cold K/V tier failed; \
                lower --kv-cold-tokens or free host memory", (areas * parts.iter().map(|x| x.1).sum::<usize>()).div_ceil(1_000_000)))?;
            o += v + c;
        } }
        Ok(DevBuf { ptr: va, bytes: area * areas })
    }
    /// asynchronous copy on the stream; the runtime finds out where both sides are (ranges of `alloc_split`)
    pub fn copy_auto_async(&self, dst: *mut c_void, src: *mut c_void, bytes: usize) -> Result<()> {
        if crate::core::trace::on() { crate::core::trace::mem("autoa", bytes); }
        self.check(unsafe { (sym!(self, b"hipMemcpyAsync\0", unsafe extern "C" fn(*mut c_void, *const c_void, usize, c_int, *mut c_void) -> Err))(dst, src, bytes, 4, self.stream) }, "memcpy auto async")
    }
    /// host-pinned, device-mapped, coherent memory (hipHostMalloc Mapped | Coherent): kernels write it directly (same
    /// address on host and device), the host reads it after a stream synchronisation without a copy (Opt 8)
    pub fn host_alloc(&self, bytes: usize) -> Result<DevBuf> {
        let mut p = null_mut();
        self.check(unsafe { (sym!(self, b"hipHostMalloc\0", unsafe extern "C" fn(*mut *mut c_void, usize, c_uint) -> Err))(&mut p, bytes.max(4), 0x2 | 0x4000_0000) }, "hipHostMalloc")?;
        Ok(DevBuf { ptr: p, bytes })
    }
    /// plain host-pinned memory (hipHostMalloc default flags): DMA target for staged host <-> device copies (Opt 10)
    pub fn host_pinned(&self, bytes: usize) -> Result<DevBuf> {
        let mut p = null_mut();
        self.check(unsafe { (sym!(self, b"hipHostMalloc\0", unsafe extern "C" fn(*mut *mut c_void, usize, c_uint) -> Err))(&mut p, bytes.max(4), 0) }, "hipHostMalloc")?;
        Ok(DevBuf { ptr: p, bytes })
    }
    pub fn host_free(&self, b: DevBuf) -> Result<()> { self.check(unsafe { (sym!(self, b"hipHostFree\0", unsafe extern "C" fn(*mut c_void) -> Err))(b.ptr) }, "hipHostFree") }
    pub fn stream_sync(&self) -> Result<()> {
        if crate::core::trace::on() { crate::core::trace::sync("stream"); }
        self.check(unsafe { (sym!(self, b"hipStreamSynchronize\0", unsafe extern "C" fn(*mut c_void) -> Err))(self.stream) }, "hipStreamSynchronize")
    }
    pub fn free(&self, b: DevBuf) -> Result<()> { self.check(unsafe { (sym!(self, b"hipFree\0", unsafe extern "C" fn(*mut c_void) -> Err))(b.ptr) }, "hipFree") }
    pub fn h2d(&self, dst: &DevBuf, src: &[u8]) -> Result<()> { self.h2d_at(dst, 0, src) }
    pub fn h2d_at(&self, dst: &DevBuf, off: usize, src: &[u8]) -> Result<()> {
        assert!(off + src.len() <= dst.bytes);
        self.h2d_ptr(unsafe { (dst.ptr as *mut u8).add(off) } as _, src)
    }
    /// synchronous copy of host bytes to a raw device address
    /// Host-to-device copies of more than 4 KiB go through a 16 MiB host-pinned staging buffer of our own (default; XTX_STAGED_UPLOAD=0
    /// copies from the pageable source directly). Some ROCm runtimes (10.2.0) try to pin the pageable source of a hipMemcpy
    /// themselves, and that fails for a memory-mapped model file once the pinnable memory (the GTT limit, 7.8 GB here) is used up
    fn staged_upload() -> bool {
        crate::core::opts::opts().staged_upload
    }
    pub fn h2d_ptr(&self, dst: *mut c_void, src: &[u8]) -> Result<()> {
        if crate::core::trace::on() { crate::core::trace::mem("h2d", src.len()); }
        if Self::staged_upload() && src.len() > 4096 {
            const CH: usize = 16 << 20;
            static STAGE: std::sync::Mutex<usize> = std::sync::Mutex::new(0);
            let mut g = STAGE.lock().unwrap();
            if *g == 0 { *g = self.host_pinned(CH)?.ptr as usize; }
            let st = *g as *mut u8;
            let mut o = 0;
            while o < src.len() {
                let n = (src.len() - o).min(CH);
                unsafe { std::ptr::copy_nonoverlapping(src.as_ptr().add(o), st, n); }
                self.check(unsafe { (sym!(self, b"hipMemcpy\0", unsafe extern "C" fn(*mut c_void, *const c_void, usize, c_int) -> Err))((dst as *mut u8).add(o) as _, st as _, n, 1) }, "memcpy h2d (staged)")?;
                o += n;
            }
            return Ok(());
        }
        self.check(unsafe { (sym!(self, b"hipMemcpy\0", unsafe extern "C" fn(*mut c_void, *const c_void, usize, c_int) -> Err))(dst, src.as_ptr() as _, src.len(), 1) }, "memcpy h2d")
    }
    pub fn d2h_ptr(&self, dst: &mut [u8], src: *mut c_void) -> Result<()> {
        if crate::core::trace::on() { crate::core::trace::mem("d2h", dst.len()); }
        self.check(unsafe { (sym!(self, b"hipMemcpy\0", unsafe extern "C" fn(*mut c_void, *const c_void, usize, c_int) -> Err))(dst.as_mut_ptr() as _, src, dst.len(), 2) }, "memcpy d2h")
    }
    /// asynchronous device -> host copy on the stream (dst must be pinned host memory for a true async copy)
    pub fn d2h_async(&self, dst: *mut c_void, src: *mut c_void, bytes: usize) -> Result<()> {
        if crate::core::trace::on() { crate::core::trace::mem("d2ha", bytes); }
        self.check(unsafe { (sym!(self, b"hipMemcpyAsync\0", unsafe extern "C" fn(*mut c_void, *const c_void, usize, c_int, *mut c_void) -> Err))(dst, src, bytes, 2, self.stream) }, "memcpy d2h async")
    }
    /// asynchronous host -> device copy on the stream (pinned src: a DMA, the host returns at once)
    pub fn h2d_async(&self, dst: *mut c_void, src: *mut c_void, bytes: usize) -> Result<()> {
        if crate::core::trace::on() { crate::core::trace::mem("h2da", bytes); }
        self.check(unsafe { (sym!(self, b"hipMemcpyAsync\0", unsafe extern "C" fn(*mut c_void, *const c_void, usize, c_int, *mut c_void) -> Err))(dst, src, bytes, 1, self.stream) }, "memcpy h2d async")
    }
    /// a second stream, for uploads that overlap the work of the main one; order between the two only through events
    pub fn side(&self) -> Result<Side> {
        let mut st = null_mut();
        self.check(unsafe { (sym!(self, b"hipStreamCreate\0", unsafe extern "C" fn(*mut *mut c_void) -> Err))(&mut st) }, "hipStreamCreate")?;
        Ok(Side(st))
    }
    pub fn side_h2d(&self, s: &Side, dst: *mut c_void, src: *mut c_void, bytes: usize) -> Result<()> {
        if crate::core::trace::on() { crate::core::trace::mem("h2ds", bytes); }
        self.check(unsafe { (sym!(self, b"hipMemcpyAsync\0", unsafe extern "C" fn(*mut c_void, *const c_void, usize, c_int, *mut c_void) -> Err))(dst, src, bytes, 1, s.0) }, "memcpy h2d side")
    }
    pub fn side_sync(&self, s: &Side) -> Result<()> {
        self.check(unsafe { (sym!(self, b"hipStreamSynchronize\0", unsafe extern "C" fn(*mut c_void) -> Err))(s.0) }, "hipStreamSynchronize")
    }
    /// `to` goes on only after all the work that `from` holds now; `e` carries the mark (None: the main stream)
    pub fn hand_over(&self, from: Option<&Side>, to: Option<&Side>, e: &Event) -> Result<()> {
        let st = |s: Option<&Side>| s.map_or(self.stream, |s| s.0);
        self.check(unsafe { (sym!(self, b"hipEventRecord\0", unsafe extern "C" fn(*mut c_void, *mut c_void) -> Err))(e.0, st(from)) }, "hipEventRecord")?;
        self.check(unsafe { (sym!(self, b"hipStreamWaitEvent\0", unsafe extern "C" fn(*mut c_void, *mut c_void, c_uint) -> Err))(st(to), e.0, 0) }, "hipStreamWaitEvent")
    }
    /// asynchronous device -> device copy on the stream
    pub fn d2d_async(&self, dst: *mut c_void, src: *mut c_void, bytes: usize) -> Result<()> {
        if crate::core::trace::on() { crate::core::trace::mem("d2da", bytes); }
        self.check(unsafe { (sym!(self, b"hipMemcpyAsync\0", unsafe extern "C" fn(*mut c_void, *const c_void, usize, c_int, *mut c_void) -> Err))(dst, src, bytes, 3, self.stream) }, "memcpy d2d async")
    }
    /// true if all work before the event's record has completed (hipEventQuery == success), false if not ready yet
    pub fn event_done(&self, e: &Event) -> Result<bool> {
        Ok(unsafe { (sym!(self, b"hipEventQuery\0", unsafe extern "C" fn(*mut c_void) -> Err))(e.0) } == 0)
    }
    pub fn event_sync(&self, e: &Event) -> Result<()> {
        if crate::core::trace::on() { crate::core::trace::sync("event"); }
        self.check(unsafe { (sym!(self, b"hipEventSynchronize\0", unsafe extern "C" fn(*mut c_void) -> Err))(e.0) }, "hipEventSynchronize")
    }
    pub fn d2h(&self, dst: &mut [u8], src: &DevBuf) -> Result<()> {
        assert!(dst.len() <= src.bytes);
        if crate::core::trace::on() { crate::core::trace::mem("d2h", dst.len()); }
        self.check(unsafe { (sym!(self, b"hipMemcpy\0", unsafe extern "C" fn(*mut c_void, *const c_void, usize, c_int) -> Err))(dst.as_mut_ptr() as _, src.ptr, dst.len(), 2) }, "memcpy d2h")
    }
    pub fn d2d(&self, dst: &DevBuf, src: &DevBuf, bytes: usize) -> Result<()> {
        assert!(bytes <= src.bytes && bytes <= dst.bytes);
        if crate::core::trace::on() { crate::core::trace::mem("d2d", bytes); }
        self.check(unsafe { (sym!(self, b"hipMemcpy\0", unsafe extern "C" fn(*mut c_void, *const c_void, usize, c_int) -> Err))(dst.ptr, src.ptr, bytes, 3) }, "memcpy d2d")
    }
    pub fn d2d_raw(&self, dst: *mut c_void, src: *mut c_void, bytes: usize) -> Result<()> {
        if crate::core::trace::on() { crate::core::trace::mem("d2d", bytes); }
        self.check(unsafe { (sym!(self, b"hipMemcpy\0", unsafe extern "C" fn(*mut c_void, *const c_void, usize, c_int) -> Err))(dst, src, bytes, 3) }, "memcpy d2d")
    }
    pub fn sync(&self) -> Result<()> {
        if crate::core::trace::on() { crate::core::trace::sync("device"); }
        self.check(unsafe { (sym!(self, b"hipDeviceSynchronize\0", unsafe extern "C" fn() -> Err))() }, "sync")
    }
    /// Wait for the device before the process exits (launched work may still read pinned host memory), at most `max`: a failed
    /// device may never answer, so the wait runs in a thread that the exit abandons. true: the device is idle.
    pub fn drain(&self, max: std::time::Duration) -> bool {
        let f = || -> Result<unsafe extern "C" fn() -> Err> { Ok(sym!(self, b"hipDeviceSynchronize\0", unsafe extern "C" fn() -> Err)) };
        let Ok(f) = f() else { return false };
        finishes_within(max, move || unsafe { f() } == 0)
    }
    pub fn mem_info(&self) -> Result<(usize, usize)> {
        let (mut free, mut total) = (0usize, 0usize);
        self.check(unsafe { (sym!(self, b"hipMemGetInfo\0", unsafe extern "C" fn(*mut usize, *mut usize) -> Err))(&mut free, &mut total) }, "hipMemGetInfo")?;
        Ok((free, total))
    }
    pub fn load_module(&self, code_object: &[u8]) -> Result<Module> {
        let mut m = null_mut();
        self.check(unsafe { (sym!(self, b"hipModuleLoadData\0", unsafe extern "C" fn(*mut *mut c_void, *const c_void) -> Err))(&mut m, code_object.as_ptr() as _) }, "hipModuleLoadData")?;
        Ok(Module(m))
    }
    pub fn kernel(&self, m: &Module, name: &str) -> Result<Kernel> {
        let mut f = null_mut(); let n = CString::new(name)?;
        self.check(unsafe { (sym!(self, b"hipModuleGetFunction\0", unsafe extern "C" fn(*mut *mut c_void, *mut c_void, *const c_char) -> Err))(&mut f, m.0, n.as_ptr()) }, name)?;
        Ok(Kernel(f, Box::leak(name.to_string().into_boxed_str())))
    }
    /// args: pointers to each kernel argument value
    pub fn launch(&self, k: &Kernel, grid: (u32, u32, u32), block: (u32, u32, u32), shm: u32, args: &mut [*mut c_void]) -> Result<()> {
        self.check(unsafe {
            (sym!(self, b"hipModuleLaunchKernel\0", unsafe extern "C" fn(*mut c_void, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, *mut c_void, *mut *mut c_void, *mut *mut c_void) -> Err))
                (k.0, grid.0, grid.1, grid.2, block.0, block.1, block.2, shm, self.stream, args.as_mut_ptr(), null_mut())
        }, "launch")?;
        if crate::core::trace::on() { crate::core::trace::launch(k.1, grid, block, shm, args); }
        if crate::core::prof::on() { crate::core::prof::after_launch(self, k, grid, block); }
        if let Some((_, pk, pb)) = &self.pad {
            let (mut a0, mut a1) = (pb.ptr as u64, 1u64);
            let mut pa = [&mut a0 as *mut u64 as *mut c_void, &mut a1 as *mut u64 as *mut c_void];
            self.check(unsafe {
                (sym!(self, b"hipModuleLaunchKernel\0", unsafe extern "C" fn(*mut c_void, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, *mut c_void, *mut *mut c_void, *mut *mut c_void) -> Err))
                    (pk.0, 1, 1, 1, 32, 1, 1, 0, self.stream, pa.as_mut_ptr(), null_mut())
            }, "pad launch")?;
        }
        Ok(())
    }
    /// launch without the profiler hook / pad probe (profiler stamps and calibration)
    pub fn launch_raw(&self, k: &Kernel, grid: (u32, u32, u32), block: (u32, u32, u32), shm: u32, args: &mut Args) -> Result<()> {
        let (mut ptrs, _) = args.ptrs();
        self.check(unsafe {
            (sym!(self, b"hipModuleLaunchKernel\0", unsafe extern "C" fn(*mut c_void, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, *mut c_void, *mut *mut c_void, *mut *mut c_void) -> Err))
                (k.0, grid.0, grid.1, grid.2, block.0, block.1, block.2, shm, self.stream, ptrs.as_mut_ptr(), null_mut())
        }, "launch")
    }
    pub fn run(&self, k: &Kernel, grid: (u32, u32, u32), block: u32, args: &mut Args) -> Result<()> { self.run_shm(k, grid, block, 0, args) }
    /// launch with `shm` bytes of dynamic LDS
    pub fn run_shm(&self, k: &Kernel, grid: (u32, u32, u32), block: u32, shm: u32, args: &mut Args) -> Result<()> {
        let (mut ptrs, n) = args.ptrs();
        self.launch(k, grid, (block, 1, 1), shm, &mut ptrs[..n])
    }
    pub fn event(&self) -> Result<Event> {
        let mut e = null_mut();
        self.check(unsafe { (sym!(self, b"hipEventCreate\0", unsafe extern "C" fn(*mut *mut c_void) -> Err))(&mut e) }, "hipEventCreate")?;
        Ok(Event(e))
    }
    pub fn record(&self, e: &Event) -> Result<()> {
        self.check(unsafe { (sym!(self, b"hipEventRecord\0", unsafe extern "C" fn(*mut c_void, *mut c_void) -> Err))(e.0, self.stream) }, "hipEventRecord")
    }
    /// milliseconds between two recorded events (waits for b)
    pub fn elapsed(&self, a: &Event, b: &Event) -> Result<f32> {
        if crate::core::trace::on() { crate::core::trace::sync("event"); }
        self.check(unsafe { (sym!(self, b"hipEventSynchronize\0", unsafe extern "C" fn(*mut c_void) -> Err))(b.0) }, "hipEventSynchronize")?;
        let mut ms = 0f32;
        self.check(unsafe { (sym!(self, b"hipEventElapsedTime\0", unsafe extern "C" fn(*mut f32, *mut c_void, *mut c_void) -> Err))(&mut ms, a.0, b.0) }, "hipEventElapsedTime")?;
        Ok(ms)
    }
    /// begin capturing all launches on the stream into a graph (global capture mode)
    pub fn begin_capture(&self) -> Result<()> {
        if crate::core::prof::on() { crate::core::prof::capture_begin(); }
        if crate::core::trace::on() { crate::core::trace::capture_begin(); }
        self.begin_capture_raw()
    }
    pub fn begin_capture_raw(&self) -> Result<()> {
        self.check(unsafe { (sym!(self, b"hipStreamBeginCapture\0", unsafe extern "C" fn(*mut c_void, c_int) -> Err))(self.stream, 0) }, "hipStreamBeginCapture")
    }
    pub fn end_capture(&self) -> Result<Graph> {
        let (seg, words) = if crate::core::prof::on() { crate::core::prof::capture_end() } else { (None, 0) };
        let mut g = self.end_capture_raw()?;
        g.seg = seg; g.words = words;
        if crate::core::trace::on() { g.tid = crate::core::trace::capture_end(); }
        Ok(g)
    }
    pub fn end_capture_raw(&self) -> Result<Graph> {
        let mut g = null_mut();
        self.check(unsafe { (sym!(self, b"hipStreamEndCapture\0", unsafe extern "C" fn(*mut c_void, *mut *mut c_void) -> Err))(self.stream, &mut g) }, "hipStreamEndCapture")?;
        let mut e = null_mut();
        // Opt 8 experiment: XTX_GRAPH_FLAGS=F instantiates with hipGraphInstantiateWithFlags (2 = upload), XTX_GRAPH_UPLOAD=1
        // calls hipGraphUpload on the stream after instantiation (both: default off)
        let flags: u64 = crate::core::opts::opts().graph_flags;
        if flags != 0 {
            self.check(unsafe { (sym!(self, b"hipGraphInstantiateWithFlags\0", unsafe extern "C" fn(*mut *mut c_void, *mut c_void, u64) -> Err))(&mut e, g, flags) }, "hipGraphInstantiateWithFlags")?;
        } else {
            self.check(unsafe { (sym!(self, b"hipGraphInstantiate\0", unsafe extern "C" fn(*mut *mut c_void, *mut c_void, *mut c_void, *mut c_char, usize) -> Err))(&mut e, g, null_mut(), null_mut(), 0) }, "hipGraphInstantiate")?;
        }
        if crate::core::opts::opts().graph_upload {
            self.check(unsafe { (sym!(self, b"hipGraphUpload\0", unsafe extern "C" fn(*mut c_void, *mut c_void) -> Err))(e, self.stream) }, "hipGraphUpload")?;
        }
        Ok(Graph { exec: e, seg: None, words: 0, tid: 0 })
    }
    /// destroy an instantiated graph (the caller must not launch it again; synchronise first if it may still run)
    pub fn graph_destroy(&self, g: Graph) -> Result<()> {
        self.check(unsafe { (sym!(self, b"hipGraphExecDestroy\0", unsafe extern "C" fn(*mut c_void) -> Err))(g.exec) }, "hipGraphExecDestroy")
    }
    pub fn graph_launch(&self, g: &Graph) -> Result<()> {
        if g.words > 0 && crate::core::prof::on() { crate::core::prof::graph_launched(g.seg, g.words); }
        if crate::core::trace::on() { crate::core::trace::graph_launch(g.tid); }
        self.graph_launch_raw(g)
    }
    pub fn graph_launch_raw(&self, g: &Graph) -> Result<()> {
        self.check(unsafe { (sym!(self, b"hipGraphLaunch\0", unsafe extern "C" fn(*mut c_void, *mut c_void) -> Err))(g.exec, self.stream) }, "hipGraphLaunch")
    }
    /// runtime identity (profiler): hipRuntimeGetVersion / hipDriverGetVersion / device name / PCI bus id / library path
    pub fn runtime_version(&self) -> i64 {
        let mut v: c_int = 0;
        let f = unsafe { self.lib.get::<unsafe extern "C" fn(*mut c_int) -> Err>(b"hipRuntimeGetVersion\0") };
        match f { Ok(f) => { unsafe { f(&mut v) }; v as i64 } Err(_) => -1 }
    }
    pub fn driver_version(&self) -> i64 {
        let mut v: c_int = 0;
        let f = unsafe { self.lib.get::<unsafe extern "C" fn(*mut c_int) -> Err>(b"hipDriverGetVersion\0") };
        match f { Ok(f) => { unsafe { f(&mut v) }; v as i64 } Err(_) => -1 }
    }
    pub fn device_name(&self) -> String {
        let mut b = [0 as c_char; 256];
        let f = unsafe { self.lib.get::<unsafe extern "C" fn(*mut c_char, c_int, c_int) -> Err>(b"hipDeviceGetName\0") };
        match f { Ok(f) if unsafe { f(b.as_mut_ptr(), 255, 0) } == 0 => unsafe { CStr::from_ptr(b.as_ptr()) }.to_string_lossy().into_owned(), _ => String::new() }
    }
    pub fn pci_bus_id(&self) -> String {
        let mut b = [0 as c_char; 64];
        let f = unsafe { self.lib.get::<unsafe extern "C" fn(*mut c_char, c_int, c_int) -> Err>(b"hipDeviceGetPCIBusId\0") };
        match f { Ok(f) if unsafe { f(b.as_mut_ptr(), 63, 0) } == 0 => unsafe { CStr::from_ptr(b.as_ptr()) }.to_string_lossy().into_owned(), _ => String::new() }
    }
    /// resolved path of the loaded libamdhip64 (from /proc/self/maps)
    pub fn lib_path(&self) -> String {
        std::fs::read_to_string("/proc/self/maps").unwrap_or_default().lines().filter_map(|l| l.split_whitespace().nth(5))
            .find(|p| p.contains("libamdhip64")).map(|p| std::fs::canonicalize(p).map(|x| x.to_string_lossy().into_owned()).unwrap_or(p.to_string())).unwrap_or_default()
    }
    pub fn memset(&self, b: &DevBuf, v: u8) -> Result<()> {
        if crate::core::trace::on() { crate::core::trace::mem("set", b.bytes); }
        self.check(unsafe { (sym!(self, b"hipMemset\0", unsafe extern "C" fn(*mut c_void, c_int, usize) -> Err))(b.ptr, v as c_int, b.bytes) }, "hipMemset")
    }
    pub fn memset_ptr(&self, ptr: *mut c_void, v: u8, bytes: usize) -> Result<()> {
        if bytes == 0 { return Ok(()); }
        if crate::core::trace::on() { crate::core::trace::mem("set", bytes); }
        self.check(unsafe { (sym!(self, b"hipMemset\0", unsafe extern "C" fn(*mut c_void, c_int, usize) -> Err))(ptr, v as c_int, bytes) }, "hipMemset")
    }
    pub fn timed<F: FnOnce() -> Result<()>>(&self, f: F) -> Result<f32> {
        let (a, b) = (self.event()?, self.event()?);
        self.record(&a)?; f()?; self.record(&b)?;
        self.elapsed(&a, &b)
    }
}

#[cfg(test)]
mod tests {
    use super::finishes_within;
    use std::time::{Duration, Instant};
    #[test]
    fn exit_wait_is_bounded() {
        let t = Instant::now();
        assert!(finishes_within(Duration::from_secs(5), || true));
        assert!(!finishes_within(Duration::from_secs(5), || false));
        assert!(!finishes_within(Duration::from_millis(50), || { std::thread::sleep(Duration::from_secs(30)); true }));
        assert!(t.elapsed() < Duration::from_secs(5));
    }
}

//! Thin runtime binding to libamdhip64 (dlopen): no link-time ROCm dependency, kernels are loaded as code objects.
#![allow(unused_unsafe)]
use anyhow::{bail, Result};
use libloading::{Library, Symbol};
use std::ffi::{c_char, c_int, c_uint, c_void, CStr, CString};
use std::ptr::null_mut;

type Err = c_int;
pub struct Hip { lib: Library, pub stream: *mut c_void, pad: Option<(Module, Kernel, DevBuf)>, vmm: std::cell::RefCell<Vec<(usize, usize, usize)>> }
/// instantiated graph; `seg` / `words`: profiler segment and stamp-log words per replay (profiled captures only)
pub struct Graph { exec: *mut c_void, seg: Option<u32>, words: u64 }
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

impl Hip {
    pub fn new() -> Result<Self> {
        let lib = unsafe { Library::new("libamdhip64.so").or_else(|_| Library::new("libamdhip64.so.7"))? };
        let mut h = Self { lib, stream: null_mut(), pad: None, vmm: Default::default() };
        h.check(unsafe { (sym!(h, b"hipInit\0", unsafe extern "C" fn(c_uint) -> Err))(0) }, "hipInit")?;
        h.check(unsafe { (sym!(h, b"hipSetDevice\0", unsafe extern "C" fn(c_int) -> Err))(0) }, "hipSetDevice")?;
        // one blocking stream for all launches and events (hipGraph capture needs a non-null stream; synchronous
        // hipMemcpy on the null stream still orders against it)
        let mut st = null_mut();
        match std::env::var("XTX_STREAM_PRIO").ok().and_then(|v| v.parse::<c_int>().ok()) {
            // Opt 8 experiment: XTX_STREAM_PRIO=P creates the stream with priority P (HIP: lower = higher priority,
            // range from hipDeviceGetStreamPriorityRange, typically -1..0)
            Some(p) => h.check(unsafe { (sym!(h, b"hipStreamCreateWithPriority\0", unsafe extern "C" fn(*mut *mut c_void, c_uint, c_int) -> Err))(&mut st, 0, p) }, "hipStreamCreateWithPriority")?,
            None => h.check(unsafe { (sym!(h, b"hipStreamCreate\0", unsafe extern "C" fn(*mut *mut c_void) -> Err))(&mut st) }, "hipStreamCreate")?,
        }
        h.stream = st;
        // Opt 8 probe: XTX_PAD_NOOP=1 launches a no-op kernel after every kernel (graphs included), so the change of a
        // graph's time / its extra launches = the marginal cost of one dependent kernel boundary at the real clocks
        if std::env::var("XTX_PAD_NOOP").map(|v| v == "1").unwrap_or(false) {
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
    /// IC study: device memory with an allocation attribute (only what ROCm 7.2.1 exposes, see DESIGN.md "Infinity Cache
    /// study"): default (hipMalloc), fine / uncached / contig (hipExtMallocWithFlags 0x1 / 0x3 / 0x4), managed
    /// (hipMallocManaged + hipMemAdvise SetCoarseGrain + preferred location device 0 + prefetch), vmm / vmm_uc
    /// (hipMemCreate type Pinned / Uncached + hipMemMap + hipMemSetAccess). Free with free_kind.
    pub fn alloc_kind(&self, bytes: usize, kind: &str) -> Result<DevBuf> {
        let mut p = null_mut();
        let bytes = bytes.max(4);
        match kind {
            "default" => return self.alloc(bytes),
            "fine" | "uncached" | "contig" => {
                let fl: c_uint = match kind { "fine" => 1, "uncached" => 3, _ => 4 };
                self.check(unsafe { (sym!(self, b"hipExtMallocWithFlags\0", unsafe extern "C" fn(*mut *mut c_void, usize, c_uint) -> Err))(&mut p, bytes, fl) }, "hipExtMallocWithFlags")?;
            }
            "managed" => {
                self.check(unsafe { (sym!(self, b"hipMallocManaged\0", unsafe extern "C" fn(*mut *mut c_void, usize, c_uint) -> Err))(&mut p, bytes, 1) }, "hipMallocManaged")?;
                let adv = sym!(self, b"hipMemAdvise\0", unsafe extern "C" fn(*const c_void, usize, c_int, c_int) -> Err);
                self.check(unsafe { adv(p, bytes, 100, 0) }, "hipMemAdvise SetCoarseGrain")?;
                self.check(unsafe { adv(p, bytes, 3, 0) }, "hipMemAdvise SetPreferredLocation")?;
                self.check(unsafe { (sym!(self, b"hipMemPrefetchAsync\0", unsafe extern "C" fn(*const c_void, usize, c_int, *mut c_void) -> Err))(p, bytes, 0, self.stream) }, "hipMemPrefetchAsync")?;
                self.stream_sync()?;
            }
            "vmm" | "vmm_uc" => {
                // hipMemAllocationProp: type u32, handle u32, location {type u32 (1 = device), id i32}, win32 ptr, flags
                #[repr(C)] struct Prop { ty: u32, ht: u32, lt: u32, lid: i32, w: *mut c_void, fl: u32, pad: u32 }
                #[repr(C)] struct Acc { lt: u32, lid: i32, fl: u32 }
                let prop = Prop { ty: if kind == "vmm" { 1 } else { 0x4000_0000 }, ht: 0, lt: 1, lid: 0, w: null_mut(), fl: 0, pad: 0 };
                let mut gran = 0usize;
                self.check(unsafe { (sym!(self, b"hipMemGetAllocationGranularity\0", unsafe extern "C" fn(*mut usize, *const Prop, c_int) -> Err))(&mut gran, &prop, 1) }, "hipMemGetAllocationGranularity")?;
                let sz = bytes.div_ceil(gran.max(4096)) * gran.max(4096);
                let mut hd: *mut c_void = null_mut();
                self.check(unsafe { (sym!(self, b"hipMemCreate\0", unsafe extern "C" fn(*mut *mut c_void, usize, *const Prop, u64) -> Err))(&mut hd, sz, &prop, 0) }, "hipMemCreate")?;
                self.check(unsafe { (sym!(self, b"hipMemAddressReserve\0", unsafe extern "C" fn(*mut *mut c_void, usize, usize, *mut c_void, u64) -> Err))(&mut p, sz, 0, null_mut(), 0) }, "hipMemAddressReserve")?;
                self.check(unsafe { (sym!(self, b"hipMemMap\0", unsafe extern "C" fn(*mut c_void, usize, usize, *mut c_void, u64) -> Err))(p, sz, 0, hd, 0) }, "hipMemMap")?;
                let acc = Acc { lt: 1, lid: 0, fl: 3 };
                self.check(unsafe { (sym!(self, b"hipMemSetAccess\0", unsafe extern "C" fn(*mut c_void, usize, *const Acc, usize) -> Err))(p, sz, &acc, 1) }, "hipMemSetAccess")?;
                self.vmm.borrow_mut().push((p as usize, sz, hd as usize));
            }
            _ => bail!("alloc kind {kind}: default|fine|uncached|contig|managed|vmm|vmm_uc"),
        }
        Ok(DevBuf { ptr: p, bytes })
    }
    pub fn free_kind(&self, b: DevBuf) -> Result<()> {
        let v = { let mut l = self.vmm.borrow_mut(); l.iter().position(|e| e.0 == b.ptr as usize).map(|i| l.remove(i)) };
        match v {
            Some((p, sz, hd)) => {
                self.check(unsafe { (sym!(self, b"hipMemUnmap\0", unsafe extern "C" fn(*mut c_void, usize) -> Err))(p as _, sz) }, "hipMemUnmap")?;
                self.check(unsafe { (sym!(self, b"hipMemRelease\0", unsafe extern "C" fn(*mut c_void) -> Err))(hd as _) }, "hipMemRelease")?;
                self.check(unsafe { (sym!(self, b"hipMemAddressFree\0", unsafe extern "C" fn(*mut c_void, usize) -> Err))(p as _, sz) }, "hipMemAddressFree")
            }
            None => self.free(b),
        }
    }
    /// IC study: hipStreamSetAttribute(AccessPolicyWindow) on the main stream (prop 0 normal, 1 streaming, 2 persisting);
    /// returns the hip error code (0 = accepted; whether it does anything is what the bench measures)
    pub fn set_access_policy(&self, base: *mut c_void, bytes: usize, hit: u32, ratio: f32, miss: u32) -> i32 {
        #[repr(C)] struct W { base: *mut c_void, hit: u32, ratio: f32, miss: u32, pad: u32, n: usize, rest: [u8; 32] }
        let w = W { base, hit, ratio, miss, pad: 0, n: bytes, rest: [0; 32] };
        let f = unsafe { self.lib.get::<unsafe extern "C" fn(*mut c_void, c_int, *const W) -> Err>(b"hipStreamSetAttribute\0") };
        match f { Ok(f) => unsafe { f(self.stream, 1, &w) }, Err(_) => -1 }
    }
    /// hipDeviceGetAttribute(attr) for device 0 (-1 if the call fails)
    pub fn dev_attr(&self, attr: i32) -> i64 {
        let mut v: c_int = 0;
        let f = unsafe { self.lib.get::<unsafe extern "C" fn(*mut c_int, c_int, c_int) -> Err>(b"hipDeviceGetAttribute\0") };
        match f { Ok(f) if unsafe { f(&mut v, attr, 0) } == 0 => v as i64, _ => -1 }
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
    pub fn stream_sync(&self) -> Result<()> {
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
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| std::env::var("XTX_STAGED_UPLOAD").map(|v| v != "0").unwrap_or(true))
    }
    pub fn h2d_ptr(&self, dst: *mut c_void, src: &[u8]) -> Result<()> {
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
        self.check(unsafe { (sym!(self, b"hipMemcpy\0", unsafe extern "C" fn(*mut c_void, *const c_void, usize, c_int) -> Err))(dst.as_mut_ptr() as _, src, dst.len(), 2) }, "memcpy d2h")
    }
    /// asynchronous device -> host copy on the stream (dst must be pinned host memory for a true async copy)
    pub fn d2h_async(&self, dst: *mut c_void, src: *mut c_void, bytes: usize) -> Result<()> {
        self.check(unsafe { (sym!(self, b"hipMemcpyAsync\0", unsafe extern "C" fn(*mut c_void, *const c_void, usize, c_int, *mut c_void) -> Err))(dst, src, bytes, 2, self.stream) }, "memcpy d2h async")
    }
    /// asynchronous host -> device copy on the stream (pinned src: a DMA, the host returns at once)
    pub fn h2d_async(&self, dst: *mut c_void, src: *mut c_void, bytes: usize) -> Result<()> {
        self.check(unsafe { (sym!(self, b"hipMemcpyAsync\0", unsafe extern "C" fn(*mut c_void, *const c_void, usize, c_int, *mut c_void) -> Err))(dst, src, bytes, 1, self.stream) }, "memcpy h2d async")
    }
    /// asynchronous device -> device copy on the stream
    pub fn d2d_async(&self, dst: *mut c_void, src: *mut c_void, bytes: usize) -> Result<()> {
        self.check(unsafe { (sym!(self, b"hipMemcpyAsync\0", unsafe extern "C" fn(*mut c_void, *const c_void, usize, c_int, *mut c_void) -> Err))(dst, src, bytes, 3, self.stream) }, "memcpy d2d async")
    }
    /// true if all work before the event's record has completed (hipEventQuery == success), false if not ready yet
    pub fn event_done(&self, e: &Event) -> Result<bool> {
        Ok(unsafe { (sym!(self, b"hipEventQuery\0", unsafe extern "C" fn(*mut c_void) -> Err))(e.0) } == 0)
    }
    pub fn event_sync(&self, e: &Event) -> Result<()> {
        self.check(unsafe { (sym!(self, b"hipEventSynchronize\0", unsafe extern "C" fn(*mut c_void) -> Err))(e.0) }, "hipEventSynchronize")
    }
    pub fn d2h(&self, dst: &mut [u8], src: &DevBuf) -> Result<()> {
        assert!(dst.len() <= src.bytes);
        self.check(unsafe { (sym!(self, b"hipMemcpy\0", unsafe extern "C" fn(*mut c_void, *const c_void, usize, c_int) -> Err))(dst.as_mut_ptr() as _, src.ptr, dst.len(), 2) }, "memcpy d2h")
    }
    pub fn d2d(&self, dst: &DevBuf, src: &DevBuf, bytes: usize) -> Result<()> {
        assert!(bytes <= src.bytes && bytes <= dst.bytes);
        self.check(unsafe { (sym!(self, b"hipMemcpy\0", unsafe extern "C" fn(*mut c_void, *const c_void, usize, c_int) -> Err))(dst.ptr, src.ptr, bytes, 3) }, "memcpy d2d")
    }
    pub fn d2d_raw(&self, dst: *mut c_void, src: *mut c_void, bytes: usize) -> Result<()> {
        self.check(unsafe { (sym!(self, b"hipMemcpy\0", unsafe extern "C" fn(*mut c_void, *const c_void, usize, c_int) -> Err))(dst, src, bytes, 3) }, "memcpy d2d")
    }
    pub fn sync(&self) -> Result<()> {
        self.check(unsafe { (sym!(self, b"hipDeviceSynchronize\0", unsafe extern "C" fn() -> Err))() }, "sync")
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
        if crate::prof::on() { crate::prof::after_launch(self, k, grid, block); }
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
        self.check(unsafe { (sym!(self, b"hipEventSynchronize\0", unsafe extern "C" fn(*mut c_void) -> Err))(b.0) }, "hipEventSynchronize")?;
        let mut ms = 0f32;
        self.check(unsafe { (sym!(self, b"hipEventElapsedTime\0", unsafe extern "C" fn(*mut f32, *mut c_void, *mut c_void) -> Err))(&mut ms, a.0, b.0) }, "hipEventElapsedTime")?;
        Ok(ms)
    }
    /// begin capturing all launches on the stream into a graph (global capture mode)
    pub fn begin_capture(&self) -> Result<()> {
        if crate::prof::on() { crate::prof::capture_begin(); }
        self.begin_capture_raw()
    }
    pub fn begin_capture_raw(&self) -> Result<()> {
        self.check(unsafe { (sym!(self, b"hipStreamBeginCapture\0", unsafe extern "C" fn(*mut c_void, c_int) -> Err))(self.stream, 0) }, "hipStreamBeginCapture")
    }
    pub fn end_capture(&self) -> Result<Graph> {
        let (seg, words) = if crate::prof::on() { crate::prof::capture_end() } else { (None, 0) };
        let mut g = self.end_capture_raw()?;
        g.seg = seg; g.words = words;
        Ok(g)
    }
    pub fn end_capture_raw(&self) -> Result<Graph> {
        let mut g = null_mut();
        self.check(unsafe { (sym!(self, b"hipStreamEndCapture\0", unsafe extern "C" fn(*mut c_void, *mut *mut c_void) -> Err))(self.stream, &mut g) }, "hipStreamEndCapture")?;
        let mut e = null_mut();
        // Opt 8 experiment: XTX_GRAPH_FLAGS=F instantiates with hipGraphInstantiateWithFlags (2 = upload), XTX_GRAPH_UPLOAD=1
        // calls hipGraphUpload on the stream after instantiation (both: default off)
        let flags: u64 = std::env::var("XTX_GRAPH_FLAGS").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
        if flags != 0 {
            self.check(unsafe { (sym!(self, b"hipGraphInstantiateWithFlags\0", unsafe extern "C" fn(*mut *mut c_void, *mut c_void, u64) -> Err))(&mut e, g, flags) }, "hipGraphInstantiateWithFlags")?;
        } else {
            self.check(unsafe { (sym!(self, b"hipGraphInstantiate\0", unsafe extern "C" fn(*mut *mut c_void, *mut c_void, *mut c_void, *mut c_char, usize) -> Err))(&mut e, g, null_mut(), null_mut(), 0) }, "hipGraphInstantiate")?;
        }
        if std::env::var("XTX_GRAPH_UPLOAD").map(|v| v == "1").unwrap_or(false) {
            self.check(unsafe { (sym!(self, b"hipGraphUpload\0", unsafe extern "C" fn(*mut c_void, *mut c_void) -> Err))(e, self.stream) }, "hipGraphUpload")?;
        }
        Ok(Graph { exec: e, seg: None, words: 0 })
    }
    /// destroy an instantiated graph (the caller must not launch it again; synchronise first if it may still run)
    pub fn graph_destroy(&self, g: Graph) -> Result<()> {
        self.check(unsafe { (sym!(self, b"hipGraphExecDestroy\0", unsafe extern "C" fn(*mut c_void) -> Err))(g.exec) }, "hipGraphExecDestroy")
    }
    pub fn graph_launch(&self, g: &Graph) -> Result<()> {
        if g.words > 0 && crate::prof::on() { crate::prof::graph_launched(g.seg, g.words); }
        self.graph_launch_raw(g)
    }
    /// true if the graph was captured with profiler stamps
    pub fn graph_profiled(g: &Graph) -> bool { g.words > 0 }
    pub fn graph_launch_raw(&self, g: &Graph) -> Result<()> {
        self.check(unsafe { (sym!(self, b"hipGraphLaunch\0", unsafe extern "C" fn(*mut c_void, *mut c_void) -> Err))(g.exec, self.stream) }, "hipGraphLaunch")
    }
    /// Opt 9 (prefetch side stream): a second blocking stream, events on any stream, cross-stream waits, launches on it
    /// (during a capture of self.stream, a fork = record on self.stream + wait on the side stream, join = the reverse)
    pub fn new_stream(&self) -> Result<*mut c_void> {
        let mut st = null_mut();
        self.check(unsafe { (sym!(self, b"hipStreamCreate\0", unsafe extern "C" fn(*mut *mut c_void) -> Err))(&mut st) }, "hipStreamCreate")?;
        Ok(st)
    }
    pub fn record_on(&self, e: &Event, st: *mut c_void) -> Result<()> {
        self.check(unsafe { (sym!(self, b"hipEventRecord\0", unsafe extern "C" fn(*mut c_void, *mut c_void) -> Err))(e.0, st) }, "hipEventRecord")
    }
    pub fn wait_on(&self, st: *mut c_void, e: &Event) -> Result<()> {
        self.check(unsafe { (sym!(self, b"hipStreamWaitEvent\0", unsafe extern "C" fn(*mut c_void, *mut c_void, c_uint) -> Err))(st, e.0, 0) }, "hipStreamWaitEvent")
    }
    pub fn run_on(&self, st: *mut c_void, k: &Kernel, grid: (u32, u32, u32), block: u32, args: &mut Args) -> Result<()> {
        let (mut ptrs, _) = args.ptrs();
        self.check(unsafe {
            (sym!(self, b"hipModuleLaunchKernel\0", unsafe extern "C" fn(*mut c_void, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, *mut c_void, *mut *mut c_void, *mut *mut c_void) -> Err))
                (k.0, grid.0, grid.1, grid.2, block, 1, 1, 0, st, ptrs.as_mut_ptr(), null_mut())
        }, "launch")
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
        self.check(unsafe { (sym!(self, b"hipMemset\0", unsafe extern "C" fn(*mut c_void, c_int, usize) -> Err))(b.ptr, v as c_int, b.bytes) }, "hipMemset")
    }
    pub fn memset_ptr(&self, ptr: *mut c_void, v: u8, bytes: usize) -> Result<()> {
        if bytes == 0 { return Ok(()); }
        self.check(unsafe { (sym!(self, b"hipMemset\0", unsafe extern "C" fn(*mut c_void, c_int, usize) -> Err))(ptr, v as c_int, bytes) }, "hipMemset")
    }
    pub fn timed<F: FnOnce() -> Result<()>>(&self, f: F) -> Result<f32> {
        let (a, b) = (self.event()?, self.event()?);
        self.record(&a)?; f()?; self.record(&b)?;
        self.elapsed(&a, &b)
    }
}

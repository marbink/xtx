//! Thin runtime binding to libamdhip64 (dlopen): no link-time ROCm dependency, kernels are loaded as code objects.
#![allow(unused_unsafe)]
use anyhow::{bail, Result};
use libloading::{Library, Symbol};
use std::ffi::{c_char, c_int, c_uint, c_void, CStr, CString};
use std::ptr::null_mut;

type Err = c_int;
pub struct Hip { lib: Library, pub stream: *mut c_void }
pub struct Graph { exec: *mut c_void }
pub struct Module(*mut c_void);
#[derive(Clone, Copy)]
pub struct Kernel(*mut c_void);
pub struct DevBuf { pub ptr: *mut c_void, pub bytes: usize }
pub struct Event(*mut c_void);

macro_rules! sym { ($s:expr, $n:literal, $t:ty) => { unsafe { let f: Symbol<$t> = $s.lib.get($n)?; f } } }

/// Kernel argument list: every argument is stored in its own 8-byte slot (HIP reads the real size from the code
/// object metadata; little-endian, so a 4-byte int in a u64 slot is read correctly).
#[derive(Default)]
pub struct Args { vals: Vec<u64> }
impl Args {
    pub fn new() -> Self { Self::default() }
    pub fn ptr(mut self, p: *mut c_void) -> Self { self.vals.push(p as u64); self }
    pub fn buf(self, b: &DevBuf) -> Self { self.ptr(b.ptr) }
    pub fn i32(mut self, v: i32) -> Self { self.vals.push(v as u32 as u64); self }
    pub fn i64(mut self, v: i64) -> Self { self.vals.push(v as u64); self }
}

impl Hip {
    pub fn new() -> Result<Self> {
        let lib = unsafe { Library::new("libamdhip64.so").or_else(|_| Library::new("libamdhip64.so.7"))? };
        let mut h = Self { lib, stream: null_mut() };
        h.check(unsafe { (sym!(h, b"hipInit\0", unsafe extern "C" fn(c_uint) -> Err))(0) }, "hipInit")?;
        h.check(unsafe { (sym!(h, b"hipSetDevice\0", unsafe extern "C" fn(c_int) -> Err))(0) }, "hipSetDevice")?;
        // one blocking stream for all launches and events (hipGraph capture needs a non-null stream; synchronous
        // hipMemcpy on the null stream still orders against it)
        let mut st = null_mut();
        h.check(unsafe { (sym!(h, b"hipStreamCreate\0", unsafe extern "C" fn(*mut *mut c_void) -> Err))(&mut st) }, "hipStreamCreate")?;
        h.stream = st;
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
    pub fn free(&self, b: DevBuf) -> Result<()> { self.check(unsafe { (sym!(self, b"hipFree\0", unsafe extern "C" fn(*mut c_void) -> Err))(b.ptr) }, "hipFree") }
    pub fn h2d(&self, dst: &DevBuf, src: &[u8]) -> Result<()> { self.h2d_at(dst, 0, src) }
    pub fn h2d_at(&self, dst: &DevBuf, off: usize, src: &[u8]) -> Result<()> {
        assert!(off + src.len() <= dst.bytes);
        self.check(unsafe { (sym!(self, b"hipMemcpy\0", unsafe extern "C" fn(*mut c_void, *const c_void, usize, c_int) -> Err))((dst.ptr as *mut u8).add(off) as _, src.as_ptr() as _, src.len(), 1) }, "memcpy h2d")
    }
    /// synchronous copy of host bytes to a raw device address
    pub fn h2d_ptr(&self, dst: *mut c_void, src: &[u8]) -> Result<()> {
        self.check(unsafe { (sym!(self, b"hipMemcpy\0", unsafe extern "C" fn(*mut c_void, *const c_void, usize, c_int) -> Err))(dst, src.as_ptr() as _, src.len(), 1) }, "memcpy h2d")
    }
    pub fn d2h_ptr(&self, dst: &mut [u8], src: *mut c_void) -> Result<()> {
        self.check(unsafe { (sym!(self, b"hipMemcpy\0", unsafe extern "C" fn(*mut c_void, *const c_void, usize, c_int) -> Err))(dst.as_mut_ptr() as _, src, dst.len(), 2) }, "memcpy d2h")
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
        Ok(Kernel(f))
    }
    /// args: pointers to each kernel argument value
    pub fn launch(&self, k: &Kernel, grid: (u32, u32, u32), block: (u32, u32, u32), shm: u32, args: &mut [*mut c_void]) -> Result<()> {
        self.check(unsafe {
            (sym!(self, b"hipModuleLaunchKernel\0", unsafe extern "C" fn(*mut c_void, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, *mut c_void, *mut *mut c_void, *mut *mut c_void) -> Err))
                (k.0, grid.0, grid.1, grid.2, block.0, block.1, block.2, shm, self.stream, args.as_mut_ptr(), null_mut())
        }, "launch")
    }
    pub fn run(&self, k: &Kernel, grid: (u32, u32, u32), block: u32, args: &mut Args) -> Result<()> { self.run_shm(k, grid, block, 0, args) }
    /// launch with `shm` bytes of dynamic LDS
    pub fn run_shm(&self, k: &Kernel, grid: (u32, u32, u32), block: u32, shm: u32, args: &mut Args) -> Result<()> {
        let mut ptrs: Vec<*mut c_void> = args.vals.iter_mut().map(|v| v as *mut u64 as *mut c_void).collect();
        self.launch(k, grid, (block, 1, 1), shm, &mut ptrs)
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
        self.check(unsafe { (sym!(self, b"hipStreamBeginCapture\0", unsafe extern "C" fn(*mut c_void, c_int) -> Err))(self.stream, 0) }, "hipStreamBeginCapture")
    }
    pub fn end_capture(&self) -> Result<Graph> {
        let mut g = null_mut();
        self.check(unsafe { (sym!(self, b"hipStreamEndCapture\0", unsafe extern "C" fn(*mut c_void, *mut *mut c_void) -> Err))(self.stream, &mut g) }, "hipStreamEndCapture")?;
        let mut e = null_mut();
        self.check(unsafe { (sym!(self, b"hipGraphInstantiate\0", unsafe extern "C" fn(*mut *mut c_void, *mut c_void, *mut c_void, *mut c_char, usize) -> Err))(&mut e, g, null_mut(), null_mut(), 0) }, "hipGraphInstantiate")?;
        Ok(Graph { exec: e })
    }
    /// destroy an instantiated graph (the caller must not launch it again; synchronise first if it may still run)
    pub fn graph_destroy(&self, g: Graph) -> Result<()> {
        self.check(unsafe { (sym!(self, b"hipGraphExecDestroy\0", unsafe extern "C" fn(*mut c_void) -> Err))(g.exec) }, "hipGraphExecDestroy")
    }
    pub fn graph_launch(&self, g: &Graph) -> Result<()> {
        self.check(unsafe { (sym!(self, b"hipGraphLaunch\0", unsafe extern "C" fn(*mut c_void, *mut c_void) -> Err))(g.exec, self.stream) }, "hipGraphLaunch")
    }
    pub fn memset(&self, b: &DevBuf, v: u8) -> Result<()> {
        self.check(unsafe { (sym!(self, b"hipMemset\0", unsafe extern "C" fn(*mut c_void, c_int, usize) -> Err))(b.ptr, v as c_int, b.bytes) }, "hipMemset")
    }
    pub fn timed<F: FnOnce() -> Result<()>>(&self, f: F) -> Result<f32> {
        let (a, b) = (self.event()?, self.event()?);
        self.record(&a)?; f()?; self.record(&b)?;
        self.elapsed(&a, &b)
    }
}

//! Opt-in launch trace: XTX_LAUNCH_TRACE=FILE writes one text line per GPU operation, in issue order (docs/TESTING.md
//! "Refactor safety", tools/trace_gate.sh, tools/trace_compare.py). Off by default: then every hook costs one relaxed
//! atomic load and nothing else (no allocation, no lock, no extra launch or synchronisation). The trace never changes
//! what runs on the GPU.
//! Captured hipGraphs: the launches inside a stream capture are recorded at capture time, between `C id` and `E id n`;
//! the stream is linear, so this is the node order of the graph. A replay is one `G id` line: the compare tool expands
//! it to the recorded nodes, which gives the execution order.
//! Lines (space separated):
//!   S label                      segment label (the prof::seg labels: "decode step A", "q4 mtp2 round", "prefill ub 2048 d0")
//!   C id | E id n                stream capture begin | end (n = recorded L and M lines)
//!   G id                         graph replay
//!   L kernel gx,gy,gz bx,by,bz shm args
//!                                kernel launch; args: one item per 8-byte argument slot, `p` = an address (pointers are not
//!                                deterministic and are not recorded), else the decimal slot value
//!   M kind bytes                 copy (h2d, d2h, d2d; suffix a = asynchronous on the stream) or memset (set)
//!   Y kind                       host synchronisation (stream, device, event)
//!   R n slot                     start of server request n (1, 2, ... per process) on slot (src/models/qwen4/serve.rs); not a GPU
//!                                operation: the compare tool splits the run stream into requests at these lines
use std::ffi::c_void;
use std::fmt::Write as _;
use std::io::Write as _;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::Mutex;

static ON: AtomicBool = AtomicBool::new(false);
static OUT: Mutex<Option<std::fs::File>> = Mutex::new(None);
static NEXT_GRAPH: AtomicU32 = AtomicU32::new(1);
static NEXT_REQ: AtomicU32 = AtomicU32::new(1);
/// (capture id, recorded nodes) of the open capture; id 0 = none
static CAP: Mutex<(u32, u32)> = Mutex::new((0, 0));

/// trace active (one relaxed load: the only cost of every hook when off)
#[inline(always)]
pub fn on() -> bool { ON.load(Ordering::Relaxed) }

/// open XTX_LAUNCH_TRACE once per process (called by Hip::new)
pub fn init() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        let Ok(p) = std::env::var("XTX_LAUNCH_TRACE") else { return };
        if p.is_empty() { return; }
        match std::fs::File::create(&p) {
            Ok(mut f) => {
                let _ = f.write_all(b"# xtx launch trace v1\n");
                *OUT.lock().unwrap() = Some(f);
                ON.store(true, Ordering::Relaxed);
            }
            Err(e) => eprintln!("XTX_LAUNCH_TRACE={p}: {e} (trace off)"),
        }
    });
}

fn emit(s: &str, node: bool) {
    if node { let mut c = CAP.lock().unwrap(); if c.0 != 0 { c.1 += 1; } }
    if let Some(f) = OUT.lock().unwrap().as_mut() { let _ = f.write_all(s.as_bytes()); }
}

/// kernel launch; `args` point to the 8-byte argument slots of hip::Args
pub fn launch(name: &str, grid: (u32, u32, u32), block: (u32, u32, u32), shm: u32, args: &[*mut c_void]) {
    let mut s = String::with_capacity(96 + 12 * args.len());
    let _ = write!(s, "L {name} {},{},{} {},{},{} {shm} ", grid.0, grid.1, grid.2, block.0, block.1, block.2);
    if args.is_empty() { s.push('-'); }
    for (i, a) in args.iter().enumerate() {
        if i > 0 { s.push(','); }
        let v = unsafe { (*a as *const u64).read_unaligned() };
        // canonical user-space address range (device, host-mapped): not recorded; an i64 or i32 scalar never reaches it
        if ((1u64 << 40)..(1u64 << 48)).contains(&v) { s.push('p'); } else { let _ = write!(s, "{v}"); }
    }
    s.push('\n');
    emit(&s, true);
}
pub fn mem(kind: &str, bytes: usize) { emit(&format!("M {kind} {bytes}\n"), true); }
pub fn sync(kind: &str) { emit(&format!("Y {kind}\n"), false); }
pub fn seg(label: &str) { emit(&format!("S {label}\n"), false); }
pub fn capture_begin() {
    let id = NEXT_GRAPH.fetch_add(1, Ordering::Relaxed);
    *CAP.lock().unwrap() = (id, 0);
    emit(&format!("C {id}\n"), false);
}
/// end of the open capture: its id (the Graph keeps it for the `G id` replay lines)
pub fn capture_end() -> u32 {
    let (id, n) = std::mem::replace(&mut *CAP.lock().unwrap(), (0, 0));
    emit(&format!("E {id} {n}\n"), false);
    id
}
pub fn graph_launch(id: u32) { emit(&format!("G {id}\n"), false); }
/// start of a server request on `slot` (before its prompt-cache restore and prefill)
pub fn request(slot: usize) {
    let n = NEXT_REQ.fetch_add(1, Ordering::Relaxed);
    emit(&format!("R {n} {slot}\n"), false);
}

#[cfg(test)]
mod tests {
    /// the line format read by tools/trace_compare.py (no GPU: the hooks are called directly)
    #[test]
    fn trace_line_format() {
        let p = std::env::temp_dir().join(format!("xtx_trace_unit_{}.txt", std::process::id()));
        std::env::set_var("XTX_LAUNCH_TRACE", &p);
        super::init();
        assert!(super::on());
        let mut slots: [u64; 4] = [0x7f12_3456_7000, 2048, (-1i32) as u32 as u64, 0];
        let args: Vec<*mut std::ffi::c_void> = slots.iter_mut().map(|v| v as *mut u64 as *mut std::ffi::c_void).collect();
        super::seg("prefill ub 2048 d0");
        super::launch("k_a", (2, 1, 1), (256, 1, 1), 1024, &args);
        super::sync("device");
        super::capture_begin();
        super::seg("decode step A");
        super::launch("k_b", (1, 1, 1), (64, 1, 1), 0, &args[..2]);
        super::mem("d2da", 16);
        let id = super::capture_end();
        super::graph_launch(id);
        super::request(2);
        let t = std::fs::read_to_string(&p).unwrap();
        std::env::remove_var("XTX_LAUNCH_TRACE");
        let _ = std::fs::remove_file(&p);
        let want = format!("# xtx launch trace v1\nS prefill ub 2048 d0\nL k_a 2,1,1 256,1,1 1024 p,2048,4294967295,0\nY device\nC {id}\n\
                            S decode step A\nL k_b 1,1,1 64,1,1 0 p,2048\nM d2da 16\nE {id} 2\nG {id}\nR 1 2\n");
        assert_eq!(t, want);
    }
}

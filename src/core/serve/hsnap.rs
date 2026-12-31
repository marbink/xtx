//! Recurrent-state snapshots in pinned host RAM (`--snapshots-host`, tiered K/V only). A device snapshot that leaves the
//! device pool while the pages of its prefix are still cached moves here (state + partial tail page, no K/V), and a later
//! request resumes from it. This file has the bookkeeping only: which slot to fill, which slot fits a prompt. A wrong match
//! would give wrong answers without an error, so a slot is used only when all of these hold:
//!  - its whole token list is a prefix of the prompt (compared token by token, not by a hash);
//!  - every full page of that prefix is cached, and attaching it gives exactly that many tokens (`attached`);
//!  - the stamp behind its data, written after the copy finished, belongs to the same token list.
use crate::core::hip::DevBuf;
use crate::core::kvpool::PAGE_TOKENS;
use crate::core::serve::http::SnapKind;

/// bytes of the stamp behind the state and the tail page
pub(crate) const STAMP: usize = 16;

/// `data` bytes of state and tail page, then the stamp
pub(crate) struct HostSnap { pub(crate) buf: DevBuf, valid: bool, pub(crate) toks: Vec<i32>, pub(crate) kind: SnapKind, used: u64 }

#[derive(Default)]
pub(crate) struct HostSnaps { slots: Vec<HostSnap>, data: usize, pub(crate) saves: u64, pub(crate) hits: u64, pub(crate) save_ms: f64, pub(crate) restore_ms: f64 }

/// tokens in the full pages of a prefix of `n` tokens
pub(crate) fn full_tokens(n: usize) -> usize { n / PAGE_TOKENS * PAGE_TOKENS }

fn stamp_of(toks: &[i32]) -> [u64; 2] {
    let mut h = 0x9e37_79b9_7f4a_7c15u64;
    for &t in toks { h = (h ^ t as u32 as u64).wrapping_mul(0xff51_afd7_ed55_8ccd); h ^= h >> 32; }
    [h, toks.len() as u64]
}

impl HostSnaps {
    /// `bufs`: pinned buffers of `data + STAMP` bytes
    pub(crate) fn new(bufs: Vec<DevBuf>, data: usize) -> Self {
        assert!(bufs.iter().all(|b| b.bytes >= data + STAMP));
        HostSnaps { slots: bufs.into_iter().map(|buf| HostSnap { buf, valid: false, toks: vec![], kind: SnapKind::End, used: 0 }).collect(), data, ..Default::default() }
    }
    pub(crate) fn on(&self) -> bool { !self.slots.is_empty() }
    pub(crate) fn len(&self) -> usize { self.slots.len() }
    pub(crate) fn in_use(&self) -> usize { self.slots.iter().filter(|s| s.valid).count() }
    pub(crate) fn bytes(&self) -> usize { self.slots.iter().map(|s| s.buf.bytes).sum() }
    pub(crate) fn get(&self, i: usize) -> &HostSnap { &self.slots[i] }
    pub(crate) fn token_lists(&self) -> impl Iterator<Item = &[i32]> { self.slots.iter().filter(|s| s.valid).map(|s| s.toks.as_slice()) }

    fn stamp_ptr(&self, i: usize) -> *mut u8 { unsafe { (self.slots[i].buf.ptr as *mut u8).add(self.data) } }
    fn write_stamp(&self, i: usize, v: [u64; 2]) { unsafe { std::ptr::write_unaligned(self.stamp_ptr(i) as *mut [u64; 2], v) } }
    fn read_stamp(&self, i: usize) -> [u64; 2] { unsafe { std::ptr::read_unaligned(self.stamp_ptr(i) as *const [u64; 2]) } }

    /// The slot for a new snapshot of `toks`. First a slot with the same tokens, then an empty one, one whose pages are gone,
    /// one that a longer snapshot of the same conversation replaces (here, in `device`, or the new one), an anchor, and only
    /// then the end of another conversation; the least recently used one of a class.
    pub(crate) fn victim(&self, toks: &[i32], device: &[&[i32]], cached: impl Fn(&[i32]) -> bool) -> usize {
        let longer = |s: &HostSnap, o: &[i32]| o.len() > s.toks.len() && o[..s.toks.len()] == s.toks[..];
        let class = |s: &HostSnap| -> u8 {
            if s.valid && s.toks == toks { 0 }
            else if !s.valid { 1 }
            else if !cached(&s.toks[..full_tokens(s.toks.len())]) { 2 }
            else if longer(s, toks) || device.iter().any(|o| longer(s, o)) || self.token_lists().any(|o| longer(s, o)) { 3 }
            else if s.kind != SnapKind::End { 4 }
            else { 5 }
        };
        (0..self.slots.len()).min_by_key(|&i| (class(&self.slots[i]), self.slots[i].used)).expect("host snapshots are on")
    }
    /// Slot `i` is about to be overwritten: not usable until `commit`, also when the copy fails.
    pub(crate) fn begin(&mut self, i: usize) { self.slots[i].valid = false; self.write_stamp(i, [0; 2]); }
    /// The copy into slot `i` is finished (the caller waited for it).
    pub(crate) fn commit(&mut self, i: usize, toks: &[i32], kind: SnapKind, used: u64) {
        self.write_stamp(i, stamp_of(toks));
        let s = &mut self.slots[i];
        s.toks = toks.to_vec(); s.kind = kind; s.used = used; s.valid = true;
    }
    pub(crate) fn drop_slot(&mut self, i: usize) { self.slots[i].valid = false; }
    pub(crate) fn touch(&mut self, i: usize, used: u64) { self.slots[i].used = used; }

    /// The longest usable snapshot of a proper prefix of `prompt` that is longer than `min`. One whose pages are gone or whose
    /// stamp is not that of its tokens is dropped for good: pages computed again later are not the ones it was taken with.
    pub(crate) fn find(&mut self, prompt: &[i32], min: usize, cached: impl Fn(&[i32]) -> bool) -> Option<usize> {
        loop {
            let i = (0..self.slots.len()).filter(|&i| {
                let s = &self.slots[i];
                s.valid && s.toks.len() > min && s.toks.len() < prompt.len() && prompt[..s.toks.len()] == s.toks[..]
            }).max_by_key(|&i| self.slots[i].toks.len())?;
            let n = self.slots[i].toks.len();
            if self.read_stamp(i) != stamp_of(&prompt[..n]) {
                println!("prompt cache: ERROR host snapshot {i} of {n} tokens has the stamp of other data, dropped");
            } else if cached(&prompt[..full_tokens(n)]) {
                return Some(i);
            }
            self.drop_slot(i);
        }
    }
    /// `got` tokens of cached pages were attached for snapshot `i`: usable only when these are all its full pages
    pub(crate) fn attached(&mut self, i: usize, got: usize) -> bool {
        let ok = self.slots[i].valid && got == full_tokens(self.slots[i].toks.len());
        if !ok { self.drop_slot(i); }
        ok
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::kvpool::KvPool;
    const D: usize = 32;

    /// host snapshots over ordinary memory; the memory must outlive them
    fn snaps(mem: &mut [Vec<u8>]) -> HostSnaps {
        HostSnaps::new(mem.iter_mut().map(|v| DevBuf { ptr: v.as_mut_ptr() as *mut _, bytes: v.len() }).collect(), D)
    }
    fn mem(n: usize) -> Vec<Vec<u8>> { vec![vec![0u8; D + STAMP]; n] }
    fn conv(id: i32, n: usize) -> Vec<i32> { (0..n as i32).map(|t| if t == 3 { 1000 + id } else { t }).collect() }
    fn put(s: &mut HostSnaps, i: usize, t: &[i32], kind: SnapKind, used: u64) { s.begin(i); s.commit(i, t, kind, used); }
    fn grow(t: &[i32], n: usize) -> Vec<i32> { let mut v = t.to_vec(); v.extend(vec![7; n]); v }

    #[test]
    fn finds_the_longest_proper_prefix() {
        let mut m = mem(3); let mut s = snaps(&mut m);
        let a = conv(1, 300);
        put(&mut s, 0, &a[..130], SnapKind::End, 1); put(&mut s, 1, &a[..200], SnapKind::End, 2); put(&mut s, 2, &a, SnapKind::End, 3);
        assert_eq!(s.find(&grow(&a, 5), 0, |_| true), Some(2));
        assert_eq!(s.find(&a, 0, |_| true), Some(1), "the prompt itself is not a proper prefix");
        assert_eq!(s.find(&a, 200, |_| true), None, "the device has as much");
    }

    /// one other token anywhere in the list, first, middle or in the partial tail page: no match
    #[test]
    fn one_other_token_is_no_match() {
        let mut m = mem(1); let mut s = snaps(&mut m);
        let a = conv(1, 200);
        put(&mut s, 0, &a, SnapKind::End, 1);
        for k in [0, 3, 63, 64, 100, 191, 192, 199] {
            let mut p = grow(&a, 50); p[k] += 1;
            assert_eq!(s.find(&p, 0, |_| true), None, "token {k}");
        }
        assert_eq!(s.find(&grow(&a, 50), 0, |_| true), Some(0));
    }

    /// two conversations of equal length: each gets its own slot, and exchanged data is noticed
    #[test]
    fn exchanged_conversations_are_noticed() {
        let mut m = mem(2); let mut s = snaps(&mut m);
        let (a, b) = (conv(1, 200), conv(2, 200));
        put(&mut s, 0, &a, SnapKind::End, 1); put(&mut s, 1, &b, SnapKind::End, 2);
        assert_eq!(s.find(&grow(&a, 9), 0, |_| true), Some(0));
        assert_eq!(s.find(&grow(&b, 9), 0, |_| true), Some(1));
        let (x, y) = (s.slots[0].buf.ptr, s.slots[1].buf.ptr);
        s.slots[0].buf.ptr = y; s.slots[1].buf.ptr = x;   // the state of b under the tokens of a
        assert_eq!(s.find(&grow(&a, 9), 0, |_| true), None);
        assert_eq!(s.find(&grow(&b, 9), 0, |_| true), None);
        assert_eq!(s.in_use(), 0);
    }

    /// a copy that did not finish leaves no usable snapshot, neither the old nor the new one
    #[test]
    fn unfinished_copy_is_not_used() {
        let mut m = mem(1); let mut s = snaps(&mut m);
        let (a, b) = (conv(1, 200), conv(2, 200));
        put(&mut s, 0, &a, SnapKind::End, 1);
        s.begin(0);
        assert_eq!(s.find(&grow(&a, 9), 0, |_| true), None);
        assert_eq!(s.find(&grow(&b, 9), 0, |_| true), None);
        s.slots[0].valid = true;   // even with a wrong flag: the stamp is missing
        assert_eq!(s.find(&grow(&a, 9), 0, |_| true), None);
    }

    /// with the real page pool: valid while every page of the prefix is cached, dropped for good once one is gone
    #[test]
    fn needs_every_page_of_the_prefix() {
        let mut m = mem(1); let mut s = snaps(&mut m);
        let mut p = KvPool::new(8, 8, 2, false);
        let a = conv(1, 5 * PAGE_TOKENS + 10);
        let q = grow(&a, 20);
        p.ensure_slot_pages(0, a.len()).unwrap(); p.register_full_pages(0, &a); p.release_slot(0);
        put(&mut s, 0, &a, SnapKind::End, 1);
        assert_eq!(s.find(&q, 0, |t| p.has_prefix(t)), Some(0));
        let got = p.match_prefix(0, &q[..full_tokens(a.len())]);
        assert!(s.attached(0, got));
        p.release_slot(0);
        // another conversation needs 4 pages of 8: 3 are free, so one of the five cached pages goes
        p.ensure_slot_pages(1, 4 * PAGE_TOKENS).unwrap();
        assert!(!p.has_prefix(&a[..full_tokens(a.len())]));
        assert_eq!(s.find(&q, 0, |t| p.has_prefix(t)), None);
        // the pages come back (computed again): the old state stays dropped
        p.release_slot(1);
        p.ensure_slot_pages(0, a.len()).unwrap(); p.register_full_pages(0, &a);
        assert!(p.has_prefix(&a[..full_tokens(a.len())]));
        assert_eq!(s.find(&q, 0, |t| p.has_prefix(t)), None);
    }

    /// fewer attached pages than the prefix has (or more): not usable, and not tried again
    #[test]
    fn partly_attached_prefix_is_refused() {
        for got in [0, PAGE_TOKENS, 2 * PAGE_TOKENS, 4 * PAGE_TOKENS] {
            let mut m = mem(1); let mut s = snaps(&mut m);
            let a = conv(1, 3 * PAGE_TOKENS + 1);
            put(&mut s, 0, &a, SnapKind::End, 1);
            assert!(!s.attached(0, got));
            assert_eq!(s.find(&grow(&a, 9), 0, |_| true), None);
        }
    }

    #[test]
    fn eviction_order() {
        let mut m = mem(5); let mut s = snaps(&mut m);
        let t: Vec<Vec<i32>> = (0..5).map(|i| conv(i, 200)).collect();
        let new = conv(9, 200);
        put(&mut s, 0, &t[0], SnapKind::End, 1);
        put(&mut s, 1, &t[1], SnapKind::End, 2);
        put(&mut s, 2, &t[2], SnapKind::Branch, 9);
        put(&mut s, 3, &t[3], SnapKind::End, 8);
        assert_eq!(s.victim(&new, &[], |_| true), 4, "empty slot");
        put(&mut s, 4, &t[4], SnapKind::End, 7);
        let gone = |x: &[i32]| x[3] != t[4][3];
        let longer = grow(&t[3], 30);
        assert_eq!(s.victim(&t[1], &[&longer], gone), 1, "same tokens");
        assert_eq!(s.victim(&new, &[&longer], gone), 4, "pages gone");
        assert_eq!(s.victim(&new, &[&longer], |_| true), 3, "a longer one of the conversation in the device pool");
        assert_eq!(s.victim(&longer, &[], |_| true), 3, "the new one is longer");
        assert_eq!(s.victim(&new, &[], |_| true), 2, "anchor before the ends");
        s.drop_slot(2); put(&mut s, 2, &t[2], SnapKind::End, 9);
        assert_eq!(s.victim(&new, &[], |_| true), 0, "least recently used");
        s.touch(0, 10);
        assert_eq!(s.victim(&new, &[], |_| true), 1);
    }
}

//! Image cells in a token sequence. Each embedding of an image is one token of the prompt with an id above the vocabulary:
//! `CELL | image << 12 | cell`. The image number stands for the content (vision/store.rs gives the same content the same
//! number), so the prompt cache, the page hashes and the snapshots tell images apart without knowing about them. The model
//! reads the placeholder id for the per-token tables and the rows of the encoder for the embedding.
use std::any::Any;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

pub const CELL: i32 = 1 << 30;
pub const MAX_CELLS: usize = 1 << 12;
pub const MAX_IMAGES: usize = 1 << 18;

/// the server has an image encoder (set once at load)
static ON: AtomicBool = AtomicBool::new(false);
pub fn enable() { ON.store(true, Ordering::SeqCst); }
pub fn on() -> bool { ON.load(Ordering::SeqCst) }

#[inline] pub fn is_cell(t: i32) -> bool { t >= CELL }
#[inline] pub fn cell(image: usize, i: usize) -> i32 { CELL | (image << 12 | i) as i32 }
#[inline] pub fn image_of(t: i32) -> usize { ((t & !CELL) >> 12) as usize }
#[inline] pub fn index_of(t: i32) -> usize { (t & (MAX_CELLS as i32 - 1)) as usize }

/// (position, id) of the first cell of every image of a sequence
pub fn first_cells(toks: &[i32]) -> Vec<(usize, i32)> {
    toks.iter().enumerate().filter(|(_, &t)| is_cell(t) && index_of(t) == 0).map(|(i, &t)| (i, t)).collect()
}

/// An image that a request holds on to until it ends (its rows may be needed again after a swap)
#[derive(Clone)]
pub struct Held { pub image: usize, pub _keep: Arc<dyn Any + Send + Sync> }

/// the first id of a prompt that is neither in the vocabulary nor a cell of the request's own images
pub fn bad_id(prompt: &[i32], held: &[Held], n_vocab: usize) -> Option<i32> {
    prompt.iter().copied().find(|&t| t < 0 || (t as usize >= n_vocab && !(is_cell(t) && held.iter().any(|h| h.image == image_of(t)))))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn ids() {
        let t = cell(MAX_IMAGES - 1, MAX_CELLS - 1);
        assert!(t > 0 && is_cell(t) && image_of(t) == MAX_IMAGES - 1 && index_of(t) == MAX_CELLS - 1);
        let p = [1, 2, cell(5, 0), cell(5, 1), 3, cell(5, 0), cell(5, 1)];
        assert_eq!(first_cells(&p), vec![(2, cell(5, 0)), (5, cell(5, 0))]);
        let held = [Held { image: 5, _keep: Arc::new(()) }];
        assert_eq!(bad_id(&p, &held, 100), None);
        assert_eq!(bad_id(&p, &[], 100), Some(cell(5, 0)));
        assert_eq!(bad_id(&[1, 100], &held, 100), Some(100));
    }
}

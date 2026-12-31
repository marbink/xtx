//! Image input of Qwen4: preprocessing (prep), the encoder on the GPU (vit), the images of the server (store).
pub mod prep;
pub mod store;
pub mod vit;
pub use prep::Config;

/// width of an encoder row = n_embd
pub const EMBD: usize = 2048;
/// `<|image_pad|>`
pub const IMAGE_PAD: i32 = 248056;
/// the vocabulary id of a prompt token: image cells are the placeholder
#[inline] pub fn plain(t: i32) -> i32 { if crate::core::serve::media::is_cell(t) { IMAGE_PAD } else { t } }

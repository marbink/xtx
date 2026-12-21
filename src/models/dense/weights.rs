//! Dense weight plan (docs/REFACTOR_PLAN.md 10.7): where each GGUF tensor goes in the device weight blocks, and the matrix
//! descriptors that the GEMV launches get. `plan` is pure (GGUF tensor table and hyper-parameters in, blocks out; no GPU),
//! so a Tier 0 test checks it. The layout lines use the format of tools/layout_hash.py (`B`, `C`, `M`); their FNV-1a hash
//! is the layout hash of the model (tests/ref/<model>/model.json).
use super::hparams::{dims, Hp};
use crate::core::gguf::{Gguf, QType};
use anyhow::{Context, Result};

/// alignment of every copy inside a block (as the Qwen4 plan)
pub const ALIGN: usize = 256;

/// one host -> device copy: offset in the block, tensor index, length (the whole tensor)
#[derive(Clone, Debug, PartialEq)]
pub struct Copy { pub dst: usize, pub tensor: usize, pub len: usize }
/// one matrix of a block: role, offset in the block, type, row length, rows
#[derive(Clone, Debug, PartialEq)]
pub struct MatDesc { pub role: &'static str, pub off: usize, pub qtype: QType, pub k: usize, pub rows: usize }
#[derive(Clone, Debug, PartialEq)]
pub struct Block { pub label: String, pub bytes: usize, pub copies: Vec<Copy>, pub mats: Vec<MatDesc> }
#[derive(Clone, Debug, PartialEq)]
pub struct Plan { pub blocks: Vec<Block> }

/// role of a per-layer matrix in the plan (the tensor name without "blk.N." and ".weight")
fn role(name: &str) -> Option<&'static str> {
    Some(match name {
        "attn_q" => "q", "attn_k" => "k", "attn_v" => "v", "attn_output" => "o", "attn_gate" => "attn_gate",
        "ffn_gate" => "gate", "ffn_up" => "up", "ffn_down" => "down",
        "output" => "lm_head", "token_embd" => "token_embd",
        _ => return None,
    })
}

/// the type name of a layout line: the kernel suffix, also for a type without kernels yet (the hash does not change when
/// its kernels are added)
fn tname(q: QType) -> &'static str {
    q.kname().unwrap_or(match q {
        QType::Q5K => "q5_k", QType::IQ1S => "iq1_s", QType::IQ1M => "iq1_m", QType::IQ2XXS => "iq2_xxs", QType::IQ2XS => "iq2_xs",
        QType::NVFP4 => "nvfp4", _ => "?",
    })
}

/// The blocks: one per layer (the tensors of Hp::expected in order: for llama attn_norm, q, k, v, o, ffn_norm, gate, up,
/// down), the head (output_norm, output when
/// present), token_embd (also the LM head when the embeddings are tied: no second copy), and the global F32 tensors
/// (rope_freqs) when present. Every copy starts at a multiple of ALIGN.
pub fn plan(g: &Gguf, hp: &Hp) -> Result<Plan> {
    let mut blocks: Vec<Block> = vec![];
    let exp = hp.expected();
    let mut cur: Option<Block> = None;
    for (name, _, _) in &exp {
        let label = match name.strip_prefix("blk.") {
            Some(r) => format!("layer_{}", r.split('.').next().unwrap()),
            None if name == "output_norm.weight" || name == "output.weight" => "head".into(),
            None if name == "token_embd.weight" => "token_embd".into(),
            None => "globals".into(),
        };
        if cur.as_ref().map(|b| b.label != label).unwrap_or(true) {
            if let Some(b) = cur.take() { blocks.push(b); }
            cur = Some(Block { label, bytes: 0, copies: vec![], mats: vec![] });
        }
        let b = cur.as_mut().unwrap();
        let ti = *g.index.get(name.as_str()).with_context(|| format!("missing {name}"))?;
        let t = &g.tensors[ti];
        let dst = b.bytes.div_ceil(ALIGN) * ALIGN;
        let len = t.n_bytes() as usize;
        b.copies.push(Copy { dst, tensor: ti, len });
        let short = name.trim_end_matches(".weight");
        let short = short.rsplit('.').next().unwrap();
        let d = dims(&t.dims);
        if let (Some(r), 2) = (role(short), d.len()) {
            b.mats.push(MatDesc { role: r, off: dst, qtype: t.qtype, k: d[0] as usize, rows: d[1] as usize });
            if r == "token_embd" && hp.tied { b.mats.push(MatDesc { role: "lm_head", off: dst, qtype: t.qtype, k: d[0] as usize, rows: d[1] as usize }); }
        }
        b.bytes = dst + len;
    }
    if let Some(b) = cur.take() { blocks.push(b); }
    Ok(Plan { blocks })
}

impl Plan {
    pub fn total_bytes(&self) -> usize { self.blocks.iter().map(|b| b.bytes).sum() }
    /// the layout lines: `B index label bytes`, then per block its copies `C offset tensor 0 length` and its matrices
    /// `M role offset type row_length rows 0` (the last field: the expert stride of the Qwen4 format, 0 here)
    pub fn lines(&self, g: &Gguf) -> Vec<String> {
        let mut out = vec![];
        for (i, b) in self.blocks.iter().enumerate() {
            out.push(format!("B {i} {} {}", b.label, b.bytes));
            for c in &b.copies { out.push(format!("C {} {} 0 {}", c.dst, g.tensors[c.tensor].name, c.len)); }
            for m in &b.mats { out.push(format!("M {} {} {} {} {} 0", m.role, m.off, tname(m.qtype), m.k, m.rows)); }
        }
        out
    }
}

/// FNV-1a 64 of the lines (each line followed by a newline)
pub fn layout_hash(lines: &[String]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for l in lines { for &b in l.as_bytes().iter().chain(b"\n") { h ^= b as u64; h = h.wrapping_mul(0x100000001b3); } }
    h
}

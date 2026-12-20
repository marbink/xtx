//! Qwen4 (GGUF arch `qwen4exp`) bring-up, phase 1: hyper-parameters, the expected tensor map, the PLE n-gram hash and
//! a host gather of PLE table rows. The forward pass itself is specified in docs/QWEN4.md (not implemented yet).
//!
//! Commands:
//!   xtx q4-check <gguf> [--ple FILE]                 hparams + tensor map vs the expectation (missing / unexpected / shape)
//!   xtx ple-rows <gguf> --tokens a,b,.. [--out E.f32] [--ple FILE]
//!                                                     PLE table rows per token (llama.cpp hash, EOS reset); --out dumps
//!                                                     the gathered + dequantised [n_tokens, 16*128] f32 embedding
//!   xtx ple-bench <gguf> [--n 4096] [--threads 1,4,16] [--ple FILE]
//!                                                     row gather latency: O_DIRECT reads (NVMe) and mmap re-reads (page cache)
use crate::core::gguf::{Gguf, QType, TensorInfo, PLE_TABLE};
use crate::{flag, opt};
use anyhow::{bail, Context, Result};
use std::time::Instant;

pub const MAX_PLE_HEADS: usize = 32;
/// optional F32 [1] multiplier of the gathered PLE rows (llama.cpp per_layer_tok_embd_s; absent in the current GGUFs)
pub const PLE_SCALE: &str = "per_layer_token_embd.scale";

/// qwen4exp hyper-parameters (keys as written by the converter, see llama.cpp src/models/qwen4exp.cpp load_arch_hparams)
#[derive(Debug, Clone)]
pub struct Hp {
    pub n_layer_all: usize,      // block_count (incl. the MTP block)
    pub n_nextn: usize,          // nextn_predict_layers
    pub n_embd: usize,
    pub n_vocab: usize,
    pub n_ctx_train: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub head_dim: usize,         // key_length == value_length
    pub n_rot: usize,            // rope.dimension_count
    pub rope_sections: Vec<u64>,
    pub rope_base: f64,
    pub eps: f64,
    pub n_expert: usize,
    pub n_expert_used: usize,
    pub n_ff_exp: usize,
    pub n_ff_shexp: usize,
    pub ssm_conv: usize,
    pub ssm_inner: usize,
    pub ssm_state: usize,
    pub ssm_groups: usize,
    pub ssm_dt_rank: usize,
    pub recurrent: Vec<bool>,    // per layer (n_layer_all): Gated DeltaNet, else QSA full attention
    pub hc: usize,               // hyper-connection streams
    pub hc_rank: usize,          // hyper-connection low rank
    pub idx_heads: usize,
    pub idx_dim: usize,
    pub idx_top_k: usize,
    pub compress: Vec<u64>,      // per layer, 0 = no QSA (dense attention) / not an attention layer
    pub kpool: usize,            // the shared compress ratio
    pub ple_layers: Vec<usize>,
    pub ple_ngram: usize,
    pub ple_per_ngram: usize,
    pub ple_conv: usize,
    pub ple_eos: i64,
    pub ple_image: i64,
    pub ple_dim: usize,          // embedding_length_per_layer_input (row length of the table)
    pub ple_mult: Vec<u64>,
    pub ple_off: Vec<u64>,
    pub ple_vocab: Vec<u64>,
}

impl Hp {
    pub fn n_layer(&self) -> usize { self.n_layer_all - self.n_nextn }
    pub fn ple_heads(&self) -> usize { (self.ple_ngram - 1) * self.ple_per_ngram }
    pub fn from_gguf(g: &Gguf) -> Result<Self> {
        let arch = g.get_s("general.architecture").unwrap_or("?");
        if arch != "qwen4exp" { bail!("architecture {arch}, expected qwen4exp"); }
        let k = |s: &str| format!("qwen4exp.{s}");
        let u = |s: &str| g.get_u(&k(s)).with_context(|| format!("missing {}", k(s))).map(|v| v as usize);
        let arr = |s: &str| g.get_arr_u(&k(s)).with_context(|| format!("missing array {}", k(s)));
        let n_layer_all = u("block_count")?;
        let n_nextn = g.get_u(&k("nextn_predict_layers")).unwrap_or(0) as usize;
        let n_layer = n_layer_all - n_nextn;
        let recurrent = match g.get_arr_u(&k("attention.recurrent_layers")) {
            Some(v) => v.iter().map(|&x| x != 0).collect(),
            None => { let iv = g.get_u(&k("full_attention_interval")).unwrap_or(4) as usize; (0..n_layer_all).map(|i| i < n_layer && (i + 1) % iv != 0).collect() }
        };
        let compress = arr("attention.compress_ratios")?;
        let mut kpool = 0usize;
        for &r in &compress { if r != 0 { if kpool != 0 && kpool != r as usize { bail!("QSA layers must share one compress ratio"); } kpool = r as usize; } }
        let ple_layers: Vec<usize> = g.get_arr_u(&k("ple.layers")).unwrap_or_default().iter().map(|&x| x as usize).collect();
        let has_ple = !ple_layers.is_empty();
        let pu = |s: &str| if has_ple { u(s) } else { Ok(0) };
        let hp = Hp {
            n_layer_all, n_nextn,
            n_embd: u("embedding_length")?,
            n_vocab: g.get_arr_u("tokenizer.ggml.token_type").map(|v| v.len()).unwrap_or(0),
            n_ctx_train: u("context_length")?,
            n_head: u("attention.head_count")?, n_head_kv: u("attention.head_count_kv")?,
            head_dim: u("attention.key_length")?, n_rot: u("rope.dimension_count")?,
            rope_sections: arr("rope.dimension_sections")?,
            rope_base: g.get_f(&k("rope.freq_base")).context("rope.freq_base")?,
            eps: g.get_f(&k("attention.layer_norm_rms_epsilon")).context("rms eps")?,
            n_expert: u("expert_count")?, n_expert_used: u("expert_used_count")?,
            n_ff_exp: u("expert_feed_forward_length")?, n_ff_shexp: u("expert_shared_feed_forward_length")?,
            ssm_conv: u("ssm.conv_kernel")?, ssm_inner: u("ssm.inner_size")?, ssm_state: u("ssm.state_size")?,
            ssm_groups: u("ssm.group_count")?, ssm_dt_rank: u("ssm.time_step_rank")?,
            recurrent,
            hc: u("hyper_connection.count")?, hc_rank: u("hyper_connection.low_rank")?,
            idx_heads: u("attention.indexer.head_count")?, idx_dim: u("attention.indexer.key_length")?,
            idx_top_k: u("attention.indexer.top_k")?,
            compress, kpool,
            ple_ngram: pu("ple.ngram_size")?, ple_per_ngram: pu("ple.heads_per_ngram")?, ple_conv: pu("ple.conv_kernel")?,
            ple_eos: pu("ple.eos_token_id")? as i64,
            ple_image: g.get_u(&k("ple.image_token_id")).unwrap_or(0) as i64,
            ple_dim: pu("embedding_length_per_layer_input")?,
            ple_mult: if has_ple { arr("ple.layer_multipliers")? } else { vec![] },
            ple_off: if has_ple { arr("ple.head_offsets")? } else { vec![] },
            ple_vocab: if has_ple { arr("ple.head_vocab_sizes")? } else { vec![] },
            ple_layers,
        };
        // the checks llama.cpp makes at load (qwen4exp.cpp)
        if hp.hc <= 1 { bail!("hyper_connection.count must be > 1"); }
        if hp.recurrent.len() != n_layer_all || hp.compress.len() != n_layer_all { bail!("per-layer arrays must have {n_layer_all} entries"); }
        if hp.kpool == 1 || (hp.kpool > 0 && hp.idx_top_k % hp.kpool != 0) { bail!("compress ratio must be > 1 and divide top_k"); }
        if has_ple {
            if hp.ple_layers.len() != 1 { bail!("only one PLE layer is supported (llama.cpp)"); }
            let nh = hp.ple_heads();
            if hp.ple_ngram < 2 || hp.ple_ngram > 8 || nh == 0 || nh > MAX_PLE_HEADS { bail!("PLE n-gram {} / heads {nh} out of range", hp.ple_ngram); }
            if hp.ple_mult.len() < hp.ple_ngram || hp.ple_off.len() < nh || hp.ple_vocab.len() < nh { bail!("PLE arrays too short"); }
            for h in 0..nh { if hp.ple_vocab[h] == 0 || hp.ple_off[h] + hp.ple_vocab[h] > i32::MAX as u64 { bail!("PLE head {h} range"); } }
            for &l in &hp.ple_layers { if l >= n_layer_all || !hp.recurrent[l] { bail!("PLE layer {l} must be a linear-attention layer"); } }
        }
        Ok(hp)
    }

    /// Expected tensors: (name, dims as stored in the GGUF). `ple_rows`: rows of the PLE table (from the file if present).
    pub fn expected(&self, ple_rows: Option<u64>) -> Vec<(String, Vec<u64>)> {
        let (e, hcd, lr, hc) = (self.n_embd as u64, (self.hc * self.n_embd) as u64, self.hc_rank as u64, self.hc as u64);
        let (nx, ff, fs) = (self.n_expert as u64, self.n_ff_exp as u64, self.n_ff_shexp as u64);
        let mut v: Vec<(String, Vec<u64>)> = vec![];
        let mut add = |n: String, d: &[u64]| v.push((n, d.to_vec()));
        add("token_embd.weight".into(), &[e, self.n_vocab as u64]);
        add("output.weight".into(), &[e, self.n_vocab as u64]);
        add("output_hc_norm.weight".into(), &[hcd]);
        add("output_hc_down.weight".into(), &[hcd, lr]);
        add("output_hc_up.weight".into(), &[lr, hcd]);
        if !self.ple_layers.is_empty() {
            let need = (0..self.ple_heads()).map(|h| self.ple_off[h] + self.ple_vocab[h]).max().unwrap_or(0);
            add(PLE_TABLE.into(), &[self.ple_dim as u64, ple_rows.unwrap_or(need).max(need)]);
        }
        let (kd, vd) = ((self.ssm_state * self.ssm_groups) as u64, (self.ssm_state * self.ssm_dt_rank) as u64);
        let hd = self.head_dim as u64;
        for il in 0..self.n_layer_all {
            let b = |s: &str| format!("blk.{il}.{s}");
            add(b("hc_attn_norm.weight"), &[hcd]);
            add(b("hc_attn_up.weight"), &[lr, hcd]);
            add(b("hc_attn_down_inject.weight"), &[hcd, lr + hc]);
            add(b("hc_ffn_norm.weight"), &[hcd]);
            add(b("hc_ffn_up.weight"), &[lr, hcd]);
            add(b("hc_ffn_down_inject.weight"), &[hcd, lr + hc]);
            if self.recurrent[il] {
                add(b("attn_qkv_gate.weight"), &[e, 2 * kd + 2 * vd]);
                add(b("ssm_conv1d.weight"), &[self.ssm_conv as u64, 2 * kd + vd]);
                add(b("ssm_dt.bias"), &[self.ssm_dt_rank as u64]);
                add(b("ssm_a"), &[self.ssm_dt_rank as u64]);
                add(b("ssm_beta_alpha.weight"), &[e, 2 * self.ssm_dt_rank as u64]);
                add(b("ssm_norm.weight"), &[self.ssm_state as u64]);
                add(b("ssm_out.weight"), &[vd, e]);
            } else {
                add(b("attn_q.weight"), &[e, 2 * hd * self.n_head as u64]);
                add(b("attn_k.weight"), &[e, hd * self.n_head_kv as u64]);
                add(b("attn_v.weight"), &[e, hd * self.n_head_kv as u64]);
                add(b("attn_output.weight"), &[hd * self.n_head as u64, e]);
                add(b("attn_q_norm.weight"), &[hd]);
                add(b("attn_k_norm.weight"), &[hd]);
                add(b("indexer.q_proj.weight"), &[e, (self.idx_heads * self.idx_dim) as u64]);
                add(b("indexer.k_proj.weight"), &[e, self.idx_dim as u64]);
                add(b("indexer.q_norm.weight"), &[self.idx_dim as u64]);
                add(b("indexer.k_norm.weight"), &[self.idx_dim as u64]);
            }
            if self.ple_layers.contains(&il) {
                let pin = (self.ple_dim * self.ple_heads()) as u64;
                add(b("ple_key.weight"), &[pin, hcd]);
                add(b("ple_value.weight"), &[pin, e]);
                add(b("ple_norm_key.weight"), &[hcd]);
                add(b("ple_norm_query.weight"), &[hcd]);
                add(b("ple_norm_conv.weight"), &[hcd]);
                add(b("ple_conv1d.weight"), &[self.ple_conv as u64, hcd]);
            }
            add(b("ffn_gate_inp.weight"), &[e, nx]);
            add(b("ffn_gate_inp_shexp.weight"), &[e]);
            add(b("ffn_gate_exps.weight"), &[e, ff, nx]);
            add(b("ffn_up_exps.weight"), &[e, ff, nx]);
            add(b("ffn_down_exps.weight"), &[ff, e, nx]);
            add(b("ffn_gate_shexp.weight"), &[e, fs]);
            add(b("ffn_up_shexp.weight"), &[e, fs]);
            add(b("ffn_down_shexp.weight"), &[fs, e]);
            if il >= self.n_layer() {
                add(b("nextn.eh_proj.weight"), &[2 * e, e]);
                add(b("nextn.enorm.weight"), &[e]);
                add(b("nextn.hnorm.weight"), &[hcd]);
                add(b("nextn.hc_head_norm.weight"), &[hcd]);
                add(b("nextn.hc_head_down.weight"), &[hcd, lr]);
                add(b("nextn.hc_head_up.weight"), &[lr, hcd]);
            }
        }
        v
    }

    /// PLE n-gram context of a token: ctx[0] = the token, ctx[s] = the token s positions back; `prev` = the n-1 preceding
    /// tokens oldest first (< 0 = missing). An EOS (ple.eos_token_id) or a missing predecessor ends the window: it and
    /// everything older read as EOS; the token's own EOS does not cut (llama.cpp llm_graph_input_qwen4exp_ple::set_input).
    pub fn ple_ctx(&self, tok: i64, prev: &[i64]) -> Vec<i64> {
        let n = self.ple_ngram;
        let mut ctx = vec![tok; n];
        let mut cut = false;
        for s in 1..n {
            let t = if cut { -1 } else { prev[n - 1 - s] };
            cut = cut || t < 0 || t == self.ple_eos;
            ctx[s] = if cut { self.ple_eos } else { t };
        }
        ctx
    }
    /// table rows of the ple_heads() heads: for n = 2..=ngram, mixed = xor_{j<n} ctx[j]*mult[j] (u64, wrapping),
    /// head h of that n-gram: mixed % vocab[h] + offset[h]
    pub fn ple_rows(&self, ctx: &[i64]) -> Vec<u32> {
        let mut rows = vec![0u32; self.ple_heads()];
        for n in 2..=self.ple_ngram {
            let mut mixed = (ctx[0] as u64).wrapping_mul(self.ple_mult[0]);
            for j in 1..n { mixed ^= (ctx[j] as u64).wrapping_mul(self.ple_mult[j]); }
            for gi in 0..self.ple_per_ngram {
                let h = (n - 2) * self.ple_per_ngram + gi;
                rows[h] = (mixed % self.ple_vocab[h] + self.ple_off[h]) as u32;
            }
        }
        rows
    }
    /// ple_rows(ple_ctx(tok, prev)) without heap allocations (the host gather of every decode step / MTP round, W7): the same
    /// context rule and the same row arithmetic; prev = the ple_ngram - 1 preceding tokens oldest first (< 0 = missing).
    /// Writes ple_heads() rows to out (ple_ngram <= 8, checked at load: MAX_PLE_HEADS bounds the heads)
    pub fn ple_rows_into(&self, tok: i64, prev: &[i64], out: &mut [u32]) {
        let n = self.ple_ngram;
        let mut ctx = [tok; 8];
        let mut cut = false;
        for s in 1..n {
            let t = if cut { -1 } else { prev[n - 1 - s] };
            cut = cut || t < 0 || t == self.ple_eos;
            ctx[s] = if cut { self.ple_eos } else { t };
        }
        for nn in 2..=n {
            let mut mixed = (ctx[0] as u64).wrapping_mul(self.ple_mult[0]);
            for j in 1..nn { mixed ^= (ctx[j] as u64).wrapping_mul(self.ple_mult[j]); }
            for gi in 0..self.ple_per_ngram {
                let h = (nn - 2) * self.ple_per_ngram + gi;
                out[h] = (mixed % self.ple_vocab[h] + self.ple_off[h]) as u32;
            }
        }
    }
    /// rows for a whole sequence starting at position 0
    pub fn ple_rows_seq(&self, toks: &[i64]) -> Vec<Vec<u32>> {
        let np = self.ple_ngram - 1;
        (0..toks.len()).map(|i| {
            let prev: Vec<i64> = (0..np).map(|k| { let p = i as i64 - np as i64 + k as i64; if p < 0 { -1 } else { toks[p as usize] } }).collect();
            self.ple_rows(&self.ple_ctx(toks[i], &prev))
        }).collect()
    }
}

/// IQ4_NL row -> f32 (host reference of kernels/lib/qtypes.h T_IQ4_NL::deq; same expression d * kvalue)
pub fn deq_iq4nl(row: &[u8], out: &mut [f32]) {
    const KV: [i8; 16] = [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113];
    for (bi, b) in row.chunks_exact(18).enumerate() {
        let d = f16_to_f32(u16::from_le_bytes([b[0], b[1]]));
        for j in 0..16 {
            out[32 * bi + j] = d * KV[(b[2 + j] & 0xF) as usize] as f32;
            out[32 * bi + j + 16] = d * KV[(b[2 + j] >> 4) as usize] as f32;
        }
    }
}
pub fn f16_to_f32(h: u16) -> f32 {
    let (s, e, m) = ((h >> 15) as u32, ((h >> 10) & 0x1F) as u32, (h & 0x3FF) as u32);
    let bits = if e == 0 {
        if m == 0 { s << 31 } else { let mut e2 = 127 - 15 + 1; let mut m2 = m; while m2 & 0x400 == 0 { m2 <<= 1; e2 -= 1; } (s << 31) | (e2 << 23) | ((m2 & 0x3FF) << 13) }
    } else if e == 31 { (s << 31) | 0x7F80_0000 | (m << 13) } else { (s << 31) | ((e + 127 - 15) << 23) | (m << 13) };
    f32::from_bits(bits)
}

fn open(a: &[String], path: &str) -> Result<Gguf> {
    // PLE-only shard: --ple-file F (--ple F is still accepted when F is not on / off / auto)
    let f = opt(a, "--ple-file").or_else(|| opt(a, "--ple").filter(|v| !["on", "off", "auto"].contains(v)));
    let shards: Vec<String> = f.map(|s| s.split(',').map(String::from).collect()).unwrap_or_default();
    Gguf::open_with(path, &shards)
}

fn table<'a>(g: &'a Gguf) -> Result<(&'a TensorInfo, usize)> {
    let t = g.tensor(PLE_TABLE).context("no PLE table: the split / --ple shard holding per_layer_token_embd is missing")?;
    if t.qtype != QType::IQ4NL { bail!("PLE table type {:?}: only IQ4_NL is handled", t.qtype); }
    Ok((t, t.dims[0] as usize / 32 * 18))
}

/// `xtx q4-check`: hparams and the tensor map
pub fn check_cmd(a: &[String], path: &str) -> Result<()> {
    let g = open(a, path)?;
    let hp = Hp::from_gguf(&g)?;
    let nqsa = (0..hp.n_layer()).filter(|&i| !hp.recurrent[i]).count();
    println!("qwen4exp: {} layers + {} MTP, n_embd {}, vocab {}, ctx_train {}", hp.n_layer(), hp.n_nextn, hp.n_embd, hp.n_vocab, hp.n_ctx_train);
    println!("  attention: {} QSA layers {:?}, heads {}/{} x {}, rope {} dims sections {:?} base {}, eps {:e}", nqsa,
             (0..hp.n_layer_all).filter(|&i| !hp.recurrent[i]).collect::<Vec<_>>(), hp.n_head, hp.n_head_kv, hp.head_dim, hp.n_rot,
             hp.rope_sections, hp.rope_base, hp.eps);
    println!("  QSA indexer: {} heads x {}, top_k {} cells, compress (k-pool) {} -> {} pools + tail <= {}", hp.idx_heads, hp.idx_dim,
             hp.idx_top_k, hp.kpool, hp.idx_top_k / hp.kpool.max(1), hp.kpool.saturating_sub(1));
    println!("  GDN: conv {}, state {}, groups {}, v heads {}, inner {}", hp.ssm_conv, hp.ssm_state, hp.ssm_groups, hp.ssm_dt_rank, hp.ssm_inner);
    println!("  MoE: {} experts top-{} ff {} + shared ff {}", hp.n_expert, hp.n_expert_used, hp.n_ff_exp, hp.n_ff_shexp);
    println!("  hyper-connections: {} streams, low rank {}", hp.hc, hp.hc_rank);
    if !hp.ple_layers.is_empty() {
        println!("  PLE: layer(s) {:?}, {}-gram, {} heads ({} per n-gram) x {} dims, conv {} dilation {}, eos {} image {}",
                 hp.ple_layers, hp.ple_ngram, hp.ple_heads(), hp.ple_per_ngram, hp.ple_dim, hp.ple_conv, hp.ple_ngram, hp.ple_eos, hp.ple_image);
    }
    println!("files: {} + {} more{}", path, g.extra.len(), if g.missing.is_empty() { String::new() } else { format!(", missing {:?}", g.missing) });
    for (p, _, _) in &g.extra { println!("  + {p}"); }
    let ple_rows = g.tensor(PLE_TABLE).ok().map(|t| t.dims[1]);
    let exp = hp.expected(ple_rows);
    let (mut missing, mut bad) = (vec![], vec![]);
    for (n, d) in &exp {
        match g.tensor(n) {
            Ok(t) => if &t.dims != d { bad.push(format!("{n}: {:?} vs expected {:?}", t.dims, d)); },
            Err(_) => missing.push(n.clone()),
        }
    }
    let names: std::collections::HashSet<&str> = exp.iter().map(|(n, _)| n.as_str()).collect();
    let unexpected: Vec<&str> = g.tensors.iter().map(|t| t.name.as_str()).filter(|n| !names.contains(n) && *n != PLE_SCALE).collect();
    println!("tensor map: {} expected, {} present, {} missing, {} unexpected, {} shape mismatches", exp.len(), g.tensors.len(),
             missing.len(), unexpected.len(), bad.len());
    for m in &missing { println!("  missing {m}{}", if m == PLE_TABLE { " (PLE off: the table split / --ple shard is absent)" } else { "" }); }
    for u in &unexpected { println!("  unexpected {u}"); }
    for b in &bad { println!("  shape {b}"); }
    let only_ple_missing = missing.iter().all(|m| m == PLE_TABLE);
    if !only_ple_missing || !unexpected.is_empty() || !bad.is_empty() { bail!("tensor map does not match"); }
    println!("tensor map OK{}", if missing.is_empty() { "" } else { " (without the PLE table)" });
    Ok(())
}

/// `xtx ple-rows`: per-token rows; --out dumps the gathered embedding [n_tokens, heads*dim] f32
pub fn rows_cmd(a: &[String], path: &str) -> Result<()> {
    let g = open(a, path)?;
    let hp = Hp::from_gguf(&g)?;
    let toks: Vec<i64> = opt(a, "--tokens").context("--tokens")?.split(',').map(|v| v.trim().parse().unwrap()).collect();
    let rows = hp.ple_rows_seq(&toks);
    for (i, r) in rows.iter().enumerate() { println!("t{i} id {} rows {:?}", toks[i], r); }
    if let Some(out) = opt(a, "--out") {
        let (t, rb) = table(&g)?;
        let data = g.bytes(t);
        let mut emb = vec![0f32; toks.len() * hp.ple_heads() * hp.ple_dim];
        for (i, r) in rows.iter().enumerate() {
            for (h, &row) in r.iter().enumerate() {
                let o = (i * hp.ple_heads() + h) * hp.ple_dim;
                deq_iq4nl(&data[row as usize * rb..(row as usize + 1) * rb], &mut emb[o..o + hp.ple_dim]);
            }
        }
        if let Ok(st) = g.tensor(PLE_SCALE) {
            let b = g.bytes(st);
            let sc = f32::from_le_bytes([b[0], b[1], b[2], b[3]]);
            for v in emb.iter_mut() { *v *= sc; }
            println!("PLE scale {sc}");
        }
        std::fs::write(out, crate::as_bytes(&emb))?;
        println!("wrote {} x {} f32 -> {out}", toks.len(), hp.ple_heads() * hp.ple_dim);
    }
    Ok(())
}

/// `xtx ple-bench`: latency of the per-token gather (16 rows of 72 bytes, random 4 KiB pages of the 10.7 GiB table)
pub fn bench_cmd(a: &[String], path: &str) -> Result<()> {
    use std::os::unix::fs::{FileExt, OpenOptionsExt};
    let g = open(a, path)?;
    let hp = Hp::from_gguf(&g)?;
    let (t, rb) = table(&g)?;
    let file = g.file_path(t, path).to_string();
    let base = if t.file == 0 { g.data_start } else { g.extra[t.file - 1].2 } as u64 + t.offset;
    let nrows = t.dims[1];
    let n: usize = opt(a, "--n").map(|v| v.parse().unwrap()).unwrap_or(4096);
    let threads: Vec<usize> = opt(a, "--threads").unwrap_or("1,4,16").split(',').map(|v| v.parse().unwrap()).collect();
    let heads = hp.ple_heads();
    // pseudo-random token triples -> real hash rows (the access pattern of real text is not random; this is the worst case)
    let mut s = 0x9E37_79B9_7F4A_7C15u64 ^ std::process::id() as u64 ^ Instant::now().elapsed().as_nanos() as u64;
    let mut rnd = || { s ^= s << 13; s ^= s >> 7; s ^= s << 17; s };
    let mut tok_rows: Vec<Vec<u32>> = Vec::with_capacity(n);
    for _ in 0..n {
        let ctx: Vec<i64> = (0..hp.ple_ngram).map(|_| (rnd() % hp.n_vocab as u64) as i64).collect();
        tok_rows.push(hp.ple_rows(&ctx));
    }
    let pct = |v: &mut Vec<f64>, p: f64| { v.sort_by(|a, b| a.partial_cmp(b).unwrap()); v[((v.len() - 1) as f64 * p) as usize] };
    println!("ple-bench: table {file} rows {nrows} x {rb} B, {heads} rows per token, {n} tokens (random 3-grams)");
    // 1) O_DIRECT: every row read from the device (4 KiB aligned read covering the row; rows never straddle 2 pages
    //    unless the 72-byte row crosses a 4 KiB boundary, then 8 KiB)
    const O_DIRECT: i32 = 0o40000;
    for &nt in &threads {
        let f = std::fs::OpenOptions::new().read(true).custom_flags(O_DIRECT).open(&file).with_context(|| format!("O_DIRECT open {file}"))?;
        let f = std::sync::Arc::new(f);
        let per = n.div_ceil(nt);
        let t0 = Instant::now();
        let lat: Vec<Vec<f64>> = std::thread::scope(|sc| {
            let hs: Vec<_> = (0..nt).map(|ti| {
                let f = f.clone(); let tr = &tok_rows;
                sc.spawn(move || {
                    let lay = std::alloc::Layout::from_size_align(8192, 4096).unwrap();
                    let buf = unsafe { std::slice::from_raw_parts_mut(std::alloc::alloc(lay), 8192) };
                    let mut l = vec![];
                    for i in ti * per..((ti + 1) * per).min(tr.len()) {
                        let t1 = Instant::now();
                        for &r in &tr[i] {
                            let off = base + r as u64 * rb as u64;
                            let a0 = off & !4095; let len = if (off + rb as u64 - 1) & !4095 != a0 { 8192 } else { 4096 };
                            f.read_exact_at(&mut buf[..len], a0).unwrap();
                        }
                        l.push(t1.elapsed().as_secs_f64() * 1e6);
                    }
                    unsafe { std::alloc::dealloc(buf.as_mut_ptr(), lay) };
                    l
                })
            }).collect();
            hs.into_iter().map(|h| h.join().unwrap()).collect()
        });
        let wall = t0.elapsed().as_secs_f64();
        let mut all: Vec<f64> = lat.into_iter().flatten().collect();
        let (p50, p99) = (pct(&mut all, 0.5), pct(&mut all, 0.99));
        println!("  O_DIRECT  {nt:2} threads: per token ({heads} serial reads in a thread) p50 {p50:7.1} us p99 {p99:7.1} us | throughput {:.0} tokens/s = {:.0} reads/s",
                 n as f64 / wall, (n * heads) as f64 / wall);
    }
    // 2) mmap gather: first pass (whatever the page cache holds: mostly misses for random rows), second pass (hits)
    let data = g.bytes(t);
    if flag(a, "--no-mmap") { return Ok(()); }
    let mut sink = 0u32;
    for pass in ["mmap 1st (cold-ish)", "mmap 2nd (page cache)"] {
        let mut lat = vec![];
        let t0 = Instant::now();
        for r in &tok_rows {
            let t1 = Instant::now();
            for &row in r { let o = row as usize * rb; for k in (0..rb).step_by(8) { sink = sink.wrapping_add(data[o + k] as u32); } }
            lat.push(t1.elapsed().as_secs_f64() * 1e6);
        }
        let wall = t0.elapsed().as_secs_f64();
        let (p50, p99) = (pct(&mut lat, 0.5), pct(&mut lat, 0.99));
        println!("  {pass:22}: per token p50 {p50:7.2} us p99 {p99:7.1} us | {:.0} tokens/s", n as f64 / wall);
    }
    if sink == 0xFFFF_FFFF { println!("{sink}"); }
    Ok(())
}

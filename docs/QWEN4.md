# Qwen4-35B-A3B (`qwen4exp`) Technical Specification in `xtx`

This document describes the architecture, memory layout, GPU kernels, and runtime behavior of **Qwen4-35B-A3B** in `xtx`.
All numbers reflect measurements on one AMD Radeon RX 7900 XTX (`gfx1100`, 24.56 GB VRAM, ROCm 10.2.0).

## 1. Model Structure

Qwen4-35B-A3B (`qwen4exp`, mixed-quantisation GGUF `UD-IQ3_XXS`) has 40 trunk layers and 1 MTP draft layer (`blk.40`).

| Parameter | Value |
| --- | --- |
| Trunk layers | 40 (30 Gated DeltaNet + 10 QSA full attention at layers 3, 7, ..., 39) |
| Hidden dimension (`D`) | 2048 |
| Hyper-connection streams (`HC`) | 4 (`HD = 8192`), low-rank mixer dimension 256 |
| Vocabulary size | 248320 |
| RMS norm epsilon | `1e-6` |
| Attention heads (Q / KV × dim) | 16 / 2 × 256 |
| RoPE | IMRoPE, 64 of 256 dims, sections `[11, 11, 10, 0]`, base `1e7`, no YaRN scaling |
| QSA indexer | 4 heads × 128 dims, 4-cell pools, top 512 pools (`2048` cells) + up to 3 tail cells |
| Gated DeltaNet | Conv width 4, state 128, 16 groups, 32 value heads, inner dim 4096 |
| MoE | 256 routed experts (top 8, `ff = 512`) + 1 sigmoid-gated shared expert (`ff = 512`) |
| PLE | Layer 1 only, 3-gram hash, 16 heads × 128 dims, depthwise conv width 4, dilation 3 |
| MTP | 1 block (`blk.40`), 4 streams, QSA attention, own HC head mixer |
| Native training context | 1048576 tokens (`xtx` supports up to `262144` via QSA; default server `ctx = 131072`) |

### GGUF Files and Tensor Types (`UD-IQ3_XXS`)

- **Shard 1** (`16.02 GiB`, 911 tensors): contains all trunk weights, `token_embd`, `output`, and the MTP block (`blk.40`).
- **Shard 2** (`10.73 GiB`, 1 tensor): contains `per_layer_token_embd.weight` (`IQ4_NL`, `[128, 160003584]`).
- **Quantisation mix**: `IQ3_XXS` (4.59 GiB), `IQ3_S` (4.30 GiB), `IQ4_XS` (3.19 GiB), `Q4_K` (1.57 GiB), `Q8_0` (0.99 GiB), `Q6_K` (0.97 GiB), `IQ4_NL` (0.27 GiB + 10.73 GiB PLE), `BF16` (0.07 GiB), `F32` (0.09 GiB), and `F16` (`ple_conv1d`).

## 2. Forward Pass

Notation: `rms(v) = v / sqrt(mean(v^2) + eps)`, `sigma(x) = sigmoid(x)`, and `W . x` denotes a GGML matrix-vector product.

### 2.1 Hyper-Connection Residual Stream

Each token holds 4 residual streams `R` (`[2048, 4]`, `8192` values).
At token entry, `xtx` replicates `token_embd[tok]` (`IQ4_NL`) across all 4 streams.

Each sub-block runs `hc_mix`:
```text
xn_s   = rms(R_s) * norm[s]                      (for stream s in 0..3)
li     = down_inject . concat(xn_0..xn_3) / 4    (256 low-rank + 4 inject rows)
lo     = silu(li[0:256])
gate   = up . lo                                 (8192 values)
mixed  = (1/4) * sum_s(xn_s * sigma(gate_s))     (2048 values)
inject = li[256:260]                             (4 values)
```

After the sub-block computes `out`, `hc_combine` updates `R`:
```text
R_s += 2 * sigma(inject_s) * out
```

Per trunk layer `il`:
1. If `il == 1` and PLE is active, run `R = ple(R)`.
2. Run `hc_mix` for the token mixer, run GDN or QSA attention, and apply `hc_combine`.
3. Run `hc_mix` for the FFN, run MoE, and apply `hc_combine`.

At the output head:
1. Save `h_nextn = R` (`8192` floats) as the trunk input for MTP.
2. Run `output_hc_mix(R)` (without `inject`).
3. Compute `logits = output . x` (`Q6_K`, 248320 rows).

### 2.2 Gated DeltaNet Layers (30 Layers)

- `attn_qkv_gate` (`Q6_K`, `[2048 -> 12288]`) produces `qkv` (`8192`) and `z` (`4096`) in one projection.
- `ssm_beta_alpha` (`Q8_0`, `[2048 -> 64]`) produces `beta` (`0..31`) and `alpha` (`32..63`).
- A 4-tap causal depthwise conv, delta-rule state update (`32 × 128 × 128`), and `rms(o) * ssm_norm * sigma(z)` output gate complete the block.
- In prefill, `XTX_Q4_GDN_WY=1` runs a two-stage parallel WY WMMA scan (`gdn_wy_prep` + `gdn_scan_wy`) that reuses inactive MoE scratch memory. Setting `XTX_Q4_GDN_WY=0` selects the legacy single-stage `gdn_scan_c` kernel, and `XTX_GDN_CHUNK=0` selects the exact sequential scan.

### 2.3 QSA Sparse Attention Layers (10 Trunk + 1 MTP)

Each attention layer computes `Q` and output gate (`[2048 -> 8192]`), `K` (`[2048 -> 512]`), and `V` (`[2048 -> 512]`), applies per-head Q/K RMSNorm and 64-dim IMRoPE, and outputs `attn_output . (attn * sigma(gate))`.

The lightning indexer (`BF16` weights) selects active KV pools:
```text
k_raw       = indexer.k_proj . x                                  (128 dims, no norm, no RoPE)
k_pool      = rope(rms(mean(4 k_raw)) * indexer.k_norm, pool_pos) (computed when pos % 4 == 3)
q_h         = rope(rms(indexer.q_proj . x)_h * indexer.q_norm, pos)
score(pool) = sum_h(relu(q_h . k_pool)) / sqrt(128)
```

Each token attends to the top `min(n_pools, 512)` complete pools (`<= 2048` keys) plus the `(pos + 1) mod 4` tail keys (`<= 2051` keys total).
At `pos <= 2050`, every complete pool is selected, so QSA uses the dense short-context fast path (`QSA_SHORT_MAX = 2050`).

#### Compact 16-Slot Raw Indexer Ring (`IDXR_RING = 16`)

Completed pools in `idxp` never read old `k_raw` entries again.
`xtx` stores `k_raw` in a 16-slot ring per attention layer (`11 × 16 × 256 B = 44 KB` total) instead of a full-context buffer (`352 MB` at `ctx 131072`).
Three prior tail slots plus up to `BMAX = 8` parallel verify tokens occupy at most 11 consecutive positions.
Therefore, slots never collide modulo 16 during verify or MTP rollback.
In prefill, `q4b_idx_pool` runs before `q4b_idx_raw`: it reads cells `>= pos0` directly from `iproj` and cells `< pos0` from the ring.
`q4b_idx_raw` then writes only the final incomplete pool tail (`pos >= (end & ~3)`) into the ring.
Each VRAM snapshot and host-RAM cache entry stores this `44 KB` ring inside `state_regions()`.

### 2.4 MoE

- Router: `ffn_gate_inp` (`F32`, `[2048 -> 256]`), softmax, top 8, renormalised.
- Routed experts: SwiGLU gate/up (`[2048 -> 512]`) and down (`[512 -> 2048]`).
- Shared expert: `Q8_0` (`ff = 512`), gated by `sigma(ffn_gate_inp_shexp . x)`.

### 2.5 Per-Layer N-Gram Embedding (PLE, Layer 1)

For each token, the host hashes the 2-gram and 3-gram token history (`ctx[0..2]`, cut at EOS `248044`) into 16 row indices in the 160M-row `IQ4_NL` table on SSD (`16 × 72 B = 1152 B` per token).
A 16-thread `preadv2(RWF_NOWAIT)` pool gathers rows in parallel with GPU kernels.
In speculative decode (`XTX_Q4_PLE_PIPE=1`), the host streams per-draft `hipGraph` steps so `pending` overlaps `draft_0` and each draft token overlaps subsequent draft steps and GPU part A (embedding + layer 0).
In prefill (`XTX_Q4_PLE_PF=1`), the host deduplicates repeated row IDs within each chunk, sorts unique reads by file offset across 16 work-stealing threads into double-buffered pinned memory (`h2d_async`), overlaps chunk 0 with layer 0, and gathers chunk `k + 1` while the GPU runs chunk `k`.

On the GPU, layer 1 dequantises the 16 rows into `e` (`[2048]`), projects `ple_key . e` and `ple_value . e` (`BF16`), gates each stream against `R`, runs a 4-tap dilation-3 depthwise conv (`F16`, 9-token recurrent history ring), and adds the result to `R`.
`--ple off` skips the block (zero-table fallback for debugging only; model quality drops sharply without PLE).

### 2.6 MTP Draft Layer (`blk.40`)

1. Normalise `token_embd[next_tok]` and each stream of `h_nextn`, and project with `nextn.eh_proj` (`Q4_K`, `[4096 -> 2048]`).
2. Run one 4-stream QSA attention + MoE layer (with its own KV cache and indexer cache).
3. Run `nextn.hc_head` and project with the compact draft LM head (`32768` rows, `55.2 MB`).

At load, `xtx` requantises the MTP `Q4_K` HC mixers to `Q8_0` (`XTX_Q4_MTP_Q8=1`) so draft and ingest steps use the fused `Q8_0` mixer kernels.

## 3. KV Cache Formats and Rotations

`xtx` stores KV caches in pool-contiguous 4-key groups per head (16 keys = 4 pools), with V scales laid out as `[pool][8][4]` so `kv_regions()` copies 22 contiguous slices instead of 176.
Default format: hybrid `-ctk f16 -ctv q8_0` with orthonormal Walsh-Hadamard rotation (`V` by `H_64`).

| Mode | Flags | K Bytes / Key / Head | V Bytes / Key / Head | 11-Layer KV at 131k |
| --- | --- | ---: | ---: | ---: |
| FP16 | `-ctk f16 -ctv f16` | 512 B | 512 B | 2816 MB |
| Hybrid (default) | `-ctk f16 -ctv q8_0` | 512 B | 272 B (`H_64`) | **2156 MB** |
| Full Q8_0 | `-ctk q8_0 -ctv q8_0` | 272 B (`H_256`) | 272 B (`H_64`) | **1496 MB** |

- Decode, verify, and ingest use fused `q4_attn_idx_prep`, `q4v_attn_idx_prep`, and `q4v_ingest_kv_idx_prep` (`XTX_Q4_QSAFUSE=1`) for all three formats.
- Sparse prefill attention uses single-pass fused `q4b_fdxs_sel1_fused_{hh,hq,qq}` (`XTX_Q4_FDXFUSE=1`) with wave-local `expf`, double-buffered LDS, and in-register `H_64` inverse rotation.

## 4. Speculative Decoding and Adaptive Draft Vocabulary

All speculative paths are exact: the target model verifies every draft token and produces bit-identical greedy tokens (or exact rejection-sampled tokens when `temperature > 0`).

- **Adaptive `MTPa3` (`--spec-draft-n-max 3 --mtp-adaptive on`)**: an EMA policy (`alpha 0.15`, `prior 0.78`, calibrated cost `3.85 + 1.75 * nd + 0.02 * pos/1k ms`) chooses 2 or 3 draft steps per round. Inside `<tool_call>`, draft depth defaults to 3 (`XTX_Q4_TCDEPTH=3`).
- **SuffixDecoding (`XTX_Q4_NGRAM=1`, `XTX_Q4_SUFFIX=1`, `BMAX=8`)**: proposes up to 4 tokens on standard suffix matches and up to 7 tokens on matches >= 8 tokens (`XTX_Q4_SUFFIX_MINEXT=8`) from prompt and cross-turn response suffixes when the two-slope cost model predicts higher throughput than MTP.
- **Adaptive draft vocabulary (`src/adapt.rs`)**: tracks observed token frequencies (half-life `262144` tokens, persisted in `/state/draft_vocab.counts`) and mixes current prompt tokens into the 32768-row compact draft head on GPU via `gather_rows` (`0.39 ms`).
- **Single-token trailing prefill fast path (`XTX_Q4_LAST_DEC=1`)**: routes a single trailing prompt token (or full-cache-hit final token) through `Decoder::step` plus `ingest_last_tok(1)` instead of batched prefill.
- **Startup `hipGraph` warmup (`Spec::warmup`, `Decoder::warmup`)**: pre-captures all active MTP, streamed draft, SuffixDecoding, and single-token decode `hipGraph` objects at server load without running kernels.

## 5. Memory Budget (`ctx 131072`, Default Hybrid KV)

Measured on one RX 7900 XTX (`24560 MB` total VRAM, `--ub 2048`, `--ple on`, `--mtp 3`):

| Component | `decode-bench` | `xtx serve` (4 snapshots) |
| --- | ---: | ---: |
| Resident weights (40 layers + embd + head + MTP) | 16464 MB | 16464 MB |
| KV cache (11 attention layers, `K f16 + V q8_0`) | 2156 MB | 2156 MB |
| Indexer cache (`idxp` pooled + 44 KB `idxr` ring) | 92 MB | 92 MB |
| Live GDN + PLE recurrent state (2 rollback slots) | 128 MB | 128 MB |
| Prefill scratch (`ub 2048`, default-aware FP16 sizing) | 453 MB | 453 MB |
| VRAM prompt-cache snapshots (`4 × 68.1 MB`) | — | 272 MB |
| Draft head (`55.2 MB`), sampler, MTP verify, HIP overhead | ~123 MB | ~171 MB |
| **Total `xtx` process VRAM** | **19416 MB** | **19736 MB** |

Host-RAM prompt cache (`--cache-ram 1024`):
- Each cached prefix stores `kv_regions(pos)` (`17.5 KB/token` with hybrid KV and the 16-slot `idxr` ring) plus `state_regions()` (`68.1 MB`) in 16 MB pinned host pages.
- Anchor snapshots keep system, tool, and turn boundaries in VRAM for fast multi-turn reuse.

## 6. Chat Template, Grammar, and Verification

- **Chat template (`src/chat4.rs`)**: emits `Reasoning effort is set to {effort}.`, places tools in the system block, formats assistant turns as `<think>...</think>...<tool_call>...</tool_call>`, and uses role `tool` for tool results.
- **Control-token protection**: prevents user or tool text from injecting special tokens (`<|im_start|>`, `<|im_end|>`, `<tool_call>`).
- **Grammar (`src/grammar4.rs`)**: enforces valid `<tool_call>` XML/JSON structure during generation.
- **Verification commands**:
  - `cargo test --release --locked` runs the Rust unit test suite (23 tests).
  - `./tools/bench_suite.sh <tag>` runs the reproducible zero-duplicate PP, TG, MTP parity, and 6-turn live server suite.
  - `xtx q4-forward <gguf> --tokens-file F --last 256 --dump DIR --names none` dumps reference logits for PPL, KL, and top-1 checks.
  - `xtx q4-sample-test <gguf>` checks sampled speculative distribution equivalence.

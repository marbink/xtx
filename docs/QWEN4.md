# Qwen4-35B-A3B (GGUF arch `qwen4exp`) in xtx: specification and plan

Status (2026-12-05): phase 1. Q0 (quant types) done, Q1 started (split GGUF loading, hparams / tensor-map check, PLE
hash + host gather, llama.cpp oracle). The forward pass is not implemented yet. Numbers are marked **measured** or
**estimated**; everything else is read from the reference implementation (llama.cpp with qwen4exp support,
`src/models/qwen4exp.cpp`, `src/llama-memory-hybrid-idx.*`, commit 1579b02) and from the UD-IQ3_XXS GGUF.

## 1. The model at a glance

| | Qwen3.6-35B-A3B (qwen35moe) | Qwen4-35B-A3B (qwen4exp) |
|---|---|---|
| trunk | 40 layers, 30 Gated DeltaNet + 10 full attention (every 4th) | same layout (GDN, attention at 3, 7, ..., 39) |
| residual | one stream [2048] + RMSNorm per sub-block | **hyper-connections**: 4 streams [2048 x 4], low-rank gated mixer per sub-block, no norms |
| attention | dense GQA 16/2 x 256, IMRoPE 64 dims | same projections + **QSA**: lightning indexer, 4-cell key pools, top 512 pools (2048 cells) + tail |
| GDN | gated norm with silu(z) | gated norm with **sigmoid(z)**; q/k/v/z in one fused matrix `attn_qkv_gate` |
| MoE | 256 x top-8, ff 512 + sigmoid-gated shared expert | identical |
| extra | - | **PLE** (per-layer n-gram embedding) in layer 1: a 160M-row table (11.5 GB) in the second GGUF split |
| head | output_norm + output | hc head mixer (acts as the norm) + output (Q6_K, 248320) |
| MTP | 1 block (blk.40), plain residual | 1 block, hyper-connection streams, QSA attention, own hc head mixer |
| context | 262144 | 1048576 (`context_length`), no YaRN / rope scaling keys |

Hyper-parameters (`xtx q4-check`): n_embd 2048, vocab 248320, rms eps 1e-6, heads 16/2 x 256, rope 64 dims sections
[11,11,10,0] base 1e7, GDN conv 4 / state 128 / 16 groups / 32 v heads / inner 4096, MoE 256 x top-8 ff 512 + shared
512, hc 4 streams low rank 256, indexer 4 heads x 128 top_k 2048 compress 4, PLE layer [1] 3-gram 16 heads x 128 conv 4.

### Files and tensor types (UD-IQ3_XXS)
- split 1: 911 tensors, 16.02 GiB; split 2: only `per_layer_token_embd.weight` IQ4_NL [128, 160003584] (10.73 GiB).
- MTP is in split 1 (blk.40). A separate Q8_0 MTP GGUF also exists (own token_embd / output); not needed.
- Types: IQ3_S 4.30 GiB (experts), IQ3_XXS 4.59 (expert gate/up in 24 layers), IQ4_XS 3.19, Q4_K 1.57 (all of blk.40
  and some down_exps), Q6_K 0.97 (output, attn_qkv_gate), Q8_0 0.99 (hc, shared expert, attention), IQ4_NL 0.27 +
  10.73 (token_embd, PLE table), BF16 0.07 (indexer, ple_key/value), F16 (ple_conv1d), F32 0.09.
- New to xtx: IQ3_XXS, Q4_K, IQ4_NL, F16 (Q0, section 6).

## 2. Forward pass (one token or a ubatch of T tokens)

Notation: `rms(v)` = v / sqrt(mean(v^2) + eps); `W.x` = GGML matmul (W stored [K, N], y[N]); sigma = sigmoid.

### 2.1 Residual streams and the hyper-connection mixer
Residual state `R` = [2048, 4] per token, initialised to 4 copies of `token_embd[tok]` (IQ4_NL).

`hc_mix(R; norm[8192], down_inject[8192 -> 256+4] or down[8192 -> 256], up[256 -> 8192])`:
```
xn_s   = rms(R_s) * norm[s]                    (per stream s, over 2048; norm is [2048, 4], gamma folded to 1+w)
li     = down_inject . concat(xn_0..xn_3) / 4  (260 rows: 256 "lo" then 4 "inject")
lo     = silu(li[0:256])
gate   = up . lo                               (8192 = [2048, 4])
mixed  = (1/4) sum_s xn_s * sigma(gate_s)      (the sub-block input, [2048])
inject = li[256:260]                           ([4])
```
`hc_combine(R, out, inject)`: `R_s += 2 sigma(inject_s) * out` (zero inject = plain residual add).

Per trunk layer il:
```
if il is a PLE layer: R = ple(R)                                  (2.5, before the attention mixer)
(x, inj) = hc_mix(R; hc_attn_norm, hc_attn_down_inject, hc_attn_up)
R = hc_combine(R, GDN(x) or QSA_attention(x), inj)
(x, inj) = hc_mix(R; hc_ffn_norm, hc_ffn_down_inject, hc_ffn_up)
R = hc_combine(R, MoE(x), inj)
```
Head: `h_nextn = R` (8192 floats, the MTP input); `x = hc_mix(R; output_hc_norm, output_hc_down, output_hc_up)` with no
inject (this replaces output_norm); `logits = output . x`.

### 2.2 Gated DeltaNet layers (30)
As Qwen3.6 except: `attn_qkv_gate` Q6_K [2048 -> 12288] gives qkv (8192) and z (4096) in one GEMV; `ssm_beta_alpha`
Q8_0 [2048 -> 64] gives beta (rows 0..31) then alpha (32..63); the output gate is `rms(o) * ssm_norm * sigma(z)` (silu in
Qwen3.6). conv1d (4 taps), dt bias, A, the delta rule and the 32 x 128 x 128 state are unchanged.

### 2.3 QSA attention layers (10 + MTP)
Projections as Qwen3.6: `attn_q` Q8_0 [2048 -> 8192] = q and output gate interleaved per head; `attn_k`/`attn_v`
[2048 -> 512]; q/k RMSNorm [256]; IMRoPE on the first 64 dims, sections [11,11,10,0], base 1e7, text positions (p,p,p,0);
output `attn_output . (attn * sigma(gate))`.

Lightning indexer (BF16 weights, cache dtype = KV dtype):
```
k_raw  = indexer.k_proj . x                       (128, no norm, no rope) -> indexer cache row [raw 128 | pooled 128]
pool   = 4 consecutive cells in sequence order; when the 4th cell of a pool is written:
         k_pool = rope(rms(mean of the 4 k_raw) * indexer.k_norm, pos of the pool's first cell)  -> pooled half of the 4th row
q_i    = rope(rms(indexer.q_proj . x)_h * indexer.q_norm, pos)   (4 heads x 128)
score(pool) = sum_h relu(q_h . k_pool) / sqrt(128)    over complete pools that end at or before the token
selected = top min(n_pools, 512) pools (= 2048 cells) + the (pos+1) mod 4 most recent cells (incomplete pool tail)
attention = dense GQA flash attention over the selected cells only (<= 2051 keys), causal within the ubatch
```
At context <= 2051 every complete pool is selected, so QSA equals dense causal attention (the first xtx milestone can use
dense attention and stay exact up to 2k). A token's own just-completed pool competes in the top-k like the others.
Per layer the indexer adds a [128] raw key + [128] pooled key per 4 cells (compact form: 128 + 32 per cell).

### 2.4 MoE
Identical to Qwen3.6: router `ffn_gate_inp` F32 [2048 -> 256], softmax, top 8, renormalised; experts gate/up
[2048 -> 512], swiglu, down [512 -> 2048]; shared expert (Q8_0, ff 512) gated by `sigma(ffn_gate_inp_shexp . x)`.

### 2.5 PLE (per-layer n-gram embedding), layer 1 only
Row hash (host side in llama.cpp, `llm_graph_input_qwen4exp_ple::set_input`), per token:
```
ctx[0] = tok, ctx[1] = token at pos-1, ctx[2] = token at pos-2   (from the KV cells, i.e. the real history)
a missing predecessor or an EOS (ple.eos_token_id = 248044 <|endoftext|>) sets that slot and all older ones to 248044;
the token's own EOS does not cut; embedding (image) inputs use ple.image_token_id 248056
for n in 2..3: mixed = xor_{j<n} (u64) ctx[j] * layer_multipliers[j]   (wrapping)
   for g in 0..8: h = (n-2)*8 + g; row_h = mixed % head_vocab_sizes[h] + head_offsets[h]
```
16 rows x 128 dims IQ4_NL (72 B) = 1152 B per token, dequantised and concatenated head-major into `e` [2048]
(optional F32 scale `per_layer_token_embd.scale`, absent here). Block (R = [2048, 4]):
```
key    = grouped_rms(ple_key . e) * ple_norm_key        (BF16 [2048 -> 8192]; rms per 2048 group)
query  = grouped_rms(R) * ple_norm_query
s_s    = sum(key_s * query_s) / sqrt(2048);  g_s = sigma(sign(s_s) * sqrt(max(|s_s|, 1e-6)))
value  = ple_value . e                                  (BF16 [2048 -> 2048], broadcast to the 4 streams)
gated  = value * g_s
c      = silu(causal depthwise conv(grouped_rms(gated) * ple_norm_conv)), kernel 4, dilation 3 (ple.ngram_size),
         8192 channels (F16 [4, 8192]); history = the previous 9 tokens' normalised inputs (recurrent state)
R     += gated + c
```
With `e = 0`: value = 0, gated = 0, conv input 0 (and, from a zero history, 0) -> the block is an exact no-op.

**Is PLE optional?** In llama.cpp no: the table is a required tensor (lazy-read via mmap and prefetched per batch).
`--ple FILE` / `--shard` only add GGUF shards; a PLE-only shard replaces the table. llama.cpp has no PLE-off mode;
one can be emulated with an all-zero PLE-only shard (`tools/llama_q4_ref.sh ple-zero`, sparse file, 11.5 GB apparent).
In xtx the block can be skipped exactly (`--ple off`), which is that same zero-table model. **Measured impact (oracle,
3 prompts, section 8): large** - top-1 agreement with PLE on only 48-57% of positions, mean KL(on||off) 1.9-2.5 nats,
prompt NLL 0.76 -> 2.67 (code), 1.97 -> 5.78 (short factual text), 3.88 -> 5.09 (chat). The model depends on PLE;
Greedy answer to "Who wrote One Hundred Years of Solitude ...?" (thinking off): PLE on "The novel *One Hundred Years
of Solitude* (originally titled *Cien años de so..."; PLE off "I don't have reliable information about the novel ..." -
consistent with PLE carrying lexical/factual n-gram memory. `--ple off` is a debugging / low-memory fallback, not a
quality-neutral mode. PLE on costs ~1152 B of random reads + ~42 MB of BF16 weights per token.

### 2.6 MTP (blk.40, one draft layer)
```
e   = rms(token_embd[next_tok]) * nextn.enorm, replicated to the 4 streams
h_s = rms(h_nextn_s) * nextn.hnorm[s]             (h_nextn = trunk R before the head mixer, 8192)
R_s = nextn.eh_proj . [e ; h_s]                   (Q4_K [4096 -> 2048], per stream)
R   = hc-attention (QSA with its own indexer + KV) and hc-MoE as a trunk layer (no PLE)
h_next = R (for the next draft step); logits = output . hc_mix(R; nextn.hc_head_norm/down/up)
```
Differences from Qwen3.6 MTP: 4-stream input/output (8192-float hidden instead of 2048), hc mixers instead of
attn_norm/ffn_norm, QSA attention, a dedicated head mixer, Q4_K weights. Rollback is the same problem as Qwen3.6
(GDN states, KV cells) plus the indexer cache rows / pooled keys of rejected cells and the PLE conv history.

### 2.7 RoPE / YaRN
Plain IMRoPE (sections [11,11,10,0], 64 of 256 dims, base 1e7) on attention q/k and the indexer q / pooled k. The GGUF
has no rope.scaling keys, so no YaRN: 1M context is native (`context_length` 1048576).

### 2.8 Chat template and tool calls (vs Qwen3.6)
- Every prompt starts with a system block `Reasoning effort is set to {effort}.` (xhigh / high / low / off, from
  `reasoning_effort` or `enable_thinking`); tools are listed inside that block under a new header; a user system message
  becomes a separate system block; `developer` maps to system.
- Assistant turns: `<think>` + reasoning + `</think>` + content, no newlines in between; tool calls appended directly
  (same `<tool_call>` XML-style body as Qwen3.6 / qwen3-coder). `preserve_thinking` defaults to true.
- Tool results use role `tool` (`<|im_start|>tool\n...<|im_end|>`, not user + `<tool_response>`), reordered by
  tool_call_id.
- Generation prompt ends with `<think>` (or `<think></think>` when effort is off).
- llama.cpp parses with the qwen3-coder PEG parser in compact-think mode (thinking end `</think>`, tool start
  `<tool_call>`). xtx's server needs the new template (minijinja handles it) and the compact-think parser variant.

## 3. Byte budget per token (estimated from tensor sizes)

Decode, one token, batch 1 (MB = 1e6 B):

| component | MB / token |
|---|---|
| GDN projections (30 layers) | 894.8 |
| attention projections (10 layers) | 289.7 |
| hyper-connection mixers (82 + head) | 361.9 |
| shared expert | 134.0 |
| router (F32) | 83.9 |
| PLE weights (ple_key/value BF16) | 42.1 |
| indexer projections (BF16) | 26.2 |
| **trunk dense total** | **1832.7** |
| routed experts (8 of 256, 40 layers) | 443.0 |
| LM head (Q6_K) | 421.7 |
| **total weights** | **~2697** |
| GDN state read + write | ~126 |
| PLE table gather (host) | 0.0012 |
| MTP draft step (blk.40 + head) | ~48 + 417 |

Attention per token (10 layers):
- indexer scan of the pooled keys: 10 x (d/4) x 256 B (f16) = 640 B x d -> 21 MB at 32k, 84 MB at 128k, 671 MB at 1M;
- sparse K/V gather: <= 2051 keys x 2 KB (K+V f16, 2 kv heads x 256) x 10 = ~42 MB, independent of depth;
- for comparison Qwen3.6 dense attention reads ~2.6 GB per token at 128k.
So QSA makes decode cost nearly flat in depth (~+3% at 128k) where Qwen3.6 slowed down by ~2x.

KV per token: f16 K+V 11 layers (incl. MTP) x 2 x 512 x 2 B = 22,528 B; indexer ~704 B (compact) -> ~23.2 KB/token;
q8_0 KV ~12.7 KB/token.

## 4. VRAM budget on 24 GB (estimated)

| item | GiB |
|---|---|
| device total | 23.98 |
| reserve kept free | 4.00 |
| split-1 weights (all, incl. MTP, token_embd) | 16.02 |
| compute scratch, GDN states (30 x 0.5 MB x few), graphs, staging | ~0.6-0.9 |
| **left for KV + indexer** | **~3.1-3.4** |

- f16 KV (23.2 KB/token): ~130k-150k tokens; q8_0 KV (~12.7 KB/token): ~240k-280k tokens (estimated; scratch size
  not yet known). 1M context does not fit (f16 ~22 GiB).
- token_embd (0.27 GiB) must stay on the device for MTP (draft token embedding) and is needed for the trunk anyway.
- The PLE table (10.73 GiB) cannot be resident; it stays on host / SSD (section 5).
- Without the 4 GiB reserve (dedicated GPU), ~7 GiB of KV: f16 ~300k, q8_0 ~550k.

## 5. PLE on SSD: design

Access: 16 random 72-byte rows per token from a 10.73 GiB table; 1152 useful bytes, but 16 x 4 KiB pages (64 KiB) of
I/O when not cached. Host RAM is 15 GB (~11 GB usable), so the table does not fit in the page cache; real text has a
Zipf-like n-gram distribution so the hit rate for frequent bigrams/trigrams is high, rare ones miss.

- Map the split with mmap (read-only, MADV_RANDOM), compute rows on the host (the hash needs the token history: the
  host already has it), gather + upload 16 x 72 B per token to a small pinned ring buffer, dequantise on the GPU
  (IQ4_NL kernel from Q0) inside the layer-1 PLE kernel. Upload is 1.2 KB per token: negligible.
- Decode: the row gather for token t+1 depends only on tokens <= t+1. Without MTP, it can start as soon as the sampled
  token is known on the host; with on-device sampling/drafting the draft tokens exist only on the GPU, so the verify
  batch needs their rows mid-round: (a) read back the draft ids after the draft step (one small D2H copy + host gather +
  H2D, overlapped with verify layer 0 which does not need PLE), or (b) keep a GPU-resident cache of hot rows and fall
  back to host for misses. (a) first, (b) only if measured stalls appear.
- Prefill: rows for ubatch k+1 are gathered (thread pool, parallel pread / page faults) while ubatch k runs.
- Measured gather cost (`xtx ple-bench`, 2000 tokens of random 3-grams = worst case, this machine's SSD, section 8):
  one 4 KiB O_DIRECT read ~130 us at queue depth 1 (16 serial reads = 2.1 ms per token: too slow); ~70k reads/s with
  16 threads (~0.22 ms per read under load), so the 16 rows of a token must be read in parallel (16 threads or
  io_uring, QD 16): ~0.25-0.4 ms per token (estimated from the throughput numbers, not measured as such). Cold mmap
  page faults cost 9.5 ms per token (kernel readahead pulls far more than the 4 KiB needed): use MADV_RANDOM or pread,
  never plain faults. Page-cache hits: 1.0 us per token (p50) - the target state for frequent n-grams.
- Budget: a decode token is ~4-6 ms (estimated, 2.7 GB of weights). PLE is needed at layer 1, i.e. ~0.1-0.2 ms into the
  token, so a cache-missing token exposes most of the ~0.3 ms read (~5-7%); page-cache hits cost nothing. With 15 GB of
  host RAM, ~4-8 GB of page cache can hold the hot part of the table (real text is Zipf-distributed; the hit rate on
  real prompts is still to be measured, Q3). The read starts as soon as the token id is known on the host;
  only layer 0 (plus embedding, ~1/40 of the token) overlaps it, since exactness pins PLE before layer 1's mixer.
  A GPU-resident cache of hot rows (e.g. 256 MB = 3.7M rows) removes the host round trip for frequent n-grams.
- `--ple on|off|auto`: on = require the table (error if the split is missing), off = skip the block (exact zero-table
  model, no I/O), auto = on if the table split or a `--ple FILE` shard is present. `xtx q4-check` already accepts
  `--ple FILE` (a PLE-only shard, like llama.cpp) and reports a missing table as "PLE off".

## 6. Q0: quantisation types (done)
New in `kernels/qtypes.h`: `T_IQ3_XXS` (98-byte blocks, 1 KiB grid in LDS for the pipelined kernel; the 8th sign bit is
the parity of the 7 stored bits, computed instead of a table), `T_Q4_K` (dmin/d split dot product), `T_IQ4_NL`
(16-entry table, 32-element blocks), `T_F16` (dequant, f32 GEMV, f16 GEMM); x2/x4 wide units for IQ3_XXS and Q4_K.
Checks (`./run.sh python3 tools/check_dequant.py --qwen4`, `check_gemv.py --qwen4`, `check_prefill_kernels.py gemm --qwen4`):
section 8. The pipelined GEMV of IQ3_XXS first failed (the host LDS size table lacked its grid); fixed.
Still open for Q5: the prefill GEMM needs nrows % 128 == 0 and K % 64 == 0; the hc `down_inject` (260 rows), the
indexer k_proj (128 rows) and the PLE conv need a padded or small-N path.

## 7. Milestones (go / no-go; time = estimated working sessions)

- **Q0 types** - DONE. Dequant bit-exact, GEMV/GEMM within the Qwen3.6 tolerances.
- **Q1 load + oracle** - DONE: split GGUF loading, `q4-check`, PLE hash + gather bit-exact vs llama.cpp `ple_embd`,
  oracle logits for 3 prompts with PLE on and with the zero table (PLE off), `ple-bench`. Open: dumps of intermediate
  nodes (hc_mixed, ple_*, attention) per layer for Q2 debugging (the probe's `run` mode already supports it).
- **Q2 trunk forward, dense attention, PLE off, no MTP** (2-3; PLE off only as a stepping stone, see 2.5) - new `model_q4` module reusing the Qwen3.6 GDN
  (with the sigmoid gate variant), attention, MoE and GEMV kernels; new kernels: hc_mix (grouped rms + 260-row GEMV +
  silu + 8192 GEMV + sigmoid-mean, fused where possible), hc_combine, head mixer. Exact vs llama.cpp up to 2k context
  (QSA = dense there) with the zero-table oracle. Go: logits match (top-1 agreement, max |diff| like Qwen3.6 M2), runs
  within 1.2 GiB with streamed weights.
- **Q3 PLE** (1-2) - host gather + upload, PLE block kernels (grouped rms, gate, conv with dilation 3 + 9-token state),
  `--ple on|off|auto`, ple-bench numbers. Go: matches the PLE-on oracle; decode stall from PLE < 3% measured.
- **Q4 QSA** (2-3) - indexer projections, pooled-key cache (pool completion in sequence order, rope at the first
  cell), top-k over pools (512 of n/4: radix/bitonic select on device), sparse gather flash attention (reuse the
  WMMA decode kernel with an index list), prefill path. Go: matches the oracle beyond 2k (e.g. 8k, 32k prompts on CPU).
- **Q5 prefill + KV** (1-2) - GEMM paths incl. the 260-row hc down_inject (pad to 384 or a small-N kernel), q8_0 KV,
  context budget per section 4. Go: PP within reach of llama.cpp; max context as estimated.
- **Q6 MTP** (2) - hc MTP block, QSA in the draft, rollback of indexer cells, pooled keys and the PLE conv history,
  draft-token PLE rows (section 5). Go: acceptance equal to llama.cpp's MTP; spec-check identity.
- **Q7 server / template** (1) - Qwen4 template, compact-think tool-call parser, reasoning effort. Go: tool-call
  replay parity with llama.cpp.
- **Q8 full-GPU window** - TG / PP / depth / replay vs llama.cpp on the whole GPU.

Kernel reuse from Qwen3.6: all GEMV/GEMM (incl. MoE grouped, fused gate/up act), GDN conv/recurrence/rollback,
attention (decode WMMA, prefill flash), RMSNorm, router top-k, sampler, MTP verify scheduling, prompt cache.

## 8. Measured results (phase 1)

Dev GPU share <= 1.2 GiB; oracle on the CPU (i7-3770, AVX only) inside the upstream llama.cpp image.
- Q0: dequant 14/14 bit-exact vs gguf-py (IQ3_XXS, Q4_K, IQ4_NL incl. the PLE table in split 2, F16, BF16, Q8_0, Q6_K);
  GEMV 145/145 kernel variants within tolerance (max NMSE vs exact 3.4e-5, q8 emulation rel <= 2.7e-7); prefill GEMM
  23/23 (NMSE <= 4.4e-8). Qwen3.6 bit-identical (opt_gen_ident 19/19, spec-check --force / --fixup).
- Q1: `xtx q4-check`: 912/912 tensors, shapes as expected, both splits. PLE hash + IQ4_NL gather bit-exact vs
  llama.cpp's `ple_embd` for 7 tokens incl. EOS 248044 (window reset) and 248046 (`tools/check_ple_q4.py`).
- Oracle: `tools/llama_q4_ref.sh eval`, 12-token prompt ~100 s wall (CPU, model read from disk / page cache);
  "The capital of France is Paris. The capital of Italy is" -> " Rome" p 0.967.
- PLE on vs off (llama.cpp, all-zero PLE shard vs the real table, `eval` logits of every prompt position):
  p1 12 tokens plain text: top-1 agree 0.50, KL mean 2.51 / max 5.34, prompt NLL 1.97 vs 5.78;
  p2 29 tokens Python code: agree 0.48, KL 1.90 / 10.6, NLL 0.76 vs 2.67;
  p3 30 tokens chat (Qwen4 template, thinking off): agree 0.57, KL 1.87 / 11.9, NLL 3.88 vs 5.09; greedy 20 tokens:
  on answers the question, off claims to have no reliable information (2.5).
- ple-bench (worst case, random 3-grams): O_DIRECT 1 thread 2.06 ms / token (16 serial reads, p99 2.84),
  4 threads 1527 tok/s, 16 threads 4414 tok/s (70.6k reads/s); mmap cold 9.5 ms / token; page cache 1.0 us / token.

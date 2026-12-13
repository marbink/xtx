# Qwen4-35B-A3B (GGUF arch `qwen4exp`) in xtx: specification and plan

Status (2026-12-05): phase 3b. Q0-Q3 done, Q4 QSA done (section 10), launch fusion done, batched prefill (Q5) in the
code; MTP (Q6) implemented; a first full-GPU window found a Q4_K exactness bug in the verify path (fixed, verified on
partial / streamed models; the full-model re-check is pending, section 11); the server path (Q7) implemented and checked against the upstream oracle and on partial models (section 14); the Q8 window script ready (section 15). Numbers are marked **measured** or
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
  oracle logits for 3 prompts with PLE on and with the zero table (PLE off), `ple-bench`; per-layer dumps of every
  position (`tools/q4_oracle_dumps.sh`, probe mode `evald`), section 9.
- **Q2 trunk forward, dense attention, PLE off, no MTP** - DONE (section 9). Plan as written (2-3; PLE off only as a stepping stone, see 2.5) - new `model_q4` module reusing the Qwen3.6 GDN
  (with the sigmoid gate variant), attention, MoE and GEMV kernels; new kernels: hc_mix (grouped rms + 260-row GEMV +
  silu + 8192 GEMV + sigmoid-mean, fused where possible), hc_combine, head mixer. Exact vs llama.cpp up to 2k context
  (QSA = dense there) with the zero-table oracle. Go: logits match (top-1 agreement, max |diff| like Qwen3.6 M2), runs
  within 1.2 GiB with streamed weights.
- **Q3 PLE** - DONE (section 9; the decode stall is 1.8 % warm but 12 % with a cold page cache). Plan (1-2) - host gather + upload, PLE block kernels (grouped rms, gate, conv with dilation 3 + 9-token state),
  `--ple on|off|auto`, ple-bench numbers. Go: matches the PLE-on oracle; decode stall from PLE < 3% measured.
- **Q4 QSA** - DONE for decode and the layer-major prefill (section 10; f16 KV only). Plan (2-3) - indexer projections, pooled-key cache (pool completion in sequence order, rope at the first
  cell), top-k over pools (512 of n/4: radix/bitonic select on device), sparse gather flash attention (reuse the
  WMMA decode kernel with an index list), prefill path. Go: matches the oracle beyond 2k (e.g. 8k, 32k prompts on CPU).
- **Q5 prefill + KV** (1-2) - GEMM paths incl. the 260-row hc down_inject (pad to 384 or a small-N kernel), q8_0 KV,
  context budget per section 4. Go: PP within reach of llama.cpp; max context as estimated.
- **Q6 MTP** (2) - IMPLEMENTED, exactness verified (section 11); acceptance / TG vs llama.cpp pending the full-GPU
  window. Plan: hc MTP block, QSA in the draft, rollback of indexer cells, pooled keys and the PLE conv history,
  draft-token PLE rows (section 5). Go: acceptance equal to llama.cpp's MTP; spec-check identity.
- **Q7 server / template** (1) - DONE except the full-model checks (section 14). Qwen4 template, compact-think tool-call parser, reasoning effort. Go: tool-call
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

## 9. Measured results (phase 2: Q1 dumps, Q2 trunk, Q3 PLE)

Code: `src/q4model.rs` (model, layer-major prefill, decode graphs), `src/q4ple.rs` (host PLE gather),
`src/q4cmd.rs` (`q4-forward`, Qwen4 `decode-bench` / `generate`), `kernels/q4.hip` (embedding x4, hc combine + grouped
norm + q8, hc lo / mix, PLE dequant and block, GDN with the sigmoid gate and swapped beta/alpha rows via a template of
the shared `gdn_bw`). Everything else reuses the Qwen3.6 kernels: GEMV (Q8_0/Q6_K/IQ*), MoE grouped GEMV + router
top-k, GDN conv/recurrence, attention prep / flash decode / merge, argmax. Dense attention, f16 KV, exact up to 2051
tokens of context (a warning is printed above that). No MTP, no QSA, no prefill GEMM: the "simple prefill" runs the
decode kernels token by token, layer-major (bit-identical to decode steps, checked: all 30 dumped tensors of a 12-token
run equal), so `--stream` reads every layer once per prompt.

Hyper-connection data flow per layer: the combine of the previous sub-block (`R_s += 2 sigmoid(inject_s) out`) is fused
into the next mixer's norm kernel; down_inject (260 rows) and up (8192 rows) are plain Q8_0 GEMVs. Head: mixer with
`output_hc_down` (no inject), then the Q6_K LM head. Checked independently: the head mixer formula (float64 numpy,
gguf-py weights) applied to `l_last-39` gives `result_norm` within 0.6 % for both the xtx and the oracle dumps
(`tools/check_q4_mixer.py`).

PLE (`--ple on|off|auto`, `--ple-file` for a PLE-only shard; auto = on if the table is present): per token the host
computes the 16 3-gram rows (`Hp::ple_rows`, bit-exact) and reads them (16 x 72 B = 1152 B) from split 2 into
host-mapped pinned memory: `preadv2(RWF_NOWAIT)` first (page-cache hit, no thread hop), misses go to a pool of 16
reader threads (`pread`), `XTX_PLE_THREADS`. The GPU reads the rows directly over PCIe (no copy). Decode with PLE on
runs two graphs per step: A = embedding + layer 0 (no PLE dependency), then the host gather (overlapping A), then
B = the rest. PLE block = one kernel (dequant, key/query grouped rms, signed-sqrt sigmoid gate, gated value, rms, conv
with dilation 3 over a 16-slot ring of past positions, silu, add to the 4 streams).

Oracle match (`tools/q4_compare.py`, CPU oracle = llama.cpp upstream on the CPU, 3 prompts of 12/29/30 tokens, all
positions; the full model resident and streamed give identical numbers):

| prompt | mode | top-1 agree | KL mean / max | last-pos top-1 (p ref / xtx) | l_last-39 rel | prompt NLL ref / xtx |
|---|---|---|---|---|---|---|
| p1 text | PLE off vs zero table | 11/12 | 9.1e-2 / 0.24 | same (0.639 / 0.727) | 12.7 % | 5.78 / 5.83 |
| p2 code | PLE off vs zero table | 28/29 | 1.5e-2 / 0.22 | same (0.952 / 0.960) | 6.8 % | 2.67 / 2.69 |
| p3 chat | PLE off vs zero table | 29/30 | 6.7e-2 / 0.74 | same (0.929 / 0.868) | 14.0 % | 5.09 / 4.94 |
| p1 text | PLE on vs real table | 10/12 | 1.1e-2 / 4.1e-2 | same (0.967 / 0.974) | 9.3 % | 1.97 / 1.97 |
| p2 code | PLE on vs real table | 29/29 | 2.7e-3 / 2.1e-2 | same (0.992 / 0.991) | 9.0 % | 0.76 / 0.78 |
| p3 chat | PLE on vs real table | 29/30 | 1.7e-2 / 0.21 | same (0.933 / 0.937) | 6.9 % | 3.88 / 3.82 |

Every top-1 miss is a near-tie in the reference (p 0.198 vs 0.142, 0.503 vs 0.220, 0.358 vs 0.246, 0.338 vs 0.329,
0.205 vs 0.184, 0.377 vs 0.354). Layer 0 hidden state 1.0-1.6 %, growing smoothly with depth (no jump at any layer type);
`ple_embd` bit-exact, PLE gate 0.4-1.9 %, conv output 0.07 %. Greedy 20 tokens on p3 (full model): identical to the
llama.cpp CPU greedy with PLE on and with PLE off. The errors are larger than Qwen3.6 vs its oracle (M2: hidden ~6 % at
layer 39, KL up to 1e-2), mostly on the PLE-off model, which is a lower-confidence model (2.5); not yet separated how much
of it is the oracle's own q8 activation rounding (the GPU-oracle comparison planned in `tools/q4_full_gpu.sh` was not run).

Full-GPU decode (whole 24 GB card, 12-token prompt, 128 greedy tokens, median of 3 runs, `tools/q4_full_gpu.sh`):

| config | ms / token | tok/s | PLE gather per token |
|---|---|---|---|
| PLE off (graph back to back, GPU events) | 7.448 | 134.3 | - |
| PLE off (readback per token) | 7.471 | 133.8 | - |
| PLE on, page cache warm | 7.582 | 131.9 | mean 18 us, p99 27 us; hidden behind graph A in 384/384 steps |
| PLE on, table evicted before each run | 8.365 | 119.5 | mean 384 us, p50 426, p99 691, max 15.6 ms; hidden in 99/384 |

PLE cost: +0.13 ms / token (1.8 %) warm, +0.92 ms (12 %) cold. Graph A (embedding + layer 0) takes only 0.20 ms on the
GPU, so a cold gather (one SSD read latency per missing row, 16 in parallel) is mostly exposed. VRAM used by the process:
16120 MB (PLE off) / 16160 MB (PLE on), ctx 4096 (KV 80 MB). Profiler (PLE off): 859 launches per step, measured
7.46 ms vs a launch-bound target of 5.24 ms (30 % headroom); profiled wall 9.83 ms. Prefill (layer-major decode kernels,
not optimised): 30 tokens in 0.22 s. llama.cpp upstream (`llama bench -ngl 99 -fa 1 -ot per_layer_token_embd=CPU`, no
MTP): NOT measured; with the weights resident (16.7 GB VRAM) neither a TG 128 x 3 run (~8 min) nor a TG 32 run (~4.5 min)
reported a result, one CPU thread at 100 % and the GPU 15-40 % busy; cause not diagnosed.


## 10. Measured results (phase 3a: launch fusion, QSA, upstream comparison)

Code: `kernels/q4.hip` (q4_hc_pre / q4_hc_down / q4_up_mix, q4_router, gdn_bw_q4_ab, q4_idx_prep / q4_idx_score /
q4_idx_select / q4_kv_gather), `src/q4model.rs` (`XTX_Q4_FUSE`, `XTX_Q4_QSA`, `Q4::fill_depth`), measurement window
`tools/q4_window3a.sh`, upstream runs `tools/q4_llama_diag.sh`.

**Launch fusion** (default on; `XTX_Q4_FUSE=0` = the phase-2 sequence). The hyper-connection mixer goes from 5 launches to
3: `q4_hc_pre` (combine of the pending output + R.nw quantised per wave + per-stream sum-of-squares partials),
`q4_hc_down` (the 260-row Q8_0 down/inject GEMV with the per-stream RMS scale folded into the dot products),
`q4_up_mix` (up projection of silu(lo) + sigmoid gate mix + quantisation of the next GEMV input). The F32 router GEMV
and the top-8 routing are one kernel (last-workgroup ticket; the rank loop is branch-free on unique 64-bit keys,
which removed ~5 us of SGPR-mask code per call; same result as the shared `route_wave`). The GDN beta/alpha GEMV is
folded into the GDN kernel. The fused mixer is not bit-identical to the old one (different summation order); the
oracle match is unchanged: p1 11/12 top-1, KL 1.0e-2; p2 29/29, 3.3e-3; p3 28/30, 1.3e-2 (misses are near-ties).

Full-GPU decode, 12-token prompt, 128 greedy tokens, median of 3, ctx 4096 (so QSA is active, 0.23 ms of the step):

| config | launches / step | ms / token | tok/s |
|---|---|---|---|
| phase 2 sequence (`XTX_Q4_FUSE=0`), PLE off, graph back to back | 909 | 7.693 | 130.0 |
| fused, PLE off, graph back to back | 677 | 6.144 | 162.8 |
| phase 2 sequence, PLE on (warm page cache), readback per token | 913 | 7.807 | 128.1 |
| fused, PLE on (warm), readback per token | 681 | 6.262 | 159.7 |

Profiler (fused, PLE off): 6.19 ms measured vs a target of 5.18 ms (bandwidth bound 3.12 + 677 launch boundaries
2.05), headroom 16 % (was 30 %). Largest items: LM head Q6_K 1.28 ms (808 GB/s), Q8_0 GEMVs 1.34 ms, q4_up_mix 0.58,
q4_hc_down 0.48, q4_router 0.38, hc_pre 0.30, GDN 0.30. Eager and graph decode give identical tokens.

**QSA** (lightning indexer + top-k pools, as llama.cpp qwen4exp; used when ctx > 2051, `XTX_Q4_QSA=0` = dense). Per
attention layer and token: one BF16 GEMV [2048 -> 128 + 512] (indexer k | q), `q4_idx_prep` (raw f16 key per cell; at
cell p % 4 == 3 the pooled key = rope(rms((k0 + k1 + k2 + k3) / 4) * k_norm, 4j); the roped indexer query),
`q4_idx_score` (sum over 4 heads of relu(q.k) / sqrt(128) per complete pool), `q4_idx_select` (radix select of the
512 best pools, ties to the lower index, plus the incomplete tail; one workgroup, scores in registers, ctx <= 262144),
`q4_kv_gather` (the selected 4-cell groups into a compact 2304-cell K/V scratch in the tiled cache layout), then the
shared decode attention over the scratch. f16 KV only. Validation against the CPU oracle (llama.cpp upstream,
`tools/llama_q4_ref.sh evaltail`, logits of the last 8 positions of a prompt made of this repository's text):

| prompt | attention | top-1 agree | KL mean / max | last-pos top-1 (p ref / xtx) |
|---|---|---|---|---|
| 4096 tokens | QSA | 8/8 | 1.9e-2 / 7.7e-2 | same (0.993 / 0.996) |
| 4096 tokens | dense | 8/8 | 1.7e-2 / 7.5e-2 | same (0.993 / 0.995) |
| 16384 tokens | QSA | 8/8 | 3.6e-4 / 1.9e-3 | same (0.836 / 0.843) |
| 16384 tokens | dense | 8/8 | 1.7e-3 / 7.1e-3 | same (0.836 / 0.875) |

At 16k the QSA run is 5x closer to the oracle than dense attention (dense attends to keys the reference model does
not see), which is the evidence that the selection matches.

Decode vs depth (full GPU, PLE on, readback per token, 2048-token real prompt; deeper contexts are SYNTHETIC: the
prompt's K/V and indexer cells are replicated up to the depth, `decode-bench --fill-depth`, so only the amount of
cache read is realistic; ctx 133120, VRAM 19.2 GB with QSA, 18.8 GB dense):

| depth (cells) | QSA ms / token (tok/s) | dense ms / token (tok/s) | llama.cpp TG (tok/s) |
|---|---|---|---|
| 2048 (real prompt) | 6.763 (147.9) | - | 68.1 (tg64, depth 0) |
| 32768 | 6.846 (146.1) | 7.123 (140.4) | 59.2 (tg32 @ d32768) |
| 131072 | 7.122 (140.4) | 9.636 (103.8) | not measured |

The QSA numbers use the register-resident `q4_idx_select`; with the first version (strided compaction, serial bin
search) 128k took 7.672 ms: the select cost 103 us per attention layer, now 44 us (profile at 128k, PLE off: QSA
total ~0.9 ms of the step, of which select 0.44 ms and gather 0.16 ms; still the largest QSA item). VRAM at ctx
133120 (f16 KV 2.6 GB + indexer cache 0.41 GB): 19.2 GB of 24.5 GB, so ~4.8 GB are left; per cell 20 KB KV + 3.2 KB
indexer: max context ~330k cells by VRAM (estimated), capped at 262144 by `q4_idx_select`. Measured up to 133120.

**Prefill**: still the layer-major decode kernels (no GEMM yet): 2048 tokens in 10.9 s = 188 tok/s (measured,
resident, PLE on). 32k prefill not measured (estimated ~3 min at that rate).

**llama.cpp upstream** (image ghcr.io/ggml-org/llama.cpp:server-rocm, commit 1579b02, full GPU). The earlier "no
result" runs were stuck in model loading, not in compute: with the default mmap load the 15.6 GB upload to the GPU
is page-fault bound (~110 MB/s, ~2.1k reads/s from the SATA SSD, main thread in D state, GPU 5-25 % busy) and no run
(bench defaults, `-lzm off`, llama-server) got past `load_tensors` within 4-8 minutes. With `-lm dio` (direct I/O)
the load takes < 50 s:

| run | PP (tok/s) | TG (tok/s) |
|---|---|---|
| `llama bench -ngl 99 -fa 1 -lm dio`, pp512 / tg64 x 2 | 1816 +- 406 | 68.1 +- 2.4 |
| same, depth 32768: pp2048 / tg32 | 1941 | 59.2 |
| llama-server, `--spec-type none`, 17-token prompt, 128 tokens (2 requests) | (11.6 / 71.8, prompt too short) | 62.6 / 69.6 |
| llama-server, `--spec-type draft-mtp` (2 requests) | (9.8 / 50.6) | 74.9 / 66.5, accepted 76 / 150 drafts |

xtx vs upstream (same machine, same GGUF): decode 162.8 vs 68.1 tok/s at short context (2.4x), 146.1 vs 59.2 at 32k
(2.5x); prefill 188 vs ~1800-1900 tok/s (xtx ~10x slower: no GEMM path yet, Q5). Upstream MTP gives about +5 %
(51 % draft acceptance) in this test.

Not done in phase 3a: the prefill GEMM path (Q5: batched hc mixer with the 260-row projection padded to 384, grouped
MoE GEMM, batched GDN scan, flash prefill attention + batched QSA), PP at 32k, q8_0 KV with QSA. Short-context
overhead: with ctx > 2051 the QSA path also runs when every pool is selected (0.23 ms / token at a 12-token prompt);
a dense fast path for n_vis <= 512 would remove it.

Phase 3b plan: MTP with hyper-connections (Q6: the hc draft block, QSA in the draft, rollback of indexer / pooled-key
cells and of the PLE conv history), PLE rows for draft tokens prefetched from the drafts, the server path (Qwen4
template, compact-think tool-call parser, reasoning effort), then Q5 prefill.

## 11. Q6: MTP speculative decoding (phase 3b)

Code: `src/q4spec.rs` (round driver `Spec`, draft step, verify, ingest, round tail), `src/q4model.rs` (MTP block loading,
two GDN state slots, prompt ingest in the batched prefill), `src/q4cmd.rs` (`generate --mtp N [--mtp-force]`,
`decode-bench --mtp N [--runs R]`), `kernels/q4.hip` (token-batched hc / router kernels, `q4_mtp_in`, `q4b_mtp_in`,
`q4v_ab`, `q4_argmax_rows`, `q4_spec_finish`, token-id guard), `kernels/gemv.hip` (batched GEMV / dedup instantiations
for IQ3_XXS and Q4_K). Window: `tools/q6_window.sh`.

**Design.** Same semantics as the Qwen3.6 MTP (DESIGN.md M4: llama.cpp draft-mtp, greedy drafts, sample-and-match
acceptance, MTP KV at position p = (token p, target h(p-1))), adapted to the 4-stream residual:
- Draft step i (token vt[i] at dpos): `q4_mtp_in` = [rms(embd(tok)) * enorm | rms(h) * hnorm] per stream (the RMS of h
  over all 8192 values), `eh_proj` (Q4_K [4096 -> 2048]) as a 4-row batched GEMV -> R (4 x 2048); then blk.40 as a
  trunk attention layer (hc mixers, QSA over the MTP layer's own KV + indexer cache, MoE) with the decode functions;
  head = the MTP's own hc head mixer + the shared LM head; greedy argmax -> vt[i+1]. h = the pending target residual for
  i = 0, else the MTP's own residual after its head-mixer combine. The MTP mixers are Q4_K, so they take the unfused
  5-launch mixer path.
- Verify (B = drafts + 1 <= 5 tokens): every kernel computes per token exactly the arithmetic of the 1-token decode
  step: the fused hc kernels and `q4_router` take the token from blockIdx.y; dense GEMVs are the batched gemvb kernels
  (bit-identical to batch 1); routed experts the dedup kernels; `q4v_ab` reproduces the beta/alpha GEMV folded into the
  decode GDN kernel; GDN through `gdn_bw_q4` with B tokens (reads state slot par, writes 1 - par, saves the per-token
  operands); attention, the indexer (raw / pooled keys, scores, top-k, gather) and the PLE block run per token with the
  decode functions, in token order. Greedy targets per row (`q4_argmax_rows`).
- Accept / rollback: `spec_accept`, `gdn_replay` (Qwen3.6 kernels) for the GDN states; everything else is indexed by
  position and rewritten before any later query reads it: K/V cells, indexer raw keys and pooled keys (a pool is formed
  when its 4th cell is written, by that token, so a rejected cell's pool is recomputed by the token that later takes
  the position), the GDN conv ring (8 slots, 3 taps + 5 tokens) and the PLE conv ring (16 slots, taps at p-3/6/9 + 5
  tokens). The MTP layer's K/V + indexer keys of the B verify tokens are ingested after the verify with the target rows
  (h = pend for row 0, verify residual row t-1 for row t); the prompt is ingested per prefill chunk (`q4b_mtp_in`, GEMMs).
- PLE rows of draft tokens: with PLE on a round is three graphs: D (drafts + copy of vt to host-mapped memory),
  A (verify embedding + layer 0, no PLE dependency) and B (the rest + round tail); the host gathers the 16 rows of each
  of the B tokens between D and B while A runs (section 5, option (a)).
- hipGraphs per (drafts, QSA short path, part), captured on first use; eager with `--stream`.

**Crash during development and guards.** The first real-draft test of the WIP code with streamed weights faulted the
GPU (`Memory access fault`, and on a later run a GPU page fault that wedged MES and froze the machine). Root cause (found by code analysis, not reproduced on purpose; consistent with
forced drafts passing and real drafts faulting, and with the fixed build passing with the guards silent):
with `--stream` there is one staging buffer for all weight blocks, and the MTP input took a pointer into the token
embedding block and then staged the MTP block over it; the "embedding" read MTP weights, produced NaN logits, the
draft argmax returned its no-maximum sentinel 0x7fffffff as a token, and the next embedding lookup with that id read
0x7fffffff x 1152 B (~2.5 TB) past the table. Forced drafts (which skip the draft step) passed. Fixes: (1) with `--stream` and MTP the
token embedding stays resident (+286 MB); (2) every kernel that indexes token_embd with a device-side token id clamps
ids outside [0, vocab) to 0 and sets a device error flag (`q4_tok`), checked at the end of speculative decoding and,
with `XTX_CHECK=1`, after the drafts and after every round together with host checks of the draft list, the device
position and the round result; the host also validates positions (pos + B <= ctx), pending / forced token ids and the
round result before using them; (3) the batched-prefill hc down GEMM reads its 260-row weight padded to 384 rows: the
padding rows are now reserved in the weight plan so those reads stay inside the block (outputs unused, numerics unchanged).

**Evidence (verified; all runs with `XTX_CHECK=1`, no guard fired).** Dev GPU share <= 1.2 GiB (the GPU shared with other work).
- Forced drafts (`generate --mtp N --mtp-force`: the drafts are the plain greedy continuation with every 3rd draft
  replaced, so rounds cover full acceptance, partial acceptance with GDN replay, and rejection at every draft slot;
  the verify logits row of every emitted token is compared bitwise with the 1-token decode step's logits), 24 tokens,
  streamed weights: layer 1 (GDN + PLE) with N = 1, 2, 3, 4; layers 0-3 (GDN, PLE, QSA attention) N = 3; layers 1 and
  3 on a 4096-token prompt, ctx 8192 (QSA past the short-context path, pools selected by the indexer) N = 3: tokens
  identical to plain greedy, 24/24 verify rows bit-identical in every run (0 differing).
- Real MTP drafts on partial models (all rejected, as expected for a 1-4 layer trunk): `generate --mtp 3` (and 1) equal
  to plain `generate` for layer 1, layers 0-3 and the 4096-token prompt; `decode-bench --mtp 3` (layers 1 + 3, 2048-
  token prompt, streamed): "MTP3 identity vs plain greedy (32 tokens): IDENTICAL".
- hipGraph rounds (resident layer 3 + MTP block with `XTX_Q4_TEST_VOCAB=32768`, a test-only LM head cut to fit the
  dev share, 1218 MB; the PLE layer is not in this subset): plain == MTP3 real drafts; forced drafts 24/24 rows bit-identical; decode-bench MTP3 IDENTICAL.
- Full model (40 layers + MTP, streamed weights, PLE on, 12-token prompt "The capital of France is Paris. The capital of
  Italy is", 16 tokens): plain greedy " Rome. The capital of Spain is Madrid. The capital of Germany is Berlin." and
  MTP3 identical; MTP3 drafts accepted 11 / 21 (52.4 %, 7 rounds, 2.14 tokens per round). For reference, llama.cpp
  draft-mtp accepted 76 / 150 (51 %) on a different prompt in section 10: comparable, not yet a same-prompt comparison.
- Qwen3.6: shared kernels unchanged (gemv.hip only gains instantiations; model.hip / prefill.hip untouched); not re-run.

**Full-GPU window 1 (tools/q6_window.sh, PRE-FIX build 7dbc88d: verify NOT exact, see below; whole GPU, PLE on, 128
greedy tokens).** No guard fired, no fault; VRAM peak (device) 17453 MiB in ident, 21099 MiB in tg at 32k / 128k (ctx
133120; llama-server draft-mtp at the same ctx 21421 MiB).
- Identity vs plain greedy (21 prompts): raw 5/6 (forced 5/6), no-think chat 5/10 (forced 4/10), chat 3/5 (forced
  2/5); forced runs: verify rows vs decode steps 129 of 129 differing on every prompt. Acceptance MTP3: raw 64.4 %,
  no-think 43.7 %, chat 53.1 %.
- decode-bench (real corpus prompt, ms/token wall with readback):

| depth | plain tok/s | MTP3 tok/s (accept., tokens/round) | llama.cpp none | llama.cpp draft-mtp (accept.) |
|---|---|---|---|---|
| 2048 | 147.6 | 199.9 (60.9 %, 2.80) | 68.6 | 100.9 (54 %) |
| 32768 | 145.2 | 158.1 (42.9 %, 2.27) | 60.8 | 86.8 (50 %) |
| 131072 | 133.4 | 135.8 (40.2 %, 2.19) | 50.5 | 55.3 (34 %) |

  MTP1 / MTP2 at 2048: 178.9 tok/s (68.4 %, identical text) / 214.5 tok/s (76.5 %, different). llama.cpp upstream
  (llama-upstream master-0a069810e, `-lm dio`, same token ids): 21 prompts TG median 66.8 (none) / 97.5 tok/s
  (draft-mtp, 50.0 % accepted); prefill 2.7k / 2.5k / 1.5k tok/s vs xtx 2.9k / 3.7k / 2.9k tok/s at 2k / 32k / 128k.
  These MTP speeds come from a build whose verify was not exact and must be re-measured.

**Exactness bug found by the window and fixed (b1aa0c3).** The Q4_K dot product (`T_Q4_K::dotr`) was compiled with
different FMA contractions in the batch-1 GEMV and in the multi-token kernels (dedup routed experts, batched dense
GEMV): the routed down experts of layers 24-31 are Q4_K, and no Q4_K tensor was in the trunk layers of the partial
models checked before. `gemvb-test` now also compares the dedup expert kernel with the batch-1 slot kernel: Q4_K
experts 10756 of 32768 values differed (NB 2), Q4_K dense 1242 of 4096; with contraction disabled in `dotr`: 0 for
every Qwen4 expert / dense type (IQ3_XXS, IQ3_S, IQ4_XS, Q4_K, Q6_K, Q8_0) and NB 2-5. Forced drafts with bitwise
verify rows: layer 27 (Q4_K experts) 24 of 24 rows differed before, 0 after (N = 1, 3); layers 24, 27, 35 N = 3, 4: 0
differing. Full model after the fix: not yet re-run (re-check window below).

**Cost of a round (why MTP3 is slower than plain on some prompts).** From the window (estimated by difference): plain
step 6.78 ms at 2k; MTP1 round 9.3 ms (1.67 tokens), MTP2 11.7 ms (2.51), MTP3 14.0 ms (2.80): each extra draft plus
verify row costs ~2.3 ms, so MTP3 needs > 2.07 tokens per round (acceptance > ~36 %) to beat plain; prompts with
low acceptance (stories, some no-think chat) lose. Profile of the round (`decode-bench --mtp 3 --profile`, resident
layer 3 + MTP block, `XTX_Q4_TEST_VOCAB=32768`, so the trunk part is 1/40 of the model and the LM head 1/7.6): draft
step 361 us each (32 launches, lb 49 us: launch / latency bound; MTP Q4_K GEMVs at ~240 GB/s, unfused hc mixers),
ingest 457 us (4 tokens through the per-token MTP mixers and Q4_K GEMVs), verify 680 us for one trunk layer. On the full
model each draft also pays the 417 MB LM head (~1.3 ms in the plain profile, section 10), so ~3 x 1.7 ms of the MTP3
round is drafting (estimated). Levers, not implemented: a compact draft LM head (Qwen3.6 `--draft-vocab`), fused /
Q8 MTP mixers, batched ingest, fewer drafts when acceptance is low. Acceptance at depth: llama.cpp drops the same way
on the same prompts (54 / 50 / 34 %), so it is mostly the text, not an xtx effect (to be confirmed after the fix).

**Not yet measured / open.** Full-model identity and MTP speed after the fix (re-check: `XTX_CHECK=1 tools/q6_window.sh ident;
DEPTHS=2048 tools/q6_window.sh tg`; tg without XTX_CHECK, whose per-round sync would distort the timing). The draft path has no
llama.cpp oracle of its own (the probe has no MTP head dump); its correctness evidence is the acceptance rate. The hipGraph
round path with the PLE layer and the full LM head ran in window 1 without faults.
MTP with `XTX_Q4_PREFILL=layer` and with q8_0 KV is refused; the MTP mixers and the MTP ingest run unfused / per token
(cost unmeasured; fused / batched since section 12).

## 12. Optimisation pass after Q6 (MTP drafter, Q4_K GEMV, adaptive draft count, IC policy)

Starting point (full GPU, commit 0fd2a8d + the Q4_K exactness fix b1aa0c3; window re-check): TG at 2k plain 147.2, MTP1
208.7 (acceptance 96.9 %), MTP2 214.5 (76.5 %), MTP3 198.0 (60.1 %) tok/s; MTP round 9.3 / 11.7 / 14.0 ms with 1 / 2 / 3
drafts (each draft + verify row ~2.3 ms); plain step 6.8 ms. One optimisation per commit; all of them change either only
the drafter (the verify is untouched, so MTP output == plain greedy output by construction) or nothing numerically.
**Everything below was measured on partial models on a shared dev GPU (<= 1.2 GiB): kernel / partial-model numbers, not
model tok/s.** The full-model effect is what `tools/q4opt_window.sh` measures (12.7).

Partial-model rig for the drafter: `--layers none` (new: no trunk layer; embedding -> head + the resident MTP block,
`XTX_Q4_TEST_VOCAB=32768` test head, 856 MB), `decode-bench --mtp 3 --profile`, hipGraph rounds. With no trunk every
draft is rejected, so the round = 3 draft steps + a head-only verify + the 4-token ingest; the draft step and the ingest
are exactly the full model's (the MTP block and its K / V depth are the same).

| state (commit) | draft step (us) | launches / draft | ingest (us) | round (us) | wall / round (ms) |
|---|---|---|---|---|---|
| start (bc27a72, Q4_K mixers) | 345-351 | 32 | 442 | 1617 | 1.643 |
| Q4_K GEMV without scratch (24517dc) | 314-318 | 32 | 319 | 1410 | 1.414 |
| + Q8_0 MTP mixers (1e7df26) | 227-234 | 26 | 218 | 1037 | 1.058 |
| + q4_mtp_in 8 workgroups (e5dd6fb) | 203-216 | 26 | 201 | 960 | 0.980 |
| + batched ingest (10c25fe) | 209-220 | 26 | 127 | 902 | 0.912 |

### 12.1 Compact draft LM head (bc27a72)
Port of Qwen3.6 Opt 5: `--draft-vocab N [--draft-vocab-file IDS.bin] [--draft-full-steps K]` on generate / decode-bench
(decode-bench `--draft-variants N[@K],..`: one Spec + graphs per head, same prompt). The draft steps run the LM-head GEMV
over the rows of the top N ids of a ranked list (gathered into a compact Q6_K matrix, argmax row -> id through a device
map) or over the first N rows; verification always uses the full head. `argmax_mb` now reads `map[idx]` only for
`idx < n` (its NaN sentinel is passed through to the token-id guards instead of indexing the map out of bounds). The
Qwen3.6 rankings apply: the two GGUFs have identical tokenizer tokens and merges (only token types differ).
- Kernel (bench-gemv `output.weight` Q6_K, cold DRAM / hot IC): full 248320 rows 467 us; 98304 188; 65536 126 / 109;
  49152 96 / 51; 32768 65 / 35; 16384 34 / 19 us. A 32k head saves ~0.40 ms per draft (~1.2 ms of an MTP3 round).
- Coverage (offline, the ranking `out/opt5/draft_vocab.bin` = Qwen3.6 corpus counts; Qwen4's own greedy outputs of the 21
  ident prompts, 2688 tokens): 32k 89.1 % of tokens / 75.2 % of 3-token windows, 64k 94.0 / 87.8 %; code prompts 93-100 %,
  translation and haiku 55-64 %. The id order (first N) gives 89.3 / 93.1 %. A draft can only be accepted if the target
  is inside the set, so on chat / multilingual text the head loses acceptance; on the code-like window prompt it does not.
  Break-even (estimate, round 14.0 ms / 2.80 tokens): a 32k head must keep >= 2.56 tokens per round.
- Correctness: a compact head of 16383 rows in reversed id order reproduces the full head's 48 draft ids exactly
  (gather + map); plain == MTP3 for full / 4096 / 4096@1 heads. N is picked by the window (variants full / 32k / 64k /
  32k@1 at 2k, full / 32k at depth); the default stays the full head.

### 12.2 MTP draft step: Q4_K GEMV, Q8_0 mixers, q4_mtp_in (24517dc, 1e7df26, e5dd6fb)
- **Q4_K GEMV scratch** (24517dc): `T_Q4_K::dotr` indexed the 12 scale bytes of a register array with a run-time unit
  index, which the compiler spilled to scratch (136 bytes per lane in all 52 Q4_K GEMV kernels). Shift-based extraction
  of the same integers: bit-identical outputs (gemv before / after byte-equal on 6 tensors, gemvb-test 0 differing),
  no scratch. bench-gemv cold: attn_q [2048 -> 8192] 25.7 -> 15.0 us (628 GB/s), attn_output [4096 -> 2048] 14.1 ->
  9.1 us. Users: the whole MTP block and the routed down experts of trunk layers 24-31 (so plain decode gains a little).
- **MTP mixers Q4_K -> Q8_0** (1e7df26): the three MTP hc mixers are dequantised on the host (verified equal to the GPU
  dequant) and requantised to Q8_0 at load (max |error| / max |w| <= 3.9e-3), so they take the fused 3-launch kernels.
  Drafter-only change (`XTX_Q4_MTP_Q8=0` = Q4_K). On the 1-layer test model 112 / 144 draft ids equal the Q4_K mixers'
  (first drafts 44 / 48; the logits of a 1-layer trunk are near-flat, so this is a lower bound); the full model's
  acceptance is measured by the window.
- **q4_mtp_in** (e5dd6fb): one workgroup per token did the embedding RMS, the 8192-wide RMS and 16384 quantisations
  (~29 us per draft); now 8 workgroups per token, bit-identical (draft ids equal on 144 drafts).
- Remaining per draft step (profile, 26 launches): Q4_K GEMVs 17 x ~9.7 us at ~470 GB/s (qkv 10.6 MB, wo / shared
  expert / eh_proj), the LM head, 3 mixers x (hc_pre 3.3 + hc_down 5 + up_mix 6.2 us), fdx_hh 12 us (3.5x its latency
  floor at short depth), indexer projection 5 us. lb 117 us + 65 us of launch boundaries vs ~210 us measured.

### 12.3 Batched MTP ingest (10c25fe)
The MTP K / V and indexer keys of the B verify tokens were written token by token (~7 launches per token). Now: fused
mixer over B tokens (the verify kernels), one batched qkv GEMV, one K / V store, the indexer projections per token, and
the raw keys + completed pools with the batched-prefill kernels (`q4b_idx_raw` / `q4b_idx_pool`). `XTX_Q4_INGEST=token` =
the old path. Draft ids identical to the per-token ingest on 48 rounds including a 4027-token prompt at ctx 8192 (QSA
selection active). Ingest 33 -> 16 launches, 202 -> 127 us per MTP3 round.

### 12.4 Adaptive draft count (c20c6f1)
Qwen3.6 Opt 7's NdPolicy in the Qwen4 Spec: `--mtp-adaptive on|step [--mtp-min N] [--mtp-cost c0,c1,cpos]`, generate and
decode-bench (`--mtp a3` / `a4` in decode-bench lists). Draft count per round = argmax E(nd) / T(nd) from an EMA of the
conditional acceptance per draft depth; Qwen4 defaults T(nd) = 7.0 + c1 nd + 0.006 pos/1k ms, c1 2.0 (full head) / 1.6
(compact). Exact for every draft count (verify unchanged), deterministic per generation. Identity checked (plain ==
adaptive, eager and graphs); speed NOT measured (partial models accept no drafts). Default off until the window. The
cost model's c1 predates 12.2 / 12.3 (the per-draft cost is now lower); the window's MTP1/2/3 rows give the new T(nd).

### 12.5 Infinity Cache policy (f6f0348, opt-in)
Qwen3.6's XTX_IC policy was never effective in Qwen4 (NtOn without a GEMV role). `XTX_Q4_IC=1`: the trunk / MTP GEMVs of
decode, verify and drafts stream non-temporally, LM heads default (`XTX_Q4_MTP_NT=0`: MTP block temporal). Same values.
Partial models: within +-2 % (plain 1-layer 0.318 -> 0.312 ms; MTP rounds -2 % / +2 % depending on the head), not
representative of the full model's IC pressure -> opt-in, A/B in the window (step `ic`). The Qwen4-only q4.hip kernels
(hc mixers, router, GDN) have no IC variants.

### 12.6 Not done in this pass
- Decode at depth (plain 147 -> 133 tok/s from 2k to 128k): not started; the profile at 128k (section 10: QSA ~0.9 ms per
  step, select 0.44, gather 0.16 ms) is the starting point.
- Prefill at 32k / 128k vs llama.cpp: not started.
- Further draft-step fusion (mixer launches, attention at short depth, Q4_K GEMV at ~470 GB/s vs ~850 for Q6_K / Q8_0).

### 12.7 Window (tools/q4opt_window.sh)
A/B of the working tree against `BASE_REV` (default 0fd2a8d) built into out/opt/base (`tools/build_rev.sh`), whole GPU,
~45 min (+7 with `LLAMA=1`): ident (XTX_CHECK=1, 21 prompts x 128: forced drafts + verify rows bitwise, MTP3, adaptive 4,
compact head 32k, base plain), tg (2k / 32k / 128k: HEAD plain, MTP1/2/3, a3/a4 x heads full / 32k / 64k / 32k@1; base
plain + MTP3 (+1/2 at 2k); PP from the prefill line), ic (XTX_Q4_IC=1 at 2k / 32k), llama (optional), VRAM peaks,
`summary.txt`. `WINDOW_TEST=1` = plumbing test on the dev share (layer 3, streamed, 3 prompts; speeds meaningless).
Command: `LLAMA=1 tools/q4opt_window.sh` (or `tools/q4opt_window.sh build` beforehand, then `tools/q4opt_window.sh "ident tg ic llama"`).

### 12.8 Window result (2026-12-05, HEAD d92ae69 vs base 0fd2a8d, whole GPU)
Exactness: 21 / 21 prompts identical to plain in every mode (forced drafts, MTP3, adaptive 4, compact 32k head, base
plain); forced-draft verify rows 2709 compared, 0 differing; no guard fired, no fault; VRAM peak 21.1 GB (ctx 133120).
decode-bench, real 2k / 32k / 128k-token prompt, PLE on, 128 tokens, tok/s wall (acceptance):

| mode | 2048 | 32768 | 131072 |
|---|---|---|---|
| plain | 148.9 | 142.1 | 132.9 |
| base MTP3 (full head, Q4_K mixers) | 198.3 (60.1 %) | 165.4 (49.4 %) | 129.4 (36.6 %) |
| MTP3 full head | 207.0 (58.2 %) | 178.1 (49.4 %) | 137.4 (35.5 %) |
| MTP1 / MTP2 / MTP3, 32k head | 229.1 / **246.5** / 229.9 | - / **229.2** / 201.1 | - / **174.6** / 148.1 |
| adaptive a3, 32k head | 238.9 (nd 0/2/38/11) | 218.5 | 164.7 |
| llama.cpp upstream draft-mtp | 95.6 | 86.4 | 55.4 |

64k heads were slightly slower than 32k at every depth, 32k@1 slower than 32k@0. The Q8_0 MTP mixers cost ~1 point of
acceptance (58.2 vs 60.1 % at 2k) and are faster net. `XTX_Q4_IC=1` ranged from +3 % to -10 % (MTP3 full at 32k 178.1
-> 160.8): stays off. The ident prompts (median of 21): MTP3 32k head 216.8 tok/s (44.6 % accepted) vs full head 207.5
(50.6 %), adaptive 4 222.4. PP from the first prefill of a process was noisy (base 2k 3008 vs 2271 in two processes).

## 13. Optimisation pass 2 (defaults, decode at depth, prefill)

Same rules as section 12: one commit per item, exactness first, partial-model numbers are not model tok/s; the full-GPU
A/B is `tools/q4opt_window.sh` against the commit of 13.1 (BASE_REV).

### 13.1 Defaults from the 12.8 window
- **Draft head: first 32768 rows** (`--draft-vocab` default 32768 for Qwen4; `--draft-vocab 0` = full head). Fastest head
  at every depth and draft count. The first N ids, not a ranked file: on Qwen4's own outputs of the 21 prompts the id
  order covers 89.3 % of tokens vs 89.1 % for the Qwen3.6 corpus ranking (16k 83.7 vs 80.1 %), and it needs no file.
- **Draft count: `--mtp 2`, fixed** (recommended in the usage). Round times from the window (32k head): plain 6.72 /
  7.04 / 7.52 ms at 2k / 32k / 128k, +1.70-1.76 ms per draft at 2k / 32k, +1.9-2.1 ms at 128k. Mean acceptance at 2k:
  P(draft 1) 0.97, P(drafts 1-2) 0.55, P(drafts 1-3) 0.21, so E(tokens) / T = 0.232 (nd 1), 0.247 (nd 2), 0.229 (nd 3):
  the third draft pays 16-18 % more time for 8 % more tokens, and the EMA policy's exploration (rounds with nd 1 and 3)
  costs 3-6 % vs fixed 2 at every depth. The adaptive policy stays opt-in, its Qwen4 cost model refitted to these round
  times (T = 6.8 + c1 nd + 0.006 pos/1k ms, c1 1.7 with the 32k head, 2.15 full). The next window adds MTP2 / adaptive 3
  / full-head MTP3 to the 21-prompt ident run (varied text, where acceptance differs from the code-like tg prompt).
- **PP measurement**: `decode-bench --pp-reps R` = R more prefills of the same prompt after the first, median / min / max;
  the window uses 3 (2 above 40k) for HEAD and base.
- Window (12.7) updated: base = this commit, ident mtp2 / mtp3 / ada3 / full3, tg heads full / first 32768, no ic step
  by default.

### 13.2 QSA top-k selection (decode q4_idx_select, batched q4b_idx_select)
The selection ran one 1024-thread workgroup per token whose threads each held a contiguous range of up to 64 pool scores
and executed every loop over all 64 register slots (predicated), with one LDS atomic per score and pass; scores mostly
share their high byte, so pass 1 serialised ~32k same-address atomics (an all-equal row took 113 us at 32k pools).
Now: thread t holds pools t + 1024 i (coalesced loads), the loops run to R = ceil(n / 1024) rounded up to a power of two
(template), histogram adds are merged per run of equal bins and per wave, and the result is built from wave-ballot
bitmaps (> T, == T; the first k pools == T by a block scan over the words), then listed in index order. Same rule and
same output (exact): `xtx qsa-select-test` compares both kernels with a CPU reference on 7 pool counts (300 .. 65535)
x 5 score distributions (uniform, heavy ties, half zeros, all equal, 40 octaves): ALL MATCH (old and new kernels);
q4-forward logits of the last 64 positions of a 12k-token prompt (1 attention layer, QSA active, batched prefill)
bitwise identical to c10108f.
- Kernel (qsa-select-test, event timing incl. ~8.7 us launch + event overhead, median over the 5 distributions): 4097
  pools 29.2 -> 15.5 us, 32768 47.3 -> 25.7 us, 65535 69.0 -> 38.2 us; batched (4 rows) 40.0 -> 22.1 us at 32768.
- In the decode step (1 attention layer resident, synthetic depth, profiler): 32k cells 26.9 -> 17.5 us, 128k 43.3 ->
  28.8 us per attention layer; partial-model step 0.262 -> 0.250 ms (32k), 0.305 -> 0.292 ms (128k). Full model
  (estimate, NOT measured): 10 attention layers -> ~0.1 / 0.15 ms of the 7.0 / 7.5 ms plain step at 32k / 128k.
- Tried and dropped: wave-aggregated atomics for the 3 most common bins (slower: the loops are issue-bound, not
  atomic-bound), 4 pools per wave in q4_idx_score (bitwise equal, but 13.7 -> 17.3 us at 128k in the model).

### 13.3 QSA prefill attention: skip 16-key tiles no token of the pair keeps
`fattn_qsa` (batched prefill, one wave = a pair of query tokens x the 8 heads of a kv head) walked every 64-key block up
to the pair's position and skipped a block only if neither token kept any of its 16 pools, which at real selection
densities (512 pools per token) almost never happens: QSA prefill cost grew like dense attention. Now the Q.K and P.V
products of each 16-key WMMA tile (4 pools) that neither token keeps are skipped (wave-uniform; the skipped scores are
masked to -inf anyway, so P = 0 there and the online softmax is unchanged). Exact: q4-forward logits (last 64
positions of a 12k-token prompt, QSA active) bitwise identical to c10108f (with 13.2).
- Partial model (layer 3 only, test head; the prompt is this repository's QWEN4.md repeated, whose repeated text makes
  the selections denser than in real text), PP: 48k tokens ub 1024 46.9k -> 54.0k tok/s, 128k tokens ub 256 15.2k ->
  21.3k tok/s (both with 13.2); fattn_qsa per 512-token ubatch at 8k / 16k depth 6.31 -> 5.34 / 10.22 -> 8.26 ms.
  Full-model PP: not measured (window).
- decode-bench `--profile` with `--pp-reps` now also profiles one prefill (segments `prefill ub U d<depth>`);
  `q4-forward --decode --last N` keeps the last N logits rows (was: all, then an index panic).

### 13.4 Tried, not kept; open
- Prefill `fattn_qsa` per-block overheads (mask word loaded a word ahead and tested from registers, no softmax / exp
  work for skipped tiles, no `o *= corr` when no column's maximum moved): exact, but 54.7k -> 50.5k tok/s (all) and
  54.3k (prefetch + mask from registers only) on the 48k partial run: the kept tiles' WMMA work dominates, not the
  block loop. Packing kept tiles of different blocks into full 4-tile steps would change the online-softmax grouping
  (not bit-identical to the current prefill) for no gain in WMMA work: not done.
- `q4b_idx_score` (~9 % of a 256-token ubatch at 96k in the partial model) is fp32 FMA work; a WMMA version would round
  the indexer query to f16 and change the selection: not done.
- Decode at depth, remaining QSA cost per attention layer at 128k (partial model, synthetic depth): select 28.8 us,
  `q4_kv_gather` 22 us (V tiles are dim-major: a 4-cell group is 8 bytes per dim, so each group touches 16 x 512 bytes of
  lines for 2 KB of data; bandwidth-bound at ~640 GB/s of lines), `q4_idx_score` 13.7 us (pooled keys at ~760 GB/s).
- MTP: the per-draft cost (~1.7 ms at 2k) is mostly the verify row (the extra token's routed experts), the draft step
  itself ~0.21 ms; Q4_K GEMVs (~470 GB/s) are ~0.16 ms of it. Not changed in this pass.

### 13.5 Window
`tools/q4opt_window.sh` (base c10108f = 13.1, in out/opt/base): ident (XTX_CHECK=1, 21 prompts: forced drafts + verify
rows, MTP2 / MTP3 / adaptive 3 / full-head MTP3, base plain), tg at 2k / 32k / 128k (HEAD plain + MTP1/2/3/a3 x full /
32768 heads, base plain + MTP2/3/a3 with the 32768 head; PP median of warm prefills, `--pp-reps`), optional llama.
Command: `LLAMA=1 tools/q4opt_window.sh` (~40 min + 7 for llama.cpp).

### 13.6 Prompt-mixed draft head (item 1 of pass 3)
Window 2 (2026-12-05 15:53, HEAD 13c54f8 vs c10108f): 21 / 21 identical in every mode, 2709 verify rows 0 differing;
plain 151.6 / 143.6 / 135.4 tok/s at 2k / 32k / 128k (base 148.9 / 141.6 / 133.6), PP (warm median) 5092 / 3968 /
3284 (base 5089 / 3906 / 2949); MTP2 first-32768 head 254.4 / 220.3 / 161.0, full head 233.7 / 213.5 / 163.9, a3 242.1 /
208.9 / 166.7; 21-prompt medians mtp2 236.2, ada3 229.9, mtp3 219.3. The first-32768 head lost acceptance with depth on
the tg prompt (MTP2 71.7 -> 65.2 % at 32k, 50.0 -> 40.1 % at 128k vs the full head), where the corpus-ranked head of
window 1 had kept it (128k: 50.0 %, 174.6 tok/s): the continuation of a long document uses the document's own tokens.
Now (default `--draft-vocab-prompt on`): the compact head's 32768 rows = the first 16384 ids of the order (ranked file
or id order) + the prompt's tokens by count + the rest of the order, gathered per prompt (55 MB, rewritten in place
before the prefill when the set changes; the captured round graphs stay valid). Exact: the verify uses the full head.
- Coverage (offline; continuation tokens inside the set): this repository's docs + sources (prefix 75 % -> next 25 %)
  first 94.5 %, corpus-ranked 97.5 %, prompt-mixed 98.3 %; the 21 ident prompts (prompt -> 128 generated tokens) 89.3 /
  89.1 / 90.5 %. Full-model acceptance / speed at depth: window (tg variants full / first / prompt-mixed `p32768`;
  ident mtp2 default vs `mtp2f` = `--draft-vocab-prompt off`).
- Checks (1 layer: `--layers none`, test head 65536 rows, XTX_CHECK=1): generate MTP2 == plain on 3 prompts with the
  head re-selected per prompt; prompt-mixed head of 65535 rows -> the same 48 draft ids as the full head; decode-bench
  `--draft-variants 32768,p32768` identical to plain.
- If the window shows a residual loss at 128k, the alternative is the full head above a context threshold (decided by
  the tg rows full vs p32768 per depth).

### 13.7 QSA at 128k: K / V gather and pool scoring (item 2; nothing kept)
Partial model (layer 3, synthetic depth, profiler), per attention layer at 128k: gather 22.0 us + attention over the
gathered scratch (fdx) 20.8 us; pool scoring 13.7 us.
- Attention reading the selection in place (an `fdx` variant: key k = cache cell 4 sel[2 + k / 4] + k % 4, no gather,
  no scratch): bit-identical (q4-forward decode logits and attn_output of the last 256 steps of a 12k prompt equal to
  the gather path), but 55-57 us instead of 43 (22 + 21) at 32k and 128k, also with the split's group indices staged
  in LDS: the attention runs 18 workgroups (9 splits x 2 kv heads) whose scattered 8-byte V loads cannot overlap as the
  gather's 1026 blocks do. Dropped.
- Gather with one block per 16-key scratch tile (32-byte V row writes instead of 8-byte pieces, 129 blocks x 256):
  bit-identical, 22.0 -> 29.4 us (less parallelism). Dropped.
- V layout: the decode and prefill attention read V as WMMA A fragments from dim-major 16 x 16 tiles (frag_v), so a
  cell-major V (a 4-cell group = 16 x 128 contiguous bytes, as K) needs a transposing fragment load in every attention
  kernel (prefill fattn / fattn_qsa, fdx, the verify) and every V writer: values would stay exact, but the gather can
  save at most its ~3x line over-read (~10 us per layer at 128k, ~0.1 ms per token); not done in this pass.
- Pool scoring reads the f16 pooled keys at ~760 GB/s (8.4 MB per layer at 128k); fewer bytes would need a lower key
  precision (selection changes): not done.

### 13.8 Router F32 path (item 4d) and GEMV measurements (items 3 / 4a)
- `q4_router` (F32 router + shared gate, 2048 -> 257, routing by the last workgroup): one row per wave (65 workgroups
  instead of 33) and the lane's 4 groups loaded up front, same products in the same order: bit-identical (q4-forward
  decode logits of the last 256 steps of a 12k prompt equal; the MTP verify-vs-decode check 24 / 24 equal), 8.9 ->
  8.3 us per layer on the partial model (about 0.6 us x 40 layers per token). The routing itself (route_par128) is
  unchanged. Qwen3.6 has no fused router kernel; not touched.
- bench-gemv (cold, 8 experts, B = 1), current default vs the load-only probe of the same access pattern (gemvraw):
  IQ3_XXS gate 7.41 vs 6.88 us, IQ3_S down 8.45 vs 7.49, IQ4_XS gate 8.55 vs 8.40, Qwen3.6 IQ2_S gate 6.93 vs 6.40,
  Q4_K attn_q (8192 x 2048) 15.09 vs 14.01 us. The decode is within 7-13 % of the probe's load time for the access
  pattern itself; a load-time repack (item 4a) would have to beat the probe, not the decode: not done in this pass.

### 13.9 Window 3 follow-up: the 32k "regression", fattn_qsa mask, items 4b / 4c
- Window 3 at 32k (HEAD d96747b vs c10108f): plain 136.7 vs 141.1 tok/s, first-32k MTP2 192.1 vs 213.1. Partial-model
  A/B of the two binaries (interleaved, 5 runs each): plain decode at a 32k fill 0.257 / 0.253 vs 0.257 / 0.262 ms; MTP
  round (`--layers none`, 32k fill) 0.736-0.879 vs 0.757-0.903 ms over 6 + 6 runs; PP 2k 229.5-231.6k vs 230.1-231.6k
  tok/s. No regression is visible; one profiled base run had every unchanged kernel ~30 % slower than the head run,
  i.e. the spread is run-to-run (clocks / other GPU users). In window 3 itself head MTP2 first-32k (192.1) is below
  head MTP3 first-32k (192.3), against every other depth, and head PP 32k ranged 3812-4132. Window: 3 runs (was 2) per
  depth <= 40k.
- fattn_qsa: the per-key pool test (a mask-word load per key) now uses the 16 pool bits of the 64-key block already
  loaded for the tile skip; also in the tail pass. Bit-identical (q4-forward prefill logits and attn_output of a 12k
  prompt equal). Partial model, 20.5k prompt, ub 512: PP 69.3k -> 73.7k tok/s. fattn_qsa scratch 388 -> 448 B,
  fattn_qsa_t 300 -> 0 B: the spill count did not predict time (a readfirstlane of the tile bits: 472 B, not kept).
- 4c (GDN state f16): decode `gdn_bw_q4_ab` 8.7 us per layer with a 5.0 us byte bound at f32 state; f16 halves the
  state bytes, at most ~2.5 us x 30 GDN layers ~ 75 us per token (~1 % at 7 ms), and the state format is shared by the
  prefill chunk kernels, the MTP verify and its snapshots: not done (inexact, opt-in, ~1 % bound).
- 4b (int8 WMMA prefill): on gfx1100 the iu8 WMMA has the f16 rate (datasheet, not measured here), and the largest
  prefill GEMM (Q8_0 attn_qkv) already runs near that rate by its operation count (estimate); the gain would be the
  dequant only, with activation quantisation error: not done.

## 14. Q7: chat template, tool calls and `xtx serve` (as llama.cpp upstream master)

Reference: llama.cpp upstream master (the oracle image of `tools/llama_chat_oracle_up.sh`; `common/chat.cpp`,
`common/parsers/qwen3-coder.cpp` with compact think, `common/peg-parser.cpp`, `tools/server/server-common.cpp`).
Everything here is checked against that oracle by `tools/check_q4_chat.py` (apply / mask / parse modes).

### 14.1 Template and request handling (src/chat4.rs)
- The GGUF's Jinja template written out by hand: system block "Reasoning effort is set to {effort}." (+ tools), assistant
  turns as `<think>{reasoning}</think>{content}{calls}`, tool results reordered by tool_call_id within a run of tool
  messages, generation prompt `<|im_start|>assistant\n<think>` (+ `</think>` when the effort is off).
- Server inputs as upstream: `enable_thinking` (default true), `chat_template_kwargs`, top-level `reasoning_effort`
  ("none" / "off" -> thinking off; "minimal" / "medium" / "max" -> 400; low / high / xhigh passed to the template),
  conflicting settings -> 400, `preserve_reasoning` / `preserve_thinking`, string tool-call arguments parsed into
  objects, a trailing assistant message continued. Upstream has no tool-text protection (it tokenizes the whole prompt
  with parse_special); xtx adds one that changes only content holding special-token strings (section 23).
- Check: 46 template cases (thinking on / off, every effort level, continuation, tool reordering, error messages):
  prompt text identical to the oracle.

### 14.2 Grammar (src/grammar4.rs, grammar.rs token rules)
- Not lazy: tool_choice auto = a token-level trigger automaton over the whole output (`root ::= trigger`, Aho-Corasick
  over characters and special-token ids); required / named function = the whole output constrained from the generation
  prompt on (free content is still allowed before the first `<tool_call>`, as upstream). Special tokens are token rules
  (`<[id]>`), opaque to the character matcher.
- The sampler feeds the generation-prompt tokens to the grammar before the first sampled token (upstream
  `common/sampling.cpp` prefill): tokenized without BOS with parse_special, a leading-space first piece skipped.
- The "until" rules are named by PEG arena ids, so the grammar text depends on the node count of everything built
  before them. Model (matches the oracle on every case): reasoning until id 8, xml until id 32; content until id =
  63 + parallel + sum over tools of (22 + 14 per string argument, 18 per JSON argument, 22 + 2 (alternatives - 1) per
  mixed-type argument, 3 per optional group, PERMUTE_NODES[n required] = 0, 0, 18, 47, 112, 257, 578) + the JSON
  primitives created on first use (number 24, bool 6, null 4, any 85 minus the ones already created).
- Check: 18 grammars (auto, required, named, parallel on / off, every argument kind) byte-identical to the oracle, and
  the allowed-token masks identical along the oracle's token sequences.
- The JSON-schema code runs in upstream mode for Qwen4 (`grammar::with_upstream`: boolean schemas, repetition with
  min > max); the Qwen3.6 grammars are unchanged (tools/grammar_check.py 481/481 steps, tools/parse_check.py 695/695 states after the change).

### 14.3 Output parser (src/toolparse.rs, Qwen4 mode)
- Token-level delimiters (`<tool_call>`, `</tool_call>`, `<think>`, `</think>` as noncharacters U+FDD2..FDD5 in the
  generated text, toolparse::q4_push); the parser sees parse_prefix + output with thinking on (prefix: reasoning
  [+ `</think>` + content] of a continuation, `</think>` when the effort is off).
- As upstream: the call is opened at `<function=NAME>`, argument names restricted to the ones the grammar allows
  (unseen required first, then optional), a partial mismatch drops the calls from the failing one on, mixed-type
  parameters emitted only after `name>\n`. Check: 12 parse cases (partial and final) identical to the oracle.

### 14.4 `xtx serve` with a Qwen4 GGUF (src/server4.rs)
- `xtx serve -m Qwen4.gguf` dispatches on `general.architecture == qwen4exp` to its own engine behind the same HTTP
  layer, handlers, SSE, cancellation and error mapping as Qwen3.6 (an `Eng` trait in server.rs). The llama-server flags
  of the window scripts are accepted: `-ngl -fa -t -lm -np 1 -b -ctk -ctv --jinja` (no effect: same semantics),
  `-c -ub --spec-type none|draft-mtp --spec-draft-n-max N` (MTP drafts, default 2), `--cache-ram` (accepted, ignored).
- Decoding: greedy only (sampling fields accepted and ignored). MTP rounds (q4spec.rs) or plain decode steps (nd 0).
  Every emitted token is checked by the grammar: a draft the grammar rejects is replaced by the masked argmax of its
  verify row and the round is rolled back to it (`Q4::spec_fixup`: parity / position restored, replay with the
  accepted count, `set_pending`); a rejected next token by the masked argmax of its row. Greedy identity with the
  grammar: the MTP2 and MTP0 forced-grammar outputs must be equal (tools/q7_serve_test.sh full).
- Prompt cache: device snapshots of the recurrent state (GDN conv + state, PLE ring, MTP pending row:
  `Q4::state_regions`; 4.8 MB on the dev partial model, 128 MB on the whole model with MTP until Q8c, 68 MB since
  section 19) taken where the prompt prefill ends; a prompt that extends a live snapshot's prefix
  resumes there (KV, MTP KV, indexer and pooled-key caches are position-indexed). No host-RAM cache, no anchors yet.
- /health `xtx` fields: VRAM now / peak, prompt cache hits / reuse, grammar fix-ups / roll-backs, cancelled, errors.
- Tests: `tools/q7_serve_test.sh` (port of m5_serve_test: protocol, SSE, stops, logprobs, errors, cancellation,
  concurrency, forced tool calls with fix-ups inside MTP rounds, VRAM soak). Dev mode: partial model (layers 0 + 3
  streamed, 16k test LM head, ctx 8192, MTP2, XTX_CHECK=1), <= 1.2 GiB next to other GPU workloads.
- Result (dev mode, 2026-12-05, **measured**): 32/32 checks pass, XTX_CHECK=1 guards silent; forced tool calls through
  132 grammar fix-ups, 12 of them roll-backs inside MTP rounds; soak 30 requests, 0 errors, VRAM flat (5 samples equal);
  xtx 988 MB after load. The test hook forces the first token to `<tool_call>` (required mode allows content first and
  a partial model never emits it); the real LM head is needed (the 16k test head cannot emit the special tokens, and
  the XTX_CHECK guard stops a round whose pending token is outside it). Speed is meaningless on the partial model.
- Not verified yet (needs the full GPU, section 15): full-model protocol run, MTP2-vs-MTP0 forced-grammar identity,
  the 300-request soak, replay quality vs llama.cpp.

## 15. Q8 window preparation (tools/q8_window.sh)

One script for the whole-GPU window (it never stops other containers; aborts above 3 GiB of VRAM in use at start),
summary by tools/q8_summary.py into `out/q8w/window-<date>/summary.md`. Steps (each with a timeout; a failure is
logged and the window goes on; hard cap 240 min; estimated ~2.5 h):
- ident: XTX_CHECK=1 `generate` on the 21 prompts, 128 greedy tokens: `--mtp 2 --mtp-force` (forced drafts, verify rows
  vs decode steps) and `--mtp 2`, every prompt's ids vs plain greedy.
- depth: real text ids (first CORPUS file, llama.cpp tokenizer, the same ids for every engine): xtx `decode-bench`
  plain + MTP2 at 2k / 32k / 128k (median of runs, PP median of warm prefills), and tools/llama_depth.py at 2k / 32k /
  ~127k against xtx serve (MTP2), llama-server `--spec-type none` and `draft-mtp`.
- serve: tools/q7_serve_test.sh full (protocol tests, 300-request flat-VRAM soak, MTP2 vs MTP0 grammar identity).
- replay: `$BENCH_DIR` replay_speed.py + replay_eval.py x3 and tools/replay_diag.py per engine; xtx serve and
  llama-server (upstream master image) with the same flags: `-ngl 99 -fa on -c 131072 -t 4 -lm dio -np 1 -ub 2048 -b
  2048 -ctk f16 -ctv f16 --cache-ram 1024 --jinja --spec-type draft-mtp --spec-draft-n-max 2`.
- summary: ratios with spread (median [worst-best]), quality deltas (made_call, schema_ok, name_match, args_exact,
  text_ok), replay_diag categories side by side, a parse-health line per engine (markup in content, missing calls,
  request errors: flags upstream failing to parse Qwen4 tool calls too), VRAM peak per step.
`WINDOW_TEST=1` runs the same plumbing on partial models within 1.2 GiB (numbers meaningless).
Plumbing check (2026-12-05, WINDOW_TEST=1, partial models next to other GPU workloads, **measured**): ident (forced
drafts 2/2 identical, verify rows 34 compared / 0 differing; MTP2 2/2), decode-bench, the three depth servers and the
summary tables ran through; the replay path ran against xtx serve (Qwen4, ctx 32768: 4 items, 0 request errors; the
test-mode ctx 8192 was too small for the replay prompts, now 32768). A streamed partial model needs ~30 min per replay
pass, so the test mode now replays 1 item. The upstream llama-server path itself (image, flags) runs only in the real window.

## 16. Sampled serving for Qwen4 (llama-server semantics)

Q7 served Qwen4 greedy only. `xtx serve` now samples as llama-server, with the Qwen3.6 M4 device sampler.
- Request fields as llama-server and Qwen3.6: `temperature`, `top_k`, `top_p`, `min_p`, `repeat_penalty`,
  `repeat_last_n`, `presence_penalty`, `frequency_penalty`, `seed` (absent: random). Defaults for absent fields come from
  the flags, then the GGUF `general.sampling.*` keys (the Qwen4 GGUF has temp, top_k and top_p), then the llama.cpp
  defaults (`server.rs sampling_defaults`, shared with Qwen3.6; /props shows them). A client that leaves out
  `temperature` now gets the GGUF temperature, as with llama-server. The replay, identity and depth tools send
  `temperature: 0`.
- Greedy requests (temperature <= 0 or top_k 1, no penalties) run the unchanged argmax kernels, bit for bit as before.
  Every other request uses `sample_b` (kernels/model.hip, included by q4.hip). The chain runs penalties, top_k (<= 1024
  candidates), top_p, min_p, temperature, dist. It is applied to the prefill logits (first token), after each plain
  decode step (an extra eager launch after the step graph), and to every verify row of an MTP round (inside the
  captured round graph; graphs are keyed by sampled / greedy).
- RNG: the uniform draw of a token depends only on (seed, position of that token). Row r of a verify batch at position
  pos draws for position pos + 1 + r (q4_posv now also writes posv[B]). A decode step and the first token use the same
  rule. Consequence: a seeded request emits the same tokens with or without MTP, whatever the draft count.
- MTP acceptance: the drafts stay greedy MTP drafts. A draft is accepted iff it equals the target's sample of the
  previous row. Every emitted token is therefore a sample of the target distribution given its prefix, so the target
  distribution is kept exactly (deterministic drafter); drafts only change how many tokens a round yields.
- Penalties: a device history ring (ctx rounded up to a power of two, + count): the prompt (as llama-server, which
  feeds the prompt to the sampler), then the committed tokens. `q4_hist_push` appends the round's committed tokens
  inside the graph; `spec_fixup` rewinds the count by the rolled-back drafts. Row r's window is the history + vt[0..=r].
- Tool-call grammar with sampling: the token is sampled without the grammar; if the grammar rejects it, the row is masked
  (`mask_logits`) and the chain runs again without penalties (sample_b already applied them in place) on RNG stream 1.
  That is a fresh draw, as llama.cpp's resample after the grammar is applied. A rejected draft rolls the round back
  (`spec_fixup`) to the resampled token, as in greedy mode. The fix-up uses the same position, so it is also identical
  with and without MTP.
- logprobs: unchanged (host rows; after penalties in sampled mode, as Qwen3.6).
- VRAM: sampler buffers ~6 MB (per-row counters 5 x vocab ints, multi-workgroup partials, history ring 0.5 MB at 128k).
- `xtx q4-sample-test` (src/q4cmd.rs) runs from one prompt state, N seeds, generations of 8 tokens in three modes:
  plain decode steps, MTP rounds with real drafts, MTP rounds with forced drafts (the plain continuation with every
  3rd draft replaced, so drafts are accepted and rejected under sampling). Checks:
  (1) per seed the three sequences are identical, and a repeated seed is identical;
  (2) the frequencies of the first token match the chain distribution computed on the host from the prefill logits
      (chi-square, bins with expected >= 5, Wilson-Hilferty z < 3.7; no sample on a zero-probability token);
  (3) the frequencies of the second token, after each frequent first token, plain and MTP separately, match the chain
      distribution of the verify row that follows it (a forced round from the same state);
  (4) different seeds differ.
- Dev results (partial model, layer 3, test vocabulary 16384, XTX_CHECK=1; out/q8b/sample_test_dev.txt), all PASS:
  temp 0.5 / top_k 4: plain = MTP for 3000/3000 seeds, forced drafts 500/500 (2000 of 4000 drafts accepted), first
  token chi-square z 1.78 (TVD 0.014), second token after 3 first tokens PASS; temp 1.3 / top_k 0 with repeat 1.1,
  presence 0.5, frequency 0.2: identity PASS, z 0.08 over 839 distinct tokens; temp 0.6 / top_k 6 / top_p 0.9 / min_p
  0.02 with penalties 1.3 / 1 / 0.5: first and second token PASS. Serving (tools/q8b_serve_check.py, layers 0 + 3, real
  head): greedy outputs identical to the previous build (10 requests), seeded sampled outputs of MTP 2 and MTP 0
  identical (16 requests, 6 of them grammar-constrained tool calls with fix-ups and roll-backs), seeds deterministic
  and different seeds differ. On a partial model the forced tool calls do not finish (length), so call well-formedness
  is only checked on the whole model (window).

## 17. Host-RAM prompt cache and anchors for Qwen4 (Qwen3.6 Opt 10)

Q7 had only device snapshots of the recurrent state, and `--cache-ram` was ignored. Now the Qwen3.6 prompt cache runs
on the Qwen4 state (src/server4.rs; policy code as server.rs Engine).
- A prefix's whole state = `Q4::state_regions` (GDN conv rings and delta-rule states, both MTP slots; PLE conv
  history ring; MTP pending row: the device snapshot; 4.8 MB on the dev partial model (1 GDN layer), **128 MB on the
  whole model with MTP** (30 GDN layers x 2 MB x 2 slots + conv rings; the 4.8 MB written here before was the partial
  model's); since Q8c only GDN slot 0 is kept: 68 MB, section 19) + `Q4::kv_regions(pos)`. kv_regions covers, per KV
  layer (10 trunk attention layers + the MTP layer) and kv head, the K and V prefixes of [0, pos) (16-key tiles, 512
  B per key), the QSA indexer raw keys of [0, pos) (256 B each) and the first ceil(pos / 4) pooled keys. That is
  ~25.9 KB per token, so a 10k-token prefix is ~260 MB.
- Anchors (Opt 10): the prefill also stops for a device snapshot at the end of the first message (2nd `<|im_start|>`,
  >= --anchor-head-min tokens), at the divergence point from the previous sequence (>= --anchor-branch-min past the
  resume point) and every --anchor-interval tokens (default off). Eviction order as Qwen3.6 (snap_slot). Prefill
  pieces stop at the cut positions (prefill_b results do not depend on the chunking; checked below by
  restored-vs-cold identity).
- Host RAM: when the device is about to leave its sequence >= --anchor-save-min tokens before the sequence's end (or
  with < 512 tokens in common), the longest live snapshot (>= 512 tokens) is kept in host RAM: its state + the caches of
  its prefix (Q8b: copied through a 32 MB pinned staging buffer into fresh Vecs; since Q8c: DMA straight into pinned
  pages reserved at load, section 19). A later request that extends a host
  entry by more than the best device snapshot + 256 tokens is restored from it: reset, state into a pool slot (which
  becomes a live snapshot), caches h2d, position. Hard cap: the sum of the entries' allocated bytes (KV + state +
  tokens + bookkeeping) <= --cache-ram MB, LRU eviction before every save; an entry larger than the budget is not
  saved. (Q8b: glibc M_MMAP_THRESHOLD 1 MB, every entry its own mapping. Q8c: the reserved pinned pages + the token
  lists <= --cache-ram MB, section 19.)
- VRAM: no new device memory beyond the fixed snapshot pool (--snapshots, default 4; whole model with MTP 4 x 128 MB =
  512 MB in Q8b, 4 x 68 MB = 272 MB since Q8c) and the sampler buffers; host restores reuse a pool slot.
- /health `xtx`: `prompt_cache` (Qwen3.6 format: hits end / anchor / host / miss, anchors taken, host saves / restores
  with total ms, host entries and MB, reuse rate, the pool), `host_cache_mb`, `rss_anon_mb` and `rss_anon_growth_mb`
  (RssAnon of /proc/self/status, since the end of the load).
- Tests: tools/q8b_cache_check.py (interleaved multi-turn conversations with a shared long head: per-request
  cached / prefilled tokens and TTFT, cache counters, greedy outputs compared with a cold server with
  `--cache-ram 0 --snapshots 0 --anchors off`). tools/m5_serve_test.py --rss-budget-mb checks that the soak's RssAnon
  growth stays within the budget.
- Dev results (partial model: layers 0 + 3, i.e. 1 attention layer + MTP, 4.6 KB per token; next to another GPU workload; not speeds of
  the whole model): 3 interleaved conversations x 3 turns, ~2-2.6k-token prompts, --cache-ram 256: 1 miss, 5 anchor hits
  (head 903, branch 1683 tokens), 3 host restores of ~2.25k tokens (15 MB each) in 3.6-4.0 ms, saves ~7.6 ms each,
  reuse rate 0.71; TTFT 0.9-1.2 s vs 2.7-3.6 s cold; greedy outputs identical to the cold server (9 requests); host
  cache 77 MB, RssAnon growth 87 MB; VRAM unchanged. On the whole model an entry is ~26 KB per token (unmeasured
  estimate of the restore time at the dev bandwidth, ~4 GB/s: ~65 ms for 10k tokens; measured in the Q8b window).
- Dev soak (tools/q7_serve_test.sh 300 dev, --cache-ram 256, XTX_CHECK=1): ALL PASS; VRAM 19606 MB flat over 300
  requests, RssAnon growth 33-42 MB, host cache <= 24 MB (3 saves, 83 restores), 0 server errors, greedy unchanged.

## 18. Q8b window: sampling and host cache on the full model

`tools/q8b_window.sh` (whole GPU: stop other GPU workloads first; ~60-75 min, hard cap CAP_MIN = 80): build, then the
steps ident, sample, serve, cache, soak and replay (see the script header). Results in out/q8b/window-*/summary.md
(tools/q8_summary.py replay tables + tools/q8b_summary.py sections; the replay outputs stay in the window directory).
- ident: XTX_CHECK=1 generate, 128 greedy tokens, `--mtp 2 --mtp-force` and `--mtp 2`, ids vs plain greedy.
- sample: `xtx q4-sample-test` on the whole model, 2 sampler settings, NS (default 1000) seeds each.
- serve: tools/q8b_serve_check.py on the previous build (PREV: 3fb3419 in the Q8b window, greedy reference; 61964c6 since Q8c, greedy + seeded), this build MTP2 (greedy outputs
  identical to it; seeded determinism; seeds differ; sampled tool calls well-formed) and this build MTP0 without any
  prompt cache (greedy AND seeded sampled outputs identical to MTP2).
- cache: tools/q8b_cache_check.py on the MTP2 server with `--cache-ram 1024 --anchor-save-min 512` (host hits, TTFT, restore cost) and on the
  cold MTP0 server: greedy outputs identical.
- soak: tools/q7_serve_test.sh 300 full (now with --cache-ram 1024 and an RssAnon budget), forced-grammar outputs vs the
  Q8 window's reference.
- replay: Q8 flags (+ `--cache-ram 1024`), 2 x (replay_speed + replay_eval), greedy defaults, vs the Q8 window.
- A sampler records the device VRAM every 2 s; peaks per step in steps.log.

VRAM options (the 21.6 GiB peak of Q8 at ctx 131072, ub 2048): weights ~16.5 GB, KV + indexer caches ~26 KB per token
(~3.4 GB at 131072), prefill buffers ~663 MB at ub 2048, snapshot pool 4 x 128 MB = 512 MB (Q8b; the "4 x 4.8 MB"
written here before was the partial model's; 4 x 68 MB = 272 MB since Q8c, section 19), sampler ~6 MB. `-c 65536` saves ~1.7 GB, `-c 32768` ~2.5 GB; `-ub 1024` halves the
prefill buffers (~330 MB) at some prefill speed. The host cache uses no VRAM (host restores reuse a pool slot; its
pages are pinned host memory).

## 19. Q8c: the replay "PP regression" of Q8b and the host-save cost

The Q8b window (HEAD 61964c6) measured replay PP 2990 tok/s vs 3391 in Q8 (-12 %), TG
-1.2 %, quality identical, and 15 host saves (5044 ms in all, ~336 ms each) with 0 host restores.

**Cause (measured).** Replay PP is `sum prompt_n / sum prompt_ms` over the requests, so it depends on which tokens are
prefilled. The same 98 requests per pass (server logs of both windows):
- Q8 prefilled 232473 tokens per pass, Q8b 170950-179739. The Opt 10 head anchor (new in Q8b) resumes the 6
  conversation starts per pass at 8789 tokens instead of prefilling them from 0. Those skipped tokens are shallow, and
  shallow tokens are the fast ones, so the average rate of what is left drops.
- Per request: 2372 -> 1767 prefilled tokens; prompt time 700 -> 591 ms (= prefilled / PP, **-16 %**); replay_speed
  wall per run 145-150 -> 134-140 s (**-7 %**). The Q8b replay was faster. PP fell because of the denominator.
- The real cost inside it: the host saves ran synchronously in `prepare` (on the request path), 4 per pass, ~0.34 s
  each: ~1.3 s of the ~57 s prompt time per pass (~2 %), and none was restored.
- `xtx hostcache-bench` (650 MB in 66 regions, the full-model entry shape, gfx1100):
  Q8b path (32 MB pinned staging -> fresh Vec, mmap per entry): **321 ms, 2.1 GB/s** (the window's 336 ms);
  hipMemcpy(Async) straight into pinned pages: **70 ms, 9.8 GB/s** (the PCIe DMA rate here); restore Vec -> staging ->
  device 135 ms, pinned pages -> device 67 ms. Pinning memory (hipHostMalloc) runs at only ~0.6-1.8 GB/s, so pages must
  not be allocated on the request path.
- Snapshot copies (d2d, ~0.4 ms each) and the anchor cuts of the prefill (1 extra piece per anchor) are not
  measurable: snapshot_ms 140 ms over 392 requests.

**Fix.**
- The host cache is a set of pinned 16 MB pages reserved at load: `--cache-ram` minus 1/64 for the token lists (4 B
  per token, < 1/64 of the >= 256 B per token of an entry). With the reserved pages + the token lists <= --cache-ram MB,
  the hard cap holds by construction. An entry is a list of pages (no fragmentation), LRU eviction returns pages to the
  free list, nothing is freed (hipHostFree would synchronise the device). A save is a DMA from the device regions straight into
  the pages (hipMemcpyAsync + one stream sync); a restore is the reverse. Load: 1008 MB pinned in ~0.6-1.7 s.
- Snapshots keep GDN state slot 0 only. Outside speculative decoding the live state is in slot 0: prefill and decode
  use it, and spec_end moves it back. MTP's slot 1 is written by a verify before it is read (spec_start sets
  par = 0). Whole model with MTP: 68 MB per snapshot instead of 128 MB. The 4-slot pool drops from 512 to 272 MB of
  VRAM, and every host entry is 60 MB smaller (dev partial model: 4.8 -> 2.8 MB).
- `/health` prompt_cache gains `host_pinned_mb`. The request log line now has the prompt time and its parts
  (prepare, host save, host restore, snapshots).
- Not done: an asynchronous save on a second stream. The engine syncs with hipDeviceSynchronize (`Hip::sync`, ~40
  call sites), which would also wait for a copy stream. The next request's `prepare` syncs within microseconds of the
  save, so overlap would need a stream-scoped sync across the engine. That buys back at most the remaining ~70 ms per
  save (4 per replay pass, ~0.2 % of the wall time). The KV write-after-read ordering (event waits before each prefill
  piece, reset, slot reuse) is also not worth the risk for that gain.
- Expected on the whole model (not yet measured there): ~60-80 ms per save of a 600-790 MB entry instead of ~336 ms.
  That is ~0.3 s per replay pass instead of ~1.3 s.

**Snapshot count (replay, partial model).** The pool policy depends only on the prompts, so the replay was run on
layers 0 + 3 (no MTP, ctx 69632, `XTX_TEST_MAX_NEW=1` = 1 generated token per request, `--cache-ram 92` = the
whole model's 1024 MB scaled by KB per token), one pass per --snapshots value. The N = 4 run reproduces the whole-model
window's first pass exactly (end 91, anchor 6, miss 1, 179739 prefilled tokens), and N = 1 reproduces Q8 (232473):

| --snapshots | end hits | anchor hits | misses | prefilled tokens | reuse |
|---|---|---|---|---|---|
| 1 | 91 | 0 | 7 | 232473 | 0.888 |
| 2 | 91 | 6 | 1 | 179739 | 0.913 |
| 3 | 91 | 6 | 1 | 179739 | 0.913 |
| 4 (default) | 91 | 6 | 1 | 179739 | 0.913 |
| 6 | 91 | 6 | 1 | 179739 | 0.913 |

End hits do not depend on the pool size (the replay always extends the current sequence). The head anchors need a
second slot, and 2 slots already give all of them on this replay. Host saves: 3 per pass, 0 restores, for every N. The
saves of the partial model took 4.8-6.7 ms for 48-64 MB entries. Decision: the default stays 4 (the interleaved
synthetic conversations of tools/q8b_cache_check.py use more live anchors; 4 x 68 MB = 272 MB is now less than the
2 x 128 MB of Q8b). `--snapshots 2` is a measured-safe VRAM option for agent replays: it saves another 136 MB.

Dev verification (partial model layers 0 + 3, XTX_CHECK=1, <= 1.2 GiB, out/q8c): q8b serve checks MTP2 (greedy and
seeded sampled outputs identical to the Q8b build's dev reference) and MTP0 cold (identical to MTP2); q8b cache check
(1 miss, 5 anchor, 3 host hits; saves 1.5 ms instead of ~7.6 ms, restores 1.6 ms instead of 3.6-4.0 ms; greedy outputs
identical to the cold server and to the Q8b build's hot run); the replay pool study above; tools/q7_serve_test.sh 300
dev ALL PASS (VRAM flat at 19598 MB over the soak, 3 host saves / 83 restores, 0 server errors, greedy unchanged).
The pinned pages do not show in RssAnon (soak growth 22-38 MB with 240 MB reserved), so the soak's RssAnon budget
no longer sees the host cache. The cap is structural now (reserved at load, `host_pinned_mb` in /health).
Full-GPU confirmation (~30 min): `tools/q8b_window.sh "serve cache soak replay"` (PREV now 61964c6, the Q8b build:
greedy + seeded reference; the summary adds the equal-work lines vs Q8 and the previous q8b window).

## 20. Probes before pass 4

An independent review proposed several optimisations. Before implementing any of them, four probes measure whether each
one is worth it. The probes add measurement only: no kernel and no numerical path changes. Code: `decode-bench
--profile-nd L` (src/q4cmd.rs), profiler annotations of the verify and prefill MoE launches (src/q4spec.rs,
src/q4model.rs), `xtx ngram-probe` (src/ngram.rs), tools/probe_window.sh, tools/probe_summary.py, tools/probe_ngram.sh.

**Probe 1: cost of each extra verify row.** The claim to test: an MTP2 round costs the plain step + ~1.7 ms per draft,
the draft step is ~0.21 ms, so each extra verify row costs ~1.5 ms, of which only ~0.45 ms are unavoidable weight
bytes. The review blames the per-token loops of the verify (embedding, PLE block, attention per token: indexer prep,
score, select, gather, split attention, merge; ~70 launches per token) and the hc mixer weights read once per token.
Section 13.4 blames the routed experts of the extra token.
- Method: `decode-bench --mtp 1,2 --profile F --profile-nd 0,1,2` on a real-text prompt of 2048 / 32768 / 131072
  tokens, PLE on, the whole model. The stamp profiler records plain decode steps and MTP rounds with 0, 1 and 2 drafts,
  i.e. a verify of 1, 2 and 3 tokens (`--profile-nd` forces the draft count of the profiled rounds; 0 = the pending
  token alone). The verify's MoE launches now carry the routed expert ids as a stamp payload (all 8 B slots), so the
  profile has the distinct-expert bytes of every verify.
- Summary (tools/probe_summary.py): the round split into drafts / verify / ingest / GDN replay / tail per draft count;
  the verify time per op family (experts, router, attention GEMVs, attention per-token + QSA, GDN, PLE, hc mixers,
  norms, LM head, embedding) for B = 1, 2, 3 and its increment per extra token; the extra launches x the measured
  boundary; the extra annotated bytes (distinct experts, K / V, indexer) at the measured read ceiling = the
  unavoidable part.
- Decision rule: if the per-token overhead that item 1 addresses (attention per-token + QSA, PLE, hc mixers,
  embedding) is below ~0.3 ms per extra token in total, item 1 is not worth implementing; the experts' share then
  says whether 13.4 holds.

**Probe 2: n-gram / prompt-lookup potential on agent traffic.** CPU only: `xtx ngram-probe` (tools/probe_ngram.sh).
- Input: the replay set (the file tools/replay_diag.py reads). Every item is rendered with the Qwen4 template
  (thinking off, as in the replay requests) with its recorded reply appended. Each item is tokenized once with the
  model's tokenizer. The template's message blocks are delimited by special tokens, so this equals per-block
  tokenization. Sets: `recorded` = the recorded reply of every item; `history` = every assistant turn of the longest
  item per session (the agent's earlier outputs). Turn types: tool-call turns vs text turns. Position classes: text
  before the first `<tool_call>` of a turn vs the tool-call part.
- Per output position and k = 2, 3, 4 (and a 4 -> 3 -> 2 back-off): the most recent earlier occurrence of the last k
  context tokens (prompt + output so far). Its continuation of up to D = 4 / 8 tokens is the proposal; the accepted
  length is the longest prefix equal to the reference output. Reported: match rate, mean accepted length given a
  match, histogram 0..D, the share of output tokens that are accepted drafts of rounds accepting >= 3.
- Cost model (flags; defaults from the 2k windows): an n-gram round = a verify of 1 + L rows = plain step 6.6 ms +
  1.6 ms per extra row (no draft step; the host lookup costs ~0), emitting accepted + 1 tokens. MTP2 = 10.0 ms per
  round at 2.59 tokens per round. Combination with MTP: a round is either an n-gram round or an MTP2 round. Policies:
  always n-gram when a proposal exists; gated (n-gram when an EMA of the accepted length of recent proposals predicts
  more tokens per ms than MTP2; the proposal is scored after each round, which the host can do for free); oracle (the
  same rule with the actual acceptance, an upper bound). MTP2 elsewhere is charged at its mean rate. Positions where
  n-gram lookup works are probably also easy for MTP, so the speedups are optimistic. The reference replies were
  recorded from the agent's original model, not from Qwen4, so acceptance against Qwen4's own outputs can differ.
- Privacy: the tool prints and writes aggregates only (rates, histograms, modelled speedups). Its results stay out of
  the repository.
- Decision rule: worth implementing only if the gated policy gains >= ~10 % over MTP2 on the recorded set AND the
  oracle bound leaves room for a better gate; else not.

**Probe 4: kernel-boundary fusion potential.** From the probe-1 profiles: launches per plain step and per MTP2 round,
and the boundary cost of a no-op kernel chain inside a hipGraph (`xtx prof-calib`, the calibration step of the
window; no new kernel). Candidate fusions from the review: hc_pre into the preceding down / wo / ssm_out GEMV,
idx_score into idx_prep, and the attention merge into the split attention at short depth. For each: launches saved
per step / round, and the time saved between two bounds. The lower bound is launches x the no-op boundary. The upper
bound is the whole attributed time of the removed launch, which is optimistic: hc_pre needs the complete GEMV output,
so the fusion needs a grid-wide ticket whose serial tail costs time.
Decision rule: a fusion is worth it if its lower bound is >= ~1 % of the MTP2 round.

**Probe 8: full-model prefill profile.** `decode-bench --pp-reps 2 --profile` on a 34816-token prompt (ub 2048): the
profiled prefill's ubatches at depth 2048 (`prefill ub 2048 d2k`) and 32768 (`d32k`). The prefill MoE launches now
carry the expert cursor (experts with rows -> bytes) and their routed FLOPs. Per kernel family: time share,
TFLOP/s vs the measured WMMA peak (nominal 123), GB/s, and the gap to the peak. Families: MoE grouped GEMM per quant
type, MoE routing, shared expert, attention GEMMs, attention core, QSA indexer, GDN, hc mixers, PLE, MTP ingest. The
MoE estimate: at ub 2048 the routing gives ~8 x 2048 / 256 = 64 rows per expert, i.e. about one 64-row M tile. The
summary prices "every MoE GEMM at the best dense-GEMM rate of the same ubatch".
Decision rule: a better MoE tile schedule is worth it if that estimate saves >= ~10 % of the ubatch.

**Window.** `tools/probe_window.sh` (whole GPU, other GPU users stopped; steps calib probe1 probe4 probe8, ~25 min, cap 60). It
refuses to start above 3 GiB of used VRAM, samples VRAM, logs to out/probe/window-<date>/steps.log and writes
summary.md. `WINDOW_TEST=1` is the plumbing test on the dev share (layer 3 + MTP streamed, 16k test head, ub 128, <= 1.2 GiB;
numbers meaningless).

## 21. Prefill hc mixers (pass 4, item from probe 8)

Probe 8 (section 20, probe window of 2026-12-06) put the hyper-connection mixers at 116.6 ms of a 414 ms ubatch (ub 2048 at
depth 2k, 28 %) and 139 of 601 ms at 32k: the largest gap to peak in prefill. Code: kernels/q4.hip (q4b_hc_pre4w),
kernels/prefill.hip (q4b_up_mix), src/q4model.rs prefill_b (`XTX_Q4_HCPF`), `xtx hcpf-test` (src/ktest.rs),
tools/hcpf_window.sh + tools/hcpf_summary.py.

**Diagnosis (per ubatch of M = 2048 tokens, from the probe-8 profile per role; bytes from the tensor shapes).** 80 trunk
mixers x 5 launches (hc_pre, down GEMM, lo, up GEMM, mix) + the PLE and head hc_pre = 402 launches. The launch count is
not the problem (402 x ~2.4 us = 1 ms); five kernels are:

| op (per mixer) | measured | work | bound |
|---|---|---|---|
| hc_pre mode 9 (combine the MoE output; 40 per ubatch) | 1185 us | grid (T, 4 streams): each stream workgroup re-reads the token's 8 routed rows + shared row (72 KB); the grid runs all tokens of stream 0, then stream 1, ..., so the 134 MB of MoE rows come from DRAM 4 times: ~770 MB -> 650 GB/s | unique bytes ~320 MB = 350 us at 917 GB/s |
| hc_pre mode 1 (token-mixer output; 40) | 172 us | R read + write 134 MB, xn16 34 MB, ya 17 MB | ~200 us floor: at bandwidth |
| down GEMM [8192 -> 260, run as 384] | 260 us | 12.9 GFLOP (8.7 useful), BM 128: 16 x 3 = 48 workgroups on 96 CUs | 50 TFLOP/s; half the CUs idle |
| up GEMM [256 -> 8192] | 137 us | 8.6 GFLOP, writes the f32 gates (67 MB) | 63 TFLOP/s |
| mix | 374 us | reads R + gates 134 MB, writes 25 MB: 425 GB/s; workgroup (t, 256 positions) touches 8 separate 1 KB pieces | ~175 us at 917 GB/s |

(The probe summary's 11.9 TFLOP/s / 3 GB/s for the family average the GEMM FLOPs over the time of the element-wise
kernels, which carry no byte annotation.) No per-token serial loop and no latency-bound reduction: the mixers are
DRAM traffic (redundant reads, an f32 round trip of the gates) plus one under-filled GEMM grid.

**Design (all bit-identical; prefill-only; default on, `XTX_Q4_HCPF=0` = the old kernels).**
- `q4b_hc_pre4w` (mode 9 only): the 4 stream workgroups of a token become one 1024-thread workgroup; group g = stream g
  runs q4b_hc_pre's workgroup (t, g) element for element (same products and sums, its 256-thread sum as warp_sum + the
  8 wave sums in wave order = block_sum<256>), so the 4 reads of the MoE rows happen together and the repeats hit the
  caches. A 256-thread version that forms the output once per element and adds it to the 4 streams was also exact but slower (520 vs 476 us).
  Modes 0 / 1 are already at bandwidth and keep q4b_hc_pre (the token-major variants were 10-20 % slower there).
- Down GEMM in 64-row M tiles (96 workgroups): gemm_impl's per-output WMMA chain over K does not depend on BM.
  32-row tiles (192 workgroups) were slower (250 us: the per-workgroup dequant of 128 weight rows dominates).
- `q4b_mix4`: q4b_mix with one workgroup per token (thread tid: positions tid + 256 j), same expression per element.
  q4b_mix's grid (token, 256 positions) runs token-fastest, so the running workgroups each touch 8 separate 1 KB pieces
  of R / gates; token-major streams 32 KB rows. The up GEMM itself is unchanged.
- `q4b_up_mix` (opt-in `XTX_Q4_HCPF_UPMIX=fused`): gemm_impl<T_Q8_0, 64>'s main loop over the weight rows
  s * 2048 + d0 + j (the 4 streams of 32 positions per 128-row N tile; the row choice only selects B columns, so every
  gate is the up GEMM's value bit for bit), the gates in LDS (64 x 129 floats), q4b_mix's expression in the epilogue:
  no f32 gate round trip, one launch less. Exact, and 255 us vs 137 + 410 in the isolated hcpf-test, but **576 us in
  the model** (window 1: 46 ms per ubatch vs 11 + 29 for up GEMM + q4b_mix): with 60 KB of LDS one workgroup runs per
  CU and the epilogue's scattered R loads are latency-bound. The isolated bench (R hot from the restore copy) was
  misleading; up GEMM + q4b_mix4 is the default (73.5 vs 90.2 ms of hc mixers per ubatch, full-model profile).
- Not done: split-K for the down GEMM (changes the summation order), fusing the combine into the MoE down GEMM's
  epilogue (needs a cross-expert reduction), dropping the 260 -> 384 padding (the third N tile computes 4 useful rows,
  but with 96 workgroups in one wave the time is set by the full tiles).

**Exactness.** Same values, so no tolerance policy is needed. Checked:
- `xtx hcpf-test` (layers 2 and 37, real Q8_0 mixer weights, synthetic activations): the old chain (q4b_hc_pre, down
  BM 64 / 128 as the prefill picks it, up GEMM, q4b_mix) vs the new one, modes 0 / 1 / 9 and 9 without xn16, M = 1, 2, 7,
  15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 300, 511, 512, 513, 1000, 2048: R, scs, xn16, li, lo16, gate, mf,
  m16 bytewise equal (`--upmix split`: 672 buffers, `fused`: 588 without the gates; 0 differing).
- q4-forward prefill, `XTX_Q4_HCPF=0` vs `1`, XTX_CHECK=1, dumps of l_last / hc_mixed / hc_mixed_attn / result_norm and the
  logits of the last 64 positions bytewise: layer 3 (77 tokens, ub 77); layers 0-3 incl. PLE and GDN (1 token; 1000 at
  ub 333; 2048 at ub 2048; 5001 at ub 1024, QSA active); **whole model** (3001 tokens at ub 2048, QSA active, 122 files;
  129 tokens at ub 64; split path also 2047 tokens at ub 1023): all identical, for both the fused and the split path.
- Decode, the MTP verify / draft step and the ingest's decode kernels are untouched: the diff of the .hip files only
  adds kernels, src/q4spec.rs is unchanged, and the q4model.rs changes are inside prefill_b (the batched ingest of the
  MTP block's K / V after a prefill chunk uses the same prefill mixers and is covered by the same identity).

**Results (whole model, gfx1100, other GPU users stopped; `tools/hcpf_window.sh` of 2026-12-06 19:37, HEAD 56d0664 with
`XTX_Q4_HCPF=1` "new" vs `=0` "old" in the same binary vs base 4eae776).**
- Identity, XTX_CHECK=1, 21 prompts x 128 greedy tokens: new forced drafts 21 / 21 equal to plain, verify rows 2709
  compared, 0 differing; MTP2 new / old / base 21 / 21 equal to new plain, acceptance 59.7 % in all three; no guard, no
  fault; VRAM peak 20.3 GB (ctx 133120).
- PP, warm median (decode-bench `--pp-reps`, ub 2048, PLE on, real text):

| depth | new | old | base | new / old |
|---|---|---|---|---|
| 2048 | 5685 | 5168 | 5152 | 1.100 |
| 32768 | 4616 | 4141 | 4277 | 1.115 (1.079 vs base; old had a 3857 outlier) |
| 131072 | 3654 | 3395 | - | 1.076 |

- Profile of one ub-2048 ubatch: depth 2k 406.5 -> 370.6 ms (x1.097), hc mixers 114.4 -> 73.3 ms (hc_pre 54.6 -> 24.8,
  mix 27.6 -> 18.0, down 20.7 -> 19.1, up 10.9, lo 0.5); depth 32k 554.5 -> 517.1 ms, hc mixers 114.7 -> 73.5 ms.
- Window 1 (2026-12-06 18:55, fused up + mix as the new path): PP x1.076 / 1.055 / 1.047, hc mixers 116.5 -> 90.5
  ms; same identity results.
- Default: on (the window's verdict). Duration of the window: 26 min (estimate in the script: ~37).

**Not measured / open.** Decode TG and MTP rounds were not re-measured (their code and kernels are unchanged; the
identity rows cover them). Replay / serve prompt latency with the new prefill not measured. What remains of the hc
mixers (73 ms per ubatch, ~20 % at 2k) is near DRAM traffic: mode-9 hc_pre 0.62 ms vs a ~0.35 ms unique-byte floor,
mode 1 at bandwidth, the down GEMM at ~0.24 ms for 8.7 useful GFLOP (48 % of WMMA peak with the 384-row padding). Next
step would be removing f32 round trips across kernels (combine into the MoE down epilogue, xn16 produced by the
combine already) rather than faster kernels.

Window command (whole GPU, other GPU users stopped): `tools/hcpf_window.sh` (`WINDOW_TEST=1` = plumbing test within
1.2 GiB; `SKIP_BUILD=1` reuses the builds).

## 22. MTP verify: batched attention per op (pass 4, B1, from probe 1)

Probe 1 (section 20, probe window of 2026-12-06) measured the extra cost of each additional verified token of an MTP2
round at 1.18 / 1.74 / 1.55 ms at 2k / 32k / 128k, of which ~0.4 ms are the extra token's expert bytes at the read
ceiling. The largest avoidable family was "attention per-token" (+0.56 / +1.11 / +0.81 ms per extra token). Code:
kernels/q4.hip (q4v_idx_prep, q4v_idx_score, q4v_idx_select, q4v_kv_gather, q4v_kv_gather16), kernels/prefill.hip
(fdxs_hh, attn_merge_bs), src/q4spec.rs (`attn_v`, `XTX_Q4_VATT`), tools/b1_window.sh, tools/b1_summary.py,
tools/roofline_summary.py.

**Diagnosis (probe-1 profiles; us per MTP round, verify phase).**
- The verify ran 7 launches per token and attention layer (idx_proj GEMV, q4_idx_prep, q4_idx_score, q4_idx_select,
  q4_kv_gather, fdx_hh, attn_merge2), token after token: 10 trunk attention layers x 7 = 70 of the +74 launches per
  extra token. Each is small and latency-bound: q4_idx_prep and q4_idx_select are one workgroup, fdx 18 workgroups,
  merge 16. Per extra token and layer at 32k (site means): idx_proj 6.2, idx_prep 5.6, score 7.9, select 16.5, gather
  12.2, fdx 20.6, merge 5.0 us = ~74 us, x 10 layers ~0.7 ms; nothing in them grows with B except the serial repeat.
- The 32k jump (B1->B2 +0.64, B2->B3 +1.58 ms) is not a pool / select effect: one sample. The layer-3 attn_prep_b
  site of the MTP2 rounds had p50 5.4 us, p90 5.6 us and a single 29.7 ms sample in 1 of 33 rounds (a stall of the
  GPU, not of the kernel), which raises its mean to 905 us and the B=3 column by 0.90 ms. Without it B2->B3 is +0.68
  ms, the same as B1->B2 and as at 2k / 128k. Same kind of artefact at 128k: the "hc mixers" +0.19 ms per token is the
  layer-1 q4_hc_pre (first launch of the PLE graph B) waiting for the host's PLE row gather (p50 4 us, p90 650 us).
- So the per-token cost is the serial chain of small launches, not bytes: the K / V scratch and indexer bytes of an
  extra token are ~42 MB (0.05 ms at the read ceiling).

**Design (`XTX_Q4_VATT`, default on; `XTX_Q4_VATT=0` = the per-token path, kept).** One launch per op and attention
layer for the B verify tokens, every kernel running the decode kernel's arithmetic per token (the decode kernels'
bodies moved into `*_impl` device functions that the decode and the batched kernels both call; the token comes from
the grid):
- indexer projection: `gemvfb` (the batched bf16 GEMV, gemv_f32_impl's order per token);
- `q4v_idx_prep` (grid B): all tokens at once. The ordering constraint of the per-token path (a pool is formed when its
  4th cell is written, possibly from raw keys of earlier tokens of the same batch) is kept without serialising: the
  in-batch cells of a pool are taken from the batch's projection rows as `(_Float16) proj`, which is exactly the value
  the raw cache holds for them; cells before the round come from the raw cache. Token t's scores read pools
  < (pos0 + t + 1) / 4 only, and no later token of the batch forms one of those, so the order of the later stages
  does not matter;
- `q4v_idx_score` (grid (pools / 8, B)), `q4v_idx_select` (grid B; per-token score rows and selections, stride 520);
- `q4v_kv_gather16` (grid (129, 2, B), B >= 2): per-token compact K / V scratch caches. A first version with
  q4_kv_gather's block shape was slower batched than per token (32k: +18 us per extra token and layer vs +12): its
  four 8-byte V pieces per 32-byte row came from four blocks, and three scratch caches (14 MB) no longer stay in the
  6 MB L2, so the partial-sector writes went to memory. One block per 16-cell tile writes whole 32-byte V rows (+8
  us). Cells of groups past the selection in the last tile get zeros instead of stale data: the attention masks
  them in both cases (scores -inf, V rows zeroed by vmask). B = 1 keeps the 64-thread kernel (faster for one cache);
- `fdxs_hh` = fdx_impl<f16, f16, TS = true> (per-token cache pointers and positions; TS = false instantiations
  unchanged), `attn_merge_bs` = merge_impl with per-token key counts. Short-context path (all pools selected): fdx_hh
  over the cache with T = B, attn_merge_bs with posp[0] + t.
Buffers: per-token scores, selections, scratch caches (B x 4.7 MB) and split partials: +26 MB VRAM (measured 20797 vs
20771 MB per process). The draft step, ingest, decode and prefill are unchanged.

**Exactness.** By construction (same impl functions, same expressions; only pointers and the token index differ) and
measured, all with XTX_CHECK=1 (no guard fired, no fault):
- layer 3 + MTP (streamed, 16k test head), forced drafts on 2030 (+56), 4097 (+40) and 9001 (+40)-token prompts at
  ctx 16384, --mtp 2 and --mtp 4 (B = 3 and 5): verify rows 0 differing, outputs equal to plain;
- full model, window below: 21 prompts forced drafts 2709 rows, 0 differing; MTP2 new / old 21 / 21 equal to plain,
  acceptance 59.7 % both; forced drafts on 2030 + 64 (crossing cells 2048 / 2050: the round that leaves the short
  path, partial pools at every phase), 4097 + 32 and 9001 + 32-token prompts, B = 3 and 5: 0 differing (65 / 33 / 33
  rows each).
FMA contraction: the batched kernels inline the same impl functions as the decode kernels; the forced-draft rows
(bitwise) are the check that the compiler contracted them the same way.

**Results (whole model, gfx1100, other GPU users stopped; `tools/b1_window.sh` of 2026-12-06 21:02, HEAD 60f34ee, new =
`XTX_Q4_VATT=1`, old = `=0`, same binary).** decode-bench, real-text prompt, PLE on, 128 tokens, `--runs 2` per
process, 3 new / old process pairs alternating per depth; tok/s median (min-max):

| depth | mode | new | old | new / old | acceptance |
|---|---|---|---|---|---|
| 2048 | plain | 146.1 (66.1-146.7) | 146.4 (145.9-147.2) | 0.998 | - |
| 2048 | MTP2 | 252.3 (245.5-255.3) | 238.9 (227.9-239.5) | 1.056 | 76.5 % both |
| 32768 | plain | 143.7 (143.6-144.9) | 144.0 (83.9-145.0) | 0.998 | - |
| 32768 | MTP2 | 239.9 (233.0-243.2) | 218.0 (217.0-224.3) | 1.101 | 69.4 % both |
| 131072 | plain | 136.9 (134.8-137.2) | 136.4 (136.4-137.1) | 1.004 | - |
| 131072 | MTP2 | 186.3 (186.3-190.7) | 169.3 (158.1-174.1) | 1.100 | 50.0 % both |

The MTP2 ranges do not overlap at any depth (new min > old max); plain decode is unchanged (it does not run this
code; the 66.1 / 83.9 minima are single slow processes). Probe-1 profiles (one per variant and depth), per extra
verified token:

| depth | verify d/token new / old (ms) | attention family d/token new / old (us) | round d/draft new / old (ms) | launches d/token |
|---|---|---|---|---|
| 2048 | +0.607 / +1.197 | +78 / +559 | +0.969 / +1.559 | +4 / +74 |
| 32768 | +0.803 / +1.222 | +153 / +634 | +1.199 / +1.613 | +4 / +74 |
| 131072 | +0.884 / +1.551 | +209 / +809 | +1.304 / +1.972 | +4 / +74 |

What remains per extra token (per-site p50, 10 layers): at 32k score +41, gather +86, prep +12, idx_proj +7, attention
+10 us; at 128k score +90 and gather +87 us (both read more with depth: pool scores, selected cells). The rest of the
verify increment is the extra token's experts (~0.4 ms) and GDN (~0.08 ms).

**Distance from the limit** (window summary, tools/roofline_summary.py; bytes = what the profiler annotates per token:
weights, distinct experts, K / V, indexer keys; read ceiling 918 GB/s, WMMA peak 115.1 TFLOP/s from prof-calib):
plain decode 146.1 / 143.7 / 136.9 tok/s = 45.5 / 44.8 / 42.7 % of the 320.7 tok/s that 2862 MB per token allow;
MTP2 252.3 / 239.9 / 186.3 tok/s = 18.0 / 17.1 / 15.9 % of the bound of its round bytes per emitted token (654 / 656
/ 786 MB). Prefill (unchanged): warm PP 4555 tok/s on the 34816-token prompt = 22.9 % (FLOPs of the d0 ubatch) to
44.1 % (d32k ubatch) of the WMMA peak; the profiled ubatches themselves run at 28.3-38.2 %. The MTP2 percentage is low
by construction: the bound counts only bytes, while an MTP2 round is still mostly a chain of latency-bound launches
(936 per round before B1, ~800 after).
- VRAM: device peak 21183 MiB over the window (ctx 133120); per process +26 MB for the new buffers.
- Default: on since this window (`XTX_Q4_VATT=0` = the old path).

**Not measured / open.** Serving (`xtx serve`) and the replay with the new verify; adaptive draft counts (a3, B = 4)
at depth and MTP3 / MTP4 speed (B = 5 exactness is covered by the forced runs above); `XTX_DEC_ATTN` other than fdx
and dense attention (`XTX_Q4_QSA=0`) keep the per-token path; the `XTX_IC=kv` study kernels have no fdxs variant.
The remaining per-token cost of the scores and the gather grows with depth; a gather shared by the B tokens (their
selections overlap) would cut the second, at the cost of a different scratch layout per token.

Window command (whole GPU, other GPU users stopped): `tools/b1_window.sh` (~72 min; `WINDOW_TEST=1` = plumbing test
within 1.3 GiB; `SKIP_BUILD=1` reuses the build).

## 23. Tool-text protection (prompt-injection guard)

Upstream llama-server tokenizes the whole rendered prompt with parse_special, so a tool result quoting `<|im_end|>`,
`<|im_start|>`, `<tool_call>`, `</think>`, ... became real special tokens and could forge turns or tool calls. The
previous patched reference server (`server_tool_text_protected` / `tool_text_tokenize`) and xtx's Qwen3.6 path
(`chat::Protect`) keep such strings as text; the Qwen4 path now does the same. Code: src/chat4.rs (`apply_protected`,
`template`), src/chat.rs (`Protect`, shared), src/server4.rs (`chat_setup`).

- **What is protected.** The protected strings are the texts of the vocabulary's special tokens: CONTROL / UNKNOWN, plus
  USER_DEFINED ones the template uses (the Qwen4 GGUF has only CONTROL: 33 strings, from `<|endoftext|>` to
  `<|audio_pad|>`, including `<think>`, `</think>`, `<tool_call>`, `</tool_call>`, `<tool_response>`). They are
  protected in: tool results (role `tool`), assistant content and reasoning (history turns and a continued trailing
  assistant message), history tool calls (function name, argument keys and values, nested values; JSON-string arguments
  after parsing, so `\u003c|im_end|>` is caught).
- **How.** A client's own U+FDD0 / U+FDD1 are dropped from messages and tools (strings and object keys). The template
  wraps each protected string of those values in U+FDD0 ... U+FDD1 where it interpolates them, after content parts are
  joined (a string split across parts is caught). `Protect::encode` tokenizes outside the marks with special tokens and
  each marked string as ordinary text, cut after its first character (`<` + `|im_end|>`), so no BPE piece can spell a
  special token. The unmarked prompt text (`Applied::prompt`, the generation prompt, the parser prefix, the grammar) is
  byte-identical to upstream; only the token ids of content holding protected strings differ. A conversation without
  such strings gives the same marks-free prompt and the same tokens as before.
- **Tests (CPU, GGUF metadata only).** `cargo test --release` in src/chat4.rs: every protected string (and a long
  injection payload) in 12 forms (plain, inside JSON, repeated, halves next to whole copies, nested `<...>`, client marks
  around or inside it, followed by a forged turn and tool call) placed in tool results (string, split at many byte
  positions across text parts, bare string parts), assistant content / reasoning (string and parts), history tool-call
  names / keys / values / JSON-string arguments and continuations: the protected prompt has exactly as many special
  tokens as the same conversation without the forged text, decodes to the upstream prompt text, and the unprotected
  tokenization does pick up the forged tokens (the test bites). Normal conversations: no marks, same text, generation
  prompt, grammar and tokens. Prompt cache: a growing agent conversation with hostile tool results and replies (thinking
  on and off) gives request token lists that are prefixes of the next request's (deterministic, so prefix reuse and the
  `<|im_start|>` anchors still work: content never yields an `<|im_start|>` id). `tools/check_q4_chat.py` (whose
  `chat4` prompt tokens now go through the protection; `--no-protect` turns it off) still matches the oracle on all
  template, mask and parse cases.
- **Not covered.** User and system messages and the tool definitions are trusted client text, as in the Qwen3.6 path and
  the reference: special-token strings there stay special tokens. Template markers that are not special tokens
  (`<function=...>`, `<parameter=...>`, `</parameter>`, `</function>`, `<tools>`) are ordinary text in the template
  itself too, so they cannot be told apart at token level; a hostile tool result can still quote them (the model sees
  them inside a real `tool` turn, never as a real `<tool_call>` token). The grammar prefill of a continuation and the
  raw `/completion` prompt are not protected (the client writes the whole prompt there), and `/apply-template` renders
  the Qwen3.6 template. There is no kill switch. Not yet checked on the GPU server: a request with a hostile tool
  result through `xtx serve` (prompt token count, `/slots`, cache hits).

## 24. F1: fewer launches per decode step and per MTP verify round (fused Qwen4 MoE launches)

Question: where do the ~681 launches of a plain step (6.65 ms; 1.8 ms of launch boundaries at 2.68 us in a hipGraph)
go, and which fusion is worth it on gfx1100 (no TMA / mbarrier / PDL: plain fusion, or a persistent kernel with an
atomic-flag grid barrier only if the profile proves it pays). Source: the B1 window profile (the 2026-12-06 21:02 window of tools/b1_window.sh,
`decode step B` = 661 launches + step A 16, depth 2048, stamp profiler: every attributed time includes one 3.08 us
boundary), the launch sequence of `Q4::layer` (src/q4model.rs) and `moe_v` (src/q4spec.rs).

**Plain step by kernel family** (us = attributed, sum of site means; saving = estimate, lower bound = launches x 2.68 us):

| family | launches | us | % of step | candidate fusion | launches saved | est. saving us | risk |
|---|---|---|---|---|---|---|---|
| GDN qkvz Q6_K / out Q8_0 / recurrence | 29 + 29 + 29 | 822 / 505 / 304 | 12.5 / 7.7 / 4.6 | recurrence + out projection (basalt mid_chain): needs a grid-wide barrier | 29 | 0-80 (barrier ~ boundary) | high, low gain |
| hc mixers: hc_pre / hc_down / up_mix | 80 + 79 + 79 | 313 / 469 / 563 | 4.8 / 7.1 / 8.6 | hc_pre into the previous GEMV, hc_down + up_mix: ticket / barrier, sum-of-squares order must stay | 79-158 | 100-300 | high |
| router (`q4_router`, 9.7 us mean vs 2.3 us of bytes) | 39 | 378 | 5.8 | H1's worktree | - | - | - |
| MoE routed gate/up (IQ3_XXS / IQ4_XS / IQ3_S) | 39 | 523 | 8.0 | with shared gate/up + swiglu (this section) | 39 + 39 | see below | low |
| MoE shared gate/up (Q8_0) | 39 | 237 | 3.6 | same | | | |
| MoE swiglu (moe_act) | 39 | 127 | 1.9 | same | | | |
| MoE routed down (IQ3_S / Q4_K / IQ4_XS) | 39 | 357 | 5.4 | with shared down (this section) | 39 | see below | low |
| MoE shared down (Q8_0, K = 512) | 39 | 179 | 2.7 | same | | | |
| attention GEMVs qkv / out | 10 + 10 | 268 / 184 | 4.1 / 2.8 | qkv + idx_proj in one launch | 10 | 27 | low, small |
| attention prep / fdx / merge | 30 | 54 / 236 / 56 | 5.3 | merge into fdx: ticket | 10 | 27-56 | medium, small |
| QSA idx_proj / prep / score / select / gather | 50 | 71 / 59 / 61 / 121 / 117 | 6.5 | prep + score; select + gather | 20 | 54 | medium, small |
| LM head + hc head + argmax + copy | ~7 | ~500 | 7.6 | argmax + copy in one | 1 | 3 | low, tiny |
| PLE (layer 1), embed | ~6 | ~80 | 1.2 | - | - | - | - |

Order by saved us per step and risk: (1) fused MoE launches, 117 launches, 0.31 ms lower bound (4.7 % of 6.65 ms), up to
0.54 ms if the shared-expert time hides completely (the shared GEMVs are 0.9-1.1 MB each, 4.6-6.1 us measured for
1.2 us of bytes: mostly boundary, ramp and tail); the same 3 launches per layer pass go away in the MTP verify (120 of
719 launches, 1.4 % of a 9.2 ms MTP2 round at the lower bound, 3 % at the upper); (2) hc chain (hc_pre -> hc_down -> up_mix,
237 launches): the largest pool but each step needs the complete previous output, so it needs a ticket or barrier whose
serial tail cancels about half of the boundary, and the fused mixer's sums of squares must keep their order for the
bit-identical verify (not done); (3) QSA / attention small fusions: < 1 % each. A persistent-kernel / grid-barrier
variant of the GDN middle was not built: a barrier costs about as much as the boundary it replaces on this GPU, and the
profile shows no latency gap that the barrier would hide (the three GDN kernels are bandwidth-ish, 426-786 GB/s).

**Implemented: `XTX_Q4_MOEFUSE=1` (default off, same binary A/B).** Qwen3.6 already ran the routed + shared-expert GEMV
as one launch (gemvfu / gemvfd, Opt 1; with the swiglu in the epilogue, gemvfa, Opt 9). Qwen4 never took it: its shared
expert is Q8_0, whose stand-alone configs are (32, 4, 2) for gate/up (K = 2048) and (16, 2, 1) for the down (K = 512),
and there were no kernels for these pairs; the routed part uses NW = 4, the fused kernels need one NW. Now:
- kernels/gemv.hip: `gemvfa{u,d}` (gate/up + swiglu ticket epilogue) for IQ3_XXS / IQ4_XS / IQ3_S routed gate/up with the
  Q8_0 shared gate/up, `gemvfu` / `gemvfd` for IQ3_S (t8) / Q4_K (t4) / IQ4_XS routed down with the Q8_0 shared down; 54
  kernels, all instantiations of the existing `gemv_fused_impl`, `gemv_fused_dd_impl`, `gemv_fused_act_impl`;
- src/qk.rs: `fused_cfg_b`: with the toggle on, a Q8_0 shared part whose NW differs from the routed part's runs with the
  routed NW (same TPR / UNR, so every row is computed by the same code: the row to workgroup mapping changes, the
  per-row arithmetic does not); the fusable test is gated by `moefuse()` for Q8_0 shared experts. Everything else (Qwen3.6,
  the MTP block with its Q4_K shared expert, the fallbacks) is unchanged; a missing kernel falls back to the separate
  launches as before.
- Per layer pass: gate/up + shared gate/up + swiglu 3 launches -> 1; down + shared down 2 -> 1. Plain step 681 -> 564
  launches (-117), MTP2 verify 719 -> 599 (-120). Applies to the decode step and the verify (B = 1..5, dedup variants); MTP draft
  steps keep theirs (Q4_K shared expert). Launch counts are derived from the profile, not yet measured with the toggle.
- Bounds (static check before any run): the new kernels are template instantiations of existing bodies; grid y =
  nslots + ceil(gb / ga) with ga = rows / rows_per_wg(routed), gb = rows / rows_per_wg(shared) (gate/up: 128 + 2 x 128 rows
  of 4 -> y = nslots + 2; down IQ3_S 128 -> +2, Q4_K 64 -> +4, IQ4_XS 256 -> +1); the shared part indexes
  bx = (y - nslots) x gridDim.x + x and returns when bx x rows_per_wg >= nrows; the act counters are cnt[c x 16 + group]
  with c <= 8 nb <= 40 (decode: AMX_CNT_ACT region 41 x 16 words, verify: AMXV = (8 BMAX + 1) x 16 words, both zeroed at
  allocation and left zero by the kernel).
- Exactness argument: per row the kernels execute `gemv_q8_core` / `gemvb_core` with the template arguments of the
  stand-alone kernels (T, TPR, UNR); the swiglu epilogue is the code of `moe_act`. Tests (below) compare every output word.

Tests and window: `xtx moe-bench <gguf> --layers 3,24 --act --moefuse --no-ident` (B = 1..5, 16 rounds each, all words,
~0.8 GiB: layers 3 / 24 / 33 cover every type pair), `tools/f1_window.sh` (kident, forced drafts + generate identity on
the 21 prompts of tools/m4_prompts + tools/q6_prompts and the QSA boundary prompts, tg A/B at 2k / 32k, profiles).

Status at commit: built (kernels compile, 54 new symbols present); not yet run on the GPU (busy with another window when
written). Results go here after tools/f1_window.sh.

## 25. N-gram (prompt lookup) drafting gated against MTP (idea N1)

Probe 2 (section 20) measured, on recorded agent traffic, how often the continuation of the longest earlier match of the last
k = 4..2 context tokens equals the next tokens. With the post-B1 costs (extra verify row 0.61 ms, MTP2 round 8.9 ms, plain
step 6.65 ms) a gated hybrid (n-gram verify when the expected tokens per ms beat MTP2, else the MTP round) gained +16-25 % over
MTP2 at D = 4 on tool-call turns and about +3-8 % on text turns (optimistic: the recorded replies come from another model).

Implementation (default OFF; `XTX_Q4_NGRAM=1` or `--ngram` on `generate` / `serve`):

- `src/ngdraft.rs` (CPU only, unit tested): a hash index per k = 4, 3, 2 of the most recent earlier occurrence of every k-gram of
  the committed context (prompt + generated tokens + the pending token), maintained incrementally; a lookup tries k = 4, then 3,
  then 2 and proposes up to D = 4 following tokens (clipped to the context). Anything but an append (new request, other prompt
  after a cache hit) rebuilds the index; a replaced pending token (grammar fix-up) is harmless (the index only holds grams that
  end before the last token).
- Gate: use the proposal of length l when (EMA + 1) / (plain + row * l) > tokens_per_MTP_round / mtp_round, with EMA = 0.3 average
  of the accepted length of the recent proposals (scored after the fact, also when MTP drafted; the tokens known after the
  pending one are the emitted drafts plus the next pending token) and tokens_per_MTP_round an EMA (0.1) of the MTP rounds.
  Costs: `XTX_Q4_NGRAM_COST=plain,row,mtp_round` (ms; default 6.65,0.61,8.9); `XTX_Q4_NGRAM_D` (4), `XTX_Q4_NGRAM_K` (4);
  `XTX_Q4_NGRAM_GATE=always` uses every proposal and `XTX_Q4_NGRAM_KMIN=1` backs off to single tokens; with the gate off a missing match proposes a pseudo-random slice of the context (rejected drafts of every length: rollback stress).
- `Spec::round` (src/q4spec.rs) asks the drafter first; a chosen proposal takes the existing forced-draft path of the same round
  function: the proposal is written to vt[1..], the PLE rows of [pending] + drafts are gathered on the host from that token list
  (as for MTP drafts, after the copy of vt), then the same batched verify, `spec_accept`, MTP ingest of the B rows, `gdn_replay`
  (partial accepts) and `q4_spec_finish` run. The verify of B = 1 + nd rows is bit-identical to nd + 1 decode steps whatever the
  drafts are, so the output cannot depend on this feature; with sampling the verify rows are sampled with the per-(seed, position)
  RNG and a draft is accepted iff it equals the sampled token (unchanged rule, unchanged distribution, seeded output identical
  on / off). The MTP state stays consistent: the MTP block's K / V and indexer keys of every verified token are written by the
  ingest of the round from (pend, trunk residual), independent of where the drafts came from; the MTP drafts of the next round
  start from the new pend / dpos. The adaptive MTP draft-count policy is not fed by n-gram rounds. Grammar fix-ups
  (`spec_fixup`) work on n-gram rounds unchanged (the round reports its draft count).
- Counters: `generate` prints `n-gram: X of Y rounds ...` with the accepted-length histogram; `serve --log-requests` adds the same
  to the request line and `/health` has `ngram` (cumulative rounds and tokens of n-gram / MTP rounds).
- Window: `tools/n1_window.sh` (identity of the 21 prompts with XTX_CHECK=1 gated and gate-off, serve identity of greedy / seeded
  sampling / penalties / forced grammar with tools/n1_serve_ident.py, alternating-process speed of the 21 prompts and of the
  private replay), `tools/n1_summary.py`.

## 26. Per-kernel roofline: where are we farthest from the hardware limit (R1)

(Numbered 25 here because the F1 branch has a section 24; renumber on merge if needed.)

Tools: `tools/roofline_kernels.py` (report from any stamp-profiler JSON), `tools/r1_window.sh` + `tools/r1_summary.py`
(the window that adds the missing microbenchmarks), annotations of the MTP verify in `src/q4spec.rs`.

**The tool.** For every op family of a step (role x layer type x phase, aggregated over layers; `--kernels` also per
kernel) it prints: launches per step / round, measured us (p50 and mean of the stamp-attributed time, which contains one
launch boundary), annotated MB and GFLOP, the theoretical minimum `max(bytes / read ceiling, FLOPs / WMMA peak,
launches x 2.7 us)` (ceilings from the profile's own prof-calib: 918 GB/s, 115.1 TFLOP/s), achieved GB/s and % of the
ceiling, % of the WMMA peak, the gap (measured - minimum), `gap-b` (the gap after also charging one launch boundary per
launch: what is left if the launch structure is kept), the gap as % of the step, and a class (bandwidth-bound /
compute-bound at >= 75 % of that ceiling; latency/launch-bound; tail/occupancy-suspect = below the ceiling with fewer
than 2 workgroups per CU or a ragged last wave; "below ceiling" otherwise; unannotated). Tables are sorted by gap;
a group table (hc mixers, MoE, attention + indexer, GDN, head, drafter, PLE) comes first.
`python3 tools/roofline_kernels.py --window OUTDIR` (b1 / probe / r1 windows: `prof_p1_*.json` + `prof_p8.json`).

Data caveats (facts about the existing profiles): the batched verify GEMVs (attn_qkv / attn_out / gdn_* / hc_* /
router / lm_head) carried no bytes / FLOPs, so the tool takes them from the same layer + role of the plain decode step of
the same file (weights are read once per batch; marked `*`), and for prefill the hc mixer kernels use the unique-traffic
estimates of section 21 (marked `~`). `src/q4spec.rs` now annotates them (only evaluated when profiling, the engine's
default path is unchanged), plus the GDN op's state bytes. The first-pass numbers below use the borrowed values. Rows
without any bytes only have the launch floor as minimum, so their gap is a lower bound. This also corrects the
"MTP2 at 16-18 % of its bound" of the first roofline summary: with the verify GEMV bytes included (3687 MB per
2.51-token round, an estimate) the 252 tok/s at depth 2k is ~40 % of the 625 tok/s bound; plain decode is 146 of
320 tok/s (46 %, 2862 MB per step, fact).

**First pass (existing data: b1 window, new variant; depth 2k unless noted; attributed ms).** Plain step 6.70 ms vs
3.12 ms of annotated bytes at the ceiling (sum of per-op minima 3.68 ms; wall 6.85 ms). MTP2 round (B = 3) 9.24 ms
attributed vs 4.02 ms of bytes (wall 3.917 ms/token x 2.51 = 9.83 ms: ~0.6 ms per round is outside any kernel).
Prefill ub 2048: 374 ms vs 147 ms of per-op minima. The head GEMV is at the ceiling (417 MB, 470 us = 887 GB/s; verify
B = 3: 492 us), so the weight-streaming giants are fine; the gap is spread over many small ops (no op above 6 % of a
step):

| # | where | measured vs minimum | gap (share of step) | class | hypothesis (estimate) | measurement that settles it |
|---|---|---|---|---|---|---|
| 1 | MoE routed + shared GEMV (gate/up, down), 200 launches | round: 2367 us vs 1247 (54 % / 50 % of 918 GB/s at 6.1 / 5.1 MB per launch); plain: 1331 vs 628 (52 % / 40 %) | 1120 us (12.1 %) round; 703 us (10.5 %) plain | bandwidth, below ceiling | per-launch size is 2-9 MB: ramp-up + tail of a 2-6 MB stream, the separate shared-expert launch (243 us per step), p50 vs mean skew at B = 1 verify (moe_down mean 798 vs p50 553) | `r1_window.sh mb`: bench-gemv moe_*_e8/e16/e32 vs the bench-read size ladder at the same MiB: equal -> size effect only (fusing, F1, is the lever), below -> kernel MLP (G1) |
| 2 | hc mixers decode / verify (q4_up_mix, q4_hc_down, q4_hc_pre), 244 launches | round: 1508 us vs 658 | 850 us (9.2 %) round; 710 us (10.6 %) plain | latency/launch + tail | 2.2 MB per kernel on 64 / 65 workgroups (96 CUs): one under-filled wave, 31 % / 38 % of the ceiling; hc_pre has no bytes (4.3 us each x 82) | bench-read 2 MiB at 64 vs 96 / 192 WGs (ladder row) = ceiling of such a kernel; then a 2-wave split of q4_up_mix / q4_hc_down |
| 3 | GDN: gdn_bw_q4 scan + qkvz + out, 120 launches (decode and verify) | round: 1977 us vs ~1047 | 930 us (10.1 %) round; 574 us (8.6 %) plain | tail/occupancy + below ceiling | scan runs 32 workgroups x 1024 threads (one per head, 64 CUs idle): 11.5 us decode, 14.8 us B = 3 for 4.5 MB (46 % of ceiling); qkvz at 68-80 %, gdn_out (8.9 MB, grid 512, t16 w2) at 53 % | bench-gemv gdn_qkvz / gdn_out B = 1, 3 vs ladder; scan: split the head dimension over 2 WGs (needs an exactness check) |
| 4 | router (q4_router, 2.1 MB F32, 65 workgroups), 40 launches | round 440 us vs 108 (21 % of ceiling) | 332 us (3.6 %) round; 281 us (4.2 %) plain | latency + tail | 257 rows / 4 per WG = 65 WGs, a single wave over 96 CUs, 8-11 us for a 2.3 us stream | bench-gemv router vs ladder 2 MiB; 2 rows per WG test |
| 5 | QSA index chain (kv_gather, idx_select, idx_score), 30 launches | round: 345 us at 2k -> 630 us at 32k -> 917 us at 128k (vs ~80 floor) | 3.7 % -> 6.5 % -> 9.1 % of the round | latency, depth-scaling | idx_select is one workgroup per token (12 us at 2k, 31 us at 128k plain), idx_score reads the whole pool (annotated only 0.2 MB), kv_gather 12-35 us | annotate idx_score bytes (pool keys x B); microbench select at pool 512 / 8k / 32k; parallel top-k |
| 6 | decode / verify attention (fdx_hh B = 1, fdxs_hh B = 3), 10 layers | 235 us vs 46 (19 %); B = 3: 259 vs 137 (53 %) | 190 us (2.8 %) plain; 122 us (1.3 %) round | tail/occupancy | grid [1,2,9] = 18 WGs (54 at B = 3) on 96 CUs even though QSA keeps the key set at ~2k | `r1_window.sh mb` fattn-bench --dec 1 / 3 KV GB/s; raise nsplit |
| 7 | round tail, single-block kernels + out-of-kernel time | q4_argmax_rows 58 us (grid = B WGs over 248k logits; plain argmax_mb 6.7 us), gdn_replay 61, q4_posv 14, spec_finish 12, mtp_in 14.5 ; wall - attributed ~0.6 ms | ~230 us (2.5 %) + ~600 us (6 %) | latency | one WG per row scans the vocabulary; ~30 us gap between graphs (b2b p50 30 us) | reuse argmax_mb's multi-block form for B rows; cost of the graph boundary: spec-check --bench eager vs graph |
| 8 | prefill attention (fattn_qsa), 10 layers x ub 2048 | d2k: 46.4 ms at 19 % of the WMMA peak (1031 GFLOP) vs 9.0; d32k: 153 ms at 64 % | 37.4 ms (10.0 %) at 2k; 54.6 ms (10.5 %) at 32k | compute, below peak | at 2k grid [256,2] with causal skew: half the tiles idle / short rows; at 32k nearly efficient | fattn-bench --t 2048 --depth 0 / 2048 / 32768 TFLOP/s (`mb`) |
| 9 | prefill MoE grouped GEMMs (gemm_iq3_xxs / iq3_s / iq4_xs / q4_k, 80 launches) | 87.7 ms vs 35.8 (42 % / 39 % of the peak; bytes 12.3 GB only 15 % of the ceiling) | 51.9 ms (13.9 %) | compute, below peak | ~64 rows per expert on average (2048 x 8 / 256): BM 64 tiles ragged, dequant (IQ3) ALU competes with WMMA | gemm-bench grouped, m = 2048 / 4096 / 8192: TFLOP/s rising with m = raggedness; dense Q8 baseline at the same M |
| 10 | prefill GDN: gdn_scan_b + gdn_pre_b (+ qkvz at 62 %, out at 60 %) | scan 28.8 ms (960 us per layer, grid [32,4]) + pre 7.9 ms vs ~0.2 | 36.5 ms (9.8 %) (+ 22.7 ms for the two GEMMs) | latency / unannotated | the scan is a serial recurrence over 2048 tokens on 128 WGs; annotation counts only the 4.3 MB state | per-token FLOP model of the scan and a chunked-scan estimate; ncu-less: vary ub 512 / 1024 / 2048 and read the scan us |

Not in the table (smaller): prefill hc_down on 96 WGs at 31 % of the peak (13.2 ms, 3.5 %), gemmf_f32 router at 7 %
(9.7 ms, 2.6 %), swiglu (7.9 ms, 2.1 %), idx_score at 32k (39.9 ms, 7.6 %, no bytes annotation: it is the second
largest unannotated prefill row), hc mixer mode-9 combine near its unique-byte floor (section 21).
Depth effects (facts): decode / round time grows only 7 % from 2k to 128k (6.70 -> 7.05 ms plain, 9.24 -> 10.04 ms
round) and the growth is the QSA chain (row 5) plus attention.

**What remains to measure (`tools/r1_window.sh`).** (a) the calibrated per-size / per-grid streaming ceiling of a small
kernel (bench-read ladder 1..64 MiB x 64..3072 WGs), the number that turns every "% of 918 GB/s" above into "% of what a
kernel of this size can reach"; (b) the real GEMV shapes (B = 1 and 3, 8 / 16 / 32 experts) against that ceiling;
(c) the prefill GEMM shapes and attention kernels in isolation; (d) a fresh probe-1 and prefill profile whose verify
ops carry their own bytes (no borrowing) and the GDN state bytes. Whole GPU, other users stopped:
`tools/r1_window.sh` (default steps `build calib mb prof pp summary`; `CAP_MIN` 60 min, `REPS` 2 alternating reps;
`WINDOW_TEST=1` is the plumbing test within 1.2 GiB; `SKIP_BUILD=1`). Only existing commands run (prof-calib,
bench-read, bench-gemv, gemm-bench, fattn-bench, decode-bench --profile): no new GPU code, so no new address arithmetic
to bound-check; bench-gemv refuses working sets over 1.2 GB.

### Defaults after the combined window (F1 + N1)

A window with the merged build ran the 21 prompts and the full replay with both options on and off. Greedy output was identical on all 21 prompts
(forced drafts with B = 3 and B = 5, plain MTP2, gated n-gram, and n-gram on nearly every round), and 98 of 98 replay responses were identical
(tool-call ids ignored). The replay decode rate went from 205.8 to 228.2 tok/s (x1.109, 3 runs each side); the prompt rate and the quality
metrics did not change. On the 21 short prompts there is no gain (x1.000), because 128 tokens hold little repetition.
`XTX_Q4_MOEFUSE` and `XTX_Q4_NGRAM` are therefore on by default. Set either one to `0` to get the previous path.

## 27. Step-level options measured after R1 and rejected

After the roofline report (section 26) six options for the decode step and the MTP round were built or simulated and
measured. Each of the built ones was bit-identical to the old path (21 prompts, plain / MTP2 / MTP4, `XTX_CHECK=1`).
None is in the tree.

| Option | What it did | Result |
| --- | --- | --- |
| G1 | GEMV with more bytes in flight per lane | 0 % to -17 % |
| BR1 | two independent small kernels on two hipGraph branches (fork / join with events) | gain -3.1 .. +2.2 us per pair, mean about 0; the event nodes cost what the overlap saves |
| PLE cold cache | table pages resident 0.7 % vs 56 % (weights shard evicted, table read) | replay TG 228.1 / 235.4 cold vs 231.2 / 235.7 warm: <= 1 %, inside the noise |
| P1 | `hc_pre` folded into `hc_down` and `up_mix`: every `hc_down` workgroup recomputes the combine, q8 and sums of squares of the 8192 residual elements | MTP2 -16 %, plain -19 % (about 15 us per mixer against 4 us saved) |
| P2 | multi-workgroup greedy argmax of the verify rows | round -7.5 us of 8851 us (0.08 %) |
| P3 | GDN scan: the 128 state rows of a head split over 2 or 4 workgroups, o rows exchanged with a ticket | MTP2 -0.24 % / +0.04 %, plain -0.43 % / -0.68 % |

Reading: a fusion that needs a barrier between its parts pays the barrier back in recomputation. The scan of one head is
a chain of latencies (conv, norms, delta rule), so more workgroups do not shorten it. What is left on the step is below
1 % for each item.

## 28. Decode-step fusion: q4_mixer, router phase, selection attention

All items are bit-identical to the old path (generated-token hash equal on the 21 prompts, plain and MTP2, `XTX_CHECK=1`;
a synthetic harness compares the mixer with the three old kernels and the router).

| Item | What it does | Result (MTP2, n = 128) | Switch |
| --- | --- | --- | --- |
| `q4_hc_pre_down` | `hc_pre` and `hc_down` in one launch, one grid barrier | small gain | `XTX_Q4_HCFUSE=1` |
| `q4_mixer` | combine, down GEMV and up-mix in one launch, two bounded grid barriers | +4 % | `XTX_Q4_HCFUSE=2` |
| router phase | the F32 router and the routing run as phase 4 of the FFN mixer | +1 % | `XTX_Q4_HCFUSE=3` (default) |
| `fdxs_sel_hh` | verify attention reads the layer K/V through the selection lists; no gather launch | +4 % at 32k and more | `XTX_Q4_SELATT=0` restores the gather |

Grid barrier: one counter pair per token, all threads fence, thread 0 spins with a bounded count and `s_sleep(1)`; on
timeout it sets error bit 0x100 and continues (no hang). A barrier replaces a launch and saves about 2 us.
One bug was found by the harness: a missing `__syncthreads()` between the wave quantisation and the up-mix loop.

Speed now: about 338-340 tok/s at 2k, 285-296 at 32k, about 340 at 127k (plain 166-170).

Tried after this and rejected (the mixer micro-benchmark, B = 1 / B = 3, baseline 17.4 / 21.0 us):

| Option | Result |
| --- | --- |
| weights of phases 2-4 loaded into registers before the barriers | 22.5 / 37.8 us with scratch spill; 16.9 / 30.8 us after unrolling (241 VGPRs, occupancy 5): slower at B = 3 |
| L2 prefetch of the later weights at kernel start | 20.3 / 25.7 us |
| L2 prefetch after the barrier arrival | 18.9 / 24.3 us |
| barrier spin without `s_sleep` | 17.4 / 21.0 us: no change |

Remaining candidates (each about 1-2 %): GDN scan over more workgroups (P3 in section 27 found no gain), `idx_select`
radix fusion with the index chain, FFN gate/up/down fusion into the mixer pattern, adaptive draft depth.

### Prefill MoE GEMM: ablation before an int8 WMMA path (rejected)

An int8 WMMA grouped GEMM was estimated at +7-10 % prefill. An ablation of `gemm_impl` (grouped MoE, `gemm-bench`, BM 64,
2048 tokens x 8 experts, 256 experts) bounds it. Baseline: gate (IQ2_S) 0.725 ms, down (IQ3_S) 0.732 ms.

| Variant | gate | down |
| --- | --- | --- |
| no dequant (weights read, no conversion) | 0.598 ms (-17 %) | 0.800 ms (+9 %) |
| no WMMA (dequant and loads kept) | 0.508 ms (-30 %) | 0.694 ms (-5 %) |

A free dequant would give at most 17 % of the MoE GEMM on the gate and nothing on the down; the MoE GEMMs are 23 % of
the prefill, so the bound is about 4 % and a real int8 kernel (which adds a per-group scale on the accumulators) would
keep 1-2 %. The kernel is limited by ragged tiles (about 43 rows of 64) and the load / barrier chain, not by the dequant.
Not built; no change in the tree.

### Decode-step options closed without a build (analytic bound or earlier data)

- FFN gate/up/down fusion into the mixer: the MoE is already two launches; at most 2 boundaries x 40 layers x 2 us (1.9 %),
  barrier cost takes most of it.
- `idx_select` with 3 radix passes (11/11/10 bits): identical output, but +0.5 us at 4097 pools and -3 us only above 32k
  pools (0.3 % of the round).
- Host turnaround of the PLE split: the host spin flag measured 0.
- Draft-confidence depth: the history policy of section 12 loses 3-6 % against nd = 2.

## 29. Review pass: mixer routing, beta/alpha in the GDN launch, Infinity Cache prefetch

All three changes are bit-identical to the old path (micro-harnesses compare every output, state and side buffer; the
21-prompt / replay identity check is still to run). Each has a switch that restores the old path.

| Item | What it does | Micro-benchmark | Switch |
| --- | --- | --- | --- |
| `q4_mixer_v` | phase 3 with 8 lanes per up row (the former lanes 8..15 only added exact zeros); routing ranks from 64 per-wave candidates (wave rank by `v_readlane`, then 64 LDS keys instead of 256) | FFN mixer with router: B = 1 17.35 -> 16.33 us, B = 3 21.1 -> 18.4 us | `XTX_Q4_MIXV=0` |
| `gdn_bw_q4_abv` | the verify's ssm_beta_alpha GEMV inside the GDN launch (as `gdn_bw_q4_ab` does for decode) | B = 3: 17.2 -> 13.3 us per GDN layer | `XTX_Q4_ABFUSE=0` |
| GDN prefetch | N extra workgroups of the GDN launch read the layer's `ssm_out` weights (8.9 MB) while the 32 head workgroups scan, so the gdn_out GEMV reads them from the Infinity Cache (bench-gemv ssm_out B = 3: cold 13.3 us, hot 6.6 us) | GDN + gdn_out: B = 1 26.0 -> 23.2 us, B = 3 28.9 -> 24.2 us | `XTX_Q4_GDNPF=0` (default 96) |

Mixer phase ablation (B = 1 / B = 3, back-to-back launches): combine + barrier 4.7 / 4.7 us, down 2.5 / 3.5, up-mix 3.9 /
3.9, barrier 0.6 / 0.9, router GEMV 2.8 / 2.9, routing by the last workgroup 2.2 / 4.2 (rank loop alone 1.6 / 3.3).

Measured and rejected:

| Option | Result |
| --- | --- |
| phase-2 weights in registers before the first barrier (136 VGPRs, all workgroups resident) | 17.64 / 21.20 us vs 17.32 / 21.08: no gain |
| router weights in registers from kernel start | 233 VGPRs, 6 waves per SIMD: 17.8 / 26.5 us. At B = 3 the 192 workgroups no longer fit (the grid needs <= 192 VGPRs for B = 3); the per-token barriers then serialise the tokens. This is also why the register prefetch of section 28 was slow at B = 3. |
| router loads split over both half-waves (lane swap) | 16.61 / 19.01 vs 16.33 / 18.42 us |
| up-mix loads issued together (16 lanes, unrolled) | 17.67 / 21.19 us: slower |
| routing second stage with `v_readlane` instead of LDS | 16.77 / 19.05 us: slower |
| extra workgroups in the mixer prefetch the next qkvz (Q6_K, 20.6 MB, whole / half / quarter) | mixer + qkvz 40.7-42.6 us -> 43.3-108 us: the launch waits for the prefetch, which competes for DRAM with the mixer |
| Q6_K verify configuration | bench-gemv attn_qkv_gate B = 3: the default (32 lanes, 4 waves) is already the fastest (27.8 us; B = 1 26.2 us) |

Notes: at 136 VGPRs (10 waves per SIMD) the mixer fits 240 workgroups, so B = 4 / 5 (MTP depth 3 / 4) verify mixers run
partly serialised. A larger prefill ubatch helps the grouped MoE GEMMs (gemm-bench BM 128, per 2048 tokens: gate 0.643 ->
0.549 ms, down 0.723 -> 0.671 ms at ub 4096), a configuration choice (VRAM), not a code change.

## 30. Second review pass: attention prefetch, MTP depth gating, ub 4096, chunked GDN scan

| Item | Result | Verdict |
| --- | --- | --- |
| attn_output prefetch: extra workgroups of the decode / verify attention launch (`fdx_hh`, `fdxs_hh`, `fdxs_sel_hh`) read the layer's `attn_output` weights (8.9 MB) into the Infinity Cache | bench-gemv attn_output: B = 1 cold 12.85 / hot 5.48 us, B = 3 13.23 / 6.37 us. Attention + attn_out: T = 1 26.68 -> 23.65 us, T = 3 29.91 -> 25.02 us (6 extra columns, 108 workgroups; 36 workgroups less gain, 162 at T = 3 slower). Outputs identical. | kept, `XTX_Q4_ATTPF=0` restores the old path (default 96) |
| MTP depth gate: skip draft 2 when the drafter's top-1 margin after draft 1 is low | Bound from the aggregate rates (P(draft 1) 0.97, P(drafts 1 and 2) 0.55, about 0.75 ms per draft): a gate on the verify size only pays when P(draft 2 \| draft 1) < 14 %, oracle at most 2.3 %; a gate before draft 2 needs one more host sync and pays below 26 %, oracle about 4 % before the sync cost. A real margin signal gives about 1 %. | not built; first collect a margin histogram x accept counts |
| `-ub 4096` | gemm-bench per 2048 rows (BM 128): MoE gate 0.643 -> 0.549, down 0.723 -> 0.671, up 0.629 -> 0.525, ssm_out 0.514 -> 0.416 ms; dense attn_qkv_gate 1.413 -> 1.451, attn_q 0.829 -> 0.867 ms (slower). Prefill buffers 663 -> 1326 MiB. | configuration only; expected prompt rate about +2-4 % at short prompts |
| chunked (WY) GDN prefill scan | f32 chunked form (C = 64) vs an f64 reference: max error 2.0e-8 (gdn_scan_b 9.9e-9) for outputs of rms 6.8e-3; f16 matrix inputs give 4e-5 (bf16 1.4e-3). First f32 implementation (no WMMA): 5.8 ms vs 0.93 ms per layer at 2048 tokens. The chunk form has the same FLOPs as the token scan (d = 128 >= C); a gain needs WMMA tiles and one workgroup per head to cut the 4x reads of W / q / k; model: 0.35-0.55 ms per layer, 4-6 % of prefill at best. | not built: gain at the threshold for a large rewrite |

## 31. Third pass (optimisation audit): decode attention, indexer, router, PLE, prefill attention

Commit range 09f34f2..HEAD. Every default-on change gives the same tokens as before: the 21-prompt check (`XTX_CHECK=1`, forced
5-token verify, n-gram always, real MTP2) has hash `e38e0c18`, 129 verify rows compared, 0 differing. The generated tokens of
`decode-bench` are equal at 4k, 35k and 130k (`9b8cab28`, `36906f09`, `b52fb716`). All A/B runs alternate the builds in
separate processes on the whole GPU.

### 31.1 Kept, default on (same arithmetic)

| Switch | Change | Measured |
| --- | --- | --- |
| `XTX_Q4_SELATT_DEC` | Decode attention and the MTP draft read the layer caches through the selection list | plain +2 %, MTP2 +0.1 to +0.8 % |
| `XTX_Q4_VSCORE`, `XTX_Q4_VSCORE_SPLIT` | Verify pool scores for all B tokens in one pass; one entry point for each B | MTP2 +0.3 to +1.1 %, about +0.1 % |
| `XTX_Q4_QSAFUSE` | `attn_prep` and `idx_prep` in one launch (decode, draft, verify) | +0.7 to +0.8 % |
| `XTX_Q4_INGEST_IDXB` | MTP ingest: indexer projection in one batched launch | about +0.1 % |
| `XTX_Q4_SEL2` | Top-k select with a 12-bit histogram for up to 8192 pools | -27.5 us for each MTP2 round at 32k |
| `XTX_Q4_SEL3` | Top-k select with 3 radix passes (11/11/10 bits) above 8192 pools | -1.4 us for each launch at 32768 pools, -7.8 us at 65535. No end-to-end change that we could measure |
| `XTX_Q4_ARGMAX_MB` | Argmax of a verify row with 64 workgroups | +0.8 % MTP2 |
| `XTX_Q4_ROUTER_BF16` | The router weights in the GGUF are exactly BF16 (all 526336 values). The engine reads them as BF16 | plain TG +0.7 to +0.8 % |
| `XTX_Q4_PLE_BATCH` | The PLE `ple_kv` projection of a verify batch in one batched launch | MTP2 +0.5 % at 4k and 35k. The +7 % that we saw at 130k was not a clean effect: plain decode moved +4 % too |
| (prefill) | The QSA prefill attention starts the workgroups from the last token tile; it loads the pool mask of 4096 keys at once and skips empty words | +0.3 % and +0.5 % at 130k |
| (prefill) | The QSA prefill attention skips the rescale when no row maximum changed, skips the tiles that no token of the pair keeps, and calls no `expf` when the maximum is unchanged | warm prefill +1.3 % at 35k, +1.8 % at 130k |
| `XTX_Q4_FATTN_PT` (default 1) | The QK loop of the hot pass runs with the key tile outside: `for tile { for c in 0..15 }`. Each accumulator still sums c = 0..15 in the same order. The old loop made the compiler copy the four accumulators after each conditional WMMA | see 31.2 |

### 31.2 Prefill attention: tile-outer QK loop (`XTX_Q4_FATTN_PT`)

An analysis of the emitted ISA (`hipcc --cuda-device-only -S`) showed that `fattn_qsa` used 256 VGPR with 227 spill
instructions (524 bytes of scratch) and about 2000 `v_mov`. The attention kernel is 12 % of the prefill at 2k, 31 % at 32k
and 37 % at 124k. Three variants of the hot pass (the tail pass is unchanged):

| `XTX_Q4_FATTN_PT` | Change | VGPR spills | Instructions |
| --- | --- | --- | --- |
| 0 | original | 227 | about 14900 |
| 1 (default) | tile-outer QK loop | 93 | about 11500 |
| 2 | full-row fragment loads (two `b128` loads, no `v_permlanex16`) | 223 | about 10700 |
| 3 | both | 66 | about 7000 |

Warm prefill (`decode-bench --pp-reps 3`, median of 3 alternating runs, tok/s). All generated hashes are equal.

| Prompt | 0 | 1 | 2 | 3 |
| --- | --- | --- | --- | --- |
| 4k | 5624 | 5754 (+2.3 %) | 5679 (+1.0 %) | 5734 (+2.0 %) |
| 35k | 4712 | 4956 (+5.2 %) | 4718 (+0.1 %) | 5018 (+6.5 %) |
| 130k | 4030 | 4420 (+9.7 %) | 4108 (+1.9 %) | 4319 (+7.2 %) |

Variant 1 is the default: it is the best at 130k, where the prefill costs most, and it is the smallest change. Time for a
cold prompt, base to variant 1: 4k 0.73 s to 0.71 s, 35k 7.4 s to 7.0 s, 130k 32.3 s to 29.4 s. Decode is not affected.
Hand-written assembly was judged not worth it: the dense GEMVs are at 90 to 96 % of the read ceiling and the compute-bound
GEMMs would gain less than 1.5 % of the prefill.

### 31.3 Opt-in, default off

- `XTX_Q4_WMMAF` (1 to 3): the router, `ple_kv` and `idx_proj` prefill projections on a bf16 WMMA GEMM (`gemmw_bf16`,
  `gemmw_f32`; the weights are exactly BF16, X is one or two bf16 terms). Warm prefill +3.0 to +3.5 % (variant 3) at 4k,
  35k and 130k. The numbers change a little and the teacher-forced quality metrics became slightly worse, so it stays off.
- `XTX_Q4_MIXV_VGPR=1`: the router phase of `q4_mixer_vs` streams its F32 weights (60 instead of 138 VGPR). No measurable
  gain at B <= 5.
- `-ctk q8_0` and `-ctv q8_0` or `q4_0` (K f16 or q8_0): the QSA kernels over quantised K and V caches. The default f16 is
  unchanged.
- `XTX_Q4_FATTN_PT=0`, `2`, `3`: see 31.2.

### 31.4 Rejected or closed

- A different n-gram cost model (replay TG -0.7 %), `XTX_Q4_IC=1` (mix -0.5 %), `ATTPF` and `GDNPF` at 144 instead of 96
  (replay TG -1.3 %; 96 stays).
- A chunked WY GDN scan on f16 WMMA and an LDS-staged K/V shared by the 4 attention waves: not done. The first changes the
  numbers; the second has a ceiling of about +4 % for a rewrite of the most delicate loop.

### 31.5 Whole pass, build 09f34f2 and build of this pass (2 alternating runs, same generated tokens)

| Prompt | Plain TG | MTP2 TG | Warm prefill |
| --- | --- | --- | --- |
| 4k | 175.8 to 181.5 | 277.9 to 286.6 | 5627 to 5661 |
| 35k | 171.6 to 178.3 | 367.4 to 382.4 | 4688 to 4725 |
| 130k | 164.7 to 172.4 | 249.1 to 260.7 | 3922 to 4015 |

The prefill column is from before 31.2. Agent replay (98 turns, temperature 0, n-gram on, 3 alternating servers): TG 264.7
to 272.4 tok/s (+2.9 %), PP 3279 to 3341 tok/s (+1.9 %), acceptance 0.613 in both, tool-call metrics identical.

## 32. ROCm 10.2.0 (build and runtime), compiler scheduling option

Move from ROCm 7.2.1 (AMD clang 22) to ROCm 10.2.0 (`rocm/dev-ubuntu-24.04:10.2.0-full`, AMD clang 24, `libamdhip64.so.7`).
The host binary has no link-time ROCm dependency; the kernels are rebuilt by the new compiler.

**Weight upload.** The 10.2.0 runtime tries to pin the pageable source of a `hipMemcpy` itself. For the memory-mapped model file
this fails (`DmaBlitManager::getBuffer failed to pin a resource`) once the pinnable memory (the GTT limit, 7.8 GB on the test
machine) is used up, and the load never ends. Raising `memlock` or `HSA_ENABLE_SDMA=0` do not help. Fix (`src/hip.rs`, `h2d_ptr`):
host-to-device copies of more than 4 KiB go through a 16 MiB host-pinned staging buffer (`XTX_STAGED_UPLOAD=0` turns it off).
The loader needs `LD_LIBRARY_PATH=/opt/rocm/lib` in the 10.2.0 image (`run.sh`, `Dockerfile`).

**Numerics.** The 10.2.0 compiler changes the arithmetic of some kernels a little. Inside one build everything stays exact
(verify rows equal decode rows, MTP and n-gram equal plain greedy: 21 prompts, hash `328a4b74`, 2709 rows compared, 0 differing).
Against the 7.2.1 build the generated tokens differ: hash `328a4b74` instead of `e38e0c18` (21 prompts), `a31c6404` instead of
`9b8cab28` at 4k; at 35k and 130k they are equal (`36906f09`, `b52fb716`). New references for the gate: 21 prompts `328a4b74`,
decode-bench at 4k `a31c6404`.
Quality against the 7.2.1 build (teacher-forced logits of the last 256 positions): KL 0.0052 at 16k and 0.0054 at 60k (the
prefill-versus-decode noise floor is 0.0104), top-1 agreement 98.4 % and 94.9 %, NLL -0.0026 (not worse). Agent replay (98 turns,
2 runs each): each build repeats itself token for token, the two builds differ in 51 turns; calls made 89 to 88 of 92 (one turn
answers with text), exact arguments 11 of 41 in both, name match equal, argument similarity 0.325 to 0.333.

**Speed (same host binary, alternating runs, median of 3).** Plain decode equal. MTP2 -1 to -2 % at 4k and 35k (replay TG
271 to 266 tok/s, draft acceptance 0.613 to 0.581 because the text is different). Warm prefill +0.6 % at 4k, +2.5 % at 35k.

**Scheduler option for the prefill kernels.** `-mllvm -amdgpu-use-amdgpu-trackers` (only `prefill.hip`; `build.sh`, `Dockerfile`).
`rocprofv3` at 35k: `fattn_qsa_pt` 4656 ms to 3561 ms (-23.5 %; with 7.2.1 it was 4482 ms), the GEMM and GDN kernels do not change.
Warm prefill on 10.2.0: +0.8 % at 4k, +2.9 % at 35k, +3.3 % at 130k; tokens identical. `-amdgpu-sched-strategy=iterative-minreg`:
-8 to -10 %, rejected. Together with 10.2.0 itself, warm prefill is +1 % at 4k, +5 % at 35k and +5 % at 130k against 7.2.1;
the replay shows PP 3560 to 3800 tok/s (+7 %).

**Tools.** `tools/isa_dump.sh IMAGE OUTDIR` compiles the kernels to assembly (no GPU); `tools/isa_stats.py A B` compares VGPR, spills,
scratch and instruction count of each kernel between two dumps. With 10.2.0, `fattn_qsa_pt` spills with 128-bit `scratch`
accesses (the spill count in the metadata goes 93 to 288 while the number of scratch instructions is the same), and the Q2_K GEMV
variants use more VGPR (101-109 to 149-237; Qwen4 has no Q2_K tensors).

**Closed.** gfx12-only builtins (`global_load_async_lds`, `s_prefetch_data`, ...) do not compile for gfx1100. The other new backend
options give the same assembly or are worse (`max-ilp`, `max-memory-clause`, `iterative-ilp`, `-amdgpu-vgpr-threshold-percent=90`).
`XTX_STREAM_PRIO` does nothing with 10.2.0 (stream priority is disabled in that runtime). xtx calls no hipBLAS, hipBLASLt or rocBLAS
function, so their new versions do not matter. The libraries of `rocm-libraries` (Composable Kernel, rocWMMA, rocPRIM) have no
gfx1100 path that is faster than the xtx kernels; the loading order of the CK weight-only WMMA pipeline is a candidate for the
prefill GEMM (not done).

## 33. Prefill GEMM: next-step prefetch for Q6_K weights (`XTX_GEMM_PF`)

Idea from the weight-only WMMA pipeline of Composable Kernel (`GridwiseGemmPipeline_v1_WeightOnly`): in `gemm_impl`
(`kernels/prefill.hip`) the loads and the dequantisation (`T::deq`) of the weight group and the X loads of the next K step
(GBK = 64) were issued after the WMMA chain of the current step, so nothing was in flight during the WMMA. Variant `p`
(`gemm_<type>_m64p`, `_m128p`): the registers are double buffered and the produce step of K + GBK sits between the LDS
store and the WMMA of K. Same operations, same accumulation order, same results (identical output checksum in `gemm-bench`).
Cost: +55 to +65 VGPR (m64 96 to 150, m128 140 to 205), no spills; the LDS (27.6 / 36.9 KB) still limits the occupancy.

`gemm-bench` (m = 2048, median of 3, ms; bm = 64 / 128):

| Tensor (type) | Base | With prefetch | Change |
| --- | --- | --- | --- |
| `attn_qkv_gate` (Q6_K, dense) | 2.473 / 1.734 | 1.805 / 1.468 | -27.0 % / -15.3 % |
| `attn_q` (Q8_0) | 0.909 / 0.886 | 0.939 / 0.878 | +3.3 % / -0.9 % |
| `ssm_out`, `attn_output` (Q8_0) | 0.442 / 0.425, 0.444 / 0.418 | 0.486 / 0.465, 0.484 / 0.464 | +9 to +11 % |
| `attn_k`, `ffn_gate_shexp` (Q8_0, small) | 0.130 / 0.127, 0.128 / 0.118 | 0.142 / 0.128, 0.145 / 0.126 | +1 to +13 % |
| `ffn_gate_exps` (IQ3_XXS, MoE) | 0.665 / 0.606 | 0.677 / 0.645 | +1.8 % / +6.4 % |
| `ffn_down_exps` (IQ3_S, MoE) | 0.692 / 0.702 | 0.711 / 0.707 | +2.7 % / +0.7 % |
| `ffn_gate_exps`, `ffn_down_exps` (IQ4_XS, Q4_K, MoE) | 0.619 to 0.775 | within 1 % | -0.5 % to +0.9 % |

The prefetch pays only where the dequantisation is long next to the WMMA (Q6_K); for Q8_0 and the MoE types the extra
registers cost more than the overlap hides. Default `XTX_GEMM_PF=q6` (Q6_K only; `0` off, `all` every type).

End to end on the ROCm 10.2.0 build (warm prefill, median of 3 alternating runs, tok/s): 4k 5592 to 5758 (+3.0 %), 35k 5094 to 5217
(+2.4 %), 130k 4534 to 4617 (+1.8 %). The 21-prompt hash is `328a4b74` with 129 rows compared and 0 differing; the generated
hashes at 4k / 35k / 130k are equal to the base (`a31c6404`, `36906f09`, `b52fb716`).
`gemm-bench` prints an FNV checksum of the result for bit-identity checks (the MoE case is not stable between processes
because the scatter order of the rows is not; use the model gate for the MoE kernels).

## 34. Gated DeltaNet prefill scan in chunks on WMMA (`XTX_GDN_CHUNK`, default on)

OPT-12 of the roadmap. Kernel `gdn_scan_c` (`kernels/prefill.hip`), same arguments and launch as `gdn_scan_b`. The sequential scan of
`gdn_scan_b` is latency bound (one token after the other, 128 workgroups). The chunked form (WY representation, as `chunk_gated_delta_rule`
of llama.cpp and vLLM) processes C = 32 tokens at once. With gam_t = the running product of g_s (inside the chunk), S0 = the state at the chunk start:

    (I + L) D = diag(beta) (V - diag(gam) K S0^T)     L[s][r] = beta_s (gam_s / gam_r) (k_s . k_r), r < s
    O = diag(gam) Q S0^T + M D                         M[t][s] = (gam_t / gam_s) (q_t . k_s), s <= t   (diagonal: k.q in f32)
    S_new = gam_C S0 + (sum over s) (gam_C / gam_s) D_s k_s^T

All ratios are exp(cum_t - cum_s) <= 1: nothing under- or overflows. Workgroup = (v head, 32 state rows), 256 threads: the f32 state is
kept in WMMA accumulators (wave w owns 16 columns); a f16 copy in LDS feeds K S^T and Q S^T. The triangular solve is done in 16 x 16 blocks:
f32 forward substitution for the inverses of the two diagonal blocks (one wave, 32 lanes), then three small WMMAs. LDS 42 KB.

Development steps (`gdn-chunk-test`, T = 2048, ms): first version with a serial f32 solve 1.07 (the sequential scan 1.05); solve in the WMMA
form with the L / M / rhs epilogues inside the product jobs 0.80; LDS from 58 KB to 42 KB (no K^T copy, no V copy, half of the rhs) so
that all 128 workgroups run at the same time (3 per WGP, before 2 rounds) 0.47. Tried and rejected: chunk prefetch into registers
(256 VGPR, spills: 1.7 ms), four products per wave on four waves (0.96).

Accuracy (`xtx gdn-chunk-test --t N [--decay d]`, relative L2 error against `gdn_scan_b`): outputs 3.1e-4 to 5.1e-4, state 2.2e-4 to 4.2e-4 for
T = 1 .. 8192 and decay 0.3 .. 0.99; no growth along the batch. Teacher-forced on the model (last 256 positions): KL(sequential || chunked) 0.0050
at 16k and 0.0077 at 60k tokens, top-1 equal 98.4 % / 94.9 %, NLL -0.004 / -0.003. For comparison the move from ROCm 7.2.1 to 10.2.0 gave KL 0.0052 / 0.0054.

A/B on the ROCm 10.2.0 build (decode-bench, median of 3 alternating runs; cold = first prefill, warm = median of 3 repeats):

| Context | pp cold tok/s (s) before / after | pp warm before / after | tg plain | tg MTP2 | TTFT s before / after |
| --- | --- | --- | --- | --- | --- |
| 4k | 4112 (1.00) / 4143 (0.99), +0.8 % | 5750 / 6009, +4.5 % | 170.5 / 170.1 | 262.0 / 265.3 | 1.01 / 1.00 |
| 35k | 5004 (6.96) / 5095 (6.83), +1.8 % | 5229 / 5422, +3.7 % | 174.5 / 173.6 | 365.0 / 361.5 | 6.97 / 6.84 |
| 130k | 4615 (28.17) / 4745 (27.40), +2.8 % | 4625 / 4776, +3.3 % | 162.7 / 161.7 | 265.2 / 236.7 (*) | 28.18 / 27.41 |

(*) The generated text of that synthetic prompt changes, and the draft acceptance with it (66.4 % to 54.9 %); in the replay of real agent traffic the
acceptance goes up. Replay (98 turns, 3 alternating runs): pp 3743 to 3904 tok/s (+4.3 %), tg 265.1 to 266.2 (+0.4 %), draft acceptance 58.1 to 59.8 %,
TTFT median 240 to 233 ms (turns with 2000 new tokens or more: 1106 to 1059 ms); tool calls made 95.7 to 96.7 %, valid JSON 98.9 to 100 %, other metrics equal.

Gate with this default: the 21 prompts give `328a4b74` (unchanged: 129 rows compared, 0 differing; most of their prefill batches are shorter than 64 tokens and use the sequential scan); the generated hashes of decode-bench change at 4k to `f0481c8b` and at 130k to `9e723425` (35k `36906f09` unchanged). With `XTX_GDN_CHUNK=0` the hashes of section 32 are valid again.
Switch: `XTX_GDN_CHUNK=0` gives the exact sequential scan (hashes of section 32); `XTX_GDN_CHUNK_MIN` (default 64) = smallest batch that uses the chunked kernel.

## 35. Draft verify width from the top-2 logit margin (`XTX_Q4_MARGIN`, opt-in, no gain: off)

Idea 1 of the study of the public repo rx7900xtx-local-llm: verify a draft only when the draft head is confident. Kernel `argmax_mb_m`
(`kernels/model.hip`): the argmax of a draft step plus the margin (best minus second best logit, 0 for a tie), written to host-mapped memory.
Switches: `XTX_Q4_MARGIN=log` (nothing changes, every full round prints `mar m1 m2 n pos [m3]` on stderr: the margins and the accepted count),
`XTX_Q4_MARGIN=T` (verify draft k + 1 only while the margins of the drafts 2..k + 1 are >= T; the first draft is always verified) and
`XTX_Q4_MARGIN_D1=T1` (a round with a first margin < T1 verifies no draft). The host waits for the drafts before it launches the verify.
The verify is exact for every width: the 21-prompt hash is `328a4b74` for MTP2 and MTP3 with T = 3, with T1 = 1, and with the extreme T = T1 = 100 (XTX_CHECK=1).

Signal: on 4145 full rounds of the agent replay the margin predicts the acceptance very well (AUC 0.89 for draft 2 given draft 1 accepted, 0.87 for
draft 1; P(draft 1) = 0.69, P(draft 2 | draft 1) = 0.70). The offline model, with a saving of 1.5 ms per dropped verify column, predicted +4 % (draft 2 only)
and +6.4 % (both drafts). Measured saving per column: MTP1 round 6.77 ms, MTP2 round 7.75 ms (4k, same prompt) = 0.98 ms per draft, of which ~0.2 ms is the draft step
(still paid); the verify row is ~0.8 ms.

A/B on the replay (98 turns, 3 alternating runs, median): MTP2 base tg 268.2 tok/s; T = 3: 267.9 (-0.1 %), draft acceptance 59.8 -> 65.3 %;
T = 3 + T1 = 1: 263.9 (-1.6 %), acceptance 67.9 %. MTP3 (`--spec-draft-n-max 3`): fixed 253.2 (-5.6 %, acceptance 54.0 %); with T = 3: 266.6 (-0.7 %,
acceptance 66.9 %). pp and TTFT unchanged (233-234 ms median). With the real 0.8 ms per column the ceiling of the idea is about +2 %, and the wait of the host for the drafts
(the GPU idles for a moment in every round) costs about as much. Not kept on by default; the code stays as an opt-in for another model (a model with a more expensive verify row
or a lower draft acceptance). To make it pay, the decision would have to be taken on the device (hipGraph has no conditional node on this ROCm).

## 36. Prefill attention through per-token selection lists (`XTX_Q4_PFSEL=P`, opt-in)

The QSA prefill (`fattn_qsa`) runs a pair of tokens over the UNION of their kept 4-key pools, in whole 16-key tiles. Measured on a real prompt
(`XTX_Q4_MASKSTAT=1`, one layer, 128 pairs per ubatch): the tiles run per pair grow from 209 (3.8k, 3348 keys) to 303 (8k), 377 (16k), 399 (33k),
418 (59k), 481 (102k) and 456 (127k, 7289 keys), against the 2051 keys one token uses (512 pools + the tail): waste x1.6 at 4k, x2.4 at 8k,
x3.1 at 33k, x3.6 at 127k. A study of the sparse prefill of the public Maggus407 repository (flat curve: they run a constant 2051 keys per token from a per-token list) led to this.

`XTX_Q4_PFSEL=P`: a prefill batch whose first position is >= P selects the pools of each token into a list (`q4b_idx_sel_list`, the select of the
decode / verify) and attends through the lists with the decode kernels (`fdxs_sel_hh`, up to 8 splits per token, `attn_merge_bs`), sub-batches of 256 tokens. No mask,
no pair union, independent of the chunk boundaries; the arithmetic is that of the decode, so the result is NOT bit-identical to the mask path.

A/B (replay of decode-bench, ub 2048, 2 alternating rounds, `XTX_Q4_PFSEL=8192` against off; pp tok/s, tg tok/s):

| depth | pp cold (s) off -> on | pp warm off -> on | tg plain | text |
|---|---|---|---|---|
| 4k | 0.73-1.07 -> 0.98-0.99 (noise) | 6041 / 5978 -> 6010 / 6008 | 171 -> 170 | identical |
| 35k | 6.70 -> 6.48 (+3.5 %) | 5431 / 5433 -> 5657 / 5437 | 173.7 -> 174.4 | identical |
| 130k | 27.35 -> 25.06 (+9.2 %) | 4783 -> 5204 (+8.8 %) | 161.3 -> 163.0 | changes |

With P = 0 the 4k run lost 2.2 % (waste only x1.6 there). Quality (teacher-forced, last 256 positions, mask against list, same build):
KL 0.0038 (16k), 0.0055 (60k), 0.0051 (100k), 0.0048 (133k); top-1 agreement 98.4 / 95.7 / 97.3 / 95.7 %; NLL difference list - mask -0.0014 / -0.0018 / +0.0037 / -0.0004
(no systematic degradation). The 120k test on a prompt whose last 256 tokens repeat earlier text is not valid (NLL 0.0002).
The list path is the arithmetic of the decode, so it also reduces the distance between the prefill and the decode.

### 36.1 Faster indexer score for the prefill (`q4b_idx_score4`, bit-identical to `q4b_idx_score3`)

Same tile and the same sequential-d f32 FMA chain per output as `q4b_idx_score3`, so the score rows are equal bit for bit (`xtx idx-score-test`: 0 differing floats
at 8192 / 32768 / 32771 pools). Two changes: the LDS reads are vectorised (4 consecutive d of a pool in one 8-byte read, of a token row in one 16-byte read; alone -4 %),
and the query of the next head is read from global memory into registers while the current head is computed (the main gain). Kernel time for 256 tokens:
8192 pools 263 -> 228 us (-13 %), 32768 pools 790 -> 620 us (-21.5 %). In the model it replaces `q4b_idx_score3` (the indexer score was 8.5 % of the kernel time of the 130k prefill).
End to end (`XTX_Q4_PFSEL=8192`, 2 rounds): warm prefill 4k 6010 -> 6007 (unchanged), 35k 5657 / 5437 -> 5691 / 5684, 130k 5201 / 5207 -> 5299 / 5288 (+1.7 %); cold 130k 25.06 -> 24.70 s.
The 21-prompt identity hash stays 328a4b74 and the generated text of the three depths does not change.

### 36.2 f32 / bf16 GEMM (`gemmf`): next-K-step prefetch, 16-byte LDS reads (bit-identical)

`gemmf_impl` (router, ssm_alpha / beta and other f32 / bf16 weights; 5.4 % of the kernel time of the 130k prefill) reads the next K step (32) of X and of
the dequantised W into registers while the current one is computed; the LDS rows are padded to 68 floats so that the 4 rows and the 4 outputs of a thread
are 16-byte reads (outputs n = 4 tx + j). Every output sums k in ascending order as before: `xtx gemm-bench` y checksum unchanged. Router GEMM (2048 x 256 x 2048): 0.185 -> 0.171 ms (-7 %).
End to end (`XTX_Q4_PFSEL` 8192, 2 rounds): warm prefill 4k 6007 -> 6039 / 6009, 35k 5691 / 5684 -> 5701 / 5707, 130k 5299 / 5288 -> 5313 / 5310; the 21-prompt hash stays 328a4b74 and the texts of the three depths stay the same.

Measured and not built (2026-12-13, 130k prefill, rocprofv3): (a) a dedicated kernel for the list attention: `fdxs_sel_hh` (537 us per 256-token sub-batch call, 10.7 %)
with ONE list for all tokens (perfect cache reuse, debug run) takes 472 us (-12 %): it is bound by compute / latency, not by the bytes read; sharing tiles between a pair of tokens
could give at most ~3 % of the prefill and makes the result depend on the pair mate. (b) the WMMA split indexer score with an exact re-score of the pools near the threshold: ceiling ~2.5 %,
three kernels and an error bound to prove. (c) the prefetch trick for `q4b_mix4` / `q4b_hc_pre4w`: they read ~640 GB/s (memory bound).

## 37. Last A/B round (2026-12-13): cache policy, attention split, tool-call draft depth, PLE page cache

All runs: GPU free of other work, alternating variants, 2 rounds (decode-bench: 4k / 35k / 130k) or 3 rounds (replay), text hashes compared.

**Kept: `XTX_Q4_IC` is now ON by default** (`XTX_Q4_IC=0` turns it off). The non-temporal weight loads of the Qwen4 decode / MTP GEMVs.
Decode-bench plain +0.5..1.0 % at 4k and 35k (181.3 -> 182.2 / 180.9 -> 182.5; 178.4 -> 180.1 / 178.5 -> 180.1), MTP2 +0.4..0.7 %, 130k equal
within noise (173.4 / 278.6 against 174.6 / 278.4 in the second round); replay TG 277.4 -> 278.2 (+0.3 %), TTFT median -1.4 %, same text, same acceptance (62.1 %).
The earlier rejection (section 12.8, mix -0.5 %) was measured before the later prefetch changes. Identity gate with it on: hash 328a4b74, 129 compared, 0 differing.

**No effect (defaults stay):** `XTX_IC` groups (default / none / +kv): 4k and 35k equal within 0.3 %, 130k inside the noise. `XTX_Q4_ATTPF`: 96 stays the best
(0: -0.7..-1.0 % plain, 192: -1.7..-2 % plain, at all three depths).

**Noise note:** at 130k the decode-bench tg falls into two groups (about 173 / 279 and 167 / 263 tok/s) that do not depend on the setting; a difference below 4 % at 130k cannot be assigned
to a switch. Use 2 or more rounds and compare inside the fast group.

**Rejected: `XTX_Q4_QSASPLIT=18|36`** (splits of the QSA decode / verify attention, default 9 = QSA_SCR / 256; kept as a measurement switch). Plain +0.3..1.1 %,
but the text changes (the merge order changes), so the MTP2 figure moves with the acceptance (+4.9 % at 4k, +12 % at 130k in decode-bench, text different; 36: -14 % at 4k). Replay: TG
277.4 -> 274.0 (-1.2 %), acceptance 62.1 -> 59.7 %.

**Rejected: `XTX_Q4_TCDEPTH=3|4`** (idea 7, off by default): inside an open `<tool_call>` the rounds draft 3 or 4 tokens instead of 2. Replay (3 rounds): TG 278.4 -> 273.6 (-1.7 %) / 272.1 (-2.2 %),
acceptance 62.1 -> 59.9 / 56.7 %, TTFT unchanged. The third and fourth drafts in a call are not accepted often enough to pay the wider verify.

**Idea 8, PLE stalls on real text: none.** 21 real prompts, `generate --mtp 2`, table page cache as is (2..24 % cached), after `cat` of the table (91.5 % cached) and
with `--ple-evict` (1.9 %): decode 298.5 / 297.7 / 298.2 and 298.4 / 298.1 / 298.0 tok/s. The host gather is hidden behind part A of the step. Note: the system page cache holds 10.9 GiB of the
weights split (already on the GPU) and only 0.3..3 % of the PLE split in a long-running server; this costs nothing measurable.

### 36.3 The two last prefill ideas, built and measured (2026-12-13): both rejected

Test tools: `xtx fdx-sel-test [--kernels a,b]` (the list attention `fdxs_sel_hh` alone: 256 tokens, 8 splits, ctx 133120, lists of 512 pools + tail, bit comparison and
median time; base kernel 518-534 us, as in the full model: 537 us) and `xtx idx-score-test`.

**Dedicated list-attention kernel.** The base kernel uses 211 VGPRs (7 waves per SIMD, no spill). Prefetching the K fragments of the next 64-key block into registers during the
softmax / PV phase (bit-identical result): 247 VGPRs, 5 waves per SIMD, kernel +7.7 % slower (558 us). Forcing more waves per SIMD (`amdgpu_waves_per_eu` 8 / 9 / 10): +8.6 / +18.1 / +31.4 %.
With the earlier same-list test (-12 % at best) the kernel is at its best point; sharing key tiles between two tokens changes the result with the pair mate. Not built.

**WMMA indexer score.** `q4b_idx_score_w`: the f32 query split into hi + lo (two f16 products, f32 accumulation), K tile in LDS, 16 tokens x 128 pools per block: error against the sequential
f32 chain max 6e-7 on scores of ~0.9. Time at 32768 pools x 256 tokens: 618-655 us against 605 us for `q4b_idx_score4` (the exact kernel). Hi only (error 1.5e-4): 735-853 us; 64-pool tiles: 638 us;
the same kernel without the query loads: 714 us (so the time is in the main loop, not in the query prologue). The WMMA floor at peak (hi + lo: 140 us; hi only: 70 us) is not reached, and
the FMA kernel is already within the same range; even a perfect 175 us would give ~4.5 % minus the extra threshold pass and the exact re-score of the pools near the threshold. Not built.

**Second Opus study, measured items (2026-12-13).** Idea "PLE gather limits the cold prefill": no. Cold prefill with the page cache as is / after `--ple-evict`: 4k 1.01 / 0.96 s, 35k 6.31 / 6.42 s,
130k 24.53 / 24.33 s (2 rounds, `decode-bench`, real token file); warm pp equal. Idea "MTP drafter resident in the Infinity Cache" (`XTX_Q4_MTP_NT=0`): decode-bench within 0.6 % at the three depths, replay TG
278.1 -> 277.0 (-0.4 %) at equal acceptance (62.1 %); the default (NT = 1) stays.

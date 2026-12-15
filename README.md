# xtx

xtx is an LLM inference engine for one GPU: the **AMD Radeon RX 7900 XTX (RDNA3, gfx1100)**. The host code is Rust.
The GPU kernels are HIP C++. xtx has an OpenAI-compatible server that accepts llama-server command lines.

xtx runs two model families from mixed-quantisation GGUF files (UD-IQ3_XXS):

- **Qwen4-35B-A3B** (`qwen4exp`). Hybrid Gated DeltaNet and sparse attention, 256-expert MoE, four hyper-connection
  residual streams, a PLE n-gram table on SSD, and one MTP head. This is the current target.
- **Qwen3.6-35B-A3B** (`qwen35moe`). Hybrid Gated DeltaNet and full attention, 256-expert MoE, one MTP head. The
  engine started with this model.

**Status:** research engine. It has one GPU, batch size 1 (one request at a time, like `llama-server -np 1`) and two
model families. Decoding is exact: speculative decoding gives the same tokens as plain greedy decoding.
[DESIGN.md](DESIGN.md) has the engineering notes for Qwen3.6. [docs/QWEN4.md](docs/QWEN4.md) has the notes for Qwen4:
design, measurements, and the options that were tried and rejected.

## Features

**Quantisation formats**
- The engine reads GGUF files with memory mapping. Weights stay in the GGML block layout.
- Block decoders match gguf-py bit for bit: IQ2_S, IQ3_XXS, IQ3_S, IQ4_XS, IQ4_NL, Q2_K, Q3_K, Q4_K, Q6_K, Q8_0, F32, BF16.

**GEMV and GEMM kernels**
- Batch-1 GEMV: the kernel quantises the activations to int8 (one scale per 32 values). It multiplies them with
  `v_dot4_i32_iu8`. Large GEMVs read at 690-890 GB/s. The measured read ceiling is 917 GB/s.
- Batched GEMV for verification of 2-5 tokens. Each weight unit is loaded one time. The result for each token is
  bit-identical to the batch-1 kernel.
- Prefill GEMM on RDNA3 WMMA (`v_wmma_f32_16x16x16_f16`) with cheaper bit-exact weight dequantisation
  (`XTX_Q4_DEQ_FAST`, on by default), software-pipelined K loops (`XTX_Q4_GEMM_PIPE=1`, on by default), fused
  gate/up SwiGLU epilogues (`XTX_Q4_SWIGLU_EPI`, on by default), and 2-bucket (`BM=128/64`) persistent work-stealing
  grouped MoE GEMMs (`XTX_Q4_MOE_PERSIST`, on by default).
- One launch can do the routed experts and the shared expert together (`XTX_Q4_MOEFUSE`, on by default).
- One launch does the whole hyper-connection mixer: combine, down GEMV, up-mix and, in the FFN mixer, the router and the
  routing. The workgroups wait for each other at bounded grid barriers. A barrier that times out sets an error bit. It
  does not hang the GPU. The result is bit-identical to the separate kernels (`XTX_Q4_HCFUSE`, `XTX_Q4_MIXV`).
- A GDN launch can read the weights of the next GEMV into the Infinity Cache while its scan runs (`XTX_Q4_GDNPF`). The
  attention launch can do the same for `attn_output` (`XTX_Q4_ATTPF`). The verify GDN launch also does the
  `ssm_beta_alpha` GEMV (`XTX_Q4_ABFUSE`).

**Gated DeltaNet (linear attention)**
- A fused decode step and a verify kernel for B tokens. The state stays in registers.
- Rollback needs no recompute. The engine keeps a double-buffered state and the saved operands of each token. It
  replays only the accepted tokens.

**Attention**
- Flash-decode and a WMMA kernel for decode and verify. The kernel reads the KV cache one time per verify batch.
- The verify attention reads the K/V cache through the selection lists of the sparse attention. It needs no gather
  launch (`XTX_Q4_SELATT`, on by default).
- WMMA flash-attention prefill with exact masking. The result of a token depends only on keys at or before its
  position. Prefill output does not depend on the ubatch split.
- Qwen4 sparse attention: a lightning indexer scores pooled keys. The engine selects the top 512 pools and gathers them
  into a compact scratch. All tokens of a verify batch use one launch for each operation (`XTX_Q4_VATT`, on by default).
- Context up to 131072 tokens. Optional q8_0 KV cache with Hadamard rotation.

**Qwen4 specifics**
- Hyper-connection mixers (four residual streams) have fused decode kernels and token-major prefill kernels.
- The PLE table (10.7 GiB) stays on SSD. The host reads the rows for each token with `preadv2` and a reader thread
  pool. The reads overlap with the first GPU kernels of the step.
- The PLE projection of a verify batch or a prefill batch is one batched launch. The result is bit-identical to the
  single-token path (`XTX_Q4_PLE_BATCH`, on by default).
- The top-k selection of the sparse-attention indexer uses a 3-pass radix select for large candidate sets
  (`XTX_Q4_SEL3`, on by default). The selected set is bit-identical to the older kernels.
- The prefill uses a Gated DeltaNet scan in chunks of 32 tokens (`XTX_GDN_CHUNK`, on for batches of 64 tokens or more;
  `XTX_GDN_CHUNK=0` selects the exact sequential scan of the older builds). The chunked scan uses f16 WMMA products and
  another order of the sums, so its result is NOT bit-identical to the sequential scan: the relative error of one batch is
  about 4e-4, and it does not grow along the batch. The text that the model generates can differ from the older builds.
  Speculative decoding stays identical to plain greedy decoding in the same build.
- For a prefill batch that starts at position 8192 or later, the sparse attention reads the keys through one selection list for each token
  (`XTX_Q4_PFSEL=P`, P = 8192 by default; `XTX_Q4_PFSEL=off` selects the mask path of the older builds). It uses the decode
  kernels, so its result is NOT bit-identical to the mask path: the KL divergence is about 0.005 and the NLL does not change.
  The text that the model generates can differ from the older builds. Batches that start below position 8192 do not change.
- BF16 WMMA for the prefill router, `ple_kv` and `idx_proj` projections (`XTX_Q4_WMMAF=2`, on by default; `0`
  restores scalar f32). KL divergence is about 0.005-0.0075; decode speed and draft acceptance do not change.
- FP16 prefill GEMM outputs for DRAM-bound consumers (`XTX_Q4_F16EPI=all`, on by default: GDN `qkvz`, HC gate and
  MoE down) and an FP16 prefill hyper-connection residual stream `R` (`XTX_Q4_HC_F16`, on by default: 33.55 MB instead
  of 67.1 MB with 16-byte vectorised loads and stores, 0 MB extra VRAM). Both are not bit-identical to f32 storage
  (`=0` restores f32); speculative decoding stays identical to plain greedy decoding in the same build.
- Prefill indexer score on RDNA3 FP16 WMMA (`XTX_Q4_IDX_WMMA=1`, on by default; `0` restores scalar-register VALU
  `XTX_Q4_IDXS5`, `2` enables 2-pass `q_hi + q_lo` split), trimmed MTP `ingest` (`XTX_Q4_INGEST_TRIM`, on by default),
  and host/copy-fold decode cleanups (`XTX_Q4_HOST_FAST`, `XTX_Q4_COPYFOLD`, on by default).

**Speculative decoding (exact)**
- The model MTP head makes the drafts (default: 2 drafts for Qwen4). The verify path gives the same result as
  1-token decode, bit for bit.
- **N-gram / SuffixDecoding drafting** (`XTX_Q4_NGRAM`, `XTX_Q4_SUFFIX`, both on by default). A host index of the
  prompt and output walks up to 32 earlier occurrences of each k-gram to pick the longest suffix match (up to 32
  tokens), plus a persistent 65k-token cross-turn assistant response ring across requests. A cost model compares the
  proposal with the MTP round and uses it only when it expects a gain (`XTX_Q4_SUFFIX=0` restores single-occurrence
  n-grams, `XTX_Q4_NGRAM=0` turns it off).
- A whole round (drafts, verify, sample, accept, GDN replay) is one hipGraph. The host does one graph launch for each
  round and reads a small result from pinned memory.
- A reduced draft vocabulary is available for Qwen3.6 (`--draft-vocab`, `--draft-adaptive`).

**Sampling**
- The device applies repeat, frequency and presence penalties, top-k, top-p, min-p and temperature, in the default
  order of llama.cpp. The RNG depends on the seed and the position only. The result does not depend on draft acceptance.

**Tokenizer, chat template, tool calls (llama.cpp compatible)**
- Ports of the BPE tokenizer, the chat template, the JSON-schema grammar, the grammar matcher and the tool-call parser.
  The grammar applies to each emitted token, also inside speculative rounds.
- **Tool-text protection** (Qwen4). Special-token strings inside tool results, assistant text and history become plain
  text. Untrusted content cannot create control tokens.

**OpenAI-compatible server (`xtx serve`)**
- Endpoints: `/v1/chat/completions` (SSE and non-streaming, tool calls, reasoning_content, logprobs), `/completion`,
  `/v1/completions`, `/tokenize`, `/detokenize`, `/apply-template`, `/health`, `/stats`, `/stats.json`, `/v1/models`,
  `/props`, `/slots`.
- Prompt cache with anchor snapshots in VRAM and a pinned host-RAM cache (`--cache-ram`). A request that shares a
  prefix resumes from the longest snapshot. The result is bit-identical to a full prefill.
- The server stops generation when the client disconnects. It supports stop strings, seeds, `max_tokens` and
  llama-server `timings` (with draft statistics).
- VRAM guards (`--budget-mb`, `--vram-limit-mb`). `/health` shows the VRAM state and the n-gram counters.

**Correctness method**
- Each kernel is compared with a numpy or float64 reference, or with gguf-py, bit-exact or inside a stated tolerance.
- llama.cpp is the oracle for logits, the tokenizer, the template, the grammar and the parser.
- Identity checks: verify equals decode, batched equals batch-1, MTP equals plain generation, and each optimisation
  equals the previous build (`XTX_CHECK=1`).

**Integrated profiler** (`--profile F.json`)
- A timestamp kernel runs after each launch. hipGraphs stay in use and the GPU keeps its real clocks.
- The profiler gives the time for each phase, layer, kernel and role. It compares each launch with the hardware
  limits: read bandwidth, WMMA peak and launch cost (`tools/roofline_kernels.py`, `xtx prof-calib`).

**Tooling**
- Microbenchmarks: `bench-gemv`, `bench-read`, `gemm-bench`, `fattn-bench`, `gdn-bench`, `moe-bench`, `route-bench`,
  `ic-bench`, `anom-bench`.
- Full-GPU A/B window scripts (`tools/*_window.sh`). Each script runs the identity check first. Then it runs the old
  and new builds in alternating processes.

## Benchmarks

### Qwen4-35B-A3B (current)

All numbers come from one RX 7900 XTX. Every speculative result is identical to plain greedy decoding.

**Decode and prefill speed**
- Current `main` (`117dbdd`, ROCm 10.2.0, `decode-bench --ple on --ub 2048 --mtp 2`, 32 generated tokens, median of 3
  decode runs; 99.8k prompt uses `ctx 131072`). The "before" columns show the earlier `09f34f2` baseline (128 generated
  tokens, 4k/35k/130k). Every MTP2 run is 100 % identical to plain greedy decoding (33/33 tokens). MTP2 speeds depend
  on prompt acceptance (`decode-bench` is optimistic at 35k and lower at 99.8k).

| Prompt depth | Plain decode, before (`09f34f2`) | Plain decode, now | MTP2, now | Warm prefill, before (`09f34f2`) | Warm prefill, `0d59189` | Warm prefill, now |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 4k (4096) | 175.8 | **182.5** | 316.4 *(71.4 % acc)* | 5627 | 7279 | **7590-7685** |
| 35k (34816) | 171.6 | **179.4** | 381.1-381.7 *(100 % acc)* | 4688 | 6724 | **7221** |
| ~100k (99840, ctx 131072) | 164.7 *(130k)* | **174.8** | 209.4 *(35.0 % acc)* | 3922 *(130k)* | 6404 *(no MTP)* | **6962** *(no MTP)* / **6760+** *(MTP2)* |

  Speeds are in tok/s. "Warm prefill" re-runs prefill with hot weights/caches (`--pp-reps`). With `--draft-vocab 16384`
  (27.6 MB Q6_K), 35k MTP2 reached 384.7 tok/s (+0.94 %, 100 % acceptance on that prompt).
- Earlier agent replay set (98 recorded tool-calling turns, temperature 0, n-gram drafting on, 3 alternating runs,
  pre-`117dbdd`): TG 264.7 tok/s before and 272.4 tok/s (+2.9 %); PP 3279 before and 3341 tok/s (+1.9 %). Draft
  acceptance (0.613) and tool-call quality stayed identical.

**Gain of the optimisations of the latest passes** (alternating processes, identical output)

| Change | Result |
| --- | --- |
| Verify attention in one launch per operation | The cost of each extra verify token goes from 1.2-1.55 ms to 0.61-0.88 ms |
| Prefill hyper-connection mixers | Faster prefill, identical output |
| Fused routed and shared-expert launches | +2.7 % to +4.3 % plain decode, up to +1.7 % with MTP2 |
| N-gram drafting (replay, temperature 0) | +9.5 % TG |
| Fused launches and n-gram together | TG 205.8 to 228.2 tok/s (+10.9 %) |
| N-gram drafting with sampling | +7.7 % at temperature 0.7, +4.7 % at temperature 1.0 |
| One-launch mixer (`q4_mixer`) | About +4 % MTP2 |
| Router inside the FFN mixer | About +1 % MTP2 |
| Verify attention through the selection lists | About +4 % MTP2 at 32k and more |
| Faster mixer up-phase and routing, `ssm_beta_alpha` in the GDN launch, `ssm_out` prefetch | About +2 % plain, +3 to +4 % MTP2 (each part gives 1 to 2.4 % MTP2) |
| `attn_output` prefetch | +1.7 to +2.4 % plain, +0.9 to +2.9 % MTP2 |
| Sparse-attention prefill kernel: no rescale when the maximum does not change, and no work for tiles that the mask removes | +1.3 % to +1.8 % prefill |
| Batched PLE projection | About +0.5 % |
| Sparse-attention prefill kernel: QK loop with the key tile outside (no accumulator copies for skipped tiles) | +2 % at 4k, +5 % at 35k, +10 % at 130k prefill |
| ROCm 10.2.0 and the compiler option `-mllvm -amdgpu-use-amdgpu-trackers` for the prefill kernels | About +1 % at 4k, +3 % at 35k and 130k warm prefill. Other kernels: no change |
| Prefill GEMM of Q6_K weights: the loads and the dequantisation of the next K step overlap the WMMA of the current one (`XTX_GEMM_PF`) | +3 % at 4k, +2.4 % at 35k, +1.8 % at 130k warm prefill (GEMM alone -15 % to -27 %) |
| Gated DeltaNet prefill scan in chunks of 32 tokens on WMMA (`XTX_GDN_CHUNK`, on by default; not bit-identical) | Kernel -45 % (0.86 to 0.47 ms for 2048 tokens). Warm prefill +4.5 % at 4k, +3.7 % at 35k, +3.3 % at 130k. Cold prefill +0.8 %, +1.8 %, +2.8 %. Replay: pp +4.3 %, TTFT -3 %, tg and tool-call quality unchanged |
| Sparse prefill attention through one selection list for each token from position 8192 (`XTX_Q4_PFSEL`, on by default; not bit-identical) | The mask path runs 2.4 to 3.6 times more keys than one token uses (4k: 1.6). Cold prefill +3.5 % at 35k and +9.2 % at 130k (TTFT -2.3 s). 4k does not change. KL about 0.005 |
| Radix select with 3 passes | Faster kernel, no change in the end-to-end speed that we could measure |
| Trimmed MTP `ingest` (`XTX_Q4_INGEST_TRIM`, bit-identical) | K/V-only `qkv` rows, 128 `k_raw` idx rows, one fused KV+idx prep launch; replay TG +0.4 % |
| SwiGLU fused in the prefill gate/up GEMM epilogue (`XTX_Q4_SWIGLU_EPI`, bit-identical) | Warm prefill +1.7 % to +1.9 % at 4k / 35k / 130k |
| BF16 WMMA for prefill router, `ple_kv` and `idx_proj` (`XTX_Q4_WMMAF=2`, default on) | Warm prefill +2.4 % to +5.0 %, KL 0.005-0.0075, decode and acceptance unchanged |
| Cheaper bit-exact weight dequantisation (`XTX_Q4_DEQ_FAST`, default on) | Warm prefill +1.0 % at 4k, +1.3 % at 35k, +1.9 % at 130k |
| Software-pipelined K loop for prefill GEMMs (`XTX_Q4_GEMM_PIPE=1`, bit-identical) | Warm prefill +5.1 % at 4k, +4.2 % at 35k, +4.9 % at 130k |
| Prefill indexer score with query in scalar registers (`XTX_Q4_IDXS5`, bit-identical) | Faster indexer score at long context |
| FP16 GEMM outputs for `qkvz`, HC gate and MoE down (`XTX_Q4_F16EPI=all`, default on) | Warm prefill +3.4 % to +5.8 % (4k / 35k / 130k), KL 0.0104 at 100k, MTP acceptance unchanged |
| FP16 prefill HC residual stream `R` (`XTX_Q4_HC_F16`) + 2-bucket persistent work-stealing MoE WMMA (`XTX_Q4_MOE_PERSIST`), both default on | Warm prefill +4.75 % at 4k (`7279 -> 7625` B1), +5.20 % at 35k (`6724 -> 7073` B1+B3), +6.81 % at 99.8k (`6404 -> 6840` B1+B3); 0 MB extra VRAM; decode unchanged; 35k and 99.8k tokens 100 % bit-identical |
| WMMA FP16 prefill indexer score (`XTX_Q4_IDX_WMMA=1`, default on; XOR-swizzled `32x128` tile) | `q4b_idx_score_wmma1` is 1.985x faster than `q4b_idx_score5` (`147.0 -> 74.1 ms` at 35k in `rocprofv3`). Warm prefill +0.67 % at 35k (`7173 -> 7221`) and +3.13 % at 99.8k (`6750 -> 6962`), 100 % bit-identical generated tokens at both depths |
| SuffixDecoding occurrence chains + persistent 65k cross-turn response ring (`XTX_Q4_SUFFIX=1`, default on) | Exact lossless upgrade to `NgDraft`: disambiguates repeated k-grams up to 32 tokens and retains assistant patterns across turns with zero added round latency (EMA gate skips non-repetitive turns) |

**Distance to the hardware limit** (`tools/roofline_kernels.py`)
- Read ceiling 917 GB/s. WMMA f16 peak 115-122 TFLOP/s. A launch in a hipGraph costs 2.7-3.8 us.
- A plain decode step uses about 45 % of its bandwidth bound.
- A small kernel cannot reach the full ceiling. A kernel that reads 2 MiB reaches 46 % of it. A kernel that reads 32 MiB
  reaches 95 %.
- Dense GEMVs reach 90-96 % of the ceiling for their size. Routed-expert GEMVs reach 73-83 %. The remaining loss is
  mostly the cost of each launch.

**Options that were measured and rejected** (details in [docs/QWEN4.md](docs/QWEN4.md))
- MTP with 3 or 4 drafts and tree verification: slower than 2 drafts. A draft depth that follows the acceptance history
  loses 3 to 6 %.
- An exact two-stage LM head, router pruning, forks of the hipGraph, a host flag for the PLE split, and a split of the GDN
  scan over more workgroups: no gain or a loss.
- A combine that every down workgroup repeats (-16 %), and weight prefetch in registers or in L2 inside the mixer: no gain
  or a loss.
- A verify width that follows the top-2 margin of the draft head (`XTX_Q4_MARGIN`, off): the margin predicts the acceptance well,
  but one verify row costs only 0.8 ms and the host waits for the drafts, so the gain is at most 2 %. MTP3 with it: -0.7 %.
- The same prefetch for the other weight types (`XTX_GEMM_PF=all`): the Q8_0 GEMMs get 9 to 11 % slower and the MoE GEMMs
  (IQ3_XXS, IQ3_S, IQ4_XS, Q4_K) change by -1 % to +6 %, so it is off for them.
- Full-row fragment loads in the sparse-attention prefill kernel (`XTX_Q4_FATTN_PT=2` or `3`): at most +2 % alone and
  slower than the default at 130k, so they stay off.
- An int8 WMMA path for prefill GEMMs (`XTX_Q4_Q8I8`, off): 9 to 32 % slower and 17x less accurate on gfx1100
  (`iu8` WMMA rate is only 1.1x f16). `-ub 4096`: prefill is 4 to 9 % slower at 32k and needs 660 MiB more VRAM.
- Fused decode score+select (`XTX_Q4_SCSEL`, off) and `ssm_out` fused into the GDN launch (`XTX_Q4_GDNOUT_FUSE`, off):
  no measurable end-to-end gain.
- Load-time Wave32/WMMA micro-tile weight repacking (`XTX_Q4_REPACK`, opt-in/off): no gain over the tuned raw
  `prefill.hip` / `gemv.hip` kernels on gfx1100 (`-0.3 %` to `-1.5 %` PP, `-7.9 %` TG in `all` mode; `prefill` mode
  also adds ~1.25 GB VRAM).
- Persistent multi-layer GDN decode megakernel (`XTX_Q4_MEGA`, opt-in/off): cuts decode launches from 348 to 156
  (`-55 %`, zero timeouts at 192 WGs), but runs at 192 VGPRs (8 waves/SIMD) and 51 KB code versus 28-83 VGPRs
  (16 waves/SIMD) in standalone `gemv.hsaco`, losing ~10 % plain TG (163.5 vs 182.5 tok/s).
- Requantising the compact draft LM head from Q6_K to Q4_K (55.2 -> 37.9 MB): saved only ~25-40 us/round (Q6_K head
  stays hot in Infinity Cache) while 4-bit noise dropped 4k acceptance from 71.4 % to 63.3 % (-6.5 % MTP2).
- Dynamic `1x8` wave split inside `BM=64` persistent MoE for `<= 32`-row tiles: raised `m64_sw` VGPRs from 116 to 191,
  costing -0.3 % warm PP.
- Double-buffered XOR-swizzled LDS WMMA GEMM (`64 KB` LDS for `BM=128`, `48-53 KB` for `BM=64`): bit-identical, but
  drops gfx1100 WGP occupancy from 3 to 2 WGs/WGP on `m128` (and 4 to 2 on `m64`), costing -1.9 % to -5.8 % warm PP.
- Fused HC `up` GEMM + `mix4` on FP16 `R` (`BM=64`, 32 KB union LDS): -1.4 % warm PP at 4k due to strided 32-column `R`
  reads vs contiguous `gemm_q8_0_m128_h` + `q4b_mix4_rh_h`.

### Qwen3.6-35B-A3B (release 3, earlier build)

These numbers are from the last head-to-head test with llama.cpp. The test used MTP with 3 drafts, context 131072,
ubatch 2048, f16 KV cache and one slot. llama.cpp was a ROCm build with an RDNA3 patch series.

| depth | 0 | 8k | 32k | 64k | 127k |
| --- | ---: | ---: | ---: | ---: | ---: |
| TG llama.cpp (tok/s) | 177.5 | 174.2 | 163.3 | 139.1 | 105.0 |
| TG xtx, adaptive draft vocabulary | 354.4 | 326.3 | 307.7 | 288.9 | 211.1 |
| TG ratio | **2.00x** | **1.87x** | **1.88x** | **2.08x** | **2.01x** |
| PP llama.cpp (tok/s) | 3917 | 3297 | 2285 | 1610 | 1034 |
| PP xtx | 7445 | 6085 | 3889 | 2584 | 1574 |
| PP ratio | **1.90x** | **1.85x** | **1.70x** | **1.61x** | **1.52x** |

On a private agent replay set (98 turns, held-out half), TG was 160.9 tok/s for llama.cpp and 299.3 tok/s for xtx
(**1.86x**). The tool-call quality was equal. MTP output equaled plain greedy output for 20 of 20 prompts.

## Quick start with Docker

The [Dockerfile](Dockerfile) builds the kernels and the binary on the ROCm 7.2.1 development image. You do not need a
local Rust or ROCm installation. You mount only the model file. The image defaults are for Qwen3.6.

```sh
docker build -t xtx .
docker run -d --name xtx --device /dev/kfd --device /dev/dri --group-add video --group-add render \
    -p 8080:8080 -v /path/to/model.gguf:/model.gguf:ro -v xtx-state:/state xtx
```

- The model is the GGUF file at `/model.gguf`. Set `LLAMA_ARG_MODEL` to use another path.
- Flags after the image name replace the defaults, for example `... xtx serve -c 65536`. `... xtx --help` lists all
  commands.
- Other variables: `LLAMA_ARG_PORT`, `LLAMA_ARG_ALIAS`, `XTX_ARG_DRAFT_VOCAB`, `XTX_ARG_DRAFT_VOCAB_STATE`, `XTX_IC`.
- The server listens on port 8080. `/health` is the container health check.

## Build and run (development)

You need:
- Linux with an RX 7900 XTX (gfx1100) and the amdgpu/KFD driver.
- Docker.
- A ROCm development image with `hipcc` for gfx1100 (`XTX_IMAGE`). The default Dockerfile image is ROCm 10.2.0
  (`rocm/dev-ubuntu-24.04:10.2.0-full`). ROCm 7.2.1 also works. The test scripts also need rocprofv3, g++, python3
  with numpy, and curl.
- A Rust toolchain in `./rust-home`. Install it one time with rustup inside the container. Use `CARGO_HOME=/rh/cargo`
  and `RUSTUP_HOME=/rh/rustup`.

The host binary has no link-time ROCm dependency. It loads `libamdhip64` at run time. It loads the kernels from
`kernels/*.hsaco`, relative to the working directory.

The environment variables are in [tools/env.sh](tools/env.sh). The main variables are `XTX_IMAGE`, `XTX_MODELS` (host
model directory, mounted at `/models`), `XTX_MODEL` (GGUF path in the container) and `LLAMA_BIN`/`LLAMA_SRC` (a
llama.cpp build, only for the comparison tools). To keep your own values, write them in `tools/env.local.sh`. Git
ignores this file. Use `${VAR:-...}` so that the environment keeps priority:

```sh
# tools/env.local.sh (not tracked)
XTX_IMAGE=${XTX_IMAGE:-my-rocm-dev:latest}
XTX_MODELS=${XTX_MODELS:-$HOME/models}
CORPUS=${CORPUS:-$HOME/data/filler.txt}          # only for depth benchmarks and draft-vocab tools
REPLAY_SET=${REPLAY_SET:-$HOME/data/replay.json}  # only for the replay tools
```

```sh
./build.sh                                   # hipcc kernels/*.hip -> .hsaco, then cargo build --release
./run.sh ./target/release/xtx serve --help   # all server flags
./run.sh ./target/release/xtx                # all subcommands
```

## Serving

`tools/xtx_serve.sh` starts the server in the container. The engine selects the model family from the GGUF
architecture. This command is the recommended configuration for Qwen4:

```sh
./target/release/xtx serve -m /models/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf \
    --host 0.0.0.0 --port 8080 -c 131072 -ub 2048 -b 2048 -np 1 -fa on -ngl 99 --jinja \
    --spec-type draft-mtp --spec-draft-n-max 2 -ctk f16 -ctv f16 --cache-ram 1024 --budget-mb 23500
```

The PLE table is in the second GGUF shard. Keep the two shards in the same directory. Then use any OpenAI client with
`http://host:8080/v1`.

Main flags:
- `-c`: context size, a multiple of 256.
- `-ub`: prefill ubatch size.
- `--spec-draft-n-max`: MTP drafts for each round. Use 2 for Qwen4 and 3 for Qwen3.6. Use 0 for plain decoding.
- `-ctk`, `-ctv`: KV cache type, `f16` or `q8_0`.
- `--cache-ram`: host prompt-cache size in MB. Set it to the free host RAM that you can use.
- `--budget-mb`, `--vram-limit-mb`: VRAM guards.
- `XTX_Q4_NGRAM=0`, `XTX_Q4_MOEFUSE=0`, `XTX_Q4_VATT=0`, `XTX_Q4_HCPF=0`, `XTX_Q4_HC_F16=0`, `XTX_Q4_MOE_PERSIST=0`, `XTX_Q4_F16EPI=0`: turn off the matching optimisation.

For Qwen3.6, use `--spec-draft-n-max 3 --draft-vocab 32768 --draft-adaptive on --draft-vocab-state /state/draft_vocab.counts`.
Leave `XTX_IC` unset (default `w,router,ab,state,replay`).

## Limitations

- One GPU architecture (gfx1100). Two model families: `qwen4exp` and `qwen35moe`, tested with UD-IQ3_XXS files only.
  Other quantisation types are not implemented.
- Batch size 1. The server has one slot. Requests wait in a queue.
- Not supported: `tool_choice: required` (treated as `auto`), `response_format` and JSON-schema output, and
  `ignore_eos` as an end-of-generation ban.
- The Qwen4 PLE table needs about 10.7 GiB of SSD storage and reads from it for each new token context.
- The Qwen4 build needs about 22.8 GB of VRAM with context 131072. A second model does not fit in 24 GB.

## Project layout

```
src/main.rs        CLI, GGUF tools, GEMV benchmarks, forward and decode-bench
src/gguf.rs        GGUF reader
src/hip.rs         HIP runtime binding (modules, streams, events, hipGraph)
src/qk.rs          quantised GEMV selection and launch
src/model.rs       Qwen3.6 weights, state, decode step, prefill, snapshots
src/qwen4.rs, q4*.rs   Qwen4 model, speculative rounds, PLE gather, server, n-gram drafting
src/big4.rs        prefill fp16 HC stream, persistent 2-bucket MoE WMMA, opt-in repack and GDN megakernel
src/server.rs, server4.rs, stats.rs, stats.html   OpenAI-compatible server and /stats dashboard
src/tokenizer.rs, chat*.rs, grammar*.rs, toolparse.rs   tokenizer, templates, tool calls
src/prof.rs        integrated profiler
kernels/           HIP kernels (gemv, prefill, q4, model, big4)
vendor/            ggml-common.h (MIT) and its license
tools/             checks, benchmark scripts, A/B window scripts
DESIGN.md          engineering notes (Qwen3.6)
docs/QWEN4.md      engineering notes (Qwen4)
```

## Acknowledgements and third-party code

- `vendor/ggml-common.h` comes from [ggml / llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT License, copyright
  the ggml authors, see `vendor/LICENSE.ggml`). It has the quantisation block structures and tables.
- Several parts are ports of llama.cpp code (MIT License): the BPE tokenizer and the Unicode tables, the chat-template
  normalisation, json-schema-to-grammar, the tool-call grammar and parser, the q8_0 KV semantics, and the MTP draft
  semantics.
- The model architectures follow the llama.cpp implementations (`qwen35moe`, `qwen4exp`). llama.cpp is also the
  correctness oracle.

## License

Copyright (C) 2026 marbink.

xtx has the **GNU Affero General Public License v3.0** ([LICENSE](LICENSE)). If you change xtx and give it to users over
a network, you must give them your changed source under the same license.

Files from ggml / llama.cpp keep their MIT license and copyright notice (`vendor/LICENSE.ggml`).

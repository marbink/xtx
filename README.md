# xtx

`xtx` is a single-GPU LLM inference engine for the AMD Radeon RX 7900 XTX (RDNA3, `gfx1100`).
It uses Rust for the host runtime and HIP C++ for the GPU kernels.
It includes an OpenAI-compatible HTTP server (`llama-server` CLI style) and a live `/stats` dashboard.

## Supported Models

`xtx` finds the model through the GGUF architecture in a model registry (`src/models/mod.rs`).
The registry has three entries in two model families:

| GGUF architecture | Model | Family | Status |
| --- | --- | --- | --- |
| `qwen4exp` | **Qwen4-35B-A3B**, GGUF `UD-IQ3_XXS` | Qwen4 | The main model. Continuous batching for 1 to 4 sequences, MTP speculative decoding, tool calls. |
| `llama` | **Llama-3.2-1B-Instruct**, GGUF `Q8_0` | dense | The validation model of the dense family. Single slot. No tool calls. |
| `muse-glimmer` | **Muse-Glimmer-1.5-30B**, GGUF `UD-IQ3_XXS` | dense | Single slot. No tool calls. No reasoning split in the server output. |

Qwen4 uses Gated DeltaNet layers, sparse attention (QSA), 256-expert MoE, 4 hyper-connection streams, an SSD PLE table, and one MTP draft layer.
The default is `-np 1`.

The dense family has one module for decoder-only models with standard attention (`src/models/dense/`).
Muse-Glimmer adds window attention (window 2048 on 39 of 52 layers, with a KV ring), global layers without RoPE, QK-norm, an attention gate, post norms, and a soft cap on the logits.
The dense models use the core GEMV and GEMM kernels and their own kernels in `kernels/models/dense/`.
We compare the dense models with the reference llama.cpp build (KL of the logits and greedy text).

## Current Performance (`Qwen4-35B-A3B-UD-IQ3_XXS`)

We measured all values on one RX 7900 XTX with ROCm 10.2.0.
The tests use the default hybrid KV cache (`-ctk f16 -ctv q8_0`), `--ple on`, `--ub 2048`, and `--mtp 2`.
With a single slot (`-np 1`, `ctx 131072`), `xtx` uses `~19.4 GiB` of VRAM in `decode-bench` and `19,756 MiB` in `xtx serve`.
With three concurrent slots (`-np 3`, `--kv-pool-tokens 163840`, `--cache-ram 2048`), `xtx serve` uses `20,602 MiB` of VRAM (`20,609 MiB` peak).
The benchmark suite (`./tools/bench_suite.sh`) uses a 110k-token stream with zero duplicate 32-grams.
Every speculative decode run produces the exact same tokens as plain greedy decode.

| Workload | Warm PP (tok/s) | Plain TG (tok/s) | MTP2 TG (tok/s) | MTP2 ms/round | Draft acc |
| --- | ---: | ---: | ---: | ---: | ---: |
| Short — 4 fresh prompts (`prose`, `code`, `reason`, `json`, 256 tok × 3) | — | **193.7** | **329.4** *(280.1–359.0)* | **7.20** *(7.17–7.25)* | **69.0%** |
| 4k (`4096`, `ctx 8192`) | **8031.4** | — | — | — | — |
| 32k (`32768`, `ctx 40960`, unique prefix + fresh question, 128 tok × 2) | **7566.5** | **167.6** | **267.6** | **7.92** | **56.7%** |
| 96k (`98304`, `ctx 131072`, unique prefix + fresh question, 128 tok × 2) | **7296.4** | **165.1** | **274.4** | **8.24** | **64.0%** |
| Multi-turn live coding (`xtx serve`, pure defaults: hybrid KV, `MTPa3`, adaptive draft vocab, SuffixDecoding `D=7`) | — | — | **411.8** *(353.7–520.2)* | *(TTFT 109.4 ms/turn)* | **84.8%** |

`MTP2 ms/round` measures pure engine latency per speculative round, independent of per-prompt greedy acceptance variance.

### Dense Models (single slot, no speculative decoding)

We measured these values on one RX 7900 XTX with the batched prefill (`--ub 512`) and an f16 KV cache.
`Decode` is the plain greedy decode speed after the prompt.
The dense kernels are not tuned yet.

| Model | Depth | Warm PP (tok/s) | Decode (tok/s) | KL against llama.cpp |
| --- | ---: | ---: | ---: | ---: |
| Llama-3.2-1B-Instruct Q8_0 | 4096 | 6483 | 265 | 0.00037 |
| Llama-3.2-1B-Instruct Q8_0 | 32768 | 788 | 86.6 | — |
| Muse-Glimmer-1.5-30B UD-IQ3_XXS | 4096 | 729 | 35.6 | 0.00038 |
| Muse-Glimmer-1.5-30B UD-IQ3_XXS | 32768 | 321 | 22.9 | — |

### Concurrent Serving (`-np 3`, Batched MTP, `160k` KV Pool)

Measured live against `xtx serve` (`-np 3 --kv-pool-tokens 163840 --prefill-chunk 1024 --cache-ram 2048`):

| Scenario | Concurrency (`S`) | Aggregate TG (tok/s) | Mean Stream TG (tok/s) | Max TTFT (ms) | Max ITL p95 (ms) | Parity vs `-np 1` |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `c1_s2_short` | 2 | **317.7** | **181.4** | 127.1 | 13.23 | PASS |
| `c2_s3_short` | 3 | **423.6** | **150.3** | 89.3 | 12.68 | PASS |
| `c3_s3_shared_prefix` | 3 | **401.6** | **145.1** | 127.4 | 12.91 | PASS |
| `c4_s3_mixed_long_short` | 3 | **274.4** | **165.2** | 140.2 | 13.05 | PASS |
| `c5_s3_tools_cancel` | 3 | **226.0** | **190.9** | 237.3 | 42.65 | PASS |

- All concurrent slots produce **100%** bit-exact greedy and seeded-sampled outputs compared to `-np 1`.
- When only one slot is active (`S == 1`), `xtx serve` switches to the single-slot `MTPa3 + SuffixDecoding` fast path (`321.1 tok/s` mean TG, `456.8 ms` mean TTFT across the 11 deterministic streaming probes).
- `BatchSpec` schedules `nd = 2` drafts per active slot at `S = 2` and `nd = 1` at `S = 3..4` within `BMAX = 8`.
- Host-RAM swap offload passes `--stress-swap` (`3 × 64k` tokens inside a `131072`-token pool, `swap_out=2`, `swap_in=2`, `recompute=1`, `0` errors).

### KV Cache Formats (`ctx 131072`)

We tested all KV formats at 32k and 96k with fused sparse prefill (`XTX_Q4_FDXFUSE=1`) and fused decode prep (`XTX_Q4_QSAFUSE=1`).
We measured quality at 32k over 256 tokens with `xtx q4-forward`.

| KV Mode | Flags | 131k KV VRAM | 32k / 96k Warm PP | 32k / 96k MTP2 TG | 32k PPL (`ΔPPL`) | Mean KL | Top-1 Match |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **FP16** | `-ctk f16 -ctv f16` | 2816 MB | 7296 / 6963 tok/s | 293.0 / 240.6 tok/s | 7.5855 *(ref)* | — | 100.0% |
| **Hybrid K f16 + V q8_0 (default)** | `-ctk f16 -ctv q8_0` | **2156 MB** *(-660 MB)* | 7212 / **7094** tok/s | **299.6** / **261.8** tok/s | **7.5399** *(-0.046)* | 0.0116 | 96.5% |
| **Full Q8_0 (Hadamard)** | `-ctk q8_0 -ctv q8_0` | **1496 MB** *(-1320 MB)* | 7119 / 6887 tok/s | 259.8 / 257.2 tok/s | **7.5419** *(-0.044)* | **0.0102** | **97.3%** |

Measured hardware limits on `gfx1100`:
- DRAM read ceiling: 917 GB/s
- FP16 WMMA peak: 115–122 TFLOP/s
- `hipGraph` launch cost: 2.7–3.8 µs

## Architecture

### Decode (`kernels/core/gemv.hip`, `kernels/models/qwen4/q4.hip`)

- Wave32 `v_dot4_i32_iu8` GEMVs run batch-1 decode and batch 2–8 verify at 690–890 GB/s on large matrices.
- Single-launch kernels fuse the hyper-connection mixer and router (`XTX_Q4_HCFUSE`, `XTX_Q4_MIXV`).
- One fused kernel runs routed and shared MoE experts (`XTX_Q4_MOEFUSE`).
- Register-resident GDN kernels fuse `ssm_beta_alpha` and prefetch weights into the Infinity Cache (`XTX_Q4_GDNPF`, `XTX_Q4_ATTPF`, `XTX_Q4_ABFUSE`).
- `xtx serve` pre-captures all active `hipGraph` objects at startup (`Spec::warmup` and `Decoder::warmup`) to prevent first-turn stalls.
- A fast decode path handles single trailing prompt tokens (`XTX_Q4_LAST_DEC=1`), reducing multi-turn TTFT by 15–34%.
- Fused `attn_idx_prep` kernels (`XTX_Q4_QSAFUSE`) run on `f16/f16`, hybrid `f16/q8_0`, and `q8_0/q8_0` caches with a pool-contiguous 4-key layout.
- Exact speculative decoding combines calibrated adaptive `MTPa3`, SuffixDecoding (`XTX_Q4_NGRAM`, `XTX_Q4_SUFFIX`, up to 7 draft tokens on matches >= 8 tokens), and an adaptive prompt-mixed draft vocabulary (`src/core/spec/adapt.rs`).
- A 16-thread `preadv2` pool reads the 10.7 GiB SSD PLE table and overlaps row gathers with per-draft GPU steps (`XTX_Q4_PLE_PIPE=1`).

### Prefill (`kernels/core/gemm.hip`, `kernels/models/qwen4/attn_q4.hip`, `prefill_q4.hip`, `big4.hip`, `q4.hip`)

- RDNA3 FP16 WMMA GEMMs use software-pipelined K-loops (`XTX_Q4_GEMM_PIPE=1`), fast packed-f16 dequantisation (`XTX_Q4_DEQ_FAST`), fused SwiGLU epilogues (`XTX_Q4_SWIGLU_EPI`), and FP16 outputs (`XTX_Q4_F16EPI=all`).
- Persistent work-stealing MoE WMMA uses 2 tile buckets (`BM=128` and `BM=64`) in LPT order (`XTX_Q4_MOE_PERSIST`, `XTX_Q4_MOE_LPT`).
- The hyper-connection residual stream uses FP16 storage with 16-byte loads and stores (`XTX_Q4_HC_F16`).
- Prefill uses balanced 8-token FP16 GDN pre-conv (`XTX_Q4_GDN_PRE8H`), a two-stage parallel WY WMMA GDN scan (`XTX_Q4_GDN_WY=1`), and BF16 WMMA for router, `ple_kv`, and `idx_proj` (`XTX_Q4_WMMAF=2`).
- Prefill PLE gather deduplicates repeated rows within each chunk, sorts reads by file offset across 16 work-stealing threads, and overlaps chunk 0 with layer 0 using pinned async H2D (`XTX_Q4_PLE_PF=1`).
- Sparse prefill attention uses a single-pass fused selection-list kernel with wave-local `expf`, double-buffered LDS, and pool-contiguous KV tiles (`XTX_Q4_PFSEL=2048`, `XTX_Q4_FDXFUSE=1`), 3-pass radix top-k (`XTX_Q4_SEL3`), and FP16 WMMA indexer scoring (`XTX_Q4_IDX_WMMA=1`).
- A 16-slot per-layer raw indexer ring (`44 KB` total) and default-aware FP16 prefill scratch (`453 MB` at `ub 2048`) keep memory use low.

### Continuous Batching and Paged KV (`kernels/models/qwen4/paged.hip`, `src/core/kvpool.rs`, `src/models/qwen4/model/batch.rs`)

- A dynamic 64-token physical page pool (`KvPool`) manages shared KV and QSA indexer caches across `1..=4` slots with automatic 64-token Copy-on-Write (`CoW`) prefix sharing.
- `BatchDecoder` and `BatchSpec` pre-capture multi-slot `hipGraph` objects indexed by fixed `BatchMeta` pointers to run concurrent plain decode or batched speculative decode across active slots.
- Dedicated multi-slot HIP kernels in `kernels/models/qwen4/paged.hip` execute parallel GDN state scans `(32, S)` and replays, per-slot PLE rings, per-slot sampling/penalty histories, and batched MTP draft/ingest steps.
- An iteration-level scheduler in `src/models/qwen4/serve.rs` interleaves `--prefill-chunk` prefill steps with active decode steps, and evicts idle or victim slot state to pinned host RAM (`--cache-ram`) or recomputes on demand when VRAM pages are exhausted.

### Server (`xtx serve`)

- Supported endpoints: `/v1/chat/completions`, `/v1/completions`, `/completion`, `/tokenize`, `/detokenize`, `/apply-template`, `/health`, `/stats`, `/stats.json`, `/v1/models`, `/props`, and `/slots`.
- `/slots` and `/stats` expose per-slot active states, KV pool allocation, shared CoW pages, host-RAM swap counts, and batch-size histograms.
- The server includes VRAM anchor snapshots, a pinned host-RAM prompt cache (`--cache-ram`, `17.5 KB/tok`), a `llama.cpp`-compatible sampler, a BPE tokenizer, a GBNF tool-call grammar, and tool-text control-token protection.
- A built-in GPU profiler writes JSON traces (`--profile F.json`) and prints summaries (`xtx prof-summary`).

## Quick Start

### Docker

The [Dockerfile](Dockerfile) compiles all HIP kernels (`gfx1100`, ROCm 10.2.0) and the Rust release binary.

1. Keep both Qwen4 GGUF shards in the same directory. The second shard contains the PLE table.
2. Build the Docker image:
   ```sh
   docker build -t xtx:latest .
   ```
3. Start the server container (CLI default is `-np 1`; pass `-np 3` for concurrent serving):
   ```sh
   docker run -d --name qwen4 \
     --device /dev/kfd --device /dev/dri --group-add video --group-add render \
     -p 8080:8080 \
     -v /path/to/models:/models:ro -v xtx-state:/state \
     xtx:latest serve \
     -m /models/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf \
     --alias Qwen4-35B-A3B-UD-IQ3_XXS --host 0.0.0.0 --port 8080 \
     -c 131072 -np 3 --kv-pool-tokens 163840 --prefill-chunk 1024 -ub 2048 -b 2048 --jinja \
     --spec-type draft-mtp --spec-draft-n-max 3 --mtp-adaptive on \
     -ctk f16 -ctv q8_0 \
     --cache-ram 2048 --budget-mb 23500
   ```
4. Check `/health` for readiness and open `/stats` for live telemetry.

### Development Build

Requirements: Linux with `amdgpu` and KFD, Docker, a ROCm dev image with `hipcc` (`XTX_IMAGE` in [tools/env.sh](tools/env.sh)), and a Rust toolchain in `./rust-home`.

1. Compile the HIP kernels and the Rust binary:
   ```sh
   ./build.sh
   ```
2. Show the server flags or CLI subcommands:
   ```sh
   ./run.sh ./target/release/xtx serve --help
   ./run.sh ./target/release/xtx
   ```

## Environment Overrides

All active optimisations are enabled by default.
Set an environment variable to change or disable a feature:

| Variable | Default | Function |
| --- | --- | --- |
| `XTX_Q4_HC_F16` | `1` | Use FP16 for the prefill residual stream `R` (`0` = FP32) |
| `XTX_Q4_MOE_PERSIST` | `1` | Use 2-bucket (`128/64`) persistent work-stealing MoE WMMA (`0` = grid tiles) |
| `XTX_Q4_MOE_LPT` | `1` | Sort persistent MoE tiles by descending size (`0` = expert order) |
| `XTX_Q4_FDXFUSE` | `1` | Use single-pass fused sparse prefill attention (`0` = two-pass path) |
| `XTX_Q4_PFSEL` | `2048` | Start selection-list sparse prefill attention at this token depth (`off` = mask path) |
| `XTX_Q4_QSAFUSE` | `1` | Fuse `attn_prep` and `idx_prep` in decode, verify, and ingest (`0` = separate launches) |
| `XTX_Q4_GDN_PRE8H` | `1` | Use balanced 8-token FP16 GDN pre-conv (`0` = legacy 1-token kernel) |
| `XTX_Q4_GDN_WY` | `1` | Use two-stage parallel WY WMMA GDN prefill scan (`0` = single-stage `gdn_scan_c`) |
| `XTX_Q4_IDX_WMMA` | `1` | Use FP16 WMMA prefill indexer scoring (`0` = VALU `idx_score5`, `2` = 2-pass `hi+lo`) |
| `XTX_Q4_PLE_PIPE` | `1` | Stream per-draft `hipGraph` steps and overlap PLE host gather with drafting (`0` = legacy) |
| `XTX_Q4_PLE_PF` | `1` | Use parallel deduplicated offset-sorted prefill PLE gather with Layer-0 overlap (`0` = legacy) |
| `XTX_Q4_LAST_DEC` | `1` | Run single trailing prompt tokens through `Decoder::step` instead of batched prefill (`0` = off) |
| `XTX_Q4_SUFFIX` | `1` | Use SuffixDecoding 32-token chain and cross-turn ring (`0` = basic n-gram) |
| `XTX_Q4_SUFFIX_MINEXT` | `8` | Minimum suffix match length to draft up to 7 tokens (`BMAX=8`) |
| `XTX_Q4_NGRAM` | `1` | Enable prompt-lookup speculative drafting (`0` = MTP only) |
| `XTX_Q4_F16EPI` | `all` | Write FP16 GEMM outputs for GDN `qkvz`, HC gate, and MoE down (`0` = FP32) |
| `XTX_GDN_CHUNK` | `on` | Use 32-token WMMA chunked GDN prefill scan (`0` = exact sequential scan) |
| `XTX_Q4_WMMAF` | `2` | Use BF16 WMMA for router, `ple_kv`, and `idx_proj` (`0` = scalar FP32) |
| `XTX_Q4_PAGED_KV` | `off` (`on` if `-np >= 2`) | Enable dynamic 64-token Paged KV pool (`1` = on, `0` = contiguous fallback) |
| `XTX_Q4_BATCH_MTP` | `1` | Enable concurrent multi-slot batched MTP speculative decoding (`0` = plain `BatchDecoder`) |
| `XTX_Q4_BATCH_MTP_ND` | *(auto)* | Override concurrent `BatchSpec` draft count (`1` or `2`; default `2` at `S=2`, `1` at `S=3..4`) |

## Limitations

- `xtx` targets `gfx1100` only. It supports only the three models in "Supported Models".
- The server supports up to 4 concurrent slots for Qwen4 (`-np 1..=4`, default `-np 1`). The dense models support one slot.
- The dense models do not support tool calls. The server refuses a request with `tools` (status 400).
- For Muse-Glimmer, the server does not split the reasoning (`to=self`) from the answer (`to=user`). The `content` field contains the text of all messages.
- The dense prefill attention reads the full history for each token. Thus the prefill speed decreases at long contexts (Muse-Glimmer: 102 s TTFT at 32k).
- For Muse-Glimmer, the server keeps the full KV cache on all layers (no KV ring). This uses approximately 1.3 GB more VRAM at 32k.
- `xtx` does not support vision input.
- The server handles `tool_choice: required` as `auto` and does not support `response_format` JSON-schema output.
- At `ctx 131072` with default hybrid KV, Qwen4 uses `19,756 MiB` of VRAM at `-np 1` (`20,602 MiB` at `-np 3` with a `160k` KV pool) and `10.7 GiB` of SSD storage for the PLE shard.

## Repository Layout and Acknowledgements

- `src/core/` contains the Rust host parts that do not depend on a model: the model traits and the generic decode-graph driver (`engine.rs`), the HIP loader, the GGUF reader, the GEMV and GEMM launchers, the paged KV allocator, the tokenizer, the grammar, the output parser and the chat format trait, the draft policies, the HTTP server, the `/stats` UI, the profiler and the core switches (`opts.rs`). Some of these files still contain Qwen4 parts.
- `src/models/mod.rs` contains the model registry. The CLI and `xtx serve` use the GGUF architecture to find the model in this registry.
- `src/models/dense/` contains the dense family: the shared engine (the hyperparameters and the tensor map, the weight plan, the forward pass with the batched prefill, the model commands `dense-forward`, `generate`, `decode-bench`, and the server glue) and one sub-module per model (`llama/`, `muse/`).
- `manifests/<name>.manifest` lists all files and lines of one model. `tools/model_remove_check.sh <name>` deletes the model in a temporary copy and builds and tests the rest.
- `src/models/qwen4/` contains the Qwen4 model: the registry entry (`mod.rs`), the trait implementations (`model/engine.rs`), the hyperparameters, the fixed shapes (`consts.rs`), the `XTX_Q4_*` switches (`opts.rs`), the weight plan (`model/weights.rs`), the forward pass, the speculative and multi-slot decoders, the PLE gather, the chat template, the tool grammar and the server engine.
- `kernels/` has the HIP C++ kernels. `lib/` has templates. `core/` has the kernels that do not depend on a model (`gemv`, `gemm`, `dequant`, `sample`, `prof`). `models/qwen4/` has the Qwen4 kernels (`q4`, `big4`, `paged`, `attn_q4`, `prefill_q4`). `models/dense/common/` has the dense kernels (`dense`). `models/dense/muse/` has the Muse-Glimmer kernels (`dense_muse`). `build.list` names the code objects.
- `vendor/ggml-common.h` and the tokenizer, chat, grammar, and quantisation rules follow [ggml / llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT License, see [vendor/LICENSE.ggml](vendor/LICENSE.ggml)).
- AI models wrote all code in this repository: Opus 5.5, Sonnet 5.5, and Gemini Neon.

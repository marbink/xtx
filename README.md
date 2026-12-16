# xtx

`xtx` is a single-GPU LLM inference engine for the AMD Radeon RX 7900 XTX (RDNA3, `gfx1100`).
It uses Rust for the host runtime and HIP C++ for the GPU kernels.
It includes an OpenAI-compatible HTTP server (`llama-server` CLI style) and a live `/stats` dashboard.

## Supported Model

`xtx` runs **Qwen4-35B-A3B** (`qwen4exp`) in mixed-quantisation GGUF `UD-IQ3_XXS` format at batch size 1.
The model uses Gated DeltaNet layers, sparse attention (QSA), 256-expert MoE, 4 hyper-connection streams, an SSD PLE table, and one MTP draft layer.

For the full technical specification, read [docs/QWEN4.md](docs/QWEN4.md).
For the optimization roadmap and A/B evaluation log, read [docs/OPTIMIZATION_IDEAS.md](docs/OPTIMIZATION_IDEAS.md).

## Current Performance (`Qwen4-35B-A3B-UD-IQ3_XXS`)

We measured all values on one RX 7900 XTX with ROCm 10.2.0.
The tests use the default hybrid KV cache (`-ctk f16 -ctv q8_0`), `--ple on`, `--ub 2048`, and `--mtp 2`.
At `ctx 131072`, the engine uses about 19.4 GB of VRAM in `decode-bench` and about 19.7 GB in `xtx serve`.
The benchmark suite (`./tools/bench_suite.sh`) uses a 110k-token stream with zero duplicate 32-grams.
Every speculative decode run produces the exact same tokens as plain greedy decode.

| Workload | Warm PP (tok/s) | Plain TG (tok/s) | MTP2 TG (tok/s) | MTP2 ms/round | Draft acc |
| --- | ---: | ---: | ---: | ---: | ---: |
| Short — 4 fresh prompts (`prose`, `code`, `reason`, `json`, 256 tok × 3) | — | **193.1** | **329.3** *(280–359)* | **7.21** *(7.17–7.25)* | **69.0%** |
| 4k (`4096`, `ctx 8192`) | **7985** | — | — | — | — |
| 32k (`32768`, `ctx 40960`, unique prefix + fresh question, 128 tok × 2) | **7509** | **164.4** | **261.8** | **8.10** | **56.7%** |
| 96k (`98304`, `ctx 131072`, unique prefix + fresh question, 128 tok × 2) | **7202–7293** | **164.2** | **274.1** | **8.24** | **64.0%** |
| Multi-turn live coding (`xtx serve`, pure defaults: hybrid KV, `MTPa3`, adaptive draft vocab, SuffixDecoding `D=7`) | — | — | **408.0** *(346–518; warm pass 560+)* | *(TTFT 115 ms/turn)* | **84.8%** |

`MTP2 ms/round` measures pure engine latency per speculative round, independent of per-prompt greedy acceptance variance.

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

### Decode (`kernels/gemv.hip`, `kernels/q4.hip`)

- Wave32 `v_dot4_i32_iu8` GEMVs run batch-1 decode and batch 2–8 verify at 690–890 GB/s on large matrices.
- Single-launch kernels fuse the hyper-connection mixer and router (`XTX_Q4_HCFUSE`, `XTX_Q4_MIXV`).
- One fused kernel runs routed and shared MoE experts (`XTX_Q4_MOEFUSE`).
- Register-resident GDN kernels fuse `ssm_beta_alpha` and prefetch weights into the Infinity Cache (`XTX_Q4_GDNPF`, `XTX_Q4_ATTPF`, `XTX_Q4_ABFUSE`).
- `xtx serve` pre-captures all active `hipGraph` objects at startup (`Spec::warmup` and `Decoder::warmup`) to prevent first-turn stalls.
- A fast decode path handles single trailing prompt tokens (`XTX_Q4_LAST_DEC=1`), reducing multi-turn TTFT by 15–34%.
- Fused `attn_idx_prep` kernels (`XTX_Q4_QSAFUSE`) run on `f16/f16`, hybrid `f16/q8_0`, and `q8_0/q8_0` caches with a pool-contiguous 4-key layout.
- Exact speculative decoding combines calibrated adaptive `MTPa3`, SuffixDecoding (`XTX_Q4_NGRAM`, `XTX_Q4_SUFFIX`, up to 7 draft tokens on matches >= 8 tokens), and an adaptive prompt-mixed draft vocabulary (`src/adapt.rs`).
- A 16-thread `preadv2` pool reads the 10.7 GiB SSD PLE table and overlaps row gathers with per-draft GPU steps (`XTX_Q4_PLE_PIPE=1`).

### Prefill (`kernels/prefill.hip`, `kernels/big4.hip`, `kernels/q4.hip`)

- RDNA3 FP16 WMMA GEMMs use software-pipelined K-loops (`XTX_Q4_GEMM_PIPE=1`), fast packed-f16 dequantisation (`XTX_Q4_DEQ_FAST`), fused SwiGLU epilogues (`XTX_Q4_SWIGLU_EPI`), and FP16 outputs (`XTX_Q4_F16EPI=all`).
- Persistent work-stealing MoE WMMA uses 2 tile buckets (`BM=128` and `BM=64`) in LPT order (`XTX_Q4_MOE_PERSIST`, `XTX_Q4_MOE_LPT`).
- The hyper-connection residual stream uses FP16 storage with 16-byte loads and stores (`XTX_Q4_HC_F16`).
- Prefill uses balanced 8-token FP16 GDN pre-conv (`XTX_Q4_GDN_PRE8H`), a two-stage parallel WY WMMA GDN scan (`XTX_Q4_GDN_WY=1`), and BF16 WMMA for router, `ple_kv`, and `idx_proj` (`XTX_Q4_WMMAF=2`).
- Prefill PLE gather deduplicates repeated rows within each chunk, sorts reads by file offset across 16 work-stealing threads, and overlaps chunk 0 with layer 0 using pinned async H2D (`XTX_Q4_PLE_PF=1`).
- Sparse prefill attention uses a single-pass fused selection-list kernel with wave-local `expf`, double-buffered LDS, and pool-contiguous KV tiles (`XTX_Q4_PFSEL=2048`, `XTX_Q4_FDXFUSE=1`), 3-pass radix top-k (`XTX_Q4_SEL3`), and FP16 WMMA indexer scoring (`XTX_Q4_IDX_WMMA=1`).
- A 16-slot per-layer raw indexer ring (`44 KB` total) and default-aware FP16 prefill scratch (`453 MB` at `ub 2048`) keep memory use low.

### Server (`xtx serve`)

- Supported endpoints: `/v1/chat/completions`, `/v1/completions`, `/completion`, `/tokenize`, `/detokenize`, `/apply-template`, `/health`, `/stats`, `/stats.json`, `/v1/models`, `/props`, and `/slots`.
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
3. Start the server container:
   ```sh
   docker run -d --name qwen4 \
     --device /dev/kfd --device /dev/dri --group-add video --group-add render \
     -p 8080:8080 \
     -v /path/to/models:/models:ro -v xtx-state:/state \
     xtx:latest serve \
     -m /models/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf \
     --alias Qwen4-35B-A3B-UD-IQ3_XXS --host 0.0.0.0 --port 8080 \
     -c 131072 -ub 2048 -b 2048 -np 1 --jinja \
     --spec-type draft-mtp --spec-draft-n-max 3 --mtp-adaptive on \
     -ctk f16 -ctv q8_0 \
     --cache-ram 1024 --budget-mb 23500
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

## Limitations

- `xtx` targets `gfx1100` only and supports only **Qwen4-35B-A3B** (`qwen4exp`, `UD-IQ3_XXS` GGUF).
- The server uses one active slot (`-np 1`) and queues concurrent requests.
- The server handles `tool_choice: required` as `auto` and does not support `response_format` JSON-schema output.
- At `ctx 131072` with default hybrid KV, Qwen4 uses about 19.4 GB of VRAM in `decode-bench`, about 19.7 GB in `xtx serve`, and 10.7 GiB of SSD storage for the PLE shard.

## Repository Layout and Acknowledgements

- `src/` contains the Rust host runtime, GGUF reader, HIP loader, model and speculative drivers, HTTP server, `/stats` UI, tokenizer, chat template, grammar, and profiler.
- `kernels/` contains the HIP C++ kernels (`gemv.hip`, `prefill.hip`, `q4.hip`, `big4.hip`, `dequant.hip`, `prof.hip`).
- `vendor/ggml-common.h` and the tokenizer, chat, grammar, and quantisation rules follow [ggml / llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT License, see [vendor/LICENSE.ggml](vendor/LICENSE.ggml)).
- AI models wrote all code in this repository: Opus 5.5, Sonnet 5.5, and Gemini Neon.

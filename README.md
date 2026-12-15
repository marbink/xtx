# xtx

Single-GPU LLM inference engine for the **AMD Radeon RX 7900 XTX (RDNA3, `gfx1100`)** written in Rust + HIP C++, with an OpenAI-compatible server (`llama-server`-style CLI) and live `/stats` dashboard.

Supported model (mixed-quantisation GGUF `UD-IQ3_XXS`, batch size 1):
- **Qwen4-35B-A3B** (`qwen4exp`) — hybrid Gated DeltaNet + sparse attention (QSA), 256-expert MoE, 4 hyper-connection streams, SSD PLE table, MTP head.

Detailed design notes: [docs/QWEN4.md](docs/QWEN4.md) and [DESIGN.md](DESIGN.md).

## Current Performance (`Qwen4-35B-A3B-UD-IQ3_XXS`)

Measured on one RX 7900 XTX (`ROCm 10.2.0`, default hybrid KV `-ctk f16 -ctv q8_0`, `--ple on --ub 2048 --mtp 2`, ~19.4 GB VRAM in `decode-bench` / ~19.7 GB in `xtx serve` at `ctx 131072`) with the reproducible zero-duplicate benchmark suite (`./tools/bench_suite.sh`, 0 duplicate 32-grams across 110k tokens). Every speculative run is bit-identical to plain greedy decoding.

| Depth / Workload | Warm PP (tok/s) | Plain TG (tok/s) | MTP2 TG (tok/s) | Draft acc |
| --- | ---: | ---: | ---: | ---: |
| Short — 4 fresh prompts (`prose` / `code` / `reason` / `json`, 256 tok × 3) | — | **192.2** | **330.2** *(300–356)* | **69.9%** |
| 4k (`4096`, `ctx 8192`) | **7512** | — | — | — |
| 32k (`32768`, `ctx 40960`, unique prefix + fresh question, 128 tok × 2) | **7421** | **167.4** | **295.5** | **70.8%** |
| 96k (`98304`, `ctx 131072`, unique prefix + fresh question, 128 tok × 2) | **7094** | **162.9** | **261.8** | **59.3%** |
| Multi-turn live coding (`xtx serve`, pure defaults: hybrid KV + `MTPa3` + adaptive draft vocab + SuffixDecoding) | — | — | **410.4** *(344–524)* | **87.5%** |

### KV Cache Formats (`ctx 131072`, all fused `q4b_fdxs_sel1_fused_{hh,hq,qq}` + `QSAFUSE=1`)

Measured at 32k / 96k (`ctx 131072`, `--ple on --ub 2048 --mtp 2`, `--pp-reps 3`, `--runs 2 --n 128`) with 32k quality evaluated over 256 tokens (`q4-forward`):

| KV Mode | Flags | 131k KV VRAM | 32k / 96k Warm PP | 32k / 96k MTP2 TG | 32k PPL (`ΔPPL`) | Mean KL | Top-1 Match |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **FP16** | `-ctk f16 -ctv f16` | 2816 MB | 7296 / 6963 tok/s | 293.0 / 240.6 tok/s | 7.5855 *(ref)* | — | 100.0% |
| **Hybrid K f16 + V q8_0 (default)** | `-ctk f16 -ctv q8_0` | **2156 MB** *(-660 MB)* | 7212 / **7094** tok/s | **299.6** / **261.8** tok/s | **7.5399** *(-0.046)* | 0.0116 | 96.5% |
| **Full Q8_0 (Hadamard)** | `-ctk q8_0 -ctv q8_0` | **1496 MB** *(-1320 MB)* | 7119 / 6887 tok/s | 259.8 / 257.2 tok/s | **7.5419** *(-0.044)* | **0.0102** | **97.3%** |

Hardware ceilings on `gfx1100`: 917 GB/s measured read ceiling, 115–122 TFLOP/s FP16 WMMA peak, 2.7–3.8 µs hipGraph launch cost.

## Architecture & Active Optimizations

- **Decode (`gemv.hip`, `q4.hip`)**
  - Wave32 `v_dot4_i32_iu8` GEMVs (batch-1 and fused batch 2–5 verify), reading 690–890 GB/s on large matrices.
  - Fused single-launch hyper-connection mixer + router (`XTX_Q4_HCFUSE`, `XTX_Q4_MIXV`), fused routed + shared MoE (`XTX_Q4_MOEFUSE`), register-resident GDN + `ssm_beta_alpha` with Infinity Cache weight prefetch (`XTX_Q4_GDNPF`, `XTX_Q4_ATTPF`, `XTX_Q4_ABFUSE`).
  - Whole speculative round (draft, verify, sample, accept, GDN rollback replay) pre-captured at startup into `hipGraph`s (zero first-turn capture stall); fused `q4_attn_idx_prep` / `q4v_attn_idx_prep` / `q4v_ingest_kv_idx_prep` across `f16`, hybrid `K f16 + V q8_0`, and `q8_0/q8_0`.
  - Exact **MTP2 / calibrated adaptive MTPa3 + SuffixDecoding** (`XTX_Q4_NGRAM`, `XTX_Q4_SUFFIX`) + **adaptive prompt-mixed draft vocabulary** (`src/adapt.rs`, persisted in `/state/draft_vocab.counts`, on-GPU `gather_rows` rebuild in `0.39 ms`).
  - Overlapped SSD PLE `preadv2` reader pool (`10.7 GiB` table) running concurrently with early GPU kernels.
- **Prefill (`prefill.hip`, `big4.hip`, `q4.hip`)**
  - RDNA3 FP16 WMMA GEMMs with software-pipelined K-loops (`XTX_Q4_GEMM_PIPE=1`), fast packed-f16 dequant (`XTX_Q4_DEQ_FAST`), fused SwiGLU epilogues (`XTX_Q4_SWIGLU_EPI`), and FP16 outputs for DRAM-bound consumers (`XTX_Q4_F16EPI=all`).
  - Adaptive 2-bucket (`BM=128/64`) LPT-sorted persistent work-stealing MoE WMMA (`XTX_Q4_MOE_PERSIST`, `XTX_Q4_MOE_LPT`).
  - FP16 hyper-connection residual stream `R` with 16-byte vectorised loads/stores (`XTX_Q4_HC_F16`).
  - Balanced 8-token/WG FP16 GDN pre-conv (`XTX_Q4_GDN_PRE8H`), chunked 32-token WMMA GDN scan (`XTX_GDN_CHUNK`), BF16 WMMA router/`ple_kv`/`idx_proj` (`XTX_Q4_WMMAF=2`), single-pass fused selection-list sparse attention (`XTX_Q4_PFSEL=2048`, `XTX_Q4_FDXFUSE=1`), 3-pass radix top-k (`XTX_Q4_SEL3`), and XOR-swizzled FP16 WMMA indexer scoring (`XTX_Q4_IDX_WMMA=1`).
  - Compact 8-slot per-layer raw indexer ring (`idxr`, `22 KB` instead of `352 MB` at `ctx 131072`, reducing host RAM prompt cache to `17.5 KB/tok`) and default-aware FP16 prefill scratch allocation (`453 MB` at `ub 2048`).
- **Server (`xtx serve`)**
  - Endpoints: `/v1/chat/completions` (SSE + non-streaming, reasoning, tool calls, logprobs), `/v1/completions`, `/completion`, `/tokenize`, `/detokenize`, `/apply-template`, `/health`, `/stats`, `/stats.json`, `/v1/models`, `/props`, `/slots`.
  - VRAM anchor snapshots + pinned host-RAM prompt cache (`--cache-ram`), llama.cpp-compatible sampler, BPE tokenizer, GBNF tool-call grammar, and tool-text control-token protection.
  - Built-in GPU profiler (`--profile F.json`, `xtx prof-summary`).

## Quick Start

### Docker

The [Dockerfile](Dockerfile) builds all HIP kernels (`gfx1100`, ROCm 10.2.0) and the Rust release binary with zero host dependencies:

```sh
docker build -t xtx:latest .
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

Keep both Qwen4 GGUF shards in the same directory (the second shard holds the PLE table). `/health` is the health check; `/stats` serves the live telemetry UI.

### Development Build

Requires Linux (`amdgpu`/KFD), Docker, a ROCm dev image with `hipcc` (`XTX_IMAGE` in [tools/env.sh](tools/env.sh) / `tools/env.local.sh`), and a Rust toolchain in `./rust-home`:

```sh
./build.sh                                   # hipcc kernels/*.hip -> .hsaco + cargo build --release
./run.sh ./target/release/xtx serve --help   # server options
./run.sh ./target/release/xtx                # CLI & benchmark subcommands
```

## Main Environment Overrides

All active optimisations are enabled by default and can be toggled individually:

| Variable | Default | Purpose |
| --- | --- | --- |
| `XTX_Q4_HC_F16` | `1` | FP16 prefill hyper-connection residual stream `R` (`0` = f32) |
| `XTX_Q4_MOE_PERSIST` | `1` | 2-bucket (`128/64`) persistent work-stealing MoE WMMA (`0` = grid tiles) |
| `XTX_Q4_MOE_LPT` | `1` | LPT descending-size tile ordering in persistent MoE (`0` = expert order) |
| `XTX_Q4_FDXFUSE` | `1` | Single-pass fused sparse prefill attention, no `po`/`attn_merge_bs` (`0` = legacy) |
| `XTX_Q4_PFSEL` | `2048` | Selection-list sparse prefill attention threshold (`8192` / `off` = mask path) |
| `XTX_Q4_GDN_PRE8H` | `1` | Balanced 8-token/WG FP16 GDN pre-conv + L2-norm (`0` = legacy 1-tok) |
| `XTX_Q4_IDX_WMMA` | `1` | FP16 WMMA prefill indexer (`0` = VALU `idx_score5`, `2` = 2-pass `hi+lo`) |
| `XTX_Q4_SUFFIX` | `1` | SuffixDecoding 32-token chain + cross-turn response ring (`0` = basic n-gram) |
| `XTX_Q4_NGRAM` | `1` | Prompt-lookup speculative drafting (`0` = MTP only) |
| `XTX_Q4_F16EPI` | `all` | FP16 GEMM outputs for `qkvz`, HC gate, and MoE down (`0` = f32) |
| `XTX_GDN_CHUNK` | `on` | 32-token WMMA chunked GDN prefill scan (`0` = exact sequential) |
| `XTX_Q4_WMMAF` | `2` | BF16 WMMA for router, `ple_kv`, `idx_proj` (`0` = scalar f32) |

## Limitations

- Targets `gfx1100` only; built specifically for **Qwen4-35B-A3B** (`qwen4exp`, `UD-IQ3_XXS` GGUF).
- Single-slot server (`-np 1`); concurrent requests are queued.
- `tool_choice: required` is treated as `auto`; `response_format` JSON-schema output is not implemented.
- Qwen4 at `ctx 131072` (default hybrid `K f16 + V q8_0` KV) uses ~19.4 GB VRAM in `decode-bench` (~19.7 GB in `xtx serve` with 4 VRAM prompt snapshots) and ~10.7 GiB SSD for the PLE shard.

## Layout & Acknowledgements

- `src/` — Rust host, GGUF reader, HIP runtime (`hipGraph`), model/spec drivers, OpenAI server + `/stats`, tokenizer/chat/grammar, profiler.
- `kernels/` — HIP C++ kernels (`gemv.hip`, `prefill.hip`, `q4.hip`, `big4.hip`, `dequant.hip`, `prof.hip`).
- `vendor/ggml-common.h` and the tokenizer/chat/grammar/quantisation semantics follow [ggml / llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT License, see [vendor/LICENSE.ggml](vendor/LICENSE.ggml)).

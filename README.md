# xtx

xtx is an LLM inference engine written for one GPU and one model: the **AMD Radeon RX 7900 XTX (RDNA3, gfx1100)**
running **Qwen3.6-35B-A3B** (`qwen35moe`: hybrid Gated DeltaNet + full attention, 256-expert MoE, built-in MTP head) from
the mixed **UD-IQ3_XXS** GGUF (IQ2_S / IQ3_S / IQ4_XS / Q2_K / Q3_K / Q6_K / Q8_0 tensors). The host side is Rust and the
GPU kernels are HIP C++. It uses MTP speculative decoding and provides an OpenAI-compatible server that accepts
llama-server command lines.

**Status:** research engine. Single GPU, batch 1 (one request at a time, like `llama-server -np 1`), one model family.
On this GPU and model it decodes 1.7-2.1x faster and prefills 1.5-1.9x faster than llama.cpp, and its output is
identical to plain greedy decoding (see [Benchmarks](#benchmarks)). [DESIGN.md](DESIGN.md) has the full engineering notes:
design choices, the measurements behind them, and what was tried and rejected.

## Features

**GGUF loading and quantisation formats**
- mmap GGUF reader. Weights stay in the GGML block layout (no repacking). At load time some tensors are concatenated or
  interleaved so that one launch covers them (QKV+gate, gate/up per expert, router + shared-expert router).
- Bit-exact block decoders (checked against gguf-py) for IQ2_S, IQ3_S, IQ4_XS, Q2_K, Q3_K, Q6_K, Q8_0, F32 and BF16.

**GEMV / GEMM kernels**
- Batch-1 decode GEMV: activations quantised to int8 per 32 (q8_1-style rounding) and multiplied with `v_dot4_i32_iu8`.
  Weight fields are read with unaligned dword/b128 loads, and the kernel shapes are tuned per type. Large GEMVs stream
  at 690-890 GB/s (the measured read ceiling is ~890 GB/s) and run 1.04-1.26x faster per call than llama.cpp's mmvq.
- Batched GEMV for MTP verification (2-5 tokens; 5-token kernels verify 4 drafts in one weight pass). Each weight unit
  is loaded once, and every token's result is **bit-identical** to the batch-1 kernel.
- Routed and shared-expert GEMVs fused into one launch. Pairwise expert dedup inside a verify batch: tokens that route to
  the same expert share one weight stream.
- Prefill GEMM on RDNA3 WMMA (`v_wmma_f32_16x16x16_f16`) with per-group dequantisation into LDS (62-77 TFLOP/s dense),
  plus grouped MoE GEMMs over a device-built expert tile list.

**Gated DeltaNet (linear attention)**
- Fused decode step: conv ring, SiLU, L2 norm, decay/beta, delta rule on the f32 state, gated RMSNorm.
- Verify kernel for B tokens with the state kept in registers, and **rollback without recompute**: a double-buffered
  state plus saved per-token operands, replayed only for the accepted prefix.
- Exact sequential prefill scan. Results are bit-identical for any ubatch split.

**Attention**
- Full attention every 4th layer: head dim 256, partial NEOX RoPE (64 of 256 dims, equivalent to IMRoPE for text), Q/K
  RMSNorm, sigmoid output gate, GQA 8:1 folded into the WMMA N dimension.
- Flash-decode, and a WMMA decode/verify kernel that reads the KV cache once per verify batch, with 4 waves per
  (token, split) (`fdx`) so short contexts are not bound by single-wave latency. Keys past a token's position are masked
  bitwise, so results never depend on stale cache contents.
- WMMA flash-attention prefill with the KV cache in 16x16 tiles (every fragment is 512 contiguous bytes). Context up to
  131072 tokens. **Exact masking**: a two-pass kernel (unchanged hot loop over fully visible blocks, masked tail pass)
  makes every token's result depend only on keys at or before its position, at base speed. Prefill output is therefore
  independent of the ubatch split and of stale KV contents.
- Optional **q8_0 KV cache** (`--kv-type q8_0`, `-ctk`/`-ctv`) using llama.cpp's block semantics and **Hadamard rotation**
  (FWHT-256 for K and Q, FWHT-64 for V).

**MoE**
- Fused residual + RMSNorm + router GEMV + top-8 routing (softmax, renormalise, clamp as llama.cpp) in one launch per
  layer.
- SwiGLU activation folded into the gate/up GEMV launch as a ticketed epilogue (one launch less per layer).
- Combine of the weighted experts and the sigmoid-gated shared expert, fused with the next layer's norm (and its GDN
  alpha/beta projection).
- Optional Infinity Cache prefetch of the next layer's input projection on a side stream (`XTX_PREFETCH`, off by
  default: measured slower).

**MTP speculative decoding**
- Uses the model's own MTP block (nextn layer) as the drafter, with llama.cpp `draft-mtp` semantics. Default: 3 drafts
  per round.
- **Exact verification**: the verify path reproduces batch-1 decode bit for bit, so MTP output equals non-MTP greedy
  output. Sampling preserves the target distribution.
- A whole round (drafts, verify, sample, accept, MTP ingest, GDN replay) is a fixed launch list captured as one
  **hipGraph**. Per round the host does one graph launch and reads a 20-byte result from host-pinned mapped memory.
- Optional variable draft count per round (`--mtp-adaptive on|step`, off by default: measured no gain), with
  `xtx spec-trace` / `xtx mtp-sim` to evaluate policies offline.
- **Reduced draft vocabulary**: the drafts run over a compact LM head of the top-N token ids, while verification still
  uses the full head. The ranking can come from a file (`xtx draft-vocab` builds frequency-ranked id lists from text) or
  be **learned online** (`--draft-adaptive`). In adaptive mode the server counts the ids it emits with exponential decay
  and re-ranks between requests. The compact head is re-gathered on the device in place in about a millisecond, without
  graph re-capture or VRAM growth. The learned counts can be persisted (`--draft-vocab-state`). Offline simulation:
  `xtx draft-vocab-sim`.

**Sampling**
- On the device: repeat/frequency/presence penalties, top-k, top-p, min-p, temperature, then sampling, in llama.cpp's
  default order. Candidates are found by radix select and bitonic sort. The RNG is seeded by seed and position, so
  results are independent of draft acceptance.
- `repeat_last_n` with llama.cpp semantics: any window up to the context, -1 = whole context, 0 = off.

**Tokenizer, chat template, tool calls (llama.cpp-compatible)**
- Port of llama.cpp's BPE tokenizer for the `qwen35` pre-tokenizer (special-token partition, Unicode flag tables). It
  produces the same tokens as llama-server.
- Hand-written equivalent of the GGUF Jinja chat template, plus llama-server's input normalisation. Rendering is
  identical to `/apply-template`.
- Tool-call **grammar**: ports of llama.cpp's json-schema-to-grammar, the Qwen3-Coder PEG-to-GBNF emission and the
  llama-grammar matcher. The lazy grammar is enforced on every emitted token, including inside speculative rounds (the
  round is cut and resampled at the first rejected token).
- Tool-call **output parser** (streaming and final) that matches llama-server's parser state by state.

**OpenAI-compatible server (`xtx serve`)**
- Endpoints: `/v1/chat/completions` (streaming SSE and non-streaming, tool calls, reasoning_content, logprobs),
  `/completion`, `/v1/completions`, `/tokenize`, `/detokenize`, `/apply-template`, `/health`, `/v1/models`, `/props`,
  `/slots`, `/draft-vocab`.
- Prompt cache with **anchor snapshots** (`--anchors`, on by default): snapshots of the recurrent state are keyed by
  their token prefix and taken at anchors (end of the system/tools message, divergence points between requests), from a
  fixed device pool (`--snapshots`, default 4). A request that shares a prefix resumes from the longest live snapshot;
  sequences that are left behind spill to a host-RAM LRU cache (`--cache-ram`, pinned pipelined copies). Resuming is
  bit-identical to prefilling from scratch. Counters in `/slots` and `/health`.
- Client-disconnect cancellation, incremental stop-string search, `max_tokens`, seeds, llama-server-style `timings`
  (including draft statistics).
- `/health` returns 503 while loading. VRAM budget and limit guards (`--budget-mb`, `--vram-limit-mb`), with VRAM
  reported in `/health` and a fixed snapshot pool (no growth over a 300-request soak test). Graceful SIGTERM.
- Accepts llama-server flags (`-m -c -ub -b -ngl -fa -np --jinja --spec-type --spec-draft-n-max -ctk -ctv --cache-ram`
  ...).

**Correctness method**
- Every kernel is checked against numpy/float64 references or gguf-py dequantisation, bit-exact or within a stated
  tolerance.
- Oracle comparisons against llama.cpp: logits and graph tensors from libllama (CPU and GPU), tokenizer and template via
  llama-server, grammar text, allowed-token sets and parser states via libllama-common.
- Bit-identity checks: verify == decode (`spec-check`), batched == batch-1 GEMV, MTP == plain generation, every
  optimisation compared with the previous build (`tools/build_rev.sh`, `tools/opt_gen_ident.sh`).

**Integrated profiler** (`--profile F.json` on `serve`, `generate`, `decode-bench`, `depth-bench`, `spec-check --bench`)
- A one-wave timestamp kernel after every launch, so hipGraphs are kept and the GPU runs at its real clocks (+2.6 us per
  launch, a known fixed cost; rocprofv3 drops the clock to ~1.3 GHz). Attribution per phase, layer, kernel and role, with
  runtime payloads (routed experts, KV position).
- Roofline targets per launch (bytes vs the measured read ceiling, FLOPs vs the measured WMMA peak, `xtx prof-calib`)
  plus a launch-boundary budget; headroom per phase; anomaly detection (variance, siblings, low bandwidth, depth and
  batch scaling).
- Stable JSON (`xtx-prof/1`) with build / ROCm / GPU identity and telemetry; `tools/prof_compare.py` diffs two profiles
  by impact.

**Tooling**
- Microbenchmarks: `bench-gemv`, `bench-read`, `gemm-bench`, `fattn-bench`, `gdn-bench`, `moe-bench`, `route-bench`.
- Depth benchmark (`depth-bench`, `tools/llama_depth.py`): PP/TG at a given context depth, with identical token ids
  for both engines.
- Full-GPU A/B windows that run the base and new builds interleaved (`tools/opt_window.sh`, `tools/*_window.sh`), plus
  a GPU telemetry sampler and rocprofv3 kernel shares.

## Benchmarks

### Progress since the previous release

Same machine, A/B in one session, previous release vs current build.

**Round cost** (full model, hipGraphs):
- Decode step: 4.73 -> 4.41 ms (**-7%**).
- MTP3 round with the 32k draft head: 7.41 -> 7.17 ms (**-3.3%**).

**No-MTP TG**: depth 0 207.7 -> 220.0 tok/s (**+5.9%**); depth 32k 168.2 -> 175.2 tok/s (**+4.2%**). PP unchanged
(7503 vs 7495 tok/s).

**Agent replay**, full set (98 turns, original order):
- Total wall time: 109.8 -> 102.8 s (**-6.4%**).
- Time-to-first-token sum: 58.6 -> 53.2 s (**-9%**).
- TG: 303.2 -> 305.2 tok/s.
- Tool-call quality metrics: identical.
- Held-out half: wall time **-12%** (74.3 -> 65.6 s).

**Synthetic shared-prefix agent workload** (38 requests, ~9.6k-token shared system + tools prefix): TTFT sum 65.5 ->
28.2 s (**-57%**).

**VRAM**: 17.38 -> 17.52 GB (4 fixed snapshots of 67.5 MiB). 300-request soak: 0 errors, flat VRAM.

Note: the prefill attention fix changes outputs slightly vs the previous release (it removed a dependence on stale KV
contents). Quality metrics are unchanged; MTP vs plain and anchors on vs off are bit-identical.

**Profiler headroom** (full model, real clocks): decode step 4.42 ms vs a 2.37 ms bandwidth lower bound (3.14 ms
including 308 launch boundaries at 2.45 us); MTP3 round 7.14 ms vs a 4.41 ms target. Measured read ceiling 918 GB/s,
WMMA f16 peak 119 TFLOP/s.

The ~350 tok/s figures below are from the empty-context depth benchmark. The replay (~300 tok/s) has ~21k-token
average contexts and short tool-call answers.

### Comparison with llama.cpp

This is the last head-to-head comparison, measured on an earlier build (ae4d62f-era, the previous release) in one
session against llama.cpp, with the same requests for both engines. Hardware: RX 7900 XTX. Settings: MTP 3
drafts, context 131072, ubatch/batch 2048, f16 KV cache, one slot. The baseline is **llama.cpp** (ROCm build with an
RDNA3 patch series) with the same flags. TG with MTP varies between runs because draft acceptance depends on the text,
so medians are reported.

xtx variants:
- **full**: full draft vocabulary.
- **adaptive cold**: adaptive 32k draft vocabulary, learned from scratch.
- **adaptive seeded**: adaptive 32k, seeded with a frequency ranking.

**Agent replay**: a private agent tool-calling replay set (98 turns), median of 3 runs.

Held-out half (the adaptive variants never learned from these turns):

| engine | TG tok/s | vs llama.cpp |
| --- | ---: | ---: |
| llama.cpp | 160.9 | 1.00 |
| xtx, full | 268.3 | **1.67x** |
| xtx, adaptive cold | 297.7 | **1.85x** |
| xtx, adaptive seeded | 299.3 | **1.86x** |

Prompt processing on the held-out half: 2435 (llama.cpp) vs ~4490 tok/s (xtx), **1.84x**.

Full set:

| engine | TG tok/s |
| --- | ---: |
| llama.cpp | 167.7 |
| xtx, full | 272.1 |
| xtx, adaptive cold | 302.3 |
| xtx, adaptive seeded | 303.7 |

Prompt processing on the full set: 2230 vs ~3986 tok/s.

Tool-call quality is equal:
- schema_ok: 100% for both engines.
- name_match: 41.3% for both.
- args_exact: 31.6% for both.
- made_call: 94.6% vs 93.5%, a one-turn difference.

**Depth**: real text, identical token ids for both engines, median of 5 runs.

| depth | 0 | 8k | 32k | 64k | 127k |
| --- | ---: | ---: | ---: | ---: | ---: |
| TG llama.cpp | 177.5 | 174.2 | 163.3 | 139.1 | 105.0 |
| TG xtx full | 308.0 | 283.1 | 278.0 | 260.9 | 194.1 |
| TG xtx adaptive | 354.4 | 326.3 | 307.7 | 288.9 | 211.1 |
| TG ratio (adaptive) | **2.00x** | **1.87x** | **1.88x** | **2.08x** | **2.01x** |
| PP llama.cpp | 3917 | 3297 | 2285 | 1610 | 1034 |
| PP xtx | 7445 | 6085 | 3889 | 2584 | 1574 |
| PP ratio | **1.90x** | **1.85x** | **1.70x** | **1.61x** | **1.52x** |

- VRAM: xtx uses 17.5 GiB, flat at context 131072. llama.cpp uses 17.0-17.7 GiB.
- MTP output is identical to non-MTP greedy decoding: 20 of 20 prompts.

## Build and run

You need:
- Linux with an RX 7900 XTX (gfx1100) and the amdgpu/KFD driver.
- Docker.
- A ROCm development image with `hipcc` for gfx1100. This is the `XTX_IMAGE` variable (developed with ROCm 7.2). For
  the test scripts the image also needs rocprofv3, g++, python3 with numpy, and curl.
- A Rust toolchain installed into `./rust-home`, which is mounted into the container. Set it up once with rustup inside
  the container, using `CARGO_HOME=/rh/cargo` and `RUSTUP_HOME=/rh/rustup`.

The host binary has no link-time ROCm dependency: it loads `libamdhip64` at runtime and loads the kernels from
`kernels/*.hsaco` (relative to the working directory).

All settings are environment variables with defaults, documented in [tools/env.sh](tools/env.sh). The main ones are
`XTX_IMAGE`, `XTX_MODELS` (host models directory, mounted at `/models`), `XTX_MODEL` (GGUF path inside the
container), and `LLAMA_BIN`/`LLAMA_SRC` (a llama.cpp build, needed only for the comparison and oracle tools).

```sh
export XTX_IMAGE=my-rocm-dev:latest XTX_MODELS=$HOME/models
./build.sh                                   # hipcc --offload-arch=gfx1100 kernels/*.hip -> .hsaco; cargo build --release
./run.sh ./target/release/xtx serve --help   # every server flag
./run.sh ./target/release/xtx                # list of all subcommands (benchmarks, checks, tools)
```

Without containers, the same build is:
`for k in kernels/*.hip; do hipcc --offload-arch=gfx1100 --genco -O3 -Ivendor -o ${k%.hip}.hsaco $k; done; cargo build --release`.

### Serving

`tools/xtx_serve.sh` starts the server in the container with a llama-server-style command line. Its header lists the
environment knobs. Direct use:

```sh
./target/release/xtx serve -m /models/unsloth/Qwen3.6-35B-A3B-MTP-GGUF/Qwen3.6-35B-A3B-UD-IQ3_XXS.gguf \
    --host 0.0.0.0 --port 8080 -c 131072 -ub 2048 \
    --spec-type draft-mtp --spec-draft-n-max 3 \
    -ctk f16 -ctv f16 --cache-ram 1024 --alias qwen3.6-35b-a3b \
    --draft-vocab 32768 --draft-adaptive on --draft-vocab-state /state/draft_vocab.counts
```

Main flags:
- `-c`: context size, a multiple of 256.
- `-ub`: prefill ubatch size.
- `--spec-draft-n-max`: MTP drafts per round, 0-4 (0 = plain decoding).
- `-ctk`/`-ctv`: KV cache type, `f16` or `q8_0`.
- `--cache-ram`: host prompt-cache size in MB.
- `--draft-vocab N`: reduced draft head. Omit it or use 0 for the full vocabulary.
- `--draft-adaptive on|off`: learn the draft ranking online.
- `--draft-vocab-file`: seed ranking for the reduced draft head.
- `--draft-vocab-state`: persist the learned counts.
- `--budget-mb`, `--vram-limit-mb`: VRAM guards.

Then use any OpenAI client against `http://host:8080/v1`.

## Limitations

- One GPU architecture (gfx1100) and one model family (`qwen35moe`, tested with Qwen3.6-35B-A3B UD-IQ3_XXS). Other
  quantisation types are not implemented.
- Batch 1 only: a single slot (`-np 1`), requests queue.
- Not supported: `tool_choice: required` (handled as `auto`), `response_format` / JSON-schema output, and
  `ignore_eos` as an EOG ban.
- Planned: Qwen3.8-27B (dense hybrid, separate MTP GGUF) and Inkling.

## Project layout

```
src/main.rs        CLI, GGUF tools, GEMV benchmarks, forward / decode-bench
src/gguf.rs        GGUF reader (mmap)
src/hip.rs         dlopen binding to the HIP runtime (modules, streams, events, hipGraph)
src/qk.rs          quantised GEMV kernel selection and launch
src/model.rs       weights, state, decode step, prefill, snapshots, draft head
src/prefill.rs     prefill / attention launch wrappers, KV formats
src/spec.rs        MTP draft + verify rounds, sampling setup, spec-check
src/gen.rs         generate, depth-bench, kv-eval, tokenize / chat-render commands
src/server.rs      OpenAI-compatible server
src/tokenizer.rs   BPE tokenizer (+ unicode_data.rs, generated by tools/gen_unicode.py)
src/chat.rs        chat template rendering and tool-text protection
src/grammar.rs     JSON-schema -> GBNF, tool-call grammar, grammar matcher
src/toolparse.rs   streaming / final tool-call output parser
src/dvocab.rs      draft-vocabulary ranking and coverage tools
src/adapt.rs       adaptive draft vocabulary (online counts, ranking, persistence)
src/ndpol.rs       variable MTP draft-count policy and its offline simulator (mtp-sim)
src/prof.rs        integrated profiler (stamps, attribution, targets, anomalies, JSON)
src/ktest.rs       kernel tests and microbenchmarks
kernels/           HIP kernels (qtypes.h block decoders, gemv, model, prefill, dequant, prof stamps)
vendor/            ggml-common.h (vendored from ggml, MIT) + its license
tools/             checks against numpy / gguf-py / llama.cpp, benchmark and A/B window scripts, synthetic prompts
DESIGN.md          engineering notes and measurements
```

## Acknowledgements and third-party code

- `vendor/ggml-common.h` is vendored from [ggml / llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT License,
  copyright the ggml authors; see `vendor/LICENSE.ggml`). It provides the quantisation block structs and lookup tables.
- Several parts are ports of llama.cpp logic (MIT License) and derive from llama.cpp:
  - the BPE tokenizer and its Unicode tables;
  - the chat-template input normalisation;
  - json-schema-to-grammar, the Qwen3-Coder tool-call grammar/PEG emission, the llama-grammar matcher, and the tool-call
    output parser;
  - the q8_0 KV quantisation and rotation semantics;
  - the MTP draft semantics.
- The model architecture and GGUF conventions follow llama.cpp's `qwen35moe` implementation. llama.cpp also served as
  the correctness oracle throughout.

## License

Copyright (C) 2026 marbink.

xtx is licensed under the **GNU Affero General Public License v3.0** (see [LICENSE](LICENSE)). If you modify xtx and
offer it to users over a network, you must make your modified source available to them under the same license.

Files vendored or derived from ggml / llama.cpp keep their original MIT license and copyright notice
(`vendor/LICENSE.ggml`), as listed above.

# xtx

`xtx` is an LLM inference engine for one AMD Radeon RX 7900 XTX GPU (RDNA3, `gfx1100`).
The host runtime is Rust. The GPU kernels are HIP C++.
`xtx serve` is an OpenAI-compatible HTTP server with the `llama-server` command-line flags and a live `/stats` page.
`xtx` supports the two models in the table below.

## Models and Performance

We measured both engines on the same RX 7900 XTX, with the same token ids and the same protocol.
Each cell shows `xtx / llama.cpp (ratio)`.
Prefill is the speed for a new 2048-token chunk after a cached prefix of the given depth. Decode is the speed for 128 greedy tokens after that chunk.
Qwen4 reads a large table (PLE) from the disk. `New text` includes these reads. `Warm` is the same text a second time, with the table rows in RAM. <!-- @model qwen4 -->
The Decode column has no speculative decoding in the two engines. The llama.cpp version is commit `63cce87` (2026-12-22).
`Decode with drafts` uses speculative decoding. The result depends on the text.
Qwen4 uses the MTP draft layer of the model with 2 draft tokens per round. At 32k, the two engines accepted almost all draft tokens. <!-- @model qwen4 -->
Muse-Glimmer uses the DFlash2 drafter (a second GGUF file, `-md`) with up to 15 draft tokens per round. The VRAM column is without the drafter. <!-- @model muse -->
VRAM is the memory of the server process at the context size of the test (Qwen4 131072, Muse-Glimmer 49152).
[docs/PERFORMANCE.md](docs/PERFORMANCE.md) gives the protocol, the flags of both engines and more results.

<!-- readme-table begin -->
| Model | Depth | Prefill, new text (tok/s) | Prefill, warm (tok/s) | Decode (tok/s) | Decode with drafts (tok/s) | VRAM (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen4-35B-A3B UD-IQ3_XXS | 4k | 4407 / 2364 (1.86x) | 7999 / 3062 (2.61x) | 172.8 / 69.5 (2.49x) | 296.3 / 106.3 (2.79x) | 19210 / 20244 (0.95x) | <!-- @model qwen4 -->
|  | 32k | 7668 / 2831 (2.71x) | 7681 / 2810 (2.73x) | 180.4 / 61.5 (2.93x) | 381.6 / 126.3 (3.02x) |  | <!-- @model qwen4 -->
|  | 96k | 4839 / 2123 (2.28x) | 7340 / 2466 (2.98x) | 170.4 / 46.5 (3.66x) | 275.2 / 91.5 (3.01x) |  | <!-- @model qwen4 -->
| Muse-Glimmer-1.5-30B UD-IQ3_XXS | 4k | 1263 / 983 (1.28x) | — | 50.5 / 42.4 (1.19x) | 63.3 / 55.2 (1.15x) | 14396 / 13790 (1.04x) | <!-- @model muse -->
|  | 32k | 869 / 855 (1.02x) | — | 49.1 / 41.1 (1.19x) | 100.0 / 65.9 (1.52x) |  | <!-- @model muse -->
<!-- readme-table end -->

The Qwen4 text at 32k repeats itself. Thus its table rows are already in RAM, and `New text` is equal to `Warm`. <!-- @model qwen4 -->

## Quick Start

Requirements: Linux with `amdgpu` and KFD, Docker, and a ROCm dev image with `hipcc` (`XTX_IMAGE` in [tools/env.sh](tools/env.sh)).

1. Compile the HIP kernels and the Rust binary in the dev container:
   ```sh
   ./build.sh
   ```
2. Start the server (Qwen4: keep both GGUF shards in the same directory; the second shard contains the PLE table):
   ```sh
   ./run.sh ./target/release/xtx serve -m /models/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf --port 8080
   ```
3. Check `/health`, then send requests to `/v1/chat/completions`. Open `/stats` for live data.

The [Dockerfile](Dockerfile) makes a server image. The model files show a full `docker run` command.

## Documentation

- [docs/PERFORMANCE.md](docs/PERFORMANCE.md): benchmark protocol of the table, hardware limits.
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md): model registry, server, development build, limitations, repository layout.
- [docs/TESTING.md](docs/TESTING.md): test tiers and gates.
- [docs/models/qwen4.md](docs/models/qwen4.md): Qwen4-35B-A3B: design, results, limits, tests, environment variables. <!-- @model qwen4 -->
- [docs/models/muse-glimmer.md](docs/models/muse-glimmer.md): Muse-Glimmer-1.5-30B: design, results, limits, tests, environment variables. <!-- @model muse -->

## Acknowledgements

`vendor/ggml-common.h` and the tokenizer, chat, grammar, and quantisation rules follow [ggml / llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT License, see [vendor/LICENSE.ggml](vendor/LICENSE.ggml)).
AI models wrote all code in this repository: Opus 5.5, Sonnet 5.5, and Gemini Neon.

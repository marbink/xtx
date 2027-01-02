# Architecture

This file has the common parts of `xtx`: the model registry, the server, the development build, the common limitations and
the repository layout. Each model has its details in `docs/models/<model>.md`. The text came from the README without
changes.

## Model Registry

`xtx` finds the model through the GGUF architecture in a model registry (`src/models/mod.rs`).
The dense family has one module for decoder-only models with standard attention (`src/models/dense/`).
The dense models use the core GEMV and GEMM kernels and their own kernels in `kernels/models/dense/`.
We compare the dense models with the reference llama.cpp build (KL of the logits and greedy text).

## Server (`xtx serve`)

- Supported endpoints: `/v1/chat/completions`, `/v1/completions`, `/completion`, `/tokenize`, `/detokenize`, `/apply-template`, `/health`, `/stats`, `/stats.json`, `/v1/models`, `/props`, and `/slots`.
- Anthropic Messages API: `/v1/messages` and `/v1/messages/count_tokens`. The server keeps an effort level (`output_config.effort`) that the chat template of the model has. If the template does not have the level, `minimal` becomes `low`, `medium` becomes `high` and `max` becomes `xhigh`. Muse-Glimmer has `medium`; Qwen4 does not.
- `/slots` and `/stats` expose per-slot active states, KV pool allocation, shared CoW pages, host-RAM swap counts, and batch-size histograms.
- The server includes VRAM anchor snapshots, a pinned host-RAM prompt cache (`--cache-ram`, `17.5 KB/tok`), a `llama.cpp`-compatible sampler, a BPE tokenizer, a GBNF tool-call grammar, and tool-text control-token protection.
- The prompt cache keeps the previous end snapshot of a conversation when that snapshot is 2048 tokens or more (`--anchor-save-min`) after the next shorter one and a redundant slot is available. Thus a second question on the same document does not process the document again. A model without recurrent state continues at the end of the common prefix and does not need a snapshot.
- A model without a shared KV pool has one KV cache for each slot. When a turn of a conversation goes to a different slot, and no request uses the slot that has its text, the two slots exchange their contents on the device. Thus the conversations can send their turns in any order, and none of them loses its text.
- A built-in GPU profiler writes JSON traces (`--profile F.json`) and prints summaries (`xtx prof-summary`).

## Development Build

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

## Limitations

- `xtx` targets `gfx1100` only. It supports only the three models in "Supported Models".
- Vision input: only Qwen4 (`--mmproj`).
- The dense models support one slot. Tool calls depend on the chat format of the model: a format without tool calls refuses a request with `tools` (status 400).

## Repository Layout and Acknowledgements

- `src/core/` contains the Rust host parts that do not depend on a model: the model traits and the generic decode-graph driver (`engine.rs`), the HIP loader, the GGUF reader, the GEMV and GEMM launchers, the paged KV allocator, the tokenizer, the grammar, the output parser and the chat format trait, the draft policies, the HTTP server, the `/stats` UI, the profiler and the core switches (`opts.rs`). Some of these files still contain Qwen4 parts.
- `src/models/mod.rs` contains the model registry. The CLI and `xtx serve` use the GGUF architecture to find the model in this registry.
- `src/models/dense/` contains the dense family: the shared engine (the hyperparameters and the tensor map, the weight plan, the forward pass with the batched prefill, the model commands `dense-forward`, `generate`, `decode-bench`, and the server glue) and one sub-module per model (`llama/`, `muse/`).
- `manifests/<name>.manifest` lists all files and lines of one model. `tools/model_remove_check.sh <name>` deletes the model in a temporary copy and builds and tests the rest.
- `src/models/qwen4/` contains the Qwen4 model: the registry entry (`mod.rs`), the trait implementations (`model/engine.rs`), the hyperparameters, the fixed shapes (`consts.rs`), the `XTX_Q4_*` switches (`opts.rs`), the weight plan (`model/weights.rs`), the forward pass, the speculative and multi-slot decoders, the PLE gather, the chat template, the tool grammar and the server engine.
- `kernels/` has the HIP C++ kernels. `lib/` has templates. `core/` has the kernels that do not depend on a model (`gemv`, `gemm`, `dequant`, `sample`, `prof`). `models/qwen4/` has the Qwen4 kernels (`q4`, `big4`, `paged`, `attn_q4`, `prefill_q4`). `models/dense/common/` has the dense kernels (`dense`). `models/dense/muse/` has the Muse-Glimmer kernels (`dense_muse`). `build.list` names the code objects.
- `vendor/ggml-common.h` and the tokenizer, chat, grammar, and quantisation rules follow [ggml / llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT License, see [vendor/LICENSE.ggml](vendor/LICENSE.ggml)).
- AI models wrote all code in this repository: Opus 5.5 and 5.6, Sonnet 5.5 and 5.6, and Gemini Neon.

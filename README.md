# xtx

A fast LLM server for one AMD Radeon RX 7900 XTX. The host is Rust, the GPU kernels are HIP C++.

- OpenAI-compatible API, with the command-line flags of `llama-server`
- Speculative decoding, tool calls, JSON schemas, prompt cache, parallel requests
- Long context: 256k tokens by default with Muse-Glimmer, 512k tested <!-- @model muse -->
- Live data at `/stats`

## Performance

Tokens per second on the same GPU with the same tokens. 4k, 32k and 96k are the tokens already in the context.

<!-- readme-table begin -->
<!-- @model qwen4 begin -->
### Qwen4-35B-A3B (UD-IQ3_XXS)

| Test | xtx | llama.cpp | Speedup |
| --- | ---: | ---: | ---: |
| Prompt, 4k | **4407** | 2364 | 1.86x |
| Prompt, 32k | **7668** | 2831 | 2.71x |
| Prompt, 96k | **4839** | 2123 | 2.28x |
| Decode, 4k | **173** | 70 | 2.49x |
| Decode, 32k | **180** | 62 | 2.93x |
| Decode, 96k | **170** | 46 | 3.66x |
| Decode with MTP, 4k | **296** | 106 | 2.79x |
| Decode with MTP, 32k | **382** | 126 | 3.02x |
| Decode with MTP, 96k | **275** | 92 | 3.01x |
| VRAM (GiB) | **18.8** | 19.8 | — |
<!-- @model qwen4 end -->

<!-- @model muse begin -->
### Muse-Glimmer-1.5-30B (UD-IQ3_XXS)

| Test | xtx | llama.cpp | Speedup |
| --- | ---: | ---: | ---: |
| Prompt, 4k | **1437** | 979 | 1.47x |
| Prompt, 32k | **1265** | 852 | 1.48x |
| Decode, 4k | **51** | 42 | 1.22x |
| Decode, 32k | **50** | 41 | 1.22x |
| Decode with DFlash2, 4k | **94** | 55 | 1.71x |
| Decode with DFlash2, 32k | **115** | 66 | 1.75x |
| VRAM (GiB) | **14.1** | 13.5 | — |
<!-- @model muse end -->
<!-- readme-table end -->

MTP (draft layers of the model) and DFlash2 (a separate draft model) are speculative decoding: their speed depends on the text.
The test method and the flags are in [docs/PERFORMANCE.md](docs/PERFORMANCE.md).

## Quick Start

You need Linux with the `amdgpu` driver, Docker, and a ROCm image with `hipcc` (set `XTX_IMAGE` in [tools/env.sh](tools/env.sh)).

```sh
./build.sh
./run.sh ./target/release/xtx serve -m /models/MODEL.gguf --port 8080
```

Then send requests to `http://localhost:8080/v1/chat/completions`. The model pages below give the files and the options of each model.

## Documentation

- [Qwen4-35B-A3B](docs/models/qwen4.md) <!-- @model qwen4 -->
- [Muse-Glimmer-1.5-30B](docs/models/muse-glimmer.md) <!-- @model muse -->
- [Performance](docs/PERFORMANCE.md): test method and hardware limits
- [Architecture](docs/ARCHITECTURE.md): design, limitations, repository layout
- [Testing](docs/TESTING.md)

## Acknowledgements

`vendor/ggml-common.h` and the tokenizer, chat, grammar, and quantisation rules follow [ggml / llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT License, see [vendor/LICENSE.ggml](vendor/LICENSE.ggml)).
AI models wrote all code in this repository: Opus 5.5 and 5.6, Sonnet 5.5 and 5.6, and Gemini Neon.

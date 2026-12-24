# xtx

A fast LLM server for one AMD Radeon RX 7900 XTX. The host is Rust, the GPU kernels are HIP C++.

- OpenAI-compatible API, with the command-line flags of `llama-server`
- Speculative decoding, tool calls, JSON schemas, prompt cache, parallel requests
- Long context: 256k tokens by default with Muse-Glimmer, 512k tested <!-- @model muse -->
- Live data at `/stats`

## Performance

Tokens per second on the same GPU with the same tokens. The size (4k to 480k) is the number of tokens already in the context.

<!-- readme-table begin -->
<!-- @model qwen4 begin -->
### Qwen4-35B-A3B (UD-IQ3_XXS)

| Test | xtx | llama.cpp | Speedup |
| --- | ---: | ---: | ---: |
| Prompt, 4k | **4407** | 2364 | 1.86x |
| Prompt, 32k | **7668** | 2831 | 2.71x |
| Prompt, 96k | **4839** | 2123 | 2.28x |
| Prompt, 240k | **6243** | 2017 | 3.10x |
| Decode, 4k | **173** | 70 | 2.49x |
| Decode, 32k | **180** | 62 | 2.93x |
| Decode, 96k | **170** | 46 | 3.66x |
| Decode, 240k | **169** | 31 | 5.52x |
| Decode with MTP, 4k | **296** | 106 | 2.79x |
| Decode with MTP, 32k | **382** | 126 | 3.02x |
| Decode with MTP, 96k | **275** | 92 | 3.01x |
| Decode with MTP, 240k | **353** | 97 | 3.65x |
| VRAM in GiB, 128k context | **18.8** | 19.8 | — |
| VRAM in GiB, 256k context | **20.8** | 23.2 | — |
<!-- @model qwen4 end -->

<!-- @model muse begin -->
### Muse-Glimmer-1.5-30B (UD-IQ3_XXS)

| Test | xtx | llama.cpp | Speedup |
| --- | ---: | ---: | ---: |
| Prompt, 4k | **1477** | 983 | 1.50x |
| Prompt, 32k | **1289** | 857 | 1.50x |
| Prompt, 128k | **894** | 593 | 1.51x |
| Prompt, 256k | **635** | 420 | 1.51x |
| Prompt, 480k | **424** | 279 | 1.52x |
| Decode, 4k | **52** | 42 | 1.22x |
| Decode, 32k | **50** | 41 | 1.21x |
| Decode, 128k | **46** | 37 | 1.22x |
| Decode, 256k | **41** | 34 | 1.22x |
| Decode, 480k | **35** | 28 | 1.25x |
| Decode with DFlash2, 4k | **103** | 55 | 1.87x |
| Decode with DFlash2, 32k | **115** | 66 | 1.73x |
| Decode with DFlash2, 128k | **78** | 45 | 1.73x |
| Decode with DFlash2, 256k | **97** | 53 | 1.83x |
| Decode with DFlash2, 480k | **116** | 68 | 1.71x |
| VRAM in GiB, 48k context | **14.1** | 13.5 | — |
| VRAM in GiB, 512k context | **20.0** | 20.3 | — |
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

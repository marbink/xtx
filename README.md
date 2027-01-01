# xtx

A fast LLM server for one AMD Radeon RX 7900 XTX. The host is Rust, the GPU kernels are HIP C++.

- OpenAI-compatible API, with the command-line flags of `llama-server`
- Speculative decoding, tool calls, JSON schemas, prompt cache, parallel requests
- Image input with Qwen4 (`--mmproj`) <!-- @model qwen4 -->
- Long context: 256k tokens by default with Muse-Glimmer, 1M with an 8-bit KV cache <!-- @model muse -->
- Live data at `/stats`

## Performance

Tokens per second on the same GPU with the same tokens. Context = the tokens already in the cache.

<!-- readme-table begin -->
<!-- @model qwen4 begin -->
### Qwen4-35B-A3B (UD-IQ3_XXS)

| Context | Prompt<br>xtx | Prompt<br>llama.cpp | Decode<br>xtx | Decode<br>llama.cpp | MTP<br>xtx | MTP<br>llama.cpp |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4k | **4255** | 2323 | **174** | 71 | **272** | 108 |
| 32k | **7614** | 2817 | **184** | 62 | **385** | 130 |
| 96k | **4925** | 2115 | **170** | 47 | **259** | 88 |
| 240k | **6266** | 2029 | **170** | 31 | **331** | 97 |

Speedup: Prompt 1.8x to 3.1x, Decode 2.5x to 5.5x, MTP 2.5x to 3.4x.  
VRAM: 18.9 GiB (llama.cpp 19.8) with a 128k context, 20.9 GiB (llama.cpp 23.2) with a 256k context.
<!-- @model qwen4 end -->

<!-- @model muse begin -->
### Muse-Glimmer-1.5-30B (UD-IQ3_XXS)

| Context | Prompt<br>xtx | Prompt<br>llama.cpp | Decode<br>xtx | Decode<br>llama.cpp | DFlash2<br>xtx | DFlash2<br>llama.cpp |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4k | **1593** | 983 | **51** | 42 | **100** | 56 |
| 32k | **1409** | 857 | **50** | 41 | **122** | 66 |
| 128k | **997** | 593 | **46** | 37 | **89** | 47 |
| 256k | **720** | 420 | **42** | 34 | **109** | 65 |
| 480k | **486** | 279 | **36** | 28 | **133** | 69 |
| 720k | **359** | 176 | **35** | 13 | **95** | 32 |
| 960k | **282** | 139 | **33** | 18 | **75** | 21 |

Speedup: Prompt 1.6x to 2.0x, Decode 1.2x to 2.7x, DFlash2 1.7x to 3.7x.  
VRAM: 14.5 GiB (llama.cpp 13.5) with a 48k context, 20.4 GiB (llama.cpp 20.3) with a 512k context, 20.2 GiB (llama.cpp 21.3) with a 1024k context.
<!-- @model muse end -->
<!-- readme-table end -->

Muse-Glimmer at 720k uses `-ctv q8_0`, and at 960k `-ctk q8_0 -ctv q8_0`, in the two engines. The other rows use f16. <!-- @model muse -->

MTP (draft layers of the model) and DFlash2 (a separate draft model) are speculative decoding: their speed depends on the text.
The test method and the flags are in [docs/PERFORMANCE.md](docs/PERFORMANCE.md).

<!-- @model qwen4 begin -->
### Several long conversations (Qwen4-35B-A3B)

All conversations send a request at the same time. First token and speed are for the next questions, when the text is in the cache.

| Conversations | Read all texts<br>xtx | Read all texts<br>llama.cpp | First token<br>xtx | First token<br>llama.cpp | Total speed<br>xtx | Total speed<br>llama.cpp |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 3 of 125k tokens | **55 s** | 162 s | **0.3 s** | 5.6 s | **283 tok/s** | 68 tok/s |
| 2 of 190k tokens | **56 s** | 181 s | **0.3 s** | 3.9 s | **244 tok/s** | 62 tok/s |

MTP and an 8-bit KV cache in the two engines. Without MTP, llama.cpp has 78 and 33 tok/s. Flags: [docs/PERFORMANCE.md](docs/PERFORMANCE.md).
<!-- @model qwen4 end -->

<!-- @model qwen4 begin -->
### Images (Qwen4-35B-A3B)

Milliseconds to the first token. A lower value is better.

| Image | Tokens | New image<br>xtx | New image<br>llama.cpp | Next question<br>xtx | Next question<br>llama.cpp |
| --- | ---: | ---: | ---: | ---: | ---: |
| Icon | 25 | **143** | 293 | **49** | 249 |
| Shapes | 300 | **182** | 427 | **84** | 381 |
| Chart | 494 | **205** | 512 | **130** | 448 |
| Table | 704 | **228** | 575 | **148** | 522 |
| Photo | 980 | **332** | 891 | **179** | 768 |
| Page of text | 988 | **314** | 801 | **178** | 748 |

"Next question" is a different question about the same image. The images and the test are in [tools/vision](tools/vision/README.md).
<!-- @model qwen4 end -->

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

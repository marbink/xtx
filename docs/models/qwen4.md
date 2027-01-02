# Qwen4-35B-A3B

This file has all the details of the model Qwen4-35B-A3B in `xtx`. The common parts are in the README and in `docs/`.
Most of the text came from the README, `AGENTS.md` and `docs/TESTING.md` without changes.

## Model

| GGUF architecture | Model | Family | Status |
| --- | --- | --- | --- |
| `qwen4exp` | **Qwen4-35B-A3B**, GGUF `UD-IQ3_XXS` | Qwen4 | The main model. Continuous batching for 1 to 4 sequences, MTP speculative decoding, tool calls. |

Qwen4 uses Gated DeltaNet layers, sparse attention (QSA), 256-expert MoE, 4 hyper-connection streams, an SSD PLE table, and one MTP draft layer.
The default is `-np 1`.

- Model file: `XTX_Q4_MODEL` (path inside the container; default in `tools/env.sh`: the `UD-IQ3_XXS` file). Keep both
  GGUF shards in the same directory: the second shard contains the PLE table (10.7 GiB, read from the SSD).
- File version: the Unsloth Dynamic v3.5 release of `UD-IQ3_XXS` (2026-12-28, first shard 17,301,864,544 bytes). The file before
  that date (17,214,963,808 bytes) does not load: its `token_embd` is IQ4_NL, and `xtx` has only the types of the current file
  (`token_embd` in Q5_K; in the attention layers Q and the output in Q6_K, K and V in Q8_0).
  The README table and the README Table Notes below come from the v3.5 file (xtx 2027-01-02, llama.cpp 2026-12-31). The other performance values in this file come
  from the file before that date, if the text does not say differently.
- Compare two model files: `xtx q4-nll <gguf> --files ids1.txt,ids2.txt [--from 256] [--out F]` gives the mean negative
  log-likelihood of the next token for each file of token ids. A lower value is better. Use the same ids for the two models.
- Code: Qwen4: `mod.rs` (`ENTRY`, model command usage), `hparams.rs`, `consts.rs` (compile-time shapes), `opts.rs` (`XTX_Q4_*` switches), `model.rs` with `model/engine.rs` (the `Model`/`Decode` impls), `model/spec.rs`, `model/batch.rs` and `model/weights.rs` (forward, speculative decode, batching, the pure weight plan), `ple.rs`, `big4.rs`, `cmd.rs`, `chat.rs`, `grammar.rs`, `serve.rs` (chat setup and load sequence of `xtx serve`), `serve_impl.rs` (the `ServeModel`, `PromptKv`, `ServeSpec`, `ServePrep`, `DraftVocab` impls for the generic engine)
- Kernels: `kernels/models/qwen4/` (code objects `q4`, `big4`, `paged`, `attn_q4`, `prefill_q4`; headers `model.h`, `gdn.h`).
  The core GEMV, GEMM and dequantisation kernels are in `kernels/core/`.

## Performance

### README Table Flags

| Item | `xtx serve` | `llama-server` |
| --- | --- | --- |
| Context and KV cache | `-c 131072 -ub 2048 -ctk f16 -ctv q8_0` (the defaults) | `-c 131072 -ctk f16 -ctv q8_0` |
| MTP2 decode | `--spec-type draft-mtp --spec-draft-n-max 2 --mtp-adaptive off`, `XTX_Q4_NGRAM=0` | `--spec-type draft-mtp --spec-draft-n-max 2` |

`XTX_Q4_NGRAM=0` and `--mtp-adaptive off` give `xtx` only the MTP drafts, as llama.cpp `draft-mtp`. The `xtx serve` default
also uses prompt-lookup drafts and an adaptive draft count (see below).

### Current Performance (`Qwen4-35B-A3B-UD-IQ3_XXS`)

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

### README Table Notes

The README gives the prompt speed for new text: it includes the reads of the PLE table from the disk. The 32k text of the test repeats
itself, so its table rows are already in RAM. This is also true for most of the 240k text. The same text a second time, with all table rows in RAM (tokens per second):

| Depth | xtx | llama.cpp | Speedup |
| ---: | ---: | ---: | ---: |
| 4k | 7996 | 3047 | 2.62x |
| 32k | 7715 | 2802 | 2.75x |
| 96k | 7333 | 2453 | 2.99x |
| 240k | 6784 | 2037 | 3.33x |

The drafts come from the MTP layer of the model, 2 for each round in the two engines. At 32k, the two engines accepted almost all drafts.
The context size of the server is 131072 (128k), and 262144 (256k) for the 240k rows.

At 240k, `xtx` accepted 90 % of the drafts and llama.cpp 99 % (medians), because the text repeats itself. At 4k the values are 58 % and 69 %, at 96k
55 % and 59 %. Each median is from only 3 requests. Text with fewer accepted drafts is slower.
llama.cpp with MTP does not fit in the VRAM at `-c 262144` with `-ub 2048`, its best value: it stops at the first long prompt. Thus its
MTP row at 240k uses `-ub 1024`. The other llama.cpp rows use `-ub 2048`. With MTP, `xtx` uses 22418 MiB at this context size.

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

A larger test on the v3.5 file (2026-12-31) compares `-ctk q8_0 -ctv q8_0` with the default. It finds no loss of quality. The NLL
difference is q8_0 minus the default (95 % interval, blocks of 128 tokens).

| Test | Default (K f16, V q8_0) | K q8_0, V q8_0 | Difference |
| --- | ---: | ---: | ---: |
| NLL, 25 texts of 8k (198,375 positions) | 1.3316 | 1.3320 | +0.0003 (-0.0002 to +0.0009) |
| NLL, 5 texts, positions 32k to 49k (81,915) | 1.1222 | 1.1222 | 0.0000 (-0.0007 to +0.0008) |
| NLL, 1 text, positions 98k to 127k (28,671) | 0.5094 | 0.5090 | -0.0004 (-0.0018 to +0.0009) |
| Tasks with a known answer (code, mathematics, Italian questions) | 342 of 384 | 344 of 384 | 12 lost, 14 won (p = 0.85) |
| Prompt, warm, 4k / 35k / 127k (tok/s) | 8136 / 7820 / 7501 | 8049 / 7760 / 7435 | -1.1 / -0.8 / -0.9 % |
| Decode, 4k / 35k / 127k (tok/s) | 184 / 183 / 177 | 183 / 182 / 176 | less than 1 % |
| MTP (2 drafts), 4k / 35k / 127k (tok/s) | 296 / 390 / 372 | 300 / 390 / 372 | +1.3 / -0.1 / 0.0 % |
| Server VRAM after load, pool of 294,912 tokens | 23,474 MB | 21,980 MB | -1,494 MB |

## Design Notes

### Decode (`kernels/core/gemv.hip`, `kernels/models/qwen4/q4.hip`)

- Wave32 `v_dot4_i32_iu8` GEMVs run batch-1 decode and batch 2–8 verify at 690–890 GB/s on large matrices.
- Single-launch kernels fuse the hyper-connection mixer and router (`XTX_Q4_HCFUSE`, `XTX_Q4_MIXV`).
- A verify of 4 or more tokens needs two precautions. Both keep the output bit-identical.
  - The mixer workgroups of a token wait for each other. `q4_mixer_vs` uses 72 VGPRs instead of 138. Thus 384 workgroups fit on the GPU at the same time, not 240 (4 tokens need 256).
  - The compiler limits a kernel to 96 VGPRs by default. From 4 tokens, this limit puts a wait between the loads of the dense GEMVs. `WAVES_NB` in `gemv.hip` removes the limit.
- One fused kernel runs routed and shared MoE experts (`XTX_Q4_MOEFUSE`).
- Register-resident GDN kernels fuse `ssm_beta_alpha` (`XTX_Q4_ABFUSE`). The attention launch prefetches the `attn_output` weights into the Infinity Cache (`XTX_Q4_ATTPF`).
- `xtx serve` pre-captures all active `hipGraph` objects at startup (`Spec::warmup` and `Decoder::warmup`) to prevent first-turn stalls.
- A fast decode path handles single trailing prompt tokens (`XTX_Q4_LAST_DEC=1`), reducing multi-turn TTFT by 15–34%.
- Fused `attn_idx_prep` kernels (`XTX_Q4_QSAFUSE`) run on `f16/f16`, hybrid `f16/q8_0`, and `q8_0/q8_0` caches with a pool-contiguous 4-key layout.
- Exact speculative decoding combines calibrated adaptive `MTPa3`, SuffixDecoding (`XTX_Q4_NGRAM`, `XTX_Q4_SUFFIX`, up to 7 draft tokens on matches >= 8 tokens), and an adaptive prompt-mixed draft vocabulary (`src/core/spec/adapt.rs`).
- A 64-thread `preadv2` pool reads the 10.7 GiB SSD PLE table and overlaps row gathers with per-draft GPU steps (`XTX_Q4_PLE_PIPE=1`).

### Prefill (`kernels/core/gemm.hip`, `kernels/models/qwen4/attn_q4.hip`, `prefill_q4.hip`, `big4.hip`, `q4.hip`)

- RDNA3 FP16 WMMA GEMMs use software-pipelined K-loops (`XTX_Q4_GEMM_PIPE=1`), fast packed-f16 dequantisation (`XTX_Q4_DEQ_FAST`), fused SwiGLU epilogues (`XTX_Q4_SWIGLU_EPI`), and FP16 outputs (`XTX_Q4_F16EPI=all`).
- The hyper-connection `down` product has 260 weight rows. Two full tiles of 128 rows and one narrow tile of 4 rows compute it, without padding rows. The number of tokens per workgroup (32, 64 or 96) is the smallest that gives each WGP a maximum of one full workgroup (`PK::gemm_tail`). The results are bit-identical to the padded product.
- Persistent work-stealing MoE WMMA uses 2 tile buckets (`BM=128` and `BM=64`) in LPT order (`XTX_Q4_MOE_PERSIST`, `XTX_Q4_MOE_LPT`).
- The hyper-connection residual stream uses FP16 storage with 16-byte loads and stores (`XTX_Q4_HC_F16`).
- Prefill uses balanced 8-token FP16 GDN pre-conv (`XTX_Q4_GDN_PRE8H`), a two-stage parallel WY WMMA GDN scan (`XTX_Q4_GDN_WY=1`), and BF16 WMMA for router, `ple_kv`, and `idx_proj` (`XTX_Q4_WMMAF=2`).
- Prefill PLE gather deduplicates repeated rows within each chunk, sorts reads by file offset across 64 work-stealing threads, and overlaps chunk 0 with layer 0 using pinned async H2D (`XTX_Q4_PLE_PF=1`). The last ubatch of a server prefill call also gathers the rows of the first ubatch of the next call.
- Sparse prefill attention uses one launch per ubatch of a single-pass fused kernel. A workgroup computes two tokens over the union of their selection lists. The key order depends on the token pair, so the result depends slightly on the position where a prefill call starts (10 texts: mean KL 0.0047 against one token per workgroup; the f16 epilogues cost 0.0074 in the same test). The kernel uses wave-local `expf`, double-buffered LDS, and pool-contiguous KV tiles (`XTX_Q4_PFSEL=2048`, `XTX_Q4_FDXFUSE=1`), 3-pass radix top-k (`XTX_Q4_SEL3`), and FP16 WMMA indexer scoring (`XTX_Q4_IDX_WMMA=1`).
- A 16-slot per-layer raw indexer ring (`44 KB` total) and default-aware FP16 prefill scratch (`453 MB` at `ub 2048`) keep memory use low.

### Continuous Batching and Paged KV (`kernels/models/qwen4/paged.hip`, `src/core/kvpool.rs`, `src/models/qwen4/model/batch.rs`)

- A dynamic 64-token physical page pool (`KvPool`) manages shared KV and QSA indexer caches across `1..=4` slots with automatic 64-token Copy-on-Write (`CoW`) prefix sharing.
- `BatchDecoder` and `BatchSpec` pre-capture multi-slot `hipGraph` objects indexed by fixed `BatchMeta` pointers to run concurrent plain decode or batched speculative decode across active slots.
- Dedicated multi-slot HIP kernels in `kernels/models/qwen4/paged.hip` execute parallel GDN state scans `(32, S)` and replays, per-slot PLE rings, per-slot sampling/penalty histories, and batched MTP draft/ingest steps.
- An iteration-level scheduler in `src/models/qwen4/serve.rs` interleaves `--prefill-chunk` prefill steps with active decode steps, and evicts idle or victim slot state to pinned host RAM (`--cache-ram`) or recomputes on demand when VRAM pages are exhausted.

### K/V Tier in Host Memory (`kernels/models/qwen4/cold.hip`, `src/core/kvpool/tier.rs`, `src/models/qwen4/model/cold.rs`)

- `--kv-cold-tokens N` continues the page pool in pinned host memory. Old pages of a conversation go there; the sparse attention promotes or reads only the selected pools. It needs QSA attention. It works with each K/V format: `-ctk` and `-ctv` are independent, `f16` or `q8_0`. A token uses 12.7 KB with `q8_0` for K and V, 18 KB with `-ctk f16 -ctv q8_0` (the default), and 23 KB with `f16` for K and V. Default 0 (off). The environment variable `XTX_KV_COLD_TOKENS` gives the default of the flag.
- The tier does not change the output: two conversations of 88k tokens gave the same text with and without it, for `f16`/`f16`, `f16`/`q8_0` and `q8_0`/`q8_0`. With `-ctk q8_0 -ctv f16` the prompt rows run in other groups, so the rounding can be different.
- Speed with 262,144 tokens in VRAM and 262,144 in RAM (follow-up turns, MTP, mean of 2 runs): `-ctk f16 -ctv q8_0` 264 tok/s with 3 conversations of 125k and 201 tok/s with 2 of 230k; `-ctk q8_0 -ctv q8_0` 267 and 207 tok/s. The first uses 1.3 GB more VRAM and 1.3 GB more RAM.
- The VRAM copies (`--kv-cold-slots`) take their space from the pool. Keep this space free when you calculate how many conversations fit.
- When all pages are full, the pages of the least recently used conversation go first. A page that an active request computed again goes before them.
- `--kv-cold-slots N` (default 8192) VRAM copies of cold 4-key pools per layer, `--kv-cold-group N` (default 128) (even) size of a copy group.
- `--snapshots-host N` keeps N prompt snapshots in host memory. It needs `--kv-cold-tokens`.

### Image Input (`kernels/models/qwen4/vit.hip`, `img.hip`, `src/models/qwen4/vision/`, `src/core/serve/media.rs`)

- `--mmproj FILE` turns it on, `--image-max-tokens N` (default 1024) limits one image. It needs the paged pool (`-np 2` or more). Without the flag, image input stays an error 400.
- PNG, JPEG, WebP and GIF as base64 data URLs. Remote URLs give an error 400.
- The weights stay in pinned host memory (0.9 GB). The tower runs in the prefill scratch, so the permanent VRAM is a few MB. A second stream uploads the weights of the next product during the current one. If the scratch has no room for this, the uploads and the products take turns.
- Each image cell has its own token id (`1 << 30 | image << 12 | cell`), so prompt cache, page hashes and snapshots tell images apart. The 2D rotary positions lie in front of the page table of each slot. Text keeps its positions.
- `xtx vit-test` encodes image files without the language model.
- Test: `tools/vision/gate.sh` ([tools/vision](../../tools/vision/README.md)). README table: `-c 65536 -np 2 -ub 2048 -ctk f16 -ctv q8_0`, MTP with 2 drafts,
  `--image-max-tokens 1024` and the same `mmproj-BF16.gguf` in the two engines, the llama.cpp build of [docs/PERFORMANCE.md](../PERFORMANCE.md).

## Docker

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

## Limitations

- A server run accepts 262,144 different images. An error in the image encoder ends the server.
- The server supports up to 4 concurrent slots for Qwen4 (`-np 1..=4`, default `-np 1`). The dense models support one slot.
- The server handles `tool_choice: required` as `auto` and does not support `response_format` JSON-schema output.
- At `ctx 131072` with default hybrid KV, Qwen4 uses `19,756 MiB` of VRAM at `-np 1` (`20,602 MiB` at `-np 3` with a `160k` KV pool) and `10.7 GiB` of SSD storage for the PLE shard.
- The model lint baseline (`tools/ref/model_lint.txt`) counts the Qwen4 parts that are still in the core. Thus the removal
  check of Qwen4 (`tools/model_remove_check.sh qwen4`) fails today.

## Chat Format and Tool Calls

- `src/models/qwen4/chat.rs` renders the Qwen4 chat template (fixtures: `tests/ref/chat4_cases.json`).
- `src/models/qwen4/grammar.rs` gives the GBNF grammar of the tool calls; the server applies it inside a tool call. The
  draft count inside a tool call is `XTX_Q4_TCDEPTH`.

## Tests and References

The gate tools use Qwen4 without `--profile` (the first model). The references in `tools/ref/` (top level) are the Qwen4
references.

### Tier 0

| Area | File | Reference |
|---|---|---|
| Model description (hyperparameters, expected tensor map, PLE rows) | `gguf_t.rs` | `tests/ref/qwen4_model.json` |
| Chat template (22 requests, 3 errors) | `chat_t.rs` | llama.cpp output in `tests/ref/chat4_cases.json` |

- `model_description_*`: the model description changed. If the change is correct, run
  `XTX_REGEN_REF=1 cargo test model_description_fixture` with the model and examine the diff of `tests/ref/qwen4_model.json`.

### Tier 1

| Test | Kernels | Limit | Worst value |
|---|---|---|---|
| `gpu_moe_route_top8` | MoE router top-8 and weights | exact ids | exact |
| `gpu_qsa_topk_select` | QSA indexer top-k selection, decode and batched | exact rule | exact |
| `gpu_attn_prep_norm_rope_kv_store` | Q/K RMSNorm, partial RoPE (64 of 256), KV store f16 and q8_0 | f16 storage rounding | 4.9e-4 |
| `gpu_kv_tier_copies_each_format` | K/V tier page and pool copies, each pair of K and V formats | exact | exact |
| `gpu_gdn_scan_matches_recurrence` | GDN scan, sequential and chunked | 2e-6 / 5e-3 | 1.4e-7 / 5.5e-4 |

### Tier 2 and Tier 3 Reference Values

- Identity gate: The reference hash is `8567fea1` (build e6f3dfb, default KV cache f16 K and q8_0 V).
- Reference values (2026-12-23, same command): warm prefill 8130 / 7853 / 7521 tokens/s, plain decode 169 / 174 / 164
tokens/s, MTP2 267 / 368 / 268 tokens/s, cold prefill 4559 / 6746 / 7397 tokens/s. If your values are more than 5 %
different, examine the GPU clock and other GPU load before you trust them.
- If a warm prefill is as slow as new text and the GPU clock is low (1200 to 1500 MHz), examine the free RAM of the host. Linux
  can remove the PLE rows from the page cache when the RAM is short. Then the engine reads them from the disk again.
- After the load, `xtx serve` releases the page cache of the weight file (the weights are on the GPU). This keeps RAM free
  for the PLE rows. Test (2026-12-23, 16 GB host, `--cache-ram 5120`, 96k context): a different program used 5 GB of RAM
  for a short time. The subsequent prefill was 1,860 tokens/s before this change and 7,405 tokens/s after it. The first
  96k prompt after a start is approximately 5 % slower (7,202 against 7,566 tokens/s). The cause is not known.
- Known value: the f16 epilogue (`XTX_Q4_F16EPI=7`, the default) costs a KL of 0.004 to 0.008 against the exact path
  (0.0104 at 100k tokens).

### MTP suite

Commands: `tools/mtp_gate.sh` (one build), `tools/mtp_compare.py A_DIR B_DIR` (two builds), `tools/mtp_server_check.sh`
(server identity, also a mode of `mtp_gate.sh`). `tools/test_all.sh --mtp [--mtp-ref DIR]` runs them in sequence.
Needs the full GPU.

The suite answers one question: does a change cause an MTP problem? It finds three types of problem:

- A verify row of the speculative path is not equal to a plain decode step. This is always an error.
- The drafts are accepted less often. Then the decode is slower, but the output does not change.
- A round takes more time.

#### Prompts

The prompts are in `tools/mtp_prompts/prompts.jsonl`. Each line is one JSON object with the fields `id` and `cat`, and
one of these fields:

- `file`: a prompt file of the identity gate. `xtx generate --auto-chat` renders it from its name, as Tier 2 does.
- `raw`: raw text. The model continues it. The suite does not apply a chat template.
- `messages`: an OpenAI chat request body (`messages`, optional `tools` and `chat_template_kwargs`). `xtx chat4`
  renders it with the full Qwen4 template. The server uses the same renderer.

A text can contain `{{doc:SEED:WORDS}}`. The tool replaces it with a synthetic text of WORDS words
(`synth_doc` in `tools/mtp_prompts.py`). Do not put private data in the prompts.

| Category | Prompts | Content |
|---|---|---|
| gate | 21 | the prompts of Tier 2, so the results stay comparable with the identity gate |
| prose | 4 | story, description, essay, raw continuation |
| chat | 4 | questions and answers, one with reasoning on |
| code | 6 | Rust, Python and shell: instructions and raw code continuation |
| structured | 4 | JSON with a schema in the prompt, JSON array, YAML, Markdown table |
| tools | 5 | OpenAI tools: one call, parallel calls, a tool result in the history, reasoning on, nested arguments |
| math | 4 | two with reasoning on, two with reasoning off |
| multilingual | 6 | Italian, German, Japanese |
| translation | 4 | English to Italian, German, Japanese; Italian to English |
| copy | 4 | copy, rewrite, spelling correction and reformat of a given text (high n-gram reuse) |
| summary | 4 | summaries of synthetic texts of 1000 to 1500 words |
| repetitive | 4 | counting, a repeated word, a multiplication table, the alphabet |
| multiturn | 4 | conversations with earlier assistant turns |

The long-context windows use one synthetic chronicle (`synth_doc`, about 200k tokens). Each window is a chat turn with
the start of the chronicle and one question at the end. There are 4 windows near 4k tokens (2.5k to 4k), 4 windows
near 35k tokens and 3 windows near 130k tokens. The corpus mode uses the same text without a question (131584 tokens).

#### Modes of `tools/mtp_gate.sh`

| Mode | What it does |
|---|---|
| check | `XTX_CHECK=1 generate --mtp 3 --mtp-force`, N + 16 tokens per prompt. Each verify row must be equal to a plain decode step ("X compared, 0 differing"). The plain greedy ids of this run are the fixed text of the teacher-forced mode. |
| gen | `generate`, N tokens per prompt (default 192), in 4 configurations (see below). The tool records drafted and accepted drafts, rounds, tokens per round, ms per round, decode speed and the n-gram share. |
| long | check and the configurations m2, m3a and a3 on the long-context windows, 256 tokens per window |
| tf | teacher-forced (`xtx spec-tf`): this build gets the token sequences of the check run of a different build (`--tf-ref DIR`). The n-gram drafts are off. |
| corpus | teacher-forced on the long synthetic text: 4 windows of 256 tokens per depth, the last window ends at 4096, 34816 and 130000 tokens |
| server | `tools/mtp_server_check.sh` (see below) |

| Configuration | Flags | Purpose |
|---|---|---|
| g2 | `--mtp 2` | the default path (MTP and gated n-gram drafts), as run B of Tier 2 |
| m2 | `--mtp 2`, `XTX_Q4_NGRAM=0` | the MTP head only, 2 drafts in each round: the clean measure of the round time |
| a3 | `--mtp 3 --mtp-adaptive on` | the nearest `generate` setting to the server (`--spec-type draft-mtp --spec-draft-n-max 3 --mtp-adaptive on`) |
| m3a | `--mtp 3 --mtp-adaptive on`, `XTX_Q4_NGRAM=0` | the adaptive draft count with the MTP head only |

All runs use `-ctk f16 -ctv q8_0`, `--ub 2048`, `--budget-mb 23500`, `--ple on` and `--ignore-eos`. The short prompts
use `--ctx 8192`, the long windows use `--ctx 133120`. Each prompt list starts with a warmup prompt. The tools do not
use its numbers.

Differences between `generate` and the server: `generate` does not apply the tool-call grammar, and it does not change
the draft count inside a tool call (`XTX_Q4_TCDEPTH`). The teacher-forced runs set `XTX_Q4_TCDEPTH=0` for the same
reason. The server mode tests the real server path.

#### Why the teacher-forced mode is necessary

When a change modifies the numerics on purpose, the greedy text changes. Then the acceptance of the generated text
changes because the text changes, not only because the drafter changes. Example: at 130k tokens one text gave 84.4 % for
one build and 64.0 % for the other build, but the two texts were different.

The teacher-forced mode removes this effect. For a build that decodes its own greedy text, the teacher-forced counters
are equal to the generated counters. Thus the comparison is:

- build A: the generated counters of A on the text of A (`gen_m2`, `gen_m3a`, `long_m2`, `long_m3a`);
- build B: `xtx spec-tf` of B on the same text (the prompt ids and the plain greedy ids of the check run of A).

The tf mode also runs B on its own text for 12 prompts (`--tf-self`). There the teacher-forced counters must be equal to
the generated counters. If they are not equal, `mtp_compare.py` gives a warning: then the method is not exact for this
build.

`xtx spec-tf` is in the builds from commit 48078c4 (2026-12-14) on. The reference build (c844031) does not have it. For that
build, use the order above: run the reference build without the tf mode, then run the new build with `--tf-ref`.

#### Server check

`tools/mtp_server_check.sh` starts `xtx serve` in the development container on port 8091 (never 8080), on 127.0.0.1
only. It uses `-c 16384` and `--kv-pool-tokens 49152` for `-np 3`, so it needs approximately 18 GB of VRAM. It sends all
prompts at temperature 0, with `max_tokens` 96:

| Server | Passes |
|---|---|
| off1: `--spec-type none`, `-np 1` | sequential (the reference outputs) |
| on1: `--spec-type draft-mtp --spec-draft-n-max 3 --mtp-adaptive on`, `-np 1` | sequential, 3 concurrent |
| off3: `--spec-type none`, `-np 3` | sequential, 3 concurrent |
| on3: draft-mtp, `-np 3` | sequential, 3 concurrent |

Options for the launch trace (`tools/trace_gate.sh --runs server` uses them):

- `--servers LIST`: start only these servers (for example `"off1 on1"`). Without `off1`, the tool does not compare the
  outputs.
- `--trace`: each server writes a launch trace to `OUT/<server>.trace.txt` (OUT must be in the tree). Only the sequential
  passes run, because the order of concurrent requests depends on the timing. Before the tool stops a server, it waits
  until the trace file does not grow for 3 s (the engine can save the prompt cache after the last response).

All passes must give the outputs of off1: content, reasoning and tool calls. A build that serves only one slot skips
`-np 3` and the tool writes a note. The prompt cache is on, so the later passes also test the cache restore with
speculative decoding.

#### How to compare two builds

1. Stop the service that holds the GPU.
2. Run the reference build: `tools/mtp_gate.sh --tree REF_TREE --out REF_TREE/out/mtp/ref`.
3. Run the new build: `tools/mtp_gate.sh --out out/mtp/new --tf-ref REF_TREE/out/mtp/ref`.
4. Compare: `python3 tools/mtp_compare.py REF_TREE/out/mtp/ref out/mtp/new`.
5. Start the service again.

The result directory must be inside the tree, because the container sees only the tree. `--quick` runs only the gate
prompts with the modes check and gen (configurations g2 and m2). Use `--modes` and `--configs` to select other parts.

`mtp_compare.py` pairs the prompts of the two builds. It shows the acceptance, the tokens per round and the ms per round
for each category and for all prompts. The confidence interval (CI) is a 95 % bootstrap interval of the paired
difference: the tool takes random samples of the prompts with replacement and calculates the ratio of the sums for
both builds on the same sample.

| Rule | Result |
|---|---|
| A verify row differs from a plain decode step (A or B) | FAIL |
| A speculative output differs from the plain greedy output of the same build | FAIL |
| The server check of A or B finds a different output | FAIL |
| Teacher-forced tokens per round, all short prompts: the CI is fully below -3 % | FAIL |
| Teacher-forced tokens per round: the point value is below -1.5 % (all short prompts, or one long-context depth) | WARN |
| Teacher-forced tokens per round in one category: the CI is fully below -3 % | WARN |
| ms per round of configuration m2 is more than 3 % worse and the CI does not include 0 | FAIL |
| ms per round of configuration m2 is more than 1.5 % worse | WARN |
| The teacher-forced self check is not exact | WARN |

The options `--tf-fail`, `--tf-warn`, `--ms-fail` and `--ms-warn` change the limits. The acceptance and the tokens per
round of the generated mode are only information, because the texts can be different.

Why these limits:

- The teacher-forced counters are deterministic. Two runs of one build give the same values. Thus the CI shows only the
  differences between the prompts. A known numerics change (the f16 epilogue, KL 0.004 to 0.008) changed the
  teacher-forced tokens per round by -0.3 % to -0.4 % at 4k and 130k tokens. A limit of -3 % is approximately 10 times
  this effect.
- ms per round: two runs of one build on the gate prompts differed by 0.4 % (all prompts) and by approximately 1 % for
  one prompt, after the first two prompts. The first prompt of a process includes the graph capture. Thus each list
  starts with a warmup prompt. Measure the noise again on your computer before you make the limits smaller.

#### Time

| Part | Time (approximately) |
|---|---|
| render (CPU, first run only) | 10 s |
| check, 74 prompts | 4 min |
| gen, 4 configurations | 5 min |
| long, 4 runs of 11 windows | 10 min |
| tf, 74 prompts + 11 windows + 12 self prompts (one process each) | 20 to 30 min |
| corpus | 3 min |
| server | 8 min |
| reference build (no tf, no corpus) | 27 min |
| new build with `--tf-ref` | 55 min |
| `--quick` | 4 min |

Each `spec-tf` process loads the model again. This load time controls the time of the tf mode. The values are
estimates: measure them on the first run.

#### If the suite fails

- "verify rows differ": the speculative path does not agree with plain decode. Run Tier 2 and `xtx q4-sample-test`.
- "speculative output differs from the plain greedy output": the same error, seen in the generated text.
- "SERVER CHECK FAIL": the server output changes with speculative decoding, with the slot count or with concurrent
  requests. The tool shows the first different character for each prompt. Examine the batched MTP path and the prompt
  cache.
- Teacher-forced tokens per round FAIL: the drafter (MTP head, draft head, n-gram drafter) or the hidden state that it
  uses changed. Examine the categories: a problem in one category (for example tools) points to a special path.
- ms per round FAIL: compare the profiles (Tier 4) of the two builds.

### Reference Files

| File | Written by | Content |
|---|---|---|
| `tests/ref/qwen4_model.json` | `XTX_REGEN_REF=1 cargo test model_description_fixture` | model description |
| `tools/ref/ident_gate.ref` | `tools/ident_gate.sh --update` | greedy output hashes |
| `tools/ref/perf_baseline.json` | `tools/perf_gate.sh --write-baseline` | speed baseline |
| `tools/ref/kl_ref.json` | `tools/kl_gate.sh capture` | logits summary |
| `tools/ref/prof_baseline.json` | `tools/prof_gate.sh --write-baseline` | GPU time per group |
| `tools/ref/launch_trace.json` | `tools/trace_gate.sh capture [--runs LIST]` | launch trace summary, one entry per trace run (the full traces are local: `out/trace/reference.txt`, `out/trace/reference-RUN.txt`) |
| `tools/mtp_prompts/prompts.jsonl` | by hand (no generator) | MTP suite prompts |

## Environment Variables

The README table of `xtx` (before the model files) listed the main switches; this table has all the switches of Qwen4.
`on` / `off`: unset is the default; `0` turns an on-switch off; `1` turns an off-switch on.

| Variable | Default | Effect |
| --- | --- | --- |
| `XTX_TEST_MAX_NEW` | not set | Test hook: at most this number of generated tokens for each request |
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
| `XTX_Q4_MODEL` | the `UD-IQ3_XXS` file (`tools/env.sh`) | the Qwen4 model file inside the container (gate tools without `--profile`, model-gated Tier 0 tests) |
| `XTX_Q4_QSA` | on | QSA sparse attention when ctx > top-k + pool - 1 (`0` = dense attention) |
| `XTX_Q4_MTP_Q8` | on | convert the MTP block mixers to Q8_0 (`0` = the original Q4_K mixers) |
| `XTX_Q4_TEST_VOCAB` | unset | tests only: keep the first V rows of the LM head |
| `XTX_Q4_ROUTER_BF16` | unset (BF16 when every value is exact in BF16) | `0` = FP32 routers, any other value = force BF16 |
| `XTX_Q4_ROUTER_BF16_LOG` | unset | print how many router values the BF16 rounding changes |
| `XTX_Q4_GDNPF` | `0` (off) | N extra workgroups of the GDN launch prefetch `ssm_out` |
| `XTX_Q4_ATTPF` | `96` | extra workgroups of the decode / verify attention prefetch `attn_output` (`0` = off) |
| `XTX_Q4_SCSEL` | off | QSA pool score and top-k select in one launch (`1` = on) |
| `XTX_Q4_SCSEL_G` | `48` (at least 5) | workgroups of the `XTX_Q4_SCSEL` launch |
| `XTX_Q4_COPYFOLD` | on | the argmax / spec_finish kernels do the 4-byte copies after them |
| `XTX_Q4_GDNOUT_FUSE` | off | the `ssm_out` GEMV inside the GDN launch (needs `XTX_Q4_GDNPF` >= 1) |
| `XTX_Q4_SELATT_DEC` | on | decode attends through the selection list (`0` = gather + `fdx_hh`) |
| `XTX_Q4_SEL2` | on | 12-bit histogram select `q4_idx_select2` / 3 (`0` = `q4_idx_select`) |
| `XTX_Q4_SEL3` | on | 3-pass radix select for the rows above 8192 pools (needs `XTX_Q4_SEL2`) |
| `XTX_Q4_MIXV` | on | `q4_mixer_v`, and `q4_mixer_vs` for 4 or more tokens (`0` = `q4_mixer`) |
| `XTX_Q4_SCOREP` | on | paged indexer score with packed wave sums |
| `XTX_PLE_RAM` | off | `1` = the whole PLE table in host memory (11.5 GB), so no gather waits for the disk |
| `XTX_VERIFY_LOAD` | off | `1` = read the weights back from the device after the load and compare them with the file |
| `XTX_KV_COLD_TOKENS` | `0` | default of `--kv-cold-tokens` (`0` = K/V tier off) |
| `XTX_VIT_NOAHEAD` | off | set = the weights of the vision tower are uploaded between the products, not during them (for tests) |
| `XTX_PLE_ROWS_MB` | `640` | host cache of PLE table rows in MB (`0` = off) |
| `XTX_Q4_PROMOTE` | on | copy the selected cold pools to VRAM before the sparse attention (`0` = read them in host memory) |
| `XTX_Q4_PROMOTE_PF` | on | the same in the prefill |
| `XTX_Q4_COLD_AGE` | `0` | replace first the VRAM copies that were not used for this many rounds (`0` = off) |
| `XTX_Q4_COLD_IDLE` | `32` | pages copied to host memory per step while the server has no work (`0` = off) |
| `XTX_Q4_COLD_STALE` | `60` | seconds after which the pages of an idle conversation count as stale |
| `XTX_Q4_IC` | on | the `XTX_IC` cache policy on the Qwen4 decode and MTP paths |
| `XTX_Q4_HCFUSE` | `3` | hyper-connection launches: `0` three launches, `1` `hc_pre_down` + `up_mix`, `2` `q4_mixer`, `3` `q4_mixer` + router |
| `XTX_Q4_QSASPLIT` | `9` (QSA_SCR / 256; 1 to 64) | splits of the QSA decode / verify attention |
| `XTX_Q4_SHORT` | on | `0` = no QSA short path |
| `XTX_Q4_MOEBM` | by ubatch size | `64` or `128`: force the M tile of the grouped MoE GEMMs |
| `XTX_Q4_MOE_TIGHT` | off | grouped MoE GEMM grid of rows / bm + 256 tiles (`1` = on) |
| `XTX_Q4_SWIGLU_EPI` | on | the gate / up GEMMs write f16(silu(g) * u) from the epilogue |
| `XTX_Q4_WMMAF_MASK` | `7` | bit 0 router, bit 1 `ple_kv`, bit 2 `idx_proj` (the projections of `XTX_Q4_WMMAF`) |
| `XTX_Q4_HCPF_UPMIX` | unset | `fused`: up GEMM and mix in one kernel (`q4b_up_mix`) |
| `XTX_Q4_HCDEFER` | off | prefill non-GEMM kernel variant (bit-identical) |
| `XTX_Q4_HCPRE_LDS` | off | prefill non-GEMM kernel variant (bit-identical) |
| `XTX_Q4_MIX4V` | off | prefill non-GEMM kernel variant (bit-identical) |
| `XTX_Q4_IDXS5` | on | prefill non-GEMM kernel variant (bit-identical) |
| `XTX_Q4_GDNPRE8` | off | prefill non-GEMM kernel variant (bit-identical) |
| `XTX_Q4_MASKSTAT` | unset | debug statistics of the prefill attention mask |
| `XTX_Q4_MOE_WGS` | `192` (32 to 768) | persistent MoE workgroups |
| `XTX_Q4_MOE_SPLIT` | `64` (64 to 127) | persistent MoE split threshold |
| `XTX_Q4_MARGIN` | off | margin gate of the second draft: `log` (print the margins), or a number T (verify the second draft only when its margin >= T) |
| `XTX_Q4_MARGIN_D1` | unset | with `XTX_Q4_MARGIN=T`: a round whose first margin is < T1 verifies no draft |
| `XTX_Q4_ARGMAX_MB` | on | the verify argmax with 64 workgroups per row |
| `XTX_Q4_VATT` | on | the verify attention as one launch per op for the B tokens |
| `XTX_Q4_VGATHER` | 16-cell tiles | `8` = `q4v_kv_gather` |
| `XTX_Q4_MTP_NT` | on | the MTP block follows `XTX_IC` |
| `XTX_Q4_INGEST` | unset | `token`: the MTP ingest token by token |
| `XTX_Q4_HOST_FAST` | on | the fast host code of the MTP round |
| `XTX_Q4_ABFUSE` | on | the verify `ssm_beta_alpha` GEMV inside the GDN launch |
| `XTX_Q4_VSCORE` | on | verify score kernel |
| `XTX_Q4_VSCORE_G` | `384` | workgroups of the verify score kernel |
| `XTX_Q4_VSCORE_SPLIT` | on | split verify score kernel |
| `XTX_Q4_INGEST_TRIM` | on | trimmed MTP ingest |
| `XTX_Q4_INGEST_IDXB` | on | batched indexer in the MTP ingest |
| `XTX_Q4_SELATT` | on | the verify attends through the selection lists |
| `XTX_Q4_PLE_BATCH` | on | the verify `ple_kv` projection in one batched launch |
| `XTX_Q4_TCDEPTH` | 3 when nd >= 3 | drafts inside a tool call |
| `XTX_Q4_DRAFT_IDS` | unset | print the draft ids of every round (test aid) |
| `XTX_PLE_THREADS` | `64` (at least 1) | PLE gather threads |
| `XTX_Q4_ADMIT_GUARD` | on | KV pool room check before a concurrent slot is admitted |
| `XTX_Q4_DEC_PER_CHUNK` | `4` (1 to 32) | decode steps between concurrent prefill chunks |
| `XTX_LAYOUT_DUMP` | unset | `FILE`: the loader writes the weight plan to FILE (`docs/TESTING.md`, "Weight layout") |
| `XTX_Q4_DEQ_FAST` | all `_fd` types | the quantised-weight prefill GEMMs use the fast-dequantisation `_fd` kernels |
| `XTX_Q4_FATTN_PT` | `1` | hot pass variant of the f16 QSA attention kernel (0 original, 1 tile-outer QK, 2 full-row fragment) |
| `XTX_Q4_GEMM_PIPE` | `1` | software-pipelined K-loop of the `_fd` GEMMs (bit mask; `0` = off) |
| `XTX_Q4_GEMM_PIPE_TYPES` | `all` | the quant types that use `XTX_Q4_GEMM_PIPE` |
| `XTX_Q4_GEMM_BM256` | off | the dense plain GEMMs with BM 128 run the BM 256 pipelined kernel (`1` = on) |
| `XTX_Q4_MOEFUSE` | on | routed and shared experts in one launch (`0` = separate launches) |
| `XTX_Q4_Q8I8` | off | prefill Q8_0 GEMMs on the int8 WMMA (not bit-identical); not for the attention projections |
| `XTX_Q4_NGRAM_D` | `7` with SuffixDecoding, else `4` | n-gram draft length |
| `XTX_Q4_NGRAM_K` | `4` | n-gram match length (back-off down to `XTX_Q4_NGRAM_KMIN`) |
| `XTX_Q4_NGRAM_KMIN` | `2` | smallest n-gram match length |
| `XTX_Q4_NGRAM_GATE` | the gate | `always`: every n-gram proposal is used (identity and stress tests) |
| `XTX_Q4_NGSYNC_FULL` | off | `1`: full n-gram state sync |
| `XTX_Q4_PAGED_PERM` | off | `1`: scrambled physical page allocator (parity tests) |
| `XTX_GDN_CHUNK_MIN` | `64` | shortest prefill that uses the chunked GDN scan |
| `XTX_MTP_ADAPTIVE` | as `--mtp-adaptive` | draft-count policy of `xtx serve` when `--mtp-adaptive` is not given |
| `XTX_MTP_COST` | built in | round cost model when `--mtp-cost` is not given |
| `XTX_MTP_COST_COMPACT` | built in | round cost model with the compact draft head when `--mtp-cost-compact` is not given |
| `XTX_ARG_DRAFT_VOCAB` | `0` (the Docker image sets `32768`) | `--draft-vocab N`: MTP draft steps use only N rows of the LM head |
| `XTX_ARG_DRAFT_VOCAB_STATE` | unset | `--draft-vocab-state FILE`: the adaptive draft vocabulary is saved to FILE |

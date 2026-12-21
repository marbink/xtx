# Testing xtx

This document tells you how to test xtx. It has five tiers. Each tier finds a different type of error.
Run the tests on your computer. One script runs all the tiers: `tools/test_all.sh`.
More checks make a refactor safe (see "Refactor safety"): the launch trace, the kernel resource and code hash check, the
weight-layout check, the model lint and the A/B comparison of two builds.

## Summary

| Tier | What it checks | Command | GPU | Model | Time |
|---|---|---|---|---|---|
| 0 | CPU logic: GGUF, tokenizer, chat template, dequantization reference, sampler, drafter, KV pool, server JSON | `tools/test_all.sh --tier0` | no | no | 30 s |
| 1 | GPU kernels against a CPU reference | `tools/test_all.sh --gpu` | yes, 300 MiB | no | 30 s |
| 2 | Greedy output of 21 prompts is identical to the reference | `tools/test_all.sh --gate` | yes, full | yes | 5 min |
| 3 | Speed (prefill, decode, MTP2, TTFT) and logits (KL) | `tools/test_all.sh --perf` | yes, full | yes | 20 min |
| 4 | GPU time per kernel group | `tools/test_all.sh --prof` | yes, full | yes | 3 min |
| R | Kernel resources: VGPR, occupancy, LDS, scratch, spills | `tools/test_all.sh --res` | no | no | 1 s |
| C | Kernel code hash: the instructions of each kernel (and the resources) | `tools/test_all.sh --code-hash` | no | no | 20 s |
| L | Weight layout: tensor offsets, padding and conversions of the loader plan | `tools/test_all.sh --layout` | no | no (`--model`: yes) | 1 s |
| N | Model lint: model names and constants outside the model modules (report only) | `tools/test_all.sh --lint` | no | no | 1 s |
| T | Launch trace: each kernel launch, grid, block, LDS, arguments | `tools/test_all.sh --trace` (run `decode`; all runs: `tools/trace_gate.sh check --runs all`) | yes, full | yes | 1.5 min (all runs: 12 min) |
| A/B | Speed and logits of two builds, measured alternately | `tools/ab_compare.sh --ref-tree DIR` | yes, full | yes | 6 min (quick) |
| MTP | Speculative decoding: verify rows, acceptance, round time, server identity | `tools/test_all.sh --mtp` | yes, full | yes | 30 to 55 min |

`tools/test_all.sh --all` runs tiers 0 to 4, R, C, L, N and T in sequence. The script stops at the first failure. The exit code is not 0
when a tier fails. Use `--build` to build the kernels and `target/release/xtx` first. Use `--wait S` to wait S seconds
for a free GPU.

Exit codes of all tools:

- 0: pass.
- 1: a test failed, or a value is worse than the limit.
- 2: the run did not complete (for example, no binary or a crash).
- 3: the GPU is busy. This is not an engine error.

## Before you merge a change

| Change | Tiers that must pass |
|---|---|
| Documentation or tools only | 0 |
| Host code (server, tokenizer, chat, scheduler, KV pool) | 0, 2 |
| Model description (GGUF loading, tensor map, hyperparameters) | 0 (with `--model`), 1, 2 |
| A kernel or a kernel launch | 0, R, 1, 2, T, 3, 4 |
| A refactor that must not change the GPU work | 0, C, L, N (each commit), then see "Refactor safety" |
| MTP head, drafter, verify path, batched decode or the server scheduler | 0, 2, MTP |
| A default switch (environment variable) | 0, 2, 3 |
| A new model or a new input type (for example vision) | all tiers, then make new references |

If a change must change the output on purpose, do not change a limit. Write the new reference with the explicit option
of the tool (`--update`, `--write-baseline`, `capture`, `XTX_REGEN_REF=1`). Tell the reviewers why the output changed.

## GPU safety rules

A GPU page fault can stop the computer. Obey these rules:

- The tools do not stop or kill other processes. If a different process uses the GPU, the tool stops with exit code 3.
- Tiers 2, 3 and 4 need approximately 23 GB of VRAM. Stop the service that holds the GPU yourself before you start them.
  Start it again after the test.
- "hipMalloc: out of memory" means that the GPU is busy. It is not an engine error.
- Tier 1 uses small buffers with a guard area after each output buffer. The test stops if a kernel writes past the end.
- All tests build and run in the development container (`tools/env.sh`, `run.sh`).
- The GPU tiers use the model in `XTX_Q4_MODEL` (default in `tools/env.sh`: the Qwen4 UD-IQ3_XXS file). `XTX_MODEL`
  defaults to the same file.

## Tier 0: CPU tests

Command: `tools/test_all.sh --tier0` (or `cargo test --release --offline` in the container).
Add `--model` to also run the tests that read the real GGUF files. These tests do not use the GPU. They read the Qwen4 file
(`XTX_Q4_MODEL`) and the file of the dense validation model (`XTX_DENSE_MODEL`, default: the Llama-3.2-1B-Instruct `Q8_0`
file of the bartowski repository under `/models`). A test skips with a note when its file is not there.
Time: 15 s to build, less than 1 s to run (6 s with `--model`).

The tests are in `src/testsuite/` and in the `#[cfg(test)]` modules of the source files.

| Area | File | Reference |
|---|---|---|
| GGUF read, all value types, alignment, bad files, split files, PLE shard | `gguf_t.rs` | files written by the test |
| Model description (hyperparameters, expected tensor map, PLE rows) | `gguf_t.rs` | `tests/ref/qwen4_model.json` |
| Dequantization reference for 14 quant types (Q5_K since C10) | `quant_t.rs`, `qref.rs` | gguf-py output in `tests/ref/quant_fixtures.json` |
| Tokenizer (synthetic vocabulary, real vocabulary) | `tok_t.rs` | llama.cpp token ids in `tests/ref/tokenizer_cases.json` |
| Chat template (22 requests, 3 errors) | `chat_t.rs` | llama.cpp output in `tests/ref/chat4_cases.json` |
| Tokenizer, `llama3` pre-tokenizer (`llama-bpe`): splitter rules, BOS (`tok_t.rs`); real Llama 3.2 vocabulary (59 texts, end-of-generation ids) | `llama32/mod.rs` | llama.cpp token ids in `tests/ref/llama32/tokenizer_cases.json` |
| Dense model: hyperparameters, tensor map, weight plan (synthetic files); Llama 3.2 1B description and layout hash; the engine layout (the weight addresses of the forward pass, made with fake addresses) is equal to the plan | `llama32/mod.rs`, `dense/mod.rs` | `tests/ref/llama32/model.json` |
| Llama 3 chat template (20 requests, 1 error), prompt and prefill token ids | `llama32/chat_t.rs` | llama.cpp output in `tests/ref/llama32/chat_cases.json` |
| Muse-Glimmer: tokenizer (`inkling2`, 59 texts), chat format (33 bodies; tools refused), prompt token ids, the content text of `xtx serve` (control tokens not rendered, as llama.cpp); model description, window pattern, KV slots and memory need, engine layout (hash `8edfff4c9406fbb6`) | `tok_t.rs` (`inkling2` rules), `muse/mod.rs`, `muse/chat_t.rs` | `tests/ref/muse/tokenizer_cases.json`, `tests/ref/muse/chat_cases.json`, `tests/ref/muse/model.json` |
| RoPE llama3 frequency factors | `rope_t.rs`, `llama32/mod.rs` | the `rope_freqs.weight` tensor of Llama 3.2 1B |
| KV cache byte sizes with a head-dim parameter | `kvfmt_t.rs` | the old formulas (head dim 256) |
| N-gram and suffix drafter | `ngram_t.rs` | brute-force search |
| Paged KV pool and prefix cache | `kvpool_t.rs` | shadow model (random operations) |
| Server request parsing, response JSON, streaming chunks, tool calls | `server_t.rs` | OpenAI field shapes |

If a test fails:

- Fixture tests (`tests/ref/*.json`): the code no longer agrees with gguf-py or llama.cpp. Find the error in the code.
  Change a fixture only if the reference itself changed. The generators are `tools/gen_quant_fixtures.py` and
  `tools/gen_text_fixtures.py`.
- `llama32_model_description`: the Llama 3.2 model description changed. If the change is correct, run
  `XTX_REGEN_REF=1 cargo test llama32_model_description` with the model and examine the diff of `tests/ref/llama32/model.json`.
- `model_description_*`: the model description changed. If the change is correct, run
  `XTX_REGEN_REF=1 cargo test model_description_fixture` with the model and examine the diff of `tests/ref/qwen4_model.json`.
- Server shape tests: a client can stop working. Examine the JSON field that the message names.

## Tier 1: GPU kernel tests

Command: `tools/test_all.sh --gpu` (the tests have `#[ignore]`; they run with `cargo test -- --ignored gpu_`).
Time: 30 s. VRAM: less than 300 MiB, so the tests can run while a different process holds most of the GPU.

Each test gives random input to one kernel family and compares the output with a CPU reference. The table shows the
limit and the worst value of the first run (2026-12-18, RX 7900 XTX; dense tests 2026-12-21).

| Test | Kernels | Limit | Worst value |
|---|---|---|---|
| `gpu_dequant_matches_cpu_reference` | dequant, 14 types (Q5_K since C10) | bit-exact | bit-exact |
| `gpu_quantize_q8_activations` | q8 activation quantization | exact rule | exact |
| `gpu_gemv_matches_cpu_reference` | GEMV, 14 types (Q5_K: 2.1e-8, 8.0e-4), dense and MoE expert ids, K 512 / 2048 | 3e-7 relative (same q8 x), 1e-2 (f32 x) | 2.9e-8, 1.2e-3 |
| (same test) | f32-activation GEMV (F32, F16, BF16) | 3e-7 | 2.2e-8 |
| `gpu_gemm_matches_cpu_reference` | WMMA GEMM, 11 types (Q5_K: 1.1e-6), BM 64 / 128 / 256, f16 epilogue, SwiGLU epilogue, grouped MoE tiles | 1e-5 relative, 1 to 2 f16 ulp | 1.3e-6 |
| `gpu_argmax_rows_ties_and_infinities` | argmax over 248320 values | exact (lowest index wins) | exact |
| `gpu_moe_route_top8` | MoE router top-8 and weights | exact ids | exact |
| `gpu_qsa_topk_select` | QSA indexer top-k selection, decode and batched | exact rule | exact |
| `gpu_attn_prep_norm_rope_kv_store` | Q/K RMSNorm, partial RoPE (64 of 256), KV store f16 and q8_0 | f16 storage rounding | 4.9e-4 |
| `gpu_gdn_scan_matches_recurrence` | GDN scan, sequential and chunked | 2e-6 / 5e-3 | 1.4e-7 / 5.5e-4 |
| `gpu_dense_embed_q8_0` | dense: embedding of Q8_0 rows (an id out of range gives a row of zeros) | bit-exact | bit-exact |
| `gpu_dense_rmsnorm` | dense: RMSNorm, also in place | 2e-6 relative | 1.3e-7 |
| `gpu_dense_rope_kv_store` | dense: RoPE "norm" with the llama3 frequency factors on Q and K, the K and V store (f16, ring slot), head dim 64 and 128 | 1e-3 (Q), 3e-3 (K, f16) relative to the pair | 1.0e-4, 3.7e-4 |
| `gpu_dense_swiglu_add` | dense: SwiGLU and the residual add | 2e-6 relative, bit-exact | 1.6e-7, bit-exact |
| `gpu_dense_attn_decode` | dense: split-K decode attention and merge over an f16 KV cache, head dim 64 / group 4 and 128 / group 16, global and window (ring) layers, 1 to 32 splits, gated merge | 6e-6 relative to the mean of p \|V\| | 5.9e-7 |
| `gpu_dense_rmsnorm_h` | dense: RMSNorm with an f16 output (input of the prefill GEMMs) | bit-exact against f16 of `dn_rmsnorm` | bit-exact |
| `gpu_dense_rmsnorm_heads` | dense: QK-norm of the batched prefill (`dn_rmsnorm_heads`, Q and K heads of a fused QKV row with a stride) | bit-exact against `dn_rmsnorm` per head row; V and padding unchanged | bit-exact |
| `gpu_dense_attn_prefill` | dense: causal prefill attention of T tokens and merge with f16 output, head dim 64 / group 4 and 128 / group 16, start positions 0 to 300, 1 to 3 splits | 6e-4 relative (one f16 rounding is at most 4.9e-4) | 4.8e-4 |
| `gpu_dense_rope_nope` | dense (Muse): a layer without RoPE (`n_rot` 0): Q unchanged, K and V stored as f16 at the ring slot, the same at every position, no other slot written | bit-exact | bit-exact (2.3 run) |
| `gpu_dense_embed_q4_k` | dense (Muse): embedding of Q4_K rows, n = 256 and 6656 (an id out of range gives a row of zeros) | bit-exact against the CPU reference | bit-exact |
| `gpu_dense_softcap` | dense (Muse): LM head scale and soft cap `c * tanh(x * s / c)` (order of llama.cpp), also in place; no cap: `x * s` | 2e-6 relative to max(\|y\|, 1e-3 c); bit-exact without cap | 1.7e-7, bit-exact |
| `gpu_dense_attn_prefill_window_gate` | dense (Muse): prefill attention d128/g16 with window 2048 on a ring (kv_ctx = window + 64, positions up to 3 x kv_ctx), global layers, and the gated f16 merge `dn_attn_merge_pre_d128_gate` | 6e-4 relative (one f16 rounding; denominator at least 2^-14, the smallest normal f16) | 5.8e-4 |

The dense tests (`src/testsuite/dense/gpu_t.rs`) put a guard zone before and after every buffer. They also fill the KV
caches with the sentinel and check that a launch writes only its own slots. Run them alone with
`cargo test --release -- --ignored --test-threads=1 gpu_dense_`.

Not in Tier 1: the sampled (non-greedy) path, the flash-attention decode kernels, and the fused Qwen4 kernels (hc mixer,
PLE). Tier 2 tests them end to end.

If a test fails: the message gives the kernel, the type, the size and the worst element. A failure after a kernel change
is an error in the kernel. Do not increase a limit to make a test pass. If you change the arithmetic on purpose (for
example a new summation order), measure the new worst value and set the limit near 10 times that value. Write the reason
in the test.

## Tier 2: greedy identity gate

Command: `tools/ident_gate.sh` (or `tools/test_all.sh --gate`).
Time: 5 min (2 runs of 21 prompts, 128 tokens each). Needs the full GPU.

The gate runs `xtx generate` on the 21 prompts in `tools/m4_prompts/*.txt` and `tools/q6_prompts/*.txt`:

- Run A: `XTX_CHECK=1 --mtp 4 --mtp-force`. Each verify row is compared with a plain decode step. Every prompt must show
  "129 compared, 0 differing".
- Run B: the default path (`--mtp 2`, n-gram drafts).

Both runs must give the same text. The hash of the text (md5 of all "generated text" lines, first 8 characters) must
agree with `tools/ref/ident_gate.ref`. The reference hash is `8567fea1` (build e6f3dfb, default KV cache f16 K and q8_0 V).

Options: `--quick` (run A only), `--logs A.txt [B.txt]` (examine old logs, no GPU), `--update` (write a new reference),
`-- ENV=VAL` (test a switch).

If the gate fails:

- "verify rows differ": the speculative path does not agree with plain decode. This is always an error.
- "run A and run B differ": the default speculative path changes the output. This is always an error.
- "hash differs": the greedy output changed. The tool shows the prompts that changed. If you changed the numerics on
  purpose, examine the KL check (Tier 3) and then run `--update`.

## Tier 3: performance gate and KL check

Command: `tools/perf_gate.sh` and `tools/kl_gate.sh check` (or `tools/test_all.sh --perf`). Time: 18 min and 1 min.
Needs the full GPU, no other GPU load, and default clocks.

`perf_gate.sh` runs `xtx decode-bench` at the depths 4096, 34816 and 130000 tokens. It does 3 rounds and changes the
depth in each round. Each value is the median of the 3 rounds.

| Value | Meaning |
|---|---|
| `pp_cold` | first prefill of the process (tokens/s) |
| `pp_warm` | median of 3 warm prefills (tokens/s) |
| `tg_plain` | plain greedy decode, 128 tokens (tokens/s) |
| `tg_mtp2` | MTP2 decode, 128 tokens (tokens/s) |
| `ttft_s` | time to first token, the cold prefill time (s) |
| `mtp2_ms_round` | MTP2 time per round (ms), information only |
| `mtp2_acc_pct`, `mtp2_tpr` | MTP2 acceptance (%) and tokens per round, information only |

The result goes to `out/gate/perf-*/perf.json`. The tool compares it with `tools/ref/perf_baseline.json`:

| Value | FAIL | WARN | Measured run-to-run noise |
|---|---|---|---|
| `pp_warm` | more than 3 % worse | more than 1.5 % worse | less than 1 % |
| `tg_plain` | more than 3 % worse | more than 1.5 % worse | less than 2 % |
| `tg_mtp2` | more than 3 % worse | more than 1.5 % worse | less than 5 % at 130k tokens |
| `pp_cold`, `ttft_s` | never | more than 10 % worse | 4 % to 27 % (27 % at 4096 tokens) |

The first prefill of a process includes one-time costs (page cache, first kernel use). Thus the cold values only give a
warning. Use `--fail`, `--warn` and `--cold-warn` to change the limits. The greedy output hash at each depth must not
change. Write a new baseline only with `--write-baseline`. Each verdict prints one line "what to do".

MTP2 in `decode-bench` drafts on its own generated text. When the numerics change, the text changes, and then the
acceptance and the MTP2 tokens/s change too. `decode-bench` uses no n-gram drafts, so each round has 2 drafts: the time per
round (`mtp2_ms_round`) does not depend on the text. Use it to compare two builds with different numerics.

Reference values (2026-12-15, same command): warm prefill 7112 / 6685 / 6234 tokens/s, plain decode 170 / 176 / 164.5
tokens/s, MTP2 268 / 367 / 259 tokens/s, cold prefill 4339 / 6272 / 6155 tokens/s. If your values are more than 5 %
different, examine the GPU clock and other GPU load before you trust them.

`kl_gate.sh` compares the logits of the last 64 positions of a 4096-token and a 34816-token prompt:

- `capture` writes the reference of the current build: the full logits in `out/kl_ref/` (local, not in git) and a short
  summary in `tools/ref/kl_ref.json` (top-1 tokens, NLL, and the KL of the default path against `XTX_Q4_F16EPI=0`).
- `check` fails if the KL against the local reference is more than 0.002, if fewer than 98 % of the top-1 tokens agree,
  or if the NLL is more than 0.01 worse. A build with identical numerics gives KL 0.
- Known value: the f16 epilogue (`XTX_Q4_F16EPI=7`, the default) costs a KL of 0.004 to 0.008 against the exact path
  (0.0104 at 100k tokens).

If the performance gate fails: run it again one time. If it fails again, run `tools/trace_gate.sh check` and
`tools/kernel_resources.py check` to find the changed kernels, and compare the profiles (Tier 4) of the old and the new
build. If the KL check fails, the numerics changed. Examine the change before you update a reference.

Other options: `--tree DIR` measures the build of a different build tree (see "Build trees"), `--bench-args "ARGS"` adds
arguments to `decode-bench`, `--no-compare` only writes `perf.json`.

## Tier 4: profile check

Command: `tools/prof_gate.sh` (or `tools/test_all.sh --prof`). Time: 3 min (3 runs of 60 s). Needs the full GPU.

Each run is one `xtx decode-bench --profile` process: a 4096-token prompt, one profiled prefill, 64 plain decode steps
and MTP2 rounds with 2 drafts. The integrated profiler (`src/core/prof.rs`) adds a small stamp kernel after each kernel.
It is off by default. When it is off, it costs one atomic load per launch. No new code hook is necessary.

The tool adds the GPU time of each group:

- By role: MoE (routed and shared experts together, because the shared expert is fused into the routed expert kernels),
  attention, QSA indexer and top-k, GDN, hc mixer and norms, LM head, MTP head, PLE, sampling, other.
- By kernel family: GEMV, GEMM/WMMA, hc mixer, GDN, attention, QSA indexer, MoE routing, PLE, argmax.
- Extra rows: launch boundaries (already in the groups) and idle time (unprofiled time minus the sum of kernel times).

Units: ms per token (plain decode), ms per round (MTP2), ms per prefill (prefill). The tool prints the value, the
percentage of the total, the change against `tools/ref/prof_baseline.json` and the noise (maximum minus minimum of the
runs). A group fails if it is more than 5 % AND more than 0.05 ms slower (1 ms for the prefill). Write a new baseline
only with `--write-baseline`.

If the check fails: the line names the group. Compare the two profile files with `tools/prof_compare.py A.json B.json`
to find the kernel.

## MTP suite

Commands: `tools/mtp_gate.sh` (one build), `tools/mtp_compare.py A_DIR B_DIR` (two builds), `tools/mtp_server_check.sh`
(server identity, also a mode of `mtp_gate.sh`). `tools/test_all.sh --mtp [--mtp-ref DIR]` runs them in sequence.
Needs the full GPU.

The suite answers one question: does a change cause an MTP problem? It finds three types of problem:

- A verify row of the speculative path is not equal to a plain decode step. This is always an error.
- The drafts are accepted less often. Then the decode is slower, but the output does not change.
- A round takes more time.

### Prompts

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

### Modes of `tools/mtp_gate.sh`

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

### Why the teacher-forced mode is necessary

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

### Server check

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

### How to compare two builds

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

### Time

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

### If the suite fails

- "verify rows differ": the speculative path does not agree with plain decode. Run Tier 2 and `xtx q4-sample-test`.
- "speculative output differs from the plain greedy output": the same error, seen in the generated text.
- "SERVER CHECK FAIL": the server output changes with speculative decoding, with the slot count or with concurrent
  requests. The tool shows the first different character for each prompt. Examine the batched MTP path and the prompt
  cache.
- Teacher-forced tokens per round FAIL: the drafter (MTP head, draft head, n-gram drafter) or the hidden state that it
  uses changed. Examine the categories: a problem in one category (for example tools) points to a special path.
- ms per round FAIL: compare the profiles (Tier 4) of the two builds.

## Refactor safety

A refactor can make the engine slower and keep the output identical. Example: a kernel that was specialised for the
Qwen4 shapes (hidden size 2048, 256 experts, QSA 4 pools x 128) becomes generic. Then the compiler cannot fold the
constants, the kernel uses more registers, and a launch, a copy or a host synchronisation can be added. The end-to-end
gates show only the result. The checks in this section show what runs on the GPU, and they name the kernel that changed.

| Check | Question | Command | GPU | Time |
|---|---|---|---|---|
| Identity gate | Is the greedy output identical? | `tools/ident_gate.sh` | yes, full | 5 min |
| Launch trace | Is the GPU work identical (kernels, order, grids, blocks, LDS, arguments, copies, synchronisations)? | `tools/trace_gate.sh check [--runs all]` | yes, full | 1.5 min (all runs: 12 min) |
| Kernel resources | Did the code of a kernel get more registers, scratch, spills or less occupancy? | `tools/kernel_resources.py check` | no | 1 s |
| Kernel code hash | Are the instructions of each kernel identical? | `tools/kernel_resources.py check --code` (dev container) | no | 20 s |
| Weight layout | Does the loader put each weight at the same offset, with the same padding and conversion? | `tools/layout_hash.py check` | no | 1 s |
| Model lint | Did a generic file get a new model name or model constant? | `tools/model_lint.sh` | no | 1 s |
| A/B comparison | Is the new build as fast as the reference build? | `tools/ab_compare.sh --ref-tree DIR` | yes, full | 6 min (`--quick`), 45 min (`--full`) |
| Load A/B | Is the multi-slot server as fast under concurrent requests? | `tools/ab_load.sh --ref-tree DIR` | yes, full | 25 min |

### Order of the checks for each refactor step

Do these steps after each step of the refactor. Stop at the first failure and find the cause before you continue.

1. Build: `./build.sh`.
2. Kernel resources and code hash (no GPU): `tools/test_all.sh --code-hash`. A FAIL line names the kernel. If the step
   moves or renames kernels, give the map (see "Kernel code hash").
3. Weight layout and model lint (no GPU): `tools/test_all.sh --layout --lint`. The layout must be "WEIGHT LAYOUT
   IDENTICAL". `tools/test_all.sh --lint` runs the lint in enforce mode: a count must not go up, and `kernels/lib` and `kernels/core` stay at 0.
4. Stop the service that holds the GPU.
5. Identity gate: `tools/ident_gate.sh` (or `--quick`, run A only, 2.5 min).
6. Launch trace: `tools/trace_gate.sh check` (the `decode` run). If the step changes the multi-slot path, the sampler, the
   n-gram verify, the PLE switch or the server, use `--runs` with the applicable runs (or `--runs all`). The result must
   be "TRACE GATE PASS" for each run.
7. Quick A/B: `tools/ab_compare.sh --ref-tree REF_TREE --quick`.
8. Start the service again.

If step 6 shows a difference that you want (for example a new kernel), do step 7. If the A/B result is good, write the
new references (`tools/trace_gate.sh capture`, `tools/kernel_resources.py write-baseline`). Tell the reviewers why the GPU
work changed.

### Order of the checks for the final merge

1. All the steps above.
2. Full A/B: `tools/ab_compare.sh --ref-tree REF_TREE --full` (3 depths, 3 rounds, identity gate of both builds).
3. MTP suite against the reference build (see "How to compare two builds").
4. Performance gate: `tools/perf_gate.sh` and `tools/kl_gate.sh check`.
5. Profile check: `tools/prof_gate.sh`.

### Build trees

The A/B comparison and the launch trace can run the build of a different directory (a build tree). A build tree is a
checkout of xtx with its own build: `DIR/target/release/xtx` and `DIR/kernels/*.hsaco`. To make one for the reference
build:

1. `git worktree add --detach out/reftree main` (or the commit of the reference).
2. `(cd out/reftree && ln -s ../../rust-home rust-home && ./build.sh)`.

The process runs in the container of the tree, with the tree as working directory, because xtx loads the kernels from
`kernels/` in the working directory. The container sees only the tree. A symbolic link to a file outside the tree does
not resolve there. Thus `tools/tree_lib.sh` copies the token file `out/q6w/ids128k.txt` into the tree (a real copy) and
`tools/env.local.sh` (the local image and model settings) when the tree does not have them. It links `rust-home` when
the tree does not have it. The tools that use build trees: `tools/perf_gate.sh --tree`, `tools/ident_gate.sh --tree`,
`tools/trace_gate.sh --tree / --ref-tree`, `tools/ab_compare.sh --ref-tree / --new-tree`.

Do not use a build older than commit 48078c4 as the main reference: it has no `spec-tf` and no server with more than one
slot (for example c844031).

### Launch trace

Commands:

- `tools/trace_gate.sh capture [--runs LIST]`: trace this build and write the reference entry of each run:
  `tools/ref/launch_trace.json` (the summary: hashes and launches per kernel of each segment and graph, one entry per
  run, in git) and the full trace (local): `out/trace/reference.txt` for the run `decode`, `out/trace/reference-RUN.txt`
  for the other runs. The entries of the other runs do not change.
- `tools/trace_gate.sh check [--runs LIST]`: trace this build and compare it with the reference entry of each run.
- `tools/trace_gate.sh check --ref-tree DIR`: trace the build in DIR first, then this build, and compare the two.
- `tools/trace_gate.sh check --tree DIR`: trace the build in DIR and compare it with the stored reference.
- `tools/trace_gate.sh det [--runs LIST]`: trace this build two times for each run. The two traces must be identical.
- `python3 tools/trace_compare.py compare A B [--run NAME]`: compare two traces or two summaries (no GPU).
- `python3 tools/trace_compare.py runs FILE`: show the entries of a reference file and its size.

The trace is in the engine (`src/core/trace.rs`). The environment variable `XTX_LAUNCH_TRACE=FILE` starts it. It is off by
default. When it is off, each hook costs one relaxed atomic load. The trace does not change the GPU work.

Trace runs (option `--runs`, a comma-separated list of names or groups; the default is `decode`):

| Run | Process | What it adds |
|---|---|---|
| `decode` | `xtx decode-bench`: a prompt of 4096 tokens (two prefill chunks of 2048 tokens, `d0` and `d2k`), 32 plain decode steps and 32 tokens of MTP2 rounds, PLE on | the reference run (the first run of the tool) |
| `decode-pleoff` | the same with `--ple off` | the decode step as one graph, the layout without PLE |
| `ngram` | `xtx generate --mtp 2` with the n-gram drafter (`XTX_Q4_NGRAM_GATE=always`), a fixed repeated prompt (`out/trace/ngram_prompt.txt`, the tool writes it), 96 tokens | the verify graphs of forced drafts (1 to 7 drafts) |
| `batch` | `xtx batch-test -np 3 --mtp 2 --no-sampled`, depths 3072, 1024 and 256 tokens, 32 tokens | the multi-slot graphs (`BatchDecoder`, `BatchSpec`, `*_ms` kernels), greedy |
| `batch-sampled` | the same with the sampled tests (the seeds are fixed in `batch-test`) | `sample_b`, `mask_logits`, the penalties |
| `server-off1` | `xtx serve -np 1 --spec-type none`, sequential requests (`tools/mtp_server_check.sh --trace`) | the server path: prompt cache, snapshots, host RAM cache |
| `server-on1` | `xtx serve -np 1` with draft-mtp (3 drafts, adaptive), sequential requests | the server MTP path, the grammar fix-up, the draft vocabulary |

Groups: `cli` (the five runs before the server runs), `server` (`server-off1`, `server-on1`) and `all`. All runs use
`-ctk f16 -ctv q8_0`. The server runs send the prompts of the categories in `--server-cats` (default
`tools,repetitive,multiturn` of `tools/mtp_prompts/prompts.jsonl`: 13 prompts) with `max_tokens` `--server-n` (default
64). A reference entry of a server run is correct only for the settings of its capture: use the defaults.
The option `--bench-args` changes only the runs `decode` and `decode-pleoff`. `ENV=VAL` after `--` changes only the
runs before the server runs.

Time for each traced build: 1.5 min for each of `decode`, `decode-pleoff` and `ngram`; 2 min for each of `batch` and
`batch-sampled`; approximately 3 min for the two server runs together (the model load is included).

Each line of the trace is one operation, in the order that the host sends it:

| Line | Meaning |
|---|---|
| `S label` | segment label of the profiler: `decode step A`, `decode step B`, `q4 mtp2 round`, `batch step`, `prefill ub 2048 d0` |
| `C id`, `E id n` | start and end of a hipGraph capture (n = recorded operations) |
| `G id` | replay of graph id |
| `L kernel gx,gy,gz bx,by,bz lds args` | kernel launch: grid, block, dynamic LDS bytes, one item per argument (`p` = an address) |
| `M kind bytes` | copy (`h2d`, `d2h`, `d2d`, with `a` = asynchronous) or memset (`set`) |
| `Y kind` | host synchronisation (`stream`, `device`, `event`) |
| `R n slot` | start of server request n on a slot (`src/core/serve/engine.rs`, `sched.rs`). This is not an operation. It is not in a hash |

The decode steps and the MTP rounds run as hipGraphs. The trace records the launches at capture time. The stream is
linear, so the capture order is the node order of the graph. The compare tool replaces each `G id` with the operations of
the graph: this gives the order of execution. Addresses change from run to run, so the trace does not record them. The
other argument values are recorded. The graph captures of the multi-slot path (`BatchDecoder`, `BatchSpec`) and of the
server use the same hooks (`Hip::begin_capture`, `end_capture`, `graph_launch`), so the trace records them.

The compare tool shows:

- for each segment label: the steady-state instance (the instance with the most repetitions, for example the graph
  replay of a decode step) and, if it changed, the launches per kernel before and after, and each added, removed or
  moved operation and each changed grid, block, LDS or argument value. The focus labels of the run are first (table
  `RUN_FOCUS` in `tools/trace_compare.py`, stored in the entry);
- for each captured graph (in capture order): the same diff of its nodes;
- for each server request: the number of segment instances of each label (prefill chunks, decode steps, MTP rounds);
- for the whole run stream: the operation count per kernel before and after.

Compare modes:

| Mode | Runs | The verdict uses |
|---|---|---|
| full | `decode`, `decode-pleoff`, `ngram`, `batch`, `batch-sampled` | the graphs (in capture order), the steady-state instance of each label, the per-request counts and the run stream |
| graphs only | `server-off1`, `server-on1` | the graphs (a different capture order is information) and the per-request segment counts. The segments and the run stream are information |

Why the server runs use the graphs-only mode: `batch-test`, `generate` and `decode-bench` do a fixed sequence of steps,
and the number of rounds changes only with the tokens. Their traces must be identical (full mode). The server has an
engine thread that waits for requests with a timeout, and an HTTP thread. With sequential requests and one slot, the
code does not select a step from a time measurement, but this is not proved. Thus the gate does not use the run stream of
a server. Use `--graphs-only` to compare all runs in this mode, and `--full` to compare the server runs in full mode.
`det` always shows the two verdicts when the two traces are different. `check` shows the graphs-only verdict as a note when
a full comparison fails: "graphs-only comparison IDENTICAL" means that only the number or the order of the instances
changed.

The full traces stay in `out/trace/` (local, not in git). The reference in `tools/ref/` contains only the summary: the
hashes and the launches per kernel of each segment and each graph (a graph with the same content as an earlier graph
keeps only a link to it). The file must stay below 200 KB. When a capture makes it larger, the tool removes the
per-kernel tables of the largest entries other than `decode` (field `compact`: 1 = no per-kernel launch hashes, 2 = no
per-kernel counts). The hashes and the per-request counts always stay. A file of the first version (one run) is the
entry `decode`. With the local full trace of the reference, the compare tool shows each changed operation. Without it (for
example on a different computer), it shows the changed segments and graphs, the launches per kernel and the names of the
kernels whose launches changed (the summary has a short hash of the launches of each kernel). Then use `--ref-tree DIR`
for the full diff.

If the trace check fails: the line names the kernel and the segment. A difference only in the run stream (the graphs and
segments are identical) means a different number of rounds: the numerics changed. Run the identity gate. If `det` fails
for a run in full mode and the graphs-only verdict is IDENTICAL, the step count of that run depends on the timing: add the
run to `RUN_MODE` in `tools/trace_compare.py` (graphs only) and capture it again.

### Kernel resources

Commands (no GPU):

- `tools/kernel_resources.py report [--top N]`: the resources of each kernel.
- `tools/kernel_resources.py check`: compare with `tools/ref/kernel_resources.json`.
- `tools/kernel_resources.py compare A.json B.json`: compare two reports (`report --kernels DIR/kernels --out A.json`).
- `tools/kernel_resources.py write-baseline`: write the reference (resources and code hashes; dev container only).

The resource part needs no ROCm tool. The code hash needs `llvm-objdump` (see "Kernel code hash").

The tool reads the AMDGPU metadata note and the symbol table of each `kernels/*.hsaco` (a clang offload bundle). For each
kernel it gives: VGPR and SGPR count, AGPR count (if present), VGPR and SGPR spills, static LDS, scratch per lane, dynamic
stack, wavefront size, maximum workgroup size, kernel argument size and code size.

Occupancy (waves per SIMD) for gfx1100, wave32. These are the rules of the LLVM AMDGPU back end for targets with 1.5 times
the VGPRs:

- A SIMD has 1536 VGPRs (192 KiB register file, 128 bytes per wave32 VGPR). The VGPRs are given in steps of 24.
  A SIMD runs at most 16 waves.
- `waves_vgpr = min(16, floor(1536 / roundup(vgpr, 24)))`. Examples: 96 VGPRs give 16 waves, 97 give 13, 128 give 10,
  168 give 9, 256 give 5.
- SGPRs do not limit the occupancy on gfx10 and later.
- A WGP (2 CUs, 4 SIMDs) has 128 KiB of LDS, given in steps of 1024 bytes:
  `waves_lds = floor(131072 / roundup(lds, 1024)) * ceil(max_workgroup_size / 32) / 4`.
- `occupancy = min(waves_vgpr, waves_lds)`.

This formula gave the same value as the compiler (the `; Occupancy:` line of the hipcc assembly, `tools/isa_dump.sh`) for
all 221 kernels of `dequant.hip`, `paged.hip` and `q4.hip` (2026-12-19). The compiler uses the maximum workgroup size and
the static LDS. A launch with a smaller block or with dynamic LDS (see the launch trace) can have a different occupancy.

| Verdict | Condition |
|---|---|
| FAIL | new or more scratch; more VGPR or SGPR spills; lower occupancy; a new dynamic stack |
| WARN | lower `waves_vgpr` with the same occupancy (the kernel is limited by LDS); more static LDS; more VGPRs with the same occupancy (FAIL with `--strict`); kernel added or removed; other maximum workgroup size |
| info | other changes (code size, SGPR count, kernel argument size, fewer resources) |
| FAIL | code hash changed (see "Kernel code hash") |
| info | kernel moved or renamed, code hash and resources identical |

### Kernel code hash

Command: `tools/test_all.sh --code-hash` (this runs `tools/kernel_resources.py check --code` in the dev container).

A kernel can get different instructions and keep the same register count. Example: a constant that the compiler folded
becomes a kernel argument. The resource check does not see this. The code hash sees it.

For each kernel, the tool disassembles the kernel function with `llvm-objdump` (the ROCm LLVM in the dev container) and
makes the text independent of the position of the kernel:

- It removes the address and encoding comments. Branch operands are relative, so they stay.
- It replaces each PC-relative address (`s_getpc_b64` and `s_add_u32`/`s_addc_u32` with a literal) with the name of the
  symbol, the offset in it and a hash of its bytes (for example the IQ4_NL value table).
- It adds the kernel descriptor (`<kernel>.kd`: register, LDS and scratch settings) with the code entry offset set to 0.
- A call to a function that is not inlined adds the hash of that function (there are none today).

The hash (12 hex digits of a SHA-256) does not depend on the file path, the code object, the kernel name or the address of
the kernel. It is the last item of each kernel line in `tools/ref/kernel_resources.json` (schema 2).

| Option | Effect |
|---|---|
| `--code` | the code hash is necessary: exit 2 when `llvm-objdump` is not found |
| `--no-code` | do not compare the code hash |
| (none) | compare the code hash when `llvm-objdump` is found, else print "code hash: SKIPPED" (for example `--res` on the host) |
| `--rename OLD=NEW` | the kernel `OLD` of the reference is the kernel `NEW` now. Keys are `<file>:<kernel>`. `q4:*=attn:*` maps all kernels of a file |
| `--rename-file FILE` | one `OLD=NEW` per line, `#` starts a comment |
| `--no-name-match` | do not match a removed kernel and an added kernel that have the same name |

By default, the tool matches a removed kernel and an added kernel when their name is unique in the two lists. This is
for a kernel that moves to a different file. The match shows as an info line "moved from ...". A move with the same code
hash and the same resources passes. A name that is in two files (for example `xtx_noop` in `q4` and `prof`, or all `gemv`
kernels in `gemv` and `gemv_nt`) is not matched. Give a rename map for it.

If the code hash changes, compare the text of the two kernels:
`tools/kernel_resources.py code-text --kernels DIR FILE:KERNEL` prints the normalised text that the tool hashes. Do it for
the two builds and use `diff`.

Verification (2026-12-19, in the dev container):

| Test | Result |
|---|---|
| clean build of the same source in a different directory | 2345 of 2345 hashes identical |
| `out/headtree` (e6f3dfb, same kernel source as `main`) | 2345 of 2345 hashes identical |
| all `q4` kernels after a new kernel before them, and `dequant` + `prof` built as one new file | 0 FAIL, 155 kernels "moved" with identical hash; for 6 `q4` kernels the raw code bytes are different (PC-relative offsets), but the hash is identical |
| one constant changed in one kernel (`xtx_wmma_peak`) | only that kernel: FAIL, its resources identical |
| P5 (2026-12-20): `prefill.hip` split into `gemm`, `attn_q4`, `prefill_q4`; sampler and argmax moved from `q4` to `sample` | 2284 of 2284 hashes identical; 433 kernels "moved" with identical code and resources (name matching, no rename map needed: all names are unique) |
| P5: `q4_argmax_rows_mb` removed from `q4.hip` (not committed) | 12 other `q4` kernels FAIL (`s_delay_alu` moved, +4 bytes): removing a kernel from a file can change the code of other kernels of that file. Check the hash of the whole object after each move |
| build c844031 | 351 of 1727 common kernels changed; 270 of them with no resource change other than the code size |

What the code hash does not prove: it does not see the launch (grid, block, arguments: the launch trace sees these), and
it does not see a kernel that is not in the reference. Two kernels with identical code can have different names; the
tool does not care.

### Weight layout

Commands (no GPU, no model):

- `tools/layout_hash.py report [--dump FILE] [--variant NAME]`: the hash of each loader configuration; `--dump` writes the
  layout lines.
- `tools/layout_hash.py check`: compare with `tools/ref/weight_layout.json`.
- `tools/layout_hash.py write-baseline`: write the reference.
- `tools/layout_hash.py cmp-dump FILE`: compare a layout dump of the engine with the layout of the tool.
- `--model GGUF`: read the GGUF header (all splits) and the router tensors instead of the fixture
  `tests/ref/qwen4_model.json`. `tools/test_all.sh --layout --model` does this with `$XTX_Q4_MODEL`.

The tool contains a copy of the weight plan `weights::plan` (`src/models/qwen4/model/weights.rs`): the order of the blocks (layers,
LM head, token embedding, MTP block), the 256-byte alignment, the concatenated and interleaved tensors, the padding rows of
the mixers (260 to 384), the swapped `ssm_beta_alpha` copy, the BF16 router and the Q8_0 MTP mixers. For each block it writes
one line per copy (device offset, tensor name, offset in the tensor, length), per host conversion and per matrix
descriptor. The positions of the tensors in the GGUF file are not used. The hash is a SHA-256 of these lines (16 hex
digits). There is one hash per loader configuration: `main` (the configuration of the gates) and one variant per switch
that changes the layout (`router_f32`, `no_mtp`, `mtp_q4k`, `no_qsa`, `no_ple`, `ub0`). A FAIL line names the changed
block of `main`.

The total of each variant agrees with the "weights N MB" line of the engine: `main` 16464 MiB, `router_f32` 16505 MiB,
`no_mtp` 15992 MiB (logs in `out/`). The `--model` run gives the same hashes as the fixture.

What it proves: the tensor table (names, types, shapes) and the layout rules of the tool give the same offsets, padding,
conversions and matrix descriptors as the reference. With `--model`, the GGUF on disk has the tensor table of the fixture.

What it does not prove: the tool does not run the Rust loader. The Rust plan test and the layout dump of the engine do
(see below). The tool does not check the tensor bytes, the activation buffers, the KV cache or the prefill scratch.

Layout dump of the engine (GPU, model): `XTX_LAYOUT_DUMP=FILE` makes `Q4::new_with_slots` (`src/models/qwen4/model.rs`) write the
weight plan to FILE in the line format of the tool (`B`, `C`, `H` and `M` lines). The engine writes FILE after the plan is
complete and before it allocates or uploads a weight. The dump does not change the plan, the uploads or the GPU work. It
is off by default. Compare the dump with the copy of the plan in the tool:

1. `./run.sh env XTX_LAYOUT_DUMP=/w/out/layout/main.txt target/release/xtx decode-bench "$XTX_Q4_MODEL" --ctx 8192
   --budget-mb 1 --ple on --mtp 2 --tokens-file /w/out/q6w/ids128k.txt --prompt-len 4096 --ub 2048 -ctk f16 -ctv q8_0`.
   With `--budget-mb 1` the command stops after the dump ("needs ~N MB > budget 1 MB": expected), so it takes
   approximately 20 s and it uses almost no VRAM. Use `--ple off` for the variant `no_ple`, and no `--mtp` for `no_mtp`.
2. `python3 tools/layout_hash.py cmp-dump out/layout/main.txt [--variant NAME]`. The result must be "WEIGHT LAYOUT DUMP
   IDENTICAL". A FAIL line gives the line number, the block and the two lines.

A Tier 0 test (`layout_dump_lines_match_layout_hash_py` in `src/models/qwen4/model/weights.rs`) checks the dump lines of each plan
function on a small synthetic GGUF against the output of the tool.

The plan is a pure function (`weights::plan`: GGUF, hyperparameters and load configuration in; blocks and matrix
descriptors out; no GPU). The model-gated Tier 0 test `weight_plan_of_the_model_matches_layout_hash_py` (same file) runs
it on the real GGUF for each of the 7 variants and compares the lines with `layout_hash.py cmp-dump` (the fixture). The
result must be "WEIGHT LAYOUT DUMP IDENTICAL" for each variant (about 3 s). It runs with `tools/test_all.sh --tier0
--model`; without the model it is skipped with a note. It proves the layout of the Rust plan without a GPU; the engine
dump above also proves that `Q4::new_with_slots` uploads that plan.

### Model lint

Command: `tools/model_lint.sh [--list] [--enforce] [--strict] [--write-baseline]` (bash and grep, no container).

The lint counts the lines that name a model or contain a model constant in the files that are not model modules:

- names: `qwen`, `XTX_Q4_`, `q4_`/`q4b_`/`q4v_` (not the quantisation types `q4_k`, `q4_0`, `q4_1`), `PLE`, `ple_`, `QSA`,
  `indexer`, hyper-connection, `hc_`, `nextn`, `MTP`, and the Qwen4 types and modules (`Q4`, `q4model`, `q4spec`, `q4batch`,
  `q4cmd`, `q4ple`, `big4`, `chat4`, `grammar4`, `server4`, `Engine4`, `Toks4`);
- constants: 2048, 8192, 12288, 9216, 257, 260, 384, 640, 520 (whole numbers). The tool does not count 256 because it is
  also a generic tile and block size;
- imports: `crate::models` in `src/core`.

Model modules: `src/models/` and `kernels/models/`. The tool does not scan them. One exception: the tool scans
`src/models/qwen4/serve.rs`. After phase P4 this file holds only model glue. It stays in the report, so that the numbers stay
comparable with the earlier baselines. The tests (`src/testsuite/`) and `src/core/tok/unicode_data.rs` are not scanned.
The generic kernel directories are `kernels/lib` (templates and helpers, no kernels) and `kernels/core` (model-free kernels).

The output gives the counts of each file and the change against `tools/ref/model_lint.txt`. History of the totals (name
lines, constant lines): before P2 427, 75 (9 imports); after P3 363, 70; after P4 325, 60; after P5 the number is in
`tools/ref/model_lint.txt` (the kernel files that moved into `kernels/models` are no longer scanned, and the quantisation
type names `q4_k` are no longer counted). The `src/core/opts.rs` lines are generic GEMM, KV pool and drafter switches that
keep their old `XTX_Q4_` names. Phase P3 removed all imports of `crate::models` from `src/core`.

| Mode | Exit |
|---|---|
| report (default) | always 0 |
| `--enforce` | 1 when a file under `kernels/` (that is `kernels/lib` or `kernels/core`) has a count above 0; when a file under `src/` has a count above its value in the baseline, or has hits and no baseline entry; or when `src/core` imports `crate::models`. This mode runs in `tools/test_all.sh --lint`. |
| `--strict` | 1 when any scanned file has a count above 0 (the final target; `src` is not there yet) |

The enforce mode is a ratchet for `src`: a count can go down, never up. After a change that lowers a count, run
`tools/model_lint.sh --write-baseline` and commit the new baseline with the reason. `kernels/lib` and `kernels/core` are
already at 0.

An entry in `tools/model_lint.allow` (`path:text # reason`) removes a line that is correct (for example a kernel name that
the launch trace and the host loaders use, such as `q4_argmax_rows` in `kernels/core/sample.hip`, or `2048` as a default of
a command-line option). Give the reason for each entry. A kernel name must not change, so it gets an entry instead of a
rename.

Model names of the dense models. The lint also runs `tools/model_manifest.py lint` (python3). For each manifest with
`lint strict` (`manifests/llama32.manifest`, `manifests/muse.manifest`), the `names` regex of the model must not match a
code line (comments are not checked) of:

- a core file (`src/core`, `kernels/core`, `kernels/lib`, `src/main.rs`, the shared files of `src/testsuite`): never, except
  an allow-list entry;
- a family file (`src/models/mod.rs`, `src/models/dense/*.rs`, `kernels/models/dense/common`, `src/testsuite/mod.rs`): only
  on a line with the marker `@model <name>` or inside a block `@model <name> begin` ... `@model <name> end`.

`--enforce` and `--strict` fail on a violation.

### Model removal check

Command: `tools/model_remove_check.sh <name> [--no-kernels] [--keep]` (no GPU; about 5 minutes).

The tool makes a detached worktree of HEAD in `out/model_rm/<name>`, deletes the model as `manifests/<name>.manifest`
says (`tools/model_manifest.py strip`), then:

1. scans the rest for the model names: a code line is FAIL, a source comment is WARN, docs and data are INFO;
2. in the dev container without the GPU: `cargo build --release` (0 warnings), `cargo test --release`,
   `kernels/build_kernels.sh` and `tools/kernel_resources.py check --code` against the baseline without the kernels of the
   deleted code objects;
3. `tools/model_lint.sh --enforce` in the worktree.

The log is `out/model_rm/<name>.log`. Run it for each model after a change to a family file or a manifest. The Qwen4
check fails today: the core still holds Qwen4 parts (see the model lint baseline).

### A/B comparison

Command: `tools/ab_compare.sh --ref-tree DIR [--new-tree DIR] [--quick | --full] [--rounds N] [--ident]`.

The tool runs the measurement of the performance gate (`tools/perf_gate.sh --no-compare`) on the two builds. The
settings are the same for the two builds: `-ctk f16 -ctv q8_0`, `--mtp 2`, the same token file and the same environment.
The builds run alternately: round 1 of the reference, round 1 of the new build, round 2 of the reference, and so on. Each
value is the median of the rounds. After the speed runs, the tool compares the logits of the two builds at 4096 tokens
(KL, top-1, bit identity, as `tools/kl_gate.sh`). With `--ident` (always with `--full`) it also runs the identity gate
(run A) on the two builds.

| Mode | Depths | Rounds | Time |
|---|---|---|---|
| `--quick` (default) | 4096 | 2 | 6 min |
| `--full` | 4096, 34816, 130000, and `--ident` | 3 | 45 min |

The table of each depth shows: cold prefill, warm prefill, plain decode, MTP2 decode, TTFT, MTP2 ms per round, MTP2
acceptance and tokens per round, the delta, and the noise of each build ((maximum - minimum) / median of its rounds).

| Value | FAIL | WARN |
|---|---|---|
| `pp_warm`, `tg_plain`, `mtp2_ms_round` | more than 3 % worse and more than the noise | more than 1.5 % worse |
| `tg_mtp2` | as above, but only when the greedy output of the two builds is identical (else information) | |
| `pp_cold`, `ttft_s` | never | more than 10 % worse |
| KL at 4096 tokens | KL mean more than 0.002 or top-1 less than 98 % | |

The result goes to `out/ab/<date>/` (`table.txt`, logs, `perf.json` of each build, `kl.json`).

### Load A/B

Command: `tools/ab_load.sh --ref-tree DIR [--tree DIR] [--rounds N] [--port P]`.

The tool starts `xtx serve -np 3` with MTP on for each build (alternating, 3 rounds each) and runs
`tools/bench_concurrent.py` against it: 11 single-user probes, then scenarios with 2 and 3 concurrent streams (short
prompts, shared prefix, one long prompt with two short ones, tool calls with a cancellation). It reports, for each
scenario, the aggregate tg, the mean tg of a stream, the largest TTFT and the largest ITL p95, with the delta. It fails
when a concurrent stream does not give the same output as its single-user run, when the engine reports an error, or when
the best-round aggregate tg of a scenario drops more than 3 %. The shared-prefix scenario has two modes (prefix cache hit
or miss, about 5 % apart), so the gate uses the best round of each build. The result goes to `report.txt` in the output
directory. The server check (`tools/mtp_server_check.sh`, `--np "1 3"`) covers the correctness of the same paths.

### Tool profiles

The gate tools have values for the first model built in. A second model gives its values in a tool profile,
`tools/profiles/<name>.sh` (core addition C5). Use `--profile <name>` with `tools/ident_gate.sh`, `tools/trace_gate.sh`,
`tools/kl_gate.sh` and `tools/perf_gate.sh`. Without `--profile` the tools do the same as before. The profile
`llama32` (Llama-3.2-1B-Instruct Q8_0) sets:

| Tool | Profile values |
|---|---|
| all | model file, vocabulary 128256, about 4 GiB of free VRAM, token ids `out/llama32/ids128k.txt` (BOS and the first 131071 tokens of the first `CORPUS` file, made by the profile with the tokenizer of the model file, no GPU) |
| `ident_gate.sh` | the 21 prompts of the first model in the Llama 3 chat template with the fixed date `26-Jul-2024`, 128 greedy tokens, batched prefill (ub 512). Run A uses graph replay, run B uses eager launches: both must give the same text. There are no verify rows (no speculative decoding) |
| `trace_gate.sh` | runs `dense-decode` (decode-bench, 4096-token prompt, ub 512, 32 steps) and `dense-gen` (generate, the fixed n-gram prompt, 96 tokens). Group `cli` = both runs. There are no server runs yet |
| `kl_gate.sh` | `dense-forward`, depths 4096 and 32768, ub 512. `capture` also stores the KL of the decode-step prefill against the batched prefill at 4096 |
| `perf_gate.sh` | decode-bench at depths 4096 and 32768: 4 runs in one process (run 1 cold, runs 2 to 4 warm), 128 tokens. There is no MTP2 metric, so the MTP2 identity check is not done |

The profile `muse` (Muse-Glimmer-1.5-30B UD-IQ3_XXS) has the same runs as `llama32`, with these differences: vocabulary
202048, about 16 GiB of free VRAM, token ids `out/muse/ids128k.txt` (BOS 200000), the Muse chat format with the fixed
date `2024-07-26`, the references in `tools/ref/muse/` and the local KL references in `out/kl_ref_muse/`.
The reference values (build `99ef575`): identity hash `09be1408`; KL of the decode-step prefill against the batched
prefill at 4096 is 0.00155 (top-1 100 %); prefill warm 729 tok/s at 4096 and 321 tok/s at 32768, decode 35.6 and
22.9 tok/s. One profile run takes a long time: about 30 minutes for the identity gate, 1 hour for the performance
baseline (3 rounds).

## Reference files

| File | Written by | Content |
|---|---|---|
| `tests/ref/quant_fixtures.json` | `tools/gen_quant_fixtures.py` | random blocks and gguf-py dequantization |
| `tests/ref/tokenizer_cases.json`, `tests/ref/chat4_cases.json` | `tools/gen_text_fixtures.py` | llama.cpp output |
| `tests/ref/qwen4_model.json` | `XTX_REGEN_REF=1 cargo test model_description_fixture` | model description |
| `tests/ref/llama32/tokenizer_cases.json`, `tests/ref/llama32/chat_cases.json` | `tools/llama32/gen_fixtures.py` | llama.cpp upstream output for the dense validation model (CPU, vocabulary only) |
| `tests/ref/llama32/model.json` | `XTX_REGEN_REF=1 cargo test llama32_model_description` | dense model description (hyperparameters, weight plan layout lines and hash) |
| `tests/ref/muse/tokenizer_cases.json`, `tests/ref/muse/chat_cases.json` | `tools/muse/gen_fixtures.py` | llama.cpp upstream output for Muse-Glimmer-1.5-30B (CPU, vocabulary only): token ids of 59 texts (pre-tokenizer `inkling2`), 33 chat bodies |
| `tests/ref/muse/model.json` | `XTX_REGEN_REF=1 cargo test muse_model_description` | Muse-Glimmer model description (hyperparameters, window pattern, tensor map problems, weight plan layout lines and hash). The model-gated tests read only the GGUF header (`XTX_MUSE_MODEL`) |
| `tools/ref/llama32/greedy_ref.json`, `tools/ref/llama32/kl_ref.json` | `tools/llama32/gen_refs.py` | greedy text and teacher-forced logits summary of the reference llama.cpp build (`LLAMA_BIN`, CPU only). The full logits are local: `out/dense_ref/kl/` |
| `tools/ref/llama32/ident_gate.ref`, `launch_trace.json`, `kl_gate.json`, `perf_baseline.json` | `tools/ident_gate.sh --update`, `tools/trace_gate.sh capture`, `tools/kl_gate.sh capture`, `tools/perf_gate.sh --write-baseline`, each with `--profile llama32` | xtx references of the dense validation model (see "Tool profiles"). Local: `out/llama32/ids128k.txt`, `out/kl_ref_llama32/`, `out/trace/llama32-reference-*.txt` |
| `tools/ref/muse/greedy_ref.json`, `tools/ref/muse/kl_ref.json` | `tools/muse/gen_refs.py` | greedy text (4 prompts, 64 tokens, top-1 / top-2 gaps) and teacher-forced logits summary (273 tokens, last 64 positions) of the reference llama.cpp build on the GPU (`LLAMA_REF_GPU=1`, full offload; llama.cpp and xtx never run at the same time). The full logits are local: `out/muse_ref/kl/` |
| `tools/ref/muse/ident_gate.ref`, `launch_trace.json`, `kl_gate.json`, `perf_baseline.json` | the gate tools with `--profile muse` | xtx references of Muse-Glimmer (see "Tool profiles"). Local: `out/muse/ids128k.txt`, `out/kl_ref_muse/`, `out/trace/muse-reference-*.txt` |
| `tools/ref/ident_gate.ref` | `tools/ident_gate.sh --update` | greedy output hashes |
| `tools/ref/perf_baseline.json` | `tools/perf_gate.sh --write-baseline` | speed baseline |
| `tools/ref/kl_ref.json` | `tools/kl_gate.sh capture` | logits summary |
| `tools/ref/prof_baseline.json` | `tools/prof_gate.sh --write-baseline` | GPU time per group |
| `tools/ref/launch_trace.json` | `tools/trace_gate.sh capture [--runs LIST]` | launch trace summary, one entry per trace run (the full traces are local: `out/trace/reference.txt`, `out/trace/reference-RUN.txt`) |
| `tools/ref/kernel_resources.json` | `tools/kernel_resources.py write-baseline` | resources and code hash of each kernel (one line per kernel) |
| `tools/ref/weight_layout.json` | `tools/layout_hash.py write-baseline` | weight-layout hash of each loader configuration, block hashes of `main` |
| `tools/ref/model_lint.txt` | `tools/model_lint.sh --write-baseline` | model lint counts of each scanned file |
| `tools/mtp_prompts/prompts.jsonl` | by hand (no generator) | MTP suite prompts |

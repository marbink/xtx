# Testing xtx

This document tells you how to test xtx. It has five tiers. Each tier finds a different type of error.
Run the tests on your computer. One script runs all the tiers: `tools/test_all.sh`.

## Summary

| Tier | What it checks | Command | GPU | Model | Time |
|---|---|---|---|---|---|
| 0 | CPU logic: GGUF, tokenizer, chat template, dequantization reference, sampler, drafter, KV pool, server JSON | `tools/test_all.sh --tier0` | no | no | 30 s |
| 1 | GPU kernels against a CPU reference | `tools/test_all.sh --gpu` | yes, 300 MiB | no | 30 s |
| 2 | Greedy output of 21 prompts is identical to the reference | `tools/test_all.sh --gate` | yes, full | yes | 5 min |
| 3 | Speed (prefill, decode, MTP2, TTFT) and logits (KL) | `tools/test_all.sh --perf` | yes, full | yes | 15 min |
| 4 | GPU time per kernel group | `tools/test_all.sh --prof` | yes, full | yes | 3 min |
| MTP | Speculative decoding: verify rows, acceptance, round time, server identity | `tools/test_all.sh --mtp` | yes, full | yes | 30 to 55 min |

`tools/test_all.sh --all` runs tiers 0 to 4 in sequence. The script stops at the first failure. The exit code is not 0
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
| A kernel or a kernel launch | 0, 1, 2, 3, 4 |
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
- The GPU tiers use the model in `XTX_Q4_MODEL` (default: the Qwen4 UD-IQ3_XXS file). Do not use `XTX_MODEL`: in
  `tools/env.sh` it still points to an older model.

## Tier 0: CPU tests

Command: `tools/test_all.sh --tier0` (or `cargo test --release --offline` in the container).
Add `--model` to also run the tests that read the real GGUF file. These tests do not use the GPU.
Time: 15 s to build, less than 1 s to run (6 s with `--model`).

The tests are in `src/testsuite/` and in the `#[cfg(test)]` modules of the source files.

| Area | File | Reference |
|---|---|---|
| GGUF read, all value types, alignment, bad files, split files, PLE shard | `gguf_t.rs` | files written by the test |
| Model description (hyperparameters, expected tensor map, PLE rows) | `gguf_t.rs` | `tests/ref/qwen4_model.json` |
| Dequantization reference for 13 quant types | `quant_t.rs`, `qref.rs` | gguf-py output in `tests/ref/quant_fixtures.json` |
| Tokenizer (synthetic vocabulary, real vocabulary) | `tok_t.rs` | llama.cpp token ids in `tests/ref/tokenizer_cases.json` |
| Chat template (22 requests, 3 errors) | `chat_t.rs` | llama.cpp output in `tests/ref/chat4_cases.json` |
| N-gram and suffix drafter | `ngram_t.rs` | brute-force search |
| Paged KV pool and prefix cache | `kvpool_t.rs` | shadow model (random operations) |
| Server request parsing, response JSON, streaming chunks, tool calls | `server_t.rs` | OpenAI field shapes |

If a test fails:

- Fixture tests (`tests/ref/*.json`): the code no longer agrees with gguf-py or llama.cpp. Find the error in the code.
  Change a fixture only if the reference itself changed. The generators are `tools/gen_quant_fixtures.py` and
  `tools/gen_text_fixtures.py`.
- `model_description_*`: the model description changed. If the change is correct, run
  `XTX_REGEN_REF=1 cargo test model_description_fixture` with the model and examine the diff of `tests/ref/qwen4_model.json`.
- Server shape tests: a client can stop working. Examine the JSON field that the message names.

## Tier 1: GPU kernel tests

Command: `tools/test_all.sh --gpu` (the tests have `#[ignore]`; they run with `cargo test -- --ignored gpu_`).
Time: 30 s. VRAM: less than 300 MiB, so the tests can run while a different process holds most of the GPU.

Each test gives random input to one kernel family and compares the output with a CPU reference. The table shows the
limit and the worst value of the first run (2026-12-18, RX 7900 XTX).

| Test | Kernels | Limit | Worst value |
|---|---|---|---|
| `gpu_dequant_matches_cpu_reference` | dequant, 13 types | bit-exact | bit-exact |
| `gpu_quantize_q8_activations` | q8 activation quantization | exact rule | exact |
| `gpu_gemv_matches_cpu_reference` | GEMV, 13 types, dense and MoE expert ids, K 512 / 2048 | 3e-7 relative (same q8 x), 1e-2 (f32 x) | 2.9e-8, 1.2e-3 |
| (same test) | f32-activation GEMV (F32, F16, BF16) | 3e-7 | 2.2e-8 |
| `gpu_gemm_matches_cpu_reference` | WMMA GEMM, 10 types, BM 64 / 128 / 256, f16 epilogue, SwiGLU epilogue, grouped MoE tiles | 1e-5 relative, 1 to 2 f16 ulp | 1.3e-6 |
| `gpu_argmax_rows_ties_and_infinities` | argmax over 248320 values | exact (lowest index wins) | exact |
| `gpu_moe_route_top8` | MoE router top-8 and weights | exact ids | exact |
| `gpu_qsa_topk_select` | QSA indexer top-k selection, decode and batched | exact rule | exact |
| `gpu_attn_prep_norm_rope_kv_store` | Q/K RMSNorm, partial RoPE (64 of 256), KV store f16 and q8_0 | f16 storage rounding | 4.9e-4 |
| `gpu_gdn_scan_matches_recurrence` | GDN scan, sequential and chunked | 2e-6 / 5e-3 | 1.4e-7 / 5.5e-4 |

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
agree with `tools/ref/ident_gate.ref`. The reference hash is `e61f4aad` (default `XTX_Q4_F16EPI=7`).

Options: `--quick` (run A only), `--logs A.txt [B.txt]` (examine old logs, no GPU), `--update` (write a new reference),
`-- ENV=VAL` (test a switch).

If the gate fails:

- "verify rows differ": the speculative path does not agree with plain decode. This is always an error.
- "run A and run B differ": the default speculative path changes the output. This is always an error.
- "hash differs": the greedy output changed. The tool shows the prompts that changed. If you changed the numerics on
  purpose, examine the KL check (Tier 3) and then run `--update`.

## Tier 3: performance gate and KL check

Command: `tools/perf_gate.sh` and `tools/kl_gate.sh check` (or `tools/test_all.sh --perf`). Time: 12 min and 1 min.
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

The result goes to `out/gate/perf-*/perf.json`. The tool compares it with `tools/ref/perf_baseline.json`:
a value that is more than 3 % worse fails, more than 1.5 % worse gives a warning. Cold values at 4096 tokens are only
information, because the first prefill of a process changes by up to 30 %. The greedy output hash at each depth must
not change. Write a new baseline only with `--write-baseline`.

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

If the performance gate fails: run it again one time. If it fails again, compare the profiles (Tier 4) of the old and the
new build. If the KL check fails, the numerics changed. Examine the change before you update a reference.

## Tier 4: profile check

Command: `tools/prof_gate.sh` (or `tools/test_all.sh --prof`). Time: 3 min (3 runs of 60 s). Needs the full GPU.

Each run is one `xtx decode-bench --profile` process: a 4096-token prompt, one profiled prefill, 64 plain decode steps
and MTP2 rounds with 2 drafts. The integrated profiler (`src/prof.rs`) adds a small stamp kernel after each kernel.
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

## Reference files

| File | Written by | Content |
|---|---|---|
| `tests/ref/quant_fixtures.json` | `tools/gen_quant_fixtures.py` | random blocks and gguf-py dequantization |
| `tests/ref/tokenizer_cases.json`, `tests/ref/chat4_cases.json` | `tools/gen_text_fixtures.py` | llama.cpp output |
| `tests/ref/qwen4_model.json` | `XTX_REGEN_REF=1 cargo test model_description_fixture` | model description |
| `tools/ref/ident_gate.ref` | `tools/ident_gate.sh --update` | greedy output hashes |
| `tools/ref/perf_baseline.json` | `tools/perf_gate.sh --write-baseline` | speed baseline |
| `tools/ref/kl_ref.json` | `tools/kl_gate.sh capture` | logits summary |
| `tools/ref/prof_baseline.json` | `tools/prof_gate.sh --write-baseline` | GPU time per group |
| `tools/mtp_prompts/prompts.jsonl` | by hand (no generator) | MTP suite prompts |

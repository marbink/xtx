# Muse-Glimmer-1.5-30B

This file has all the details of the model Muse-Glimmer-1.5-30B in `xtx`. The common parts are in the README and in
`docs/`. Most of the text came from the README, `docs/TESTING.md` and `docs/REFACTOR_PLAN.md` (section 11) without
changes.

## Model

| GGUF architecture | Model | Family | Status |
| --- | --- | --- | --- |
| `muse-glimmer` | **Muse-Glimmer-1.5-30B**, GGUF `UD-IQ3_XXS` | dense | 1 to 4 requests at the same time, tool calls, JSON schemas, DFlash2 drafts |

Muse-Glimmer adds window attention (window 2048 on 39 of 52 layers, with a KV ring), global layers without RoPE, QK-norm, an attention gate, post norms, and a soft cap on the logits.

- Model file: `XTX_MUSE_MODEL` (path inside the container; default in `tools/profiles/muse.sh`: the `UD-IQ3_XXS` file).
- Code: `src/models/dense/muse/` (`ENTRY`, `hparams.rs` variant, `chat.rs`, `kernels.rs`: launchers of `dense_muse`,
  `forward.rs`: `record_muse`, `prefill_muse`) on the shared dense engine (`src/models/dense/`).
- Kernels: `kernels/models/dense/muse/` (code object `dense_muse`: Q4_K embedding, soft cap, QK-norm of the prefill,
  WMMA attention) and
  the shared dense kernels (`kernels/models/dense/common/`).

## Performance

Prefill and decode use WMMA attention kernels (section 11.16 below). The table compares `xtx serve` with llama.cpp
(commit 63cce87) on the same RX 7900 XTX, with the same token ids and `tools/readme_bench.sh` (medians of 10 requests;
3 for llama.cpp without the drafter).
Prefill is the speed of 2048 new tokens after a cached prefix of the given depth.

| Tokens per second | xtx | llama.cpp | Speedup |
| --- | ---: | ---: | ---: |
| Prefill, 4k | 1587 | 983 | 1.61x |
| Prefill, 32k | 1407 | 857 | 1.64x |
| Prefill, 128k | 999 | 593 | 1.68x |
| Prefill, 256k | 722 | 420 | 1.72x |
| Prefill, 480k | 487 | 279 | 1.75x |
| Decode, 4k | 51.3 | 42.3 | 1.21x |
| Decode, 32k | 49.7 | 41.2 | 1.21x |
| Decode, 128k | 46.3 | 37.4 | 1.24x |
| Decode, 256k | 41.9 | 33.6 | 1.25x |
| Decode, 480k | 36.4 | 27.7 | 1.31x |
| Decode with DFlash2, 4k | 100.3 | 55.9 | 1.79x |
| Decode with DFlash2, 32k | 121.9 | 66.2 | 1.84x |
| Decode with DFlash2, 128k | 89.0 | 47.0 | 1.89x |
| Decode with DFlash2, 256k | 105.9 | 64.5 | 1.64x |
| Decode with DFlash2, 480k | 132.9 | 69.4 | 1.91x |

Measured on 2027-01-02 (llama.cpp on 2026-12-24), llama.cpp with `-ub 1024` (its best value) and `--spec-draft-n-max 15`. The decode with drafts depends on the text: the
10 requests gave 62 to 134 tok/s (xtx) and 29 to 65 tok/s (llama.cpp) at 4k, 80 to 339 and 39 to 166 at 32k, 60 to 116 and 32 to 66 at
128k, 35 to 160 and 21 to 100 at 256k, 96 to 225 and 48 to 120 at 480k. Thus a higher value at a larger depth comes from the text.
With the drafter, the prefill of xtx is approximately 1 % slower.

The first prompt, measured before 11.24 (the prefill of xtx is faster now):

| First prompt (empty cache) | xtx | llama.cpp |
| --- | ---: | ---: |
| 4096 tokens | 1486 tok/s, 2.8 s | 1021 tok/s, 4.0 s |
| 32768 tokens | 1386 tok/s, 23.6 s | 1017 tok/s, 32.2 s |

VRAM at `-c 49152`: 14884 MiB without the drafter (llama.cpp 13790), 17118 MiB with it (llama.cpp 16605).
VRAM at `-c 524288` (the rows from 128k): 20920 MiB without the drafter (llama.cpp 20750), 22492 MiB with it (llama.cpp 23179).

Prefill speed by chunk size, before 11.19 (`decode-bench`, mean of the full prompt, median of 3 warm runs, 2 rounds, tokens per second). The
default of the server is now `-ub 2048` (11.26).

| Depth | `-ub 512` | `-ub 1024` | `-ub 2048` |
| ---: | ---: | ---: | ---: |
| 4096 | 1329 / 1323 | 1373 / 1379 | 1369 / 1366 |
| 32768 | 1044 / 1043 | 1089 / 1089 | 1084 / 1085 |

### README Table Flags

| Item | `xtx serve` | `llama-server` |
| --- | --- | --- |
| Context and KV cache | `-c 49152 -ub 2048` (f16 KV cache) | `-c 49152 -ctk f16 -ctv f16` |
| Decode with drafts | `-md DRAFTER`, `XTX_DENSE_LOOKUP=off` | `--spec-type draft-dflash2 -md DRAFTER -ngld 99 --spec-draft-n-max 15` |

### Dense Model Values (from the README)

We measured these values before 11.19 on one RX 7900 XTX with the batched prefill (`--ub 512`) and an f16 KV cache.
`Decode` is the plain greedy decode speed after the prompt.
These values are from `decode-bench`: the prefill speed is the mean of the full prompt.

| Model | Depth | Warm PP (tok/s) | Decode (tok/s) | KL against llama.cpp |
| --- | ---: | ---: | ---: | ---: |
| Muse-Glimmer-1.5-30B UD-IQ3_XXS | 4096 | 1318 | 50.4 | 0.00038 |
| Muse-Glimmer-1.5-30B UD-IQ3_XXS | 32768 | 1030 | 49.2 | — |

## Limitations

- With KV rings (see "KV Rings in the Server"), a prompt can resume only at a snapshot. An edit of an old message, or a new
  answer for an old turn after a change of conversation, can compute the full prompt again.

## Weight Types with Drafts

The fast verification of the drafts accepts the weight types Q4_K, Q5_K, IQ2_S, IQ3_XXS and IQ3_S: these are all the matrix types of the
`UD-IQ3_XXS` file. For a file with other types, use `--spec-type none` or `XTX_DENSE_VERIFY=exact`.

## Long Context

The training context of the model is 1048576 tokens. A token of context costs 13 KB of VRAM, because only the 13 global layers keep it.
Without `-c`, the server uses 262144 tokens for one slot, and 131072 for each slot with `-np` 2 to 4. `-c 524288` also fits in 24 GB.

Measured on 2026-12-24 before 11.24 (`-ub 1024`, 4 snapshots; the prefill is faster now; real text and code with three sentences to find at 5 %, 50 % and 93 % of the text):

| `-c` | VRAM after the load, no drafter / DFlash2 (MiB) | Prompt (tokens) | Time to read it (s) | Mean speed (tok/s) | Sentences found |
| ---: | ---: | ---: | ---: | ---: | --- |
| 262144 | not measured / 18906 | 128390 | 113 | 1139 | 3 of 3 |
| 262144 | not measured / 18906 | 257896 | 284 | 907 | 3 of 3 |
| 524288 | 20208 / 22236 | 498859 | 752 | 663 | 3 of 3 |

- The next message of the conversation starts after 0.2 to 0.3 s: the text stays in the KV cache.
- Decode without drafts at 499k tokens: 38 tok/s. With DFlash2, the server also works at 480k tokens (see the table in Performance).
- To return to a long conversation after another one, the host RAM cache needs 13 KB for each token (3.4 GB for 262144 tokens). With the
  default `--cache-ram 1024`, a conversation of more than approximately 70000 tokens is read again.

### 8-bit KV cache

`-ctv q8_0` stores V of the 13 global layers in 8 bits, and `-ctk q8_0 -ctv q8_0` (or `--kv-type q8_0`) stores K and V. The default is f16.
The rings of the window layers and the cache of the drafter stay f16. Design and measurements: 11.28.

| KV cache | VRAM for each token | Largest tested context without a drafter | With DFlash2 |
| --- | ---: | ---: | ---: |
| f16 (default) | 13 KB | 512k | 512k |
| V q8_0 | 10 KB | 1M | 768k |
| K and V q8_0 | 7 KB | 1M | 1M |

Use f16 when the context fits. For 1M tokens with DFlash2:

```sh
xtx serve -m MODEL -md DRAFTER -c 1048576 -ctk q8_0 -ctv q8_0 --budget-mb 24300
```

With V q8_0 only, 1M tokens also need `-ub 1024 --snapshots 2` and no drafter.

### Different questions about one long text

The server can continue only from a snapshot. After the first question, the snapshot includes the question. Thus, a new chat with the same text
and a different question would read the full text again, one time. After that, the server has a snapshot at the end of the shared text.

To prevent this, the server also takes a snapshot each 8192 tokens and keeps the last ones (`--anchor-interval N`, 0 = off). Measured with a
text of 128k tokens, DFlash2 and 4 snapshots, f16:

| `--anchor-interval` | First question (s) | First different question (s) | Subsequent different question (s) |
| ---: | ---: | ---: | ---: |
| 0 | 101.4 | 102.1 | 0.1 |
| 16384 | 101.7 | 13.3 | 0.1 |
| 8192 (default) | 101.8 | 5.5 | 0.1 |

With a text of 962k tokens and K and V q8_0, the first different question starts after 13.9 s. Without these snapshots, it is 1949 s.

## KV Rings in the Server

- The 39 window layers read only the last 2048 positions. `xtx serve` keeps for them a ring of `2048 + ub` slots (rounded
  up to 256) and not `ctx` slots. The 13 global layers always have `ctx` slots.
- A ring is valid at one position only. Thus the prompt cache handles the rings as a recurrent state: each device snapshot
  and each host RAM entry has a copy (117 MB at `-ub 1024`, 156 MB at `-ub 2048`).
- The server uses rings only when the rings and the snapshots (`--snapshots`, default 4) need less VRAM than `ctx` slots.
  At `-ub 1024` this is above 15360 tokens of context. `/health` shows `kv_ring`.
- `XTX_DENSE_KV_RING=off` gives `ctx` slots to all layers. Then a prompt resumes at each position of the common prefix. Use
  it when there is sufficient VRAM and you frequently edit old messages.
- With rings, the server also takes a snapshot at the end of the system prompt (512 tokens or more).

Measured on 2026-12-23 with `-c 32768 -ub 1024`:

| Item | No rings | Rings |
| --- | ---: | ---: |
| VRAM of the server | 14704 MB | 13926 MB |
| Cold prompt, 11381 tokens | 8868 ms | 8908 ms |
| Same prompt again | 27 ms | 27 ms |
| Next turn (about 30 new tokens) | 103 ms | 104 ms |
| Return to a conversation from host RAM (11438 tokens) | 190 ms | 145 ms |
| Edit in the middle of the prompt (11385 tokens) | 4130 ms | 9132 ms |
| Go back one turn after a change of conversation | 26 ms | 9110 ms |

Check: `tools/muse/ring_server_check.py`. Result: after a restore from host RAM, the log probabilities are bit-exact equal to
those after a restore from a device snapshot. Against the server without rings, 9 of 12 texts are equal. The other 3 change at
a near tie (difference of 0.005 to 0.068 in log probability), because the prefill chunks are different.

## Speculative Decoding (DFlash2)

- `xtx serve MODEL -md DRAFTER.gguf` uses the DFlash2 drafter of Muse-Glimmer (`dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf`).
  The environment variable `LLAMA_ARG_SPEC_DRAFT_MODEL` gives the same result.
- A round has two steps. The drafter proposes 15 tokens in one pass. Then the target verifies the pending token and 1 to 15
  drafts in one batch (`src/models/dense/muse/spec.rs`). The number of drafts to verify comes from the probabilities of the
  drafter (corrected with the measured acceptance) and the measured time of each batch size (`VERIFY_MS`).
- A batch of 3 tokens or less is bit-exact equal to the decode steps (8 or less in the exact mode). A larger batch uses `kernels/models/dense/muse/mm16.hip`: one
  wave multiplies 16 weight rows with the f16 activations of 16 tokens, in registers. All matrices together take 25 ms for 16
  tokens (15.9 ms for one token with the GEMVs). A token has the same bits in each batch size of this kernel.
- Two modes:
  - Default (fast): batches of up to 16 tokens. The f16 activations are the same method as in the prefill. The rounding is
    different from the decode steps, so the text can change at a near tie. In 12 greedy answers of 384 tokens, 10 changed at one
    point. The two best logits had a difference of 0.003 to 0.195 there. The same request gives the same text again.
  - `XTX_DENSE_VERIFY=exact`: batches of up to 8 tokens. The output is the same as without drafts, also for sampled requests,
    penalties, tool calls and JSON schemas.
- Quality of the 16-token batch: KL against llama.cpp 0.00040 and the same top-1 token at 64 of 64 positions (decode steps: 0.00043
  and 64 of 64; verify batches of 1 to 4 tokens after a batched prefill: 0.00051 and 62 of 64). `dense-forward --verify T` makes these logits.
- The drafter (`dflash.rs`) reads the inputs of 5 target layers (2, 14, 26, 38, 50). It uses the embedding table and the LM head
  of the target. Its selector tables (207 MB) are in host RAM. The KV cache of the drafter is a part of the prompt cache
  (60 MB more for each snapshot at `-ub 1024`).
- `--mtp N` (or `--spec-draft-n-max N`): most drafts of a round, 1 to 15 (default 15; 7 in the exact mode). `--spec-type none`: no speculative decoding.
- Drafts from the text: the server also looks for an earlier place in the prompt, the answer or earlier answers with the same last
  tokens, and proposes the tokens that followed there. It uses them when they are expected to give more tokens per ms than the
  drafter. This is on by default, also without a drafter. `XTX_DENSE_LOOKUP=off` stops it.
- `xtx generate GGUF .. --draft DRAFTER|none` decodes each prompt with and without drafts and compares the tokens.

Measured on 2026-12-23 (`-c 32768 -ub 1024`, greedy, 6 prompts of up to 512 tokens, tokens per second). The fast
column is of 2026-12-24, after 11.21; the other columns are older:

| Prompt | xtx plain | xtx, text drafts only | xtx DFlash2, exact | xtx DFlash2, fast | llama.cpp plain | llama.cpp DFlash2, n-max 3 / 7 / 15 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| code | 51 | 69.4 | 93.2 | 147.5 | 43.4 | 74.2 / 77.3 / 82.3 |
| edit | 51 | 100.5 | 135.9 | 344.8 | 43.2 | 98.1 / 132.4 / 195.5 |
| prose | 51 | 55.0 | 73.3 | 76.6 | 43.4 | 61.2 / 45.3 / 46.1 |
| chat (Italian) | 51 | 57.9 | 69.2 | 72.1 | 43.4 | 52.3 / 43.8 / 40.7 |
| math | 51 | 63.8 | 119.9 | 246.7 | 43.3 | 93.3 / 124.0 / 146.3 |
| json | 51 | 69.8 | 115.6 | 208.4 | 43.3 | 92.3 / 108.8 / 126.1 |
| all | 51 | 66.6 | 94.8 | 131.3 | 43.3 | 74.2 / 72.4 / 76.3 |

The texts of the fast mode are not the same as the texts of the exact mode, so the speed of one prompt also contains the difference
of the text.

- VRAM of the server: 13926 MB without the drafter, 15988 MB with it.
- Checks: `tools/muse/draft_server_check.py` (a server in the exact mode against a server without drafts; the fast mode against itself) and the Tier 1 test
  `gpu_dense_muse_spec_kernels`.

## Requests at the Same Time

- `xtx serve MODEL -np 3 -c 32768` runs 3 requests at the same time (maximum 4). Each slot has its own KV cache of `-c` tokens.
- One verify batch has rows of all active requests (maximum 16 rows). With the drafter, one draft pass also has a block for each
  request: 16 tokens for 1 request, 8 for each of 2, 4 for each of 3 or 4. The server gives the rows to the drafts with the
  largest probability.
- A finished request leaves its KV cache in the slot. When a conversation continues in another slot, the server copies the cache
  on the device. When a slot gets another conversation, a long sequence goes to the host RAM cache first.
- While a slot reads a prompt, the other slots wait for each chunk. The default chunk is 128 tokens (approximately 100 ms).
  `--prefill-chunk N` changes it.
- In the exact mode, the text of a request does not change with other requests. In the fast mode it can change at a near tie.

Measured on 2026-12-23 (`-c 32768 -ub 1024 -np 3`, 5 different short prompts, 400 tokens for each answer; the total includes the
prompts and the end, when fewer requests run). The DFlash2 columns are of 2026-12-24, after 11.20:

| Requests | No drafts, total (tok/s) | DFlash2 fast, total (tok/s) | DFlash2 fast, each request (tok/s) |
| ---: | ---: | ---: | ---: |
| 1 | 50 | 85 | 98 |
| 2 | 87 | 168 | 113 |
| 3 | 128 | 189 | 77 |

VRAM with 3 slots of 32768 tokens: 15350 MB without the drafter, 17622 MB with it (6 snapshots).
Check: `tools/muse/parallel_server_check.py`. 19 of 19 texts (greedy, sampled, penalties, 4 conversations with long prompts)
are equal to those of a server with one slot.

## Chat Format and Tool Calls

- `src/models/dense/muse/chat.rs` renders the Muse chat format (fixtures: `tests/ref/muse/chat_cases.json`, 33 bodies).
- `src/models/dense/muse/tools.rs` has the tool definitions, the grammar and the output parser. The reference is llama.cpp
  63cce87 (`common/parsers/muse.cpp`).
- The model writes a list of messages, each with a recipient. `to=self` goes to `reasoning_content`, `to=commentary` and
  `to=user` go to `content`, `to=<tool>` goes to `tool_calls`. Streaming gives the same fields.
- With `tools`, a grammar constrains the full output. Thus a tool call always has a correct name and format. A parameter
  that can be a string is plain text. All other parameters are JSON that agrees with the schema.
- `tool_choice` can be `auto`, `none`, `required`, a named function or `allowed_tools`. `parallel_tool_calls` is on by
  default. As llama.cpp does, the server adds a sentence to the last user message for `none` and for a list of tools.
- Differences from llama.cpp, on purpose:
  1. `required`: the model can write a `to=commentary` message before the call. The model almost always does this. With
     the llama.cpp grammar, a weather question gave a call of `create_event`, because `commentary` was not permitted and
     the best permitted token was `create`.
  2. A named function or `allowed_tools`: the grammar permits only these tools.
  3. Without tools, text for an unknown recipient goes to `content`. llama.cpp gives an error.
- `response_format`: with `json_schema` or `json_object`, a grammar constrains the final message to JSON of the schema.
  The model can think first, but it cannot write a comment first (a comment is also `content`). If the model writes a
  ```` ```json ```` fence, the server removes it. With `tools`, the output is tool calls or the JSON message. (llama-server refuses
  `response_format` together with `tools`.) With `tool_choice: required` the schema has no effect.
- Checks: `tools/muse/check_tools.py` (against llama.cpp, no GPU: prompt, grammar, permitted tokens, parser state after each
  token) and `tools/muse/tool_server_check.py` (a running server: 17 greedy cases and sampled cases). Result of 2026-12-23:
  all correct, 28 of 28 sampled requests correct (21 tool calls, 7 JSON formats), decode 51 tokens/s with and without tools.

## Tests and References

### Tier 0

| Area | File | Reference |
|---|---|---|
| Muse-Glimmer: tokenizer (`inkling2`, 59 texts), chat format (33 bodies), the output format (tool grammar and parser, 29 texts), prompt token ids, the content text of `xtx serve` (control tokens not rendered, as llama.cpp); model description, window pattern, KV slots and memory need, engine layout (hash `8edfff4c9406fbb6`) | `tok_t.rs` (`inkling2` rules), `muse/mod.rs`, `muse/chat_t.rs` | `tests/ref/muse/tokenizer_cases.json`, `tests/ref/muse/chat_cases.json`, `tests/ref/muse/model.json` |

### Tier 1

| Test | Kernels | Limit | Worst value |
|---|---|---|---|
| `gpu_dense_rmsnorm_heads` | dense: QK-norm of the batched prefill (`dn_rmsnorm_heads`, Q and K heads of a fused QKV row with a stride) | bit-exact against `dn_rmsnorm` per head row; V and padding unchanged | bit-exact |
| `gpu_dense_rope_nope` | dense (Muse): a layer without RoPE (`n_rot` 0): Q unchanged, K and V stored as f16 at the ring slot, the same at every position, no other slot written | bit-exact | bit-exact (2.3 run) |
| `gpu_dense_embed_q4_k` | dense (Muse): embedding of Q4_K rows, n = 256 and 6656 (an id out of range gives a row of zeros) | bit-exact against the CPU reference | bit-exact |
| `gpu_dense_softcap` | dense (Muse): LM head scale and soft cap `c * tanh(x * s / c)` (order of llama.cpp), also in place; no cap: `x * s` | 2e-6 relative to max(\|y\|, 1e-3 c); bit-exact without cap | 1.7e-7, bit-exact |
| `gpu_dense_attn_prefill_window_gate` | dense (Muse): prefill attention d128/g16 with window 2048 on a ring (kv_ctx = window + 64, positions up to 3 x kv_ctx), global layers, and the gated f16 merge `dn_attn_merge_pre_d128_gate` | 6e-4 relative (one f16 rounding; denominator at least 2^-14, the smallest normal f16) | 5.8e-4 |
| `gpu_dense_muse_attn_prefill` | dense (Muse): WMMA prefill attention `dn_mattn_pre_d128_g16` and its gated f16 merge, global and window layers, a ring that wraps, 1 to 100 tokens; slots without a stored key hold NaN | 4e-3 relative to the mean of p \|V\| (f16 queries and weights) | 2.2e-3 |
| `gpu_dense_muse_rmsnorm` | dense (Muse): RMSNorm `dn_mrmsnorm_6656`, 1 to 512 rows, values of all sizes, in place | bit-exact against `dn_rmsnorm` | bit-exact |
| `gpu_dense_muse_attn_decode` | dense (Muse): WMMA decode attention `dn_mattn_dec_d128_g16` and its gated merge, the same layer types, 1 to 64 splits | 4e-3 relative to the mean of p \|V\| | 1.1e-3 |
| `gpu_dense_muse_kvq8` | dense (Muse): the 8-bit KV cache with V or K and V in q8_0: store, decode, batch and tree attention, 1 to 4096 keys, 1 to 48 splits | decode 1e-2 against the CPU with the same rotation and rounding | 5.5e-3 |
| `gpu_dense_muse_spec_kernels` | dense (Muse): the kernels of speculative decoding: verify attention against the decode attention, block attention of the drafter, convolution, RoPE "neox", top-1 and top-16 | verify attention and top-k bit-exact; block attention 4e-3; convolution 1e-5; RoPE 2e-3 (f16) | pass |
| `gpu_dense_muse_mm16` | dense (Muse): the products for 1 to 16 tokens, each weight type of the model, K 256 to 6656 | 2e-5 relative to the sum of \|w x\|; same bits for a token in each batch size | pass |

### Tool Profile

The profile `muse` (Muse-Glimmer-1.5-30B UD-IQ3_XXS, `tools/profiles/muse.sh`): vocabulary 202048, about 16 GiB of free VRAM, token ids
`out/muse/ids128k.txt` (BOS 200000), the Muse chat format with the fixed date `2024-07-26`, the references in `tools/ref/muse/` and
the local KL references in `out/kl_ref_muse/`. The runs:

- `ident_gate.sh`: 21 prompts, 128 greedy tokens, batched prefill (ub 512); graph replay and eager launches must give the same text.
- `trace_gate.sh`: `dense-decode` (decode-bench, 4096-token prompt, 32 steps) and `dense-gen` (generate, 96 tokens). No server runs.
- `kl_gate.sh`: `dense-forward` at depths 4096 and 32768. `perf_gate.sh`: decode-bench at the same depths, 4 runs, 128 tokens.

The reference values: identity hash `c46f6e91` (after 11.21; before 11.19: `c24a978c`); KL of the decode-step prefill against the batched
prefill at 4096 is 0.00167 (top-1 100 %); prefill warm 1318 tok/s at 4096 and 1030 tok/s at 32768, decode 50.4 and
49.2 tok/s. One profile run takes a long time: about 30 minutes for the identity gate, 1 hour for the performance
baseline (3 rounds).

### Reference Files

| File | Written by | Content |
|---|---|---|
| `tests/ref/muse/tokenizer_cases.json`, `tests/ref/muse/chat_cases.json` | `tools/muse/gen_fixtures.py` | llama.cpp upstream output for Muse-Glimmer-1.5-30B (CPU, vocabulary only): token ids of 59 texts (pre-tokenizer `inkling2`), 33 chat bodies |
| `tests/ref/muse/model.json` | `XTX_REGEN_REF=1 cargo test muse_model_description` | Muse-Glimmer model description (hyperparameters, window pattern, tensor map problems, weight plan layout lines and hash). The model-gated tests read only the GGUF header (`XTX_MUSE_MODEL`) |
| `tools/ref/muse/greedy_ref.json`, `tools/ref/muse/kl_ref.json` | `tools/muse/gen_refs.py` | greedy text (4 prompts, 64 tokens, top-1 / top-2 gaps) and teacher-forced logits summary (273 tokens, last 64 positions) of the reference llama.cpp build on the GPU (`LLAMA_REF_GPU=1`, full offload; llama.cpp and xtx never run at the same time). The full logits are local: `out/muse_ref/kl/` |
| `tools/ref/muse/ident_gate.ref`, `launch_trace.json`, `kl_gate.json`, `perf_baseline.json` | the gate tools with `--profile muse` | xtx references of Muse-Glimmer (see "Tool profiles"). Local: `out/muse/ids128k.txt`, `out/kl_ref_muse/`, `out/trace/muse-reference-*.txt` |

## Environment Variables

| Variable | Default | Effect |
| --- | --- | --- |
| `XTX_MUSE_MODEL` | the `UD-IQ3_XXS` file under `/models` (`tools/profiles/muse.sh`) | the model file of the profile `muse` and of the model-gated Tier 0 tests (`src/testsuite/muse/`); a test skips when the file is not there |
| `XTX_CHAT_DATE` | today | the date in the system message (a fixed date for tests) |
| `XTX_DENSE_KV_RING` | on | `off`: `ctx` KV slots for all layers in the server |
| `XTX_DENSE_LOOKUP` | on | `off`: no drafts from the text |
| `XTX_DENSE_TREE` | on | `off`: the drafts of DFlash2 are one chain, not a tree (11.27) |
| `XTX_DENSE_VERIFY` | fast | `exact`: only verify batches that are bit-exact equal to the decode steps (up to 8 tokens) |

## Design and Results (section 11 of the refactor plan)

### 11. Muse-Glimmer design

Status (branch `muse`, from `p6-dense`, 2026-12-21): stage 1 (no GPU) done: the GPT-4o pre-tokenizer, the `muse-glimmer`
hyper-parameters, tensor map and weight plan (a second registry entry of the dense family), the chat format. Stage 2
done and checked on the GPU: 2.1 and 2.2 (Q5_K kernels C10, the new dense kernels, Tier 1), 2.3 (the eager decode step
`DenseModel::record_muse`, the per-layer KV slots with a ring of `roundup(window + ub, 256)` slots for the window
layers, the device memory check `need_bytes`, `dense-forward`), 2.4 (graph decode, `generate`, `decode-bench`), 2.5
(batched prefill `prefill_muse`), 2.6 (tool profile `muse` and its references). `xtx serve` for `muse-glimmer` (single
slot, tools refused at that time, no KV ring at that time) passes the serve smoke test. The references come from the reference llama.cpp build on
the GPU (`tools/muse/gen_refs.py`). Qwen4 G1 (CLI and server) and Llama G1 pass on the final code. Results in 11.13, known
limits and next tasks in 11.14. This section says what the GGUF contains, what is new against the Llama dense model, the budget of VRAM and
context, the core changes, the kernels and tests, and the stage 2 order.

#### 11.1 The GGUF file

File: `Muse-Glimmer-1.5-30B-UD-IQ3_XXS.gguf` (unsloth), 13124419872 bytes, GGUF v3, 731 tensors, tensor data
13111281664 bytes (12.21 GiB). The header was read without numpy and with the xtx reader (`xtx dense-check`, Tier 0
`muse_model_description`, `tests/ref/muse/model.json`).

| Item | GGUF value | Model card |
|---|---|---|
| `general.architecture` | `muse-glimmer` (`general.size_label` 28B) | same |
| layers, hidden size, FFN size | 52, 6656, 19968 (SwiGLU: `ffn_gate`, `ffn_up`, `ffn_down`) | same |
| heads | 32 query heads, 2 KV heads (GQA 16:1), `key_length` = `value_length` = 128 | same |
| layer pattern | `attention.sliding_window_pattern`: 52 booleans, `true true true false` repeated: 39 window layers, 13 global layers (3, 7, ..., 51); `attention.sliding_window` 2048 | same |
| RoPE | `rope.freq_base` 500000, no `rope.dimension_count` (128), no `rope_freqs`, no `freq_base_swa`. llama.cpp sets `rope_pattern = is_swa`: RoPE only on the window layers; the global layers have **no position encoding** (NoPE). RoPE type "norm" (adjacent pairs) | "theta 500000 on local layers only": correct, global = NoPE |
| norms | RMSNorm eps 1e-5; **also**: an RMSNorm of the embeddings (no weight), QK-norm (`attn_q_norm`, `attn_k_norm`, [128], the Q weight holds the `qk_scale_factor`), post-attention and post-FFN RMSNorms with eps 1e-8 (fixed in the llama.cpp graph) | not on the card |
| gated attention | a separate tensor `attn_gate` [6656, 4096] from the attention input (after `attn_norm`); `out = attn * sigmoid(gate)` per element, before `attn_output` | "gated attention" |
| LM head | `output.weight` (not tied), then `logits *= logit_scale` (0.19611613 = 1/sqrt(26)), then `20 * tanh(logits / 20)` (`final_logit_softcapping` 20) | not on the card |
| vocabulary | 202048 (`gpt2` BPE, 439802 merges, 2048 control tokens from 200000), `tokenizer.ggml.pre` = `inkling2`, BOS 200000 `<|begin_of_text|>` (`add_bos_token` true), EOS 200001 `<|end_of_text|>`, EOT 200008 `<|eot|>`, `<|eom|>` 200007, pad 200018 | "202048 BPE" |
| context | `context_length` 1048576 | "1M+" |
| sampling defaults | `general.sampling.temp` 1.0, `top_k` 64, `top_p` 0.95 | not on the card |
| chat template | 17034 characters: recipients (`to=self`, `to=commentary`, `to=user`, `to=<tool>`), `<|start|>`, `<|message|>`, `<|eom|>` / `<|eot|>`, ATEM tool calls, `reasoning_effort` low/medium/high/xhigh -> "Reasoning strength: 8/32/256/512" (default xhigh) | "reasoning_effort" |
| vision | no vision tensor in this file (the projector is a separate file, not on disk). Nothing to skip | vision encoder |
| imatrix | `imatrix_g15.gguf`, 417 entries, 200 chunks | - |

Tensor types (count, GiB): Q4_K 214 (5.59), IQ3_S 120 (5.03), IQ3_XXS 52 (0.81), IQ2_S 16 (0.63), Q5_K 16 (0.15), F32
313 (0.005). Per layer: `attn_q`, `attn_k`, `attn_v` Q4_K (Q5_K in layers 32 to 35); `attn_gate` IQ3_XXS (IQ3_S in 32
to 35 and 44 to 47); `attn_output` IQ3_S, Q4_K, or Q5_K (36 to 39); `ffn_gate` / `ffn_up` IQ2_S (0 to 3, 12 to 15),
IQ3_XXS (16 to 19), Q4_K (36 to 47), else IQ3_S; `ffn_down` IQ3_S or Q4_K. `token_embd` and `output` Q4_K (721 MiB each).

#### 11.2 llama.cpp support: there is an oracle

Both local trees know the architecture: `LLAMA_SRC` (the reference build tree, `src/models/muse-glimmer.cpp`, the binaries in
`LLAMA_BIN`) and llama.cpp upstream master `0a06981` (image `llama-upstream:master-0a069810e`, used by
`tools/llama_chat_oracle_up.sh`). The graphs are the same (only API differences). One difference: upstream sets
`ignore_merges` for `inkling2`, the older `LLAMA_SRC` does not. xtx follows upstream (the tokenizer fixtures come from it).
The upstream chat code has a Muse-Glimmer handler (`common/parsers/muse-glimmer.cpp`, PEG parser of the recipients).

So the validation of stage 2 is as for Llama: teacher-forced logits of the llama.cpp CPU build (`-ngl 0`). The full model
on the CPU needs about 13 GB of RAM: the host has 16 GB with swap pressure, so that run needs a free host (no other big
process) and must be started by the owner. Mitigations: (1) short sequences (273 tokens) with `--no-mmap` off (mmap reads
pages on demand), one run at a time; (2) if the host cannot hold it, the internal checks of 11.10 (graph = eager, batched
prefill against decode steps, window ring against a full recompute) and a layer-by-layer check: llama.cpp `GGML_SCHED`
eval callback dumps of layers 0 to 3 (one window cycle) on a truncated copy of the GGUF (4 layers + embeddings + head,
about 1.7 GB, made by a gguf-py script) against `dense-forward` with `--layers 4`.

#### 11.3 The forward pass (llama.cpp `llama_model_muse_glimmer::graph`)

```
x = rmsnorm(embed(tok), eps)                              # no weight
per layer l:
  h  = rmsnorm(x, eps) * attn_norm
  q, k, v = Wq h, Wk h, Wv h ;  g = Wgate h               # g: [32 * 128]
  q = rmsnorm_head(q, eps) * q_norm ; k = rmsnorm_head(k, eps) * k_norm      # per head of 128
  if window layer: q, k = rope_norm(q, k, pos, base 500000)                   # global layer: no RoPE
  a  = softmax(q k^T / sqrt(128) + mask) v                # window layer: keys pos-2047 ..= pos
  a  = a * sigmoid(g)
  x  = x + rmsnorm(Wo a, 1e-8) * post_attention_norm
  h  = rmsnorm(x, eps) * ffn_norm
  x  = x + rmsnorm(Wdown (silu(Wgate_ffn h) * Wup h), 1e-8) * post_ffw_norm
logits = 20 * tanh(logit_scale * (Wout (rmsnorm(x, eps) * output_norm)) / 20)
```

#### 11.4 New against the Llama dense model, and where it goes

| Item | Llama 3.2 1B | Muse-Glimmer | Where |
|---|---|---|---|
| registry | entry `llama` | second entry `muse-glimmer`, family `dense` (`dense::MUSE_ENTRY`) | done |
| graph options | none | `hparams::Variant::Muse(MuseHp { logit_scale, softcap, post_norm_eps })`; Llama is `Variant::Llama`, so no Llama code path changes | done |
| per-layer options | same in all layers | `LayerHp { window, rope }`; window 2048 on 39 layers | done |
| extra tensors | - | `attn_q_norm`, `attn_k_norm`, `attn_gate`, `post_attention_norm`, `post_ffw_norm`, `output` required | done (tensor map, plan) |
| embedding | Q8_0, `dn_embed_q8_0` | Q4_K: new `dn_embed_q4_k` (row dequantisation from the device token id) | stage 2 |
| norms | `dn_rmsnorm` | the same kernel: embedding norm with a ones vector (x * 1.0 is exact), QK-norm = `dn_rmsnorm` over 32 + 2 rows of 128 in place, post norms with eps 1e-8 | stage 2 (no new kernel) |
| RoPE | all layers | `dn_rope_kv_d128` with `n_rot` = 128 on window layers and 0 on global layers (the kernel then only stores K and V: c = 1, s = 0 is exact) | stage 2 (exists) |
| attention, decode | `dn_attn_dec_d64_g4` | `dn_attn_dec_d128_g16` (exists, Tier 1 tested, not wired), window argument 2048 | stage 2 |
| attention gate | - | `dn_attn_merge_d128_gate` (exists) for decode; a new `dn_attn_merge_pre_d128_gate` (TOK, f16 out) for prefill | stage 2 |
| attention, prefill | `dn_attn_pre_d64_g4` | `dn_attn_pre_d128_g16` (exists), window argument | stage 2 |
| KV | one contiguous range per layer | per-layer `kv_ctx`: global = ctx, window = ring of `window + ub` slots (11.7) | stage 2 |
| LM head | GEMV, argmax | GEMV (202048 rows, K 6656), then `dn_softcap` (scale and tanh, f32 in place) for the logits that leave the GPU and for the sampler; argmax on the raw GEMV output gives the same token (both steps are increasing) but a tie after the tanh saturation can differ: the sampler and the KL dumps use the capped logits | stage 2 (new small kernel) |
| tokenizer | `llama-bpe` | `inkling2` = GPT-4o regex (`Pre::Gpt4o`), BOS added, EOG 200001 and 200008 | done (core C9) |
| chat | Llama 3 | `muse_chat.rs` (recipients, reasoning strength); output parser not written | done (render); parser stage 3 |
| sampler | n 128256 | n 202048; defaults temp 1.0, top-k 64, top-p 0.95 from `general.sampling.*` | stage 3 |

#### 11.5 Quantisation coverage

| Type | Tensors | Decode GEMV (`gemv_<t>`, `gemvfu`) | Prefill GEMM plain / SwiGLU | GEMM fast-dequant (`_fd`) / pipelined (`_pl`) | Dequant |
|---|---|---|---|---|---|
| Q4_K | 214 | yes (+ `x4` wide) | yes | yes | yes |
| IQ3_S | 120 | yes (+ `x2`, `x4`) | yes | yes | yes |
| IQ3_XXS | 52 | yes (+ `x2`, `x4`) | yes | yes | yes |
| IQ2_S | 16 | yes (+ `x2`, `x4`) | yes | **no** (plain only: slower prefill of layers 0 to 3 and 12 to 15) | yes |
| Q5_K | 16 | yes (C10; `t8` to `t32`, no wide unit; batch of 2 to 8 tokens) | yes (C10) | **no** (plain only, as IQ2_S) | yes (C10) |

Gap: Q5_K (q, k, v of layers 32 to 35; o of layers 36 to 39). Plan: a `T_Q5_K` trait in `kernels/lib/qtypes.h` (Q4_K
plus the high bit plane `qh[32]`) added to `XTX_FOR_TYPES` and to `QUANT_TYPES` (core addition C10). The new kernels add
code to the `gemv`, `gemm` and `dequant` objects: the code hash of every existing kernel must stay the same
(`kernel_resources.py check --code`; a new kernel is "added", not "changed"). Correctness: Tier 0 CPU reference (gguf-py
dequantisation in `tests/ref/quant_fixtures.json`, `tools/gen_quant_fixtures.py` with a Q5_K block set) and Tier 1 GPU
parity. A fall-back that needs no kernel: dequantise the 16 matrices to F16 at load (`gemvf_f16`, +0.28 GiB, slower);
not recommended. Other types (IQ4_XS, Q6_K, IQ2_XXS) are not used by this file; IQ4_XS and Q6_K have kernels, IQ2_XXS has none.

#### 11.6 VRAM and context budget (24 GiB card)

KV per token (f16 K and V, 2 KV heads x 128): 1 KiB per layer. Global layers: 13 KiB per token. Window layers: a ring
of `2048 + ub` slots: 97.5 MiB at ub 512 (156 MiB at ub 2048), independent of the context.

| Part | MiB |
|---|---|
| weights (plan, 256-byte aligned) | 12504 (of which `token_embd` 721, `output` 721) |
| window KV (ub 512) | 98 |
| activations, prefill ub 512 (x, norms, q/k/v/gate, FFN 2 x 41 MB f32, attention partials, q8 activations, logits) | about 300 |
| HIP context, code objects, margin | 512 |
| sum without the global KV | about 13400 |

With the budget of the live service (23800 MiB usable) about 10400 MiB remain for the global KV: 10400 MiB / 13 KiB =
about 819k tokens. Practical maximum with f16 KV: **786432 tokens (768k)**. Examples: 128k = 1.6 GiB (total about 14.7
GiB), 256k = 3.25 GiB (16.4 GiB), 512k = 6.5 GiB (19.6 GiB). The full trained context (1048576) needs 13 GiB of f16 KV
and does **not** fit; with q8_0 K and V (1.0625 bytes per value, a later step: template and rotations of C7) it needs
6.9 GiB and fits (total about 20.8 GiB). Keeping `token_embd` in host memory (the embedding reads one row per token)
frees 721 MiB (+55k tokens). The model and the Qwen4 service cannot be on the GPU at the same time.

Speed bound (not measured): a decode step reads about 11.5 GiB of weights (all but `token_embd`); at 800 to 850 GB/s that
is 14 to 15 ms, so about 65 to 70 tok/s at a short depth before attention cost.

#### 11.7 KV layout per layer

K and V each `[n_kv = 2][kv_ctx][128]` f16, slot `pos % kv_ctx` (the layout of 10.6). Global layer: `kv_ctx = ctx`.
Window layer: `kv_ctx = window + ub` (rounded up to 256), not `window`: a batched prefill chunk of `ub` tokens stores all
its keys before the attention, and the first query of the chunk still needs the key at `pos - 2047`; this is the size
llama.cpp uses (`n_swa + n_ubatch`). Decode: `win = 2048` in `dn_attn_dec` (the kernel already reads `p0 = pos - win +
1`). Snapshots and the prefix cache: a window layer can give a prefix of `pos` tokens only while `pos <= kv_ctx`; after
that a snapshot stores the whole ring of the 39 window layers (98 MiB) plus the global prefix, and a prefix reuse at a
position `p < pos - kv_ctx + window` is not possible (the ring lost those keys): the server must then recompute from 0
or from a saved ring (stage 3 decides; llama.cpp has the same limit with `swa_full` off).

#### 11.8 Core changes (each in its own commit, Qwen4 and Llama bit-exact)

| # | Change | Status |
|---|---|---|
| C9 | tokenizer: `Pre::Gpt4o` (`inkling2`), `<|eot|>` in the end-of-generation texts | done (`06e488b`): 59 texts equal llama.cpp upstream; Qwen4 and Llama fixtures unchanged |
| C10 | Q5_K: `QType::kname`, `QUANT_TYPES`, `T_Q5_K` in `qtypes.h` and the GEMV / GEMM / dequant kernels | done (`c908195`): code hashes of the existing kernels identical; Tier 1 GEMV 8.0e-4, GEMM 1.1e-6; Qwen4 G1 (identity, trace, KL, A/B) and Qwen4 server G1 (server check, load A/B) pass |
| C11 | an optional "keep on host" placement of the embedding table (a plan flag) | optional, later |
| C12 | GGUF dims without trailing 1s in the core reader | optional: the dense module trims them now (`hparams::dims`) |

#### 11.9 Kernels and tests (stage 2)

New kernels in `kernels/models/dense/dense.hip` (no Qwen4 object changes): `dn_embed_q4_k`; `dn_attn_merge_pre_d128_gate`
(TOK, gate, f16 out); `dn_softcap` (y = c * tanh(s * x / c)). Existing and to be wired: `dn_rope_kv_d128`,
`dn_attn_dec_d128_g16`, `dn_attn_merge_d128_gate`, `dn_attn_pre_d128_g16`, `dn_rmsnorm`, `dn_rmsnorm_h`, `dn_swiglu`,
`dn_add`. Core: Q5_K kernels (C10).

Tests: Tier 0 Q5_K dequant fixture; Tier 1 `gpu_dense_embed_q4_k`, `gpu_dense_softcap`, `gpu_dense_attn_decode` and
`gpu_dense_attn_prefill` at d128/g16 with window 2048 and a ring (`kv_ctx = window + ub`, positions up to 3 x kv_ctx)
against the CPU attention with the window mask, the gated prefill merge, the Q5_K GEMV/GEMM parity; Tier 0 layout test of
`Bind` (engine addresses = plan) for the muse plan.

#### 11.10 Validation without and with the oracle

1. KL of the teacher-forced logits against the llama.cpp CPU build (`tools/llama_ref.sh`, the token ids of xtx's
   tokenizer, 273 tokens, last 64 positions): KL mean < 0.01, top-1 >= 98 % (the Llama rule of 10.10). Needs the full
   model in host RAM (11.2).
2. Internal checks (no oracle): graph = eager (bit-identical logits); batched prefill against decode steps (KL < 0.002);
   window ring: the logits at position 3000 with `kv_ctx = window + ub` equal those with `kv_ctx = ctx` (no ring), bit for
   bit in decode (the same keys are read in the same order); a global layer has no RoPE: shifting all positions changes
   no logit of a 4-layer test with only global layers (a property test on the kernel level).
3. Tokenizer and template: done in stage 1 against the upstream oracle (vocabulary only).

#### 11.11 Stage 2 order and GPU checks

| Step | Work | GPU check (one script per step, `out/muse_s2_stepN.sh`, the pattern of `out/p6s2_step*.sh`) |
|---|---|---|
| 2.1 | C10 Q5_K kernels (core) | Tier 1 Q5_K parity; Qwen4 code hashes identical (no GPU); Qwen4 G1 (identity `8567fea1`, trace) |
| 2.2 | `dn_embed_q4_k`, `dn_softcap`, `dn_attn_merge_pre_d128_gate` | Tier 1 of the new kernels and of d128/g16 attention with window and ring |
| 2.3 | `DenseModel` for the variant: buffers, per-layer `kv_ctx`, `Bind` roles, eager forward, `dense-forward` | layout dump = plan (`8edfff4c9406fbb6`); KL against the llama.cpp CPU logits (11.10 item 1) or the internal checks |
| 2.4 | graph decode, `generate`, `decode-bench` | graph = eager; greedy text against the llama.cpp greedy reference; tok/s at depth 4k, 32k |
| 2.5 | batched prefill (ub 512) with the ring | KL against 2.4 < 0.002; ring check (11.10 item 2); prefill tok/s |
| 2.6 | tool profile `muse` and references (C5) | `ident_gate`, `trace_gate capture`, `kl_gate capture`, `perf_gate --write-baseline` with `--profile muse` |
| 2.7 | Qwen4 G1 | identity `8567fea1`, trace identical |

Each GPU script: stop only when the owner allows it (the `qwen4` service uses the GPU), `tools/gpu_wait.sh`, a timeout
on every process, small sizes first (ctx 4096), a check of free VRAM against the plan (12.2 GiB + KV) before the load.

#### 11.12 Risks and unknowns

- The llama.cpp CPU reference needs about 13 GB of RAM (11.2); without it the first KL check is internal only.
- The prefill attention reads the whole history per query (10, open item): at 128k and more, the 13 global layers make
  prefill slow. A tiled flash prefill (WMMA) is needed before long contexts are usable.
- The decode attention at d128/g16 reads 2 KV heads with 16 query heads each; its speed at long depth is not measured.
- The post norms with eps 1e-8 on f32 values: a row of zeros gives inf * 0 in llama.cpp too; not a practical risk.
- The soft cap: llama.cpp computes `tanh` in f32 on the CPU and the GPU; `tanhf` of HIP can differ by 1 ulp (KL noise).
- The template has `{% generation %}` blocks and `strftime_now`; the server renders "Current date" from the local time.
- The output parser of the recipients (`to=self` -> reasoning, `to=user` -> content, `to=<tool>` + ATEM -> tool call) is
  not written; the core parser is not pluggable yet (10.12 item 1).
- `<|start|>` and `<|message|>` are user-defined tokens in llama.cpp (always parsed, also with `parse_special` off);
  xtx parses them only with `parse_special` (the chat path always uses it).

#### 11.13 Stage 2 results (RX 7900 XTX)

The references come from the reference llama.cpp build on the GPU (full offload, `tools/muse/gen_refs.py` with
`LLAMA_REF_GPU=1`; the owner runs llama.cpp and xtx one after the other, never at the same time). Files:
`tools/ref/muse/kl_ref.json` (top-1 and top-5 of the last 64 positions of the 273-token KL sequence) and
`tools/ref/muse/greedy_ref.json` (4 prompts, 64 tokens, top-1 / top-2 gaps); the full logits stay local
(`out/muse_ref/kl/logits.f32`).

| Check | Result |
|---|---|
| 2.1, 2.2 Tier 1 (Q5_K, new dense kernels, window and ring attention) | pass |
| 2.3 engine layout (device addresses) | = plan `8edfff4c9406fbb6` (1203 lines), guard zones unchanged |
| 2.3 KL against llama.cpp (273 tokens, last 64 positions) | KL mean 0.00053, max 0.0016, top-1 100 %, NLL 2.1289 -> 2.1342 |
| 2.3 ring check (3001 tokens, ring of 2048 slots against ctx slots) | logits of positions 2993 to 3000 byte-identical |
| 2.4 greedy text against llama.cpp | chat0 (60 steps compared), raw0 (64), raw1 (52), raw2 (48): all MATCH |
| 2.4 graph = eager | tokens and logits bit-identical on all 5 prompts |

Decode speed (graph replay, prompt as decode steps, 2.4):

| Depth | Decode ms / token | Decode tok/s | Prefill as decode steps, tok/s |
|---|---|---|---|
| 128 | 22.5 | 44.4 | 45 |
| 4k | 28.1 | 35.5 | 38 |
| 32k | 43.7 | 22.9 | 29 |

Steps 2.5, 2.6 and the serve glue (GPU runs at `99ef575`):

- 2.5 batched prefill (`DenseModel::prefill_muse`): the f16-input GEMMs (Q, K, V as one GEMM when they are one matrix;
  the gate projection as its own GEMM), the QK-norm of the chunk (`dn_rmsnorm_heads`), RoPE on the window layers only,
  the KV store in the ring slots (a window layer has `roundup(window + ub, 256)` slots: the keys of the window before the
  chunk stay valid while the chunk is written), the prefill attention with the window and the gated f16 merge. The
  logits rows use the decode LM head row by row (the vocabulary 202048 is not a multiple of the GEMM tile of 128 rows).
  The prefill attention reads the whole history per query on the 13 global layers (no tiled flash attention yet).
- 2.6 tool profile `tools/profiles/muse.sh` (ident, trace, KL, perf) and its references in `tools/ref/muse/`.
- `xtx serve`: single slot, the Muse chat format (tools: see "Chat Format and Tool Calls"); the window layers get ctx KV slots (no ring), because
  the prompt cache keeps the KV in place and reuses a prefix after a longer sequence. The output is not split by
  recipient yet (11.12): the content is the raw text of all generated messages, with the control tokens removed as
  llama.cpp renders tokens without `special` (all Muse special tokens are control tokens, GGUF type 3), for example
  ` to=selfREASONING assistant to=userANSWER`; `reasoning_content` stays empty. llama-server with its Muse chat parser
  puts the `to=self` text into `reasoning_content` and the `to=user` text into `content`; that parser is a later step.
  `generate --out-json` writes `content` with the same rule (`serve::server_text`), so the serve smoke test compares
  equal renderings.

| Check | Result |
|---|---|
| 2.5 Tier 1 `dn_rmsnorm_heads` | bit-exact against `dn_rmsnorm` per head row |
| 2.5 KL, batched prefill (ub 512 and ub 64) against the decode-step prefill (273 tokens, last 64 positions) | KL mean 0.00050, top-1 100 % (limit 0.002) |
| 2.5 KL, batched prefill against llama.cpp | KL mean 0.00038, top-1 100 % |
| 2.5 ring check with the batched prefill (3001 tokens, ub 512) | ring = no ring, logits byte-identical |
| 2.5 greedy text with the batched prefill (ub 512) against llama.cpp | 4 prompts MATCH |
| 2.6 identity gate (21 prompts, 128 tokens, ub 512) | hash `09be1408`, graph = eager |
| 2.6 launch trace (dense-decode, dense-gen) | deterministic (two runs byte-identical), check against the capture passes |
| 2.6 KL gate, depth 4096 and 32768 (ub 512) | check passes (KL 0 against the captured logits); decode-step prefill against batched at 4096: KL mean 0.00155, max 0.029, top-1 100 % |
| 2.6 performance gate (3 rounds baseline, 2 rounds check) | pass, all metrics within 0.7 % |
| serve smoke (`out/muse_serve.sh`, port 8094, ctx 8192) | pass: health, greedy = `generate --last-dec 1` (4 prompts), stream = non-stream, `/completion` and `/v1/completions`, stop string, seeded sampling, cancel, tools refused (400), context overflow (400). The prompt cache did not reuse the shared system prefix (`cache_n` 0; information only) |
| Llama G1 (`out/muse_llama_g1.sh`: identity, trace, KL, perf of profile `llama32`, Llama serve smoke) | pass: Llama unchanged |
| Qwen4 G1 and Qwen4 server G1 (C10) | pass |

Speed with the batched prefill (ub 512, performance baseline `tools/ref/muse/perf_baseline.json`, medians):

| Depth | Prefill cold, tok/s | Prefill warm, tok/s | TTFT, s | Decode, tok/s |
|---|---|---|---|---|
| 4096 | 731.6 | 729.2 | 5.60 | 35.6 |
| 32768 | 320.8 | 320.6 | 102.1 | 22.9 |

Later optimisation targets (not tuned in stage 2):

- Decode is far below the bandwidth bound: 13 GB of weights at 917 GB/s is about 14 ms per token; 22.5 ms at depth 128.
  Find the GEMV efficiency of the main types (IQ3_S, Q4_K, IQ2_S, IQ3_XXS; Q5_K has no wide unit) on the Muse shapes
  (K 6656 and 19968, 4096 rows), and the cost of the about 1150 launches per step (fusions: QKV + gate in one GEMV,
  QK-norm and RoPE in one kernel, the post norm with the residual add).
- Decode slows down strongly with depth (+21 ms from 128 to 32k): the split-K attention of the 13 global layers reads
  the whole history with 16 fixed splits; more splits at long depth, the K and V reads of the 16 query heads of a KV
  head, and a tiled flash decode are the candidates.

#### 11.14 Known limits and next tasks

The engine runs Muse-Glimmer correctly (11.13), but these limits stay. The order is a proposal.

1. Decode speed. 35.6 tok/s at 4k and 22.9 tok/s at 32k; the weight bandwidth bound is about 70 tok/s (14 ms per
   token). Targets: GEMV efficiency on the Muse shapes, fewer launches per step (about 1150 now; fusions in 11.13), and
   the split-K attention decode of the 13 global layers at long depth.
2. Flash prefill attention. The prefill falls from 729 tok/s (4k) to 321 tok/s (32k), the TTFT at 32k is 102 s. The
   prefill attention reads the whole history per query with 2 splits. A tiled flash prefill (WMMA, K and V tiles in LDS,
   window-aware skip of tiles) is the next large step; it also helps Llama (788 tok/s at 32k, 10).
3. Tool calls and the recipient parser: done (see "Chat Format and Tool Calls"). A `response_format` with a JSON
   schema: done on 2026-12-23.
4. More slots: done on 2026-12-23 with a fixed KV cache for each slot (see "Requests at the Same Time"). A paged KV pool, in which
   two requests share a common prefix, is not done.
5. The KV ring in the server: done on 2026-12-23 (see "KV Rings in the Server").
6. The reuse of a shared system prompt: done with 5 (a snapshot at the end of the system prompt; without rings the server
   resumes at each position).
7. DFlash drafter: done on 2026-12-23 (see "Speculative Decoding (DFlash2)").
8. Vision. The GGUF has image and video tokens, but the vision tower is not in the file. Vision is out of scope.
9. The q8_0 KV: done on 2026-12-25 (11.28). The C11 "keep the embedding on the host" placement is optional.


#### 11.15 Muse decode optimisation (plan, phase A measurement, phase B results)

Start (build `960dfff`, graph replay, 2.4 and 2.6): 22.5 / 28.1 / 43.7 ms per token at depth 128 / 4k / 32k (44.4 /
35.5 / 22.9 tok/s). Rules: every stable gain is kept, also a small one. The decode output stays bit-identical to the
current graph; a change that must change the rounding shows KL against llama.cpp < 0.002 and top-1 100 % (and says
so). Owner rule: all Muse work lives in the dense files (`src/models/dense`, `kernels/models/dense`,
`tools/profiles/muse.sh`, `tools/prof_dense.py`, their tests and docs). `src/core`, `kernels/core`, `kernels/lib`,
`src/models/qwen4` and `kernels/models/qwen4` are not edited; the dense code may call the core and include the
`kernels/lib` headers. A change that cannot avoid one of these files stops before the edit and goes to the owner (file,
reason, smallest change, a dense-only copy or a hook as the alternative). Expected exceptions: the pluggable tool-call
output parser and paged KV / multi-slot for the dense family. All candidates below fit the rule: 2 selects among the
GEMV kernels that the core already compiles (no core edit), 5 is a dense copy of the template.

**What one decode step does** (`DenseModel::record_muse`): 1255 launches = embedding and its norm (2), per layer 24
(attention norm, quant of the activations, 4 GEMVs Q / K / V / gate, QK-norm of Q and of K, RoPE + KV store, split
attention + merge, quant, O GEMV, post norm, add, FFN norm, quant, gate and up GEMVs, SwiGLU, quant, down GEMV, post
norm, add), then final norm, quant, LM head GEMV, soft cap, argmax (5). 365 of them are GEMVs, 890 are small kernels.

**Weights read per step (no GPU, from the weight plan):** 12.35 GB (the 13.11 GB of the plan less the embedding table,
of which one row is read). Floor at 917 GB/s: 13.5 ms. By type: Q4_K 5.24 GB (Q, K, V of most layers, some O, gate, up
and down, the LM head 0.76 GB), IQ3_S 5.40 GB, IQ3_XXS 0.87 GB, IQ2_S 0.68 GB, Q5_K 0.16 GB. By role: FFN gate + up
6.08 GB, down 3.32 GB, Q 0.81 GB, O 0.72 GB, attention gate 0.55 GB, LM head 0.76 GB, K and V 0.10 GB (two GEMVs of only
256 rows each per layer: latency, not bandwidth).

**Why the time grows with depth (no GPU, from the code and the 2.4 times):** one key costs 1024 B (K and V f16, 2 KV heads
x 128). A window layer reads min(depth, 2048) keys: the kernel starts at `pos - win + 1` (`attn_dec`, checked: it never
reads the whole ring). A global layer reads all keys. KV bytes per step: 6.8 MB at 128, 136 MB at 4k (82 window + 55
global), 518 MB at 32k (82 + 436). At 917 GB/s that is 0.01 / 0.15 / 0.57 ms, but the step grows by 5.6 ms (4k) and
21.2 ms (32k): the attention runs at about 3 % of the bandwidth (about 50 ns per key per layer). The kernel is
latency-bound by design: the grid is n_kv x 16 splits = 32 workgroups for 96 CUs; a workgroup takes 16 keys per tile
(256 threads / G 16) with 4 barriers and serial loops of 16 steps per tile; each thread reads a full K row (256 B, not
coalesced across the threads) and every K row is read by the 16 query groups; V is read with 16-bit loads. At 32k a
split has 2048 keys = 128 tiles, one after the other.

**Phase A measurement (GPU, `out/muse_prof.sh`):** the integrated profiler (`decode-bench --profile`, profile tags in
`record_muse`) at depth 128, 4096 and 32768, grouped by `tools/prof_dense.py` (GEMV per quant type and role, LM head,
attention window / global with KV bytes, small kernels, launch boundaries), GB/s against 917 GB/s. Then a cold sweep of
all compiled core GEMV configurations (`xtx bench-gemv --tpr all --nw all --variant all`) on one tensor of each (type,
K, rows) class. The core `default_cfg` marks Q4_K and IQ3_XXS as "untuned"; Q5_K uses the generic default.

**Candidates, ranked by the expected gain (to be confirmed by the profile):**

| # | Change | Expected gain | Output | Risk | Effort | Core? |
|---|---|---|---|---|---|---|
| 1 | New decode attention for d128 / g16 in `kernels/models/dense`: splits that grow with the depth (fill the 96 CUs: about 4 to 8 workgroups per CU), K and V tiles loaded once per workgroup with 128-bit loads into LDS, the 16 query heads of a KV head as one 16 x 128 WMMA tile (Q K^T and P V), the merge of the splits in the last workgroup (one launch less per layer) | 32k: -15 to -19 ms; 4k: -4 to -5 ms; 128: about -0.3 ms | new summation order: KL check | medium | high | no |
| 2 | GEMV configuration per (type, K, rows) for the dense model, chosen from the compiled core kernels by the sweep (the dense model passes its own cfg to `gemv_raw`; no new kernel). Q4_K (5.2 GB) and IQ3_S (5.4 GB) first | 1 to 4 ms at every depth (if the default runs at 600 to 700 GB/s) | same per-row reduction order: bit-identical; another TPR: KL check | low | low | no |
| 3 | Fused GEMV launches with the same input: Q + K + V (contiguous in the plan, the same type in most layers) as one launch of 4608 rows; gate + up as one launch of 39936 rows (contiguous, the same type: the prefill uses one GEMM for them) | 0.5 to 1 ms (156 launches less; the K and V GEMVs of 256 rows are latency-bound) | bit-identical (each row as before) | low | low | no |
| 4 | Small-kernel fusion in `kernels/models/dense`: norm + quant of the activations; post norm + add + next norm + quant; QK-norm of Q and K + RoPE + KV store in one launch; SwiGLU + quant; soft cap + argmax | 1.5 to 2.5 ms (about 500 launches less, at about 2 to 3 us each) | bit-identical when each value is computed with the same operations | low to medium | medium | no |
| 5 | Dense GEMV kernels for the Muse shapes (if the sweep shows < 80 % of the bandwidth for a large class): a copy of the core template under `kernels/models/dense` with another tiling (rows per wave, prefetch depth) | 1 to 2 ms | KL check if the reduction changes | medium | medium | no |
| 6 | LM head: the best Q4_K configuration for 202048 rows (part of 2), soft cap fused into the argmax (part of 4) | 0.1 to 0.3 ms | bit-identical | low | low | no |
| 7 | Later: a persistent "layer megakernel" for the small kernels between two GEMVs | open | open | high | high | no |

Order: 3 and 2 first (low risk, bit-identical or nearly), then 4, then 1 (the largest gain at depth, needs the KL check),
then 5 when the profile shows a GEMV class far below the bandwidth. Expected end state: about 16 to 18 ms at depth 128
(55 to 60 tok/s) and about 18 to 21 ms at 32k (48 to 55 tok/s). Each step: Tier 1 test for a new kernel, the `muse`
profile gates (identity hash changes only with an accepted KL check), the Llama gates (Llama does not use the Muse
path: unchanged), the Qwen4 gates only for a core change.

**Phase B, stage 3 (done, `b3d590e`):** one GEMV for Q, K and V (4608 rows) and one GEMV for gate and up (39936 rows),
when the matrices are one block in memory with one type; one launch for the QK-norm of Q and K (`dn_rmsnorm_heads`).
The decode step has 1047 launches (before: 1255): 156 GEMV launches less, `dn_rmsnorm` 314 -> 210, `dn_rmsnorm_heads`
0 -> 52. The output is bit-identical: identity hash 09be1408 is the same, the greedy reference matches, graph = eager.
The Muse launch trace reference (`tools/ref/muse/launch_trace.json`) is captured again because the kernel counts change.
Llama: identity 6babcc31, trace and KL do not change. Decode time (graph replay, median of 3 alternating rounds,
reference `a107052`):

| Depth | Before (ms/token) | After (ms/token) | Change |
|---|---|---|---|
| 128 | 22.516 | 21.623 | -0.893 ms (-4.0 %) |
| 4096 | 28.080 | 27.216 | -0.864 ms (-3.1 %) |
| 32768 | 43.530 | 42.639 | -0.891 ms (-2.0 %) |

**Phase B, stage 2 (tool done, `d83ea19`; table deferred):** `xtx dense-gemv-sweep` measures only the configurations
with a verified output (default configuration against an f64 CPU dot product; each configuration against the default:
bit-equal = OK-BITS, max. relative difference <= 1e-4 = OK-NUM, else REJECT; the load-only probes 99 / 199 / 299 are not
used). Result on 22 shapes (the 16 tensors of phase A, the fused Q|K|V of Q4_K and Q5_K, gate|up of each FFN type, the
LM head): the CPU check of each default is about 1e-9. The OK-BITS configurations are at most 0.9 % faster than the
default (most are below 0.1 %, in the noise): the defaults are the best bit-identical configurations. OK-NUM
configurations are faster only on Q4_K: attn_q +5.2 %, ffn_gate +4.2 %, fused Q|K|V +7.2 %, gate|up +3.0 %, LM head
+2.6 %; all other shapes are slower or in the noise. The total gain is about 0.2 to 0.3 ms and it changes the numerics
(KL check). Decision: the per-shape table (stage 2b) is deferred to the last stage, with its KL window.

**Phase B, stage 4 (measured, reverted):** five small-kernel fusions in three steps (post norm + residual add + next
norm + q8; SwiGLU + q8; QK-norm + RoPE + KV store), all bit-identical: identity 09be1408, greedy match, Llama gates
pass. The decode step had 629 launches (before: 1047). The decode time did not change (reference `d71f3ed`, median of 3
alternating rounds):

| Depth | Before (ms/token) | After (ms/token) | Change |
|---|---|---|---|
| 128 | 21.600 | 21.577 | -0.1 % |
| 4096 | 27.130 | 27.154 | +0.1 % |
| 32768 | 42.634 | 42.661 | +0.1 % |

Conclusion: in graph replay the small kernels are not the bottleneck (the profiler adds about 2.5 us to each launch, so it
made them look expensive). The launch count is not a lever. Code without a gain is not kept: the three commits are
reverted (local tag `muse-stage4-fused`). At depth 128 the gap to the 13.5 ms floor is the GEMV efficiency (the GEMVs run
at about 78 % of the peak bandwidth, thus about 17.2 ms is the minimum with the current kernels) and the attention, which
grows with the depth. Next: stage 1 (decode attention).

#### 11.16 WMMA attention (prefill and decode, done)

The two kernels replace `dn_attn_pre_d128_g16` and `dn_attn_dec_d128_g16` for Muse. The KV layout does not change.

- `dn_mattn_pre_d128_g16`: one wave calculates one query token. The 16 heads of a KV head are the 16 WMMA columns. The 8
  waves of a workgroup (8 tokens) share the K and V rows: LDS holds one block of 64 keys at a time. 2 splits.
- `dn_mattn_dec_d128_g16`: split-K attention of one token, 4 waves in each workgroup, 16 keys for each step, 32 splits.
  Between 16 and 64 splits, the time changes by less than 2 %.

| Measurement (`decode-bench`) | Before | After |
|---|---|---|
| Prefill, 4096 / 32768 tokens (tok/s) | 729 / 321 | 1317 / 1029 |
| TTFT, 32768 tokens (s) | 102.1 | 31.8 |
| Decode at 4096 / 32768 (tok/s) | 35.6 / 22.9 | 46.3 / 45.1 |

The prefill with `--ub 1024` is 4 to 5 % faster than with `--ub 512` and the logits are identical. The `muse` profile
keeps `--ub 512`.

Quality: KL against llama.cpp 0.00038 (batched prefill) and 0.00043 (decode steps), top-1 100 %; the 4 greedy prompts
match; graph = eager; ring = no ring. KL of the new batched prefill against the old one: 0.00001 at 4096 and 0.00012 at
32768 (the NLL of the 64 positions changes from 0.166 to 0.174; the limit is 0.01). The identity hash changes from
`09be1408` to `c24a978c`, because the f16 queries and weights change the rounding.

#### 11.17 Decode: RMSNorm with all loads first (done)

A new profile after 11.16 showed that the 210 RMSNorm launches of one step took 2.7 ms (13 us each; the other small
kernels take about 3 us). One workgroup computes one row, and the loop of `dn_rmsnorm` waited for the memory 26 times, one
after the other. `dn_mrmsnorm_6656` starts all loads of a thread before the first use. The arithmetic is the same: the
logits and the identity hash (`c24a978c`) are bit-identical. The sum uses `fmaf`, because a contracted `s += x * x` let the
compiler exchange the first two terms (1 ulp in about 1 % of the rows).

| Depth | Before (ms/token) | After (ms/token) | Decode (tok/s, readback per token) |
|---|---|---|---|
| 128 | 21.3 | 19.5 | 46.9 -> 51.1 |
| 4096 | 21.6 | 19.8 | 46.3 -> 50.4 |

The GEMVs and the LM head take about 16.3 ms of the step (floor at 917 GB/s: 13.5 ms).

#### 11.18 Cost of a verify batch (measured 2026-12-23, for speculative decoding)

`xtx dense-gemv-sweep GGUF TENSOR.. --batch 1` measures the core GEMV over 1 to 8 tokens (`gemvb`). The sum over all matrices
of one step (each result is bit-exact equal to the one-token GEMV):

| Tokens | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|
| All GEMVs (ms) | 15.9 | 16.3 | 18.2 | 23.1 | 27.8 | 35.6 | 37.5 | 42.2 |

The prefill path (GEMM) takes 44 to 47 ms for each chunk of 1 to 16 tokens. Thus a verify batch of 5 tokens or less must use
the GEMVs, and a batch of 9 tokens or more must use the GEMMs. Q5_K has batch kernels since this measurement
(`GEMVB8(q5_k ...)`, 1.5x the time of one token for 4 tokens).

#### 11.19 Prefill attention: LDS rows on different banks (done)

A profile of the prefill (`decode-bench --profile`, segments `prefill ub U dD`) showed that `dn_mattn_pre_d128_g16` took 39 % of
the time of a chunk at 16k to 32k, and 18 to 23 % at 2k to 6k, at approximately 15 % of the WMMA peak.

The cause was LDS, not the memory: the lanes of a wave read 16 rows of a tile at the same time, and rows of 256 bytes (K) or 128
bytes (V) start in the same 4 of the 32 LDS banks. Each row now has 16 bytes more, so the 16 rows use all the banks.

| Kernel time for 1024 tokens, 2 splits (ms) | Before | Rows on different banks | And one `v_exp` for each weight |
|---|---|---|---|
| Window layer | 2.12 | 0.63 | 0.60 |
| Global layer, 8k keys | 7.95 | 2.41 | 2.28 |
| Global layer, 24k keys | 22.57 | 6.75 | 6.36 |

These changes gave no gain: loads of the next block before the products of the current one, 12 or 16 tokens in a workgroup, half
rows from LDS with an exchange between lanes, and the same row change in the decode attention.

| `decode-bench --ub 1024`, 2 alternating rounds | Before | After |
|---|---|---|
| 4096 tokens, cold / warm (tok/s) | 1363 / 1366 | 1483 / 1476 (+8 %) |
| 32768 tokens, cold / warm (tok/s) | 1088 / 1086 | 1383 / 1384 (+27 %) |
| Time to read 32768 tokens (s) | 30.1 | 23.7 |

Quality: KL against llama.cpp 0.00038 (no change), top-1 100 %. With `expf`, the identity hash is the previous one (`c24a978c`): the
new LDS layout is bit-exact. The faster exponential changes the rounding; the new hash is `a7051f69`.

#### 11.20 Shorter rounds with drafts (done)

`decode-bench --draft DRAFTER` measures the verify batches, and with `--profile` each kernel of the batch of 16 tokens and of a
draft pass. Changes:

- A batch with the 16-token products and one sequence uses the prefill attention (11.19): its tokens share the K and V reads. A
  batch with several sequences keeps the verify attention.
- `mm16.hip`: no register copies between steps, one f16 scale for each group of weights, fewer instructions for the exchange
  between lanes, the IQ2_S grid in LDS.
- The norm before the products starts all loads first (as 11.17), with an f16 result.
- The 16-token products start at 4 tokens (before: 5), and `VERIFY_MS` and `DRAFT_MS` have the new times.

| GPU time (ms) | Before | After |
|---|---|---|
| Verify 16 tokens, depth 4k / 32k | 35.7 / 40.8 | 30.4 / 32.4 |
| Verify 5 tokens, depth 4k / 32k | 31.0 / 33.0 | 26.5 / 28.0 |
| Draft pass | 5.7 | 4.9 |

| Server, tokens per second | Before | After |
|---|---|---|
| DFlash2, 12 greedy prompts (331 to 512 tokens each) | 118.1 | 132.2 (+12 %) |
| Text drafts only, the same prompts | 62.4 | 63.2 |
| 3 requests at the same time, total | 168 | 189 |

Checks: KL against llama.cpp 0.00039 to 0.00040 for 4, 8 and 16 tokens, top-1 100 %; exact mode equal to the plain decode in 15 of 15
texts, and with 3 slots in 19 of 19; the fast mode gives the same text again in 15 of 15.

The limit of the 16-token products is the preparation of the weights: without any memory load they still take 20 of 25 ms, and with a
quarter of the WMMAs 23 ms. More drafts from the text (15, not 7) gave no change.

#### 11.21 Decode: Q, K, V and the gate in one launch, Q4_K with 32 lanes (done)

- Q|K|V and the attention gate have the same input. One launch calculates the two matrices (`dn_gemv2_*`), so the GPU is not idle between
  them. The bits are the same as with two launches. For verify batches of 2 and 3 tokens it was slower (+0.5 ms), so they keep two
  launches. The 16-token products use one launch too (`dn_mm16x2_*`, -0.2 ms).
- Q4_K matrices use 32 lanes for each row (`dn_gemv_q4_k_t32_b1` to `b8`; the core uses 16). This changes the rounding: the identity
  hash is now `c46f6e91`.

| Decode, GPU time per token (ms) | Before | One launch | And Q4_K with 32 lanes |
|---|---|---|---|
| Depth 128 | 19.54 | 19.32 | 19.10 |
| Depth 4096 | 19.84 | 19.57 | 19.40 (-2.3 %) |

Checks: KL against llama.cpp 0.00042 (decode), 0.00039 (batch of 16 tokens), top-1 100 %; exact mode equal to the plain decode in 15 of 15
texts; graph = eager. With DFlash2, the 12 prompts of 11.20 give 130.1 tok/s (31.1 ms per round; 11.20: 31.8 ms and 132.2 tok/s, because
the texts are different).

#### 11.22 Fast prefill products for IQ2_S and Q5_K (done)

`kernels/lib/gemm.h` now has the fast weight preparation (`FDQ`, `FDS`) for these two types too, so they use the same pipelined products as
the other six. The results are bit-exact equal (identity hash `c46f6e91`, no change). The IQ2_S grid is in LDS as 4-bit codes (4 KB): with
the byte grid (8 KB), fewer workgroups fit in LDS (6.66 ms, not 6.31 ms). `mm16.hip` uses the same code; its copy is removed.

| 1024 tokens | Before | After |
|---|---|---|
| IQ2_S gate and up of one layer (ms) | 6.97 | 6.31 |
| Q5_K products, mean (ms) | 0.90 | 0.71 |
| Warm prefill, 4096 tokens (tok/s, 3 alternating rounds) | 1486 | 1496 (+0.7 %) |
| Warm prefill, 32768 tokens (tok/s) | 1378 | 1390 (+0.9 %) |

#### 11.23 Prefill products with tiles of 256 rows (done)

Probes of the products (`gemm_*_m128_fd_x*`): without the loads from memory they take 2 to 6 % less time, and without the WMMAs 23 to
30 % less. Thus the limit is the preparation of the weights and the LDS traffic, not the memory.

The plain products now use the tile of 256 rows (`gemm_*_m256_fd_pl1`, already in the library): each weight is prepared one time for
256 tokens, not 128. Alone, only IQ3_XXS is faster (-10 %). But the GPU is at its power limit (290 W), and less work gives a higher
clock in all the kernels: with all the types the gain is larger (+1.8 %) than with IQ3_XXS only (+0.3 %). The results are bit-exact
(identity hash `c46f6e91`).

| Warm prefill, 3 alternating rounds (tok/s) | 128 rows | 256 rows |
|---|---|---|
| 4096 tokens | 1492 | 1520 (+1.9 %) |
| 32768 tokens | 1386 | 1411 (+1.8 %) |

#### 11.24 The FFN gate and up products with tiles of 256 rows (done)

The gate and up product (SwiGLU in the epilogue) was 47 % of the prefill time at 4k and still used the tile of 128 rows. It now uses
the 256-row tile of 11.23 (`gemm_*_m256_sw_fd_pl1`). A wave has 16 gate rows, 16 up rows, 16 gate rows and 16 up rows. The results are
bit-exact (identity hash `c46f6e91`), and all the 2517 earlier kernels have the same code.

| Warm prefill (tok/s) | 128 rows | 256 rows |
|---|---|---|
| 4096 tokens, 3 alternating rounds | 1520 | 1588 (+4.5 %) |
| 32768 tokens (first prefill), 1 round | 1442 | 1487 (+3.1 %) |

#### 11.25 Prefill attention: V stores on different LDS banks (done)

Probes of `dn_mattn_pre_d128_g16` (kernel time at a depth of 16k to 32k; the outputs of the probes are wrong):

| Removed part | Remaining time |
|---|---|
| Exponentials, or the mask | 100 % |
| Most WMMAs | 94 % |
| Loads from VRAM and stores to LDS | 75 % |
| Loads from LDS | 69 % |
| The two groups of loads | 49 % |

Thus the limit is the data transfer, not the products. One defect: 16 of the 32 lanes stored V in the same LDS bank at the same time (dims
0, 8, 16 ...: 8 rows of 36 words are a multiple of 32 banks). Each group of 8 rows now has 16 bytes more. The address arithmetic must also
stay below 240 VGPRs: with 243, only 5 waves (not 6) fit in a SIMD, and more than half of the gain is lost.

| Prefill attention, 1024 tokens (ms) | Before | After |
|---|---|---|
| Depth 2k to 4k | 35.0 | 29.0 (-17 %) |
| Depth 16k to 32k | 108.8 | 89.8 (-17 %) |
| Depth 124k to 128k | 484 | 397 (-18 %) |

A prompt of 131072 tokens: 1138 tok/s before 11.24, 1240 tok/s now (+9 %). The results are bit-exact (identity hash `c46f6e91`).

These ideas for the prefill attention gave no gain, tested with real text:

- 1, 3, 4 or 6 splits (2 in use): at most +0.1 % in total.
- No V products for a block of keys when all its weights are 0 in f16, also with the newest block first: the 16 heads of a wave
  almost never all ignore a block.
- Two waves that share two tokens (half of the LDS loads): 20 to 25 % slower, because fewer workgroups run at the same time.
- All the tokens of a chunk on the same part of the keys at the same time (another launch order): no change in total up to 128k. With 8
  splits the attention is 4.5 % faster at 124k, but it needs 100 MB more VRAM. If all the keys came from the cache, the gain would be 14 %.
- The same bank change in the decode attention: no gain.

#### 11.26 Prefill chunks of 2048 tokens, one launch for the norms and the residual add (done)

- The default of the server is now `-ub 2048`. The products of a chunk have more workgroups, so fewer CUs are idle at the end of a launch.
  3072 tokens are slower than 2048. Cost: larger KV rings and buffers.
  When `--budget-mb` has no room for the larger rings and all the snapshots, the default is 1024 (`-c 524288` with DFlash2): with one
  snapshot, the server read a prompt of 131072 tokens again for each request.
- `dn_mnext_6656` calculates the post norm, the residual add and the next norm in one pass over the rows (bit-exact, before: 3 launches).

| Warm prefill (tok/s) | 6144 tokens | 24576 tokens |
|---|---|---|
| Chunks of 1024 / 2048 / 3072 tokens (2 rounds) | 1588 / 1618 / 1607 | 1513 / 1539 / 1531 |
| 3 launches / 1 launch (chunks of 1024, 3 rounds) | 1592 / 1607 (+0.95 %) | — |

This idea gave no gain: K steps of 32 weights (not 64) in the products of `gemm.h`. More waves fit in a SIMD, but the prefill is 2 to 3 % slower.

#### 11.27 A tree of drafts for DFlash2, 96 workgroups for the decode attention (done)

At the first wrong draft, the second candidate of the drafter is the right token in 40 % of the cases, and the third in 14 % (4788 positions of
12 texts). A verify batch of 16 tokens takes only 16 % more time than one of 4. Thus a batch now has a tree: the first chain, and at uncertain
places the second and third candidates with the chains after them (`Tree` in `spec.rs`). The parts with the largest probability to be
accepted come first, as many as give the most expected tokens per ms.

- `dn_mattn_tree_d128_g16`: each row sees the keys before the tree and its ancestors only (a bit mask). Row z is stored at position
  pos + z of the KV cache. After an accepted branch, `dn_sp_kv_move` moves its rows to their places.
- The tree is only for one sequence in the fast mode. `XTX_DENSE_TREE=off` stops it. The exact mode does not change.
- The number of accepted drafts per draft is lower than before, because more drafts go into a batch.

| Tokens per second | Chain | Tree |
|---|---|---|
| Server, 12 greedy prompts of up to 512 tokens (also drafts from the text), 2 rounds | 128.2, 128.7 | 139.0, 139.0 (+8 %) |
| `generate`, 12 other prompts of 400 tokens, DFlash2 only | 113.5 (3.51 tokens per round) | 125.0 (4.37 tokens per round) |

With real text as the prompt (`tools/llama_depth.py`, 14 requests of 128 tokens at each depth), the tree gives 106.3 tok/s and the chain 89.4 at 4k
(faster in 11 of 14), and 126.8 and 123.8 at 32k (faster in 6 of 14).

The splits of the attention are now 48 for a decode step and a verify batch of up to 8 tokens, and 24 for 9 to 16 tokens: always 96
workgroups, one for each CU. At 128k tokens, one step takes 21.6 ms (before 22.0) and a batch of 8 tokens 31.5 ms (before 32.7).

Checks: identity hash `c46f6e91` (no change); KL against llama.cpp 0.00042 (decode) and 0.00039 (batch of 16 tokens); exact mode equal to the
plain decode in 15 of 15 texts; the fast mode gives the same text again in 15 of 15; tool check PASS; the tree attention and the KV move
against the CPU (`gpu_dense_muse_attn_tree`).

These ideas gave no gain in a simulation with the recorded drafts: the verify times of the real depth in the choice of the number of drafts
(at most +0.3 %), and a smaller vocabulary for the drafter (2 to 10 % slower).

#### 11.28 KV cache in q8_0 for the global layers (done)

Only the 13 global layers keep all tokens, so only their cache is in 8 bits (`kvq8.rs`, `kvq8.hip`, `vq8.h`). A row of V or K has 128 int8 and
4 f16 scales: 136 bytes, and 256 in f16. A Walsh-Hadamard rotation H_128 before the rounding spreads large values over the row. For V, the
attention output gets the same rotation again. For K, the queries get the rotation, so the products with K do not change.

The kernels are new names. The code of all kernels that existed before is the same (`kernel_resources.py check --code`).

Quality on 64 positions (KL divergence, lower is better):

| Reference | f16 | V q8_0 | K and V q8_0 |
| --- | ---: | ---: | ---: |
| llama.cpp f16, 512 tokens, decode | 0.00042 | 0.00045 | 0.00055 |
| llama.cpp f16, 512 tokens, prefill | not measured | 0.00038 | 0.00042 |
| xtx f16, 32k tokens | - | 0.00017 | 0.00041 |

The most probable token is the same in 98 to 100 % of the positions.

Speed in tokens per second:

| Measurement | f16 | V q8_0 | K and V q8_0 |
| --- | ---: | ---: | ---: |
| Decode at 4k | 51.3 | 50.9 | 50.7 |
| Decode at 32k | 50.2 | 49.8 | 49.9 |
| Decode at 128k | 46.3 | 47.0 | 47.4 |
| Decode at 480k | 36.4 | 39.3 | not measured |
| Decode at 960k | no memory | 32.0 | 33.5 |
| DFlash2 at 960k | no memory | no memory | 75 (48 to 159) |

In a text of 962391 tokens, the model found 3 of 3 sentences with V q8_0 and with K and V q8_0. The text takes 33 minutes to read, and the next
message starts after 0.5 s.
For different questions about one text, see "Different questions about one long text".

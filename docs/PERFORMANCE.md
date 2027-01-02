# Performance

This file has the common benchmark protocol of the README table and the measured limits of the GPU. The results and the
flags of each model are in its model file (`docs/models/<model>.md`).

## README Table

The README tables compare `xtx` with the reference llama.cpp build (commit `63cce87`, 2026-12-22) on the same GPU.

### Protocol

- Both engines run as HTTP servers (`xtx serve` and `llama-server`). One server runs at a time. The models run one after the other.
- `tools/llama_depth.py` sends the same requests to both servers. For each depth D, one request fills the prompt cache with D tokens. Then 1 warm-up request and 3 measured requests follow (10 for the decode of Muse with drafts, because its speed depends on the text). Each request is the cached D-token prefix, a new 2048-token chunk and 128 greedy tokens.
- Prefill speed is the speed of the new chunk (server timings). Decode speed is (generated tokens - 1) / generation time. The table shows the median of the measured requests.
- The token ids are real text. `xtx tokenize --add-bos` makes them once per model. Both engines get the same id list.
- Per depth, the engines alternate: `xtx` plain, llama.cpp plain, `xtx` with drafts, llama.cpp with drafts.
- `LONG=1` measures the long contexts: 240k tokens for Qwen4, and 128k, 256k and 480k tokens for Muse (approximately 2 hours).
- VRAM is the peak of the device memory counter during the run, minus the value before the server starts.
- `tools/readme_bench.sh` runs the measurement (GPU). `tools/readme_table.py DIR... --update README.md` writes the measured rows into the README tables (no GPU). The other rows do not change.

### Common Flags

| Item | `xtx serve` | `llama-server` |
| --- | --- | --- |
| All runs | `-np 1`, `--cache-ram 1024` | `-np 1 -ngl 99 -fa on -t 4 -lm dio --cache-ram 1024 --jinja` |
| KV cache | the default of the model | the same types as `xtx` |
| Plain decode | `--spec-type none` | `--spec-type none` |
| `-ub` | the default of the model | the best of 512, 1024 and 2048 for the prefill speed at depth 4096 (a short check before the run); `-b` = max(ub, 2048) |

- `-lm dio` (direct I/O) and a small `--cache-ram` keep the model file out of the host RAM of the test machine (15 GB).
- The flags of each model are in its model file.

## Hardware Limits

Measured hardware limits on `gfx1100`:
- DRAM read ceiling: 917 GB/s
- FP16 WMMA peak: 115–122 TFLOP/s
- `hipGraph` launch cost: 2.7–3.8 µs

## Several long conversations <!-- @model qwen4 begin -->

Tool: `tools/parallel_chats.py URL N KTOK TEXT_FILE...`, first `3 125`, then `2 190` on the same server, 256 tokens per answer, greedy.
Values: xtx mean of 2 server runs (2027-01-02), llama.cpp 1 run (2027-01-01). First token = mean over the conversations and the 2 follow-up turns.

- xtx: `-c 262144 -np 3 --kv-pool-tokens 409600 -ctk q8_0 -ctv q8_0 --prefill-chunk 512 -ub 2048 -b 2048 --snapshots 10 --cache-ram 5120
  --spec-type draft-mtp --spec-draft-n-max 3 --mtp-adaptive on --budget-mb 23800`, with `--mmproj`. Largest VRAM use of the card: 23,715 MiB.
- llama.cpp: `-c 376832 --kv-unified -np 3 -ctk q8_0 -ctv q8_0 -ub 512 -b 2048 --cache-ram 5120 -ngl 99 -fa on -t 4 -lm dio` with the same
  draft flags, without `--mmproj`. With `-c 409600` it stops with "out of memory". Largest VRAM use: 24,543 MiB.
- With `-ctk f16 --kv-pool-tokens 294912`, xtx has 26 and 17 tok/s: the conversations do not fit, and the server reads them again.
- More conversations than the pool holds: 4 of 120k tokens, one request at a time, have 44 tok/s in xtx. Three conversations continue
  from the pool or from the host RAM (first token 0.4 to 0.6 s). The fourth does not fit in the 5 GB of `--cache-ram`: the server
  reads it again (18 s).
- A request copies an idle conversation to the host RAM only when the new pages (its prompt and 16,384 tokens for answers) push that
  conversation out of the pool.
<!-- @model qwen4 end -->

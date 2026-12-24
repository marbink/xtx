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

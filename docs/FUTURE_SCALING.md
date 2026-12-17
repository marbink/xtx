# Future Scaling and Capacity Notes

Technical reference for sizing `xtx` on a single 24 GB AMD Radeon RX 7900 XTX (`gfx1100`) running **Qwen4-35B-A3B** (`UD-IQ3_XXS`), covering context limits, paged KV pool sizing, `512k` requirements, storage tiers, host bus and memory generations, and concurrency tuning.

---

## 1. Context (`-c`) vs Shared KV Pool (`--kv-pool-tokens`) on 24 GB VRAM

`xtx` separates per-sequence context limits from shared VRAM KV capacity:

- **`-c` (`--ctx`) — Single-sequence cap**: sets the maximum length (prompt + generation) allowed for one request before returning `exceed_context_size_error`. In paged mode (`-np >= 2`), raising `-c` from `131072` to `262144` does not pre-allocate full KV caches per slot; it adds only **`~45 MB`** of fixed per-model scratch (`scores`, `mask_b` in `PX::sizes`, sampler history ring, and `VBufs` in `src/q4model.rs`).
- **`--kv-pool-tokens` — Shared paged KV pool**: sets the total pool of 64-token physical pages shared across all active slots and live prefix-cache pages in VRAM (`-ctk f16 -ctv q8_0` hybrid format + QSA indexer cache = **`17.5 KB/tok`**, or **`280.5 MB` per `16,384` tokens**).

### Fixed Footprint and `--budget-mb` Interaction

With all 40 Qwen4 layers resident + MTP (`-np 3`), `-ctk f16 -ctv q8_0`, `--ub 2048`:

- Weights + fixed runtime + GDN states + prefill buffers (`-c 131072..262144`): **`~18.2 GB`** (`+~175 MB` per extra slot).
- Each device snapshot (`--snapshots N`): **`~76.7 MB`** (`~75.6 MB` state + tail KV page).
- **Important (`src/server4.rs`)**: at startup, `xtx` clamps `--snapshots` if `nsnap * snap_total_bytes > (--budget-mb - plan_mb)`. Raising `--kv-pool-tokens` without raising `--budget-mb` will silently reduce the effective snapshot count.

### Verified Pool Profiles on 24 GB VRAM (`24,560 MB` total, ~`300 MB` other GPU processes)

| Profile | `-c` | `--kv-pool-tokens` | `--snapshots` | `--budget-mb` | Est. GPU VRAM | Est. Free VRAM | Notes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Conservative | `262144` (`256k`) | `262144` (`256k`) | `10` | `23500` | `~23,139 MB` | `~1,421 MB` | Single agent up to `256k`; safe margin for other GPU tasks |
| **Recommended** | **`262144` (`256k`)** | **`294912` (`288k`)** | **`10`** | **`23800`** | **`~23,700 MB`** | **`~860 MB`** | **Single agent up to `256k`; holds 3 x `96k` or 4 x `72k` agents concurrently** |
| Extreme | `262144` (`256k`) | `311296` (`304k`) | `8` | `24000` | `~23,828 MB` | `~732 MB` | Tight startup margin; avoid if other GPU processes run |
| Unsafe | `262144` (`256k`) | `327680` (`320k`) | `8` | `24200` | `~24,108 MB` | `< 500 MB` | Risk of OOM on ROCm allocations or desktop activity |

**Operational note**: current parity and benchmark gates in `README.md` are validated up to `-c 131072`. Before running heavy sustained workloads at `200k–256k`, run a quick sanity and parity check above `131k`.

---

## 2. Path to `512k` (`524,288` Tokens) on 24 GB VRAM

Today, `xtx` rejects any `-c > 262144` at startup (`src/q4model.rs`). Supporting `512k` requires solving three distinct constraints:

1. **Physical 24 GB VRAM Wall (Primary Constraint)**:
   - At `17.5 KB/tok` (`-ctk f16 -ctv q8_0`), `512k` of KV + indexer cache alone requires **`8.75 GB`**. Combined with `~18.2 GB` fixed model/state/buffers, total VRAM reaches **`~27 GB`**, which exceeds `24.56 GB`.
   - **Option A (`-ctk q8_0 -ctv q8_0` + `-np 1`)**: drops `512k` KV + indexer to **`~5.85 GB`** and single-slot overhead fits inside **`~23.3 GB`** (`-np 1` only). Trades K quantization precision (`KL 0.0102` vs `0.0116`, see `README.md`) and gives up multi-slot batching.
   - **Option B (QSA Sparse Host-RAM KV Offload, full `-ctk f16 -ctv q8_0`)**: keeps the compact indexer cache in VRAM (`~369 MB` at `512k`) plus a ~`200k`-token hot KV window in VRAM, while offloading cold KV pages to host RAM. Because QSA decode selects only the top-`2048` tokens per step (`~35 MB` per layer slice across attention layers), PCIe fetches only missed selected pages per step. Requires a substantial paging rewrite, PCIe 4.0, and >= 32 GB free host RAM.
2. **QSA Top-k Kernel Limit (`kernels/q4.hip`, `src/q4model.rs`)**:
   - `q4_idx_select` (`kernels/q4.hip`) holds at most `R <= 64` pools per thread over `1024` threads (`65,536` pools × 4 tokens = **`262,144`** tokens, checked in `src/q4model.rs`).
   - Supporting `512k` needs `R <= 128` via a 2-pass loop (to avoid VGPR spill) and adds **`~+130 MB`** of prefill scratch (`scores` and `mask_b` in `PX::sizes`).
3. **RoPE / YaRN Scaling (`src/qwen4.rs`)**:
   - `src/qwen4.rs` reads `rope.freq_base` without YaRN scaling. Pushing past the model's `n_ctx_train` (`262144`) requires implementing `2x` YaRN scaling matching `llama.cpp` to prevent quality degradation beyond `256k`.

---

## 3. SSD Streaming & Storage Tiers

### A. SSD as a 3rd KV Prompt Cache Tier (`VRAM -> Host RAM -> SSD`)

Sequential save/restore of idle multi-agent conversations scales directly with sequential disk read throughput vs recomputing prefill on GPU.
For Qwen4 (`17.5 KB/tok` + `75.6 MB` state): **80k tokens ≈ `1.44 GB`** (GPU re-prefill takes **`11–24 s`** depending on solo vs concurrent load).

| Tier / Interface | Real Seq. Bandwidth | Restore 80k (`1.44 GB`) | Equiv. Prefill Rate | Assessment |
| --- | --- | --- | --- | --- |
| Host RAM (`--cache-ram`) | `~6–25 GB/s` (PCIe 3.0–4.0 H2D) | **`~0.07–0.26 s`** | `300k–1.1M tok/s` | Active in `xtx`; fastest zero-wear option |
| SATA 3 SSD (6 Gbps) | `~500–550 MB/s` | **`~2.8–3.0 s`** | `~27k tok/s` (**4–8×** GPU PP) | Useful for large cold sessions; saturates under parallel writes |
| M.2 PCIe 3.0 ×1 | `~800–850 MB/s` | **`~1.8–1.9 s`** | `~43k tok/s` (**6–13×** GPU PP) | Workable cold overflow |
| M.2 NVMe Gen4 ×4 | `~5.5–6.5 GB/s` | **`~0.28–0.35 s`** | `~250k tok/s` (**35–70×** GPU PP) | **Sweet spot**; nearly matches host-RAM restore latency |
| M.2 NVMe Gen5 ×4 | `~11–13 GB/s` | **`~0.18–0.22 s`** | `~400k tok/s` | Diminishing return over Gen4 ×4 (bottlenecked by GPU PCIe H2D) |

**TBW wear warning**: spilling `1.5 GB` per turn across active agents can write `50–150 GB/hr`. Only demote **host-RAM LRU evictions** (long-idle sessions or cross-restart persistence) to SSD, not active per-turn ping-pong. Keep total active working sets inside `VRAM pool + --cache-ram` whenever possible.

### B. Weight Streaming from SSD (Not Viable for Interactive Decode)

Qwen4 active weights per generated token are ~`1.4–1.5 GB`. Compared to `~850–960 GB/s` on GDDR6 (`193–330 tok/s`):

- SATA 3 (`550 MB/s`): `~0.35 tok/s`
- PCIe 3.0 ×1 (`850 MB/s`): `~0.55 tok/s`
- NVMe Gen4 ×4 (`6.5 GB/s`): `~3.5–4.5 tok/s`
- NVMe Gen5 ×4 (`13 GB/s`): `~7–8.5 tok/s`

Interactive weight streaming from SSD is ~`40×` too slow even on Gen5 ×4. Keep all 40 layers + MTP resident in VRAM.

### C. PLE Table (`10.7 GiB` Shard 2) Cold-Cache Impact

`xtx` reads 16 random `72 B` rows per token via `preadv2` (`XTX_Q4_PLE_PIPE=1`). When host RAM page cache holds the table, penalty is `0%`. If RAM starves and PLE hits storage random IOPS (critical during `ub=2048` prefill chunks = `32,768` random reads):

- **SATA 3** (`40–80k IOPS`): adds `~400–800 ms/chunk`, dropping PP to `~2,000 tok/s`.
- **NVMe Gen4 ×4** (`500k–1M IOPS`, quality TLC): adds `~35–65 ms/chunk`, mostly hidden behind GPU compute via `XTX_Q4_PLE_PIPE=1`, and `~1–2%` on decode.
- **>= 32 GB free host RAM (DDR4/DDR5)**: entire `10.7 GiB` PLE table stays permanently resident in Linux page cache (`0%` disk I/O).

---

## 4. Host Platform Generation Matrix

*Note: RX 7900 XTX supports up to PCIe 4.0 ×16 (`~22–26 GB/s` host-device DMA).*

| Metric / Workload | **Gen A1**: PCIe 3.0×16 · 16 GB DDR3 (~8 GB free) · SATA 3 | **Gen A2**: PCIe 3.0×8 · 16 GB DDR3 (~8 GB free) · SATA 3 | **Gen B1**: PCIe 4.0/5.0×16 · 16 GB DDR5 (~0 GB free) · NVMe Gen4×4 | **Gen B2**: PCIe 4.0/5.0×16 · **>= 32 GB free DDR5** · NVMe Gen4×4 |
| --- | --- | --- | --- | --- |
| **Pure VRAM PP / TG** (within `288k` pool) | `~7.2–7.9k` PP · `193–330` TG | **Identical (`-0% / -0.2%`)** | `+2–5%` (CPU IPC / BPE tokenizer) | `+2–5%` (zero host swap jitter) |
| **Model load** (`16.5 GB`) | `~60–65 s` (SATA 3 bound) | `~60–65 s` *(or `~10–15 s` with M.2 3.0×4)* | `~4–8 s` (`--cache-ram 0`) | `~8–13 s` (load + pin 16 GB RAM) |
| **PLE (`10.7 GiB`)** | Warm in RAM (`0%`); cold miss slow on SATA 3 | Same as Gen A1 (`2.36 MB/chunk` H2D on `3.0×8` is `0.4 ms`, hidden) | Mostly hits NVMe Gen4×4 (`~1–2%` TG on TLC NVMe) | **100% in DDR5 page cache** (`0%` penalty) |
| **Total KV Capacity (no SSD tier)** | `288k` VRAM + `5 GB` RAM (`~280k`) = **`~570k` tokens** | **`~570k` tokens** | `288k` VRAM only (`--cache-ram 0`) | `288k` VRAM + `16 GB` RAM (`~900k`) = **`~1.18M` tokens** |
| **80k (`1.44 GB`) Host Restore** | `~0.18 s` (DDR3) | `~0.25–0.28 s` (DDR3) | `11–24 s` miss without SSD KV tier (`~0.3 s` with Gen4×4 tier) | **`~0.06–0.08 s`** (DDR5, zero SSD wear) |
| **Host RAM Starvation Risk** | Low (`~6.5 GB` left) | Low (`~6.5 GB` left) | High if `< 1.5 GB` free for `xtx` + ROCm | None |

### Takeaways
1. **PCIe 3.0 ×8 loses `< 0.2%`** during resident VRAM inference; it only adds `~70–100 ms` to an 80k host-RAM restore (`~0.26 s` vs `~0.18 s`, still `40–90×` faster than GPU re-prefill).
2. **16 GB DDR5 with ~0 GB free** prevents using `--cache-ram` and risks host swap stalls unless an SSD KV tier (`O_DIRECT` + small pinned staging) is built *and* at least `1.5–2 GB` RAM stays reserved for the engine.
3. **PCIe 4.0/5.0 with >= 32 GB free DDR5** eliminates every compromise: `~10 s` cold boot, `100%` RAM-resident PLE, `--cache-ram 16384` (`~1.18M` total cached tokens), `~65 ms` 80k restores, and zero SSD KV wear or code changes required. *(On 16 GB host-RAM systems with ~8 GB free, keep `--cache-ram` around `5120 MB` so enough OS page cache remains for the `10.7 GiB` PLE shard.)*

---

## 5. Multi-Agent Runtime Tuning Notes

- **`XTX_Q4_DEC_PER_CHUNK` (default `4`, clamped `1..=32` in `src/server4.rs`)**:
  - Controls decode/verify rounds scheduled after each `--prefill-chunk 512` while **another** slot is decoding (`any_dec == true`). Zero effect in single-user (`solo_slot0`) or when no slot is decoding.
  - Trade-off under `512`-token prefill overlap (~`110 ms` chunk + ~`11 ms` per decode round at ~`2.3 tok/round`):
    - `1`: `~19 tok/s` decode, `~4,200 tok/s` concurrent prefill
    - `4` (default): `~60 tok/s` decode (`~39 ms/round`), `~3,300 tok/s` concurrent prefill
    - `8`: `~90–100 tok/s` decode, `~2,500–2,600 tok/s` concurrent prefill (`~25–35%` slower concurrent prefill / higher TTFT)
  - Prefer keeping `4` once snapshot spill + larger VRAM pool reduce cache-miss prefills; test `6` or `8` via compose env var (no recompile) only if interactive decode streaming during long concurrent prefills matters more than TTFT.
- **Snapshot Pool Policy (`src/server4.rs`)**:
  - Keep `End` slots protected from cross-conversation dominance (a prefix check only dominates its own conversation, never shorter unrelated conversations), replace superseded `End` turns of the same conversation in place, cap anchors to reserve `End` capacity, and spill non-dominated `End` snapshots to host RAM on eviction or KV pressure.
- **Concurrency `-np 3` vs `-np 4`**:
  - With `294912` pool tokens, `-np 3` is verified and avoids extra KV starvation; `-np 4` (`+~175 MB` VRAM, `BatchSpec` schedules `1` MTP draft/slot inside `BMAX = 8`) is an easy follow-up if queuing appears across 4 simultaneous `<= 64k` agents.

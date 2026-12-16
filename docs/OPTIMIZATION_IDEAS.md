# Optimization Roadmap and Evaluation Log for `xtx` (`Qwen4-35B-A3B` on `gfx1100`)

This document tracks evaluated optimizations (approved and rejected) and remaining candidates for **Qwen4-35B-A3B** (`UD-IQ3_XXS`) on one AMD Radeon RX 7900 XTX (`gfx1100`, 24.56 GB VRAM, 917 GB/s measured DRAM bandwidth, 122.8 TFLOP/s FP16 WMMA peak).

## 1. Current Baseline and Revised Physical Limits

Current measured state (`main` `c401980`, `-ctk f16 -ctv q8_0`, `--ple on`, `--ub 2048`):

| Metric | Current (`--ple on`) | Pure GPU (`--ple off`) | Revised Realistic Ceiling |
| --- | ---: | ---: | ---: |
| Prefill 4k | **7985 tok/s** *(up to 8006)* | 8208–8327 tok/s | ~8500–9000 tok/s |
| Prefill 32k | **7509 tok/s** | 7660–7803 tok/s | ~8200–8800 tok/s |
| Prefill 96k | **7200–7293 tok/s** | 7400–7531 tok/s | ~7800–8500 tok/s |
| Plain Decode TG (short / 96k) | **193.1 / 164.2 tok/s** | ~195 / 181 tok/s | ~215–225 tok/s (DRAM ceiling) |
| Speculative MTP2 TG (short / 96k) | **329.3 / 274.1 tok/s** (`7.21` / `8.24 ms/round`) | — | Depends on acceptance + DRAM floor |
| Multi-turn live coding (`xtx serve`) | **408.0 tok/s** Pass 1 / **560+ tok/s** Pass 2 | — | — |

### Current 32k Prefill Kernel Breakdown (`prof-summary` on `main`, `ub 2048`, `263.2 ms/chunk`)

| Kernel Group | Share | Time / 2048 tok | Key Finding |
| --- | ---: | ---: | --- |
| `q4b_fdxs_sel1_fused_hq` (QSA sparse attention) | **15.1%** | 39.7 ms | Now the #1 single kernel; reloads shared KV pools per token |
| `gemm_q6_k_m128_fd_pl1_h` (`gdn_qkvz`) | **13.3%** | 35.1 ms | Already at **88.1 TFLOP/s** (72% of hardware peak) |
| `gemm_q8_0` (`m128` + `m64` + `_h`) | **20.2%** | 53.3 ms | Dense HC/attn/SSM projections, WMMA/LDS-limited |
| `mp_raw_iq3_xxs` (`m128_sw` + `m64_sw`) | **11.3%** | 29.7 ms | 2-bucket persistent LPT MoE (~56 TFLOP/s) |
| `gdn_scan_wy` (2-stage WY GDN) | **4.9%** | 13.0 ms | 2 WGs/WGP, zero extra VRAM |
| `mp_raw_iq3_s` / `iq4_xs` / `q4_k` | **~11%** | ~29 ms | Persistent LPT MoE down + remaining gate/up |
| `q4b_hc_pre4w_rh_h` + `q4b_mix4_rh_h` | **5.8%** | 15.1 ms | `mix4_rh_h` alone is only **2.5%** (`6.5 ms`) after `HC_F16` + `F16EPI` |
| `gemmw_bf16` (router, `idx_proj`, `ple_kv`) | **2.4%** | 6.4 ms | BF16 WMMA |

Why the revised prefill ceiling is **~8500–9000 tok/s** (down from the earlier 10500–12000 tok/s estimate):
- Cutting dequantization VALU instructions by 2×–7× across all 5 quantized types (**P7A**) gave **0.0% speedup**, and coalesced SoA repacking (**P7 / `117dbdd`**) lost **-0.3% to -1.5%**.
- Dense `Q6_K` and `Q8_0` GEMMs are already saturated on `gfx1100` WMMA + LDS issue rate (~88 TFLOP/s).
- Increasing `--ub` to 4096 (**P1**) gave **0.0%** at `32k` and **-3.1%** at `4k` because 2-bucket LPT persistent MoE already minimizes tile padding while larger activations overflow the 96 MB Infinity Cache.

## 2. Evaluated Optimizations — Approved and Shipped

| ID | Optimization | Measured Impact (Alternating GPU A/B) | Status | Commit |
| --- | --- | --- | --- | --- |
| **P2** | Parallel + within-chunk deduplicated + offset-sorted work-stealing prefill PLE gather + Layer-0 overlap + pinned async H2D (`XTX_Q4_PLE_PF=1`) | **+6.3%** `4k` warm PP (`7514 → 7985 tok/s`, peak `8006`), **+0.5–0.7%** `32k`, **+1.25%** `96k` warm / **+7.2%** `96k` cold, 100% bit-exact, 0 MB VRAM | **APPROVED** | `c401980` |
| **Exp 7** | Streamed per-draft `hipGraph` + async PLE gather overlap with Part D (`XTX_Q4_PLE_PIPE=1`) | **+3.1%** cold PLE `MTP2` (`263.7 → 271.7 tok/s`), **+0.8%** `MTP3`, `<0.06%` warm overhead, 100% bit-exact | **APPROVED** | `f3f9589` |
| **Exp 6B** | Two-stage parallel WY GDN prefill scan (`gdn_wy_prep` + `gdn_scan_wy`, `XTX_Q4_GDN_WY=1`) | **+0.5–0.7%** PP across `4k/32k/96k`, better f32 accuracy (`cos=0.99844`), 0 MB VRAM | **APPROVED** | `cb7e2b7` |
| **Exp 5B** | Pool-contiguous 4-key K/V layout + `[pool][8][4]` V-scales (`kv_regions` 176 → 22 DMA) | **+1.3%** `96k` PP (`+96 tok/s`), **+0.5%** `32k` PP / `96k` TG, 100% bit-exact | **APPROVED** | `44ca941` |
| **Exp 5A** | Wave-local `expf` + double-buffered LDS `psh` in `fdxs_sel1_fused` and `fdx` | **+1.5%** `96k` PP (`+110 tok/s`), **+0.9%** `32k` PP & Plain TG, `IDENTICAL` | **APPROVED** | `719ab82` |
| **Exp 4** | Single trailing prompt token via `Decoder::step` + `ingest_last_tok(1)` (`XTX_Q4_LAST_DEC=1`) + `Decoder::warmup` | **-15% to -34% TTFT** on multi-turn turns, 0 MB VRAM | **APPROVED** | `9a63159` |
| **Exp 3** | SuffixDecoding `BMAX=8` (`D=7` on match >= 8 tokens, `XTX_Q4_SUFFIX_MINEXT=8`) | **+2.8%** Pass 1 multi-turn (`+9.9%` Turn 3), **+8.3%** Pass 2 warm (`519 → 562 tok/s`), 100% bit-exact | **APPROVED** | `e79d15d` |
| **Exp 1** | `T_Q8_0` `2×ld128`, skip dead GDN `outf`/`ple_dbg`, persistent `vscore_b1`, shuffle `blk_excl_scan`, drop dead QSA scratch | **-22 MB** VRAM, minor PP/TG wins | **APPROVED** | `fbbf2ff` |

## 3. Evaluated Optimizations — Rejected (Do Not Repeat)

| ID | Optimization | Measured Result | Root Cause |
| --- | --- | --- | --- |
| **P7** | Packed-f16 VALU dequant (`v_pk_mul_f16`/`v_pk_fma_f16` on all 5 types) & load-time SoA `32×QK` weight repack (`117dbdd`) | **+0.0%** PP (`4k/32k/96k`) for packed-f16 VALU; **-0.3% to -1.5%** PP and **-7.9%** TG for SoA repack | `gemm_pl_impl` is WMMA/LDS-bound (~88 TFLOP/s), not VALU- or weight-coalescing-bound. Expanding `IQ3_XXS`/`IQ3_S` codebooks to LUT-free 4-bit needs +3.8 GiB VRAM (OOM on 24 GB). |
| **D2** | Tree-based speculative decoding (top-2 branch at draft step 1) | Empirical 436-round oracle: **-3.1% to -8.0%** unconditional Tree-4; **+0.44%** mean theoretical ceiling for margin-gated Tree-4 (`mar < 1.0`) before host sync overhead | MTP step-1 accuracy is already 64–86% (`p2` only 4–14%); verifying an extra tree branch across 30 GDN layers + 10 QSA layers + KV compaction costs ~`+0.75 ms/round` (+10.4%). |
| **P1** | Increase prefill micro-batch to `--ub 4096` | **-3.1%** `4k` PP (`8208 → 7957`), **0.0%** `32k`, **-3.8%** cold `32k` (`--ple on`), **+0.5%** `96k`, **+496 MB** VRAM | 2-bucket `BM=128/64` LPT persistent MoE already handles `ub=2048`; `ub=4096` breaks `QSA_SHORT_MAX=2050` on chunk 0 and overflows the 96 MB Infinity Cache. |
| **P3** | `XTX_Q4_GEMM_BM256=1` on dense GEMMs | **+0.0%** at `32k` (`7655.1` vs `7652`) | Dense GEMMs already saturate WMMA at `BM=128`. |
| **D1** | Narrower draft vocabulary (`--draft-vocab 24576` / `16384`) | `24576`: **-1.1% / -2.3%** short MTP2/3, **-3.4% / -7.4%** `32k`; `16384`: **-2.1% / -4.4%** short, **-2.5% / -8.2%** `32k` | Saving 14–28 MB on the draft head saves only ~0.015–0.03 ms/step while hurting acceptance by 3–7%. `32768` is optimal. |
| **P2-m2** | Lead-512 mini-chunk split on chunk 0 (`XTX_Q4_PLE_PF=2`) | **-6.0%** `4k` warm PP (`7913 → 7427`) | Splitting chunk 0 hurts GEMM/QSA batch efficiency more than cold PLE savings; parallel Layer-0 overlap (`mode 1`) already hides 100% of warm gather. |
| **Earlier** | `TRIM_GEMM` (`hc260`/`router257`), `MIX_SPLIT`, `Q8I8`, `GEMM_DB`, `MEGA`, `FDXFUSE=2`, `Q6K_PK`, `MOE_SPLIT=80`, `WOUT_CACHED=1`, `Q8_CFG=1/2`, `GDNPF=0`/`ATTPF=0`, `DHead Q4_K`, `-ctk q8_0` | All slower or lower precision | Documented in earlier A/B logs. |

## 4. Remaining Candidates (Updated Effort and Gain Estimates)

Estimates below are recalibrated against the current `c401980` profiler breakdown (`263.2 ms` per 2048-token chunk at `32k`).

### P5. Multi-Token Grouped Sparse Prefill Attention (`q4b_fdxs_sel_multi`) — **#1 Remaining Prefill Lever**
- **Current cost**: `q4b_fdxs_sel1_fused_hq` is the **#1 single kernel** at `32k–96k` (**15.1% = 39.7 ms** per 2048 tokens). It runs 1 token per workgroup, reloading the same KV pools for adjacent tokens that share >60% of their top-512 pools.
- **Change**: Group 4 or 8 consecutive query tokens per workgroup using a union pool list plus per-token keep bitmask so each shared K/V pool tile loads once and multiplies 4–8 query vectors via WMMA.
- **Updated gain**: **+300–480 tok/s (+4–6.5% PP at `32k–96k`)** *(0% at `<= 2k`)*.
- **Updated effort / risk**: **High / Medium** (complex union-pool builder + bitmask WMMA kernel across `hh`/`hq`/`qq`, 0 MB extra VRAM).

### P4. Fuse `hc_up` GEMM Epilogue with `q4b_mix4_rh_h`
- **Current cost**: `q4b_mix4_rh_h` is **2.5% (`6.5 ms`)** of prefill today (`HC_F16` + `F16EPI` already cut HC traffic sharply).
- **Change**: Dedicated epilogue on `gemm_q8_0_m128_fd_pl1` reading FP16 `R`, `scs`, and `nw` in registers to avoid writing/reading `gate` (`33.5 MB` × 80 mixers).
- **Updated gain**: **+110–190 tok/s (+1.5–2.5% PP)** *(revised down from +3–5% because `mix4_rh_h` is only 2.5%)*.
- **Updated effort / risk**: **Medium / Medium** (risk of VGPR spill hurting `gemm_q8_0` occupancy, as happened with the old `q4b_up_mix`).

### P6. Fused / FP16 Indexer Scores at Long Context (`96k`)
- **Current cost**: Indexer score + selection is ~4–5% of prefill at `96k` (negligible at `4k–32k`).
- **Change**: Write FP16 scores (`-50%` HBM write/read) or fuse a block-level threshold filter into `q4b_idx_score_wmma1` when `n_pools > 4096`.
- **Updated gain**: **+80–180 tok/s (+1–2.5% at `96k` PP only)**.
- **Updated effort / risk**: **Medium / Low–Medium** (verify exact top-512 parity).

### D3. Full-RAM PLE Table (`--ple-ram`, `mmap` + `MADV_RANDOM` / `memcpy`)
- **Current cost**: On 15 GB host RAM, `96k` decode suffers 373–638 µs/round of SSD misses, and cold `4k` prefill drops from 8000 to ~4100 tok/s.
- **Change**: On hosts with >= 24–32 GB RAM, load or `MAP_POPULATE` the `10.73 GiB` PLE shard in RAM and replace `preadv2` with direct `memcpy` (<1 µs/token).
- **Updated gain**: **+6–9% TG at `96k`**, **+1–2% short warm TG**, **+3–4% warm PP**, **+80% cold `4k` PP**.
- **Updated effort / risk**: **Low / Hardware requirement** (needs >= 24–32 GB system RAM; not usable on the current 15 GB host).

### D4. `io_uring` Batched PLE Gather (Requires Docker Seccomp Override)
- **Current cost**: Docker's default seccomp returns `EPERM` on `io_uring_setup`.
- **Change**: Allow `io_uring_*` in `docker-compose.yml` seccomp profile and add an `io_uring` backend in `src/q4ple.rs` for cold decode / suffix batches.
- **Updated gain**: **+1–2% cold PLE decode / cold prefill** (near 0% when warm; **P2** already captured the main warm prefill win via 16-thread work-stealing).
- **Updated effort / risk**: **Medium / Low** (Docker seccomp config + optional backend with `pread` fallback).

### D5. Persistent Cross-Session SuffixDecoding Ring in `/state`
- **Change**: Persist `NgDraft`'s cross-turn response ring to `/state/suffix_ring.bin` across container restarts.
- **Updated gain**: Faster first turns after restart (0% steady-state gain).
- **Updated effort / risk**: **Low / Low**.

### D6. Multi-Slot Continuous Batching (`-np 2` / `-np 4`)
- **Change**: Share the 16.5 GB weight reads across 2–4 concurrent decode requests using existing `BMAX = 8` GEMVs.
- **Updated gain**: **1.7–2.5× aggregate throughput (~700–1000+ tok/s)** under multi-agent concurrency (0% single-user latency gain).
- **Updated effort / risk**: **Very High / Medium** (scheduler + multi-slot KV/GDN/PLE state; +KV/state VRAM per slot).

### S1. `HC_F16` Saturation Counter in `/stats`
- **Change**: Atomic counter in `q4b_hc_pre4w_rh` / `q4b_hc_pre_rh` when `|v| > 32768.0`, reported in `/stats.json`.
- **Updated gain**: 0% perf cost; numerical safety visibility on `100k+` prompts.
- **Updated effort / risk**: **Trivial / Zero**.

## 5. Updated Priority Table (Remaining Work Only)

| Priority | Item | Target | Updated Realistic Gain | Effort | Extra VRAM |
| --- | --- | --- | --- | --- | ---: |
| 1 | **P5** Multi-token grouped QSA (`4–8 tok/WG`) | Long PP (`32k–96k`) | **+4–6.5% PP** (`+300–480 tok/s`) | High | 0 MB |
| 2 | **P4** Fused `hc_up` + `mix4_rh_h` epilogue | All PP | **+1.5–2.5% PP** (`+110–190 tok/s`) | Medium | 0 MB |
| 3 | **P6** FP16 / filtered indexer scores | `96k` PP | **+1–2.5% `96k` PP** | Medium | 0 MB |
| 4 | **S1** `HC_F16` saturation counter | Reliability | 0% perf cost | Trivial | 0 MB |
| 5 | **D5** Persistent SuffixDecoding ring | Cold restart TG | Small (first turns) | Low | 0 MB |
| Opt | **D3** Full-RAM PLE (`--ple-ram`) | Cold PP + `96k` TG | **+6–9% `96k` TG, +80% cold `4k` PP** | Low | 0 MB (needs 32 GB RAM) |
| Opt | **D4** `io_uring` PLE backend | Cold PLE | **+1–2% cold PLE** | Medium | 0 MB (needs seccomp) |
| Opt | **D6** Multi-slot `-np 2..4` | Concurrent agents | **1.7–2.5× aggregate TG** | Very High | +KV/state per slot |

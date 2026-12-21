# xtx refactor plan: model abstraction without a performance loss

Status: P0 to P4 merged; P5 (kernel tree) merged, GPU gate passed; P6 stage 1 (no GPU) on branch `p6-dense`, design in
section 10. Muse-Glimmer stages 1 and 2 and the serve glue done on branch `muse` (from `p6-dense`), checked on the GPU,
design and results in section 11 (11.13 results, 11.14 known limits and next tasks). The sections
below are the original plan; the checkboxes in section 4.2 show what is done. Base of the plan: `5d959ea` (2026-12-19).

---

## 0. Executive summary

**The problem.** xtx is about 23k lines of Rust (20.8k without the generated `unicode_data.rs`) plus 13.1k lines of HIP. It
is one model hard-wired into one engine. About 9k Rust lines (`qwen4.rs`, `q4model.rs`, `q4spec.rs`, `q4batch.rs`,
`q4cmd.rs`, `q4ple.rs`, `big4.rs`, `chat4.rs`, `grammar4.rs`) are Qwen4-only. The modules that look generic also carry Qwen4
details: the KV byte arithmetic assumes head_dim 256 (`src/prefill.rs:72`), the paged pool page size follows the QSA pool
size (`src/kvpool.rs:3-4,12`), `/stats` lists `XTX_Q4_*` switches (`src/stats.rs:366-392`), the server picks the model with
`if arch == "qwen4exp"` (`src/server.rs:870`), and the generic GEMV tuning table has Qwen4 entries (`src/qk.rs:91-117`). The
kernels hard-code the shapes with `#define`/`constexpr` (hidden size 2048, 4 HC streams, 257 router rows, 4x128 indexer, top-k
2048, 16 heads x 256 head dim, GDN 32x128x128). The Qwen3.6 kernel header `kernels/model.h` is still compiled into `q4.hip`,
and about 17 of its kernel families have no caller.

**The target.** Keep a model-agnostic core: HIP runtime, graph cache, quantised GEMV/GEMM/dequant library, sampler, paged KV
allocator, prefix/snapshot cache, scheduler, HTTP/API, stats, profiler, trace. Add a `models/` tree. Each model owns its forward
pass, its kernels, its state layout, its speculative-decoding capabilities and its chat format. The core calls a model through
**coarse traits** (one call per decode step, prefill chunk or speculative round, never one per kernel). The traits are
**generic and monomorphised**. `dyn` is used only at the registry and HTTP boundary, as `server.rs` already does with `dyn Eng`
(`src/server.rs:379,685`). A model registers itself with one line in `models/mod.rs`, keyed by `general.architecture`.

**Why performance is safe.** Each step must keep four invariants: (1) identity hash `8567fea1`, (2) a byte-identical launch
trace, (3) unchanged kernel resources, (4) quick A/B within noise. This plan adds two GPU-free invariants: (5) a **per-kernel
code hash** (ISA bytes identical) and (6) a **weight-layout hash** (the same tensor offsets inside each VRAM block). The
decode step and the MTP round run as captured hipGraphs. The per-token host path is 1 to 6 graph launches plus host bookkeeping,
against a 5 to 8 ms step, so a trait call costs nothing measurable there. The real risks are kernel codegen (constant folding),
launch order and arguments, extra copies or synchronisations, and weight placement. Invariants (2), (3), (5) and (6) catch
these directly.

**How.** Seven phases, each made of small commits, every one bit-exact by design: P0 tooling and baseline, P1 dead code,
P2 move and extract Qwen4 data, P3 core traits with Qwen4 as the only implementation, P4 generic server/scheduler, P5 kernel
tree split, P6 a second (dense) model that proves "only registration touches the core". Estimate: **7 to 10 working weeks**
of agent-assisted work. The main limit is GPU gate windows, because the live `qwen4` service must stop for every GPU gate.

**Today's tooling has gaps.** It does not see the multi-slot server path (BatchDecoder/BatchSpec graphs), the sampled path,
the n-gram verify path, the snapshot restore or host swap. P0 adds trace and identity coverage for these before P4 touches them.

**First two days:** fix the stale default identity reference, build a reference tree at `5d959ea`, add the code hash and the
rename map to `tools/kernel_resources.py`, add the layout hash, and add the static lint in report mode (section 8).

---

## 1. Current architecture map

### 1.1 Rust modules (`wc -l`, 2026-12-19)

| Module | Lines | Role | Model-specific? |
|---|---:|---|---|
| `main.rs` | 406 | CLI dispatch (`main.rs:62-95`), kernel micro-tools (`dequant`, `gemv`, `bench-gemv`, `bench-read`) | mostly generic; dispatch hard-wires `q4cmd::*`, `qwen4::*` |
| `gguf.rs` | 234 | GGUF v3 reader, split files, extra shards | generic, except `PLE_TABLE` (`gguf.rs:12`) and PLE-shard logic (`gguf.rs:184-197`) |
| `hip.rs` | 331 | dlopen libamdhip64, modules, kernels, graphs, events; trace/prof hooks | generic |
| `qk.rs` | 341 | quant GEMV/dequant launch wrappers, quant type lists (`qk.rs:36-38`) | generic + Qwen4 tuning (`qk.rs:91-117`), MoE fused routed+shared (`qk.rs:232-300`) |
| `prefill.rs` | 476 | `PK`: WMMA GEMM, f32 GEMM, flash attention launchers, `KvFmt` | mixed: GEMM generic, attention D=256-only, `KvFmt::head_bytes` assumes 256 dims (`prefill.rs:72`), global KV format (`prefill.rs:97-100`) |
| `big4.rs` | 179 | Qwen4 prefill optimisation kernels (HC f16, persistent MoE, indexer WMMA, fused sparse attention) | Qwen4 (`big4.rs:1-7`) |
| `qwen4.rs` | 441 | `Hp` hyper-parameters, expected tensor map, PLE hash, `q4-check`/`ple-rows`/`ple-bench` | Qwen4 |
| `q4model.rs` | 2540 | weight plan + upload, buffers, decode step, layer loop, prefill, `Decoder` graphs | Qwen4 (constants `q4model.rs:24-33`) |
| `q4spec.rs` | 1587 | MTP drafter, exact verify, rollback, draft head, sampler glue, `Spec` driver | Qwen4 (child module via `#[path]`, `q4model.rs:562-566`) |
| `q4batch.rs` | 1126 | multi-slot `BatchMeta`, `BatchDecoder`, `BatchSpec` | Qwen4 |
| `q4cmd.rs` | 1450 | `q4-forward`, `decode-bench`, `generate`, `q4-sample-test`, `spec-tf`, `batch-test` | Qwen4 (all bench/test commands of the tools) |
| `q4ple.rs` | 270 | PLE host gather (preadv2 thread pool) | Qwen4 |
| `kvpool.rs` | 773 | `KvPool` host page allocator + prefix hash (generic), `PagedKernels` (Qwen4 kernels, `kvpool.rs:361-404`), `PagedKv` | mixed |
| `model.rs` | 123 | Infinity Cache policy helpers, `ATT_FPK` (16x256, `model.rs:66`), `spec::Sampling` | mixed, legacy name |
| `server.rs` | 959 | HTTP, handlers, SSE, `Eng` trait (`server.rs:379`), arch dispatch (`server.rs:870`) | mostly generic; includes `server4.rs` and `stats.rs` via `#[path]` (`server.rs:56,740`) |
| `server4.rs` | 3040 | Qwen4 engine behind HTTP: scheduler, continuous batching, snapshots, host-RAM cache, admission | mixed: generic policies at the top (`server4.rs:48-175`), `Engine4` (`server4.rs:268`) Qwen4 |
| `stats.rs` (+`stats.html` 359) | 501 | `/stats`, `/stats.json` | generic + Qwen4 flag list (`stats.rs:366-392`) |
| `prof.rs` | 922 | integrated profiler | generic (role/layer tags are strings) |
| `trace.rs` | 112 | launch trace | generic |
| `tokenizer.rs` + `unicode_data.rs` | 266 + 2278 | byte-level BPE, `qwen35` pre-tokenizer | BPE generic, pre-tokenizer family-specific |
| `chat.rs` | 270 | Qwen3.6 template (`render`) + `Protect` | legacy Qwen3.6 (see 1.5) + generic `Protect` |
| `chat4.rs` | 639 | Qwen4 template, request normalisation | Qwen4 |
| `grammar.rs` | 1536 | GBNF parser + matcher (generic), Qwen3.6 lazy tool grammar | mixed |
| `grammar4.rs` | 333 | Qwen4 tool grammar, `Toks4` | Qwen4 |
| `toolparse.rs` | 298 | output parser, Qwen3 and `QWEN4` notation | family-specific |
| `ngdraft.rs` / `ndpol.rs` | 483 / 186 | n-gram/suffix drafter, draft-count policy | generic host algorithms |
| `ngram.rs` | 287 | offline n-gram probe (uses `chat4`) | tool |
| `dvocab.rs` / `adapt.rs` | 200 / 460 | draft vocabulary ranking, adaptive draft vocab | concept is generic; both call the Qwen3.6 `chat::render` |
| `src/testsuite/*` | 1,934 | Tier 0/1 tests | — |

Rough split: Qwen4-only Rust ≈ 8.9k lines; mixed modules ≈ 5.5k lines (`server4`, `server`, `prefill`, `kvpool`, `qk`,
`grammar`, `stats`); generic ≈ 4.5k lines (+2.3k generated unicode tables).

The `impl Q4` surface is 131 public methods (`q4model.rs` 59, `q4spec.rs` 36, `q4batch.rs` 36). `server4.rs` uses about 60
of them (counted: `ctx` 17x, `register_full_pages` 15x, `available_pages` 14x, `verify_logits` 10x, `reset_slot` 9x,
`set_sampling_slot`, `prefill_b_slot`, `ensure_pages`, `spec_fixup`, `state_regions_slot`, `kv_regions_slot`,
`copy_page_buf`, `masked_sample_slot`, `draft_head_*`, ...). This list is the natural draft of the "serve model" trait.

### 1.2 Coupling hot spots (examples)

| Where | What it knows about Qwen4 | Evidence |
|---|---|---|
| `q4model.rs:24-33` | `D=2048`, `HC=4`, `HD=8192`, `RING=16`, `PRING=16`, `GSTATE=32*128*128`, `AMX_*`, `PLE_ROW=72` | constants |
| `q4model.rs:606-610` | refuses any shape other than Qwen4-35B-A3B (hidden 2048, HC 4 rank 256, 16/2 heads x 256, 256 experts top-8, FF 512, GDN 128/16/32/4096/4) | `bail!("...kernels are specialised for Qwen4-35B-A3B")` |
| `q4model.rs:615-616` | QSA: pools of 4, 4x128 indexer, top-k 2048; `ctx/4 <= 65536` (`q4_idx_select` R<=64) | bail |
| `q4model.rs:351-427` | `PX::sizes`: prefill scratch sized with literals 9216, 12288, 4096, 384, 257, 640, 512 | code |
| `q4model.rs:1530-1552` | decode attention launch: grid 19, block 512, literal `9216` row stride | code |
| `q4spec.rs:22-24` | `BMAX=8` (verify kernels exist as b1..b8 variants), `SAV=32*258` | constants |
| `kvpool.rs:3-4,12-13` | `PAGE_TOKENS=64` chosen to fit "4 x 16-key KV tiles and 16 x 4-key QSA pools"; `MAX_SLOTS=4` | doc + constants |
| `prefill.rs:72` | `head_bytes(q8, ctx) = ctx*272 or ctx*512` (= 256 dims) | code |
| `prefill.rs:97-100`, `main.rs:59` | the KV format is a process global set in `main` | `static KV_FMT` |
| `model.rs:66` | `ATT_FPK = 4*16*256` (profiler FLOPs) | constant |
| `qk.rs:91-117` | GEMV config table mixes generic per-type tuning and "Qwen4 types (Q0, untuned)" | code |
| `stats.rs:366-392` | reads `big4::*`, `q4model::*`, `q4ple::*`, `ngdraft::*` flags for `/stats` | code |
| `server.rs:870-875` | the model is picked by `if arch == "qwen4exp"`, else bail | code |
| `server.rs:222` | `/apply-template` renders with the **Qwen3.6** `chat::render`, not `chat4` | likely a latent bug (see 1.5) |
| `server4.rs:2679,2690` | `Protect`, `"arch": "qwen4exp"` | code |
| `gguf.rs:12,184-197` | PLE table name and PLE-only shard logic in the GGUF reader | code |
| `tokenizer.rs:1-7` | hard-wired `qwen35` pre-tokenizer | doc + code |

Environment switches: **122** distinct `XTX_*` names, **92** of them `XTX_Q4_*`. `env::var` calls per file: `q4model` 35,
`q4spec` 22, `prefill` 12, `big4` 9, `server4` 7, `prof` 7, `ngdraft` 7. Most of them are cached in `OnceLock` statics
spread over the files (for example `q4model.rs:192-560`). A few, such as `fuse_on()` (`q4model.rs:512`), read the
environment on every call.

### 1.3 Kernels (`kernels/`, 13.1k lines, 2345 kernels in `tools/ref/kernel_resources.json`)

Kernel count per code object: `gemv` 809 and `gemv_nt` 809 (the same source built with `-DXTX_NT_WEIGHTS`), `prefill` 446,
`q4` 140, `paged` 68, `big4` 56, `dequant` 13, `prof` 4.

| File | Lines | Content | Class |
|---|---:|---|---|
| `qtypes.h` | 624 | per-quant-type block decode traits (`QK`, `BYTES`, `UNITS`, tables), NT load macros | **generic** |
| `dequant.hip` | 22 | dequant per type | **generic** |
| `gemv.hip` | 659 | batch-1/2..8 int8-dot GEMV per type x (TPR, NW, unroll), f32-activation GEMV, fused routed+shared MoE GEMV (`gemv.hip:502-591`) | **generic** (the fused MoE launch is generic in shape but exists for the shared-expert pattern) |
| `prof.hip` | 56 | profiler stamp | **generic** |
| `prefill.hip` | 3322 | WMMA GEMM per type (fd/pl/sw/h/i8 variants), f32/bf16 GEMM, `q8x_quant` → generic; flash attention `fattn*`, `fdxs*`, `attn_merge*`, `attn_prep_b` with `D=256, NH=16` (`prefill.hip:2393`) → shape-specialised; GDN `gdn_*_b`, MoE grouping `moe_*`, `q4b_*` (`prefill.hip:3236-3238`: `Q4P_D 2048`, `Q4P_HC 4`, `Q4P_LI 384`) → Qwen4 | **mixed** |
| `model.h` | 1460 | "Qwen3.6 (qwen35moe) decode kernels" (`model.h:1`), `D_EMBD 2048` (`model.h:9`), `NR_ROUTER 257` (`model.h:852`), the device sampler `sample_b`, argmax, `moe_route`, `gdn_bw_impl` used by Qwen4's `gdn_bw_q4*` | **legacy + shared**; included by `q4.hip:6` |
| `q4.hip` | 2940 | Qwen4 decode/verify/prefill kernels: HC mixer, router, PLE, GDN, QSA indexer/select, MTP | **Qwen4** (`HC 4` `q4.hip:8`, `IDX_D 128`/`IDX_H 4` `q4.hip:940-945`, `IDXR_RING 16` `q4.hip:971`, `Q4_SEL_R 64` `q4.hip:1263`, `Q4B_LI 384` `q4.hip:1871`) |
| `big4.hip` | 1668 | Qwen4 prefill: HC f16, persistent MoE WMMA, indexer WMMA, fused sparse attention, GDN WY | **Qwen4** (`B4_D 2048`, `B4_HC 4`, `B4_LI 384`, `big4.hip:10-13`) |
| `paged.hip` | 2416 | paged and multi-slot variants of Qwen4 kernels + paged flash attention | **Qwen4** (`paged.hip:6-13`, `D=256, NH=16` `paged.hip:207,331`, `D_EMBD/HC` `paged.hip:1498-1500`, `CH=8192 LD=12288` `paged.hip:1625`, `S=128 HK=16 LD=12288` `paged.hip:1681`) |

Literal-shape counts (grep, includes comments): `2048` q4 35 / prefill 24 / paged 7 / big4 5; `8192` q4 18 / prefill 14;
`D_EMBD|B4_D|Q4P_D` q4 110 / big4 42 / model.h 38 / paged 32 / prefill 13; `HC_D|B4_HD` q4 48 / paged 21 / big4 19;
`IDX_D|IDX_H` q4 78 / paged 29.

Build flags differ per file (`build.sh:10`). `prefill.hip`, `big4.hip` and `paged.hip` get
`-mllvm -amdgpu-use-amdgpu-trackers`; `q4.hip`, `gemv.hip` and `dequant.hip` do not. **A kernel that moves to another file
must keep its flags**, or its codegen changes.

### 1.4 Qwen4 constants and where they are baked in

| Constant | Value | Rust | HIP |
|---|---|---|---|
| hidden size | 2048 | `q4model.rs:24` `D`; literals in `PX::sizes`, `Bufs` (`q4model.rs:810-826`) | `model.h:9`, `paged.hip:1498`, `big4.hip:10`, `prefill.hip:3236`, many literals |
| HC streams / rank | 4 / 256 | `q4model.rs:25-26`, check `q4model.rs:606` | `q4.hip:8-9`, `big4.hip:11-12`, `paged.hip:1499-1500`, `prefill.hip:3237` |
| HC down rows (+inject, padded) | 260 → 384 | `q4model.rs:643-651` | `Q4B_LI 384` `q4.hip:1871`, `B4_LI`, `Q4P_LI` |
| experts / used / router rows | 256 / 8 / 257 | check `q4model.rs:607`, `router.nrows != 257` `q4model.rs:713` | `NR_ROUTER 257` `model.h:852`, `moe_route` top-8 `model.h:243-285` |
| expert FF / shared FF | 512 / 512 | check `q4model.rs:607` | GEMV `K=512` paths, `q4.hip` act kernels |
| attention heads / KV heads / head dim / rope dims | 16 / 2 / 256 / 64 | check `q4model.rs:606`, `model.rs:66`, `prefill.rs:72` | `D=256, NH=16` `prefill.hip:2393`, `paged.hip:207,331,1854` |
| fused QKV rows | 9216 | `q4model.rs:1532-1546` | — |
| GDN heads x state | 32 x 128 x 128 | `GSTATE` `q4model.rs:29` | `S=128, HK=16` `paged.hip:1681`, `gdn_bw_q4` grid 32 |
| GDN qkvz rows / inner | 12288 / 4096 | `PX::sizes` | `LD=12288` `paged.hip:1625,1681`, `model.h` |
| layers | 40 (30 GDN + 10 attention) + 1 MTP | derived from `Hp` (`qwen4.rs:73-79`) | not baked in |
| QSA pool / indexer / top-k | 4 / 4 x 128 / 2048 | check `q4model.rs:616`, `QSA_SHORT_MAX 2050`, `QSA_SCR 2304` (`q4model.rs:576-579`), `IDXR_RING 16` (`q4model.rs:344`) | `IDX_D/IDX_H` `q4.hip:940-945`, `paged.hip:6-7`, `Q4_SEL_R 64` (ctx ≤ 262144) |
| max verify batch | 8 | `BMAX` `q4spec.rs:22` | kernel variants `*_b1..b8` |
| slots | 4 | `MAX_SLOTS` `kvpool.rs:13` | `*_ms` kernels |
| page tokens | 64 | `PAGE_TOKENS` `kvpool.rs:12` | paged tile layout |
| PLE | 16 rows of 72 bytes (IQ4_NL x 128) | `PLE_ROW` `q4model.rs:33`, `q4ple.rs` | `q4_ple_*`, `q4b_ple_*` |
| draft vocab | 32768 | `DRAFT_VOCAB_DEF` `q4model.rs:573` | — |

### 1.5 Dead and legacy code

- **Compile-time dead Rust: none.** `cargo check --release` in the dev container prints zero warnings (2026-12-19).
  The dead weight is runtime dead: non-default environment branches and Qwen3.6 leftovers that are still linked.
- **Qwen3.6 kernels in `model.h` without a caller** (grep of `src/`, `tools/`, and the trace reference). Candidates:
  `embed_q6_k`, `embed_q8_0`, `resid_norm`, `resid_norm_b`, `gdn_step`, `gdn_b`, `gdn_bw`, `gdn_floor`, `route_rows`,
  `argmax_step`, `norm9_ab_*`, `mtp_in_q6_k`, `mtp_in_q8_0`, `copy_f`, `spec_finish`, `force_st`, `xtx_spin`, and the
  `norm_router_{f32,bf16}_b{1..5}_w{4,8}` family (20 kernels). That is 28 kernels of the `q4` object.
  Shared device functions (`gdn_bw_impl`, reductions, the sampler) are live and must stay.
- **Prefill kernels without a caller:** `copy_row`, `deq_check_*` (6), `embed_b_q6_k`, `embed_b_q8_0`, `rn_b`, and probably
  `wmma_test` and `wmma_rate_*` (calibration).
- **Qwen3.6 chat path:** `chat::render` (Qwen3.6 template, `chat.rs:77`) is still called by `/apply-template`
  (`server.rs:222`), `dvocab.rs:60,65,116`, `adapt.rs:102,347` and `toolparse.rs:281`. For a Qwen4 server, `/apply-template`
  then returns a prompt that the server itself does not use (it uses `chat4`). This looks like a bug. Fixing it changes
  endpoint output, so do it as its own commit and not as part of a "bit-exact" step.
- **Stale configuration:** `tools/env.sh` (`XTX_MODEL` default = a Qwen3.6 GGUF, which is not on disk), `Cargo.toml`
  `description` ("Qwen3.6-35B-A3B (qwen35moe)").
- **Stale identity reference:** `tools/ident_gate.sh:30` defaults to `tools/ref/ident_gate.ref` (hash `e61f4aad`, "NOT yet
  re-verified on e6f3dfb"). `tools/test_all.sh:67` calls the gate without `--ref`. The current reference is
  `tools/ref/ident_gate.ref` (`8567fea1`, build `e6f3dfb`, default env). `docs/TESTING.md` §Tier 2 still names
  `e61f4aad`. Resolve this before step 1.
- **GEMV variant matrix:** 809 kernels per GEMV object. Many exist only for `bench-gemv` sweeps. They cost build time and
  hsaco size, not runtime. Leave them as they are (not in scope).
- **Legacy environment branches:** for example `XTX_Q4_FUSE=0` (phase-2 launches), `XTX_Q4_HCPF=0`, `XTX_Q4_IDXT=0`,
  `XTX_Q4_PREFILL=layer`, `XTX_Q4_SELATT_DEC=0`, `XTX_NOFUSE`, `XTX_OPT4_OFF`, `XTX_NT`. See decision D3.

---

## 2. Target architecture

### 2.1 Layout

```
src/
  main.rs                      CLI: generic commands + registry lookup (no model names)
  core/
    hip.rs  trace.rs  prof.rs  gguf.rs
    quant/      qtype.rs (registry: block sizes, kernel names), gemv.rs (ex qk.rs), gemm.rs (ex PK GEMM part), dequant.rs
    attn/       kv_fmt.rs (KvFmt with head_dim parameter), launchers for template-instantiated attention kernels
    sample/     Sampling, device sampler wrappers (sample_b, mask_logits, argmax_mb*) and host chain (chain_probs)
    graph.rs    GraphCache<K>, StepPlan (graph segments + host hooks)
    kv/         KvPool (host allocator, prefix hash, CoW), PagedTable (device page table), page size = model const
    spec/       ngdraft (n-gram/suffix), ndpol (draft-count policy), adaptive draft-vocab ranking (ex adapt/dvocab ranking)
    chat/       ChatFormat trait, GBNF matcher (ex grammar.rs core), Protect, Utf8/stop handling
    tok/        BPE engine + pre-tokenizer registry (qwen35, llama3, ...)
    serve/      http.rs (ex server.rs), sched.rs (ex server4.rs generic parts), cache.rs (snapshots, host RAM), stats.rs
    engine.rs   the traits of section 2.2
  models/
    mod.rs      REGISTRY: &[ModelEntry]   <- the only core-facing file a new model edits
    qwen4/      hparams.rs (ex qwen4.rs), consts.rs, opts.rs (XTX_Q4_*), weights.rs (plan), model.rs (ex q4model),
                spec.rs (ex q4spec), batch.rs (ex q4batch), ple.rs (ex q4ple), big4.rs, cmd.rs (ex q4cmd), chat.rs (ex chat4
                + grammar4 + toolparse QWEN4 mode), serve.rs (Engine4 glue)
    dense/      (P6) the validation model
kernels/
  lib/          header-only templates: qtypes.h, wave.h (xshf, warp_sum, amax), attn.h (flash attention templates), gemm.h
  core/         dequant.hip, gemv.hip, gemm.hip, sample.hip, prof.hip           (model-free instantiations)
  models/qwen4/ q4.hip, big4.hip, paged.hip, prefill_q4.hip (GDN/MoE/HC prefill), attn_q4.hip (attn.h at D=256 NH=16)
  build.list    one line per object: source, output stem, extra flags  (read by build.sh and the Dockerfile)
```

Module tree first, crate split later (decision D2). The dependency rule is the same either way: `core` never imports
`models`. In P2 to P4 a lint enforces it (section 5.3). At the end of P4 the compiler can enforce it with a workspace
(`xtx-core`, `xtx-models`, `xtx` binary).

### 2.2 Core abstractions (pseudo-Rust)

The main decision (D1) is the granularity of the trait. **Recommendation: coarse.** The model records its own forward pass;
the core never sees a layer or a kernel. Qwen4's fastest paths fuse across block boundaries:
`q4_hc_pre_down` combines the previous layer's MoE output, the norm and the down projection. The mixer launch includes the
router (`mixer(..., rt: Some(ly))`, `q4model.rs:1332`). `gdn_bw_q4_abo` fuses the GDN scan with `ssm_out`. The routed and
shared experts run in one GEMV (`qk.rs:232-300`). A generic "block kinds" executor would either forbid these fusions or need
escape hatches. Then the abstraction costs performance or stops being an abstraction. Coarse traits keep every Qwen4 launch
exactly where it is today.

```rust
// ---------- registry (core/engine.rs + models/mod.rs) ----------
pub struct ModelEntry {
    pub arch: &'static str,                         // GGUF general.architecture, e.g. "qwen4exp"
    pub family: &'static str,                       // for logs / stats only
    pub serve: fn(&ServeArgs) -> Result<()>,        // monomorphised: core::serve::run::<M>
    pub bench: fn(&BenchArgs) -> Result<()>,        // decode-bench / generate / spec-tf / batch-test / forward
    pub commands: &'static [(&'static str, fn(&[String]) -> Result<()>)], // model-only CLI (ple-rows, q4-check, ...)
    pub check: fn(&Gguf) -> Result<()>,             // fast "can I load this file" (hparams + tensor map)
}
pub static REGISTRY: &[ModelEntry] = &[models::qwen4::ENTRY /*, models::dense::ENTRY */];
pub fn lookup(g: &Gguf) -> Result<&'static ModelEntry>;  // by general.architecture; error lists the known archs

// ---------- the model ----------
pub trait Model: Sized + 'static {
    type Hp: Clone + Debug;                         // per-arch hyper-parameters (ex qwen4::Hp)
    type Opts: Clone + Debug;                       // per-model switches, read ONCE at load (ex XTX_Q4_* OnceLocks)
    type Slot: SlotState;                           // per-slot recurrent state descriptor
    const LIMITS: Limits;                           // compile-time limits that kernels are built for
    fn hparams(g: &Gguf) -> Result<Self::Hp>;
    fn plan(g: &Gguf, hp: &Self::Hp, cfg: &LoadCfg, o: &Self::Opts) -> Result<WeightPlan>; // pure, no GPU: Tier-0 testable
    fn load(h: &Hip, g: &Gguf, plan: WeightPlan, cfg: &LoadCfg, o: Self::Opts) -> Result<Self>;
    fn vocab(&self) -> usize;
    fn kv_layout(&self) -> KvLayout;                // page size, bytes/token, regions per page (paged pool, snapshots)
    fn effective_flags(&self) -> Vec<(&'static str, String, &'static str)>; // for /stats (ex stats.rs:366-392)
}
pub struct Limits { pub max_slots: usize, pub max_verify: usize, pub page_tokens: usize, pub max_ctx: usize }
pub struct LoadCfg { pub ctx: usize, pub ub: usize, pub budget_mb: usize, pub max_slots: usize,
                     pub kv_pool_tokens: usize, pub kv: KvFmt, pub spec: bool, pub stream: bool, pub layers: Option<Vec<usize>> }

// Weight plan: the tensor-name map per GGUF arch is the model's business; the core only uploads.
pub struct WeightPlan { pub blocks: Vec<BlockPlan> }               // one VRAM block per layer / head / embedding / MTP
pub struct BlockPlan { pub bytes: usize, pub copies: Vec<Copy>, pub host: Vec<(usize, Vec<u8>)> } // == today's Plan
impl WeightPlan { pub fn layout_hash(&self) -> u64; }              // invariant 6 (section 6)

// ---------- per-slot state (snapshots, host swap, prefix cache are generic over this) ----------
pub trait SlotState {
    fn regions(&self, slot: usize) -> Vec<(*mut c_void, usize)>;   // ex Q4::state_regions_slot (GDN conv+state, PLE ring, MTP pending)
    fn kv_regions(&self, slot: usize, pos: usize) -> Vec<(*mut c_void, usize)>; // ex kv_regions_slot (contiguous mode)
    fn page_regions(&self, page: u32) -> Vec<(*mut c_void, usize)>; // ex page_regions (paged mode: KV + indexer per page)
    fn reset(&self, h: &Hip, slot: usize) -> Result<()>;
}

// ---------- decode: the model records, the core caches and replays ----------
pub trait Decode: Model {
    type Key: Copy + Eq + Hash;                     // graph variant key, e.g. (qsa_short, part) for Qwen4
    fn step_plan(&self, pos: usize) -> StepPlan<Self::Key>;          // e.g. [Graph(A), Host(PleGather), Graph(B)]
    fn record(&self, h: &Hip, key: Self::Key) -> Result<()>;          // issues launches; called inside a capture
    fn host_hook(&self, h: &Hip, hook: HookId, seq: &[i32]) -> Result<()>; // e.g. PLE row gather between A and B
    fn set_token(&self, h: &Hip, t: i32) -> Result<()>;
    fn set_pos(&self, h: &Hip, pos: usize) -> Result<()>;
    fn logits(&self, h: &Hip) -> Result<Vec<f32>>;
    fn host_tok(&self) -> i32;
}
pub enum Seg<K> { Graph(K), Host(HookId) }
pub struct StepPlan<K> { pub segs: SmallVec<[Seg<K>; 3]> }
pub struct Decoder<M: Decode> { cache: GraphCache<M::Key>, /* timing vectors as today */ }  // ex q4model.rs:2468

// ---------- prefill ----------
pub trait Prefill: Model {
    fn prefill_chunk(&self, h: &Hip, slot: usize, pos0: usize, hist: &[i32], toks: &[i32], want_logits: bool) -> Result<()>;
    fn last_token_fast_path(&self) -> bool { false }  // XTX_Q4_LAST_DEC
}

// ---------- optional capabilities (speculative decoding, batching, sampling on device) ----------
pub trait SpecDecode: Decode {                      // implemented by Qwen4 (MTP); absent = plain decode only
    type Round;                                     // model's round driver state (ex q4spec::Spec internals)
    fn spec_start(&self, h: &Hip) -> Result<()>;
    fn round(&self, r: &mut Self::Round, h: &Hip, hist: &[i32], pending: i32, forced: Option<&[i32]>) -> Result<(Vec<i32>, i32)>;
    fn fixup(&self, h: &Hip, nd: usize, n: usize, k: usize, tok: i32) -> Result<()>;  // grammar rollback
    fn verify_logits(&self, h: &Hip, row: usize) -> Result<Vec<f32>>;
    fn draft_vocab(&self) -> Option<&dyn DraftVocab> { None }        // cold path (between requests): dyn is fine
}
pub trait BatchDecode: Decode {                     // multi-slot continuous batching
    fn batch_step(&self, d: &mut BatchState, h: &Hip, reqs: &[SlotReq]) -> Result<Vec<i32>>;
    fn batch_round(&self, d: &mut BatchState, h: &Hip, reqs: &[SpecReq], nd: usize) -> Result<Vec<SpecOut>>; // if SpecDecode
}
pub trait DeviceSampling: Model {                   // sampled serving on device (ex Smp)
    fn set_sampling(&self, h: &Hip, slot: usize, s: &Sampling) -> Result<bool>;
    fn masked_sample(&self, h: &Hip, slot: usize, row: Option<usize>, bits: &[u32], pos: usize) -> Result<i32>;
}

// ---------- chat / tokenizer / tool calls per family ----------
pub trait ChatFormat: Send + Sync {
    fn render(&self, tk: &Tokenizer, body: &Value) -> Result<Rendered>;   // prompt ids, grammar text, parse prefix
    fn parser(&self) -> &dyn OutputParser;                                // reasoning / content / tool_calls
    fn special(&self) -> &SpecialTokens;                                  // eog ids, think, tool_call tokens
}
pub fn pretokenizer(name: &str) -> Result<PreTok>;  // "qwen35", "llama3", ...; chosen by tokenizer.ggml.pre
```

How the server uses these: `core::serve::run::<M>()` needs `M: Model + Decode + Prefill + DeviceSampling`.
Speculative and batched paths are picked with optional capabilities resolved at compile time through helper traits with
default "not supported" methods:

```rust
pub trait Caps { const SPEC: bool = false; const BATCH: bool = false; }
impl Caps for Qwen4 { const SPEC: bool = true; const BATCH: bool = true; }
// the scheduler branches on M::SPEC / M::BATCH: constants, so the branch is removed at compile time
```

### 2.3 Static dispatch versus `dyn`

| Path | Calls per token | Mechanism | Why |
|---|---|---|---|
| decode step, MTP round, batch step | 1 trait call per step/round; inside: graph replay | generic `M` (monomorphised) | user requirement; zero cost; lets thin wrappers inline |
| record (graph capture) | once per graph variant at warmup | generic | cold |
| prefill chunk | 1 call per chunk; inside: eager launches written in the model | generic | the launch code stays in the model as today |
| host hooks (PLE gather) | 1 per step | generic (enum `HookId` matched inside the model) | — |
| registry, CLI, `serve` entry | once per process | `fn` pointers | needed for runtime arch selection |
| HTTP handler ↔ engine | per request / per emitted chunk | `dyn Eng` (exists, `server.rs:379,685`) | outside the GPU loop |
| draft-vocab regather, `/stats` flags, chat rendering | per request | `dyn` allowed | cold |

Cost check: one indirect call costs ~2 to 5 ns. The cheapest measured round is 7.2 ms (MTP2, short prompts, README), so a
`dyn` call per round would be ~1e-6 of the round. Static dispatch is chosen for clarity and as a hard rule, not because
`dyn` would be visible. The real host-side risks are allocations, extra `h.sync()` calls, extra `Vec` copies of logits and
changed graph capture order. The trace (copies, syncs) and the A/B (TTFT, ms per round) see these.

### 2.4 Core versus model

| Stays/goes to core | Moves to the model |
|---|---|
| `hip`, `trace`, `prof`, `gguf` (without PLE knowledge: a generic "extra shard replaces tensor" option) | `Hp`, tensor-name map, `Plan` building, VRAM budget arithmetic |
| quant type registry, GEMV/GEMM/dequant wrappers, per-type GEMV defaults | per-model GEMV overrides (the "Qwen4 types" rows of `default_cfg`), fused routed+shared MoE choice |
| `KvFmt` (with a `head_dim` parameter), generic flash attention launchers (templates) | QSA indexer, select, pooled cache, sparse attention, `qsa_short` |
| `KvPool` host allocator, prefix hash, CoW, page table device buffer | page *contents* (KV + indexer per page), paged kernels |
| `GraphCache`, `Decoder<M>`, step plan executor | what is recorded, graph keys, PLE host gather |
| sampler kernels (`sample_b`, `mask_logits`, `argmax_mb*`) and host chain | where the sampler reads its rows (verify rows) |
| n-gram/suffix drafter, draft-count policy, draft-vocab ranking | MTP block, draft head gather, verify/accept/rollback kernels |
| scheduler, admission, prefill-chunk interleave, snapshot pool, host-RAM cache, eviction planner | what a snapshot contains (via `SlotState`) |
| HTTP/API, SSE, cancellation, stop strings, logprobs, `/stats` | `effective_flags()`, arch label |
| GBNF matcher, `Protect`, BPE engine | template, tool grammar text, parser notation, pre-tokenizer choice, special tokens |
| core switches: `XTX_PROFILE`, `XTX_LAUNCH_TRACE`, `XTX_CHECK`, `XTX_SAMPLE_WGS`, `XTX_IC` policy mechanism | all `XTX_Q4_*` switches → `qwen4::Opts` |

---

## 3. Kernel organisation

### 3.1 Library versus model kernels

- `kernels/lib/*.h` contains **templates only** (no `extern "C"`): `qtypes.h` (unchanged), `wave.h` (the `xshf`,
  `warp_sum`, `warp_max`, `amax_xor` helpers that `model.h`, `paged.hip`, `big4.hip` and `gemv.hip` each copy today),
  `attn.h` (flash attention and merge templates with `template <int D, int NH, int NKV, bool KQ8, bool VQ8, ...>`), and
  `gemm.h` (WMMA GEMM tile templates).
- `kernels/core/*.hip` instantiates model-free kernels: dequant, GEMV, GEMM per quant type, `q8x_quant`, sampler, argmax,
  profiler stamp. Their only shape parameters are runtime `K`/`nrows`/`M`, as today. Tile sizes (BM 64/128/256, TPR, NW)
  are compile-time constants that do not depend on a model. These kernels are generic already. Only their files move.
- `kernels/models/<m>/*.hip` contains model kernels plus **instantiations of library templates at the model's
  compile-time shapes**. For example, `attn_q4.hip` does `#include "lib/attn.h"` and instantiates
  `fattn<256,16,2,...>` under today's names (`fattn_hq`, `fdxs_sel_hq`, ...). The model keeps its own `#define`s
  (`D_EMBD 2048`, `HC 4`, `IDX_D 128`, ...) local to its files.

Constant folding stays exactly as it is now, because every specialised kernel is still compiled with literal constants.
The only change is where the template body lives. We do not turn a constant into a kernel argument anywhere in P1 to P5.

### 3.2 Specialisation mechanism: options

| Option | Constant folding | Startup cost | Offline checks (resources, code hash) | Verdict |
|---|---|---|---|---|
| per-model source files with local `#define` + template instantiation | full | none | yes | **use this** |
| `-D` defines per model on shared sources (`build.list` adds `-DMODEL_D=2048 ...`) | full | none | yes | OK for shared family kernels (Qwen4 + Qwen3.8 GDN), see D5 |
| hipRTC at load with the model's constants | full | seconds of compile at start; needs the compiler in the runtime image | no offline resource report, no stable baseline | not now |
| runtime arguments | lost | none | yes | **forbidden** for kernels that are specialised today |

### 3.3 Names, modules and the guards

- **Keep every kernel name**, including `q4_*`, `q4v_*`, `q4b_*`. The launch trace records the kernel name without the code
  object (`src/trace.rs:56-58`), so moving a kernel to another `.hsaco` keeps the trace identical. Inside a model module
  the `q4` prefix is harmless.
- `tools/ref/kernel_resources.json` keys are `module:name` (for example `big4:gdn_scan_wy`). A move changes the key. Add a
  `--rename OLD_MODULE:NAME=NEW_MODULE:NAME` map, or name-only matching when a name is unique, to `kernel_resources.py
  compare/check`. A move must give an identical resource row.
- **Add a code hash** (P0): `kernel_resources.py` already reads the ELF symbol table of each code object
  (`elf_info`, `kernel_resources.py:115`). Also hash each kernel symbol's `.text` bytes (and `.rodata` it references, if
  any). For a step that must not change kernels, require byte-identical code per kernel. This check needs no GPU and
  catches a lost constant fold even when VGPR counts stay the same. The code bytes of a kernel can contain relative offsets
  to code-object-level data (jump tables). If the bytes differ only there, compare the normalised disassembly
  (`tools/isa_dump.sh`) instead.
- The launch trace guards the host side of a kernel move: same grid, block, dynamic LDS and argument values.
- **Build flags per object** come from `kernels/build.list` (used by both `build.sh` and the `Dockerfile`, which duplicate
  the flag logic today, `build.sh:10`, `Dockerfile:25-28`). A kernel that moves keeps the flags of its old file. If a new
  file must mix kernels with different flags, split it.

---

## 4. Migration plan

### 4.1 Gate levels used below

| Level | Content | GPU | Time |
|---|---|---|---|
| **G0** | `cargo test` Tier 0, `cargo build`, `tools/model_lint.sh` (report or enforce), `kernel_resources.py check` + code hash, layout hash (Tier 0 with `--model`) | no | ~1 min + build |
| **G1** | G0 + `ident_gate.sh --quick` + `trace_gate.sh check` (all trace runs, see 6.2) + `ab_compare.sh --quick` + Tier 1 | yes (stop the service) | ~15 min |
| **G2** | G1 + `ab_compare.sh --full` + `mtp_gate.sh` vs the reference tree + `mtp_compare.py` + `perf_gate.sh` + `kl_gate.sh check` + `prof_gate.sh` + server check (`mtp_server_check.sh`) | yes | ~2 h |

Every step below must pass G0 per commit. GPU gates may cover several commits at once (see 6.3 for bisecting). Each phase
must pass G2 before it merges. **Exit criteria of every step (unless stated otherwise):** identity hash `8567fea1`
unchanged, launch trace identical, kernel resources and code hash unchanged, layout hash unchanged, quick A/B within noise
(no FAIL, no WARN on `pp_warm`/`tg_plain`/`mtp2_ms_round`), Tier 0 and Tier 1 green.

### 4.2 Steps

Effort: agent working days, including the gate runs. Risk: L/M/H for the Qwen4 path.

#### P0 — tooling and baseline (2.5 to 3.5 days)

- [ ] **0.1** Fix the identity reference: run `ident_gate.sh` on `5d959ea` against `ident_gate.ref`. If it gives
  `8567fea1`, make that the default reference (rename the file or change `ident_gate.sh:30` and `test_all.sh:67`), and
  update `docs/TESTING.md` §Tier 2. *Exit:* `test_all.sh --gate` passes on `5d959ea`. 0.25 d, risk L.
- [ ] **0.2** Reference tree: `git worktree add --detach out/reftree 5d959ea`, build it (`docs/TESTING.md` "Build trees").
  Capture fresh `launch_trace.json`, `kernel_resources.json`, `perf_baseline.json`, `prof_baseline.json` and `kl_ref.json`
  if the current ones are older than `5d959ea`. 0.25 d, L.
- [ ] **0.3** `kernel_resources.py`: per-kernel code hash, `--rename` map, name-only matching. *Exit:* `check` on an
  unchanged build reports "code identical" for all 2345 kernels, and a rebuild from clean gives the same hashes (prove
  determinism). 0.5 d, L.
- [ ] **0.4** Layout hash: add `XTX_LAYOUT_DUMP=FILE` (or a line in the trace header) that writes `(block, tensor, offset,
  len, host_patch)` for every `Plan`, and its hash. Store the reference in `tools/ref/weight_layout.json`. 0.5 d, L.
- [ ] **0.5** Extend the launch trace (section 6.2): add trace runs for (a) `batch-test --np 3` plain and sampled, (b)
  `generate` with n-gram drafts on one fixed prompt (forced-draft verify graphs), (c) `decode-bench --ple off` (single-graph
  decode). Capture references. *Exit:* `trace_gate.sh det` gives identical traces twice for each run. 1 d, L.
  Unknown: whether `batch-test` is deterministic enough for `det`. If not, trace only its captured graphs.
- [ ] **0.6** `tools/model_lint.sh` in report mode (section 5.3). It prints today's violations, which are expected. 0.25 d, L.
- [ ] **0.7** Server trace (needed before P4): `mtp_server_check.sh` option that sets `XTX_LAUNCH_TRACE` for the
  sequential passes of `off1` and `on1` (one engine thread, sequential requests: should be deterministic). 0.5 d, M (the
  scheduler may issue a different number of steps when timing differs; then compare only the graphs and the per-request
  segment counts).

#### P1 — dead code and hygiene (2 to 3 days, one GPU window)

Status (branch `p1-dead-code`, 2026-12-19): steps 1.1, 1.2, 1.3 and 1.5 are done with CPU evidence only (G0 per commit:
build, no cargo warning, Tier 0, kernel code hash identical for every remaining kernel, layout identical, no removed kernel
in any launch-trace reference). **The GPU gates (G1/G2: identity, all trace runs, KL, profile, MTP suite, full A/B against
`out/p0tree` = `51c1412`) are pending** (window script `out/window_p1.sh`, local). Step 1.4 is not started (not bit-exact).
- 1.1: 61 kernels removed in total: the 38 `model.h` kernels of the list (the list has 18 names plus the 20
  `norm_router_*` kernels: 38, not 28), the 14 prefill kernels of the list, and 7 more that a format-aware scan of all
  string literals and `format!` strings of `src/` found unreferenced (`attn_acc`, `kv_deq`, `attn_merge_b`, `gdn_conv_b`,
  `gdn_prep_b`, `gdn_out_b`, `q4b_idx_score3`). 1.3 removed 2 more (`q4b_idx_score`, `q4b_mix`).
  `tools/ref/kernel_resources.json` is rewritten without them (2284 kernels).
- 1.2: `kernels/lib/wave.h`, `kernels/gdn.h`, `kernels/sample.h`; `model.h` includes them at the old places, so the
  translation unit of `q4.hip` has the same code in the same order.
- 1.3: removed `XTX_Q4_FUSE`, `XTX_Q4_HCPF` (+ `q4b_mix`), `XTX_Q4_IDXT` (+ `q4b_idx_score`), `XTX_Q4_PREFILL=layer`
  (+ `Q4::prefill_layer`), `XTX_NOFUSE`, `XTX_OPT4_OFF`, `XTX_NT`. Kept: `XTX_Q4_SELATT_DEC`, the non-WY GDN scan and all
  tuning knobs.
- 1.5: also `XTX_Q4_MODEL` is now set in `tools/env.sh`. Not done: the 59 references to `docs/QWEN4.md` (not in this
  repository) in comments.

- [x] **1.1** Remove the 28 dead `model.h` kernels and the dead prefill kernels (list in 1.5). Keep every device function
  that a live kernel uses. *Exit:* code hash identical for every remaining kernel. The removed kernels show as "removed"
  in the resource report (WARN: expected). Trace identical. 0.5 d, L. If a removed kernel is looked up at load, `Q4::new`
  fails at once, and Tier 2 catches that.
- [x] **1.2** Split `model.h` into `lib/wave.h` (helpers), the sampler part and the GDN part. `q4.hip` includes all three,
  so the code object is unchanged in content. *Exit:* code hash identical. 0.5 d, L.
- [x] **1.3** (Decision D3) Remove the legacy environment branches that the user approves (candidates in 1.5), each with
  its switch, in one commit per switch family. Default paths are not touched, so the trace stays identical. Kernels used
  only by a removed branch go too. 1 d, L-M (the risk is removing a branch that is the default in a hidden combination:
  the trace and the identity gate catch it).
- [ ] **1.4** Replace Qwen3.6 `chat::render` callers in `dvocab.rs`, `adapt.rs` and `toolparse.rs` (the `parse-stream`
  tool) with `chat4`. **Not bit-exact for the draft-vocab prompt weighting:** `adapt.rs:102,347` counts tokens of a prompt
  that is rendered with the wrong template today. It changes acceptance, never the output. Measure with `mtp_gate` (tf mode
  shows no change; server `a3` acceptance may move). Fix `/apply-template` (`server.rs:222`) in a separate commit (endpoint
  behaviour change, server check). 0.5 d, M.
- [x] **1.5** `Cargo.toml` description, the `tools/env.sh` `XTX_MODEL` default (point to `XTX_Q4_MODEL`). 0.1 d, L.

#### P2 — move files, extract constants and options (3 to 4.5 days, one or two GPU windows)

Status (branch `p2-move-extract`, 2026-12-20): steps 2.1, 2.2, 2.3 and 2.5 are done with CPU evidence only (G0 per
commit: build, no cargo warning, Tier 0, kernel code hash identical for all 2284 kernels, weight layout identical, every
kernel name of the launch-trace references exists, host `.text` compared with `main`; each commit also builds and passes
Tier 0 from a clean export). **The GPU gates (G1/G2: identity, all trace runs, KL, profile, MTP suite, quick and full A/B
against `out/p0tree` = `51c1412`) are pending** (window script `out/window_p2.sh`, local). Step 2.4 is not started.
- 2.1: `src/core/` (hip, gguf, prefill, kvpool, prof, trace, shared, quant/gemv, tok, chat, spec, serve) and
  `src/models/qwen4/` (hparams, model with model/spec.rs, model/batch.rs and model/weights.rs, ple, big4, cmd, chat,
  grammar, ngram, serve). No `#[path]` is left. `.text` within ±1 % of `main` for each move commit.
- 2.2: `models/qwen4/consts.rs`, with `check(hp)` / `check_qsa(hp)` at the places of the old checks and a Tier 0 test of
  the values.
- 2.3: `models/qwen4/opts.rs` (73 fields: every `XTX_Q4_*` switch of the Qwen4 modules) and `core/opts.rs` (28 fields).
  Each is read once (`OnceLock`); the accessor functions keep their names and return the field. Tier 0 tests pin the
  defaults and the `/stats.json` effective list (written before the move). Not moved: `XTX_LAUNCH_TRACE` (set at run
  time), the profiler switches, the argument + environment fallbacks (`XTX_Q4_NGRAM*`, `XTX_MTP_*`, `XTX_ARG_*`,
  `LLAMA_*`).
- 2.5: `weights::plan(g, hp, &PlanCfg) -> WeightPlan`, no GPU. A model-gated Tier 0 test runs it on the real GGUF for the
  7 loader variants: identical to `layout_hash.py cmp-dump` and to `tools/ref/weight_layout.json`. The new module changes
  the codegen-unit partition: `.text` -3.1 % in cold serde / JSON / chat code; the hot-path host functions keep their
  sizes.
- 2.4 not done: every attention kernel is compiled for head_dim 256, and Qwen4 is the only model. A `head_dim` parameter
  in `KvFmt` would have no second user before P5, so it goes with the attention templates (P5). The global `KV_FMT`
  stays until `LoadCfg` exists (P3).
- Lint baseline rewritten after the moves (`tools/ref/model_lint.txt`: names 427, constants 75, imports 9).

- [x] **2.1** Pure moves with `git mv` into `src/models/qwen4/` and `src/core/` (layout in 2.1). Replace the `#[path]`
  includes (`q4model.rs:562-566`, `server.rs:56,740`) with real modules. No logic change. Make sure `rustfmt`/agents do not
  reformat while moving, so the diff stays a pure rename. *Exit:* G0 plus the binary's `.text` size within ±1 %. G1 at the
  end of the phase. 1 d, L.
- [x] **2.2** `models/qwen4/consts.rs`: one definition of `D`, `HC`, `HD`, `RING`, `PRING`, `GSTATE`, `IDXR_RING`,
  `BMAX`, `QSA_SCR`, `QSA_SHORT_MAX`, `PLE_ROW`, `DRAFT_VOCAB_DEF`, and named constants for the literals of `PX::sizes`,
  `Bufs` and the launches (9216, 12288, 4096, 257, 260, 384, 640, 520). Add a startup `assert` that ties each one to `Hp`.
  Values do not change. *Exit:* G0; trace identical (argument values are recorded). 1 d, L.
- [x] **2.3** `qwen4::Opts` and `core::Opts`: every `XTX_Q4_*` read moves into one struct read at load. Keep `OnceLock`
  semantics. The values cannot change at runtime, so caching the per-call readers (`fuse_on`, `hcpf_on`) is safe.
  `stats.rs:366-392` reads `M::effective_flags()`. *Exit:* G0, plus `/stats.json` shows the same flag list (Tier 0 test).
  1 d, L-M (a switch read in the wrong place, for example before `router_bf16_init`, `q4model.rs:248`, changes the default.
  The trace catches it).
- [ ] **2.4** `KvFmt` takes `head_dim` (`prefill.rs:72-74`). The global `KV_FMT` (`prefill.rs:97-100`) becomes a field of
  `LoadCfg`; `main.rs:59` only parses. 0.5 d, L.
- [x] **2.5** Pure weight plan: split `Plan` building out of `Q4::new_with_slots` (`q4model.rs:640-745`) into
  `qwen4::weights::plan(g, hp, cfg, opts) -> WeightPlan` with no `Hip`. Add a Tier 0 test (with `--model`) that compares
  `layout_hash` with `tools/ref/weight_layout.json`. *Exit:* layout hash identical, trace identical (the upload copies are
  `M h2d` lines in the setup section). 1 d, M.

#### P3 — core traits with Qwen4 as the only implementation (5 to 7 days, two GPU windows)

Status (branch `p3-traits`, 2026-12-20): steps 3.1 to 3.5 are done with CPU evidence only (G0 per commit: build, no cargo
warning, Tier 0, kernel code hash identical for all 2284 kernels, weight layout identical, every kernel name of the
launch-trace references exists, host `.text` and the hot host functions compared with `main` by `nm`, clean export
build + Tier 0). The model-free CLI commands (`parse-stream`, `parse-stream --q4`, `chat4` on the 22 fixture requests,
`q4-check`) give the same output as `main`. **The GPU gates (G1/G2: identity, all trace runs, KL, profile, MTP suite,
quick and full A/B against `out/p0tree`) are pending** (window script `out/window_p3.sh`, local).
- 3.1/3.2: `src/core/engine.rs` holds `Model`, `Decode`, `StepPlan` and the generic `Decoder` (generic methods,
  monomorphised for `Q4`). Qwen4 implements the traits in `src/models/qwen4/model/engine.rs`; the bodies of the old
  inherent methods move into the impls, so every call site stays the same. The driver keeps the capture order (variant 0
  then 1, graph A then B), the event timing around graph A and the PLE gather between A and B. `Decoder::step` is
  1142 bytes of machine code (`main`: 1199).
- 3.3: `SpecDecode` (+ `CostModel`: the per-model cost constants of the draft-length policy; the policy itself is
  `core::spec::ndpol::NdPolicy::for_model`), `SpecRound`, `BatchStep`, `BatchRound`, `DeviceSampling`, `SlotState`.
  `SlotReq`, `SpecReq`, `SpecOut` are core types (Qwen4 keeps the old names as aliases). The round internals stay in
  `model/spec.rs` and `model/batch.rs`.
- 3.4: `ModelEntry` + `REGISTRY` (`src/models/mod.rs`). `main.rs` names no model; every other command name goes to the
  registry (same names and flags). `xtx serve`: `core/serve/http.rs` parses the flags (`ServeCfg`), the entry of the GGUF
  architecture (`gguf::read_arch`, metadata only) runs the server. `/stats` gets the model switches through a function
  pointer in `Shared`. This also does most of 4.3.
- 3.5: `core::chat::ChatFormat` (per request, `dyn` at the HTTP boundary); `Q4PrepCtx` implements it. The
  decode-attention row limit is a core constant (`DEC_ATT_MAX_ROWS`; Qwen4 asserts `BMAX <=` it at compile time).
  Imports of `crate::models` in `src/core`: 9 -> 0.
- Lint baseline rewritten (`tools/ref/model_lint.txt`: names 363, constants 70, imports 0).

Deviations from section 2.2 (each one keeps the hot path at zero cost or avoids code without a user):
- Each trait arrives in the commit of its first caller, not in a "nothing calls them yet" commit: in a binary crate an
  unused trait method is a compiler warning, and G0 requires 0 warnings.
- `StepPlan` is a fixed shape (`a: graph variant`, `hook: Option<(hook, graph b)>`), not a list of `Seg`. The list
  version (measured) made `Decoder::step` 342 bytes larger (a loop and a match per segment); the fixed shape is smaller
  than `main`. A model with more host hooks per step changes the shape then.
- No `GraphCache<K>`: the decoder keeps `Vec<[Option<Graph>; 2]>` indexed by `Decode::variant()` (`VARIANTS` const),
  the same data as before. A hashed key would add a lookup per step.
- `BatchDecode` is two traits on the driver types (`BatchStep<M>` for `BatchDecoder`, `BatchRound<M>` for `BatchSpec`),
  and `SpecRound<M>` on `Spec`: the drivers own their graphs and buffers, the model is a parameter. Traits with one
  method per call that already exists, no `BatchState` type.
- `ModelEntry` has `commands` + `serve`, no `bench` and no `check`: the bench commands (`decode-bench`, `generate`,
  `spec-tf`, `batch-test`, `q4-forward`, `q4-sample-test`) have different flags per command, so they are entries in
  `commands`; `q4-check` is a command too. A command finds its entry by the GGUF architecture of its model file
  (`find_command`).
- `ChatFormat` has one method, `chat_setup` (the existing one: prompt, grammar, parser setup, forced first tool call).
  `render`/`parser`/`special` split it into parts that nothing uses separately yet.
- Not done: `Model::hparams/plan/load`, `Limits`, `LoadCfg`, `Prefill`, `Caps`, `KvLayout`, `page_regions`. They have no
  second user before P4 (generic server) or P6 (second model), and an unused trait method is a warning. `KV_FMT` stays
  global (needs `LoadCfg`).


- [x] **3.1** Add `core/engine.rs` with the traits of 2.2. Implement them for `Qwen4` by delegating to the existing
  methods (`#[inline]` wrappers). Nothing calls them yet. *Exit:* G0. 1 d, L.
- [x] **3.2** `GraphCache<K>` + `StepPlan` + generic `Decoder<M: Decode>`, replacing `q4model.rs:2468-2540`. Qwen4's
  `step_plan` returns `[Graph(A), Host(PleGather), Graph(B)]` with PLE on and `[Graph(Full)]` with PLE off.
  **Capture order must stay** (warmup captures `qsa_short=false` then `true`, A then B, `q4model.rs:2495-2509`): the trace
  compares graphs in capture order. *Exit:* G1 (trace identical, including the `--ple off` run). 1.5 d, M.
- [x] **3.3** `Spec` and `BatchSpec`/`BatchDecoder` drivers use the traits (`SpecDecode`, `BatchDecode`). The internals stay
  in `models/qwen4/spec.rs` and `batch.rs`. The generic part that moves to the core is the n-gram/policy glue
  (`Spec::with_ngram`, `with_policy`, `q4spec.rs:1199-1248`). *Exit:* G1 + `mtp_gate.sh --quick`. 1.5 d, M.
- [x] **3.4** CLI through the registry: `decode-bench`, `generate`, `spec-tf`, `batch-test`, `q4-sample-test` and
  `q4-forward` look up the arch and call `entry.bench`. **Keep every command name and flag** (the tools and the reference
  tree call them, for example `ab_compare.sh:93` uses `q4-forward`). Model-only commands (`q4-check`, `ple-rows`,
  `ple-bench`) come from `entry.commands`. *Exit:* G0 + G1. 0.5 d, L.
- [x] **3.5** `ChatFormat` for Qwen4 (`chat4` + `grammar4` + the `QWEN4` mode of `toolparse` + `Toks4` + `Protect`
  setup, `server4.rs:200-266,2679`). Tier 0 fixtures (`tests/ref/chat4_cases.json`, parser cases) must pass unchanged.
  *Exit:* G0 + server check. 1 d, L-M.
- [x] **3.6** Phase gate G2. Done: all gates green (merged 616077c), plus the multi-slot server check and `tools/ab_load.sh` (load A/B) before P4.

#### P4 — generic server and scheduler (6 to 9 days, two or three GPU windows; needs 0.7)

Design of P4 (written after a line-by-line read of `src/models/qwen4/serve.rs`, 2026-12-20).

What the file holds, in order, and where each part goes:

| Part (lines of the old `serve.rs`) | Content | Target |
|---|---|---|
| 39-196 | admission, snapshot dominance and victim selection, host eviction planner, `Snap4`, `HostE4`, page helpers | policies to `core/serve/policy.rs` (4.1); `Snap`, `HostE`, pages to `core/serve/cache.rs` |
| 207-276 | `Q4PrepCtx` (chat setup, grammar cache), `ChatFormat` impl | stays in the model (`qwen4/serve.rs`); a small trait `ServePrep` gives the core its grammar vocabulary, the forced tool-call token and the text push |
| 278-727 | `Engine4` fields, snapshot pool, host cache, `prepare`, `prepare_slot`, `anchor_cuts`, `cache_info` | `core/serve/cache.rs`: `PromptCache` (all state of the snapshot pool and the host cache), methods generic over `PromptKv` |
| 741-959 | `generate`: the single-slot request path (prefill pieces, snapshots at anchors, first token, grammar, speculative rounds or plain steps, stop strings, timing, log line) | `core/serve/engine.rs`: `Engine<M>::generate` |
| 961-1015 | adaptive draft vocabulary rebuild and admin jobs | `core/serve/engine.rs`; the device regather goes through the trait `DraftVocab` (4.4) |
| 1035-1239 | slot phases, `ActiveSlot`, `process_emitted`, `publish_telemetry` | `core/serve/sched.rs` |
| 1241-1586 | `finish_slot`, `prepare_active_slot`, victim pick, swap out and in, recompute | `core/serve/sched.rs` |
| 1588-2538 | `run_multi`: admission, solo-slot path (prefill, eval-last, speculative round, plain step), multi-slot path (SRPF prefill, batched round, batched step), fatal error path | `core/serve/sched.rs` (`Engine<M>::run_multi`) |
| 2541-2810 | `serve()`: load, draft head, adaptive vocabulary start, `Spec`, `BatchSpec`, snapshot pool allocation, `/stats` cfg, the single-slot loop | load part stays in the model glue; the loop goes to `Engine<M>::run_single` |

Traits (all in `src/core/serve/`; the model implements them, the engine is generic and monomorphised, so there is no
`dyn` and no extra call in the per-round path):

- `PromptKv: SlotState + Decode` (`cache.rs`): the paged KV pool and the regions the cache copies. Methods: `paged`,
  `ctx`, `reset_all`, `ensure_pages`, `available_pages`, `total_pages`, `paged_stats`, `slot_page_counts`,
  `slot_reclaimable_pages`, `slot_pages_snapshot`, `has_prefix`, `lookup_prefix`, `register_full_pages`, `match_prefix`,
  `copy_page_buf`, `kv_regions_with_tail`. Each one is the existing inherent method of `Q4`, forwarded with `#[inline]`.
  The old `KvLayout` of section 2.2 is this trait plus `SlotState`: a model with a paged pool returns the pool, a model
  without one returns `paged() == false`.
- `ServeModel: PromptKv + Decode + SpecDecode + DeviceSampling + DraftVocab` (`engine.rs`): `NAME`, the chat/prep type,
  the speculative driver type, the three prefill entry points, `read_tok`, `ingest_last_tok`, the batch-spec draft count
  and the model switches that the engine reads once (`ServeOpts`: last-token-by-decode, admission guard, decode steps per
  chunk, test limit).
- `ServeSpec<M>: SpecRound<M>`: the host-side view of the round driver (draft count, last draft count, n-gram state,
  draft head access, policy text, `BMAX`).
- `ServePrep`: `gv()` (grammar vocabulary), `tool_token()` (the token that the forced-call test hook uses), `push_text()`.
- `DraftVocab: SpecDecode` (`core/spec/dvocab.rs`): `draft_prompt`, `draft_set`, `draft_set_base` (device regather).
- `DeviceSampling` gets `sample_first_slot`, `sample_pre`, `sample_tok`, `set_hist_slot`; the slot-0 forms are provided
  methods (they are exactly what the Qwen4 inherent methods do).
- The batch drivers are method generics (`run_multi<B: BatchStep<M>, S: BatchRound<M>>`), not associated types.

Generic versus model:

- Generic: policies, snapshot pool, host cache, swap and recompute, admission and SRPF scheduling, prefill-chunk
  interleave, stop strings, grammar fix-up and roll-back loop, telemetry, `/stats` numbers, the single-slot loop, the
  adaptive draft-vocabulary driver.
- Qwen4: load and the allocation order (kept in the glue, so the sizes and the order do not change), the draft head and
  `Spec` construction (tool-call depth `XTX_Q4_TCDEPTH`, `with_policy`, `with_ngram`), the PLE host gather (inside
  `Decode`), the chat setup and tool grammar, the `XTX_Q4_*` switches, and the `/stats` `cfg` content.

Dispatch points: `Engine<M>` methods are generic (static). `dyn` stays at `Eng` (HTTP handler to engine, per request)
and at `Shared::chat`. The model switches are read once into `Engine` fields (`ServeOpts`); they were `OnceLock` reads
per request or per admission step before, so this removes reads and adds no call.

Bit-exact rules for this phase: every moved function keeps its statements and their order; only receivers change
(`self.m` stays `self.m`, `self.snaps` becomes `self.pc.snaps`). No GPU call is added, removed or reordered, no buffer
is allocated at another time or with another size, no scheduling decision changes. A step that cannot keep this stays in
the model glue and is listed under "Deviations" below.

Status (branch `p4-serve`, 2026-12-20): steps 4.1 to 4.4 are done with CPU evidence only (G0 per commit: build, no
cargo warning, Tier 0 with 75 passed and 9 ignored, kernel resources and code hash identical for all 2284 kernels, weight
layout identical, model lint not up). Step 4.5 (workspace) is not done. **The GPU gates (identity, all trace runs including
the server run, KL, MTP suite with the server identity, `batch-test --stress-swap`, quick A/B and the load A/B) are pending.**
Commits, in order: design section; 4.1 policies to `core/serve/policy.rs`; 4.2a `core/serve/cache.rs` (`PromptCache`,
`PromptKv`); 4.2b `core/serve/engine.rs` (`Engine<M>`, single-slot path, `ServeModel`, `ServeSpec`, `ServePrep`);
4.2c `core/serve/sched.rs` (multi-slot scheduler); 4.3 `core/serve/boot.rs` and arch/family from the entry; 4.4
`adapt::start_from_args` and the `DraftVocab` trait.
- The old `serve.rs` (3057 lines) is now 340 lines of Qwen4 glue (chat setup `Q4PrepCtx`, the load sequence of `serve()`)
  plus `serve_impl.rs` (the trait impls, 100 lines). `core/serve/` holds the rest: engine 530, sched 1480, cache 550,
  policy 320, boot 60 lines.
- Hot path: the per-token and per-round drivers did not move (`Decoder::step`, `Spec::round`, `BatchDecoder::step_opt`,
  `BatchSpec::round` have the same machine code size as on `main`: 1142, 16370, 3704, 6762 bytes). The scheduler and
  `generate` are generic and monomorphised for `Q4`; no `dyn` was added. The scheduler code is host code between rounds.

Deviations from the design above (each one is on purpose):
- Snapshots and the host cache are one commit (4.2a), not two: a snapshot victim is spilled to the host cache and a host
  restore refills a snapshot slot, so the two cannot be separated without a back reference.
- The single-slot and the speculative path are one commit (4.2b): `generate` runs speculative rounds inline; the batched
  speculative rounds are inside `run_multi` (4.2c). The order is by file, not by subsystem. Each commit compiles and keeps
  the text of the moved statements.
- There is no optional-capability layer (`Caps`) yet: `ServeModel` requires `SpecDecode`, `DeviceSampling` and
  `DraftVocab`. A model without speculative decoding implements them with `has_mtp() == false`, a stub round driver and no
  draft head. Making them optional needs the second model (P6) to show the right shape.
- `KvLayout` is `PromptKv` + `SlotState`; a model without a paged pool returns `paged() == false` and the old contiguous
  path of the cache runs (not exercised by Qwen4: the server always uses the pool).
- The load sequence stays in the model (`serve()` in `qwen4/serve.rs`, 130 lines): the order and the sizes of the
  allocations are part of the VRAM plan and the launch trace. The generic parts of it are helpers (`boot.rs`,
  `adapt::start_from_args`).
- `http.rs` and `stats.rs` still hold Qwen4 words (flag help text, `q4text`, `q4_prefix`, `nd_q4`): they are part of the
  request types and the help text, not of the engine. Lint: http.rs 14 lines, stats.rs 2.
- The telemetry block of `/stats` exists twice (single-slot loop and `publish_telemetry`), as before.
- `tools/model_lint.sh` still scans `src/models/qwen4/serve.rs` (29 name lines, all glue). Dropping that exception would
  lower the numbers by redefinition, so it stays until the end of the refactor.
- Model lint (names, constants, imports): before P4 363, 70, 0; after 325, 60, 0.

- [x] **4.1** Move the pure policies at the top of `server4.rs` (admission `48-80`, snapshot dominance and victim
  selection `81-143`, host eviction planner `144-175`) to `core/serve/` with their unit tests (`server4.rs:2796+`).
  *Exit:* G0. 0.5 d, L.
- [x] **4.2** Split `Engine4` (`server4.rs:268-1023`, `1230-2529`) into a generic `Engine<M>` (request loop, slot
  phases, prefix match, snapshots and host cache over `SlotState`/`KvLayout`, prefill-chunk interleave, stop strings,
  telemetry) and a thin `qwen4::serve` glue (draft head, PLE pipe, tool-depth policy `XTX_Q4_TCDEPTH`, the MTP
  specifics). This is the largest and least mechanical step. Do it in 4 to 6 commits, ordered by subsystem: snapshots →
  host cache → single-slot path → multi-slot path → speculative path. *Exit per commit:* G0 + server trace (0.7) + the
  `mtp_server_check` identity. Phase end: G2. 4 to 6 d, **H**.
- [x] **4.3** Registry-based `serve` (`server.rs:870`): `lookup(&g)?.serve(&args)`. `/stats` `cfg.arch` comes from the
  entry. 0.25 d, L.
- [x] **4.4** Adaptive draft vocabulary: the ranking (`adapt.rs`, `dvocab.rs`) to `core/spec/`, the device regather behind
  `DraftVocab`. 0.5 d, L.
- [ ] **4.5** (D2, not done in this round, by decision) Optional: convert to a Cargo workspace (`xtx-core`, `xtx-models`, `xtx`). Cross-crate calls of small
  non-generic functions need `#[inline]` or `lto`. That changes host codegen globally, so it gets a full A/B (G2). 1 d, M.

#### P5 — kernel tree (4 to 6 days, one or two GPU windows; most checks GPU-free)

Status (branch `p5-kernels`, 2026-12-20): 5.1 to 5.5 done, no GPU used. Every commit keeps all 2284 kernel code hashes and
resource rows identical, the weight layout hash identical and Tier 0 green (75 passed, 9 ignored). The launch trace and the
identity hash cannot change by construction (same kernels, same arguments, same code); the GPU gates in 5.6 prove it.

Deviations and open points:

- **`q4_argmax_rows_mb` stays in `q4.hip`.** When it left `q4.hip`, the code of 12 other `q4` kernels changed (`q4_mixer*`,
  `q4_hc_pre_down`, `q4v_idx_scsel_b1..b5`; one `s_delay_alu` moved, +4 bytes of code). The cause is not understood (the
  removed kernel holds a lambda; the other three moved kernels are neutral). The step is not a pure move for this kernel, so
  the rule of 4.3 applied: the kernel stays, the other argmax and sampler kernels moved. Its host loader reads the `q4` object.
- **Attention templates keep their literals.** `lib/attn.h` holds the flash-attention templates, the KV cache helpers and the
  merge template as they were. Head dim 256 and 16 query heads are literals in the code, not template parameters, because
  turning them into parameters is a rewrite that the code hash must prove kernel by kernel. A model with other shapes needs
  that rewrite (P6 decides). `models/qwen4/attn_q4.hip` instantiates the kernels under the old names (so "instantiated at
  D=256, NH=16" is true by the literals, not by arguments).
- **`q4b_up_mix`, `swiglu_b` and the f16-input copies stay in the model.** They use Qwen4 shapes (`DE 2048`, 4 streams,
  `Q4P_*`), so they live in `models/qwen4/prefill_q4.hip`, not in `core/gemm.hip`.
- **`lib/gemm.h` and `lib/attn.h` hold templates and macros, not instantiations.** The instantiation lines
  (`XTX_FOR_TYPES(GEMM_KERNELS)` and so on) are in `core/gemm.hip`; the kernel macros of the attention are in `attn_q4.hip`.
- `ld_dev` (device-coherent load) moved to `lib/wave.h` because `q4.hip` and `sample.hip` both use it.
- New code object stems: `gemm`, `attn_q4`, `prefill_q4`, `sample`. The reference `tools/ref/kernel_resources.json` was
  rewritten after the last move (keys follow the objects, hashes identical).
- Lint: see 5.5. Before P5: 325 name lines, 60 constant lines in 41 files (the mixed kernel files counted). After P5:
  `kernels/lib` and `kernels/core` 0 and 0 (3 allow-listed kernel names); 249 and 24 in total (`src/core` 218 and 22; the kernel
  files that moved into `kernels/models` are no longer scanned, and the quantisation type names `q4_k` are no longer counted).

- [x] **5.1** `kernels/build.list` and the build/Docker loops read it. Object stems stay the same at first (`q4`,
  `prefill`, `big4`, `paged`, `gemv`, `gemv_nt`, `dequant`, `prof`), so resource keys do not change. *Exit:* code hash
  identical for all kernels. 0.5 d, L. Done (`kernels/build_kernels.sh` compiles the list; `build.sh` and the Dockerfile call it).
- [x] **5.2** Move files into `kernels/lib`, `kernels/core`, `kernels/models/qwen4` with the same stems and flags; Rust
  loads `kernels/<stem>.hsaco` as before (output location unchanged). *Exit:* code hash identical. 0.5 d, L. Done. The build
  adds the include path `-Ikernels` (no code change).
- [x] **5.3** Split `prefill.hip` (`-mllvm` trackers flag on the whole file): GEMM/f32 GEMM/`q8x_quant`/i8 GEMM →
  `core/gemm.hip`; attention templates → `lib/attn.h` + `models/qwen4/attn_q4.hip` instantiated at D=256, NH=16; GDN, MoE
  grouping, HC → `models/qwen4/prefill_q4.hip`. All three keep the trackers flag. Rust loads three modules instead of one
  (`PK::load_cfg`, `prefill.rs:206`). *Exit:* code hash identical per kernel (with `--rename prefill:X=gemm:X`), trace
  identical, quick A/B. 1.5 d, M. Done for the code hash (426 kernels, name matching of `kernel_resources.py`); trace and quick
  A/B wait for the GPU window.
- [x] **5.4** Sampler and argmax out of `q4.hip` into `core/sample.hip` (no trackers flag, as `q4.hip`). The paged
  multi-slot variants (`sample_b_ms`, ...) stay in `paged.hip` because they read Qwen4's `BatchMeta` layout. *Exit:* code
  hash identical. 0.5 d, L-M. Done, except `q4_argmax_rows_mb` (see the deviations).
- [x] **5.5** Lint in enforce mode for `kernels/core`, `kernels/lib`, `src/core`. 0.25 d, L. Done: `tools/model_lint.sh
  --enforce` (used by `tools/test_all.sh --lint`). `kernels/lib` and `kernels/core` must have 0 lines; `src` files must not go
  above `tools/ref/model_lint.txt` and a new file must have 0. `src/core` is not at 0 (218 name lines and 22 constant lines remain, see the
  baseline), so for `src` the enforce mode is a ratchet, not a zero check.
- [x] **5.6** Phase gate G2 (GPU windows run by the owner of the machine). Expected: identity `8567fea1`, "TRACE IDENTICAL"
  Done: identity 8567fea1, 7 traces identical, KL 0, MTP suite, server check, quick and full A/B within noise, load A/B over 5 rounds (c1, c2, c5 within 1 %; c3 has two modes, prefix-cache hit or miss, in both builds).
  for all runs, quick A/B within noise (the GPU code is byte-identical, so only the host loads of three more code objects can
  show, at start-up).

#### P6 — validation model (5 to 10 days; see section 5)

The design, the core additions and the order of the work are in section 10.

- [x] **6.1** Download the validation GGUF and build its references with llama.cpp (`LLAMA_BIN`): greedy text, logits for
  KL, tokenizer cases, template cases. Done (stage 1, section 10.10).
- [ ] **6.2** `models/dense/` with its tensor map, plan, decode/prefill recording through core GEMV/GEMM and
  `lib/attn.h` instantiated at its head dim, `ChatFormat`, and the pre-tokenizer it needs (`tokenizer.ggml.pre`).
  Stage 1 done: tensor map, plan, `ChatFormat`, pre-tokenizer, core additions C1 to C3. The attention is new dense
  templates, not `lib/attn.h` (section 10.5, C7). Decode and prefill are stage 2.
- [ ] **6.3** Proof: `git diff --stat` of the P6 branch touches only `models/dense/**`, `kernels/models/dense/**`,
  `kernels/build.list` (one line), `models/mod.rs` (one line), tests and docs. Any other change is an abstraction bug: fix it
  in the core in a separate commit that passes Qwen4 G1 first.
- [ ] **6.4** Qwen4 G2 after the merge (Qwen4 must not move).

### 4.3 Steps that are not bit-exact

All refactor steps are bit-exact by design. Known exceptions:

| Step | What changes | Treatment |
|---|---|---|
| 1.4 draft-vocab prompt rendering | the adaptive draft vocabulary sees Qwen4-rendered prompts | output identical by construction (verify uses the full head); check `mtp_gate` tf (must be unchanged) and server `a3` acceptance (information) |
| 1.4 `/apply-template` fix | endpoint output | intended fix; server tests; note in the commit |
| 1.3 removal of switches | non-default behaviour disappears | default trace identical; document the removed switches |
| 4.5 workspace + LTO | host codegen | trace identical, full A/B |
| any kernel step where the code hash differs only in code-object-relative bytes | none functionally | compare normalised disassembly; if it differs, the step is not a pure move: stop |

If a step meant to be bit-exact gives a different identity hash: stop and bisect (6.3). Do not update a reference inside
a refactor phase. A reference is updated only by a commit whose purpose is to change behaviour. Such a commit is outside
the refactor and has its own KL and MTP evidence.

### 4.4 Rollback

Every step is one or a few commits on a refactor branch (`refactor/pN-...`), rebased on `main` per phase. Rollback is
`git revert` of the step's commits. The live service keeps running the last released image during the whole refactor. It
is redeployed only after a phase passed G2, and the old image stays tagged for an immediate rollback.

---

## 5. Validation of the abstraction itself

### 5.1 What proves "adding a model does not touch the core"

1. **The P6 diff** (step 6.3) is the primary proof. Only the registry line and `build.list` change outside `models/`
   and `kernels/models/`.
2. **The lint** (5.3) finds no model names or model constants in `src/core`, `kernels/core` or `kernels/lib`.
3. **Qwen4 invariants after P6:** identity hash, trace, code hash and layout hash of Qwen4 stay unchanged when the second
   model is added. This shows that the new model did not influence Qwen4. The reverse, that Qwen4 does not influence the
   new model, follows from the separate files and the lint.
4. **Compiler-enforced direction** (if D2 = workspace): `xtx-core` has no dependency on `xtx-models`.

### 5.2 Second model: recommendation

| Candidate | What it validates | Cost | On disk? |
|---|---|---|---|
| **Llama-3.2-1B-Instruct, Q8_0 or Q4_K_M GGUF** (~1.3 / ~0.8 GB) | the generic path end to end: dense FFN, GQA attention at head_dim 64, no QSA/PLE/HC/MTP; a different pre-tokenizer (`llama-bpe`), template and EOG tokens; llama3 RoPE frequency factors | small model, fast gates (< 2 min), new pre-tokenizer + template + rope factors | **no** |
| Qwen3-0.6B / 1.7B (arch `qwen3`) | dense path; tokenizer/template close to Qwen4 (less proof of chat genericity) | cheaper than Llama (BPE family close) | no |
| Qwen3.8-27B (the real next target) | reuse of GDN/MTP blocks between two models (D5); dense FFN at 27B; memory budget | large; arch name and GGUF availability **not verified** (llama.cpp has a dense hybrid `qwen35` graph that may be the matching one; not checked) | no |
| `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS` (on disk, arch `qwen4exp`) | weight-type genericity of Qwen4 itself: it uses IQ1_M, IQ2_XS, IQ2_XXS, Q5_K, which are **not** in `QUANT_TYPES` (`qk.rs:36`); BF16 for 78 tensors; split 2 (PLE) is missing | needs 4 new quant types in the core library (a legitimate core change: quant registry) | yes (split 1 only) |

**Recommendation:** first Llama-3.2-1B (Q8_0: the types are already supported, so no core quant work). It exposes the most
hidden Qwen assumptions (tokenizer, template, RoPE, head_dim, no recurrent state, no speculative capability). Then
Qwen3.8-27B as the real target. Keep the GSQ-RCO file as a later quant-library exercise.

Downloads needed: the validation GGUF (~1.3 GB). Its llama.cpp references come from the `LLAMA_BIN` build that exists on
this machine. If `llama-bpe` pre-tokenization or llama3 rope factors are missing in xtx, they are core additions (pre-tokenizer
registry, rope variants in `lib/`), which is expected for a first non-Qwen model.

### 5.3 Minimum test assets per model

| Asset | File | Made by |
|---|---|---|
| model description (hparams, tensor map) | `tests/ref/<model>_model.json` | `XTX_REGEN_REF=1 cargo test model_description_fixture` (generalise the existing test) |
| weight layout hash | `tools/ref/<model>/weight_layout.json` | step 0.4 tool |
| greedy identity reference (prompts rendered with the model's template) | `tools/ref/<model>/ident_gate.ref` | `ident_gate.sh --model-profile <model> --update` |
| KL reference vs llama.cpp and vs itself | `tools/ref/<model>/kl_ref.json` | `kl_gate.sh capture` |
| perf baseline | `tools/ref/<model>/perf_baseline.json` | `perf_gate.sh --write-baseline` |
| kernel resources + code hash (its own objects) | `tools/ref/kernel_resources.json` (shared file, keys per object) | `kernel_resources.py write-baseline` |
| launch trace | `tools/ref/<model>/launch_trace.json` | `trace_gate.sh capture` |
| tokenizer and template fixtures | `tests/ref/<model>_tokenizer_cases.json`, `<model>_chat_cases.json` | `gen_text_fixtures.py` |

The tools need a **model profile**: today they hard-code `XTX_Q4_MODEL` (for example `tools/ident_gate.sh:43`,
`bench_suite.sh:17`), `--ple on`, `--mtp`, and the `q4 mtp2 round` focus label (`trace_compare.py:36`). Add
`tools/profiles/<model>.sh` (model path, generate flags, trace focus labels, which gates apply: no MTP suite for a model
without `SpecDecode`).

### 5.4 Static check (local, no CI)

`tools/model_lint.sh` (bash + grep, runs in G0):

```bash
# fail if a core path names a model or contains a model constant
CORE="src/core kernels/core kernels/lib src/main.rs"
PAT='qwen|Qwen|qwen4exp|XTX_Q4_|\bq4[bv]?_|\bPLE\b|\bple_|\bQSA\b|indexer|hyper.?conn|\bhc_|nextn|\bMTP\b'
CONST='\b(2048|8192|12288|9216|257|260|384|640|520)\b'
grep -rnE "$PAT" $CORE | grep -vFf tools/model_lint.allow && exit 1
grep -rnE "$CONST" $CORE | grep -vFf tools/model_lint.allow && exit 1   # allow-list: GEMM tile sizes, test data
grep -rn 'crate::models' src/core && exit 1                                # dependency direction
```

The allow-list contains exact `file:text` entries with a reason (for example the WMMA tile `GBK 64`, or `2048` as a
`--ub` default in CLI help). Report mode from P0, enforce mode from the end of P5 for `kernels/`, and from the end of P4
for `src/core`.

---

## 6. Performance-protection protocol

### 6.1 Invariants and their tools

| # | Invariant | Tool | GPU | Catches |
|---|---|---|---|---|
| 1 | greedy text identical (`8567fea1`) | `ident_gate.sh` | yes | numerics, logic |
| 2 | launch trace identical | `trace_gate.sh check` (+ new runs of 0.5 and 0.7) | yes | added/removed/moved launches, grid/block/LDS/argument changes, copies, syncs, graph structure |
| 3 | kernel resources unchanged | `kernel_resources.py check` | no | VGPR/SGPR/spills/scratch/occupancy/LDS |
| 4 | speed within noise | `ab_compare.sh` | yes | host overhead, anything the others miss |
| 5 | **code hash identical** (new) | `kernel_resources.py check --code` | no | lost constant folding with equal register counts, changed instruction selection |
| 6 | **layout hash identical** (new) | Tier 0 test / load-time dump | no (Tier 0 with `--model`) | weight placement inside blocks (prefetch ranges such as `pf_range`, `q4model.rs:194`, and padding rows `q4model.rs:643-651` depend on it) |
| 7 | VRAM plan unchanged | `vram_mb` in `perf.json`, `plan_mb` log line | yes | buffer growth |

Invariants 1 to 3, 5 and 6 together mean the GPU does the same work with the same code on the same data layout. Then a GPU
regression is not possible, and only the host side remains, which invariant 4 and the profile gate cover.

### 6.2 What today's tooling does not cover, and what to add first

| Gap | Why it matters | Add before | Addition |
|---|---|---|---|
| multi-slot graphs (`BatchDecoder`, `BatchSpec`, `*_ms` kernels) | the trace run is one `decode-bench` process, single slot (`docs/TESTING.md` "Launch trace") | P3.3 | trace run of `batch-test --np 3` (0.5a) |
| sampled path (`sample_b`, `mask_logits`, penalties) | not in the trace, not in Tier 1 ("Not in Tier 1: the sampled (non-greedy) path", `docs/TESTING.md` §Tier 1) | P3.3 | sampled `batch-test` trace (0.5a); `q4-sample-test` in G1 |
| n-gram verify graphs (forced drafts, up to 7 drafts) | `decode-bench` has no n-gram drafts | P3.3 | trace run of `generate` with n-gram (0.5b) |
| PLE-off single-graph decode | the trace uses PLE on | P3.2 | `decode-bench --ple off` trace (0.5c) |
| server scheduler, snapshots, host-RAM cache, swap, admission | only the end-to-end `mtp_server_check` identity | P4 | server trace (0.7); keep `--stress-swap` of `batch-test` in G2 |
| grammar fix-up / rollback path | server only | P4 | `mtp_server_check` tools category + a Tier 0 replay test of `spec_fixup` decisions |
| adaptive draft vocab regather | server only, changes acceptance only | P4.4 | `mtp_gate` server mode `a3` acceptance as information |
| weight placement | trace does not record addresses | P2.5 | layout hash (0.4) |
| kernel code without resource change | resources may stay equal while code changes | P1 | code hash (0.3) |

### 6.3 Cadence, failures, bisecting

- **Per commit:** G0 (no GPU, about 1 minute plus build). An agent can run it without stopping the live service.
- **GPU windows:** the user stops the live service. Run G1 on the newest commit of the batch: at most 3 to 4 commits per
  window in P1 to P3 and P5, and 1 to 2 commits in P4. Aim for one or two windows per working day.
- **Phase end:** G2 against the reference tree (`out/reftree` at `5d959ea`, or at the previous phase merge).
- **On failure:**
  1. Run the failing check once more (A/B and perf only. Trace, identity, resources and code hash are deterministic).
  2. Code hash or resources: the report names the kernel. Look at the diff of the commit that touched its file.
  3. Trace: `trace_compare.py` names the segment, kernel and argument. A change only in the run stream (graphs identical)
     means a different number of rounds, so the numerics changed. Run the identity gate.
  4. Identity: the gate prints the changed prompts. Bisect.
- **Bisect:** every commit builds (G0 per commit makes that true). Make build trees per commit with
  `git worktree add --detach out/bisect-<sha> <sha>` and bisect with the cheapest discriminating check: code hash (no GPU)
  → trace (1.5 min) → quick identity (2.5 min) → quick A/B (6 min). `trace_gate.sh check --ref-tree` compares two trees
  directly.
- **Never** update a reference inside the refactor to make a gate pass (`docs/TESTING.md` "Before you merge a change").

---

## 7. Risks and open questions

### 7.1 Decisions for the user (with recommendations)

| # | Decision | Recommendation |
|---|---|---|
| D1 | Trait granularity: coarse (the model records its whole step) or fine (a generic executor of block kinds) | **Coarse.** Fine-grained blocks would break Qwen4's cross-block fusions or need escape hatches. Offer reusable helpers (`lib/attn.h`, core GEMV/GEMM, a reference dense decoder in `models/dense`) instead. |
| D2 | Modules + lint now, or a Cargo workspace from the start | **Modules + lint in P2 to P4, workspace as optional step 4.5** after the boundaries are stable. That avoids cross-crate inlining questions while code is still moving. |
| D3 | Remove legacy `XTX_*` branches before moving code | **Yes, for a list the user approves.** For example `XTX_Q4_FUSE=0`, `XTX_Q4_HCPF=0`, `XTX_Q4_IDXT=0`, `XTX_Q4_PREFILL=layer`, `XTX_NOFUSE`, `XTX_OPT4_OFF`, `XTX_NT`, and the non-WY GDN scan if not used for A/B. Keep tuning knobs (`XTX_Q4_PFSEL`, `XTX_Q4_MOEBM`, `XTX_Q4_QSASPLIT`, ...). Less code to move, same default trace. |
| D4 | Validation model | **Llama-3.2-1B-Instruct Q8_0** (~1.3 GB download), then Qwen3.8-27B. Qwen3-0.6B is the cheaper fallback, but it proves less about chat genericity. |
| D5 | GDN/MTP sharing for Qwen3.8 | **Shared family components only when a second user exists** (`models/common/qwen_hybrid/`, kernels as templates with `-D` shape constants per model). The Qwen4 code hash must stay identical when Qwen3.8 is added, so "no influence" is proven per kernel. Copying the code is the fallback if a template would change Qwen4's ISA. |
| D6 | GPU gate cadence (every GPU gate stops the live service) | **Batched windows:** G0 per commit, G1 per 1 to 4 commits, one or two windows per day, G2 per phase. Alternative: a second GPU, or a pause of the live service during P4. |

Not a decision, but fixed by this plan: kernel names, CLI command names and flags, profiler role strings and segment
labels (`decode step A`, `q4 mtp2 round`, `prefill ub 2048 d0`) stay unchanged, because the gate tools and the
reference-tree comparisons depend on them.

### 7.2 Honest uncertainty

- **Dead-kernel list** comes from name grep over `src/`, `tools/` and the trace reference. Names built with `format!`
  (for example `gemv*`, `q4v_idx_scsel_b{b}`) can hide a use. Step 1.1 removes kernels in small groups. A kernel looked up
  at load fails at once; a lazily looked-up one (the GEMV map in `qk.rs:140`) could fail only on a rare path. The multi-slot
  and server gates reduce this risk.
- **Code-hash determinism across file moves** is expected (all device code is inlined into each kernel), but I did not
  verify it. Step 0.3 proves it on an unchanged build. Step 1.2 is the first real test. The fallback is normalised
  disassembly.
- **`batch-test` and server trace determinism** (0.5a, 0.7) is not verified. Timing-dependent scheduling may change step
  counts. Then only the captured graphs and per-segment counts can be compared.
- **P4 effort** is the weakest estimate. I read the top of `server4.rs` (policies, `Q4PrepCtx`, `Engine4` fields) and the
  `impl Q4` calls it makes. I did not read `server4.rs:1230-2529` (the slot loop) line by line.
- **I did not read** the inside of `Spec::round` (`q4spec.rs:1399-1577`), the `BatchSpec::round` body, `prefill_b_slot`
  (`q4model.rs:1795-2352`), or most kernel bodies. The constant inventory comes from grep and the `#define` lines, so
  comments are counted too.
- **Qwen3.8-27B:** arch name, GGUF availability, tensor names and whether its GDN/MTP equal Qwen4's are not verified.
- **No GPU was used** for this plan. The performance numbers come from `README.md`, `docs/TESTING.md` and
  `tools/ref/perf_baseline.json`.

---

## 8. Timeline and first step

### 8.1 Timeline (agent-assisted, one person approving GPU windows)

| Phase | Working days | Calendar (with gate windows) | Cumulative |
|---|---:|---|---|
| P0 tooling + baseline | 2.5–3.5 | week 1 | 1 wk |
| P1 dead code | 2–3 | week 1–2 | 2 wk |
| P2 moves, constants, options, plan | 3–4.5 | week 2–3 | 3 wk |
| P3 traits, Decoder, drivers, CLI, chat | 5–7 | week 3–5 | 4.5–5 wk |
| P4 server / scheduler | 6–9 | week 5–7 | 6.5–7 wk |
| P5 kernel tree | 4–6 | week 7–8 | 7.5–8.5 wk |
| P6 dense validation model | 5–10 | week 8–10 | 8.5–10.5 wk |

P0 to P5 (Qwen4 fully behind the abstraction, no second model): **about 5 to 8.5 weeks**. With P6: **7 to 10+ weeks**.
The range comes mostly from P4 and from the number of GPU windows available per day.

### 8.2 First two days

Day 1
1. Make the reference tree at `5d959ea` and build it (0.2).
2. GPU window 1: `ident_gate.sh` on `5d959ea`. If it gives `8567fea1`, make that
   reference the default and fix `docs/TESTING.md` (0.1). Run `trace_gate.sh det` and `capture`, and `ab_compare.sh
   --quick` of the tree against itself (records the A/B noise floor).
3. Add the code hash and the rename map to `tools/kernel_resources.py` (0.3). Prove that two clean builds give identical
   hashes.

Day 2
4. Layout dump and hash (0.4), reference written.
5. `tools/model_lint.sh` in report mode (0.6). Save today's violation count as the progress metric
   (the target is 0 in `src/core` and `kernels/{core,lib}`).
6. Start the trace extensions (0.5): `--ple off` decode and the n-gram `generate` run first, because they are deterministic.
   Then the `batch-test` run.
7. Get decisions D1 to D6 from the user, then start P1.1 (dead `model.h` kernels). The code hash proves it without a GPU.

## 9. Decisions (taken)

D1 coarse traits; D2 modules plus a grep lint (workspace optional at the end of P4); D3 remove the legacy switches before moving code and keep the tuning knobs; D4 Llama-3.2-1B-Instruct Q8_0 first, then Qwen3.8-27B; D5 shared family module for GDN/MTP only when a second user exists; D6 no-GPU checks on every commit, GPU gate every 1-4 commits, full gate per phase. Identity reference: `tools/ref/ident_gate.ref` now holds `8567fea1` (the old `e61f4aad` file is replaced).

## 10. P6 design: a dense model behind the model interface

Status (branch `p6-dense`, 2026-12-21): stage 1 (no GPU) done: references, core additions C1 to C3, `models/dense`
(hyper-parameters, tensor map, weight plan, chat format, `dense-check`, `dense-chat`). Stage 2 (2026-12-21): steps 2.1 to 2.4 and 2.6 done
and checked on the GPU. Tier 1 of the dense kernels passes (worst values in docs/TESTING.md). The eager forward of
Llama-3.2-1B-Instruct-Q8_0 (273 tokens, logits of the last 64 positions) against the llama.cpp CPU reference: KL mean
0.00062, max 0.0024, top-1 63 of 64 (98.4 %), NLL 3.2521 -> 3.2547. The one different top-1 (position 22) is a near tie
in the reference: its top-1 / top-2 gap is 0.006 logits. The engine layout from the device addresses equals the plan
(hash e198ce1fd37219c4). Step 2.4 (graph decode through the core `Decoder`, `generate`, `decode-bench`): the greedy text of
all 8 reference prompts equals llama.cpp up to the first step with a gap below 0.1, and graph and eager runs give the
same tokens and bit-identical logits. Speed (RX 7900 XTX, no tuning, about 250 launches per step): decode 387 tok/s at
depth 128 (2.58 ms per token, graph replay) and 321 tok/s at depth 2048; prefill as decode steps 387 tok/s. Step 2.6
(batched prefill, stage 2b: the core GEMM through the GEMM-only loader `core/gemm.rs`, `dn_rmsnorm_h`, the causal prefill
attention `dn_attn_pre<D, G>`): against the decode-step prefill KL mean 0.00045, max 0.0015, top-1 62 of 64 (96.9 %);
against llama.cpp KL mean 0.00037. The two different top-1 are near ties: position 2 (gap 0.0005 in the decode-step
logits; the batched top-1 is the llama.cpp top-1) and position 22 (gap 0.006 in the reference). Prefill (median of 3)
17856 tok/s at depth 128 (ub 128) and 11704 tok/s at depth 2048 (ub 512); decode is unchanged (389 / 323 tok/s); the
greedy check with the batched prefill (ub 64) passes, graph = eager. Step 2.5 (C5, tool profile `llama32`): references
in tools/ref/llama32/ (see 10.5 C5). Open item for later tuning: the batched prefill falls to 788 tok/s at 32768 tokens
(6483 at 4096) and decode to 86.6 tok/s: the prefill attention uses 2 splits per token and reads the whole history for
each query. This section is the design of step 6.2. It says what a dense
model implements, what it takes from the core, which core changes it needs, and in which order the work is done.
Section 10.11 lists what is not verified.

### 10.1 The validation model and the long-term target

Validation model: Llama-3.2-1B-Instruct, GGUF `Q8_0` (bartowski). Facts from the GGUF header (read with gguf-py in the dev
container; the 147 tensors and all metadata keys):

| Item | Value |
|---|---|
| `general.architecture` | `llama` |
| layers, hidden size, FFN size | 16, 2048, 8192 |
| query heads, KV heads, head dim (K and V) | 32, 8 (GQA 4:1), 64 |
| RoPE | `rope.dimension_count` 64, `rope.freq_base` 500000, tensor `rope_freqs.weight` (F32, 32 values: 15 x 1.0, 1.651, 3.292, 9.667, 14 x 32.0): the llama3 frequency factors. RoPE type "norm" (adjacent pairs; llama.cpp `LLAMA_ROPE_TYPE_NORM` for `llama`) |
| RMSNorm epsilon | 1e-5 |
| vocabulary, training context | 128256, 131072 |
| LM head | no `output.weight`: the LM head is `token_embd.weight` (tied embeddings) |
| tensor types | all matrices `Q8_0`; norms and `rope_freqs` `F32` |
| weights | 1252.4 MiB (16 x 61.6 MiB per layer, 266 MiB embedding) |
| tokenizer | `gpt2` BPE, `tokenizer.ggml.pre` = `llama-bpe`, 128000 normal and 256 control tokens, BOS 128000, EOS 128009, end-of-generation ids 128001, 128008, 128009 |
| chat template | Llama 3.x: system header with "Cutting Knowledge Date" and "Today Date" (`date_string`, else `strftime_now`), header tokens per turn, `<|eot_id|>`, tools as JSON in the first user message |
| KV per token | 16 layers x 8 heads x 64 x 2 bytes x 2 = 32 KiB (f16) |

Long-term target of the owner: Muse-Glimmer-1.5-30B. It is dense: 52 layers, a cycle of 3 sliding-window layers (window
2048) and 1 global layer, GQA 32:2 (16:1), head dim 128, gated attention (a sigmoid gate on the attention output). Its
vision encoder is out of scope. The design must not block these items:

| Muse-Glimmer item | How the design keeps it open |
|---|---|
| attention type per layer (window or global) | the hyper-parameters hold one `LayerHp` per layer (`window: Option<usize>`); the attention kernels take the window as a run-time argument (0 = global) |
| KV size per layer | the KV layout is a table of per-layer offsets and lengths (`kv_ctx` per layer), not `n_layer x ctx` |
| head dim 128, GQA 16:1 | the dense attention kernels are templates over the head dim `D` and the group size `G`, instantiated per shape that a supported model uses (64/4 for Llama 3.2 1B, 128/16 for Muse-Glimmer) |
| gated attention | a template flag of the attention merge (Qwen4 has the same kind of gate in `lib/attn.h`) |
| per-layer weights that differ | the weight plan works per tensor name; a missing optional tensor is a per-layer flag |

### 10.2 One dense family, not one module per architecture

`models/dense/` is a family module: the reference dense decoder of decision D1. It serves `llama` now. A later dense
architecture (Muse-Glimmer) becomes a second `ModelEntry` of the same module when its graph is a dense decoder with
per-layer options, or a module of its own when it is not. Inside the module, `Hp` describes the model with per-layer
options, and the kernels in `kernels/models/dense/` are templates instantiated at the shapes of the supported models
(compile-time literals, as section 3.1 requires; no shape becomes a run-time argument of a kernel that a model uses at a
fixed shape).

Files of the module:

| File | Content | Stage |
|---|---|---|
| `src/models/dense/mod.rs` | `ENTRY` (arch `llama`, family `dense`, commands, `serve`) | 1 |
| `src/models/dense/hparams.rs` | `Hp` and `LayerHp` from the GGUF metadata, the expected tensor map, `check` | 1 |
| `src/models/dense/weights.rs` | the pure weight plan (blocks, 256-byte aligned copies, matrix descriptors, layout lines and hash) | 1 |
| `src/models/dense/chat.rs` | the Llama 3 template (`render`), the `ChatFormat` impl | 1 |
| `src/models/dense/model.rs` | buffers, KV cache, `Model`, `Decode`, `SlotState` impls, forward recording | 2 |
| `src/models/dense/cmd.rs` | `dense-forward` (logits dump for KL), `generate`, `decode-bench` | 2 |
| `src/models/dense/serve.rs` | the `ServeModel` glue (needs core addition C6) | 3 |
| `kernels/models/dense/dense.hip` | the dense kernels (10.4), one code object `dense` | 2 |

### 10.3 What the dense model implements

| Core interface (`src/core/engine.rs`, `src/core/serve/`, `src/core/chat/`) | Dense model |
|---|---|
| `ModelEntry` | arch `llama`, family `dense`. Commands: `dense-check` and `dense-chat` (stage 1); `dense-forward`, `generate`, `decode-bench` (stage 2; the names `generate` and `decode-bench` also exist in the Qwen4 entry: `find_command` selects the entry from the architecture of the model file, so the tools can call the same command names) |
| `Model::graphs_ok` | true (false in an eager debug mode) |
| `Decode` | `VARIANTS = 1`, `step_plan() = StepPlan { a: 0, hook: None }`, `warmup_variants() = [0]`, `begin_step`: checks the position against the context (no pages in stage 2), `record(0)`: all launches of one step (embedding, 16 layers, final norm, LM head, argmax), no host hook, `set_token` / `set_pos`: host-to-device copies, `logits`, `host_tok` |
| prefill | stage 2a: a loop of decode steps (the decode graph, one token per step). Stage 2b: batched prefill (core GEMM + a prefill attention kernel). See 10.8 |
| `SlotState` | `state_regions_slot` = none (no recurrent state); `kv_regions_slot(slot, pos)` = per layer and per KV head the K and V ranges of the first `pos` tokens; `reset_slot` sets the position and the token to 0 and resets the sampler |
| `PromptKv` (server) | stage 3: single slot, contiguous KV (`paged() = false`), prefix reuse by the generic snapshot code through `kv_regions_slot`; paged KV later |
| `SpecDecode`, `SpecRound`, `DraftVocab` | not implemented (no draft head). The server needs core addition C6 (10.5) |
| `DeviceSampling` | stage 3: the core sampler kernels (`sample_b`, `mask_logits`) on the logits row (n = 128256) |
| `ChatFormat` | `LlamaChat`: Llama 3 template, BOS added by the format (the tokenizer never adds it), `ChatSetup { thinking: false, info: None, grammar: None, q4_prefix: None }`. A request with tools is refused in stage 1 to 3 (the template renders tools, but the tool grammar and the JSON tool-call parser are not written); see 10.9 |

Stub interfaces for speculative decoding: a dense model does not implement `SpecDecode`. The engine keeps
`spec: Option<M::Spec>` as `None`. For this, C6 splits `ServeModel` into the required part (`PromptKv + Decode +
DeviceSampling`, chat side, prefill) and an optional part with a constant `M::SPEC: bool` (as the `Caps` sketch of
section 2.2). For `SPEC = false` the core gives a zero-sized `NoSpec<M>` type that implements `SpecRound` / `ServeSpec`
with unreachable bodies (never built, because the engine branches on the constant). `DraftVocab` becomes an optional
method set behind the same constant. The branches are compile-time constants, so the Qwen4 path is the same code after
monomorphisation; the launch trace of the server run proves it (GPU).

### 10.4 Kernels: what is reused and what is new

| Need | Existing kernel | Generic? | Plan |
|---|---|---|---|
| matrix-vector multiplication, Q8_0 (Q, K, V, O, gate, up, down, LM head) | `core/gemv.hip` `gemv_q8_0_*`, activation quantisation `quantize_q8` | yes: run-time K and rows; `QKernels::default_cfg` selects by type and K only | reuse (K 2048 and 8192, rows 512 to 128256) |
| gate and up in one launch | `gemvfu*` (two matrices, one launch) | yes | optional (speed) |
| matrix-matrix multiplication, Q8_0 (batched prefill) | `core/gemm.hip` `gemm_q8_0_m64/m128`, `_fd`, `_sw` (SwiGLU epilogue) | yes: run-time K, N, M; tile sizes are model-free | reuse in stage 2b |
| argmax of the logits | `core/sample.hip` `argmax_mb` (map and flip null; `pos += 1` on the device) | yes | reuse |
| sampler | `sample_b`, `mask_logits` | yes (run-time n) | reuse in stage 3 |
| dequantisation | `core/dequant.hip` | yes, but the token id must come from the device in a graph | embedding gets its own kernel |
| attention (decode, prefill) | `lib/attn.h` | **no**: head dim 256, 16 query heads, GQA 8:1, a 16x16-tile KV layout and the gate epilogue are literals | new templates (C7) |
| RMSNorm, RoPE, SwiGLU, residual add, embedding, KV store | only fused Qwen4 kernels (`q4.hip`, `prefill_q4.hip`) at Qwen4 shapes | no | new, in `kernels/models/dense/` |

New kernels in `kernels/models/dense/dense.hip` (prefix `dn_`; f32 activations, f16 KV):

1. `dn_embed_q8_0`: token id from device memory, one row of `token_embd` dequantised to f32.
2. `dn_rmsnorm`: `y = x / sqrt(mean(x^2) + eps) * w`, one workgroup per row (llama.cpp order: the norm, then the weight).
3. `dn_rope_kv<D>`: RoPE "norm" (pairs `2i`, `2i+1`) on Q and K with `theta = pos * base^(-2i/D) / freq_factor[i]`, and the
   store of K and V at the position (position from device memory).
4. `dn_attn_dec<D, G>` and `dn_attn_merge<D, GATE>`: split-K flash decode over the f16 cache, one workgroup per (KV
   head, split), the `G` query heads of a KV head together; window as an argument (0 = global).
5. `dn_swiglu`, `dn_add` (or a residual add fused into a GEMV epilogue later).
6. Stage 2b: `dn_attn_pre<D, G>` (WMMA prefill attention, causal, window).

The forward pass of one decode step: `dn_embed` -> per layer [`dn_rmsnorm` -> `quantize_q8` -> 3 GEMV (Q, K, V) ->
`dn_rope_kv` -> `dn_attn_dec` + merge -> `quantize_q8` -> GEMV O -> `dn_add` -> `dn_rmsnorm` -> `quantize_q8` -> 2 GEMV
(gate, up) -> `dn_swiglu` -> `quantize_q8` -> GEMV down -> `dn_add`] -> `dn_rmsnorm` -> `quantize_q8` -> GEMV LM head ->
`argmax_mb`. About 15 launches per layer, 250 per step, in one hipGraph. Fusions (norm + quantisation, gate + up) come after
the first KL pass.

### 10.5 Core additions

Each core addition is its own commit. Each one must keep Qwen4 bit-exact: all Qwen4 kernel code hashes identical
(`kernel_resources.py check --code`), launch trace, layout hash and model lint unchanged or better, `cargo test` green.

| # | Addition | Why a dense model needs it | Qwen4 proof | Status |
|---|---|---|---|---|
| C1 | pre-tokenizer registry: `Pre` (qwen35, llama3), table `PRE_NAMES` (`qwen35`, `qwen4`, `llama3`, `llama-v3`, `llama-bpe`), the llama3 splitter (`unicode_regex_split_custom_llama3`), `bos` / `add_bos` fields, `<|eom_id|>` in the end-of-generation texts | `tokenizer.ggml.pre = llama-bpe`; Llama adds a BOS; `<|eom_id|>` is an end-of-generation token of Llama 3 | host code only; the Qwen4 tokenizer and chat fixtures (Tier 0, with the model) are unchanged; the Qwen4 vocabulary has no `<|eom_id|>` (test) | done (stage 1) |
| C2 | `core/rope.rs`: the llama3 frequency factors (`llama3_freq_factors`) and the RoPE angle step | a GGUF without `rope_freqs.weight` and the check of the tensor against the formula | new file, host only | done (stage 1) |
| C3 | head dim in `KvFmt` (open item of 2.4): `head_bytes_d`, `hsk_d`, `hsv_d` (`head_bytes` is replaced); `hsk` / `hsv` are these at `ATTN_LIB_D` = 256, the layout of `lib/attn.h` | KV sizes at head dim 64 / 128 | host only; the old functions give the same values (Tier 0 test) | done (stage 1) |
| C4 | model default of the KV format | the process default is K f16 + V q8_0 with Hadamard rotations (a Qwen4 tuning). The dense kernels support f16 / f16 first | no change for Qwen4 (its default stays) | done: `KvFmt::from_args_def(a, kq8, vq8)`; `from_args` is `from_args_def(a, false, true)` (Tier 0 test over 9 option lists). The dense model uses f16 / f16 as its default and refuses another format with a clear message. GPU proof: the Qwen4 G1 check |
| C5 | tools for a second model: `tools/profiles/<model>.sh`, `kl_compare.py --vocab`, `ident_gate.sh` / `trace_gate.sh` / `perf_gate.sh` with a profile | the tools hard-code the Qwen4 file, `--ple`, `--mtp`, the vocabulary size 248320 and the trace focus labels | tools only; the Qwen4 references are not touched | done: `tools/profiles/llama32.sh`, `--profile` in the four gate tools (docs/TESTING.md "Tool profiles"). The Qwen4 paths give the same verdicts on the logs of the G1 check (identity, perf compare, trace `--trace`); the dense references (step 2.5 GPU run, 2026-12-21): identity hash 6babcc31 (21 prompts, graph = eager), both trace runs deterministic, KL of the decode-step prefill against the batched prefill at 4096 tokens 0.00081 (top-1 98.4 %), perf baseline pp warm 6483 / 788 tok/s and tg 264.9 / 86.6 tok/s at depth 4096 / 32768 |
| C6 | optional speculative capability of `ServeModel` (see 10.3) | the server requires `SpecDecode + DraftVocab` today | no generic code change; server launch trace identical (GPU) | done, in a simpler form than 10.3: the `ServeModel` bounds stay. `core/spec/nospec.rs` gives `NoSpec` (round driver and `ServeSpec`, construction fails) and `no_spec!(Type)` (`SpecDecode` with `has_mtp() = false`, a no-op `DraftVocab`). The engine already keeps `spec = None` and branches on `has_mtp()`, so the Qwen4 code is not changed. GPU proof: the Qwen4 G1 check |
| C7 | attention templates over head dim and group size | `lib/attn.h` is fixed at D = 256, 16 heads | see below | stage 2 |
| C8 | a core weight plan and upload helper | `Plan` is private to `models/qwen4` (`pub(super)`); dense has its own copy in stage 1 | Qwen4 layout hash identical (Tier 0 plan test with the model, `layout_hash.py`) | later, optional |

C7, the recommendation: do not rewrite `lib/attn.h`. A rewrite of its literals into template parameters must give
identical code for about 400 Qwen4 attention kernels, and the 16x16-tile KV layout and the 256-thread mapping are built
into the code. Write the dense attention as new templates (`kernels/models/dense/attn_dense.h`: `<int D, int G, bool
GATE>`, linear f16 KV layout first). They change no Qwen4 object, so the Qwen4 code hashes stay identical by construction.
Move them to `kernels/lib/attn_gqa.h` when a model outside the dense family uses them (decision D5 applied to kernels). If
the owner wants one attention library, the migration of Qwen4 onto it is a later step with its own code-hash proof.

### 10.6 KV layout

Stage 2: per layer, K and V each `[n_kv_head][kv_ctx][D]` f16, linear (no tiles), one buffer with a per-layer offset
table. `kv_ctx` is per layer: `ctx` for a global layer, `min(ctx, window)` for a window layer (ring index `pos % window`,
Muse-Glimmer). Bytes per layer = `2 * n_kv_head * kv_ctx * D * 2`. Llama 3.2 1B at ctx 8192: 256 MiB; at 131072: 4 GiB.
`kv_regions_slot(slot, pos)` returns `2 * n_layer` ranges (or `2 * n_layer * n_kv_head` when the layout is per head). A
ring layer cannot give a prefix of `pos` tokens when `pos > window`; the snapshot code then saves the whole ring and the
position (stage 3 decides; Llama has no window layer). Paged KV (`PAGE_TOKENS = 64`) and q8_0 KV come later; q8_0 needs the
template and the rotations of C7.

### 10.7 Weight plan

Tensor names of the GGUF (per layer `blk.N.`): `attn_norm` F32 [2048], `attn_q` Q8_0 [2048, 2048], `attn_k` and `attn_v`
Q8_0 [2048, 512], `attn_output` Q8_0 [2048, 2048], `ffn_norm` F32 [2048], `ffn_gate` and `ffn_up` Q8_0 [2048, 8192],
`ffn_down` Q8_0 [8192, 2048]. Global: `token_embd` Q8_0 [2048, 128256], `output_norm` F32 [2048], `rope_freqs` F32 [32],
optional `output` (absent here: tied). Shapes are GGUF order (`[row length, rows]`).

Plan (pure function of the GGUF tensor table, the hyper-parameters and the load configuration, no GPU): one VRAM block per
layer in the tensor order above, each copy at a 256-byte aligned offset; one head block (`output_norm`, `output` when
present); one `token_embd` block (also the LM head when tied: no second copy); one block for the global F32 tensors
(`rope_freqs`). The plan writes layout lines in the format of `tools/layout_hash.py` (`B`, `C`, `M` lines) and an FNV-1a
layout hash; the Tier 0 test with the model compares the lines and the hash with `tests/ref/llama32/model.json` (19 blocks,
1252.4 MiB, hash `e198ce1fd37219c4`). A matrix type without
a GEMV kernel (`QType::kname` is None) is an error of `check`.

### 10.8 Prefill

Stage 2a: prefill is a loop of decode steps through the captured decode graph (one token per step, the argmax of the
intermediate steps is not used). It is slow (about the decode speed), but it uses no new kernel, and its logits are
the reference of the batched path. For a 1B model, 1000 tokens take less than 2 s. Stage 2b: batched prefill in chunks
of `ub` tokens: `dn_rmsnorm` over T rows, the core GEMM (`gemm_q8_0_*`, f16 activations), `dn_rope_kv` over T
tokens, `dn_attn_pre<D, G>`, the SwiGLU epilogue GEMM. The KL against stage 2a must be within the f16-epilogue noise
(KL < 0.002).

### 10.9 Chat format and tokenizer

The Llama 3 template is written by hand in `models/dense/chat.rs` (the same method as Qwen4): system message (trimmed),
"Cutting Knowledge Date: December 2023", "Today Date: " + `date_string` (from `chat_template_kwargs`, else today as
`%d %b %Y`, as llama.cpp's `strftime_now`), tools in the first user message (`tools_in_user_message`, default true) or in
the system message, assistant tool calls as `{"name": ..., "parameters": ...}`, tool results under the `ipython` header
(strings as JSON strings), `developer` as `system`, a trailing assistant message as a continuation (content not trimmed,
no `<|eot_id|>`), the generation prompt. Prompt tokens = BOS + the tokens of the text (special tokens parsed). The tests
compare text, generation prompt, token ids and the grammar prefill tokens with llama.cpp upstream for 20 request bodies.
The tool grammar (lazy, triggers `{"name":` and `{"type": "function",`) and the JSON tool-call parser are a later stage
(the output parser of the core is not pluggable yet, see 10.12).

### 10.10 Test assets (section 5.3)

| Asset | File | Made by | Status |
|---|---|---|---|
| tokenizer cases (59 texts: the Qwen4 texts and 21 llama-bpe cases), BOS, EOS, end-of-generation ids | `tests/ref/llama32/tokenizer_cases.json` | `tools/llama32/gen_fixtures.py` (llama.cpp upstream oracle, CPU, vocabulary only) | done |
| chat cases (20 bodies, 1 error; fixed `date_string`) | `tests/ref/llama32/chat_cases.json` | same | done |
| greedy text (5 chat prompts, 3 raw prompts, 64 tokens, top-1/top-2 gap per step) | `tools/ref/llama32/greedy_ref.json` | `tools/llama32/gen_refs.py` (`LLAMA_BIN`, CPU, `tools/llama_ref.sh gen`) | done |
| teacher-forced logits (273 tokens, last 64 positions: top-1, top-5, NLL) | `tools/ref/llama32/kl_ref.json`; full logits local in `out/dense_ref/kl/` | same (`tools/llama_ref.sh run`) | done |
| model description (hyper-parameters, tensor map, layout hash) | `tests/ref/llama32/model.json` | `XTX_REGEN_REF=1 cargo test llama32_model_description` | done |
| identity reference of xtx, KL of xtx, perf baseline, launch trace, kernel resources of `dense` | `tools/ref/llama32/*`, `tools/ref/kernel_resources.json` | the gate tools with a profile (C5) | stage 2 |

The greedy reference has steps with a small top-1/top-2 gap (0.011 to 0.14 logits). A correct GPU build can choose the
other token there. So the stage 2 check against llama.cpp is: KL and top-1 agreement on the teacher-forced logits, and
the greedy text equal up to the first step with a gap below 0.1; the identity gate of xtx compares xtx with itself.

### 10.11 Work order

Stage 1 (no GPU, this branch): (1) this design; (2) references; (3) C1 pre-tokenizer registry; (4) C2 RoPE factors;
(5) C3 head dim in `KvFmt`; (6) `models/dense`: hyper-parameters, tensor map, weight plan, registry line, `dense-check`;
(7) Llama 3 chat format, `dense-chat`; (8) test documentation.

Stage 2 (GPU kernels and the forward pass; every step also runs the full no-GPU set):

| Step | Work | GPU check |
|---|---|---|
| 2.1 | `kernels/models/dense/dense.hip` with `dn_embed`, `dn_rmsnorm`, `dn_rope_kv<64>`, `dn_swiglu`, `dn_add`; one line in `kernels/build.list` | Tier 1 tests against CPU references (guarded buffers); Qwen4 code hashes identical, the `dense` kernels added to the resource reference |
| 2.2 | `dn_attn_dec<64, 4>` + merge, f16 KV | Tier 1 test against a CPU attention (random Q, K, V, positions 1 to 4096) |
| 2.3 | `DenseModel::load` (weight upload from the plan), eager forward, `dense-forward --dump` | KL against `out/dense_ref/kl` (C5 `kl_compare.py --vocab 128256`): KL < 0.01, top-1 >= 98 %; layout dump = plan |
| 2.4 | `Decode` impl, graph capture through the core `Decoder`, `generate`, `decode-bench` | greedy text against `greedy_ref.json` (rule of 10.10); graph and eager runs bit-identical; decode tok/s recorded |
| 2.5 | tools profile (C5), xtx references of the dense model | `ident_gate`, `trace_gate capture`, `kl_gate capture`, `perf_gate --write-baseline` with the dense profile |
| 2.6 | batched prefill (2b) | KL against 2a < 0.002; prefill tok/s |
| 2.7 | Qwen4 G1 after the dense kernels exist | identity `8567fea1`, trace identical, quick A/B (the Qwen4 objects did not change; the new object adds load time only) |

Stage 3 (server): C6 (Qwen4 server trace and MTP server check), `DeviceSampling` (sampled test), `PromptKv` single slot,
`ServeModel` glue, `xtx serve` of the dense model (server smoke, greedy identity through HTTP). Stage 4: tool grammar and
parser, paged KV, multi-slot batch, q8_0 KV, Muse-Glimmer (window layers, D 128, G 16, gate). Step 6.3 (the diff proof)
and 6.4 (Qwen4 G2) close P6.

Stage 3 status (written, GPU proof pending):

| Step | Change | Proof |
|---|---|---|
| 3.1 (core) | `core/sampler.rs`: `DevSampler`, the `DeviceSampling` operations of one slot on the core kernels `sample_b`, `mask_logits` and `hist_push` (the code of `q4_hist_push` under a model-free name). Qwen4 does not use it | Qwen4 kernel code hashes identical; Qwen4 server G1 (`out/q4g1_serve.sh`) |
| 3.2 (core) | `prompt_of_tk` (`core/serve/http.rs`): a `/completion` text prompt gets one BOS when the vocabulary adds one (as llama-server). The Qwen4 vocabulary adds none | Tier 0 test `completion_prompt_bos_follows_the_vocabulary`; Qwen4 server G1 |
| 3.3 (dense) | `models/dense/serve.rs`: `SlotState`, `PromptKv` (no pages; a device snapshot holds only the position, the KV stays in place; the host-RAM cache copies the KV ranges), `DeviceSampling` (the sampler exists only in `xtx serve`, so the traces of the other commands do not change), `ServeModel` (`last_dec`: the last prompt token through the decode graph), `DensePrep` (`LlamaChat`, special tokens give no text unless the request asks for them), stop on the end-of-generation ids, `-np 1` only. `DenseModel::prefill_at` continues the KV at a position. Requests with tools get 400 | `out/p6s3_serve.sh`: `tools/dense_serve_smoke.py` on port 8093 against the greedy reference of `generate --last-dec 1 --out-json` (the order of the server: batched prefill of all but the last token, then one decode step) |

Open after stage 3: the batched prefill of a server chunk also computes the LM head row of its last token (the argmax
keeps the position consistent); a flag can skip it. Tool calls (stage 4).

### 10.12 Abstraction problems found in the core

1. `src/core/chat/mod.rs` holds the Qwen3.6 template renderer, and `ChatSetup::parse` (`core/serve/http.rs`) selects
   between two Qwen output notations (`q4_prefix`). A model cannot give its own output parser. A dense model works with
   `q4_prefix: None` and `thinking: false` (the Qwen3.6 parser then returns the text as content), but a JSON tool-call
   parser needs a parser hook in `ChatFormat`.
2. `ServeModel` requires `SpecDecode + DraftVocab` (C6).
3. `KvFmt` is process-wide and its default (V q8_0 with rotations) is a Qwen4 choice; its byte functions assume head dim
   256 (C3 adds the head-dim forms, the callers in `models/qwen4` keep the old ones).
4. `PK` (`core/prefill.rs`) loads the Qwen4 objects `attn_q4` and `prefill_q4`; a second model cannot use `PK` without them.
   The dense model loads its own `dense` object and uses only `QKernels` (GEMV) and the GEMM kernels of `gemm.hsaco`.
5. `kvpool.rs` holds the QSA indexer pool and `PAGE_TOKENS` follows the Qwen4 pools; the dense model starts with
   contiguous KV.
6. The weight `Plan` type and its upload are private to `models/qwen4` (C8).
7. `tools/kl_compare.py` (`V = 248320`), `ident_gate.sh`, `trace_gate.sh`, `perf_gate.sh` and `layout_hash.py` are Qwen4
   tools (C5).
8. The CLI help of `main.rs` and `docs/TESTING.md` describe Qwen4 defaults (`--mtp`, `--ple`).

What is not verified in stage 1: the GPU kernels and their speed; that the core GEMV at K 2048 / rows 128256 is fast
(the `default_cfg` row for Q8_0 at K 2048 is the generic fall-back); that the Qwen3.6 output parser returns Llama text
unchanged in every case (tested only in stage 3); the exact `strftime_now` behaviour of llama.cpp for the date (time zone);
the continuation rule for an assistant message with leading white space; Muse-Glimmer's GGUF metadata keys and tensor
names (no file on disk), so the per-layer options are an assumption from its model card. Section 11 replaces this
assumption with the facts of the GGUF file.

## 11. Muse-Glimmer design

Status (branch `muse`, from `p6-dense`, 2026-12-21): stage 1 (no GPU) done: the GPT-4o pre-tokenizer, the `muse-glimmer`
hyper-parameters, tensor map and weight plan (a second registry entry of the dense family), the chat format. Stage 2
done and checked on the GPU: 2.1 and 2.2 (Q5_K kernels C10, the new dense kernels, Tier 1), 2.3 (the eager decode step
`DenseModel::record_muse`, the per-layer KV slots with a ring of `roundup(window + ub, 256)` slots for the window
layers, the device memory check `need_bytes`, `dense-forward`), 2.4 (graph decode, `generate`, `decode-bench`), 2.5
(batched prefill `prefill_muse`), 2.6 (tool profile `muse` and its references). `xtx serve` for `muse-glimmer` (single
slot, tools refused, no KV ring) passes the serve smoke test. The references come from the reference llama.cpp build on
the GPU (`tools/muse/gen_refs.py`). Qwen4 G1 (CLI and server) and Llama G1 pass on the final code. Results in 11.13, known
limits and next tasks in 11.14. This section says what the GGUF contains, what is new against the Llama dense model, the budget of VRAM and
context, the core changes, the kernels and tests, and the stage 2 order.

### 11.1 The GGUF file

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

### 11.2 llama.cpp support: there is an oracle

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

### 11.3 The forward pass (llama.cpp `llama_model_muse_glimmer::graph`)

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

### 11.4 New against the Llama dense model, and where it goes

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

### 11.5 Quantisation coverage

| Type | Tensors | Decode GEMV (`gemv_<t>`, `gemvfu`) | Prefill GEMM plain / SwiGLU | GEMM fast-dequant (`_fd`) / pipelined (`_pl`) | Dequant |
|---|---|---|---|---|---|
| Q4_K | 214 | yes (+ `x4` wide) | yes | yes | yes |
| IQ3_S | 120 | yes (+ `x2`, `x4`) | yes | yes | yes |
| IQ3_XXS | 52 | yes (+ `x2`, `x4`) | yes | yes | yes |
| IQ2_S | 16 | yes (+ `x2`, `x4`) | yes | **no** (plain only: slower prefill of layers 0 to 3 and 12 to 15) | yes |
| Q5_K | 16 | yes (C10; `t8` to `t32`, no wide unit) | yes (C10) | **no** (plain only, as IQ2_S) | yes (C10) |

Gap: Q5_K (q, k, v of layers 32 to 35; o of layers 36 to 39). Plan: a `T_Q5_K` trait in `kernels/lib/qtypes.h` (Q4_K
plus the high bit plane `qh[32]`) added to `XTX_FOR_TYPES` and to `QUANT_TYPES` (core addition C10). The new kernels add
code to the `gemv`, `gemm` and `dequant` objects: the code hash of every existing kernel must stay the same
(`kernel_resources.py check --code`; a new kernel is "added", not "changed"). Correctness: Tier 0 CPU reference (gguf-py
dequantisation in `tests/ref/quant_fixtures.json`, `tools/gen_quant_fixtures.py` with a Q5_K block set) and Tier 1 GPU
parity. A fall-back that needs no kernel: dequantise the 16 matrices to F16 at load (`gemvf_f16`, +0.28 GiB, slower);
not recommended. Other types (IQ4_XS, Q6_K, IQ2_XXS) are not used by this file; IQ4_XS and Q6_K have kernels, IQ2_XXS has none.

### 11.6 VRAM and context budget (24 GiB card)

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

### 11.7 KV layout per layer

K and V each `[n_kv = 2][kv_ctx][128]` f16, slot `pos % kv_ctx` (the layout of 10.6). Global layer: `kv_ctx = ctx`.
Window layer: `kv_ctx = window + ub` (rounded up to 256), not `window`: a batched prefill chunk of `ub` tokens stores all
its keys before the attention, and the first query of the chunk still needs the key at `pos - 2047`; this is the size
llama.cpp uses (`n_swa + n_ubatch`). Decode: `win = 2048` in `dn_attn_dec` (the kernel already reads `p0 = pos - win +
1`). Snapshots and the prefix cache: a window layer can give a prefix of `pos` tokens only while `pos <= kv_ctx`; after
that a snapshot stores the whole ring of the 39 window layers (98 MiB) plus the global prefix, and a prefix reuse at a
position `p < pos - kv_ctx + window` is not possible (the ring lost those keys): the server must then recompute from 0
or from a saved ring (stage 3 decides; llama.cpp has the same limit with `swa_full` off).

### 11.8 Core changes (each in its own commit, Qwen4 and Llama bit-exact)

| # | Change | Status |
|---|---|---|
| C9 | tokenizer: `Pre::Gpt4o` (`inkling2`), `<|eot|>` in the end-of-generation texts | done (`06e488b`): 59 texts equal llama.cpp upstream; Qwen4 and Llama fixtures unchanged |
| C10 | Q5_K: `QType::kname`, `QUANT_TYPES`, `T_Q5_K` in `qtypes.h` and the GEMV / GEMM / dequant kernels | done (`c908195`): code hashes of the existing kernels identical; Tier 1 GEMV 8.0e-4, GEMM 1.1e-6; Qwen4 G1 (identity, trace, KL, A/B) and Qwen4 server G1 (server check, load A/B) pass |
| C11 | an optional "keep on host" placement of the embedding table (a plan flag) | optional, later |
| C12 | GGUF dims without trailing 1s in the core reader | optional: the dense module trims them now (`hparams::dims`) |

### 11.9 Kernels and tests (stage 2)

New kernels in `kernels/models/dense/dense.hip` (no Qwen4 object changes): `dn_embed_q4_k`; `dn_attn_merge_pre_d128_gate`
(TOK, gate, f16 out); `dn_softcap` (y = c * tanh(s * x / c)). Existing and to be wired: `dn_rope_kv_d128`,
`dn_attn_dec_d128_g16`, `dn_attn_merge_d128_gate`, `dn_attn_pre_d128_g16`, `dn_rmsnorm`, `dn_rmsnorm_h`, `dn_swiglu`,
`dn_add`. Core: Q5_K kernels (C10).

Tests: Tier 0 Q5_K dequant fixture; Tier 1 `gpu_dense_embed_q4_k`, `gpu_dense_softcap`, `gpu_dense_attn_decode` and
`gpu_dense_attn_prefill` at d128/g16 with window 2048 and a ring (`kv_ctx = window + ub`, positions up to 3 x kv_ctx)
against the CPU attention with the window mask, the gated prefill merge, the Q5_K GEMV/GEMM parity; Tier 0 layout test of
`Bind` (engine addresses = plan) for the muse plan.

### 11.10 Validation without and with the oracle

1. KL of the teacher-forced logits against the llama.cpp CPU build (`tools/llama_ref.sh`, the token ids of xtx's
   tokenizer, 273 tokens, last 64 positions): KL mean < 0.01, top-1 >= 98 % (the Llama rule of 10.10). Needs the full
   model in host RAM (11.2).
2. Internal checks (no oracle): graph = eager (bit-identical logits); batched prefill against decode steps (KL < 0.002);
   window ring: the logits at position 3000 with `kv_ctx = window + ub` equal those with `kv_ctx = ctx` (no ring), bit for
   bit in decode (the same keys are read in the same order); a global layer has no RoPE: shifting all positions changes
   no logit of a 4-layer test with only global layers (a property test on the kernel level).
3. Tokenizer and template: done in stage 1 against the upstream oracle (vocabulary only).

### 11.11 Stage 2 order and GPU checks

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

### 11.12 Risks and unknowns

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

### 11.13 Stage 2 results (RX 7900 XTX)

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
- `xtx serve`: single slot, tools refused, the Muse chat format; the window layers get ctx KV slots (no ring), because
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

### 11.14 Known limits and next tasks

The engine runs Muse-Glimmer correctly (11.13), but these limits stay. The order is a proposal.

1. Decode speed. 35.6 tok/s at 4k and 22.9 tok/s at 32k; the weight bandwidth bound is about 70 tok/s (14 ms per
   token). Targets: GEMV efficiency on the Muse shapes, fewer launches per step (about 1150 now; fusions in 11.13), and
   the split-K attention decode of the 13 global layers at long depth.
2. Flash prefill attention. The prefill falls from 729 tok/s (4k) to 321 tok/s (32k), the TTFT at 32k is 102 s. The
   prefill attention reads the whole history per query with 2 splits. A tiled flash prefill (WMMA, K and V tiles in LDS,
   window-aware skip of tiles) is the next large step; it also helps Llama (788 tok/s at 32k, 10).
3. Tool calls and the recipient parser. Requests with `tools` and a JSON-schema `response_format` get 400. Missing: the
   tool definitions in the system message, the ATEM tool-call markup grammar, and the output parser of the recipients
   (`to=self` -> `reasoning_content`, `to=user` and `to=commentary` -> `content`, `to=<tool>` -> `tool_calls`). The core
   output parser is not pluggable yet (10.12 item 1); this is the first core change of the next stage.
4. Paged KV and more slots for the dense family. `xtx serve` runs one slot with contiguous KV. Multi-slot needs the
   paged attention for D 128 / G 16 with the window, the `PromptKv` page view and the batch decode of `DenseModel`.
5. The KV ring in the server. The server loads Muse without a ring (ctx slots on all 52 layers: 1.3 GB more KV at 32k
   than with the ring). A ring needs a prompt cache that knows that a window layer keeps only the last `kv_ctx`
   positions: a prefix is reusable only when the ring did not overwrite the window before its end, or the snapshot holds
   a copy of the ring.
6. The prompt cache reuse. The smoke test showed no prefix reuse for a shared system prompt (`cache_n` 0). Find out if
   this is the position-only snapshot policy of the dense model or a miss in the lookup.
7. DFlash drafter (speculative decoding for Muse). There is no draft head in the GGUF. A small drafter model or a
   DFlash-style block drafter needs the verify rows of `DenseModel` (C6 is `no_spec!` now) and a draft vocabulary map.
8. Vision. The GGUF has image and video tokens, but the vision tower is not in the file. Vision is out of scope.
9. A KV format other than f16 (q8_0 KV) and the C11 "keep the embedding on the host" placement are optional.


### 11.15 Muse decode optimisation (plan, phase A measurement, phase B results)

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

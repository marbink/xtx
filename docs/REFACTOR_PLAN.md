# xtx refactor plan: model abstraction without a performance loss

Status: P0 to P4 merged; P5 (kernel tree) merged, GPU gate passed; P6 not started. The sections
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

- [ ] **6.1** Download the validation GGUF and build its references with llama.cpp (`LLAMA_BIN`): greedy text, logits for
  KL, tokenizer cases, template cases.
- [ ] **6.2** `models/dense/` with its tensor map, plan, decode/prefill recording through core GEMV/GEMM and
  `lib/attn.h` instantiated at its head dim, `ChatFormat`, and the pre-tokenizer it needs (`tokenizer.ggml.pre`).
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

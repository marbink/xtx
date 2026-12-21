# AGENTS.md

Instructions for AI coding agents and for people who work on this repository.
`xtx` is a single-GPU LLM inference engine (Rust host, HIP kernels) for the AMD RX 7900 XTX (`gfx1100`).
It runs Qwen4-35B-A3B (`qwen4exp`, GGUF `UD-IQ3_XXS`, the main model) and the dense family: Llama 3 (`llama`, validation
model Llama-3.2-1B-Instruct Q8_0) and Muse-Glimmer-1.5-30B (`muse-glimmer`, GGUF `UD-IQ3_XXS`). The README describes what
the engine does. This file describes how to work on it without breaking speed or output.

## Hard rules

1. **Do not stop or restart a service that uses the GPU** unless the owner of the machine said so. A live inference
   service can run on the same GPU. Every GPU command must go through `tools/gpu_wait.sh` (the gate scripts do this). Exit
   code 3 means "GPU busy": stop and report it. Do not retry in a loop.
2. **A GPU page fault can freeze the machine.** Start with small sizes. Use a timeout on every GPU process.
3. **The text path must stay bit-exact and must not lose speed.** Any change to `src/` or `kernels/` must pass the gates in
   "Check order" below. Report numbers, not feelings.
4. **No personal data in the repository, in commits or in outside requests.** A hook (`.git/hooks/pre-push`,
   `xtx-privacy-check`) rejects added lines with private names, host paths with user names, some reserved words, files
   over 200 KB and `*.json.gz`. If a word is rejected, use a neutral word ("main", "reference build").
   Never use `--no-verify`.
5. **Never deploy or replace a running binary without an explicit "yes" from the owner.**
6. **Never touch `xtx-engine`** (a private archive next to this repository), and never touch `git stash` entries.
7. Work in `main` only through small commits that build, pass `cargo test` and have no compiler warnings.
8. A push of a **new** remote branch makes the privacy hook scan the whole history and report old lines. Create the
   remote ref first at an existing commit (`gh api repos/<owner>/<repo>/git/refs -f ref=refs/heads/<name> -f sha=<sha>`),
   then push.

## Build and run

The Rust toolchain and `hipcc` live in a dev container. Do not install them on the host.

- `tools/env.sh` has the shared settings (image, model path, render node). Put machine settings in `tools/env.local.sh`
  (not tracked).
- `./build.sh` builds the kernels (the code objects of `kernels/build.list`, to `kernels/<stem>.hsaco`) and the Rust binary
  (`target/release/xtx`). `kernels/build_kernels.sh` does the kernel part; the Dockerfile calls it too.
- `./run.sh <command...>` runs a command in the container with the GPU and the models directory (read-only).
- Models: `XTX_Q4_MODEL` (Qwen4), `XTX_DENSE_MODEL` (Llama 3.2 1B) and `XTX_MUSE_MODEL` (Muse-Glimmer) are the model paths
  inside the container. The model-gated Tier 0 tests use them when the file exists.
- Kernels are loaded from `kernels/` relative to the working directory. A second build tree (for example a git worktree
  under `out/`) needs its own `kernels/`, its own `tools/env.local.sh` and a real copy (not a symlink) of
  `out/q6w/ids128k.txt`. `tools/tree_lib.sh` prepares this.

## Layout

| Path | Content |
|---|---|
| `src/core/` | Model-free Rust host: `engine.rs` (model traits, generic `Decoder`, `ModelEntry` and registry lookup), `hip.rs` (HIP wrappers, graphs), `quant/gemv.rs` (GEMV, dequant), `prefill.rs` (GEMM, attention launchers), `kvpool.rs`, `trace.rs`, `prof.rs`, `gguf.rs`, `tok/`, `chat/` (GBNF, parser, `ChatFormat` trait), `spec/` (n-gram, draft policies, adaptive draft vocabulary and the `DraftVocab` trait), `serve/` (`http.rs`, `stats.rs`; the generic engine: `engine.rs` with `Engine<M>`, `ServeModel` and the single-slot path, `sched.rs` multi-slot scheduler and swap, `cache.rs` snapshot pool and host-RAM cache with `PromptKv`, `policy.rs` pure policies, `boot.rs` start-up helpers). `prefill.rs`, `kvpool.rs`, `shared.rs`, `serve/http.rs` and `serve/stats.rs` still hold Qwen4 parts |
| `src/models/mod.rs` | `REGISTRY`: one `ModelEntry` per GGUF architecture (`qwen4exp`, `llama`, `muse-glimmer`; model commands, `serve`). `main.rs` and `xtx serve` find the model here |
| `src/models/qwen4/` | Qwen4: `mod.rs` (`ENTRY`, model command usage), `hparams.rs`, `consts.rs` (compile-time shapes), `opts.rs` (`XTX_Q4_*` switches), `model.rs` with `model/engine.rs` (the `Model`/`Decode` impls), `model/spec.rs`, `model/batch.rs` and `model/weights.rs` (forward, speculative decode, batching, the pure weight plan), `ple.rs`, `big4.rs`, `cmd.rs`, `chat.rs`, `grammar.rs`, `serve.rs` (chat setup and load sequence of `xtx serve`), `serve_impl.rs` (the `ServeModel`, `PromptKv`, `ServeSpec`, `ServePrep`, `DraftVocab` impls for the generic engine) |
| `src/models/dense/` | Dense family (one module, two registry entries `ENTRY` and `MUSE_ENTRY`): `hparams.rs` (hyperparameters, tensor map, the Muse variant), `weights.rs` (weight plan), `model.rs` (`DenseModel`: decode step `record` / `record_muse`, batched prefill `prefill_at` / `prefill_muse`, KV slots with the window ring), `kernels.rs` (launchers of `kernels/models/dense`), `chat.rs` (Llama 3 format), `muse_chat.rs` (Muse format), `cmd.rs` (`dense-check`, `dense-chat`, `dense-forward`, `generate`, `decode-bench`), `serve.rs` (`xtx serve`: single slot, tools refused) |
| `kernels/` | HIP kernels. `build.list`: one line per code object (stem, source, flags); the output is `kernels/<stem>.hsaco`. `lib/`: templates and helpers, no kernels (`qtypes.h`, `wave.h`, `wmma.h`, `gemm.h`, `attn.h`). `core/`: model-free kernels (`dequant`, `gemv` and `gemv_nt`, `gemm`, `sample`, `prof`). `models/qwen4/`: Qwen4 kernels (`q4`, `big4`, `paged`, `attn_q4`, `prefill_q4`; headers `model.h`, `gdn.h`). `models/dense/`: the dense kernels (`dn_*`: embedding, norms, RoPE, decode and prefill attention with window and gate, soft cap). A new model adds only its own directory under `kernels/models/` and lines in `build.list` |
| `src/testsuite/`, `tests/ref/` | Tier 0 and Tier 1 tests and their fixtures |
| `tools/` | Gates, benchmarks, comparison tools. `tools/ref/` holds the saved references (`tools/ref/llama32/` and `tools/ref/muse/` for the dense models). `tools/profiles/` holds the tool profiles of the second and third model (`--profile llama32`, `--profile muse`) |
| `docs/TESTING.md` | All test tiers and gates (read it before you change code) |
| `docs/REFACTOR_PLAN.md` | Plan to move model-specific code behind a model interface, phase by phase; section 10 (dense family, Llama), section 11 (Muse-Glimmer, results and known limits) |
| `out/` | Local results and extra build trees. Not tracked |

## Check order for a change

Run them from the cheapest to the most costly. Details and exit codes are in `docs/TESTING.md`.

1. `cargo test` in the container: Tier 0 (no GPU, about 10 s). No warnings.
2. No-GPU checks: `tools/test_all.sh --res --code-hash --layout --lint`.
   - kernel resources and code hash: each remaining kernel must have the same code bytes unless you changed it on purpose;
   - weight layout hash;
   - model lint (enforce mode: names and constants outside model modules; `kernels/lib` and `kernels/core` must stay at 0,
     `src` counts must not go up).
3. GPU, free GPU only (for a change in `src/models/dense/` or `kernels/models/dense/`, run the same gates with
   `--profile llama32` and `--profile muse`; Qwen4 must stay unchanged too):
   - Tier 1 kernel parity: `tools/test_all.sh --gpu`;
   - identity gate: `tools/ident_gate.sh` (21 prompts, greedy, MTP verified row by row). Reference hash in
     `tools/ref/ident_gate.ref`;
   - launch trace: `tools/trace_gate.sh check --runs all` (decode, PLE off, n-gram, batch, sampled batch, server).
     "TRACE IDENTICAL" means the GPU runs the same work;
   - KL gate: `tools/kl_gate.sh check`;
   - profile gate: `tools/prof_gate.sh` (one run, it can show noise: confirm with an A/B).
4. Speed:
   - `tools/ab_compare.sh --ref-tree <reference tree> --quick|--full --rounds 3`: alternating builds, one table per
     depth (4k, 35k, 130k).
   - `tools/perf_gate.sh`: compares to `tools/ref/perf_baseline.json`.
5. MTP suite before a merge: `tools/mtp_gate.sh` (generated text, teacher-forced text, server checks) and
   `tools/mtp_compare.py` between two builds.

A change that keeps the identity hash, the launch trace and the kernel code hashes unchanged cannot lose GPU speed. Host
overhead is checked by the A/B.

## How to report a measurement

- Always show: prefill speed cold and warm (tok/s), decode speed plain and with MTP (tok/s), TTFT (seconds), at the three
  depths (4k, 35k, 130k), before and after, with the difference in percent.
- Use medians of 2 to 3 alternating rounds. Cold prefill and TTFT are noisy (4 to 27 %): they only warn. Warm prefill and
  decode fail at -3 % (warn at -1.5 %).
- For MTP compare **ms per round**, not tok/s: tok/s changes with the generated text.
- If a numerical change is intended, show the KL and the output replay next to the speed.
- Say clearly what you did not measure.

## Rules for the model refactor

Read `docs/REFACTOR_PLAN.md` first. In short:

- Every model-specific part goes into its own module. Core code must not name a model or use a model constant.
- Use static dispatch in the per-token loop. `dyn` is only for the registry and the HTTP boundary.
- Keep kernel names and compile-time shapes, so that the launch trace and the code hashes stay identical.
- A kernel that moves to another file keeps the compile flags of its old file (`kernels/build.list`). After a move, check the
  code hash of the whole object: removing a kernel from a file can change other kernels of that file.
- Make small steps. After each step the identity hash, the launch trace and the kernel code hashes must be unchanged.

## Style

- Documentation for users (README, `docs/TESTING.md`) uses Simplified Technical English (ASD-STE100): short sentences,
  one idea per sentence, active voice, no idioms.
- Commit messages: a short subject, then the reason. Keep generated files and logs out of git.
- Keep new environment switches rare and name them `XTX_*`. A switch that stays must be read once (not in a hot loop) and
  must be documented. Put it in the options struct of its owner: `src/models/qwen4/opts.rs` (Qwen4) or `src/core/opts.rs`
  (core). Each struct reads the environment once; the `*_opts_defaults` Tier 0 tests pin the defaults.

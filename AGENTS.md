# AGENTS.md

Instructions for AI coding agents and for people who work on this repository.
`xtx` is a single-GPU LLM inference engine (Rust host, HIP kernels) for the AMD RX 7900 XTX (`gfx1100`).
It runs Qwen4-35B-A3B (`qwen4exp`) and the dense family: Muse-Glimmer-1.5-30B (`muse-glimmer`) and, as the control
model until the end of the Muse-Glimmer work, Llama 3 (`llama`, Llama-3.2-1B-Instruct Q8_0). Each model has a model file in
`docs/models/` with all its details and its environment variables. The README describes what the engine does. This file describes how to work on it without breaking speed or output.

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
  inside the container. The model-gated Tier 0 tests use them when the file exists.
- Model files: the path of each model is an environment variable (`XTX_<MODEL>_MODEL`), listed in its model file
  (`docs/models/<model>.md`); the Llama control model uses `XTX_DENSE_MODEL` (Llama 3.2 1B). The model-gated Tier 0 tests
  use them when the file exists.
- Kernels are loaded from `kernels/` relative to the working directory. A second build tree (for example a git worktree
  under `out/`) needs its own `kernels/`, its own `tools/env.local.sh` and a real copy (not a symlink) of
  `out/q6w/ids128k.txt`. `tools/tree_lib.sh` prepares this.

## Layout

| Path | Content |
|---|---|
| `src/core/` | Model-free Rust host: `engine.rs` (model traits, generic `Decoder`, `ModelEntry` and registry lookup), `hip.rs` (HIP wrappers, graphs), `quant/gemv.rs` (GEMV, dequant), `prefill.rs` (GEMM, attention launchers), `kvpool.rs`, `trace.rs`, `prof.rs`, `gguf.rs`, `tok/`, `chat/` (GBNF, parser, `ChatFormat` trait), `spec/` (n-gram, draft policies, adaptive draft vocabulary and the `DraftVocab` trait), `serve/` (`http.rs`, `stats.rs`; the generic engine: `engine.rs` with `Engine<M>`, `ServeModel` and the single-slot path, `sched.rs` multi-slot scheduler and swap, `cache.rs` snapshot pool and host-RAM cache with `PromptKv`, `policy.rs` pure policies, `boot.rs` start-up helpers). `prefill.rs`, `kvpool.rs`, `shared.rs`, `serve/http.rs` and `serve/stats.rs` still hold Qwen4 parts |
| `src/models/mod.rs` | `REGISTRY`: one `ModelEntry` per GGUF architecture (`qwen4exp`, `llama`, `muse-glimmer`; model commands, `serve`). `main.rs` and `xtx serve` find the model here |
| `src/models/qwen4/` | Qwen4: the files are listed in [docs/models/qwen4.md](docs/models/qwen4.md) | <!-- @model qwen4 -->
| `src/models/dense/` | Dense family. The shared engine: `hparams.rs` (hyperparameters, tensor map, `Variant`), `weights.rs` (weight plan), `model.rs` (`DenseModel`: the plain decode step `record`, batched prefill `prefill_at`, KV slots with the window ring), `kernels.rs` (launchers of `kernels/models/dense/common`), `chat.rs` (the chat format list `FORMATS`), `cmd.rs` (`dense-check`, `dense-chat`, `dense-forward`, `generate`, `decode-bench`), `serve.rs` (`xtx serve`: single slot, tools refused). One sub-module per model: `llama/` (`ENTRY`, Llama 3 chat format), `muse/` (Muse-Glimmer, see its model file). A shared line that belongs to one model ends with `@model <name>` |
| `kernels/` | HIP kernels. `build.list`: one line per code object (stem, source, flags); the output is `kernels/<stem>.hsaco`. `lib/`: templates and helpers, no kernels (`qtypes.h`, `wave.h`, `wmma.h`, `gemm.h`, `attn.h`). `core/`: model-free kernels (`dequant`, `gemv` and `gemv_nt`, `gemm`, `sample`, `prof`). `models/qwen4/`: the Qwen4 kernels. `models/dense/common/`: the dense kernels (`dn_*`: embedding, norms, RoPE, decode and prefill attention with window and gate); `models/dense/muse/`: the Muse-Glimmer kernels. A new model adds only its own directory under `kernels/models/` and lines in `build.list` |
| `src/testsuite/`, `tests/ref/` | Tier 0 and Tier 1 tests and their fixtures. The dense models: `src/testsuite/dense/` (shared engine, Tier 1 kernels), `src/testsuite/<model>/`, `tests/ref/<model>/` |
| `manifests/` | One manifest per model (`<name>.manifest`): its paths, marker, registry line, doc sections and shared parts |
| `tools/` | Gates, benchmarks, comparison tools. `tools/ref/` holds the saved references (`tools/ref/llama32/` and `tools/ref/muse/` for the dense models). `tools/profiles/` holds the tool profiles of the second and third model (`--profile llama32`, `--profile muse`); `tools/<model>/` their fixture and reference generators (`tools/dense_gen_lib.py`: the shared parts) |
| `docs/TESTING.md` | All test tiers and gates (read it before you change code) |
| `docs/REFACTOR_PLAN.md` | Plan to move model-specific code behind a model interface, phase by phase; section 10 (dense family, Llama) |
| `docs/models/` | One file per model: architecture, quantisation and VRAM, performance, limits, chat format and tool calls, tests and references, environment variables |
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

## Adding / removing a model

Everything of one model is listed in `manifests/<name>.manifest`. `tools/model_remove_check.sh <name>` proves that the list
is complete: it deletes the model in a temporary worktree and builds and tests what is left (no GPU).

Add a model:
1. Put its code in its own directories: `src/models/<family>/<name>/` (or `src/models/<name>/`), `kernels/models/<family>/<name>/`
   (only for kernels that no other model can use), `src/testsuite/<name>/`, `tests/ref/<name>/`, `tools/ref/<name>/`,
   `tools/<name>/` (generators), `tools/profiles/<name>.sh`.
2. A line of a shared file that belongs to the model gets the marker `@model <name>` at its end (in the comment syntax of the
   file); a group of lines is framed by `@model <name> begin` and `@model <name> end`. Use markers only in the family files
   (`src/models/mod.rs`, `src/models/<family>/*.rs`, `src/testsuite/mod.rs`). Prefer a hook or a list entry (for example
   `REGISTRY`, `hparams::ARCHS`, `dense::chat::FORMATS`) to a name test in shared code.
3. Core files (`src/core`, `kernels/core`, `kernels/lib`, `src/main.rs`, the shared `src/testsuite` files) never name a model.
   A generic scheme name of llama.cpp (a RoPE scaling, a pre-tokenizer) that has a model name in it goes into
   `tools/model_lint.allow` with the reason.
4. Write `manifests/<name>.manifest` (format: `tools/model_manifest.py --help`): `names` (the regex of the model names),
   `lint strict`, every `path`, the `marker`, the `registry` line, the `doc` sections and the `shared` parts.
5. Write the model file `docs/models/<name>.md`: architecture and parameters, quantisation and VRAM, performance, known
   limits, chat format and tool calls, the test, profile and reference files, and every environment variable of the model
   (name, default, effect). Put it in the manifest twice: `path docs/models/<name>.md` (the removal deletes it) and
   `docfile docs/models/<name>.md` (the lint checks the variables against it). A line of a shared document that links to
   the file ends with `<!-- @model <name> -->`: the removal deletes the line, and the removal check fails when a link to a
   deleted file remains.
6. Run `tools/model_lint.sh --enforce` and `tools/model_remove_check.sh <name>`. Both must pass. Then run the removal check
   of the other models of the family.

Remove a model:
1. `tools/model_remove_check.sh <name>` must pass on the current HEAD.
2. Run `python3 tools/model_manifest.py strip <name>`: it deletes the paths, the marker lines and blocks, the `lines`
   patterns and the manifest.
3. Update the `doc` sections of the manifest by hand. `python3 tools/model_manifest.py scan <name>` lists the comments and
   docs that still name the model (WARN, INFO).
4. Run the no-GPU checks and the GPU gates of the models that stay (`--profile <name>`).

## Style

- Documentation for users (README, `docs/TESTING.md`) uses Simplified Technical English (ASD-STE100): short sentences,
  one idea per sentence, active voice, no idioms.
- Commit messages: a short subject, then the reason. Keep generated files and logs out of git.
- Keep new environment switches rare and name them `XTX_*`. A switch that stays must be read once (not in a hot loop) and
  must be documented. Put it in the options struct of its owner: the model (for example `src/models/qwen4/opts.rs`) or the core
  (`src/core/opts.rs`). Each struct reads the environment once; the `*_opts_defaults` Tier 0 tests pin the defaults.
- A switch of one model is documented in its model file (`docs/models/<model>.md`: name, default, effect).
  `tools/model_lint.sh --enforce` fails when a variable that only the model code reads is not in that file.

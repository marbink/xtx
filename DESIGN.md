# xtx: inference engine specialised for RX 7900 XTX (gfx1100)

Engineering notes, in the order the work was done (milestones M0-M6, then optimisation steps Opt 1-10 and the integrated profiler). Numbers are
measurements on one RX 7900 XTX unless marked as estimates. Commit ids quoted below refer to the original development
history and are kept only as labels. "Window" = a measurement session with the whole GPU; most development checks ran
on partial models within ~1.2 GiB of VRAM because the GPU was shared with another workload.

Goal: beat llama.cpp (a ROCm build with an RDNA3 patch series, the reference build below) on this one GPU, with the
same GGUF quantisations, for Qwen3.6-35B-A3B (qwen35moe); Qwen3.8-27B (qwen35 dense hybrid) and Inkling-2-Mini
(inkling2_loop) were planned as later targets. Single user (-np 1), long context, MTP.
Baselines at the start (a private agent tool-calling replay set of 98 turns, MTP3, same machine): Qwen3.6 171 tok/s
(192/154/113 at 0/64k/127k), Qwen3.8-27B 82.9 (q8 KV), Inkling 43-47 (no draft).
Initial target: +20-40% TG on Qwen3.6; unknown for the others. Every milestone is gated by a measured comparison.

## Architecture
- Rust host (GGUF mmap, scheduler, sampler, tokenizer, OpenAI-compatible server later); GPU kernels in HIP C++ compiled to gfx1100 code objects (`kernels/*.hip` -> `.hsaco`), loaded at runtime through a dlopen binding to libamdhip64 (src/hip.rs). No link-time ROCm dependency; build and run inside the dev container (./build.sh, ./run.sh).
- Weights stay in the GGUF layout (no repacking at first); kernels read GGML blocks directly. Lookup tables and block structs come from ggml-common.h (vendored, MIT).
- Correctness oracle: llama.cpp (the reference build) and gguf-py dequantize; every kernel is checked bit-exact or within a stated tolerance before use; end-to-end by logits/logprobs and the agent replay set (tool-call metrics).
- Performance method: per-kernel timings with hip events, rocprofv3 for the whole token, the same replay and depth harnesses as for llama.cpp.

## Quantisation scope (measured on the actual GGUFs, "UD-IQ3_XXS" is a mixed file)
- Qwen3.6-35B-A3B: IQ2_S 6.25 GiB, IQ3_S 4.19, Q6_K 1.85, IQ4_XS 0.4, Q2_K, Q3_K, Q8_0, F32, BF16.
- Qwen3.8-27B: IQ3_XXS, IQ3_S, IQ4_XS, Q4_K, IQ2_S, Q2_K, IQ2_XXS, Q6_K, IQ2_XS, Q3_K, IQ1_S, IQ1_M, Q8_0, Q5_K, F32.
- Inkling-2-Mini: NVFP4 3.56 GiB, IQ3_XXS, IQ2_S, IQ4_NL, Q8_0, Q5_K, Q4_K, IQ2_XS, IQ2_XXS, Q6_K, F32, BF16.
- Union to support: 17 types, each needs a decode GEMV kernel (batch 1 and 2-4 for MTP verify) and a prefill GEMM/dequant path.

## Model features to implement
- qwen35moe: 41 blocks, full attention every 4th (head dim 256, rope 64), Gated DeltaNet otherwise (conv 4, state 128, 16 groups, 32 heads, inner 4096), MoE 256 experts top-8 (ff 512) + shared expert, MTP head (nextn_predict_layers=1).
- qwen35: 65 blocks, hidden 5120, dense FFN 17408, same GDN/attention pattern (48 heads, inner 6144), MTP head in a separate GGUF.
- inkling2_loop: 24 blocks, blocks 6-18 looped 3x (48 layer passes), 128 experts top-8, sliding window 1024 with relative attention bias, short conv, situ activation, logit softcap 30; no MTP in the GGUF (DFlash2 drafter exists upstream).
- Common: BPE tokenizer from GGUF, Jinja chat templates with tool calls, KV cache f16/q8_0, prompt cache, sampling.

## Milestones (each ends with a measured comparison against llama.cpp)
- M0 DONE 2026-12-02: Rust+HIP toolchain, GGUF reader, IQ3_S dequant kernel bit-exact vs gguf-py on a real tensor.
- M1 DONE 2026-12-02 (batch-1 only, see "M1 results"): all dequant types of Qwen3.6 (IQ2_S, IQ3_S, IQ4_XS, Q2_K, Q3_K, Q6_K, Q8_0) + decode GEMV kernels; microbenchmark GB/s per type vs llama.cpp's mmvq.
- M2 PARTLY DONE 2026-12-02 (see "M2 results"): forward verified end-to-end vs llama.cpp (streamed weights); decode tok/s of the full model NOT yet measured (needs the whole GPU).
  Goal: Qwen3.6 single-token forward (embedding, GDN, attention, MoE router + experts + shared expert, output) matching llama.cpp logits; decode TG without MTP.
- M3 IMPLEMENTED 2026-12-02, full-model speed/greedy parity NOT yet measured (see "M3 results"; needs tools/m3_full_gpu.sh): prefill,
  long-context KV (ctx up to 131072), tokenizer + chat template, `generate`, `depth-bench`. Prompt cache (cross-request) still open.
- M4 IMPLEMENTED 2026-12-02, full-model speed/acceptance/replay NOT yet measured (see "M4 results"; needs tools/m4_full_gpu.sh):
  MTP draft + verify (GDN state rollback), sampling, OpenAI server with tool calls, prompt cache; replay_speed/replay_eval parity.
- M5 IMPLEMENTED 2026-12-02 (see "M5 results"), full-model numbers NOT yet measured (needs tools/m5_full_gpu.sh): llama-server
  tool-call grammar + parser equivalence, VRAM leak fix and cap, server hardening. Kernel fusion NOT done (profile step
  prepared, moved to the open list).
- M5 full-GPU window DONE 2026-12-02 (out/m5_full/summary.md): TG MTP3 xtx/llama 1.55/1.20/1.40/1.12/1.08 at 0/8k/32k/64k/127k,
  replay TG 214.9 vs 168.1 (1.28x), replay quality equal.
- M6 IMPLEMENTED 2026-12-02 (see "M6 results"; direction: keep optimising Qwen3.6, add a quantised KV cache):
  optional q8_0 KV cache (--kv-type / -ctk / -ctv, llama.cpp rotation), WMMA decode/verify attention that reads the KV
  once per verify batch, q8_0 prefill through an f16 chunk scratch, resid_norm load fix, server/test fixes. Full-model
  numbers NOT yet measured (needs tools/m6_full_gpu.sh).
- M7: Qwen3.8-27B (dense GDN, separate MTP GGUF) - postponed.
- M8: Inkling-2-Mini - postponed.
Go/no-go: after M2 and again after M4, compare TG with the llama.cpp baseline; stop if the gap to +20% looks out of reach.

## Risks
Months of work for a single-GPU engine; kernel correctness and numerical drift (output differs slightly from llama.cpp, as between llama.cpp builds); upstream model changes.

## M1 results (2026-12-02)
Code: kernels/qtypes.h (per-type block decoders), kernels/dequant.hip, kernels/gemv.hip, src/qk.rs (kernel selection,
tuned defaults), src/main.rs (`dequant`, `gemv`, `bench-gemv`, `bench-read`, `ls`). Tools: tools/check_dequant.py,
tools/check_gemv.py, tools/ref_dequant.py, tools/compare_llama.sh, tools/llama_probe.sh + llama_mmvq_probe.cpp,
tools/bench_all.sh, tools/kernel_stats.py. Result logs: out/check_*.txt, out/compare_summary.txt, out/bench_all.txt.

Design
- Activations: x -> int8 + one f32 scale per 32 (quantize_q8, llama.cpp q8_1 rounding), then v_dot4_i32_iu8 on whole
  32/64/128-weight units; one row per TPR lanes, MoE slot = blockIdx.y with an ids[] array (expert index) and an optional
  per-slot x stride (MoE down). The f32-activation path (gemvf_*, dequant + FMA) was measured slower: IQ2_S 8 experts
  9.1 vs 6.9 us, IQ2_S 256 experts 171 vs 112 us, Q6_K output.weight 740 vs 467 us, Q8_0 attn_q 23.5 vs 23.1 us; it is
  kept only for F32/BF16 (router) weights. quantize_q8 costs ~1.3-1.7 us of GPU time and is shared by all GEMVs on x.
- Weights stay in GGML layout; fields are read with (unaligned) dword/b64/b128 loads (gfx11 runs in unaligned mode).
  Sub-dword fields are loaded as full dwords and pinned with an opaque v_perm, because d16 half-register loads made the
  compiler serialise loads; sign/offset masks use v_perm/v_mul_u24 instead of quarter-rate v_mul_lo_u32.
- Defaults (src/qk.rs default_cfg): IQ2_S and K=2048 IQ3_S 64-weight units x 16 lanes; K=512 IQ3_S 64-weight units x 8;
  Q2_K/Q3_K 128-weight units; IQ4_XS/Q6_K/Q8_0 32-weight units, 16-32 lanes. Tried and measured slower: LDS-staged
  table + x with a software-pipelined loop (gemvp_*), deeper unrolling, 2-wave workgroups.
- Benchmark protocol (bench-gemv): cold cache = rotating >=512 MB working set (device copies of the tensor and disjoint
  expert sets; a hot 86 MB set runs at ~3 TB/s from the 96 MB Infinity Cache), 300 ms warmup, hip events around back-to-
  back launches, 7-9 reps, best/median. Streaming-read ceiling measured with bench-read: ~890 GB/s (82-398 MB per call);
  a 2.7 MB read takes 5.75 us/call (490 GB/s) -> 8-expert calls are latency bound.

Correctness: dequant bit-identical to gguf-py on 13 real tensor slices (all 9 types incl. F32/BF16). GEMV vs gguf-py
dequant + float64 numpy on 16 real matrices (single/multi expert, shared and per-slot x), 238 kernel/config runs, all
pass: vs exact f32 x NMSE <= 4.1e-5 (tolerance 1e-4), worst max_abs 3.3e-2 at max|y| 4.8 (Q6_K/Q8_0, int8 rounding of
x); vs the same int8 x (q8emu) max_abs <= 7.9e-7, rel <= 1.8e-7 (tolerance 1e-5).

Speed vs llama.cpp (reference build, mul_mat_vec_q*, same tensors, same cold rotation; tools/compare_llama.sh,
GPU-bound time per call incl. launch gaps, 3 runs, best == median within 0.2 us):
  case (tensor)                         bytes/call  xtx us   GB/s   llama us  speedup
  IQ2_S 8 experts (blk.0 gate_exps)        2.69 MB     7.0    383       8.2    1.17
  IQ2_S 256 experts                       86.0 MB    116.9    735     129.6    1.11
  IQ3_S 8 experts K=512 (blk.0 down)       3.60 MB     8.4    429      10.1    1.21
  IQ3_S 256 experts K=512                 115 MB     166.7    691     175.2    1.05
  IQ3_S 8 experts K=2048 (blk.39 gate)     3.60 MB     8.2    440       9.3    1.14
  IQ4_XS 8 experts (blk.34 down)           4.46 MB     8.5    523      10.1    1.19
  IQ4_XS 256 experts                      143 MB     172.1    829     178.3    1.04
  Q2_K 8 experts (blk.40 gate)             2.75 MB     6.4    427       8.0    1.24
  Q2_K 256 experts                        88.1 MB    105.1    838     131.8    1.26
  Q3_K 8 experts (blk.40 down)             3.60 MB     7.9    458       9.0    1.15
  Q3_K 256 experts                        115 MB     147.9    779     166.7    1.13
  Q6_K output.weight (+quantize)          417 MB     470.4    887     564.1    1.20
  Q6_K attn_qkv (+quantize)               13.8 MB     22.0    625      24.2    1.10
  Q8_0 attn_q (+quantize)                 17.8 MB     26.0    685      27.4    1.05
llama: tools/llama_mmvq_probe (ggml graph replay; x quantised once per graph for the expert cases, per node for 2-D
cases, where xtx is timed with --with-quantize too; host enqueue <= 3 us/node, below the node time). Kernel-only
durations from rocprofv3 (tools/bench_all.sh) agree for the large calls (xtx/llama: IQ2_S 256e 110.8/116.8 us, IQ3_S
162.5/162.6, IQ4_XS 170.8/175.3, Q2_K 103.0/115.6, Q3_K 143.2/147.0, Q6_K output 464.6/525.4, Q8_0 attn_q 21.6/22.8)
but not for the ~7 us calls, whose durations the profiler perturbs differently per kernel (e.g. IQ2_S 8e 7.8 vs 6.7 us
under rocprofv3, 7.0 vs 8.2 us without), so small-call ratios carry roughly +-15% uncertainty.

Open after M1: batch 2-4 GEMV for MTP verify; prefill GEMM; IQ2_S/IQ3_S streaming at 735/691 GB/s is 83%/78% of the
read ceiling (a load-only probe with the same access pattern reaches ~810 GB/s, so both access pattern and decode cost
remain); fuse quantize_q8 and gate/up/shared-expert GEMVs into fewer launches (M5); F32/BF16 GEMV is the naive f32 path.

Re-run: ./build.sh; ./run.sh python3 tools/check_dequant.py; ./run.sh python3 tools/check_gemv.py [--quick];
./run.sh ./target/release/xtx bench-gemv <gguf> <tensor> [--experts 8] [--tpr ..] [--variant ..];
tools/compare_llama.sh (primary table); tools/bench_all.sh (rocprofv3 kernel durations).

## M2 results (2026-12-02)
Code: kernels/model.hip (non-GEMV kernels), src/model.rs (weights, state, per-token launch sequence), src/main.rs
(`forward`, `decode-bench`), src/hip.rs (own stream, hipGraph capture/launch). Oracle and checks: tools/llama_ref_probe.cpp
+ tools/llama_ref.sh (reference libllama, CPU only, dumps graph tensors by name via cb_eval), tools/compare_forward.py,
tools/check_gdn.py, tools/check_attn.py, tools/check_proj.py. Logs: out/cmp/*.txt. Full-GPU steps: tools/m2_full_gpu.sh.

Design (batch 1 decode, graph semantics of llama.cpp src/models/qwen35moe.cpp + delta-net-base.cpp)
- Weights stay GGML-quantised; at load some tensors are concatenated so one GEMV covers them: attn_qkv+attn_gate
  (12288 rows), attn_q+k+v (9216), ssm_alpha+ssm_beta (F32, 64), ffn_gate_inp + ffn_gate_inp_shexp (F32, 257),
  gate_shexp+up_shexp (1024), and gate_exps/up_exps interleaved per expert (expert e = 1024 rows, stride 2x) so the
  8 routed gate+up projections are one 8-slot GEMV. Types are per layer (Q6_K/Q8_0/IQ2_S/IQ3_S/IQ4_XS/F32), M1 kernels.
- Per layer: GEMVs + 1 fused kernel each for: residual add + RMSNorm + q8 quantise (resid_norm: also merges the 8
  weighted expert outputs + sigmoid-gated shared expert and applies the next layer's attn_norm), Gated DeltaNet step
  (gdn_step: conv over a 4-slot ring so the 32 head workgroups need no ordering, silu, L2 norm, decay/beta, delta rule
  on the f32 128x128 state per v head (v head h uses q/k head h%16, as ggml), gated RMSNorm, q8 output), attention prep
  (Q/K RMSNorm, NEOX RoPE on 64 of 256 dims == IMRoPE with text positions [p,p,p,0]; K/V -> f16 cache), split-K
  flash-decode (16 splits, a wave per q head, GQA 8:1) + merge with the sigmoid output gate, MoE routing (softmax,
  top-8, renormalise, clamp 6.1e-5 like llama.cpp), swiglu + q8 of the 9 expert inputs, argmax (+pos++).
- Position and token live in device memory, so a decode step is a fixed launch list: captured once as a hipGraph and
  replayed. Launches per token: 534 (GDN layer 13, attention layer 14, + embed, first norm, LM head, argmax),
  vs ~1500 graph nodes in llama.cpp.
- `--stream`: one staging buffer, every block (layer / LM head / embedding) is uploaded right before use: the whole
  model runs in ~550 MB of VRAM (~40-65 s/token, verification only). `--layers` runs a subset with resident weights.
  Default VRAM budget guard 1400 MB (`--budget-mb`).

Correctness evidence (12-token prompt "The capital of France is Paris. The capital of Italy is", decoded one token at
a time; xtx `forward --stream` vs the llama.cpp reference build on CPU; out/cmp/seq1_*.txt)
- Logits: argmax equal on 11/12 tokens; the miss (t9) is a close call (oracle top-1 p=0.19) and the xtx token is in
  the oracle top-10; top-10 overlap 9-10/10, KL(ref||xtx) 2e-5..1e-2, logit relL2 2.5-7%. Final token: both predict 21047.
- Embedding and first attn_norm bit-identical. Gated DeltaNet: a float64 numpy reference fed with llama's own
  projections reproduces llama's core output to relL2 <= 1.2e-7 on all 12 tokens (validates conv/L2/head mapping/
  decay/state layout), and xtx's gdn_step output matches the same reference fed with xtx's projections to <= 8e-8.
  Attention (layer 3): numpy reference reproduces llama's Qcur to 8e-8 and attn_gated to 3e-4 (llama keeps Q/KV in f16);
  xtx Qcur matches the reference on xtx's input to 8e-8.
- The remaining divergence comes from activation quantisation in the GEMVs, amplified through 40 layers and expert
  re-ranking (topk identical as a set in most layers, a few 1-expert swaps). Against float64 dequant(W) @ x the xtx GEMV
  error is 2-2.5x smaller than llama's CPU path (attn_qkv relL2 3.0e-3 vs 7.5e-3, attn_q 3.4e-3 vs 8.4e-3;
  out/cmp/check_proj.txt): llama CPU quantises x to q8_K (one scale per 256), xtx/llama-HIP to q8_1 (per 32).
  Hidden-state relL2 vs the CPU oracle grows to ~6% at layer 39. NOT yet done: comparison against llama.cpp on the GPU
  (same q8_1 activation scheme, expected to be much closer), which needs the GPU free.
- hipGraph replay vs eager launches: identical greedy token sequences (64 tokens, partial models layer 0 / layer 3).

Speed: NOT measured for the full model (13 GiB of weights cannot be resident on the shared development GPU). Only partial-model runs
exist (one layer + embedding + LM head resident, out/cmp/decode_bench_partial.txt, ~0.67 ms/step, dominated by the
417 MB LM head); these are not model tok/s. Graph replay gave no gain at 17 launches/step there.

To run with the whole GPU: `tools/m2_full_gpu.sh` (resident forward vs CPU and GPU llama.cpp oracles, decode-bench
graph/eager with identity check, 128 tokens).

Open after M2: full-model tok/s and comparison with llama.cpp TG (the baseline 171 tok/s is with MTP; a no-MTP llama.cpp TG number must be measured too); GPU-oracle logit
comparison; fusing more (router GEMV + top-k, gate/up shared+routed in one launch, ssm_out + resid_norm); the GDN step
reads/writes 2 MB of f32 state per layer (120 MB/token, ~150 us at 800 GB/s): consider bf16/f16 state or keeping it
in LDS-sized tiles; attention split kernel is a simple wave-per-head loop (fine at short context, revisit for 64k+).

## M3 results (2026-12-02)
Code: kernels/prefill.hip (WMMA GEMM, f32 GEMM, flash attention prefill `fattn` + decode `fdec` + `attn_merge2`, batched
elementwise / MoE grouping / Gated DeltaNet prefill kernels), src/prefill.rs (launch wrappers), src/model.rs (`prefill`,
`snapshot`/`restore`, decode attention switched to fdec, `new_ub`), src/tokenizer.rs + src/unicode_data.rs (generated by
tools/gen_unicode.py), src/chat.rs, src/gen.rs (`tokenize`, `chat-render`, `generate`, `depth-bench`), src/ktest.rs
(`wmma-test`, `gemm-test`, `gemm-bench`, `fattn-test`, `fattn-bench`), main.rs (`prefill-check`). Checks:
tools/check_prefill_kernels.py, tools/check_chat.py, tools/cmp_dumps.py, tools/compare_gen.py; oracle: tools/llama_ref.sh
gen (greedy + per-step top-1/top-2 margins). Full-GPU steps: tools/m3_full_gpu.sh (+ tools/llama_depth.py, tools/m3_prompts/).

Design
- WMMA (v_wmma_f32_16x16x16_f16, wave32): fragment layout verified by `xtx wmma-test` (A/B: lane = row/column l%16 with 16
  consecutive K values, lanes 16-31 duplicate; D element v of lane l = D[2v + l/16][l%16]).
- Prefill GEMM (all quantised types of the model: Q8_0, Q2_K, Q3_K, Q6_K, IQ2_S, IQ3_S, IQ4_XS): f16 activations, weights
  dequantised per 32-group with the bit-exact M1 decoders into LDS as f16, tile 64/128 tokens x 128 rows, K step 64,
  8 waves (2 x 4), f32 accumulation. Chosen over int8 WMMA/dot: no per-32 rescaling in the inner loop, and dense GEMMs
  reach 62-77 TFLOP/s (gemm-bench, 2048 tokens, hot weights). MoE: router f32 -> top-8 per token -> moe_count/scan/
  scatter group the (token, slot) pairs by expert (atomics; row order inside an expert does not change any result) and
  build a device tile list; gate+up (interleaved, 1024 rows) and down run as grouped GEMMs over that list (64-row tiles,
  empty 16-row sub-tiles skipped: 43->49 / 42->46 TFLOP/s); weighted combine + shared expert + residual + next RMSNorm
  fused in rn_b. F32/BF16 weights (router 257 rows, ssm_alpha/beta) use an f32 FMA GEMM (keeps routing in f32).
- Flash attention, one kernel for prefill (and decode fallback): a wave owns 16 query columns = 2 tokens x the 8 q heads of
  a kv head (GQA 8:1 folded into the WMMA N dimension) and computes S^T = K Q^T, so each lane holds 8 keys of one query and
  the online-softmax statistics are per lane; O^T += V^T P^T keeps O^T (256 x 16 f32) in 128 VGPRs; P rounded to f16 (as
  llama.cpp). Causal mask per column, key splits + merge (`attn_merge2`, also applies the sigmoid output gate).
  KV cache f16 in 16x16 tiles (K tiles key-major, V tiles dim-major) so every WMMA fragment is 512 contiguous bytes;
  fragments loaded as one b128 per half-wave + v_permlanex16. Measured on one layer of random KV (fattn-bench, 2048
  queries): depth 0 0.95 ms, depth 65536 51.7 ms (43 TFLOP/s; row-major K was 70 ms), depth 126976 108 ms (40 TFLOP/s).
- Decode attention `fdec`: workgroup = (key split, kv head), 64-key blocks, next block's K/V prefetched into registers,
  QK and PV with v_dot2_f32_f16, splits of >= 64 keys (nsplit = ctx/256, max 256; empty splits skipped, so the hipGraph
  stays valid at any position). fattn-bench one layer: 708 GB/s at depth 129024 (0.37 ms/layer), 644 GB/s at 65536,
  ~12 us (fdec 8.6 + merge 3.3, rocprofv3) at depth 200. The WMMA kernel reached only 216-379 GB/s for decode.
- Gated DeltaNet prefill: fused conv (ring for the 3 previous positions) + silu + L2 norm + decay/beta (one wave per task),
  then the exact sequential delta rule of the decode step parallel over 32 heads x 4 row blocks (state in registers,
  operands of token t+1 loaded while t is computed), then the gated RMSNorm. Not llama.cpp's chunked form; results are
  bit-identical for any ubatch split (checked: ub 5 vs 512).
- Chunked prefill: ubatches of up to `--ub` (default 2048) tokens; positions from device memory; the last token goes
  through the decode tail (final norm, q8 LM head GEMV, argmax), so decode continues from the prefilled state. KV memory
  at ctx 131072: 10 layers x 2 x 1344 MB = 2.6 GiB; prefill buffers for ub 2048: 565 MB.
- Tokenizer: port of llama.cpp's BPE path for pre-type "qwen35": special-token partition (control/user-defined/unknown,
  longest first), the hand-written qwen35 splitter with llama.cpp's Unicode flag table, byte-level BPE with rank queue.
- Chat template: hand-written equivalent of the GGUF Jinja template plus llama-server's input normalisation, found by
  reading common/chat.cpp + arg.cpp of the reference build and probing /apply-template: preserve_reasoning defaults to true
  (every assistant turn keeps its <think> block), enable_thinking always defined, string tool arguments parsed to JSON,
  a trailing assistant message becomes a continuation (prefill), developer -> system. tojson = Python json.dumps style.

Evidence (verified)
- Kernels vs numpy (check_prefill_kernels.py, all OK): GEMM on 9 real matrices x {64,128 rows} x {dense, grouped/gathered}:
  NMSE vs exact <= 4.5e-8, vs f16(W) max|d| <= 1.2e-5 rel; F32 router/alpha 6e-13. fattn/fdec on 11 cases (T 1..64,
  positions 0..3000, 1..64 splits): max rel err <= 1.8e-4.
- Tokenizer: 25/25 test strings identical to llama-server /tokenize (reference build; multilingual, combining marks, emoji,
  code, whitespace runs, special tokens). Template: 17/17 conversations identical to /apply-template (system/developer
  merge, tools, tool calls with nested/typed args, tool responses, thinking on/off, reasoning_content, continuation,
  typed content parts), and the rendered prompts tokenize identically. Synthetic strings only.
- Prefill vs llama.cpp (full model, streamed weights, 12-token prompt of M2, last token): argmax 21047 = llama;
  logits relL2 3.5e-2 vs the CPU oracle, 3.9e-2 vs the GPU oracle (M2 decode vs GPU oracle at the same token: 3.4e-2);
  per-layer hidden states as close to llama as xtx's own decode path (layers 0-3: 2.2-4.4e-2 vs 2.2-4.0e-2).
- Prefill vs xtx decode (same weights): logits relL2 1.5e-2 (f16 activations in prefill vs q8 in decode); decode after a
  prefill reproduces pure token-by-token decode (`generate` vs `forward`, 4-layer model: same 6 tokens, the first one a
  near-tie with logit gap 0.046).
- Unchanged decode path: dumps bit-identical before/after the KV layout change.

Estimates (NOT measurements of the model): kernel durations (rocprofv3) of a 2048-token prefill over layers 0-3
(3 GDN + 1 attention, weights streamed): 27.4 ms for 4 layers -> ~0.28 s per 2048-token ubatch at depth 0 for 40 layers
(~7000 tok/s if it scaled linearly, launch gaps excluded). Adding 10 x the measured one-layer fattn time gives ~0.8 s
(~2600 tok/s) at depth 65536 and ~1.36 s (~1500 tok/s) at 126976. Decode at depth: + ~0.37 ms per attention layer at 127k
(3.7 ms/token) on top of the 5.5 ms/token of M2. llama.cpp reference (MTP3): PP 3875 / 1611 / 1034, TG 192 / 154 / 113.
All of this must be confirmed by tools/m3_full_gpu.sh.

Not yet verified (needs the full GPU): full-model resident prefill speed, PP/TG at 0/64k/127k, greedy generation vs
llama.cpp GPU on the 6 prompts of tools/m3_prompts (raw, chat think/no-think, tools JSON, code, 4345-token multi-ubatch),
decode TG at empty context after the fdec change (M2: 180.4 tok/s), the no-MTP llama.cpp baseline at the same depths.

Run with the whole GPU: `tools/m3_full_gpu.sh` (all steps, ~30-60 min) or `tools/m3_full_gpu.sh "check gen"` etc.;
results in out/m3_full/ (steps.log summary, depth_bench.txt RESULT lines, gen_compare.txt, nomtp_depth.txt).

Open after M3: cross-request prompt cache (snapshot/restore exists, no prefix matching yet); prefill FA at depth is the
largest cost (LDS-shared K/V tiles between the 4 waves, or more queries per wave); router/alpha f32 GEMM (~7% of prefill)
and MoE combine reads (f32 rows) could be cheaper; sequential GDN scan ~10% of prefill (a chunked form would parallelise
over tokens); decode attention at short context costs ~12 us/attention layer (split kernel + merge); MTP (M4).

Re-run: ./build.sh; ./run.sh ./target/release/xtx wmma-test; ./run.sh python3 tools/check_prefill_kernels.py;
python3 tools/check_chat.py (needs a llama-server on :8080); ./run.sh ./target/release/xtx prefill-check <gguf>
--layers 0,1,2,3 --stream --tokens ...; gemm-bench / fattn-bench for kernel speeds.

## M4 results (2026-12-02)
Code: src/spec.rs (batched verify, MTP draft/ingest, round graph, sampling setup, `spec-check`, `gemvb-test`), src/server.rs
(`serve`, output parser, prompt cache, `parse-test`), src/gen.rs (`generate --mtp`, `depth-bench --mtp/--filler-text/--dump-ids`,
Spec driver), kernels/gemv.hip (gemvb*/gemvfb* batched GEMV), kernels/model.hip (resid_norm_b, gdn_b, gdn_replay, moe_act_b,
mtp_in, sample_b, spec_accept, spec_finish), kernels/prefill.hip (fdec_b, attn_merge_b, conv ring of 8, state slots).
Tools: tools/m4_full_gpu.sh (full-GPU window), tools/m4_parity.py, tools/llama_depth.py (--ids/--filler-text), tools/m4_summary.py,
tools/gpu_sampler.sh, tools/serve_smoke.py, tools/m4_prompts/ (20 synthetic prompts; 2 long ones are cut from
the CORPUS text by path at run time and deleted afterwards).

Design (llama.cpp draft-mtp semantics, common/speculative.cpp + src/models/qwen35moe.cpp graph_mtp of the reference build)
- MTP block blk.40: x = eh_proj([rmsnorm(embd(tok)) * enorm | rmsnorm(h) * hnorm]) (Q8_0 4096 -> 2048), then a full-attention
  decoder block with MoE (own KV cache = an extra KV layer), shared_head_norm, the shared LM head. h = the target's
  output-normed hidden of the previous position (h_nextn). MTP KV at position p always holds (token p, target h(p-1)):
  every prefill chunk and every verify batch is ingested (only eh_proj + attn_norm + qkv + K/V store are needed; the rest
  of the block is skipped since its output is unused). Draft step i: (vt[i], h) at pos+i, h = pending target h for i = 0,
  else the MTP's own h of step i-1; greedy argmax (llama.cpp: top-k 10 sampler, top-1 taken, p_min 0). n_max 3 default.
- Verify: B = drafts + 1 tokens through the main model with kernels that reproduce batch-1 decode bit for bit (same lane
  mapping / accumulation / reduction order): dense GEMV gemvb{2,3,4} loads each weight unit once and dots it with B q8
  activation vectors (bit-identical to batch-1: `gemvb-test`, 9 tensors x NB 2..4, 0 differing values); MoE as 8B expert
  slots of the batch-1 kernel (x of slot s = token s>>3); attention: per-token fdec/merge with the token's own split
  layout (fdec_b, attn_merge_b); GDN: gdn_b runs the B tokens sequentially inside one launch with the state in registers.
- Acceptance on the device (sample-and-match, distribution preserving: every emitted token is sampled from the target's
  distribution at its row; a draft only decides whether the next row is valid): n = leading drafts equal to the previous
  row's sample; emitted st[0..=n].
- Rollback without recompute of the model: KV caches need none (entries past the accepted position are overwritten
  before any query sees them; masked keys contribute exactly 0, see the fdec fix below); GDN state double-buffered per
  layer (gdn_b reads slot par, writes the state after the last token into slot 1-par, and saves the per-token update
  operands k, v, decay, beta, 33 KB/token/layer); if n < B-1 one gdn_replay launch (all 30 layers) recomputes the
  state after token n from the base slot (only the delta rule, no projections); conv ring widened to 8 slots so a
  rejected token never overwrites a needed column. Prefill/decode/snapshots use the same slot index.
- One round = N draft steps + verify + sample + accept + MTP ingest + replay + finish, a fixed launch list read from
  device scalars (pos, draft pos, slot parity, n), captured once per B as a hipGraph: 84 launches for a 1-layer model,
  ~650 for the full model (~260 per emitted token at 2.5 tokens/round). Host: one graph launch + one 20-byte readback.
- Sampling on the device (sample_b): penalties (repeat/frequency/presence over the last N tokens incl. the drafts before
  the row) -> top_k -> top_p -> min_p -> temperature -> dist, the order of llama.cpp's default chain; greedy when
  temperature <= 0 or top_k = 1. Candidates by 4-pass radix select + bitonic sort: at most 1024 (top_k = 0 is capped
  at 1024 candidates: deviation from llama.cpp for very flat distributions). RNG: splitmix64(seed, position).
- Server (std::net, single slot, jobs in arrival order on the model thread): /v1/chat/completions (stream/non-stream),
  /completion, /tokenize, /detokenize, /apply-template, /health, /v1/models, /props. Chat output parsed like llama-server's
  Qwen3-Coder/Qwen3.5 PEG parser: reasoning until "\n</think>" | "</think>" | "<tool_call>" (when the prompt ends inside
  <think>), content until "\n\n<tool_call>", tool calls <function=..><parameter=..> with schema typing (string params raw,
  others JSON); parallel_tool_calls false -> first call only and generation stops after it. timings: cache_n, prompt_n,
  prompt_ms, predicted_n/ms/per_second, draft_n, draft_n_accepted (as llama-server); usage.
- Prompt cache: the current sequence's KV stays on the device; device snapshots (GDN state + conv ring + pending h,
  ~68 MB each, 2 slots) at prompt end - 1 so an extended prompt restarts from there; when a prompt diverges early, the
  longest snapshot + KV of its prefix is saved to host RAM (LRU, --cache-ram MB, default 1024, hard cap) and restored on
  a later match (KV h2d of the 16-key tiles of every KV layer incl. MTP).
- Optional --draft-vocab V: drafts over the first V LM-head rows only (the 417 MB head GEMV is the largest draft cost,
  ~0.47 ms per draft); default 0 = full vocabulary as llama.cpp.

Evidence (verified, partial models within 1.2 GiB unless stated)
- Bit-identity of the verify path: `spec-check` (greedy step() vs rounds, logits compared bitwise per accepted row):
  layers {2,3} and {3}: 40 tokens, MTP drafts (all rejected on a partial model) and forced drafts with random correct
  prefixes (accepted-count histogram 4/5/5/3 over n = 0..3: full acceptance, partial acceptance with GDN replay, none):
  0 differing logit rows. Full model with streamed weights ("...The capital of Spain is"): tokens " Madrid. The capital
  of the" identical, 0 differing rows, MTP drafts accepted 6 of 9 (2 rounds fully accepted) -> the MTP head works.
- Found and fixed on the way: fdec let stale V values of keys past the current position change the result through
  v_dot2 with P = 0 (diff ~2e-6, position-parity dependent); masked keys' V halves are now zeroed. This also makes
  plain decode independent of cache contents past the position.
- `generate` non-MTP (step path) vs `generate --mtp 3`: 19/19 prompts of tools/m4_prompts identical over 64 tokens (1-layer
  model). Batched GEMV bitwise (`gemvb-test`): Q6_K/Q8_0 K=512/2048/4096, F32/BF16 router: identical.
- Server smoke test (tools/serve_smoke.py, 1-layer model, in-container): all endpoints, timings/usage/draft fields,
  streaming SSE with [DONE], greedy repeatability, cache_n = prompt-1 on repeat, prefix reuse on an extended
  conversation, sampling with penalties, host-RAM cache save/restore with identical greedy output (1521-token prompt).
  Parser cases (`parse-test`): reasoning split, content + call, typed args (int, object, multi-line string), malformed call
  -> content.
- Kernel cost on a 1-GDN-layer model (rocprofv3, hot caches, NOT model speeds): gemvb4 on a 20 MB Q6_K matrix ~= one
  read of the weights (21.7 us vs 9.5 us median batch-1 over mixed sizes); gdn_b 22 us for 4 tokens; gdn_replay 127 us
  (30 layers, only on partial acceptance); mtp_in 13 us; moe_route_b 8.6 us.

Not verified / open (needs the full GPU: tools/m4_full_gpu.sh)
- Full-model TG with MTP at 0/64k/127k, acceptance on real text, replay speed/quality vs llama.cpp, VRAM peak.
  Planned VRAM at ctx 131072 + MTP + ub 2048: 16952 MB (weights 13406, KV incl. MTP layer + GDN state 2943, prefill 565,
  verify 24) + 135 MB snapshots + HIP overhead.
- Tool-call grammar: llama-server constrains tool-call text with a lazy grammar after "<tool_call>"; xtx parses
  unconstrained output (a malformed call is returned as content). Greedy text equality to llama.cpp is not expected
  (different activation numerics); M3 showed near-tie divergences only.
- Per-request n_max/draft p_min, adaptive depth, MoE expert dedup across verify tokens, faster small kernels
  (moe_route, resid_norm, mtp_in), draft-vocab default: M5.

Re-run: ./build.sh; ./run.sh ./target/release/xtx spec-check <gguf> --layers 2,3 --vocab-limit 16384 --ctx 1024 --mtp 3 --n 40 --force
--budget-mb 1228 --tokens 760,6511,..; ./run.sh ./target/release/xtx gemvb-test <gguf> <tensors..>; ./run.sh sh tools/m4_serve_smoke.sh
(partial-model server smoke); tools/m4_full_gpu.sh with the whole GPU.

## M5 results (2026-12-02)
Code: src/grammar.rs (tool-call GBNF + llama-grammar matcher), src/toolparse.rs (output parser), src/server.rs (rewritten),
src/chat.rs (tool-text protection), src/spec.rs (spec_fixup, masked_sample), kernels/model.hip (mask_logits), src/tokenizer.rs
(EOG set, UNUSED pieces). Tools: tools/llama_chat_oracle.{cpp,sh} (reference libllama-common + libllama, CPU, vocab only),
tools/grammar_check.py, tools/parse_check.py, tools/replay_diag.py, tools/m5_serve_test.{py,sh}, tools/m5_full_gpu.sh,
tools/m5_summary.py, tools/xtx_serve.sh.

(A) Why the M4 replay quality numbers differed (from the metric code of the replay_eval.py harness): schema_ok is only
counted for calls with a known name AND valid JSON, so xtx's 50-of-87 denominator means ~37 turns had a call whose name
was not in the request's tools (names seen earlier in the conversation; the agent's history holds calls of tools absent from the
replayed tool list) or invalid JSON: unconstrained text. llama-server constrains every call with a lazy grammar, so its
names are always valid (86/87), which also explains its lower name_match (it cannot reproduce the recorded out-of-list
names). llama.cpp semantics found in the reference sources and checked against the reference libraries:
- Grammar: common/parsers/qwen3-coder.cpp builds a PEG parser whose GBNF (lazy: root = tool-call-root) is
  "<tool_call>\n<function=NAME>\n" (required args in any order via permutation rules, <= 6; then optional args repeated)
  "</function>\n</tool_call>" space, and (tool-call)* when parallel. String params: any text up to "\n</parameter>\n"
  (Aho-Corasick rule ac-28); non-string params: JSON constrained by json-schema-to-grammar of the param schema; mixed
  types: the raw-string rule. Triggered by the <tool_call> TOKEN (word trigger converted to a token trigger, preserved
  token). parallel_tool_calls defaults to the template capability = TRUE (xtx M4 defaulted to false). After the grammar
  completes only EOG tokens are allowed. Reasoning-budget interplay: no constraint inside <think>, a <tool_call> that
  ends thinking triggers the grammar (equivalent to "trigger on the token anywhere").
- xtx port: grammar.rs ports json-schema.cpp (schema model, $ref/anyOf/allOf/enum/const/patterns/formats/int bounds),
  json-schema-to-grammar.cpp (converter, same rule naming/dedup), the PEG->GBNF emission of the qwen3-coder parser, and
  llama-grammar.cpp (GBNF parser incl. repetition rewriting, advance_stack, accept, partial UTF-8, candidate rejection
  over the vocabulary). Left factoring is not ported (language-preserving optimisation).
- Decode integration (MTP-compatible): the host checks every emitted token of a round in order against the grammar
  (microseconds). The first rejected token at row k is resampled on the device from its row with the grammar mask
  (mask_logits + the configured sampler with penalties already applied, as llama.cpp's grammar-rejection resampling),
  and the round is cut at k with Model::spec_fixup: GDN state recomputed from the round's base slot (gdn_replay with
  nacc = k), pos/dpos/penalty history/MTP pending h/accept stats rewound, KV and conv entries past the position are
  stale and overwritten before use (same argument as rejected drafts). Accepted drafts therefore always respect the grammar.
- Output parser (toolparse.rs): partial (streaming, with hold back) and final modes like the PEG parser + mapper
  (args built as {"k":"escaped string","n":<raw JSON>}, failed final parse drops the calls, stream finish keeps the last
  partial state), message JSON as llama-server (content "" not null, tool_calls with ids, finish_reason "length" wins).
- Tool-text protection (server-common.cpp of the reference build): special-token strings in tool results / call arguments (all
  CONTROL/UNKNOWN + template USER_DEFINED texts) and control strings in assistant text are marked and tokenized as plain
  text cut after the first character. Implemented from the source; NOT verified against the reference tokenization.

Evidence (verified, CPU only, synthetic schemas/texts; tools/grammar_check.py, tools/parse_check.py):
- GBNF text byte-identical to the reference libllama-common for 52/52 tool_choice=auto cases (parallel on/off, 25 tool
  sets: no params, optional only, 1/3/7 required, enums, const, int bounds, arrays/tuples, nested objects,
  additionalProperties, $ref cycles, allOf, oneOf, string formats/patterns, odd names, 12 tools, an agent-like set).
  tool_choice=required (non-lazy full grammar) differs (4 cases): treated as auto in xtx, documented limitation.
- Allowed-token sets per step identical to the reference grammar sampler on 481/481 steps (11 tokenised call texts incl.
  invalid names, missing required args, parallel calls, multi-byte UTF-8, EOG at completion); token pieces and EOG
  flags identical for all 248320 tokens (fixed: UNUSED tokens render empty; EOG adds fim_pad/repo_name/file_sep).
- Parser states identical to the reference parser fed token by token: 695/695 states over 16 texts (thinking on/off,
  partial and truncated calls, mixed-type values, malformed calls, trailing text, no tools).
- spec_fixup bit-identity (xtx spec-check --fixup, streamed partial model layers 2,3, forced drafts): 9 roll-backs with
  k < n, tokens identical and 0 logit rows differing from the step() reference.
- NOT verified: replay quality with the grammar on the full model (needs the window; replay_diag compares categories).

(B) VRAM growth cause: Engine::snaps.clear() / retain() dropped DevBuf snapshot buffers without hipFree (DevBuf has no
Drop), ~76 MB leaked per invalidation (~950 MB per replay pass matches ~12 leaks). Fix: a fixed pool of --snapshots device
snapshots allocated at load and only marked valid/invalid; the host-RAM restore stages through a pool slot (no
alloc/free per request); host cache bounded by --cache-ram (unchanged); /health reports vram_now/peak. Partial-model
soak (tools/m5_serve_test.sh dev, 300 varied requests: prefix reuse, host save/restore, streaming, cancels, errors,
forced grammar, logprobs; 86 host-RAM saves/restores, 24 cancels, 244 MB host cache): hipMemGetInfo device usage
identical in all 44 samples (20284 MB device incl. the other workload, xtx 1050 MB). Full-model peak NOT yet measured (plan: ~17.1 GiB
device incl. snapshots; --vram-limit-mb guard; window step xtest runs the 300-request soak on the full model).

(C) Server (verified on the partial model by tools/m5_serve_test.py, 32/32 PASS): /health 503 "Loading model" while
loading; jobs queue on one slot; client disconnect cancels (streaming write failure or socket EOF polled every 250 ms;
checked between prefill pieces of 4*ub tokens and speculative rounds); stop strings (with streaming hold back of partial
stops); max_tokens -> "length"; finish "tool_calls"; streaming deltas like compute_diffs (role chunk, reasoning/content
deltas, tool call header with id/name then argument deltas, stream_options.include_usage chunk, timings, [DONE]);
logprobs/top_logprobs (raw-logit log-softmax per emitted token, also /completion n_probs); seed determinism (device RNG
keyed by seed and position, independent of draft acceptance); over-ctx -> 400 exceed_context_size_error like llama-server; bad
JSON / missing fields / bad token ids / bad schemas -> 400 with the next request's greedy output unchanged; a 500 error
resets the cached sequence, an unrecoverable GPU error marks /health 500 and exits 3 for a container restart; sampling
defaults from GGUF general.sampling.* (temp 1.0, top_k 20, top_p 0.95 as llama-server). CLI accepts a llama-server
command line (tools/xtx_serve.sh, compose snippet inside; `xtx serve --help`). Not supported: tool_choice=required
grammar, response_format/json_schema, ignore_eos as EOG ban (EOG is emitted as text), -np > 1.
Speed work of the M5 list (router+topk, gate/up+shared, ssm_out+norm, expert dedup, small kernels, GDN state traffic):
NOT done; tools/m5_full_gpu.sh step "prof" records the full-model MTP3 decode kernel-time shares to drive it.

Run with the whole GPU: tools/m5_full_gpu.sh (steps gram parity prof depth xserve xtest llama summary, ~3-4 h, REPS=3
replays per engine); results out/m5_full/summary.md. Dev checks: tools/grammar_check.py, tools/parse_check.py,
./run.sh sh tools/m5_serve_test.sh 300 dev, xtx spec-check ... --force --fixup.

## M6 results (2026-12-02)
Code: kernels/prefill.hip (KV formats, attn_prep_b with q8_0 store + Hadamard rotation, fdw WMMA decode/verify attention,
fdq dot2 decode attention (the M3-M5 arithmetic, kept selectable), fattn with q8_0 fragments, fattn_chunk + kv_deq + attn_acc
for the q8_0 prefill, merge kernels with the inverse V rotation), kernels/model.hip (resid_norm/resid_norm_b specialised,
force_st), src/prefill.rs (KvFmt, launch wrappers), src/model.rs (KV allocation per format, kv_layer, kv_regions, prefill
chunk path), src/spec.rs (verify/MTP through the new kernels, set_forced), src/server.rs (host cache through kv_regions,
grammar stop inside a round, --help), src/gen.rs (`kv-eval`, depth-bench --forced-gen), src/ktest.rs (fattn-test/-bench
for all formats + --dec/--rot/--chunk, prep-test). Tools: tools/check_kvq.py, tools/kv_probe.py, tools/m6_full_gpu.sh,
tools/m6_summary.py; tools/llama_depth.py --save-gen; tools/m5_serve_test.{py,sh} fixed; tools/xtx_serve.sh XTX_KV.

KV cache flag (every model command and `xtx serve`): `--kv-type f16|q8_0` (K and V), or llama.cpp's `-ctk/--cache-type-k`,
`-ctv/--cache-type-v` (independent), `--kv-rot on|off` (default on; env LLAMA_ATTN_ROT_DISABLE=1 also turns it off).
Default f16 (default behaviour unchanged). tools/xtx_serve.sh: XTX_KV=q8_0. /health reports kv_type_k/v, kv_rot, decode_attn.

Design
- q8_0 = llama.cpp's block semantics: 32 consecutive head dims of ONE key, f16 scale d = amax/127 (f32 division), id = 1/d,
  q = roundf(x*id) - exactly quantize_f32_q8_0_block of the reference build (ggml-cuda/cpy-utils.cuh); quantised from the f32
  K (after RoPE) / V as llama.cpp's set_rows. xtx layout (same bits per value, 34 bytes per 32 values): int8 values in the
  16x16 tile geometry of the f16 cache (256 bytes per tile), then the f16 scales (K [key][8], V [dim/32][key]); head
  stride ctx*272 bytes (f16: ctx*512). KV at ctx 131072, 10 attention layers + MTP layer: f16 2816 MiB, q8_0 1496 MiB
  (computed; + 64 MiB f16 chunk scratch + 33 MiB partial buffers for the q8_0 prefill). Measured VRAM: window step.
- "Rotating K": llama.cpp (llama-kv-cache.cpp, attn_rot, default on for quantised caches) multiplies Q and K by the
  orthonormal Walsh-Hadamard matrix H_256 (n_rot_k grows to the head size 256 for qwen35moe) and V by H_64 per 64 dims,
  then quantises per 32 along head_dim; the attention output is multiplied by H_64 again (H^2 = I) before the output
  gate. The blocks are still 32 consecutive (rotated) head dims of one key, i.e. the same layout question has the same
  answer; the rotation spreads outlier dims over the blocks. xtx does the same in attn_prep_b (FWHT over the 256 threads
  of a head; Q rotated before the 1/16 scale) and in the merge kernels (FWHT-64). Q.K is unchanged by the rotation
  (orthonormal), so only quantisation error differs. llama.cpp's decode kernel additionally quantises Q to q8_1 for K
  q8_0 (vec_dot_fattn_vec_KQ_q8_0); xtx keeps Q in f16 and dequantises K/V to f16 (q*d correctly rounded), i.e. xtx is
  closer to the unquantised result than llama.cpp's decode path, not identical to it.
- Decode / verify attention `fdw` (WMMA, replaces fdec/fdec_b): the M5 verify ran fdec_b with grid z = tokens, i.e. the
  whole KV was read and the dot2 kernel recomputed per verify token; measured: that kernel is compute-bound (4 tokens cost
  4x one token, q8_0 did not help). fdw is the fattn wave structure for decode: one token per wave (WMMA columns 0..7 =
  the 8 q heads of a kv head; 8..15 unused), one key split per wave, the waves of a workgroup = the batch tokens x splits
  of the same key range (L0/L2 reuse, KV read once from DRAM per round). Split semantics per token exactly as a 1-token
  call (span_t = fa_span(pos0+t+1, nsplit), per-token output layout), so batch-1 decode, MTP drafts and the verify batch
  share one kernel. Bit-identity of batch vs single needed one more fix: with P = 0 the WMMA result still depended on the
  V values of masked keys (as v_dot2 in M4; measured: 8-305 differing values when the cache past the position held
  different data); the V operand of the tile holding the token's position has the keys past it zeroed (branchless mask,
  r = last valid key, r < 0 = all zero), so a token's result never depends on cache contents past its position. Two tokens
  per wave (fewer WMMA columns wasted) needed per-token masked WMMAs that blew the registers (700-1400 B/lane scratch) and
  showed a run-to-run non-determinism in one configuration; rejected. A cooperative 4-wave-per-block variant (LDS score
  exchange, 3 barriers per block) measured 2x slower; rejected. XTX_DEC_ATTN=fdq selects the dot2 kernel (bitwise = M5).
- q8_0 prefill: fattn with in-kernel dequant per WMMA fragment measured 1.5-1.8x slower than f16 (compute-bound kernel +
  VALU); instead the keys are dequantised in chunks of 32768 into an f16 scratch (kv_deq) and the unchanged f16 kernel
  runs on it; for more keys, a range-limited copy (fattn_chunk) per chunk + attn_acc folds the chunk partials (split-merge
  rule). The f16 prefill path is unchanged (compile-time variant; a runtime range parameter alone made the f16 kernel 1.8x
  slower through register allocation, measured).
- Host prompt cache: Model::kv_regions(pos) lists the device regions holding positions [0, pos) for the format (values in
  16-key tiles, q8_0 scales); save/restore copies those. Device snapshots are unchanged (GDN state + conv ring; KV before
  the position is never overwritten).
- resid_norm / resid_norm_b: the residual/MoE-combine loop had a runtime trip count (na) and runtime-selected row pointers,
  so a thread's 72 loads were issued mostly serially with only 1-4 workgroups on the GPU (13.8% of the M5 decode profile,
  21.6 us mean). na is now a compile-time constant (0/1/9 dispatched inside the kernel), same expressions and order.
- MoE routing (moe_route / moe_route_b): one wave per token instead of 256 threads with 3 barriers per top-k round; lane l
  holds the values of former threads 32w+l, the softmax sum reproduces block_sum exactly (lane 0's butterfly sum of each
  former wave, added in wave order), max and the (value, index) argmax are order-independent: bitwise identical.
- Server: a tool call completed inside a speculative round now ends the round there (spec_fixup without resampling, as
  MTP 0 stops at completion); before, the following drafted tokens were grammar-rejected and resampled (the 4 fix-ups of
  the M5 MTP3 run that MTP 0 did not have; the output was the same).

Evidence (verified, shared dev GPU, <= 1.2 GiB except one 1.37 GiB smoke run by mistake)
- tools/check_kvq.py: prep (7 cases, all formats/rotations): q8_0 int8 values and f16 scales bit-exact vs a numpy port of
  llama.cpp's rule (0 values off by one), q16 rel <= 4.7e-4 vs float64. attn: prefill (fattn) + decode (fdw) + chunked
  q8_0 prefill (chunks 64..1024 keys) x {f16, q8 K+V, q8 K+V rotated, q8 K only, q8 V only rotated} = 71 cases vs float64
  attention over the dequantised cache: max rel err <= 1.6e-4 (tolerance 2e-3). ident: 4-5-token verify batch vs separate
  1-token calls with random garbage past each position, 8 cases x 4 formats incl. span-group boundaries (pos 16380, 65530):
  0 differing values; fdw run-to-run deterministic.
- spec-check (layer 3 + MTP block, ctx 1024, f16 and q8_0): MTP drafts, forced drafts (acceptance histogram 13/2/1/5) and
  9 grammar-style roll-backs: 0 logit rows differing from step(). generate plain vs MTP3: 19/19 prompts identical (f16 and
  q8_0, 1-layer model). XTX_DEC_ATTN=fdq + new resid_norm vs the M5 binary (forward, streamed layers 3+7, 68 and 28 tokens):
  0 differing logit rows. fdw vs M5 on the same 2-layer model: 67/68 rows differ, worst logit relL2 1.7e-2 (attention
  output differs ~1e-4 relative, amplified by q8 activations and MoE routing on a partial model); the full-model tolerance
  is measured by the window (kv-eval M5 decode attention vs M6, 23 prompts x 32 rows).
- kv-eval (partial 1-layer model, 4 prompts x 16 rows; plumbing/sanity, NOT model quality): self-compare exactly 0;
  M5 dot2 decode attention vs M6 WMMA: prompt end identical (same prefill), decode rows mean relL2 8.8e-4, mean KL 1.1e-5,
  top-1 100%, greedy 4/4 identical; q8_0 (rotation) vs f16: prompt-end median KL 2.4e-4, mean KL 6.3e-4, top-1 98.4%.
- Server: tools/m5_serve_test.sh dev (150-request soak) f16 and q8_0: ALL PASS, VRAM flat (20296 / 20288 MiB device);
  serve_smoke host-cache test with an attention layer (layer 3), f16 and q8_0: restored 1521-token prefix, identical
  greedy output. kv_probe on a partial server: q8_0 vs f16 first-token top-1 4/4.
- Kernel speed, cold cache (KV rotated over 2-6 layer copies > Infinity Cache), attention + merge per layer, us, nsplit 256
  (ctx 131072), fattn-bench:
      depth             100   2048   8192  32768  129024
      M5 fdec, 1 tok    11.1   17.4   36.2  127.3   375.1   (= fdq; 100/2048 hot-cache runs)
      M5 fdec_b, 4 tok  29.0   43.2  114.4  434.5  1571.0
      fdw f16, 1 tok    19.0   24.1   33.2  126.3   351.0
      fdw f16, 4 tok    20.2   30.0   63.3  179.2   548.7   -> 1.4-2.9x faster verify attention than M5
      fdw q8_0, 1 tok   23.4   26.5   43.1  140.7   435.5
      fdw q8_0, 4 tok   24.7   28.7   79.0  219.1   670.8
  The verify batch at 127k reads the KV once instead of 4x: estimated -10 ms per MTP round at 127k (10 layers), not yet a
  model measurement. q8_0 is slower than f16 in this kernel (dequant per wave, 4x for a 4-token batch): halving the KV
  bytes does not pay off while the kernel is not bandwidth-bound. 1-token calls at short depth are ~8 us slower than fdq
  (WMMA latency per 64-key block): + ~80 us/token for no-MTP decode at short context (-1.4%), +24 us per MTP round.
- Prefill attention per layer and 2048-token ubatch (ms): f16 1.01 / 6.80 / 23.2 / 52.3 at depth 0/8k/30k/64k (M5 binary
  1.01 / - / 25.3 (32k) / 52.7: unchanged), q8_0 1.03 / 6.84 / 23.6 / 66.3 (chunked above 32768 keys: +27% at 64k).
- resid_norm_b (rocprofv3, partial-model MTP3 generate, same run old vs new binary): mean 9.32 -> 6.83 us, median 8.16 ->
  6.32 us (2587 calls); moe_route_b mean 9.24 -> 7.81 us, median 8.48 -> 6.92 us (797 calls). Bitwise: prefill (700 tokens,
  3 ubatches) and decode logits identical to the M5 binary (XTX_DEC_ATTN=fdq), spec-check 0 differing rows.

MTP acceptance at 8k (M5: xtx 48.7% vs llama.cpp 58.7%): llama.cpp's draft-mtp (common/speculative.cpp) was compared line by
line: greedy top-1 of a top-k 10 sampler, p_min 0, n_min 0, fixed n_max 3 (not the -adaptive variant), MTP KV ingested for
every prompt ubatch and verify batch as (token k, target h(k-1)), pending h = verify row n_accepted, draft step i > 0 uses
the MTP's own shared_head_norm output, full vocabulary: identical to xtx. The M5 per-rep acceptances at 8k were 42/62/48/
49/59% (xtx) vs 52/69/65/59/42% (llama) with different greedy texts per engine; at 0/32k/64k/127k xtx's median was higher
(62.9/78.9/69.9/67.4 vs 55.6/65.1/67.5/60.0). No pairing or vocabulary difference was found; the window step "forced"
scores xtx's drafts on llama.cpp's own generated tokens (depth-bench --forced-gen, identical text per rep) to settle it.
NOT verified yet (needs the window).

Fixed test issues (M5 window): "different seed differs" used a 16-token answer that a confident full model produces for
several seeds (dev partial model passed: seeds are used) -> 3 seeds, open-ended prompt, temperature 1.2, 48 tokens, any
differs; "forced-grammar outputs identical (MTP vs no MTP)" compared JSON lists with Python tuples (names/args/n were
equal) -> normalised; "grammar fix-ups happened" is required only on the partial model (--expect-fixups), the full model
emits valid calls by itself; xtx_serve_test rc=143 was the status of `wait` on the killed server, not a timeout (the step
took 2 min) -> the script exits with the test result; window timeout 4 h per run.

Not done / open
- Full-model numbers: PP/TG/acceptance at 0/8k/32k/64k/127k for xtx f16/q8_0 and llama.cpp f16/q8_0, replay x3 each,
  VRAM per configuration, kv-eval quality (q8_0 vs f16 with/without rotation, M5 vs M6 decode attention), server probe
  incl. llama.cpp q8_0, forced-text acceptance: tools/m6_full_gpu.sh.
- q8_0 decode attention is slower than f16 (VALU dequant per wave); a version that dequantises each K/V fragment once per
  workgroup (LDS) or uses int8 WMMA with a q8 Q (as llama.cpp's vec kernel) is open. Two tokens per wave for f16 verify
  (426 vs 549 us at 127k measured before the masking fix) needs a register-lean masked path.
- M5 fusion list mostly open: router GEMV + top-k (only the top-k kernel was made cheaper), gate/up + shared expert in one
  launch, ssm_out + norm, expert dedup across verify tokens, GDN f32 state traffic, launch count per round (~600).
- kv-eval / depth-bench leaked a 68 MB GDN snapshot per prompt / depth (DevBuf has no Drop): freed now.

Re-run: ./build.sh; ./run.sh python3 tools/check_kvq.py [prep attn ident]; ./run.sh python3 tools/check_prefill_kernels.py;
./run.sh ./target/release/xtx fattn-bench --depth D --dec 1|4 [--kv-type q8_0] --ctx 131072 --rot N; xtx spec-check ...
--kv-type q8_0; ./run.sh sh tools/m5_serve_test.sh 150 dev (XTX_EXTRA="--kv-type q8_0"); tools/m6_full_gpu.sh with the whole
GPU (results out/m6_full/summary.md).

## Opt 1: Q6_K GEMV (2026-12-03)
Scope: the Q6_K GEMV kernels, 34% of the MTP3 decode kernel time in the M6 profile (gemvb4_q6_k_t32 18.2%, gemv_q6_k_t32
10.6%, gemvb4_q6_k_t16 5.4%). Tooling commit fa84cbf (bench-gemv --nb/--rows, tools/build_rev.sh, tools/opt_gen_ident.sh,
tools/opt_window.sh); the optimisation is the commit after it.

Attribution (per MTP3 round: verify B=4 + 3 batch-1 drafts; matches the profile counts exactly: 119 gemvb4 t32, 39 gemvb4
t16, 12 gemv t32 (+1 prefill LM head), 3 gemv t16 per round over 72 rounds). Cold-cache microbenchmark (bench-gemv, rotating
>= 512 MB set, hip events, back-to-back launches incl. launch gaps, best of 5 reps; 3 runs agree within 0.05 us).
"read" = the read_bw streaming kernel at the same byte count (the practical ceiling for that size; 890 GB/s only above
~100 MB). % = of 890 GB/s.
      tensor (rows x K)                   MB    calls/round        B=1 us  GB/s   %    B=4 us  GB/s   %    read us
      GDN attn_qkv+attn_gate 12288x2048   20.6  30 verify          26.67   774   87     30.8    670   75     24.6
      attn q+k+v 9216x2048                15.5  10 verify, 3 draft 21.0    737   83     24.2    640   72     19.2
      shared gate+up 1024x2048             1.72 39 verify, 3 draft  4.88   353   40      5.70   302   34      4.55
      shared down 2048x512                 0.86 39 verify, 3 draft  3.90   220   25      4.71   183   21      3.65
      ssm_out / attn_output 2048x4096      6.88 39 verify, 3 draft 11.02   624   70     13.0    529   59     10.15
      output.weight 248320x2048          417    1 verify, 3 draft 467      893  100    544     767   86    465
  Batch-1 is within 0.3-2 us of the read kernel at every size; the 3 draft LM heads (1.25 GB, ~1.4 ms per round) are the
  largest Q6_K cost and are at the bandwidth ceiling (only fewer bytes, e.g. --draft-vocab, would reduce them; that changes
  drafts/acceptance, not outputs, and is a configuration choice). Batch-4 exceeds the read time by ~0.5 ms per round in total
  (head 77, qkvz 30x6, ssm_out 39x3, small ones 39x1 each). Hot-cache (IC-resident) B=4 on qkvz takes 21-23 us vs 12-13 for
  B=1: the per-token dot/scale work (4 tokens x (8 dot4 + 4 x (mul24, cvt, fma)) per 32 weights) does not fully overlap the
  DRAM stream.

Tried and rejected (all measured slower cold, B=4 unless noted; code not kept, patch in out/opt/ only):
- TPR/NW/unroll retuning: best per shape within 0.4-0.9 us of the defaults, and any TPR change alters the reduction order
  for B=1 and B=4 together (B=1 gets slower on qkvz/head). Head with 16 lanes: B=4 545 -> 509 us but B=1 479 -> 490 us
  (3 drafts per round: net ~0) - not taken.
- several rows per lane sharing the x loads (bit-identical): qkvz 30.4-34 us, ssm_out 12.4-31 us (fewer waves).
- 128-weight half-block units (one int sum per 32-group, 4x fewer float ops): hot B=4 qkvz 20.8 -> 17.3 us, but cold
  31.1-37.8 us (unaligned 16-byte loads); B=1 also slower.
- all weight loads of a lane issued up front (compile-time K, full unroll): 31-48 us (register pressure up to spills).
- persistent waves with cross-row-group prefetch: 37-177 us (x hoisted into registers, occupancy collapse).
- x (+ scales) staged in LDS per workgroup: qkvz 32.5-40 us.
- WMMA iu8 for B=4 not tried: 16x16x16 per wave wastes 12 of 16 columns (estimated 4x the dot4 issue cost).

Kept (bit-identical to the previous build; one commit):
1. Shared-expert down (Q6_K, K=512, 16 units per row) uses 16 lanes per row instead of 32: lanes 16..31 held 0 and the first
   butterfly step added exact zeros, so the result is unchanged. B=4 4.71 -> 4.40 us (3 runs: 4.40/4.41/4.41), B=1 3.90 ->
   3.90 (gemvb-test: 0 differing values vs B=1).
2. Routed-expert GEMV + shared-expert GEMV in ONE launch (gemvfu<NB>_<moe cfg>__<shared cfg>, decode step, verify, MTP
   drafts; gate/up share x, down is a second launch pair): the shared part runs as extra blockIdx.y slices with exactly the
   stand-alone kernel code (gemv_q8_core / gemvb_core with the same template arguments). Combinations compiled: IQ2_S/IQ3_S/
   Q2_K gate+up with Q6_K, IQ3_S/IQ4_XS/Q3_K down with Q6_K; blk.39 (Q8_0 shared expert, different NW) keeps two launches.
   -2 launches per decoder layer pass (-80 per full-model decode step, -86 per MTP3 round: 40 verify + 3 draft passes). XTX_NOFUSE=1 restores the
   two-launch path (same results).
   Measured (partial model = 1 decoder layer + MTP block resident, hipGraph, spec-check --bench, 100 calls, 3 runs; NOT
   model tok/s): decode step layer 2 0.128-0.129 -> 0.124-0.125 ms, layer 3 0.149-0.150 -> 0.144 ms; MTP round B=4 layer 2
   1.062-1.063 -> 1.050-1.052 ms, layer 3 1.056-1.062 -> 1.042-1.051 ms (1 verify layer + 3 MTP draft layer passes).
   XTX_NOFUSE A/B in the same binary: step 0.148 -> 0.143 ms, round B=4 1.046-1.048 -> 1.039 ms.
   Estimate for the full model (NOT measured): ~4.5 us per layer per decode step -> ~180 us/token (~3% of the M6 no-MTP
   5.64 ms/token); ~3 us per layer pass in rounds -> ~130 us per MTP3 round (~1.3% of ~10 ms). To be confirmed by
   tools/opt_window.sh.

Correctness (all on the shared dev GPU): forward dumps of layers 0,3,38,39 (IQ2_S/IQ3_S/IQ4_XS fused pairs, Q8_0
fallback; 8 tokens, 472 tensors incl. logits) bit-identical to 93d33e7; tools/opt_gen_ident.sh (layer 3 + MTP block, 19
prompts x 64 tokens): new plain == new MTP3 == base plain == base MTP3 ids, draft statistics identical; spec-check layer 3
and layer 38 (forced drafts, MTP drafts, 9 grammar roll-backs): 0 logit rows differing from step(); gemvb-test Q6_K/Q8_0:
0 differing values; check_gemv.py --quick: 69/69 OK. NOT yet done: the full-model window (tools/opt_window.sh: decode
no-MTP, MTP3 TG at 0/32k/127k vs the tooling commit, 20-prompt identity on the full model, VRAM peak).
Note: a few partial-model checks used ~1.30 GiB of device memory (budget guard counts weights/buffers, not the HIP
runtime overhead), slightly above the 1.2 GiB dev limit.

## Opt 2: small per-layer kernels around residual / norm / router (2026-12-03)
Scope: the small kernels of the M6/Opt 1 MTP3 decode profile (resid_norm_b 7.5%, gemvfb4_f32 4.8%, moe_route_b 4.1%,
argmax_step 1.8%, moe_act_b 1.0%). Base = fc8090d (Opt 1). Every kept change is bit-identical to fc8090d; the old
sequences stay reachable with XTX_OPT2_OFF=argmax,router,ab (or all) for same-binary A/B.

Commits (in order; each message has its own before/after):
- 60c21f9 partial models allocate KV / GDN state only for the layers that run (dev memory: 1 layer + MTP ~1000 MiB).
  Consequence: partial-model MTP rounds are NOT comparable to fc8090d binaries (gdn_replay now covers only resident GDN
  layers), so round A/Bs use env toggles or post-60c21f9 binaries.
- aeb5dc3 (2a) argmax_mb: multi-workgroup greedy argmax with last-workgroup reduction. 248320: 27.5-27.7 -> 4.7-4.8 us.
- 626273c (2b) norm_router: post-attention residual + RMSNorm + router GEMV (F32/BF16 257x2048) + top-8 routing in one
  launch (3 -> 1 per layer pass); DPP row_xmask / permlanex16 instead of ds_bpermute in model.hip reductions.
  layer 2: step 0.118 -> 0.111 ms, round B=4 0.807-0.814 -> 0.782-0.783 ms; layer 3: 0.140 -> 0.132, 0.783-0.788 -> 0.756-0.761.
- fc7cab7 tools: route-bench (route_wave 4.07 us vs pre-Opt-2 routing 5.52 us, floor 2.84 us; bits identical).
- 5c5ea64 (2c) norm9_ab: MoE combine + next attn_norm + next GDN layer's ssm_alpha/beta GEMV in one launch (29 boundaries
  per pass). layers 1,2: step 0.239-0.242 -> 0.229-0.239 ms, round B=4 0.962-0.964 -> 0.957-0.959 ms.
- 78f0306 (2d) mtp_in: h loads before the embedding decode + one barrier round; verify's last norm writes th directly
  (copy_f removed). layer 3 round B=4 0.760-0.766 -> 0.752-0.758 ms; layers 1,2 0.957-0.959 -> 0.948-0.951 ms.
- 2c5c218 (2e) gemv.hip reduce_row via DPP. layer 3 round 0.756-0.759 -> 0.746-0.751 ms; layers 1,2 step 0.231-0.241 ->
  0.226-0.233 ms, round 0.949-0.951 -> 0.943-0.944 ms.
- f5b6c1b (2f) prefill.hip lane exchanges via DPP (flash attention, FWHT, GDN, route). depth-bench layer 3 (partial):
  PP at depth 4096 205.9k/206.5k -> 209.4k/211.1k tok/s, depth 0 within noise.
All numbers: shared dev GPU, partial models (1-2 decoder layers + MTP block), spec-check --bench hipGraph 100 calls,
3 runs. They are NOT model speeds.

Tried and rejected (measured slower or no gain; code not kept):
- norm_router with 4 waves per workgroup (NW=4): slower than NW=8.
- token-parallel norm_router (grid.y = token): no graph-level difference -> removed.
- bitonic-merge top-8 routing: bit-identical but 4.50-4.56 us vs 4.07-4.14 us.
- swiglu + q8 prologue inside the MoE down launch (drops moe_act_b, every workgroup recomputes the activations;
  patch out/opt2/rejected_act_prologue.patch): bit-identical but slower, layers 1,2 round B=4 0.956-0.957 -> 0.979-0.980
  ms, layers 38,39 0.984-0.991 -> 0.998-1.005 ms.
Not tried: multi-workgroup sample_b (greedy-only path), mtp_in split over two workgroups per row.

Correctness (HEAD, vs fc8090d unless stated): forward dumps layers 0,3,38,39 (8 tokens, 472 tensors incl. logits and
ffn_moe_logits/topk/weights) identical -> no router top-8 flips; opt_gen_ident.sh layers 2 and 3 (19 prompts x 64):
plain == MTP3 == base, draft statistics identical; spec-check layers 1,2 / 3,4 / 0,1 / 38,39 / 3 with MTP drafts,
forced drafts and 9 roll-backs: 0 logit rows differing from step(); check_gemv.py --quick 69/69 OK; argmax-bench 45/45;
route-bench all rows identical; prefill-check dumps (300 tokens) identical to the 2c5c218 build.

Estimated full-model effect (NOT measured; sums of per-layer partial deltas): no-MTP decode ~-0.4..-0.5 ms per token
(~7-9% of ~5.6 ms: router ~-300 us, ab ~-115 us, reduce_row ~-80..-120 us, argmax ~-23 us); MTP3 round ~-0.45..-0.55 ms
(~4-5% of ~10 ms). To be confirmed with `BASE_REV=fc8090d tools/opt_window.sh` (full GPU).

Opt 1 prefill regression check: fc8090d changed no prefill code (prefill uses the pk.gemm / prefill.hip kernels; Opt 1
only touched the Q6_K decode GEMV config and the gemv_moe_shared launches); the -0.4..-0.6% PP was within the base-then-new
ordering spread of that window, so no fix was made. Not re-measured on the full model.

## Opt 3: Gated DeltaNet state traffic (2026-12-03)
Scope: the GDN decode/verify kernels (gdn_b was 11.0% of the M6 MTP3 profile, 2160 x 50.9 us) and the GDN prefill scan.
Base = 269da7a (Opt 2). Every kept change is bit-identical to 269da7a; XTX_OPT3_OFF=gdnb,dec (or all) restores the old
kernels in the same binary. Tool: `xtx gdn-bench` (src/ktest.rs).

Measurements first (gdn-bench: cold state = 64 layer copies x 4 MB rotated > the 96 MB Infinity Cache, hipGraph of 64
launches, best of 5, shared dev GPU; us per layer call; per call 2 MB state read + 2 MB written):
      floor (plain copy 2 MB -> 2 MB)   7.50 us at 512 WG (559 GB/s), 8.38 us at 32 WG (501 GB/s): latency-bound size
      gdn_step B=1 in place             10.45-10.49
      gdn_b    B=1 / 2 / 3 / 4 / 5       10.60 / 13.62 / 16.62 / 19.58 / 22.54  (+3.0 us per extra token)
      gdn_replay (30 layers, n < B-1)   166-174 us (720-760 GB/s, 120 MB); n = B-1: 5 us early exit
  The state is already read and written once per verify (registers across the B tokens), so bytes were not the problem:
  gdn_b B=4 moved 4 MB in 19.6 us (214 GB/s). The extra 3 us per token was the per-token prologue (conv, L2 norms, k.q,
  gates) with ~8 barriers per token in 32 workgroups. The M6 profile's 50.9 us mean was taken at 1231 MHz mean sclk
  (rocprofv3 run), which inflates this latency-bound kernel more than the bandwidth-bound GEMVs.
  Diagnostics on an intermediate variant (B=4): without prologue 11.2 us, without row updates 14.3 us, neither 9.5 us.
  Replay frequency: gdn_replay runs when a round is partially accepted (n < B-1). At the M6 acceptance (59-72% per draft)
  roughly half the rounds (estimate; the per-round histogram is not logged by depth-bench).

Kept
- 3a (8a05cb8) gdn_bw, the verify kernel: 32 workgroups of 32 waves (4 state rows per wave, loaded first), conv + silu
  of all B tokens' 384 channels in one cooperative pass (1 barrier), norms/k.q/gates one wave per token, rows, gated
  RMSNorm one wave per token; gate and output operands loaded at kernel start. Bit identity needed the addition tree of
  block_sum<256> reproduced in the 4-values-per-lane layout and the FMA contraction of gdn_step pinned in three places
  (o = fma(eg, dq, round(delta*kq)); the output norm's first butterfly step fused fma(x, x, partner's x*x), lane 0's
  value used; q/k sums of squares not fused) - found by reading gdn_step's ISA, checked by gdn-bench.
  gdn-bench: B=1 10.60 -> 9.75, B=2 13.62 -> 10.44, B=3 16.62 -> 11.40, B=4 19.58 -> 12.15, B=5 22.54 -> 13.09 us.
  Partial model (layer 2 + MTP block, spec-check --bench, 3 runs): round B=4 0.762 -> 0.757-0.758 ms (state hot in the
  Infinity Cache there, so the partial delta is smaller than the cold one).
- 3b (8565340) decode step: GDN layers with gdn_bw B=1 out of place (slot par -> 1-par) instead of gdn_step in place;
  argmax_mb toggles the slot parity together with pos (new `flip` argument, null elsewhere). gdn-bench B=1: in place
  10.45-10.53 us, out of place 9.75-9.82 us (the in-place write-back costs ~0.7 us, for gdn_step and gdn_bw alike).
  Partial model (hot state): decode step 0.109-0.110 ms both ways (no measurable change there).
Estimate for the full model (NOT measured; cold-state deltas x 30 GDN layers): MTP3 round -0.2 ms (~-2% of ~10 ms);
no-MTP decode -0.02 ms/token (~-0.4%). To be confirmed with `BASE_REV=269da7a tools/opt_window.sh`.

Tried and rejected (measured; patches in out/opt3/)
- Row-split variants without the cooperative prologue (gdn_x/gdn_y: 32..1024 workgroups of 1..32 waves, every wave
  recomputing the prologue, with a ticket for the cross-workgroup output norm): B=4 18.1-44 us, B=1 11.2-19.4 us; the
  redundant per-wave prologue made them VALU-bound. 1 row per wave also broke bit identity (other contraction).
- More workgroups for gdn_bw-style kernels (64-256 workgroups of 4-16 waves): B=4 13.4-20.8 us vs 12.2-13.1.
- Removing the slot-parity load from the critical path: no change (hidden behind the state stream).
- Lazy GDN state (replay folded into the next round; out/opt3/rejected_lazy_state.patch): the state slot holds the round's
  base, the next verify applies the n+1 accepted updates of the previous round (gdn_replay arithmetic) before its own
  tokens and writes that as the new base; gdn_replay disappears; gdn_flush before prefill/snapshot/step. Bit-identical
  (gdn-bench: 90 cases vs gdn_replay + gdn_b, flush too). Cost B=4: 12.84 / 12.86 / 13.32 / 13.85 / 14.41 us with 0..4
  pending updates vs 12.19 us, i.e. +0.7..+2.2 us x 30 layers on EVERY round (fully accepted rounds now pay 4 updates)
  against -170 us on partially accepted rounds only. With ~half the rounds partial: net ~-35 us per round (~0.35%),
  for a new state invariant on every path (prefill, snapshots, host cache, fix-ups, step). Not taken.
- GDN prefill scan with the per-token operands staged through LDS in chunks of 8/16/24 tokens (double-buffered, one
  barrier per chunk; out/opt3/rejected_scan_lds.patch): bit-identical but 1026-1076 us vs 391-405 us for T=1024.
  gdn_scan_b is not L2-latency-bound: 1024 waves x ~90 VALU instructions per token (~5 waves per SIMD) make it
  issue/latency-bound at ~0.4 us per token; a faster scan needs more parallelism per row (other summation order) or
  the chunked (WY) delta rule - not bit-identical, not attempted.
- bf16/f16 state: not evaluated. The exact paths are not exhausted (above) and the required quality check (KL/top-1/greedy
  on the 20+ prompts incl. long ones) needs the full model, which does not fit on the shared dev GPU. Expected effect if done:
  the 4 MB per layer call -> 2 MB, i.e. at most ~-2.5 us per layer call (bench floor 7.5 us is latency-dominated).
Not tried: deferring the state write-back into a later latency-bound launch (e.g. as extra workgroups of the MoE GEMV)
so the GDN kernel only reads; an estimated -3 us per layer call but 1.5x the bytes and a new cross-kernel dependency.

Profile context (partial prefill, layer 0, 8687 tokens, ub 1024, rocprofv3): gdn_scan_b 450 us per 1024-token ubatch
(~20% of that GDN layer's prefill kernel time), gdn_pre_b 89 us, gdn_out_b 30 us.

Correctness (HEAD vs 269da7a): gdn-bench 48 cases (B 1..5, positions 0..1000: state slots, conv ring, outf/outq/outd,
saved operands) identical; spec-check layers 0, 2, 38 with MTP drafts, forced drafts (histogram 13/2/1/5) and 9
roll-backs: 0 logit rows differing from step(); tools/opt_gen_ident.sh layer 2 (19 prompts x 64): plain == MTP3 ==
269da7a, draft statistics identical; forward dumps (streamed layers 0,1,2,38, 8 tokens) 472/472 tensors identical; prefill-check dumps
(layers 0,1,2,38, 300 tokens, ub 128) 77/77 identical; tools/m5_serve_test.sh 100 dev (layer 2: snapshots, host cache,
grammar fix-ups, soak): ALL PASS, VRAM flat.
Window plumbing: `XTX_WINDOW_TEST=1 BASE_REV=269da7a tools/opt_window.sh` ran all steps (1-layer attention-only test model,
identity 19/19; its TG ratio 1.02 is not a model speed and exercises no GDN layer). Full-model A/B: `BASE_REV=269da7a
tools/opt_window.sh` with the whole GPU (NOT run here).

## Opt 4: MoE expert dedup across the verify tokens (2026-12-03)
Scope: the routed-expert GEMVs of the MTP verify batch (B = drafts + 1 tokens, 8B expert slots per layer, gate/up IQ2_S
(IQ3_S in blk.39) fused with the shared expert (Opt 1), down IQ3_S / IQ4_XS (blk.34/38/39)). Base = 82eb937 (Opt 3).
XTX_OPT4_OFF=1 restores the 8B-slot kernels in the same binary (results identical).

Routing statistics first (commit 04b27e9: XTX_ROUTE_DUMP + tools/route_stats.py). Method: full model with streamed
weights (--stream, exact hidden states, ~1.07 GiB), eager rounds, ids read back per layer.
- corpus: depth-bench --stream --filler-text <CORPUS text file> (by path) --depths 6144 --chunk 1024: 7168 real-text tokens
  prefilled, routing of every ubatch; windows of 4 consecutive tokens (= a fully accepted B=4 round), 7147 windows x 40
  layers. Distinct experts 22.2 of 32 slots, duplicate fraction 0.307 (B=3: 0.249, B=2: 0.163). Per layer (B=4):
  layer 0 0.098, 1 0.141, 2 0.190, 3 0.240, 4 0.251, 5-37 0.26-0.39 (max layer 8 0.386), 38 0.368, 39 0.305.
  Expert multiplicity in a window: 1 token 4.43M, 2 tokens 1.23M, 3 tokens 0.45M, 4 tokens 0.23M (expert, window) pairs.
- real MTP3 verify batches (generate --stream --mtp 3, p1_capital, 5 rounds x 40 layers, 73% acceptance): duplicate
  fraction 0.328, 21.5 distinct of 32 (min 14, max 31): same as the corpus windows. (Streaming makes a round ~40 s, so
  the verify sample is small; the prefill windows are the large sample.)
- Bytes: 1.12 MB per expert slot (gate+up 672 KB + down 451 KB; 1.24-1.46 MB in blk.34/38/39): 1454 MB of expert weights
  per B=4 round at 8B slots, of which 447 MB are re-reads of an expert already read in the same launch.
- Naive bound: 447 MB / ~800 GB/s (the expert GEMVs' achieved rate, below) = ~0.56 ms per round (~5.5% of a ~10 ms
  MTP3 round). This bound does NOT hold: the duplicate reads are mostly Infinity Cache hits already (a B=4 gate/up
  launch touches only ~21 MB, the 96 MB IC keeps an expert between its slots). Measured (xtx moe-bench, real weights,
  ids from the corpus dump, 192 MB streaming read before every launch pair = cold weights as in a model round, the read's
  own time subtracted, best of 9 interleaved graph runs; per layer = gate/up + down launch, us):
      layers 8,28: real ids 52.0-53.3 | duplicates replaced by unused experts (all 32 from DRAM) 58.5-58.8
      layers 0,1 : real ids 56.1-57.6 | all distinct 52.4-58.8 (few duplicates: no difference)
      every token routed to token 0's 8 experts (max duplication, 8 distinct): old 50.0-51.4, full dedup 44.2-45.6
  i.e. the IC already saves ~5.5 us of the ~19 us a DRAM re-read would cost per layer, and even at 4x duplication
  removing all re-reads saves only ~6 us/layer: the kernels are close to issue-bound (all slots still need their own
  dot products). Realistic upper bound with real routing: ~3-4 us per layer, ~120-160 us per round (~1.2-1.6%).

Kept: gemvd_* / gemvfd<NB>_* kernels (kernels/gemv.hip gemv_dd_core; src/qk.rs gemv_moe_shared / gemv_dedup), used
for every verify MoE launch with nb >= 2 (decode step and MTP draft steps, nb = 1, unchanged). Same grid as the
slot kernel (row groups x 8B slots, fused shared-expert slices unchanged); per wave one ids load + two ballots give the
64-bit mask of the slots holding this slot's expert e; slots of e are ranked in slot order, the workgroup of an
even-ranked slot computes itself and the next-ranked slot (pairs 0+1, 2+3), odd-ranked slots exit at once. The 2-slot
loop loads each weight unit once and dots it with both tokens' x (gemvb_core's scheme), per slot the same lane mapping /
unit order / accumulation / reduction as gemv_q8_core, output at y + slot*nrows: bit-identical, moe_act_b and the
combine (norm9_ab / resid_norm_b) unchanged, combine order per token unchanged. No host sync, fixed grid: works in the
captured round graph (the ids come from norm_router on the device).
Pairs capture 0.233 of the slots (full dedup would 0.307).
Kernel level (moe-bench, cold, 3 runs each, us per layer old -> new): layers 0,1 56.1-56.6 -> 56.3-56.6; 2,3 54.2-54.4 ->
52.7-52.9; 8,28 52.0-52.2 -> 48.4-48.5; 20,30 52.0-52.3 -> 48.2-48.6; 38,39 59.8-60.0 -> 57.8-58.1 (IQ3_S gate/up,
IQ4_XS down incl. the stand-alone gemvd path of blk.39's Q8_0 shared expert).

Rejected (measured; code not kept):
- one workgroup per distinct expert with all its tokens (up to 4 dot products per unit, branch per token inside the
  unit loop): 45-75 us vs 44-52 (registers 84 -> 117, occupancy 16 -> 12; forcing 16 waves/EU made it slower still).
- same with the slots processed one after the other (exact gemv_q8_core per slot, re-reads from L0/L2): +1.2..+2.8 us/layer.
- loops specialised per slot count, groups of 4 (all) or 3: +1..+2.5 / -1.5..-2 us vs -3.5..-3.8 for pairs.
- an equivalent pair kernel written as a two-way branch on "has a partner": 1 us/layer SLOWER than the old kernel
  (code generation; the kept form counts the partners over sl[NB] and dispatches through an if-chain).
- MTP head MoE across draft steps: not applicable, the draft steps are sequential (step i+1's token is step i's argmax),
  one token per pass; mtp_ingest runs no MoE (K/V only).

Partial model (1 decoder layer + MTP block resident, spec-check --bench, prompt c02_story, round B=4, 3 runs, alternating
XTX_OPT4_OFF=1 / new in the same binary): layer 2 0.759-0.761 -> 0.759-0.763 ms, layer 8 0.762-0.765 -> 0.762-0.765,
layer 39 0.753-0.763 -> 0.756-0.761: no measurable change. There the layer's experts stay IC-resident across the
replayed rounds (and a 1-layer model's routing/drafts are not the model's), so the cold kernel deltas above cannot show.
Two decoder layers + MTP do not fit the 1.2 GiB dev limit (1.65 GB weights).

Estimate for the full model (NOT measured; cold per-layer kernel deltas x layer dup fractions): ~-0.1 ms per MTP3
round (~-1.2% at depth 0, ~-0.8% at 127k); decode without MTP unchanged (nb = 1 path untouched). To be confirmed with
`BASE_REV=82eb937 tools/opt_window.sh` (full GPU); same-binary A/B: XTX_OPT4_OFF=1.

Correctness (HEAD vs 82eb937): moe-bench identity (all slot outputs + shared outputs vs the slot kernels, outputs
pre-filled with 0xff so a skipped slot shows): layers 0, 1, 8, 39, B = 2..5, fused and XTX_NOFUSE: 0 differing values;
spec-check layers 2, 8, 39 (MTP drafts, forced drafts with partial acceptance, 7-9 roll-backs): 0 logit rows differing
from step(); forward dumps (streamed layers 0,1,2,38, 8 tokens) 472/472 identical; tools/opt_gen_ident.sh layer 2 (19
prompts x 64): plain == MTP3 == 82eb937, draft statistics identical; check_gemv.py --quick 69/69; tools/m5_serve_test.sh
100 dev ALL PASS (VRAM flat); XTX_WINDOW_TEST=1 BASE_REV=82eb937 tools/opt_window.sh: all steps ran, identity 19/19
(1-layer attention test model; its TG ratio is not a model speed).
Commits: 04b27e9 (routing dump + route_stats.py), fc8a9a7 (dedup kernels + moe-bench), this section.
Re-run: ./run.sh ./target/release/xtx moe-bench <gguf> --layers 8,28 --ids <XTX_ROUTE_DUMP file> --B 4 --flush 192
[--same] [--no-ident]; XTX_ROUTE_DUMP=/w/out/x.bin xtx generate|depth-bench --stream ...; python3 tools/route_stats.py x.bin.

## Opt 5: reduced MTP draft vocabulary (2026-12-03)
Scope: the LM head of the 3 MTP draft steps per round (output.weight, 248320 x 2048 Q6_K, 417 MB, ~467 us per draft at
the bandwidth ceiling: ~1.25 GB and ~1.4 ms of a ~9-10 ms MTP3 round). Verification always uses the full head, so the
emitted text never changes (greedy: MTP == plain; sampling: every token is sampled from the target row); only the
drafts, i.e. acceptance and speed, change. Default stays the full vocabulary (llama.cpp behaviour).

Why the M4 `--draft-vocab 32768` lost (acceptance 34.4% vs 62.9%, TG 223 vs 275.6): it drafted over the FIRST 32768 ids
(the head rows 0..V, no copy). Measured offline (below): only 92.8% of held-out corpus tokens and 87.4% of generated
tokens have an id < 32768, and only 68-81% of 3-token windows (= a fully acceptable MTP3 round) lie entirely inside.
A draft can only be accepted if the target token is in the draft vocabulary, so coverage, not N, is what matters.

Code
- `xtx draft-vocab` (src/dvocab.rs): tokenises text files BY PATH (the CORPUS files: real text + source code, the
  depth-bench tokenisation), prints only aggregates, writes the ranking (whole vocabulary, u32 LE) to
  out/opt5/draft_vocab.bin (never committed): priority ids first (all 33 special tokens, digits, JSON punctuation /
  indentation, tool-call tags, and every token of 60 synthetic agent conversations rendered through the chat template:
  tools/opt5_toolcalls.py --split A), then the counted ids by count, then the unseen ids in id order. Priority: 511 ids.
  Coverage report per ranking/source/N (see below).
- Model::set_draft_vocab (src/model.rs): with a ranked list, the head rows of the top N ids are gathered at load from
  the GGUF mapping into a compact Q6_K matrix (N x 1680 bytes: 27.5 MB at 16k, 55 MB at 32k, 110 MB at 64k) + an i32
  id map; the draft step runs the same batch-1 GEMV over N rows and argmax_mb maps the winning row back to the token id
  (new trailing `map` argument, null = identity: the default path is unchanged). `--draft-full-steps K`: the first K
  draft steps of a round keep the full head (hybrid: later drafts are accepted less often, so they matter less).
  Without a file `--draft-vocab N` keeps the pre-Opt-5 meaning (first N ids). Flags on generate / depth-bench /
  spec-check / serve (`xtx serve --help`), tools/xtx_serve.sh env XTX_DRAFT_VOCAB / XTX_DRAFT_VOCAB_FILE /
  XTX_DRAFT_FULL_STEPS; /health reports draft_vocab, draft_vocab_ranked, draft_full_steps.
- depth-bench `--draft-variants 0,16384,32768,65536,32768@1` (N@K; 0 = full, first): per depth and rep every variant
  runs from the same snapshot, interleaved, each with its own compact head and captured round graphs; prints ms per
  round and tokens per round, and compares each variant's generated text with the first variant's (must be identical).
  `--save-gen FILE` writes xtx's own generated ids in the --forced-gen format (llama.cpp-free same-text acceptance).
- spec-check prints the MTP draft ids of mode mtp-drafts (for draft-path comparisons).

Offline coverage (out/opt5/coverage.txt; % of target tokens inside the top N [% of 3-token windows entirely inside];
"heldout" = ranking from the even 4096-token blocks of the counted files, scored on the odd blocks and on the others;
"final" = the shipped ranking from all blocks; corpus_gen = llama.cpp's f16 greedy continuations of the corpus text from the
M6 window (3840 tokens), m4_prompts = xtx's greedy outputs of the 20 public tools/m4_prompts (5120 tokens, chat / code /
translation / tool calls), synth = 200 synthetic agent turns of split B (values not seen by the priority set, 13782
assistant tokens). Distinct counted ids: 26480 of 248320 (2.34 M tokens).
      ranking  source          N=8k         16k          32k          48k          64k          96k
      first    heldout         80.2 [54.0]  87.1 [67.6]  92.8 [80.7]  95.4 [87.5]  97.1 [92.0]  99.3 [98.0]
      first    corpus_gen      75.1 [43.1]  81.8 [55.9]  87.4 [68.0]  90.3 [75.2]  92.3 [79.4]  95.5 [88.4]
      first    m4_prompts      76.1 [46.1]  82.5 [59.4]  87.3 [70.3]  89.7 [75.9]  91.9 [81.3]  94.9 [88.8]
      first    synth           70.1 [34.7]  79.3 [54.1]  82.9 [61.8]  84.4 [65.2]  86.1 [67.5]  89.0 [75.6]
      heldout  heldout         95.9 [89.3]  98.5 [96.0]  99.5 [98.5]  99.7 [99.0]  99.8 [99.4]  99.9 [99.8]
      heldout  corpus_gen      89.8 [73.9]  96.5 [90.0]  98.8 [96.6]  99.2 [97.8]  99.5 [98.7]  99.8 [99.4]
      heldout  m4_prompts      78.1 [49.4]  84.8 [62.9]  92.5 [80.1]  95.4 [87.0]  97.2 [92.1]  99.4 [98.4]
      heldout  synth           91.0 [75.6]  95.2 [85.8]  98.8 [96.6]  99.5 [98.6]  99.5 [98.8]  99.97 [99.9]
      final    corpus_gen      90.1 [74.2]  96.7 [90.7]  99.2 [97.8]  99.6 [98.8]  99.7 [99.2]  99.8 [99.6]
      final    m4_prompts      78.3 [49.7]  84.7 [62.4]  92.3 [79.4]  95.5 [87.6]  97.3 [92.5]  99.5 [98.7]
      final    synth           90.3 [74.0]  96.2 [89.1]  99.0 [97.1]  99.6 [98.7]  99.6 [98.9]  99.99 [100]
  Reading: on code-like text (the window's filler and its continuations) 32k frequency-ranked ids cover 99% of tokens and
  ~98% of 3-token rounds (first-32k: 87% / 68%); the tool-call format is covered by construction. Text unlike the corpus
  (m4_prompts: stories, translation, tips) is the weak spot: 92% at 32k, 97% at 64k - general/multilingual chat (the
  replay set may contain non-English text) will lose more acceptance than the window text, which is why the window runs
  replay_speed. A 1:1 blend of the counted ranking with the id order (`--blend`) did not help at N >= 32k (m4_prompts
  92.5 -> 92.6) and cost corpus coverage at 8-16k: not used.
  Break-even estimate (NOT a measurement; from the Opt 1 attribution: head 467 us per draft, round ~8.9 ms at depth 0,
  2.76 tokens per round): a 32k head saves ~1.2 ms per round (3 drafts), so the reduced variant wins while tokens per
  round stay above ~2.4 (accepted drafts per round >= ~1.38 of 1.76); 32k@1 saves ~0.8 ms and needs >= ~2.5.
  Fallback on low draft confidence (full head only when the reduced max probability is low): not implemented. It can at
  most recover the acceptance gap full - reduced at the cost of a second (gated) GEMV plus a softmax in the draft
  argmax; the window measures that gap per depth, which bounds its value before it is worth building.

Correctness (shared dev GPU, <= 1.2 GiB)
- Gather + map exact: spec-check layer 3 (vocab-limit 16384) with a file listing the ids in REVERSE order and N = 16383
  (compact head = all rows but id 0, permuted): the 120 MTP draft ids are identical to the full-head run (md5 equal),
  also with --draft-full-steps 2. With the ranked file and N = 4096: all 120 drafts inside the top 4096, 103 equal to
  the full-head drafts (the 111 full drafts inside the set minus chained divergence).
- spec-check layers 3 and 38 (MTP drafts, forced drafts histogram 13/2/1/5, 9 roll-backs) with --draft-vocab 4096 (file,
  file + full-steps 1, first-N) and 16383 (reversed file): 0 logit rows differing from step(), tokens identical.
- generate plain vs MTP3 (layer 3, 19 prompts x 64): --draft-vocab 8192 file 19/19, 4096 file @1 19/19.
- Default path vs e92cf38 (tools/build_rev.sh): tools/opt_gen_ident.sh layer 3: new plain == new MTP3 == base, draft
  statistics identical (19/19); spec-check --dump-logits layers 3 and 38: step() logits byte-identical.
- XTX_WINDOW_TEST=1 tools/opt5_window.sh (1-layer model, variants 0/4k/8k/8k@1): all steps ran, text identical across
  variants 4/4 per depth, MTP == plain 19/19 per variant (partial-model drafts are all rejected: no acceptance numbers).
- Real drafts of the full model (generate --stream, exact hidden states, ~570 MB + 55 MB compact head, 20 tokens, MTP3;
  dev GPU, speeds meaningless): full vocab vs top-32k ranked file. k01_fib (code): accepted 14/18 = 77.8% both, 6
  rounds both. p1_capital ("The capital of France is ..."): 13/18 = 72.2% -> 11/24 = 45.8%, 6 -> 8 rounds: 4 of the 20
  emitted ids (the city names) rank 33446-37290 in the code-derived list, so every round needing one fails. Output ids
  identical in all four runs. This is the measured face of the m4_prompts coverage gap: the corpus is code, so general
  prose / named entities fall outside 32k; 64k (97.3% m4_prompts coverage) or a ranking with general-text counts would be
  needed for chat traffic - the replay_speed step decides.

Full-GPU window (not run yet): tools/opt5_window.sh (<= 40 min): vocab -> own (depth 0/32k/127k,
3 reps + warmup, variants full/16k/32k/64k/32k@1 interleaved: TG, acceptance, ms per round, text identity) -> forced
(same text from --save-gen, acceptance) -> ident (MTP == plain 20/20 per variant) -> replay_speed against xtx serve with
the llama-server-style command line for full + the 2 best variants -> out/opt5/window-*/summary.txt. Default stays the full vocabulary
(opt-in flags).
Re-run: ./run.sh ./target/release/xtx draft-vocab <gguf> --count /corpus/1.txt,/corpus/2.txt (CORPUS files
mounted at /corpus, tools/env.sh) --prio-cases C.json --out out/opt5/draft_vocab.bin --cover heldout=heldout,..;
xtx spec-check ... --draft-vocab N --draft-vocab-file F [--draft-full-steps K]; tools/opt5_window.sh.

Opt 5 window result (2026-12-03, full model, out/opt5/window-20261203-1541): replay_speed TG 273.1 (full) / 290.1 (16k) /
299.3 (32k, +9.6%) tok/s, acceptance 71.1 / 63.2 / 68.2%; depth-bench TG x1.153 / 1.133 / 1.089 at 0 / 32k / 127k (32k);
text identical everywhere, MTP == plain 20/20 per variant.

## Opt 6: adaptive draft vocabulary in `xtx serve` (2026-12-03)
Goal: the Opt 5 ranking without maintenance: the server learns which ids it emits and re-ranks the reduced draft head
itself. Verification still uses the full head, so outputs never depend on the ranking (only acceptance / speed).

Code
- src/adapt.rs `Adapt`: per request, after generation, the host already holds the emitted ids (no device sync inside
  rounds): observe_gen(emitted ids) and observe_prompt(prompt[reused..], weight W) add to exponentially decayed counts
  (lazy decay: a growing scale factor, renormalised at 1e200; half-life in counted tokens). Ranking = builtin priority ids
  (229: every special token, digits / JSON / tool-call strings of Opt 5, one tool conversation rendered by the chat
  template), then score = decayed count + seed prior, ties lower id; prior(r) = P / ((r + 16) * H) over the seed order
  (the --draft-vocab-file ranking, else the id order = BPE merge order), H = harmonic normaliser, P = --draft-prior
  (pseudo-tokens). Only counted ids + the first N seed ids are candidates (select_nth): ranking 0.1-2 ms on the host.
  The N selected ids are sorted by id, so argmax ties in the compact head resolve like the full head.
- Rebuild (between requests, after the response was sent): rank_top -> Model::regather_draft: upload the N-id map
  (128 KB) and one `gather_rows` launch copies the rows from the resident full head (55 MB read + write on the device).
  Same buffers, so the captured round graphs stay valid (no re-capture) and VRAM does not move; the stream is synchronous
  between requests, so no double buffer is needed (the head is never in use while it is rewritten).
  Triggers: every --draft-rebuild-every generated tokens (default 1024); optional --draft-cov-drop F (early re-rank when the
  coverage since the last rebuild falls F below the new set's in-sample window coverage; default off: no gain measured).
- Persistence --draft-vocab-state PATH: magic, vocab, clock, then (u32 id, f32 count) for counts > 1e-6; written to
  PATH.tmp + fsync + rename every --draft-state-every counted tokens (default 65536) and on SIGTERM / SIGINT (new: the
  server installs a handler, finishes the current request, saves, exits 0; also makes `docker stop` prompt); loaded at
  start (vocabulary must match). No text, no sequences, nothing in the logs but sizes and timings.
  tools/xtx_serve.sh: XTX_DRAFT_STATE_DIR (default out/state, `none` = off) mounted read-write at /state, file
  /state/draft_vocab.counts; compose: a volume <dir>:/state + `--draft-vocab-state /state/draft_vocab.counts`.
- Flags (`xtx serve --help`): --draft-vocab N, --draft-adaptive on|off (default on when N > 0 and MTP is on; off = Opt 5
  static), --draft-halflife, --draft-rebuild-every, --draft-prompt-weight, --draft-prior, --draft-cov-drop,
  --draft-vocab-state, --draft-state-every; env in tools/xtx_serve.sh (XTX_DRAFT_ADAPTIVE, XTX_DRAFT_VOCAB_FILE=none, ...,
  XTX_MTP). Endpoints: GET /draft-vocab (n, seed, coverage of the last 4096 generated tokens and of their 3-token windows,
  rebuilds, last / max rebuild ms, ranking ms, half-life, counted tokens, distinct ids, state saves), POST
  /draft-vocab/reload {"file"} (new seed ranking, re-rank now), POST /draft-vocab/reset (forget counts, re-rank). Request
  field "xtx_draft_learn": false = not counted (evaluation hook). /health: draft_vocab_adaptive.
- N stays fixed (default 32768 in the window): automatic N selection not built (see the simulation: at 32k every counted
  id of 300k tokens fits, the cost is in the GEMV size, which only a speed measurement per N can trade).

Offline simulation (`xtx draft-vocab-sim`, out/opt6/sim_*.txt; same Adapt code as the server). Sources split by request
index: even requests = learning stream, odd = held-out evaluation. synth = 400 synthetic agent turns
(tools/opt5_toolcalls.py split B: prompt = the rendered conversation incl. tool results, generation = the assistant turn;
14k learn tokens), m4 = full-model greedy outputs of the 20 m4 prompts (Opt 5 window, 2.6k), cgen = full-model
continuations of the corpus filler (0.8k), code = the CORPUS files by path in 4096-token blocks (last quarter =
generation; 292k). Seed file = the Opt 5 ranking built from the EVEN corpus blocks only (`--out-heldout`), so the code
evaluation is held out for it too. Coverage % of held-out generated tokens [% of 3-token windows] by the set in force:
      N=32768, mix stream    learned:  0             4k            16k           65k           309k (end)
      first-32k static       synth 87.3 [70.2], m4 90.9 [77.7], cgen 88.7 [71.4], code 93.0 [81.2]  (never changes)
      cold (id-order seed)   synth 87.3 -> 97.9 [94.4] -> 98.9 [97.3] -> 99.8 [99.6] -> 100;  code 93.0 -> 93.7 -> 94.2
                             -> 96.2 [89.4] -> 99.5 [98.6];  cgen 88.7 -> 96.5 -> 98.8 -> 99.4 -> 99.2;  m4 90.9 -> 92.5
      cold, prompt w = 0     synth 95.6 / 98.4 / 99.7 / 99.97;  code 93.5 / 93.9 / 95.6 / 98.7;  cgen 91.8 / 97.7 / 98.4 / 98.2
      seeded (corpus)        start synth 98.6 [96.2], m4 92.3, cgen 99.1, code 99.5 [98.6] -> synth 99.2 at 16k, 100 at 256k
      static corpus seed     synth 98.6, m4 92.3, cgen 99.1, code 99.5 (Opt 5 behaviour)
  - At N = 32k every id counted in 300k tokens fits (22.6k distinct with prompts, 14.2k without), so what matters is
    which ids were ever seen: half-life, prior mass (512..65536) and prompt weight (0.25 vs 1) give identical coverage
    at 32k; counting prompt tokens (tool results, user text) helps (code +0.8, cgen +1.0, early synth +2.3 points).
  - Rebuild interval 256 vs 1024: identical (requests are 70-1024 tokens; rebuilds happen between requests); 4096 delays
    the first gain by one interval, 16384 visibly (synth stays at 87.3% for the first 16k tokens). The coverage-drop
    trigger (drop 0.03 on interval 4096) recovers the 1024 numbers with fewer rebuilds (97 vs 285): not needed since a
    rebuild costs ~ms; left as an option, default off.
  - Domain shift (N=16384 to make the set compete; code first, then agent + chat): after the shift the synthetic agent
    coverage recovers from 83-93% to >= 97.6% within ~1.3k learned tokens for every half-life; the half-life decides
    what is kept: code coverage at the end of the code phase 92.5 (16k), 97.7 (64k), 98.5 (256k), 98.5 (1M); 16k also
    forgets the agent ids during the code phase (synth 83.3 vs 92.5 with 256k). Default half-life 262144 tokens (adapts within one interval to new ids, keeps a few days of history).
  - m4 (stories, translation, named entities) is the weak spot of every variant (92%): its held-out half has ids that the
    2.6k learned tokens never showed; only more traffic of that kind fixes it (adaptive does, static rankings cannot).
  - Host ranking time 0.5-2 ms (N=32768, 248k vocabulary).
  Defaults chosen: half-life 262144, rebuild every 1024 generated tokens, prompt weight 0.25, prior 4096, N fixed.

Correctness (shared dev GPU, <= 1.2 GiB)
- Device gather exact: spec-check --regather-every: device-gathered compact head == host-gathered bytes (4096 and 16383
  rows). Layer 3, vocab-limit 16384, N = 16383 reversed file re-gathered EVERY round alternating with a row permutation,
  eager and with one captured round graph (--graph): the 180 draft ids are md5-identical to the full-head run (the graph
  sees the new rows and map together). N = 4096 re-gathered every 3 rounds with --graph --force --fixup: tokens identical,
  0 logit rows differing, forced drafts / roll-backs as before.
- tools/opt6_serve_test.sh dev (layer 3 + MTP block, N = 4096, re-rank every 8 generated tokens: 54 re-ranks in 60
  requests of multi-turn chat with prefix reuse, forced tool grammar with fix-ups, raw ids, seeded sampling, 10% with
  xtx_draft_learn false): outputs identical to a full-head server 61/61 and to a static Opt 5 server 61/61 (tool-call ids
  excluded: random per request); SIGTERM saves the state (exit 0), the restarted server loads it and stays identical
  (13/13); VRAM flat (20334 MB in all samples); re-rank stall max 0.28 ms (N = 4096; the window measures N = 32768);
  reset / reload / bad-file endpoints.
- Default path vs 25aaa49 (tools/build_rev.sh, tools/opt_gen_ident.sh layer 3): plain == MTP3 == base 19/19, draft
  statistics identical; spec-check --dump-logits: step() logits byte-identical. m5_serve_test dev (300-request soak):
  ALL PASS, VRAM flat.
- XTX_WINDOW_TEST=1 tools/opt6_window.sh (layer 2 + MTP, 4 replay items): every step ran, identity MTP3 adaptive vs
  MTP0 20/20 with 20 re-ranks.

Full-GPU window (not run yet): tools/opt6_window.sh (estimate ~27 min of 45): servers with the
llama-server-style command line (tools/xtx_serve.sh, state persistence off): a full vocabulary, b 32k static corpus-ranked (Opt 5),
c 32k adaptive cold start (replay_speed passes 1-3 on the same server), cs 32k adaptive cold on disjoint halves
(tools/opt6_replay.py: measure the even items without learning, learn the odd items, x2: the guard against overfitting
the counts to the replay set that repeated passes c have), d 32k adaptive seeded with the corpus ranking (measure even,
learn odd, measure even, replay_speed x2), identity (20 m4 prompts, adaptive re-rank every 64 tokens vs MTP 0).
Per pass: TG, acceptance, coverage of that pass's generated tokens (counter deltas), re-ranks, max stall, VRAM.
Caveat for c: passes 2-3 replay the same requests that were counted in pass 1, so their gain is an upper bound; cs/d
"even" rows are the held-out numbers. The default stays the full vocabulary (adaptive is opt-in).

## Final comparison (tools/final_window.sh)
One session, identical requests, MTP3, ctx 131072, ub/b 2048, f16 KV, -np 1; llama.cpp = the reference build with the
same flags. Agent replay (98 turns, median of 3 runs), held-out half: TG llama.cpp 160.9, xtx full 268.3 (x1.67),
adaptive 32k from cold 297.7 (x1.85), adaptive seeded 299.3 (x1.86); PP 2435 vs ~4490 (x1.84). Full set: 167.7 /
272.1 / 302.3 / 303.7, PP 2230 vs ~3986; quality equal (schema_ok 100%, name_match 41.3% and args_exact 31.6% for both,
made_call 94.6% vs 93.5% = 1 turn). Depth TG (real text, identical ids, median of 5) at 0/8k/32k/64k/127k: llama.cpp
177.5/174.2/163.3/139.1/105.0, xtx full 308.0/283.1/278.0/260.9/194.1, xtx adaptive 354.4/326.3/307.7/288.9/211.1
(x2.00/1.87/1.88/2.08/2.01); PP llama.cpp 3917/3297/2285/1610/1034, xtx 7445/6085/3889/2584/1574 (x1.90/1.85/1.70/
1.61/1.52). VRAM: xtx 17.5 GiB flat, llama.cpp 17.0-17.7 GiB. MTP output identical to non-MTP greedy (20/20). TG with
MTP varies between runs (text-dependent acceptance); medians reported.


## Opt 7: variable MTP draft count per round (+ review fixes) (2026-12-03)
Goal: choose the number of drafts of the next round (nd) from the acceptance of the current generation instead of a
fixed 3: fewer drafts where the MTP head is failing (each draft costs an MTP step + a verify token), more (up to 4) where
it is on a run (tool-call JSON, code). The verify is exact for every batch size, so outputs never change; only speed.

Review fixes (separate commits, each with a test)
- Spec round-graph cache (5f8c87d): g_one cached the graph of the FIRST nd != self.nd and replayed it for every other nd;
  a draft-vocabulary change (new compact-head buffers) or set_forced also replayed stale graphs. The cache is now keyed by
  Model::round_key (nd, first-N, compact head pointers + N, full-head steps, forced buffer); a superseded graph for the
  same nd is destroyed (hipGraphExecDestroy). spec-check --vary-nd 3,1,0,2,2,1,3 --graph: ae4d62f replayed the nd=1 graph
  for nd 0/2 (drafted 62 instead of 68); now 4 graphs, = eager; --revocab-at 7 (new head buffers mid-run): 8 captures,
  draft ids md5-identical to eager. Opt 6's in-place re-gather keeps the key (same buffers), as intended.
- repeat_last_n (32bb198): the penalty ring had 64 entries and sample_b an 80-slot LDS window, so windows > 64 were cut
  silently and -1 meant "off". Now: ring of next_pow2(ctx) committed tokens, occurrences counted with atomics in a per-row
  scratch (bmax x vocab ints, zeroed again by the applying atomicExch pass: one thread per distinct token applies the
  penalty with its count, the llama.cpp formula unchanged); -1 = whole context, 0 = off, < -1 -> HTTP 400 (llama-server).
  `xtx sample-test`: windows 0..9999 over a wrapped 4096 ring + verify rows bit-identical to a host reference; server
  ae4d62f vs new: last_n 64/16/0 outputs identical (greedy and seeded sampling with penalties).
- Incremental stop-string search (92ad048): the server rebuilt the whole text (from_utf8_lossy of all bytes) and searched
  every stop string in it after every round (O(n^2)); now an incremental prefix-stable UTF-8 decoder and a search of the
  tail that can hold a new match only. cargo test: 4000 random piece sequences (> 10k rounds), stop position/word, held-back
  stream text and final text identical to the old code; m5_serve_test dev ALL PASS. (The chat stream path still re-parses
  the whole message per round in parse_msg: separate, not done.)

Code
- src/ndpol.rs NdPolicy (Spec::pol; Spec::next_nd clamps to the context end, observe(nd, accepted) after every round;
  reset at the start of every generate / request, so a request's rounds depend only on its own history: deterministic,
  no timing). Policies: `off` (fixed n-max, the pre-Opt-7 path: byte-identical launches), `on` = ema, `step`.
  ema: a[i] = moving average (alpha 0.15) of the conditional acceptance of draft i, updated only when draft i was made
  and drafts < i were accepted; depths not drafted relax toward the prior 0.8 (relax 0.05) so a cut depth is probed again;
  next nd in [--mtp-min (1), n-max] maximising E(nd)/T(nd), E = 1 + sum_i prod_{j<=i} a[j], T = c0 + c1*nd + cpos*pos/1k.
  Defaults c0 5.0 ms, c1 1.3 (full draft head) / 0.85 (compact head), cpos 0.05 (from the final window: decode step
  4.73 ms, MTP3 round 8.96 / 7.61 ms full / 32k at depth 0, 7.6 -> 14.0 ms from depth 0 to 127k). Only ratios matter.
  step: +1 after a fully accepted round, -1 after a round with no accepted draft.
- Flags: generate / depth-bench / serve `--mtp-adaptive off|on|step`, `--mtp-min`, `--mtp-cost c0,c1,cpos`,
  `--mtp-cost-compact` (model used with a reduced draft head), `--mtp-alpha/--mtp-relax/--mtp-prior`; n-max = --mtp /
  --spec-draft-n-max (0..4). Serve default `off` (MTP_ADAPTIVE_DEFAULT) until the window decides; with `on` all round
  graphs 0..n-max are captured at load. Logs: generate / depth-bench per rep and the server request line print
  "rounds per nd a/b/c/d/e"; /health mtp_adaptive.
- 5-token batched kernels (765faa3): B = 5 verify (4 drafts; the conv ring of 8 caps B at 5) was split into a 4- and a
  1-token launch, i.e. a second pass over every dense / shared-expert weight. gemvb5 / gemvfu5 / gemvfd5 / gemvfb5 from
  the existing templates; gemvb-test NB 2..5 0 differing values (8 tensors). Partial-model round with 4 drafts 0.994 ->
  0.976 ms (layer 2), 0.964 -> 0.944 ms (layer 3). nd 5 would need a conv ring of 16 (gdn kernels, snapshots): not done.
- `xtx spec-trace` (src/gen.rs): per generated position p, every draft variant runs K draft steps from p
  (Model::draft_only), then one nd = 0 round commits the greedy token. L(p) = leading drafts equal to the generated text.
  The drafts from p do not depend on how earlier rounds were cut (step i reads only committed MTP KV and its own steps'
  entries), so a round with nd drafts at p accepts exactly min(L(p), nd): one trace replays every policy offline.
  Output: accepted counts only (no ids / text). Prompts: files or `--replay SET --parity odd|even --limit N` (by path).
- `xtx mtp-sim --trace F --variant full|32k [--mtp-max M] [--mtp-cost ..] [--sim-cost ..]`: replays policies fixedN /
  step / ema / per-round oracle (knows L(p)) on the trace with the policy code above; tokens per modelled ms, x vs fixed 3.

Measurements on the shared dev GPU (<= 1.2 GiB; NOT model speeds)
- Round GPU time per draft count (spec-check --bench --mtp 4, 1 layer + MTP block, 16k vocab, graphs):
      nd            0      1      2      3      4        (ms; decode step 0.110 / 0.130)
      layer 2      0.172  0.423  0.590  0.764  0.976
      layer 3      0.193  0.391  0.560  0.738  0.944
  The first draft costs more (MTP block's first step + batched verify kernels instead of batch-1); later drafts
  ~0.17-0.21 ms each here. These do not scale to the full model in a known way (40 layers of verify per extra token vs one
  MTP step); the window measures the full model's T(nd) directly (step rcost) and feeds the fit to the adaptive runs.
- Full-model acceptance traces could NOT be recorded here: --stream needs the 13.4 GB weights per position and the host
  page cache (15 GB RAM) cannot hold them: 24 positions did not finish in 13 min. The trace + simulation run in the window
  (full model resident, ~15 ms per position).
- Synthetic plumbing check of the simulator (made-up acceptance processes, NOT model data; 50 x 400 positions, cost
  5 + 1.3 nd / 5 + 0.85 nd): ema vs fixed 3 = x1.032 / x1.023 (alpha 0.15; 0.25: x1.029 / x1.016; 0.4: x1.016 / x1.008):
  gains where acceptance switches between easy and hard stretches (+4..6%) and with flat 90% acceptance (nd 4, +4..8%),
  -1.5% on a flat 65% process with the compact-head cost (estimation noise). Oracle bound +18..40%. alpha 0.15 chosen.

Correctness (dev GPU, partial models)
- spec-check --mtp 4 --vary-nd (layers 2 and 3, eager and graph, forced drafts with fix-ups): 0 differing logit rows.
- generate plain vs --mtp 4 --mtp-adaptive on / step --mtp-min 0 / on + 4096 ranked head, 19 m4 prompts x 64: 19/19
  identical each (rounds per nd e.g. 0/57/3/3/0, 59/1/1/1/1).
- Default path vs ae4d62f (tools/opt_gen_ident.sh layer 3 with out/opt/base7): plain == MTP3 == base 19/19, draft
  statistics identical.
- tools/opt7_serve_test.sh (layer 3 + MTP block): the opt6_serve_test request sequence (multi-turn prefix reuse, forced
  tool grammar with fix-ups inside rounds, raw ids, seeded sampling) on plain / MTP 3 off / MTP 4 ema + 4096 head /
  MTP 4 step min 0: outputs identical to plain 61/61 each (rounds per nd 0/2131/122/122/244 and 2375/61/61/61/61).
- XTX_WINDOW_TEST=1 tools/opt7_window.sh (layer 3, 4k head, 3 min): every step ran; trace check 3/3 (fixed-4 rounds
  simulated from the trace == real generate --mtp 4 rounds); policy off vs ae4d62f: per-rep acceptance identical 16/16,
  text identical across variants everywhere; plain == MTP 4 ema 19/19 (partial model: no accepted drafts, so the
  ema runs fall to nd 1: the partial-model "speedups" there are meaningless).

Full-GPU window (not run yet; needs the whole GPU): `tools/opt7_window.sh` (cap 40 min, estimate ~33): rcost (full
model T(nd) per head, fit -> --mtp-cost/--mtp-cost-compact of all adaptive runs) -> trace (m4 prompts x 256 + 24 ODD
replay items x 384, K 4, full + 32k RANK head) + mtp-sim (fixed1-4 / step / ema max 3 and 4 / oracle; measured, default
and two alternative cost models) + trace check -> depth-bench base / off3 / ema4 / ema3 (0 / 32k / 127k, full + 32k
variants in each run) -> replay EVEN half x2: B3 (ae4d62f MTP 3), N4 (MTP 4 ema), N3 (MTP 3 ema), static 32k head from
the RANK ranking file (never committed) -> identity plain vs MTP 4 ema (20 m4 prompts x 256) ->
out/opt7/window-<date>/summary.md. Serve default stays `--mtp-adaptive off` until a window shows a gain.

## Opt 8: launch overhead / clock-aware profiling (2026-12-03)
Goal: the cheap wins of a code review: runtime env knobs for graph replay latency, the kernel-boundary ("gap") budget
measured at real clocks, and removal of avoidable host work per round. Base = 98169bb (Opt 7). Commits: 097e2d9
(tooling), 7f07dd2 (pinned round result), this section + tools/opt8_window.sh.

Runtime knobs (researched in the installed ROCm 7.2.1: `strings` of libamdhip64.so.7 / libhsa-runtime64.so.1; nothing
invented). Relevant to a single-stream hipGraph replay + blocking readback: HIP_FORCE_DEV_KERNARG, DEBUG_CLR_GRAPH_PACKET_
CAPTURE, ROC_USE_FGS_KERNARG, DEBUG_CLR_KERNARG_HDP_FLUSH_WA, ROC_SKIP_KERNEL_ARG_COPY, HSA_ENABLE_INTERRUPT,
ROC_ACTIVE_WAIT_TIMEOUT, HSA_ENABLE_SDMA, GPU_MAX_HW_QUEUES, AMD_DIRECT_DISPATCH (AMD_SERIALIZE_KERNEL / HIP_LAUNCH_BLOCKING
stay off); API side: hipGraphUpload, hipGraphInstantiateWithFlags, hipStreamCreateWithPriority (XTX_GRAPH_UPLOAD,
XTX_GRAPH_FLAGS, XTX_STREAM_PRIO, default off). No HIP_GRAPH_* env exists in this runtime.
Partial model (layer 3 + MTP block, 16k vocab, shared dev GPU; spec-check --bench, 3 interleaved passes, min/median
ms; step / round nd 3 back-to-back / loop round nd 3 with readback / loop step with readback):
      none                              0.131/0.131  0.732/0.740  0.760/0.770  0.151/0.153
      HIP_FORCE_DEV_KERNARG=1           0.129/0.130  0.730/0.736  0.755/0.771  0.151/0.151
      HIP_FORCE_DEV_KERNARG=0           0.130/0.130  0.731/0.735  0.758/0.762  0.150/0.152
      DEBUG_CLR_GRAPH_PACKET_CAPTURE=0  0.127/0.128  0.727/0.734  0.756/0.770  0.149/0.152
      HSA_ENABLE_INTERRUPT=0            0.129/0.130  0.731/0.734  0.755/0.762  0.150/0.150
      ROC_ACTIVE_WAIT_TIMEOUT=0 / 1000  0.130/0.130  0.735/0.738  0.760/0.761 | 0.734/0.742  0.759/0.766
      HSA_ENABLE_SDMA=0                 0.129/0.130  0.735/0.740  0.761/0.763  0.150/0.153
      ROC_USE_FGS_KERNARG=1             0.132/0.132  0.745/0.746  0.766/0.770  0.152/0.152  (=0: as none)
      DEBUG_CLR_KERNARG_HDP_FLUSH_WA=0  0.130/0.131  0.737/0.737  0.759/0.772  0.150/0.151
      GPU_MAX_HW_QUEUES=1               0.130/0.130  0.734/0.735  0.761/0.765  0.150/0.151
      AMD_DIRECT_DISPATCH=0             0.124/0.127  0.676/0.718  0.776/0.782  0.166/0.170  (worker thread: loop slower)
      ROC_SKIP_KERNEL_ARG_COPY=1        GPU memory access fault (kernel args freed before the graph runs): unusable
  launch-bench (chain of no-op kernels, graph replay): 2.39-2.41 us per kernel (1 WG), 2.78-2.81 (1024 WGs) with every
  knob above and with XTX_GRAPH_UPLOAD=1 / XTX_STREAM_PRIO=-1; DEBUG_CLR_GRAPH_PACKET_CAPTURE=0 2.48 / 3.17 (worse).
  Result: no knob is a measurable win on the partial model (all within +-1%, run-to-run drift is larger), so xtx sets
  none itself. The full-model window re-measures them (rcost + depth with all harmless knobs).

Gap budget (kernel boundaries; measured on the partial model, extrapolated to the full model = ESTIMATE)
- A dependent kernel boundary costs ~2.4-2.8 us in this stack (launch-bench floor; graph replay is only 0.1-0.5 us
  cheaper than eager launches). XTX_PAD_NOOP=1 (a no-op after every launch) adds 2.4-2.7 us per launch to the real round
  (partial round nd 3 0.748 -> 0.927 ms for 66 launches) and 2.5-2.9 us to the decode step: the boundary cost holds with
  real kernels and real clocks.
- rocprofv3 kernel-trace (tools/opt8_trace.py): busy (union of kernel intervals) vs the unprofiled hip-event time of
  the same graph: partial round nd 3 0.633 of 0.728 ms (13% idle, 1.4 us per boundary), decode step 0.101 of 0.136 ms
  (26%, 2.5 us per boundary). The profiler stretches the graph itself (round nd 3 wall 1.83 ms under kernel-trace vs
  0.73 without; earlier M5/M6 profiles ran at 1231 MHz mean sclk), so durations from it are upper bounds and its
  idle share is a lower bound.
- Full model (launch counts: MTP3 round 400 in the Opt 7 window, decode step 347 in earlier full-model decode-bench logs;
  times 4.72 / 7.41 ms with the 32k head): 1.4-2.7 us x launches = 0.49-0.94 ms per decode step (10-20%) and 0.56-1.08 ms per MTP3 round (8-15%).
  tools/opt8_window.sh measures it directly (rc_pad_32k: +us per launch on the full model; prof: busy vs T).
- Host side per round (graph launch + blocking readback, partial loop bench): 23-36 us before, 18-27 us after the
  pinned result (below); ~0.3% of a full-model round. Not worth a pipelined launch (next round enqueued before the
  readback; stop handling would need to discard a round's state changes).
- Partial-model window test (XTX_WINDOW_TEST=1, layer 3 + MTP, sclk 2240-3030 MHz between steps on the shared GPU):
  rocprofv3 busy vs unprofiled T: step 0.101/0.130 ms (22% idle, 2.06 us per boundary), rounds nd 0..3 16-22% idle
  (1.8-2.2 us per boundary); XTX_PAD_NOOP: +2.43-2.73 us per extra launch (24-29% of the partial graph times). The clock column of the window summary
  matters: the same binary ran its depth-bench at 2243 MHz in one step and 2843 MHz in the next.

Top kernels (partial model, trace, round nd 3 = 66 launches): fdw_hh (attention, 4 calls) 19%, gemvb4 Q6_K t32 (verify
qkv / head) 12%, resid_norm_b 8% (9 calls of ~5.3 us: one per layer pass, latency-bound), mtp_in 7%, norm_router 6%,
gemvfd4 IQ2_S gate/up 5%. Small (<= 3 us) kernels per layer pass: attn_prep_b, attn_merge_b, moe_act_b (2-3 us each,
i.e. about as long as the boundary they add). The full-model ranking comes from the window (prof step).

Kept
- 7f07dd2 round result in host-pinned mapped memory (hipHostMalloc Mapped|Coherent): spec_accept writes it, round_result
  does hipStreamSynchronize + a volatile read instead of a blocking hipMemcpy (blit kernel + staging copy). Partial:
  host overhead per round 25-36 -> 18-27 us (~-10 us; ~0.1% of a full-model round, estimate). XTX_PINNED_RES=0 = old
  path. Checks: spec-check layers 2/3 (MTP / forced drafts, roll-backs, --mtp 4 --graph --vary-nd) 0 differing rows;
  tools/opt_gen_ident.sh 3 vs 98169bb (out/opt/base8) plain == MTP3 == base 19/19, draft statistics identical;
  tools/opt7_serve_test.sh ALL PASS.
- 097e2d9 tooling: `xtx launch-bench`, XTX_PAD_NOOP, spec-check --bench warm-up >= 300 ms before each timed graph (the
  Opt 7 window's first bench item read a decode step of 14.975 ms vs 4.718 ms in the next run: GPU not yet at load
  clocks), decode step launch count, loop-with-readback lines; tools/opt8_trace.py.
Not kept / not done (no measurable effect or not cheap): every env knob above (none set by xtx); hipGraphUpload /
instantiate flags / stream priority (no effect, code stays as default-off experiments); hipGraphInstantiate leaks the
hipGraph_t template of every capture (never destroyed; a few KB per capture, captures are rare: harmless, noted).

Future ideas, with the boundary budget (2.4-2.6 us per removed launch + the removed kernel's own ramp; full-model
counts per MTP3 round / decode step, savings ESTIMATED):
- moe_act_b folded into the gate/up GEMV as a last-workgroup epilogue per expert slot (ticket + fence): -43 / -40
  launches -> ~0.10-0.15 ms per round (~1.5-2%), ~0.1 ms per step. Opt 2's prologue variant was slower (every
  workgroup recomputed the activations); the epilogue does it once but needs a cross-workgroup ticket. Medium effort.
- attn_merge_b into fdw (last workgroup per head merges the splits) and attn_prep_b into the qkv GEMV: -13 + -13 per
  round (~0.06 ms, ~0.8%).
- round tail: spec_accept into sample_b, mtp_ingest in parallel with gdn_replay (two-branch graph): -2 boundaries.
- per-layer persistent "megakernel" (all launches of a layer pass in one kernel with grid-wide barriers): would remove
  most of the 8-15% boundary budget; large refactor (grid sync cost on RDNA3 unknown, ~1-2 us per barrier).
- pipelined round launch (enqueue round k+1 before reading round k): ~20 us per round (0.3%); needs undo of a
  speculative extra round at stop tokens.
- GPU power profile COMPUTE / a minimum sclk (pp_power_profile_mode, root, host setting): clocks vary 2.2-3.0 GHz between
  steps at the 291 W cap; a host-level choice, not measured here.

Full-GPU window (not run yet; needs the whole GPU): `tools/opt8_window.sh` (cap 35 min, estimate ~29): prof
(rocprofv3 full model, busy vs T, top kernels per graph) -> rcost (base / new / knobs / all knobs / PAD_NOOP / pinned
off, full and 32k heads, with sclk / power per step) -> depth base / new / new + knobs (0 / 32k / 127k, full + 32k
variants) -> identity (new plain == new MTP 3 == base plain, 20 prompts x 256) -> replay even half x2 B3 (98169bb) vs
N3 (new), static 32k head -> out/opt8/window-<date>/summary.md. XTX_WINDOW_TEST=1 run (partial, 3 min): every step
rc 0, identity 19/19 and 19/19, per-rep acceptance new == base, text identical across variants.

## Opt 9: hot-kernel anomalies, launch fusion, Infinity Cache prefetch (2026-12-03)
Base = ea1d3df (Opt 8). Inputs: the Opt 8 window trace (full model, MTP 3, 32k draft head; rocprofv3 ran at 1385 MHz,
so absolute kernel times are inflated, shares hold): decode step 4.72 ms, 347 launches; gemv_q6_k_t32_w4_u2 26% (x40,
27.5 us), norm_router 12.5% (x40, 18 us), fdw_hh 11% (x10, 64 us at depth ~100-500), moe_act x40 2.7 us. Every kept
change is bit-identical to ea1d3df and has a same-binary off switch. Commits: fa47481 (9a), b302bae (nr-bench), 7152f3a
(9b), e97cfda (9c, default off), this section + tools/opt9_window.sh.

A. Hot-kernel anomalies
- (1) fdw_hh at short depth (fixed, 9a). Cause: fdw ran ONE wave per split; the split span is max(64, total/nsplit)
  rounded to 64, so below depth 64*nsplit (16k at ctx 131072) every active split is a single 64-key block and the kernel
  time is the serial latency of one wave: 4 rounds of 16 dependent K-fragment loads + 64 QK WMMAs, softmax, 4 x 16 V
  loads + 64 PV WMMAs. Nothing scaled with max context (splits past the keys exit at once); it was pure single-wave
  latency, worse with the KV cold in DRAM in the full model. fdx: the 4 waves of a workgroup share one (token, split):
  wave w loads all K fragments of key tile w up front and scores it, the 4 tiles' scores go through LDS, every wave runs
  the identical online-softmax arithmetic on all 64 keys (same per-lane order as fdw: same m, l, P bits), wave w
  accumulates O for dim tiles 4w..4w+3 over the 4 key tiles in order (its V fragments loaded at block start); tiles past
  the token's position are skipped (fdw computed them and masked to -inf / zero-V: o + 0 = o, and the merge sums onto
  +0, so not even a sign-of-zero difference survives). Grid (T, 2, nsplit). XTX_DEC_ATTN=fdw = old kernel.
  fattn-bench --no-merge (us, eager incl. launch gap, cold KV copies) fdw -> fdx:
      depth 12, T=1: ctx 4k 17.1 -> 6.3, ctx 128k 14.6 -> 5.5; T=4 15.3 -> 5.4; depth 300 (ctx 4k) 18.0 -> 7.4
      depth 2000 T=1 18.8 -> 9.3; depth 32k T=1 111.7 -> 106.7, T=4 157.7 -> 153.3
      depth 127k T=1 332 -> 316, T=2 429 -> 350, T=3 477 -> 421, T=4 500 -> 509 (+1.7%: fdw's cw=4 workgroup shared
      K/V across the 4 tokens in L0; fdx's per-token workgroups re-read them from L2), T=5 754 -> 610
  Partial model (layer 3 + MTP, spec-check --bench, ctx 4096): step 0.130-0.134 -> 0.118 ms, round nd 3 0.732-0.742 ->
  0.664-0.667 ms. Full model estimate (NOT measured): ~-10 us x 10 attention layers per step (more with cold KV), i.e.
  ~-2..-3% per decode step / round at short depth; at 127k ~+40 us per MTP3 round (verify T=4) against -16 us per draft
  step: roughly neutral.
  Identity: fattn-bench --ident (merged outputs + every split's (max, sum), fdx vs fdw) 0 differing over f16/q8_0 K and V
  x depths 0..20000 x T 1..5 and 127k spot checks.
- (2) norm_router (investigated, no change kept). xtx nr-bench (64 rotating copies of the 2.1 MB F32 router = cold,
  graph of 64): 7.7-7.8 us per launch for b1 incl. the ~2.4 us boundary, 9.0-9.8 us for b4. The 18 us of the trace is
  the 1385 MHz profiler clock on a latency-bound kernel. Floor estimate: boundary 2.4 + 2.1 MB stream ~2.5 + the
  ticket / route_wave tail ~2 us. Tried (bit-identical, measured, not kept): router weights prefetched into registers
  before the norm phase (b1 7.80 -> 8.06, b4 9.79 -> 10.35 us); NW 1/2/4 (129/65/33 workgroups instead of 17): b1 12.1 /
  9.2 / 7.9 us, b4 29.8 / 17.7 / 12.2 us (every workgroup redoes the 2048-value residual + norm; fewer threads per
  workgroup make that serial part longer). Fusing it into the previous GEMV (ssm_out / wo) would need a grid-wide
  reduction of the residual + norm (ticket) in a bandwidth-bound kernel: see the 9b ticket costs below; not done.
- (3) gemv_q6_k_t32_w4_u2 x40 = the input projections: GDN attn_qkv+attn_gate (qkvz, 12288 x 2048, 20.6 MB, 30 layers)
  and attention q+k+v (9216 x 2048, 15.5 MB, 10 layers): 19.3 MB on average per call. Cold B=1 (Opt 1 bench, unchanged
  since): qkvz 26.67 us = 774 GB/s = 87% of 890 GB/s and 92% of the read_bw kernel at the same size (25.67 us, 841 GB/s
  at 3072 workgroups); attn_qkv alone (13.8 MB) 18.72 us = 735 GB/s. The kernel shape is at the streaming ceiling
  (Opt 1 swept TPR / NW / unroll / prefetch variants); the trace's 27.5 us at 1385 MHz matches (memory-bound, clock-
  insensitive). The only levers are fewer bytes or the weights already in the Infinity Cache: hot (IC-resident) the
  same GEMV takes 11.7-12.4 us (pf-bench) -> part C.

B. Launch-count reduction
- 9b (kept): moe_act(_b) folded into the gate/up launch (gemvfa{u,d}<NB>_*). The fused routed + shared gate/up GEMV is
  unchanged; each workgroup then counts itself on a per-32-value-group ticket (8 producer workgroups: 4 gate + 4 up row
  groups of 8 rows; 16 for the shared expert's 4-row groups; Opt 4 dedup pairs count for both slots, odd-ranked slots
  produce nothing) and the completing workgroup computes swiglu + wave_quant for those 32 values exactly as moe_act(_b)
  (device-scope loads of the gate/up rows). Counters in b.amx (41 x 16), zero at reset, reset by the last arriver.
  -1 launch per layer pass where the shared expert is fusable (39 of 40 layers + the MTP block; blk.39 has a Q8_0 shared
  expert). XTX_OPT9_OFF=act = old sequence; also used while dumping (moe_act writes the f32 af).
  First version (one counter per slot, the last workgroup computing all 512 values) was slower on the partial model
  (step 0.112 -> 0.113 ms, round nd 3 0.700 -> 0.714); diagnostics: no act at all 0.107 / 0.682 (the launch is worth
  ~5 us per pass hot), atomics + fences only 0.108 / 0.691, so the serial 512-value tail was the cost.
  Per-group tickets: partial model (hot) neutral (step 0.112, rounds 0.699-0.705 both ways); xtx moe-bench --act (layer 8
  real weights, 192 MB flush before every pair = cold, graph of 64): B=1 gate/up + act + down 25.45/25.50 -> 23.67/23.77
  us, B=4 61.33/61.73 -> 61.75/61.92 (noise). Estimate (NOT measured): decode step ~-70 us (~1.5%), MTP3 round ~-5 us.
- attn_merge into fdx (not done, analysed): a last-workgroup merge per (token, kv head) needs a ticket over nsplit (256)
  workgroups and a serial merge of 8 heads x 256 dims x ns splits in one workgroup (2 MB at 127k): far slower than the
  16 x T merge workgroups at depth; a static graph cannot switch by depth. Below 64*nsplit keys a single split holds
  everything and the merge degenerates to O / l * gate, but the launch stays in the graph.
- attn_prep into the qkv GEMV epilogue (not done): Q/K RMSNorm + RoPE need the whole 256-dim head, spread over 64
  row-group workgroups -> another ticket epilogue in a bandwidth-bound GEMV; 9b shows such tickets roughly cancel the
  saved boundary when the GEMV is hot and win ~1.7 us when cold. Expected <= -1..2 us x 10 per step; not worth the risk
  of a second K/V-store path (the verify batch's later tokens read the earlier tokens' K from the cache).
- Round tail (spec_accept into sample_b, mtp_ingest || gdn_replay): -2 boundaries per round (~5 us, 0.07%); not done.

C. Infinity Cache prefetch (9c, experimental, default OFF)
- Mechanism: XTX_PREFETCH=G: right after a layer's input projection GEMV is issued, xtx_prefetch (G workgroups,
  coalesced uint4 loads, 8 in flight per thread) reads the NEXT run layer's input projection on a side stream; it is
  joined (event wait) right before that projection's GEMV. In captured graphs the fork/join are graph edges
  (two-branch graph); only reads, results unchanged (verified: layers 2,3 + MTP, spec-check incl. vary-nd graphs 0
  rows, reference logits == ea1d3df). Routed experts are known only after the router and are read immediately by the
  next launch; the shared expert / router are 2-3 MB each (latency-dominated): the input projection (19 MB on average,
  2.2x faster hot) is the only target with a large cold/hot gap.
- xtx pf-bench (Q6_K 12288 x 2048, 20.6 MB): GEMV cold 25.5 us, hot 11.7-12.4 us. After a 1-workgroup spin of 5 / 20 us:
  cold 32.8 / 47.9, hot 20.9 / 35.5, with prefetch (16 WG) 52.2 / 45.0, (32 WG) 55.0 / 43.3 us: a 20.6 MB read needs
  >= 23 us of DRAM time and cannot hide in one latency-bound kernel. GDN-layer-shaped chain (target GEMV, spin 10,
  6.9 MB GEMV, spin 5, 6 + 4 MB GEMVs, spin 5; prefetch of the next step's target forked after the target GEMV): cold
  81.7, target-hot bound 64.2, prefetch 8 / 16 / 32 / 96 WG 77.5 / 77.5 / 82.3 / 84.9 us (read_bw 32 WG 76.8). Touching
  one dword per 128-byte line (normal or nontemporal loads) was much worse (126-149 us).
- Partial model layers 2,3 + MTP (XTX_EMBD_LIMIT=1; per-token weights mostly IC-resident, nothing cold to save): step
  0.227-0.229 -> 0.228-0.231 ms (16 WG), round nd 3 0.862-0.865 -> 0.871-0.876 (16) / 0.878-0.887 (32): the expected
  small loss without cold reads. Full-model effect UNKNOWN (estimate <= -4 us per layer, could be negative where the
  GEMVs already saturate DRAM): the window A/Bs XTX_PREFETCH=16/32 (rcost full + 32k, depth-bench MTP 3 if time allows).
  Keep default off unless that shows a clear win.

Tools: fattn-bench --ident [--vs fdw] / --no-merge; xtx nr-bench [--nb] [--bf16]; xtx moe-bench --act; xtx pf-bench
[--spin] [--wgs] [--rdbw]; out/opt9 dev scripts (not committed).
Correctness of every commit (shared dev GPU, partial models): spec-check layers 2 and 3 (MTP drafts, forced
drafts, 9 roll-backs, --mtp 4 --graph --vary-nd 3,1,0,2,4,2,1, 12- and 320-token prompts): 0 logit rows differing from
step(), and step() reference logits byte-identical to ea1d3df; tools/opt_gen_ident.sh 3 vs ea1d3df: plain == MTP3 ==
base 19/19, draft statistics identical; tools/opt7_serve_test.sh ALL PASS.

Full-GPU window (not run here; needs the whole GPU): `tools/opt9_window.sh` (cap 35 min, estimate ~30; extras skipped first if short; plumbing tested with XTX_WINDOW_TEST=1 on the shared GPU: all steps rc=0, identity 19/19): rcost (base /
new full + 32k; same-binary A/B: XTX_DEC_ATTN=fdw, XTX_OPT9_OFF=act, XTX_PREFETCH=16/32) -> depth-bench MTP 3 base / new
(0 / 32k / 127k, full + 32k heads) -> plain decode TG base / new (0 / 32k) -> identity (new plain == new MTP 3 == base
plain, 20 prompts x 256) -> replay even half x2 B3 (ea1d3df) vs N3 (new), static 32k head -> if time: depth-bench new +
XTX_PREFETCH=16, rocprofv3 trace -> out/opt9/window-<date>/summary.md.

## Opt 10: prompt-cache anchor snapshots (2026-12-04)
Base = f014985. Hybrid model: the attention KV of any common prefix is reusable, the Gated DeltaNet state (30 layers:
delta-rule state 32 x 128 x 128 f32 = 2 MiB + conv ring 8 x 8192 f32 = 256 KiB per layer) only from a snapshot taken
exactly at a position. One snapshot = 67.5 MiB (70.8 MB) on the full model (+ 8 KiB MTP pending h); the host KV of a
sequence is 22 KiB per token (f16 K + V, 2 kv heads x 256, 10 attention layers + the MTP block).

Before (f014985): one device snapshot per request at p-1 (the last prompt token is prefilled separately), a pool of 2
(LRU), all invalidated on a miss; the current sequence was saved to host RAM only when the new prompt shared < 512
tokens with it. A request that shared the long system + tools prefix but diverged after it (new conversation, sub-agent,
retried turn, the parent after a sub-agent) found no snapshot <= the divergence and re-prefilled from token 0, and the
sequence it left was not saved (it shared >= 512 tokens).
Replay structure (tools/opt10_prefix_stats.py, numbers only): several multi-turn conversations sharing one long
system + tools prefix; within a conversation each prompt extends the previous one. Base re-prefilled the shared prefix
at every conversation start (235210 prefilled tokens); an ideal prefix tree would prefill 180887.

Code (src/server.rs; Model::plan_mb)
- Snapshots are keyed by their token prefix (DevSnap.toks, kind End / Head / Branch / Interval) and usable while the
  device KV holds that prefix (`live`: toks is a prefix of `cur`); no blanket invalidation on a miss or a host restore, so
  an anchor becomes usable again when a host restore brings its prefix back. Errors still reset everything.
- Anchors (prefill stops at the position, then a snapshot; prefill results do not depend on the split, verified below):
  Head = the 2nd <|im_start|> (end of the system / tools message) if >= --anchor-head-min (512); Branch = the LCP with the
  previous device sequence when it lies >= --anchor-branch-min (512) past the resume point (a prefix shared by two
  sequences, e.g. the tools block shared by sub-agents with their own system message); Interval = every
  --anchor-interval absolute positions (default 0 = off: no case in the replay or the synthetic workload needed it,
  measured identical prefill with 4096). Cost per anchor: one shorter ubatch at the cut + a 67.5 MiB device copy.
- Lookup: the longest live snapshot <= LCP(prompt, cur), or a host entry if it is > 256 tokens longer (unchanged); every
  live snapshot on the prompt's path is touched (LRU), so the shared head anchor stays warm.
- Host spill: when the device is about to leave its sequence >= --anchor-save-min (2048) tokens before its longest live
  snapshot, that sequence (KV [0, pos) + state) goes to host RAM first (existing --cache-ram LRU; entries larger than the
  budget are skipped, e.g. > ~46k tokens at 1024 MB). Cancelled requests keep the completed segments (cur = prefix).
- Eviction (fixed pool, --snapshots default 4, allocated at load, counted in --budget-mb: fewer slots if the model plan
  leaves no room): never used < dead End/Interval < dead anchors < Interval / End snapshots extended by a longer live one
  (LRU) < anchors beyond half the pool (LRU) < the chain tip < anchors.
- Stats: GET /slots [0].prompt_cache and /health xtx.prompt_cache (requests, prompt / cached / prefilled tokens, reuse
  rate, hits end / anchor / host / miss, anchor-hit tokens, anchors taken per kind, host saves / restores with ms, live
  evictions, snapshot ms, pool positions + kinds, no tokens); timings prompt_n / cache_n as llama-server (unchanged).
  --anchors off = previous behaviour (dev check: identical prefill counts and outputs to f014985).

Dev results (shared GPU, partial models <= 1.2 GiB; speeds meaningless, counts exact):
- Synthetic workload (tools/opt10_prefix_test.py: 26 synthetic tools + system = 9.6k-token prefix, 38 requests: 2 rounds
  of main conversation, 2 sub-agents with their own system message, parent resumes, a retried turn, 2 new
  conversations; greedy 8 tokens + logprobs). base f014985 vs new: tokens AND logprobs identical 38/38 on layer 2
  (GDN only), layers 2,3 (GDN + attention), layer 2 + MTP 3; prefilled tokens 375675 -> 96313 (cached 198174 ->
  477536), server TTFT sum 13.05 -> 4.52 s (layers 2,3). Per kind (prefilled tokens): new conversation 57992 -> 10558,
  sub-agent start 38131 -> 10126, parent resume 187293 -> 22787 (host restores), retry 46048 -> 6631, continuation
  unchanged 46211. Hits: end 21, anchor 8, host 7, miss 2; --snapshots 8: 95807 prefilled (the head anchor survives).
- Replay (98 turns, layer 2, ctx 131072): response digests identical 98/98, prefilled 235210 -> 181870 (head-anchor
  hits on the shared prefix; within 1k tokens of the ideal prefix tree, 180887), 6 host saves of conversations left (never
  restored in this replay; their d2h is the only added cost besides the anchor copies).
- tools/m5_serve_test.sh dev (300-request soak): ALL PASS, VRAM flat (19390 MB in every sample); tools/opt7_serve_test.sh
  ALL PASS (outputs identical 61/61 x 3).
Estimate for the full model (NOT measured here): ~53k fewer prefilled tokens per full replay pass (~11-13 s at the
measured ~4500 tok/s, of the TTFT; even half ~27k); the synthetic workload's TTFT about 1/3 of base.

Full-GPU window (not run here; needs the whole GPU): `tools/opt10_window.sh` (cap 35 min, estimate ~23-25): per build
(B = f014985, N = new; reference command line, static 32k head, MTP 3) three cold-started servers so that no step sees another
step's cache: (1) full replay x1 in the original order, (2) even half x2, (3) synthetic workload + the m4 prompts + (N)
300-request soak; wall, TTFT (server prompt_ms), PP, TG, quality and /slots cache counters after each step; identity B
vs N (tokens + logprobs, replay response digests) -> out/opt10/window-<date>/summary.md. Caveat: even pass 2 replays
the requests of pass 1 on the same server, so its N prompt-cache hits (host restores of pass-1 sequences) are an upper
bound; pass 1 and the full pass are the clean numbers.
Plumbing test (XTX_WINDOW_TEST=1, layer 2 + MTP 3 on the shared GPU, 3 min): every step rc=0; synthetic N/B TTFT x0.370
(prefilled 375675 -> 96313), tokens + logprobs identical 38/38, m4 20/20, replay digests identical (6-item limit = one
conversation, so no anchor gain there), soak ALL PASS with VRAM flat.

### Opt 10 follow-up: full-model non-identity, request errors, host-save cost (2026-12-04)
First full-model window (2026-12-04, not accepted): replay full wall x0.966, even x0.92, synthetic TTFT
x0.45, soak VRAM flat, but outputs differed from base (replay 73/98, even 39/49 + 34/49, synthetic tokens 32/38,
logprobs 22/38), 1 failed synthetic request, 1 soak server error, host saves 350-500 ms each.

Root cause (xtx prefill-split: scratch vs resumed at --at cuts, compares logits, GDN state, live conv slots, MTP pending,
KV; bisected with --layers subsets and XTX_DUMP_POS dumps): the anchor resume itself was exact (GDN state, conv, MTP
pending, every KV row the resumed run wrote), but the prefill attention (fattn) was not split-invariant. It multiplied
P = 0 by the V values of keys past each token (the rest of its 64-key block) and the RDNA3 WMMA result depends on V where
P = 0 (out/opt10/wt microtest: 1187/2000 random 16x16 cases change; result columns stay independent of each other), as
already found for v_dot2 in M4 and fixed in the decode / verify kernel (fdw). So a token's output depended on what the
cache held past it: real later keys of the same chunk in one run, zeros or an earlier conversation's stale KV past the
chunk end in another. First seen at 5 layers (0,1,2,3,7; GDN + attention + MoE), cut 1301 of a 3000-token prompt:
attention layer 3, token 2324 (last of a resumed chunk) differs by 1 ulp, then everything after; --prekv (stale KV =
the scratch run's values) made it identical, which isolated the cause. Base f014985 has the same dependence: its outputs
depend on the chunk split and on the KV history of the server (prefill-check without a reset even depends on uninitialised
memory), so "B vs N identical" cannot be reached by any resume policy.
Fix (kernels/prefill.hip fattn_impl): in the 16-key tiles at or past a pair's tokens the V operand is masked per token
(vmask, two WMMAs, each lane keeps its column), tiles below both tokens unchanged. The tile bounds go through
readfirstlane: without it the compiler made the branch divergent and ran a WMMA under a partial EXEC mask (wrong
results for odd-length chunks). Now a token's prefill result depends only on keys <= its position.
Proof (full 40 layers, --stream, partial vocab): resumed == scratch bit-identical (logits, all GDN states, conv slots,
MTP pending, KV) for f16 and q8_0 KV, ub 512 / 1024 / 2048, MTP on / off, cuts 777, 999, 1301, 2049, 2077, 2500, with
zero or stale (another sequence's) KV past the cut; the 5-layer case that failed is identical too. On a reset cache the
scratch logits are bit-identical to f014985 (1500 tokens); with real later keys or stale KV past a token they differ at
the ulp level from base (the fix removes exactly that dependence).
Cost of the fix and the cheap version (second full-model window: replay PP 4522 -> 2944 tok/s, full replay 108.8 -> 141.2 s).
fattn-bench (one full-model layer, T 2048 = ub 2048, f16, attention + merge, us): f014985 990 / 6950 / 25500 / 103400 at
depth 0 / 8k / 32k / 127k; 9d0498a 1930 / 18970 / 71770 / 293600 (x2-2.9: the masked per-token PV path sat in every
block's loop body and made the whole kernel register-bound). Variants (single loop with a peeled masked last block,
unroll / readfirstlane variants) stayed +5-15% (spills at 256 VGPRs). Now two passes, both from one template:
hot pass (fattn_<kv>) = the f014985 loop body unchanged over the key blocks entirely <= the pair's first token (scalar
bound jh), storing its exact running state (unnormalised o, m, and both lane halves' sums l: half 1 in a third pml slot,
pml is now 3 floats per row); tail pass (fattn_<kv>_t, a second launch) loads that state and runs the masked fa_block
over the 1-2 remaining blocks. A block takes the same per-column arithmetic in either pass (plain tile == masked
two-step per column, WMMA columns independent, an all-zero P column leaves its o column bit-exact), so where the pass
boundary falls (it depends on the pair mate) does not matter. Measured (base vs new, interleaved, x3, us per layer):
d0 ~988 vs ~1069 (+8%), d8k ~6820 vs ~7067 (+3.5%), d32k 25538 vs 25657 (+0.5%), d127k 104690 vs 101370 (-3%); q8_0 KV
d0 ~1908 vs ~1812, d8k ~13870 vs ~12740 (both faster). The remaining +80-120 us is the tail (state reload + store, 32
MB each way, one block of work per wave); over 10 attention layers that is ~1 ms of a ~450 ms ub-2048 ubatch at d0
(~0.2% of full-model PP, estimate: not measured on the full model here; tools/opt10_window.sh ppbench step + replay PP).
Proofs on the two-pass kernel: prefill-split IDENTICAL for 5 layers (cut 1301 ub 1024; cuts 63,127,1023,1024,1025,2047
ub 512) and the full 40 layers (cut 1301 ub 1024; 1301,2500 ub 1024 + MTP); with --stale (5-layer f16 and q8_0, full
777,2049 ub 512, 999 ub 2048 + MTP, 1301,2077 ub 512 q8_0 + MTP) logits, GDN states, conv slots and MTP pending are
identical and the only KV difference is the padding of the last 16-key tile past n (n 3000: keys 3000-3007 hold the
stale values; with n 3008 the run is IDENTICAL). spec-check (f16, q8_0, --fixup) 0 differing rows; opt_gen_ident vs
f014985 19/19 x 3 and draft stats identical; opt7_serve_test ALL PASS; m5_serve_test 300 dev ALL PASS (VRAM flat).
Identity criterion therefore: R (new binary, --anchors off: from-scratch result, since history no longer matters) vs N
(anchors on) must be 100%; B vs N / B vs R are reported as the effect of the kernel fix. Dev (layers 0,1,2,3,7 + MTP 3,
--stream, ctx 32768, partial vocab; three fresh servers): synthetic R vs N tokens 38/38 AND logprobs 38/38 (B vs R/N:
tokens 37/38, logprobs 0/38: the kernel fix); m4 (8 prompts, 64 tokens) R vs N 8/8 + 8/8 (B vs R 6/8 tokens); replay
(20 turns, 48 tokens; 6 turns > ctx 32768 rejected in all three) digests R vs N 14/14, B vs R 14/14. N: prefilled
375675 -> 96313 tokens, hits end 33 / anchor 9 / host 7 / miss 11, 0 request errors.

Request / server errors: the soak 500 ("range end index out of range") and the failed synthetic request were one bug: the
host entry index was taken before the Opt 10 divergence save, whose LRU eviction could remove / shift that entry. Indices
are now taken after the save, and a host hit whose entry was evicted falls through to the device / miss path.
Host saves: KV regions + conv + state now go through a 32 MiB pinned staging buffer (hipHostMalloc, allocated only with
--cache-ram > 0, no VRAM), double-buffered (async DMA of piece i overlaps the host copy-out of piece i-1), all regions of
a save in one pipelined pass; restores through the same buffer. Dev synthetic workload (N): staged synchronously 20
saves / 2391 MB in 1330 ms (1.8 GB/s), pipelined 17 saves / 1930 MB in 882 ms (2.2 GB/s, 52 ms per save); the remaining
cost is the host copy into freshly allocated (page-faulting) entry memory. Not done: a pinned host arena of --cache-ram
(the DMA would write the entries directly, ~10x), saves deferred past the next prefill. The full-model cost per save is
in the window (host_save_ms in /slots).
Dev checks after the fixes: tools/m5_serve_test.sh dev ALL PASS (300-request soak, VRAM 19390 MB in every sample, 0
server errors), tools/opt7_serve_test.sh ALL PASS (61/61 x 3), synthetic N run twice: tokens + logprobs 38/38.
Window update (tools/opt10_window.sh): a third config R (new binary, --anchors off) with the same three cold servers;
summary prints identity R vs N (the criterion, must be 100%), B vs N and B vs R for synthetic (tokens + logprobs), m4
and every replay pass (response digests). Previous window took 18 min for B + N; with R ~27 min (cap 35). Test mode
now runs layer 2 (GDN) + layer 3 (attention), both with MoE, + MTP.
Plumbing test after the fixes (CAP_MIN=60 XTX_WINDOW_TEST=1, layers 2,3 streamed + MTP 3,
52 min): synthetic (8 tools, 1 round, 19 requests) N/B TTFT x0.426, prefilled 154857 -> 54787, 8 host saves 217 ms,
0 errors; identity R vs N, B vs N, B vs R tokens + logprobs 19/19; replay digests identical in all passes and pairs
(6 + 3 + 3); every replay / synthetic step rc=0. The m4 steps and the soak hit their step timeouts on the streamed
partial model (decode of 20 x 64 tokens / 60 soak requests too slow there; soak 29 PASS 0 FAIL before the timeout):
test mode now uses 16 m4 tokens and a 20-request soak (not re-run); the full-model window is unaffected.

## Profiler: integrated per-launch profiler (2026-12-04)

Purpose: know how far each phase / kernel is from its physical limit and catch timing anomalies, at the real clocks,
the same way on every ROCm build (ROCm 7.2.1 vs later builds, new model bring-up). rocprofv3 is not the reference: it
drops sclk to ~1.3 GHz (Opt 8) and its output format changes between ROCm versions.

### Usage

- `--profile F.json` (or env `XTX_PROFILE=F.json`) on `decode-bench`, `depth-bench`, `spec-check --bench`,
  `generate` and `serve`. Writes `F.json` (schema `xtx-prof/1`) and `F.txt` (the summary, also printed).
  - decode-bench: the normal 3 timed runs, then one more run of the same protocol profiled (a graph captured with
    stamps); the unprofiled median is the reference.
  - spec-check --bench: the correctness loop runs profiled (segments suffixed ` [check]`; logits must stay
    bit-identical); then for every bench graph (decode step, rounds nd 0..k) a profiled copy is replayed 100 times
    after the unprofiled timing; the loop with readback runs profiled (host spans). Eager vs graph deltas are in
    `notes.eager_vs_graph`.
  - depth-bench: after the timed reps of each depth, one profiled rep per variant (segments suffixed ` @d<bucket>`);
    the unprofiled medians of the same depth are the reference.
  - generate: every prompt runs unprofiled, then profiled; the generated ids must be identical
    (`profiler identity: ... k/k prompts`).
  - serve: `--profile F.json [--profile-requests N] [--profile-seconds S]` profiles from load on and writes when N
    requests / S seconds are reached (else at `POST /profile {"action":"stop"}` or SIGTERM). At runtime:
    `POST /profile {"action":"start","file":"NAME.json","requests":N,"seconds":S}` (file under `--profile-dir`, default
    the directory of `--profile` or `.`), `{"action":"stop"}`, `GET /profile` = status. Graph caches key on the
    profiler session (a new session captures its own graphs).
- `xtx prof-calib [--out F] [--read-mb 256] [--set-mb 768]`: read ceiling (bench-read kernel at 1536/3072/6144 WGs),
  WMMA f16 peak, no-op chain graph vs eager vs eager + hipEventRecord, stamp overhead in a graph, sclk/power,
  identity. `XTX_PROF_CALIB=F` makes later profiles use its ceilings (else: quick WMMA probe at start and the
  read ceiling 890 GB/s "assumed").
- `xtx prof-summary F.json`: reprint the summary.
- `tools/prof_compare.py A.json B.json [--seg L] [--by kernel|role] [--top N]`: identity (build, ROCm runtime, GPU,
  env), clocks/power, per-segment / per-phase / per-kernel deltas sorted by absolute impact, new warn anomalies.
- `tools/prof_window.sh`: <= 20 min full-model window (needs the whole GPU): prof-calib, spec-check --bench
  full and 32k head, depth-bench prefill ub 2048 at 0 / 8k / 32k / 127k (+ MTP3 rounds there), generate identity,
  serve replay segment unprofiled then profiled. Output `out/prof/window-<date>/summary.md` (+ JSON / txt per
  profile). `XTX_WINDOW_TEST=1` = plumbing test on a partial model.

### Method (measured choice)

| method | cost per launch | distortion |
|---|---|---|
| rocprofv3 kernel trace | - | sclk ~1.3 GHz instead of ~2.9 GHz (Opt 8): not the real clocks |
| hipEventRecord around every launch | +3.69 us per launch (prof-calib: no-op chain eager 2.38 -> 6.07 us) | eager only: graphs must be broken up, so the measured thing is not the shipped thing |
| stamp kernel after every launch (chosen) | +2.61 us per launch, inside graphs (no-op chain 2.39 -> 4.99 us) | graphs kept, real clocks; the added time is a fixed, known per-launch cost |
| PC / timer sampling | not available without rocprof (no in-process API) | - |

The stamp (`kernels/prof.hip: xtx_stamp`, one wave) appends `[site id, n, wall_clock64, payload[n]]` to a device log
(atomic cursor; 100 MHz constant counter, independent of sclk). Launch i's attributed time = stamp(i) - stamp(i-1)
- d0, where d0 = the calibrated empty stamp->stamp interval (2.6-2.8 us): kernel time + one boundary. The payload
carries what a launch's bytes depend on at run time: routed expert ids (distinct experts -> weight bytes, which also
counts the Opt 4 dedup in verify), the KV position (keys read, causal attention FLOPs, depth bucket), the prefill
MoE cursor (experts that got rows). Every launch is tagged (guards in model/spec code): phase (prefill / decode /
draft k / verify / sample / ingest / gdn replay / lm-head), layer, layer type (attn / gdn / moe / shexp / mtp / head /
io), role, kernel, quant. A segment-start stamp per graph / eager region gives the gaps between segments (GPU idle:
host turnaround, readback), labelled (b2b, loop+readback, check, serve, ...). Host spans: graph launch call, result
wait + read, serve host time between rounds. sysfs (hwmon freq1/freq2/power1_average/temp, gpu_busy_percent) is
sampled every 20 ms by a thread and attached per segment. Off: `prof::on()` is one relaxed atomic load at each launch
site; no extra launches, syncs or allocations; the prof module is not loaded.

Measured (partial model: 1 layer + MTP, vocab 16384, 2026-12-04, shared GPU):
- off vs 514c439, spec-check --bench, 3 alternating runs each: decode step 0.116 / 0.116; rounds nd 0..3
  0.168-0.176 / 0.169-0.175, 0.363-0.372 / 0.367-0.371, 0.505-0.507 / 0.504-0.505, 0.652-0.659 / 0.652-0.661 ms:
  equal within noise.
- profiled wall vs unprofiled: decode step 0.116 -> 0.151 ms (13 launches, +2.7 us each), round nd 3 0.659 ->
  0.841 ms (62 launches, +2.9 us each) = launches x d0 as expected.
- sum of attributed launch times vs unprofiled wall (the check that the per-launch numbers add up): decode step
  0.928-0.953, rounds nd 0..3 0.95-1.06; depth-bench rounds 0.97-0.98 (prefill 0.86-0.89: the reference there is the
  PP wall including host work).
- eager vs graph (decode step 0.107 vs 0.116, round nd 3 0.657 vs 0.659 ms): in `notes.eager_vs_graph`.
- outputs: spec-check profiled logits bit-identical; generate (plain and MTP 3) ids identical on/off.
- the Opt 9 fdw short-depth problem is caught: XTX_DEC_ATTN=fdw gives `[warn/depth-scaling] fdw_hh 25-30 us at depth
  <= 1.4k = 4.3-5.1x the latency floor`; fdx 10-13 us (info at 2.1x only in the [check] round).

### Targets and anomalies

- bytes per launch: weights (`Mat` bytes; routed: distinct experts x expert bytes from the payload), KV keys x bytes
  per key, GDN state, activations where they matter; FLOPs: 2 x rows x cols x tokens for GEMMs, causal attention.
- lb per launch = max(bytes / read ceiling, flops / WMMA peak); target per phase = sum lb + launches x boundary
  (noop chain, ~2.5 us); headroom = measured - target; kernel excess = measured - budget - lb. GB/s above the ceiling
  (Infinity Cache hits, 96 MB) is reported as `above-ceiling` (lb is pessimistic there).
- anomalies: `variance` (per-call p99/p50), `sibling` (same seg / phase / kernel / grid > 1.5x median and > 2 us),
  `low-bandwidth` (>= 4 MB at < 50% of the ceiling), `depth-scaling` (attention at short depth > 2x the latency floor
  = median p50 of small kernels; warn > 3x; plus a fit t = a + b x depth per segment in `kv_depth_fit`),
  `batch-scaling` (verify time ratio vs B=1 > 1.5x the bytes ratio).
- JSON keys: schema, created_unix, cmd, identity (git rev, binary / hsaco FNV, ROCm runtime + driver version,
  /opt/rocm version, HIP lib path, GPU name / PCI / vbios / power cap, XTX_* env), method, telemetry, segments,
  targets, phases, kernels, ltypes, roles, kv_depth_fit, batch_scaling, host, anomalies, notes, sites (one row per
  launch site with us mean/p50/p90/p99/min/max, bytes, flops, GB/s).

Limits: the attributed time includes one boundary per launch (so a phase of many tiny kernels shows its launch cost,
which is the point of the boundary budget); stamps add ~2.6 us per launch to the profiled wall (reported per segment
as `expected_stamp_overhead_ms`); serve profiles have no same-request unprofiled reference (prof_window.sh runs the
replay segment twice: unprofiled server, then profiled server).

Window test (`XTX_WINDOW_TEST=1`, partial model on the shared GPU, 2026-12-04): all steps rc 0 in ~2 min after the
build; spec-check profiled logits bit-identical (full and 4k head), generate ids identical 3/3, depth-bench profiled
reps at 4 depths, serve unprofiled + profiled servers up and the profile written after 3 requests; the replay
requests themselves returned HTTP 400 there (test ctx 8192 < the replay prompts), so the serve segment content is
only exercised by the full window (and by a dev serve test with short chat requests: /profile start/stop/status,
second session in the same process). The full-model window has not been run yet.

## Release measurement after Opt 7-10 and the profiler (2026-12-04)
Full model, same machine, previous release vs this build A/B in one session (Opt 7 variable draft count and Opt 9c IC
prefetch stay off by default: no measured gain). Decode step 4.73 -> 4.41 ms (-7%), MTP3 round with the 32k draft head
7.41 -> 7.17 ms (-3.3%); no-MTP TG 207.7 -> 220.0 tok/s at depth 0, 168.2 -> 175.2 at 32k; PP unchanged (7503 vs 7495).
Agent replay, all 98 turns in the original order: wall 109.8 -> 102.8 s (-6.4%), TTFT sum 58.6 -> 53.2 s, TG 303.2 ->
305.2 tok/s, tool-call quality metrics identical; held-out half wall 74.3 -> 65.6 s. Synthetic shared-prefix workload
(38 requests, ~9.6k-token prefix): TTFT sum 65.5 -> 28.2 s. VRAM 17.38 -> 17.52 GB (4 snapshots of 67.5 MiB); 300-request
soak 0 errors, VRAM flat. The prefill attention fix changes outputs slightly vs the previous release (it removed the
dependence on stale KV); MTP vs plain and anchors on vs off are bit-identical. Profiler headroom (real clocks): decode
step 4.42 ms vs a 2.37 ms bandwidth lower bound (3.14 ms with 308 launch boundaries at 2.45 us), MTP3 round 7.14 vs
4.41 ms target; read ceiling 918 GB/s, WMMA f16 peak 119 TFLOP/s.

## Anomalies (2026-12-04, from the profiler window)

One commit per item, each bit-identical: spec-check layers 2 / 3 (MTP, forced drafts, roll-backs + fixup, vary-nd
graphs) 0 differing rows and reference logits == dd576c4; generate plain == MTP3 == dd576c4 (tools/opt_gen_ident.sh,
19/19); opt7_serve_test ALL PASS. All numbers below are partial-model (layer 3 + MTP, vocab 16384) or kernel benches on
the dev GPU while another GPU workload was running; the full-model effect is measured by `tools/anom_window.sh` (pending). Same-binary
switches: `XTX_ANOM_OFF=sample,order` (or `all`); microbenchmarks: `xtx anom-bench --icache | --ic` (src/anom.rs).

1. **Draft 0 ~100 us slower than drafts 1/2** (mtp_eh p99 21 vs p50 6.7 us). Cause: cold weights, not a kernel
   problem. Every kernel of draft 0 is slower (lm_head 99 vs 37, attn_qkv 27 vs 13.5, mtp_eh 18.6 vs 8.3, attn_out 16
   vs 7.4, router / experts +4..6): the verify streams ~1.5 GB (the LM head alone 417 MB) and gdn_replay then rewrites
   up to 126 MB of GDN state right before the next draft 0, so nothing of the MTP block survives in the 96 MB Infinity
   Cache. The mtp_eh variance is rounds with vs without a replay. Fix (f1b4cb5): gdn_replay runs before the MTP ingest
   (independent data), so the 24 MB the ingest reads (mtp_eh, attn_qkv) are still cached for draft 0. Emulated
   (`XTX_DEV_FLUSH_MB=128 XTX_DEV_FLUSH_AT=replay`, a 128 MB read in the replay slot): draft 0 199 -> 175 us, round
   nd 3 0.876 -> 0.852 ms. Only rounds with a rejected draft gain. Tried and dropped: a side-stream prefetch of the rest
   of draft 0's weights (compact head, attn_out, router, shared expert) inside the round graph. Draft 0 got 20 us
   faster, but the forked branch slowed the main stream more (round +12..+33 us at the round end, +360 us when forked
   at draft 0).
2. **Sampling ~70 us per round with no bytes read** (9c25559): one 1024-thread workgroup per row walked 248k logits.
   Now a grid of 16 workgroups per row. Greedy: per-WG max + last-WG reduce. Sampled: per-WG top-K, union, then the
   dd576c4 tail on the union, so the candidate set, tie rule and RNG are unchanged. sample-test, 4 rows: greedy
   29.9 -> 6.1 us, k40 199.8 -> 44.0, k0 244.5 -> 102.2.
3. **fdx_hh 16-18 us at short depth** (56152e2). The scheduler had interleaved the K / q loads with the dependent WMMA
   chain (~8 serial memory round trips). The q heads are now staged in LDS, with a sched_barrier. fattn-bench: depth 128
   5.8 -> 5.0 us, 32k T=4 153 -> 136, 127k T=4 513 -> 477, 127k T=1 equal. The rest is the shell (~3 us of launch +
   output writes) plus the dependent QK / softmax / PV latency. Cold code is not a cause (anom-bench --icache).
4. **gdn_replay p50 ~5 us, p99 ~135 us: expected, no change.** The kernel exits at once when every draft was accepted
   (n >= B-1). Otherwise it reads and writes 30 layers x 32 heads x 128x128 f32 (2 x 63 MB): 126 MB in ~135 us =
   ~930 GB/s, the DRAM ceiling. The work is data-dependent and already at the floor. Its real cost is the side effect
   on item 1 (it flushes the IC), which the reorder addresses.
5. **Infinity Cache pollution (experiment, e1e17f0).** `anom-bench --ic` (dev GPU shared with another workload, so noisy):
   - The streaming GB/s of a 512 MB buffer is the same for every policy (808-826 GB/s).
   - With the `dlc` bit (`__builtin_nontemporal_load` emits `slc dlc`), re-reads of 40 x 2 MB / 4 x 8 MB small buffers
     stay hot inside the stream: 2.8 / 5.5 us vs 5.4 / 12.0 plain (= cold).
   - glc / slc alone do nothing. The 55 MB single buffer does not benefit.

   Applied opt-in as `XTX_NT=1`: kernels/gemv_nt.hsaco has every weight load non-temporal, used for the main model's
   GEMVs (decode step, verify; the MTP draft and ingest keep cached loads).
   - Emulated full-model verify (`XTX_DEV_FLUSH_NT=1`): round nd 3 0.853 -> 0.790 ms.
   - Without emulation the partial model's weights fit in the IC, and NT loses those hits (decode step 0.117 ->
     0.142 ms). Neither case is the full model.

   **OFF by default until the window A/B** (`sc_nt_*`, `gen_nt_mtp3` in tools/anom_window.sh).

### Anomalies: full-model window result (tools/anom_window.sh, d3590f4 vs dd576c4)
- Round costs at short depth: new/base 0.995-1.012 (noise); the sampling and draft-0 fixes are below the noise of a
  7 ms round (draft-0 only helps rounds with a rejected draft).
- Depth-bench MTP3, 32k head: depth 0 353.1 -> 353.9, 32k 319.5 -> 327.8 (+2.6%), 127k 205.4 -> 210.6 (+2.5%), from
  the fdx LDS fix. No-MTP TG: depth 0 x0.993, 32k x1.017.
- XTX_NT=1: NT/new 0.992-1.006 on all rounds -> no net gain, stays off. IC microbench on the idle GPU: streaming
  823-839 GB/s for every policy (incl. NT); 40 x 2 MB re-read inside the stream 5.0 us with default policy vs 3.4 us
  with the no-allocate policies; a 55 MB buffer gains nothing (instruction-level policy does not keep it resident).
- Identity: plain == MTP3 == base 20/20, MTP3 == MTP3 + NT 20/20, spec-check 0 differing rows; VRAM unchanged.

## Infinity Cache study (2026-12-04)

Question: can the 96 MB Infinity Cache (MALL) be steered so that re-read data stays resident while the weights
stream? Base = 302c8e7. No other GPU workload ran during this study, so every number below was measured on the idle GPU.
The microbenchmarks are not contaminated. Commits: 40987ab (`xtx ic-bench`, src/ic.rs, kernels/ic.hip), 1fd87f6
(XTX_IC groups, default on), 36f6982 (tools/ic_reuse.py), 18db712 (tools/ic_window.sh).

### 1. Characterisation (`xtx ic-bench lat,bw,cap,cyc,raw,wr,l2,post`, idle GPU)
- Latency (1 lane, dependent loads, one node per 128 B line, random order): L2 (<= 4 MB) 74-78 ns; IC (8-96 MB)
  126-133 ns; DRAM 268-330 ns at 128 MB and 394-415 ns at 192-256 MB (TLB misses included). Non-temporal loads hit
  the L2 and IC like plain loads. Their DRAM misses are ~110-130 ns faster (226-286 ns at 128-256 MB): a miss that
  does not allocate skips the fill path.
- Hot re-read bandwidth of one buffer: 32 MB 2.56 TB/s, 48-64 MB 2.86-3.0 TB/s, 96 MB 2.74 TB/s. At 112 MB and above
  it falls to DRAM speed, 883-921 GB/s (fresh streaming 916 GB/s).
- Capacity under a concurrent stream: an S MB buffer re-read after X MB of fresh data hits while S + X <= ~96 MB and
  misses from ~112 MB on (S 32: X 64 partial, X 80 miss; S 64: X 32 hit, X 48 miss). The effective capacity is the
  full ~96 MB.
- Replacement: cyclic streaming over W MB gives 1.56 TB/s up to W = 96 and 696-703 GB/s from W = 104 on. That is a
  pure LRU cliff (no adaptive / random insertion): a working set just above the capacity gets zero hits.
- Read after write: plain stores allocate (written data re-read hits: 32 MB written, then 64 MB of other reads, still
  2.1 TB/s). The GDN state written by step t is re-read only by step t+1, ~2.2 GB later, so it never hits. NT stores do
  not allocate: 32 MB written NT reads back at 785 GB/s, i.e. from DRAM. A plain 80 MB write stream makes the
  following re-reads slower than a cold read (dirty evictions: 4 x 8 MB at 369 vs 729 GB/s cold). An NT write stream
  keeps them hot (1880 GB/s).
- L2: a plain 20 MB read stream evicts <= 4 MB of hot data from the L2 (pointer chase 78 -> 133 ns = IC latency). An
  NT stream leaves it in the L2 (78 ns). In this model, this matters more than IC capacity.

### 2. Allocation-level control: none exists in ROCm 7.2.1 on Linux
`ic-bench alloc` (1 GB streamed buffer of kind K; 32 MB hot buffer of K; 4 x 20 MB of K streamed between re-reads of
default 40 x 2 / 4 x 8 / 1 x 55 MB buffers):
- Kinds tested: hipMalloc, hipExtMallocWithFlags Finegrained (0x1) / Uncached (0x3) / Contiguous (0x4),
  hipMallocManaged + hipMemAdvise SetCoarseGrain / PreferredLocation + prefetch, and hipMemCreate type Pinned /
  Uncached (0x40000000). For every kind the 32 MB hot read runs at 2.55-2.70 TB/s, so all of them allocate in the
  IC. They evict the small buffers in the same way (re-reads 4 x 8 at 704-716 and 1 x 55 at 892-899 GB/s, = cold).
  Streaming runs at 825-830 GB/s.
- PAL_MALL_POLICY=1/2 (a ROCclr flag found in libamdhip64 strings) changes nothing: it belongs to the PAL backend,
  and Linux uses ROCr.
- hipStreamSetAttribute(AccessPolicyWindow) returns hipErrorInvalidValue.
- KFD allocation flags (kfd_ioctl.h) have no MALL / no-alloc bit (VRAM, GTT, ..., COHERENT, UNCACHED, EXT_COHERENT).
  The amdgpu `mtype_local` parameter is for gfx 9.4.3 only and needs root.
- The only lever is the instruction policy: `__builtin_nontemporal_load/store` = "slc dlc". The same streams with NT
  loads keep 4 x 8 at 1456-1518 GB/s and 1 x 55 at 2620-2670 GB/s (resident), at 841-843 GB/s streaming. This also
  corrects Anomaly 5: the 55 MB buffer "gained nothing" there only because 20 MB of stream between its re-reads left
  it resident under every policy.

### 3. Reuse map of a real round (tools/ic_reuse.py on full-model profiles, 32k head)
- Decode step: 2173 MB read + written per step, all of it allocating. Every buffer is touched once per step, so the
  reuse distance is the whole step, 2.2 GB. Nothing can be IC-resident (0 hits under a 100 MB LRU).
- MTP3 round: 3232 MB per round. Re-use exists only inside the draft phase: the MTP block (eh 8.9, qkv 15.5, wo 6.9,
  router 1, ~11 MB of experts) and the 55 MB compact head. Drafts 1/2 hit already (lm_head 36 vs 99 us, attn_qkv 13.5
  vs 27 us). Draft 0 misses because the verify streams ~3 GB in between.
- If everything except the MTP traffic were non-allocating (326 MB allocating per round), the drafts' own working set
  (~99 MB per draft + the 24 MB ingest) would still just exceed the LRU capacity. Estimated saving from capacity
  reuse: -70..-160 us per round (bytes model / hot estimate), ~1-2%. Measured draft 0: 243 -> 214 us.
- So IC capacity reuse is worth little. The measured gain below comes from the latency side: small, latency-bound
  kernels keep their activations, tickets and short KV in L2 / IC, and the misses that remain are faster.

### 4. Change kept: non-temporal main-model traffic by group (XTX_IC, default `w,router,ab,state,replay`)
Groups (src/model.rs `ic_nt` / `role_nt`; XTX_IC=none restores the 302c8e7 policy; XTX_NT=1 is still the Anomaly 5
switch):
- `w`: the main model's layer GEMV weights, split as wproj / wout / wexp.
- `head`: the main LM head.
- `router` / `ab`: the F32 weights of norm_router / norm9_ab.
- `state` / `replay`: the GDN state loads + stores of gdn_bw / gdn_b and of gdn_replay.
- `kv`: the fdx K/V loads.
The MTP block and the draft head stay cached. The kernels come from model_ic.hsaco / prefill_ic.hsaco (-DXTX_IC_NT)
and gemv_nt.hsaco, selected per call site. Values are unchanged.

Full model, idle GPU (dev runs, spec-check --bench unprofiled graph ms; profiles at real clocks):

| config | nd 0 | nd 1 | nd 2 | nd 3 (32k head) | nd 3 (full head) |
|---|---|---|---|---|---|
| base 302c8e7 (3 runs) | 4.55-4.58 | 5.40-5.44 | 6.27-6.33 | 7.13-7.20 | 8.46-8.53 |
| XTX_IC=none (new binary) | 4.58 | 5.45 | 6.33 | 7.20 | 8.51 |
| w only (= XTX_NT without head) | 4.52 | 5.38 | 6.26 | 7.22 | - |
| state / router,ab,state (no w) | 4.47 | 5.34 | 6.21 | 7.09-7.10 | - |
| w,router,ab (state cached) | 4.40 | 5.27 | 6.13 | 7.06 | - |
| w,state | 4.20 | 5.12 | 6.00 | 6.96 | - |
| default w,router,ab,state,replay (4 runs) | 4.13-4.14 | 4.99-5.00 | 5.82-5.85 | 6.76-6.80 | 8.13 |
| + head / replay cached / + kv | 4.07-4.14 | 4.96-4.99 | 5.81-5.84 | 6.76-6.78 | - |

- Profile, default vs base, round nd 3 h32k (attributed 7.07 -> 6.65 ms). Faster:
  - norm_router -158 us; fdx_hh -87 (short KV stays hot).
  - wout GEMVs -80; gdn_bw -55; resid_norm_b -38; norm9_ab -29; draft 0 lm_head -25.
  - attn_prep / merge -21.
  Slower:
  - NT B=4 gate/up +36 and qkvz +34 (NT costs a little streaming rate in those two kernels).
  - gdn_replay +23.
  Round nd 0: the verify phase gets -471 us (-11.8%).
- depth-bench MTP3 (32k head, f16 KV, 2 reps): TG 354.1 -> 369.3 (+4.3%) at depth 0, 328.1 -> 343.6 (+4.7%) at 32k,
  211.2 -> 214.8 (+1.7%) at 127k. Acceptance is identical. At depth the KV (normal policy, ~2 GB per step at 127k)
  pollutes the caches again. Making it NT (`kv`) is much worse there (127k 176.4 tok/s): those fdx K/V NT loads lose
  throughput. `kv` is not in the default.
- Plain TG (no MTP): 219.1 -> 237.2 (+8.3%) at depth 0, 179.2 -> 191.3 (+6.8%) at 32k.
- Bit-identity (all with the default on):
  - spec-check layers 2/3: MTP, forced drafts with 9 roll-backs + fixup, vary-nd graphs, 320-token prompt. 0
    differing rows, and the reference logits are byte-identical to 302c8e7 (also with XTX_IC=all).
  - Full-model profiled spec-check: 0 rows for every config.
  - tools/opt_gen_ident.sh vs 302c8e7: 19/19 plain, MTP3 and draft stats.
  - Full-model generate (20 prompts x 256): plain == MTP3 == base 20/20.
  - opt7_serve_test: ALL PASS (default and explicit XTX_IC).
- Kept ON by default, because the win is clear on the idle GPU at every measured depth. Caveat: on partial dev models
  whose weights fit in the IC, NT loses those hits. Use XTX_IC=none for dev benchmarks that compare against older
  partial-model numbers.
- Not done:
  - Kernel reordering to shorten reuse distances. The reuse map shows nothing reachable beyond the draft phase.
  - Splitting allocations. Allocation attributes have no effect, so contiguity does not help.

Window: `tools/ic_window.sh` (build first with `XTX_BUILD_ONLY=1`, then `XTX_SKIP_BUILD=1`; CANDS / BEST / RANK
env). It runs ic-bench on the idle GPU, profiled rounds (base / off / 3 candidates x 32k + full head) + reuse maps,
depth MTP3 and plain TG base vs BEST, identity, agent replay held-out half x1 base vs BEST, and VRAM. The plumbing test
(`XTX_WINDOW_TEST=1`) passed with all steps rc 0.

### Window run (tools/ic_window.sh at 18db712, idle GPU, 14 min)
- ic-bench reproduces section 1: L2 54-96 ns, IC 128-134 ns, DRAM 208-438 ns. Hot 96 MB 2.72 TB/s, 112 MB 881 GB/s.
  Cyclic 96 MB 1560 vs 104 MB 695 GB/s. NT store stream: keep 4 x 8 at 2359 / 1 x 55 at 2865 GB/s vs plain 364 / 677.
  All allocation kinds pollute like the default; only +nt keeps the buffers (1422-1513 / 2636-2640 GB/s). The access
  policy window gives hip error 1.
- Rounds (unprofiled graph ms, base -> default ic): 32k head nd 0 4.570 -> 4.139 (-9.4%), nd 3 7.169 -> 6.790
  (-5.3%); full head nd 3 8.536 -> 8.121 (-4.9%). Off (XTX_IC=none) = base within 0.3%. `ich` (+head) and `icrc`
  (replay cached) are the same as ic within noise, so the default is ic. The "step" column has single outliers (first
  measurement, e.g. 8.9 ms); use round nd 0. Profiled decode step 4.469 -> 3.978 ms attributed (-11%).
- depth-bench MTP3: +3.3% / +5.0% / +1.6% at 0 / 32k / 127k, with identical acceptance and round counts. Plain TG +8.1% /
  +7.2% at 0 / 32k.
- Agent replay, held-out half x1 (0 errors): TG 292.5 -> 306.3 tok/s (+4.7%), PP 3710 -> 3899. Draft acceptance, gen
  tokens and all quality fields are identical.
- Identity: generate 20/20 off == best == best MTP3 == base, 0 differing rows in all 10 profiled spec-checks. VRAM
  +8 MB (the extra modules).

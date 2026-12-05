#!/usr/bin/env bash
# Q1: llama.cpp per-layer oracle dumps for the Qwen4 port (CPU, upstream image; see tools/llama_q4_ref.sh).
# For each test prompt and each PLE mode (zero = all-zero PLE shard, i.e. PLE off; real = the table split) one ubatch
# eval with the logits of every position and these graph tensors of every position:
#   l_last-<il>       residual streams after block il      [2048, 4, T]
#   hc_mixed-<il>     input of the MoE (the FFN mixer output; the attention mixer's has the same name and is overwritten)
#   ffn_out-<il>, linear_attn_out-<il>, attn_output-<il>, ple_embd, ple_gate-1, ple_gated_value-1, ple_conv_out-1,
#   hc_init, result_norm
# Output: out/q4dump/<prompt>_<mode>/{logits.f32,<name>.f32}. Usage: tools/q4_oracle_dumps.sh [p1 p2 p3] [zero real]
set -euo pipefail
cd "$(dirname "$0")/.."
declare -A P=(
  [p1]="760 6511 314 9338 369 11751 13 561 6511 314 14898 369"
  [p2]="727 73111 1393 1590 198 262 4071 5423 279 307 7324 76938 1324 71483 198 262 413 307 361 220 17 25 198 285 460 307 198 262 460"
  [p3]="248045 846 198 14749 5947 279 11183 3648 84259 21622 314 11144 3775 11 321 303 864 1007 557 424 1118 4501 30 248046 198 248045 74455 198 248068 248069"
)
PROMPTS=${PROMPTS:-"p1 p2 p3"}; MODES=${MODES:-"zero real"}
NAMES=l_last,hc_mixed,ffn_out,linear_attn_out,attn_output,ple_embd,ple_gate,ple_gated_value,ple_conv_out,hc_init,result_norm
[ -f out/q4/ple_zero.gguf ] || tools/llama_q4_ref.sh ple-zero
[ -x out/llama_q4_probe ] || tools/llama_q4_ref.sh build
mkdir -p out/q4dump
for p in $PROMPTS; do for m in $MODES; do
  d=out/q4dump/${p}_$m; mkdir -p $d
  sh=""; [ $m = zero ] && sh=/w/out/q4/ple_zero.gguf
  echo "== $p $m $(date +%T)"
  SHARDS=$sh tools/llama_q4_ref.sh evald $d $NAMES ${P[$p]} > $d.log 2>&1 || { echo "failed, see $d.log"; exit 1; }
  grep '^pos' $d.log | tail -1
done; done

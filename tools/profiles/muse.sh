# Tool profile of the model Muse-Glimmer-1.5-30B UD-IQ3_XXS (docs/models/muse-glimmer.md 11, stage 2.6).
# Sourced by tools/ident_gate.sh, tools/kl_gate.sh, tools/trace_gate.sh and tools/perf_gate.sh with --profile muse.
# Without --profile the tools use the first model (their built-in values); a profile changes only the values below.
# The references of this profile are in tools/ref/muse/ (each file < 200 KB); the full logits and traces are local.
PROFILE=muse
PROF_MODEL=${XTX_MUSE_MODEL:-/models/unsloth/Muse-Glimmer-1.5-30B-GGUF/Muse-Glimmer-1.5-30B-UD-IQ3_XXS.gguf}
PROF_VOCAB=202048
# free VRAM that the runs need (MiB): weights 12.6 GiB, KV f16 of the 13 global layers 13 KiB per token (0.43 GiB at
# 32k), the window layers a ring of 2560 slots, buffers
PROF_VRAM_MB=16384
PROF_REF=tools/ref/muse
# real-text token ids of this vocabulary (BOS + the first 131071 tokens of the first CORPUS file; local, made by prof_ids)
PROF_IDS=out/muse/ids128k.txt
prof_ids() {  # make $PROF_IDS when it is missing (CPU only: the tokenizer of the model file)
  [ -s "$PROF_IDS" ] && return 0
  [ -n "${FILLER1:-}" ] || { echo "profile muse: no CORPUS file (tools/env.sh) to make $PROF_IDS" >&2; return 2; }
  mkdir -p "$(dirname "$PROF_IDS")"
  docker run --rm --user "$(id -u):$(id -g)" $CORPUS_VOLS -v "$PWD:/w" -v "$XTX_MODELS:/models:ro" -w /w "$XTX_IMAGE" \
    sh -c "head -c 700000 $FILLER1 > /tmp/c.txt && ./target/release/xtx tokenize $PROF_MODEL --file /tmp/c.txt" > "$PROF_IDS.tmp" || return 2
  { printf '200000 '; tr ' ' '\n' < "$PROF_IDS.tmp" | grep . | head -n 131071 | tr '\n' ' '; echo; } > "$PROF_IDS"; rm -f "$PROF_IDS.tmp"
  [ "$(wc -w < "$PROF_IDS")" -eq 131072 ] || { echo "profile muse: $PROF_IDS has $(wc -w < "$PROF_IDS") tokens, need 131072" >&2; return 2; }
}

# identity gate: the 21 prompts of the first model (*.txt) in the Muse chat format with a fixed date, 128 greedy tokens
# each, batched prefill (ub 512). Run A: graph replay; run B: eager launches (--no-graph): same text required.
PROF_IDENT_GEN="generate $PROF_MODEL --ctx 8192 --ub 512 --chat --date 2024-07-26 --n 128 --ignore-eos"
PROF_IDENT_A=""
PROF_IDENT_B="--no-graph"
PROF_IDENT_REF=$PROF_REF/ident_gate.ref

# KL check: teacher-forced logits of the last 64 positions (dense-forward, batched prefill ub 512); capture also stores
# the KL of the decode-step prefill (ub 0) against the batched one at the first depth
PROF_KL_DEPTHS="4096 32768"
prof_kl_cmd() { echo "dense-forward $PROF_MODEL --tokens-file $1 --last 64 --ctx $(( $2 + 256 )) --ub 512 --dump $3"; }
prof_kl_cmd_alt() { echo "dense-forward $PROF_MODEL --tokens-file $1 --last 64 --ctx $(( $2 + 256 )) --dump $3"; }
PROF_KL_ALT_NAME=decode_steps_vs_batched
PROF_KL_REF_DIR=out/kl_ref_muse
PROF_KL_JSON=$PROF_REF/kl_gate.json

# launch trace runs (graph and full mode)
PROF_TRACE_RUNS="dense-decode dense-gen"
prof_trace_cmd() {  # RUN IDS NGRAM_PROMPT
  case "$1" in
    dense-decode) echo "decode-bench $PROF_MODEL --tokens-file /w/$2 --prompt-len 4096 --ub 512 --n 32 --runs 1";;
    dense-gen) echo "generate $PROF_MODEL --prompt-file /w/$3 --chat --date 2024-07-26 --n 96 --ignore-eos --ctx 4096 --ub 512";;
  esac
}
PROF_TRACE_REF=$PROF_REF/launch_trace.json

# performance gate: decode-bench per depth, 4 runs in one process (run 1 = cold prefill, runs 2 to 4 = warm), 128 tokens
PROF_PERF_DEPTHS="4096 32768"
prof_perf_cmd() { echo "decode-bench $PROF_MODEL --tokens-file /w/$1 --prompt-len $2 --ctx $(( $2 + 512 )) --ub 512 --n 128 --runs 4"; }
PROF_PERF_BASE=$PROF_REF/perf_baseline.json

# server speed gate (tools/serve_gate.sh): three slots with the DFlash2 drafter; the engine has no image input for this model
SERVE_FLAGS="-m $PROF_MODEL -md ${XTX_MUSE_DRAFT:-/models/meta-models/Muse-Glimmer-1.5-30B-GGUF/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf}
 -c 49152 -np 3 --cache-ram 1024 --jinja"
SERVE_VRAM_MB=20480
SERVE_DEPTHS=4096,32768
SERVE_PAR=2,3
SERVE_BASE=$PROF_REF/serve_baseline.json

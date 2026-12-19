# GPU guard for the GPU test tiers (sourced, not executed). It never stops or kills another process.
#   gpu_wait NEED_MIB [MAX_WAIT_S]   wait until no other xtx development job runs on the GPU and NEED_MIB of VRAM are
#                                    free; returns 0, or 3 (GPU busy) after MAX_WAIT_S seconds (default 0: check once)
#   gpu_free_mib                     free VRAM in MiB (sysfs of the first card with VRAM counters)
#   gpu_status                       one line: used / total VRAM, busy %, other xtx jobs
# A long-running service that holds the VRAM (for example an `xtx serve` container) makes the full-model tiers wait:
# stop it yourself if you want to run them; the scripts do not do it.
_gpu_card() { for d in /sys/class/drm/card*/device; do [ -f "$d/mem_info_vram_used" ] && { echo "$d"; return; }; done; }
gpu_free_mib() {
  local c; c=$(_gpu_card); [ -n "$c" ] || { echo 0; return; }
  echo $(( ($(cat "$c/mem_info_vram_total") - $(cat "$c/mem_info_vram_used")) >> 20 ))
}
# other development jobs: containers that run a dev build of xtx or cargo (not this shell's own job)
gpu_other_jobs() { docker ps --format '{{.Names}} {{.Command}}' 2>/dev/null | grep -E 'target/release/xtx|out/[a-z0-9_]+/release/xtx|cargo test' | grep -v "${GPU_WAIT_SELF:-^$}" || true; }
gpu_status() {
  local c; c=$(_gpu_card)
  [ -n "$c" ] || { echo "no GPU VRAM counters in /sys/class/drm"; return; }
  echo "VRAM used $(( $(cat "$c/mem_info_vram_used") >> 20 )) / $(( $(cat "$c/mem_info_vram_total") >> 20 )) MiB, busy $(cat "$c/gpu_busy_percent" 2>/dev/null || echo ?) %, other xtx jobs: $(gpu_other_jobs | wc -l)"
}
gpu_wait() {
  local need=$1 max=${2:-0} t0; t0=$(date +%s)
  while :; do
    if [ -z "$(gpu_other_jobs)" ] && [ "$(gpu_free_mib)" -ge "$need" ]; then return 0; fi
    if [ $(( $(date +%s) - t0 )) -ge "$max" ]; then
      echo "GPU busy: need $need MiB free and no other xtx job; now: $(gpu_status)" >&2
      docker ps --format '  {{.Names}} ({{.Image}})' 2>/dev/null | head -20 >&2
      return 3
    fi
    sleep 20
  done
}
# Model of the GPU tiers (path inside the container). tools/env.sh still defaults XTX_MODEL to an older model, so the
# tiers use their own variable: XTX_Q4_MODEL (the same variable as the model-gated Tier 0 tests).
XTX_Q4_MODEL=${XTX_Q4_MODEL:-/models/unsloth/Qwen4-35B-A3B-GGUF/UD-IQ3_XXS/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf}

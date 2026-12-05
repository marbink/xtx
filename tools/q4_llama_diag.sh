#!/usr/bin/env bash
# llama.cpp upstream (qwen4exp image) run with host-side sampling, for the Qwen4 comparison (docs/QWEN4.md section 10).
# Runs `/app/llama <args...>` (or /app/llama-server with LLAMA_SERVER=1) detached on the GPU with the models mounted, and
# every SAMPLE seconds records: the hottest threads of the process (pid, %CPU, state, kernel wait channel, name), the
# GPU busy % and VRAM in use (sysfs), the process' storage reads and major page faults. Stops at container exit or after
# CAP seconds. Output: OUT.log (the program's output) and OUT.samples.
#   tools/q4_llama_diag.sh OUT CAP bench -m /models/... -ngl 99 -fa 1 -p 0 -n 16 -r 1
# env: LLAMA_Q4_IMAGE, SAMPLE (default 5), DENV (extra docker -e args, e.g. "-e GGML_SCHED_DEBUG=2"), PORT (server)
set -uo pipefail
cd "$(dirname "$0")/.."
. tools/env.sh
OUT=$1; CAP=$2; shift 2
IMG=${LLAMA_Q4_IMAGE:-ghcr.io/ggml-org/llama.cpp:server-rocm}
NAME=xtx-q4diag-$$
CARD=$(ls -d /sys/class/drm/card*/device 2>/dev/null | while read -r d; do [ -f "$d/gpu_busy_percent" ] && echo "$d" && break; done)
BIN=/app/llama; [ -n "${LLAMA_SERVER:-}" ] && BIN=/app/llama-server
NET=""; [ -n "${PORT:-}" ] && NET="-p 127.0.0.1:$PORT:$PORT"
docker run -d --name $NAME --entrypoint= $XTX_GPU ${DENV:-} $NET -v $XTX_MODELS:/models:ro -v $PWD/out:/w/out "$IMG" $BIN "$@" > /dev/null || exit 1
echo "$NAME" > "$OUT.name"
t0=$(date +%s)
: > "$OUT.samples"
while docker inspect -f '{{.State.Running}}' $NAME 2>/dev/null | grep -q true; do
  el=$(( $(date +%s) - t0 ))
  [ $el -ge "$CAP" ] && { echo "[cap ${CAP}s reached]" >> "$OUT.samples"; break; }
  pid=$(docker inspect -f '{{.State.Pid}}' $NAME 2>/dev/null)
  if [ -n "$pid" ] && [ "$pid" != 0 ]; then
    rb=$(awk '/^read_bytes/ {print $2}' /proc/$pid/io 2>/dev/null)
    mf=$(awk '{print $12}' /proc/$pid/stat 2>/dev/null)
    busy=$(cat $CARD/gpu_busy_percent 2>/dev/null); vram=$(( $(cat $CARD/mem_info_vram_used 2>/dev/null || echo 0) >> 20 ))
    echo "t=${el}s gpu_busy=${busy}% vram=${vram}MiB read_MB=$(( ${rb:-0} >> 20 )) majflt=${mf:-?}" >> "$OUT.samples"
    ps -L -o tid=,pcpu=,stat=,wchan:24=,comm= -p $pid 2>/dev/null | sort -k2 -nr | head -4 | sed 's/^/   /' >> "$OUT.samples"
  fi
  sleep "${SAMPLE:-5}"
done
docker logs $NAME > "$OUT.log" 2>&1
docker stop -t 2 $NAME > /dev/null 2>&1; docker rm $NAME > /dev/null 2>&1
echo "done after $(( $(date +%s) - t0 )) s" >> "$OUT.samples"

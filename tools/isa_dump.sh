#!/usr/bin/env bash
# tools/isa_dump.sh IMAGE OUTDIR [kernel.hip ...]: compile every kernels/**/*.hip of the working tree to gfx1100 assembly (device code
# only, no GPU needed) inside IMAGE; one OUTDIR/<name>.s per source (the same flags as build.sh). Compare two dumps with
# tools/isa_stats.py (VGPR / SGPR / spills / scratch / instruction count of each kernel), for example to see what a
# ROCm or compiler change does to the code generation.
set -euo pipefail
cd "$(dirname "$0")/.."
IMG=$1; OUT=$2; shift 2
mkdir -p "$OUT"
SRC=("$@"); [ ${#SRC[@]} -gt 0 ] || mapfile -t SRC < <(find kernels -name "*.hip" | sort)
for k in "${SRC[@]}"; do
  n=$(basename "${k%.hip}")
  extra=""; [ "$n" = gemv ] || true
  docker run --rm --user "$(id -u):$(id -g)" -v "$PWD:/w" -v "$(realpath "$OUT"):/o" -w /w --entrypoint sh "$IMG" -c \
    "hipcc --offload-arch=gfx1100 --cuda-device-only -S -O3 -Ivendor -Ikernels -o /o/$n.s $k 2>/dev/null"
done
echo "isa_dump: $(ls "$OUT"/*.s | wc -l) files in $OUT"

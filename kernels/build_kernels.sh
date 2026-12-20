#!/bin/sh
# kernels/build_kernels.sh: compile every code object of kernels/build.list (hipcc, no GPU needed), in parallel.
# Run it from the repository root, where hipcc is on the PATH (dev container or Docker build stage).
# Environment: XTX_JOBS (parallel jobs, default: the number of cores), GPU_ARCH (default gfx1100).
# A failed compilation stops the build with a non-zero exit code.
set -e
H="hipcc --offload-arch=${GPU_ARCH:-gfx1100} --genco -O3 -Ivendor -Ikernels"
grep -v '^[[:space:]]*\(#\|$\)' kernels/build.list \
  | while IFS='|' read -r stem src flags; do echo "$H $flags -o kernels/$stem.hsaco $src"; done \
  | xargs -P "${XTX_JOBS:-$(nproc)}" -I{} sh -c "{}"

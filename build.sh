#!/usr/bin/env bash
# Build inside the ROCm dev container (image $XTX_IMAGE, see tools/env.sh; Rust toolchain in ./rust-home).
# Usage: ./build.sh [cargo args...]   ->  kernels/*.hsaco (kernels/build.list, hipcc, gfx1100) + target/release/xtx
set -euo pipefail
cd "$(dirname "$0")"
. tools/env.sh
mkdir -p rust-home
RUN="docker run --rm --user $(id -u):$(id -g) -e HOME=/rh -e CARGO_HOME=/rh/cargo -e RUSTUP_HOME=/rh/rustup -e PATH=/rh/cargo/bin:/usr/bin:/bin:/opt/rocm/bin -v $PWD/rust-home:/rh -v $PWD:/w -w /w"
# The kernel compilations are independent: kernels/build_kernels.sh runs them in parallel (XTX_JOBS processes, default: the
# number of cores) from the list kernels/build.list. A failed compilation stops the build. Then cargo (which also uses all cores).
JOBS=${XTX_JOBS:-$(nproc)}
$RUN -e XTX_JOBS="$JOBS" "$XTX_IMAGE" sh -lc 'sh kernels/build_kernels.sh || exit 1; cargo build --release "$@"' sh "$@"

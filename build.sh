#!/usr/bin/env bash
# Build inside the ROCm dev container (image $XTX_IMAGE, see tools/env.sh; Rust toolchain in ./rust-home).
# Usage: ./build.sh [cargo args...]   ->  kernels/*.hsaco (hipcc, gfx1100) + target/release/xtx
set -euo pipefail
cd "$(dirname "$0")"
. tools/env.sh
mkdir -p rust-home
RUN="docker run --rm --user $(id -u):$(id -g) -e HOME=/rh -e CARGO_HOME=/rh/cargo -e RUSTUP_HOME=/rh/rustup -e PATH=/rh/cargo/bin:/usr/bin:/bin:/opt/rocm/bin -v $PWD/rust-home:/rh -v $PWD:/w -w /w"
$RUN "$XTX_IMAGE" sh -lc 'for k in kernels/*.hip; do hipcc --offload-arch=gfx1100 --genco -O3 -Ivendor -o ${k%.hip}.hsaco $k || exit 1; done; cargo build --release "$@"' sh "$@"

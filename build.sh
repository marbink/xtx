#!/usr/bin/env bash
# Build inside the ROCm dev container (image $XTX_IMAGE, see tools/env.sh; Rust toolchain in ./rust-home).
# Usage: ./build.sh [cargo args...]   ->  kernels/*.hsaco (hipcc, gfx1100) + target/release/xtx
set -euo pipefail
cd "$(dirname "$0")"
. tools/env.sh
mkdir -p rust-home
RUN="docker run --rm --user $(id -u):$(id -g) -e HOME=/rh -e CARGO_HOME=/rh/cargo -e RUSTUP_HOME=/rh/rustup -e PATH=/rh/cargo/bin:/usr/bin:/bin:/opt/rocm/bin -v $PWD/rust-home:/rh -v $PWD:/w -w /w"
$RUN "$XTX_IMAGE" sh -lc 'for k in kernels/*.hip; do hipcc --offload-arch=gfx1100 --genco -O3 -Ivendor -o ${k%.hip}.hsaco $k || exit 1; done; hipcc --offload-arch=gfx1100 --genco -O3 -Ivendor -DXTX_NT_WEIGHTS -o kernels/gemv_nt.hsaco kernels/gemv.hip || exit 1; hipcc --offload-arch=gfx1100 --genco -O3 -Ivendor -DXTX_IC_NT -o kernels/model_ic.hsaco kernels/model.hip || exit 1; hipcc --offload-arch=gfx1100 --genco -O3 -Ivendor -DXTX_IC_NT -o kernels/prefill_ic.hsaco kernels/prefill.hip || exit 1; cargo build --release "$@"' sh "$@"

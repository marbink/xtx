#!/usr/bin/env bash
# Build inside the ROCm dev container (image $XTX_IMAGE, see tools/env.sh; Rust toolchain in ./rust-home).
# Usage: ./build.sh [cargo args...]   ->  kernels/*.hsaco (hipcc, gfx1100) + target/release/xtx
set -euo pipefail
cd "$(dirname "$0")"
. tools/env.sh
mkdir -p rust-home
RUN="docker run --rm --user $(id -u):$(id -g) -e HOME=/rh -e CARGO_HOME=/rh/cargo -e RUSTUP_HOME=/rh/rustup -e PATH=/rh/cargo/bin:/usr/bin:/bin:/opt/rocm/bin -v $PWD/rust-home:/rh -v $PWD:/w -w /w"
# The 13 kernel compilations are independent: run them in parallel (XTX_JOBS processes, default: the number of cores). A failed
# compilation stops the build. Then cargo (which also uses all cores).
JOBS=${XTX_JOBS:-$(nproc)}
$RUN -e XTX_JOBS="$JOBS" "$XTX_IMAGE" sh -lc 'H="hipcc --offload-arch=gfx1100 --genco -O3 -Ivendor"; T="-mllvm -amdgpu-use-amdgpu-trackers"; { for k in kernels/*.hip; do X=""; { [ "$k" = kernels/prefill.hip ] || [ "$k" = kernels/big4.hip ]; } && X="$T"; echo "$H $X -o ${k%.hip}.hsaco $k"; done; echo "$H -DXTX_NT_WEIGHTS -o kernels/gemv_nt.hsaco kernels/gemv.hip"; echo "$H -DXTX_IC_NT -o kernels/model_ic.hsaco kernels/model.hip"; echo "$H $T -DXTX_IC_NT -o kernels/prefill_ic.hsaco kernels/prefill.hip"; echo "$H $T -DXTX_NT_WEIGHTS -o kernels/big4_nt.hsaco kernels/big4.hip"; } | xargs -P "$XTX_JOBS" -I{} sh -c "{}" || exit 1; cargo build --release "$@"' sh "$@"

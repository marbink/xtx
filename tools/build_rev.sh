#!/usr/bin/env bash
# Build the xtx binary + kernels of git revision REV into DIR (default out/opt/base), for A/B runs against the
# working tree. Usage: tools/build_rev.sh [REV=HEAD~1] [DIR=out/opt/base]
# Result: DIR/xtx, DIR/kernels/*.hsaco (the binary loads kernels/*.hsaco relative to its working directory, so run it
# with DIR as the working directory, e.g. docker ... -w /w/DIR). Uses the same container and ./rust-home as build.sh.
set -euo pipefail
cd "$(dirname "$0")/.."
. tools/env.sh
REV=${1:-HEAD~1}
DIR=${2:-out/opt/base}
SHA=$(git rev-parse --verify "$REV^{commit}")
if [ -f "$DIR/REV" ] && [ "$(cat "$DIR/REV")" = "$SHA" ] && [ -x "$DIR/xtx" ]; then echo "build_rev: $DIR already holds $SHA"; exit 0; fi
rm -rf "$DIR/src"; mkdir -p "$DIR/src"
git archive "$SHA" | tar -x -C "$DIR/src"
IMG=$XTX_IMAGE
docker run --rm --user "$(id -u):$(id -g)" -e HOME=/rh -e CARGO_HOME=/rh/cargo -e RUSTUP_HOME=/rh/rustup \
  -e PATH=/rh/cargo/bin:/usr/bin:/bin:/opt/rocm/bin -v "$PWD/rust-home:/rh" -v "$PWD/$DIR/src:/w" -w /w $IMG \
  sh -lc 'for k in kernels/*.hip; do hipcc --offload-arch=gfx1100 --genco -O3 -Ivendor -o ${k%.hip}.hsaco $k || exit 1; done; \
    if grep -q gemv_nt build.sh; then hipcc --offload-arch=gfx1100 --genco -O3 -Ivendor -DXTX_NT_WEIGHTS -o kernels/gemv_nt.hsaco kernels/gemv.hip || exit 1; fi; \
    if grep -q model_ic build.sh; then for k in model prefill; do hipcc --offload-arch=gfx1100 --genco -O3 -Ivendor -DXTX_IC_NT -o kernels/${k}_ic.hsaco kernels/$k.hip || exit 1; done; fi; \
    cargo build --release -q'
mkdir -p "$DIR/kernels"
cp "$DIR/src/target/release/xtx" "$DIR/xtx"
cp "$DIR"/src/kernels/*.hsaco "$DIR/kernels/"
echo "$SHA" > "$DIR/REV"
echo "build_rev: built $SHA into $DIR"

#!/usr/bin/env bash
# Run <cmd...> inside the ROCm dev container with the GPU, the models (/models, read-only), gguf-py (/gp) and the
# optional Python site dir (/pyenv). Settings: tools/env.sh (XTX_IMAGE, XTX_MODELS, XTX_MODEL, GGUF_PY, XTX_PYENV).
# Example: ./run.sh ./target/release/xtx serve --help
cd "$(dirname "$0")"
. tools/env.sh
GP_VOL=""; [ -d "$GGUF_PY" ] && GP_VOL="-v $GGUF_PY:/gp:ro"
exec docker run --rm --user $(id -u):$(id -g) $XTX_GPU \
  -e LD_LIBRARY_PATH=/opt/rocm/lib -e HOME=/rh -e CARGO_HOME=/rh/cargo -e RUSTUP_HOME=/rh/rustup -e PATH=/rh/cargo/bin:/usr/bin:/bin:/opt/rocm/bin \
  -e PYTHONPATH=/gp:/pyenv -e XTX_MODEL="$XTX_MODEL" -e XTX_EXTRA="${XTX_EXTRA:-}" -e XTX_CHECK="${XTX_CHECK:-}" -v $PWD/rust-home:/rh -v $PWD:/w \
  -v "$XTX_MODELS":/models:ro $GP_VOL $PYENV_VOL -w /w "$XTX_IMAGE" "$@"

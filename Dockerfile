# xtx: build + runtime image for AMD RX 7900 XTX (gfx1100).
#
#   docker build -t xtx .
#   docker run --rm --device /dev/kfd --device /dev/dri --group-add video --group-add render \
#     -p 8080:8080 -v /path/to/model.gguf:/model.gguf:ro -v xtx-state:/state xtx
#
# Only the model has to be mounted: the default command `serve` already runs the recommended configuration (README
# "Recommended configuration"). Extra flags: `docker run ... xtx serve -c 65536`; other env: LLAMA_ARG_PORT,
# LLAMA_ARG_ALIAS, XTX_ARG_DRAFT_VOCAB (0 = full head), XTX_ARG_DRAFT_VOCAB_STATE; `docker run ... xtx --help`.
# Build args: ROCM_IMAGE (ROCm dev image with hipcc, default 10.2.0), GPU_ARCH (default gfx1100).

ARG ROCM_IMAGE=rocm/dev-ubuntu-24.04:10.2.0-full

# ---- build: HIP kernels (code objects) + Rust host binary ----
FROM ${ROCM_IMAGE} AS build
ARG GPU_ARCH=gfx1100
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates curl build-essential \
    && rm -rf /var/lib/apt/lists/*
ENV RUSTUP_HOME=/opt/rustup CARGO_HOME=/opt/cargo PATH=/opt/cargo/bin:/opt/rocm/bin:$PATH
RUN curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal --default-toolchain stable
WORKDIR /src
COPY Cargo.toml Cargo.lock ./
COPY vendor vendor
COPY kernels kernels
RUN set -e; HIPCC="hipcc --offload-arch=${GPU_ARCH} --genco -O3 -Ivendor"; T="-mllvm -amdgpu-use-amdgpu-trackers"; \
    for k in kernels/*.hip; do X=""; { [ "$k" = kernels/prefill.hip ] || [ "$k" = kernels/big4.hip ]; } && X="$T"; $HIPCC $X -o "${k%.hip}.hsaco" "$k"; done; \
    $HIPCC -DXTX_NT_WEIGHTS -o kernels/gemv_nt.hsaco kernels/gemv.hip; \
    $HIPCC -DXTX_IC_NT -o kernels/model_ic.hsaco kernels/model.hip; \
    $HIPCC $T -DXTX_IC_NT -o kernels/prefill_ic.hsaco kernels/prefill.hip; \
    $HIPCC $T -DXTX_NT_WEIGHTS -o kernels/big4_nt.hsaco kernels/big4.hip
COPY src src
RUN cargo build --release --locked

# ---- runtime: HIP runtime + binary + code objects (kernels are loaded from ./kernels) ----
FROM ${ROCM_IMAGE}
RUN apt-get update && apt-get install -y --no-install-recommends curl && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY --from=build /src/target/release/xtx /app/xtx
COPY --from=build /src/kernels/*.hsaco /app/kernels/
RUN mkdir -p /state
VOLUME ["/state"]
EXPOSE 8080
HEALTHCHECK --interval=30s --timeout=5s --start-period=180s --retries=3 CMD curl -fs http://localhost:8080/health || exit 1
# Container defaults: the model is a single GGUF mounted at /model.gguf, and the adaptive 32k draft vocabulary persists
# in /state. Every other serve default in the binary is already the recommended configuration (MTP 3 drafts, ctx 131072,
# ub 2048, f16 KV, --cache-ram 1024, prompt-cache anchors, Infinity Cache policy). Override with env or flags.
ENV LLAMA_ARG_MODEL=/model.gguf \
    LLAMA_ARG_ALIAS=qwen3.6-35b-a3b \
    XTX_ARG_DRAFT_VOCAB=32768 \
    XTX_ARG_DRAFT_VOCAB_STATE=/state/draft_vocab.counts
ENV LD_LIBRARY_PATH=/opt/rocm/lib
ENTRYPOINT ["/app/xtx"]
CMD ["serve"]

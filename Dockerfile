# xtx: build + runtime image for AMD RX 7900 XTX (gfx1100).
#
#   docker build -t xtx .
#   docker run --rm --device /dev/kfd --device /dev/dri --group-add video --group-add render \
#     -p 8080:8080 -v /path/to/models:/models:ro -v xtx-state:/state xtx
#
# The default command is the recommended server configuration (README "Recommended configuration"); pass your own
# arguments to override it, e.g. `docker run ... xtx serve -m /models/<file>.gguf ...` or `docker run ... xtx --help`.
# Build args: ROCM_IMAGE (ROCm dev image with hipcc, default 7.2.1), GPU_ARCH (default gfx1100).

ARG ROCM_IMAGE=rocm/dev-ubuntu-24.04:7.2.1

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
RUN set -e; HIPCC="hipcc --offload-arch=${GPU_ARCH} --genco -O3 -Ivendor"; \
    for k in kernels/*.hip; do $HIPCC -o "${k%.hip}.hsaco" "$k"; done; \
    $HIPCC -DXTX_NT_WEIGHTS -o kernels/gemv_nt.hsaco kernels/gemv.hip; \
    $HIPCC -DXTX_IC_NT -o kernels/model_ic.hsaco kernels/model.hip; \
    $HIPCC -DXTX_IC_NT -o kernels/prefill_ic.hsaco kernels/prefill.hip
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
ENTRYPOINT ["/app/xtx"]
CMD ["serve", "-m", "/models/unsloth/Qwen3.6-35B-A3B-MTP-GGUF/Qwen3.6-35B-A3B-UD-IQ3_XXS.gguf", \
     "--host", "0.0.0.0", "--port", "8080", "-c", "131072", "-ub", "2048", "-b", "2048", "-np", "1", \
     "--spec-type", "draft-mtp", "--spec-draft-n-max", "3", "-ctk", "f16", "-ctv", "f16", "--cache-ram", "1024", \
     "--draft-vocab", "32768", "--draft-adaptive", "on", "--draft-vocab-state", "/state/draft_vocab.counts"]

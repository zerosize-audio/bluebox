# Reproducible native Linux container for formally verifying Bluebox with
# Google Anneal (Rust MIR -> Lean 4) and standalone Lean 4 proofs.
#
# Runs natively on BOTH arm64 (Apple Silicon Docker, zero Rosetta) and x86_64 Linux:
#   docker build -t bluebox-anneal -f proofs/anneal/Dockerfile .
#   docker run --rm -v "$PWD:/work" -w /work bluebox-anneal ./proofs/verify.sh
FROM ubuntu:24.04

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
    bubblewrap ca-certificates curl gcc git libc6-dev pkg-config python3 zstd tar xz-utils \
    && rm -rf /var/lib/apt/lists/*

# Pinned Rust nightly matching google/anneal (2026-05-31) with rustc-dev for anneal-rustc-capture
# and x86_64-unknown-linux-gnu stdlib for cross-capturing Profile v1 x86_64 MIR natively on arm64.
ENV RUSTUP_HOME=/usr/local/rustup \
    CARGO_HOME=/usr/local/cargo \
    PATH=/usr/local/cargo/bin:/opt/anneal/bin:/opt/lean/bin:$PATH
RUN curl -sSf https://sh.rustup.rs | sh -s -- -y --default-toolchain nightly-2026-05-31 --profile minimal \
    && rustup component add rustc-dev llvm-tools \
    && rustup target add x86_64-unknown-linux-gnu

# Download official pinned Lean 4.35.0 matching Anneal's foundation-lock.json
RUN set -eux; \
    ARCH="$(uname -m)"; \
    if [ "$ARCH" = "aarch64" ]; then \
      LEAN_PLAT="linux_aarch64"; \
      LEAN_SHA="c8f0f8a3920e839718b1343e6781fd80a3e9b1024fbcd7078eb30f54e806b028"; \
    else \
      LEAN_PLAT="linux"; \
      LEAN_SHA="7289597a44543246c9227b8cae501767e095ce17f6d448b95fc4a8dc97268f6d"; \
    fi; \
    curl -sSfL "https://github.com/leanprover/lean4/releases/download/v4.35.0/lean-4.35.0-${LEAN_PLAT}.tar.zst" -o /tmp/lean.tar.zst; \
    echo "${LEAN_SHA}  /tmp/lean.tar.zst" | sha256sum -c -; \
    mkdir -p /opt/lean; \
    tar --zstd --strip-components=1 -xf /tmp/lean.tar.zst -C /opt/lean; \
    rm -f /tmp/lean.tar.zst

# Build cargo-anneal and anneal-rustc-capture natively from pinned google/anneal commit
ARG ANNEAL_REV=36e62be82a5c69c6d74ffa86703f2fa2f891de82
RUN set -eux; \
    git init /tmp/anneal && cd /tmp/anneal; \
    git remote add origin https://github.com/google/anneal.git; \
    git fetch --depth 1 origin "$ANNEAL_REV"; \
    git checkout FETCH_HEAD; \
    mkdir -p /opt/anneal/bin; \
    RUSTFLAGS="-C link-arg=-Wl,-rpath,$(rustc --print sysroot)/lib" \
      cargo build --locked --release -p anneal-rustc-capture -p cargo-anneal --no-default-features; \
    cp target/release/anneal-rustc-capture target/release/cargo-anneal /opt/anneal/bin/; \
    rm -rf /tmp/anneal

ENV XDG_CACHE_HOME=/opt/anneal-cache \
    ANNEAL_OLEAN_CACHE_DIR=/opt/anneal-cache/olean
RUN mkdir -p "$ANNEAL_OLEAN_CACHE_DIR"

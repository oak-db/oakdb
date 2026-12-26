FROM rust:1.96-slim AS builder

# LLVM, which compiles queries. It links into the engine statically, apart
# from the shared libraries it depends on.
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        llvm-19-dev libpolly-19-dev libstdc++-14-dev \
        zlib1g-dev libzstd-dev libxml2-dev libz3-dev \
    && rm -rf /var/lib/apt/lists/*

COPY api/ /src/api/
COPY language/ /src/language/
COPY storage/ /src/storage/
WORKDIR /src/engine

COPY engine/ ./

# Cached across builds, so editing engine code doesn't recompile dependencies
RUN --mount=type=cache,target=/usr/local/cargo/registry \
    --mount=type=cache,target=/src/engine/target \
    cargo build --release && cp target/release/engine /server

# The shared libraries the engine needs that the runtime image lacks. It
# already has glibc, libgcc and libstdc++, and glibc must stay its own. They
# go under the platform's own library directory, e.g. x86_64-linux-gnu.
RUN libs=/libs/usr/lib/$(gcc -dumpmachine) \
    && mkdir -p "$libs" \
    && ldd /server | awk '/=> \// { print $3 }' \
        | grep -Ev '/lib(c|m|gcc_s|stdc\+\+)\.so' \
        | xargs -r cp -L -t "$libs"

# A folder for tables that the runtime image's user can write to.
RUN mkdir /data

FROM gcr.io/distroless/cc-debian13:nonroot

ARG VERSION
ARG REVISION
ARG CREATED

LABEL \
    org.opencontainers.image.title="oakdb-engine" \
    org.opencontainers.image.description="Database engine: SQL-like statements over an LSM-tree of SSTables on disk or S3, served over gRPC" \
    org.opencontainers.image.version="${VERSION}" \
    org.opencontainers.image.revision="${REVISION}" \
    org.opencontainers.image.created="${CREATED}" \
    org.opencontainers.image.source="https://github.com/oak-db/oakdb" \
    org.opencontainers.image.url="https://github.com/oak-db/oakdb" \
    org.opencontainers.image.documentation="https://github.com/oak-db/oakdb#readme" \
    org.opencontainers.image.authors="mlCarvalhooo" \
    org.opencontainers.image.vendor="OakDB" \
    org.opencontainers.image.licenses="MIT" \
    org.opencontainers.image.base.name="gcr.io/distroless/cc-debian13:nonroot"

COPY --from=builder /libs/ /
COPY --from=builder --chown=nonroot:nonroot /data /data
COPY --from=builder /server /usr/local/bin/server

EXPOSE 7878
ENTRYPOINT ["/usr/local/bin/server"]

# Build context must be the repo root, because server/src/prompt.rs embeds
# ../../schema/system_prompt.txt at compile time:
#   docker build -f server/Dockerfile -t codereview .

# ---- builder ----
FROM rust:1-bookworm AS builder
WORKDIR /app

# Cache dependency builds: compile against a stub main first.
COPY server/Cargo.toml server/Cargo.lock server/
RUN mkdir -p server/src \
    && echo 'fn main() {}' > server/src/main.rs \
    && cargo build --release --locked --manifest-path server/Cargo.toml \
    && rm -rf server/src

# Real sources. schema/ sits next to server/ so the include_str! path resolves.
COPY schema/ schema/
COPY server/src/ server/src/
RUN touch server/src/main.rs \
    && cargo build --release --locked --manifest-path server/Cargo.toml \
    && cp server/target/release/codereview /usr/local/bin/codereview

# ---- runtime ----
FROM debian:bookworm-slim AS runtime

# git: shallow PR checkouts for tree-sitter repo mapping.
# ca-certificates: HTTPS to GitHub and remote inference endpoints.
RUN apt-get update \
    && apt-get install -y --no-install-recommends git ca-certificates \
    && rm -rf /var/lib/apt/lists/*

RUN groupadd --system codereview \
    && useradd --system --gid codereview --create-home --home-dir /home/codereview codereview \
    && mkdir -p /var/cache/codereview \
    && chown codereview:codereview /var/cache/codereview

COPY --from=builder /usr/local/bin/codereview /usr/local/bin/codereview

USER codereview
WORKDIR /home/codereview
ENV RUST_LOG=info

EXPOSE 3000
ENTRYPOINT ["codereview"]
CMD ["serve", "--bind", "0.0.0.0:3000"]

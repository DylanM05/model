# Architecture

This repo has two halves that share one contract:

1. A Python pipeline in `training/` and `eval/` that fine-tunes Qwen3-Coder-30B-A3B with QLoRA, scores it, and exports a GGUF.
2. A Rust binary, `codereview` (crate `server/`), that maps a repository with `tree-sitter`, annotates diffs, calls the model through an OpenAI-compatible API, and posts inline comments on GitHub pull requests.

The model runs in `llama-server` from llama.cpp. The Rust server never loads weights itself.

## End-to-end flow

```mermaid
flowchart LR
    subgraph train["Training (Python, Colab or local GPU)"]
        D[Review datasets] --> P[dataset_prep.py<br/>diff_formatter.py]
        P --> T[train.py<br/>Unsloth QLoRA]
        T --> E[eval/evaluate.py]
        T --> G[GGUF export<br/>q4_k_m]
    end

    subgraph shared["schema/"]
        SP[system_prompt.txt]
        SC[review_output.schema.json]
    end

    SP -.-> P
    SP -.-> E
    SC -.-> E

    G -->|./models/*.gguf| L[llama-server<br/>:8080 /v1/chat/completions]

    subgraph rust["codereview serve (Rust, :3000)"]
        H[POST /v1/webhooks/github<br/>HMAC-SHA256 check]
        R[POST /v1/review]
        C[Shallow checkout<br/>CODEREVIEW_REPO_CACHE_DIR]
        M[tree-sitter repo mapper]
        A[Diff annotator<br/>L&lt;num&gt; numbering]
        PR[Prompt builder]
        V[Schema parse +<br/>grounding filter]
    end

    SP -.->|include_str! at compile time| PR

    GH[GitHub repo] -->|pull_request event| H
    H --> C --> M
    H --> A
    R --> A
    M --> PR
    A --> PR
    PR --> L
    L --> V
    V -->|inline review comments| GH
    V -->|JSON response| R
```

### Request path for a pull request

1. GitHub sends a `pull_request` webhook to `POST /v1/webhooks/github`.
2. If `GITHUB_WEBHOOK_SECRET` is set, the server checks `X-Hub-Signature-256` (`sha256=<hex>`) against the raw body in constant time and rejects mismatches.
3. The server fetches the PR head with `git fetch --depth=1` into a cached checkout under `CODEREVIEW_REPO_CACHE_DIR`.
4. The `tree-sitter` mapper indexes that checkout (Rust, Python, Go, JavaScript, TypeScript) and produces a compact architecture summary plus repository rules.
5. The diff annotator rewrites the unified diff with `L<num> |` prefixes and records which new-file lines are valid anchors.
6. The prompt builder combines the system prompt, the annotated diff, and the repo context, then calls `CODEREVIEW_BASE_URL` (`/chat/completions`) with model `CODEREVIEW_MODEL`.
7. The response is stripped of any `<think>` blocks and code fences, parsed against the output schema, and filtered so only findings on valid `(file, line)` anchors survive.
8. Surviving findings are posted as a PR review with inline comments using `GITHUB_TOKEN`.

`POST /v1/review` runs steps 5 to 7 on a diff you send directly and returns the JSON. `codereview review` does the same from the CLI against local git changes. `GET /health` is a liveness check.

## Keeping training and serving identical

The fine-tuned model only behaves as evaluated if serving shows it the same input format it saw during training. Three things must stay byte-for-byte aligned.

### System prompt

`schema/system_prompt.txt` is the single source.

- Python reads it at runtime through `codereview_ml.paths.load_system_prompt()`, used by `dataset_prep.py`, `eval/evaluate.py`, and `eval/eval_unsloth.py`.
- Rust embeds it at compile time in `server/src/prompt.rs`:

  ```rust
  pub const DEFAULT_SYSTEM_PROMPT: &str = include_str!("../../schema/system_prompt.txt");
  ```

Because of `include_str!`, editing the prompt requires rebuilding the binary. It is also why the Docker build context is the repo root and not `server/`.

### Output schema

`schema/review_output.schema.json` defines `{summary, findings[]}`. Each finding has `file`, `line`, `severity` (`critical|high|medium|low`), `category` (`bug|security|performance|correctness|maintainability`), `title`, `comment`, and an optional `suggestion`. `additionalProperties` is `false` at both levels.

- Python validates eval outputs against the JSON file in `codereview_ml/schema.py`.
- Rust mirrors it with serde types in `server/src/schema.rs` (`deny_unknown_fields`, `Severity` and `Category` enums). There is no code generation, so a schema change means editing both sides and the prompt's example shape.

### Diff line numbering

Both annotators emit the same format:

```
=== File: src/lib.rs ===
@@ -10,6 +10,7 @@
L10    |  fn load() {
       | -    let x = read();
L11    | +    let x = read()?;
L12    |      x
```

- Added and context lines get `L<new_line>` left-padded to width 5, then ` | `, then the raw diff line.
- Removed lines and `\ No newline at end of file` get seven spaces and ` | `, since they have no new-file line.
- Both sides record added and context lines as valid anchors. Findings pointing anywhere else are dropped as ungrounded.

Implementations: `training/src/codereview_ml/diff_formatter.py` (`f"L{new_line:<5} | {raw_line}"`) and `server/src/diff.rs` (`format!("L{ln:<5} | {raw_line}")`). Change both together, then re-run the Python tests in `training/tests/` and `cargo test` in `server/`.

## Running the stack

Requirements: Docker with the NVIDIA Container Toolkit, and a GPU with about 24 GB of VRAM for the q4_k_m 30B-A3B GGUF at a 32k context.

```bash
cp .env.example .env               # set MODEL_FILE, GITHUB_TOKEN, GITHUB_WEBHOOK_SECRET
mkdir -p models
cp outputs/qwen3-coder-30b-a3b-codereview/gguf/*.gguf models/
docker compose up -d --build
curl http://localhost:3000/health
```

`codereview` waits until `llama-server` reports healthy. The first start can take several minutes while the model loads. If it runs out of VRAM, lower `LLAMA_CTX_SIZE` first, then `LLAMA_GPU_LAYERS`.

To run without Docker, start `llama-server` yourself and run:

```bash
cargo run --release --manifest-path server/Cargo.toml -- serve --bind 0.0.0.0:3000
```

with `CODEREVIEW_BASE_URL` pointing at it.

### Environment variables

| Variable | Default | Purpose |
| --- | --- | --- |
| `CODEREVIEW_BASE_URL` | `http://127.0.0.1:8080/v1` | OpenAI-compatible inference endpoint. Compose sets `http://llama-server:8080/v1`. |
| `CODEREVIEW_MODEL` | `qwen3-coder-30b-a3b` | Model name sent in requests. Compose also passes it to `llama-server --alias`. |
| `CODEREVIEW_API_KEY` | unset | Bearer token, for endpoints that need one. |
| `GITHUB_TOKEN` | unset | Required to fetch PRs and post reviews. |
| `GITHUB_WEBHOOK_SECRET` | unset | Enables signature checks on the webhook route. |
| `CODEREVIEW_REPO_CACHE_DIR` | unset | Where shallow checkouts live. Compose uses the `repo-cache` volume at `/var/cache/codereview`. |
| `RUST_LOG` | `info` | Log filter. |

## Connecting a GitHub repository

1. Create a token for the bot account. A fine-grained token needs **Pull requests: Read and write** and **Contents: Read** on the target repositories. Put it in `GITHUB_TOKEN`.
2. Generate a secret (`openssl rand -hex 32`) and put it in `GITHUB_WEBHOOK_SECRET`. Restart the stack.
3. In the repository, open **Settings > Webhooks > Add webhook** and set:
   - **Payload URL**: `https://<your-host>/v1/webhooks/github`
   - **Content type**: `application/json`. The server parses the body as JSON and signs over the raw bytes, so the form-encoded option will not work.
   - **Secret**: the same value as `GITHUB_WEBHOOK_SECRET`.
   - **Events**: "Let me select individual events", then check only **Pull requests**.
4. Save. GitHub sends a `ping` delivery right away. Check **Recent Deliveries** for the response, then open or push to a PR to trigger a real review.

Always set the secret when the endpoint is reachable from the internet. Without it, anyone who finds the URL can make the server clone repositories and spend GPU time.

### Exposing a homelab server

GitHub must reach the webhook over public HTTPS. If the server is on a home network, use a tunnel instead of opening router ports.

**Tailscale Funnel**

```bash
tailscale funnel --bg 3000
```

The URL is `https://<machine>.<tailnet>.ts.net/v1/webhooks/github`. Funnel only serves on ports 443, 8443, and 10000, and must be enabled for the tailnet in the admin console.

**Cloudflare Tunnel**

```bash
cloudflared tunnel create codereview
cloudflared tunnel route dns codereview review.example.com
cloudflared tunnel run --url http://localhost:3000 codereview
```

The URL is `https://review.example.com/v1/webhooks/github`. If you put Cloudflare Access in front of the hostname, add a bypass rule for `/v1/webhooks/github`, since GitHub cannot complete an Access login.

With either tunnel, expose only the codereview port. Keep `llama-server` (8080) on the private network. In the compose file it is not published to the host at all.

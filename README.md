<img src="assets/icon.svg" width="64" height="64" alt="">

# ai-model

Local code review model training pipeline, evaluation suite, and future Rust serving layer.

Primary target model: **`Qwen/Qwen3-Coder-30B-A3B-Instruct`** (30.5B total, 3.3B active MoE, 256K context) for multi-file PR review with repository architecture rules and surrounding code context. A smaller **`Qwen/Qwen3-8B`** fallback config is also included for free Colab T4 runs and 8 GB GPUs.

## Repository layout

- `schema/` Shared JSON schema (`review_output.schema.json`) and system prompt (`system_prompt.txt`) used across training, evals, and the future Rust server.
- `training/` Python package (`codereview-ml`) for line-numbered diff formatting, repo-context prompts, dataset filtering, Unsloth QLoRA training, and GGUF export.
  - `training/configs/qwen3_coder_30b_a3b.yaml` Primary config. Trains on paid Colab L4 (22 GB) or A100 (40 GB).
  - `training/configs/qwen3_8b.yaml` Fallback config. Trains on free Colab T4 (15 GB).
  - `training/notebooks/colab_train.ipynb` End-to-end Colab notebook: Qodo PR benchmark prep, baseline eval, SFT dataset prep, QLoRA training, post-training eval, and GGUF export to Google Drive.
- `eval/`
  - `eval/sample_cases.jsonl` Curated starter cases covering security bugs, async/ownership bugs, architecture boundary rules, and clean diffs.
  - `eval/prepare_qodo_bench.py` Downloads real multi-file PRs and extracted repository rules from `Qodo/PR-Review-Bench` across multiple repositories.
  - `eval/evaluate.py` Scores any OpenAI-compatible server (`llama-server`, Ollama, vLLM).
  - `eval/eval_unsloth.py` Scores a base model or saved LoRA adapter directly on a Colab GPU without starting an HTTP server.
- `server/` Rust CLI and Axum HTTP server (`codereview`):
  - `tree-sitter` codebase architecture mapper across Rust, Python, TypeScript, JavaScript, and Go.
  - Line-numbered diff annotator matching `diff_formatter.py` byte-for-byte.
  - Cross-file symbol definition snippets and caller lookup injected into `Repository context:`.
  - Automatic loading of `.codereview-rules.md` / `CODEREVIEW.md`.
  - GitHub PR CLI (`codereview pr`), HMAC-verified webhook handler (`POST /v1/webhooks/github`), and inline PR review poster with clickable suggestion blocks.
  - Async OpenAI-compatible client for `llama-server`, Ollama, or vLLM.
- `docker-compose.yml`, `server/Dockerfile`, `.env.example`, and `docs/architecture.md`: self-hosted homelab deployment pairing `llama-server` with `codereview`.

## Rust codebase mapper and reviewer (`server/`)

```powershell
cd server
cargo test
cargo run -- map ..
cargo run -- review --repo .. --staged --dry-run
cargo run -- pr --pr-url https://github.com/owner/repo/pull/42 --dry-run
cargo run -- serve --bind 127.0.0.1:3000 --base-url http://127.0.0.1:8080/v1 --model qwen3-coder-30b-a3b
```

See `docs/architecture.md` for homelab Docker Compose deployment and GitHub webhook setup.

## Local setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e "./training[dev,data]"
pytest training/tests
```

## Build the real-PR eval benchmark locally

```powershell
python eval/prepare_qodo_bench.py --limit 20 --output data/eval/qodo_pr_bench.jsonl
python eval/evaluate.py --cases data/eval/qodo_pr_bench.jsonl --dry-run
```

## Score a local OpenAI-compatible server

```powershell
python eval/evaluate.py --base-url http://127.0.0.1:8080/v1 --model qwen3-coder-30b-a3b --cases eval/sample_cases.jsonl --report-out outputs/baseline_sample.json
python eval/evaluate.py --base-url http://127.0.0.1:8080/v1 --model qwen3-coder-30b-a3b --cases data/eval/qodo_pr_bench.jsonl --report-out outputs/baseline_qodo.json
```

## Fine-tune and evaluate in Google Colab

1. Push this repo to GitHub (or upload it to Colab).
2. Open `training/notebooks/colab_train.ipynb` in Google Colab and choose an **L4** or **A100** runtime.
3. Run the cells in order: baseline eval on untuned `Qwen3-Coder-30B-A3B-Instruct`, dataset prep, 20-step smoke test, full training, post-training eval, and copy `.gguf` + eval reports to Google Drive.

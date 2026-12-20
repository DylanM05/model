"""Repository path helpers shared across scripts."""

from pathlib import Path


def repo_root() -> Path:
    """Return the workspace root containing schema/, training/, and eval/."""
    # training/src/codereview_ml/paths.py -> parents[3] is repo root
    return Path(__file__).resolve().parents[3]


def schema_dir() -> Path:
    return repo_root() / "schema"


def load_system_prompt() -> str:
    return (schema_dir() / "system_prompt.txt").read_text(encoding="utf-8").strip()

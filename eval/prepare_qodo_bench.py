"""Fetch and normalize real multi-file PRs from Qodo/PR-Review-Bench for eval/evaluate.py.

Pulls both `git_code_review_bench_100_w_open_prs.jsonl` and `rules_for_repo.jsonl`,
fetches each PR's unified `.diff` from GitHub, strips lockfile/binary hunks, and writes
a local eval JSONL ready for baseline vs fine-tuned comparisons.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

import httpx
from huggingface_hub import hf_hub_download

_SKIPPED_DIFF_SUFFIXES = (
    ".lock",
    "package-lock.json",
    "yarn.lock",
    "pnpm-lock.yaml",
    ".min.js",
    ".min.css",
    ".map",
    ".snap",
)

_DIFF_SPLIT_RE = re.compile(r"(?=^diff --git )", re.MULTILINE)
_DIFF_HEADER_RE = re.compile(r"^diff --git a/.+ b/(.+)$")


def strip_noisy_files_from_diff(raw_diff: str) -> str:
    """Drop lockfile and minified sections from a multi-file git diff."""
    sections = _DIFF_SPLIT_RE.split(raw_diff)
    kept: list[str] = []
    for section in sections:
        if not section.strip():
            continue
        first_line = section.splitlines()[0]
        match = _DIFF_HEADER_RE.match(first_line)
        if match:
            file_path = match.group(1).strip().lower()
            if file_path.endswith(_SKIPPED_DIFF_SUFFIXES):
                continue
        kept.append(section)
    return "".join(kept)


def load_repo_rules(rules_path: Path) -> dict[str, list[str]]:
    """Map repo name -> list of concise architecture/best-practice rules."""
    rules_by_repo: dict[str, list[str]] = {}
    for line in rules_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        repo = str(row.get("repo", "")).strip()
        extracted = row.get("extracted_rules") or []
        formatted: list[str] = []
        for rule in extracted:
            title = str(rule.get("title", "")).strip()
            objective = str(rule.get("objective", "")).strip()
            failure = str(rule.get("failure_criteria", "")).strip()
            parts = [p for p in (title, objective, f"Violation: {failure}" if failure else "") if p]
            if parts:
                formatted.append(" | ".join(parts))
        if repo:
            rules_by_repo[repo] = formatted
    return rules_by_repo


def normalize_qodo_row(
    row: dict[str, Any],
    *,
    raw_diff: str,
    repo_rules: list[str],
    max_diff_chars: int,
) -> dict[str, Any] | None:
    cleaned_diff = strip_noisy_files_from_diff(raw_diff).strip()
    if not cleaned_diff or len(cleaned_diff) > max_diff_chars:
        return None

    pr_url = str(row["pr_url_to_review"]).strip()
    repo = str(row["repo"]).strip()
    pr_num = pr_url.rstrip("/").split("/")[-1]
    case_id = f"qodo-{repo.lower()}-pr{pr_num}"

    expected_issues: list[dict[str, Any]] = []
    for issue in row.get("issues") or []:
        expected_issues.append(
            {
                "file": str(issue.get("file_path", "")).strip(),
                "start_line": int(issue.get("start_line") or 1),
                "end_line": int(issue.get("end_line") or issue.get("start_line") or 1),
                "title": str(issue.get("title", "")).strip(),
                "rule_name": issue.get("rule_name"),
            }
        )

    return {
        "id": case_id,
        "repo": repo,
        "pr_url": pr_url,
        "pr_title": f"{repo} PR #{pr_num}",
        "expect_findings": len(expected_issues) > 0,
        "expected_issues": expected_issues,
        "repo_rules": repo_rules,
        "diff": cleaned_diff,
    }


def _interleave_by_repo(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Round-robin rows across repositories so small eval limits span diverse languages."""
    buckets: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        repo = str(row.get("repo", "unknown")).strip()
        buckets.setdefault(repo, []).append(row)

    ordered: list[dict[str, Any]] = []
    repo_names = sorted(buckets.keys())
    idx = 0
    while True:
        added_any = False
        for repo in repo_names:
            items = buckets[repo]
            if idx < len(items):
                ordered.append(items[idx])
                added_any = True
        if not added_any:
            break
        idx += 1
    return ordered


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Build local eval JSONL from Qodo/PR-Review-Bench.")
    parser.add_argument("--output", type=Path, default=Path("data/eval/qodo_pr_bench.jsonl"))
    parser.add_argument("--limit", type=int, default=20, help="Maximum number of PRs to save.")
    parser.add_argument(
        "--max-diff-chars",
        type=int,
        default=60000,
        help="Skip PRs whose cleaned diff exceeds this character count.",
    )
    parser.add_argument("--timeout", type=float, default=30.0)
    args = parser.parse_args(argv)

    pr_file = Path(
        hf_hub_download(
            "Qodo/PR-Review-Bench",
            "git_code_review_bench_100_w_open_prs.jsonl",
            repo_type="dataset",
        )
    )
    rules_file = Path(
        hf_hub_download(
            "Qodo/PR-Review-Bench",
            "rules_for_repo.jsonl",
            repo_type="dataset",
        )
    )

    rules_by_repo = load_repo_rules(rules_file)
    all_rows = [
        json.loads(line)
        for line in pr_file.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    interleaved_rows = _interleave_by_repo(all_rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)

    saved = 0
    skipped = 0
    with httpx.Client(timeout=args.timeout, follow_redirects=True) as client:
        with args.output.open("w", encoding="utf-8") as out_fh:
            for row in interleaved_rows:
                if saved >= args.limit:
                    break
                pr_url = str(row["pr_url_to_review"]).strip()
                diff_url = pr_url.rstrip("/") + ".diff"
                try:
                    resp = client.get(diff_url)
                    resp.raise_for_status()
                except Exception as exc:
                    skipped += 1
                    print(f"[skip] {pr_url}: {exc}")
                    continue

                case = normalize_qodo_row(
                    row,
                    raw_diff=resp.text,
                    repo_rules=rules_by_repo.get(str(row["repo"]).strip(), []),
                    max_diff_chars=args.max_diff_chars,
                )
                if case is None:
                    skipped += 1
                    print(f"[skip] {pr_url}: diff empty or exceeded {args.max_diff_chars} chars")
                    continue

                out_fh.write(json.dumps(case, ensure_ascii=False) + "\n")
                saved += 1
                print(
                    f"[ok] {case['id']} issues={len(case['expected_issues'])} "
                    f"rules={len(case['repo_rules'])} diff_chars={len(case['diff'])}"
                )

    print(json.dumps({"saved": saved, "skipped": skipped, "output": str(args.output)}, indent=2))


if __name__ == "__main__":
    main()

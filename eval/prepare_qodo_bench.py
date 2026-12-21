"""Fetch and normalize real multi-file PRs from Qodo/PR-Review-Bench for eval/evaluate.py.

Pulls both `git_code_review_bench_100_w_open_prs.jsonl` and `rules_for_repo.jsonl`,
fetches each PR's unified `.diff` from GitHub, strips lockfile/binary hunks, and writes
a local eval JSONL ready for baseline vs fine-tuned comparisons.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

import httpx
from huggingface_hub import hf_hub_download

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training" / "src"))
from codereview_ml.diff_formatter import extract_diff_line_map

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
    cleaned_diff = strip_noisy_files_from_diff(raw_diff).strip("\r\n")
    if not cleaned_diff.strip() or len(cleaned_diff) > max_diff_chars:
        return None

    pr_url = str(row["pr_url_to_review"]).strip()
    repo = str(row["repo"]).strip()
    pr_num = pr_url.rstrip("/").split("/")[-1]
    case_id = f"qodo-{repo.lower()}-pr{pr_num}"

    valid = extract_diff_line_map(cleaned_diff)
    expected_issues: list[dict[str, Any]] = []
    for issue in row.get("issues") or []:
        path = (issue.get("file_path") or "").strip() or None
        start = issue.get("start_line")
        end = issue.get("end_line")
        expected_issues.append(
            {
                "file": path,
                "start_line": start if type(start) is int else None,
                "end_line": end if type(end) is int else None,
                "anchored": bool(path and type(start) is int and start > 0 and start in valid.get(path, ())),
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
        "total_issues": len(expected_issues),
        "reachable_issues": sum(issue["anchored"] for issue in expected_issues),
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


def split_repos_disjoint(rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[str], list[str]]:
    """Partition rows into repo-family-disjoint dev and release lists."""
    repos = sorted({str(row.get("repo", "unknown")).strip() for row in rows})
    dev_repos = [repo for idx, repo in enumerate(repos) if idx % 2 == 0]
    release_repos = [repo for idx, repo in enumerate(repos) if idx % 2 == 1]
    dev_set = set(dev_repos)
    dev_rows = _interleave_by_repo([r for r in rows if str(r.get("repo", "unknown")).strip() in dev_set])
    release_rows = _interleave_by_repo([r for r in rows if str(r.get("repo", "unknown")).strip() not in dev_set])
    return dev_rows, release_rows, dev_repos, release_repos


def _fetch_and_write_split(
    rows: list[dict[str, Any]],
    *,
    output_path: Path,
    limit: int,
    rules_by_repo: dict[str, list[str]],
    max_diff_chars: int,
    client: httpx.Client,
) -> dict[str, Any]:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    saved = 0
    skipped = 0
    saved_ids: list[str] = []
    saved_repos: set[str] = set()
    with output_path.open("w", encoding="utf-8") as out_fh:
        for row in rows:
            if saved >= limit:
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
                max_diff_chars=max_diff_chars,
            )
            if case is None:
                skipped += 1
                print(f"[skip] {pr_url}: diff empty or exceeded {max_diff_chars} chars")
                continue

            out_fh.write(json.dumps(case, ensure_ascii=False) + "\n")
            saved += 1
            saved_ids.append(case["id"])
            saved_repos.add(case["repo"])
            print(
                f"[ok] {case['id']} issues={case['reachable_issues']}/{case['total_issues']} "
                f"rules={len(case['repo_rules'])} diff_chars={len(case['diff'])}"
            )
    return {
        "saved": saved,
        "skipped": skipped,
        "repos": sorted(saved_repos),
        "case_ids": saved_ids,
        "output": str(output_path),
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Build local eval JSONL from Qodo/PR-Review-Bench.")
    parser.add_argument("--output", type=Path, default=Path("data/eval/qodo_pr_bench.jsonl"))
    parser.add_argument("--limit", type=int, default=20, help="Maximum number of PRs to save.")
    parser.add_argument(
        "--split-dir",
        type=Path,
        default=None,
        help="When set, write repo-disjoint qodo_dev.jsonl, qodo_release.jsonl, and manifest here.",
    )
    parser.add_argument("--dev-limit", type=int, default=15)
    parser.add_argument("--release-limit", type=int, default=15)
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

    with httpx.Client(timeout=args.timeout, follow_redirects=True) as client:
        if args.split_dir is not None:
            dev_rows, release_rows, dev_repos, release_repos = split_repos_disjoint(all_rows)
            dev_info = _fetch_and_write_split(
                dev_rows,
                output_path=args.split_dir / "qodo_dev.jsonl",
                limit=args.dev_limit,
                rules_by_repo=rules_by_repo,
                max_diff_chars=args.max_diff_chars,
                client=client,
            )
            release_info = _fetch_and_write_split(
                release_rows,
                output_path=args.split_dir / "qodo_release.jsonl",
                limit=args.release_limit,
                rules_by_repo=rules_by_repo,
                max_diff_chars=args.max_diff_chars,
                client=client,
            )
            manifest = {
                "dev_repo_pool": dev_repos,
                "release_repo_pool": release_repos,
                "overlap_repos": sorted(set(dev_repos) & set(release_repos)),
                "dev": dev_info,
                "release": release_info,
            }
            manifest_path = args.split_dir / "qodo_split_manifest.json"
            manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
            print(json.dumps(manifest, indent=2))
            return

        interleaved_rows = _interleave_by_repo(all_rows)
        info = _fetch_and_write_split(
            interleaved_rows,
            output_path=args.output,
            limit=args.limit,
            rules_by_repo=rules_by_repo,
            max_diff_chars=args.max_diff_chars,
            client=client,
        )
        print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()

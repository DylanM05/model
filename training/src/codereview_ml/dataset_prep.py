"""Build clean SFT chat JSONL splits from Hugging Face or local code review datasets.

Default source: `ronantakizawa/github-codereview`
- Resolves exact new-file line numbers from `before_code` + `diff_context` (since the dataset's
  `comment_line` is a 1-based offset into `before_code`, while GitHub's `diff_context` ends
  on the commented line).
- Filters out noisy comments, low quality scores, and style/nitpick chatter.
- Keeps a controlled ratio of negative (clean) diffs so the model learns when to return [].
- Splits deterministically by `repo_name` hash so no repository leaks across train/val/test.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path
from typing import Any, Iterable

from .diff_formatter import AnnotatedDiff, annotate_unified_diff, build_review_user_prompt
from .paths import load_system_prompt
from .schema import Category, CodeReviewOutput, Finding, Severity

_LOW_SIGNAL_PATTERNS = (
    re.compile(r"^\s*(lgtm|looks good|nice|thanks|thank you|\+1|nit:?)\b", re.IGNORECASE),
    re.compile(r"^\s*https?://\S+\s*$"),
)

_SKIPPED_PATH_SUFFIXES = (
    ".lock",
    ".min.js",
    ".min.css",
    ".svg",
    ".png",
    ".jpg",
    ".jpeg",
    ".gif",
    ".pdf",
    ".map",
)

_COMMENT_TYPE_MAP: dict[str, tuple[Category, Severity]] = {
    "security": ("security", "high"),
    "bug": ("bug", "high"),
    "performance": ("performance", "medium"),
    "refactor": ("maintainability", "low"),
    "suggestion": ("correctness", "medium"),
    "question": ("correctness", "low"),
}

_EXCLUDED_COMMENT_TYPES = {"nitpick", "style", "praise", "other"}


def _bucket_for_repo(repo_name: str) -> float:
    digest = hashlib.sha256(repo_name.encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big") / 0xFFFFFFFF


def _split_name(repo_name: str, val_ratio: float, test_ratio: float) -> str:
    bucket = _bucket_for_repo(repo_name or "unknown")
    if bucket < test_ratio:
        return "test"
    if bucket < test_ratio + val_ratio:
        return "val"
    return "train"


def _is_noisy_comment(comment: str) -> bool:
    text = comment.strip()
    if len(text) < 25 or len(text) > 1400:
        return True
    return any(pattern.search(text) for pattern in _LOW_SIGNAL_PATTERNS)


def _derive_title(comment: str, category: Category) -> str:
    first_line = comment.strip().splitlines()[0].strip()
    first_sentence = re.split(r"(?<=[.!?])\s+", first_line, maxsplit=1)[0]
    cleaned = first_sentence.strip(" .:-*`")
    if not cleaned:
        return f"Potential {category} issue"
    if len(cleaned) <= 90:
        return cleaned
    return cleaned[:87].rstrip() + "..."


def resolve_target_line(
    row: dict[str, Any],
    annotated: AnnotatedDiff,
    file_path: str,
) -> int | None:
    """Resolve the exact new-file line number in the annotated diff for a dataset row."""
    valid_lines = annotated.valid_lines.get(file_path, set())
    entries = annotated.line_entries.get(file_path, [])
    if not valid_lines or not entries:
        return None

    raw_line = row.get("comment_line")
    before_code = row.get("before_code") or ""

    # 1. If `before_code` is provided and `comment_line` indexes into it, match that code line
    # from the bottom of the diff hunk upward (GitHub diff_hunks end on the commented line).
    if before_code and isinstance(raw_line, int) and raw_line >= 1:
        before_lines = before_code.splitlines()
        if raw_line <= len(before_lines):
            target_text = before_lines[raw_line - 1].strip()
            if target_text:
                for line_num, code_text in reversed(entries):
                    if code_text.strip() == target_text:
                        return line_num

    # 2. Direct absolute file line match (for datasets that store absolute file line numbers).
    if isinstance(raw_line, int) and raw_line in valid_lines:
        return raw_line
    if isinstance(raw_line, int) and raw_line > 0 and not before_code:
        nearest = min(valid_lines, key=lambda ln: abs(ln - raw_line))
        if abs(nearest - raw_line) <= 2:
            return nearest

    # 3. GitHub diff_hunk fallback: when before_code was present and the hunk terminates on a
    # right-side line, anchor to the last line of the hunk.
    if before_code:
        return entries[-1][0]
    return None


def _build_surrounding_context(row: dict[str, Any], max_context_chars: int = 2500) -> str | None:
    before_code = (row.get("before_code") or "").strip()
    if not before_code or len(before_code) > max_context_chars:
        return None
    file_path = (row.get("file_path") or "").strip()
    return f"Surrounding code in `{file_path}` before review fix:\n```\n{before_code}\n```"


def convert_row_to_chat_example(
    row: dict[str, Any],
    *,
    system_prompt: str,
    min_quality_score: float = 0.55,
    max_diff_chars: int = 8000,
    include_surrounding_context: bool = True,
    allowed_languages: set[str] | None = None,
) -> dict[str, Any] | None:
    """Convert one dataset row into an SFT chat message record, or return None to drop it."""
    file_path = (row.get("file_path") or "").strip()
    diff_context = (row.get("diff_context") or "").strip()
    if not file_path or not diff_context:
        return None
    if file_path.lower().endswith(_SKIPPED_PATH_SUFFIXES):
        return None
    if len(diff_context) > max_diff_chars:
        return None

    language = (row.get("language") or "").strip()
    if allowed_languages and language.lower() not in allowed_languages:
        return None

    annotated = annotate_unified_diff(diff_context, default_file_path=file_path)
    if not annotated.valid_lines.get(file_path):
        return None

    is_negative = bool(row.get("is_negative", False))
    pr_title = (row.get("pr_title") or "").strip() or None
    repo_name = (row.get("repo_name") or "unknown").strip()

    if is_negative:
        output = CodeReviewOutput(
            summary="No actionable bugs or correctness issues found in this diff.",
            findings=[],
        )
    else:
        quality_score = float(row.get("quality_score", 1.0) or 0.0)
        if quality_score < min_quality_score:
            return None

        raw_type = (row.get("comment_type") or "suggestion").strip().lower()
        if raw_type in _EXCLUDED_COMMENT_TYPES:
            return None
        category, severity = _COMMENT_TYPE_MAP.get(raw_type, ("correctness", "medium"))

        comment = (row.get("reviewer_comment") or "").strip()
        if _is_noisy_comment(comment):
            return None

        target_line = resolve_target_line(row, annotated, file_path)
        if target_line is None:
            return None

        finding = Finding(
            file=file_path,
            line=target_line,
            severity=severity,
            category=category,
            title=_derive_title(comment, category),
            comment=comment,
            suggestion=None,
        )
        output = CodeReviewOutput(
            summary=f"Found 1 {category} issue in {file_path}.",
            findings=[finding],
        )

    repo_context = _build_surrounding_context(row) if include_surrounding_context else None
    user_prompt = build_review_user_prompt(
        diff_context,
        default_file_path=file_path,
        pr_title=pr_title,
        language=language or None,
        repo_context=repo_context,
    )

    return {
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
            {"role": "assistant", "content": output.model_dump_json()},
        ],
        "meta": {
            "repo_name": repo_name,
            "file_path": file_path,
            "language": language,
            "is_negative": is_negative,
        },
    }


def prepare_dataset_splits(
    rows: Iterable[dict[str, Any]],
    *,
    output_dir: Path,
    max_positives: int = 20000,
    negative_ratio: float = 0.25,
    min_quality_score: float = 0.55,
    max_diff_chars: int = 8000,
    max_per_repo: int = 100,
    include_surrounding_context: bool = True,
    allowed_languages: set[str] | None = None,
    val_ratio: float = 0.05,
    test_ratio: float = 0.05,
) -> dict[str, int]:
    """Filter, format, balance positives/negatives, and write train/val/test JSONL splits."""
    output_dir.mkdir(parents=True, exist_ok=True)
    system_prompt = load_system_prompt()
    max_negatives = int(max_positives * (negative_ratio / max(1e-6, 1.0 - negative_ratio)))

    positives = 0
    negatives = 0
    per_repo_counts: dict[str, int] = {}
    counts = {"train": 0, "val": 0, "test": 0, "dropped": 0, "skipped_repo_cap": 0}

    files = {
        split: (output_dir / f"{split}.jsonl").open("w", encoding="utf-8")
        for split in ("train", "val", "test")
    }
    try:
        for row in rows:
            is_neg = bool(row.get("is_negative", False))
            if is_neg and negatives >= max_negatives:
                if positives >= max_positives:
                    break
                continue
            if not is_neg and positives >= max_positives:
                if negatives >= max_negatives:
                    break
                continue

            repo_name = (row.get("repo_name") or "unknown").strip()
            if max_per_repo > 0 and per_repo_counts.get(repo_name, 0) >= max_per_repo:
                counts["skipped_repo_cap"] += 1
                continue

            example = convert_row_to_chat_example(
                row,
                system_prompt=system_prompt,
                min_quality_score=min_quality_score,
                max_diff_chars=max_diff_chars,
                include_surrounding_context=include_surrounding_context,
                allowed_languages=allowed_languages,
            )
            if example is None:
                counts["dropped"] += 1
                continue

            if is_neg:
                negatives += 1
            else:
                positives += 1

            per_repo_counts[repo_name] = per_repo_counts.get(repo_name, 0) + 1
            split = _split_name(example["meta"]["repo_name"], val_ratio, test_ratio)
            files[split].write(json.dumps(example, ensure_ascii=False) + "\n")
            counts[split] += 1
    finally:
        for fh in files.values():
            fh.close()

    counts["positives"] = positives
    counts["negatives"] = negatives
    counts["unique_repos"] = len(per_repo_counts)
    return counts


def _iter_source_rows(dataset_name: str, split: str, streaming: bool) -> Iterable[dict[str, Any]]:
    from datasets import load_dataset

    return load_dataset(dataset_name, split=split, streaming=streaming)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Prepare code review SFT JSONL splits.")
    parser.add_argument("--dataset", default="ronantakizawa/github-codereview")
    parser.add_argument("--split", default="train")
    parser.add_argument("--input-jsonl", type=Path, default=None, help="Optional local JSONL source.")
    parser.add_argument("--output-dir", type=Path, default=Path("data/prepared"))
    parser.add_argument("--max-positives", type=int, default=20000)
    parser.add_argument("--negative-ratio", type=float, default=0.25)
    parser.add_argument("--min-quality-score", type=float, default=0.55)
    parser.add_argument("--max-diff-chars", type=int, default=8000)
    parser.add_argument(
        "--max-per-repo",
        type=int,
        default=100,
        help="Cap examples per repository so splits stay diverse across repos. 0 disables.",
    )
    parser.add_argument(
        "--no-context",
        action="store_true",
        help="Omit surrounding before_code context from the prompt.",
    )
    parser.add_argument(
        "--languages",
        default="",
        help="Comma-separated language filter, e.g. python,typescript,rust,go. Empty keeps all.",
    )
    parser.add_argument("--no-streaming", action="store_true")
    args = parser.parse_args(argv)

    allowed_languages = {
        lang.strip().lower() for lang in args.languages.split(",") if lang.strip()
    } or None

    if args.input_jsonl is not None:
        with args.input_jsonl.open("r", encoding="utf-8") as fh:
            rows: Iterable[dict[str, Any]] = [json.loads(line) for line in fh if line.strip()]
    else:
        rows = _iter_source_rows(args.dataset, args.split, streaming=not args.no_streaming)

    stats = prepare_dataset_splits(
        rows,
        output_dir=args.output_dir,
        max_positives=args.max_positives,
        negative_ratio=args.negative_ratio,
        min_quality_score=args.min_quality_score,
        max_diff_chars=args.max_diff_chars,
        max_per_repo=args.max_per_repo,
        include_surrounding_context=not args.no_context,
        allowed_languages=allowed_languages,
    )
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()

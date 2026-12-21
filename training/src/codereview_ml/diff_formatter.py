"""Annotate unified git diffs with explicit new-file line numbers and repo context.

Why: LLMs frequently miscount line offsets from unified diff headers (`@@ -a,b +c,d @@`).
Prefixing every context and added line with `L<num> |` grounds review comments to exact
new-file line numbers and will be mirrored in the Rust serving layer.
"""

from __future__ import annotations

import ast
import re
from collections.abc import Iterator
from dataclasses import dataclass, field

_HUNK_HEADER_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")
_DIFF_GIT_RE = re.compile(r'^diff --git .+? ("?b/.+)$')


@dataclass(frozen=True)
class AnnotatedDiff:
    text: str
    valid_lines: dict[str, set[int]]
    line_entries: dict[str, list[tuple[int, str]]] = field(default_factory=dict)
    added_lines: dict[str, set[int]] = field(default_factory=dict)


def _clean_path(raw_path: str, prefix: str = "b/") -> str:
    path = raw_path.split("\t", 1)[0]
    if path.startswith('"') and path.endswith('"'):
        try:
            path = ast.literal_eval("b" + path).decode("utf-8")
        except (SyntaxError, ValueError, UnicodeError):
            path = path[1:-1]
    return path.removeprefix(prefix)


def _scan(diff_text: str) -> Iterator[tuple[str, str, int | None]]:
    """Yield kind, original text including newline, and optional new-side line."""
    old_left = new_left = number = 0
    for raw in diff_text.splitlines(keepends=True):
        line = raw.rstrip("\r\n")
        if match := _HUNK_HEADER_RE.match(line):
            old_left = int(match[2] or 1)
            number = int(match[3])
            new_left = int(match[4] or 1)
            yield "hunk", raw, None
        elif line.startswith("\\ No newline at end of file"):
            yield "marker", raw, None
        elif (old_left or new_left) and (not line or line.startswith((" ", "+", "-"))):
            removed = line.startswith("-")
            yield "body", raw, None if removed else number
            if not line.startswith("+"):
                old_left = max(0, old_left - 1)
            if not removed:
                new_left = max(0, new_left - 1)
                number += 1
        else:
            old_left = new_left = 0
            yield "header", raw, None


def split_diff_by_file(diff_text: str) -> list[tuple[str, str]]:
    """Preserve section text and order. A bare hunk has an empty path."""
    sections = []
    start = offset = 0
    path = ""
    git_header = has_patch = False
    for kind, raw, _ in _scan(diff_text):
        line = raw.rstrip("\r\n")
        if kind == "hunk":
            has_patch = True
        elif kind == "header":
            git = _DIFF_GIT_RE.match(line)
            if git or line.startswith("--- "):
                if has_patch or (git and git_header):
                    sections.append((path, diff_text[start:offset]))
                    start = offset
                    has_patch = git_header = False
                if git:
                    path = _clean_path(git[1])
                    git_header = True
                elif not git_header:
                    path = _clean_path(line[4:], "a/")
            elif line.startswith("+++ "):
                candidate = _clean_path(line[4:])
                if candidate != "/dev/null":
                    path = candidate
                has_patch = True
        offset += len(raw)
    if diff_text.strip():
        sections.append((path, diff_text[start:]))
    return sections


def annotate_unified_diff(
    diff_text: str,
    *,
    default_file_path: str | None = None,
) -> AnnotatedDiff:
    """Return ordered new-side entries, including context, and separate additions."""
    out = []
    valid: dict[str, set[int]] = {}
    entries: dict[str, list[tuple[int, str]]] = {}
    added: dict[str, set[int]] = {}
    for path, section in split_diff_by_file(diff_text):
        path = path or default_file_path
        if path:
            out.append(f"=== File: {path} ===")
        for kind, raw, number in _scan(section):
            line = raw.rstrip("\r\n")
            if number is not None:
                if path:
                    valid.setdefault(path, set()).add(number)
                    entries.setdefault(path, []).append((number, line[1:]))
                    if line.startswith("+"):
                        added.setdefault(path, set()).add(number)
                out.append(f"L{number:<5} | {line or ' '}")
            elif kind in ("marker", "body"):
                out.append(f"       | {line}")
            elif not line.startswith((
                "diff --git ", "--- ", "+++ ", "index ", "new file mode", "deleted file mode",
                "old mode", "new mode", "similarity index", "rename ",
            )):
                out.append(line)
    return AnnotatedDiff("\n".join(out), valid, entries, added)


def extract_diff_line_map(
    diff_text: str,
    *,
    default_file_path: str | None = None,
) -> dict[str, set[int]]:
    """Return only the valid new-file line numbers per file."""
    return annotate_unified_diff(diff_text, default_file_path=default_file_path).valid_lines


def build_review_user_prompt(
    diff_text: str,
    *,
    default_file_path: str | None = None,
    pr_title: str | None = None,
    language: str | None = None,
    repo_rules: list[str] | None = None,
    repo_context: str | None = None,
    compact: bool = False,
) -> str:
    """Format repo rules, architecture/file context, and a numbered diff into the user message."""
    annotated = annotate_unified_diff(diff_text, default_file_path=default_file_path)
    sections: list[str] = []

    meta_lines: list[str] = []
    if pr_title:
        meta_lines.append(f"PR title: {pr_title.strip()}")
    if language:
        meta_lines.append(f"Language: {language.strip()}")
    if meta_lines:
        sections.append("\n".join(meta_lines))

    if repo_rules:
        cleaned_rules = [rule.strip() for rule in repo_rules if rule and rule.strip()]
        if cleaned_rules:
            bullet_block = "\n".join(f"- {rule}" for rule in cleaned_rules)
            sections.append(f"Repository rules:\n{bullet_block}")

    if repo_context and repo_context.strip():
        sections.append(f"Repository context:\n{repo_context.strip()}")

    text = annotated.text
    if compact:
        text = "\n".join(
            line for line in text.splitlines()
            if line.startswith(("=== File:", "@@", "       | -")) or re.match(r"^L\d+\s*\| \+", line)
        )
    sections.append(f"Diff:\n```diff\n{text}\n```")
    return "\n\n".join(sections)


def build_file_review_user_prompt(
    diff_text: str, *, file_path: str, changed_files: list[str], **context
) -> str:
    annotated = annotate_unified_diff(diff_text, default_file_path=file_path)
    additions = sum(len(lines) for lines in annotated.added_lines.values())
    manifest = "\n".join(f"- {path}" for path in changed_files)
    review = build_review_user_prompt(diff_text, default_file_path=file_path, **context)
    return (
        f"Review only the file in this diff ({additions} added lines). "
        "Use related definitions and callers to verify issues. Prefer anchors on added lines.\n\n"
        f"Changed files:\n{manifest}\n\n{review}"
    )


def build_cross_file_user_prompt(
    diff_text: str, *, changed_files: list[str], **context
) -> str:
    manifest = "\n".join(f"- {path}" for path in changed_files)
    review = build_review_user_prompt(diff_text, **context)
    return (
        "Review only cross-file contracts. Check changed signatures against callers, "
        "data formats against consumers, and shared invariants across files. "
        "Explain both sides of each mismatch. Omit issues confined to one file.\n\n"
        f"Changed files:\n{manifest}\n\n{review}"
    )

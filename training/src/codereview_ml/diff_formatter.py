"""Annotate unified git diffs with explicit new-file line numbers and repo context.

Why: LLMs frequently miscount line offsets from unified diff headers (`@@ -a,b +c,d @@`).
Prefixing every context and added line with `L<num> |` grounds review comments to exact
new-file line numbers and will be mirrored in the Rust serving layer.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

_HUNK_HEADER_RE = re.compile(r"^@@ -(\d+)(?:,\d+)? \+(\d+)(?:,\d+)? @@(.*)$")
_PLUS_FILE_RE = re.compile(r"^\+\+\+ (?:b/)?(.+)$")
_DIFF_GIT_RE = re.compile(r"^diff --git a/.+ b/(.+)$")


@dataclass(frozen=True)
class AnnotatedDiff:
    text: str
    valid_lines: dict[str, set[int]]
    line_entries: dict[str, list[tuple[int, str]]] = field(default_factory=dict)


def _clean_path(raw_path: str) -> str:
    path = raw_path.strip().split("\t", 1)[0]
    if path.startswith("b/"):
        path = path[2:]
    return path


def annotate_unified_diff(
    diff_text: str,
    *,
    default_file_path: str | None = None,
) -> AnnotatedDiff:
    """Return a line-numbered diff, valid new-file line sets, and ordered (line, text) entries."""
    out_lines: list[str] = []
    valid_lines: dict[str, set[int]] = {}
    line_entries: dict[str, list[tuple[int, str]]] = {}

    current_file: str | None = default_file_path
    new_line: int | None = None
    saw_file_header = False

    for raw_line in diff_text.splitlines():
        diff_git_match = _DIFF_GIT_RE.match(raw_line)
        if diff_git_match:
            current_file = _clean_path(diff_git_match.group(1))
            new_line = None
            saw_file_header = True
            out_lines.append(f"=== File: {current_file} ===")
            continue

        if raw_line.startswith("--- "):
            continue

        plus_match = _PLUS_FILE_RE.match(raw_line)
        if plus_match:
            candidate = _clean_path(plus_match.group(1))
            if candidate != "/dev/null":
                current_file = candidate
                if not saw_file_header:
                    out_lines.append(f"=== File: {current_file} ===")
            saw_file_header = True
            continue

        hunk_match = _HUNK_HEADER_RE.match(raw_line)
        if hunk_match:
            if not saw_file_header and current_file:
                out_lines.append(f"=== File: {current_file} ===")
                saw_file_header = True
            new_line = int(hunk_match.group(2))
            out_lines.append(raw_line)
            continue

        if new_line is None:
            if raw_line.startswith(
                ("index ", "new file mode", "deleted file mode", "old mode", "new mode", "similarity index", "rename ")
            ):
                continue
            out_lines.append(raw_line)
            continue

        if raw_line.startswith("+") and not raw_line.startswith("+++"):
            if current_file:
                valid_lines.setdefault(current_file, set()).add(new_line)
                line_entries.setdefault(current_file, []).append((new_line, raw_line[1:]))
            out_lines.append(f"L{new_line:<5} | {raw_line}")
            new_line += 1
        elif raw_line.startswith("-") and not raw_line.startswith("---"):
            out_lines.append(f"       | {raw_line}")
        elif raw_line.startswith("\\ No newline at end of file"):
            out_lines.append(f"       | {raw_line}")
        else:
            code_part = raw_line[1:] if raw_line.startswith(" ") else raw_line
            if current_file:
                valid_lines.setdefault(current_file, set()).add(new_line)
                line_entries.setdefault(current_file, []).append((new_line, code_part))
            prefix_line = raw_line if raw_line.startswith(" ") else f" {raw_line}"
            out_lines.append(f"L{new_line:<5} | {prefix_line}")
            new_line += 1

    return AnnotatedDiff(text="\n".join(out_lines), valid_lines=valid_lines, line_entries=line_entries)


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

    sections.append(f"Diff:\n```diff\n{annotated.text}\n```")
    return "\n\n".join(sections)

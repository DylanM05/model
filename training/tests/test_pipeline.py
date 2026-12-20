from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from codereview_ml.dataset_prep import convert_row_to_chat_example, prepare_dataset_splits
from codereview_ml.diff_formatter import (
    annotate_unified_diff,
    build_review_user_prompt,
    extract_diff_line_map,
)
from codereview_ml.paths import load_system_prompt, repo_root
from codereview_ml.schema import parse_review_response

sys.path.insert(0, str(repo_root() / "eval"))
import evaluate  # noqa: E402
import prepare_qodo_bench  # noqa: E402


def test_annotate_unified_diff_tracks_new_lines_only() -> None:
    diff = (
        "diff --git a/app/math.py b/app/math.py\n"
        "--- a/app/math.py\n"
        "+++ b/app/math.py\n"
        "@@ -10,3 +10,4 @@\n"
        " def divide(a, b):\n"
        "-    return a / b\n"
        "+    if b == 0:\n"
        "+        raise ValueError('zero')\n"
        "+    return a / b\n"
    )
    annotated = annotate_unified_diff(diff)
    assert annotated.valid_lines == {"app/math.py": {10, 11, 12, 13}}
    assert "L10    |  def divide(a, b):" in annotated.text
    assert "       | -    return a / b" in annotated.text
    assert "L11    | +    if b == 0:" in annotated.text
    assert "L13    | +    return a / b" in annotated.text


def test_build_review_user_prompt_includes_repo_rules_and_context() -> None:
    prompt = build_review_user_prompt(
        "@@ -1,1 +1,2 @@\n+x = 1\n",
        default_file_path="app.py",
        pr_title="Init x",
        language="Python",
        repo_rules=["Never import server modules inside shared."],
        repo_context="Architecture note: shared/ must stay browser-safe.",
    )
    assert "Repository rules:\n- Never import server modules inside shared." in prompt
    assert "Repository context:\nArchitecture note: shared/ must stay browser-safe." in prompt
    assert "L1     | +x = 1" in prompt


def test_parse_review_response_strips_think_block_and_fences() -> None:
    raw = """<think>
Let me check line 15. Clearly SQL injection via f-string.
</think>
```json
{
  "summary": "SQL injection vulnerability in email lookup.",
  "findings": [
    {
      "file": "app/db.py",
      "line": 15,
      "severity": "critical",
      "category": "security",
      "title": "SQL injection via interpolated email",
      "comment": "Interpolating email directly into SQL allows arbitrary query injection.",
      "suggestion": "cur.execute('SELECT id, name FROM users WHERE email = %s', (email,))"
    }
  ]
}
```"""
    parsed = parse_review_response(raw)
    assert len(parsed.findings) == 1
    assert parsed.findings[0].file == "app/db.py"
    assert parsed.findings[0].line == 15
    assert parsed.findings[0].category == "security"


def test_parse_review_response_rejects_extra_fields() -> None:
    bad = json.dumps({"summary": "ok", "findings": [], "extra_key": 123})
    with pytest.raises(Exception):
        parse_review_response(bad)


def test_dataset_prep_resolves_before_code_relative_line_to_diff_line() -> None:
    system_prompt = load_system_prompt()
    row = {
        "repo_name": "org/editor",
        "file_path": "src/anchor.ts",
        "before_code": "line1\nline2\n    return this._customHeight = height;\nline4\n",
        "diff_context": "@@ -62,2 +62,3 @@\n function setH(height: number) {\n+    return this._customHeight = height;\n",
        "comment_line": 3,
        "reviewer_comment": "Avoid returning an assignment expression here because callers expect void.",
        "comment_type": "suggestion",
        "quality_score": 0.72,
        "language": "TypeScript",
        "is_negative": False,
    }
    example = convert_row_to_chat_example(row, system_prompt=system_prompt)
    assert example is not None
    parsed = parse_review_response(example["messages"][2]["content"])
    assert parsed.findings[0].line == 63
    assert "Repository context:" in example["messages"][1]["content"]


def test_dataset_prep_filters_noise_caps_per_repo_and_keeps_negatives(tmp_path: Path) -> None:
    hunk = "@@ -1,2 +1,3 @@\n def foo(x):\n+    return x / 0\n"
    rows = [
        {
            "repo_name": "org/repo-a",
            "file_path": "src/a.py",
            "diff_context": hunk,
            "comment_line": 2,
            "reviewer_comment": "Division by zero will always raise ZeroDivisionError at runtime.",
            "comment_type": "bug",
            "quality_score": 0.9,
            "language": "Python",
            "is_negative": False,
        },
        {
            "repo_name": "org/repo-a",
            "file_path": "src/a2.py",
            "diff_context": hunk,
            "comment_line": 2,
            "reviewer_comment": "Second finding in same repo should be skipped by max_per_repo=1.",
            "comment_type": "bug",
            "quality_score": 0.9,
            "language": "Python",
            "is_negative": False,
        },
        {
            "repo_name": "org/repo-c",
            "file_path": "src/c.py",
            "diff_context": hunk,
            "comment_line": 2,
            "reviewer_comment": "LGTM!",
            "comment_type": "suggestion",
            "quality_score": 0.9,
            "language": "Python",
            "is_negative": False,
        },
        {
            "repo_name": "org/repo-b",
            "file_path": "src/b.py",
            "diff_context": hunk,
            "comment_line": 0,
            "reviewer_comment": "",
            "comment_type": "",
            "quality_score": 1.0,
            "language": "Python",
            "is_negative": True,
        },
    ]

    stats = prepare_dataset_splits(
        rows,
        output_dir=tmp_path,
        max_positives=10,
        negative_ratio=0.5,
        max_per_repo=1,
    )
    assert stats["positives"] == 1
    assert stats["negatives"] == 1
    assert stats["dropped"] == 1
    assert stats["skipped_repo_cap"] == 1
    assert stats["unique_repos"] == 2


def test_sample_eval_cases_have_grounded_expected_lines() -> None:
    cases_path = repo_root() / "eval" / "sample_cases.jsonl"
    cases = [
        json.loads(line)
        for line in cases_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(cases) >= 7

    for case in cases:
        line_map = extract_diff_line_map(case["diff"])
        if case["expect_findings"]:
            expected_file = case["expected_file"]
            assert expected_file in line_map
            for ln in case["expected_lines"]:
                assert ln in line_map[expected_file], (
                    f"{case['id']}: line {ln} not in {sorted(line_map[expected_file])}"
                )


def test_eval_scorer_supports_multi_issue_pr_ranges_and_clean_cases() -> None:
    multi_case = {
        "id": "multi-pr",
        "diff": (
            "diff --git a/a.js b/a.js\n"
            "--- a/a.js\n"
            "+++ b/a.js\n"
            "@@ -10,2 +10,4 @@\n"
            "+// use npm install\n"
            " boot();\n"
            "+startServices();\n"
        ),
        "expected_issues": [
            {"file": "a.js", "start_line": 10, "end_line": 10, "title": "Use yarn"},
            {"file": "a.js", "start_line": 12, "end_line": 12, "title": "Missing slack.listen"},
        ],
    }

    partial_reply = json.dumps(
        {
            "summary": "Found one issue.",
            "findings": [
                {
                    "file": "a.js",
                    "line": 10,
                    "severity": "medium",
                    "category": "maintainability",
                    "title": "Use yarn instead of npm",
                    "comment": "Repo rule requires yarn.",
                    "suggestion": None,
                }
            ],
        }
    )
    res_partial = evaluate.score_output(multi_case, partial_reply, line_tolerance=1)
    assert res_partial.passed is False
    assert res_partial.matched_issue_count == 1
    assert res_partial.expected_issue_count == 2

    full_reply = json.dumps(
        {
            "summary": "Found both issues.",
            "findings": [
                {
                    "file": "a.js",
                    "line": 10,
                    "severity": "medium",
                    "category": "maintainability",
                    "title": "Use yarn instead of npm",
                    "comment": "Repo rule requires yarn.",
                    "suggestion": None,
                },
                {
                    "file": "a.js",
                    "line": 12,
                    "severity": "high",
                    "category": "bug",
                    "title": "Slack listener removed",
                    "comment": "slack.listen() is no longer registered during boot.",
                    "suggestion": None,
                },
            ],
        }
    )
    res_full = evaluate.score_output(multi_case, full_reply, line_tolerance=1)
    assert res_full.passed is True
    assert res_full.matched_issue_count == 2


def test_strip_noisy_files_from_diff_removes_lockfiles() -> None:
    raw = (
        "diff --git a/yarn.lock b/yarn.lock\n"
        "--- a/yarn.lock\n+++ b/yarn.lock\n@@ -1,1 +1,1 @@\n+lockstuff\n"
        "diff --git a/src/app.ts b/src/app.ts\n"
        "--- a/src/app.ts\n+++ b/src/app.ts\n@@ -1,1 +1,2 @@\n+export const x = 1;\n"
    )
    cleaned = prepare_qodo_bench.strip_noisy_files_from_diff(raw)
    assert "yarn.lock" not in cleaned
    assert "src/app.ts" in cleaned

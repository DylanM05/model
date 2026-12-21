from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from codereview_ml.dataset_prep import convert_row_to_chat_example, prepare_dataset_splits
from codereview_ml.diff_formatter import (
    annotate_unified_diff,
    build_review_user_prompt,
    extract_diff_line_map,
    split_diff_by_file,
)
from codereview_ml.paths import load_system_prompt, repo_root
from codereview_ml.schema import parse_review_response

sys.path.insert(0, str(repo_root() / "eval"))
import eval_unsloth  # noqa: E402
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
        header, body = case["diff"].split("@@ -", 1)[1].split("\n", 1)
        counts = re.findall(r",(\d+)", header)
        assert [int(n) for n in counts] == [
            sum(line.startswith((" ", prefix)) for line in body.splitlines()) for prefix in "-+"
        ]
        assert annotate_unified_diff(case["diff"]).added_lines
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


def test_header_like_content_and_nested_b_path() -> None:
    first = (
        "diff --git a/b/foo.py b/b/foo.py\n--- a/b/foo.py\n+++ b/b/foo.py\n"
        "@@ -2 +3 @@\n--- old\n\\ No newline at end of file\n+++ new\n"
        "@@ -9,2 +10,3 @@\n context\n \n+  tail  \n"
    )
    second = "diff --git a/x b/x\n--- a/x\n+++ b/x\n@@ -0,0 +1 @@\n+value\n"
    assert split_diff_by_file(first + second) == [("b/foo.py", first), ("x", second)]
    annotated = annotate_unified_diff(first + second)
    assert annotated.valid_lines == {"b/foo.py": {3, 10, 11, 12}, "x": {1}}
    assert annotated.added_lines == {"b/foo.py": {3, 12}, "x": {1}}
    assert annotated.line_entries["b/foo.py"] == [(3, "++ new"), (10, "context"), (11, ""), (12, "  tail  ")]
    assert "       | --- old" in annotated.text


def test_split_plain_headers_and_hunks() -> None:
    first = "--- a/old\n+++ /dev/null\n@@ -1 +0,0 @@\n-gone\n"
    second = '--- a/y\n+++ "b/b/new name"\n@@ -0,0 +1 @@\n+ok'
    assert split_diff_by_file(first + second) == [("old", first), ("b/new name", second)]
    assert annotate_unified_diff(first + second).text.count("=== File:") == 2
    bare = "@@ -0,0 +1 @@\n+ok\n"
    assert split_diff_by_file(bare) == [("", bare)]
    assert annotate_unified_diff(bare, default_file_path="b/y").added_lines == {"b/y": {1}}


def _reply(*lines: int) -> str:
    return json.dumps({
        "findings": [
            {"file": "x", "line": n, "severity": "high", "category": "bug",
             "title": f"Failure on {n}", "comment": "The call raises."}
            for n in lines
        ],
        "summary": "Review complete.",
    })


def _case(*lines: int) -> dict:
    return {
        "id": "matching", "diff": "--- a/x\n+++ b/x\n@@ -0,0 +1,6 @@\n+a\n+b\n+c\n+d\n+e\n+f\n",
        "expected_issues": [{"file": "x", "start_line": n, "categories": ["security"]} for n in lines],
    }


def test_maximum_matching_and_grounding() -> None:
    case = _case(3, 1)
    assert evaluate.score_output(case, _reply(2)).matched_issue_count == 1
    assert evaluate.score_output(_case(1), _reply(1, 2)).matched_issue_count == 1
    # The second issue needs line 2, so the first must relinquish it for line 6.
    result = evaluate.score_output(case, _reply(2, 6, 7))
    summary = evaluate.summarize_results([result])
    assert summary["exact_issue_recall"] == 0
    assert summary["issue_recall_tol3"] == 1
    assert summary["category_agreement_rate"] == 0
    assert summary["emitted_finding_grounding_rate"] == 0.6667
    assert not result.passed
    assert evaluate.score_output(_case(6), _reply(7)).matched_issue_count == 0
    assert evaluate.score_output(_case(1), _reply(5)).matched_issue_count == 0


def test_sparse_lines_are_not_a_span() -> None:
    case = dict(_case(), expect_findings=True, expected_file="x", expected_lines=[1, 6])
    result = evaluate.score_output(case, _reply(3))
    assert result.exact_matches == 0
    assert result.matches_tol3 == 1


def test_empty_denominators_and_parse_failures() -> None:
    raw = "<think>check</think>\n" + "```" + "json\n" + _reply() + "\n" + "```"
    empty = evaluate.score_output(_case(1), raw)
    summary = evaluate.summarize_results([empty])
    assert summary["raw_json_valid_rate"] == 0
    assert summary["schema_valid_rate"] == 1
    assert summary["positive_empty_rate"] == 1
    assert summary["emitted_finding_grounding_rate"] is None
    assert summary["clean_false_positive_rate"] is None
    assert summary["category_agreement_rate"] is None
    assert summary["cases"][0]["raw_response"] == raw
    invalid = evaluate.score_output(_case(), "{}")
    summary = evaluate.summarize_results([invalid, evaluate.score_output(_case(), _reply(2))])
    assert summary["parse_failure_rate"] == 0.5
    assert summary["raw_json_valid_rate"] == 1
    assert summary["clean_false_positive_rate"] == 0.5


def test_qodo_reachability_and_missing_values() -> None:
    row = {
        "repo": "org/repo", "pr_url_to_review": "https://example.org/pull/1",
        "issues": [
            {"file_path": None, "start_line": 1}, {}, {"file_path": "x", "end_line": 2},
            {"file_path": "x", "start_line": 1}, {"file_path": "x", "start_line": 7},
            {"file_path": "x", "start_line": True},
        ],
    }
    case = prepare_qodo_bench.normalize_qodo_row(
        row, raw_diff=_case()["diff"], repo_rules=[], max_diff_chars=1000
    )
    assert case is not None
    issues = case["expected_issues"]
    assert issues[0]["file"] is issues[1]["file"] is None
    assert issues[1]["start_line"] is issues[2]["start_line"] is issues[3]["end_line"] is None
    assert [i["anchored"] for i in issues] == [False, False, False, True, False, False]
    assert case["total_issues"] == 6
    assert case["reachable_issues"] == 1
    assert evaluate.score_output(case, _reply(1, 2, 3)).matched_issue_count == 1


def test_file_prompts_merge_and_strict_validation() -> None:
    case = dict(_case(1), pr_title="Change API", repo_rules=["Check callers"], repo_context="API v2")
    case["diff"] += "--- a/y\n+++ b/y\n@@ -0,0 +1 @@\n+caller()\n"
    prompts = evaluate.review_prompts(case, "file-by-file", True)
    assert len(prompts) == 3
    for prompt in prompts:
        assert all(part in prompt for part in ["Change API", "- x\n- y", "Check callers", "API v2"])
    assert "caller()" not in prompts[0]
    assert "caller()" in prompts[1] and "caller()" in prompts[2]
    replies = [_reply(1), _reply(), _reply(1)]
    result = evaluate.score_output(case, replies)
    assert result.passed and result.num_findings == 1
    assert result.raw_response == replies
    assert 0 < len(result.summary) <= 400
    assert not evaluate.score_output(case, replies + ["bad"]).schema_valid


@pytest.mark.parametrize(("strategy", "budget", "calls"), [("whole", 3072, 1), ("file-by-file", 1536, 3)])
def test_unsloth_budget_and_report(tmp_path, monkeypatch, strategy, budget, calls) -> None:
    class Tensor:
        shape = (1, 100)

        def __getitem__(self, index):
            return index[1]

    class Batch(dict):
        def to(self, device):
            return self

    class Tokenizer:
        def apply_chat_template(self, messages, **kwargs):
            return "chat"

        def __call__(self, texts, **kwargs):
            assert kwargs["add_special_tokens"] is False
            return Batch(input_ids=Tensor(), attention_mask=Tensor())

        def decode(self, ids, **kwargs):
            assert ids == [101, 102]
            return _reply()

    def generate(input_ids, attention_mask, max_new_tokens, **kwargs):
        assert len(input_ids) == 80 and input_ids == attention_mask
        assert input_ids[0] == 0 and input_ids[-1] == 99
        assert max_new_tokens == budget
        return [input_ids + [101, 102]]

    fake_torch = SimpleNamespace(
        manual_seed=lambda s: None,
        cuda=SimpleNamespace(is_available=lambda: False, manual_seed_all=lambda s: None),
    )
    model = SimpleNamespace(device="cpu", generate=generate)
    loader = SimpleNamespace(from_pretrained=lambda **kwargs: (model, Tokenizer()), for_inference=lambda m: m)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "unsloth", SimpleNamespace(FastLanguageModel=loader))
    cases = tmp_path / "cases.jsonl"
    report = tmp_path / "report.json"
    two_file_case = _case()
    two_file_case["diff"] += "--- a/y\n+++ b/y\n@@ -0,0 +1 @@\n+caller()\n"
    cases.write_text(json.dumps(two_file_case), encoding="utf-8")
    args = [
        "--model", "fake", "--strategy", strategy, "--max-seq-length", str(budget + 80),
        "--cases", str(cases), "--report-out", str(report),
    ]
    if strategy == "file-by-file":
        args.append("--cross-file-pass")
    eval_unsloth.main(args)
    parsed_report = json.loads(report.read_text(encoding="utf-8"))
    result = parsed_report["cases"][0]
    assert parsed_report["truncated_cases"] == 1
    assert parsed_report["eval_config"]["max_tokens"] == budget
    assert result["input_truncated"] is True
    assert result["input_tokens"] == 80 * calls
    assert result["output_tokens"] == 2 * calls
    assert result["raw_response"] == (_reply() if calls == 1 else [_reply()] * calls)


def test_oracle_context_filters_only_referenced_rules() -> None:
    case = {
        "id": "oracle-test",
        "diff": "--- a/a.js\n+++ b/a.js\n@@ -1 +1,2 @@\n+npm install foo\n",
        "repo_rules": [
            "Package Manager Must Be Yarn v1 | Use yarn only | Violation: npm referenced",
            "Unrelated Naming Rule | Use camelCase | Violation: snake_case",
        ],
        "expected_issues": [
            {"file": "a.js", "start_line": 1, "rule_name": "Package Manager Must Be Yarn v1"},
        ],
    }
    filtered = evaluate.filter_oracle_rules(case)
    assert filtered == ["Package Manager Must Be Yarn v1 | Use yarn only | Violation: npm referenced"]
    normal_prompt = evaluate.review_prompts(case, "whole", False, oracle_context=False)[0]
    oracle_prompt = evaluate.review_prompts(case, "whole", False, oracle_context=True)[0]
    assert "Unrelated Naming Rule" in normal_prompt
    assert "Unrelated Naming Rule" not in oracle_prompt
    assert "Package Manager Must Be Yarn v1" in oracle_prompt


def test_qodo_disjoint_repo_split_has_zero_overlap() -> None:
    rows = [
        {"repo": "RepoA", "pr_url_to_review": "https://example.org/a/1"},
        {"repo": "RepoB", "pr_url_to_review": "https://example.org/b/1"},
        {"repo": "RepoC", "pr_url_to_review": "https://example.org/c/1"},
        {"repo": "RepoD", "pr_url_to_review": "https://example.org/d/1"},
    ]
    dev_rows, rel_rows, dev_repos, rel_repos = prepare_qodo_bench.split_repos_disjoint(rows)
    assert set(dev_repos).isdisjoint(set(rel_repos))
    assert len(dev_rows) == 2 and len(rel_rows) == 2


def test_train_truncation_and_response_mask_checks() -> None:
    from codereview_ml.train import verify_no_truncated_examples, verify_response_masks

    class DummyTok:
        def __call__(self, text, **kwargs):
            return {"input_ids": list(range(len(text.split())))}

        def decode(self, ids, **kwargs):
            return "".join(chr(i) for i in ids)

    tok = DummyTok()
    verify_no_truncated_examples(tok, ["a b c"], max_seq_length=5, split_name="train")
    with pytest.raises(ValueError, match="exceed max_seq_length"):
        verify_no_truncated_examples(tok, ["a b c d e f"], max_seq_length=5, split_name="train")

    valid_json = _reply(1)
    good_trainer = SimpleNamespace(
        train_dataset=[{"labels": [-100, -100] + [ord(c) for c in valid_json]}]
    )
    verify_response_masks(good_trainer, tok, sample_count=1)

    bad_trainer = SimpleNamespace(
        train_dataset=[{"labels": [-100] + [ord(c) for c in "not json at all"]}]
    )
    with pytest.raises(ValueError, match="failed schema validation"):
        verify_response_masks(bad_trainer, tok, sample_count=1)


def test_python_and_rust_prompt_byte_for_byte_parity(tmp_path: Path) -> None:
    import subprocess

    exe = repo_root() / "server" / "target" / "debug" / ("codereview.exe" if sys.platform == "win32" else "codereview")
    if not exe.exists():
        pytest.skip(f"Rust binary not built at {exe}")

    repo_dir = tmp_path / "repo"
    (repo_dir / "src").mkdir(parents=True)
    (repo_dir / "src" / "auth.ts").write_text(
        "export async function isSessionRevoked(id: string): Promise<boolean> {\n  return id === 'bad';\n}\n",
        encoding="utf-8",
    )
    (repo_dir / "src" / "handler.ts").write_text(
        "import { isSessionRevoked } from './auth';\n"
        "export async function check(id: string) {\n"
        "  if (isSessionRevoked(id)) {\n"
        "    throw new Error('revoked');\n"
        "  }\n"
        "}\n",
        encoding="utf-8",
    )

    diff_text = (
        "diff --git a/src/auth.ts b/src/auth.ts\n"
        "--- a/src/auth.ts\n"
        "+++ b/src/auth.ts\n"
        "@@ -1,2 +1,3 @@\n"
        " export async function isSessionRevoked(id: string): Promise<boolean> {\n"
        "+  return id === 'bad';\n"
        " }\n"
        "diff --git a/src/handler.ts b/src/handler.ts\n"
        "--- a/src/handler.ts\n"
        "+++ b/src/handler.ts\n"
        "@@ -1,3 +1,6 @@\n"
        " import { isSessionRevoked } from './auth';\n"
        " export async function check(id: string) {\n"
        "+  if (isSessionRevoked(id)) {\n"
        "+    throw new Error('revoked');\n"
        "+  }\n"
        " }\n"
    )
    diff_file = tmp_path / "pr.diff"
    diff_file.write_text(diff_text, encoding="utf-8")
    rules = ["Enforce async checks | Always await boolean promises"]
    budget = 4000

    # Dump exact RepoMap context from Rust with the exact serving budget
    ctx_proc = subprocess.run(
        [str(exe), "context", "--repo", str(repo_dir), "--diff-file", str(diff_file), "--context-chars", str(budget)],
        capture_output=True,
        text=True,
        check=True,
    )
    repo_context = ctx_proc.stdout
    assert "Architecture map" in repo_context
    ctx_file = tmp_path / "ctx.txt"
    ctx_file.write_text(repo_context, encoding="utf-8")

    case = {
        "id": "parity",
        "diff": diff_text,
        "pr_title": "Check session revocation",
        "language": "TypeScript",
        "repo_rules": rules,
        "repo_context": repo_context,
    }

    for strategy, cross in [("whole", False), ("file-by-file", False), ("file-by-file", True)]:
        cmd = [
            str(exe),
            "dump-prompts",
            "--diff-file", str(diff_file),
            "--pr-title", "Check session revocation",
            "--language", "TypeScript",
            "--rules-json", json.dumps(rules),
            "--repo-context-file", str(ctx_file),
            "--context-chars", str(budget),
            "--strategy", strategy,
        ]
        if strategy == "file-by-file" and not cross:
            cmd.append("--no-cross-file-pass")
        out = subprocess.run(cmd, capture_output=True, text=True, check=True)
        rust_payload = json.loads(out.stdout)

        py_system = load_system_prompt()
        py_prompts = evaluate.review_prompts(case, strategy, cross)
        assert rust_payload["system_prompt"] == py_system
        assert rust_payload["user_prompts"] == py_prompts, f"Mismatch for strategy={strategy}, cross={cross}"

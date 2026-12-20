"""Evaluate any OpenAI-compatible code review model on JSONL benchmark cases.

Supports both:
- Simple single-bug / clean-diff cases (`sample_cases.jsonl`)
- Multi-file, multi-issue PR cases with repository rules (`prepare_qodo_bench.py`)

Measures JSON schema validity, diff line grounding, issue recall, and clean-diff false positives.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import httpx

_TRAINING_SRC = Path(__file__).resolve().parents[1] / "training" / "src"
if str(_TRAINING_SRC) not in sys.path:
    sys.path.insert(0, str(_TRAINING_SRC))

from codereview_ml.diff_formatter import build_review_user_prompt, extract_diff_line_map
from codereview_ml.paths import load_system_prompt
from codereview_ml.schema import CodeReviewOutput, Finding, parse_review_response


@dataclass
class CaseResult:
    case_id: str
    expect_findings: bool
    schema_valid: bool
    lines_grounded: bool
    passed: bool
    num_findings: int
    expected_issue_count: int
    matched_issue_count: int
    error: str | None = None


def _finding_matches_issue(
    finding: Finding,
    issue: dict[str, Any],
    line_tolerance: int,
) -> bool:
    expected_file = str(issue.get("file") or "").strip()
    if expected_file and finding.file != expected_file:
        return False

    start_line = issue.get("start_line")
    end_line = issue.get("end_line", start_line)
    if isinstance(start_line, int) and isinstance(end_line, int):
        if not (start_line - line_tolerance <= finding.line <= end_line + line_tolerance):
            return False

    expected_categories = set(issue.get("categories") or [])
    if expected_categories and finding.category not in expected_categories:
        return False

    return True


def _extract_expected_issues(case: dict[str, Any]) -> list[dict[str, Any]]:
    if case.get("expected_issues"):
        return list(case["expected_issues"])
    if not case.get("expect_findings"):
        return []
    expected_lines = list(case.get("expected_lines") or [])
    start_line = min(expected_lines) if expected_lines else None
    end_line = max(expected_lines) if expected_lines else None
    return [
        {
            "file": case.get("expected_file") or "",
            "start_line": start_line,
            "end_line": end_line,
            "categories": case.get("expected_categories") or [],
        }
    ]


def score_output(case: dict[str, Any], raw_response: str, line_tolerance: int = 3) -> CaseResult:
    """Score one model response against a single-issue or multi-issue benchmark case."""
    case_id = str(case["id"])
    expected_issues = _extract_expected_issues(case)
    expect_findings = len(expected_issues) > 0
    valid_line_map = extract_diff_line_map(case["diff"])

    try:
        parsed: CodeReviewOutput = parse_review_response(raw_response)
    except Exception as exc:
        return CaseResult(
            case_id=case_id,
            expect_findings=expect_findings,
            schema_valid=False,
            lines_grounded=False,
            passed=False,
            num_findings=0,
            expected_issue_count=len(expected_issues),
            matched_issue_count=0,
            error=f"parse/schema error: {exc}",
        )

    lines_grounded = True
    for finding in parsed.findings:
        file_lines = valid_line_map.get(finding.file)
        if not file_lines or finding.line not in file_lines:
            lines_grounded = False
            break

    if not expect_findings:
        passed = len(parsed.findings) == 0
        return CaseResult(
            case_id=case_id,
            expect_findings=False,
            schema_valid=True,
            lines_grounded=lines_grounded,
            passed=passed,
            num_findings=len(parsed.findings),
            expected_issue_count=0,
            matched_issue_count=0,
            error=None if passed else f"false positive: reported {len(parsed.findings)} finding(s)",
        )

    matched = 0
    for issue in expected_issues:
        if any(_finding_matches_issue(f, issue, line_tolerance) for f in parsed.findings):
            matched += 1

    passed = (matched == len(expected_issues)) and lines_grounded
    err = None
    if not lines_grounded:
        err = "one or more findings cited a file or line not present in the diff"
    elif matched < len(expected_issues):
        err = f"matched {matched}/{len(expected_issues)} expected issue(s)"

    return CaseResult(
        case_id=case_id,
        expect_findings=True,
        schema_valid=True,
        lines_grounded=lines_grounded,
        passed=passed,
        num_findings=len(parsed.findings),
        expected_issue_count=len(expected_issues),
        matched_issue_count=matched,
        error=err,
    )


def summarize_results(results: list[CaseResult]) -> dict[str, Any]:
    total = len(results)
    schema_ok = sum(1 for r in results if r.schema_valid)
    grounded_ok = sum(1 for r in results if r.schema_valid and r.lines_grounded)

    buggy = [r for r in results if r.expect_findings]
    clean = [r for r in results if not r.expect_findings]

    total_expected_issues = sum(r.expected_issue_count for r in buggy)
    total_matched_issues = sum(r.matched_issue_count for r in buggy)
    false_positives = sum(1 for r in clean if not r.passed)

    return {
        "total_cases": total,
        "schema_valid_rate": round(schema_ok / total, 4) if total else 0.0,
        "line_grounded_rate": round(grounded_ok / total, 4) if total else 0.0,
        "issue_recall": (
            round(total_matched_issues / total_expected_issues, 4) if total_expected_issues else 0.0
        ),
        "clean_false_positive_rate": round(false_positives / len(clean), 4) if clean else 0.0,
        "overall_pass_rate": round(sum(1 for r in results if r.passed) / total, 4) if total else 0.0,
        "cases": [asdict(r) for r in results],
    }


def query_openai_compatible(
    *,
    base_url: str,
    model: str,
    api_key: str,
    system_prompt: str,
    user_prompt: str,
    temperature: float,
    max_tokens: int,
    timeout_s: float,
) -> str:
    url = base_url.rstrip("/") + "/chat/completions"
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    payload = {
        "model": model,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    }
    response = httpx.post(url, headers=headers, json=payload, timeout=timeout_s)
    response.raise_for_status()
    data = response.json()
    return str(data["choices"][0]["message"]["content"])


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Evaluate a code review model on JSONL cases.")
    parser.add_argument(
        "--cases",
        type=Path,
        default=Path(__file__).resolve().parent / "sample_cases.jsonl",
    )
    parser.add_argument("--base-url", default="http://127.0.0.1:8080/v1")
    parser.add_argument("--model", default="qwen3-coder-30b-a3b")
    parser.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY", ""))
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--timeout", type=float, default=180.0)
    parser.add_argument("--report-out", type=Path, default=None)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate cases and print formatted prompts without calling a model endpoint.",
    )
    args = parser.parse_args(argv)

    cases = [
        json.loads(line)
        for line in args.cases.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    system_prompt = load_system_prompt()

    if args.dry_run:
        for case in cases:
            user_prompt = build_review_user_prompt(
                case["diff"],
                pr_title=case.get("pr_title"),
                language=case.get("language"),
                repo_rules=case.get("repo_rules"),
                repo_context=case.get("repo_context"),
            )
            line_map = extract_diff_line_map(case["diff"])
            issues = _extract_expected_issues(case)
            print(
                f"[{case['id']}] expected_issues={len(issues)} "
                f"files={list(line_map.keys())} prompt_chars={len(user_prompt)}"
            )
        return

    results: list[CaseResult] = []
    for case in cases:
        user_prompt = build_review_user_prompt(
            case["diff"],
            pr_title=case.get("pr_title"),
            language=case.get("language"),
            repo_rules=case.get("repo_rules"),
            repo_context=case.get("repo_context"),
        )
        raw = query_openai_compatible(
            base_url=args.base_url,
            model=args.model,
            api_key=args.api_key,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            timeout_s=args.timeout,
        )
        result = score_output(case, raw)
        status = "PASS" if result.passed else "FAIL"
        print(
            f"[{status}] {result.case_id} "
            f"(matched={result.matched_issue_count}/{result.expected_issue_count}, "
            f"reported={result.num_findings}) {result.error or ''}"
        )
        results.append(result)

    summary = summarize_results(results)
    print("\nSummary:")
    print(json.dumps({k: v for k, v in summary.items() if k != "cases"}, indent=2))

    if args.report_out:
        args.report_out.parent.mkdir(parents=True, exist_ok=True)
        args.report_out.write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

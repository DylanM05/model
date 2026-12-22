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
import random
import statistics
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import httpx
from jsonschema import ValidationError

_TRAINING_SRC = Path(__file__).resolve().parents[1] / "training" / "src"
if str(_TRAINING_SRC) not in sys.path:
    sys.path.insert(0, str(_TRAINING_SRC))

from codereview_ml.diff_formatter import (
    build_cross_file_user_prompt, build_file_review_user_prompt, build_review_user_prompt,
    extract_diff_line_map, split_diff_by_file,
)
from codereview_ml.paths import load_system_prompt
from codereview_ml.schema import CodeReviewOutput, Finding, parse_review_response


@dataclass
class CaseResult:
    case_id: str
    expect_findings: bool
    expected_issue_count: int
    raw_response: str | list[str]
    raw_json_valid: bool
    schema_valid: bool = False
    lines_grounded: bool = False
    passed: bool = False
    num_findings: int = 0
    matched_issue_count: int = 0
    exact_matches: int = 0
    matches_tol3: int = 0
    category_matches: int = 0
    category_total: int = 0
    grounded_findings: int = 0
    findings: list[dict[str, Any]] = field(default_factory=list)
    summary: str | None = None
    error: str | None = None
    input_truncated: bool | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    calls_total: int = 0
    calls_valid: int = 0
    resilient_matched_issues: int = 0


def _extract_expected_issues(case: dict[str, Any]) -> list[dict[str, Any]]:
    if case.get("expected_issues"):
        return list(case["expected_issues"])
    if not case.get("expect_findings"):
        return []
    return [{
        "file": case.get("expected_file"),
        "lines": case.get("expected_lines") or [],
        "categories": case.get("expected_categories") or [],
    }]


def _distance(finding: Finding, issue: dict[str, Any]) -> int | None:
    if issue.get("anchored") is False or finding.file != issue.get("file"):
        return None
    if "lines" in issue:
        return min((abs(finding.line - n) for n in issue["lines"]), default=None)
    start = issue.get("start_line")
    if type(start) is not int or start < 1:
        return None
    end = issue.get("end_line") or start
    return max(start - finding.line, finding.line - end, 0)


def _match(findings: list[Finding], issues: list[dict], tolerance: int) -> dict[int, int]:
    """Maximum cardinality matching via augmenting paths, preferring nearby lines."""
    edges = []
    for issue in issues:
        candidates = sorted(
            (distance, i) for i, finding in enumerate(findings)
            if (distance := _distance(finding, issue)) is not None and distance <= tolerance
        )
        edges.append([i for _, i in candidates])
    owners: dict[int, int] = {}

    def assign(issue_id: int, seen: set[int]) -> bool:
        for i in edges[issue_id]:
            if i in seen:
                continue
            seen.add(i)
            if i not in owners or assign(owners[i], seen):
                owners[i] = issue_id
                return True
        return False

    for issue_id in range(len(issues)):
        assign(issue_id, set())
    return owners


def _raw_valid(raw: str) -> bool:
    try:
        json.loads(raw)
        return True
    except ValueError:
        return False


def merge_reviews(reviews: list[CodeReviewOutput]) -> CodeReviewOutput:
    unique = {}
    for review in reviews:
        for finding in review.findings:
            unique.setdefault((finding.file, finding.line, finding.title), finding)
    count = len(unique)
    return CodeReviewOutput(
        findings=list(unique.values()),
        summary=f"Reported {count} finding{'s' if count != 1 else ''} across the reviewed changes.",
    )


def score_output(case: dict[str, Any], raw_response: str | list[str], line_tolerance: int = 3) -> CaseResult:
    """Keep strict scoring all-or-nothing and measure recall from valid calls separately."""
    issues = _extract_expected_issues(case)
    replies = [raw_response] if isinstance(raw_response, str) else raw_response
    result = CaseResult(
        case_id=str(case["id"]), expect_findings=bool(issues), expected_issue_count=len(issues),
        raw_response=raw_response, raw_json_valid=bool(replies) and all(map(_raw_valid, replies)),
    )
    result.calls_total = len(replies)
    reviews = []
    for reply in replies:
        try:
            reviews.append(parse_review_response(reply))
        except (ValueError, ValidationError) as exc:
            if result.error is None:
                result.error = f"parse/schema error: {exc}"
    result.calls_valid = len(reviews)
    if not reviews:
        result.error = result.error or "parse/schema error: No review calls"
        return result

    parsed = reviews[0] if isinstance(raw_response, str) else merge_reviews(reviews)
    valid = extract_diff_line_map(case["diff"], default_file_path=case.get("file_path"))
    grounded = [f for f in parsed.findings if f.line in valid.get(f.file, ())]
    matches_at_tolerance = _match(grounded, issues, line_tolerance)
    result.resilient_matched_issues = len(matches_at_tolerance)
    if result.calls_valid != result.calls_total:
        return result

    result.schema_valid = True
    result.summary = parsed.summary
    result.findings = [finding.model_dump() for finding in parsed.findings]
    result.num_findings = len(parsed.findings)
    result.grounded_findings = len(grounded)
    result.lines_grounded = len(grounded) == result.num_findings
    matches = {line_tolerance: matches_at_tolerance}
    for tol in {0, 3} - matches.keys():
        matches[tol] = _match(grounded, issues, tol)
    result.exact_matches = len(matches[0])
    result.matches_tol3 = len(matches[3])
    result.matched_issue_count = len(matches[line_tolerance])
    for i, j in matches[line_tolerance].items():
        issue = issues[j]
        categories = issue.get("categories") or ([issue["category"]] if issue.get("category") else [])
        if categories:
            result.category_total += 1
            result.category_matches += grounded[i].category in categories

    if not issues and result.num_findings:
        result.error = f"false positive: reported {result.num_findings} finding(s)"
    elif not result.lines_grounded:
        result.error = "one or more findings cited a file or line not present in the diff"
    elif result.matched_issue_count < len(issues):
        result.error = f"matched {result.matched_issue_count}/{len(issues)} expected issue(s)"
    result.passed = result.error is None
    return result


def _rate(numerator: int, denominator: int) -> float | None:
    return round(numerator / denominator, 4) if denominator else None


def _summarize_metrics(results: list[CaseResult]) -> dict[str, Any]:
    total = len(results)
    buggy = [r for r in results if r.expect_findings]
    clean = [r for r in results if not r.expect_findings]
    issues = sum(r.expected_issue_count for r in buggy)
    emitted = sum(r.num_findings for r in results)
    return {
        "total_cases": total,
        "truncated_cases": sum(bool(r.input_truncated) for r in results),
        "raw_json_valid_rate": _rate(sum(r.raw_json_valid for r in results), total),
        "schema_valid_rate": _rate(sum(r.schema_valid for r in results), total),
        "per_call_schema_valid_rate": _rate(
            sum(r.calls_valid for r in results), sum(r.calls_total for r in results)
        ),
        "parse_failure_rate": _rate(sum(not r.schema_valid for r in results), total),
        "line_grounded_rate": _rate(sum(r.lines_grounded for r in results), total),
        "emitted_finding_grounding_rate": _rate(sum(r.grounded_findings for r in results), emitted),
        "issue_recall": _rate(sum(r.matched_issue_count for r in buggy), issues),
        "resilient_issue_recall": _rate(sum(r.resilient_matched_issues for r in buggy), issues),
        "exact_issue_recall": _rate(sum(r.exact_matches for r in buggy), issues),
        "issue_recall_tol3": _rate(sum(r.matches_tol3 for r in buggy), issues),
        "category_agreement_rate": _rate(
            sum(r.category_matches for r in buggy), sum(r.category_total for r in buggy)
        ),
        "positive_empty_rate": _rate(sum(r.schema_valid and not r.num_findings for r in buggy), len(buggy)),
        "clean_false_positive_rate": _rate(sum(r.num_findings > 0 for r in clean), len(clean)),
        "overall_pass_rate": _rate(sum(r.passed for r in results), total),
    }


def summarize_results(results: list[CaseResult]) -> dict[str, Any]:
    summary = _summarize_metrics(results)
    non_truncated = [r for r in results if not r.input_truncated]
    if len(non_truncated) != len(results):
        summary["non_truncated_summary"] = _summarize_metrics(non_truncated)
    summary["cases"] = [asdict(r) for r in results]
    return summary


def paired_pr_bootstrap(base_cases, cand_cases, n_boot=2000, seed=42) -> dict:
    """Paired percentile CI for strict micro recall, resampling whole PRs.

    Accept CaseResults or report rows. Each case represents one PR unless multiple
    rows explicitly share a pr_id. Clean PRs contribute no recall denominator.
    """
    def index(rows):
        by_id = {}
        for row in rows:
            if isinstance(row, CaseResult):
                row = vars(row)
            key = row["case_id"]
            total, matched = row["expected_issue_count"], row["matched_issue_count"]
            if key in by_id or not 0 <= matched <= total:
                raise ValueError(f"Duplicate or invalid result: {key}")
            by_id[key] = (row.get("pr_id", key), total, matched)
        return by_id

    base, cand = index(base_cases), index(cand_cases)
    if base.keys() != cand.keys() or n_boot < 2:
        raise ValueError("Require identical case IDs and at least two bootstrap samples")
    clusters = {}
    for key in sorted(base):
        pr, total, matched = base[key]
        if cand[key][:2] != (pr, total):
            raise ValueError(f"Different PR or issue denominator for {key}")
        if total:
            count, diff = clusters.get(pr, (0, 0))
            clusters[pr] = (count + total, diff + cand[key][2] - matched)
    if not clusters:
        raise ValueError("Recall requires at least one expected issue")

    def delta(sample):
        return sum(d for _, d in sample) / sum(n for n, _ in sample)

    rng = random.Random(seed)
    prs = list(clusters.values())
    draws = [delta(rng.choices(prs, k=len(prs))) for _ in range(n_boot)]
    bounds = statistics.quantiles(draws, n=40, method="inclusive")
    return {"delta_recall": delta(prs), "ci_low": bounds[0], "ci_high": bounds[-1],
            "positive_lower_bound": bounds[0] > 0}


def filter_oracle_rules(case: dict[str, Any]) -> list[str] | None:
    """Keep only repository rules explicitly referenced by this case's ground-truth issues."""
    rules = case.get("repo_rules")
    if not rules:
        return rules
    needed = {
        str(issue.get("rule_name")).strip().lower()
        for issue in _extract_expected_issues(case)
        if issue.get("rule_name")
    }
    if not needed:
        return []
    matched = [
        rule for rule in rules
        if rule.split("|", 1)[0].strip().lower() in needed
        or any(name in rule.lower() for name in needed)
    ]
    return matched


def add_strategy_args(parser: argparse.ArgumentParser, token_flag: str) -> None:
    parser.add_argument("--strategy", choices=("whole", "file-by-file"), default="whole")
    parser.add_argument("--cross-file-pass", action="store_true")
    parser.add_argument(
        "--oracle-context",
        action="store_true",
        help="Headroom probe: filter repo_rules to only rules referenced by ground-truth issues.",
    )
    parser.add_argument(token_flag, type=int, dest="max_tokens")


def parse_strategy_args(parser: argparse.ArgumentParser, argv: list[str] | None):
    args = parser.parse_args(argv)
    if args.max_tokens is None:
        args.max_tokens = 3072 if args.strategy == "whole" else 1536
    if args.max_tokens < 1:
        parser.error("Output token budget must be positive")
    if args.cross_file_pass and args.strategy != "file-by-file":
        parser.error("--cross-file-pass requires --strategy file-by-file")
    return args


def review_prompts(
    case: dict,
    strategy: str,
    cross_file_pass: bool,
    *,
    oracle_context: bool = False,
) -> list[str]:
    context = {key: case.get(key) for key in ("pr_title", "language", "repo_rules", "repo_context")}
    if oracle_context:
        context["repo_rules"] = filter_oracle_rules(case)
    diff = case["diff"]
    if strategy == "whole":
        return [build_review_user_prompt(diff, default_file_path=case.get("file_path"), **context)]
    sections = [(path or case.get("file_path", ""), text) for path, text in split_diff_by_file(diff)]
    manifest = [path for path, _ in sections]
    prompts = [
        build_file_review_user_prompt(text, file_path=path, changed_files=manifest, **context)
        for path, text in sections
    ]
    if cross_file_pass and len(sections) >= 2:
        prompts.append(build_cross_file_user_prompt(
            diff, changed_files=manifest, default_file_path=case.get("file_path"), **context
        ))
    return prompts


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
    add_strategy_args(parser, "--max-tokens")
    parser.add_argument("--timeout", type=float, default=180.0)
    parser.add_argument("--report-out", type=Path, default=None)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate cases and print formatted prompts without calling a model endpoint.",
    )
    args = parse_strategy_args(parser, argv)

    cases = [
        json.loads(line)
        for line in args.cases.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    system_prompt = load_system_prompt()

    results: list[CaseResult] = []
    for case in cases:
        prompts = review_prompts(
            case, args.strategy, args.cross_file_pass, oracle_context=args.oracle_context
        )
        if args.dry_run:
            print(
                f"[{case['id']}] expected_issues={len(_extract_expected_issues(case))} "
                f"files={list(extract_diff_line_map(case['diff']))} prompt_chars={list(map(len, prompts))}"
            )
            continue
        replies = [
            query_openai_compatible(
                base_url=args.base_url, model=args.model, api_key=args.api_key,
                system_prompt=system_prompt, user_prompt=prompt, temperature=args.temperature,
                max_tokens=args.max_tokens, timeout_s=args.timeout,
            )
            for prompt in prompts
        ]
        result = score_output(case, replies[0] if args.strategy == "whole" else replies)
        status = "PASS" if result.passed else "FAIL"
        print(
            f"[{status}] {result.case_id} "
            f"(matched={result.matched_issue_count}/{result.expected_issue_count}, "
            f"reported={result.num_findings}) {result.error or ''}"
        )
        results.append(result)

    if args.dry_run:
        return
    summary = summarize_results(results)
    print("\nSummary:")
    print(json.dumps({k: v for k, v in summary.items() if k != "cases"}, indent=2))

    if args.report_out:
        args.report_out.parent.mkdir(parents=True, exist_ok=True)
        args.report_out.write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

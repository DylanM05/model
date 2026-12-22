from __future__ import annotations

import json
import shutil
import sqlite3
import subprocess
import sys
from collections import Counter, defaultdict
from copy import deepcopy
from datetime import date
from pathlib import Path

import pytest

from codereview_ml.diff_formatter import annotate_unified_diff, split_diff_by_file

EVAL = Path(__file__).resolve().parents[2] / "eval"
sys.path.insert(0, str(EVAL))
import build_v2_eval_sets as builder
import evaluate
from score_counterfactuals import FAMILIES, PAIRS, POSITIONS, check_pilot_gates, score_counterfactuals


def load(name):
    return [json.loads(line) for line in (EVAL / name).read_text(encoding="utf-8").splitlines()]


PANEL = load("pilot_panel_v2.jsonl")
PROBES = load("counterfactual_probes_v2.jsonl")


def test_frozen_sets_are_deterministic_and_disjoint():
    assert PANEL == builder.build_panel()
    assert PROBES == builder.build_probes()
    cases = PANEL + PROBES
    ids = {c["id"] for c in cases}
    assert len(ids) == len(cases)
    assert ids.isdisjoint(c["id"] for c in load("sample_cases.jsonl"))
    assert {c["diff"] for c in PANEL}.isdisjoint(c["diff"] for c in PROBES)
    for repo in ("ghost", "cal.com", "firefox-ios", "redis", "aspnetcore", "dify", "prefect", "tauri"):
        assert repo not in json.dumps(cases).lower()
    for case in cases:
        builder.validate_case(case)
        diff = annotate_unified_diff(case["diff"])
        assert case["expect_findings"] == bool(case["expected_issues"])
        for issue in case["expected_issues"]:
            line = issue["start_line"]
            assert line == issue["end_line"] and line in diff.added_lines[issue["file"]]
            assert dict(diff.line_entries[issue["file"]])[line].strip()
            assert issue["categories"] and issue["title"]


def test_bad_hunk_and_out_of_diff_anchor_are_rejected():
    case = deepcopy(PANEL[0])
    with pytest.raises(ValueError, match="Invalid hunk"):
        builder.validate_case(dict(case, diff=case["diff"] + "+extra\n"))
    case["expected_issues"][0].update(start_line=100, end_line=100)
    with pytest.raises(ValueError, match="Ungrounded"):
        builder.validate_case(case)


def test_panel_balance():
    assert len(PANEL) == 60
    singles = [c for c in PANEL if len(c["expected_issues"]) == 1]
    multis = [c for c in PANEL if len(c["expected_issues"]) in (2, 3)]
    clean = [c for c in PANEL if not c["expected_issues"]]
    assert len(singles) == len(multis) == len(clean) == 20
    assert {len(split_diff_by_file(c["diff"])) for c in multis} == {1, 2, 3}
    for group in (singles, multis, clean):
        assert {c["language"] for c in group} == {"python", "typescript", "rust"}
        assert sum(8 <= len(c["repo_rules"]) <= 15 for c in group) == 10
        assert sum(c["diff"].splitlines()[-1].startswith("+") for c in group) == 12
    assert {i["categories"][0] for c in singles for i in c["expected_issues"]} == {
        "bug", "security", "performance", "correctness", "maintainability"}
    assert sum(len(c["diff"]) for c in clean) * 2 == pytest.approx(
        sum(len(c["diff"]) for c in singles + multis), rel=0.05)
    terminal = total = 0
    for case in singles + multis:
        lines = annotate_unified_diff(case["diff"]).valid_lines
        anchors = {(i["file"], i["start_line"]) for i in case["expected_issues"]}
        assert len(anchors) == len(case["expected_issues"])
        for path, line in anchors:
            total += 1
            terminal += line == max(lines[path])
    assert terminal / total <= 0.15


def control_source(index):
    # Execute only local, hand-authored templates, never arbitrary report content.
    case = builder.build_panel()[39 + index]
    assert case["id"] == f"panel-clean-{index:02}"
    entries = annotate_unified_diff(case["diff"]).line_entries
    return "\n".join(line for file in entries.values() for _, line in file)


def test_python_control_behavior():
    def functions(index):
        scope = {}
        exec(control_source(index), scope)
        return scope

    assert functions(1)["public_profile"](dict(name="a", email="b", password_hash="c")) == {
        "name": "a", "email": "b"}
    db = sqlite3.connect(":memory:")
    try:
        db.execute("CREATE TABLE bills(id INTEGER, ref TEXT)")
        db.execute("INSERT INTO bills VALUES(1, ?)", ("a'b",))
        lookup = functions(5)["lookup"]
        assert lookup(db, "a'b") == [(1,)]
        assert lookup(db, "other") == []
    finally:
        db.close()
    assert list(functions(8)["through"](date.max, date.max)) == [date.max]
    assert control_source(10).startswith("from formatting import slug")
    assert functions(11)["summary"]([5, 2]) == dict(minimum=2, average=3.5, count=2)
    inventory = functions(13)
    assert inventory["release"](1, 3) == 4 and not inventory["can_reserve"](1, 0)
    cache = functions(15)
    cache["store"]("a", 1)
    cache["snapshot"]().clear()
    assert cache["snapshot"]() == {"a": 1}


@pytest.mark.skipif(not shutil.which("rustc"), reason="Rust toolchain unavailable")
def test_rust_control_behavior(tmp_path):
    source = "\n".join(control_source(i) for i in (2, 7, 9, 17, 20))
    source += """
    fn main() {
        assert_eq!(read_byte(&[8], 1), None);
        assert_eq!(read_byte(&[8], 0), Some(8));
        assert_eq!(duration(1, 2), Some(0.5));
        assert_eq!(duration(1, 0), None);
        assert_eq!(batch_count(7, 3), Some(3));
        assert_eq!(batch_count(7, 0), None);
        assert_eq!(from_fahrenheit(32.0), 0.0);
        assert_eq!(from_celsius(0.0), 273.15);
        assert_eq!(key(&[1, 2, 3]), None);
        assert!(enabled(1) && !enabled(2));
        assert!(fits(255) && !fits(256));
    }
    """
    binary = tmp_path / ("controls.exe" if sys.platform == "win32" else "controls")
    subprocess.run(["rustc", "-", "-o", binary], input=source, text=True, check=True, cwd=tmp_path)
    subprocess.run([binary], check=True, cwd=tmp_path)


@pytest.mark.skipif(not shutil.which("node"), reason="Node unavailable")
def test_typescript_control_behavior():
    version = subprocess.check_output(["node", "--version"], text=True).strip()
    if int(version[1:].split(".")[0]) < 23:
        pytest.skip("Requires built-in Node TypeScript support")
    assert control_source(4).startswith('import { formatCode } from "../common/codes"')
    source = "\n".join(control_source(i) for i in (3, 6, 12, 14, 16, 18, 19))
    source += """
    import assert from "node:assert/strict";
    assert.equal(inclusiveDays(4, 4), 1);
    const log = [];
    const archiveKey = k => k + ".bak";
    const storage = {
      async copy(k, dest) { await Promise.resolve(); log.push(dest); },
      async remove(k) { log.push(k); },
    };
    await archive("job");
    assert.deepEqual(log, ["job.bak", "job"]);
    assert.equal(inRange(3, 1, 3), false);
    assert.equal(duration(1, 3), 2);
    assert(mayRead(true, false) && !mayWrite(false, false) && !mayDelete(true, false));
    const client = {
      async get(id) { return {name: id}; },
      async save(id) { await Promise.resolve(); log.push(id); },
    };
    assert.equal(await load(client, "row"), "row");
    await save(client, ["one", "two"]);
    assert.deepEqual(log.slice(2), ["one", "two"]);
    assert.deepEqual(extremes([10, 2]), {low: 2, high: 10});
    assert.equal(mailEnabled(false), false);
    assert.equal(delayMs(2), 2000);
    """
    subprocess.run(["node", "--input-type=module-typescript"], input=source, text=True, check=True)


def test_counterfactual_design():
    groups = defaultdict(dict)
    for case in PROBES:
        group = groups[case["probe_family"], case["pair_id"]]
        assert case["variant"] not in group
        group[case["variant"]] = case
    assert Counter(family for family, _ in groups) == {f: 10 for f in FAMILIES}
    for (family, _), group in groups.items():
        if family == "hunk_position":
            assert set(group) == set(POSITIONS)
            anchors = [group[pos]["expected_issues"][0] for pos in POSITIONS]
            assert anchors[0]["start_line"] < anchors[1]["start_line"] < anchors[2]["start_line"]
            lines = [group[pos]["diff"].splitlines()[4:] for pos in POSITIONS]
            assert len({block[i["start_line"] - 1] for block, i in zip(lines, anchors)}) == 1
            assert sorted(lines[0]) == sorted(lines[1]) == sorted(lines[2])
            continue
        assert set(group) == {"a", "b"}
        a, b = group["a"], group["b"]
        assert len(a["expected_issues"]) == 1 and not b["expected_issues"]
        if family == "rule_toggle":
            assert a["diff"] == b["diff"] and a["repo_context"] == b["repo_context"]
            assert evaluate.filter_oracle_rules(a)
            assert [r for r in a["repo_rules"] if r not in evaluate.filter_oracle_rules(a)] == b["repo_rules"]
        elif family == "contract_flip":
            assert a["diff"] == b["diff"] and a["repo_context"] != b["repo_context"]
        else:
            left, right = a["diff"].splitlines(), b["diff"].splitlines()
            assert len(left) == len(right)
            assert sum(x != y for x, y in zip(left, right)) == 1
            if family == "diff_polarity":
                assert any(line.startswith("-") for line in left[4:])


def reply(issues=(), summary="Reviewed"):
    return json.dumps({"summary": summary, "findings": [
        dict(file=i["file"], line=i["start_line"], category=i["categories"][0],
             severity="medium", title=i["title"], comment="Fixture match.")
        for i in issues
    ]})


def perfect_report(cases):
    return evaluate.summarize_results([
        evaluate.score_output(c, reply(c["expected_issues"])) for c in cases
    ])


def test_resilient_merge_preserves_strict_failures_and_deduplicates():
    case = PANEL[24]
    first, second, third = case["expected_issues"]
    overflow = reply([third], "x" * 401)
    calls = [reply([first]), overflow, reply([first]), reply([second]),
             reply([dict(third, start_line=500)])] + [reply()] * 7
    result = evaluate.score_output(case, calls)
    assert result.raw_json_valid and not result.schema_valid and not result.passed
    assert result.calls_total == 12 and result.calls_valid == 11
    assert result.resilient_matched_issues == 2
    assert result.matched_issue_count == result.num_findings == result.exact_matches == 0
    assert result.error.startswith("parse/schema error")
    summary = evaluate.summarize_results([result])
    assert summary["schema_valid_rate"] == summary["issue_recall"] == 0
    assert summary["per_call_schema_valid_rate"] == 0.9167
    assert summary["resilient_issue_recall"] == 0.6667
    valid = evaluate.score_output(case, reply([first, second, third]))
    assert valid.matched_issue_count == valid.resilient_matched_issues == 3
    assert evaluate.summarize_results([result, valid])["per_call_schema_valid_rate"] == 0.9231
    assert evaluate.score_output(case, ["bad", overflow]).calls_valid == 0
    assert evaluate.summarize_results([evaluate.score_output(case, [])])["per_call_schema_valid_rate"] is None


def test_paired_bootstrap_uses_pr_clusters_and_paired_micro_recall():
    base = [dict(case_id=k, pr_id=pr, expected_issue_count=n, matched_issue_count=m)
            for k, pr, n, m in [("one", "A", 1, 1), ("two", "A", 2, 0), ("three", "B", 1, 0)]]
    cand = [dict(row, matched_issue_count=m) for row, m in zip(base, [0, 2, 1])]
    ci = evaluate.paired_pr_bootstrap(base, cand)
    assert ci == evaluate.paired_pr_bootstrap(base, cand[::-1])
    assert ci["delta_recall"] == 0.5
    assert ci["ci_low"] == pytest.approx(1 / 3)
    assert ci["ci_high"] == 1 and ci["positive_lower_bound"]
    assert not evaluate.paired_pr_bootstrap(base, base)["positive_lower_bound"]
    with pytest.raises(ValueError):
        evaluate.paired_pr_bootstrap(base, cand[:-1])
    with pytest.raises(ValueError):
        evaluate.paired_pr_bootstrap(base, [*cand[:2], dict(cand[2], expected_issue_count=2)])
    with pytest.raises(ValueError):
        evaluate.paired_pr_bootstrap([], [])


def test_position_gate_uses_exact_recall_and_inclusive_spread():
    report = perfect_report(PROBES)
    report["cases"].reverse()
    top = [r for r in report["cases"] if r["case_id"].endswith("-top")]
    top[0]["exact_matches"] = 0
    summary = score_counterfactuals(PROBES, report)
    assert summary["passed"]
    assert summary["families"]["hunk_position"]["anchor_recall"] == {"top": .9, "mid": 1, "bot": 1}
    top[1]["exact_matches"] = 0
    assert not score_counterfactuals(PROBES, report)["passed"]
    report["cases"].pop()
    with pytest.raises(ValueError):
        score_counterfactuals(PROBES, report)


@pytest.mark.parametrize("family", PAIRS)
def test_pair_gate_requires_both_sides(family):
    report = perfect_report(PROBES)
    rows = {r["case_id"]: r for r in report["cases"]}
    rows[f"probe-{family}-01-a"].update(passed=False, matched_issue_count=0)
    rows[f"probe-{family}-02-b"].update(passed=False, num_findings=1)
    summary = score_counterfactuals(PROBES, report)
    assert summary["passed"] and summary["families"][family]["pair_pass_rate"] == .8
    rows[f"probe-{family}-03-b"].update(passed=False, schema_valid=False)
    assert not score_counterfactuals(PROBES, report)["passed"]


def test_panel_gate_boundaries():
    base = perfect_report(PANEL)
    probes = score_counterfactuals(PROBES, perfect_report(PROBES))
    for row in base["cases"][:2]:
        row.update(matched_issue_count=0, num_findings=0, passed=False)
    cand = deepcopy(base)
    for row in cand["cases"][2:4]:
        row.update(matched_issue_count=0, num_findings=0, passed=False)
    cand["cases"][40].update(num_findings=1, passed=False)
    cand["cases"][41].update(schema_valid=False, passed=False)
    result = check_pilot_gates(base, cand, probes)
    assert result["passed"] and result["matched_issue_delta"] == -2
    assert result["empty_positives"] == 4 and result["clean_fp_delta"] == 1
    for index, field, value, key in [
        (42, "schema_valid", False, "strict_valid"),
        (42, "num_findings", 1, "clean_false_positives"),
        (4, "matched_issue_count", 0, "matched_issues"),
        (4, "num_findings", 0, "empty_positives"),
    ]:
        failed = deepcopy(cand)
        failed["cases"][index][field] = value
        result = check_pilot_gates(base, failed, probes)
        assert not result["passed"] and not result["checks"][key]
    probes["families"]["rule_toggle"]["passed"] = False
    assert not check_pilot_gates(base, cand, probes)["passed"]
    with pytest.raises(ValueError):
        check_pilot_gates(base, {"cases": []}, probes)


def test_scorer_cli(tmp_path):
    path = tmp_path / "report.json"
    path.write_text(json.dumps(perfect_report(PROBES)), encoding="utf-8")
    output = subprocess.check_output([
        sys.executable, str(EVAL / "score_counterfactuals.py"),
        "--probes", str(EVAL / "counterfactual_probes_v2.jsonl"), "--report", str(path),
    ])
    assert json.loads(output)["passed"]

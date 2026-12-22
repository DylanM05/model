"""Score the fixed v2 probes and compare strict pilot panel results."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

POSITIONS = ("top", "mid", "bot")
PAIRS = ("diff_polarity", "rule_toggle", "contract_flip", "minimal_repair")
FAMILIES = ("hunk_position", *PAIRS)


def _results(report):
    rows = report["cases"]
    by_id = {row["case_id"]: row for row in rows}
    if len(by_id) != len(rows):
        raise ValueError("Duplicate case IDs in report")
    return by_id


def score_counterfactuals(probes: list[dict], report: dict) -> dict:
    """Join by ID, requiring a complete report and complete pairs or triples."""
    rows = _results(report)
    if len(rows) != len(probes) or rows.keys() != {p["id"] for p in probes}:
        raise ValueError("Report and probe IDs must match exactly")
    groups = {name: defaultdict(dict) for name in FAMILIES}
    for probe in probes:
        family, variant = probe["probe_family"], probe["variant"]
        if family not in groups:
            raise ValueError(f"Unknown family: {family}")
        group = groups[family][probe["pair_id"]]
        row = rows[probe["id"]]
        positive = family == "hunk_position" or variant == "a"
        if (variant in group or probe["expect_findings"] != positive
                or row["expected_issue_count"] != int(positive)):
            raise ValueError(f"Inconsistent variant or label: {probe['id']}")
        group[variant] = row

    families = {}
    for name, pairs in groups.items():
        variants = set(POSITIONS if name == "hunk_position" else ("a", "b"))
        if len(pairs) < 10 or any(pair.keys() != variants for pair in pairs.values()):
            raise ValueError(f"Require at least ten complete groups in {name}")
        if name == "hunk_position":
            hits = {
                pos: sum(p[pos]["schema_valid"] and p[pos]["exact_matches"] == 1
                         for p in pairs.values())
                for pos in POSITIONS
            }
            spread = max(hits.values()) - min(hits.values())
            families[name] = {
                "triples": len(pairs),
                "anchor_recall": {k: v / len(pairs) for k, v in hits.items()},
                "spread": spread / len(pairs),
                "passed": 10 * spread <= len(pairs),
            }
        else:
            passed = sum(
                p["a"]["passed"] and p["a"]["matched_issue_count"] == 1
                and p["b"]["schema_valid"] and p["b"]["num_findings"] == 0
                for p in pairs.values()
            )
            families[name] = {
                "pairs": len(pairs), "passed_pairs": passed,
                "pair_pass_rate": passed / len(pairs), "passed": 5 * passed >= 4 * len(pairs),
            }
    return {"families": families, "passed": all(f["passed"] for f in families.values())}


def check_pilot_gates(base_panel_report, cand_panel_report, probe_summary) -> dict:
    """Count cases and strict matches directly, avoiding rounded report rates.

    Covers the 60-case panel and probes only. Smoke and compute budgets need
    separate evidence. The council's two-finding margin is an absolute count.
    """
    base, cand = _results(base_panel_report), _results(cand_panel_report)
    if (base.keys() != cand.keys() or len(cand) != 60
            or any(base[k]["expected_issue_count"] != r["expected_issue_count"]
                   for k, r in cand.items())):
        raise ValueError("Require paired results on the same 60 panel cases")
    positives = [r for r in cand.values() if r["expected_issue_count"]]
    if len(positives) != 40 or sum(r["expected_issue_count"] == 1 for r in positives) != 20:
        raise ValueError("Require 20 single, 20 multi and 20 clean cases")

    def matched(rows):
        return sum(r["matched_issue_count"] for r in rows.values())

    def false_positives(rows):
        return sum(r["num_findings"] > 0 for r in rows.values() if not r["expected_issue_count"])

    valid = sum(r["schema_valid"] for r in cand.values())
    empty = sum(r["schema_valid"] and not r["num_findings"] for r in positives)
    delta = matched(cand) - matched(base)
    fp_delta = false_positives(cand) - false_positives(base)
    checks = {
        "strict_valid": valid >= 59,
        "empty_positives": empty <= 4,
        "matched_issues": delta >= -2,
        "clean_false_positives": fp_delta <= 1,
        **{name: probe_summary["families"][name]["passed"] for name in FAMILIES},
    }
    return {
        "passed": all(checks.values()), "checks": checks,
        "strict_valid": valid, "empty_positives": empty,
        "matched_issue_delta": delta, "clean_fp_delta": fp_delta,
    }


def main(argv: list[str] | None = None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probes", type=Path, default=Path(__file__).with_name("counterfactual_probes_v2.jsonl"))
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--base-panel", type=Path, default=None)
    parser.add_argument("--cand-panel", type=Path, default=None)
    args = parser.parse_args(argv)
    probes = [json.loads(line) for line in args.probes.read_text(encoding="utf-8").splitlines() if line.strip()]
    report = json.loads(args.report.read_text(encoding="utf-8"))
    probe_summary = score_counterfactuals(probes, report)
    if args.base_panel and args.cand_panel:
        base_panel = json.loads(args.base_panel.read_text(encoding="utf-8"))
        cand_panel = json.loads(args.cand_panel.read_text(encoding="utf-8"))
        out = {
            "probes": probe_summary,
            "pilot_gates": check_pilot_gates(base_panel, cand_panel, probe_summary),
        }
        print(json.dumps(out, indent=2))
        return
    print(json.dumps(probe_summary, indent=2))


if __name__ == "__main__":
    main()

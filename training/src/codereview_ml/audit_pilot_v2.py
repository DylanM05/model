"""Audit the literal training wire format without relying on builder annotations."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

from jsonschema import Draft202012Validator
from pydantic import ValidationError

from .paths import load_system_prompt
from .schema import CodeReviewOutput, load_json_schema

SIZES = {"train": 800, "val": 100}
MIX = {"regression": .35, "clean": .22, "contract": .20, "security": .13, "rule": .10}
QODO = {"ghost", "cal.com", "firefox-ios", "redis", "aspnetcore", "dify", "prefect", "tauri"}
FIELDS = {"source", "license", "repo_family", "stratum", "verification", "split", "prompt_type"}
HUNK = re.compile(r"@@ -(\d+),(\d+) \+(\d+),(\d+) @@.*")
LINE = re.compile(r"L(\d+) +\| ([+ ])(.*)")
VALIDATOR = Draft202012Validator(load_json_schema())


def unique_object(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("Duplicate JSON field")
    return obj


def parse_diff(user):
    _, marker, diff = user.rpartition("\nDiff:\n```diff\n")
    if not marker or not diff.endswith("\n```"):
        raise ValueError("Missing numbered diff")
    diff = diff[:-4]
    path = None
    hunks = []
    locations = {}
    new_count = old_count = 0
    for raw in diff.splitlines():
        if raw.startswith("=== File: ") and raw.endswith(" ==="):
            if old_count or new_count:
                raise ValueError("Incomplete previous file")
            path = raw[10:-4]
        elif match := HUNK.fullmatch(raw):
            if old_count or new_count or not path:
                raise ValueError("Invalid hunk boundary")
            _, old_count, number, new_count = map(int, match.groups())
            hunks.append([])
        elif raw.startswith("       | -"):
            old_count -= 1
        elif match := LINE.fullmatch(raw):
            anchor = path, int(match[1])
            if not hunks or anchor in locations or number != anchor[1]:
                raise ValueError("Invalid numbered line")
            locations[anchor] = (hunks[-1], len(hunks[-1]))
            hunks[-1].append(match[2])
            number += 1
            new_count -= 1
            if match[2] == " ":
                old_count -= 1
        else:
            raise ValueError("Unrecognized annotated line")
        if min(new_count, old_count) < 0:
            raise ValueError("Invalid hunk count")
    if new_count or old_count or not hunks or not all(hunks):
        raise ValueError("Invalid hunk length")
    return diff, hunks, locations


def ratio(n, d):
    return round(n / d, 6) if d else 0.0


def audit_split(path, split, expected):
    families, hashes, qodo = set(), set(), set()
    errors = []
    stats = Counter()
    categories, strata, rules = Counter(), Counter(), Counter()
    openings = {field: Counter() for field in ("title", "comment", "summary")}
    quartiles = [0] * 4
    lengths = {"clean": [], "positive": []}
    endings = {"clean": [], "positive": []}
    last = {"clean": [], "positive": []}
    system = load_system_prompt()
    lines = path.read_text(encoding="utf-8").splitlines() if path.is_file() else []
    n = len(lines)
    for i, raw in enumerate(lines, 1):
        stats["max_chars"] = max(stats["max_chars"], len(raw))
        try:
            row = json.loads(raw, object_pairs_hook=unique_object)
            messages = row["messages"]
            if [m["role"] for m in messages] != ["system", "user", "assistant"] or messages[0]["content"] != system:
                raise ValueError("Chat format or system prompt")
            user = messages[1]["content"]
            answer = json.loads(messages[2]["content"], object_pairs_hook=unique_object)
            if list(answer) != ["findings", "summary"] or not VALIDATOR.is_valid(answer):
                raise ValueError("Schema or output key order")
            CodeReviewOutput.model_validate(answer, strict=True)
            stats["schema_valid"] += 1
            findings = answer["findings"]
            clean = not findings
            group = "clean" if clean else "positive"
            stats[group] += 1
            stats["multi"] += len(findings) > 1
            stats["too_many"] += len(findings) > 3
            stats["max_summary_chars"] = max(stats["max_summary_chars"], len(answer["summary"]))
            openings["summary"][" ".join(answer["summary"].lower().split()[:3])] += 1
            diff, hunks, locations = parse_diff(user)
            hashes.add(hashlib.sha256(diff.encode()).hexdigest())
            lengths[group].append(len(diff))
            endings[group].extend(h[-1] == "+" for h in hunks)
            last[group].append(hunks[-1][-1] == "+")
            cross = user.startswith("Review only cross-file contracts.")
            stats["cross_file"] += cross
            if cross:
                stats["repo_map"] += ("Repository context:\n### Architecture map\n" in user
                                      and len({file for file, _ in locations}) >= 2)
            elif not user.startswith("Review only the file in this diff ("):
                raise ValueError("Unknown prompt type")
            p = row.get("provenance") or {}
            family = p.get("repo_family", "").strip().casefold().replace("\\", "/").strip("/")
            families.add(family)
            for part in family.split("/"):
                if part.removesuffix(".git") in QODO:
                    qodo.add(family)
            stratum = p.get("stratum", "")
            strata[stratum] += 1
            if (all(isinstance(p.get(k), str) and p[k].strip() for k in FIELDS)
                    and family and stratum in MIX and p["split"] == split and p.get("is_clean") is clean
                    and p["prompt_type"] == ("cross_file" if cross else "file")
                    and (stratum == "rule" or clean == (stratum == "clean"))):
                stats["provenance"] += 1
            if "\nRepository rules:\n" in user:
                rules[stratum] += 1
                block = user.split("\nRepository rules:\n")[1].split("\n\n")[0].splitlines()
                if not 8 <= len(set(block)) <= 25 + (stratum == "rule"):
                    stats["invalid_rules"] += 1
            seen = set()
            for finding in findings:
                for field in ("title", "comment"):
                    openings[field][" ".join(finding[field].lower().split()[:3])] += 1
                categories[finding["category"]] += 1
                anchor = finding["file"], finding["line"]
                if anchor in seen:
                    stats["overlap"] += 1
                seen.add(anchor)
                if anchor not in locations:
                    continue
                hunk, index = locations[anchor]
                stats["grounded"] += 1
                stats["added"] += hunk[index] == "+"
                trailing = len(hunk) - index - 1
                stats["terminal"] += trailing == 0
                stats["trailing"] += 3 <= trailing <= 18
                quartiles[int((index + .5) * 4 / len(hunk))] += 1
        except (ValueError, TypeError, KeyError, AttributeError, IndexError, ValidationError) as exc:
            errors.append(f"{split}:{i} {str(exc)[:120]}")

    total = sum(categories.values())
    def means(groups):
        return {k: ratio(sum(vals), len(vals)) for k, vals in groups.items()}
    def gap(groups):
        return abs(groups["clean"] - groups["positive"])

    plus = means(endings)
    final_plus = means(last)
    chars = means(lengths)
    repeats = {k: ratio(max(v.values(), default=0), sum(v.values())) for k, v in openings.items()}
    gates = {
        "count": n == expected,
        "strata": all(abs(ratio(strata[k], n) - v) <= .030001 for k, v in MIX.items()),
        "chat_and_schema": stats["schema_valid"] == n and not errors,
        "provenance": stats["provenance"] == n,
        "size": stats["max_chars"] < 6500,
        "prompts": abs(ratio(stats["cross_file"], n) - .30) <= .030001,
        "repo_map": stats["repo_map"] == stats["cross_file"],
        "grounding": stats["grounded"] == stats["added"] == total > 0 and not stats["overlap"],
        "terminal": ratio(stats["terminal"], total) <= .15,
        "trailing": stats["trailing"] == total,
        "quartiles": all(.10 <= ratio(q, total) <= .40 for q in quartiles),
        "endings": gap(plus) <= .100001,
        "diff_lengths": gap(chars) <= .25 * max(chars.values()),
        "clean": .20 <= ratio(stats["clean"], n) <= .30,
        "multiplicity": .20 <= ratio(stats["multi"], stats["positive"]) <= .35 and not stats["too_many"],
        "categories": max(categories.values(), default=0) <= .45 * total,
        "rules": not stats["invalid_rules"] and rules["rule"] == strata["rule"]
                 and all(.35 <= ratio(rules[k], strata[k]) <= .65 for k in MIX if k != "rule"),
        "openings": max(repeats.values()) <= .05,
        "qodo": not qodo,
    }
    metrics = dict(calls=n, strata=dict(strata), valid_outputs=stats["schema_valid"],
                   complete_provenance=stats["provenance"], file_calls=n-stats["cross_file"],
                   cross_file_calls=stats["cross_file"], repo_map_calls=stats["repo_map"],
                   positive_calls=stats["positive"], empty_calls=stats["clean"], empty_rate=ratio(stats["clean"], n),
                   findings=total, grounded=stats["grounded"], added=stats["added"],
                   terminal_rate=ratio(stats["terminal"], total), terminal=stats["terminal"],
                   trailing_3_to_18=stats["trailing"], quartiles=quartiles, plus_ending_rate=plus,
                   ending_gap=round(gap(plus), 6), final_plus_rate=final_plus, mean_diff_chars=chars,
                   multi_calls=stats["multi"], multi_rate=ratio(stats["multi"], stats["positive"]),
                   categories=dict(categories), rules_by_stratum=dict(rules), max_opening_rates=repeats,
                   max_chars=stats["max_chars"], max_summary_chars=stats["max_summary_chars"],
                   repo_families=len(families), unique_diffs=len(hashes), qodo=sorted(qodo),
                   errors=errors[:10], gates=gates)
    return metrics, families, hashes


def audit(data_dir: Path, *, sizes=None):
    sizes = SIZES if sizes is None else sizes
    train, tf, th = audit_split(data_dir / "train.jsonl", "train", sizes["train"])
    val, vf, vh = audit_split(data_dir / "val.jsonl", "val", sizes["val"])
    failures = [f"{split}.{k}" for split, metrics in [("train", train), ("val", val)]
                for k, ok in metrics["gates"].items() if not ok]
    overlap = dict(repo_family=sorted(tf & vf), diff_hash=sorted(th & vh))
    failures.extend(k for k, v in overlap.items() if v)
    report = dict(passed=not failures, failures=failures, overlap=overlap, train=train, val=val)
    (data_dir / "audit_report.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n",
                                                 encoding="utf-8", newline="\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/pilot_v2"))
    report = audit(parser.parse_args().data_dir)
    for split in SIZES:
        m = report[split]
        print(f"{split}: {m['calls']} calls, {m['grounded']}/{m['findings']} grounded, "
              f"empty {m['empty_rate']:.1%}, multi {m['multi_rate']:.1%}, "
              f"terminal {m['terminal_rate']:.1%}, ending gap {m['ending_gap']:.1%}")
    if not report["passed"]:
        print("FAIL: " + ", ".join(report["failures"]))
        raise SystemExit(1)
    print("PASS: all gates, disjoint families and diffs")


if __name__ == "__main__":
    main()

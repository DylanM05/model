"""Audit v2 from chat messages, offline, with all pilot and evaluation exclusions."""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from .audit_pilot_v2 import LINE, QODO, VALIDATOR, parse_diff, ratio, unique_object
from .corpus_v2_sources import LANG, NOTICE_HASHES, ORIGINS, digest, license_ok
from .diff_formatter import annotate_unified_diff, build_cross_file_user_prompt, build_file_review_user_prompt
from .paths import load_system_prompt, repo_root
from .schema import CodeReviewOutput

SIZES = {"train": 3000, "val": 300}
MIX = {"regression": .30, "clean": .25, "contract": .18, "rule": .15, "security": .12}
REFERENCES = [
    "data/pilot_v2/train.jsonl", "data/pilot_v2/val.jsonl", "eval/pilot_panel_v2.jsonl",
    "eval/counterfactual_probes_v2.jsonl", "eval/sample_cases.jsonl",
    "data/eval/qodo_dev.jsonl", "data/eval/qodo_release.jsonl",
]
FIELDS = {"repo_family", "language", "source", "license", "verification", "split", "stratum", "prompt_type"}


def normalize(name):
    return name.strip().lower().replace("\\", "/").strip("/").removesuffix(".git")


def identity(row, diff):
    p = row.get("provenance", row)
    family = normalize(p.get("repo_family", ""))
    repo = normalize(p.get("repo", "")).split("/")[-1]
    return family, repo, digest(diff)


def exclusions(root):
    references, missing = set(), []
    for name in REFERENCES:
        path = root / name
        if not path.exists() or not path.stat().st_size:
            missing.append(name)
            continue
        with path.open(encoding="utf-8") as lines:
            for raw in lines:
                row = json.loads(raw)
                if "messages" in row:
                    diff = parse_diff(row["messages"][1]["content"])[0]
                else:
                    diff = annotate_unified_diff(row["diff"]).text
                references.add(identity(row, diff))
    return references, missing


def overlap(left, right):
    return {key: sorted(({r[i] for r in left} & {r[i] for r in right}) - {""})
            for i, key in enumerate(("repo_family", "source_repo", "diff_hash"))}


def wire(user, diff, lang):
    """Round trip the numbered patch through the production prompt formatters."""
    paths, patch = [], []
    for raw in diff.splitlines():
        if raw.startswith("=== File: "):
            path = raw[10:-4]
            paths.append(path)
            patch.extend([f"diff --git a/{path} b/{path}", f"--- a/{path}", f"+++ b/{path}"])
        elif match := LINE.fullmatch(raw):
            patch.append(match[2] + match[3])
        elif raw.startswith("       | -"):
            patch.append(raw[9:])
        else:
            patch.append(raw)
    header = user.rpartition("\nDiff:\n")[0].strip()
    header, _, ctx = header.partition("\n\nRepository context:\n")
    _, _, block = header.partition("\n\nRepository rules:\n")
    rules = [s.removeprefix("- ") for s in block.splitlines()]
    cross = user.startswith("Review only cross-file contracts.")
    kwargs = dict(changed_files=paths, language=lang, repo_context=ctx, repo_rules=rules)
    raw = "\n".join(patch) + "\n"
    rebuilt = (build_cross_file_user_prompt(raw, **kwargs) if cross else
               build_file_review_user_prompt(raw, file_path=paths[0], **kwargs))
    if rebuilt != user or len(set(paths)) != len(paths) or cross != (len(paths) >= 2):
        raise ValueError("Serving prompt mismatch")
    ext = paths[0].rsplit(".", 1)[-1]
    if LANG.get(ext) != lang or any(not p.endswith("." + ext) for p in paths):
        raise ValueError("Language mismatch")
    return ext, cross, paths, ctx, rules


def upstream_patch(diff, findings):
    """Undo exactly one renamed identifier and check the resulting upstream hash."""
    finding, = findings
    original = finding["suggestion"]
    lines = diff.splitlines()
    for i, raw in enumerate(lines):
        match = LINE.fullmatch(raw)
        if match and match[2] == "+" and int(match[1]) == finding["line"]:
            before = re.split(r"(\b\w+\b)", original)
            after = re.split(r"(\b\w+\b)", match[3])
            changes = [j for j, (x, y) in enumerate(zip(before, after)) if x != y]
            if len(before) == len(after) and len(changes) == 1 and changes[0] % 2:
                lines[i] = raw[:match.start(3)] + original
                return digest("\n".join(lines))
    raise ValueError("Expected a single forward identifier mutation")


def audit_split(path, split, notices):
    system = load_system_prompt()
    errors, identities = [], set()
    stats, strata, languages, empty = Counter(), Counter(), Counter(), Counter()
    counts, modes, repos, licenses = Counter(), Counter(), Counter(), Counter()
    oss_clean, oss_positive, oss_rules = Counter(), Counter(), Counter()
    quartiles = [0] * 4
    ends, final, lengths = defaultdict(list), defaultdict(list), defaultdict(list)
    rule_pairs = defaultdict(list)
    families = defaultdict(list)
    rows = path.read_text(encoding="utf-8").splitlines() if path.is_file() else []
    commits = set()
    categories = Counter()
    n = len(rows)
    for i, raw in enumerate(rows, 1):
        try:
            row = json.loads(raw, object_pairs_hook=unique_object)
            msgs = row["messages"]
            if [m["role"] for m in msgs] != ["system", "user", "assistant"] or msgs[0]["content"] != system:
                raise ValueError("Unexpected chat format")
            size = sum(len(m["content"].encode()) for m in msgs)
            stats["max_message_bytes"] = max(stats["max_message_bytes"], size)
            stats["max_chars"] = max(stats["max_chars"], len(raw))
            stats["max_answer_bytes"] = max(stats["max_answer_bytes"], len(msgs[2]["content"].encode()))
            user = msgs[1]["content"]
            answer = json.loads(msgs[2]["content"], object_pairs_hook=unique_object)
            if list(answer) != ["findings", "summary"] or not VALIDATOR.is_valid(answer):
                raise ValueError("Strict schema or key order")
            CodeReviewOutput.model_validate(answer, strict=True)
            stats["valid_outputs"] += 1
            stats["max_summary_chars"] = max(stats["max_summary_chars"], len(answer["summary"]))
            findings = answer["findings"]
            clean = not findings
            group = "clean" if clean else "positive"
            stats[group] += 1
            stats["multi"] += len(findings) > 1
            stats["findings"] += len(findings)
            diff, hunks, locations = parse_diff(user)
            family, repo, sha = identity(row, diff)
            identities.add((family, repo, sha))
            stats["qodo"] += any(part.removesuffix(".git") in QODO for part in [repo, *family.split("/")])
            p = row["provenance"]
            if not all(isinstance(p.get(k), str) and p[k].strip() for k in FIELDS):
                raise ValueError("Missing provenance")
            lang, kind, source = p["language"], p["stratum"], p["source"]
            ext, cross, paths, ctx, rules = wire(user, diff, lang)
            if (not family or p["split"] != split or kind not in MIX or p["is_clean"] is not clean
                    or p["prompt_type"] != ("cross_file" if cross else "file")
                    or (kind != "rule" and clean != (kind == "clean")) or (kind == "contract" and not cross)):
                raise ValueError("Inconsistent provenance")
            stats["cross_file"] += cross
            if ctx:
                valid = (re.match(r"### Architecture map\nIndexed (\d+) source files:\n", ctx)
                         and all(f"- {name}" in ctx for name in paths))
                if valid:
                    stats["cross_maps" if cross else "file_maps"] += 1
                else:
                    stats["invalid_context"] += 1
            if digest(ctx) != p.get("context_sha256"):
                stats["invalid_context"] += 1
            languages[lang] += 1
            empty[lang] += clean
            strata[kind] += 1
            counts[source] += 1
            stats["multi_regression"] += kind == "regression" and len(findings) > 1
            stats["multi_hunk"] += len(hunks) >= 2
            stats["compatible"] += clean and cross
            ends[group].extend(h[-1] == "+" for h in hunks)
            final[group].append(hunks[-1][-1] == "+")
            lengths[group].append(len(diff))
            if kind == "rule":
                mode = p.get("mode")
                modes[mode] += 1
                if (mode not in ("on", "off", "compliant") or (mode == "on") == clean
                        or not p.get("policy") or (p["policy"] in rules) != (mode != "off")
                        or not 8 <= len(set(rules)) - int(mode != "off") <= 25 or len(set(rules)) != len(rules)):
                    stats["bad_rules"] += 1
                if mode != "compliant":
                    rule_pairs[sha].append((mode, set(rules)))
            if source == "oss":
                origin = ORIGINS[split][ext]
                notice_id = p["license_sha256"]
                notice = notices.get(notice_id, "")
                if (p["repo"] != origin.repo or family != normalize(origin.repo)
                        or p["license"] != origin.spdx or digest(notice) != notice_id
                        or notice_id not in NOTICE_HASHES[origin.repo]
                        or not license_ok(notice, origin.spdx)
                        or not all(re.fullmatch("[a-f0-9]{40}", p[k]) for k in ("commit", "blob"))):
                    stats["bad_license"] += 1
                expected_sha = upstream_patch(diff, findings) if kind == "regression" else sha
                if (p["upstream_diff_sha256"] != expected_sha
                        or p["verification"] != {"clean": "git:forward+syntax", "rule": "ast:call-policy",
                                                "regression": "ast:unbound-reference"}[kind]):
                    raise ValueError("Unexpected OSS mutation")
                repos[p["repo"]] += 1
                commits.add((p["repo"], p["commit"]))
                licenses[p["license"]] += 1
                oss_clean[lang] += kind == "clean" and len(hunks) >= 2
                oss_positive[lang] += kind == "regression"
                oss_rules[lang] += kind == "rule" and not clean
            elif source == "programmatic":
                engine = "ast-policy" if kind == "rule" else {"py": "python", "ts": "node", "rs": "rustc", "go": "go"}[ext]
                if repo or p["license"] != "N/A (original fixtures)" or not p["verification"].startswith(engine + ":"):
                    raise ValueError("Unexpected fixture source")
                families[family].append((clean, kind, p["verification"], sha))
            else:
                raise ValueError("Unknown source")
            stats["complete_provenance"] += 1
            seen = set()
            for f in findings:
                categories[f["category"]] += 1
                anchor = f["file"], f["line"]
                if anchor in seen or anchor not in locations:
                    continue
                seen.add(anchor)
                hunk, index = locations[anchor]
                stats["grounded"] += 1
                stats["added"] += hunk[index] == "+"
                stats["terminal"] += index == len(hunk)-1
                quartiles[int((index + .5)*4/len(hunk))] += 1
        except (ValueError, KeyError, IndexError, TypeError, AttributeError) as exc:
            errors.append(f"{split}:{i} {str(exc)[:150]}")

    def mean(groups):
        return {k: ratio(sum(groups[k]), len(groups[k])) for k in ("positive", "clean")}

    def gap(rates):
        return round(abs(rates["positive"] - rates["clean"]), 6)

    def balanced(counter):
        return all((.12 if lang == "Go" else .22) <= ratio(counter[lang], sum(counter.values())) <= .35
                   for lang in LANG.values())

    for pair in rule_pairs.values():
        by_mode = dict(pair)
        if "off" in by_mode and (len(pair) != 2 or "on" not in by_mode or
                                not by_mode["off"] < by_mode["on"] or
                                len(by_mode["on"] - by_mode["off"]) != 1):
            stats["bad_rules"] += 1
    for group in families.values():
        if any(c for c, *_ in group):
            if len(group) != 2 or sum(c for c, *_ in group) != 1 or group[0][2] != group[1][2]:
                stats["bad_twins"] += 1
            else:
                stats["repair_pairs"] += all(kind != "rule" for _, kind, *_ in group)
    plus, last = mean(ends), mean(final)
    total = stats["findings"]
    file_calls = n - stats["cross_file"]
    multi = ratio(stats["multi"], stats["positive"])
    multi_reg = ratio(stats["multi_regression"], strata["regression"])
    empty_rate = ratio(stats["clean"], n)
    unique_diffs = len({r[2] for r in identities})
    gates = {
        "count": n == SIZES[split],
        "strata": all(abs(ratio(strata[k], n) - target) <= .020001 for k, target in MIX.items()),
        "schema_and_wire": stats["valid_outputs"] == n and not errors and stats["max_summary_chars"] <= 400,
        "provenance": stats["complete_provenance"] == n,
        "grounding": stats["added"] == stats["grounded"] == total > 0,
        "language_total": balanced(languages),
        "language_clean": balanced(empty),
        "clean": .28 <= empty_rate <= .33,
        "oss_share": .25 <= ratio(counts["oss"], n) <= .40,
        "licenses": not stats["bad_license"],
        "oss_coverage": all(oss_clean[k] and oss_positive[k] and oss_rules[k] for k in LANG.values()),
        "cross_file": .28 <= ratio(stats["cross_file"], n) <= .32 and stats["compatible"] > 0,
        "repo_map": stats["cross_maps"] == stats["cross_file"] and not stats["invalid_context"],
        "file_map": .40 <= ratio(stats["file_maps"], file_calls) <= .50,
        "rules": (not stats["bad_rules"] and all(modes[k] for k in ("on", "off", "compliant"))
                  and modes["on"] == modes["off"] + modes["compliant"]),
        "twins": stats["repair_pairs"] >= .10*n and not stats["bad_twins"],
        "duplicate_diffs_only_for_rules": unique_diffs == n - modes["off"],
        "multi_hunk": stats["multi_hunk"] >= .8*n,
        "multiplicity": .25 <= multi <= .30 and .25 <= multi_reg <= .30,
        "terminal": ratio(stats["terminal"], total) <= .02,
        "quartiles": all(.18 <= ratio(q, total) <= .32 for q in quartiles),
        "endings": max(gap(plus), gap(last)) <= .04,
        # Byte-level BPE fallback cannot exceed one token per UTF-8 byte.
        # Reserve at least 692 further tokens for chat-template wrappers.
        "size": stats["max_message_bytes"] <= 7500 and stats["max_answer_bytes"] <= 1450,
        "qodo": not stats["qodo"],
    }
    return dict(calls=n, strata=dict(strata), language_total=dict(languages), language_clean=dict(empty),
                sources=dict(counts), repos=dict(repos), licenses=dict(licenses), oss_clean_multi_hunk=dict(oss_clean),
                oss_regressions=dict(oss_positive), oss_rule_positives=dict(oss_rules), rule_modes=dict(modes),
                file_calls=file_calls, empty_rate=empty_rate, multi_rate=multi, regression_multi_rate=multi_reg,
                quartiles=quartiles, quartile_rates=[ratio(q, total) for q in quartiles],
                terminal_rate=ratio(stats["terminal"], total), plus_ending_rate=plus, ending_gap=gap(plus),
                final_plus_rate=last, final_gap=gap(last), mean_diff_chars=mean(lengths),
                unique_diffs=unique_diffs, repo_families=len({r[0] for r in identities}),
                oss_commits=len(commits), categories=dict(categories),
                gates=gates, errors=errors[:10], **stats), identities


def audit(data_dir: Path, *, root=None):
    exclusions_set, missing = exclusions(root or repo_root())
    try:
        notices = json.loads((data_dir / "licenses.json").read_text(encoding="utf-8"),
                             object_pairs_hook=unique_object)
    except (OSError, ValueError):
        notices = {}
    train, t = audit_split(data_dir / "train.jsonl", "train", notices)
    val, v = audit_split(data_dir / "val.jsonl", "val", notices)
    splits = overlap(t, v)
    held_out = overlap(t | v, exclusions_set)
    failures = [f"{split}.{gate}" for split, metrics in [("train", train), ("val", val)]
                for gate, passed in metrics["gates"].items() if not passed]
    failures.extend(k for k, matches in splits.items() if matches)
    failures.extend("excluded." + k for k, matches in held_out.items() if matches)
    if missing:
        failures.append("missing_references")
    report = dict(passed=not failures, failures=failures, train=train, val=val, overlap=splits,
                  excluded_overlap=held_out, missing_references=missing, references=REFERENCES)
    (data_dir / "audit_report.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n",
                                                 encoding="utf-8", newline="\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=repo_root() / "data/corpus_v2")
    report = audit(parser.parse_args().data_dir)
    for split in SIZES:
        m = report[split]
        print(f"{split}: {m['calls']} calls, empty {m['empty_rate']:.1%}, multi {m['multi_rate']:.1%}, "
              f"terminal {m['terminal_rate']:.1%}, ending gap {m['ending_gap']:.1%}")
    if not report["passed"]:
        raise SystemExit("FAIL: " + ", ".join(report["failures"]))
    print("PASS: all gates and exclusions")


if __name__ == "__main__":
    main()

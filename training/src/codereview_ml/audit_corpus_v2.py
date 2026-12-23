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
MIX = {"regression": .353333, "clean": .186667, "contract": .18, "rule": .16, "security": .12}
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


def valid_edit(kind, original, changed):
    """Check a single mutation independently of the builder's tree-sitter traversal."""
    if original == changed:
        return False
    if kind == "ast:unbound-reference":
        before, after = (re.split(r"(\b\w+\b)", s) for s in (original, changed))
        edits = [j for j, (x, y) in enumerate(zip(before, after)) if x != y]
        return len(before) == len(after) and len(edits) == 1 and edits[0] % 2 == 1
    if kind == "ast:missing-arguments":
        return any(changed == original[:m.end()] + original[j:]
                   for m in re.finditer(r"\b(?:Some|Ok|Err|len|cap|isinstance|getattr|hasattr)\(", original)
                   for j in range(m.end()+1, len(original)) if original[j] == ")")
    if kind == "ast:self-comparison":
        return any(original.startswith(changed[:m.start(1)] + m[1] + " " + m[2] + " ")
                   and original.endswith(changed[m.end():])
                   for m in re.finditer(r"\b(\w+) ([!=]==?) \1\b", changed))
    if kind == "ast:inverted-guard":
        swap = {"is": "is not", "is not": "is", "==": "!=", "!=": "==", "===": "!==", "!==": "==="}
        return any(original[:m.start()] + swap[m[0]] + original[m.end():] == changed
                   for m in re.finditer(r"(?<= )(?:is not|is|[!=]==?)(?= (?:None|nil|null|undefined)\b)", original))
    edits = {"ast:missing-await": [("await ", ""), (".await", "")],
             "ast:lost-return": [("return ", "")], "ast:early-cleanup": [("defer ", "")],
             "ast:error-propagation": [("?", ".unwrap()"), ("err", "nil")]}
    return any(original[:m.start()] + new + original[m.end():] == changed
               for old, new in edits.get(kind, []) for m in re.finditer(re.escape(old), original))


def upstream_patch(diff, findings, verification, symbol=None):
    """Reconstruct the exact pre-mutation upstream patch from the repair."""
    finding, = findings
    original = finding["suggestion"]
    lines = diff.splitlines()
    path = None
    for i, raw in enumerate(lines):
        if raw.startswith("=== File: "):
            path = raw[10:-4]
        match = LINE.fullmatch(raw)
        if not match or match[2] != "+" or (path, int(match[1])) != (finding["file"], finding["line"]):
            continue
        if symbol:
            edited = re.sub(rf"\b{re.escape(symbol)}\([^)]+\)", symbol + "()", original)
            valid = original != edited and edited == match[3]
        else:
            valid = valid_edit(verification, original, match[3])
        if valid:
            lines[i] = raw[:match.start(3)] + original
            return digest("\n".join(lines))
    raise ValueError("Invalid OSS mutation")


def contract_evidence(symbols, paths, diff, ctx):
    if not isinstance(symbols, list) or not symbols or not ctx.startswith("### Architecture map\nIndexed 2 source files:\n"):
        return False
    sections = diff.split("=== File: ")[1:]
    for symbol in symbols:
        name = re.escape(symbol)
        call = rf"\b{name}\("
        definition = rf"\b(?:def|function|fn|func) {name}\("
        callers = [s for s in sections if re.search(rf"^L\d+ +\| \+.*{call}", s, re.M)
                   and not re.search(definition, s)]
        if len(callers) != 1:
            return False
        if len(paths) == 1:
            external = ctx.partition("### Referenced definitions in other files\n")[2]
            entry = re.search(rf"- `([^:`]+):\d+-\d+` \(\w+ {name}\):\n```\n([^\n]+)", external)
            if (not entry or entry[1] in paths or f"- {entry[1]}:" not in ctx
                    or not re.search(definition, entry[2])):
                return False
        elif not any(re.search(definition, s) for s in sections if s != callers[0]):
            return False
    return True


def audit_split(path, split, notices):
    system = load_system_prompt()
    errors, identities = [], set()
    stats, strata, languages, empty = Counter(), Counter(), Counter(), Counter()
    counts, modes, repos, licenses = Counter(), Counter(), Counter(), Counter()
    oss_clean, oss_positive, oss_rules = Counter(), Counter(), Counter()
    slice_counts, slice_empty = Counter(), Counter()
    contracts, compatible, verification = Counter(), Counter(), Counter()
    oss_contract_pairs = defaultdict(list)
    rule_types, rule_languages = Counter(), Counter()
    quartiles, oss_quartiles = [0] * 4, [0] * 4
    oss_ends, oss_final = defaultdict(list), defaultdict(list)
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
                    or (kind != "rule" and clean != (kind == "clean"))):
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
            prompt = p["prompt_type"]
            if kind == "contract" or p.get("contract_symbols"):
                if (not contract_evidence(p.get("contract_symbols"), paths, diff, ctx)
                        or (kind != "contract" and not clean)):
                    stats["invalid_context"] += 1
                (compatible if clean else contracts)[prompt] += 1
            slices = [source, prompt]
            if not cross:
                slices.append("file_with_map" if ctx else "file_without_map")
            slice_counts.update(slices)
            if clean:
                slice_empty.update(slices)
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
                rule_languages[lang, mode == "on"] += 1
                if not clean:
                    rule_types[p.get("rule_type", "")] += 1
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
                mechanism = p["verification"]
                if p.get("contract_symbols"):
                    symbol, = p["contract_symbols"]
                    if not re.fullmatch("[a-f0-9]{40}", p["provider_blob"]):
                        raise ValueError("Missing provider blob")
                    key = p["commit"], p["blob"], p["provider_blob"], symbol, prompt, p["upstream_diff_sha256"]
                    oss_contract_pairs[key].append(clean)
                if kind == "contract":
                    symbol, = p["contract_symbols"]
                    if mechanism != "ast:caller-arity":
                        raise ValueError("Unexpected OSS contract")
                    expected_sha = upstream_patch(diff, findings, mechanism, symbol)
                elif kind == "regression":
                    expected_sha = upstream_patch(diff, findings, mechanism)
                elif kind == "rule":
                    expected_sha = sha
                    expected = {"call": "ast:call-policy", "dependency": "ast:import-policy"}
                    if mechanism != expected.get(p.get("rule_type")):
                        raise ValueError("Unexpected OSS policy")
                elif kind == "clean" and mechanism == "git:forward+syntax":
                    expected_sha = sha
                else:
                    raise ValueError("Unexpected OSS verification")
                if p["upstream_diff_sha256"] != expected_sha:
                    raise ValueError("Unexpected OSS patch")
                if not clean:
                    verification[mechanism] += 1
                oss_ends[group].extend(h[-1] == "+" for h in hunks)
                oss_final[group].append(hunks[-1][-1] == "+")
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
                families[family].append((clean, kind, p["verification"], prompt, p.get("contract_symbols")))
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
                q = int((index + .5)*4/len(hunk))
                quartiles[q] += 1
                if source == "oss":
                    oss_quartiles[q] += 1
                    stats["oss_terminal"] += index == len(hunk)-1
        except (ValueError, KeyError, IndexError, TypeError, AttributeError) as exc:
            errors.append(f"{split}:{i} {str(exc)[:150]}")

    def mean(groups):
        return {k: ratio(sum(groups[k]), len(groups[k])) for k in ("positive", "clean")}

    def gap(rates):
        return round(abs(rates["positive"] - rates["clean"]), 6)

    def balanced(counter):
        return all(counter[lang] * 4 == sum(counter.values()) > 0 for lang in LANG.values())

    def parity(a, b):
        return (all(.20 <= rates[k] <= .28 for k in (a, b))
                and round(abs(rates[a] - rates[b]), 6) <= .04)

    slices = ("oss", "programmatic", "file", "cross_file", "file_with_map", "file_without_map")
    rates = {k: ratio(slice_empty[k], slice_counts[k]) for k in slices}
    for pair in rule_pairs.values():
        by_mode = dict(pair)
        if "off" in by_mode and (len(pair) != 2 or "on" not in by_mode or
                                not by_mode["off"] < by_mode["on"] or
                                len(by_mode["on"] - by_mode["off"]) != 1):
            stats["bad_rules"] += 1
    for pair in oss_contract_pairs.values():
        if sorted(pair) != [False, True]:
            stats["bad_twins"] += 1
    for group in families.values():
        if any(c for c, *_ in group):
            if len(group) != 2 or sum(c for c, *_ in group) != 1 or group[0][2:] != group[1][2:]:
                stats["bad_twins"] += 1
            else:
                stats["repair_pairs"] += all(kind != "rule" for _, kind, *_ in group)
    plus, last = mean(ends), mean(final)
    oss_plus, oss_last = mean(oss_ends), mean(oss_final)
    oss_total = sum(oss_quartiles)
    oss_positives = sum(verification.values())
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
        "clean": .22 <= empty_rate <= .255,
        "source_parity": parity("oss", "programmatic"),
        "prompt_parity": parity("file", "cross_file"),
        "file_map_parity": parity("file_with_map", "file_without_map"),
        "contract_split": all(contracts[k] >= SIZES[split] // 15 and compatible[k] > 0
                              and ratio(contracts[k], strata["contract"]) >= .45 for k in ("file", "cross_file")),
        "oss_diversity": (len(verification) >= 5 and max(verification.values()) <= .28 * oss_positives
                          and verification["ast:unbound-reference"] <= .15 * oss_positives),
        "oss_terminal": stats["oss_terminal"] == 0,
        "oss_quartiles": all(.18 <= ratio(q, oss_total) <= .32 for q in oss_quartiles),
        "oss_endings": max(gap(oss_plus), gap(oss_last)) <= .04,
        "oss_share": .25 <= ratio(counts["oss"], n) <= .40,
        "licenses": not stats["bad_license"],
        "oss_coverage": all(oss_clean[k] and oss_positive[k] and oss_rules[k] for k in LANG.values()),
        "cross_file": .28 <= ratio(stats["cross_file"], n) <= .32 and stats["compatible"] > 0,
        "repo_map": stats["cross_maps"] == stats["cross_file"] and not stats["invalid_context"],
        "file_map": .40 <= ratio(stats["file_maps"], file_calls) <= .50,
        "rules": (not stats["bad_rules"] and all(modes[k] for k in ("on", "off", "compliant"))
                  and .65 <= ratio(modes["on"], strata["rule"]) <= .70
                  and {"dependency", "call", "logging", "security", "config", "test"} <= rule_types.keys()
                  and all(rule_languages[lang, on] * 4 == (modes["on"] if on else modes["off"] + modes["compliant"])
                          for lang in LANG.values() for on in (True, False))),
        "twins": stats["repair_pairs"] >= .10*n and not stats["bad_twins"],
        "duplicate_diffs_only_for_rules": unique_diffs == n - modes["off"],
        "multi_hunk": stats["multi_hunk"] >= .8*n,
        "multiplicity": .25 <= multi <= .30 and .25 <= multi_reg <= .30,
        "terminal": stats["terminal"] == 0,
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
                slice_counts=dict(slice_counts), slice_empty=dict(slice_empty), empty_rates=rates,
                contract_positives=dict(contracts), compatible_contracts=dict(compatible), rule_types=dict(rule_types),
                oss_verification=dict(verification), oss_quartiles=oss_quartiles,
                oss_quartile_rates=[ratio(q, oss_total) for q in oss_quartiles],
                oss_terminal_rate=ratio(stats["oss_terminal"], oss_total), oss_ending_gap=gap(oss_plus),
                oss_final_gap=gap(oss_last), oss_plus_ending_rate=oss_plus, oss_final_plus_rate=oss_last,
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

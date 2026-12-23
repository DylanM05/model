"""Exercise generation, native checks, published data, exclusions and failure paths."""
import json
import random
import shutil
import subprocess
import sys
from collections import Counter, defaultdict

import pytest

from codereview_ml.audit_corpus_v2 import SIZES, audit, audit_split, exclusions, identity, overlap, parse_diff
from codereview_ml.corpus_v2_builder import DATA, generated, render_group
from codereview_ml.corpus_v2_fixtures import Trials
from codereview_ml.corpus_v2_sources import LANG, digest, verify_patch
from codereview_ml.paths import repo_root
from codereview_ml.train import load_config


def read_rows(split):
    return [json.loads(line) for line in (DATA / f"{split}.jsonl").read_text(encoding="utf8").splitlines()]


def test_published_corpus(tmp_path):
    for name in ("train.jsonl", "val.jsonl", "licenses.json"):
        shutil.copyfile(DATA / name, tmp_path / name)
    report = audit(tmp_path)
    assert report["passed"], report["failures"]
    assert report == json.loads((DATA / "audit_report.json").read_text(encoding="utf8"))
    for split, expected in SIZES.items():
        m = report[split]
        assert m["calls"] == expected == m["valid_outputs"] == m["complete_provenance"]
        assert m["added"] == m["grounded"] == m["findings"]
        assert m["cross_maps"] == m["cross_file"] == expected * .3
        assert m["sources"]["oss"] == expected * 4 // 15
        assert .4 <= m["file_maps"] / m["file_calls"] <= .5
        assert all(m["gates"].values())
        assert m["empty_rate"] == .24
        assert m["contract_positives"] == dict(file=expected * 9 // 100, cross_file=expected * 9 // 100)
        assert min(m["compatible_contracts"].values()) > 0
        assert m["rule_modes"] == dict(on=expected * 8 // 75, off=expected // 25, compliant=expected // 75)
        assert {"dependency", "call", "logging", "config", "security", "test"} <= m["rule_types"].keys()
        for a, b in [("oss", "programmatic"), ("file", "cross_file"), ("file_with_map", "file_without_map")]:
            rates = m["empty_rates"]
            assert .20 <= rates[a] <= .28 and .20 <= rates[b] <= .28
            assert abs(rates[a] - rates[b]) <= .04
        mechanisms = m["oss_verification"]
        positives = sum(mechanisms.values())
        assert positives == m["sources"]["oss"] - m["slice_empty"]["oss"]
        assert len(mechanisms) >= 6 and max(mechanisms.values()) <= .25 * positives
        assert mechanisms["ast:unbound-reference"] <= .15 * positives
        assert m["oss_terminal"] == m["terminal"] == 0
        assert all(.18 <= q <= .32 for q in m["oss_quartile_rates"])
        assert max(m["oss_ending_gap"], m["oss_final_gap"]) <= .04


def test_balanced_wire_targets_and_held_out_repositories():
    refs, missing = exclusions(repo_root())
    assert not missing and refs
    for split, n in SIZES.items():
        ids, totals, clean = set(), Counter(), Counter()
        paired = defaultdict(list)
        for row in read_rows(split):
            _, user, assistant = row["messages"]
            diff = parse_diff(user["content"])[0]
            ids.add(identity(row, diff))
            lang = user["content"].split("Language: ")[1].splitlines()[0]
            totals[lang] += 1
            empty = not json.loads(assistant["content"])["findings"]
            clean[lang] += empty
            paired[diff].append(empty)
        assert totals == {lang: n // 4 for lang in LANG.values()}
        assert clean == {lang: n * 6 // 100 for lang in LANG.values()}
        assert not any(overlap(ids, refs).values())
        refs.update(ids)
        controls = [v for v in paired.values() if len(v) > 1]
        assert len(controls) == n // 25
        assert all(sorted(labels) == [False, True] for labels in controls)


def test_seeded_fixture_generation_and_serving_context():
    def sample():
        trials = Trials()
        result = []
        for ext in LANG:
            groups = list(generated("val", ext, 0, random.Random(17), trials, Counter()))
            assert sum(map(len, groups)) == 55
            for group in groups:
                if len(group) == 2:
                    assert group[0].findings and not group[1].findings
            result.append(render_group((groups[0], "val", ext, True, 19)))
            result.append(render_group((groups[-2], "val", ext, True, 19)))
            result.extend(groups)
        return result
    assert sample() == sample()


def test_patch_replay_checks_omitted_regions():
    patch = ("diff --git a/f b/f\nindex a..b 100644\n--- a/f\n+++ b/f\n"
             "@@ -2,2 +2,2 @@\n-old\n+new\n tail\n")
    assert verify_patch(patch, "header\nold\ntail\n", "header\nnew\ntail\n")
    assert not verify_patch(patch, "header\nold\ntail\n", "unrelated\nnew\ntail\n")


def test_audit_detects_tampering(tmp_path):
    rows = read_rows("val")
    oss = next(row for row in rows if row["provenance"]["source"] == "oss")
    oss["provenance"]["license"] = "GPL-3.0"
    cross = next(row for row in rows if row["provenance"]["stratum"] == "contract")
    cross["messages"][1]["content"] = cross["messages"][1]["content"].replace("### Architecture map", "map")
    bad = next(row for row in rows if row["provenance"]["stratum"] == "regression"
               and row["provenance"]["source"] == "programmatic")
    answer = json.loads(bad["messages"][2]["content"])
    answer["findings"][0]["line"] = 999999
    bad["messages"][2]["content"] = json.dumps(answer)
    result = audit_rows(tmp_path, rows)
    assert all(not result["gates"][k] for k in ("licenses", "grounding", "repo_map"))


def audit_rows(tmp_path, rows):
    path = tmp_path / "val.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf8")
    notices = json.loads((DATA / "licenses.json").read_text(encoding="utf8"))
    return audit_split(path, "val", notices)[0]


def test_audit_rejects_skewed_wire_slices(tmp_path):
    rows = read_rows("val")
    # Substitute clean OSS file reviews for positive cross-file reviews.
    clean = next(row for row in rows if row["provenance"]["source"] == "oss"
                 and row["provenance"]["prompt_type"] == "file"
                 and row["provenance"]["is_clean"] and "### Architecture map" in row["messages"][1]["content"])
    for i, row in enumerate(rows):
        if row["provenance"]["prompt_type"] == "cross_file" and row["provenance"]["stratum"] == "contract":
            rows[i] = clean
    metrics = audit_rows(tmp_path, rows)
    for gate in ("prompt_parity", "source_parity", "file_map_parity", "contract_split", "language_clean", "clean"):
        assert not metrics["gates"][gate]


def test_audit_rejects_dominant_oss_mechanism(tmp_path):
    rows = read_rows("val")

    def regression(row):
        p = row["provenance"]
        return p["source"] == "oss" and p["stratum"] == "regression"

    repeated = next(row for row in rows if regression(row))
    metrics = audit_rows(tmp_path, [repeated if regression(row) else row for row in rows])
    assert not metrics["gates"]["oss_diversity"]
    assert not metrics["gates"]["oss_quartiles"]
    assert metrics["gates"]["source_parity"]


def test_oss_contracts_have_matching_clean_twins():
    for split in SIZES:
        pairs = defaultdict(list)
        for row in read_rows(split):
            p = row["provenance"]
            if p["source"] == "oss" and p.get("contract_symbols"):
                pairs[p["prompt_type"], p["upstream_diff_sha256"]].append(p["is_clean"])
        assert {prompt for prompt, _ in pairs} == {"file", "cross_file"}
        assert all(sorted(labels) == [False, True] for labels in pairs.values())


def test_oss_mutation_cannot_be_relabelled(tmp_path):
    rows = read_rows("val")
    row = next(row for row in rows if row["provenance"]["verification"] == "ast:missing-arguments")
    row["provenance"]["verification"] = "ast:missing-await"
    metrics = audit_rows(tmp_path, rows)
    assert not metrics["gates"]["provenance"]
    assert "Invalid OSS mutation" in metrics["errors"][0]


def test_single_file_contract_needs_actual_external_definition(tmp_path):
    rows = read_rows("val")
    row = next(row for row in rows if row["provenance"]["stratum"] == "contract"
               and row["provenance"]["prompt_type"] == "file")
    user = row["messages"][1]
    prefix, _, tail = user["content"].partition("### Referenced definitions in other files")
    user["content"] = prefix.rstrip() + "\n\nDiff:\n" + tail.rpartition("\nDiff:\n")[2]
    ctx = prefix.partition("\n\nRepository context:\n")[2].strip()
    row["provenance"]["context_sha256"] = digest(ctx)
    metrics = audit_rows(tmp_path, rows)
    assert not metrics["errors"]
    assert not metrics["gates"]["repo_map"]


def test_audit_cli_fails_closed(tmp_path):
    result = subprocess.run([sys.executable, "-m", "codereview_ml.audit_corpus_v2", "--data-dir", tmp_path],
                            capture_output=True, text=True)
    assert result.returncode == 1 and "train.count" in result.stderr
    assert not json.loads((tmp_path / "audit_report.json").read_text())["passed"]


def test_train_v2_config():
    cfg = load_config(repo_root() / "training/configs/train_v2.yaml")
    assert cfg["model_name"] == "unsloth/Qwen3-Coder-30B-A3B-Instruct"
    assert cfg["max_seq_length"] == 8192 and cfg["max_eval_tokens"] == 1536
    assert cfg["load_in_4bit"] and not cfg["enable_thinking"]
    assert cfg["lora"] == dict(r=16, alpha=32, dropout=0., target_modules=["q_proj", "k_proj", "v_proj", "o_proj"])
    for split in SIZES:
        assert repo_root() / cfg["data"][split + "_file"] == DATA / f"{split}.jsonl"
    train = cfg["training"]
    assert train["num_train_epochs"] == train["per_device_train_batch_size"] == 1
    assert train["gradient_accumulation_steps"] == 16
    assert train["learning_rate"] == 2e-5 and train["eval_steps"] == train["save_steps"] == 50
    assert train["save_total_limit"] == 4 and train["output_dir"] == "outputs/train-v2-qwen3-coder-30b-a3b"
    assert cfg["export"]["quantization_methods"] == []

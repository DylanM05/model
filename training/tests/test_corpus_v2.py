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
from codereview_ml.corpus_v2_sources import LANG, verify_patch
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
        assert clean == {lang: n * 8 // 100 for lang in LANG.values()}
        assert not any(overlap(ids, refs).values())
        refs.update(ids)
        controls = [v for v in paired.values() if len(v) > 1]
        assert len(controls) == n // 15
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
    bad = next(row for row in rows if row["provenance"]["stratum"] == "regression")
    answer = json.loads(bad["messages"][2]["content"])
    answer["findings"][0]["line"] = 999999
    bad["messages"][2]["content"] = json.dumps(answer)
    target = tmp_path / "val.jsonl"
    target.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf8")
    notices = json.loads((DATA / "licenses.json").read_text(encoding="utf8"))
    result, _ = audit_split(target, "val", notices)
    assert all(not result["gates"][k] for k in ("licenses", "grounding", "repo_map"))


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
    assert train["learning_rate"] == 3e-5 and train["eval_steps"] == train["save_steps"] == 50
    assert train["save_total_limit"] == 4 and train["output_dir"] == "outputs/train-v2-qwen3-coder-30b-a3b"
    assert cfg["export"]["quantization_methods"] == []

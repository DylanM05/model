"""Differential fixture, prompt and corruption tests for the v2 pilot."""
import json
import shutil
import subprocess
import sys
from collections import defaultdict

import pytest

from codereview_ml.audit_pilot_v2 import audit, parse_diff
from codereview_ml.paths import repo_root
from codereview_ml.pilot_v2_builder import build, serialize

SMALL = {"train": 100, "val": 100}
DATA = repo_root() / "data/pilot_v2"


def rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def write(path, records):
    path.write_text("".join(serialize(r) + "\n" for r in records), encoding="utf-8")


@pytest.fixture(scope="module")
def sample(tmp_path_factory):
    root = tmp_path_factory.mktemp("pilot")
    build(root, seed=42, train_blocks=1)
    return root


@pytest.fixture
def corpus(sample, tmp_path):
    return shutil.copytree(sample, tmp_path / "copy")


def test_small_seeded_build(sample, tmp_path):
    build(tmp_path, seed=42, train_blocks=1)
    for split in SMALL:
        filename = split + ".jsonl"
        assert (tmp_path / filename).read_bytes() == (sample / filename).read_bytes()
    report = audit(tmp_path, sizes=SMALL)
    assert report["passed"], report["failures"]


def test_twins_and_rule_contrasts(sample):
    for name in SMALL:
        families = defaultdict(list)
        engines = set()
        for row in rows(sample / f"{name}.jsonl"):
            p = row["provenance"]
            user = row["messages"][1]["content"]
            diff, _, _ = parse_diff(user)
            families[p["repo_family"]].append((p["is_clean"], diff, p["verification"]))
            engines.add(p["verification"].split(":")[0])
            if p["prompt_type"] == "cross_file":
                assert "### Architecture map\nIndexed 6 source files:" in user
                assert "tests/conftest.py" in user
                assert diff.count("=== File: ") == 2
        assert engines == {"python", "rustc", "node", "ast-policy"}
        twins = [g for g in families.values() if len(g) == 2]
        triples = [g for g in families.values() if len(g) == 3]
        assert len(twins) == 22 and len(triples) == 2
        for group in twins + triples:
            assert len({check for _, _, check in group}) == 1
            assert sum(not clean for clean, _, _ in group) == 1
            assert len({diff for _, diff, _ in group}) == (1 if len(group) == 3 else 2)


def test_terminal_bias(corpus):
    path = corpus / "train.jsonl"
    records = rows(path)
    for row in records:
        _, user, answer = row["messages"]
        _, _, loc = parse_diff(user["content"])
        obj = json.loads(answer["content"])
        for f in obj["findings"]:
            hunk, idx = loc[f["file"], f["line"]]
            f["line"] += len(hunk) - idx - 1
        answer["content"] = json.dumps(obj)
    write(path, records)
    report = audit(corpus, sizes=SMALL)
    assert "train.terminal" in report["failures"]
    assert report["train"]["terminal_rate"] == 1


@pytest.mark.parametrize("corruption,gate", [
    ("family", "repo_family"), ("diff", "diff_hash"), ("missing", "val.provenance"),
    ("qodo", "val.qodo"), ("order", "val.chat_and_schema"), ("schema", "val.chat_and_schema"),
    ("invisible", "val.grounding"),
])
def test_auditor_rejects_corruption(corpus, corruption, gate):
    path = corpus / "val.jsonl"
    records = rows(path)
    row = next(r for r in records if not r["provenance"]["is_clean"])
    train = rows(corpus / "train.jsonl")[0]
    answer = row["messages"][2]
    obj = json.loads(answer["content"])
    if corruption == "family":
        row["provenance"]["repo_family"] = train["provenance"]["repo_family"]
    elif corruption == "diff":
        row["messages"][1] = train["messages"][1]
    elif corruption == "missing":
        del row["provenance"]
    elif corruption == "qodo":
        row["provenance"]["repo_family"] = "mozilla/Firefox-iOS.git"
    elif corruption == "order":
        obj = dict(reversed(obj.items()))
    elif corruption == "schema":
        obj["findings"][0]["line"] = "1"
    elif corruption == "invisible":
        obj["findings"][0]["line"] = 99999
    answer["content"] = json.dumps(obj)
    write(path, records)
    report = audit(corpus, sizes=SMALL)
    assert not report["passed"] and gate in report["failures"]


def test_cli_fails_on_short_split(corpus):
    result = subprocess.run([sys.executable, "-m", "codereview_ml.audit_pilot_v2",
                             "--data-dir", corpus], capture_output=True, text=True)
    assert result.returncode == 1 and "train.count" in result.stdout


def test_published_report_matches_data(tmp_path):
    for split in ("train", "val"):
        shutil.copyfile(DATA / f"{split}.jsonl", tmp_path / f"{split}.jsonl")
    saved = json.loads((DATA / "audit_report.json").read_text(encoding="utf-8"))
    assert saved["passed"] and not saved["failures"]
    assert saved == audit(tmp_path)

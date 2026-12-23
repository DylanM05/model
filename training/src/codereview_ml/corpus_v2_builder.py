"""Rebuild with python -m codereview_ml.corpus_v2_builder.

Requires training[corpus], Git, Node with TypeScript stripping, rustc, Go
and the server debug binary. Git objects are cached outside the output dir.
Only generated functions enter the executable harnesses.
"""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .corpus_v2_fixtures import (
    DOMAINS, IDIOMS, MODULES, POLICIES, REGRESSION, SECURITY, Trials, contracts, fixture,
)
from .audit_pilot_v2 import parse_diff
from .corpus_v2_sources import LANG, ORIGINS, OSS_CONTRACTS, digest, mine
from .diff_formatter import (
    annotate_unified_diff, build_cross_file_user_prompt, build_file_review_user_prompt, split_diff_by_file,
)
from .paths import load_system_prompt, repo_root
from .pilot_v2_builder import RULES, repo_context, serialize

DATA = repo_root() / "data/corpus_v2"
CACHE = repo_root() / "data/corpus_sources"


def generated(split, ext, block, rng, trials, positions):
    index = list(LANG).index(ext)
    # Each 75-call language block has 20 upstream calls and 55 fixtures.
    # Rotate the fractional quotas so the four blocks sum to 54 contracts,
    # 90 cross-file prompts and exactly 72 clean targets per 300 calls.
    slot = (index + block) % 4
    extra_clean = int(block % 5 != 4 and slot == 3)
    n_contract = 13 + slot % 2
    cross_contract = 6 + (slot != 0)
    # Trade two cross-file repairs for positives per five blocks.
    # At validation scale 22/90 is the nearest integer to 24%.
    swap = int(block % 5 == 1 and slot % 2 == 1)
    cross_reg = 6 + (slot == 0) + swap
    # Each pair of real single/cross contracts replaces two fixture twins.
    real = int(2 * block < len(OSS_CONTRACTS.get(ORIGINS[split][ext].repo, ())))
    serial = 0
    # kind, positive count, cross-file positives, cross/file repairs, multi-finding count
    for kind, count, cross, cross_fixed, file_fixed, multi in [
        ("regression", 28 - n_contract - extra_clean + 2*real, cross_reg, 2, 2 + extra_clean + 2*real, 7),
        ("contract", n_contract - 2*real, cross_contract - real, 2-real, 2-real, 5),
        ("security", 9, 4, 1 + slot % 2 - swap, 2 - slot % 2 + swap, 4),
        ("rule", 5, 0, 0, 0, 0),
    ]:
        order = list(range(count))
        rng.shuffle(order)
        for i in range(count):
            serial += 1
            modes = ["bad"]
            if kind == "rule":
                specs = [POLICIES[(block * 5 + i + index * 2) % len(POLICIES)]]
                modes = ["on"]
                if i < 2:
                    modes.append("off" if i == 0 else "compliant")
            else:
                pool = contracts(kind) if kind == "contract" or i < cross else (
                    SECURITY if kind == "security" else REGRESSION)
                specs = rng.sample(pool, 1 + (order[i] < multi))
                if kind == "regression" and i - cross in (0, 1):
                    specs[0] = IDIOMS[ext][i-cross]
                if i < cross_fixed or cross <= i < cross + file_fixed:
                    modes.append("fixed")
            noun, module = rng.choice(DOMAINS[split]), rng.choice(MODULES)
            family = f"fixture/{noun}/{module}/{ext}/{block}/{serial}"
            n, seed = rng.randint(8, 96), rng.getrandbits(64)
            # Compensate for fixed upstream anchors without editing their context.
            start = min(range(4), key=lambda q: sum(positions[(q+j) % 4] for j in range(len(specs))))
            positions.update((start+j) % 4 for j in range(len(specs)))
            yield [fixture(ext, noun, module, kind, specs, n, mode, seed, trials, family, start,
                           single_contract=kind == "contract" and i >= cross)
                   for mode in modes]


def render_group(task):
    group, split, ext, context, seed = task
    system = load_system_prompt()
    rng = random.Random(seed)
    # Controls see the same distractors, position, context and file order.
    count = rng.randint(8, 25) if group[0].policy or rng.random() < .38 else 0
    if len(group[0].files) > 1 and len(group[0].findings) > 1:
        count = min(count, 8)
    distractors = rng.sample([r for r in RULES if r not in
                              ("Use seconds for retry intervals.", "Use decimal for invoice totals.")], count)
    pos = rng.randint(0, count)
    rows = []
    for change in group:
        paths = [path for path, _ in split_diff_by_file(change.patch)]
        cross = len(paths) > 1
        include_map = context or cross or change.meta.get("contract_symbols")
        ctx = repo_context(change.files, change.patch).strip() if include_map else None
        rules = distractors.copy()
        if change.policy:
            rules.insert(pos, change.policy)
        kwargs = dict(changed_files=paths, language=LANG[ext], repo_context=ctx, repo_rules=rules)
        if cross:
            user = build_cross_file_user_prompt(change.patch, **kwargs)
        else:
            user = build_file_review_user_prompt(change.patch, file_path=paths[0], **kwargs)
        provenance = dict(change.meta, language=LANG[ext], split=split, is_clean=not change.findings,
                          prompt_type="cross_file" if cross else "file", context_sha256=digest(ctx or ""))
        answer = serialize(dict(findings=change.findings, summary=change.summary))
        messages = [dict(role=r, content=c) for r, c in zip(
            ("system", "user", "assistant"), (system, user, answer))]
        rows.append(dict(messages=messages, provenance=provenance))
    return rows


def select_maps(groups):
    """Assign maps to 45% of each file label, keeping all twins together."""
    files = [g for g in groups if len(split_diff_by_file(g[0].patch)) == 1]
    mapped = [g for g in files if g[0].meta.get("contract_symbols")]
    optional = [g for g in files if not g[0].meta.get("contract_symbols")]
    pairs = [g for g in optional if len(g) == 2]
    quota = {}
    singles = {}
    def count(batch, clean):
        return sum((not c.findings) == clean for group in batch for c in group)

    for clean in (True, False):
        quota[clean] = round(.45 * count(files, clean)) - count(mapped, clean)
        singles[clean] = [g for g in optional if len(g) == 1 and (not g[0].findings) == clean]
    # Leave approximately 45% of the unpaired clean examples mapped too.
    take = min(len(pairs), quota[True] - round(.45 * len(singles[True])))
    if take < 0:
        raise ValueError("Required maps exceed the clean quota")
    mapped.extend(pairs[:take])
    for clean in (True, False):
        need = quota[clean] - take
        if not 0 <= need <= len(singles[clean]):
            raise ValueError("Insufficient file examples for map quota")
        mapped.extend(singles[clean][:need])
    return {id(g) for g in mapped}


def build(output_dir=DATA, *, seed=42, cache=CACHE, train_blocks=10, val_blocks=1):
    notices = {}
    output_dir.mkdir(parents=True, exist_ok=True)
    for split, blocks in (("train", train_blocks), ("val", val_blocks)):
        rng = random.Random(f"{seed}-{split}")
        trials = Trials()
        tasks = []
        for ext, origin in ORIGINS[split].items():
            index = list(LANG).index(ext)
            extra = sum(b % 5 != 4 and (index + b) % 4 == 3 for b in range(blocks))
            groups = mine(origin, cache, ext, blocks, notices, rng, extra)
            positions = Counter()
            for group in groups:
                for change in group:
                    for f in change.findings:
                        text = annotate_unified_diff(change.patch).text
                        _, _, loc = parse_diff("\nDiff:\n```diff\n" + text + "\n```")
                        h, i = loc[f["file"], f["line"]]
                        positions[int((i+.5)*4/len(h))] += 1
            for block in range(blocks):
                groups.extend(generated(split, ext, block, rng, trials, positions))
            rng.shuffle(groups)
            selected = select_maps(groups)
            for group in groups:
                tasks.append((group, split, ext, id(group) in selected, rng.getrandbits(64)))
        print(f"{split}: checking native witnesses", flush=True)
        trials.run()
        print(f"{split}: generating serving context", flush=True)
        with ThreadPoolExecutor(8) as pool:
            rows = [row for group in pool.map(render_group, tasks) for row in group]
        rng.shuffle(rows)
        with (output_dir / f"{split}.jsonl").open("w", encoding="utf-8", newline="\n") as out:
            out.writelines(serialize(row) + "\n" for row in rows)
    (output_dir / "licenses.json").write_text(json.dumps(notices, indent=2, sort_keys=True) + "\n",
                                              encoding="utf-8", newline="\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DATA)
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    build(args.output_dir, cache=args.cache, seed=args.seed)
    from .audit_corpus_v2 import audit
    report = audit(args.output_dir)
    if not report["passed"]:
        raise SystemExit(", ".join(report["failures"]))


if __name__ == "__main__":
    main()

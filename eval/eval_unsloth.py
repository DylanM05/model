"""In-process Unsloth evaluator for Google Colab (baseline vs fine-tuned LoRA).

Runs directly on the Colab GPU without needing to launch an OpenAI HTTP server.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
_TRAINING_SRC = _ROOT / "training" / "src"
for p in (str(_TRAINING_SRC), str(Path(__file__).resolve().parent)):
    if p not in sys.path:
        sys.path.insert(0, p)

from codereview_ml.diff_formatter import build_review_user_prompt
from codereview_ml.paths import load_system_prompt
from evaluate import CaseResult, score_output, summarize_results


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Evaluate an Unsloth base or LoRA model directly.")
    parser.add_argument(
        "--model",
        required=True,
        help="Hugging Face model ID (e.g. unsloth/Qwen3-Coder-30B-A3B-Instruct) or saved LoRA dir.",
    )
    parser.add_argument(
        "--cases",
        type=Path,
        default=Path(__file__).resolve().parent / "sample_cases.jsonl",
    )
    parser.add_argument("--max-seq-length", type=int, default=16384)
    parser.add_argument("--max-new-tokens", type=int, default=1536)
    parser.add_argument("--report-out", type=Path, required=True)
    args = parser.parse_args(argv)

    from unsloth import FastLanguageModel

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=args.model,
        max_seq_length=args.max_seq_length,
        dtype=None,
        load_in_4bit=True,
    )
    FastLanguageModel.for_inference(model)

    cases = [
        json.loads(line)
        for line in args.cases.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    system_prompt = load_system_prompt()

    results: list[CaseResult] = []
    for case in cases:
        user_prompt = build_review_user_prompt(
            case["diff"],
            pr_title=case.get("pr_title"),
            language=case.get("language"),
            repo_rules=case.get("repo_rules"),
            repo_context=case.get("repo_context"),
        )
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        try:
            prompt_text = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        except TypeError:
            prompt_text = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )

        inputs = tokenizer([prompt_text], return_tensors="pt", truncation=True, max_length=args.max_seq_length).to(
            model.device
        )
        output_ids = model.generate(
            **inputs,
            max_new_tokens=args.max_new_tokens,
            do_sample=False,
            use_cache=True,
        )
        generated_ids = output_ids[0][inputs["input_ids"].shape[1] :]
        raw_reply = tokenizer.decode(generated_ids, skip_special_tokens=True)

        result = score_output(case, raw_reply)
        status = "PASS" if result.passed else "FAIL"
        print(
            f"[{status}] {result.case_id} "
            f"(matched={result.matched_issue_count}/{result.expected_issue_count}, "
            f"reported={result.num_findings}) {result.error or ''}"
        )
        results.append(result)

    summary = summarize_results(results)
    print("\nSummary:")
    print(json.dumps({k: v for k, v in summary.items() if k != "cases"}, indent=2))

    args.report_out.parent.mkdir(parents=True, exist_ok=True)
    args.report_out.write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

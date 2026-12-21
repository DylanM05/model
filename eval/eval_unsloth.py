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

from codereview_ml.paths import load_system_prompt
from evaluate import (
    CaseResult, add_strategy_args, parse_strategy_args, review_prompts, score_output, summarize_results,
)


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
    parser.add_argument("--max-seq-length", type=int, default=8192)
    add_strategy_args(parser, "--max-new-tokens")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--report-out", type=Path, required=True)
    args = parse_strategy_args(parser, argv)
    input_limit = args.max_seq_length - args.max_tokens
    if input_limit < 1:
        parser.error("--max-new-tokens must be less than --max-seq-length")

    import torch
    from unsloth import FastLanguageModel

    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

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
        replies = []
        input_tokens = output_tokens = 0
        truncated = False
        for user_prompt in review_prompts(
            case, args.strategy, args.cross_file_pass, oracle_context=args.oracle_context
        ):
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

            inputs = tokenizer(
                [prompt_text], return_tensors="pt", add_special_tokens=False, truncation=False
            )
            length = inputs["input_ids"].shape[1]
            if length > input_limit:
                truncated = True
                # Keep the system instructions and the final assistant generation prefix.
                tail = min(64, max(1, input_limit // 4))
                keep = list(range(input_limit - tail)) + list(range(length - tail, length))
                for key, tensor in inputs.items():
                    inputs[key] = tensor[:, keep]
                length = input_limit
            inputs = inputs.to(model.device)
            output_ids = model.generate(
                **inputs, max_new_tokens=args.max_tokens, do_sample=False, use_cache=True
            )
            generated_ids = output_ids[0][length:]
            replies.append(tokenizer.decode(generated_ids, skip_special_tokens=True))
            input_tokens += length
            output_tokens += len(generated_ids)

        result = score_output(case, replies[0] if args.strategy == "whole" else replies)
        result.input_truncated = truncated
        result.input_tokens = input_tokens
        result.output_tokens = output_tokens
        status = "PASS" if result.passed else "FAIL"
        print(
            f"[{status}] {result.case_id} "
            f"(matched={result.matched_issue_count}/{result.expected_issue_count}, "
            f"reported={result.num_findings}) {result.error or ''}"
        )
        results.append(result)

    summary = summarize_results(results)
    summary["eval_config"] = {
        "model": args.model,
        "cases": str(args.cases),
        "strategy": args.strategy,
        "cross_file_pass": args.cross_file_pass,
        "oracle_context": args.oracle_context,
        "max_seq_length": args.max_seq_length,
        "max_tokens": args.max_tokens,
        "input_limit": input_limit,
        "seed": args.seed,
    }
    print("\nSummary:")
    print(json.dumps({k: v for k, v in summary.items() if k != "cases"}, indent=2))

    args.report_out.parent.mkdir(parents=True, exist_ok=True)
    args.report_out.write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

"""Config-driven Unsloth QLoRA fine-tuning and GGUF export for code review models."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import yaml


def load_config(config_path: Path) -> dict[str, Any]:
    return yaml.safe_load(config_path.read_text(encoding="utf-8"))


def _render_chat_text(tokenizer: Any, messages: list[dict[str, str]], enable_thinking: bool) -> str:
    kwargs: dict[str, Any] = {
        "tokenize": False,
        "add_generation_prompt": False,
    }
    try:
        return tokenizer.apply_chat_template(
            messages,
            enable_thinking=enable_thinking,
            **kwargs,
        )
    except TypeError:
        return tokenizer.apply_chat_template(messages, **kwargs)


def run_training(config: dict[str, Any], *, skip_gguf: bool = False, max_steps: int = -1) -> None:
    # Unsloth must be imported before transformers/peft/trl so its patches apply.
    from unsloth import FastLanguageModel
    from unsloth.chat_templates import train_on_responses_only

    import torch
    from datasets import load_dataset
    from trl import SFTConfig, SFTTrainer

    model_name = config["model_name"]
    max_seq_length = int(config["max_seq_length"])
    load_in_4bit = bool(config.get("load_in_4bit", True))
    enable_thinking = bool(config.get("enable_thinking", False))

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=model_name,
        max_seq_length=max_seq_length,
        dtype=None,
        load_in_4bit=load_in_4bit,
    )

    lora_cfg = config["lora"]
    model = FastLanguageModel.get_peft_model(
        model,
        r=int(lora_cfg["r"]),
        target_modules=list(lora_cfg["target_modules"]),
        lora_alpha=int(lora_cfg["alpha"]),
        lora_dropout=float(lora_cfg.get("dropout", 0.0)),
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=int(config["training"].get("seed", 42)),
    )

    data_cfg = config["data"]
    data_files = {"train": data_cfg["train_file"]}
    val_path = data_cfg.get("val_file")
    has_val = bool(val_path and Path(val_path).exists() and Path(val_path).stat().st_size > 0)
    if has_val:
        data_files["validation"] = val_path

    raw_ds = load_dataset("json", data_files=data_files)

    def format_batch(examples: dict[str, Any]) -> dict[str, list[str]]:
        texts = [
            _render_chat_text(tokenizer, msgs, enable_thinking=enable_thinking)
            for msgs in examples["messages"]
        ]
        return {"text": texts}

    formatted_ds = raw_ds.map(format_batch, batched=True)

    train_cfg = config["training"]
    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()

    sft_args = SFTConfig(
        output_dir=train_cfg["output_dir"],
        dataset_text_field="text",
        max_seq_length=max_seq_length,
        packing=False,
        num_train_epochs=float(train_cfg["num_train_epochs"]),
        max_steps=max_steps,
        per_device_train_batch_size=int(train_cfg["per_device_train_batch_size"]),
        per_device_eval_batch_size=int(train_cfg.get("per_device_eval_batch_size", 2)),
        gradient_accumulation_steps=int(train_cfg["gradient_accumulation_steps"]),
        learning_rate=float(train_cfg["learning_rate"]),
        warmup_ratio=float(train_cfg.get("warmup_ratio", 0.05)),
        lr_scheduler_type=str(train_cfg.get("lr_scheduler_type", "cosine")),
        weight_decay=float(train_cfg.get("weight_decay", 0.01)),
        logging_steps=int(train_cfg.get("logging_steps", 10)),
        eval_strategy="steps" if has_val else "no",
        eval_steps=int(train_cfg.get("eval_steps", 100)) if has_val else None,
        save_strategy="steps",
        save_steps=int(train_cfg.get("save_steps", 200)),
        bf16=use_bf16,
        fp16=not use_bf16,
        optim=str(train_cfg.get("optim", "adamw_8bit")),
        seed=int(train_cfg.get("seed", 42)),
        report_to="none",
    )

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=formatted_ds["train"],
        eval_dataset=formatted_ds["validation"] if has_val else None,
        args=sft_args,
    )

    tpl = config["chat_template"]
    trainer = train_on_responses_only(
        trainer,
        instruction_part=tpl["instruction_part"],
        response_part=tpl["response_part"],
    )

    trainer.train()

    export_cfg = config.get("export", {})
    lora_dir = Path(export_cfg.get("save_lora_dir", Path(train_cfg["output_dir"]) / "lora"))
    lora_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(lora_dir))
    tokenizer.save_pretrained(str(lora_dir))

    if not skip_gguf and export_cfg.get("quantization_methods"):
        gguf_dir = Path(export_cfg.get("gguf_dir", Path(train_cfg["output_dir"]) / "gguf"))
        gguf_dir.mkdir(parents=True, exist_ok=True)
        for quant in export_cfg["quantization_methods"]:
            model.save_pretrained_gguf(
                str(gguf_dir),
                tokenizer,
                quantization_method=quant,
            )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Fine-tune a code review model with Unsloth.")
    parser.add_argument("--config", type=Path, required=True, help="Path to training YAML config.")
    parser.add_argument("--skip-gguf", action="store_true", help="Skip GGUF quantization/export.")
    parser.add_argument(
        "--max-steps",
        type=int,
        default=-1,
        help="Override total training steps (useful for a quick smoke test like --max-steps 20).",
    )
    args = parser.parse_args(argv)
    config = load_config(args.config)
    run_training(config, skip_gguf=args.skip_gguf, max_steps=args.max_steps)


if __name__ == "__main__":
    main()

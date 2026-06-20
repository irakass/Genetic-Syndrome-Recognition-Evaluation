#!/usr/bin/env python3
"""LoRA fine-tune Qwen3.5 VLM with Unsloth on GestaltMML-style CSV splits."""
from __future__ import annotations

import argparse
import os
from pathlib import Path

# Skip Unsloth HF telemetry check (times out when HF is slow; model can load from cache).
os.environ.setdefault("UNSLOTH_DISABLE_STATISTICS", "1")

import unsloth  # noqa: F401 — must load before trl/transformers
import pandas as pd
import yaml
from datasets import Dataset
from trl import SFTConfig, SFTTrainer
from unsloth import FastVisionModel
from unsloth.trainer import UnslothVisionDataCollator

from paths import pkg_path


def load_config(path: Path) -> dict:
    with path.open(encoding="utf-8") as f:
        return yaml.safe_load(f)


def row_to_messages(row: pd.Series) -> list[dict]:
    user_text = (
        "You are a clinical geneticist. Given the patient face image and clinical text, "
        "predict the genetic syndrome name.\n\nClinical text: "
        + str(row["text"])
    )
    return [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": str(row["image_path"])},
                {"type": "text", "text": user_text},
            ],
        },
        {
            "role": "assistant",
            "content": [{"type": "text", "text": str(row["syndrome_name"])}],
        },
    ]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=pkg_path("config.yaml"))
    parser.add_argument("--train-csv", type=Path, default=None)
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=None,
        help="LoRA output dir (default: checkpoints/qwen35_lora)",
    )
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--smoke-test", action="store_true", help="Tiny run for pipeline check")
    args = parser.parse_args()

    cfg = load_config(args.config)
    tcfg = cfg["training"]

    train_csv = args.train_csv or pkg_path("data", "train.csv")
    if not train_csv.is_file():
        raise SystemExit(f"Missing {train_csv}. Run prepare_splits.py first.")

    df = pd.read_csv(train_csv)
    if args.smoke_test:
        df = df.head(8).reset_index(drop=True)

    records = [{"messages": row_to_messages(df.iloc[i])} for i in range(len(df))]
    dataset = Dataset.from_list(records)

    max_seq_length = int(tcfg["max_seq_length"])
    model, tokenizer = FastVisionModel.from_pretrained(
        model_name=tcfg["model_name"],
        max_seq_length=max_seq_length,
        load_in_4bit=not bool(tcfg.get("load_in_16bit", True)),
        load_in_16bit=bool(tcfg.get("load_in_16bit", True)),
        full_finetuning=False,
        local_files_only=bool(tcfg.get("local_files_only", True)),
    )

    model = FastVisionModel.get_peft_model(
        model,
        finetune_vision_layers=True,
        finetune_language_layers=True,
        finetune_attention_modules=True,
        finetune_mlp_modules=True,
        r=int(tcfg["lora_r"]),
        lora_alpha=int(tcfg["lora_alpha"]),
        lora_dropout=0,
        bias="none",
        random_state=int(tcfg.get("seed", 42)),
        use_gradient_checkpointing="unsloth",
        target_modules="all-linear",
    )

    out_dir = args.checkpoint_dir or pkg_path("checkpoints", "qwen35_lora")
    out_dir.mkdir(parents=True, exist_ok=True)

    max_steps = args.max_steps
    if max_steps is None:
        max_steps = int(tcfg.get("max_steps", -1))
    if args.smoke_test:
        max_steps = 3

    use_max_steps = max_steps > 0
    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        data_collator=UnslothVisionDataCollator(model, tokenizer),
        train_dataset=dataset,
        args=SFTConfig(
            output_dir=str(out_dir),
            per_device_train_batch_size=int(tcfg["per_device_train_batch_size"]),
            gradient_accumulation_steps=int(tcfg["gradient_accumulation_steps"]),
            warmup_steps=int(tcfg["warmup_steps"]),
            max_steps=max_steps if use_max_steps else -1,
            num_train_epochs=1 if use_max_steps else int(tcfg["num_train_epochs"]),
            learning_rate=float(tcfg["learning_rate"]),
            logging_steps=int(tcfg["logging_steps"]),
            save_steps=int(tcfg["save_steps"]),
            seed=int(tcfg.get("seed", 42)),
            remove_unused_columns=False,
        ),
    )

    trainer.train()
    model.save_pretrained(str(out_dir))
    tokenizer.save_pretrained(str(out_dir))
    print(f"Saved LoRA adapter to {out_dir}")


if __name__ == "__main__":
    main()

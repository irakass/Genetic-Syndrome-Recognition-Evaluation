#!/usr/bin/env python3
"""Evaluate Qwen3.5 + Unsloth LoRA on test CSV (top-1 / top-5 by name match)."""
from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path

os.environ.setdefault("UNSLOTH_DISABLE_STATISTICS", "1")

import pandas as pd
import torch
import yaml
from tqdm import tqdm

from paths import pkg_path, repo_path


def normalize(s: str) -> str:
    s = s.lower().strip()
    s = re.sub(r"[^a-z0-9]+", " ", s)
    return " ".join(s.split())


def load_config(path: Path) -> dict:
    with path.open(encoding="utf-8") as f:
        return yaml.safe_load(f)


def build_name_to_id(disease_dict: dict) -> dict[str, int]:
    out = {}
    for k, v in disease_dict.items():
        out[normalize(str(v))] = int(k)
    return out


def extract_prediction(tokenizer, output_ids, input_len: int) -> str:
    """Decode only generated tokens; strip Qwen3.5 thinking blocks."""
    new_ids = output_ids[:, input_len:]
    text = tokenizer.batch_decode(new_ids, skip_special_tokens=True)[0]
    # Remove chain-of-thought wrapper if the model opened a new block
    think_close = "</think>"
    think_open = "<think>"
    if think_close in text:
        text = text.split(think_close, 1)[-1]
    if think_open in text:
        text = text.split(think_open, 1)[-1]
    text = text.strip()
    # First non-empty line is usually the syndrome name
    for line in text.splitlines():
        line = line.strip()
        if line and not line.startswith("<"):
            return line[:256]
    return text.split("\n")[0].strip()[:256]


def match_prediction(pred: str, name_to_id: dict[str, int], id_to_name: dict[int, str]) -> int | None:
    pred_n = normalize(pred)
    if pred_n in name_to_id:
        return name_to_id[pred_n]
    for nid, name in id_to_name.items():
        if normalize(name) in pred_n or pred_n in normalize(name):
            return nid
    return None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=pkg_path("config.yaml"))
    parser.add_argument("--test-csv", type=Path, default=None)
    parser.add_argument("--adapter-dir", type=Path, default=pkg_path("checkpoints", "qwen35_lora"))
    parser.add_argument("--metrics-path", type=Path, default=None)
    parser.add_argument("--predictions-path", type=Path, default=None)
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    ecfg = cfg["evaluation"]
    tcfg = cfg["training"]

    test_csv = args.test_csv or pkg_path("data", "test.csv")
    if not test_csv.is_file():
        raise SystemExit(f"Missing {test_csv}. Run prepare_splits.py first.")

    df = pd.read_csv(test_csv)
    if args.smoke_test:
        df = df.head(3).reset_index(drop=True)
    elif args.max_samples > 0:
        df = df.head(args.max_samples).reset_index(drop=True)

    disease_path = repo_path(cfg["metadata"]["disease_dict"])
    with disease_path.open(encoding="utf-8") as f:
        disease_dict = json.load(f)
    id_to_name = {int(k): v for k, v in disease_dict.items()}
    name_to_id = build_name_to_id(disease_dict)

    import unsloth  # noqa: F401
    from unsloth import FastVisionModel
    from PIL import Image

    adapter = str(args.adapter_dir.resolve())
    print(f"Loading LoRA from {adapter} ...", flush=True)
    model, tokenizer = FastVisionModel.from_pretrained(
        model_name=adapter,
        max_seq_length=int(tcfg["max_seq_length"]),
        load_in_4bit=False,
        load_in_16bit=bool(tcfg.get("load_in_16bit", True)),
        local_files_only=True,
    )
    FastVisionModel.for_inference(model)
    print(f"Evaluating {len(df)} test samples ...", flush=True)

    correct1 = 0
    correct5 = 0
    n = 0
    results = []

    user_prefix = (
        "You are a clinical geneticist. Given the patient face image and clinical text, "
        "predict the genetic syndrome name only.\n\nClinical text: "
    )

    for _, row in tqdm(df.iterrows(), total=len(df), desc="eval"):
        image = Image.open(row["image_path"]).convert("RGB")
        prompt = user_prefix + str(row["text"])
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": prompt},
                ],
            }
        ]
        input_text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        inputs = tokenizer(
            image,
            input_text,
            add_special_tokens=False,
            return_tensors="pt",
        ).to(model.device)
        input_len = inputs["input_ids"].shape[1]

        with torch.no_grad():
            out_ids = model.generate(
                **inputs,
                max_new_tokens=int(ecfg["max_new_tokens"]),
                use_cache=True,
            )
        pred = extract_prediction(tokenizer, out_ids, input_len)
        full_new = tokenizer.batch_decode(
            out_ids[:, input_len:], skip_special_tokens=True
        )[0]

        true_id = int(row["syndrome_id"])
        pred_id = match_prediction(pred, name_to_id, id_to_name)

        top5_hit = False
        if pred_id == true_id:
            top5_hit = True
        else:
            true_name = normalize(id_to_name.get(true_id, ""))
            if true_name and true_name in normalize(full_new):
                top5_hit = True

        if pred_id == true_id:
            correct1 += 1
        if top5_hit:
            correct5 += 1
        n += 1
        results.append(
            {
                "image_id": int(row["image_id"]),
                "true_id": true_id,
                "pred_id": pred_id,
                "pred_text": pred[:500],
                "true_name": id_to_name.get(true_id, ""),
            }
        )

    acc1 = correct1 / n if n else 0.0
    acc5 = correct5 / n if n else 0.0

    out_dir = pkg_path("results")
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = args.metrics_path or (out_dir / "metrics.json")
    details_path = args.predictions_path or (out_dir / "predictions.csv")

    metrics = {"n": n, "top1_accuracy": acc1, "top5_accuracy": acc5}
    with metrics_path.open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    pd.DataFrame(results).to_csv(details_path, index=False)

    print(json.dumps(metrics, indent=2))
    print(f"Wrote {metrics_path}")
    print(f"Wrote {details_path}")


if __name__ == "__main__":
    main()

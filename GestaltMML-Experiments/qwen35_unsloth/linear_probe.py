#!/usr/bin/env python3
"""Linear probe on frozen Qwen3.5 VLM embeddings (ViLT-comparable top-k metrics)."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, top_k_accuracy_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from tqdm import tqdm

os.environ.setdefault("UNSLOTH_DISABLE_STATISTICS", "1")

from paths import pkg_path


def load_config(path: Path) -> dict:
    with path.open(encoding="utf-8") as f:
        return yaml.safe_load(f)


def clinical_prompt(text: str) -> str:
    return (
        "You are a clinical geneticist. Given the patient face image and clinical text, "
        "classify the genetic syndrome.\n\nClinical text: " + str(text)
    )


@torch.no_grad()
def pool_hidden(
    hidden: torch.Tensor, attention_mask: torch.Tensor | None
) -> torch.Tensor:
    if attention_mask is None:
        return hidden.mean(dim=1)
    mask = attention_mask.unsqueeze(-1).to(hidden.dtype)
    summed = (hidden * mask).sum(dim=1)
    counts = mask.sum(dim=1).clamp(min=1.0)
    return summed / counts


@torch.no_grad()
def encode_rows(
    model,
    tokenizer,
    df: pd.DataFrame,
    batch_size: int,
    max_seq_length: int,
) -> np.ndarray:
    model.eval()
    embeddings: list[np.ndarray] = []

    for start in tqdm(range(0, len(df), batch_size), desc="embed"):
        batch = df.iloc[start : start + batch_size]
        batch_embs: list[torch.Tensor] = []

        for _, row in batch.iterrows():
            image = Image.open(row["image_path"]).convert("RGB")
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image"},
                        {"type": "text", "text": clinical_prompt(row["text"])},
                    ],
                }
            ]
            input_text = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=False,
                enable_thinking=False,
            )
            inputs = tokenizer(
                image,
                input_text,
                add_special_tokens=False,
                return_tensors="pt",
                max_length=max_seq_length,
                truncation=True,
            )
            inputs = {k: v.to(model.device) for k, v in inputs.items()}
            outputs = model(**inputs, output_hidden_states=True, return_dict=True)
            pooled = pool_hidden(
                outputs.hidden_states[-1],
                inputs.get("attention_mask"),
            )
            batch_embs.append(pooled.float().cpu())

        embeddings.append(torch.cat(batch_embs, dim=0).numpy())

    return np.vstack(embeddings)


def load_or_extract(
    cache_path: Path,
    model,
    tokenizer,
    df: pd.DataFrame,
    batch_size: int,
    max_seq_length: int,
    force: bool,
) -> np.ndarray:
    if cache_path.is_file() and not force:
        data = np.load(cache_path)
        if len(data["X"]) == len(df):
            return data["X"]
    x = encode_rows(model, tokenizer, df, batch_size, max_seq_length)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache_path, X=x, image_id=df["image_id"].to_numpy())
    return x


def topk_metrics(y_true: np.ndarray, prob: np.ndarray, ks: tuple[int, ...]) -> dict[str, float]:
    out: dict[str, float] = {}
    for k in ks:
        if prob.shape[1] < k:
            score = accuracy_score(y_true, prob.argmax(axis=1))
        else:
            score = float(top_k_accuracy_score(y_true, prob, k=k, labels=np.arange(prob.shape[1])))
        out[f"top{k}_accuracy"] = score
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Linear probe on Qwen3.5 VLM embeddings")
    parser.add_argument("--config", type=Path, default=pkg_path("config.yaml"))
    parser.add_argument("--train-csv", type=Path, default=None)
    parser.add_argument("--test-csv", type=Path, default=None)
    parser.add_argument(
        "--adapter-dir",
        type=Path,
        default=pkg_path("checkpoints", "qwen35_lora"),
        help="LoRA checkpoint; omit with --base-only",
    )
    parser.add_argument("--checkpoint-dir", type=Path, default=None, help="Save probe .joblib here")
    parser.add_argument("--metrics-path", type=Path, default=None)
    parser.add_argument("--predictions-path", type=Path, default=None)
    parser.add_argument("--cache-dir", type=Path, default=None)
    parser.add_argument("--base-only", action="store_true", help="Frozen base VLM (no LoRA)")
    parser.add_argument("--force-embed", action="store_true", help="Recompute embedding cache")
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--C", type=float, default=1.0, help="LogisticRegression inverse reg strength")
    args = parser.parse_args()

    cfg = load_config(args.config)
    pcfg = cfg.get("linear_probe", {})
    tcfg = cfg["training"]

    train_csv = args.train_csv or pkg_path("data", "train.csv")
    test_csv = args.test_csv or pkg_path("data", "test.csv")
    train_df = pd.read_csv(train_csv)
    test_df = pd.read_csv(test_csv)

    if args.smoke_test:
        train_df = train_df.sample(n=min(64, len(train_df)), random_state=42).reset_index(drop=True)
        test_df = test_df.sample(n=min(24, len(test_df)), random_state=43).reset_index(drop=True)
    elif args.max_samples > 0:
        train_df = train_df.head(args.max_samples).reset_index(drop=True)
        test_df = test_df.head(max(8, args.max_samples // 5)).reset_index(drop=True)

    label_enc = LabelEncoder()
    label_enc.fit(train_df["syndrome_id"].astype(int))
    y_train = label_enc.transform(train_df["syndrome_id"].astype(int))

    known = set(label_enc.classes_)
    n_test_before = len(test_df)
    test_df = test_df[test_df["syndrome_id"].astype(int).isin(known)].reset_index(drop=True)
    if len(test_df) < n_test_before:
        print(
            f"Dropped {n_test_before - len(test_df)} test rows with syndrome_id not in train.",
            flush=True,
        )
    if test_df.empty:
        raise SystemExit("No test samples left after filtering to train classes.")
    y_test = label_enc.transform(test_df["syndrome_id"].astype(int))

    import unsloth  # noqa: F401
    from unsloth import FastVisionModel

    if args.base_only:
        model_name = tcfg["model_name"]
        tag = "base"
    else:
        model_name = str(args.adapter_dir.resolve())
        tag = "lora"

    print(f"Loading VLM ({tag}): {model_name}", flush=True)
    model, tokenizer = FastVisionModel.from_pretrained(
        model_name=model_name,
        max_seq_length=int(tcfg["max_seq_length"]),
        load_in_4bit=False,
        load_in_16bit=bool(tcfg.get("load_in_16bit", True)),
        local_files_only=True,
    )
    FastVisionModel.for_inference(model)

    batch_size = int(pcfg.get("embed_batch_size", 4))
    max_seq = int(tcfg["max_seq_length"])
    cache_dir = args.cache_dir or pkg_path("results", "linear_probe_cache", tag)

    x_train = load_or_extract(
        cache_dir / "train_embeddings.npz",
        model,
        tokenizer,
        train_df,
        batch_size,
        max_seq,
        args.force_embed,
    )
    x_test = load_or_extract(
        cache_dir / "test_embeddings.npz",
        model,
        tokenizer,
        test_df,
        batch_size,
        max_seq,
        args.force_embed,
    )

    del model
    torch.cuda.empty_cache()

    scaler = StandardScaler()
    x_train_s = scaler.fit_transform(x_train)
    x_test_s = scaler.transform(x_test)

    clf = LogisticRegression(
        max_iter=int(pcfg.get("max_iter", 2000)),
        C=args.C,
        solver="lbfgs",
    )
    print(f"Training linear probe ({len(label_enc.classes_)} classes)...", flush=True)
    clf.fit(x_train_s, y_train)

    prob_test = clf.predict_proba(x_test_s)
    metrics = {
        "backbone": tag,
        "n_train": int(len(train_df)),
        "n_test": int(len(test_df)),
        "n_classes": int(len(label_enc.classes_)),
        "embedding_dim": int(x_train.shape[1]),
    }
    metrics.update(topk_metrics(y_test, prob_test, (1, 5)))

    out_dir = pkg_path("results")
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = args.metrics_path or (out_dir / f"linear_probe_metrics_{tag}.json")
    probe_path = args.checkpoint_dir or pkg_path("checkpoints", f"linear_probe_{tag}.joblib")

    with metrics_path.open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    try:
        import joblib

        probe_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"clf": clf, "scaler": scaler, "label_encoder": label_enc}, probe_path)
        print(f"Saved probe to {probe_path}")
    except ImportError:
        print("Install joblib to persist the probe weights.")

    pred_idx = prob_test.argmax(axis=1)
    pred_df = pd.DataFrame(
        {
            "image_id": test_df["image_id"],
            "true_syndrome_id": test_df["syndrome_id"],
            "pred_syndrome_id": label_enc.inverse_transform(pred_idx),
            "true_name": test_df["syndrome_name"],
        }
    )
    pred_path = args.predictions_path or (out_dir / f"linear_probe_predictions_{tag}.csv")
    pred_df.to_csv(pred_path, index=False)

    print(json.dumps(metrics, indent=2))
    print(f"Wrote {metrics_path}")
    print(f"Wrote {pred_path}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Fine-tune ViLT on the same train/test CSV splits as Qwen3.5 (GestaltMML-style VQA head)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import ViltForQuestionAnswering, ViltProcessor

from paths import pkg_path, rel_repo_path


def expand_train_rows(df: pd.DataFrame, augment: str) -> pd.DataFrame:
    """Notebook-style VQA augmentation (GestaltMML_Training.ipynb cell 20)."""
    if augment == "none":
        return df.reset_index(drop=True)
    rows = [df]
    if augment in ("star", "both", "notebook"):
        star = df.copy()
        star["text"] = "*"
        rows.append(star)
    if augment in ("dup", "both"):
        rows.append(df.copy())
    if augment == "notebook":
        wrong = df.copy()
        first_path = str(df.iloc[0]["image_path"])
        wrong["image_path"] = first_path
        rows.append(wrong)
    return pd.concat(rows, ignore_index=True)


class ViltCsvDataset(Dataset):
    def __init__(
        self,
        df: pd.DataFrame,
        processor: ViltProcessor,
        label2idx: dict[int, int],
        num_labels: int,
    ) -> None:
        self.df = df.reset_index(drop=True)
        self.processor = processor
        self.label2idx = label2idx
        self.num_labels = num_labels

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> dict:
        row = self.df.iloc[idx]
        image = Image.open(row["image_path"]).convert("RGB")
        text = str(row["text"])
        encoding = self.processor(
            image, text, padding="max_length", truncation=True, return_tensors="pt"
        )
        for k, v in encoding.items():
            encoding[k] = v.squeeze()

        syndrome_id = int(row["syndrome_id"])
        class_idx = self.label2idx[syndrome_id]
        targets = torch.zeros(self.num_labels, dtype=torch.float32)
        targets[class_idx] = 1.0
        encoding["labels"] = targets
        return encoding


def collate_fn(batch: list[dict]) -> dict:
    pixel_values = torch.stack([item["pixel_values"] for item in batch])
    pixel_mask = torch.ones(
        pixel_values.shape[0],
        *pixel_values.shape[2:],
        dtype=torch.long,
    )
    return {
        "input_ids": torch.stack([item["input_ids"] for item in batch]),
        "attention_mask": torch.stack([item["attention_mask"] for item in batch]),
        "token_type_ids": torch.stack([item["token_type_ids"] for item in batch]),
        "pixel_values": pixel_values,
        "pixel_mask": pixel_mask,
        "labels": torch.stack([item["labels"] for item in batch]),
    }


def build_label_maps(train_df: pd.DataFrame) -> tuple[dict[int, int], dict[int, int], list[int]]:
    syndrome_ids = sorted(train_df["syndrome_id"].astype(int).unique().tolist())
    label2idx = {sid: i for i, sid in enumerate(syndrome_ids)}
    idx2label = {i: sid for sid, i in label2idx.items()}
    return label2idx, idx2label, syndrome_ids


def main() -> None:
    parser = argparse.ArgumentParser(description="Train ViLT on unified GestaltMML CSV splits")
    parser.add_argument("--train-csv", type=Path, default=pkg_path("data", "train.csv"))
    parser.add_argument("--test-csv", type=Path, default=pkg_path("data", "test.csv"))
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--model-id", type=str, default="dandelin/vilt-b32-mlm")
    parser.add_argument("--out-dir", type=Path, default=pkg_path("checkpoints", "vilt"))
    parser.add_argument("--results-dir", type=Path, default=pkg_path("results"))
    parser.add_argument(
        "--metrics-path",
        type=Path,
        default=None,
        help="Default: results_dir/vilt_metrics.json",
    )
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument(
        "--augment",
        choices=("both", "star", "dup", "none", "notebook"),
        default="both",
        help="'notebook' = text + '*' + wrong-image aug (cell 20); 'both' = text+*+text",
    )
    args = parser.parse_args()

    train_df = pd.read_csv(args.train_csv)
    test_df = pd.read_csv(args.test_csv)

    if args.smoke_test:
        train_df = train_df.head(128).reset_index(drop=True)
        test_df = test_df.head(32).reset_index(drop=True)
    elif args.max_samples > 0:
        train_df = train_df.head(args.max_samples).reset_index(drop=True)
        test_df = test_df.head(max(16, args.max_samples // 5)).reset_index(drop=True)

    label2idx, idx2label, syndrome_ids = build_label_maps(train_df)
    num_labels = len(syndrome_ids)

    known = set(label2idx)
    test_df = test_df[test_df["syndrome_id"].astype(int).isin(known)].reset_index(drop=True)
    if test_df.empty:
        raise SystemExit("No test rows with syndrome_id present in train.")

    train_aug_df = expand_train_rows(train_df, args.augment)
    processor = ViltProcessor.from_pretrained(args.model_id)
    train_ds = ViltCsvDataset(train_aug_df, processor, label2idx, num_labels)
    test_ds = ViltCsvDataset(test_df, processor, label2idx, num_labels)

    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate_fn
    )
    test_loader = DataLoader(
        test_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn
    )

    id2label_str = {i: str(idx2label[i]) for i in range(num_labels)}
    label2id_str = {str(k): v for k, v in label2idx.items()}

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ViltForQuestionAnswering.from_pretrained(
        args.model_id,
        num_labels=num_labels,
        id2label=id2label_str,
        label2id=label2id_str,
    )
    if device.type == "cuda" and torch.cuda.device_count() > 1:
        model = nn.DataParallel(model)
    model.to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    model.train()
    for epoch in range(args.epochs):
        epoch_loss = 0.0
        steps = 0
        pbar = tqdm(train_loader, desc=f"epoch {epoch + 1}/{args.epochs}")
        for batch in pbar:
            batch = {k: v.to(device) for k, v in batch.items()}
            optimizer.zero_grad()
            loss = model(**batch).loss
            if loss.dim() > 0:
                loss = loss.mean()
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
            steps += 1
            pbar.set_postfix(loss=f"{epoch_loss / steps:.4f}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    state = model.module.state_dict() if isinstance(model, nn.DataParallel) else model.state_dict()
    ckpt_path = args.out_dir / "model.pt"
    torch.save(state, ckpt_path)

    maps_path = args.out_dir / "label_maps.json"
    with maps_path.open("w", encoding="utf-8") as f:
        json.dump(
            {
                "label2idx": {str(k): v for k, v in label2idx.items()},
                "idx2label": {str(k): v for k, v in idx2label.items()},
                "num_labels": num_labels,
            },
            f,
            indent=2,
        )

    y_test = [int(row["syndrome_id"]) for _, row in test_df.iterrows()]
    model.eval()
    correct = {1: 0, 5: 0}
    n = 0
    with torch.no_grad():
        for batch in tqdm(test_loader, desc="eval"):
            batch = {k: v.to(device) for k, v in batch.items()}
            logits = model(**batch).logits
            batch_size = logits.shape[0]
            for i in range(batch_size):
                true_sid = y_test[n]
                top_idx = torch.topk(logits[i], min(5, num_labels)).indices.tolist()
                pred_sids = [idx2label[j] for j in top_idx]
                if pred_sids[0] == true_sid:
                    correct[1] += 1
                if true_sid in pred_sids[:5]:
                    correct[5] += 1
                n += 1

    metrics = {
        "model": "vilt",
        "checkpoint": rel_repo_path(ckpt_path),
        "train_csv": rel_repo_path(args.train_csv),
        "test_csv": rel_repo_path(args.test_csv),
        "n_train": int(len(train_df)),
        "n_train_aug": int(len(train_aug_df)),
        "augment": args.augment,
        "n_test": int(len(test_df)),
        "n_classes": num_labels,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "top1_accuracy": correct[1] / max(n, 1),
        "top5_accuracy": correct[5] / max(n, 1),
    }

    args.results_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = args.metrics_path or (args.results_dir / "vilt_metrics.json")
    with metrics_path.open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print(json.dumps(metrics, indent=2))
    print(f"Wrote {ckpt_path}")
    print(f"Wrote {metrics_path}")


if __name__ == "__main__":
    main()

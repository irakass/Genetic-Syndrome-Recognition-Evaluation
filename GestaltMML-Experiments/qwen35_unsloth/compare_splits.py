#!/usr/bin/env python3
"""Compare Qwen vs ViLT (notebook) train/test splits on the same GMDB pool."""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import pandas as pd
import yaml

from paths import pkg_path, repo_path


def load_gallery(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    col = "split" if "split" in df.columns else "label"
    return df[df[col] == 1]


def build_total_df(cfg: dict) -> pd.DataFrame:
    raw = pd.read_csv(repo_path(cfg["metadata"]["image_metadata"]), sep="\t")
    if "disorder_names" not in raw.columns:
        raw["disorder_names"] = raw["internal_syndrome_name"]
    meta = raw.copy()
    meta["ethnicity_sub_category"] = meta["ethnicity_sub_category"].fillna("unknown")

    paths = [
        cfg["metadata"]["rare_gallery"],
        cfg["metadata"]["rare_test"],
        cfg["metadata"]["frequent_gallery"],
        cfg["metadata"]["frequent_test"],
    ]
    gallery_ids = set(
        pd.concat([load_gallery(repo_path(p)) for p in paths])["image_id"].astype(int)
    )
    meta = meta[meta["image_id"].isin(gallery_ids)]

    crops_dir = repo_path(cfg["images"]["crops_dir"])
    keep = meta["image_id"].apply(
        lambda i: (crops_dir / f"{int(i)}_aligned.jpg").is_file()
    )
    return meta[keep].copy().reset_index(drop=True)


def split_qwen(df: pd.DataFrame, seed: int, test_fraction: float) -> tuple[set[int], set[int]]:
    test_ids: set[int] = set()
    for sid in df["internal_syndrome_id"].unique():
        sub = df[df["internal_syndrome_id"] == sid]
        n_test = max(1, int(len(sub) * test_fraction))
        test_ids.update(
            sub.sample(n=min(n_test, len(sub)), random_state=seed)["image_id"].astype(int)
        )
    all_ids = set(df["image_id"].astype(int))
    return all_ids - test_ids, test_ids


def split_vilt_notebook(df: pd.DataFrame, seed: int) -> tuple[set[int], set[int]]:
    """GestaltMML_Training.ipynb: test from present_features not-null, len//10 per class."""
    total_nonull = df[df["present_features"].notnull()].copy()
    random.seed(seed)
    test_ids: set[int] = set()
    for label in total_nonull["internal_syndrome_id"].unique():
        sub = total_nonull[total_nonull["internal_syndrome_id"] == label]
        ids_list = sorted(sub["image_id"].astype(int).unique())
        n = len(ids_list) // 10
        if n > 0:
            test_ids.update(random.sample(ids_list, n))
    test_rows = total_nonull[total_nonull["image_id"].isin(test_ids)]
    train_df = df.drop(test_rows.index).reset_index(drop=True)
    return set(train_df["image_id"].astype(int)), set(test_rows["image_id"].astype(int))


def jaccard(a: set[int], b: set[int]) -> float:
    if not a and not b:
        return 1.0
    u = a | b
    return len(a & b) / len(u) if u else 0.0


def export_vilt_csvs(train_df: pd.DataFrame, test_df: pd.DataFrame, cfg: dict) -> None:
    from prepare_splits import build_clinical_text, load_hpo_lookup

    crops_dir = repo_path(cfg["images"]["crops_dir"])
    with repo_path(cfg["metadata"]["omim_summarized"]).open(encoding="utf-8") as f:
        omim = json.load(f)
    hpo = load_hpo_lookup(repo_path(cfg["metadata"]["hp_json"]))

    def to_csv(part: pd.DataFrame) -> pd.DataFrame:
        rows = []
        for _, row in part.iterrows():
            img = crops_dir / f"{int(row['image_id'])}_aligned.jpg"
            rows.append(
                {
                    "image_id": int(row["image_id"]),
                    "image_path": str(img.resolve()),
                    "text": build_clinical_text(row, omim, hpo),
                    "syndrome_id": int(row["internal_syndrome_id"]),
                    "syndrome_name": str(
                        row.get("disorder_names") or row["internal_syndrome_name"]
                    ),
                }
            )
        return pd.DataFrame(rows)

    out_dir = pkg_path("data")
    out_dir.mkdir(parents=True, exist_ok=True)
    train_path = out_dir / "train_vilt.csv"
    test_path = out_dir / "test_vilt.csv"
    to_csv(train_df).to_csv(train_path, index=False)
    to_csv(test_df).to_csv(test_path, index=False)
    print(f"Wrote {train_path} ({len(train_df)}) and {test_path} ({len(test_df)})")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=pkg_path("config.yaml"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--test-fraction", type=float, default=0.1)
    parser.add_argument("--export-vilt", action="store_true")
    args = parser.parse_args()

    with args.config.open(encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    df = build_total_df(cfg)
    q_train, q_test = split_qwen(df, args.seed, args.test_fraction)
    v_train, v_test = split_vilt_notebook(df, args.seed)

    qwen_train_csv = set(pd.read_csv(pkg_path("data", "train.csv"))["image_id"].astype(int))
    qwen_test_csv = set(pd.read_csv(pkg_path("data", "test.csv"))["image_id"].astype(int))

    report = {
        "pool": {
            "n_images_with_crops": len(df),
            "n_syndromes": int(df["internal_syndrome_id"].nunique()),
            "n_present_features_notnull": int(df["present_features"].notnull().sum()),
        },
        "qwen_split": {
            "rule": "per syndrome: max(1, floor(10%)) test, seed=42, all crop images",
            "n_train": len(q_train),
            "n_test": len(q_test),
            "matches_csv_on_disk": q_train == qwen_train_csv and q_test == qwen_test_csv,
        },
        "vilt_notebook_split": {
            "rule": "test from present_features not-null; len(class)//10; train=full pool minus test",
            "n_train": len(v_train),
            "n_test": len(v_test),
        },
        "overlap_qwen_vs_vilt": {
            "train_jaccard": round(jaccard(q_train, v_train), 4),
            "test_jaccard": round(jaccard(q_test, v_test), 4),
            "test_ids_shared": len(q_test & v_test),
            "test_only_qwen": len(q_test - v_test),
            "test_only_vilt": len(v_test - q_test),
        },
        "metrics_not_directly_comparable": True,
        "qwen_on_current_split": {},
        "vilt_notebook_historical_run": {
            "top1_argmax": 0.75,
            "top10": 0.847,
            "top50": 0.916,
            "top100": 0.945,
            "n_test_images_saved_run": 379,
            "note": "Notebook outputs on older GMDB snapshot; not reproducible on v1.1.0 crops pool.",
        },
    }

    for name, path in [
        ("sft", pkg_path("results", "metrics.json")),
        ("linear_probe", pkg_path("results", "linear_probe_metrics_lora.json")),
    ]:
        if path.is_file():
            report["qwen_on_current_split"][name] = json.loads(path.read_text(encoding="utf-8"))

    out = pkg_path("results", "split_comparison.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(json.dumps(report, indent=2))
    print(f"Wrote {out}")

    if args.export_vilt:
        export_vilt_csvs(
            df[df["image_id"].isin(v_train)],
            df[df["image_id"].isin(v_test)],
            cfg,
        )


if __name__ == "__main__":
    main()

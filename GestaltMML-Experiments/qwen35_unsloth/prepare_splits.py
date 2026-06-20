#!/usr/bin/env python3
"""Build train/test CSV splits for Qwen3.5 + Unsloth (does not modify repo notebooks)."""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import pandas as pd
import yaml

from paths import pkg_path, repo_path


def load_hpo_lookup(hp_path: Path) -> dict[str, str]:
    if not hp_path.is_file():
        return {}
    with hp_path.open(encoding="utf-8") as f:
        hpo_data = json.load(f)
    lookup: dict[str, str] = {}
    for term in hpo_data.get("graphs", [{}])[0].get("nodes", []):
        tid = term.get("id", "")
        if tid.startswith("http") and "HP_" in tid:
            num = tid.rsplit("/", 1)[-1].replace("HP_", "")
            lookup[num] = term.get("lbl", "")
    return lookup


def find_hpo_label(hpo_id: str, lookup: dict[str, str]) -> str:
    key = hpo_id.replace("HP:", "").strip()
    return lookup.get(key, "")


def build_clinical_text(row: pd.Series, omim: dict, hpo_lookup: dict[str, str]) -> str:
    age = str(row.get("age_year", ""))
    month = str(row.get("age_month", ""))
    gender = str(row.get("gender", ""))
    ethnicity = str(row.get("ethnicity_sub_category", "unknown"))
    demographic = (
        f"Sex {gender} Age {age} years {month} months Ethnicity {ethnicity} "
    )
    entry = row.get("present_features")
    if pd.isna(entry) or entry == "":
        disorder = row.get("disorder_names") or row.get("internal_syndrome_name", "")
        desc = omim.get(disorder, disorder) if isinstance(omim, dict) else disorder
        tmp = demographic + " " + str(desc)
    else:
        tmp = demographic
        for hpo_id in str(entry).split(";"):
            hpo_id = hpo_id.strip()
            if not hpo_id:
                continue
            num = hpo_id[3:] if hpo_id.upper().startswith("HP:") else hpo_id
            lbl = find_hpo_label(num, hpo_lookup)
            if lbl:
                tmp += lbl + " "
    for ch in ",.()":
        tmp = tmp.replace(ch, "")
    tmp = tmp.replace("and", "").strip()
    return tmp


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=pkg_path("config.yaml"))
    parser.add_argument("--max-samples", type=int, default=0, help="0 = no limit")
    parser.add_argument("--test-fraction", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    with args.config.open(encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    meta_path = repo_path(cfg["metadata"]["image_metadata"])
    raw = pd.read_csv(meta_path, sep="\t")

    if "disorder_names" not in raw.columns:
        raw["disorder_names"] = raw["internal_syndrome_name"]

    rare_train = pd.read_csv(repo_path(cfg["metadata"]["rare_gallery"]))
    rare_test = pd.read_csv(repo_path(cfg["metadata"]["rare_test"]))
    fre_train = pd.read_csv(repo_path(cfg["metadata"]["frequent_gallery"]))
    fre_test = pd.read_csv(repo_path(cfg["metadata"]["frequent_test"]))

    def filter_gallery(df: pd.DataFrame) -> pd.DataFrame:
        col = "split" if "split" in df.columns else "label"
        return df[df[col] == 1]

    rare_train = filter_gallery(rare_train)
    rare_test = filter_gallery(rare_test)
    fre_train = filter_gallery(fre_train)
    fre_test = filter_gallery(fre_test)

    image_ids = set(
        pd.concat([rare_train, rare_test, fre_train, fre_test])["image_id"].astype(int)
    )
    meta = raw[raw["image_id"].isin(image_ids)].copy()
    meta["ethnicity_sub_category"] = meta["ethnicity_sub_category"].fillna("unknown")

    crops_dir = repo_path(cfg["images"]["crops_dir"])
    omim_path = repo_path(cfg["metadata"]["omim_summarized"])
    with omim_path.open(encoding="utf-8") as f:
        omim = json.load(f)
    hpo_lookup = load_hpo_lookup(repo_path(cfg["metadata"]["hp_json"]))

    rows = []
    for _, row in meta.iterrows():
        fname = f"{int(row['image_id'])}_aligned.jpg"
        img_path = crops_dir / fname
        if not img_path.is_file():
            continue
        text = build_clinical_text(row, omim, hpo_lookup)
        syndrome_id = int(row["internal_syndrome_id"])
        syndrome_name = str(row.get("disorder_names") or row["internal_syndrome_name"])
        rows.append(
            {
                "image_id": int(row["image_id"]),
                "image_path": str(img_path.resolve()),
                "text": text,
                "syndrome_id": syndrome_id,
                "syndrome_name": syndrome_name,
            }
        )

    df = pd.DataFrame(rows)
    if df.empty:
        raise SystemExit("No rows with existing images under crops_dir.")

    random.seed(args.seed)
    test_ids: set[int] = set()
    for sid in df["syndrome_id"].unique():
        sub = df[df["syndrome_id"] == sid]
        n_test = max(1, int(len(sub) * args.test_fraction))
        test_ids.update(sub.sample(n=min(n_test, len(sub)), random_state=args.seed)["image_id"])

    test_df = df[df["image_id"].isin(test_ids)].reset_index(drop=True)
    train_df = df[~df["image_id"].isin(test_ids)].reset_index(drop=True)

    if args.max_samples > 0:
        train_df = train_df.head(args.max_samples).reset_index(drop=True)
        test_df = test_df.head(max(1, args.max_samples // 10)).reset_index(drop=True)

    out_dir = pkg_path("data")
    out_dir.mkdir(parents=True, exist_ok=True)
    train_csv = out_dir / "train.csv"
    test_csv = out_dir / "test.csv"
    train_df.to_csv(train_csv, index=False)
    test_df.to_csv(test_csv, index=False)

    print(f"Wrote {len(train_df)} train / {len(test_df)} test rows")
    print(f"  {train_csv}")
    print(f"  {test_csv}")


if __name__ == "__main__":
    main()

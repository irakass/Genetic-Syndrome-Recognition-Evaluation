#!/usr/bin/env python3
"""Train/test CSVs using GestaltMML_Training.ipynb pool and split logic."""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import pandas as pd
import yaml

from paths import pkg_path, repo_path


def build_notebook_total_df(cfg: dict) -> pd.DataFrame:
    """Match GestaltMML_Training.ipynb cells 1–9 (gallery pool, not crops-only)."""
    raw = pd.read_csv(repo_path(cfg["metadata"]["image_metadata"]), sep="\t")
    meta = raw.copy()
    if "disorder_names" not in meta.columns:
        meta["disorder_names"] = meta["internal_syndrome_name"]
    meta["ethnicity_sub_category"] = meta["ethnicity_sub_category"].fillna("unknown")

    gmdb_rare_train = pd.read_csv(repo_path(cfg["metadata"]["rare_gallery"]))
    gmdb_rare_test = pd.read_csv(repo_path(cfg["metadata"]["rare_test"]))
    gmdb_fre_train = pd.read_csv(repo_path(cfg["metadata"]["frequent_gallery"]))
    gmdb_fre_test = pd.read_csv(repo_path(cfg["metadata"]["frequent_test"]))

    rare_train = gmdb_rare_train[gmdb_rare_train["split"] == 1]
    rare_test = gmdb_rare_test[gmdb_rare_test["split"] == 1]

    fre_train_ids = gmdb_fre_train["image_id"].unique()
    fre_test_ids = gmdb_fre_test["image_id"].unique()
    freq_train = meta[meta["image_id"].isin(fre_train_ids)]
    freq_test = meta[meta["image_id"].isin(fre_test_ids)]
    rare_train_m = meta[meta["image_id"].isin(rare_train["image_id"])]
    rare_test_m = meta[meta["image_id"].isin(rare_test["image_id"])]

    total_df = pd.concat([rare_train_m, rare_test_m, freq_train, freq_test], ignore_index=True)
    total_df = total_df.drop_duplicates(subset=["image_id"], keep="first").reset_index(drop=True)
    return total_df


def split_notebook(total_df: pd.DataFrame, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Cells 12–15: test from present_features; len(class)//10 per syndrome."""
    total_nonull = total_df[total_df["present_features"].notnull()].copy()
    random.seed(seed)
    test_im_id: list[int] = []
    for label in total_nonull["internal_syndrome_id"].unique():
        temp_df = total_nonull[total_nonull["internal_syndrome_id"] == label]
        tmp_im_id = temp_df["image_id"].astype(int).tolist()
        n = len(tmp_im_id) // 10
        if n > 0:
            test_im_id.extend(random.sample(sorted(tmp_im_id), n))

    total_test = total_nonull[total_nonull["image_id"].isin(test_im_id)].copy()
    total_train = total_df.drop(total_test.index).reset_index(drop=True)
    total_test = total_test.reset_index(drop=True)

    if "disorder_names" not in total_train.columns:
        total_train["disorder_names"] = total_train["internal_syndrome_name"]
    if "disorder_names" not in total_test.columns:
        total_test["disorder_names"] = total_test["internal_syndrome_name"]
    return total_train, total_test


def load_hpo_nodes(hp_path: Path) -> list[dict]:
    with hp_path.open(encoding="utf-8") as f:
        hpo_data = json.load(f)
    return hpo_data.get("graphs", [{}])[0].get("nodes", [])


def find_disease_description(hpo_id: str, nodes: list[dict]) -> str:
    """Notebook cell 18: match HP id in node URLs."""
    for term in nodes[5:-24]:
        tid = term.get("id", "")
        if hpo_id in tid:
            return term.get("lbl", "") or ""
    return ""


def build_text_train(row: pd.Series, omim: dict, nodes: list[dict]) -> str:
    age = str(row["age_year"])
    month = str(row["age_month"])
    gender = str(row["gender"])
    ethnicity = str(row["ethnicity_sub_category"])
    demographic = (
        f"Sex {gender} Age {age} years {month} months Ethnicity {ethnicity} "
    )
    entry = row["present_features"]
    if pd.isnull(entry):
        disorder_name = row["disorder_names"]
        disorder_desc = omim.get(disorder_name, disorder_name)
        tmp = demographic + " " + str(disorder_desc)
    else:
        tmp = demographic
        for hpo_id in str(entry).split(";"):
            desc = find_disease_description(hpo_id[3:], nodes) or ""
            tmp += desc + " "
    for ch in ",.()":
        tmp = tmp.replace(ch, "")
    return tmp.replace("and", "").strip()


def build_text_test(row: pd.Series, nodes: list[dict]) -> str:
    """Test split: no OMIM fallback when present_features is null (notebook)."""
    age = str(row["age_year"])
    month = str(row["age_month"])
    gender = str(row["gender"])
    ethnicity = str(row["ethnicity_sub_category"])
    demographic = (
        f"Sex {gender} Age {age} years {month} months Ethnicity {ethnicity} "
    )
    entry = row["present_features"]
    if pd.isnull(entry):
        tmp = demographic + " "
    else:
        tmp = demographic
        for hpo_id in str(entry).split(";"):
            desc = find_disease_description(hpo_id[3:], nodes) or ""
            tmp += desc + " "
    for ch in ",.()":
        tmp = tmp.replace(ch, "")
    return tmp.replace("and", "").strip()


def to_csv_rows(
    part: pd.DataFrame, crops_dir: Path, omim: dict, nodes: list[dict], *, is_test: bool
) -> pd.DataFrame:
    rows = []
    missing = 0
    for _, row in part.iterrows():
        img = crops_dir / f"{int(row['image_id'])}_aligned.jpg"
        if not img.is_file():
            missing += 1
            continue
        text_fn = build_text_test if is_test else build_text_train
        rows.append(
            {
                "image_id": int(row["image_id"]),
                "image_path": str(img.resolve()),
                "text": (
                    build_text_test(row, nodes)
                    if is_test
                    else build_text_train(row, omim, nodes)
                ),
                "syndrome_id": int(row["internal_syndrome_id"]),
                "syndrome_name": str(row.get("disorder_names") or row["internal_syndrome_name"]),
            }
        )
    if missing:
        print(f"Warning: skipped {missing} rows without {crops_dir}/*_aligned.jpg")
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=pkg_path("config.yaml"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    with args.config.open(encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    total_df = build_notebook_total_df(cfg)
    train_meta, test_meta = split_notebook(total_df, args.seed)

    crops_dir = repo_path(cfg["images"]["crops_dir"])
    with repo_path(cfg["metadata"]["omim_summarized"]).open(encoding="utf-8") as f:
        omim = json.load(f)
    nodes = load_hpo_nodes(repo_path(cfg["metadata"]["hp_json"]))

    train_df = to_csv_rows(train_meta, crops_dir, omim, nodes, is_test=False)
    test_df = to_csv_rows(test_meta, crops_dir, omim, nodes, is_test=True)

    out_dir = pkg_path("data")
    out_dir.mkdir(parents=True, exist_ok=True)
    train_path = out_dir / "train_notebook.csv"
    test_path = out_dir / "test_notebook.csv"
    train_df.to_csv(train_path, index=False)
    test_df.to_csv(test_path, index=False)

    print(f"Pool {len(total_df)} | train {len(train_df)} | test {len(test_df)}")
    print(f"  {train_path}")
    print(f"  {test_path}")
    print(f"  train syndromes: {train_df['syndrome_id'].nunique()}")
    print(f"  test syndromes: {test_df['syndrome_id'].nunique()}")


if __name__ == "__main__":
    main()

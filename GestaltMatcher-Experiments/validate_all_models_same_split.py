#!/usr/bin/env python3
"""
Validate trained ArcFace / Buffalo / AdaFace / LVFace models on the same retrieval protocol.

Pipeline per model:
1) Build gallery encodings from the SAME image pool (gmdb_crops) via predict.py
2) Evaluate with the SAME metadata splits (frequent/rare protocol from evaluate_ensemble.py)
3) Save one combined CSV with metrics for all models.
"""

import argparse
import csv
import json
import os
import subprocess
import sys
import time

import numpy as np
import pandas as pd
from sklearn.metrics import pairwise_distances


def _to_np(s):
    return np.array(s.tolist() if hasattr(s, "tolist") else s, dtype=object)


def prep_csv(df, is_pickle=False):
    df = df.groupby("img_name").agg(lambda x: list(x)).reset_index()
    if not is_pickle:
        df.representations = df.representations.apply(lambda x: np.array([json.loads(i) for i in x]))
    df.img_name = df.img_name.apply(lambda x: x.split("_")[0])
    return df


def eval_fn(gallery_df, gallery_set_representations, test_set_representations, test_synd_ids):
    test_set_representations = [
        np.array([test_set_representations[j][i] for j in range(len(test_set_representations))])
        for i in range(len(test_set_representations[0]))
    ]
    gallery_set_representations = [
        np.array([gallery_set_representations[j][i] for j in range(len(gallery_set_representations))])
        for i in range(len(gallery_set_representations[0]))
    ]

    dists = np.stack(
        [pairwise_distances(test_set_representations[i], gallery_set_representations[i], "cosine")
         for i in range(len(test_set_representations))],
        axis=1,
    )
    ranked_dists = np.argsort(np.mean(dists, axis=1), axis=1)
    ranked_synds = gallery_df.values[ranked_dists][:, :, -1]

    guessed_all = np.array(
        [ranked_synds[i][np.sort(np.unique(ranked_synds[i], return_index=True)[1])] for i in range(len(ranked_synds))]
    )

    acc_per = []
    for n in [1, 5, 10, 30]:
        acc_per.append(
            sum(
                [
                    sum(tl in g[0:n] for g in guessed_all[np.where(test_synd_ids == tl)[0]])
                    / len(np.where(test_synd_ids == tl)[0])
                    for tl in list(set(test_synd_ids))
                ]
            ) / len(list(set(test_synd_ids)))
        )
    return acc_per


def evaluate_encoding_file(encoding_pkl, metadata_dir, synd_lookup_table, dataset_version):
    representation_df = prep_csv(pd.read_pickle(encoding_pkl), is_pickle=True)
    repr_names = _to_np(representation_df["img_name"])

    def get_reps(gallery_ids, test_ids):
        gallery_set_representations = representation_df.representations.values[
            np.nonzero(_to_np(gallery_ids).reshape(-1, 1) == repr_names)[1]
        ]
        test_set_representations = representation_df.representations.values[
            np.nonzero(_to_np(test_ids).reshape(-1, 1) == repr_names)[1]
        ]
        return gallery_set_representations, test_set_representations

    out = {}

    # Frequent / Frequent
    gallery_df = pd.read_csv(os.path.join(metadata_dir, f"gmdb_frequent_gallery_images_{dataset_version}.csv"))
    gallery_df["synd_id"] = np.array([np.where(synd_lookup_table == sid)[0][0] for sid in gallery_df.label])
    test_df = pd.read_csv(os.path.join(metadata_dir, f"gmdb_frequent_test_images_{dataset_version}.csv"))
    test_synd_ids = np.array([np.where(synd_lookup_table == sid)[0][0] for sid in test_df.label])
    gallery_df["image_id"] = gallery_df["image_id"].astype(str)
    test_df["image_id"] = test_df["image_id"].astype(str)
    g_rep, t_rep = get_reps(gallery_df["image_id"], test_df["image_id"])
    out["frequent_frequent"] = eval_fn(gallery_df, g_rep, t_rep, test_synd_ids)

    # Rare / Rare
    gallery_df = pd.read_csv(os.path.join(metadata_dir, f"gmdb_rare_gallery_images_{dataset_version}.csv"))
    gallery_df["synd_id"] = np.array([sid for sid in gallery_df.label])
    test_df = pd.read_csv(os.path.join(metadata_dir, f"gmdb_rare_test_images_{dataset_version}.csv"))
    gallery_df["image_id"] = gallery_df["image_id"].astype(str)
    test_df["image_id"] = test_df["image_id"].astype(str)
    acc_per_list = []
    num_splits = int(max(gallery_df.split) + 1)
    for test_split in range(num_splits):
        test_synd_ids = np.array([sid for sid in test_df[test_df.split == test_split].label])
        gallery_df_split = gallery_df[gallery_df.split == test_split]
        g_rep, t_rep = get_reps(
            gallery_df[gallery_df.split == test_split]["image_id"],
            test_df[test_df.split == test_split]["image_id"],
        )
        acc_per_list.append(eval_fn(gallery_df_split, g_rep, t_rep, test_synd_ids))
    out["rare_rare"] = np.mean(np.array(acc_per_list), axis=0).tolist()

    # Frequent / Frequent+Rare
    gallery_df1 = pd.read_csv(os.path.join(metadata_dir, f"gmdb_frequent_gallery_images_{dataset_version}.csv"))
    gallery_df2 = pd.read_csv(os.path.join(metadata_dir, f"gmdb_rare_gallery_images_{dataset_version}.csv"))
    gallery_df = pd.concat([gallery_df1, gallery_df2])
    gallery_df["synd_id"] = np.array([sid for sid in gallery_df.label])
    test_df = pd.read_csv(os.path.join(metadata_dir, f"gmdb_frequent_test_images_{dataset_version}.csv"))
    gallery_df["image_id"] = gallery_df["image_id"].astype(str)
    test_df["image_id"] = test_df["image_id"].astype(str)
    acc_per_list = []
    num_splits = int(max(gallery_df.dropna().split) + 1)
    for test_split in range(num_splits):
        test_synd_ids = np.array([sid for sid in test_df.label])
        gallery_df_split = gallery_df.fillna(test_split)
        gallery_df_split = gallery_df_split[gallery_df_split.split == test_split].reset_index()
        g_rep, t_rep = get_reps(
            gallery_df_split[gallery_df_split.split == test_split]["image_id"],
            test_df["image_id"],
        )
        acc_per_list.append(eval_fn(gallery_df_split, g_rep, t_rep, test_synd_ids))
    out["frequent_all"] = np.mean(np.array(acc_per_list), axis=0).tolist()

    # Rare / Frequent+Rare
    gallery_df1 = pd.read_csv(os.path.join(metadata_dir, f"gmdb_frequent_gallery_images_{dataset_version}.csv"))
    gallery_df2 = pd.read_csv(os.path.join(metadata_dir, f"gmdb_rare_gallery_images_{dataset_version}.csv"))
    gallery_df = pd.concat([gallery_df1, gallery_df2])
    gallery_df["synd_id"] = np.array([sid for sid in gallery_df.label])
    test_df = pd.read_csv(os.path.join(metadata_dir, f"gmdb_rare_test_images_{dataset_version}.csv"))
    gallery_df["image_id"] = gallery_df["image_id"].astype(str)
    test_df["image_id"] = test_df["image_id"].astype(str)
    acc_per_list = []
    num_splits = int(max(gallery_df.dropna().split) + 1)
    for test_split in range(num_splits):
        test_synd_ids = np.array([sid for sid in test_df[test_df.split == test_split].label])
        gallery_df_split = gallery_df.fillna(test_split)
        gallery_df_split = gallery_df_split[gallery_df_split.split == test_split].reset_index()
        g_rep, t_rep = get_reps(
            gallery_df_split[gallery_df_split.split == test_split]["image_id"],
            test_df[test_df.split == test_split]["image_id"],
        )
        acc_per_list.append(eval_fn(gallery_df_split, g_rep, t_rep, test_synd_ids))
    out["rare_all"] = np.mean(np.array(acc_per_list), axis=0).tolist()

    return out


def run_cmd(cmd, cwd):
    subprocess.run(cmd, cwd=cwd, check=True)


def parse_args():
    p = argparse.ArgumentParser(description="Unified retrieval validation for old+new models on same split")
    p.add_argument("--repo_root", type=str, default=".")
    p.add_argument("--saved_models_dir", type=str, default="saved_models")
    p.add_argument("--dataset_version", type=str, default="v1.1.0")
    p.add_argument("--data_dir", type=str, default="data")
    p.add_argument("--device", type=str, choices=["cpu", "cuda", "mps"], default="cuda")
    p.add_argument("--output_csv", type=str, default="all_models_retrieval_summary.csv")
    p.add_argument("--encodings_dir", type=str, default="data/gallery_encodings_compare")
    p.add_argument("--reuse_existing_encodings", action="store_true", default=False)
    p.add_argument("--python_exec", type=str, default=sys.executable)
    p.add_argument(
        "--merge_existing_csv",
        action="store_true",
        default=False,
        help="Keep rows from existing output CSV whose model_name is not re-evaluated",
    )
    p.add_argument(
        "--model_name_contains",
        type=str,
        default="",
        help="If set, only evaluate checkpoints whose filename contains this substring.",
    )
    return p.parse_args()


def main():
    args = parse_args()
    repo_root = os.path.abspath(args.repo_root)
    saved_models_dir = os.path.join(repo_root, args.saved_models_dir)
    enc_dir = os.path.join(repo_root, args.encodings_dir)
    os.makedirs(enc_dir, exist_ok=True)

    metadata_dir = os.path.join(repo_root, args.data_dir, "GestaltMatcherDB", args.dataset_version, "gmdb_metadata")
    gallery_dir = os.path.join(repo_root, args.data_dir, "GestaltMatcherDB", args.dataset_version, "gmdb_crops")
    lookup_path = os.path.join(repo_root, f"lookup_table_gmdb_{args.dataset_version}.txt")
    with open(lookup_path, "r", encoding="utf-8") as f:
        synd_lookup_table = np.array(json.loads(f.readlines()[1]))

    all_saved = sorted(os.listdir(saved_models_dir))
    last_files = [f for f in all_saved if f.endswith(".pth") and "_last_model" in f]
    best_files = [
        f for f in all_saved
        if f.endswith("_best_model.pt")
        and os.path.isfile(os.path.join(saved_models_dir, f.replace("_best_model.pt", "_last_model.pth")))
    ]
    arcface_ckpts = sorted(set(
        [f for f in last_files if "face_" not in f and "lvface_" not in f and "adaface_" not in f and (
            "glint360k" in f or "buffalo_l_w600k_r50" in f
        )]
        + [f for f in last_files if "lvface_" in f]
        + [f for f in last_files if "adaface_" in f]
        + [f for f in best_files if "face_" not in f and "lvface_" not in f and "adaface_" not in f and (
            "glint360k" in f or "buffalo_l_w600k_r50" in f
        )]
        + [f for f in best_files if "lvface_" in f]
        + [f for f in best_files if "adaface_" in f]
    ))
    if args.model_name_contains:
        needle = args.model_name_contains
        arcface_ckpts = [f for f in arcface_ckpts if needle in f]
        print(f"Filtered to models matching {needle!r}: {len(arcface_ckpts)} checkpoints")

    rows = []

    for fn in arcface_ckpts:
        ckpt = os.path.join(saved_models_dir, fn)
        model_id = os.path.splitext(fn)[0]
        enc_pkl = os.path.join(enc_dir, f"{model_id}.pkl")
        started = time.time()
        try:
            if not (args.reuse_existing_encodings and os.path.exists(enc_pkl)):
                cmd = [
                    args.python_exec,
                    "predict.py",
                    "--model_a_path", fn,
                    "--model_b_path", "None",
                    "--model_c_path", "None",
                    "--save_as_pickle",
                    "--data", gallery_dir,
                    "--save_dir", enc_dir,
                    "--output_name", os.path.basename(enc_pkl),
                    "--device", args.device,
                ]
                run_cmd(cmd, repo_root)
            m = evaluate_encoding_file(enc_pkl, metadata_dir, synd_lookup_table, args.dataset_version)
            if "buffalo_l" in model_id:
                family = "buffalo_l"
            elif "lvface_" in model_id:
                family = "lvface"
            elif "adaface_" in model_id:
                family = "adaface"
            else:
                family = "arcface"
            rows.append({"model_name": model_id, "model_family": family, "status": "ok", "elapsed_seconds": time.time() - started, **flatten_metrics(m)})
        except Exception as e:
            if "buffalo_l" in model_id:
                family = "buffalo_l"
            elif "lvface_" in model_id:
                family = "lvface"
            elif "adaface_" in model_id:
                family = "adaface"
            else:
                family = "arcface"
            rows.append({"model_name": model_id, "model_family": family, "status": f"error: {e}", "elapsed_seconds": time.time() - started, **empty_metrics()})

    out_csv = os.path.join(repo_root, args.output_csv)
    fieldnames = ["model_name", "model_family", "status", "elapsed_seconds"] + list(empty_metrics().keys())
    if args.merge_existing_csv and os.path.isfile(out_csv):
        with open(out_csv, "r", encoding="utf-8") as f:
            existing = list(csv.DictReader(f))
        new_ids = {r["model_name"] for r in rows}
        keep = [r for r in existing if r.get("model_name") not in new_ids]
        rows = keep + rows

    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for row in rows:
            w.writerow(row)
    print(f"Wrote summary: {out_csv}")
    print(f"Total models: {len(rows)}, OK: {sum(1 for r in rows if r['status'] == 'ok')}")


def flatten_metrics(m):
    out = {}
    for key, vals in m.items():
        out[f"{key}_top1"] = vals[0]
        out[f"{key}_top5"] = vals[1]
        out[f"{key}_top10"] = vals[2]
        out[f"{key}_top30"] = vals[3]
    return out


def empty_metrics():
    keys = {}
    for key in ["frequent_frequent", "rare_rare", "frequent_all", "rare_all"]:
        for k in ["top1", "top5", "top10", "top30"]:
            keys[f"{key}_{k}"] = ""
    return keys


if __name__ == "__main__":
    main()

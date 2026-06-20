#!/usr/bin/env python3
"""
Build gallery encodings for multi-model retrieval ensembles, evaluate the GestaltMatcher
protocol, and append one row to all_models_retrieval_summary.csv.

Default 4-model ensemble: 3 ArcFace (R50 + R100 + ONNX R100) + Buffalo_L s2 last.
Optional --adaface_path adds a 5th model (e.g. AdaFace IR-101 s2 best, 100 epochs).

Use --use_best / --run_all_best for best checkpoints where available (s3 R50 best,
s2 Buffalo/AdaFace best). R100 has no separate best file — last checkpoint is used.

Each backbone uses flip + gray test-time augmentation (4 embeddings per model).
All embeddings are averaged in cosine distance, as in evaluate_ensemble.py.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass

import numpy as np
import pandas as pd

from validate_all_models_same_split import empty_metrics, evaluate_encoding_file, flatten_metrics


DEFAULT_MODEL_A = "s1_glint360k_r50_512d_gmdb__v1.1.0_bs64_size112_channels3_last_model.pth"
DEFAULT_MODEL_B = "s2_glint360k_r100_512d_gmdb__v1.1.0_bs128_size112_channels3_last_model.pth"
DEFAULT_MODEL_C = "glint360k_r100.onnx"
DEFAULT_BUFFALO = "s2_buffalo_l_w600k_r50_512d_gmdb__v1.1.0_bs64_size112_channels3_last_model.pth"
DEFAULT_ADAFACE = "s2_adaface_ir101_webface12m_512d_gmdb__v1.1.0_bs32_size112_channels3_best_model.pt"
DEFAULT_ENSEMBLE_NAME = "ensemble_arcface3_buffalo_l_s2_last_v1.1.0"
DEFAULT_ENSEMBLE_NAME_5 = "ensemble_arcface3_buffalo_l_adaface_s2_best_v1.1.0"

BEST_MODEL_A = "s3_glint360k_r50_512d_gmdb__v1.1.0_bs64_size112_channels3_best_model.pt"
BEST_MODEL_B = DEFAULT_MODEL_B
BEST_BUFFALO = "s2_buffalo_l_w600k_r50_512d_gmdb__v1.1.0_bs64_size112_channels3_best_model.pt"
BEST_ADAFACE = DEFAULT_ADAFACE
BEST_ENSEMBLE_ARC3 = "ensemble_arcface3_best_v1.1.0"
BEST_ENSEMBLE_4 = "ensemble_arcface3_buffalo_l_s2_best_v1.1.0"
BEST_ENSEMBLE_5 = "ensemble_arcface3_buffalo_l_adaface_s2_best_v1.1.0"
S4_R100_LAST = "s4_glint360k_r100_512d_gmdb__v1.1.0_bs128_size112_channels3_last_model.pth"
S4_R100_BEST = "s4_glint360k_r100_512d_gmdb__v1.1.0_bs128_size112_channels3_best_model.pt"
ENSEMBLE_ARC3_S4 = "ensemble_arcface3_s4_r100_best_v1.1.0"
ENSEMBLE_5_S4 = "ensemble_arcface3_buffalo_l_adaface_s4_r100_best_v1.1.0"
ENSEMBLE_ARC3_100EP_BEST = "ensemble_arcface3_s3best_s4best_onnx_v1.1.0"
LEGACY_ARCFACE3_PKL = "arcface3_glint360k_r100.pkl"


@dataclass
class EnsembleConfig:
    model_a: str
    model_b: str
    model_c: str = DEFAULT_MODEL_C
    buffalo: str | None = None
    adaface: str | None = None
    ensemble_name: str = ""
    arcface_from_components: bool = False


def parse_args():
    p = argparse.ArgumentParser(description="Validate ArcFace + Buffalo (+ AdaFace) retrieval ensembles")
    p.add_argument("--repo_root", type=str, default=".")
    p.add_argument("--dataset_version", type=str, default="v1.1.0")
    p.add_argument("--data_dir", type=str, default="data")
    p.add_argument("--weight_dir", type=str, default="saved_models")
    p.add_argument("--encodings_dir", type=str, default="data/gallery_encodings_compare")
    p.add_argument("--output_csv", type=str, default="all_models_retrieval_summary.csv")
    p.add_argument("--device", type=str, choices=["cpu", "cuda", "mps"], default="cuda")
    p.add_argument("--python_exec", type=str, default=sys.executable)

    p.add_argument("--model_a_path", type=str, default=DEFAULT_MODEL_A)
    p.add_argument("--model_b_path", type=str, default=DEFAULT_MODEL_B)
    p.add_argument("--model_c_path", type=str, default=DEFAULT_MODEL_C)
    p.add_argument("--buffalo_path", type=str, default=DEFAULT_BUFFALO)
    p.add_argument("--adaface_path", type=str, default="")
    p.add_argument("--ensemble_name", type=str, default="")
    p.add_argument("--reuse_existing_encodings", action="store_true", default=False)
    p.add_argument(
        "--use_best",
        action="store_true",
        default=False,
        help="Best checkpoints: s3 R50 best, s2 Buffalo/AdaFace best; R100 stays last.",
    )
    p.add_argument(
        "--run_all_best",
        action="store_true",
        default=False,
        help="Run best ensembles: ArcFace×3, ×4 (+Buffalo), ×5 (+AdaFace).",
    )
    p.add_argument(
        "--run_s4_r100",
        action="store_true",
        default=False,
        help="ArcFace×3 with s4 R100 (100 ep.) instead of s2; also ×5 with Buffalo+AdaFace.",
    )
    p.add_argument(
        "--run_arcface3_100ep_best",
        action="store_true",
        default=False,
        help="ArcFace×3: s3 R50 best + s4 R100 best (both 100 ep.) + ONNX.",
    )
    return p.parse_args()


def _checkpoint_stem(path: str) -> str:
    return os.path.splitext(os.path.basename(path))[0]


def arcface3_cache_tag(model_a: str, model_b: str, model_c: str) -> str:
    return "arcface3__" + "__".join(_checkpoint_stem(p) for p in (model_a, model_b, model_c))


def single_model_pkl(enc_dir: str, checkpoint: str) -> str:
    return os.path.join(enc_dir, f"{_checkpoint_stem(checkpoint)}.pkl")


def run_predict(
    repo_root: str,
    python_exec: str,
    gallery_dir: str,
    save_dir: str,
    output_name: str,
    device: str,
    weight_dir: str,
    model_a: str,
    model_b: str,
    model_c: str,
) -> str:
    out_pkl = os.path.join(save_dir, output_name if output_name.endswith(".pkl") else f"{output_name}.pkl")
    cmd = [
        python_exec, "predict.py",
        "--model_a_path", model_a,
        "--model_b_path", model_b,
        "--model_c_path", model_c,
        "--save_as_pickle",
        "--data", gallery_dir,
        "--save_dir", save_dir,
        "--output_name", os.path.basename(out_pkl),
        "--device", device,
        "--weight_dir", weight_dir,
    ]
    subprocess.run(cmd, cwd=repo_root, check=True)
    return out_pkl


def merge_encoding_pkls(out_pkl: str, *component_pkls: str) -> str:
    merged = pd.concat([pd.read_pickle(p) for p in component_pkls], ignore_index=True)
    os.makedirs(os.path.dirname(out_pkl) or ".", exist_ok=True)
    merged.to_pickle(out_pkl)
    return out_pkl


def build_arcface3_from_components(
    enc_dir: str,
    out_pkl: str,
    model_a: str,
    model_b: str,
    onnx_source_pkl: str = LEGACY_ARCFACE3_PKL,
) -> str:
    """Merge single-model R50/R100 pickles with ONNX (m2) rows from a prior 3-model run."""
    r50_pkl = single_model_pkl(enc_dir, model_a)
    r100_pkl = single_model_pkl(enc_dir, model_b)
    onnx_pkl = os.path.join(enc_dir, onnx_source_pkl)
    for path in (r50_pkl, r100_pkl, onnx_pkl):
        if not os.path.isfile(path):
            raise FileNotFoundError(f"Missing component encoding: {path}")

    df_onnx = pd.read_pickle(onnx_pkl)
    df_onnx = df_onnx[df_onnx["model"] == "m2"]
    if df_onnx.empty:
        raise ValueError(f"No ONNX (m2) rows in {onnx_pkl}")

    merged = pd.concat([pd.read_pickle(r50_pkl), pd.read_pickle(r100_pkl), df_onnx], ignore_index=True)
    os.makedirs(os.path.dirname(out_pkl) or ".", exist_ok=True)
    merged.to_pickle(out_pkl)
    return out_pkl


def ensure_single_encoding(
    repo_root: str,
    args,
    enc_dir: str,
    gallery_dir: str,
    checkpoint: str,
    reuse: bool,
) -> str:
    pkl = single_model_pkl(enc_dir, checkpoint)
    if reuse and os.path.isfile(pkl):
        print(f"Reusing encodings: {pkl}")
        return pkl
    print(f"Encoding {checkpoint} -> {pkl}")
    run_predict(
        repo_root, args.python_exec, gallery_dir, enc_dir,
        os.path.basename(pkl), args.device, args.weight_dir,
        checkpoint, "None", "None",
    )
    return pkl


def ensure_arcface3_encoding(
    repo_root: str,
    args,
    enc_dir: str,
    gallery_dir: str,
    cfg: EnsembleConfig,
    reuse: bool,
) -> str:
    tag = arcface3_cache_tag(cfg.model_a, cfg.model_b, cfg.model_c)
    arcface_pkl = os.path.join(enc_dir, f"{tag}.pkl")
    if reuse and os.path.isfile(arcface_pkl):
        print(f"Reusing ArcFace encodings: {arcface_pkl}")
        return arcface_pkl

    if cfg.arcface_from_components:
        print(f"Building ArcFace×3 from components -> {arcface_pkl}")
        return build_arcface3_from_components(enc_dir, arcface_pkl, cfg.model_a, cfg.model_b)

    legacy = os.path.join(enc_dir, LEGACY_ARCFACE3_PKL)
    if (
        reuse
        and os.path.isfile(legacy)
        and cfg.model_a == DEFAULT_MODEL_A
        and cfg.model_b == DEFAULT_MODEL_B
    ):
        print(f"Reusing legacy ArcFace encodings: {legacy}")
        return legacy

    print(f"Encoding ArcFace×3 -> {arcface_pkl}")
    run_predict(
        repo_root, args.python_exec, gallery_dir, enc_dir,
        os.path.basename(arcface_pkl), args.device, args.weight_dir,
        cfg.model_a, cfg.model_b, cfg.model_c,
    )
    return arcface_pkl


def append_row_to_csv(csv_path: str, row: dict) -> None:
    fieldnames = ["model_name", "model_family", "status", "elapsed_seconds"] + list(empty_metrics().keys())
    existing = []
    if os.path.isfile(csv_path):
        with open(csv_path, "r", encoding="utf-8") as f:
            existing = list(csv.DictReader(f))
    existing = [r for r in existing if r.get("model_name") != row["model_name"]]
    existing.append(row)
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in existing:
            w.writerow(r)


def run_ensemble(args, cfg: EnsembleConfig) -> dict:
    repo_root = os.path.abspath(args.repo_root)
    enc_dir = os.path.join(repo_root, args.encodings_dir)
    os.makedirs(enc_dir, exist_ok=True)
    gallery_dir = os.path.join(
        repo_root, args.data_dir, "GestaltMatcherDB", args.dataset_version, "gmdb_crops",
    )
    metadata_dir = os.path.join(
        repo_root, args.data_dir, "GestaltMatcherDB", args.dataset_version, "gmdb_metadata",
    )
    lookup_path = os.path.join(repo_root, f"lookup_table_gmdb_{args.dataset_version}.txt")
    with open(lookup_path, "r", encoding="utf-8") as f:
        synd_lookup_table = np.array(json.loads(f.readlines()[1]))

    ensemble_name = cfg.ensemble_name or DEFAULT_ENSEMBLE_NAME
    merged_pkl = os.path.join(enc_dir, f"{ensemble_name}.pkl")
    started = time.time()

    if args.reuse_existing_encodings and os.path.isfile(merged_pkl):
        print(f"Reusing merged encodings: {merged_pkl}")
    else:
        arcface_pkl = ensure_arcface3_encoding(repo_root, args, enc_dir, gallery_dir, cfg, args.reuse_existing_encodings)
        merge_parts = [arcface_pkl]
        if cfg.buffalo:
            merge_parts.append(
                ensure_single_encoding(repo_root, args, enc_dir, gallery_dir, cfg.buffalo, args.reuse_existing_encodings)
            )
        if cfg.adaface:
            merge_parts.append(
                ensure_single_encoding(repo_root, args, enc_dir, gallery_dir, cfg.adaface, args.reuse_existing_encodings)
            )
        print(f"Merging -> {merged_pkl}")
        merge_encoding_pkls(merged_pkl, *merge_parts)

    metrics = evaluate_encoding_file(merged_pkl, metadata_dir, synd_lookup_table, args.dataset_version)
    row = {
        "model_name": ensemble_name,
        "model_family": "ensemble",
        "status": "ok",
        "elapsed_seconds": time.time() - started,
        **flatten_metrics(metrics),
    }
    append_row_to_csv(os.path.join(repo_root, args.output_csv), row)
    print(f"Wrote row: {ensemble_name}")
    print(
        f"  FF top-1/5: {row['frequent_frequent_top1']:.4f} / {row['frequent_frequent_top5']:.4f}  "
        f"RR top-1/5: {row['rare_rare_top1']:.4f} / {row['rare_rare_top5']:.4f}"
    )
    return row


def best_ensemble_configs() -> list[EnsembleConfig]:
    base = dict(model_a=BEST_MODEL_A, model_b=BEST_MODEL_B, arcface_from_components=True)
    return [
        EnsembleConfig(**base, ensemble_name=BEST_ENSEMBLE_ARC3),
        EnsembleConfig(**base, buffalo=BEST_BUFFALO, ensemble_name=BEST_ENSEMBLE_4),
        EnsembleConfig(**base, buffalo=BEST_BUFFALO, adaface=BEST_ADAFACE, ensemble_name=BEST_ENSEMBLE_5),
    ]


def arcface3_100ep_best_config() -> EnsembleConfig:
    """Both finetuned ArcFace backbones at 100 epochs (best checkpoints) + pretrained R100 ONNX."""
    return EnsembleConfig(
        model_a=BEST_MODEL_A,
        model_b=S4_R100_BEST,
        ensemble_name=ENSEMBLE_ARC3_100EP_BEST,
        arcface_from_components=True,
    )


def s4_r100_ensemble_configs() -> list[EnsembleConfig]:
    """R50 s1 last + R100 s4 (100 ep.) + ONNX; replaces s2 R100 in the classic ensemble."""
    base = dict(model_a=DEFAULT_MODEL_A, model_b=S4_R100_BEST, arcface_from_components=True)
    return [
        EnsembleConfig(**base, ensemble_name=ENSEMBLE_ARC3_S4),
        EnsembleConfig(
            **base,
            buffalo=DEFAULT_BUFFALO,
            adaface=DEFAULT_ADAFACE,
            ensemble_name=ENSEMBLE_5_S4,
        ),
    ]


def main():
    args = parse_args()

    if args.run_arcface3_100ep_best:
        run_ensemble(args, arcface3_100ep_best_config())
        return

    if args.run_s4_r100:
        for cfg in s4_r100_ensemble_configs():
            print("=" * 60)
            run_ensemble(args, cfg)
        return

    if args.run_all_best:
        for cfg in best_ensemble_configs():
            print("=" * 60)
            run_ensemble(args, cfg)
        return

    if args.use_best:
        cfg = EnsembleConfig(
            model_a=BEST_MODEL_A,
            model_b=BEST_MODEL_B,
            buffalo=args.buffalo_path if args.buffalo_path != DEFAULT_BUFFALO else BEST_BUFFALO,
            adaface=args.adaface_path or None,
            ensemble_name=args.ensemble_name or (
                BEST_ENSEMBLE_5 if args.adaface_path else BEST_ENSEMBLE_4
            ),
            arcface_from_components=True,
        )
        if not args.adaface_path and args.buffalo_path == DEFAULT_BUFFALO:
            cfg.buffalo = BEST_BUFFALO
        if args.ensemble_name == BEST_ENSEMBLE_ARC3 or (
            not args.adaface_path and args.buffalo_path == "" 
        ):
            pass
        run_ensemble(args, cfg)
        return

    adaface = args.adaface_path or None
    cfg = EnsembleConfig(
        model_a=args.model_a_path,
        model_b=args.model_b_path,
        model_c=args.model_c_path,
        buffalo=args.buffalo_path,
        adaface=adaface,
        ensemble_name=args.ensemble_name or (DEFAULT_ENSEMBLE_NAME_5 if adaface else DEFAULT_ENSEMBLE_NAME),
    )
    run_ensemble(args, cfg)


if __name__ == "__main__":
    main()

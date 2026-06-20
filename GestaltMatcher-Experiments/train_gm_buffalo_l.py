"""
Fine-tune InsightFace buffalo_l recognition model (w600k_r50.onnx, WebFace600K R50)
on GestaltMatcherDB using the same pipeline as train_gm_arc.py.

Example:
  python train_gm_buffalo_l.py --session 1 --data_dir ./data --dataset_version v1.1.0 --device cuda --local
"""

from __future__ import annotations

import argparse
import datetime
import os
import random
import zipfile
from urllib.request import urlretrieve

import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim
import torch.optim.lr_scheduler as lr_sched

from lib.datasets.utils import get_train_and_val_datasets
from lib.models.my_arcface import MyArcFace
from lib.utils_functions import seed_worker
from train_gm_arc import train, validate

BUFFALO_L_ZIP_URL = "https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip"
DEFAULT_ONNX_NAME = "w600k_r50.onnx"
MODEL_TYPE = "buffalo_l_w600k_r50"


def ensure_buffalo_l_onnx(weight_dir: str, onnx_name: str = DEFAULT_ONNX_NAME) -> str:
    os.makedirs(weight_dir, exist_ok=True)
    onnx_path = os.path.join(weight_dir, onnx_name)
    if os.path.isfile(onnx_path):
        print(f"Using existing buffalo_l recognition ONNX: {onnx_path}")
        return onnx_path

    zip_path = os.path.join(weight_dir, "buffalo_l.zip")
    if not os.path.isfile(zip_path):
        print(f"Downloading buffalo_l model pack -> {zip_path}")
        urlretrieve(BUFFALO_L_ZIP_URL, zip_path)

    print(f"Extracting {onnx_name} from buffalo_l.zip")
    with zipfile.ZipFile(zip_path, "r") as zf:
        if onnx_name not in zf.namelist():
            raise FileNotFoundError(f"{onnx_name} not found in {zip_path}; contents: {zf.namelist()}")
        zf.extract(onnx_name, path=weight_dir)

    if not os.path.isfile(onnx_path):
        raise FileNotFoundError(f"Failed to extract {onnx_path}")

    print(f"Ready: {onnx_path} ({os.path.getsize(onnx_path) / 1e6:.1f} MB)")
    return onnx_path


def parse_args():
    parser = argparse.ArgumentParser(description="Fine-tune buffalo_l (w600k_r50) on GestaltMatcherDB")

    parser.add_argument("--session", type=int, required=True, help="Session id for checkpoint naming.")
    parser.add_argument("--batch_size", type=int, default=64, help="Training batch size (R50 default: 64).")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--lr", type=float, default=5e-4, help="LR for frozen backbone (features).")
    parser.add_argument("--clf_lr", type=float, default=1e-3, help="LR for syndrome classifier head.")
    parser.add_argument("--feature_wd", type=float, default=5e-5)
    parser.add_argument("--clf_wd", type=float, default=5e-4)
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--device", type=str, choices=["cpu", "cuda", "mps"], default="cuda")
    parser.add_argument("--log_interval", type=int, default=1000, help="Log every N images.")
    parser.add_argument("--val_interval", type=int, default=10000, help="Validate every N images.")
    parser.add_argument("--use_tensorboard", action="store_true", default=False)
    parser.add_argument("--unfreeze", action="store_false", default=True, dest="freeze",
                        help="Unfreeze CNN backbone (default: frozen).")

    parser.add_argument("--img_size", type=int, default=112)
    parser.add_argument("--in_channels", type=int, default=3)
    parser.add_argument("--dataset", default="gmdb")
    parser.add_argument("--dataset_type", default="")
    parser.add_argument("--dataset_version", default="v1.1.0")
    parser.add_argument("--lookup_table", default="", dest="lookup_table_path")

    parser.add_argument("--data_dir", default="./data")
    parser.add_argument("--weight_dir", default="saved_models")
    parser.add_argument("--onnx_path", default="", help=f"Override ONNX path (default: {{weight_dir}}/{DEFAULT_ONNX_NAME}).")
    parser.add_argument("--local", action="store_true", default=False)

    return parser.parse_args()


def main():
    args = parse_args()
    args.model_type = MODEL_TYPE

    use_cuda = False
    if args.device == "cpu":
        device = torch.device("cpu")
    elif args.device == "cuda" and not torch.cuda.is_available():
        print("CUDA unavailable, using CPU.")
        device = torch.device("cpu")
    elif args.device == "mps" and not torch.backends.mps.is_available():
        print("MPS unavailable, using CPU.")
        device = torch.device("cpu")
    else:
        device = torch.device(args.device)
        use_cuda = args.device in ("cuda", "mps")

    print(f"Device: {device}")

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    if use_cuda and args.device == "cuda":
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.cuda.manual_seed_all(args.seed)
        torch.cuda.manual_seed(args.seed)

    onnx_path = args.onnx_path or ensure_buffalo_l_onnx(args.weight_dir)

    kwargs = {}
    if use_cuda and args.device == "cuda":
        kwargs.update({"num_workers": 0 if args.local else 16, "pin_memory": True})

    dataset_train, dataset_val = get_train_and_val_datasets(
        args.dataset, args.dataset_type, args.dataset_version,
        args.img_size, args.in_channels, args.data_dir, img_postfix="_aligned",
    )
    args.num_classes = dataset_train.get_num_classes()

    distr = None
    lookup_table = None
    try:
        distr = dataset_train.get_distribution()
        print(f"Train size: {sum(distr)} images, {len(distr)} classes")
        print(f"Val size: {sum(dataset_val.get_distribution())} images")
        lookup_table = dataset_train.get_lookup_table()
    except Exception as exc:
        print(f"Could not read dataset distribution: {exc}")

    if lookup_table is not None and args.dataset != "casia" and args.lookup_table_path == "":
        lookup_path = f"lookup_table_{args.dataset}_{args.dataset_version}.txt"
        if not os.path.isfile(lookup_path):
            with open(lookup_path, "w+", encoding="utf-8") as f:
                f.write("index_id to disorder_id\n")
                f.write(f"{lookup_table}")

    args.val_bs = 1
    train_loader = torch.utils.data.DataLoader(
        dataset_train, shuffle=True, batch_size=args.batch_size, drop_last=True,
        worker_init_fn=seed_worker, **kwargs,
    )
    val_loader = torch.utils.data.DataLoader(
        dataset_val, batch_size=args.val_bs, shuffle=False, drop_last=False,
        pin_memory=use_cuda, num_workers=0 if args.local else 12,
        worker_init_fn=seed_worker,
    )

    if distr is not None:
        args.ce_weights = (
            torch.tensor([(sum(distr) / freq) / (sum(distr) / min(distr)) for freq in distr]).float().to(device)
            * 0.5 + 0.5
        )
    else:
        args.ce_weights = None
    print(f"CE class weights: {args.ce_weights is not None}")

    model = MyArcFace(args.num_classes, dataset_base=onnx_path, device=device, freeze=args.freeze).to(device)
    print(
        f"Model: {MODEL_TYPE}, frozen_backbone={args.freeze}, "
        f"{args.in_channels}ch, 512d, {args.num_classes} syndrome classes"
    )

    args.log_interval = max(1, args.log_interval // args.batch_size)
    args.val_interval = max(1, args.val_interval // args.batch_size)

    optimizer = optim.Adam([
        {"params": model.base.parameters()},
        {"params": model.features.parameters(), "weight_decay": args.feature_wd},
        {"params": model.classifier.parameters(), "weight_decay": args.clf_wd, "lr": args.clf_lr},
    ], lr=args.lr, weight_decay=0.0)

    scheduler = lr_sched.ReduceLROnPlateau(
        optimizer, factor=0.5, min_lr=1e-5, mode="max", patience=5, threshold=5e-4,
    )

    started = datetime.datetime.now()
    print(f"Training started at {started.strftime('%Y-%m-%d %H:%M:%S')}")
    train(args, model, device, train_loader, optimizer, val_loader=val_loader, scheduler=scheduler)

    last_path = (
        f"{args.weight_dir}/s{args.session}_{MODEL_TYPE}_512d_{args.dataset}_{args.dataset_type}"
        f"_{args.dataset_version}_bs{args.batch_size}_size{args.img_size}"
        f"_channels{args.in_channels}_last_model.pth"
    )
    torch.save(model, last_path)
    print(f"Saved last model -> {last_path}")
    print(f"Total elapsed: {(datetime.datetime.now() - started).total_seconds() / 60:.1f} min")


if __name__ == "__main__":
    main()

"""
Fine-tune LVFace (ByteDance ViT face encoder, Glint360K pretrain) on GestaltMatcherDB.

Downloads pretrained .pt weights from HuggingFace if missing.

Example:
  python train_gm_lvface.py --session 1 --variant T --data_dir ./data --dataset_version v1.1.0 --device cuda --local
  python train_gm_lvface.py --session 1 --variant B --batch_size 32 --device cuda --local
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import random
from urllib.request import urlretrieve

import numpy as np
import torch
import torch.optim as optim
import torch.optim.lr_scheduler as lr_sched

from lib.datasets.utils import get_train_and_val_datasets
from lib.models.my_lvface import MyLVFace
from lib.utils_functions import seed_worker
from train_gm_arc import train, validate

HF_REPO = "bytedance-research/LVFace"
HF_BASE = f"https://huggingface.co/{HF_REPO}/resolve/main"

LVFACE_VARIANTS = {
    "T": {
        "network": "vit_t",
        "subdir": "LVFace-T_Glint360K",
        "filename": "LVFace-T_Glint360K.pt",
        "model_type": "lvface_t_glint360k",
        "default_batch": 64,
    },
    "S": {
        "network": "vit_s",
        "subdir": "LVFace-S_Glint360K",
        "filename": "LVFace-S_Glint360K.pt",
        "model_type": "lvface_s_glint360k",
        "default_batch": 48,
    },
    "B": {
        "network": "vit_b",
        "subdir": "LVFace-B_Glint360K",
        "filename": "LVFace-B_Glint360K.pt",
        "model_type": "lvface_b_glint360k",
        "default_batch": 32,
    },
    "L": {
        "network": "vit_l_dp005_mask_005",
        "subdir": "LVFace-L_Glint360K",
        "filename": "LVFace-L_Glint360K.pt",
        "model_type": "lvface_l_glint360k",
        "default_batch": 16,
    },
}


def ensure_lvface_checkpoint(weight_dir: str, variant: str) -> tuple[str, dict]:
    cfg = LVFACE_VARIANTS[variant]
    model_dir = os.path.join(weight_dir, "lvface")
    os.makedirs(model_dir, exist_ok=True)
    ckpt_path = os.path.join(model_dir, cfg["filename"])
    if os.path.isfile(ckpt_path):
        print(f"Using existing LVFace checkpoint: {ckpt_path}")
        return ckpt_path, cfg

    url = f"{HF_BASE}/{cfg['subdir']}/{cfg['filename']}"
    print(f"Downloading {cfg['filename']} ({variant}) from HuggingFace...")
    print(f"  {url}")
    urlretrieve(url, ckpt_path)
    if not os.path.isfile(ckpt_path):
        raise FileNotFoundError(f"Download failed: {ckpt_path}")
    print(f"Ready: {ckpt_path} ({os.path.getsize(ckpt_path) / 1e6:.1f} MB)")
    return ckpt_path, cfg


def parse_args():
    parser = argparse.ArgumentParser(description="Fine-tune LVFace on GestaltMatcherDB")
    parser.add_argument("--session", type=int, required=True)
    parser.add_argument(
        "--variant", type=str, default="B", choices=sorted(LVFACE_VARIANTS.keys()),
        help="LVFace size: T/S/B/L (default B).",
    )
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--lr", type=float, default=5e-4, help="LR for trainable backbone blocks (if unfrozen) / features.")
    parser.add_argument("--clf_lr", type=float, default=1e-3)
    parser.add_argument("--feature_wd", type=float, default=5e-5)
    parser.add_argument("--clf_wd", type=float, default=5e-4)
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--device", type=str, choices=["cpu", "cuda", "mps"], default="cuda")
    parser.add_argument("--log_interval", type=int, default=1000)
    parser.add_argument("--val_interval", type=int, default=10000)
    parser.add_argument("--use_tensorboard", action="store_true", default=False)
    parser.add_argument("--unfreeze", action="store_false", default=True, dest="freeze")

    parser.add_argument("--img_size", type=int, default=112)
    parser.add_argument("--in_channels", type=int, default=3)
    parser.add_argument("--embedding_size", type=int, default=512)
    parser.add_argument("--dataset", default="gmdb")
    parser.add_argument("--dataset_type", default="")
    parser.add_argument("--dataset_version", default="v1.1.0")
    parser.add_argument("--lookup_table", default="", dest="lookup_table_path")

    parser.add_argument("--data_dir", default="./data")
    parser.add_argument("--weight_dir", default="saved_models")
    parser.add_argument("--checkpoint_path", default="", help="Override path to LVFace .pt weights.")
    parser.add_argument("--network", default="", help="Override LVFace network name (vit_t, vit_b, ...).")
    parser.add_argument("--local", action="store_true", default=False)

    return parser.parse_args()


def main():
    args = parse_args()
    variant = args.variant.upper()
    if args.batch_size is None:
        args.batch_size = LVFACE_VARIANTS[variant]["default_batch"]

    if args.checkpoint_path:
        ckpt_path = args.checkpoint_path
        cfg = LVFACE_VARIANTS[variant]
    else:
        ckpt_path, cfg = ensure_lvface_checkpoint(args.weight_dir, variant)

    network = args.network or cfg["network"]
    args.model_type = cfg["model_type"]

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

    model = MyLVFace(
        args.num_classes,
        network=network,
        checkpoint_path=ckpt_path,
        embedding_size=args.embedding_size,
        freeze=args.freeze,
        map_location=device,
    ).to(device)
    print(
        f"Model: {args.model_type} ({network}), frozen_backbone={args.freeze}, "
        f"{args.embedding_size}d, {args.num_classes} classes, batch={args.batch_size}"
    )

    args.log_interval = max(1, args.log_interval // args.batch_size)
    args.val_interval = max(1, args.val_interval // args.batch_size)

    optimizer = optim.Adam([
        {"params": model.backbone.patch_embed.parameters()},
        {"params": model.backbone.blocks.parameters()},
        {"params": model.backbone.norm.parameters()},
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
        f"{args.weight_dir}/s{args.session}_{args.model_type}_512d_{args.dataset}_{args.dataset_type}"
        f"_{args.dataset_version}_bs{args.batch_size}_size{args.img_size}"
        f"_channels{args.in_channels}_last_model.pth"
    )
    meta = {
        "variant": variant,
        "network": network,
        "checkpoint_path": ckpt_path,
        "embedding_size": args.embedding_size,
    }
    torch.save(model, last_path)
    meta_path = last_path.replace("_last_model.pth", "_meta.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(f"Saved last model -> {last_path}")
    print(f"Saved meta -> {meta_path}")
    print(f"Total elapsed: {(datetime.datetime.now() - started).total_seconds() / 60:.1f} min")


if __name__ == "__main__":
    main()

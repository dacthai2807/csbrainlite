# train.py

import os
import ast
import argparse
import random
import numpy as np
import torch
from torch.utils.data import DataLoader

from datasets.pretraining_dataset import PretrainingDataset
from pretrain_trainer import Trainer

from models.CSBrainLite import CSBrainLite

from configs.tuh19 import (
    CHANNEL_NAMES,
    REGION_IDS,
    REGION_TOPOLOGY
)

from utils.montage import (
    build_channel_order,
    reorder_region_ids,
    build_region_layout,
    describe_layout
)


# SEED
def seed_everything(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# ARGS
def parse_args():
    parser = argparse.ArgumentParser(
        description="CSBrainLite EEG Foundation Model Pretraining"
    )

    # general
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cuda", type=int, default=0)
    parser.add_argument("--parallel", action="store_true")

    # training
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--weight_decay", type=float, default=5e-2)
    parser.add_argument("--clip_value", type=float, default=1.0)

    # scheduler
    parser.add_argument("--scheduler", type=str, default="cosine")

    # masking
    parser.add_argument("--need_mask", action="store_true")
    parser.add_argument("--mask_ratio", type=float, default=0.5)

    # model dims
    parser.add_argument("--in_dim", type=int, default=200)
    parser.add_argument("--out_dim", type=int, default=200)
    parser.add_argument("--d_model", type=int, default=200)
    parser.add_argument('--dim_feedforward', type=int, default=800)
    parser.add_argument("--n_layer", type=int, default=8)
    parser.add_argument("--nhead", type=int, default=8)

    parser.add_argument(
        "--temporal_kernels",
        type=str,
        default="(1,3,5)"
    )
    
    # alignment
    parser.add_argument("--use_alignment", action="store_true")

    # dataset
    parser.add_argument("--dataset_dir", type=str, required=True)
    parser.add_argument("--keys_path", type=str, default=None)
    parser.add_argument("--resume_path", type=str, default=None)

    # output
    parser.add_argument("--save_dir", type=str, default="./checkpoints")

    # wandb
    parser.add_argument("--use_wandb", action="store_true")
    parser.add_argument("--wandb_project", type=str, default="csbrainlite")
    parser.add_argument("--wandb_name", type=str, default=None)
    parser.add_argument("--wandb_key", type=str, default=None)

    return parser.parse_args()


# MAIN
def main():

    args = parse_args()
    seed_everything(args.seed)

    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.cuda)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("=" * 60)
    print("launching CSBrain-Lite pretraining")
    print("=" * 60)
    print(args)
    print(f"device: {device}")

    # WANDB
    if args.use_wandb:

        if args.wandb_key is not None:
            os.environ["WANDB_API_KEY"] = args.wandb_key

        import wandb

        run_name = args.wandb_name
        if run_name is None:
            run_name = f"d{args.d_model}_L{args.n_layer}_lr{args.lr}"

        wandb.init(
            project=args.wandb_project,
            name=run_name,
            config=vars(args)
        )

    # DATASET
    dataset = PretrainingDataset(
        dataset_dir=args.dataset_dir,
        keys_path=args.keys_path
    )

    print(f"dataset size: {len(dataset)}")
    
    if args.keys_path is not None:
        print(f"using subset keys from: {args.keys_path}")
    else:
        print("using FULL dataset")

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=8,
        pin_memory=True,
        drop_last=True
    )

    # MONTAGE
    channel_order = build_channel_order(
        REGION_IDS,
        CHANNEL_NAMES,
        REGION_TOPOLOGY
    )

    reordered_regions = reorder_region_ids(
        REGION_IDS,
        channel_order
    )

    region_layout = build_region_layout(
        reordered_regions
    )

    print("Channel order:", channel_order)
    describe_layout(region_layout)

    # MODEL
    temporal_kernels = ast.literal_eval(
        args.temporal_kernels
    )

    model = CSBrainLite(
        in_dim=args.in_dim,
        out_dim=args.out_dim,
        d_model=args.d_model,
        dim_feedforward=args.dim_feedforward,
        n_layer=args.n_layer,
        nhead=args.nhead,
        temporal_kernels=temporal_kernels,
        channel_order=channel_order,
        region_layout=region_layout
    )

    if args.parallel and torch.cuda.device_count() > 1:
        model = torch.nn.DataParallel(model)

    model = model.to(device)

    print("-" * 60)
    print(model.__class__.__name__)
    print(f"trainable params: {count_parameters(model):,}")
    print("-" * 60)

    # TRAINER
    trainer = Trainer(
        params=args,
        data_loader=loader,
        model=model,
        region_layout=region_layout
    )

    trainer.train()

    if hasattr(dataset, "db"):
        dataset.db.close()


if __name__ == "__main__":
    main()
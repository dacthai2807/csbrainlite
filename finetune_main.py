import argparse
import random
import os
import numpy as np
import torch

from datasets import (
    tuev_dataset, tuev_dataset_kfold, 
    sleepedf_dataset_kfold, 
    bciciv2a_dataset, bciciv2a_dataset_kfold
)

from finetune_trainer import Trainer

from models import (
    model_for_tuev, model_for_sleepedf, model_for_bciciv2a
)


def main():
    parser = argparse.ArgumentParser(description='Big model downstream')

    # TRAINING
    parser.add_argument('--seed', type=int, default=3407)
    parser.add_argument('--cuda', type=int, default=0)
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--weight_decay', type=float, default=5e-2)
    parser.add_argument('--optimizer', type=str, default='AdamW')
    parser.add_argument('--clip_value', type=float, default=1)
    parser.add_argument('--kfold', type=int, default=1)

    # MODEL
    parser.add_argument('--dropout', type=float, default=0.1)
    parser.add_argument('--classifier', type=str, default='all_patch_reps')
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

    # DATASET
    parser.add_argument(
        '--downstream_dataset',
        type=str,
        default='MentalArithmetic',
        help='[FACED, SEED-V, PhysioNet-MI, SHU-MI, ISRUC, CHB-MIT, '
             'BCIC2020-3, Mumtaz2016, SEED-VIG, MentalArithmetic, '
             'TUEV, TUAB, BCIC-IV-2a, SLEEP-EDFx]'
    )

    parser.add_argument(
        '--datasets_dir',
        type=str,
        default='/data/datasets/BigDownstream/mental-arithmetic/processed'
    )

    parser.add_argument('--num_of_classes', type=int, default=2)
    parser.add_argument('--model_dir', type=str, default='./checkpoints')

    # EXTRA
    parser.add_argument('--num_workers', type=int, default=8)
    parser.add_argument('--label_smoothing', type=float, default=0.1)

    parser.add_argument('--multi_lr', type=bool, default=True)
    parser.add_argument('--frozen', type=bool, default=False)

    parser.add_argument('--use_pretrained_weights', type=bool, default=True)
    parser.add_argument(
        '--foundation_dir',
        type=str,
        default='pretrained_weights/pretrained_weights.pth'
    )

    # WANDB
    parser.add_argument("--use_wandb", action="store_true")
    parser.add_argument("--wandb_project", type=str, default="csbrainlite")
    parser.add_argument("--wandb_name", type=str, default=None)
    parser.add_argument("--wandb_key", type=str, default=None)

    params = parser.parse_args()
    print(params)

    setup_seed(params.seed)
    torch.cuda.set_device(params.cuda)
    
    if params.use_wandb:
        if params.wandb_key is not None:
            os.environ["WANDB_API_KEY"] = params.wandb_key

        import wandb

        run_name = params.wandb_name
        if run_name is None:
            run_name = f"d{params.d_model}_L{params.n_layer}_lr{params.lr}"

        wandb.init(
            project=params.wandb_project,
            name=run_name,
            config=vars(params)
        )

    print(f"Running dataset: {params.downstream_dataset}")

    # DATASET & MODEL FACTORY
    if params.downstream_dataset == 'TUEV':
        if params.kfold >= 2:
            load_dataset = tuev_dataset_kfold.LoadDataset(params)
        else: 
            load_dataset = tuev_dataset.LoadDataset(params)
        model = model_for_tuev.Model(params)
        
    elif params.downstream_dataset == 'SLEEP-EDFx':
        if params.kfold < 2:
            params.kfold = 4 # always run k-fold with SLEEP-EDFx
            
        load_dataset = sleepedf_dataset_kfold.LoadDataset(params)
        model = model_for_sleepedf.Model(params)

    elif params.downstream_dataset == 'BCIC-IV-2a':
        if params.kfold >= 2:
            load_dataset = bciciv2a_dataset_kfold.LoadDataset(params)
        else:
            load_dataset = bciciv2a_dataset.LoadDataset(params)
        model = model_for_bciciv2a.Model(params)

    else:
        raise ValueError(f"unsupported dataset: {params.downstream_dataset}")

    data_loader = load_dataset.get_data_loader()

    # TRAINER 
    trainer = Trainer(params, data_loader, model) 
    trainer.run() # trainer can run with k-fold or non-k-fold mode

    print("done")


# SEED 
def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True


if __name__ == '__main__':
    main()
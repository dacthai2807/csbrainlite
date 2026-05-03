#!/usr/bin/env python3
from __future__ import annotations

import random
import pickle
import lmdb
from collections import defaultdict
from typing import Dict, List

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from scipy import signal


# HELPERS
def to_tensor(x):
    return torch.from_numpy(np.asarray(x))


# DATASET
class CustomDataset(Dataset):
    def __init__(self, db, keys):
        super().__init__()
        self.db = db
        self.keys = keys
        self.scale_div: float = 100.0,        

    def __len__(self):
        return len(self.keys)

    def __getitem__(self, idx):
        key = self.keys[idx]

        with self.db.begin(write=False) as txn:
            pair = pickle.loads(txn.get(key.encode()))

        x = pair['sample'] # [22, 800]
        y = pair['label']

        x = x / self.scale_div

        if x.shape[1] != 800:
            x = signal.resample(x, 800, axis=-1)

        x = x.reshape(x.shape[0], 4, 200)

        return x.astype(np.float32), int(y)

    @staticmethod
    def collate(batch):
        xs = np.array([b[0] for b in batch], dtype=np.float32)
        ys = np.array([b[1] for b in batch], dtype=np.int64)
        return to_tensor(xs), to_tensor(ys).long()


# LOADER
class LoadDataset:
    def __init__(self, params):
        self.params = params
        self.db_path = params.datasets_dir

        self.batch_size = params.batch_size
        self.num_workers = getattr(params, "num_workers", 8)
        self.kfold = getattr(params, "kfold", 5)
        self.seed = getattr(params, "seed", 3407)

    def _make_loader(self, ds, shuffle):
        return DataLoader(
            ds,
            batch_size=self.batch_size,
            shuffle=shuffle,
            num_workers=self.num_workers,
            pin_memory=True,
            collate_fn=ds.collate
        )

    def get_data_loader(self):
        db = lmdb.open(self.db_path, readonly=True, lock=False)

        with db.begin(write=False) as txn:
            all_keys = pickle.loads(txn.get('__keys__'.encode()))

        # GROUP BY SUBJECT
        subj_dict: Dict[str, List[str]] = defaultdict(list)

        for key in all_keys:
            sid = key.split('-')[0]  # A01, A02, ...
            subj_dict[sid].append(key)

        subjects = list(subj_dict.keys())
        print(f"Total subjects: {len(subjects)}")

        rng = random.Random(self.seed)
        rng.shuffle(subjects)

        # BUILD K FOLDS
        K = self.kfold
        folds = [set() for _ in range(K)]

        for i, sid in enumerate(subjects):
            folds[i % K].add(sid)

        results = []

        for f in range(K):
            test_subj = folds[f]

            remaining = [s for i in range(K) if i != f for s in folds[i]]

            rng.shuffle(remaining)
            n_val = max(1, int(0.1 * len(remaining)))

            val_subj = set(remaining[:n_val])
            train_subj = set(remaining[n_val:])

            def collect(subjs):
                return [k for s in subjs for k in subj_dict[s]]

            train_keys = collect(train_subj)
            val_keys   = collect(val_subj)
            test_keys  = collect(test_subj)

            train_set = CustomDataset(db, train_keys)
            val_set   = CustomDataset(db, val_keys)
            test_set  = CustomDataset(db, test_keys)

            print(
                f"[Fold {f}] "
                f"train={len(train_keys)} "
                f"val={len(val_keys)} "
                f"test={len(test_keys)}"
            )

            results.append({
                "train": self._make_loader(train_set, True),
                "val": self._make_loader(val_set, False),
                "test": self._make_loader(test_set, False),
            })

        return {"folds": results}
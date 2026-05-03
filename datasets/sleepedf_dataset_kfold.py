#!/usr/bin/env python3
from __future__ import annotations

import re
import random
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from scipy import signal


# HELPERS
def to_tensor(x):
    return torch.from_numpy(np.asarray(x))


def _list_pt_files(root: Path):
    files = []
    for cls in range(5): 
        cls_dir = root / str(cls)
        for f in cls_dir.glob("*.pt"):
            files.append((f, cls))
    return files


def _subject_from_name(fname: str):
    # s29_7860000_7866000.pt → s29
    m = re.match(r"(s\d+)_", fname.lower())
    if not m:
        raise ValueError(f"Cannot parse subject from {fname}")
    return m.group(1)


# DATASET
class SleepEDFDataset(Dataset):
    def __init__(self, files, labels):
        self.files = files
        self.labels = labels

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        x = torch.load(self.files[idx]) # [2, 6000]
        y = int(self.labels[idx])

        if x.shape[1] != 6000:
            x = signal.resample(x, 6000, axis=-1)

        x = x.reshape(x.shape[0], 30, 200)

        return x.numpy().astype(np.float32), y

    @staticmethod
    def collate(batch):
        xs = np.stack([b[0] for b in batch], axis=0)
        ys = np.array([b[1] for b in batch], dtype=np.int64)
        return to_tensor(xs), to_tensor(ys).long()


# LOADER
class LoadDataset:
    def __init__(self, params):
        self.root = Path(params.datasets_dir)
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
        all_data = _list_pt_files(self.root)

        files = [x[0] for x in all_data]
        labels = [x[1] for x in all_data]

        # GROUP BY SUBJECT
        subj_to_indices: Dict[str, List[int]] = {}

        for i, f in enumerate(files):
            sid = _subject_from_name(f.name)
            subj_to_indices.setdefault(sid, []).append(i)

        subjects = list(subj_to_indices.keys())

        print(f"Total subjects: {len(subjects)}")

        # K-FOLD SUBJECT SPLIT
        rng = random.Random(self.seed)
        rng.shuffle(subjects)

        K = self.kfold
        folds = [set() for _ in range(K)]

        for i, sid in enumerate(subjects):
            folds[i % K].add(sid)

        results = []

        for f in range(K):
            test_subj = folds[f]
            train_subj = set().union(*[folds[i] for i in range(K) if i != f])

            # ===== SPLIT =====
            train_idx = [i for s in train_subj for i in subj_to_indices[s]]
            test_idx = [i for s in test_subj for i in subj_to_indices[s]]

            # ===== OPTIONAL VAL SPLIT (subject-wise) =====
            train_subj_list = list(train_subj)
            rng.shuffle(train_subj_list)

            val_size = max(1, int(0.1 * len(train_subj_list)))
            val_subj = set(train_subj_list[:val_size])
            real_train_subj = set(train_subj_list[val_size:])

            train_idx = [i for s in real_train_subj for i in subj_to_indices[s]]
            val_idx = [i for s in val_subj for i in subj_to_indices[s]]

            train_set = SleepEDFDataset(
                [files[i] for i in train_idx],
                [labels[i] for i in train_idx]
            )

            val_set = SleepEDFDataset(
                [files[i] for i in val_idx],
                [labels[i] for i in val_idx]
            )

            test_set = SleepEDFDataset(
                [files[i] for i in test_idx],
                [labels[i] for i in test_idx]
            )

            results.append({
                "train": self._make_loader(train_set, True),
                "val": self._make_loader(val_set, False),
                "test": self._make_loader(test_set, False),
            })

            print(
                f"[Fold {f}] "
                f"train={len(train_idx)} "
                f"val={len(val_idx)} "
                f"test={len(test_idx)}"
            )

        return {"folds": results}
#!/usr/bin/env python3
from __future__ import annotations

import pickle
import random
import re
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from scipy import signal


# HELPERS
def to_tensor(x):
    return torch.from_numpy(np.asarray(x))


def _as_int_label(v) -> int:
    if isinstance(v, np.ndarray):
        return int(v.flat[0])
    if isinstance(v, (list, tuple)):
        return int(v[0])
    return int(v)


def _list_pickles(d: Path) -> List[Path]:
    return sorted([p for p in d.iterdir() if p.suffix.lower() == ".pkl"])


def _subject_from_name(fname: str, subject_regex: str) -> str:
    stem = Path(fname).stem
    stem = re.sub(r'_\d+$', '', stem)

    m = re.search(subject_regex, stem)
    if not m:
        raise ValueError(f"Cannot extract subject id from {stem}")
    return m.group('sid')


# DATASET
class CustomDataset(Dataset):
    def __init__(
        self,
        data_root: Path,
        files: Sequence[Path],
        *,
        scale_div: float = 100.0,
    ):
        self.data_root = data_root
        self.files = list(files)
        self.scale_div = scale_div

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        fp = self.files[idx]
        if not fp.is_absolute():
            fp = self.data_root / fp

        with open(fp, "rb") as f:
            d = pickle.load(f)

        y = _as_int_label(d["label"]) - 1
        x = np.asarray(d["signal"], dtype=np.float32)  # [C, S]

        x = x / self.scale_div

        if x.shape[1] != 1000:
            x = signal.resample(x, 1000, axis=-1)

        # [16, 1000] -> [16, 5, 200]
        x = x.reshape(x.shape[0], 5, 200)

        return x.astype(np.float32), y

    @staticmethod
    def collate(batch):
        xs = np.stack([b[0] for b in batch], axis=0)  # [B, C, P, T]
        ys = np.array([b[1] for b in batch], dtype=np.int64)
        return to_tensor(xs), to_tensor(ys).long()


# LOADER
class LoadDataset:
    def __init__(self, params):
        self.params = params
        self.datasets_dir = Path(params.datasets_dir)

        self.batch_size = params.batch_size
        self.num_workers = getattr(params, "num_workers", 8)
        self.scale_div = getattr(params, "scale_div", 100.0)
        self.kfold = getattr(params, "kfold", 4)
        self.seed = getattr(params, "seed", 3407)
        self.subject_regex = getattr(params, "subject_regex", r'^(?P<sid>[^_]+)')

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
        train_dir = self.datasets_dir / "train"
        eval_dir = self.datasets_dir / "eval"

        train_files = _list_pickles(train_dir)
        test_files = _list_pickles(eval_dir)

        # GROUP BY SUBJECT
        subj_to_indices: Dict[str, List[int]] = {}
        for i, f in enumerate(train_files):
            sid = _subject_from_name(f.name, self.subject_regex)
            subj_to_indices.setdefault(sid, []).append(i)

        subjects = list(subj_to_indices.keys())

        # BALANCED K-FOLD
        rng = random.Random(self.seed)
        rng.shuffle(subjects)

        K = self.kfold
        folds = [set() for _ in range(K)]

        for i, sid in enumerate(subjects):
            folds[i % K].add(sid)

        test_set = CustomDataset(
            eval_dir,
            test_files,
            scale_div=self.scale_div,
        )
        test_loader = self._make_loader(test_set, shuffle=False)

        results = []

        for f in range(K):
            val_subj = folds[f]
            train_subj = set().union(*[folds[i] for i in range(K) if i != f])

            train_idx = [i for s in train_subj for i in subj_to_indices[s]]
            val_idx = [i for s in val_subj for i in subj_to_indices[s]]

            train_set = CustomDataset(
                train_dir,
                [train_files[i] for i in train_idx],
                scale_div=self.scale_div,
            )

            val_set = CustomDataset(
                train_dir,
                [train_files[i] for i in val_idx],
                scale_div=self.scale_div,
            )

            results.append({
                "train": self._make_loader(train_set, shuffle=True),
                "val": self._make_loader(val_set, shuffle=False),
                "test": test_loader
            })

            print(f"[Fold {f}] train={len(train_idx)} val={len(val_idx)}")

        return {"folds": results}
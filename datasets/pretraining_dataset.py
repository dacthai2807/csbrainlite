import pickle

import lmdb
from torch.utils.data import Dataset

from utils.util import to_tensor


class PretrainingDataset(Dataset):
    def __init__(
        self,
        dataset_dir,
        keys_path=None  
    ):
        super(PretrainingDataset, self).__init__()

        self.db = lmdb.open(
            dataset_dir,
            readonly=True,
            lock=False,
            readahead=True,
            meminit=False
        )

        if keys_path is not None:
            print(f"Loading subset keys from: {keys_path}")
            with open(keys_path, "rb") as f:
                self.keys = pickle.load(f)
        else:
            print("Loading full dataset keys")
            with self.db.begin(write=False) as txn:
                self.keys = pickle.loads(txn.get(b"__keys__"))

        self.keys = [
            k if isinstance(k, bytes) else k.encode()
            for k in self.keys
        ]

    def __len__(self):
        return len(self.keys)

    def __getitem__(self, idx):
        key = self.keys[idx]

        with self.db.begin(write=False) as txn:
            patch = pickle.loads(txn.get(key))

        patch = to_tensor(patch)

        return patch
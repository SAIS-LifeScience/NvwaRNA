import warnings
warnings.filterwarnings("ignore")

import os

import numpy as np
import pandas as pd
from torch.utils.data import Dataset


class SSDataset(Dataset):
    """Secondary structure prediction dataset with bpRNA TR0/VL0/TS0 splits.

    Expected layout under `data_path`:

        data_path/
          bpRNA.csv          # columns: data_name, file_name, seq
          TR0/<file_name>.npy   # L x L binary contact map for each sample
          VL0/<file_name>.npy
          TS0/<file_name>.npy
    """

    _SPLIT_MAP = {'train': 'TR0', 'val': 'VL0', 'test': 'TS0'}

    def __init__(self, data_path, tokenizer, args, mode):
        if mode not in self._SPLIT_MAP:
            raise ValueError(f"mode must be one of {list(self._SPLIT_MAP)}; got {mode!r}")
        split = self._SPLIT_MAP[mode]

        df = pd.read_csv(os.path.join(data_path, 'bpRNA.csv'))
        df = df[df['data_name'] == split].reset_index(drop=True)

        self.df = df
        self.data_path = os.path.join(data_path, split)
        self.tokenizer = tokenizer
        self.args = args
        self.num_labels = 1
        print(f'[{mode}] {len(self.df)} samples loaded from {self.data_path}')

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        seq = row['seq'].upper().replace("U", "T")
        struct = np.load(os.path.join(self.data_path, row['file_name'] + '.npy'))

        max_len = self.tokenizer.model_max_length - 2
        if len(seq) > max_len:
            seq = seq[:max_len]
            struct = struct[:max_len, :max_len]
        return dict(seq=seq, struct=struct)

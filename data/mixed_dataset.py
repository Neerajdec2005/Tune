
import random
from torch.utils.data import Dataset

class CombinedDataset(Dataset):

    def __init__(self, indictts_ds, ravdess_ds, ravdess_weight: float = 0.3):
        self.indic   = indictts_ds
        self.ravd    = ravdess_ds
        self.weight  = ravdess_weight

        n_ravd = int(len(indictts_ds) * ravdess_weight / (1 - ravdess_weight + 1e-9))
        self._len = len(indictts_ds) + min(n_ravd, len(ravdess_ds))

    def __len__(self) -> int:
        return self._len

    def __getitem__(self, idx: int) -> dict:
        if random.random() < self.weight:

            return self.ravd[random.randint(0, len(self.ravd) - 1)]

        return self.indic[idx % len(self.indic)]

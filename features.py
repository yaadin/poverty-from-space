import argparse

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

import encoders
from config import FEATURES, POINTS, TILES


class Tiles(Dataset):
    def __init__(self, ids):
        self.ids = ids

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        tile = np.load(TILES / f"{self.ids[i]}.npy")
        return torch.from_numpy(tile.astype(np.float32))


def device():
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


@torch.no_grad()
def extract(name, batch_size=64, workers=8):
    ids = [i for i in pd.read_csv(POINTS).id if (TILES / f"{i}.npy").exists()]
    model = encoders.load(name).eval().to(device())
    vectors = []
    for batch in DataLoader(Tiles(ids), batch_size=batch_size, num_workers=workers):
        seasons = batch.shape[1]
        x = encoders.normalize(batch.flatten(0, 1).to(device()), name)
        vectors.append(model(x).view(-1, seasons, model.num_features).mean(1).cpu().numpy())
    FEATURES.mkdir(parents=True, exist_ok=True)
    np.savez(FEATURES / f"{name}.npz", ids=np.array(ids), x=np.concatenate(vectors))
    print(f"{name}: {len(ids)} locations")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("encoders", nargs="+")
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    for name in args.encoders:
        extract(name, args.batch, args.workers)

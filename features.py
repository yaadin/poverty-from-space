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
def extract(names, batch_size=64, workers=8):
    ids = [i for i in pd.read_csv(POINTS).id if (TILES / f"{i}.npy").exists()]
    models = {name: encoders.load(name).eval().to(device()) for name in names}
    vectors = {name: [] for name in names}
    valid = []
    for batch in DataLoader(Tiles(ids), batch_size=batch_size, num_workers=workers):
        seasons = batch.shape[1]
        valid.append((batch.flatten(2).amax(-1) > 0).numpy())
        images = batch.flatten(0, 1).to(device())
        for name, model in models.items():
            out = model(encoders.normalize(images, name))
            vectors[name].append(out.view(-1, seasons, out.shape[-1]).float().cpu().numpy())
    FEATURES.mkdir(parents=True, exist_ok=True)
    for name in names:
        np.savez(FEATURES / f"{name}.npz", ids=np.array(ids), x=np.concatenate(vectors[name]), valid=np.concatenate(valid))
        print(f"{name}: {len(ids)} locations")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("encoders", nargs="+")
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    extract(args.encoders, args.batch, args.workers)

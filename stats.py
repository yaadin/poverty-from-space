import argparse
import json

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.cluster import KMeans
from sklearn.metrics import r2_score

from config import FOCUS, POINTS, RESULTS, SEED

BLOCKS = 100
SAMPLES = 2000


def pearson_r2(y, p):
    return pearsonr(p, y).statistic ** 2


def spearman(y, p):
    return spearmanr(p, y).statistic


def spatial_blocks(coords):
    lat, lon = coords[:, 0], coords[:, 1] * np.cos(np.radians(coords[:, 0]))
    return KMeans(BLOCKS, n_init=4, random_state=SEED).fit_predict(np.c_[lat, lon])


def bootstrap(y, base, other, groups, metric):
    rng = np.random.default_rng(SEED)
    members = [np.where(groups == g)[0] for g in np.unique(groups)]
    differences = []
    for _ in range(SAMPLES):
        idx = np.concatenate([members[i] for i in rng.integers(len(members), size=len(members))])
        differences.append(metric(y[idx], other[idx]) - metric(y[idx], base[idx]))
    low, high = np.percentile(differences, [2.5, 97.5])
    return {"base": metric(y, base), "other": metric(y, other),
            "difference": metric(y, other) - metric(y, base), "low": low, "high": high}


def compare(base, other):
    points = pd.read_csv(POINTS).set_index("id")
    a = np.load(RESULTS / f"{base}_predictions.npz")
    b = np.load(RESULTS / f"{other}_predictions.npz")
    rwi = points.loc[a["rwi_ids"]]
    lits = points.loc[a["lits_ids"]]
    y, target = rwi.rwi.to_numpy(), lits.asset_index.to_numpy()
    groups = spatial_blocks(rwi[["lat", "lon"]].to_numpy())
    focus = (rwi.country == FOCUS).to_numpy()
    locations = np.arange(len(target))
    return {
        "rwi_r2": bootstrap(y, a["rwi"], b["rwi"], groups, r2_score),
        "rwi_pearson_r2": bootstrap(y, a["rwi"], b["rwi"], groups, pearson_r2),
        f"{FOCUS}_rwi_pearson_r2": bootstrap(y[focus], a["rwi"][focus], b["rwi"][focus], groups[focus], pearson_r2),
        "lits_spearman": bootstrap(target, a["lits"], b["lits"], locations, spearman),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("base")
    parser.add_argument("others", nargs="+")
    args = parser.parse_args()
    rows = []
    for other in args.others:
        result = compare(args.base, other)
        (RESULTS / f"stats_{args.base}_vs_{other}.json").write_text(json.dumps(result, indent=2, default=float))
        for metric, r in result.items():
            rows.append({"encoder": other, "metric": metric, **r})
    print(pd.DataFrame(rows).round(3).to_markdown(index=False))

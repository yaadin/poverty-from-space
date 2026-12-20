import argparse
import json

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.cluster import KMeans
from sklearn.metrics import r2_score

from config import FOCUS, POINTS, RESULTS, SEED
from probe import EARTH_KM

BLOCKS = 100
SAMPLES = 2000


def r2(y, p, c):
    return r2_score(y, p)


def within_r2(y, p, c):
    return np.mean([r2_score(y[c == k], p[c == k]) for k in np.unique(c)])


def pearson_r2(y, p, c):
    return pearsonr(p, y).statistic ** 2


def spearman(y, p, c):
    return spearmanr(p, y).statistic


def spatial_blocks(coords):
    lat, lon = coords[:, 0], coords[:, 1] * np.cos(np.radians(coords[:, 0]))
    return KMeans(BLOCKS, n_init=4, random_state=SEED).fit_predict(np.c_[lat, lon])


def bootstrap(y, base, other, groups, metric, countries):
    rng = np.random.default_rng(SEED)
    members = [np.where(groups == g)[0] for g in np.unique(groups)]
    differences = []
    for _ in range(SAMPLES):
        idx = np.concatenate([members[i] for i in rng.integers(len(members), size=len(members))])
        c = countries[idx]
        differences.append(metric(y[idx], other[idx], c) - metric(y[idx], base[idx], c))
    low, high = np.percentile(differences, [2.5, 97.5])
    full = metric(y, other, countries), metric(y, base, countries)
    return {"base": full[1], "other": full[0], "difference": full[0] - full[1], "low": low, "high": high}


def compare(base, other):
    points = pd.read_csv(POINTS).set_index("id")
    a = np.load(RESULTS / f"{base}_predictions.npz")
    b = np.load(RESULTS / f"{other}_predictions.npz")
    rwi = points.loc[a["rwi_ids"]]
    lits = points.loc[a["lits_ids"]]
    y, target = rwi.rwi.to_numpy(), lits.asset_index.to_numpy()
    groups = spatial_blocks(rwi[["lat", "lon"]].to_numpy())
    countries = rwi.country.to_numpy()
    focus = countries == FOCUS
    locations = np.arange(len(target))
    return {
        "rwi_within_r2": bootstrap(y, a["rwi"], b["rwi"], groups, within_r2, countries),
        "rwi_r2": bootstrap(y, a["rwi"], b["rwi"], groups, r2, countries),
        "rwi_pearson_r2": bootstrap(y, a["rwi"], b["rwi"], groups, pearson_r2, countries),
        f"{FOCUS}_rwi_pearson_r2": bootstrap(y[focus], a["rwi"][focus], b["rwi"][focus], groups[focus], pearson_r2, countries[focus]),
        "lits_spearman": bootstrap(target, a["lits"], b["lits"], locations, spearman, lits.country.to_numpy()),
    }


def correlogram(name, edges=(0, 2.5, 5, 7.5, 10, 15, 20, 30, 50, 100)):
    points = pd.read_csv(POINTS).set_index("id")
    predictions = np.load(RESULTS / f"{name}_predictions.npz")
    rwi = points.loc[predictions["rwi_ids"]]
    residuals = rwi.rwi.to_numpy() - predictions["rwi"]
    rows = []
    for country in rwi.country.unique():
        mask = (rwi.country == country).to_numpy()
        r, coords = residuals[mask], np.radians(rwi[["lat", "lon"]].to_numpy()[mask])
        r = (r - r.mean()) / r.std()
        i, j = np.triu_indices(len(r), 1)
        dlat, dlon = coords[j, 0] - coords[i, 0], coords[j, 1] - coords[i, 1]
        h = np.sin(dlat / 2) ** 2 + np.cos(coords[i, 0]) * np.cos(coords[j, 0]) * np.sin(dlon / 2) ** 2
        distance = 2 * EARTH_KM * np.arcsin(np.sqrt(h))
        for low, high in zip(edges[:-1], edges[1:]):
            pair = (distance >= low) & (distance < high)
            rows.append({"country": country, "low": low, "high": high, "pairs": pair.sum(),
                         "correlation": np.mean(r[i[pair]] * r[j[pair]]) if pair.any() else np.nan})
    return pd.DataFrame(rows)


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

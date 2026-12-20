import argparse
import json

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.cluster import KMeans
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.neighbors import BallTree
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from config import BUFFER_KM, FEATURES, FOCUS, FOLDS, POINTS, RESULTS, SEED

ALPHAS = np.logspace(-1, 6, 8)
EARTH_KM = 6371
buffer_km = BUFFER_KM


def embeddings(name):
    source, summer = (name.removesuffix("_summer"), True) if name.endswith("_summer") else (name, False)
    features = np.load(FEATURES / f"{source}.npz")
    x, valid = features["x"], features["valid"]
    if summer:
        x, valid = x[:, [2]], valid[:, [2]]
    weights = valid[..., None].astype(np.float32)
    ids = features["ids"]
    points = pd.read_csv(POINTS).set_index("id").loc[ids].reset_index()
    return points, (x * weights).sum(1) / np.maximum(weights.sum(1), 1)


def folds(coords, k=FOLDS):
    radians = np.radians(coords)
    blocks = KMeans(k, n_init=10, random_state=SEED).fit_predict(
        np.c_[radians[:, 0], radians[:, 1] * np.cos(radians[:, 0])]
    )
    for block in range(k):
        test = np.where(blocks == block)[0]
        rest = np.where(blocks != block)[0]
        near = BallTree(radians[test], metric="haversine").query_radius(
            radians[rest], buffer_km / EARTH_KM, count_only=True
        )
        yield rest[near == 0], test


def ridge(alpha):
    return make_pipeline(StandardScaler(), Ridge(alpha))


def spatial_predictions(x, y, coords, alpha=None):
    predictions = np.zeros_like(y)
    for train, test in folds(coords):
        model = fit(x[train], y[train], coords[train]) if alpha is None else ridge(alpha).fit(x[train], y[train])
        predictions[test] = model.predict(x[test])
    return predictions


def fit(x, y, coords):
    best = max(ALPHAS, key=lambda a: r2_score(y, spatial_predictions(x, y, coords, a)))
    return ridge(best).fit(x, y)


def scores(y, predictions):
    return {
        "r2": r2_score(y, predictions),
        "pearson_r2": pearsonr(predictions, y).statistic ** 2,
        "spearman": spearmanr(predictions, y).statistic,
        "mae": mean_absolute_error(y, predictions),
        "n": len(y),
    }


def within(y, predictions, countries):
    return np.mean([r2_score(y[countries == c], predictions[countries == c]) for c in np.unique(countries)])


def correlations(predictions, target):
    return {
        "pearson": pearsonr(predictions, target).statistic,
        "spearman": spearmanr(predictions, target).statistic,
        "n": len(target),
    }


def evaluate(name, suffix=""):
    points, x = embeddings(name)
    rwi = (points.split == "eval").to_numpy()
    lits = (points.split == "lits").to_numpy()
    coords = points[["lat", "lon"]].to_numpy()
    results = {}

    y = points.rwi[rwi].to_numpy()
    predictions = spatial_predictions(x[rwi], y, coords[rwi])
    countries = points.country[rwi].to_numpy()
    results["rwi_spatial"] = scores(y, predictions) | {"within_r2": within(y, predictions, countries)} | {
        c: scores(y[countries == c], predictions[countries == c]) for c in np.unique(countries)
    }

    results["rwi_leave_country_out"] = {}
    for country in np.unique(countries):
        train, test = countries != country, countries == country
        model = fit(x[rwi][train], y[train], coords[rwi][train])
        results["rwi_leave_country_out"][country] = scores(y[test], model.predict(x[rwi][test]))

    target = points.asset_index[lits].to_numpy()
    transfer = fit(x[rwi], y, coords[rwi]).predict(x[lits])
    lits_countries = points.country[lits].to_numpy()
    results["lits_transfer"] = correlations(transfer, target) | {
        c: correlations(transfer[lits_countries == c], target[lits_countries == c]) for c in np.unique(lits_countries)
    }
    np.savez(
        RESULTS / f"{name}{suffix}_predictions.npz",
        rwi_ids=points.id[rwi].to_numpy(str), rwi=predictions,
        lits_ids=points.id[lits].to_numpy(str), lits=transfer,
    )
    results["lits_spatial"] = scores(target, spatial_predictions(x[lits], target, coords[lits]))

    focus = countries == FOCUS
    focus_lits = (points.country[lits] == FOCUS).to_numpy()
    local = spatial_predictions(x[rwi][focus], y[focus], coords[rwi][focus])
    results["focus"] = {
        "country": FOCUS,
        "rwi_regional_model": scores(y[focus], predictions[focus]),
        "rwi_local_model": scores(y[focus], local),
        "rwi_unseen_country": results["rwi_leave_country_out"][FOCUS],
        "lits_transfer": correlations(transfer[focus_lits], target[focus_lits]),
    }
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("encoders", nargs="+")
    parser.add_argument("--buffer", type=float, default=BUFFER_KM)
    args = parser.parse_args()
    buffer_km = args.buffer
    suffix = "" if args.buffer == BUFFER_KM else f"_buffer{args.buffer:g}"
    RESULTS.mkdir(exist_ok=True)
    for name in args.encoders:
        results = evaluate(name, suffix)
        (RESULTS / f"{name}{suffix}.json").write_text(json.dumps(results, indent=2, default=float))
        print(name, json.dumps(results, indent=2, default=float))

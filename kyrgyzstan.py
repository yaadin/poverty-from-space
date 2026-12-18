import argparse
import json

import matplotlib
import numpy as np
import pandas as pd
import requests
from scipy.stats import pearsonr, spearmanr
from shapely.geometry import Point, shape
from sklearn.linear_model import RidgeCV
from sklearn.metrics import r2_score
from sklearn.neighbors import BallTree
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from config import BUFFER_KM, DATA, FEATURES, FOCUS, POINTS, RESULTS, SEED
from probe import EARTH_KM, fit

matplotlib.use("Agg")
import matplotlib.pyplot as plt

BOUNDARIES = (
    "https://www.geoboundaries.org/data/snapshots/1c423398df24ddf6e730b116567d2181c9782778d0459c3f3b76ca2f9f12b6bc"
    "/gbOpen/KGZ/ADM1/geoBoundaries-KGZ-ADM1.geojson"
)
OBLASTS = {
    "Batken Region": "Batken", "Osh Region": "Osh oblast", "Talas Region": "Talas",
    "Jalal-Abad Region": "Jalal-Abad", "Issyk-Kul Region": "Issyk-Kul",
    "Chuy Region": "Chui", "Naryn Region": "Naryn",
}
CITIES = {"Bishkek": (42.8746, 74.5698, 12), "Osh city": (40.5140, 72.8161, 8)}


def boundaries():
    path = DATA / "kgz_adm1.geojson"
    if not path.exists():
        path.write_bytes(requests.get(BOUNDARIES, timeout=300).content)
    features = json.loads(path.read_text())["features"]
    return {OBLASTS[f["properties"]["shapeName"]]: shape(f["geometry"]) for f in features}


def km(lat1, lon1, lat2, lon2):
    return 111.0 * np.hypot(lat1 - lat2, (lon1 - lon2) * np.cos(np.radians(lat1)))


def region(lat, lon, polygons):
    for city, (clat, clon, radius) in CITIES.items():
        if km(lat, lon, clat, clon) <= radius:
            return city
    point = Point(lon, lat)
    return next((name for name, polygon in polygons.items() if polygon.contains(point)), None)


def load(name):
    features = np.load(FEATURES / f"{name}.npz")
    points = pd.read_csv(POINTS).set_index("id").loc[features["ids"]].reset_index()
    return points, features["x"]


def few_shot(points, x, sizes=(0, 10, 25, 50, 100, 250), repeats=50):
    rwi = (points.split == "eval").to_numpy()
    focus = rwi & (points.country == FOCUS).to_numpy()
    other = rwi & ~focus
    coords = points[["lat", "lon"]].to_numpy()
    transfer = fit(x[other], points.rwi[other].to_numpy(), coords[other]).predict(x[focus])
    y, features, radians = points.rwi[focus].to_numpy(), x[focus], np.radians(coords[focus])
    rng = np.random.default_rng(SEED)
    rows = []
    for k in sizes:
        for _ in range(repeats if k else 1):
            labelled = rng.choice(len(y), size=k, replace=False)
            test = np.setdiff1d(np.arange(len(y)), labelled)
            if k:
                near = BallTree(radians[labelled], metric="haversine").query_radius(
                    radians[test], BUFFER_KM / EARTH_KM, count_only=True)
                test = test[near == 0]
                slope, intercept = np.polyfit(transfer[labelled], y[labelled], 1)
                local = make_pipeline(StandardScaler(), RidgeCV(np.logspace(-1, 6, 8))).fit(features[labelled], y[labelled])
                rows.append({"k": k, "model": "local_only", "r2": r2_score(y[test], local.predict(features[test]))})
                rows.append({"k": k, "model": "transfer_calibrated", "r2": r2_score(y[test], intercept + slope * transfer[test])})
            rows.append({"k": k, "model": "transfer_raw", "r2": r2_score(y[test], transfer[test])})
    return pd.DataFrame(rows).groupby(["k", "model"]).r2.agg(["mean", "std"]).reset_index()


def oblasts(points, x, polygons):
    rwi = (points.split == "eval").to_numpy()
    model = fit(x[rwi], points.rwi[rwi].to_numpy(), points[["lat", "lon"]].to_numpy()[rwi])
    kgz = points[points.country == FOCUS].copy()
    kgz["predicted"] = model.predict(x[(points.country == FOCUS).to_numpy()])
    kgz["region"] = [region(a, b, polygons) for a, b in zip(kgz.lat, kgz.lon)]
    table = kgz.groupby("region").agg(predicted=("predicted", "mean"), rwi=("rwi", "mean"), tiles=("id", "size"))
    table = table.join(pd.read_csv(DATA / "nsc_poverty.csv").set_index("region"))
    correlations = {}
    for year in ["2016", "2018", "2019", "2023"]:
        for source in ["predicted", "rwi"]:
            correlations[f"{source}_vs_poverty_{year}"] = {
                "spearman": spearmanr(table[source], table[year]).statistic,
                "pearson": pearsonr(table[source], table[year]).statistic,
            }
    return kgz, table, correlations


def draw(kgz, polygons, name):
    fig, ax = plt.subplots(figsize=(9, 5))
    for polygon in polygons.values():
        for part in getattr(polygon, "geoms", [polygon]):
            ax.plot(*part.exterior.xy, color="0.4", linewidth=0.6)
    dots = ax.scatter(kgz.lon, kgz.lat, c=kgz.predicted, s=4, cmap="viridis")
    fig.colorbar(dots, ax=ax, label="predicted relative wealth")
    ax.set_aspect(1 / np.cos(np.radians(41.2)))
    ax.set_xlabel("longitude")
    ax.set_ylabel("latitude")
    fig.tight_layout()
    fig.savefig(RESULTS / f"kgz_map_{name}.png", dpi=200)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("encoder")
    args = parser.parse_args()
    polygons = boundaries()
    points, x = load(args.encoder)
    kgz, table, correlations = oblasts(points, x, polygons)
    calibration = few_shot(points, x)
    draw(kgz, polygons, args.encoder)
    (RESULTS / f"kyrgyzstan_{args.encoder}.json").write_text(json.dumps({"oblasts": correlations}, indent=2, default=float))
    table.to_csv(RESULTS / f"kyrgyzstan_oblasts_{args.encoder}.csv")
    calibration.to_csv(RESULTS / f"kyrgyzstan_few_shot_{args.encoder}.csv", index=False)
    print(table.round(3).to_string())
    print(calibration.round(3).to_string(index=False))

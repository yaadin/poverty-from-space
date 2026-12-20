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
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from config import DATA, FOCUS, RESULTS, SEED
from probe import embeddings, fit, folds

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
LABELS = {"Chui": (75.5, 42.45), "Osh oblast": (73.7, 39.75)}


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


def local_ridge():
    return make_pipeline(StandardScaler(), RidgeCV(np.logspace(-1, 6, 8)))


def calibration_curve(x, y, transfer, coords, sizes, repeats, raw=True):
    rng = np.random.default_rng(SEED)
    splits = list(folds(coords))

    def score(model, k, predictions):
        return {"k": k, "model": model, "r2": r2_score(y, predictions), "spearman": spearmanr(predictions, y).statistic}

    def crossfit(pick):
        calibrated, local = np.zeros_like(y), np.zeros_like(y)
        for pool, test in splits:
            labelled = pick(pool)
            slope, intercept = np.polyfit(transfer[labelled], y[labelled], 1)
            calibrated[test] = intercept + slope * transfer[test]
            local[test] = local_ridge().fit(x[labelled], y[labelled]).predict(x[test])
        return calibrated, local

    calibrated, local = crossfit(lambda pool: pool)
    rows = [score("transfer_calibrated_all", 0, calibrated), score("local_all", 0, local)]
    if raw:
        rows.append(score("transfer_raw", 0, transfer))
    for k in sizes:
        if k > min(len(pool) for pool, _ in splits):
            continue
        for _ in range(repeats):
            calibrated, local = crossfit(lambda pool: rng.choice(pool, size=k, replace=False))
            rows += [score("transfer_calibrated", k, calibrated), score("local_only", k, local)]
    return pd.DataFrame(rows)


def flatten(table):
    table.columns = [f"{metric}_{stat}" for metric, stat in table.columns]
    return table.reset_index()


def few_shot(points, x, sizes=(10, 25, 50, 100, 250), repeats=20):
    rwi = (points.split == "eval").to_numpy()
    focus = rwi & (points.country == FOCUS).to_numpy()
    other = rwi & ~focus
    coords = points[["lat", "lon"]].to_numpy()
    transfer = fit(x[other], points.rwi[other].to_numpy(), coords[other]).predict(x[focus])
    table = calibration_curve(x[focus], points.rwi[focus].to_numpy(), transfer, coords[focus], sizes, repeats)
    return table.groupby(["k", "model"])[["r2", "spearman"]].agg(["mean", "std"]).pipe(flatten)


def lits_few_shot(points, x, sizes=(5, 10, 20, 40), repeats=20):
    rwi = (points.split == "eval").to_numpy()
    lits = (points.split == "lits").to_numpy()
    coords = points[["lat", "lon"]].to_numpy()
    tables = []
    for country in points.country[lits].unique():
        train = rwi & (points.country != country).to_numpy()
        units = lits & (points.country == country).to_numpy()
        transfer = fit(x[train], points.rwi[train].to_numpy(), coords[train]).predict(x[units])
        table = calibration_curve(x[units], points.asset_index[units].to_numpy(), transfer, coords[units], sizes, repeats, raw=False)
        tables.append(table.assign(country=country))
    table = pd.concat(tables)
    by_country = table.groupby(["country", "k", "model"])[["r2", "spearman"]].agg(["mean", "std"]).pipe(flatten)
    pooled = table.groupby(["k", "model"])[["r2", "spearman"]].agg(["mean", "std"]).pipe(flatten).assign(country="all")
    return pd.concat([pooled, by_country], ignore_index=True)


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
            rank, linear = spearmanr(table[source], table[year]), pearsonr(table[source], table[year])
            correlations[f"{source}_vs_poverty_{year}"] = {
                "spearman": rank.statistic, "spearman_p": rank.pvalue,
                "pearson": linear.statistic, "pearson_p": linear.pvalue,
            }
    return kgz, table, correlations


def draw(kgz, polygons, name):
    plt.rcParams.update({"font.size": 11})
    fig, ax = plt.subplots(figsize=(9, 4.6))
    for polygon in polygons.values():
        for part in getattr(polygon, "geoms", [polygon]):
            ax.plot(*part.exterior.xy, color="0.35", linewidth=0.7)
    dots = ax.scatter(kgz.lon, kgz.lat, c=kgz.predicted, s=5, cmap="viridis")
    for oblast, polygon in polygons.items():
        point = polygon.representative_point()
        x, y = LABELS.get(oblast, (point.x, point.y))
        ax.text(x, y, oblast, fontsize=10, ha="center", color="0.15",
                bbox={"facecolor": "white", "alpha": 0.6, "edgecolor": "none", "pad": 1})
    for city, (lat, lon, _) in CITIES.items():
        ax.plot(lon, lat, marker="*", color="crimson", markersize=9)
        ax.annotate(city.removesuffix(" city"), (lon, lat), xytext=(5, -12), textcoords="offset points", fontsize=10)
    degrees = 100 / (111.0 * np.cos(np.radians(39.6)))
    ax.plot([79.2, 79.2 + degrees], [39.6, 39.6], color="black", linewidth=2.5)
    ax.text(79.2 + degrees / 2, 39.7, "100 km", ha="center", fontsize=10)
    fig.colorbar(dots, ax=ax, label="predicted relative wealth (z)", shrink=0.8)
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
    points, x = embeddings(args.encoder)
    kgz, table, correlations = oblasts(points, x, polygons)
    calibration = few_shot(points, x)
    survey = lits_few_shot(points, x)
    draw(kgz, polygons, args.encoder)
    (RESULTS / f"kyrgyzstan_{args.encoder}.json").write_text(json.dumps({"oblasts": correlations}, indent=2, default=float))
    table.to_csv(RESULTS / f"kyrgyzstan_oblasts_{args.encoder}.csv")
    calibration.to_csv(RESULTS / f"kyrgyzstan_few_shot_{args.encoder}.csv", index=False)
    survey.to_csv(RESULTS / f"lits_few_shot_{args.encoder}.csv", index=False)
    print(table.round(3).to_string())
    print(calibration.round(3).to_string(index=False))
    print(survey[survey.country == "all"].round(3).to_string(index=False))

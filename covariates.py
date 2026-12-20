import argparse

import ee
import numpy as np
import pandas as pd

from config import FEATURES, POINTS, SCALE, TILE, YEAR

RADII = [TILE * SCALE / 2, 5000]
STATS = ["mean", "max", "stdDev"]


def viirs():
    collection = ee.ImageCollection("NOAA/VIIRS/DNB/ANNUAL_V21").filterDate(f"{YEAR}-01-01", f"{YEAR + 1}-01-01")
    return collection.first().select("average"), 500


def population():
    collection = ee.ImageCollection("WorldPop/GP/100m/pop").filter(ee.Filter.eq("year", YEAR))
    return collection.mosaic().select("population"), 100


SOURCES = {"viirs": viirs, "population": population}


def reduce(points, image, scale):
    reducer = ee.Reducer.mean().combine(ee.Reducer.max(), sharedInputs=True).combine(ee.Reducer.stdDev(), sharedInputs=True)
    columns = {}
    for radius in RADII:
        cells = ee.FeatureCollection([
            ee.Feature(ee.Geometry.Point([lon, lat]).buffer(radius).bounds(), {"i": i})
            for i, (lat, lon) in enumerate(zip(points.lat, points.lon))
        ])
        rows = image.reduceRegions(cells, reducer, scale=scale).getInfo()["features"]
        rows = sorted(rows, key=lambda r: r["properties"]["i"])
        for stat in STATS:
            columns[f"{stat}_{int(radius)}"] = [r["properties"].get(stat) or 0.0 for r in rows]
    return pd.DataFrame(columns)


def extract(name, project, chunk=500):
    ee.Initialize(project=project)
    image, scale = SOURCES[name]()
    points = pd.read_csv(POINTS)
    points = points[points.split.isin(["eval", "lits"])].reset_index(drop=True)
    table = pd.concat([reduce(points.iloc[i:i + chunk], image, scale) for i in range(0, len(points), chunk)], ignore_index=True)
    x = np.log1p(table.clip(lower=0).to_numpy(np.float32))
    FEATURES.mkdir(parents=True, exist_ok=True)
    np.savez(FEATURES / f"{name}.npz", ids=points.id.to_numpy(str), x=x[:, None], valid=np.ones((len(x), 1), bool))
    print(f"{name}: {len(x)} locations, {x.shape[1]} features")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("sources", nargs="+", choices=list(SOURCES))
    parser.add_argument("--project", required=True)
    args = parser.parse_args()
    for source in args.sources:
        extract(source, args.project)

import argparse
import time
from concurrent.futures import ThreadPoolExecutor

import ee
import numpy as np
import pandas as pd
from pyproj import Transformer

from config import BANDS, POINTS, SCALE, SEASONS, TILE, TILES


def mask_clouds(image):
    qa = image.select("QA60")
    return image.updateMask(qa.bitwiseAnd(1 << 10).eq(0).And(qa.bitwiseAnd(1 << 11).eq(0)))


def composite(region, start, end):
    empty = ee.Image.constant([0] * len(BANDS)).rename(BANDS).toUint16().updateMask(0)
    return (
        ee.ImageCollection("COPERNICUS/S2_HARMONIZED")
        .filterBounds(region)
        .filterDate(start, end)
        .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 30))
        .map(mask_clouds)
        .select(BANDS)
        .merge(ee.ImageCollection([empty]))
        .median()
    )


def request(lat, lon):
    crs = f"EPSG:{32600 + int((lon + 180) // 6) + 1}"
    x, y = Transformer.from_crs("EPSG:4326", crs, always_xy=True).transform(lon, lat)
    half = TILE * SCALE / 2
    region = ee.Geometry.Point([lon, lat]).buffer(half * 1.5)
    image = ee.Image.cat([composite(region, start, end) for start, end in SEASONS]).unmask(0).toUint16()
    return {
        "expression": image,
        "fileFormat": "NUMPY_NDARRAY",
        "grid": {
            "dimensions": {"width": TILE, "height": TILE},
            "affineTransform": {
                "scaleX": SCALE, "shearX": 0, "translateX": x - half,
                "shearY": 0, "scaleY": -SCALE, "translateY": y + half,
            },
            "crsCode": crs,
        },
    }


def fetch(point):
    path = TILES / f"{point.id}.npy"
    if path.exists():
        return
    for attempt in range(6):
        try:
            data = ee.data.computePixels(request(point.lat, point.lon))
            tile = np.stack([data[name] for name in data.dtype.names]).reshape(len(SEASONS), len(BANDS), TILE, TILE)
            break
        except Exception as error:
            if attempt == 5:
                print(point.id, error)
                return
            time.sleep(2**attempt)
    np.save(path.with_suffix(".tmp.npy"), tile)
    path.with_suffix(".tmp.npy").rename(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", required=True)
    parser.add_argument("--splits", default="lits,eval,pretrain")
    parser.add_argument("--countries", default="KGZ,TKM,TJK,UZB,KAZ")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--workers", type=int, default=32)
    args = parser.parse_args()

    ee.Initialize(project=args.project, opt_url="https://earthengine-highvolume.googleapis.com")
    TILES.mkdir(parents=True, exist_ok=True)
    points = pd.read_csv(POINTS)
    points = points[points.split.isin(args.splits.split(",")) & points.country.isin(args.countries.split(","))]
    points = points.sort_values("country", key=lambda c: c.map(args.countries.split(",").index)).head(args.limit)
    with ThreadPoolExecutor(args.workers) as pool:
        for done, _ in enumerate(pool.map(fetch, points.itertuples()), 1):
            if done % 100 == 0:
                print(f"{done}/{len(points)}", flush=True)

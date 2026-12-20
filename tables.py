import numpy as np
import pandas as pd
import requests
from sklearn.decomposition import PCA

from config import COUNTRIES, DATA, EVAL_PER_COUNTRY, POINTS, PRETRAIN_PER_COUNTRY, SEED

HDX = "https://data.humdata.org/api/3/action/package_show?id=relative-wealth-index"
LITS = "https://www.ebrd.com/content/dam/ebrd_dxp/assets/csv/office-of-the-chief-economist/economic-surveys/life-in-transition-survey-iii/lits_iii.csv"
LITS_COUNTRIES = {"Kyrgyz Rep.": "KGZ", "Kazakhstan": "KAZ", "Tajikistan": "TJK", "Uzbekistan": "UZB"}
ASSETS = [
    "q202a", "q202b", "q202c", "q202d", "q202e", "q202f", "q202g",
    "q204", "q205", "q217a", "q217b", "q217c", "q217d", "q217e", "q224a", "q224b",
]


def download(url, path):
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(requests.get(url, timeout=600).content)
    return path


def rwi():
    resources = requests.get(HDX, timeout=60).json()["result"]["resources"]
    frames = []
    for iso, name in COUNTRIES.items():
        url = next(r["url"] for r in resources if r["name"].lower().startswith(name.lower()))
        frame = pd.read_csv(download(url, DATA / "rwi" / f"{iso}.csv"))
        frame = frame.assign(country=iso, rwi_raw=frame.rwi)
        frame["rwi"] = (frame.rwi - frame.rwi.mean()) / frame.rwi.std()
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def lits():
    survey = pd.read_csv(download(LITS, DATA / "lits" / "lits_iii.csv"), low_memory=False, encoding="latin1")
    survey = survey[survey.country.isin(LITS_COUNTRIES)].copy()
    survey["country"] = survey.country.map(LITS_COUNTRIES)
    items = (survey[ASSETS] == "Yes").astype(float)
    score = PCA(1).fit_transform((items - items.mean()) / items.std())[:, 0]
    survey["asset_index"] = score * np.sign(np.corrcoef(score, items.mean(axis=1))[0, 1])
    survey["weighted"] = survey.asset_index * survey.weight_sample
    units = survey.groupby(["country", "PSU_number"], as_index=False).agg(
        lat=("latitude", "first"),
        lon=("longitude", "first"),
        urban=("urban", "first"),
        weighted=("weighted", "sum"),
        weight=("weight_sample", "sum"),
        households=("asset_index", "size"),
    )
    return units.assign(asset_index=units.weighted / units.weight)


def asset_pca():
    survey = pd.read_csv(DATA / "lits" / "lits_iii.csv", low_memory=False, encoding="latin1")
    items = (survey[survey.country.isin(LITS_COUNTRIES)][ASSETS] == "Yes").astype(float)
    pca = PCA(3).fit((items - items.mean()) / items.std())
    return pca.explained_variance_ratio_, pd.DataFrame({"share": items.mean(), "loading": pca.components_[0]})


def points():
    cells = rwi().rename(columns={"latitude": "lat", "longitude": "lon"})
    cells = cells.sample(frac=1, random_state=SEED)
    cells["rank"] = cells.groupby("country").cumcount()
    cells["split"] = "unused"
    cells.loc[cells["rank"] < EVAL_PER_COUNTRY, "split"] = "eval"
    cells.loc[cells["rank"].between(EVAL_PER_COUNTRY, EVAL_PER_COUNTRY + PRETRAIN_PER_COUNTRY - 1), "split"] = "pretrain"
    cells = cells[cells.split != "unused"]
    cells["id"] = cells.country + "_rwi_" + cells["rank"].astype(str)

    survey = lits().assign(split="lits")
    survey["id"] = survey.country + "_lits_" + survey.PSU_number.astype(str)

    columns = ["id", "country", "split", "lat", "lon", "rwi", "rwi_raw", "asset_index", "urban"]
    return pd.concat([cells, survey], ignore_index=True).reindex(columns=columns)


if __name__ == "__main__":
    table = points()
    table.to_csv(POINTS, index=False)
    print(table.groupby(["split", "country"]).size().unstack(fill_value=0))

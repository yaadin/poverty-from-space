from pathlib import Path

ROOT = Path(__file__).parent
DATA = ROOT / "data"
TILES = DATA / "tiles"
FEATURES = DATA / "features"
POINTS = DATA / "points.csv"
CHECKPOINTS = ROOT / "checkpoints"
RESULTS = ROOT / "results"

COUNTRIES = {
    "KGZ": "Kyrgyzstan",
    "KAZ": "Kazakhstan",
    "TJK": "Tajikistan",
    "UZB": "Uzbekistan",
    "TKM": "Turkmenistan",
}
FOCUS = "KGZ"

YEAR = 2018
BANDS = ["B1", "B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B9", "B10", "B11", "B12"]
SEASONS = [
    (f"{YEAR - 1}-12-01", f"{YEAR}-03-01"),
    (f"{YEAR}-03-01", f"{YEAR}-06-01"),
    (f"{YEAR}-06-01", f"{YEAR}-09-01"),
    (f"{YEAR}-09-01", f"{YEAR}-12-01"),
]
TILE = 224
SCALE = 10

EVAL_PER_COUNTRY = 1500
PRETRAIN_PER_COUNTRY = 2000
BUFFER_KM = 10
FOLDS = 5
SEED = 0

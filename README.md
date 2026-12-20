# Poverty from Space

Sentinel-2 self-supervised encoders for welfare mapping in Central Asia, with a Kyrgyzstan case study.

## Pipeline

```bash
make setup
make tables
uv run earthengine authenticate
make tiles PROJECT=<earth-engine-project>
make covariates PROJECT=<earth-engine-project>
make baselines
make pretrain
make evaluate
make kyrgyzstan
make report
```

| step | script | output |
|---|---|---|
| `tables` | `tables.py` | RWI (HDX) and LiTS III (EBRD) downloads, `data/points.csv` |
| `tiles` | `tiles.py` | 4-season Sentinel-2 L1C tiles, `data/tiles/<id>.npy`, `(4, 13, 224, 224)` uint16 |
| `covariates` | `covariates.py` | VIIRS 2018 radiance and WorldPop 2018 population around each location, `data/features/{viirs,population}.npz` |
| `baselines` | `features.py`, `probe.py`, `stats.py` | frozen encoders, band statistics, random convolutional features, nightlights, population, summer-only and 25 km buffer variants, bootstrap against ViT-S/16 DINO |
| `pretrain` | `pretrain.py` | continued DINO from the full SSL4EO checkpoint, `checkpoints/<name>_step<n>.pt` |
| `evaluate` | `features.py`, `probe.py`, `stats.py` | the same evaluation for every pretraining checkpoint |
| `kyrgyzstan` | `kyrgyzstan.py` | map, oblasts vs NSC poverty rates, few-shot calibration on RWI and LiTS labels |
| `report` | `report.py` | `results/report.md` and all paper figures |

Shared settings (paths, countries, year, sample sizes, buffer) are in `config.py`. Encoders are defined in `encoders.py`.

## Data

| file | source |
|---|---|
| `data/rwi/<ISO>.csv` | Relative Wealth Index, HDX |
| `data/lits/lits_iii.csv` | EBRD Life in Transition Survey III |
| `data/nsc_poverty.csv` | NSC Kyrgyz Republic, poverty rate by region |
| `data/kgz_adm1.geojson` | geoBoundaries ADM1 |
| `checkpoints/ssl4eo_vits16_dino_full.pth` | full SSL4EO-S12 ViT-S/16 DINO checkpoint (student, teacher, head) |

`rwi` in `points.csv` is standardised within each country (`rwi_raw` keeps the HDX value); the LiTS asset index is averaged within survey units with sampling weights. `points.csv` splits: `eval` 1,500 RWI cells per country, `lits` 300 survey locations, `pretrain` 2,000 RWI cells per country whose labels are never used. All tiles take about 93 GB.

## Results

| file | content |
|---|---|
| `results/<encoder>.json` | probe metrics, including a `focus` block for Kyrgyzstan |
| `results/<encoder>_predictions.npz` | out-of-fold RWI and LiTS predictions |
| `results/stats_vits16_dino_vs_<encoder>.json` | paired bootstrap differences with 95% intervals |
| `results/report.md` | all tables |
| `results/fig_*.png`, `results/kgz_map_*.png` | figures |

## GPU machine

```bash
rsync -av --exclude .venv --exclude data/tiles poverty-from-space/ gpu:poverty-from-space/
rsync -av ~/.config/earthengine/ gpu:.config/earthengine/
```

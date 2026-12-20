import json
import re

import matplotlib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from config import FOCUS, POINTS, RESULTS
from stats import correlogram
from tables import asset_pca

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.size": 10, "legend.fontsize": 9})

BASE = "vits16_dino"
ENCODERS = {
    "viirs": "VIIRS nightlights",
    "population": "WorldPop population",
    "bands": "Band statistics (13 bands)",
    "rcf": "Random convolutional features (13 bands)",
    "resnet18_imagenet": "ResNet-18, ImageNet supervised (RGB)",
    "resnet18_rgb_moco": "ResNet-18, SSL4EO MoCo (RGB)",
    "resnet18_moco": "ResNet-18, SSL4EO MoCo (13 bands)",
    "resnet50_imagenet": "ResNet-50, ImageNet supervised (RGB)",
    "resnet50_moco": "ResNet-50, SSL4EO MoCo",
    "resnet50_dino": "ResNet-50, SSL4EO DINO",
    "vits16_moco": "ViT-S/16, SSL4EO MoCo",
    "vits16_dino": "ViT-S/16, SSL4EO DINO",
}
VARIANTS = {
    "vits16_dino_summer": "ViT-S/16 DINO, summer composite only",
    "vits16_dino_buffer25": "ViT-S/16 DINO, 25 km buffer",
}
RUNS = {
    "dino_ca100_step": "lr 1.5e-5, 100% data",
    "dino_ca50_step": "lr 1.5e-5, 50% data",
    "dino_ca25_step": "lr 1.5e-5, 25% data",
    "dino_ca100_lr15e5_s0_step": "lr 1.5e-4, 100% data, seed 0",
    "dino_ca100_lr15e5_s1_step": "lr 1.5e-4, 100% data, seed 1",
}
OBLASTS = {
    "Batken": "Bat", "Bishkek": "Bsh", "Chui": "Chu", "Issyk-Kul": "IK", "Jalal-Abad": "JA",
    "Naryn": "Nar", "Osh city": "OsC", "Osh oblast": "Osh", "Talas": "Tal",
}
YEARS = ["2016", "2018", "2019", "2023"]


def results(name):
    return json.loads((RESULTS / f"{name}.json").read_text())


def stats(name):
    path = RESULTS / f"stats_{BASE}_vs_{name}.json"
    return json.loads(path.read_text()) if path.exists() else None


def interval(s, metric):
    if s is None:
        return "baseline"
    m = s[metric]
    return f"{m['difference']:+.3f} [{m['low']:+.3f}, {m['high']:+.3f}]"


def encoder_table(encoders):
    rows = []
    for name, label in encoders.items():
        if not (RESULTS / f"{name}.json").exists():
            continue
        r, s = results(name), stats(name)
        loco = r["rwi_leave_country_out"].values()
        rows.append({
            "encoder": label,
            "within R²": r["rwi_spatial"]["within_r2"],
            "pooled R²": r["rwi_spatial"]["r2"],
            "pooled r²": r["rwi_spatial"]["pearson_r2"],
            "unseen R²": np.mean([v["r2"] for v in loco]),
            "unseen ρ": np.mean([v["spearman"] for v in loco]),
            "LiTS ρ": r["lits_transfer"]["spearman"],
            "Δ within R²": interval(s, "rwi_within_r2"),
            "Δ LiTS ρ": interval(s, "lits_spearman"),
        })
    return pd.DataFrame(rows)


def per_country(encoders):
    rows = []
    for name, label in encoders.items():
        if (RESULTS / f"{name}.json").exists():
            r = results(name)
            rows.append({"encoder": label}
                        | {f"{c} R²": r["rwi_spatial"][c]["r2"] for c in ["KAZ", "KGZ", "TJK", "TKM", "UZB"]}
                        | {f"{c} LiTS ρ": r["lits_transfer"][c]["spearman"] for c in ["KAZ", "KGZ", "TJK", "UZB"]})
    return pd.DataFrame(rows)


def lits_strata(encoders):
    points = pd.read_csv(POINTS).set_index("id")
    rows = []
    for name, label in encoders.items():
        path = RESULTS / f"{name}_predictions.npz"
        if not path.exists():
            continue
        predictions = np.load(path)
        units = points.loc[predictions["lits_ids"]].assign(predicted=predictions["lits"])
        row = {"encoder": label}
        for stratum, group in units.groupby("urban"):
            row[f"{stratum} ρ"] = spearmanr(group.predicted, group.asset_index).statistic
            row[f"{stratum} ρ within country"] = np.mean([
                spearmanr(g.predicted, g.asset_index).statistic for _, g in group.groupby("country")])
            row[f"{stratum} n"] = len(group)
        rows.append(row)
    return pd.DataFrame(rows)


def curves():
    rows = []
    for path in RESULTS.glob(f"stats_{BASE}_vs_dino_ca*.json"):
        name = path.stem.removeprefix(f"stats_{BASE}_vs_")
        if "student" in name:
            continue
        prefix, step = re.match(r"(.+_step)(\d+)$", name).groups()
        for metric, m in json.loads(path.read_text()).items():
            rows.append({"run": RUNS[prefix], "step": int(step), "metric": metric, **m})
    return pd.DataFrame(rows).sort_values(["run", "metric", "step"])


def draw_curves(table):
    metrics = {"rwi_within_r2": "Δ within-country R²", f"{FOCUS}_rwi_pearson_r2": f"Δ {FOCUS} r²", "lits_spearman": "Δ LiTS ρ"}
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.3), sharex=True)
    for ax, (metric, label) in zip(axes, metrics.items()):
        for run, group in table[table.metric == metric].groupby("run"):
            ax.plot(group.step, group.difference, marker="o", markersize=3, label=run)
            ax.fill_between(group.step, group.low, group.high, alpha=0.15)
        ax.axhline(0, color="0.3", linewidth=0.8)
        ax.set_xlabel("continued pretraining steps")
        ax.set_ylabel(label)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False)
    fig.tight_layout(rect=(0, 0.15, 1, 1))
    fig.savefig(RESULTS / "fig_continued_pretraining.png", dpi=200)


def draw_few_shot():
    panels = [
        (f"RWI, {FOCUS}", pd.read_csv(RESULTS / f"kyrgyzstan_few_shot_{BASE}.csv"), "r2", "R²", [10, 25, 50, 100, 250]),
        ("LiTS asset index, 4 countries", pd.read_csv(RESULTS / f"lits_few_shot_{BASE}.csv").query("country == 'all'"),
         "spearman", "Spearman ρ", [5, 10, 20, 40]),
    ]
    labels = {"transfer_calibrated": "transfer + calibration", "local_only": "local probe only"}
    references = {"transfer_calibrated_all": ("transfer + calibration, all pool", ":"), "local_all": ("local probe, all pool", "--"),
                  "transfer_raw": ("transfer, uncalibrated", "-.")}
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for ax, (title, table, metric, name, ticks) in zip(axes, panels):
        for model, label in labels.items():
            group = table[table.model == model]
            ax.errorbar(group.k, group[f"{metric}_mean"], yerr=group[f"{metric}_std"], marker="o", markersize=4, capsize=3, label=label)
        for model, (label, style) in references.items():
            value = table[table.model == model][f"{metric}_mean"]
            if len(value):
                ax.axhline(value.iloc[0], color="0.35", linestyle=style, linewidth=1, label=label)
        ax.set_xscale("log")
        ax.set_xticks(ticks, [str(t) for t in ticks])
        ax.minorticks_off()
        ax.set_xlabel("k labelled units per held-out block (log scale)")
        ax.set_ylabel(f"{name}, held-out spatial blocks")
        ax.set_title(title, fontsize=10)
    axes[0].legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(RESULTS / "fig_few_shot.png", dpi=200)


def draw_oblasts():
    table = pd.read_csv(RESULTS / f"kyrgyzstan_oblasts_{BASE}.csv", index_col=0)
    correlations = json.loads((RESULTS / f"kyrgyzstan_{BASE}.json").read_text())["oblasts"]
    fig, axes = plt.subplots(1, 4, figsize=(10, 2.9), sharex=True)
    for ax, year in zip(axes, YEARS):
        for region, row in table.iterrows():
            ax.text(row.predicted, row[year], OBLASTS[region], ha="center", va="center", fontsize=9)
        ax.set_xlim(table.predicted.min() - 0.15, table.predicted.max() + 0.15)
        ax.set_ylim(0, table[YEARS].max().max() * 1.1)
        rho = correlations[f"predicted_vs_poverty_{year}"]
        ax.set_title(f"{year}: ρ = {rho['spearman']:.2f} (p = {rho['spearman_p']:.2f})", fontsize=10)
        ax.set_xlabel("mean predicted wealth")
    axes[0].set_ylabel("poverty rate (%)")
    fig.tight_layout()
    fig.savefig(RESULTS / "fig_oblasts.png", dpi=200)


def markdown(frame, index=False):
    return frame.round(3).to_markdown(index=index)


if __name__ == "__main__":
    curve = curves()
    draw_curves(curve)
    draw_few_shot()
    draw_oblasts()
    oblasts = json.loads((RESULTS / f"kyrgyzstan_{BASE}.json").read_text())["oblasts"]
    final = curve[curve.step == curve.groupby("run").step.transform("max")]
    early = curve[curve.step == curve.groupby("run").step.transform("min")]
    columns = ["run", "step", "metric", "base", "other", "difference", "low", "high"]
    variance, loadings = asset_pca()
    residuals = correlogram(BASE).groupby(["low", "high"]).correlation.agg(["mean", "min", "max"]).reset_index()
    text = [
        "# Results", "",
        "## Encoders (frozen, ridge probe)", "", markdown(encoder_table(ENCODERS)), "",
        "## Variants", "", markdown(encoder_table(VARIANTS)), "",
        "## Per country", "", markdown(per_country(ENCODERS | VARIANTS)), "",
        "## Continued DINO pretraining, first checkpoint vs frozen ViT DINO", "", markdown(early[columns]), "",
        "## Continued DINO pretraining, final checkpoint vs frozen ViT DINO", "", markdown(final[columns]), "",
        "## Kyrgyzstan oblasts vs official poverty", "", markdown(pd.DataFrame(oblasts).T, True), "",
        "## Kyrgyzstan few-shot calibration (RWI, fixed spatial test blocks)", "", markdown(pd.read_csv(RESULTS / f"kyrgyzstan_few_shot_{BASE}.csv")), "",
        "## LiTS few-shot calibration (fixed spatial test blocks)", "", markdown(pd.read_csv(RESULTS / f"lits_few_shot_{BASE}.csv")), "",
        "## LiTS by urban and rural units", "", markdown(lits_strata(ENCODERS | VARIANTS)), "",
        "## Residual correlogram (km, mean/min/max over countries)", "", markdown(residuals), "",
        f"## LiTS asset index PCA, explained variance {np.round(variance, 3).tolist()}", "", markdown(loadings, True),
    ]
    (RESULTS / "report.md").write_text("\n".join(text))
    print("\n".join(text))

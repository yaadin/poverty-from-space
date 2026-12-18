import json
import re

import matplotlib
import numpy as np
import pandas as pd

from config import FOCUS, RESULTS

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.size": 9, "legend.fontsize": 7})

BASE = "vits16_dino"
ENCODERS = {
    "resnet50_imagenet": "ResNet-50, ImageNet supervised (RGB)",
    "resnet50_moco": "ResNet-50, SSL4EO MoCo",
    "resnet50_dino": "ResNet-50, SSL4EO DINO",
    "vits16_moco": "ViT-S/16, SSL4EO MoCo",
    "vits16_dino": "ViT-S/16, SSL4EO DINO",
}
RUNS = {
    "dino_ca100_step": "lr 1.5e-5, 100% data",
    "dino_ca50_step": "lr 1.5e-5, 50% data",
    "dino_ca25_step": "lr 1.5e-5, 25% data",
    "dino_ca100_lr15e5_s0_step": "lr 1.5e-4, 100% data, seed 0",
    "dino_ca100_lr15e5_s1_step": "lr 1.5e-4, 100% data, seed 1",
}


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


def encoder_table():
    rows = []
    for name, label in ENCODERS.items():
        r, s = results(name), stats(name)
        loco = r["rwi_leave_country_out"].values()
        rows.append({
            "encoder": label,
            "RWI R²": r["rwi_spatial"]["r2"],
            "RWI Pearson r²": r["rwi_spatial"]["pearson_r2"],
            "unseen country R²": np.mean([v["r2"] for v in loco]),
            "LiTS Spearman": r["lits_transfer"]["spearman"],
            f"{FOCUS} Pearson r²": r["focus"]["rwi_regional_model"]["pearson_r2"],
            f"{FOCUS} LiTS Spearman": r["focus"]["lits_transfer"]["spearman"],
            "Δ RWI R² vs ViT DINO": interval(s, "rwi_r2"),
            "Δ LiTS vs ViT DINO": interval(s, "lits_spearman"),
        })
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
    metrics = {"rwi_r2": "Δ RWI R²", f"{FOCUS}_rwi_pearson_r2": f"Δ {FOCUS} Pearson r²", "lits_spearman": "Δ LiTS Spearman"}
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.2), sharex=True)
    for ax, (metric, label) in zip(axes, metrics.items()):
        for run, group in table[table.metric == metric].groupby("run"):
            ax.plot(group.step, group.difference, marker="o", markersize=3, label=run)
            ax.fill_between(group.step, group.low, group.high, alpha=0.15)
        ax.axhline(0, color="0.3", linewidth=0.8)
        ax.set_xlabel("continued pretraining steps")
        ax.set_ylabel(label)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False)
    fig.tight_layout(rect=(0, 0.14, 1, 1))
    fig.savefig(RESULTS / "fig_continued_pretraining.png", dpi=200)


def draw_few_shot():
    table = pd.read_csv(RESULTS / f"kyrgyzstan_few_shot_{BASE}.csv")
    fig, ax = plt.subplots(figsize=(5, 4))
    for model, group in table[table.k > 0].groupby("model"):
        ax.errorbar(group.k, group["mean"], yerr=group["std"], marker="o", capsize=3, label=model.replace("_", " "))
    ax.set_xscale("log")
    ax.set_xlabel(f"labelled {FOCUS} cells")
    ax.set_ylabel(f"R² on held-out {FOCUS} cells")
    ax.legend()
    fig.tight_layout()
    fig.savefig(RESULTS / "fig_few_shot.png", dpi=200)


def draw_oblasts(year="2019"):
    table = pd.read_csv(RESULTS / f"kyrgyzstan_oblasts_{BASE}.csv", index_col=0)
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.scatter(table.predicted, table[year])
    for region, row in table.iterrows():
        ax.annotate(region, (row.predicted, row[year]), fontsize=7, xytext=(3, 3), textcoords="offset points")
    ax.set_xlabel("mean predicted relative wealth")
    ax.set_ylabel(f"official poverty rate {year} (%)")
    fig.tight_layout()
    fig.savefig(RESULTS / "fig_oblasts.png", dpi=200)


if __name__ == "__main__":
    encoders = encoder_table()
    curve = curves()
    draw_curves(curve)
    draw_few_shot()
    draw_oblasts()
    oblasts = json.loads((RESULTS / f"kyrgyzstan_{BASE}.json").read_text())["oblasts"]
    final = curve[curve.step == curve.groupby("run").step.transform("max")]
    text = [
        "# Results", "",
        "## Encoders (frozen, ridge probe)", "", encoders.round(3).to_markdown(index=False), "",
        "## Continued DINO pretraining, final checkpoint vs frozen ViT DINO", "",
        final.round(3)[["run", "step", "metric", "base", "other", "difference", "low", "high"]].to_markdown(index=False), "",
        "## Kyrgyzstan oblasts vs official poverty", "",
        pd.DataFrame(oblasts).T.round(3).to_markdown(), "",
        "## Kyrgyzstan few-shot calibration", "",
        pd.read_csv(RESULTS / f"kyrgyzstan_few_shot_{BASE}.csv").round(3).to_markdown(index=False),
    ]
    (RESULTS / "report.md").write_text("\n".join(text))
    print("\n".join(text))

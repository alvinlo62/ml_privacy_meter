"""Two summary figures for the slides (no augmentation vs augmentation).

    python experiments/heuristic/slide_figures.py            # Traditional Chinese labels
    python experiments/heuristic/slide_figures.py --lang en  # English labels, *_en.png
writes demo_cifar10/heuristic/figs/{e0_compare,auc_compare}[_en].png
"""

import argparse
import glob
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from common import ROOT

BLUE, ORANGE = "#2a78d6", "#eb6834"
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
RUNS = {"no_aug": "demo_cifar10", "aug": "demo_cifar10_aug"}
COLORS = {"no_aug": BLUE, "aug": ORANGE}
SEARCH = ("hill_climb", "sim_anneal", "genetic")

TEXT = {
    "zh": {
        "font": ["Microsoft JhengHei", "sans-serif"], "bg": "#fcfcfb", "suffix": "",
        "no_aug": "無資料增強", "aug": "有資料增強", "large": "大範圍", "small": "小範圍",
        "rot": ("旋轉", "旋轉角度（度）"), "bri": ("亮度", "亮度倍率"),
        "e0_title": "單點 AUC vs 與原圖的距離：{}", "e0_ylabel": "單點 AUC（0.5 = 亂猜）",
        "auc_ylabel": "範圍 AUC（B = {}，3 seeds）",
        "auc_title": "論文原方法 vs 最佳啟發式搜尋（相同查詢預算）",
        "b1": "論文原方法（隨機抽樣＋截尾平均）", "search": "最佳啟發式搜尋",
    },
    "en": {
        "font": ["Arial", "sans-serif"], "bg": "#ffffff", "suffix": "_en",
        "no_aug": "No augmentation", "aug": "With augmentation",
        "large": "large range", "small": "small range",
        "rot": ("rotation", "Rotation (degrees)"), "bri": ("brightness", "Brightness factor"),
        "e0_title": "Single-query AUC vs {}", "e0_ylabel": "Single-query AUC (0.5 = random guess)",
        "auc_ylabel": "Range AUC (B = {}, 3 seeds)",
        "auc_title": "Paper's method vs best heuristic search (equal query budget)",
        "b1": "Paper's method (random sampling + trimmed mean)", "search": "Best heuristic search",
    },
}


def style(t):
    plt.rcParams.update({
        "font.family": t["font"], "font.size": 12,
        "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
        "grid.color": GRID, "grid.linewidth": 0.8, "figure.facecolor": t["bg"], "axes.facecolor": t["bg"],
    })


def e0_compare(out, t):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for run, log_dir in RUNS.items():
        res = json.load(open(os.path.join(ROOT, log_dir, "heuristic", "e0", "e0_landscape.json")))["results"]
        for ax, param in zip(axes, ("rot", "bri")):
            v = [r["value"] for r in res[param]]
            a = [r["auc"] for r in res[param]]
            ax.plot(v, a, "-o", color=COLORS[run], lw=2, ms=4, label=t[run])
            ax.annotate(f"{max(a):.2f}", (v[int(np.argmax(a))], max(a)), textcoords="offset points",
                        xytext=(0, 9), color=INK, fontsize=10, ha="center")
    for ax, param in zip(axes, ("rot", "bri")):
        title, xlabel = t[param]
        ax.axhline(0.5, color=MUTED, ls=":", lw=1)
        ax.set_ylim(0.48, 0.91)
        ax.set(title=t["e0_title"].format(title), xlabel=xlabel)
    axes[0].set_ylabel(t["e0_ylabel"])
    axes[0].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(out, f"e0_compare{t['suffix']}.png"), dpi=160)


def auc_compare(out, t, budget="50"):
    fig, ax = plt.subplots(figsize=(10, 4.2))
    labels, x = [], 0
    for run, log_dir in RUNS.items():
        for size, tag in (("large", "main_large"), ("small", "main_small")):
            res = [json.load(open(p)) for p in sorted(glob.glob(
                os.path.join(ROOT, log_dir, "heuristic", tag, "results_seed*.json")))]
            b1 = np.array([r["budgets"][budget]["random"]["readouts"]["trimmed"]["auc"] for r in res])
            # Best search method by mean AUC (best of max / top-k readouts)
            best = max(
                (np.array([r["budgets"][budget][m]["readouts"][ro]["auc"] for r in res]) for m in SEARCH
                 for ro in ("max", "topk")),
                key=np.mean,
            )
            for dx, vals, color in ((-0.16, b1, BLUE), (0.16, best, ORANGE)):
                ax.errorbar(x + dx, vals.mean(), yerr=vals.std(ddof=1), fmt="o", ms=9, color=color,
                            ecolor=color, elinewidth=2, capsize=4,
                            markeredgecolor=t["bg"], markeredgewidth=2)
                ax.annotate(f"{vals.mean():.3f}", (x + dx, vals.mean()), textcoords="offset points",
                            xytext=(9, 0), ha="left", va="center", color=INK, fontsize=10)
            labels.append(f"{t[run]}\n{t[size]}")
            x += 1
    ax.set_xticks(range(len(labels)), labels)
    ax.set_xlim(-0.5, len(labels) - 0.5)
    ax.set_ylabel(t["auc_ylabel"].format(budget))
    ax.set_title(t["auc_title"])
    ax.plot([], [], "o", color=BLUE, label=t["b1"])
    ax.plot([], [], "o", color=ORANGE, label=t["search"])
    ax.legend(frameon=False, loc="upper right")
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    fig.savefig(os.path.join(out, f"auc_compare{t['suffix']}.png"), dpi=160)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--lang", choices=list(TEXT), default="zh")
    t = TEXT[parser.parse_args().lang]
    style(t)
    out = os.path.join(ROOT, "demo_cifar10", "heuristic", "figs")
    os.makedirs(out, exist_ok=True)
    e0_compare(out, t)
    auc_compare(out, t)
    print("saved to", out)

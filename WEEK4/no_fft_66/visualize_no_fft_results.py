from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


OUT_DIR = Path(__file__).resolve().parent
BASE_DIR = OUT_DIR.parent
COMPACT_DIR = BASE_DIR / "compact_15"
FIG_DIR = OUT_DIR / "figures"

plt.rcParams.update(
    {
        "figure.dpi": 140,
        "savefig.dpi": 220,
        "font.size": 10,
        "axes.titlesize": 13,
        "axes.labelsize": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.22,
        "grid.linewidth": 0.7,
    }
)

COLORS = {
    "blue": "#2F5D8C",
    "teal": "#2C7A7B",
    "green": "#5C8A4A",
    "gold": "#B8872B",
    "red": "#B95F5A",
    "gray": "#6B7280",
}


def feature_group(feature: str) -> str:
    if feature in {"cycle_len_ms", "xcorr_peak", "aligned_mse", "dtw_dist"}:
        return "similarity_timing"
    if feature == "pdrop_pin":
        return "pressure_drop"
    if feature.startswith(("mean_", "std_", "rms_", "ptp_", "max_", "crest_", "skew_", "kurt_")):
        return "time_stat"
    if feature.startswith(("rise_", "drop_")):
        return "stroke_segment"
    if feature.startswith(("peak_val_", "peak_time_ratio_", "n_peaks_", "fall_slope_")):
        return "peak_structure"
    if feature.startswith("spec_entropy_"):
        return "spectral_entropy"
    if feature.startswith("xcorr_"):
        return "cross_sensor_corr"
    return "other"


def savefig(name: str) -> None:
    plt.tight_layout()
    plt.savefig(FIG_DIR / name, bbox_inches="tight")
    plt.close()


def plot_top_importance() -> pd.DataFrame:
    gini = pd.read_csv(OUT_DIR / "rf_gini_importance.csv")
    if "group" not in gini.columns:
        gini["group"] = gini["feature"].map(feature_group)
    perm = pd.read_csv(OUT_DIR / "permutation_importance_summary.csv")
    merged = gini.merge(perm, on="feature", how="left").sort_values("perm_macro_f1_drop_mean", ascending=False)
    top = merged.head(25).sort_values("perm_macro_f1_drop_mean", ascending=True)

    fig, ax = plt.subplots(figsize=(9.2, 8.2))
    y = np.arange(len(top))
    height = 0.38
    ax.barh(y - height / 2, top["rf_gini_importance"], height=height, color=COLORS["blue"], label="RF Gini importance")
    ax.barh(
        y + height / 2,
        top["perm_macro_f1_drop_mean"],
        height=height,
        xerr=top["perm_macro_f1_drop_std"].fillna(0),
        color=COLORS["gold"],
        label="Permutation macro-F1 drop",
        error_kw={"elinewidth": 0.8, "capsize": 2, "alpha": 0.8},
    )
    ax.set_yticks(y)
    ax.set_yticklabels(top["feature"])
    ax.set_xlabel("Importance / macro-F1 drop")
    ax.set_title("No-FFT All EDA Features: Top 25 Importances")
    ax.legend(frameon=False, loc="lower right")
    savefig("fig01_no_fft_top25_importance.png")
    return merged


def plot_group_importance(importance: pd.DataFrame) -> None:
    group = (
        importance.groupby("group", as_index=False)
        .agg(
            gini_sum=("rf_gini_importance", "sum"),
            perm_sum=("perm_macro_f1_drop_mean", "sum"),
            n_features=("feature", "count"),
        )
        .sort_values("perm_sum", ascending=True)
    )
    fig, ax = plt.subplots(figsize=(8.8, 4.8))
    y = np.arange(len(group))
    ax.barh(y - 0.18, group["gini_sum"], height=0.34, color=COLORS["blue"], label="Gini sum")
    ax.barh(y + 0.18, group["perm_sum"], height=0.34, color=COLORS["teal"], label="Permutation drop sum")
    ax.set_yticks(y)
    ax.set_yticklabels([f"{name} ({n})" for name, n in zip(group["group"], group["n_features"])])
    ax.set_xlabel("Group-level total importance")
    ax.set_title("No-FFT Feature Group Contribution")
    ax.legend(frameon=False, loc="lower right")
    savefig("fig02_no_fft_group_importance.png")


def plot_loio_comparison() -> None:
    compact = pd.read_csv(COMPACT_DIR / "loio_metrics.csv").assign(model="Compact 15")
    no_fft = pd.read_csv(OUT_DIR / "loio_metrics.csv").assign(model="No-FFT 66")
    rows = pd.concat([compact, no_fft], ignore_index=True)

    fig, ax = plt.subplots(figsize=(8.8, 4.8))
    individuals = sorted(rows["heldout_individual"].unique())
    x = np.arange(len(individuals))
    width = 0.34
    compact_vals = rows.loc[rows["model"] == "Compact 15"].set_index("heldout_individual").loc[individuals, "macro_f1"]
    no_fft_vals = rows.loc[rows["model"] == "No-FFT 66"].set_index("heldout_individual").loc[individuals, "macro_f1"]
    ax.bar(x - width / 2, compact_vals, width=width, color=COLORS["gray"], label="Compact 15")
    ax.bar(x + width / 2, no_fft_vals, width=width, color=COLORS["teal"], label="No-FFT all EDA")
    ax.set_xticks(x)
    ax.set_xticklabels([f"Ind {i}" for i in individuals])
    ax.set_ylim(0, 1.04)
    ax.set_ylabel("Macro F1")
    ax.set_title("LOIO Macro F1: Compact vs No-FFT All EDA")
    ax.legend(frameon=False, loc="lower left")
    savefig("fig03_loio_compact_vs_no_fft.png")


def plot_class_comparison() -> None:
    compact = pd.read_csv(COMPACT_DIR / "classification_report_loio.csv", index_col=0).loc[[str(i) for i in range(1, 12)]]
    no_fft = pd.read_csv(OUT_DIR / "classification_report_loio.csv", index_col=0).loc[[str(i) for i in range(1, 12)]]
    labels = np.arange(1, 12)
    x = np.arange(len(labels))
    width = 0.34

    fig, ax = plt.subplots(figsize=(9.4, 4.8))
    ax.bar(x - width / 2, compact["f1-score"], width=width, color=COLORS["gray"], label="Compact 15")
    ax.bar(x + width / 2, no_fft["f1-score"], width=width, color=COLORS["teal"], label="No-FFT all EDA")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("Class label")
    ax.set_ylabel("F1")
    ax.set_title("Class F1: Compact vs No-FFT All EDA")
    ax.legend(frameon=False, loc="lower left")
    savefig("fig04_class_f1_compact_vs_no_fft.png")


def plot_confusion_matrix() -> None:
    cm = pd.read_csv(OUT_DIR / "confusion_matrix_loio.csv", index_col=0)
    values = cm.to_numpy(dtype=float)
    row_sum = values.sum(axis=1, keepdims=True)
    norm = np.divide(values, row_sum, out=np.zeros_like(values), where=row_sum != 0)

    fig, ax = plt.subplots(figsize=(7.2, 6.4))
    im = ax.imshow(norm, cmap="YlGnBu", vmin=0, vmax=1)
    labels = list(range(1, 12))
    ax.set_xticks(np.arange(len(labels)))
    ax.set_yticks(np.arange(len(labels)))
    ax.set_xticklabels(labels)
    ax.set_yticklabels(labels)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_title("No-FFT LOIO Confusion Matrix (Row-Normalized)")
    for i in range(norm.shape[0]):
        for j in range(norm.shape[1]):
            val = norm[i, j]
            if val >= 0.12 or i == j:
                ax.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=7, color="black" if val < 0.62 else "white")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Recall share")
    savefig("fig05_no_fft_confusion_matrix.png")


def main() -> None:
    FIG_DIR.mkdir(exist_ok=True)
    importance = plot_top_importance()
    plot_group_importance(importance)
    plot_loio_comparison()
    plot_class_comparison()
    plot_confusion_matrix()
    print(f"Saved visualizations to {FIG_DIR}")
    print(importance[["feature", "group", "perm_macro_f1_drop_mean", "rf_gini_importance"]].head(15).to_string(index=False))


if __name__ == "__main__":
    main()

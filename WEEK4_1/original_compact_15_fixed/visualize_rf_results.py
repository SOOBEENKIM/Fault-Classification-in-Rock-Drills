from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


OUT_DIR = Path(__file__).resolve().parent
FIG_DIR = OUT_DIR / "figures"
DATA_PATH = OUT_DIR / "df" / "full_original_compact_15_fixed_labeled.csv"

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
    "light": "#E5E7EB",
}

FEATURE_LABELS = {
    "cycle_len_ms": "cycle length",
    "pdrop_pin": "p_drop",
    "xcorr_peak": "xcorr peak",
    "aligned_mse": "aligned MSE",
    "dtw_dist": "DTW dist",
    "mean_pin": "mean pin",
    "mean_po": "mean po",
    "std_pin": "std pin",
    "std_pdmp": "std pdmp",
    "crest_pin": "crest pin",
    "crest_po": "crest po",
    "peak_val_pin": "peak pin",
    "fft_13_pin": "FFT13 pin",
    "fft_47_pin": "FFT47 pin",
    "spec_entropy_pin": "spectral entropy",
}


def savefig(name: str) -> None:
    plt.tight_layout()
    plt.savefig(FIG_DIR / name, bbox_inches="tight")
    plt.close()


def plot_importance() -> pd.DataFrame:
    gini = pd.read_csv(OUT_DIR / "rf_gini_importance.csv")
    perm = pd.read_csv(OUT_DIR / "permutation_importance_summary.csv")
    merged = gini.merge(perm, on="feature", how="left")
    merged = merged.sort_values("perm_macro_f1_drop_mean", ascending=True)
    labels = [FEATURE_LABELS.get(f, f) for f in merged["feature"]]

    fig, ax = plt.subplots(figsize=(9.5, 6.6))
    y = np.arange(len(merged))
    height = 0.38
    ax.barh(
        y - height / 2,
        merged["rf_gini_importance"],
        height=height,
        color=COLORS["blue"],
        label="RF Gini importance",
    )
    ax.barh(
        y + height / 2,
        merged["perm_macro_f1_drop_mean"],
        xerr=merged["perm_macro_f1_drop_std"].fillna(0),
        height=height,
        color=COLORS["gold"],
        label="Permutation macro-F1 drop",
        error_kw={"elinewidth": 0.8, "capsize": 2, "alpha": 0.8},
    )
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.set_xlabel("Importance / macro-F1 drop")
    ax.set_title("RF Feature Importance: Model Usage vs Hold-Out Impact")
    ax.legend(frameon=False, loc="lower right")
    savefig("fig01_rf_feature_importance.png")
    return merged.sort_values("perm_macro_f1_drop_mean", ascending=False)


def plot_importance_scatter(importance: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 5.6))
    ax.scatter(
        importance["rf_gini_importance"],
        importance["perm_macro_f1_drop_mean"],
        s=64,
        color=COLORS["teal"],
        alpha=0.86,
        edgecolor="white",
        linewidth=0.8,
    )
    for row in importance.itertuples(index=False):
        label = FEATURE_LABELS.get(row.feature, row.feature)
        ax.annotate(label, (row.rf_gini_importance, row.perm_macro_f1_drop_mean), fontsize=8, xytext=(4, 4), textcoords="offset points")
    ax.set_xlabel("RF Gini importance")
    ax.set_ylabel("Permutation macro-F1 drop")
    ax.set_title("Feature Importance Agreement")
    savefig("fig02_importance_agreement.png")


def plot_loio() -> None:
    loio = pd.read_csv(OUT_DIR / "loio_metrics.csv")
    x = np.arange(len(loio))
    width = 0.28

    fig, ax = plt.subplots(figsize=(8.4, 4.8))
    ax.bar(x - width, loio["accuracy"], width=width, color=COLORS["blue"], label="Accuracy")
    ax.bar(x, loio["macro_f1"], width=width, color=COLORS["teal"], label="Macro F1")
    ax.bar(x + width, loio["weighted_f1"], width=width, color=COLORS["green"], label="Weighted F1")
    ax.axhline(loio["macro_f1"].mean(), color=COLORS["red"], linestyle="--", linewidth=1.3, label=f"Mean macro F1 = {loio['macro_f1'].mean():.3f}")
    ax.set_xticks(x)
    ax.set_xticklabels([f"Ind {i}" for i in loio["heldout_individual"]])
    ax.set_ylim(0, 1.04)
    ax.set_ylabel("Score")
    ax.set_title("Leave-One-Individual-Out Performance")
    ax.legend(frameon=False, ncols=2, loc="lower left")
    savefig("fig03_loio_performance.png")


def plot_class_report() -> None:
    report = pd.read_csv(OUT_DIR / "classification_report_loio.csv", index_col=0)
    class_report = report.loc[[str(i) for i in range(1, 12)]].copy()
    class_report.index = class_report.index.astype(int)

    fig, ax = plt.subplots(figsize=(9.2, 4.8))
    x = np.arange(len(class_report))
    width = 0.26
    ax.bar(x - width, class_report["precision"], width=width, color=COLORS["blue"], label="Precision")
    ax.bar(x, class_report["recall"], width=width, color=COLORS["teal"], label="Recall")
    ax.bar(x + width, class_report["f1-score"], width=width, color=COLORS["gold"], label="F1")
    ax.set_xticks(x)
    ax.set_xticklabels(class_report.index)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("Class label")
    ax.set_ylabel("Score")
    ax.set_title("Class-Level LOIO Classification Report")
    ax.legend(frameon=False, ncols=3, loc="lower left")
    savefig("fig04_class_level_scores.png")


def plot_confusion_matrix() -> None:
    cm = pd.read_csv(OUT_DIR / "confusion_matrix_loio.csv", index_col=0)
    cm_values = cm.to_numpy(dtype=float)
    row_sum = cm_values.sum(axis=1, keepdims=True)
    cm_norm = np.divide(cm_values, row_sum, out=np.zeros_like(cm_values), where=row_sum != 0)

    fig, ax = plt.subplots(figsize=(7.2, 6.4))
    im = ax.imshow(cm_norm, cmap="YlGnBu", vmin=0, vmax=1)
    labels = list(range(1, 12))
    ax.set_xticks(np.arange(len(labels)))
    ax.set_yticks(np.arange(len(labels)))
    ax.set_xticklabels(labels)
    ax.set_yticklabels(labels)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_title("LOIO Confusion Matrix (Row-Normalized)")
    for i in range(cm_norm.shape[0]):
        for j in range(cm_norm.shape[1]):
            val = cm_norm[i, j]
            if val >= 0.12 or i == j:
                ax.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=7, color="black" if val < 0.62 else "white")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Recall share")
    savefig("fig05_confusion_matrix.png")


def plot_top_feature_distributions(top_features: list[str]) -> None:
    usecols = ["label", *top_features]
    df = pd.read_csv(DATA_PATH, usecols=usecols).replace([np.inf, -np.inf], np.nan).dropna()
    labels = sorted(df["label"].unique())

    fig, axes = plt.subplots(2, 3, figsize=(13.2, 7.2), sharex=True)
    axes = axes.ravel()
    for ax, feature in zip(axes, top_features):
        data = [df.loc[df["label"] == label, feature].to_numpy() for label in labels]
        ax.boxplot(
            data,
            tick_labels=labels,
            showfliers=False,
            patch_artist=True,
            medianprops={"color": "#111827", "linewidth": 1.2},
            boxprops={"facecolor": "#D7E3EF", "edgecolor": "#456B8A", "linewidth": 0.8},
            whiskerprops={"color": "#456B8A", "linewidth": 0.8},
            capprops={"color": "#456B8A", "linewidth": 0.8},
        )
        ax.set_title(FEATURE_LABELS.get(feature, feature))
        ax.set_xlabel("Class")
    axes[-1].axis("off")
    fig.suptitle("Top Feature Distributions by Class", y=1.02, fontsize=14)
    savefig("fig06_top_feature_distributions.png")


def write_index(importance: pd.DataFrame) -> None:
    top5 = importance.head(5)
    lines = [
        "# Week 4 RF Visualization Index",
        "",
        "이 폴더의 그림은 `train_rf_classifier.py`가 만든 RF 결과 CSV를 바탕으로 생성했다.",
        "",
        "## Figures",
        "",
        "- `fig01_rf_feature_importance.png`: RF Gini importance와 permutation macro-F1 drop 비교",
        "- `fig02_importance_agreement.png`: 두 중요도 지표의 일치/불일치 확인",
        "- `fig03_loio_performance.png`: individual hold-out별 accuracy, macro F1, weighted F1",
        "- `fig04_class_level_scores.png`: class별 precision, recall, F1",
        "- `fig05_confusion_matrix.png`: row-normalized LOIO confusion matrix",
        "- `fig06_top_feature_distributions.png`: permutation importance 상위 feature의 class별 분포",
        "",
        "## Top Features By Permutation Importance",
        "",
        "| Rank | Feature | Permutation macro-F1 drop | RF Gini |",
        "|---:|---|---:|---:|",
    ]
    for rank, row in enumerate(top5.itertuples(index=False), start=1):
        lines.append(f"| {rank} | `{row.feature}` | {row.perm_macro_f1_drop_mean:.4f} | {row.rf_gini_importance:.4f} |")
    lines.extend(
        [
            "",
            "## Reading Notes",
            "",
            "- Permutation importance는 hold-out individual에서 feature를 섞었을 때 macro F1이 얼마나 떨어지는지를 본다.",
            "- RF Gini importance는 최종 RF가 split에 feature를 얼마나 많이/유용하게 썼는지를 본다.",
            "- 두 지표가 함께 높으면 현재 feature set에서 안정적으로 중요한 feature로 볼 수 있다.",
        ]
    )
    (OUT_DIR / "visualization_index.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    FIG_DIR.mkdir(exist_ok=True)
    importance = plot_importance()
    plot_importance_scatter(importance)
    plot_loio()
    plot_class_report()
    plot_confusion_matrix()
    plot_top_feature_distributions(importance.head(5)["feature"].tolist())
    write_index(importance)
    print(f"Saved visualizations to {FIG_DIR}")
    print(importance[["feature", "perm_macro_f1_drop_mean", "rf_gini_importance"]].head(10).to_string(index=False))


if __name__ == "__main__":
    main()

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


OUT_DIR = Path(__file__).resolve().parent
FIG_DIR = OUT_DIR / "figures_extra"

COLORS = {
    "blue": "#2F5D8C",
    "teal": "#2C7A7B",
    "green": "#5C8A4A",
    "gold": "#B8872B",
    "red": "#B95F5A",
    "gray": "#6B7280",
    "light": "#E5E7EB",
}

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


def savefig(name: str) -> None:
    plt.tight_layout()
    plt.savefig(FIG_DIR / name, bbox_inches="tight")
    plt.close()


def plot_permutation_by_individual() -> None:
    perm = pd.read_csv(OUT_DIR / "permutation_importance_by_fold.csv")
    summary = pd.read_csv(OUT_DIR / "permutation_importance_summary.csv")
    top_features = summary.head(10)["feature"].tolist()
    pivot = (
        perm[perm["feature"].isin(top_features)]
        .pivot(index="feature", columns="heldout_individual", values="perm_macro_f1_drop_mean")
        .loc[top_features]
    )

    fig, ax = plt.subplots(figsize=(7.8, 5.8))
    im = ax.imshow(pivot.to_numpy(), cmap="YlOrRd", aspect="auto")
    ax.set_xticks(np.arange(len(pivot.columns)))
    ax.set_xticklabels([f"Ind {i}" for i in pivot.columns])
    ax.set_yticks(np.arange(len(pivot.index)))
    ax.set_yticklabels(pivot.index)
    ax.set_title("Permutation Importance by Held-Out Individual")
    ax.set_xlabel("Held-out individual")
    ax.set_ylabel("Feature")
    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):
            ax.text(j, i, f"{pivot.iloc[i, j]:.3f}", ha="center", va="center", fontsize=7)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Macro-F1 drop")
    savefig("extra_fig01_permutation_by_individual.png")


def plot_feature_stability() -> None:
    perm = pd.read_csv(OUT_DIR / "permutation_importance_by_fold.csv")
    agg = (
        perm.groupby("feature", as_index=False)
        .agg(
            mean_drop=("perm_macro_f1_drop_mean", "mean"),
            std_drop=("perm_macro_f1_drop_mean", "std"),
        )
        .sort_values("mean_drop", ascending=False)
        .head(12)
    )

    fig, ax = plt.subplots(figsize=(8.4, 5.4))
    ax.errorbar(
        agg["mean_drop"],
        np.arange(len(agg)),
        xerr=agg["std_drop"].fillna(0),
        fmt="o",
        color=COLORS["blue"],
        ecolor=COLORS["gray"],
        capsize=3,
    )
    ax.set_yticks(np.arange(len(agg)))
    ax.set_yticklabels(agg["feature"])
    ax.invert_yaxis()
    ax.axvline(0, color="#111827", linewidth=0.8)
    ax.set_xlabel("Permutation macro-F1 drop mean +/- fold std")
    ax.set_title("Feature Importance Stability Across LOIO Folds")
    savefig("extra_fig02_feature_stability.png")


def plot_class_f1_sorted() -> None:
    report = pd.read_csv(OUT_DIR / "classification_report_loio.csv", index_col=0)
    class_report = report.loc[[str(i) for i in range(1, 12)]].copy()
    class_report.index = class_report.index.astype(int)
    class_report = class_report.sort_values("f1-score")

    colors = [
        COLORS["red"] if score < 0.70 else COLORS["gold"] if score < 0.85 else COLORS["teal"]
        for score in class_report["f1-score"]
    ]
    fig, ax = plt.subplots(figsize=(8.6, 5.2))
    ax.barh([f"C{i}" for i in class_report.index], class_report["f1-score"], color=colors)
    ax.axvline(class_report["f1-score"].mean(), color="#111827", linestyle="--", linewidth=1.2, label=f"Mean F1 = {class_report['f1-score'].mean():.3f}")
    ax.set_xlim(0, 1.05)
    ax.set_xlabel("F1 score")
    ax.set_title("Class F1 Ranking: Weak Classes First")
    ax.legend(frameon=False, loc="lower right")
    savefig("extra_fig03_class_f1_sorted.png")


def plot_top_confusions() -> None:
    cm = pd.read_csv(OUT_DIR / "confusion_matrix_loio.csv", index_col=0)
    records = []
    for true_idx, row in enumerate(cm.index, start=1):
        for pred_idx, col in enumerate(cm.columns, start=1):
            if true_idx == pred_idx:
                continue
            records.append(
                {
                    "pair": f"C{true_idx} -> C{pred_idx}",
                    "true": true_idx,
                    "pred": pred_idx,
                    "count": int(cm.loc[row, col]),
                }
            )
    top = pd.DataFrame(records).sort_values("count", ascending=False).head(12)

    fig, ax = plt.subplots(figsize=(8.8, 5.4))
    ax.barh(top["pair"][::-1], top["count"][::-1], color=COLORS["red"])
    ax.set_xlabel("Misclassified cycles")
    ax.set_title("Top Confusion Pairs")
    savefig("extra_fig04_top_confusion_pairs.png")


def plot_precision_recall_gap() -> None:
    report = pd.read_csv(OUT_DIR / "classification_report_loio.csv", index_col=0)
    class_report = report.loc[[str(i) for i in range(1, 12)]].copy()
    class_report.index = class_report.index.astype(int)
    class_report["recall_minus_precision"] = class_report["recall"] - class_report["precision"]
    class_report = class_report.sort_values("recall_minus_precision")

    fig, ax = plt.subplots(figsize=(8.6, 5.2))
    values = class_report["recall_minus_precision"]
    colors = [COLORS["blue"] if value < 0 else COLORS["green"] for value in values]
    ax.barh([f"C{i}" for i in class_report.index], values, color=colors)
    ax.axvline(0, color="#111827", linewidth=1)
    ax.set_xlabel("Recall - precision")
    ax.set_title("Precision/Recall Imbalance by Class")
    savefig("extra_fig05_precision_recall_gap.png")


def write_index() -> None:
    lines = [
        "# Extra Visualization Index",
        "",
        "방금 실행한 기존 compact 15개 고정 RF 모델 결과를 다른 관점에서 보여주는 figure다.",
        "",
        "- `extra_fig01_permutation_by_individual.png`: held-out individual별 top feature permutation importance heatmap",
        "- `extra_fig02_feature_stability.png`: LOIO fold 간 feature importance 안정성",
        "- `extra_fig03_class_f1_sorted.png`: 약한 class가 먼저 보이도록 정렬한 class F1",
        "- `extra_fig04_top_confusion_pairs.png`: 가장 많이 발생한 오분류 pair",
        "- `extra_fig05_precision_recall_gap.png`: class별 precision/recall 불균형",
        "",
        "기존 기본 figure가 전체 성능과 importance를 보여준다면, 이 extra figure들은 어떤 individual, feature, class가 약한지 설명하는 데 더 적합하다.",
    ]
    (FIG_DIR / "extra_visualization_index.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    FIG_DIR.mkdir(exist_ok=True)
    plot_permutation_by_individual()
    plot_feature_stability()
    plot_class_f1_sorted()
    plot_top_confusions()
    plot_precision_recall_gap()
    write_index()
    print(f"Saved extra figures to {FIG_DIR}")


if __name__ == "__main__":
    main()

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import confusion_matrix


ROOT = Path(__file__).resolve().parents[1]
RUN_DIR = ROOT / "WEEK5_ROCKET" / "multirocket500_raw_residual_loio"
DATASET_PATH = ROOT / "WEEK5_DNN" / "inception_residual_loio" / "dataset_raw_residual_len256.npz"
OUT_DIR = RUN_DIR / "figures_embedding"
TEST_OUT_DIR = RUN_DIR / "figures_test_by_individual"
INDIVIDUALS = [1, 2, 4, 5, 6]
N_CLASSES = 11


def standardize_with_fold_stats(x: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    return ((x - mean.reshape(1, -1, 1)) / std.reshape(1, -1, 1)).astype(np.float32)


def collect_oof_embeddings() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    data = np.load(DATASET_PATH)
    x = data["x"].astype(np.float32)
    y = data["y"].astype(np.int64)
    groups = data["groups"].astype(np.int64)

    all_features = []
    all_true = []
    all_pred = []
    all_groups = []

    for heldout in INDIVIDUALS:
        fold = joblib.load(RUN_DIR / f"fold_ind{heldout}" / "model.joblib")
        idx = np.where(groups == heldout)[0]
        x_fold = standardize_with_fold_stats(x[idx], fold["channel_mean"], fold["channel_std"])
        features = fold["transformer"].transform(x_fold)
        pred = fold["classifier"].predict(features)

        all_features.append(features.astype(np.float32))
        all_true.append(y[idx])
        all_pred.append(pred.astype(np.int64))
        all_groups.append(groups[idx])

    return (
        np.concatenate(all_features, axis=0),
        np.concatenate(all_true, axis=0),
        np.concatenate(all_pred, axis=0),
        np.concatenate(all_groups, axis=0),
    )


def stratified_sample(y: np.ndarray, max_per_class: int = 320, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    indices = []
    for label in sorted(np.unique(y)):
        cls_idx = np.where(y == label)[0]
        if len(cls_idx) > max_per_class:
            cls_idx = rng.choice(cls_idx, size=max_per_class, replace=False)
        indices.extend(cls_idx.tolist())
    return np.asarray(sorted(indices), dtype=np.int64)


def plot_tsne(features: np.ndarray, y: np.ndarray, groups: np.ndarray) -> None:
    sample_idx = stratified_sample(y, max_per_class=320)
    x_sample = features[sample_idx]
    y_sample = y[sample_idx]
    group_sample = groups[sample_idx]

    x_pca = PCA(n_components=50, random_state=42).fit_transform(x_sample)
    emb = TSNE(
        n_components=2,
        perplexity=40,
        init="pca",
        learning_rate="auto",
        random_state=42,
    ).fit_transform(x_pca)

    df = pd.DataFrame(
        {
            "tsne_1": emb[:, 0],
            "tsne_2": emb[:, 1],
            "label": y_sample + 1,
            "individual": group_sample,
        }
    )
    df.to_csv(OUT_DIR / "multirocket_oof_tsne_points.csv", index=False)

    cmap = plt.get_cmap("tab20", N_CLASSES)
    markers = {1: "o", 2: "s", 4: "^", 5: "D", 6: "X"}
    fig, ax = plt.subplots(figsize=(10.5, 8.2))
    for individual, marker in markers.items():
        part = df[df["individual"] == individual]
        sc = ax.scatter(
            part["tsne_1"],
            part["tsne_2"],
            c=part["label"],
            cmap=cmap,
            vmin=1,
            vmax=N_CLASSES,
            marker=marker,
            s=24,
            alpha=0.78,
            linewidths=0.2,
            edgecolors="white",
            label=f"Ind {individual}",
        )
    cbar = fig.colorbar(sc, ax=ax, ticks=np.arange(1, N_CLASSES + 1))
    cbar.set_label("Class")
    ax.set_title("MultiRocket Raw+Residual Out-of-Fold Embedding t-SNE")
    ax.set_xlabel("t-SNE 1")
    ax.set_ylabel("t-SNE 2")
    ax.legend(frameon=True, loc="best", title="Held-out individual")
    ax.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "fig01_multirocket_oof_tsne.png", dpi=220, bbox_inches="tight")
    plt.close()


def plot_confusion(y_true: np.ndarray, y_pred: np.ndarray) -> None:
    cm = confusion_matrix(y_true, y_pred, labels=list(range(N_CLASSES)))
    pd.DataFrame(
        cm,
        index=[f"C{i}" for i in range(1, N_CLASSES + 1)],
        columns=[f"C{i}" for i in range(1, N_CLASSES + 1)],
    ).to_csv(OUT_DIR / "multirocket_oof_confusion_matrix_counts.csv")

    fig, ax = plt.subplots(figsize=(9, 7.5))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_title("MultiRocket LOIO Out-of-Fold Confusion Matrix")
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    labels = [f"C{i}" for i in range(1, N_CLASSES + 1)]
    ax.set_xticks(np.arange(N_CLASSES))
    ax.set_yticks(np.arange(N_CLASSES))
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_yticklabels(labels)
    threshold = cm.max() * 0.45
    for i in range(N_CLASSES):
        for j in range(N_CLASSES):
            if cm[i, j] > 0:
                ax.text(
                    j,
                    i,
                    str(cm[i, j]),
                    ha="center",
                    va="center",
                    color="white" if cm[i, j] > threshold else "black",
                    fontsize=8,
                )
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "fig02_multirocket_oof_confusion_matrix.png", dpi=220, bbox_inches="tight")
    plt.close()


def plot_test_confusion_for_individual(heldout: int, y_true: np.ndarray, y_pred: np.ndarray) -> None:
    cm = confusion_matrix(y_true, y_pred, labels=list(range(N_CLASSES)))
    pd.DataFrame(
        cm,
        index=[f"C{i}" for i in range(1, N_CLASSES + 1)],
        columns=[f"C{i}" for i in range(1, N_CLASSES + 1)],
    ).to_csv(TEST_OUT_DIR / f"ind{heldout}_test_confusion_matrix_counts.csv")

    fig, ax = plt.subplots(figsize=(9, 7.5))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_title(f"MultiRocket Held-out Individual {heldout} Test Confusion Matrix")
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    labels = [f"C{i}" for i in range(1, N_CLASSES + 1)]
    ax.set_xticks(np.arange(N_CLASSES))
    ax.set_yticks(np.arange(N_CLASSES))
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_yticklabels(labels)
    threshold = cm.max() * 0.45
    for i in range(N_CLASSES):
        for j in range(N_CLASSES):
            if cm[i, j] > 0:
                ax.text(
                    j,
                    i,
                    str(cm[i, j]),
                    ha="center",
                    va="center",
                    color="white" if cm[i, j] > threshold else "black",
                    fontsize=8,
                )
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    plt.tight_layout()
    plt.savefig(TEST_OUT_DIR / f"fig_ind{heldout}_test_confusion_matrix.png", dpi=220, bbox_inches="tight")
    plt.close()


def plot_train_test_tsne_for_individual(
    heldout: int,
    transformer,
    x: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
) -> None:
    rng = np.random.default_rng(100 + heldout)
    train_idx = np.where(groups != heldout)[0]
    test_idx = np.where(groups == heldout)[0]

    sampled_train = []
    sampled_test = []
    for label in sorted(np.unique(y)):
        cls_train = train_idx[y[train_idx] == label]
        cls_test = test_idx[y[test_idx] == label]
        if len(cls_train) > 180:
            cls_train = rng.choice(cls_train, size=180, replace=False)
        if len(cls_test) > 180:
            cls_test = rng.choice(cls_test, size=180, replace=False)
        sampled_train.extend(cls_train.tolist())
        sampled_test.extend(cls_test.tolist())

    sampled_train = np.asarray(sampled_train, dtype=np.int64)
    sampled_test = np.asarray(sampled_test, dtype=np.int64)
    sample_idx = np.concatenate([sampled_train, sampled_test])
    split = np.array(["train"] * len(sampled_train) + ["test"] * len(sampled_test))

    x_sample = standardize_with_fold_stats(x[sample_idx], mean, std)
    features = transformer.transform(x_sample).astype(np.float32)
    n_pca = min(50, features.shape[0] - 1, features.shape[1])
    x_pca = PCA(n_components=n_pca, random_state=42).fit_transform(features)
    emb = TSNE(
        n_components=2,
        perplexity=40,
        init="pca",
        learning_rate="auto",
        random_state=42,
    ).fit_transform(x_pca)

    df = pd.DataFrame(
        {
            "tsne_1": emb[:, 0],
            "tsne_2": emb[:, 1],
            "label": y[sample_idx] + 1,
            "split": split,
            "heldout_individual": heldout,
        }
    )
    df.to_csv(TEST_OUT_DIR / f"ind{heldout}_train_test_tsne_points.csv", index=False)

    cmap = plt.get_cmap("tab20", N_CLASSES)
    fig, ax = plt.subplots(figsize=(10.5, 8.2))
    for split_name, marker, size, alpha in [("train", "o", 22, 0.45), ("test", "X", 42, 0.86)]:
        part = df[df["split"] == split_name]
        sc = ax.scatter(
            part["tsne_1"],
            part["tsne_2"],
            c=part["label"],
            cmap=cmap,
            vmin=1,
            vmax=N_CLASSES,
            marker=marker,
            s=size,
            alpha=alpha,
            linewidths=0.25,
            edgecolors="white",
            label=split_name,
        )
    cbar = fig.colorbar(sc, ax=ax, ticks=np.arange(1, N_CLASSES + 1))
    cbar.set_label("Class")
    ax.set_title(f"MultiRocket Embedding t-SNE: Train vs Held-out Individual {heldout} Test")
    ax.set_xlabel("t-SNE 1")
    ax.set_ylabel("t-SNE 2")
    ax.legend(frameon=True, loc="best")
    ax.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(TEST_OUT_DIR / f"fig_ind{heldout}_train_test_tsne.png", dpi=220, bbox_inches="tight")
    plt.close()


def plot_individual_test_figures() -> None:
    data = np.load(DATASET_PATH)
    x = data["x"].astype(np.float32)
    y = data["y"].astype(np.int64)
    groups = data["groups"].astype(np.int64)

    TEST_OUT_DIR.mkdir(parents=True, exist_ok=True)
    for heldout in INDIVIDUALS:
        fold = joblib.load(RUN_DIR / f"fold_ind{heldout}" / "model.joblib")
        test_idx = np.where(groups == heldout)[0]
        x_test = standardize_with_fold_stats(x[test_idx], fold["channel_mean"], fold["channel_std"])
        test_features = fold["transformer"].transform(x_test)
        y_pred = fold["classifier"].predict(test_features).astype(np.int64)

        plot_test_confusion_for_individual(heldout, y[test_idx], y_pred)
        plot_train_test_tsne_for_individual(
            heldout,
            fold["transformer"],
            x,
            y,
            groups,
            fold["channel_mean"],
            fold["channel_std"],
        )


def main() -> None:
    global RUN_DIR, OUT_DIR, TEST_OUT_DIR
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, default=RUN_DIR)
    args = parser.parse_args()
    RUN_DIR = args.run_dir if args.run_dir.is_absolute() else ROOT / args.run_dir
    OUT_DIR = RUN_DIR / "figures_embedding"
    TEST_OUT_DIR = RUN_DIR / "figures_test_by_individual"

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    features, y_true, y_pred, groups = collect_oof_embeddings()
    plot_tsne(features, y_true, groups)
    plot_confusion(y_true, y_pred)
    plot_individual_test_figures()
    print("Saved embedding figures to", OUT_DIR)
    print("Saved per-individual test figures to", TEST_OUT_DIR)


if __name__ == "__main__":
    main()

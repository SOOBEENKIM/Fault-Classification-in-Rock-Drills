from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from aeon.transformations.collection.convolution_based import MiniRocket, MultiRocket
from sklearn.linear_model import RidgeClassifierCV
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parents[1]
DATASET_PATH = ROOT / "WEEK5_DNN" / "inception_residual_loio" / "dataset_raw_residual_len256.npz"
OUT_ROOT = ROOT / "WEEK5_ROCKET"
TRAINING_DIR = ROOT / "training"
SENSORS = ["pin", "pdmp", "po"]
INDIVIDUALS = [1, 2, 4, 5, 6]
N_CLASSES = 11


def read_variable_csv(path: Path) -> tuple[np.ndarray, list[np.ndarray]]:
    labels: list[int] = []
    series: list[np.ndarray] = []
    with path.open() as f:
        for row in csv.reader(f):
            labels.append(int(float(row[0])))
            series.append(np.asarray(row[1:], dtype=np.float32))
    return np.asarray(labels, dtype=np.int64), series


def resample_1d(values: np.ndarray, length: int) -> np.ndarray:
    if len(values) == length:
        return values.astype(np.float32, copy=False)
    old_x = np.linspace(0.0, 1.0, num=len(values), dtype=np.float32)
    new_x = np.linspace(0.0, 1.0, num=length, dtype=np.float32)
    return np.interp(new_x, old_x, values).astype(np.float32)


def build_raw_only_dataset(length: int, cache_path: Path) -> dict[str, np.ndarray]:
    if cache_path.exists():
        loaded = np.load(cache_path)
        return {key: loaded[key] for key in loaded.files}

    all_x: list[np.ndarray] = []
    all_y: list[np.ndarray] = []
    all_groups: list[np.ndarray] = []
    for individual in INDIVIDUALS:
        sensor_series: list[list[np.ndarray]] = []
        labels: np.ndarray | None = None
        for sensor in SENSORS:
            sensor_labels, series = read_variable_csv(TRAINING_DIR / f"data_{sensor}{individual}.csv")
            if labels is None:
                labels = sensor_labels
            if not np.array_equal(labels, sensor_labels):
                raise ValueError(f"Label mismatch in data_{sensor}{individual}.csv")
            sensor_series.append(series)

        assert labels is not None
        n_rows = len(labels)
        x = np.zeros((n_rows, len(SENSORS), length), dtype=np.float32)
        for i in range(n_rows):
            for sensor_idx in range(len(SENSORS)):
                x[i, sensor_idx] = resample_1d(sensor_series[sensor_idx][i], length)

        all_x.append(x)
        all_y.append(labels.astype(np.int64) - 1)
        all_groups.append(np.full(n_rows, individual, dtype=np.int64))

    dataset = {
        "x": np.concatenate(all_x, axis=0),
        "y": np.concatenate(all_y, axis=0),
        "groups": np.concatenate(all_groups, axis=0),
        "channel_names": np.asarray(SENSORS),
    }
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache_path, **dataset)
    return dataset


def standardize_fold(x: np.ndarray, train_idx: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mean = x[train_idx].mean(axis=(0, 2), keepdims=True)
    std = x[train_idx].std(axis=(0, 2), keepdims=True)
    std = np.where(std < 1e-6, 1.0, std)
    return ((x - mean) / std).astype(np.float32), mean.squeeze(), std.squeeze()


def make_transformer(args: argparse.Namespace):
    if args.model == "minirocket":
        return MiniRocket(
            num_kernels=args.num_kernels,
            max_dilations_per_kernel=args.max_dilations_per_kernel,
            n_jobs=args.n_jobs,
            random_state=args.seed,
        )
    if args.model == "multirocket":
        return MultiRocket(
            num_kernels=args.num_kernels,
            max_dilations_per_kernel=args.max_dilations_per_kernel,
            n_features_per_kernel=args.n_features_per_kernel,
            normalise=False,
            n_jobs=args.n_jobs,
            random_state=args.seed,
        )
    raise ValueError(f"Unknown model: {args.model}")


def run_fold(
    heldout: int,
    x: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    args: argparse.Namespace,
    out_dir: Path,
) -> tuple[dict[str, float], np.ndarray, np.ndarray]:
    train_idx = np.where(groups != heldout)[0]
    test_idx = np.where(groups == heldout)[0]
    x_std, channel_mean, channel_std = standardize_fold(x, train_idx)

    transformer = make_transformer(args)
    x_train = transformer.fit_transform(x_std[train_idx], y[train_idx])
    x_test = transformer.transform(x_std[test_idx])

    classifier = make_pipeline(
        StandardScaler(with_mean=False),
        RidgeClassifierCV(alphas=np.logspace(-3, 3, 7)),
    )
    classifier.fit(x_train, y[train_idx])
    pred = classifier.predict(x_test)
    true = y[test_idx]

    fold_dir = out_dir / f"fold_ind{heldout}"
    fold_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "transformer": transformer,
            "classifier": classifier,
            "channel_mean": channel_mean,
            "channel_std": channel_std,
            "heldout_individual": heldout,
        },
        fold_dir / "model.joblib",
    )

    metric = {
        "heldout_individual": heldout,
        "n_test": int(len(test_idx)),
        "accuracy": float(accuracy_score(true, pred)),
        "macro_f1": float(f1_score(true, pred, average="macro")),
        "weighted_f1": float(f1_score(true, pred, average="weighted")),
        "n_transformed_features": int(x_train.shape[1]),
    }
    print(
        f"heldout={heldout} transformed={x_train.shape[1]} "
        f"acc={metric['accuracy']:.4f} macro_f1={metric['macro_f1']:.4f}"
    )
    return metric, true, pred


def save_figures(out_dir: Path) -> None:
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(exist_ok=True)

    loio = pd.read_csv(out_dir / "loio_metrics.csv")
    x_pos = np.arange(len(loio))
    fig, ax = plt.subplots(figsize=(8, 4.8))
    width = 0.26
    ax.bar(x_pos - width, loio["accuracy"], width=width, label="Accuracy")
    ax.bar(x_pos, loio["macro_f1"], width=width, label="Macro F1")
    ax.bar(x_pos + width, loio["weighted_f1"], width=width, label="Weighted F1")
    ax.axhline(
        loio["macro_f1"].mean(),
        color="tab:red",
        linestyle="--",
        label=f"Mean macro F1={loio['macro_f1'].mean():.3f}",
    )
    ax.set_xticks(x_pos)
    ax.set_xticklabels([f"Ind {i}" for i in loio["heldout_individual"]])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title("ROCKET LOIO Performance")
    ax.legend(frameon=False)
    plt.tight_layout()
    plt.savefig(fig_dir / "fig01_loio_performance.png", dpi=220, bbox_inches="tight")
    plt.close()

    report = pd.read_csv(out_dir / "classification_report_loio.csv", index_col=0)
    cls = report.loc[[str(i) for i in range(1, N_CLASSES + 1)]].copy()
    cls.index = cls.index.astype(int)
    cls = cls.sort_values("f1-score")
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.barh([f"C{i}" for i in cls.index], cls["f1-score"], color="tab:blue")
    ax.set_xlim(0, 1.05)
    ax.set_xlabel("F1")
    ax.set_title("ROCKET Class F1 Ranking")
    plt.tight_layout()
    plt.savefig(fig_dir / "fig02_class_f1_sorted.png", dpi=220, bbox_inches="tight")
    plt.close()

    cm = pd.read_csv(out_dir / "confusion_matrix_loio.csv", index_col=0)
    values = cm.to_numpy(dtype=float)
    row_sum = values.sum(axis=1, keepdims=True)
    norm = np.divide(values, row_sum, out=np.zeros_like(values), where=row_sum != 0)
    fig, ax = plt.subplots(figsize=(7, 6.2))
    im = ax.imshow(norm, cmap="YlGnBu", vmin=0, vmax=1)
    labels = np.arange(1, N_CLASSES + 1)
    ax.set_xticks(np.arange(N_CLASSES))
    ax.set_yticks(np.arange(N_CLASSES))
    ax.set_xticklabels(labels)
    ax.set_yticklabels(labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("ROCKET Row-normalized Confusion Matrix")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    plt.tight_layout()
    plt.savefig(fig_dir / "fig03_confusion_matrix.png", dpi=220, bbox_inches="tight")
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["minirocket", "multirocket"], default="minirocket")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--num-kernels", type=int, default=5000)
    parser.add_argument("--max-dilations-per-kernel", type=int, default=32)
    parser.add_argument("--n-features-per-kernel", type=int, default=4)
    parser.add_argument("--n-jobs", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--input-mode", choices=["raw_residual", "raw_only"], default="raw_residual")
    parser.add_argument("--length", type=int, default=256)
    args = parser.parse_args()

    out_dir = args.out or OUT_ROOT / f"{args.model}_raw_residual_loio"
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.input_mode == "raw_only":
        dataset = build_raw_only_dataset(args.length, out_dir / f"dataset_raw_only_len{args.length}.npz")
    else:
        loaded = np.load(DATASET_PATH)
        dataset = {key: loaded[key] for key in loaded.files}
    x = dataset["x"].astype(np.float32)
    y = dataset["y"].astype(np.int64)
    groups = dataset["groups"].astype(np.int64)

    metrics = []
    all_true = []
    all_pred = []
    for heldout in INDIVIDUALS:
        metric, true, pred = run_fold(heldout, x, y, groups, args, out_dir)
        metrics.append(metric)
        all_true.append(true)
        all_pred.append(pred)

    y_true = np.concatenate(all_true)
    y_pred = np.concatenate(all_pred)
    labels = list(range(N_CLASSES))
    loio_df = pd.DataFrame(metrics)
    report_df = pd.DataFrame(
        classification_report(
            y_true,
            y_pred,
            labels=labels,
            target_names=[str(label + 1) for label in labels],
            output_dict=True,
            zero_division=0,
        )
    ).transpose()
    cm_df = pd.DataFrame(
        confusion_matrix(y_true, y_pred, labels=labels),
        index=[f"true_{label + 1}" for label in labels],
        columns=[f"pred_{label + 1}" for label in labels],
    )

    loio_df.to_csv(out_dir / "loio_metrics.csv", index=False)
    report_df.to_csv(out_dir / "classification_report_loio.csv")
    cm_df.to_csv(out_dir / "confusion_matrix_loio.csv")

    metadata = {
        "model": args.model,
        "input": args.input_mode,
        "dataset_path": str(DATASET_PATH),
        "channels": dataset["channel_names"].tolist(),
        "n_samples": int(len(y)),
        "x_shape": list(map(int, x.shape)),
        "individuals": INDIVIDUALS,
        "num_kernels": args.num_kernels,
        "max_dilations_per_kernel": args.max_dilations_per_kernel,
        "n_features_per_kernel": args.n_features_per_kernel if args.model == "multirocket" else None,
        "mean_accuracy_loio": float(loio_df["accuracy"].mean()),
        "mean_macro_f1_loio": float(loio_df["macro_f1"].mean()),
        "mean_weighted_f1_loio": float(loio_df["weighted_f1"].mean()),
        "aeon_version": __import__("aeon").__version__,
        "sklearn_version": __import__("sklearn").__version__,
    }
    (out_dir / "model_metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    save_figures(out_dir)

    print(loio_df.to_string(index=False))
    print("Mean accuracy:", round(loio_df["accuracy"].mean(), 4))
    print("Mean macro F1:", round(loio_df["macro_f1"].mean(), 4))


if __name__ == "__main__":
    main()

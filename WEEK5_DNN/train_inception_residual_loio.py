from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedShuffleSplit
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "WEEK5_DNN" / "inception_residual_loio"
TRAINING_DIR = ROOT / "training"
SENSORS = ["pin", "pdmp", "po"]
INDIVIDUALS = [1, 2, 4, 5, 6]
N_CLASSES = 11


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True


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


def build_dataset(length: int, cache_path: Path) -> dict[str, np.ndarray]:
    if cache_path.exists():
        loaded = np.load(cache_path)
        return {key: loaded[key] for key in loaded.files}

    all_x: list[np.ndarray] = []
    all_y: list[np.ndarray] = []
    all_groups: list[np.ndarray] = []

    for individual in INDIVIDUALS:
        sensor_raw: list[list[np.ndarray]] = []
        sensor_ref: list[list[np.ndarray]] = []
        labels: np.ndarray | None = None

        for sensor in SENSORS:
            raw_labels, raw_series = read_variable_csv(TRAINING_DIR / f"data_{sensor}{individual}.csv")
            _, ref_series = read_variable_csv(TRAINING_DIR / f"ref_{sensor}{individual}.csv")
            if labels is None:
                labels = raw_labels
            if not np.array_equal(labels, raw_labels):
                raise ValueError(f"Label mismatch in data_{sensor}{individual}.csv")
            sensor_raw.append(raw_series)
            ref_template = np.stack([resample_1d(row, length) for row in ref_series]).mean(axis=0)
            sensor_ref.append([ref_template] * len(raw_series))

        assert labels is not None
        n_rows = len(labels)
        x = np.zeros((n_rows, 6, length), dtype=np.float32)
        for i in range(n_rows):
            for sensor_idx in range(len(SENSORS)):
                raw = resample_1d(sensor_raw[sensor_idx][i], length)
                ref = resample_1d(sensor_ref[sensor_idx][i], length)
                x[i, sensor_idx] = raw
                x[i, sensor_idx + len(SENSORS)] = raw - ref

        all_x.append(x)
        all_y.append(labels.astype(np.int64) - 1)
        all_groups.append(np.full(n_rows, individual, dtype=np.int64))

    dataset = {
        "x": np.concatenate(all_x, axis=0),
        "y": np.concatenate(all_y, axis=0),
        "groups": np.concatenate(all_groups, axis=0),
        "channel_names": np.asarray(["pin", "pdmp", "po", "pin_res", "pdmp_res", "po_res"]),
    }
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache_path, **dataset)
    return dataset


class InceptionBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernels: tuple[int, int, int] = (9, 19, 39)):
        super().__init__()
        branch_channels = out_channels // 4
        self.branches = nn.ModuleList(
            [
                nn.Conv1d(in_channels, branch_channels, kernel_size=k, padding=k // 2, bias=False)
                for k in kernels
            ]
        )
        self.pool_branch = nn.Sequential(
            nn.MaxPool1d(kernel_size=3, stride=1, padding=1),
            nn.Conv1d(in_channels, branch_channels, kernel_size=1, bias=False),
        )
        self.bn = nn.BatchNorm1d(branch_channels * 4)
        self.act = nn.ReLU(inplace=True)
        self.shortcut = (
            nn.Identity()
            if in_channels == branch_channels * 4
            else nn.Conv1d(in_channels, branch_channels * 4, kernel_size=1, bias=False)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.cat([branch(x) for branch in self.branches] + [self.pool_branch(x)], dim=1)
        out = self.bn(out)
        return self.act(out + self.shortcut(x))


class InceptionLite(nn.Module):
    def __init__(self, in_channels: int, n_classes: int, width: int = 64, dropout: float = 0.20):
        super().__init__()
        self.net = nn.Sequential(
            InceptionBlock(in_channels, width),
            InceptionBlock(width, width),
            InceptionBlock(width, width),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(width, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def standardize_fold(x: np.ndarray, train_idx: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mean = x[train_idx].mean(axis=(0, 2), keepdims=True)
    std = x[train_idx].std(axis=(0, 2), keepdims=True)
    std = np.where(std < 1e-6, 1.0, std)
    return ((x - mean) / std).astype(np.float32), mean.squeeze(), std.squeeze()


def make_loader(x: np.ndarray, y: np.ndarray, batch_size: int, shuffle: bool) -> DataLoader:
    dataset = TensorDataset(torch.from_numpy(x), torch.from_numpy(y.astype(np.int64)))
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=2, pin_memory=True)


def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[np.ndarray, np.ndarray, float]:
    model.eval()
    preds: list[np.ndarray] = []
    labels: list[np.ndarray] = []
    losses: list[float] = []
    criterion = nn.CrossEntropyLoss()
    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            logits = model(xb)
            loss = criterion(logits, yb)
            losses.append(float(loss.item()))
            preds.append(logits.argmax(dim=1).cpu().numpy())
            labels.append(yb.cpu().numpy())
    return np.concatenate(labels), np.concatenate(preds), float(np.mean(losses))


def train_one_fold(
    fold_id: int,
    heldout: int,
    x: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    args: argparse.Namespace,
    out_dir: Path,
    device: torch.device,
) -> tuple[dict[str, float], pd.DataFrame, np.ndarray, np.ndarray]:
    test_idx = np.where(groups == heldout)[0]
    train_pool_idx = np.where(groups != heldout)[0]

    splitter = StratifiedShuffleSplit(n_splits=1, test_size=args.val_size, random_state=args.seed + heldout)
    train_rel, val_rel = next(splitter.split(np.zeros(len(train_pool_idx)), y[train_pool_idx]))
    train_idx = train_pool_idx[train_rel]
    val_idx = train_pool_idx[val_rel]

    x_std, mean, std = standardize_fold(x, train_idx)
    train_loader = make_loader(x_std[train_idx], y[train_idx], args.batch_size, shuffle=True)
    val_loader = make_loader(x_std[val_idx], y[val_idx], args.batch_size, shuffle=False)
    test_loader = make_loader(x_std[test_idx], y[test_idx], args.batch_size, shuffle=False)

    model = InceptionLite(in_channels=x.shape[1], n_classes=N_CLASSES, width=args.width, dropout=args.dropout).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", patience=2, factor=0.5)
    criterion = nn.CrossEntropyLoss()

    best_state = None
    best_val_f1 = -np.inf
    best_epoch = 0
    patience_count = 0
    history_rows = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        train_losses = []
        for xb, yb in train_loader:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
            train_losses.append(float(loss.item()))

        val_true, val_pred, val_loss = evaluate(model, val_loader, device)
        val_f1 = f1_score(val_true, val_pred, average="macro")
        val_acc = accuracy_score(val_true, val_pred)
        scheduler.step(val_f1)
        history_rows.append(
            {
                "heldout_individual": heldout,
                "epoch": epoch,
                "train_loss": float(np.mean(train_losses)),
                "val_loss": val_loss,
                "val_accuracy": val_acc,
                "val_macro_f1": val_f1,
            }
        )

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_epoch = epoch
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            patience_count = 0
        else:
            patience_count += 1
        if patience_count >= args.patience:
            break

    assert best_state is not None
    model.load_state_dict(best_state)
    test_true, test_pred, test_loss = evaluate(model, test_loader, device)

    fold_dir = out_dir / f"fold_ind{heldout}"
    fold_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": best_state,
            "channel_mean": mean,
            "channel_std": std,
            "heldout_individual": heldout,
            "args": vars(args),
        },
        fold_dir / "model.pt",
    )

    metric = {
        "heldout_individual": heldout,
        "n_test": int(len(test_idx)),
        "best_epoch": int(best_epoch),
        "best_val_macro_f1": float(best_val_f1),
        "test_loss": float(test_loss),
        "accuracy": float(accuracy_score(test_true, test_pred)),
        "macro_f1": float(f1_score(test_true, test_pred, average="macro")),
        "weighted_f1": float(f1_score(test_true, test_pred, average="weighted")),
    }
    print(
        f"fold {fold_id} heldout={heldout} best_epoch={best_epoch} "
        f"acc={metric['accuracy']:.4f} macro_f1={metric['macro_f1']:.4f}"
    )
    return metric, pd.DataFrame(history_rows), test_true, test_pred


def save_figures(out_dir: Path) -> None:
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(exist_ok=True)

    loio = pd.read_csv(out_dir / "loio_metrics.csv")
    x = np.arange(len(loio))
    fig, ax = plt.subplots(figsize=(8, 4.8))
    width = 0.26
    ax.bar(x - width, loio["accuracy"], width=width, label="Accuracy")
    ax.bar(x, loio["macro_f1"], width=width, label="Macro F1")
    ax.bar(x + width, loio["weighted_f1"], width=width, label="Weighted F1")
    ax.axhline(loio["macro_f1"].mean(), color="tab:red", linestyle="--", label=f"Mean macro F1={loio['macro_f1'].mean():.3f}")
    ax.set_xticks(x)
    ax.set_xticklabels([f"Ind {i}" for i in loio["heldout_individual"]])
    ax.set_ylim(0, 1.05)
    ax.set_title("InceptionTime-lite Raw+Residual LOIO Performance")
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
    ax.set_title("Class F1 Ranking")
    ax.set_xlabel("F1")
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
    ax.set_title("Row-normalized Confusion Matrix")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    plt.tight_layout()
    plt.savefig(fig_dir / "fig03_confusion_matrix.png", dpi=220, bbox_inches="tight")
    plt.close()

    history = pd.read_csv(out_dir / "training_history.csv")
    fig, ax = plt.subplots(figsize=(8, 4.8))
    for heldout, part in history.groupby("heldout_individual"):
        ax.plot(part["epoch"], part["val_macro_f1"], marker="o", linewidth=1.2, label=f"Ind {heldout}")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation macro F1")
    ax.set_title("Validation Macro F1 During Training")
    ax.legend(frameon=False, ncol=3)
    plt.tight_layout()
    plt.savefig(fig_dir / "fig04_training_history.png", dpi=220, bbox_inches="tight")
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--length", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--width", type=int, default=64)
    parser.add_argument("--dropout", type=float, default=0.20)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--val-size", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    seed_everything(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    cache_path = args.out / f"dataset_raw_residual_len{args.length}.npz"
    dataset = build_dataset(args.length, cache_path)
    x = dataset["x"]
    y = dataset["y"]
    groups = dataset["groups"]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device)
    print("x:", x.shape, "y:", y.shape, "groups:", sorted(np.unique(groups).tolist()))

    metrics = []
    histories = []
    all_true = []
    all_pred = []
    for fold_id, heldout in enumerate(INDIVIDUALS, start=1):
        metric, history, test_true, test_pred = train_one_fold(
            fold_id, heldout, x, y, groups, args, args.out, device
        )
        metrics.append(metric)
        histories.append(history)
        all_true.append(test_true)
        all_pred.append(test_pred)

    all_true_arr = np.concatenate(all_true)
    all_pred_arr = np.concatenate(all_pred)
    labels = list(range(N_CLASSES))

    loio_df = pd.DataFrame(metrics)
    report_df = pd.DataFrame(
        classification_report(
            all_true_arr,
            all_pred_arr,
            labels=labels,
            target_names=[str(label + 1) for label in labels],
            output_dict=True,
            zero_division=0,
        )
    ).transpose()
    cm_df = pd.DataFrame(
        confusion_matrix(all_true_arr, all_pred_arr, labels=labels),
        index=[f"true_{label + 1}" for label in labels],
        columns=[f"pred_{label + 1}" for label in labels],
    )

    loio_df.to_csv(args.out / "loio_metrics.csv", index=False)
    report_df.to_csv(args.out / "classification_report_loio.csv")
    cm_df.to_csv(args.out / "confusion_matrix_loio.csv")
    pd.concat(histories, ignore_index=True).to_csv(args.out / "training_history.csv", index=False)

    serializable_args = {
        key: str(value) if isinstance(value, Path) else value
        for key, value in vars(args).items()
    }
    metadata = {
        "model": "InceptionTime-lite CNN",
        "input": "raw pin/pdmp/po + reference residual pin/pdmp/po",
        "length": args.length,
        "channels": dataset["channel_names"].tolist(),
        "individuals": INDIVIDUALS,
        "n_samples": int(len(y)),
        "mean_accuracy_loio": float(loio_df["accuracy"].mean()),
        "mean_macro_f1_loio": float(loio_df["macro_f1"].mean()),
        "mean_weighted_f1_loio": float(loio_df["weighted_f1"].mean()),
        "args": serializable_args,
        "torch_version": torch.__version__,
        "device": str(device),
    }
    (args.out / "model_metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    joblib.dump({"metadata": metadata}, args.out / "run_metadata.joblib")
    save_figures(args.out)

    print(loio_df.to_string(index=False))
    print("Mean accuracy:", round(loio_df["accuracy"].mean(), 4))
    print("Mean macro F1:", round(loio_df["macro_f1"].mean(), 4))


if __name__ == "__main__":
    main()

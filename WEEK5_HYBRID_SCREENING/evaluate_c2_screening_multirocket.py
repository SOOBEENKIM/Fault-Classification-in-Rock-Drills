from __future__ import annotations

import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, precision_recall_fscore_support


ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "WEEK5_HYBRID_SCREENING"
FIG_DIR = OUT_DIR / "figures"
FEATURE_PATH = ROOT / "WEEK4" / "no_fft_66" / "df" / "full_no_fft_all_features_labeled.csv"
DATASET_PATH = ROOT / "WEEK5_DNN" / "inception_residual_loio" / "dataset_raw_residual_len256.npz"
ROCKET_DIR = ROOT / "WEEK5_ROCKET" / "multirocket500_raw_residual_loio"

INDIVIDUALS = [1, 2, 4, 5, 6]
N_CLASSES = 11
TARGET_LABEL = 1  # zero-based C2
SCREEN_FEATURE = "cycle_len_ms"


def standardize_with_fold_stats(x: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    return ((x - mean.reshape(1, -1, 1)) / std.reshape(1, -1, 1)).astype(np.float32)


def get_multirocket_predictions(x: np.ndarray, y: np.ndarray, groups: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    all_idx = []
    all_true = []
    all_pred = []
    for heldout in INDIVIDUALS:
        fold = joblib.load(ROCKET_DIR / f"fold_ind{heldout}" / "model.joblib")
        test_idx = np.where(groups == heldout)[0]
        x_test = standardize_with_fold_stats(x[test_idx], fold["channel_mean"], fold["channel_std"])
        features = fold["transformer"].transform(x_test)
        pred = fold["classifier"].predict(features).astype(np.int64)
        all_idx.append(test_idx)
        all_true.append(y[test_idx])
        all_pred.append(pred)
    idx = np.concatenate(all_idx)
    order = np.argsort(idx)
    return idx[order], np.concatenate(all_true)[order], np.concatenate(all_pred)[order]


def choose_threshold(train_values: np.ndarray, train_y: np.ndarray, min_precision: float = 0.995) -> dict[str, float]:
    # C2 has shorter cycle length, so rule is value <= threshold -> C2.
    candidates = np.unique(np.quantile(train_values, np.linspace(0.001, 0.999, 600)))
    best = None
    for thr in candidates:
        pred_c2 = train_values <= thr
        true_c2 = train_y == TARGET_LABEL
        tp = int(np.sum(pred_c2 & true_c2))
        fp = int(np.sum(pred_c2 & ~true_c2))
        fn = int(np.sum(~pred_c2 & true_c2))
        if tp + fp == 0:
            continue
        precision = tp / (tp + fp)
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall + 1e-12)
        row = {"threshold": float(thr), "precision": precision, "recall": recall, "f1": f1, "tp": tp, "fp": fp, "fn": fn}
        if precision >= min_precision:
            if best is None or (row["recall"], row["precision"], row["f1"]) > (
                best["recall"],
                best["precision"],
                best["f1"],
            ):
                best = row
    if best is not None:
        best["selection_rule"] = f"max recall with train precision >= {min_precision}"
        return best

    # Fallback if no threshold reaches the requested precision.
    for thr in candidates:
        pred_c2 = train_values <= thr
        true_c2 = train_y == TARGET_LABEL
        tp = int(np.sum(pred_c2 & true_c2))
        fp = int(np.sum(pred_c2 & ~true_c2))
        fn = int(np.sum(~pred_c2 & true_c2))
        if tp + fp == 0:
            continue
        precision = tp / (tp + fp)
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall + 1e-12)
        row = {"threshold": float(thr), "precision": precision, "recall": recall, "f1": f1, "tp": tp, "fp": fp, "fn": fn}
        if best is None or (row["f1"], row["precision"]) > (best["f1"], best["precision"]):
            best = row
    assert best is not None
    best["selection_rule"] = "max train binary F1 fallback"
    return best


def evaluate_fold(
    heldout: int,
    values: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    rocket_pred: np.ndarray,
    min_precision: float,
) -> tuple[dict[str, object], np.ndarray, np.ndarray, np.ndarray]:
    train_idx = np.where(groups != heldout)[0]
    test_idx = np.where(groups == heldout)[0]
    threshold_info = choose_threshold(values[train_idx], y[train_idx], min_precision=min_precision)
    screen_c2 = values[test_idx] <= threshold_info["threshold"]

    hybrid_pred = rocket_pred[test_idx].copy()
    hybrid_pred[screen_c2] = TARGET_LABEL
    true = y[test_idx]

    rocket_macro = f1_score(true, rocket_pred[test_idx], average="macro")
    hybrid_macro = f1_score(true, hybrid_pred, average="macro")
    c2_true = true == TARGET_LABEL
    c2_precision, c2_recall, c2_f1, _ = precision_recall_fscore_support(
        c2_true, screen_c2, labels=[True], zero_division=0
    )
    false_screen = int(np.sum(screen_c2 & ~c2_true))
    missed_c2 = int(np.sum(~screen_c2 & c2_true))
    row = {
        "heldout_individual": heldout,
        "threshold": threshold_info["threshold"],
        "threshold_selection": threshold_info["selection_rule"],
        "train_screen_precision": threshold_info["precision"],
        "train_screen_recall": threshold_info["recall"],
        "test_screen_precision": float(c2_precision[0]),
        "test_screen_recall": float(c2_recall[0]),
        "test_screen_f1": float(c2_f1[0]),
        "n_test": int(len(test_idx)),
        "n_screened_as_c2": int(np.sum(screen_c2)),
        "n_true_c2": int(np.sum(c2_true)),
        "false_screen_non_c2": false_screen,
        "missed_c2": missed_c2,
        "rocket_accuracy": float(accuracy_score(true, rocket_pred[test_idx])),
        "hybrid_accuracy": float(accuracy_score(true, hybrid_pred)),
        "rocket_macro_f1": float(rocket_macro),
        "hybrid_macro_f1": float(hybrid_macro),
        "macro_f1_delta": float(hybrid_macro - rocket_macro),
    }
    return row, test_idx, true, hybrid_pred


def save_confusion(y_true: np.ndarray, y_pred: np.ndarray, path: Path) -> None:
    cm = confusion_matrix(y_true, y_pred, labels=list(range(N_CLASSES)))
    pd.DataFrame(
        cm,
        index=[f"C{i}" for i in range(1, N_CLASSES + 1)],
        columns=[f"C{i}" for i in range(1, N_CLASSES + 1)],
    ).to_csv(path)


def plot_results(metrics: pd.DataFrame, feature_df: pd.DataFrame) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    folds = metrics[metrics["heldout_individual"] != "mean"].copy()
    x_pos = np.arange(len(folds))

    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.bar(x_pos - 0.18, folds["rocket_macro_f1"], width=0.36, label="MultiRocket")
    ax.bar(x_pos + 0.18, folds["hybrid_macro_f1"], width=0.36, label="C2 screen + MultiRocket")
    ax.set_xticks(x_pos)
    ax.set_xticklabels([f"Ind {i}" for i in folds["heldout_individual"]])
    ax.set_ylim(0.90, 1.01)
    ax.set_ylabel("Macro F1")
    ax.set_title("LOIO Macro F1: MultiRocket vs C2 Screening Hybrid")
    ax.legend(frameon=False)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig01_macro_f1_comparison.png", dpi=220, bbox_inches="tight")
    plt.close()

    fig, ax = plt.subplots(figsize=(8.5, 5))
    data = [feature_df[feature_df["label"] == label][SCREEN_FEATURE].to_numpy() for label in range(1, N_CLASSES + 1)]
    bp = ax.boxplot(data, patch_artist=True, showfliers=False)
    for i, patch in enumerate(bp["boxes"], start=1):
        patch.set_facecolor("#f58518" if i == 2 else "#4c78a8")
        patch.set_alpha(0.7)
    ax.set_xticks(np.arange(1, N_CLASSES + 1))
    ax.set_xticklabels([f"C{i}" for i in range(1, N_CLASSES + 1)])
    ax.set_ylabel(SCREEN_FEATURE)
    ax.set_title("Cycle Length Distribution by Class")
    ax.grid(axis="y", alpha=0.25)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig02_cycle_len_by_class.png", dpi=220, bbox_inches="tight")
    plt.close()

    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.bar(x_pos - 0.18, folds["test_screen_precision"], width=0.36, label="C2 screen precision")
    ax.bar(x_pos + 0.18, folds["test_screen_recall"], width=0.36, label="C2 screen recall")
    ax.set_xticks(x_pos)
    ax.set_xticklabels([f"Ind {i}" for i in folds["heldout_individual"]])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title("C2 Screening Quality on Held-out Individual")
    ax.legend(frameon=False)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig03_c2_screen_precision_recall.png", dpi=220, bbox_inches="tight")
    plt.close()


def write_summary(metrics: pd.DataFrame) -> None:
    lines = [
        "# C2 Screening + MultiRocket Pilot",
        "",
        "`cycle_len_ms`로 C2를 먼저 screening하고, 나머지는 기존 MultiRocket 예측을 사용하는 hierarchical 구조를 LOIO로 확인했다.",
        "",
        "Threshold는 각 fold에서 held-out individual을 보지 않고 train individual만 사용해 선택했다. Rule은 `cycle_len_ms <= threshold -> C2`이다.",
        "",
        "## Results",
        "",
        metrics.to_markdown(index=False, floatfmt=".4f"),
        "",
        "## Interpretation",
        "",
        "- C2는 cycle length가 짧아 feature 기반 screening 후보로 타당하다.",
        "- 다만 기존 MultiRocket도 C2를 거의 완벽하게 맞추기 때문에, C2 screening이 전체 macro F1을 크게 올리지는 않는다.",
        "- 이 실험은 성능 향상보다는 feature를 해석 가능한 1차 screening layer로 쓸 수 있는지 확인하는 pilot이다.",
        "",
    ]
    (OUT_DIR / "c2_screening_summary.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    feature_df = pd.read_csv(FEATURE_PATH)
    data = np.load(DATASET_PATH)
    x = data["x"].astype(np.float32)
    y = data["y"].astype(np.int64)
    groups = data["groups"].astype(np.int64)

    if not np.array_equal(feature_df["individual"].to_numpy(), groups):
        raise ValueError("Feature table individual order does not match waveform dataset.")
    if not np.array_equal(feature_df["label"].to_numpy(dtype=np.int64) - 1, y):
        raise ValueError("Feature table label order does not match waveform dataset.")

    pred_idx, true_ordered, rocket_pred = get_multirocket_predictions(x, y, groups)
    if not np.array_equal(pred_idx, np.arange(len(y))):
        raise ValueError("Prediction order reconstruction failed.")
    if not np.array_equal(true_ordered, y):
        raise ValueError("Prediction labels do not align with dataset labels.")

    values = feature_df[SCREEN_FEATURE].to_numpy(dtype=float)
    rows = []
    all_true = []
    all_hybrid = []
    for heldout in INDIVIDUALS:
        row, _, true, hybrid_pred = evaluate_fold(
            heldout, values, y, groups, rocket_pred, min_precision=0.995
        )
        rows.append(row)
        all_true.append(true)
        all_hybrid.append(hybrid_pred)

    metrics = pd.DataFrame(rows)
    metrics.loc[len(metrics)] = {
        "heldout_individual": "mean",
        "threshold": float(metrics["threshold"].mean()),
        "threshold_selection": "mean",
        "train_screen_precision": float(metrics["train_screen_precision"].mean()),
        "train_screen_recall": float(metrics["train_screen_recall"].mean()),
        "test_screen_precision": float(metrics["test_screen_precision"].mean()),
        "test_screen_recall": float(metrics["test_screen_recall"].mean()),
        "test_screen_f1": float(metrics["test_screen_f1"].mean()),
        "n_test": int(metrics["n_test"].sum()),
        "n_screened_as_c2": int(metrics["n_screened_as_c2"].sum()),
        "n_true_c2": int(metrics["n_true_c2"].sum()),
        "false_screen_non_c2": int(metrics["false_screen_non_c2"].sum()),
        "missed_c2": int(metrics["missed_c2"].sum()),
        "rocket_accuracy": float(metrics["rocket_accuracy"].mean()),
        "hybrid_accuracy": float(metrics["hybrid_accuracy"].mean()),
        "rocket_macro_f1": float(metrics["rocket_macro_f1"].mean()),
        "hybrid_macro_f1": float(metrics["hybrid_macro_f1"].mean()),
        "macro_f1_delta": float(metrics["macro_f1_delta"].mean()),
    }

    metrics.to_csv(OUT_DIR / "c2_screening_loio_metrics.csv", index=False)
    save_confusion(y, rocket_pred, OUT_DIR / "multirocket_oof_confusion_matrix.csv")
    save_confusion(np.concatenate(all_true), np.concatenate(all_hybrid), OUT_DIR / "hybrid_c2_screen_oof_confusion_matrix.csv")
    report = pd.DataFrame(
        classification_report(
            np.concatenate(all_true),
            np.concatenate(all_hybrid),
            labels=list(range(N_CLASSES)),
            target_names=[f"C{i}" for i in range(1, N_CLASSES + 1)],
            output_dict=True,
            zero_division=0,
        )
    ).transpose()
    report.to_csv(OUT_DIR / "hybrid_c2_screen_classification_report.csv")

    metadata = {
        "screen_feature": SCREEN_FEATURE,
        "target_class": "C2",
        "rule": "cycle_len_ms <= threshold -> C2, otherwise keep MultiRocket prediction",
        "threshold_selection": "train fold only, max recall subject to precision >= 0.995",
        "base_model": str(ROCKET_DIR),
        "feature_path": str(FEATURE_PATH),
    }
    (OUT_DIR / "c2_screening_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    plot_results(metrics, feature_df)
    write_summary(metrics)

    print("Saved C2 screening outputs to", OUT_DIR)
    print(metrics.to_string(index=False))


if __name__ == "__main__":
    main()

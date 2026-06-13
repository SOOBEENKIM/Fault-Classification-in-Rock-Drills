from __future__ import annotations

import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC


ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "WEEK5_HYBRID_SCREENING" / "feature_svm_to_multirocket"
FIG_DIR = OUT_DIR / "figures"
FEATURE_PATH = ROOT / "WEEK4" / "no_fft_66" / "df" / "full_no_fft_all_features_labeled.csv"
DATASET_PATH = ROOT / "WEEK5_DNN" / "inception_residual_loio" / "dataset_raw_residual_len256.npz"
ROCKET_DIR = ROOT / "WEEK5_ROCKET" / "multirocket500_raw_residual_loio"

INDIVIDUALS = [1, 2, 4, 5, 6]
N_CLASSES = 11
SEED = 42
VAL_SIZE = 0.20
MIN_ACCEPTED_SVM_PRECISION = 0.98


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


def make_svm() -> CalibratedClassifierCV:
    base = make_pipeline(
        StandardScaler(),
        LinearSVC(C=1.0, class_weight="balanced", max_iter=20000, random_state=SEED, dual="auto"),
    )
    return CalibratedClassifierCV(estimator=base, method="sigmoid", cv=3)


def choose_confidence_threshold(proba: np.ndarray, pred: np.ndarray, true: np.ndarray) -> dict[str, float]:
    confidence = proba.max(axis=1)
    thresholds = np.linspace(0.50, 0.995, 100)
    best = None
    for tau in thresholds:
        accept = confidence >= tau
        if not accept.any():
            continue
        accepted_precision = accuracy_score(true[accept], pred[accept])
        coverage = float(accept.mean())
        row = {
            "threshold": float(tau),
            "accepted_precision": float(accepted_precision),
            "coverage": coverage,
            "accepted_n": int(accept.sum()),
        }
        if accepted_precision >= MIN_ACCEPTED_SVM_PRECISION:
            if best is None or (row["coverage"], row["accepted_precision"]) > (
                best["coverage"],
                best["accepted_precision"],
            ):
                best = row
    if best is not None:
        best["selection_rule"] = f"max coverage with val accepted precision >= {MIN_ACCEPTED_SVM_PRECISION}"
        return best

    # If SVM never reaches the requested precision, disable SVM acceptance for that fold.
    return {
        "threshold": 1.01,
        "accepted_precision": 0.0,
        "coverage": 0.0,
        "accepted_n": 0,
        "selection_rule": "disabled: no validation threshold reached required precision",
    }


def save_confusion(y_true: np.ndarray, y_pred: np.ndarray, path: Path) -> None:
    cm = confusion_matrix(y_true, y_pred, labels=list(range(N_CLASSES)))
    pd.DataFrame(
        cm,
        index=[f"C{i}" for i in range(1, N_CLASSES + 1)],
        columns=[f"C{i}" for i in range(1, N_CLASSES + 1)],
    ).to_csv(path)


def run_fold(
    heldout: int,
    x_features: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    rocket_pred: np.ndarray,
) -> tuple[dict[str, object], np.ndarray, np.ndarray, np.ndarray]:
    train_pool = np.where(groups != heldout)[0]
    test_idx = np.where(groups == heldout)[0]

    splitter = StratifiedShuffleSplit(n_splits=1, test_size=VAL_SIZE, random_state=SEED + heldout)
    fit_rel, val_rel = next(splitter.split(np.zeros(len(train_pool)), y[train_pool]))
    fit_idx = train_pool[fit_rel]
    val_idx = train_pool[val_rel]

    threshold_model = make_svm()
    threshold_model.fit(x_features[fit_idx], y[fit_idx])
    val_proba = threshold_model.predict_proba(x_features[val_idx])
    val_pred = val_proba.argmax(axis=1)
    threshold_info = choose_confidence_threshold(val_proba, val_pred, y[val_idx])

    svm = make_svm()
    svm.fit(x_features[train_pool], y[train_pool])
    test_proba = svm.predict_proba(x_features[test_idx])
    svm_pred = test_proba.argmax(axis=1)
    confidence = test_proba.max(axis=1)
    accept_svm = confidence >= threshold_info["threshold"]

    cascade_pred = rocket_pred[test_idx].copy()
    cascade_pred[accept_svm] = svm_pred[accept_svm]
    true = y[test_idx]

    accepted_acc = float(accuracy_score(true[accept_svm], svm_pred[accept_svm])) if accept_svm.any() else np.nan
    row = {
        "heldout_individual": heldout,
        "threshold": threshold_info["threshold"],
        "threshold_selection": threshold_info["selection_rule"],
        "val_accepted_precision": threshold_info["accepted_precision"],
        "val_coverage": threshold_info["coverage"],
        "test_svm_accept_coverage": float(accept_svm.mean()),
        "test_svm_accepted_accuracy": accepted_acc,
        "n_test": int(len(test_idx)),
        "n_svm_accepted": int(accept_svm.sum()),
        "svm_accuracy": float(accuracy_score(true, svm_pred)),
        "svm_macro_f1": float(f1_score(true, svm_pred, average="macro")),
        "rocket_accuracy": float(accuracy_score(true, rocket_pred[test_idx])),
        "rocket_macro_f1": float(f1_score(true, rocket_pred[test_idx], average="macro")),
        "cascade_accuracy": float(accuracy_score(true, cascade_pred)),
        "cascade_macro_f1": float(f1_score(true, cascade_pred, average="macro")),
        "cascade_delta_vs_rocket": float(
            f1_score(true, cascade_pred, average="macro") - f1_score(true, rocket_pred[test_idx], average="macro")
        ),
    }
    return row, true, svm_pred, cascade_pred


def plot_metrics(metrics: pd.DataFrame) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    folds = metrics[metrics["heldout_individual"] != "mean"].copy()
    x = np.arange(len(folds))
    fig, ax = plt.subplots(figsize=(9, 5))
    width = 0.25
    ax.bar(x - width, folds["svm_macro_f1"], width=width, label="Feature SVM")
    ax.bar(x, folds["rocket_macro_f1"], width=width, label="MultiRocket")
    ax.bar(x + width, folds["cascade_macro_f1"], width=width, label="SVM -> MultiRocket cascade")
    ax.set_xticks(x)
    ax.set_xticklabels([f"Ind {i}" for i in folds["heldout_individual"]])
    ax.set_ylim(0.50, 1.02)
    ax.set_ylabel("Macro F1")
    ax.set_title("LOIO Macro F1: Feature SVM to MultiRocket Cascade")
    ax.legend(frameon=False)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig01_macro_f1_comparison.png", dpi=220, bbox_inches="tight")
    plt.close()

    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.bar(x, folds["test_svm_accept_coverage"], color="#4c78a8")
    ax.set_xticks(x)
    ax.set_xticklabels([f"Ind {i}" for i in folds["heldout_individual"]])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Accepted fraction")
    ax.set_title("Fraction Classified by First-stage Feature SVM")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig02_svm_accept_coverage.png", dpi=220, bbox_inches="tight")
    plt.close()


def write_summary(metrics: pd.DataFrame) -> None:
    lines = [
        "# Feature SVM -> MultiRocket Cascade",
        "",
        "논문 hybrid 아이디어를 참고하되, 이번 실험은 feature 기반 SVM을 1차 분류기로 두고 SVM confidence가 낮은 sample은 MultiRocket 예측으로 넘기는 feature-first cascade로 구성했다.",
        "",
        "SVM confidence threshold는 각 LOIO fold의 train individual 내부 validation에서만 선택했다. Held-out individual은 threshold 선택에 사용하지 않았다.",
        "",
        "## LOIO Result",
        "",
        metrics.to_markdown(index=False, floatfmt=".4f"),
        "",
        "## Interpretation",
        "",
        "- Feature SVM 단독 성능이 MultiRocket보다 낮으면, cascade가 개선되려면 SVM이 매우 확실한 sample에서만 MultiRocket보다 더 정확해야 한다.",
        "- validation에서 충분히 높은 precision을 만족하지 못하는 fold는 SVM acceptance를 꺼서 MultiRocket 결과를 유지한다.",
        "- 이 실험은 단순 threshold screening이 아니라, 논문처럼 signal-processing feature 기반 분류기를 앞단에 둔 hybrid 구조의 가능성을 확인한다.",
        "",
    ]
    (OUT_DIR / "feature_svm_to_multirocket_summary.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    feature_df = pd.read_csv(FEATURE_PATH)
    data = np.load(DATASET_PATH)
    y = data["y"].astype(np.int64)
    groups = data["groups"].astype(np.int64)
    x_wave = data["x"].astype(np.float32)

    if not np.array_equal(feature_df["individual"].to_numpy(), groups):
        raise ValueError("Feature table individual order does not match waveform dataset.")
    if not np.array_equal(feature_df["label"].to_numpy(dtype=np.int64) - 1, y):
        raise ValueError("Feature table label order does not match waveform dataset.")

    pred_idx, true_ordered, rocket_pred = get_multirocket_predictions(x_wave, y, groups)
    if not np.array_equal(pred_idx, np.arange(len(y))) or not np.array_equal(true_ordered, y):
        raise ValueError("MultiRocket predictions are not aligned with dataset order.")

    feature_cols = [c for c in feature_df.columns if c not in {"individual", "label"}]
    x_features = feature_df[feature_cols].to_numpy(dtype=float)

    rows = []
    all_true = []
    all_svm = []
    all_cascade = []
    for heldout in INDIVIDUALS:
        row, true, svm_pred, cascade_pred = run_fold(heldout, x_features, y, groups, rocket_pred)
        rows.append(row)
        all_true.append(true)
        all_svm.append(svm_pred)
        all_cascade.append(cascade_pred)

    metrics = pd.DataFrame(rows)
    metrics.loc[len(metrics)] = {
        "heldout_individual": "mean",
        "threshold": float(metrics["threshold"].replace(1.01, np.nan).mean()),
        "threshold_selection": "mean",
        "val_accepted_precision": float(metrics["val_accepted_precision"].mean()),
        "val_coverage": float(metrics["val_coverage"].mean()),
        "test_svm_accept_coverage": float(metrics["test_svm_accept_coverage"].mean()),
        "test_svm_accepted_accuracy": float(metrics["test_svm_accepted_accuracy"].mean(skipna=True)),
        "n_test": int(metrics["n_test"].sum()),
        "n_svm_accepted": int(metrics["n_svm_accepted"].sum()),
        "svm_accuracy": float(metrics["svm_accuracy"].mean()),
        "svm_macro_f1": float(metrics["svm_macro_f1"].mean()),
        "rocket_accuracy": float(metrics["rocket_accuracy"].mean()),
        "rocket_macro_f1": float(metrics["rocket_macro_f1"].mean()),
        "cascade_accuracy": float(metrics["cascade_accuracy"].mean()),
        "cascade_macro_f1": float(metrics["cascade_macro_f1"].mean()),
        "cascade_delta_vs_rocket": float(metrics["cascade_delta_vs_rocket"].mean()),
    }
    metrics.to_csv(OUT_DIR / "feature_svm_to_multirocket_loio_metrics.csv", index=False)

    y_true_all = np.concatenate(all_true)
    svm_all = np.concatenate(all_svm)
    cascade_all = np.concatenate(all_cascade)
    save_confusion(y_true_all, svm_all, OUT_DIR / "feature_svm_oof_confusion_matrix.csv")
    save_confusion(y_true_all, rocket_pred, OUT_DIR / "multirocket_oof_confusion_matrix.csv")
    save_confusion(y_true_all, cascade_all, OUT_DIR / "cascade_oof_confusion_matrix.csv")
    pd.DataFrame(
        classification_report(
            y_true_all,
            cascade_all,
            labels=list(range(N_CLASSES)),
            target_names=[f"C{i}" for i in range(1, N_CLASSES + 1)],
            output_dict=True,
            zero_division=0,
        )
    ).transpose().to_csv(OUT_DIR / "cascade_classification_report.csv")

    metadata = {
        "feature_path": str(FEATURE_PATH),
        "base_waveform_model": str(ROCKET_DIR),
        "first_stage": "Calibrated Linear SVM on no-FFT handcrafted features",
        "fallback": "MultiRocket500 raw+normal-difference waveform model",
        "threshold_selection": f"train-internal validation, max coverage with accepted precision >= {MIN_ACCEPTED_SVM_PRECISION}",
        "feature_columns": feature_cols,
    }
    (OUT_DIR / "feature_svm_to_multirocket_metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    plot_metrics(metrics)
    write_summary(metrics)
    print("Saved feature SVM -> MultiRocket cascade outputs to", OUT_DIR)
    print(metrics.to_string(index=False))


if __name__ == "__main__":
    main()

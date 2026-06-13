from __future__ import annotations

import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "WEEK5_HYBRID_SCREENING" / "multirocket_then_c7c8_feature_svm"
FIG_DIR = OUT_DIR / "figures"
FEATURE_PATH = ROOT / "WEEK4" / "no_fft_66" / "df" / "full_no_fft_all_features_labeled.csv"
DATASET_PATH = ROOT / "WEEK5_DNN" / "inception_residual_loio" / "dataset_raw_residual_len256.npz"
ROCKET_DIR = ROOT / "WEEK5_ROCKET" / "multirocket500_raw_residual_loio"

INDIVIDUALS = [1, 2, 4, 5, 6]
N_CLASSES = 11
C7 = 6
C8 = 7

TOP_C7_C8_FEATURES = [
    "crest_po",
    "ptp_po",
    "spec_entropy_po",
    "kurt_pdmp",
    "spec_entropy_pdmp",
    "rms_pdmp",
    "std_pdmp",
    "fall_slope_pdmp",
    "peak_val_pdmp",
    "xcorr_peak_pdmp_pin",
]


def standardize_with_fold_stats(x: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    return ((x - mean.reshape(1, -1, 1)) / std.reshape(1, -1, 1)).astype(np.float32)


def get_fold_multirocket_prediction(heldout: int, x: np.ndarray, y: np.ndarray, groups: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    fold = joblib.load(ROCKET_DIR / f"fold_ind{heldout}" / "model.joblib")
    test_idx = np.where(groups == heldout)[0]
    x_test = standardize_with_fold_stats(x[test_idx], fold["channel_mean"], fold["channel_std"])
    features = fold["transformer"].transform(x_test)
    pred = fold["classifier"].predict(features).astype(np.int64)
    return test_idx, y[test_idx], pred


def make_binary_svm() -> object:
    return make_pipeline(
        StandardScaler(),
        SVC(kernel="rbf", C=3.0, gamma="scale", class_weight="balanced"),
    )


def save_confusion(y_true: np.ndarray, y_pred: np.ndarray, path: Path) -> None:
    cm = confusion_matrix(y_true, y_pred, labels=list(range(N_CLASSES)))
    pd.DataFrame(
        cm,
        index=[f"C{i}" for i in range(1, N_CLASSES + 1)],
        columns=[f"C{i}" for i in range(1, N_CLASSES + 1)],
    ).to_csv(path)


def run(feature_mode: str) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray, np.ndarray]:
    feature_df = pd.read_csv(FEATURE_PATH)
    data = np.load(DATASET_PATH)
    x = data["x"].astype(np.float32)
    y = data["y"].astype(np.int64)
    groups = data["groups"].astype(np.int64)

    if not np.array_equal(feature_df["individual"].to_numpy(), groups):
        raise ValueError("Feature table individual order does not match waveform dataset.")
    if not np.array_equal(feature_df["label"].to_numpy(dtype=np.int64) - 1, y):
        raise ValueError("Feature table label order does not match waveform dataset.")

    if feature_mode == "top_c7_c8":
        feature_cols = [col for col in TOP_C7_C8_FEATURES if col in feature_df.columns]
    elif feature_mode == "all_no_fft":
        feature_cols = [col for col in feature_df.columns if col not in {"individual", "label"}]
    else:
        raise ValueError(feature_mode)
    x_features = feature_df[feature_cols].to_numpy(dtype=float)

    fold_rows = []
    pair_rows = []
    all_true = []
    all_rocket = []
    all_hybrid = []

    for heldout in INDIVIDUALS:
        train_idx = np.where(groups != heldout)[0]
        train_pair_idx = train_idx[np.isin(y[train_idx], [C7, C8])]
        test_idx, true, rocket_pred = get_fold_multirocket_prediction(heldout, x, y, groups)

        svm = make_binary_svm()
        svm.fit(x_features[train_pair_idx], y[train_pair_idx])

        route_mask = np.isin(rocket_pred, [C7, C8])
        hybrid_pred = rocket_pred.copy()
        if route_mask.any():
            hybrid_pred[route_mask] = svm.predict(x_features[test_idx][route_mask]).astype(np.int64)

        true_pair_mask = np.isin(true, [C7, C8])
        pair_rocket_macro = f1_score(true[true_pair_mask], rocket_pred[true_pair_mask], labels=[C7, C8], average="macro")
        pair_hybrid_macro = f1_score(true[true_pair_mask], hybrid_pred[true_pair_mask], labels=[C7, C8], average="macro")
        routed_acc_before = accuracy_score(true[route_mask], rocket_pred[route_mask]) if route_mask.any() else np.nan
        routed_acc_after = accuracy_score(true[route_mask], hybrid_pred[route_mask]) if route_mask.any() else np.nan

        fold_rows.append(
            {
                "feature_mode": feature_mode,
                "heldout_individual": heldout,
                "n_test": int(len(test_idx)),
                "n_routed_pred_c7_c8": int(route_mask.sum()),
                "rocket_accuracy": float(accuracy_score(true, rocket_pred)),
                "rocket_macro_f1": float(f1_score(true, rocket_pred, average="macro")),
                "hybrid_accuracy": float(accuracy_score(true, hybrid_pred)),
                "hybrid_macro_f1": float(f1_score(true, hybrid_pred, average="macro")),
                "hybrid_delta_vs_rocket": float(f1_score(true, hybrid_pred, average="macro") - f1_score(true, rocket_pred, average="macro")),
                "routed_accuracy_before": float(routed_acc_before),
                "routed_accuracy_after": float(routed_acc_after),
                "true_c7_c8_rocket_macro_f1": float(pair_rocket_macro),
                "true_c7_c8_hybrid_macro_f1": float(pair_hybrid_macro),
                "true_c7_c8_delta": float(pair_hybrid_macro - pair_rocket_macro),
            }
        )

        pair_rows.append(
            {
                "feature_mode": feature_mode,
                "heldout_individual": heldout,
                "n_true_c7_c8": int(true_pair_mask.sum()),
                "n_routed_pred_c7_c8": int(route_mask.sum()),
                "rocket_c7_as_c8": int(np.sum((true == C7) & (rocket_pred == C8))),
                "rocket_c8_as_c7": int(np.sum((true == C8) & (rocket_pred == C7))),
                "hybrid_c7_as_c8": int(np.sum((true == C7) & (hybrid_pred == C8))),
                "hybrid_c8_as_c7": int(np.sum((true == C8) & (hybrid_pred == C7))),
            }
        )

        all_true.append(true)
        all_rocket.append(rocket_pred)
        all_hybrid.append(hybrid_pred)

    metrics = pd.DataFrame(fold_rows)
    metrics.loc[len(metrics)] = {
        "feature_mode": feature_mode,
        "heldout_individual": "mean",
        "n_test": int(metrics["n_test"].sum()),
        "n_routed_pred_c7_c8": int(metrics["n_routed_pred_c7_c8"].sum()),
        "rocket_accuracy": float(metrics["rocket_accuracy"].mean()),
        "rocket_macro_f1": float(metrics["rocket_macro_f1"].mean()),
        "hybrid_accuracy": float(metrics["hybrid_accuracy"].mean()),
        "hybrid_macro_f1": float(metrics["hybrid_macro_f1"].mean()),
        "hybrid_delta_vs_rocket": float(metrics["hybrid_delta_vs_rocket"].mean()),
        "routed_accuracy_before": float(metrics["routed_accuracy_before"].mean()),
        "routed_accuracy_after": float(metrics["routed_accuracy_after"].mean()),
        "true_c7_c8_rocket_macro_f1": float(metrics["true_c7_c8_rocket_macro_f1"].mean()),
        "true_c7_c8_hybrid_macro_f1": float(metrics["true_c7_c8_hybrid_macro_f1"].mean()),
        "true_c7_c8_delta": float(metrics["true_c7_c8_delta"].mean()),
    }
    return metrics, pd.DataFrame(pair_rows), np.concatenate(all_true), np.concatenate(all_rocket), np.concatenate(all_hybrid)


def plot_results(all_metrics: pd.DataFrame) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    folds = all_metrics[all_metrics["heldout_individual"].astype(str) != "mean"].copy()
    for mode in sorted(folds["feature_mode"].unique()):
        part = folds[folds["feature_mode"] == mode].copy()
        x = np.arange(len(part))
        fig, ax = plt.subplots(figsize=(9, 5))
        width = 0.34
        ax.bar(x - width / 2, part["rocket_macro_f1"], width=width, label="MultiRocket")
        ax.bar(x + width / 2, part["hybrid_macro_f1"], width=width, label="MultiRocket -> C7/C8 Feature SVM")
        ax.set_xticks(x)
        ax.set_xticklabels([f"Ind {i}" for i in part["heldout_individual"]])
        ax.set_ylim(0.88, 1.02)
        ax.set_ylabel("Macro F1")
        ax.set_title(f"Paper-style Hybrid: MultiRocket -> C7/C8 SVM ({mode})")
        ax.legend(frameon=False)
        ax.grid(axis="y", alpha=0.25)
        plt.tight_layout()
        plt.savefig(FIG_DIR / f"fig_macro_f1_{mode}.png", dpi=220, bbox_inches="tight")
        plt.close()


def write_summary(all_metrics: pd.DataFrame, all_pairs: pd.DataFrame) -> None:
    lines = [
        "# MultiRocket -> C7/C8 Feature SVM",
        "",
        "논문 방식에 맞춰 MultiRocket으로 전체 class를 먼저 분류하고, 1차 모델이 C7 또는 C8로 예측한 sample만 feature 기반 SVM으로 재판정했다.",
        "",
        "SVM은 각 LOIO fold에서 train individual의 true C7/C8 sample만 사용해 학습했다. Held-out individual은 SVM 학습에 사용하지 않았다.",
        "",
        "## LOIO Result",
        "",
        all_metrics.to_markdown(index=False, floatfmt=".4f"),
        "",
        "## C7/C8 Confusion Counts",
        "",
        all_pairs.to_markdown(index=False),
        "",
        "## Interpretation",
        "",
        "- 이 실험은 논문식 deep/waveform model 이후 feature-SVM 보완 구조에 가장 가깝다.",
        "- 성능이 개선되려면 C7/C8로 예측된 sample에서 feature SVM이 MultiRocket보다 더 정확해야 한다.",
        "- 개선이 없다면 현재 feature set은 C7/C8 후단 보완용으로 충분하지 않다고 해석한다.",
        "",
    ]
    (OUT_DIR / "multirocket_then_c7c8_svm_summary.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    metrics_frames = []
    pair_frames = []
    for mode in ["top_c7_c8", "all_no_fft"]:
        metrics, pair_df, y_true, rocket_pred, hybrid_pred = run(mode)
        metrics_frames.append(metrics)
        pair_frames.append(pair_df)
        mode_dir = OUT_DIR / mode
        mode_dir.mkdir(exist_ok=True)
        metrics.to_csv(mode_dir / "loio_metrics.csv", index=False)
        pair_df.to_csv(mode_dir / "c7_c8_confusion_counts.csv", index=False)
        save_confusion(y_true, rocket_pred, mode_dir / "multirocket_oof_confusion_matrix.csv")
        save_confusion(y_true, hybrid_pred, mode_dir / "hybrid_oof_confusion_matrix.csv")
        pd.DataFrame(
            classification_report(
                y_true,
                hybrid_pred,
                labels=list(range(N_CLASSES)),
                target_names=[f"C{i}" for i in range(1, N_CLASSES + 1)],
                output_dict=True,
                zero_division=0,
            )
        ).transpose().to_csv(mode_dir / "hybrid_classification_report.csv")

    all_metrics = pd.concat(metrics_frames, ignore_index=True)
    all_pairs = pd.concat(pair_frames, ignore_index=True)
    all_metrics.to_csv(OUT_DIR / "combined_loio_metrics.csv", index=False)
    all_pairs.to_csv(OUT_DIR / "combined_c7_c8_confusion_counts.csv", index=False)
    metadata = {
        "base_model": str(ROCKET_DIR),
        "feature_path": str(FEATURE_PATH),
        "routing": "Only samples predicted as C7 or C8 by MultiRocket are reclassified by C7/C8 feature SVM.",
        "feature_modes": {
            "top_c7_c8": TOP_C7_C8_FEATURES,
            "all_no_fft": "all feature columns except individual,label",
        },
    }
    (OUT_DIR / "metadata.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    plot_results(all_metrics)
    write_summary(all_metrics, all_pairs)
    print("Saved MultiRocket -> C7/C8 feature SVM outputs to", OUT_DIR)
    print(all_metrics.to_string(index=False))


if __name__ == "__main__":
    main()

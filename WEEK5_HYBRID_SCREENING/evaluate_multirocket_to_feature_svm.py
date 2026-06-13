from __future__ import annotations

import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC


ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "WEEK5_HYBRID_SCREENING" / "multirocket_to_feature_svm"
FIG_DIR = OUT_DIR / "figures"
FEATURE_PATH = ROOT / "WEEK4" / "no_fft_66" / "df" / "full_no_fft_all_features_labeled.csv"
DATASET_PATH = ROOT / "WEEK5_DNN" / "inception_residual_loio" / "dataset_raw_residual_len256.npz"
ROCKET_DIR = ROOT / "WEEK5_ROCKET" / "multirocket500_raw_residual_loio"

INDIVIDUALS = [1, 2, 4, 5, 6]
N_CLASSES = 11
SEED = 42
ROUTE_FRACTIONS = [0.05, 0.10, 0.20, 0.30]


def standardize_with_fold_stats(x: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    return ((x - mean.reshape(1, -1, 1)) / std.reshape(1, -1, 1)).astype(np.float32)


def confidence_margin(classifier, features: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    scores = classifier.decision_function(features)
    if scores.ndim == 1:
        scores = np.column_stack([-scores, scores])
    pred = scores.argmax(axis=1).astype(np.int64)
    sorted_scores = np.sort(scores, axis=1)
    margin = sorted_scores[:, -1] - sorted_scores[:, -2]
    return pred, margin.astype(float)


def make_feature_svm() -> CalibratedClassifierCV:
    base = make_pipeline(
        StandardScaler(),
        LinearSVC(C=1.0, class_weight="balanced", max_iter=20000, random_state=SEED, dual="auto"),
    )
    return CalibratedClassifierCV(estimator=base, method="sigmoid", cv=3)


def save_confusion(y_true: np.ndarray, y_pred: np.ndarray, path: Path) -> None:
    cm = confusion_matrix(y_true, y_pred, labels=list(range(N_CLASSES)))
    pd.DataFrame(
        cm,
        index=[f"C{i}" for i in range(1, N_CLASSES + 1)],
        columns=[f"C{i}" for i in range(1, N_CLASSES + 1)],
    ).to_csv(path)


def run() -> tuple[pd.DataFrame, pd.DataFrame]:
    feature_df = pd.read_csv(FEATURE_PATH)
    data = np.load(DATASET_PATH)
    x_wave = data["x"].astype(np.float32)
    y = data["y"].astype(np.int64)
    groups = data["groups"].astype(np.int64)
    if not np.array_equal(feature_df["individual"].to_numpy(), groups):
        raise ValueError("Feature table individual order does not match waveform dataset.")
    if not np.array_equal(feature_df["label"].to_numpy(dtype=np.int64) - 1, y):
        raise ValueError("Feature table label order does not match waveform dataset.")

    feature_cols = [c for c in feature_df.columns if c not in {"individual", "label"}]
    x_features = feature_df[feature_cols].to_numpy(dtype=float)

    fold_rows = []
    pred_rows = []
    all_true_by_fraction = {fraction: [] for fraction in ROUTE_FRACTIONS}
    all_hybrid_by_fraction = {fraction: [] for fraction in ROUTE_FRACTIONS}
    all_rocket = []
    all_true = []
    all_svm = []

    for heldout in INDIVIDUALS:
        train_idx = np.where(groups != heldout)[0]
        test_idx = np.where(groups == heldout)[0]

        fold = joblib.load(ROCKET_DIR / f"fold_ind{heldout}" / "model.joblib")
        x_test = standardize_with_fold_stats(x_wave[test_idx], fold["channel_mean"], fold["channel_std"])
        rocket_features = fold["transformer"].transform(x_test)
        rocket_pred, margin = confidence_margin(fold["classifier"], rocket_features)

        svm = make_feature_svm()
        svm.fit(x_features[train_idx], y[train_idx])
        svm_pred = svm.predict(x_features[test_idx]).astype(np.int64)

        true = y[test_idx]
        all_true.append(true)
        all_rocket.append(rocket_pred)
        all_svm.append(svm_pred)

        for fraction in ROUTE_FRACTIONS:
            n_route = int(np.ceil(len(test_idx) * fraction))
            route_local = np.argsort(margin)[:n_route]
            hybrid_pred = rocket_pred.copy()
            hybrid_pred[route_local] = svm_pred[route_local]

            all_true_by_fraction[fraction].append(true)
            all_hybrid_by_fraction[fraction].append(hybrid_pred)
            route_true = true[route_local]
            route_rocket = rocket_pred[route_local]
            route_svm = svm_pred[route_local]
            fold_rows.append(
                {
                    "heldout_individual": heldout,
                    "route_fraction": fraction,
                    "n_test": int(len(test_idx)),
                    "n_routed_to_feature_svm": int(n_route),
                    "routed_rocket_accuracy": float(accuracy_score(route_true, route_rocket)),
                    "routed_svm_accuracy": float(accuracy_score(route_true, route_svm)),
                    "rocket_accuracy": float(accuracy_score(true, rocket_pred)),
                    "rocket_macro_f1": float(f1_score(true, rocket_pred, average="macro")),
                    "feature_svm_accuracy": float(accuracy_score(true, svm_pred)),
                    "feature_svm_macro_f1": float(f1_score(true, svm_pred, average="macro")),
                    "hybrid_accuracy": float(accuracy_score(true, hybrid_pred)),
                    "hybrid_macro_f1": float(f1_score(true, hybrid_pred, average="macro")),
                    "macro_f1_delta_vs_rocket": float(
                        f1_score(true, hybrid_pred, average="macro") - f1_score(true, rocket_pred, average="macro")
                    ),
                }
            )

        pred_rows.append(
            pd.DataFrame(
                {
                    "sample_index": test_idx,
                    "heldout_individual": heldout,
                    "true_label": true + 1,
                    "rocket_pred": rocket_pred + 1,
                    "feature_svm_pred": svm_pred + 1,
                    "rocket_margin": margin,
                }
            )
        )

    fold_df = pd.DataFrame(fold_rows)
    summary_rows = []
    y_true_all = np.concatenate(all_true)
    rocket_all = np.concatenate(all_rocket)
    svm_all = np.concatenate(all_svm)
    save_confusion(y_true_all, rocket_all, OUT_DIR / "multirocket_oof_confusion_matrix.csv")
    save_confusion(y_true_all, svm_all, OUT_DIR / "feature_svm_oof_confusion_matrix.csv")

    for fraction in ROUTE_FRACTIONS:
        y_fraction = np.concatenate(all_true_by_fraction[fraction])
        hybrid_fraction = np.concatenate(all_hybrid_by_fraction[fraction])
        save_confusion(y_fraction, hybrid_fraction, OUT_DIR / f"hybrid_route_{int(fraction*100):02d}pct_confusion_matrix.csv")
        pd.DataFrame(
            classification_report(
                y_fraction,
                hybrid_fraction,
                labels=list(range(N_CLASSES)),
                target_names=[f"C{i}" for i in range(1, N_CLASSES + 1)],
                output_dict=True,
                zero_division=0,
            )
        ).transpose().to_csv(OUT_DIR / f"hybrid_route_{int(fraction*100):02d}pct_classification_report.csv")
        part = fold_df[fold_df["route_fraction"] == fraction]
        summary_rows.append(
            {
                "route_fraction": fraction,
                "rocket_macro_f1_mean": float(part["rocket_macro_f1"].mean()),
                "feature_svm_macro_f1_mean": float(part["feature_svm_macro_f1"].mean()),
                "hybrid_macro_f1_mean": float(part["hybrid_macro_f1"].mean()),
                "macro_f1_delta_vs_rocket_mean": float(part["macro_f1_delta_vs_rocket"].mean()),
                "routed_rocket_accuracy_mean": float(part["routed_rocket_accuracy"].mean()),
                "routed_svm_accuracy_mean": float(part["routed_svm_accuracy"].mean()),
                "n_routed_total": int(part["n_routed_to_feature_svm"].sum()),
            }
        )

    pred_df = pd.concat(pred_rows, ignore_index=True)
    pred_df.to_csv(OUT_DIR / "sample_level_predictions.csv", index=False)
    return fold_df, pd.DataFrame(summary_rows)


def plot_results(fold_df: pd.DataFrame, summary_df: pd.DataFrame) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.plot(summary_df["route_fraction"] * 100, summary_df["rocket_macro_f1_mean"], marker="o", label="MultiRocket")
    ax.plot(summary_df["route_fraction"] * 100, summary_df["hybrid_macro_f1_mean"], marker="o", label="MultiRocket -> feature SVM")
    ax.plot(summary_df["route_fraction"] * 100, summary_df["feature_svm_macro_f1_mean"], marker="o", label="Feature SVM")
    ax.set_xlabel("Routed low-confidence samples (%)")
    ax.set_ylabel("Mean LOIO Macro F1")
    ax.set_title("Waveform-first Hybrid by Routed Fraction")
    ax.set_ylim(0.70, 1.0)
    ax.legend(frameon=False)
    ax.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig01_route_fraction_macro_f1.png", dpi=220, bbox_inches="tight")
    plt.close()

    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.plot(summary_df["route_fraction"] * 100, summary_df["routed_rocket_accuracy_mean"], marker="o", label="Rocket on routed subset")
    ax.plot(summary_df["route_fraction"] * 100, summary_df["routed_svm_accuracy_mean"], marker="o", label="Feature SVM on routed subset")
    ax.set_xlabel("Routed low-confidence samples (%)")
    ax.set_ylabel("Accuracy on routed subset")
    ax.set_title("Does Feature SVM Improve Low-confidence Samples?")
    ax.set_ylim(0.50, 1.0)
    ax.legend(frameon=False)
    ax.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig02_routed_subset_accuracy.png", dpi=220, bbox_inches="tight")
    plt.close()


def write_summary(fold_df: pd.DataFrame, summary_df: pd.DataFrame) -> None:
    lines = [
        "# MultiRocket -> Feature SVM Hybrid",
        "",
        "논문식 방향을 반영해 waveform model(MultiRocket)을 1차 분류기로 두고, MultiRocket margin이 낮은 sample만 feature SVM으로 재판정했다.",
        "",
        "Routing 비율은 5%, 10%, 20%, 30%로 비교했다. Feature SVM은 각 LOIO fold에서 train individual만 사용해 학습했다.",
        "",
        "## Summary by Routed Fraction",
        "",
        summary_df.to_markdown(index=False, floatfmt=".4f"),
        "",
        "## Fold-level Result",
        "",
        fold_df.to_markdown(index=False, floatfmt=".4f"),
        "",
        "## Interpretation",
        "",
        "- 이 구조는 논문처럼 파형 기반 모델이 먼저 전체 분류를 수행하고, 어려운 sample만 feature 기반 모델로 보완하는 방향이다.",
        "- 실제 결과에서 routed subset에서도 feature SVM이 MultiRocket보다 더 정확하지 않으면 hybrid는 개선되지 않는다.",
        "- 개선이 없다면 feature는 후단 보완 모델보다는 오분류 원인 해석에 더 적합하다고 볼 수 있다.",
        "",
    ]
    (OUT_DIR / "multirocket_to_feature_svm_summary.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fold_df, summary_df = run()
    fold_df.to_csv(OUT_DIR / "multirocket_to_feature_svm_fold_metrics.csv", index=False)
    summary_df.to_csv(OUT_DIR / "multirocket_to_feature_svm_summary_metrics.csv", index=False)
    metadata = {
        "base_model": str(ROCKET_DIR),
        "feature_path": str(FEATURE_PATH),
        "routing": "lowest MultiRocket decision margin samples are sent to feature SVM",
        "route_fractions": ROUTE_FRACTIONS,
        "feature_svm": "Calibrated Linear SVM on no-FFT handcrafted features",
    }
    (OUT_DIR / "multirocket_to_feature_svm_metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    plot_results(fold_df, summary_df)
    write_summary(fold_df, summary_df)
    print("Saved MultiRocket -> feature SVM outputs to", OUT_DIR)
    print(summary_df.to_string(index=False))


if __name__ == "__main__":
    main()

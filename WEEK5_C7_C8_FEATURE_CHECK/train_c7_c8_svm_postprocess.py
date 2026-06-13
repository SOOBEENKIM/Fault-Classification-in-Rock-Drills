from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "WEEK5_C7_C8_FEATURE_CHECK"
ROCKET_DIR = ROOT / "WEEK5_ROCKET" / "multirocket500_raw_residual_loio"
DATASET_PATH = ROOT / "WEEK5_DNN" / "inception_residual_loio" / "dataset_raw_residual_len256.npz"
FEATURE_PATH = OUT_DIR / "c7_c8_waveform_features.csv"
STATS_PATH = OUT_DIR / "c7_c8_feature_stats.csv"
FIG_DIR = OUT_DIR / "figures_svm"
INDIVIDUALS = [1, 2, 4, 5, 6]
N_CLASSES = 11


MANUAL_FEATURES = [
    ("raw", "po", "crest_factor"),
    ("raw", "po", "peak_to_peak"),
    ("raw", "po", "spectral_entropy"),
    ("raw", "pdmp", "fft_mid_energy_ratio"),
    ("raw", "pdmp", "fft_low_energy_ratio"),
    ("raw", "pdmp", "spectral_entropy"),
    ("raw", "pdmp", "kurtosis"),
    ("normal_diff", "pdmp", "fft_mid_energy_ratio"),
    ("normal_diff", "pdmp", "fft_low_energy_ratio"),
]


def make_wide_features(feature_df: pd.DataFrame, selected: list[tuple[str, str, str]]) -> pd.DataFrame:
    # The original per-sample row order is identical for each signal/sensor pair.
    base = (
        feature_df[["individual", "label"]]
        .drop_duplicates()
        .sort_values(["individual", "label"])
        .reset_index(drop=True)
    )
    # drop_duplicates cannot be used as sample identity because labels repeat. Rebuild a stable sample_id by
    # counting rows within each signal/sensor stream, then pivot selected feature columns.
    df = feature_df.copy()
    df["sample_id"] = df.groupby(["signal_type", "sensor"]).cumcount()
    meta = df[(df["signal_type"] == "raw") & (df["sensor"] == "pin")][
        ["sample_id", "individual", "label", "class_name"]
    ].copy()

    wide = meta.copy()
    for signal_type, sensor, feature in selected:
        part = df[(df["signal_type"] == signal_type) & (df["sensor"] == sensor)][["sample_id", feature]].copy()
        part = part.rename(columns={feature: f"{signal_type}__{sensor}__{feature}"})
        wide = wide.merge(part, on="sample_id", how="left")
    if wide.isna().any().any():
        missing = wide.columns[wide.isna().any()].tolist()
        raise ValueError(f"Missing values after pivot: {missing}")
    return wide


def load_rocket_fold_predictions(heldout: int) -> tuple[np.ndarray, np.ndarray]:
    data = np.load(DATASET_PATH)
    x = data["x"].astype(np.float32)
    y = data["y"].astype(np.int64)
    groups = data["groups"].astype(np.int64)
    fold = joblib.load(ROCKET_DIR / f"fold_ind{heldout}" / "model.joblib")
    test_idx = np.where(groups == heldout)[0]
    x_test = ((x[test_idx] - fold["channel_mean"].reshape(1, -1, 1)) / fold["channel_std"].reshape(1, -1, 1)).astype(
        np.float32
    )
    features = fold["transformer"].transform(x_test)
    pred = fold["classifier"].predict(features).astype(np.int64)
    return y[test_idx], pred


def train_svm_loio(wide: pd.DataFrame) -> tuple[pd.DataFrame, dict[int, object]]:
    feature_cols = [c for c in wide.columns if "__" in c]
    models: dict[int, object] = {}
    rows = []
    all_true = []
    all_pred = []

    for heldout in INDIVIDUALS:
        train = wide[wide["individual"] != heldout]
        test = wide[wide["individual"] == heldout]
        x_train = train[feature_cols].to_numpy(dtype=float)
        y_train = (train["label"].to_numpy(dtype=int) == 8).astype(int)
        x_test = test[feature_cols].to_numpy(dtype=float)
        y_test = (test["label"].to_numpy(dtype=int) == 8).astype(int)

        clf = make_pipeline(
            StandardScaler(),
            SVC(kernel="rbf", C=3.0, gamma="scale", class_weight="balanced", probability=False),
        )
        clf.fit(x_train, y_train)
        pred = clf.predict(x_test)
        models[heldout] = clf
        rows.append(
            {
                "heldout_individual": heldout,
                "n_test_c7_c8": int(len(y_test)),
                "accuracy": float(accuracy_score(y_test, pred)),
                "binary_macro_f1": float(f1_score(y_test, pred, average="macro")),
                "c7_f1": float(f1_score(y_test == 0, pred == 0)),
                "c8_f1": float(f1_score(y_test == 1, pred == 1)),
            }
        )
        all_true.append(y_test)
        all_pred.append(pred)

    metrics = pd.DataFrame(rows)
    metrics.loc[len(metrics)] = {
        "heldout_individual": "mean",
        "n_test_c7_c8": int(sum(len(x) for x in all_true)),
        "accuracy": float(metrics["accuracy"].mean()),
        "binary_macro_f1": float(metrics["binary_macro_f1"].mean()),
        "c7_f1": float(metrics["c7_f1"].mean()),
        "c8_f1": float(metrics["c8_f1"].mean()),
    }
    y_true_all = np.concatenate(all_true)
    y_pred_all = np.concatenate(all_pred)
    cm = confusion_matrix(y_true_all, y_pred_all, labels=[0, 1])
    pd.DataFrame(cm, index=["true_C7", "true_C8"], columns=["pred_C7", "pred_C8"]).to_csv(
        OUT_DIR / "c7_c8_svm_loio_confusion_matrix.csv"
    )
    return metrics, models


def evaluate_postprocess(wide: pd.DataFrame, models: dict[int, object]) -> pd.DataFrame:
    feature_cols = [c for c in wide.columns if "__" in c]
    rows = []

    for heldout in INDIVIDUALS:
        rocket_true, rocket_pred = load_rocket_fold_predictions(heldout)
        c78_true_mask = np.isin(rocket_true, [6, 7])
        rocket_true_c78 = rocket_true[c78_true_mask]
        rocket_pred_c78 = rocket_pred[c78_true_mask]

        # The C7/C8 feature table is created in the same source-row order as the waveform dataset, so it aligns
        # with the true C7/C8 subset of each held-out individual.
        test = wide[wide["individual"] == heldout].copy().reset_index(drop=True)
        if len(test) != len(rocket_true_c78):
            raise ValueError(
                f"C7/C8 row mismatch for Ind{heldout}: features={len(test)}, rocket={len(rocket_true_c78)}"
            )
        x_test = test[feature_cols].to_numpy(dtype=float)
        svm_binary = models[heldout].predict(x_test)
        svm_label = np.where(svm_binary == 1, 7, 6)  # zero-based labels: C8=7, C7=6

        corrected_pred = rocket_pred_c78.copy()
        corrected_pred[np.isin(rocket_pred_c78, [6, 7])] = svm_label[np.isin(rocket_pred_c78, [6, 7])]

        rows.append(
            {
                "heldout_individual": heldout,
                "rocket_c7_c8_macro_f1": float(f1_score(rocket_true_c78, rocket_pred_c78, labels=[6, 7], average="macro")),
                "svm_postprocessed_c7_c8_macro_f1": float(
                    f1_score(rocket_true_c78, corrected_pred, labels=[6, 7], average="macro")
                ),
                "rocket_c7_c8_accuracy": float(accuracy_score(rocket_true_c78, rocket_pred_c78)),
                "svm_postprocessed_c7_c8_accuracy": float(accuracy_score(rocket_true_c78, corrected_pred)),
                "n_rocket_pred_c7_c8": int(np.isin(rocket_pred_c78, [6, 7]).sum()),
                "n_svm_c7_c8_test": int(len(svm_label)),
            }
        )

    out = pd.DataFrame(rows)
    out.loc[len(out)] = {
        "heldout_individual": "mean",
        "rocket_c7_c8_macro_f1": float(out["rocket_c7_c8_macro_f1"].mean()),
        "svm_postprocessed_c7_c8_macro_f1": float(out["svm_postprocessed_c7_c8_macro_f1"].mean()),
        "rocket_c7_c8_accuracy": float(out["rocket_c7_c8_accuracy"].mean()),
        "svm_postprocessed_c7_c8_accuracy": float(out["svm_postprocessed_c7_c8_accuracy"].mean()),
        "n_rocket_pred_c7_c8": int(out["n_rocket_pred_c7_c8"].sum()),
        "n_svm_c7_c8_test": int(out["n_svm_c7_c8_test"].sum()),
    }
    return out


def plot_svm_metrics(metrics: pd.DataFrame) -> None:
    part = metrics[metrics["heldout_individual"] != "mean"].copy()
    x = np.arange(len(part))
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.bar(x - 0.2, part["accuracy"], width=0.4, label="Accuracy")
    ax.bar(x + 0.2, part["binary_macro_f1"], width=0.4, label="Binary macro F1")
    ax.set_xticks(x)
    ax.set_xticklabels([f"Ind {i}" for i in part["heldout_individual"]])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title("C7/C8 SVM LOIO Performance")
    ax.legend(frameon=False)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig01_c7_c8_svm_loio_performance.png", dpi=220, bbox_inches="tight")
    plt.close()


def write_summary(metrics: pd.DataFrame, post: pd.DataFrame, selected: list[tuple[str, str, str]]) -> None:
    lines = [
        "# C7/C8 SVM Check",
        "",
        "C7/C8 혼동 보완 가능성을 보기 위해 C7/C8만 대상으로 RBF-SVM을 LOIO 방식으로 학습했다.",
        "",
        "## Selected Features",
        "",
    ]
    lines.extend([f"- `{sig} / {sensor} / {feat}`" for sig, sensor, feat in selected])
    lines.extend(
        [
            "",
            "## Binary C7/C8 LOIO Result",
            "",
            metrics.to_markdown(index=False, floatfmt=".4f"),
            "",
            "## Approximate Postprocess Check",
            "",
            "주의: 이 표는 전체 11-class 후처리가 아니라, 실제 정답이 C7/C8인 sample subset에서만 C7/C8 재판정 효과를 확인한 것이다. C7/C8이 아닌 sample이 1차 모델에서 C7/C8로 잘못 들어온 경우까지 보정하려면 전체 sample feature table을 추가로 만들어야 한다.",
            "",
            post.to_markdown(index=False, floatfmt=".4f"),
            "",
        ]
    )
    (OUT_DIR / "c7_c8_svm_check_summary.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    feature_df = pd.read_csv(FEATURE_PATH)
    selected = MANUAL_FEATURES
    wide = make_wide_features(feature_df, selected)
    wide.to_csv(OUT_DIR / "c7_c8_svm_input_features.csv", index=False)

    metrics, models = train_svm_loio(wide)
    metrics.to_csv(OUT_DIR / "c7_c8_svm_loio_metrics.csv", index=False)
    post = evaluate_postprocess(wide, models)
    post.to_csv(OUT_DIR / "c7_c8_svm_postprocess_approx.csv", index=False)
    plot_svm_metrics(metrics)
    write_summary(metrics, post, selected)

    metadata = {
        "selected_features": [
            {"signal_type": sig, "sensor": sensor, "feature": feat} for sig, sensor, feat in selected
        ],
        "note": "Postprocess result is approximate because stored MultiRocket predictions are confusion-matrix counts, not sample-id predictions.",
    }
    (OUT_DIR / "c7_c8_svm_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print("Saved C7/C8 SVM outputs to", OUT_DIR)
    print(metrics.to_string(index=False))
    print(post.to_string(index=False))


if __name__ == "__main__":
    main()

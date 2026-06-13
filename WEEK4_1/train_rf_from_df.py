from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import LeaveOneGroupOut


RANDOM_STATE = 42

COMPACT_RATIONALES = {
    "cycle_len_ms": "Cycle duration. Week2/3 EDA showed C2 is much shorter and C6 is slightly longer, so this captures impact/stroke timing.",
    "pdrop_pin": "Pressure drop slope in the last stroke segment. It is physically tied to hydraulic pressure decay and was highlighted for C11 charge-low behavior.",
    "xcorr_peak": "Normalized similarity to the no-fault template. It captures shape preservation/deviation while being easier to interpret than raw waveform inputs.",
    "aligned_mse": "Template-aligned MSE. Complements xcorr_peak by retaining absolute mismatch magnitude after alignment.",
    "dtw_dist": "Dynamic time warping distance. Kept as a small safety feature for local nonlinear timing differences, although EDA suggested it overlaps with aligned_mse.",
    "mean_pin": "Mean ref-subtracted input pressure deviation. It measures whether the cycle is systematically above or below the normal template.",
    "mean_po": "Mean ref-subtracted output pressure deviation. Week3 showed strong separation, especially for steel-related waveform changes.",
    "std_pin": "Variability of ref-subtracted input pressure. Useful when the average is small but waveform fluctuation increases.",
    "std_pdmp": "Pump-discharge residual variability. Adds the upstream hydraulic response without adding many redundant sensor statistics.",
    "crest_pin": "Crest factor of input-pressure residual. Interpretable shock/spikiness indicator requested as a primary feature type.",
    "crest_po": "Crest factor of output-pressure residual. Captures impact-side spikiness complementary to pin.",
    "peak_val_pin": "Raw input-pressure peak. A direct pressure amplitude marker with strong Week3 univariate evidence.",
    "fft_13_pin": "Selected pin FFT band with high Kruskal H. It represents a compact frequency-domain marker rather than using all FFT bins.",
    "fft_47_pin": "High-frequency pin FFT band highlighted in Week3 as separating steel and hydraulic-path faults.",
    "spec_entropy_pin": "Spectral entropy of pin residual. Interpretable summary of whether frequency energy is concentrated or dispersed.",
}


def feature_group(feature: str) -> str:
    if feature in {"cycle_len_ms", "xcorr_peak", "aligned_mse", "dtw_dist"}:
        return "similarity_timing"
    if feature == "pdrop_pin":
        return "pressure_drop"
    if feature.startswith(("mean_", "std_", "rms_", "ptp_", "max_", "crest_", "skew_", "kurt_")):
        return "time_stat"
    if feature.startswith(("rise_", "drop_")):
        return "stroke_segment"
    if feature.startswith(("peak_val_", "peak_time_ratio_", "n_peaks_", "fall_slope_")):
        return "peak_structure"
    if feature.startswith("spec_entropy_"):
        return "spectral_entropy"
    if feature.startswith("xcorr_"):
        return "cross_sensor_corr"
    return "other"


def make_model() -> RandomForestClassifier:
    return RandomForestClassifier(
        n_estimators=600,
        max_features="sqrt",
        min_samples_leaf=2,
        class_weight="balanced_subsample",
        n_jobs=-1,
        random_state=RANDOM_STATE,
        oob_score=True,
    )


def load_data(data_path: Path, feature_list_path: Path | None) -> tuple[pd.DataFrame, list[str]]:
    df = pd.read_csv(data_path)
    if feature_list_path is None:
        features = [c for c in df.columns if c not in {"individual", "label"}]
    else:
        features = pd.read_csv(feature_list_path)["feature"].tolist()

    required = ["individual", "label", *features]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns in {data_path}: {missing}")

    df = df[required].replace([np.inf, -np.inf], np.nan).dropna(subset=required)
    return df, features


def evaluate_loio(
    df: pd.DataFrame,
    features: list[str],
    n_repeats: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    x = df[features]
    y = df["label"].astype(int)
    groups = df["individual"].astype(int)

    fold_rows = []
    all_true = []
    all_pred = []
    perm_rows = []

    for train_idx, test_idx in LeaveOneGroupOut().split(x, y, groups):
        heldout = int(groups.iloc[test_idx].iloc[0])
        model = make_model()
        model.fit(x.iloc[train_idx], y.iloc[train_idx])

        y_test = y.iloc[test_idx]
        pred = model.predict(x.iloc[test_idx])
        fold_rows.append(
            {
                "heldout_individual": heldout,
                "n_test": int(len(test_idx)),
                "accuracy": accuracy_score(y_test, pred),
                "macro_f1": f1_score(y_test, pred, average="macro"),
                "weighted_f1": f1_score(y_test, pred, average="weighted"),
            }
        )
        all_true.extend(y_test.tolist())
        all_pred.extend(pred.tolist())

        perm = permutation_importance(
            model,
            x.iloc[test_idx],
            y_test,
            n_repeats=n_repeats,
            random_state=RANDOM_STATE + heldout,
            n_jobs=1,
            scoring="f1_macro",
        )
        for feature, mean, std in zip(features, perm.importances_mean, perm.importances_std):
            perm_rows.append(
                {
                    "heldout_individual": heldout,
                    "feature": feature,
                    "perm_macro_f1_drop_mean": mean,
                    "perm_macro_f1_drop_std": std,
                }
            )

    labels = sorted(y.unique())
    report_df = pd.DataFrame(
        classification_report(all_true, all_pred, labels=labels, output_dict=True, zero_division=0)
    ).transpose()
    cm_df = pd.DataFrame(
        confusion_matrix(all_true, all_pred, labels=labels),
        index=[f"true_{label}" for label in labels],
        columns=[f"pred_{label}" for label in labels],
    )
    return pd.DataFrame(fold_rows), report_df, cm_df, pd.DataFrame(perm_rows)


def train_final(df: pd.DataFrame, features: list[str]) -> tuple[RandomForestClassifier, pd.DataFrame]:
    model = make_model()
    x = df[features]
    y = df["label"].astype(int)
    model.fit(x, y)
    gini = pd.DataFrame(
        {
            "feature": features,
            "rf_gini_importance": model.feature_importances_,
        }
    ).sort_values("rf_gini_importance", ascending=False)
    if set(features) == set(COMPACT_RATIONALES):
        gini["rationale"] = gini["feature"].map(COMPACT_RATIONALES)
    elif not any(feature.startswith("fft_") for feature in features):
        gini["group"] = gini["feature"].map(feature_group)
    return model, gini


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--feature-list", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--model-name", required=True)
    parser.add_argument("--experiment-name", required=True)
    parser.add_argument("--perm-repeats", type=int, default=5)
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    df, features = load_data(args.data, args.feature_list)

    fold_df, report_df, cm_df, perm_df = evaluate_loio(df, features, args.perm_repeats)
    model, gini_df = train_final(df, features)

    perm_summary = (
        perm_df.groupby("feature", as_index=False)
        .agg(
            perm_macro_f1_drop_mean=("perm_macro_f1_drop_mean", "mean"),
            perm_macro_f1_drop_std=("perm_macro_f1_drop_mean", "std"),
        )
        .sort_values("perm_macro_f1_drop_mean", ascending=False)
    )

    fold_df.to_csv(args.out / "loio_metrics.csv", index=False)
    report_df.to_csv(args.out / "classification_report_loio.csv")
    cm_df.to_csv(args.out / "confusion_matrix_loio.csv")
    gini_df.to_csv(args.out / "rf_gini_importance.csv", index=False)
    perm_df.to_csv(args.out / "permutation_importance_by_fold.csv", index=False)
    perm_summary.to_csv(args.out / "permutation_importance_summary.csv", index=False)
    joblib.dump(model, args.out / args.model_name)

    metadata = {
        "experiment_name": args.experiment_name,
        "data_path": str(args.data),
        "feature_list_path": str(args.feature_list) if args.feature_list else None,
        "features": features,
        "random_state": RANDOM_STATE,
        "n_estimators": model.n_estimators,
        "max_features": model.max_features,
        "min_samples_leaf": model.min_samples_leaf,
        "class_weight": model.class_weight,
        "permutation_repeats": args.perm_repeats,
        "n_samples": int(len(df)),
        "individuals": sorted(map(int, df["individual"].unique())),
        "labels": sorted(map(int, df["label"].unique())),
        "mean_accuracy_loio": float(fold_df["accuracy"].mean()),
        "mean_macro_f1_loio": float(fold_df["macro_f1"].mean()),
        "oob_score_final_model": float(model.oob_score_),
        "sklearn_version": __import__("sklearn").__version__,
    }
    (args.out / "model_metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print("Saved outputs to", args.out)
    print("n_features:", len(features))
    print(fold_df.to_string(index=False))
    print("Mean accuracy:", round(fold_df["accuracy"].mean(), 4))
    print("Mean macro F1:", round(fold_df["macro_f1"].mean(), 4))
    print("Top permutation importance:")
    print(perm_summary.head(15).to_string(index=False))


if __name__ == "__main__":
    main()

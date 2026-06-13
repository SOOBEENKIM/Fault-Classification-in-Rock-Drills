from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import LeaveOneGroupOut


ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = Path(__file__).resolve().parent
DATA_PATH = ROOT / "week3_EDA" / "features_all.csv"

RANDOM_STATE = 42

FEATURES = [
    "cycle_len_ms",
    "pdrop_pin",
    "xcorr_peak",
    "aligned_mse",
    "dtw_dist",
    "mean_pin",
    "mean_po",
    "std_pin",
    "std_pdmp",
    "crest_pin",
    "crest_po",
    "peak_val_pin",
    "fft_13_pin",
    "fft_47_pin",
    "spec_entropy_pin",
]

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


def load_data() -> pd.DataFrame:
    usecols = ["individual", "label", *FEATURES]
    df = pd.read_csv(DATA_PATH, usecols=usecols)
    df = df.replace([np.inf, -np.inf], np.nan).dropna(subset=FEATURES + ["label", "individual"])
    return df


def evaluate_loio(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    x = df[FEATURES]
    y = df["label"].astype(int)
    groups = df["individual"].astype(int)

    logo = LeaveOneGroupOut()
    fold_rows = []
    all_true = []
    all_pred = []
    perm_rows = []

    for train_idx, test_idx in logo.split(x, y, groups):
        heldout = int(groups.iloc[test_idx].iloc[0])
        model = make_model()
        model.fit(x.iloc[train_idx], y.iloc[train_idx])
        pred = model.predict(x.iloc[test_idx])

        y_test = y.iloc[test_idx]
        fold_rows.append(
            {
                "heldout_individual": heldout,
                "n_test": len(test_idx),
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
            n_repeats=8,
            random_state=RANDOM_STATE + heldout,
            n_jobs=1,
            scoring="f1_macro",
        )
        for feature, mean, std in zip(FEATURES, perm.importances_mean, perm.importances_std):
            perm_rows.append(
                {
                    "heldout_individual": heldout,
                    "feature": feature,
                    "perm_macro_f1_drop_mean": mean,
                    "perm_macro_f1_drop_std": std,
                }
            )

    labels = sorted(y.unique())
    report = classification_report(all_true, all_pred, labels=labels, output_dict=True, zero_division=0)
    report_df = pd.DataFrame(report).transpose()
    cm_df = pd.DataFrame(
        confusion_matrix(all_true, all_pred, labels=labels),
        index=[f"true_{label}" for label in labels],
        columns=[f"pred_{label}" for label in labels],
    )
    fold_df = pd.DataFrame(fold_rows)
    perm_df = pd.DataFrame(perm_rows)
    return fold_df, report_df, cm_df, perm_df


def train_final(df: pd.DataFrame) -> tuple[RandomForestClassifier, pd.DataFrame]:
    x = df[FEATURES]
    y = df["label"].astype(int)
    model = make_model()
    model.fit(x, y)
    impurity_df = pd.DataFrame(
        {
            "feature": FEATURES,
            "rf_gini_importance": model.feature_importances_,
        }
    ).sort_values("rf_gini_importance", ascending=False)
    return model, impurity_df



def main() -> None:
    df = load_data()
    fold_df, report_df, cm_df, perm_df = evaluate_loio(df)
    model, impurity_df = train_final(df)

    perm_summary = (
        perm_df.groupby("feature", as_index=False)
        .agg(
            perm_macro_f1_drop_mean=("perm_macro_f1_drop_mean", "mean"),
            perm_macro_f1_drop_std=("perm_macro_f1_drop_mean", "std"),
        )
        .sort_values("perm_macro_f1_drop_mean", ascending=False)
    )

    fold_df.to_csv(OUT_DIR / "loio_metrics.csv", index=False)
    report_df.to_csv(OUT_DIR / "classification_report_loio.csv")
    cm_df.to_csv(OUT_DIR / "confusion_matrix_loio.csv")
    impurity_df.to_csv(OUT_DIR / "rf_gini_importance.csv", index=False)
    perm_df.to_csv(OUT_DIR / "permutation_importance_by_fold.csv", index=False)
    perm_summary.to_csv(OUT_DIR / "permutation_importance_summary.csv", index=False)
    joblib.dump(model, OUT_DIR / "rf_classifier.joblib")

    metadata = {
        "data_path": str(DATA_PATH.relative_to(ROOT)),
        "features": FEATURES,
        "random_state": RANDOM_STATE,
        "n_samples": int(len(df)),
        "individuals": sorted(map(int, df["individual"].unique())),
        "labels": sorted(map(int, df["label"].unique())),
        "mean_accuracy_loio": float(fold_df["accuracy"].mean()),
        "mean_macro_f1_loio": float(fold_df["macro_f1"].mean()),
        "oob_score_final_model": float(model.oob_score_),
    }
    (OUT_DIR / "model_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print("Saved outputs to", OUT_DIR)
    print(fold_df.to_string(index=False))
    print("Mean accuracy:", round(fold_df["accuracy"].mean(), 4))
    print("Mean macro F1:", round(fold_df["macro_f1"].mean(), 4))


if __name__ == "__main__":
    main()

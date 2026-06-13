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


ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = Path(__file__).resolve().parent
DATA_PATH = ROOT / "week3_EDA" / "features_all.csv"
RANDOM_STATE = 42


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


def select_features(columns: list[str]) -> list[str]:
    excluded = {"individual", "label"}
    return [col for col in columns if col not in excluded and not col.startswith("fft_")]


def load_data() -> tuple[pd.DataFrame, list[str]]:
    header = pd.read_csv(DATA_PATH, nrows=0)
    features = select_features(list(header.columns))
    df = pd.read_csv(DATA_PATH, usecols=["individual", "label", *features])
    df = df.replace([np.inf, -np.inf], np.nan).dropna(subset=features + ["label", "individual"])
    return df, features


def evaluate_loio(df: pd.DataFrame, features: list[str]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    x = df[features]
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
            n_repeats=5,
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
    report = classification_report(all_true, all_pred, labels=labels, output_dict=True, zero_division=0)
    report_df = pd.DataFrame(report).transpose()
    cm_df = pd.DataFrame(
        confusion_matrix(all_true, all_pred, labels=labels),
        index=[f"true_{label}" for label in labels],
        columns=[f"pred_{label}" for label in labels],
    )
    return pd.DataFrame(fold_rows), report_df, cm_df, pd.DataFrame(perm_rows)


def train_final(df: pd.DataFrame, features: list[str]) -> tuple[RandomForestClassifier, pd.DataFrame]:
    x = df[features]
    y = df["label"].astype(int)
    model = make_model()
    model.fit(x, y)
    importance_df = pd.DataFrame(
        {
            "feature": features,
            "rf_gini_importance": model.feature_importances_,
            "group": [feature_group(feature) for feature in features],
        }
    ).sort_values("rf_gini_importance", ascending=False)
    return model, importance_df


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


def write_markdown(
    df: pd.DataFrame,
    features: list[str],
    fold_df: pd.DataFrame,
    report_df: pd.DataFrame,
    importance_df: pd.DataFrame,
    perm_summary: pd.DataFrame,
    model: RandomForestClassifier,
) -> None:
    merged = importance_df.merge(perm_summary, on="feature", how="left").sort_values(
        ["perm_macro_f1_drop_mean", "rf_gini_importance"], ascending=False
    )
    group_summary = (
        merged.groupby("group", as_index=False)
        .agg(
            n_features=("feature", "count"),
            gini_sum=("rf_gini_importance", "sum"),
            perm_drop_sum=("perm_macro_f1_drop_mean", "sum"),
            perm_drop_mean=("perm_macro_f1_drop_mean", "mean"),
        )
        .sort_values("perm_drop_sum", ascending=False)
    )
    class_rows = report_df.loc[[str(i) for i in sorted(df["label"].unique())]]

    lines = [
        "# No-FFT 전체 EDA Feature RF 실험 결과",
        "",
        "## 실험 목적",
        "",
        "기존 compact RF 모델은 EDA 근거가 강한 15개 feature만 사용했다. 이번 실험은 feature 수 제한을 풀고, `features_all.csv`에 있는 전체 EDA feature 중 푸리에 변환 band feature(`fft_*`)만 제외한 feature set으로 RF를 학습한 결과다.",
        "",
        "## Feature 구성",
        "",
        f"- 전체 입력 feature 수: **{len(features)}**",
        "- 제외한 feature: `fft_`로 시작하는 모든 Fourier band energy feature",
        "- 유지한 feature: 시간 통계, pressure drop, waveform similarity, stroke segment 통계, peak structure, spectral entropy, sensor 간 correlation",
        "",
        "## LOIO 성능",
        "",
        f"- 평균 accuracy: **{fold_df['accuracy'].mean():.4f}**",
        f"- 평균 macro F1: **{fold_df['macro_f1'].mean():.4f}**",
        f"- 최종 RF OOB score: **{model.oob_score_:.4f}**",
        "",
        "| Held-out individual | n_test | Accuracy | Macro F1 | Weighted F1 |",
        "|---:|---:|---:|---:|---:|",
    ]
    for row in fold_df.itertuples(index=False):
        lines.append(
            f"| {row.heldout_individual} | {row.n_test} | {row.accuracy:.4f} | {row.macro_f1:.4f} | {row.weighted_f1:.4f} |"
        )

    lines.extend(
        [
            "",
            "## 상위 Feature Importance",
            "",
            "Permutation importance는 LOIO test fold에서 feature를 섞었을 때 macro F1이 얼마나 떨어지는지를 본 값이다. 이 실험처럼 feature가 많을 때는 RF Gini보다 permutation importance를 우선해서 해석하는 것이 낫다.",
            "",
            "| Rank | Feature | Group | RF Gini | Permutation macro-F1 drop |",
            "|---:|---|---|---:|---:|",
        ]
    )
    for rank, row in enumerate(merged.head(25).itertuples(index=False), start=1):
        lines.append(
            f"| {rank} | `{row.feature}` | {row.group} | {row.rf_gini_importance:.4f} | {row.perm_macro_f1_drop_mean:.4f} |"
        )

    lines.extend(
        [
            "",
            "## Feature Group별 기여",
            "",
            "| Group | n_features | Gini sum | Permutation drop sum | Permutation drop mean |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for row in group_summary.itertuples(index=False):
        lines.append(
            f"| {row.group} | {row.n_features} | {row.gini_sum:.4f} | {row.perm_drop_sum:.4f} | {row.perm_drop_mean:.4f} |"
        )

    lines.extend(
        [
            "",
            "## 클래스별 성능",
            "",
            "| Label | Precision | Recall | F1 | Support |",
            "|---:|---:|---:|---:|---:|",
        ]
    )
    for label, row in class_rows.iterrows():
        lines.append(
            f"| {label} | {row['precision']:.4f} | {row['recall']:.4f} | {row['f1-score']:.4f} | {int(row['support'])} |"
        )

    lines.extend(
        [
            "",
            "## 해석",
            "",
            "푸리에 band feature를 제거하고 전체 EDA feature를 사용하면, 모델은 시간 통계와 stroke segment, peak structure, similarity feature에 더 많이 의존한다. 이 실험은 고주파 FFT band 없이도 분류가 어느 정도 가능한지 확인하는 ablation 성격이다.",
            "",
            "기존 compact 모델과 비교할 때 봐야 할 포인트는 두 가지다.",
            "",
            "1. 평균 LOIO macro F1이 개선되는가",
            "2. Individual 6 hold-out 성능이 개선되는가",
            "",
            "만약 전체 no-FFT 모델이 compact 모델보다 크게 좋아지지 않는다면, feature를 많이 늘리는 이점이 제한적이라는 의미다. 반대로 특정 class나 individual 6에서 개선이 있다면, 상위 no-FFT feature 중 해석 가능한 것만 compact feature set에 선별적으로 추가하는 전략이 좋다.",
        ]
    )
    (OUT_DIR / "rf_no_fft_all_features_interpretation_ko.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    df, features = load_data()
    fold_df, report_df, cm_df, perm_df = evaluate_loio(df, features)
    model, importance_df = train_final(df, features)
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
    importance_df.to_csv(OUT_DIR / "rf_gini_importance.csv", index=False)
    perm_df.to_csv(OUT_DIR / "permutation_importance_by_fold.csv", index=False)
    perm_summary.to_csv(OUT_DIR / "permutation_importance_summary.csv", index=False)
    joblib.dump(model, OUT_DIR / "rf_no_fft_all_features.joblib")

    metadata = {
        "data_path": str(DATA_PATH.relative_to(ROOT)),
        "excluded_rule": "exclude columns starting with fft_",
        "n_features": len(features),
        "features": features,
        "random_state": RANDOM_STATE,
        "n_samples": int(len(df)),
        "individuals": sorted(map(int, df["individual"].unique())),
        "labels": sorted(map(int, df["label"].unique())),
        "mean_accuracy_loio": float(fold_df["accuracy"].mean()),
        "mean_macro_f1_loio": float(fold_df["macro_f1"].mean()),
        "oob_score_final_model": float(model.oob_score_),
    }
    (OUT_DIR / "model_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    write_markdown(df, features, fold_df, report_df, importance_df, perm_summary, model)

    print("Saved outputs to", OUT_DIR)
    print("n_features:", len(features))
    print(fold_df.to_string(index=False))
    print("Mean accuracy:", round(fold_df["accuracy"].mean(), 4))
    print("Mean macro F1:", round(fold_df["macro_f1"].mean(), 4))
    print("Top permutation importance:")
    print(perm_summary.head(15).to_string(index=False))


if __name__ == "__main__":
    main()

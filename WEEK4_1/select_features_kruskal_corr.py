from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kruskal


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "WEEK4_1" / "selected_15_kruskal_corr"

NO_FFT_DATA = ROOT / "WEEK4" / "no_fft_66" / "df" / "full_no_fft_all_features_labeled.csv"
COMPACT_DATA = ROOT / "WEEK4" / "compact_15" / "df" / "full_compact_15_features_labeled.csv"
ORIGINAL_COMPACT_FEATURES = ROOT / "WEEK4" / "compact_15" / "df" / "compact_15_feature_list.csv"

N_FEATURES = 15
CORR_THRESHOLD = 0.90
FFT_CANDIDATES = ["fft_13_pin", "fft_47_pin"]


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
    if feature.startswith("fft_"):
        return "fft_band"
    return "other"


def load_candidate_dataframe() -> pd.DataFrame:
    no_fft = pd.read_csv(NO_FFT_DATA)
    compact = pd.read_csv(COMPACT_DATA)

    id_cols = ["individual", "label"]
    if not no_fft[id_cols].equals(compact[id_cols]):
        raise ValueError("Input dataframes are not aligned by individual/label.")

    df = no_fft.copy()
    for feature in FFT_CANDIDATES:
        if feature not in compact.columns:
            raise ValueError(f"Missing FFT candidate in compact dataframe: {feature}")
        df[feature] = compact[feature]

    return df


def kruskal_ranking(df: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    labels = sorted(df["label"].unique())
    rows = []
    for feature in features:
        values_by_class = [
            df.loc[df["label"] == label, feature].dropna().to_numpy()
            for label in labels
        ]
        try:
            h_stat, p_value = kruskal(*values_by_class)
        except ValueError:
            h_stat, p_value = np.nan, np.nan
        rows.append(
            {
                "feature": feature,
                "group": feature_group(feature),
                "kruskal_h": h_stat,
                "p_value": p_value,
            }
        )
    return (
        pd.DataFrame(rows)
        .sort_values(["kruskal_h", "feature"], ascending=[False, True])
        .reset_index(drop=True)
    )


def select_uncorrelated_features(
    df: pd.DataFrame,
    ranking: pd.DataFrame,
    features: list[str],
) -> tuple[list[str], pd.DataFrame]:
    corr = df[features].corr(method="spearman").abs()
    selected: list[str] = []
    audit_rows = []

    for row in ranking.itertuples(index=False):
        feature = row.feature
        if not selected:
            selected.append(feature)
            audit_rows.append(
                {
                    "feature": feature,
                    "decision": "selected",
                    "reason": "highest remaining Kruskal H",
                    "max_abs_spearman_corr_to_selected": 0.0,
                    "most_correlated_selected_feature": "",
                }
            )
        else:
            selected_corr = corr.loc[feature, selected].sort_values(ascending=False)
            max_corr = float(selected_corr.iloc[0])
            max_feature = str(selected_corr.index[0])
            if max_corr >= CORR_THRESHOLD:
                audit_rows.append(
                    {
                        "feature": feature,
                        "decision": "skipped",
                        "reason": f"correlated with selected feature >= {CORR_THRESHOLD}",
                        "max_abs_spearman_corr_to_selected": max_corr,
                        "most_correlated_selected_feature": max_feature,
                    }
                )
            else:
                selected.append(feature)
                audit_rows.append(
                    {
                        "feature": feature,
                        "decision": "selected",
                        "reason": "high Kruskal H and below correlation threshold",
                        "max_abs_spearman_corr_to_selected": max_corr,
                        "most_correlated_selected_feature": max_feature,
                    }
                )
        if len(selected) >= N_FEATURES:
            break

    return selected, pd.DataFrame(audit_rows)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "df").mkdir(parents=True, exist_ok=True)

    df = load_candidate_dataframe()
    features = [column for column in df.columns if column not in {"individual", "label"}]
    features = [feature for feature in features if pd.api.types.is_numeric_dtype(df[feature])]

    ranking = kruskal_ranking(df, features)
    selected, audit = select_uncorrelated_features(df, ranking, features)

    selected_df = df[["individual", "label", *selected]].copy()
    selected_df.to_csv(OUT / "df" / "full_selected_15_kruskal_corr_labeled.csv", index=False)
    pd.DataFrame({"feature": selected}).to_csv(
        OUT / "df" / "selected_15_feature_list.csv",
        index=False,
    )
    ranking.to_csv(OUT / "feature_selection_ranking.csv", index=False)
    audit.to_csv(OUT / "feature_selection_audit.csv", index=False)

    original = pd.read_csv(ORIGINAL_COMPACT_FEATURES)["feature"].tolist()
    comparison = pd.DataFrame(
        {
            "feature": sorted(set(selected) | set(original)),
        }
    )
    comparison["selected_by_week4_1"] = comparison["feature"].isin(selected)
    comparison["in_original_compact_15"] = comparison["feature"].isin(original)
    comparison["group"] = comparison["feature"].map(feature_group)
    comparison.to_csv(OUT / "selected_vs_original_compact_15.csv", index=False)

    metadata = {
        "candidate_data_sources": [str(NO_FFT_DATA), str(COMPACT_DATA)],
        "candidate_feature_count": len(features),
        "selected_feature_count": len(selected),
        "selection_method": "Kruskal-Wallis H ranking with greedy Spearman correlation filtering",
        "correlation_threshold": CORR_THRESHOLD,
        "available_fft_candidates": FFT_CANDIDATES,
        "note": (
            "The original full FFT candidate table is not available in this workspace. "
            "This selection uses the 66 no-FFT features plus the two FFT features "
            "available from the compact dataframe."
        ),
        "selected_features": selected,
        "overlap_with_original_compact_15": sorted(set(selected) & set(original)),
        "n_overlap_with_original_compact_15": len(set(selected) & set(original)),
    }
    (OUT / "feature_selection_metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print("Candidate feature count:", len(features))
    print("Selected feature count:", len(selected))
    print("Selected features:")
    for idx, feature in enumerate(selected, start=1):
        h_value = ranking.loc[ranking["feature"] == feature, "kruskal_h"].iloc[0]
        print(f"{idx:02d}. {feature} H={h_value:.4f} group={feature_group(feature)}")
    print("Overlap with original compact 15:", len(set(selected) & set(original)), "/ 15")


if __name__ == "__main__":
    main()

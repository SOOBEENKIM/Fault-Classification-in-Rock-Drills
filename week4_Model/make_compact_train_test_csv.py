from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = Path(__file__).resolve().parent / "df"
DATA_PATH = ROOT / "week3_EDA" / "features_all.csv"
TEST_INDIVIDUAL = 6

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


def main() -> None:
    OUT_DIR.mkdir(exist_ok=True)

    columns = ["individual", "label", *FEATURES]
    df = pd.read_csv(DATA_PATH, usecols=columns)
    df = df.replace([np.inf, -np.inf], np.nan).dropna(subset=columns)

    train_df = df[df["individual"] != TEST_INDIVIDUAL].copy()
    test_df = df[df["individual"] == TEST_INDIVIDUAL].copy()

    train_path = OUT_DIR / "train_compact_15_features_ind6_holdout.csv"
    test_path = OUT_DIR / "test_compact_15_features_ind6_holdout.csv"
    full_path = OUT_DIR / "full_compact_15_features_labeled.csv"
    feature_list_path = OUT_DIR / "compact_15_feature_list.csv"
    metadata_path = OUT_DIR / "dataset_metadata.json"

    train_df.to_csv(train_path, index=False)
    test_df.to_csv(test_path, index=False)
    df.to_csv(full_path, index=False)
    pd.DataFrame({"feature": FEATURES}).to_csv(feature_list_path, index=False)

    metadata = {
        "source": str(DATA_PATH.relative_to(ROOT)),
        "split_rule": f"test = individual {TEST_INDIVIDUAL}; train = all other labeled individuals",
        "feature_set": "compact_15_features",
        "n_features": len(FEATURES),
        "features": FEATURES,
        "columns": columns,
        "train_shape": list(train_df.shape),
        "test_shape": list(test_df.shape),
        "full_shape": list(df.shape),
        "train_individuals": sorted(map(int, train_df["individual"].unique())),
        "test_individuals": sorted(map(int, test_df["individual"].unique())),
        "labels": sorted(map(int, df["label"].unique())),
    }
    metadata_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")

    print("Saved:")
    print(train_path)
    print(test_path)
    print(full_path)
    print(feature_list_path)
    print(metadata_path)
    print("train_shape:", train_df.shape)
    print("test_shape:", test_df.shape)
    print("n_features:", len(FEATURES))


if __name__ == "__main__":
    main()

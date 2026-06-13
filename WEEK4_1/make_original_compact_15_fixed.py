from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "WEEK4_1" / "original_compact_15_fixed"

NO_FFT_DATA = ROOT / "WEEK4" / "no_fft_66" / "df" / "full_no_fft_all_features_labeled.csv"
COMPACT_DATA = ROOT / "WEEK4" / "compact_15" / "df" / "full_compact_15_features_labeled.csv"
COMPACT_FEATURES = ROOT / "WEEK4" / "compact_15" / "df" / "compact_15_feature_list.csv"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "df").mkdir(parents=True, exist_ok=True)

    no_fft = pd.read_csv(NO_FFT_DATA)
    compact = pd.read_csv(COMPACT_DATA)
    features = pd.read_csv(COMPACT_FEATURES)["feature"].tolist()

    id_cols = ["individual", "label"]
    if not no_fft[id_cols].equals(compact[id_cols]):
        raise ValueError("Input dataframes are not aligned by individual/label.")

    df = no_fft[id_cols].copy()
    for feature in features:
        if feature in no_fft.columns:
            df[feature] = no_fft[feature]
        elif feature in compact.columns:
            df[feature] = compact[feature]
        else:
            raise ValueError(f"Missing compact feature from both dataframes: {feature}")

    df.to_csv(OUT / "df" / "full_original_compact_15_fixed_labeled.csv", index=False)
    pd.DataFrame({"feature": features}).to_csv(
        OUT / "df" / "original_compact_15_feature_list.csv",
        index=False,
    )

    metadata = {
        "purpose": (
            "Run the WEEK4_1 dataframe construction path while fixing the feature set "
            "to the original EDA-based compact 15 features."
        ),
        "no_fft_data": str(NO_FFT_DATA),
        "compact_data": str(COMPACT_DATA),
        "feature_list_source": str(COMPACT_FEATURES),
        "n_features": len(features),
        "features": features,
    }
    (OUT / "fixed_feature_metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print("Wrote fixed compact 15 dataframe to", OUT / "df")
    print("n_features:", len(features))
    print("\n".join(features))


if __name__ == "__main__":
    main()

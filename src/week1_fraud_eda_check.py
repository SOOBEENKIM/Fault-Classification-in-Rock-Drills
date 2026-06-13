import json
from pathlib import Path
from typing import Optional

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "week1_fraud_eda"
OUT.mkdir(parents=True, exist_ok=True)


def load_data(name: str) -> pd.DataFrame:
    df = pd.read_csv(ROOT / name, index_col=0)
    df["trans_date_trans_time"] = pd.to_datetime(df["trans_date_trans_time"])
    df["dob"] = pd.to_datetime(df["dob"])
    df["age"] = (df["trans_date_trans_time"] - df["dob"]).dt.days / 365.25
    df["hour"] = df["trans_date_trans_time"].dt.hour
    df["dow"] = df["trans_date_trans_time"].dt.dayofweek
    df["month"] = df["trans_date_trans_time"].dt.month
    df["merchant_clean"] = df["merchant"].str.replace("fraud_", "", regex=False)
    df["merch_distance_km"] = haversine_km(
        df["lat"], df["long"], df["merch_lat"], df["merch_long"]
    )
    return df


def haversine_km(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    return 6371.0 * 2 * np.arcsin(np.sqrt(a))


def rate_table(df: pd.DataFrame, col: str, top_n: Optional[int] = None) -> pd.DataFrame:
    g = (
        df.groupby(col, observed=True)["is_fraud"]
        .agg(count="size", frauds="sum", fraud_rate="mean")
        .sort_values(["fraud_rate", "count"], ascending=[False, False])
    )
    if top_n:
        return g.head(top_n)
    return g


def main():
    train = load_data("fraudTrain.csv")
    test = load_data("fraudTest.csv")

    summary = {
        "train_shape": list(train.shape),
        "test_shape": list(test.shape),
        "train_period": [
            str(train["trans_date_trans_time"].min()),
            str(train["trans_date_trans_time"].max()),
        ],
        "test_period": [
            str(test["trans_date_trans_time"].min()),
            str(test["trans_date_trans_time"].max()),
        ],
        "train_fraud_count": int(train["is_fraud"].sum()),
        "test_fraud_count": int(test["is_fraud"].sum()),
        "train_fraud_rate": float(train["is_fraud"].mean()),
        "test_fraud_rate": float(test["is_fraud"].mean()),
        "train_unique_cards": int(train["cc_num"].nunique()),
        "test_unique_cards": int(test["cc_num"].nunique()),
        "train_unique_merchants": int(train["merchant_clean"].nunique()),
        "test_unique_merchants": int(test["merchant_clean"].nunique()),
        "missing_train": train.isna().sum()[lambda s: s > 0].to_dict(),
        "missing_test": test.isna().sum()[lambda s: s > 0].to_dict(),
    }

    category_train = rate_table(train, "category")
    category_test = rate_table(test, "category")
    hour_train = rate_table(train, "hour")
    state_train = rate_table(train, "state", top_n=15)
    job_train = rate_table(train, "job", top_n=15)

    numeric_cols = ["amt", "age", "city_pop", "merch_distance_km", "hour"]
    numeric_by_label = (
        train.groupby("is_fraud", observed=True)[numeric_cols]
        .agg(["count", "mean", "median", "std", "min", "max"])
        .round(4)
    )

    category_train.to_csv(OUT / "category_fraud_rate_train.csv")
    category_test.to_csv(OUT / "category_fraud_rate_test.csv")
    hour_train.to_csv(OUT / "hour_fraud_rate_train.csv")
    state_train.to_csv(OUT / "top_state_fraud_rate_train.csv")
    job_train.to_csv(OUT / "top_job_fraud_rate_train.csv")
    numeric_by_label.to_csv(OUT / "numeric_by_label_train.csv")
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    train["is_fraud"].value_counts().sort_index().plot(kind="bar", ax=axes[0, 0])
    axes[0, 0].set_title("Train label count")
    axes[0, 0].set_xlabel("is_fraud")
    axes[0, 0].set_ylabel("count")

    category_train.sort_values("fraud_rate")["fraud_rate"].plot(kind="barh", ax=axes[0, 1])
    axes[0, 1].set_title("Train fraud rate by category")
    axes[0, 1].set_xlabel("fraud rate")

    hour_train["fraud_rate"].plot(kind="line", marker="o", ax=axes[1, 0])
    axes[1, 0].set_title("Train fraud rate by hour")
    axes[1, 0].set_xlabel("hour")
    axes[1, 0].set_ylabel("fraud rate")

    train.assign(log_amt=np.log1p(train["amt"])).boxplot(
        column="log_amt", by="is_fraud", ax=axes[1, 1]
    )
    axes[1, 1].set_title("log1p(amount) by label")
    axes[1, 1].set_xlabel("is_fraud")
    axes[1, 1].set_ylabel("log1p(amt)")
    fig.suptitle("")
    plt.tight_layout()
    plt.savefig(OUT / "week1_fraud_eda_overview.png", bbox_inches="tight")

    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print("\nTop category fraud rates (train):")
    print(category_train.head(10).round(4))
    print("\nNumeric by label (train):")
    print(numeric_by_label)
    print(f"\nArtifacts written to: {OUT}")


if __name__ == "__main__":
    main()

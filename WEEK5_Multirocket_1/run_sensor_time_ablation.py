from __future__ import annotations

import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score


ROOT = Path(__file__).resolve().parents[1]
RUN_DIR = Path(__file__).resolve().parent
DATASET_PATH = ROOT / "WEEK5_DNN" / "inception_residual_loio" / "dataset_raw_residual_len256.npz"
OUT_DIR = RUN_DIR / "ablation_sensor_time"
INDIVIDUALS = [1, 2, 4, 5, 6]
N_CLASSES = 11


def load_dataset() -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    loaded = np.load(DATASET_PATH)
    return (
        loaded["x"].astype(np.float32),
        loaded["y"].astype(np.int64),
        loaded["groups"].astype(np.int64),
        loaded["channel_names"].astype(str).tolist(),
    )


def standardize_with_fold_model(x: np.ndarray, fold_model: dict[str, object]) -> np.ndarray:
    mean = np.asarray(fold_model["channel_mean"], dtype=np.float32).reshape(1, -1, 1)
    std = np.asarray(fold_model["channel_std"], dtype=np.float32).reshape(1, -1, 1)
    return ((x - mean) / std).astype(np.float32)


def make_channel_groups(channel_names: list[str]) -> dict[str, list[int]]:
    index = {name: i for i, name in enumerate(channel_names)}
    return {
        "mask_pin_raw+normal_diff": [index["pin"], index["pin_res"]],
        "mask_pdmp_raw+normal_diff": [index["pdmp"], index["pdmp_res"]],
        "mask_po_raw+normal_diff": [index["po"], index["po_res"]],
        "mask_all_raw_channels": [index["pin"], index["pdmp"], index["po"]],
        "mask_all_normal_diff_channels": [index["pin_res"], index["pdmp_res"], index["po_res"]],
    }


def build_ablation_specs(channel_names: list[str], length: int) -> list[dict[str, object]]:
    specs: list[dict[str, object]] = [
        {
            "kind": "baseline",
            "name": "baseline_no_mask",
            "description": "No masking",
            "channels": [],
            "start": None,
            "end": None,
        }
    ]

    for name, channels in make_channel_groups(channel_names).items():
        specs.append(
            {
                "kind": "sensor",
                "name": name,
                "description": name.replace("_", " "),
                "channels": channels,
                "start": 0,
                "end": length,
            }
        )

    windows = [
        ("mask_time_0_25pct_early", 0.00, 0.25, "Early 0-25%"),
        ("mask_time_25_50pct_rise_peak", 0.25, 0.50, "Rise/peak 25-50%"),
        ("mask_time_50_75pct_decay", 0.50, 0.75, "Decay 50-75%"),
        ("mask_time_75_100pct_late_drop", 0.75, 1.00, "Late/drop 75-100%"),
    ]
    for name, start_frac, end_frac, description in windows:
        specs.append(
            {
                "kind": "time",
                "name": name,
                "description": description,
                "channels": list(range(len(channel_names))),
                "start": int(round(length * start_frac)),
                "end": int(round(length * end_frac)),
            }
        )

    sensor_groups = make_channel_groups(channel_names)
    for sensor_name, channels in sensor_groups.items():
        short = sensor_name.replace("mask_", "").replace("_raw+normal_diff", "")
        for window_name, start_frac, end_frac, window_desc in windows:
            specs.append(
                {
                    "kind": "sensor_time",
                    "name": f"{window_name}_{short}",
                    "description": f"{window_desc}, {short}",
                    "channels": channels,
                    "start": int(round(length * start_frac)),
                    "end": int(round(length * end_frac)),
                }
            )
    return specs


def apply_mask(x_std: np.ndarray, spec: dict[str, object]) -> np.ndarray:
    if spec["kind"] == "baseline":
        return x_std
    masked = x_std.copy()
    channels = spec["channels"]
    start = spec["start"]
    end = spec["end"]
    assert isinstance(channels, list)
    assert isinstance(start, int)
    assert isinstance(end, int)
    # Zero is the training mean after fold standardization, so this hides the selected signal.
    masked[:, channels, start:end] = 0.0
    return masked


def evaluate_spec(
    spec: dict[str, object],
    x: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
) -> tuple[list[dict[str, float | int | str]], np.ndarray, np.ndarray]:
    rows: list[dict[str, float | int | str]] = []
    all_true = []
    all_pred = []

    for heldout in INDIVIDUALS:
        fold_model = joblib.load(RUN_DIR / f"fold_ind{heldout}" / "model.joblib")
        test_idx = np.where(groups == heldout)[0]
        x_test_std = standardize_with_fold_model(x[test_idx], fold_model)
        x_masked = apply_mask(x_test_std, spec)
        x_features = fold_model["transformer"].transform(x_masked)
        pred = fold_model["classifier"].predict(x_features)
        true = y[test_idx]

        all_true.append(true)
        all_pred.append(pred)
        rows.append(
            {
                "ablation": str(spec["name"]),
                "kind": str(spec["kind"]),
                "description": str(spec["description"]),
                "heldout_individual": heldout,
                "accuracy": float(accuracy_score(true, pred)),
                "macro_f1": float(f1_score(true, pred, average="macro")),
                "weighted_f1": float(f1_score(true, pred, average="weighted")),
            }
        )

    return rows, np.concatenate(all_true), np.concatenate(all_pred)


def save_barplot(df: pd.DataFrame, kind: str, filename: str, title: str) -> None:
    subset = df[df["kind"] == kind].sort_values("mean_macro_f1_drop", ascending=False)
    fig, ax = plt.subplots(figsize=(10, max(4.5, 0.35 * len(subset))))
    colors = ["#c0392b" if v > 0 else "#7f8c8d" for v in subset["mean_macro_f1_drop"]]
    ax.barh(subset["description"], subset["mean_macro_f1_drop"], color=colors)
    ax.invert_yaxis()
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Macro F1 drop vs baseline")
    ax.set_title(title)
    for y_pos, value in enumerate(subset["mean_macro_f1_drop"]):
        ax.text(value + 0.002, y_pos, f"{value:.3f}", va="center", fontsize=9)
    plt.tight_layout()
    plt.savefig(OUT_DIR / filename, dpi=220, bbox_inches="tight")
    plt.close()


def save_individual_heatmap(df: pd.DataFrame, kind: str, filename: str, title: str) -> None:
    subset = df[df["kind"] == kind].copy()
    pivot = subset.pivot_table(
        index="description",
        columns="heldout_individual",
        values="macro_f1_drop",
        aggfunc="mean",
    )
    pivot = pivot.loc[subset.groupby("description")["macro_f1_drop"].mean().sort_values(ascending=False).index]
    fig, ax = plt.subplots(figsize=(8, max(4, 0.35 * len(pivot))))
    im = ax.imshow(pivot.to_numpy(), cmap="Reds", aspect="auto", vmin=0)
    ax.set_xticks(np.arange(len(pivot.columns)))
    ax.set_xticklabels([f"Ind {i}" for i in pivot.columns])
    ax.set_yticks(np.arange(len(pivot.index)))
    ax.set_yticklabels(pivot.index)
    ax.set_title(title)
    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):
            ax.text(j, i, f"{pivot.iloc[i, j]:.2f}", ha="center", va="center", fontsize=8)
    fig.colorbar(im, ax=ax, fraction=0.04, pad=0.03, label="Macro F1 drop")
    plt.tight_layout()
    plt.savefig(OUT_DIR / filename, dpi=220, bbox_inches="tight")
    plt.close()


def save_confusion_for_top_ablation(y_true: np.ndarray, y_pred: np.ndarray, filename: str, title: str) -> None:
    cm = confusion_matrix(y_true, y_pred, labels=list(range(N_CLASSES)))
    row_sum = cm.sum(axis=1, keepdims=True)
    norm = np.divide(cm, row_sum, out=np.zeros_like(cm, dtype=float), where=row_sum != 0)
    fig, ax = plt.subplots(figsize=(7, 6.2))
    im = ax.imshow(norm, cmap="YlGnBu", vmin=0, vmax=1)
    ticks = np.arange(N_CLASSES)
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xticklabels([f"C{i}" for i in range(1, N_CLASSES + 1)], rotation=45)
    ax.set_yticklabels([f"C{i}" for i in range(1, N_CLASSES + 1)])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    plt.tight_layout()
    plt.savefig(OUT_DIR / filename, dpi=220, bbox_inches="tight")
    plt.close()


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    x, y, groups, channel_names = load_dataset()
    specs = build_ablation_specs(channel_names, x.shape[2])

    all_rows: list[dict[str, float | int | str]] = []
    predictions: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for spec in specs:
        print(f"Evaluating {spec['name']}")
        rows, y_true, y_pred = evaluate_spec(spec, x, y, groups)
        all_rows.extend(rows)
        predictions[str(spec["name"])] = (y_true, y_pred)

    fold_df = pd.DataFrame(all_rows)
    baseline = fold_df[fold_df["ablation"] == "baseline_no_mask"][
        ["heldout_individual", "macro_f1", "accuracy", "weighted_f1"]
    ].rename(
        columns={
            "macro_f1": "baseline_macro_f1",
            "accuracy": "baseline_accuracy",
            "weighted_f1": "baseline_weighted_f1",
        }
    )
    fold_df = fold_df.merge(baseline, on="heldout_individual", how="left")
    fold_df["macro_f1_drop"] = fold_df["baseline_macro_f1"] - fold_df["macro_f1"]
    fold_df["accuracy_drop"] = fold_df["baseline_accuracy"] - fold_df["accuracy"]
    fold_df["weighted_f1_drop"] = fold_df["baseline_weighted_f1"] - fold_df["weighted_f1"]
    fold_df.to_csv(OUT_DIR / "ablation_by_fold.csv", index=False)

    summary = (
        fold_df.groupby(["ablation", "kind", "description"], as_index=False)
        .agg(
            mean_macro_f1=("macro_f1", "mean"),
            mean_accuracy=("accuracy", "mean"),
            mean_weighted_f1=("weighted_f1", "mean"),
            mean_macro_f1_drop=("macro_f1_drop", "mean"),
            max_macro_f1_drop=("macro_f1_drop", "max"),
        )
        .sort_values("mean_macro_f1_drop", ascending=False)
    )
    summary.to_csv(OUT_DIR / "ablation_summary.csv", index=False)

    save_barplot(summary, "sensor", "fig01_sensor_ablation_macro_f1_drop.png", "Sensor Ablation: Macro F1 Drop")
    save_barplot(summary, "time", "fig02_time_window_ablation_macro_f1_drop.png", "Time-window Ablation: Macro F1 Drop")
    top_sensor_time = summary[summary["kind"] == "sensor_time"].head(12)
    fig, ax = plt.subplots(figsize=(10, 5.2))
    ax.barh(top_sensor_time["description"], top_sensor_time["mean_macro_f1_drop"], color="#8e44ad")
    ax.invert_yaxis()
    ax.set_xlabel("Macro F1 drop vs baseline")
    ax.set_title("Top Sensor x Time-window Ablations")
    for y_pos, value in enumerate(top_sensor_time["mean_macro_f1_drop"]):
        ax.text(value + 0.002, y_pos, f"{value:.3f}", va="center", fontsize=9)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "fig03_top_sensor_time_ablation_macro_f1_drop.png", dpi=220, bbox_inches="tight")
    plt.close()

    save_individual_heatmap(fold_df, "sensor", "fig04_sensor_ablation_by_individual.png", "Sensor Ablation by Held-out Individual")
    save_individual_heatmap(fold_df, "time", "fig05_time_window_ablation_by_individual.png", "Time-window Ablation by Held-out Individual")

    top_ablation = summary.iloc[0]["ablation"]
    top_true, top_pred = predictions[str(top_ablation)]
    save_confusion_for_top_ablation(
        top_true,
        top_pred,
        "fig06_top_ablation_confusion_matrix.png",
        f"Confusion Matrix after {summary.iloc[0]['description']}",
    )

    top_rows = summary.head(10)[
        ["ablation", "kind", "description", "mean_macro_f1", "mean_macro_f1_drop"]
    ].to_dict(orient="records")
    metadata = {
        "run_dir": str(RUN_DIR),
        "dataset_path": str(DATASET_PATH),
        "channel_names": channel_names,
        "masking_rule": "Set selected fold-standardized values to zero, which equals the training mean.",
        "baseline_mean_macro_f1": float(
            summary.loc[summary["ablation"] == "baseline_no_mask", "mean_macro_f1"].iloc[0]
        ),
        "top_ablation_drops": top_rows,
    }
    (OUT_DIR / "ablation_metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    lines = [
        "# MultiRocket Sensor/Time-window Ablation Summary",
        "",
        f"- Baseline mean macro F1: {metadata['baseline_mean_macro_f1']:.4f}",
        "- Masking rule: selected fold-standardized values were set to zero, which corresponds to the training mean.",
        "- Larger macro F1 drop means the trained MultiRocket depended more on that sensor or time region.",
        "",
        "## Top drops",
        "",
        "| Rank | Ablation | Type | Mean Macro F1 | Drop |",
        "|---:|---|---|---:|---:|",
    ]
    for i, row in enumerate(top_rows, start=1):
        lines.append(
            f"| {i} | {row['description']} | {row['kind']} | "
            f"{row['mean_macro_f1']:.4f} | {row['mean_macro_f1_drop']:.4f} |"
        )
    (OUT_DIR / "ablation_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(summary.head(15).to_string(index=False))


if __name__ == "__main__":
    main()

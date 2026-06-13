from __future__ import annotations

import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, precision_recall_fscore_support


ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "WEEK5_HYBRID_SCREENING" / "feature_first_multirule"
FIG_DIR = OUT_DIR / "figures"
FEATURE_PATH = ROOT / "WEEK4" / "no_fft_66" / "df" / "full_no_fft_all_features_labeled.csv"
DATASET_PATH = ROOT / "WEEK5_DNN" / "inception_residual_loio" / "dataset_raw_residual_len256.npz"
ROCKET_DIR = ROOT / "WEEK5_ROCKET" / "multirocket500_raw_residual_loio"

INDIVIDUALS = [1, 2, 4, 5, 6]
N_CLASSES = 11

# Keep this intentionally small and physically interpretable. The rule search chooses only thresholds that
# are very high precision on train folds, so it behaves like a screening layer rather than a full classifier.
RULE_CANDIDATES = {
    2: ["cycle_len_ms"],  # C2: short cycle timing
    11: ["pdrop_pin"],  # C11: pressure drop behavior highlighted in EDA
}
MIN_TRAIN_PRECISION = 0.995
MIN_TRAIN_RECALL = 0.50


def standardize_with_fold_stats(x: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    return ((x - mean.reshape(1, -1, 1)) / std.reshape(1, -1, 1)).astype(np.float32)


def get_multirocket_predictions(x: np.ndarray, y: np.ndarray, groups: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    all_idx = []
    all_true = []
    all_pred = []
    for heldout in INDIVIDUALS:
        fold = joblib.load(ROCKET_DIR / f"fold_ind{heldout}" / "model.joblib")
        test_idx = np.where(groups == heldout)[0]
        x_test = standardize_with_fold_stats(x[test_idx], fold["channel_mean"], fold["channel_std"])
        features = fold["transformer"].transform(x_test)
        pred = fold["classifier"].predict(features).astype(np.int64)
        all_idx.append(test_idx)
        all_true.append(y[test_idx])
        all_pred.append(pred)
    idx = np.concatenate(all_idx)
    order = np.argsort(idx)
    return idx[order], np.concatenate(all_true)[order], np.concatenate(all_pred)[order]


def score_threshold(values: np.ndarray, y: np.ndarray, label: int, direction: str, threshold: float) -> dict[str, float]:
    if direction == "le":
        pred = values <= threshold
    elif direction == "ge":
        pred = values >= threshold
    else:
        raise ValueError(direction)
    true = y == label
    tp = int(np.sum(pred & true))
    fp = int(np.sum(pred & ~true))
    fn = int(np.sum(~pred & true))
    if tp + fp == 0:
        precision = 0.0
    else:
        precision = tp / (tp + fp)
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall + 1e-12)
    return {"precision": precision, "recall": recall, "f1": f1, "tp": tp, "fp": fp, "fn": fn}


def find_best_rule(feature_df: pd.DataFrame, train_idx: np.ndarray, label_one_based: int, feature: str) -> dict[str, object] | None:
    label = label_one_based - 1
    values = feature_df[feature].to_numpy(dtype=float)
    train_values = values[train_idx]
    train_y = feature_df["label"].to_numpy(dtype=np.int64)[train_idx] - 1
    candidates = np.unique(np.quantile(train_values, np.linspace(0.001, 0.999, 800)))

    best = None
    for direction in ["le", "ge"]:
        for threshold in candidates:
            scored = score_threshold(train_values, train_y, label, direction, float(threshold))
            if scored["precision"] < MIN_TRAIN_PRECISION or scored["recall"] < MIN_TRAIN_RECALL:
                continue
            row = {
                "label": label_one_based,
                "feature": feature,
                "direction": direction,
                "threshold": float(threshold),
                **scored,
            }
            if best is None or (row["recall"], row["precision"], row["f1"]) > (
                best["recall"],
                best["precision"],
                best["f1"],
            ):
                best = row
    return best


def learn_fold_rules(feature_df: pd.DataFrame, train_idx: np.ndarray) -> list[dict[str, object]]:
    rules = []
    for label, features in RULE_CANDIDATES.items():
        best_for_label = None
        for feature in features:
            rule = find_best_rule(feature_df, train_idx, label, feature)
            if rule is None:
                continue
            if best_for_label is None or (rule["recall"], rule["precision"], rule["f1"]) > (
                best_for_label["recall"],
                best_for_label["precision"],
                best_for_label["f1"],
            ):
                best_for_label = rule
        if best_for_label is not None:
            rules.append(best_for_label)
    # Apply higher precision rules first; if tied, higher recall first.
    return sorted(rules, key=lambda r: (r["precision"], r["recall"], r["f1"]), reverse=True)


def apply_rules(feature_df: pd.DataFrame, indices: np.ndarray, base_pred: np.ndarray, rules: list[dict[str, object]]) -> tuple[np.ndarray, np.ndarray]:
    pred = base_pred.copy()
    screened_by = np.full(len(indices), "", dtype=object)
    unresolved = np.ones(len(indices), dtype=bool)
    for rule in rules:
        values = feature_df.iloc[indices][rule["feature"]].to_numpy(dtype=float)
        if rule["direction"] == "le":
            hit = values <= rule["threshold"]
        else:
            hit = values >= rule["threshold"]
        hit = hit & unresolved
        pred[hit] = int(rule["label"]) - 1
        screened_by[hit] = f"C{rule['label']}:{rule['feature']}:{rule['direction']}:{rule['threshold']:.4g}"
        unresolved[hit] = False
    return pred, screened_by


def evaluate() -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray, np.ndarray]:
    feature_df = pd.read_csv(FEATURE_PATH)
    data = np.load(DATASET_PATH)
    x = data["x"].astype(np.float32)
    y = data["y"].astype(np.int64)
    groups = data["groups"].astype(np.int64)
    if not np.array_equal(feature_df["individual"].to_numpy(), groups):
        raise ValueError("Feature table individual order does not match waveform dataset.")
    if not np.array_equal(feature_df["label"].to_numpy(dtype=np.int64) - 1, y):
        raise ValueError("Feature table label order does not match waveform dataset.")

    pred_idx, true_ordered, rocket_pred = get_multirocket_predictions(x, y, groups)
    if not np.array_equal(pred_idx, np.arange(len(y))) or not np.array_equal(true_ordered, y):
        raise ValueError("MultiRocket predictions are not aligned with dataset order.")

    fold_rows = []
    rule_rows = []
    all_true = []
    all_hybrid = []
    all_rocket = []
    all_screened_by = []
    all_indices = []

    for heldout in INDIVIDUALS:
        train_idx = np.where(groups != heldout)[0]
        test_idx = np.where(groups == heldout)[0]
        rules = learn_fold_rules(feature_df, train_idx)
        hybrid_pred, screened_by = apply_rules(feature_df, test_idx, rocket_pred[test_idx], rules)

        true = y[test_idx]
        rocket = rocket_pred[test_idx]
        for rule in rules:
            values = feature_df.iloc[test_idx][rule["feature"]].to_numpy(dtype=float)
            if rule["direction"] == "le":
                hit = values <= rule["threshold"]
            else:
                hit = values >= rule["threshold"]
            true_label = true == int(rule["label"]) - 1
            p, r, f, _ = precision_recall_fscore_support(true_label, hit, labels=[True], zero_division=0)
            rule_rows.append(
                {
                    "heldout_individual": heldout,
                    **rule,
                    "test_precision": float(p[0]),
                    "test_recall": float(r[0]),
                    "test_f1": float(f[0]),
                    "n_screened_test": int(hit.sum()),
                    "n_true_label_test": int(true_label.sum()),
                    "false_screen_test": int(np.sum(hit & ~true_label)),
                }
            )

        fold_rows.append(
            {
                "heldout_individual": heldout,
                "n_rules": len(rules),
                "n_screened": int(np.sum(screened_by != "")),
                "rocket_accuracy": float(accuracy_score(true, rocket)),
                "hybrid_accuracy": float(accuracy_score(true, hybrid_pred)),
                "rocket_macro_f1": float(f1_score(true, rocket, average="macro")),
                "hybrid_macro_f1": float(f1_score(true, hybrid_pred, average="macro")),
                "macro_f1_delta": float(f1_score(true, hybrid_pred, average="macro") - f1_score(true, rocket, average="macro")),
            }
        )
        all_true.append(true)
        all_hybrid.append(hybrid_pred)
        all_rocket.append(rocket)
        all_screened_by.append(screened_by)
        all_indices.append(test_idx)

    metrics = pd.DataFrame(fold_rows)
    metrics.loc[len(metrics)] = {
        "heldout_individual": "mean",
        "n_rules": float(metrics["n_rules"].mean()),
        "n_screened": int(metrics["n_screened"].sum()),
        "rocket_accuracy": float(metrics["rocket_accuracy"].mean()),
        "hybrid_accuracy": float(metrics["hybrid_accuracy"].mean()),
        "rocket_macro_f1": float(metrics["rocket_macro_f1"].mean()),
        "hybrid_macro_f1": float(metrics["hybrid_macro_f1"].mean()),
        "macro_f1_delta": float(metrics["macro_f1_delta"].mean()),
    }
    rule_df = pd.DataFrame(rule_rows)
    return (
        metrics,
        rule_df,
        np.concatenate(all_true),
        np.concatenate(all_rocket),
        np.concatenate(all_hybrid),
    )


def save_confusion(y_true: np.ndarray, y_pred: np.ndarray, path: Path) -> None:
    cm = confusion_matrix(y_true, y_pred, labels=list(range(N_CLASSES)))
    pd.DataFrame(
        cm,
        index=[f"C{i}" for i in range(1, N_CLASSES + 1)],
        columns=[f"C{i}" for i in range(1, N_CLASSES + 1)],
    ).to_csv(path)


def plot_metrics(metrics: pd.DataFrame, rule_df: pd.DataFrame) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    folds = metrics[metrics["heldout_individual"] != "mean"].copy()
    x_pos = np.arange(len(folds))
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.bar(x_pos - 0.18, folds["rocket_macro_f1"], width=0.36, label="MultiRocket")
    ax.bar(x_pos + 0.18, folds["hybrid_macro_f1"], width=0.36, label="Feature-first + MultiRocket")
    ax.set_xticks(x_pos)
    ax.set_xticklabels([f"Ind {i}" for i in folds["heldout_individual"]])
    ax.set_ylim(0.90, 1.01)
    ax.set_ylabel("Macro F1")
    ax.set_title("LOIO Macro F1: Feature-first Screening Hybrid")
    ax.legend(frameon=False)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig01_macro_f1_comparison.png", dpi=220, bbox_inches="tight")
    plt.close()

    if not rule_df.empty:
        fig, ax = plt.subplots(figsize=(9, 4.8))
        labels = [f"Ind {r.heldout_individual} C{int(r.label)}" for r in rule_df.itertuples()]
        x = np.arange(len(rule_df))
        ax.bar(x - 0.18, rule_df["test_precision"], width=0.36, label="Precision")
        ax.bar(x + 0.18, rule_df["test_recall"], width=0.36, label="Recall")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=35, ha="right")
        ax.set_ylim(0, 1.05)
        ax.set_ylabel("Score")
        ax.set_title("Held-out Screening Rule Quality")
        ax.legend(frameon=False)
        plt.tight_layout()
        plt.savefig(FIG_DIR / "fig02_screening_rule_quality.png", dpi=220, bbox_inches="tight")
        plt.close()


def write_summary(metrics: pd.DataFrame, rule_df: pd.DataFrame) -> None:
    lines = [
        "# Feature-first Screening + MultiRocket",
        "",
        "논문 hybrid 구조를 참고하되, 여기서는 물리적으로 명확한 feature rule을 먼저 적용하고 나머지는 기존 MultiRocket 예측을 사용하는 feature-first 변형을 확인했다.",
        "",
        "Rule 후보는 C2의 `cycle_len_ms`, C11의 `pdrop_pin`으로 제한했다. 각 rule threshold는 held-out individual을 보지 않고 train individual에서만 선택했다.",
        "",
        "## LOIO Result",
        "",
        metrics.to_markdown(index=False, floatfmt=".4f"),
        "",
        "## Learned Screening Rules",
        "",
        (rule_df.to_markdown(index=False, floatfmt=".4f") if not rule_df.empty else "No rule satisfied the train precision/recall constraints."),
        "",
        "## Interpretation",
        "",
        "- Feature-first screening은 물리적으로 명확한 class를 먼저 걸러내는 구조라 논리적 근거는 있다.",
        "- 하지만 현재 MultiRocket이 C2/C11을 이미 잘 분류하기 때문에 전체 macro F1 개선은 제한적일 수 있다.",
        "- 성능 개선 목적보다는, 논문처럼 deep model의 취약 class를 특정 signal-processing step으로 보완하는 방향이 더 직접적이다.",
        "",
    ]
    (OUT_DIR / "feature_first_screening_summary.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    metrics, rule_df, y_true, rocket_pred, hybrid_pred = evaluate()
    metrics.to_csv(OUT_DIR / "feature_first_screening_loio_metrics.csv", index=False)
    rule_df.to_csv(OUT_DIR / "feature_first_screening_rules.csv", index=False)
    save_confusion(y_true, rocket_pred, OUT_DIR / "multirocket_oof_confusion_matrix.csv")
    save_confusion(y_true, hybrid_pred, OUT_DIR / "feature_first_hybrid_oof_confusion_matrix.csv")
    pd.DataFrame(
        classification_report(
            y_true,
            hybrid_pred,
            labels=list(range(N_CLASSES)),
            target_names=[f"C{i}" for i in range(1, N_CLASSES + 1)],
            output_dict=True,
            zero_division=0,
        )
    ).transpose().to_csv(OUT_DIR / "feature_first_hybrid_classification_report.csv")
    metadata = {
        "base_model": str(ROCKET_DIR),
        "feature_path": str(FEATURE_PATH),
        "rule_candidates": RULE_CANDIDATES,
        "min_train_precision": MIN_TRAIN_PRECISION,
        "min_train_recall": MIN_TRAIN_RECALL,
    }
    (OUT_DIR / "feature_first_screening_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    plot_metrics(metrics, rule_df)
    write_summary(metrics, rule_df)
    print("Saved feature-first screening outputs to", OUT_DIR)
    print(metrics.to_string(index=False))
    print(rule_df.to_string(index=False))


if __name__ == "__main__":
    main()

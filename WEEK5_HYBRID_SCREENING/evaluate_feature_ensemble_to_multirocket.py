from __future__ import annotations

import json
from pathlib import Path

import joblib
import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC


ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "WEEK5_HYBRID_SCREENING" / "feature_ensemble_to_multirocket"
FIG_DIR = OUT_DIR / "figures"
FEATURE_PATH = ROOT / "WEEK4" / "no_fft_66" / "df" / "full_no_fft_all_features_labeled.csv"
DATASET_PATH = ROOT / "WEEK5_DNN" / "inception_residual_loio" / "dataset_raw_residual_len256.npz"
ROCKET_DIR = ROOT / "WEEK5_ROCKET" / "multirocket500_raw_residual_loio"

INDIVIDUALS = [1, 2, 4, 5, 6]
N_CLASSES = 11
SEED = 42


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


def make_models() -> dict[str, object]:
    return {
        "svm": make_pipeline(
            StandardScaler(),
            LinearSVC(
                C=1.0,
                class_weight="balanced",
                max_iter=20000,
                random_state=SEED,
                dual="auto",
            ),
        ),
        "rf": RandomForestClassifier(
            n_estimators=80,
            max_features="sqrt",
            min_samples_leaf=1,
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=SEED,
        ),
        "lightgbm": lgb.LGBMClassifier(
            objective="multiclass",
            num_class=N_CLASSES,
            n_estimators=30,
            learning_rate=0.10,
            num_leaves=15,
            max_depth=6,
            max_bin=63,
            subsample=0.9,
            colsample_bytree=0.9,
            class_weight="balanced",
            random_state=SEED,
            n_jobs=4,
            force_col_wise=True,
            verbosity=-1,
        ),
    }


def unanimous_vote(preds: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    stacked = np.vstack([preds[name] for name in ["svm", "rf", "lightgbm"]])
    unanimous = np.all(stacked == stacked[0:1], axis=0)
    voted = stacked[0].copy()
    return voted.astype(np.int64), unanimous


def save_confusion(y_true: np.ndarray, y_pred: np.ndarray, path: Path) -> None:
    cm = confusion_matrix(y_true, y_pred, labels=list(range(N_CLASSES)))
    pd.DataFrame(
        cm,
        index=[f"C{i}" for i in range(1, N_CLASSES + 1)],
        columns=[f"C{i}" for i in range(1, N_CLASSES + 1)],
    ).to_csv(path)


def run() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    feature_df = pd.read_csv(FEATURE_PATH)
    data = np.load(DATASET_PATH)
    x_wave = data["x"].astype(np.float32)
    y = data["y"].astype(np.int64)
    groups = data["groups"].astype(np.int64)

    if not np.array_equal(feature_df["individual"].to_numpy(), groups):
        raise ValueError("Feature table individual order does not match waveform dataset.")
    if not np.array_equal(feature_df["label"].to_numpy(dtype=np.int64) - 1, y):
        raise ValueError("Feature table label order does not match waveform dataset.")

    pred_idx, true_ordered, rocket_pred = get_multirocket_predictions(x_wave, y, groups)
    if not np.array_equal(pred_idx, np.arange(len(y))) or not np.array_equal(true_ordered, y):
        raise ValueError("MultiRocket predictions are not aligned with dataset order.")

    feature_cols = [c for c in feature_df.columns if c not in {"individual", "label"}]
    x_features = feature_df[feature_cols].to_numpy(dtype=float)

    fold_rows = []
    class_rows = []
    pred_rows = []
    all_true = []
    all_rocket = []
    all_hybrid = []
    all_ensemble = []

    for heldout in INDIVIDUALS:
        print(f"[fold {heldout}] training feature ensemble...", flush=True)
        train_idx = np.where(groups != heldout)[0]
        test_idx = np.where(groups == heldout)[0]
        true = y[test_idx]
        models = make_models()
        fold_preds = {}
        for name, model in models.items():
            print(f"[fold {heldout}] fit {name}", flush=True)
            model.fit(x_features[train_idx], y[train_idx])
            fold_preds[name] = model.predict(x_features[test_idx]).astype(np.int64)
        print(f"[fold {heldout}] evaluate", flush=True)

        ensemble_pred, unanimous = unanimous_vote(fold_preds)
        hybrid_pred = rocket_pred[test_idx].copy()
        hybrid_pred[unanimous] = ensemble_pred[unanimous]

        all_true.append(true)
        all_rocket.append(rocket_pred[test_idx])
        all_hybrid.append(hybrid_pred)
        all_ensemble.append(ensemble_pred)

        accepted_acc = float(accuracy_score(true[unanimous], ensemble_pred[unanimous])) if unanimous.any() else np.nan
        fold_rows.append(
            {
                "heldout_individual": heldout,
                "n_test": int(len(test_idx)),
                "n_unanimous_feature_accept": int(unanimous.sum()),
                "feature_accept_coverage": float(unanimous.mean()),
                "feature_unanimous_accuracy": accepted_acc,
                "svm_accuracy": float(accuracy_score(true, fold_preds["svm"])),
                "rf_accuracy": float(accuracy_score(true, fold_preds["rf"])),
                "lightgbm_accuracy": float(accuracy_score(true, fold_preds["lightgbm"])),
                "feature_ensemble_accuracy": float(accuracy_score(true, ensemble_pred)),
                "feature_ensemble_macro_f1": float(f1_score(true, ensemble_pred, average="macro")),
                "rocket_accuracy": float(accuracy_score(true, rocket_pred[test_idx])),
                "rocket_macro_f1": float(f1_score(true, rocket_pred[test_idx], average="macro")),
                "hybrid_accuracy": float(accuracy_score(true, hybrid_pred)),
                "hybrid_macro_f1": float(f1_score(true, hybrid_pred, average="macro")),
                "hybrid_delta_vs_rocket": float(
                    f1_score(true, hybrid_pred, average="macro")
                    - f1_score(true, rocket_pred[test_idx], average="macro")
                ),
            }
        )
        for cls in range(N_CLASSES):
            cls_mask = true == cls
            accepted_cls = unanimous & cls_mask
            class_rows.append(
                {
                    "heldout_individual": heldout,
                    "class": f"C{cls + 1}",
                    "n_class": int(cls_mask.sum()),
                    "n_unanimous_accept": int(accepted_cls.sum()),
                    "accept_coverage": float(accepted_cls.sum() / cls_mask.sum()) if cls_mask.sum() else 0.0,
                    "unanimous_accuracy": float(accuracy_score(true[accepted_cls], ensemble_pred[accepted_cls]))
                    if accepted_cls.any()
                    else np.nan,
                    "rocket_class_accuracy": float(accuracy_score(true[cls_mask], rocket_pred[test_idx][cls_mask]))
                    if cls_mask.any()
                    else np.nan,
                    "hybrid_class_accuracy": float(accuracy_score(true[cls_mask], hybrid_pred[cls_mask]))
                    if cls_mask.any()
                    else np.nan,
                }
            )
        pred_rows.append(
            pd.DataFrame(
                {
                    "sample_index": test_idx,
                    "heldout_individual": heldout,
                    "true_label": true + 1,
                    "svm_pred": fold_preds["svm"] + 1,
                    "rf_pred": fold_preds["rf"] + 1,
                    "lightgbm_pred": fold_preds["lightgbm"] + 1,
                    "feature_unanimous": unanimous,
                    "feature_ensemble_pred": ensemble_pred + 1,
                    "multirocket_pred": rocket_pred[test_idx] + 1,
                    "hybrid_pred": hybrid_pred + 1,
                }
            )
        )

    fold_df = pd.DataFrame(fold_rows)
    fold_df.loc[len(fold_df)] = {
        "heldout_individual": "mean",
        "n_test": int(fold_df["n_test"].sum()),
        "n_unanimous_feature_accept": int(fold_df["n_unanimous_feature_accept"].sum()),
        "feature_accept_coverage": float(fold_df["feature_accept_coverage"].mean()),
        "feature_unanimous_accuracy": float(fold_df["feature_unanimous_accuracy"].mean()),
        "svm_accuracy": float(fold_df["svm_accuracy"].mean()),
        "rf_accuracy": float(fold_df["rf_accuracy"].mean()),
        "lightgbm_accuracy": float(fold_df["lightgbm_accuracy"].mean()),
        "feature_ensemble_accuracy": float(fold_df["feature_ensemble_accuracy"].mean()),
        "feature_ensemble_macro_f1": float(fold_df["feature_ensemble_macro_f1"].mean()),
        "rocket_accuracy": float(fold_df["rocket_accuracy"].mean()),
        "rocket_macro_f1": float(fold_df["rocket_macro_f1"].mean()),
        "hybrid_accuracy": float(fold_df["hybrid_accuracy"].mean()),
        "hybrid_macro_f1": float(fold_df["hybrid_macro_f1"].mean()),
        "hybrid_delta_vs_rocket": float(fold_df["hybrid_delta_vs_rocket"].mean()),
    }

    y_true_all = np.concatenate(all_true)
    rocket_all = np.concatenate(all_rocket)
    hybrid_all = np.concatenate(all_hybrid)
    ensemble_all = np.concatenate(all_ensemble)
    save_confusion(y_true_all, rocket_all, OUT_DIR / "multirocket_oof_confusion_matrix.csv")
    save_confusion(y_true_all, ensemble_all, OUT_DIR / "feature_ensemble_oof_confusion_matrix.csv")
    save_confusion(y_true_all, hybrid_all, OUT_DIR / "hybrid_oof_confusion_matrix.csv")
    for name, pred in [
        ("feature_ensemble", ensemble_all),
        ("hybrid", hybrid_all),
        ("multirocket", rocket_all),
    ]:
        pd.DataFrame(
            classification_report(
                y_true_all,
                pred,
                labels=list(range(N_CLASSES)),
                target_names=[f"C{i}" for i in range(1, N_CLASSES + 1)],
                output_dict=True,
                zero_division=0,
            )
        ).transpose().to_csv(OUT_DIR / f"{name}_classification_report.csv")

    pred_df = pd.concat(pred_rows, ignore_index=True)
    return fold_df, pd.DataFrame(class_rows), pred_df


def plot_results(fold_df: pd.DataFrame, class_df: pd.DataFrame) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    folds = fold_df[fold_df["heldout_individual"] != "mean"].copy()
    x = np.arange(len(folds))
    width = 0.28
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(x - width, folds["feature_ensemble_macro_f1"], width=width, label="Feature ensemble")
    ax.bar(x, folds["rocket_macro_f1"], width=width, label="MultiRocket")
    ax.bar(x + width, folds["hybrid_macro_f1"], width=width, label="Unanimous feature -> MultiRocket")
    ax.set_xticks(x)
    ax.set_xticklabels([f"Ind {i}" for i in folds["heldout_individual"]])
    ax.set_ylim(0.50, 1.02)
    ax.set_ylabel("Macro F1")
    ax.set_title("Feature Ensemble Unanimous Cascade")
    ax.legend(frameon=False)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig01_macro_f1_comparison.png", dpi=220, bbox_inches="tight")
    plt.close()

    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.bar(x - 0.18, folds["feature_accept_coverage"], width=0.36, label="Coverage")
    ax.bar(x + 0.18, folds["feature_unanimous_accuracy"], width=0.36, label="Accepted accuracy")
    ax.set_xticks(x)
    ax.set_xticklabels([f"Ind {i}" for i in folds["heldout_individual"]])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title("Feature Ensemble Unanimous Region")
    ax.legend(frameon=False)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig02_unanimous_coverage_accuracy.png", dpi=220, bbox_inches="tight")
    plt.close()

    class_mean = (
        class_df.groupby("class", as_index=False)
        .agg({"accept_coverage": "mean", "unanimous_accuracy": "mean", "rocket_class_accuracy": "mean"})
        .sort_values("class", key=lambda s: s.str.extract(r"(\d+)")[0].astype(int))
    )
    fig, ax = plt.subplots(figsize=(9, 5))
    cls_x = np.arange(len(class_mean))
    ax.bar(cls_x - 0.18, class_mean["accept_coverage"], width=0.36, label="Mean coverage")
    ax.bar(cls_x + 0.18, class_mean["unanimous_accuracy"], width=0.36, label="Mean accepted accuracy")
    ax.set_xticks(cls_x)
    ax.set_xticklabels(class_mean["class"])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title("Unanimous Feature Ensemble by Class")
    ax.legend(frameon=False)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig03_class_unanimous_behavior.png", dpi=220, bbox_inches="tight")
    plt.close()


def write_summary(fold_df: pd.DataFrame, class_df: pd.DataFrame) -> None:
    class_mean = (
        class_df.groupby("class", as_index=False)
        .agg({"accept_coverage": "mean", "unanimous_accuracy": "mean", "rocket_class_accuracy": "mean", "hybrid_class_accuracy": "mean"})
        .sort_values("class", key=lambda s: s.str.extract(r"(\d+)")[0].astype(int))
    )
    lines = [
        "# Feature Ensemble -> MultiRocket",
        "",
        "팀원 A가 제안한 feature-first 구조를 MultiRocket 2단계 모델로 바꿔 실험했다.",
        "",
        "- 1단계 feature model: LinearSVM + RandomForest + LightGBM",
        "- 1단계 확정 조건: 세 모델 예측이 만장일치인 sample만 feature ensemble 결과로 확정",
        "- 2단계 fallback: 만장일치가 아닌 sample은 MultiRocket 예측 사용",
        "- Feature input: `full_no_fft_all_features_labeled.csv`",
        "- Waveform input: raw + 정상 상태 기준 파형 대비 차이 신호를 사용한 기존 MultiRocket",
        "",
        "## LOIO Result",
        "",
        fold_df.to_markdown(index=False, floatfmt=".4f"),
        "",
        "## Class-wise Unanimous Behavior",
        "",
        class_mean.to_markdown(index=False, floatfmt=".4f"),
        "",
        "## Interpretation",
        "",
        "- SVM 단일 cascade보다 보수적인 방식이라 feature 단계에서 확정하는 sample은 줄어들고 안정성은 올라갈 수 있다.",
        "- 하지만 feature ensemble 만장일치 sample이 MultiRocket보다 더 정확해야 전체 성능이 개선된다.",
        "- LOIO에서 feature가 individual shift를 타면, 만장일치 조건이어도 held-out individual에서 오분류가 생길 수 있다.",
        "",
    ]
    (OUT_DIR / "feature_ensemble_to_multirocket_summary.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fold_df, class_df, pred_df = run()
    fold_df.to_csv(OUT_DIR / "feature_ensemble_to_multirocket_loio_metrics.csv", index=False)
    class_df.to_csv(OUT_DIR / "feature_ensemble_classwise_unanimous_metrics.csv", index=False)
    pred_df.to_csv(OUT_DIR / "sample_level_predictions.csv", index=False)
    metadata = {
        "feature_path": str(FEATURE_PATH),
        "second_stage_model": str(ROCKET_DIR),
        "first_stage_models": ["LinearSVM", "RandomForest", "LightGBM"],
        "decision_rule": "if all first-stage models agree, accept feature ensemble prediction; otherwise use MultiRocket prediction",
        "lightgbm_version": lgb.__version__,
    }
    (OUT_DIR / "feature_ensemble_to_multirocket_metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    plot_results(fold_df, class_df)
    write_summary(fold_df, class_df)
    print("Saved feature ensemble -> MultiRocket outputs to", OUT_DIR)
    print(fold_df.to_string(index=False))


if __name__ == "__main__":
    main()

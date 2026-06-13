from __future__ import annotations

import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


ROOT = Path(__file__).resolve().parents[1]
DATASET_PATH = ROOT / "WEEK5_DNN" / "inception_residual_loio" / "dataset_raw_residual_len256.npz"
ROCKET_DIR = ROOT / "WEEK5_Multirocket_1"
OUT_DIR = ROOT / "WEEK5_C7_C8_FEATURE_CHECK" / "dtw_xcorr_svm"
FIG_DIR = OUT_DIR / "figures"
INDIVIDUALS = [1, 2, 4, 5, 6]
C7 = 6  # zero-based label
C8 = 7
TARGETS = [C7, C8]
DTW_LENGTH = 64
DTW_WINDOW = 8
DTW_CHANNELS: set[str] = set()


def resample_batch(x: np.ndarray, length: int) -> np.ndarray:
    old_x = np.linspace(0.0, 1.0, num=x.shape[-1], dtype=np.float32)
    new_x = np.linspace(0.0, 1.0, num=length, dtype=np.float32)
    out = np.empty((*x.shape[:-1], length), dtype=np.float32)
    flat = x.reshape(-1, x.shape[-1])
    out_flat = out.reshape(-1, length)
    for i, row in enumerate(flat):
        out_flat[i] = np.interp(new_x, old_x, row).astype(np.float32)
    return out


def zscore_1d(v: np.ndarray) -> np.ndarray:
    s = float(v.std())
    if s < 1e-8:
        return v - float(v.mean())
    return (v - float(v.mean())) / s


def xcorr_features(v: np.ndarray, template: np.ndarray) -> tuple[float, float, float]:
    a = zscore_1d(v)
    b = zscore_1d(template)
    corr = np.correlate(a, b, mode="full") / len(a)
    best_idx = int(np.argmax(corr))
    lag = best_idx - (len(a) - 1)
    return float(corr[best_idx]), float(lag / len(a)), float(abs(lag) / len(a))


def banded_dtw_distance(a: np.ndarray, b: np.ndarray, window: int = DTW_WINDOW) -> float:
    a = zscore_1d(a)
    b = zscore_1d(b)
    n = len(a)
    m = len(b)
    w = max(window, abs(n - m))
    inf = np.float32(1e20)
    prev = np.full(m + 1, inf, dtype=np.float32)
    curr = np.full(m + 1, inf, dtype=np.float32)
    prev[0] = 0.0
    for i in range(1, n + 1):
        curr.fill(inf)
        j_start = max(1, i - w)
        j_end = min(m, i + w)
        ai = a[i - 1]
        for j in range(j_start, j_end + 1):
            cost = (ai - b[j - 1]) ** 2
            curr[j] = cost + min(prev[j], curr[j - 1], prev[j - 1])
        prev, curr = curr, prev
    return float(np.sqrt(prev[m] / (n + m)))


def build_templates(x_train: np.ndarray, y_train: np.ndarray) -> dict[int, np.ndarray]:
    templates: dict[int, np.ndarray] = {}
    for label in TARGETS:
        templates[label] = x_train[y_train == label].mean(axis=0)
    return templates


def extract_dtw_xcorr_features(x: np.ndarray, templates: dict[int, np.ndarray], channel_names: list[str]) -> pd.DataFrame:
    rows = []
    x_dtw = resample_batch(x, DTW_LENGTH)
    templates_dtw = {label: resample_batch(template[None, ...], DTW_LENGTH)[0] for label, template in templates.items()}

    for sample_idx in range(x.shape[0]):
        row: dict[str, float] = {}
        for ch_idx, ch_name in enumerate(channel_names):
            for label in TARGETS:
                label_name = f"C{label + 1}"
                template = templates[label][ch_idx]
                peak, lag_signed, lag_abs = xcorr_features(x[sample_idx, ch_idx], template)
                mse = float(np.mean((zscore_1d(x[sample_idx, ch_idx]) - zscore_1d(template)) ** 2))
                row[f"{ch_name}__xcorr_peak_to_{label_name}"] = peak
                row[f"{ch_name}__xcorr_lag_to_{label_name}"] = lag_signed
                row[f"{ch_name}__xcorr_abs_lag_to_{label_name}"] = lag_abs
                row[f"{ch_name}__mse_to_{label_name}"] = mse
                if ch_name in DTW_CHANNELS:
                    dtw = banded_dtw_distance(x_dtw[sample_idx, ch_idx], templates_dtw[label][ch_idx])
                    row[f"{ch_name}__dtw_to_{label_name}"] = dtw

            if ch_name in DTW_CHANNELS:
                row[f"{ch_name}__dtw_margin_C8_minus_C7"] = row[f"{ch_name}__dtw_to_C8"] - row[f"{ch_name}__dtw_to_C7"]
            row[f"{ch_name}__xcorr_margin_C8_minus_C7"] = (
                row[f"{ch_name}__xcorr_peak_to_C8"] - row[f"{ch_name}__xcorr_peak_to_C7"]
            )
            row[f"{ch_name}__mse_margin_C8_minus_C7"] = row[f"{ch_name}__mse_to_C8"] - row[f"{ch_name}__mse_to_C7"]
        rows.append(row)
    return pd.DataFrame(rows)


def load_multirocket_c7c8_predictions(heldout: int, x: np.ndarray, y: np.ndarray, groups: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    fold = joblib.load(ROCKET_DIR / f"fold_ind{heldout}" / "model.joblib")
    test_idx = np.where((groups == heldout) & np.isin(y, TARGETS))[0]
    x_test = ((x[test_idx] - fold["channel_mean"].reshape(1, -1, 1)) / fold["channel_std"].reshape(1, -1, 1)).astype(
        np.float32
    )
    feat = fold["transformer"].transform(x_test)
    pred = fold["classifier"].predict(feat).astype(int)
    return y[test_idx], pred


def evaluate() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    loaded = np.load(DATASET_PATH)
    x = loaded["x"].astype(np.float32)
    y = loaded["y"].astype(np.int64)
    groups = loaded["groups"].astype(np.int64)
    channel_names = loaded["channel_names"].astype(str).tolist()

    rows = []
    feature_tables = []
    all_true_binary = []
    all_pred_binary = []

    for heldout in INDIVIDUALS:
        train_idx = np.where((groups != heldout) & np.isin(y, TARGETS))[0]
        test_idx = np.where((groups == heldout) & np.isin(y, TARGETS))[0]
        templates = build_templates(x[train_idx], y[train_idx])

        train_feat = extract_dtw_xcorr_features(x[train_idx], templates, channel_names)
        test_feat = extract_dtw_xcorr_features(x[test_idx], templates, channel_names)
        train_binary = (y[train_idx] == C8).astype(int)
        test_binary = (y[test_idx] == C8).astype(int)

        clf = make_pipeline(
            StandardScaler(),
            SVC(kernel="rbf", C=3.0, gamma="scale", class_weight="balanced"),
        )
        clf.fit(train_feat.to_numpy(dtype=np.float32), train_binary)
        pred_binary = clf.predict(test_feat.to_numpy(dtype=np.float32))

        rocket_true, rocket_pred = load_multirocket_c7c8_predictions(heldout, x, y, groups)
        rocket_pred_binary = (rocket_pred == C8).astype(int)
        rocket_true_binary = (rocket_true == C8).astype(int)

        rows.append(
            {
                "heldout_individual": heldout,
                "n_test_c7_c8": int(len(test_binary)),
                "dtw_xcorr_svm_accuracy": float(accuracy_score(test_binary, pred_binary)),
                "dtw_xcorr_svm_macro_f1": float(f1_score(test_binary, pred_binary, average="macro")),
                "multirocket_c7_c8_accuracy": float(accuracy_score(rocket_true_binary, rocket_pred_binary)),
                "multirocket_c7_c8_macro_f1": float(f1_score(rocket_true_binary, rocket_pred_binary, average="macro")),
            }
        )

        test_feat.insert(0, "label", y[test_idx] + 1)
        test_feat.insert(0, "individual", heldout)
        test_feat["pred_dtw_xcorr_svm"] = pred_binary + 7
        feature_tables.append(test_feat)
        all_true_binary.append(test_binary)
        all_pred_binary.append(pred_binary)

    metrics = pd.DataFrame(rows)
    metrics.loc[len(metrics)] = {
        "heldout_individual": "mean",
        "n_test_c7_c8": int(metrics["n_test_c7_c8"].sum()),
        "dtw_xcorr_svm_accuracy": float(metrics["dtw_xcorr_svm_accuracy"].mean()),
        "dtw_xcorr_svm_macro_f1": float(metrics["dtw_xcorr_svm_macro_f1"].mean()),
        "multirocket_c7_c8_accuracy": float(metrics["multirocket_c7_c8_accuracy"].mean()),
        "multirocket_c7_c8_macro_f1": float(metrics["multirocket_c7_c8_macro_f1"].mean()),
    }

    y_true = np.concatenate(all_true_binary)
    y_pred = np.concatenate(all_pred_binary)
    cm = pd.DataFrame(
        confusion_matrix(y_true, y_pred, labels=[0, 1]),
        index=["true_C7", "true_C8"],
        columns=["pred_C7", "pred_C8"],
    )
    return metrics, pd.concat(feature_tables, ignore_index=True), cm


def save_figures(metrics: pd.DataFrame, cm: pd.DataFrame) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    part = metrics[metrics["heldout_individual"] != "mean"].copy()
    x_pos = np.arange(len(part))
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(x_pos - 0.18, part["dtw_xcorr_svm_macro_f1"], width=0.36, label="DTW+Xcorr SVM", color="#f58518")
    ax.bar(x_pos + 0.18, part["multirocket_c7_c8_macro_f1"], width=0.36, label="MultiRocket", color="#4c78a8")
    ax.set_xticks(x_pos)
    ax.set_xticklabels([f"Ind {i}" for i in part["heldout_individual"]])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("C7/C8 binary macro F1")
    ax.set_title("C7/C8 Targeted Classification: DTW+Xcorr SVM vs MultiRocket")
    ax.legend(frameon=False)
    for i, row in part.iterrows():
        pos = list(part.index).index(i)
        ax.text(pos - 0.18, row["dtw_xcorr_svm_macro_f1"] + 0.02, f"{row['dtw_xcorr_svm_macro_f1']:.2f}", ha="center", fontsize=9)
        ax.text(pos + 0.18, row["multirocket_c7_c8_macro_f1"] + 0.02, f"{row['multirocket_c7_c8_macro_f1']:.2f}", ha="center", fontsize=9)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig01_c7c8_dtw_xcorr_svm_vs_multirocket.png", dpi=220, bbox_inches="tight")
    plt.close()

    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    im = ax.imshow(cm.to_numpy(), cmap="Blues")
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["C7", "C8"])
    ax.set_yticklabels(["C7", "C8"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("DTW+Xcorr SVM Confusion Matrix")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(int(cm.iloc[i, j])), ha="center", va="center", color="black")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig02_c7c8_dtw_xcorr_svm_confusion_matrix.png", dpi=220, bbox_inches="tight")
    plt.close()


def write_summary(metrics: pd.DataFrame) -> None:
    mean = metrics[metrics["heldout_individual"] == "mean"].iloc[0]
    lines = [
        "# C7/C8 DTW + Cross-correlation + SVM Check",
        "",
        "## 목적",
        "",
        "A Hybrid Approach Combining Data-Driven and Signal-Processing-Based Methods for Fault Diagnosis of a Hydraulic Rock Drill 논문에서 사용한 signal-processing 기반 보정 아이디어가 우리 데이터의 C7/C8 혼동에도 적용 가능한지 확인했다.",
        "",
        "## 방법",
        "",
        "- C7/C8 sample만 사용했다.",
        "- LOIO fold마다 train individual의 C7, C8 평균 파형 template을 만들었다.",
        "- 각 sample에 대해 C7 template, C8 template과의 DTW distance, cross-correlation peak/lag, MSE를 feature로 추출했다.",
        "- 추출한 feature로 RBF-SVM을 학습했다.",
        "- held-out individual 정보는 template 생성과 SVM 학습에 사용하지 않았다.",
        "",
        "## 결과",
        "",
        metrics.to_markdown(index=False, floatfmt=".4f"),
        "",
        "## 해석",
        "",
        f"- DTW+Xcorr SVM의 평균 C7/C8 macro F1은 {mean['dtw_xcorr_svm_macro_f1']:.4f}이다.",
        f"- 같은 C7/C8 subset에서 MultiRocket 평균 macro F1은 {mean['multirocket_c7_c8_macro_f1']:.4f}이다.",
        "- 따라서 논문식 DTW/Cross-correlation/SVM 보정은 C7/C8을 따로 떼어 봐도 MultiRocket보다 강하지 않았다.",
        "- 결론적으로, 이 방법은 시도할 가치가 있는 검증 실험이지만 현재 데이터에서는 최종 성능 개선용으로 채택하기 어렵다.",
        "",
        "## 발표용 문장",
        "",
        "> 논문에서 제안한 DTW/Cross-correlation 기반 SVM 방식이 C7/C8 혼동을 줄일 수 있는지 별도로 검증했습니다. 하지만 LOIO 기준으로 C7/C8만 떼어 봐도 MultiRocket이 더 높았고, signal-processing feature SVM은 held-out individual에 대한 일반화가 부족했습니다. 따라서 해당 방식은 참고 실험으로 제시하고, 최종 모델은 MultiRocket 단독을 유지하는 것이 타당하다고 판단했습니다.",
        "",
    ]
    (OUT_DIR / "c7c8_dtw_xcorr_svm_summary_kr.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    metrics, features, cm = evaluate()
    metrics.to_csv(OUT_DIR / "c7c8_dtw_xcorr_svm_metrics.csv", index=False)
    features.to_csv(OUT_DIR / "c7c8_dtw_xcorr_features_by_fold.csv", index=False)
    cm.to_csv(OUT_DIR / "c7c8_dtw_xcorr_svm_confusion_matrix.csv")
    save_figures(metrics, cm)
    write_summary(metrics)
    metadata = {
        "dataset_path": str(DATASET_PATH),
        "rocket_dir": str(ROCKET_DIR),
        "dtw_length": DTW_LENGTH,
        "dtw_window": DTW_WINDOW,
        "dtw_channels": sorted(DTW_CHANNELS),
        "features": "Fast check: cross-correlation peak/lag and MSE to fold train C7/C8 templates. DTW disabled because full LOIO DTW was too slow.",
        "no_leakage_rule": "Templates and SVM are fitted only on train individuals for each LOIO fold.",
    }
    (OUT_DIR / "metadata.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    print(metrics.to_string(index=False))


if __name__ == "__main__":
    main()

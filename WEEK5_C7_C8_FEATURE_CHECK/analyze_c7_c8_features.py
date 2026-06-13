from __future__ import annotations

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats


ROOT = Path(__file__).resolve().parents[1]
TRAINING_DIR = ROOT / "training"
OUT_DIR = ROOT / "WEEK5_C7_C8_FEATURE_CHECK"
FIG_DIR = OUT_DIR / "figures"

INDIVIDUALS = [1, 2, 4, 5, 6]
SENSORS = ["pin", "pdmp", "po"]
TARGET_LABELS = [7, 8]
RESAMPLE_LENGTH = 256


def read_variable_csv(path: Path) -> tuple[np.ndarray, list[np.ndarray]]:
    labels: list[int] = []
    series: list[np.ndarray] = []
    with path.open() as f:
        for row in csv.reader(f):
            labels.append(int(float(row[0])))
            series.append(np.asarray(row[1:], dtype=np.float32))
    return np.asarray(labels, dtype=np.int64), series


def resample_1d(values: np.ndarray, length: int = RESAMPLE_LENGTH) -> np.ndarray:
    if len(values) == length:
        return values.astype(np.float32, copy=False)
    old_x = np.linspace(0.0, 1.0, num=len(values), dtype=np.float32)
    new_x = np.linspace(0.0, 1.0, num=length, dtype=np.float32)
    return np.interp(new_x, old_x, values).astype(np.float32)


def safe_skew(values: np.ndarray) -> float:
    out = stats.skew(values, bias=False)
    return float(0.0 if np.isnan(out) else out)


def safe_kurtosis(values: np.ndarray) -> float:
    out = stats.kurtosis(values, fisher=True, bias=False)
    return float(0.0 if np.isnan(out) else out)


def spectral_entropy(power: np.ndarray) -> float:
    total = float(power.sum())
    if total <= 1e-12:
        return 0.0
    prob = power / total
    prob = prob[prob > 0]
    return float(-(prob * np.log2(prob)).sum() / np.log2(len(power)))


def pressure_drop_slope(values: np.ndarray) -> float:
    start = int(len(values) * 0.70)
    tail = values[start:]
    if len(tail) < 3:
        return 0.0
    x = np.linspace(0.0, 1.0, num=len(tail), dtype=np.float32)
    return float(np.polyfit(x, tail, deg=1)[0])


def band_energies(values: np.ndarray) -> dict[str, float]:
    centered = values - values.mean()
    spectrum = np.fft.rfft(centered)
    power = np.abs(spectrum) ** 2
    if len(power) > 1:
        power[0] = 0.0
    total = float(power.sum()) + 1e-12
    n = len(power)
    low = power[1 : max(2, n // 6)].sum()
    mid = power[max(2, n // 6) : max(3, n // 3)].sum()
    high = power[max(3, n // 3) :].sum()
    return {
        "fft_low_energy_ratio": float(low / total),
        "fft_mid_energy_ratio": float(mid / total),
        "fft_high_energy_ratio": float(high / total),
        "fft_total_energy": float(total),
        "spectral_entropy": spectral_entropy(power[1:] if len(power) > 1 else power),
    }


def extract_features(values: np.ndarray) -> dict[str, float]:
    rms = float(np.sqrt(np.mean(values**2)))
    std = float(np.std(values))
    peak_abs = float(np.max(np.abs(values)))
    features = {
        "rms": rms,
        "variance": float(np.var(values)),
        "std": std,
        "skewness": safe_skew(values),
        "kurtosis": safe_kurtosis(values),
        "peak_to_peak": float(np.ptp(values)),
        "crest_factor": float(peak_abs / (rms + 1e-12)),
        "pdrop_slope_last30": pressure_drop_slope(values),
    }
    features.update(band_energies(values))
    return features


def build_feature_table() -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for individual in INDIVIDUALS:
        ref_templates: dict[str, np.ndarray] = {}
        sensor_data: dict[str, tuple[np.ndarray, list[np.ndarray]]] = {}

        for sensor in SENSORS:
            labels, series = read_variable_csv(TRAINING_DIR / f"data_{sensor}{individual}.csv")
            ref_labels, ref_series = read_variable_csv(TRAINING_DIR / f"ref_{sensor}{individual}.csv")
            sensor_data[sensor] = (labels, series)
            ref_templates[sensor] = np.stack([resample_1d(row) for row in ref_series]).mean(axis=0)
            if len(ref_labels) == 0:
                raise ValueError(f"No normal baseline rows in ref_{sensor}{individual}.csv")

        labels = sensor_data[SENSORS[0]][0]
        for sensor in SENSORS[1:]:
            if not np.array_equal(labels, sensor_data[sensor][0]):
                raise ValueError(f"Label mismatch for individual {individual}, sensor {sensor}")

        target_idx = np.where(np.isin(labels, TARGET_LABELS))[0]
        for row_idx in target_idx:
            label = int(labels[row_idx])
            for sensor in SENSORS:
                raw = resample_1d(sensor_data[sensor][1][row_idx])
                normal_diff = raw - ref_templates[sensor]
                for signal_type, values in [("raw", raw), ("normal_diff", normal_diff)]:
                    row = {
                        "individual": individual,
                        "label": label,
                        "class_name": f"C{label}",
                        "sensor": sensor,
                        "signal_type": signal_type,
                    }
                    row.update(extract_features(values))
                    rows.append(row)

    return pd.DataFrame(rows)


def summarize_features(feature_df: pd.DataFrame) -> pd.DataFrame:
    feature_cols = [
        col
        for col in feature_df.columns
        if col not in {"individual", "label", "class_name", "sensor", "signal_type"}
    ]
    rows = []
    for signal_type in sorted(feature_df["signal_type"].unique()):
        for sensor in SENSORS:
            part = feature_df[(feature_df["signal_type"] == signal_type) & (feature_df["sensor"] == sensor)]
            c7 = part[part["label"] == 7]
            c8 = part[part["label"] == 8]
            for feature in feature_cols:
                c7_values = c7[feature].to_numpy(dtype=float)
                c8_values = c8[feature].to_numpy(dtype=float)
                h_stat, p_value = stats.kruskal(c7_values, c8_values)
                u_stat, u_p_value = stats.mannwhitneyu(c7_values, c8_values, alternative="two-sided")
                c7_median = float(np.median(c7_values))
                c8_median = float(np.median(c8_values))
                pooled_iqr = float(
                    np.subtract(*np.percentile(np.concatenate([c7_values, c8_values]), [75, 25])) + 1e-12
                )
                rows.append(
                    {
                        "signal_type": signal_type,
                        "sensor": sensor,
                        "feature": feature,
                        "c7_mean": float(np.mean(c7_values)),
                        "c8_mean": float(np.mean(c8_values)),
                        "c7_median": c7_median,
                        "c8_median": c8_median,
                        "median_diff_c8_minus_c7": c8_median - c7_median,
                        "abs_scaled_median_diff": abs(c8_median - c7_median) / pooled_iqr,
                        "kruskal_h": float(h_stat),
                        "kruskal_p": float(p_value),
                        "mannwhitney_u": float(u_stat),
                        "mannwhitney_p": float(u_p_value),
                        "n_c7": int(len(c7_values)),
                        "n_c8": int(len(c8_values)),
                    }
                )
    summary = pd.DataFrame(rows)
    return summary.sort_values(["kruskal_h", "abs_scaled_median_diff"], ascending=[False, False])


def plot_feature_grid(feature_df: pd.DataFrame, summary_df: pd.DataFrame, signal_type: str, kind: str) -> None:
    top = summary_df[summary_df["signal_type"] == signal_type].head(12).copy()
    fig, axes = plt.subplots(3, 4, figsize=(17, 11))
    axes = axes.ravel()
    colors = ["#4c78a8", "#f58518"]

    for ax, (_, row) in zip(axes, top.iterrows()):
        sensor = row["sensor"]
        feature = row["feature"]
        part = feature_df[(feature_df["signal_type"] == signal_type) & (feature_df["sensor"] == sensor)]
        c7_values = part[part["label"] == 7][feature].to_numpy(dtype=float)
        c8_values = part[part["label"] == 8][feature].to_numpy(dtype=float)
        if kind == "violin":
            vp = ax.violinplot([c7_values, c8_values], showmeans=False, showmedians=True)
            for body, color in zip(vp["bodies"], colors):
                body.set_facecolor(color)
                body.set_edgecolor("black")
                body.set_alpha(0.62)
            for key in ["cmedians", "cbars", "cmins", "cmaxes"]:
                vp[key].set_color("black")
                vp[key].set_linewidth(0.8)
        else:
            bp = ax.boxplot([c7_values, c8_values], patch_artist=True, showfliers=False)
            for patch, color in zip(bp["boxes"], colors):
                patch.set_facecolor(color)
                patch.set_alpha(0.72)
            for item in ["whiskers", "caps", "medians"]:
                for artist in bp[item]:
                    artist.set_color("black")
                    artist.set_linewidth(0.8)
        ax.set_xticks([1, 2])
        ax.set_xticklabels(["C7", "C8"])
        ax.set_title(f"{sensor} | {feature}\nH={row['kruskal_h']:.1f}, p={row['kruskal_p']:.1e}", fontsize=10)
        ax.grid(axis="y", alpha=0.22)

    for ax in axes[len(top) :]:
        ax.axis("off")

    fig.suptitle(f"C7 vs C8 Top Feature Differences ({signal_type}, {kind})", fontsize=16)
    plt.tight_layout(rect=(0, 0, 1, 0.96))
    out_path = FIG_DIR / f"{kind}_top12_{signal_type}.png"
    plt.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close()


def plot_individual_feature(feature_df: pd.DataFrame, summary_df: pd.DataFrame) -> None:
    top = summary_df.head(6).copy()
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.5))
    axes = axes.ravel()
    for ax, (_, row) in zip(axes, top.iterrows()):
        part = feature_df[
            (feature_df["signal_type"] == row["signal_type"]) & (feature_df["sensor"] == row["sensor"])
        ].copy()
        grouped = []
        labels = []
        for individual in INDIVIDUALS:
            for cls in TARGET_LABELS:
                values = part[(part["individual"] == individual) & (part["label"] == cls)][row["feature"]].to_numpy()
                grouped.append(values)
                labels.append(f"I{individual}\nC{cls}")
        bp = ax.boxplot(grouped, patch_artist=True, showfliers=False)
        for idx, patch in enumerate(bp["boxes"]):
            patch.set_facecolor("#4c78a8" if idx % 2 == 0 else "#f58518")
            patch.set_alpha(0.68)
        ax.set_title(f"{row['signal_type']} | {row['sensor']} | {row['feature']}", fontsize=10)
        ax.set_xticks(range(1, len(labels) + 1))
        ax.set_xticklabels(labels, fontsize=7)
        ax.grid(axis="y", alpha=0.22)
    fig.suptitle("Top C7/C8 Feature Differences by Individual", fontsize=16)
    plt.tight_layout(rect=(0, 0, 1, 0.95))
    plt.savefig(FIG_DIR / "boxplot_top6_by_individual.png", dpi=220, bbox_inches="tight")
    plt.close()


def write_markdown_summary(summary_df: pd.DataFrame) -> None:
    top = summary_df.head(15).copy()
    lines = [
        "# C7/C8 Feature Check",
        "",
        "C7과 C8 혼동 원인을 보기 위해 raw 파형과 정상 상태 기준 파형을 뺀 차이 신호에서 기초 통계량 및 FFT energy feature를 추출했다.",
        "",
        "## Top Feature Differences",
        "",
        top[
            [
                "signal_type",
                "sensor",
                "feature",
                "c7_median",
                "c8_median",
                "median_diff_c8_minus_c7",
                "kruskal_h",
                "kruskal_p",
            ]
        ].to_markdown(index=False, floatfmt=".4g"),
        "",
        "## Output Files",
        "",
        "- `c7_c8_waveform_features.csv`: sample별 추출 feature",
        "- `c7_c8_feature_stats.csv`: C7 vs C8 feature 차이 통계",
        "- `figures/boxplot_top12_raw.png`, `figures/violin_top12_raw.png`: raw 파형 feature 비교",
        "- `figures/boxplot_top12_normal_diff.png`, `figures/violin_top12_normal_diff.png`: 정상 대비 차이 신호 feature 비교",
        "- `figures/boxplot_top6_by_individual.png`: individual별 C7/C8 차이 확인",
        "",
    ]
    (OUT_DIR / "c7_c8_feature_check_summary.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    feature_df = build_feature_table()
    summary_df = summarize_features(feature_df)

    feature_df.to_csv(OUT_DIR / "c7_c8_waveform_features.csv", index=False)
    summary_df.to_csv(OUT_DIR / "c7_c8_feature_stats.csv", index=False)

    for signal_type in ["raw", "normal_diff"]:
        plot_feature_grid(feature_df, summary_df, signal_type, "boxplot")
        plot_feature_grid(feature_df, summary_df, signal_type, "violin")
    plot_individual_feature(feature_df, summary_df)
    write_markdown_summary(summary_df)

    print("Saved C7/C8 feature check outputs to", OUT_DIR)
    print(summary_df.head(12).to_string(index=False))


if __name__ == "__main__":
    main()

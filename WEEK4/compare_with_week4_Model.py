from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
REPRO = ROOT / "WEEK4"
ORIG = ROOT / "week4_Model"


TABULAR_PAIRS = [
    (
        "compact_15_loio_metrics",
        ORIG / "loio_metrics.csv",
        REPRO / "compact_15" / "loio_metrics.csv",
    ),
    (
        "compact_15_permutation_summary",
        ORIG / "permutation_importance_summary.csv",
        REPRO / "compact_15" / "permutation_importance_summary.csv",
    ),
    (
        "no_fft_66_loio_metrics",
        ORIG / "no_fft_all_features" / "loio_metrics.csv",
        REPRO / "no_fft_66" / "loio_metrics.csv",
    ),
    (
        "no_fft_66_permutation_summary",
        ORIG / "no_fft_all_features" / "permutation_importance_summary.csv",
        REPRO / "no_fft_66" / "permutation_importance_summary.csv",
    ),
    (
        "compact_15_classification_report",
        ORIG / "classification_report_loio.csv",
        REPRO / "compact_15" / "classification_report_loio.csv",
    ),
    (
        "compact_15_confusion_matrix",
        ORIG / "confusion_matrix_loio.csv",
        REPRO / "compact_15" / "confusion_matrix_loio.csv",
    ),
    (
        "compact_15_rf_gini_importance",
        ORIG / "rf_gini_importance.csv",
        REPRO / "compact_15" / "rf_gini_importance.csv",
    ),
    (
        "compact_15_permutation_by_fold",
        ORIG / "permutation_importance_by_fold.csv",
        REPRO / "compact_15" / "permutation_importance_by_fold.csv",
    ),
    (
        "no_fft_66_classification_report",
        ORIG / "no_fft_all_features" / "classification_report_loio.csv",
        REPRO / "no_fft_66" / "classification_report_loio.csv",
    ),
    (
        "no_fft_66_confusion_matrix",
        ORIG / "no_fft_all_features" / "confusion_matrix_loio.csv",
        REPRO / "no_fft_66" / "confusion_matrix_loio.csv",
    ),
    (
        "no_fft_66_rf_gini_importance",
        ORIG / "no_fft_all_features" / "rf_gini_importance.csv",
        REPRO / "no_fft_66" / "rf_gini_importance.csv",
    ),
    (
        "no_fft_66_permutation_by_fold",
        ORIG / "no_fft_all_features" / "permutation_importance_by_fold.csv",
        REPRO / "no_fft_66" / "permutation_importance_by_fold.csv",
    ),
]


FIGURE_PAIRS = [
    ("compact_15", ORIG / "figures", REPRO / "compact_15" / "figures"),
    (
        "no_fft_66",
        ORIG / "no_fft_all_features" / "figures",
        REPRO / "no_fft_66" / "figures",
    ),
]


def compare_tabular(label: str, original_path: Path, reproduced_path: Path) -> dict:
    original = pd.read_csv(original_path)
    reproduced = pd.read_csv(reproduced_path)
    same_shape = original.shape == reproduced.shape
    same_columns = list(original.columns) == list(reproduced.columns)
    exact = same_shape and same_columns and original.equals(reproduced)

    max_numeric_abs_diff = 0.0
    if same_shape and same_columns:
        numeric_cols = original.select_dtypes(include=[np.number]).columns
        if len(numeric_cols):
            diff = (original[numeric_cols] - reproduced[numeric_cols]).abs()
            max_numeric_abs_diff = float(diff.max().max())

    return {
        "kind": "table",
        "label": label,
        "original": str(original_path.relative_to(ROOT)),
        "reproduced": str(reproduced_path.relative_to(ROOT)),
        "exact_match": exact,
        "same_shape": same_shape,
        "same_columns": same_columns,
        "max_numeric_abs_diff": max_numeric_abs_diff,
        "original_size": original.shape,
        "reproduced_size": reproduced.shape,
    }


def compare_image(label: str, original_path: Path, reproduced_path: Path) -> dict:
    original = Image.open(original_path).convert("RGBA")
    reproduced = Image.open(reproduced_path).convert("RGBA")

    target_size = original.size
    reproduced_resized = reproduced.resize(target_size, Image.Resampling.LANCZOS)
    original_array = np.asarray(original, dtype=np.int16)
    reproduced_array = np.asarray(reproduced_resized, dtype=np.int16)
    diff = np.abs(original_array - reproduced_array)

    pixel_changed = np.any(diff != 0, axis=2).sum()
    total_pixels = target_size[0] * target_size[1]

    return {
        "kind": "figure",
        "label": f"{label}/{original_path.name}",
        "original": str(original_path.relative_to(ROOT)),
        "reproduced": str(reproduced_path.relative_to(ROOT)),
        "exact_size": original.size == reproduced.size,
        "original_size": original.size,
        "reproduced_size": reproduced.size,
        "max_pixel_abs_diff": int(diff.max()),
        "mean_pixel_abs_diff": float(diff.mean()),
        "changed_pixel_ratio_after_resize": float(pixel_changed / total_pixels),
    }


def main() -> None:
    rows = []
    for args in TABULAR_PAIRS:
        rows.append(compare_tabular(*args))

    for label, original_dir, reproduced_dir in FIGURE_PAIRS:
        for original_path in sorted(original_dir.glob("*.png")):
            reproduced_path = reproduced_dir / original_path.name
            rows.append(compare_image(label, original_path, reproduced_path))

    out_csv = REPRO / "comparison_summary.csv"
    pd.DataFrame(rows).to_csv(out_csv, index=False)

    table_rows = [row for row in rows if row["kind"] == "table"]
    figure_rows = [row for row in rows if row["kind"] == "figure"]
    exact_tables = sum(row["exact_match"] for row in table_rows)
    near_size_figures = sum(
        abs(row["original_size"][0] - row["reproduced_size"][0]) <= 1
        and abs(row["original_size"][1] - row["reproduced_size"][1]) <= 1
        for row in figure_rows
    )

    lines = [
        "# WEEK4 Reproduction Comparison",
        "",
        "Compared regenerated `WEEK4` outputs against the provided `week4_Model` outputs.",
        "",
        "## Tables",
        "",
        f"- Exact CSV matches: {exact_tables}/{len(table_rows)}",
    ]
    for row in table_rows:
        lines.append(
            f"- `{row['label']}`: exact={row['exact_match']}, "
            f"max numeric abs diff={row['max_numeric_abs_diff']}"
        )

    lines.extend(
        [
            "",
            "## Figures",
            "",
            f"- Figures with dimensions within 1 px: {near_size_figures}/{len(figure_rows)}",
            "- Figure PNG hashes are not expected to match because regenerated files can differ by tight-bbox rendering by 1 px.",
        ]
    )
    for row in figure_rows:
        lines.append(
            f"- `{row['label']}`: original={row['original_size']}, "
            f"reproduced={row['reproduced_size']}, "
            f"mean pixel diff after resize={row['mean_pixel_abs_diff']:.4f}, "
            f"changed pixel ratio={row['changed_pixel_ratio_after_resize']:.4%}"
        )

    out_md = REPRO / "comparison_report.md"
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {out_csv}")
    print(f"Wrote {out_md}")


if __name__ == "__main__":
    main()

# WEEK4 Reproduction Comparison

Compared regenerated `WEEK4` outputs against the provided `week4_Model` outputs.

## Tables

- Exact CSV matches: 12/12
- `compact_15_loio_metrics`: exact=True, max numeric abs diff=0.0
- `compact_15_permutation_summary`: exact=True, max numeric abs diff=0.0
- `no_fft_66_loio_metrics`: exact=True, max numeric abs diff=0.0
- `no_fft_66_permutation_summary`: exact=True, max numeric abs diff=0.0
- `compact_15_classification_report`: exact=True, max numeric abs diff=0.0
- `compact_15_confusion_matrix`: exact=True, max numeric abs diff=0.0
- `compact_15_rf_gini_importance`: exact=True, max numeric abs diff=0.0
- `compact_15_permutation_by_fold`: exact=True, max numeric abs diff=0.0
- `no_fft_66_classification_report`: exact=True, max numeric abs diff=0.0
- `no_fft_66_confusion_matrix`: exact=True, max numeric abs diff=0.0
- `no_fft_66_rf_gini_importance`: exact=True, max numeric abs diff=0.0
- `no_fft_66_permutation_by_fold`: exact=True, max numeric abs diff=0.0

## Figures

- Figures with dimensions within 1 px: 11/11
- Figure PNG hashes are not expected to match because regenerated files can differ by tight-bbox rendering by 1 px.
- `compact_15/fig01_rf_feature_importance.png`: original=(2067, 1428), reproduced=(2066, 1429), mean pixel diff after resize=1.4440, changed pixel ratio=9.4397%
- `compact_15/fig02_importance_agreement.png`: original=(1558, 1208), reproduced=(1558, 1209), mean pixel diff after resize=0.8951, changed pixel ratio=5.1891%
- `compact_15/fig03_loio_performance.png`: original=(1825, 1033), reproduced=(1825, 1034), mean pixel diff after resize=0.5999, changed pixel ratio=4.7045%
- `compact_15/fig04_class_level_scores.png`: original=(2001, 1032), reproduced=(2001, 1033), mean pixel diff after resize=0.4834, changed pixel ratio=4.1232%
- `compact_15/fig05_confusion_matrix.png`: original=(1571, 1384), reproduced=(1570, 1385), mean pixel diff after resize=1.4096, changed pixel ratio=10.4411%
- `compact_15/fig06_top_feature_distributions.png`: original=(2882, 1624), reproduced=(2882, 1624), mean pixel diff after resize=0.4305, changed pixel ratio=0.8612%
- `no_fft_66/fig01_no_fft_top25_importance.png`: original=(2000, 1780), reproduced=(2000, 1781), mean pixel diff after resize=2.4718, changed pixel ratio=11.8732%
- `no_fft_66/fig02_no_fft_group_importance.png`: original=(1912, 1032), reproduced=(1911, 1033), mean pixel diff after resize=1.6437, changed pixel ratio=8.3071%
- `no_fft_66/fig03_loio_compact_vs_no_fft.png`: original=(1913, 1033), reproduced=(1913, 1034), mean pixel diff after resize=0.4171, changed pixel ratio=3.5651%
- `no_fft_66/fig04_class_f1_compact_vs_no_fft.png`: original=(2045, 1032), reproduced=(2045, 1033), mean pixel diff after resize=0.5064, changed pixel ratio=3.9695%
- `no_fft_66/fig05_no_fft_confusion_matrix.png`: original=(1571, 1384), reproduced=(1570, 1385), mean pixel diff after resize=1.4647, changed pixel ratio=10.9039%

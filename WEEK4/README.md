# WEEK4 Reproduction

This folder reruns the Week 4 Random Forest experiments from the shared
feature DataFrames in `week4_Model`.

The original Week 4 training scripts referenced `week3_EDA/features_all.csv`,
which is not present in this workspace. To make the experiments runnable here,
the provided full labeled DataFrames were copied into this folder and the
training script reads those local CSV files directly.

## Experiments

- `compact_15`: 15 EDA-selected features, including `fft_13_pin` and
  `fft_47_pin`.
- `no_fft_66`: 66 features after excluding columns whose names start with
  `fft_`.

Both experiments use:

- RandomForestClassifier
- `n_estimators=600`
- `max_features="sqrt"`
- `min_samples_leaf=2`
- `class_weight="balanced_subsample"`
- `random_state=42`
- Leave-One-Individual-Out validation

## Run

```bash
cd "/workspace/fault_classification_rock_drills/WEEK4/compact_15"
./run_train.sh

cd "/workspace/fault_classification_rock_drills/WEEK4/no_fft_66"
./run_train.sh
```

Outputs are written inside each experiment folder.

## Reproduction Check

Both experiments were run in the project Docker container on the copied full
labeled DataFrames.

The regenerated tabular outputs match the shared `week4_Model` outputs exactly
for all 12 checked CSV files:

- `loio_metrics.csv`
- `classification_report_loio.csv`
- `confusion_matrix_loio.csv`
- `rf_gini_importance.csv`
- `permutation_importance_by_fold.csv`
- `permutation_importance_summary.csv`

The regenerated figures are in `compact_15/figures` and `no_fft_66/figures`.
All 11 PNGs have dimensions within 1 px of the provided figures. The source
CSV values are exact matches; PNG hashes differ because matplotlib tight-bbox
rendering can shift regenerated image bounds by 1 px.

See `comparison_report.md` and `comparison_summary.csv` for the detailed
comparison.

Important limitation: this reproduces Week 4 from the shared feature DataFrames,
not from raw pressure CSV files. The original source `week3_EDA/features_all.csv`
and the feature extraction code that created it are not present in this
workspace.

Environment used here:

- scikit-learn 1.6.1
- pandas 2.3.3
- numpy 1.26.4
- joblib 1.5.3

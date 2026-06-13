# Final Feature Package

This package contains the minimum files needed to review and re-run the final
X-vector + EDA feature middle ensemble analysis.

## Main Notebook

Open this file first:

- `xvector_feature_middle_synergy_comprehensive_executed.ipynb`

This is the only notebook included in the package. It already contains executed
outputs, figures, and tables. It can also be re-run after extracting the zip,
as long as the current working directory is this package folder.

## Required Data

The notebook reads the following CSV files from the included `runs/` folder:

- `runs/pairwise_feature_expert/pairwise_features_train.csv`
- `runs/pairwise_feature_expert/pairwise_features_validation.csv`
- `runs/pairwise_feature_expert/pairwise_features_test.csv`
- `runs/xvector_feature_middle_synergy/*.csv`

No extra exploratory notebooks are included. The package is intentionally kept
minimal: one executed notebook plus the CSV files required to re-run it.

## Feature Branch Model

The EDA feature branch is trained inside the notebook using:

```text
RandomForestClassifier(
    n_estimators=500,
    max_depth=18,
    min_samples_leaf=2,
    class_weight='balanced_subsample',
    random_state=42
)
```

## Ensemble Rule

The final ensemble combines weak X-vector posterior and feature branch posterior:

```text
P_final = 0.52 * P_xvector + 0.48 * P_feature
```

## Final Macro F1

| Split | Weak X-vector | Middle Feature | Ensemble |
|---|---:|---:|---:|
| Validation | 0.4845 | 0.6977 | 0.7235 |
| Test | 0.5507 | 0.8997 | 0.9032 |

## Interpretation

The feature branch uses interpretable EDA features without FFT:

- RMS
- peak-to-peak
- crest factor
- rise/drop mean
- peak value
- peak timing
- pressure drop
- cross-sensor correlation

The ensemble is not presented only as a performance improvement. The notebook
also analyzes class-wise feature distributions, individual-wise performance,
LOIO feature distribution shift, and error correction effects.

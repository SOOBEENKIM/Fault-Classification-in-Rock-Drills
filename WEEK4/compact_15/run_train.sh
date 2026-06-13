#!/usr/bin/env bash
set -euo pipefail

python ../train_rf_from_df.py \
  --data df/full_compact_15_features_labeled.csv \
  --feature-list df/compact_15_feature_list.csv \
  --out . \
  --model-name rf_classifier.joblib \
  --experiment-name compact_15_with_fft_bands \
  --perm-repeats 8

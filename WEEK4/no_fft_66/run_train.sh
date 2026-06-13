#!/usr/bin/env bash
set -euo pipefail

python ../train_rf_from_df.py \
  --data df/full_no_fft_all_features_labeled.csv \
  --feature-list df/no_fft_feature_list.csv \
  --out . \
  --model-name rf_no_fft_all_features.joblib \
  --experiment-name no_fft_66_features \
  --perm-repeats 5

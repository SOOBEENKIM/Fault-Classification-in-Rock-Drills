#!/usr/bin/env bash
set -euo pipefail

python ../train_rf_from_df.py \
  --data df/full_original_compact_15_fixed_labeled.csv \
  --feature-list df/original_compact_15_feature_list.csv \
  --out . \
  --model-name rf_original_compact_15_fixed.joblib \
  --experiment-name original_compact_15_fixed \
  --perm-repeats 5

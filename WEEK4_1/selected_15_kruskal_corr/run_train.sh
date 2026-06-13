#!/usr/bin/env bash
set -euo pipefail

python ../train_rf_from_df.py \
  --data df/full_selected_15_kruskal_corr_labeled.csv \
  --feature-list df/selected_15_feature_list.csv \
  --out . \
  --model-name rf_selected_15_kruskal_corr.joblib \
  --experiment-name selected_15_kruskal_corr \
  --perm-repeats 5

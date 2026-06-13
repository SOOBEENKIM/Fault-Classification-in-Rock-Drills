# Compact 15-Feature Train/Test DataFrames

이 폴더는 compact RF 모델에서 사용한 15개 feature만 추출한 학습용 CSV를 담고 있다.

## Split 기준

- Test set: `individual == 6`
- Train set: `individual != 6`
- 이유: compact RF의 LOIO 결과에서 individual 6이 가장 어려운 hold-out이었기 때문에, 고정 test set으로 사용했다.

## 파일

| File | 내용 |
|---|---|
| `train_compact_15_features_ind6_holdout.csv` | individual 1, 2, 4, 5의 labeled data |
| `test_compact_15_features_ind6_holdout.csv` | individual 6의 labeled data |
| `full_compact_15_features_labeled.csv` | train/test split 전 전체 labeled compact feature data |
| `compact_15_feature_list.csv` | compact 모델에서 사용한 15개 feature 목록 |
| `dataset_metadata.json` | source, split rule, shape, feature 목록 등 메타데이터 |

## Shape

- Train: 30,752 rows x 17 columns
- Test: 3,293 rows x 17 columns
- Columns: `individual`, `label`, 15 compact features

## Feature 목록

- `cycle_len_ms`
- `pdrop_pin`
- `xcorr_peak`
- `aligned_mse`
- `dtw_dist`
- `mean_pin`
- `mean_po`
- `std_pin`
- `std_pdmp`
- `crest_pin`
- `crest_po`
- `peak_val_pin`
- `fft_13_pin`
- `fft_47_pin`
- `spec_entropy_pin`


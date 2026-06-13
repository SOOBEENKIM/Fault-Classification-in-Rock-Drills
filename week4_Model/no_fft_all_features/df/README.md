# No-FFT All Features Train/Test DataFrames

이 폴더는 `week3_EDA/features_all.csv`에서 `fft_`로 시작하는 Fourier band feature를 모두 제외하고 만든 학습용 CSV를 담고 있다.

## Split 기준

- Test set: `individual == 6`
- Train set: `individual != 6`
- 이유: 이전 LOIO 실험에서 individual 6이 가장 어려운 hold-out으로 나타났기 때문에, 일반화 성능 확인용 고정 test set으로 사용했다.

## 파일

| File | 내용 |
|---|---|
| `train_no_fft_all_features_ind6_holdout.csv` | individual 1, 2, 4, 5의 labeled data |
| `test_no_fft_all_features_ind6_holdout.csv` | individual 6의 labeled data |
| `full_no_fft_all_features_labeled.csv` | train/test split 전 전체 labeled no-FFT feature data |
| `no_fft_feature_list.csv` | 사용된 66개 no-FFT feature 목록 |
| `dataset_metadata.json` | source, split rule, shape, label 목록 등 메타데이터 |

## Shape

- Train: 30,752 rows x 68 columns
- Test: 3,293 rows x 68 columns
- Columns: `individual`, `label`, 66 no-FFT features


# WEEK4_1 기존 compact 15개 feature 고정 실험

## 1. 실험 목적

이번 실험은 `WEEK4_1`에서 사용한 dataframe 구성 방식과 학습 코드를 사용하되, feature selection은 새로 하지 않고 기존 EDA 기반 compact 15개 feature를 그대로 고정해서 Random Forest 모델을 다시 학습한 것이다.

목적은 다음 질문을 확인하는 것이다.

- feature selection을 다시 하지 않고 기존 15개 feature를 그대로 쓰면 결과가 `WEEK4/compact_15`와 달라지는가?
- 코드 구조나 dataframe 구성 방식이 조금 달라도, 같은 feature와 같은 모델 조건이면 결과가 같은가?

## 2. 사용 feature

기존 compact 15개 feature를 그대로 사용했다.

| Feature |
|---|
| `cycle_len_ms` |
| `pdrop_pin` |
| `xcorr_peak` |
| `aligned_mse` |
| `dtw_dist` |
| `mean_pin` |
| `mean_po` |
| `std_pin` |
| `std_pdmp` |
| `crest_pin` |
| `crest_po` |
| `peak_val_pin` |
| `fft_13_pin` |
| `fft_47_pin` |
| `spec_entropy_pin` |

## 3. 실행 방식

사용한 코드는 다음과 같다.

- dataframe 생성:
  - `WEEK4_1/make_original_compact_15_fixed.py`
- RF 학습 및 LOIO 평가:
  - `WEEK4_1/train_rf_from_df.py`
- 실행 스크립트:
  - `WEEK4_1/original_compact_15_fixed/run_train.sh`

모델은 기존과 동일하게 `RandomForestClassifier`를 사용했고, 검증 방식은 LOIO를 사용했다.

## 4. LOIO 결과

| Held-out individual | n_test | Accuracy | Macro F1 | Weighted F1 |
|---:|---:|---:|---:|---:|
| 1 | 7,311 | 0.8132 | 0.8030 | 0.8049 |
| 2 | 7,867 | 0.8391 | 0.8336 | 0.8356 |
| 4 | 7,597 | 0.8155 | 0.7900 | 0.7950 |
| 5 | 7,977 | 0.7987 | 0.7664 | 0.7698 |
| 6 | 3,293 | 0.5175 | 0.4449 | 0.4518 |

평균 성능은 다음과 같다.

- 평균 accuracy: **0.7568**
- 평균 macro F1: **0.7276**

이 값은 `WEEK4/compact_15`와 동일하다.

## 5. Feature importance

Permutation importance 기준 상위 feature는 다음과 같다.

| Rank | Feature | RF Gini | Permutation macro-F1 drop |
|---:|---|---:|---:|
| 1 | `fft_47_pin` | 0.1137 | 0.1998 |
| 2 | `std_pdmp` | 0.0967 | 0.1335 |
| 3 | `fft_13_pin` | 0.1468 | 0.1331 |
| 4 | `peak_val_pin` | 0.0851 | 0.0489 |
| 5 | `mean_po` | 0.0854 | 0.0425 |

RF Gini importance는 `WEEK4/compact_15`와 exact match였다. Permutation importance는 최대 약 `0.0009` 정도의 매우 작은 차이가 있었다.

## 6. 비교 결과

`WEEK4/compact_15`와 비교했을 때 다음 CSV는 exact match였다.

- `loio_metrics.csv`
- `classification_report_loio.csv`
- `confusion_matrix_loio.csv`
- `rf_gini_importance.csv`

`permutation_importance_summary.csv`는 exact match는 아니었지만, 최대 numeric 차이가 약 `0.0009` 수준이었다.

원인은 dataframe 재구성 과정에서 `fft_13_pin` 값에 약 `5.7e-14` 수준의 부동소수점 차이가 생겼기 때문으로 볼 수 있다. 모델 성능과 예측 결과에는 영향을 주지 않았다.

## 7. 결론

기존 compact 15개 feature를 그대로 사용하면, `WEEK4_1`의 코드 구조로 다시 실행해도 LOIO 성능과 예측 결과는 기존 `WEEK4/compact_15`와 동일하게 나온다.

따라서 결과 차이를 만들려면 코드 구조를 바꾸는 것보다 feature set 자체를 바꾸는 것이 더 중요하다.

`WEEK4_1/selected_15_kruskal_corr`에서 성능이 달라진 이유는 코드 때문이 아니라, Kruskal H + correlation filtering으로 새 feature set을 선택했기 때문이다.


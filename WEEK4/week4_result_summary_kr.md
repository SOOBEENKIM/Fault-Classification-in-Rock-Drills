# WEEK4 모델 실험 결과 정리

## 1. 이번 주 진행 내용

이번 주에는 Week1-3 EDA에서 정리된 feature를 바탕으로 Random Forest 분류 모델을 학습하고, 고장 class 분류 성능을 확인했다.

평가는 random split이 아니라 Leave-One-Individual-Out, 즉 LOIO 방식으로 진행했다. LOIO는 한 individual 전체를 test set으로 제외하고 나머지 individual로 학습하는 방식이다. 따라서 같은 individual 내부의 반복 패턴을 외워서 맞히는 성능이 아니라, 새로운 individual에 대해 얼마나 일반화되는지를 확인할 수 있다.

이번 실험에서는 두 가지 모델을 실행했다.

1. EDA에서 물리적 의미가 있다고 판단한 15개 feature를 사용한 compact 모델
2. FFT band feature를 제외하고, 나머지 66개 EDA feature를 모두 사용한 no-FFT 모델

두 모델 모두 Random Forest를 사용했고, 각 모델의 LOIO 성능, class별 성능, confusion matrix, feature importance, figure를 생성했다.

## 2. 사용 데이터와 실행 방식

모델 입력으로는 이미 정리된 labeled feature dataframe을 사용했다.

- Compact 15-feature 모델 입력:
  - `WEEK4/compact_15/df/full_compact_15_features_labeled.csv`
- No-FFT 66-feature 모델 입력:
  - `WEEK4/no_fft_66/df/full_no_fft_all_features_labeled.csv`

Raw pressure CSV에서 feature를 새로 추출하는 단계부터 다시 수행한 것은 아니다. 현재 실험은 feature extraction 이후 만들어진 dataframe을 기준으로 모델 학습과 평가를 재실행한 것이다.

## 3. 모델 설정

두 실험 모두 동일한 Random Forest 설정을 사용했다.

| 항목 | 값 |
|---|---|
| Model | `RandomForestClassifier` |
| `n_estimators` | 600 |
| `max_features` | `sqrt` |
| `min_samples_leaf` | 2 |
| `class_weight` | `balanced_subsample` |
| `random_state` | 42 |
| 검증 방식 | Leave-One-Individual-Out |
| 평가 지표 | accuracy, macro F1, weighted F1 |

macro F1을 중요하게 본 이유는 class별 sample 수나 쉬운 class의 영향에 덜 치우치고, 전체 class를 균형 있게 평가하기 위해서다.

## 4. Compact 15-feature 모델

### 4.1 사용 feature

Compact 모델은 총 15개 feature를 사용했다. 이 feature들은 Week1-3 EDA에서 물리적 의미와 class 분리 가능성이 있다고 판단된 후보들이다.

| Feature | 의미 |
|---|---|
| `cycle_len_ms` | cycle 길이, stroke timing |
| `pdrop_pin` | cycle 후반부 압력 강하 기울기 |
| `xcorr_peak` | 정상 template과의 파형 유사도 |
| `aligned_mse` | 정렬 후 정상 template과의 평균제곱오차 |
| `dtw_dist` | 시간축 비선형 차이 |
| `mean_pin` | 입력 압력 평균 편차 |
| `mean_po` | 출력 압력 평균 편차 |
| `std_pin` | 입력 압력 변동성 |
| `std_pdmp` | pump discharge 압력 변동성 |
| `crest_pin` | 입력 압력 충격성 |
| `crest_po` | 출력 압력 충격성 |
| `peak_val_pin` | raw pin 최대 압력 |
| `fft_13_pin` | pin FFT 대표 band |
| `fft_47_pin` | pin 고주파 FFT band |
| `spec_entropy_pin` | pin spectral entropy |

### 4.2 LOIO 성능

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

Individual 1, 2, 4, 5에서는 accuracy와 macro F1이 비교적 안정적으로 나왔다. 그러나 Individual 6을 hold-out으로 두었을 때 accuracy 0.5175, macro F1 0.4449로 성능이 크게 낮아졌다.

이는 compact 15-feature 모델이 일부 individual에는 잘 일반화되지만, Individual 6처럼 분포가 다른 경우에는 아직 충분히 안정적이지 않다는 의미다. 따라서 최종 모델을 만들 때는 평균 성능뿐 아니라 Individual 6 성능 개선 여부를 중요하게 봐야 한다.

### 4.3 Feature importance

Permutation importance 기준 상위 feature는 다음과 같다.

| Rank | Feature | Permutation macro-F1 drop | 해석 |
|---:|---|---:|---|
| 1 | `fft_47_pin` | 0.1988 | 가장 강한 feature. 고주파 pin band가 class 구분에 크게 기여한다. |
| 2 | `std_pdmp` | 0.1336 | pump discharge residual 변동성이 중요하다. |
| 3 | `fft_13_pin` | 0.1328 | 대표 FFT band로서 분류에 큰 정보를 제공한다. |
| 4 | `peak_val_pin` | 0.0488 | 입력 압력 최대값이 압력 크기 변화를 직접 반영한다. |
| 5 | `mean_po` | 0.0423 | 출력 압력 평균 편차가 class 분리에 기여한다. |

`fft_47_pin`, `std_pdmp`, `fft_13_pin`이 가장 중요한 feature로 나타났다. 특히 FFT 관련 feature가 상위권에 있지만, 모든 FFT bin을 사용한 것이 아니라 EDA에서 의미가 컸던 일부 band만 사용했다는 점이 중요하다.

`pdrop_pin`, `crest_pin`, `crest_po`, `cycle_len_ms`는 permutation importance만 보면 최상위는 아니지만, 물리적으로 설명하기 쉬운 feature다. 따라서 단순히 importance가 낮다는 이유만으로 제거하기보다는 ablation test로 확인하는 것이 좋다.

반대로 `aligned_mse`, `std_pin`은 현재 조합에서 독립적인 기여가 작게 나타났다. feature 수를 줄이는 실험을 한다면 우선 제거 후보로 볼 수 있다.

### 4.4 Class별 성능 해석

Compact 모델에서 상대적으로 잘 분류된 class는 다음과 같다.

- C2
- C3
- C4
- C6
- C9
- C11

특히 C2와 C6은 F1이 거의 1에 가까워 현재 feature set으로도 매우 잘 분리되었다.

반대로 약한 class는 다음과 같다.

- C5
- C7
- C8
- C10

C5는 정상 class인 C1과 많이 혼동되었고, C7/C8/C10은 서로 feature 영역이 겹치는 것으로 보인다. 따라서 다음 단계에서는 이 class들의 혼동을 줄이는 feature가 필요하다.

## 5. No-FFT 66-feature 모델

### 5.1 실험 목적

No-FFT 모델은 `fft_`로 시작하는 Fourier band feature를 제외하고, 나머지 EDA feature 66개를 모두 사용한 모델이다.

이 실험의 목적은 두 가지다.

1. FFT feature 없이도 time statistic, peak structure, stroke segment feature만으로 어느 정도 분류가 가능한지 확인
2. Compact 15-feature 모델보다 feature 수를 늘렸을 때 LOIO 성능, 특히 Individual 6 성능이 개선되는지 확인

### 5.2 LOIO 성능

| Held-out individual | n_test | Accuracy | Macro F1 | Weighted F1 |
|---:|---:|---:|---:|---:|
| 1 | 7,311 | 0.6950 | 0.6502 | 0.6540 |
| 2 | 7,867 | 0.8752 | 0.8716 | 0.8728 |
| 4 | 7,597 | 0.8722 | 0.8661 | 0.8700 |
| 5 | 7,977 | 0.8430 | 0.8308 | 0.8334 |
| 6 | 3,293 | 0.6893 | 0.6485 | 0.6493 |

평균 성능은 다음과 같다.

- 평균 accuracy: **0.7949**
- 평균 macro F1: **0.7734**

No-FFT 66-feature 모델은 compact 15-feature 모델보다 평균 accuracy와 평균 macro F1이 모두 높았다.

특히 Individual 6 성능이 크게 개선되었다.

- Compact 15-feature 모델 Individual 6 macro F1: **0.4449**
- No-FFT 66-feature 모델 Individual 6 macro F1: **0.6485**

다만 Individual 1에서는 compact 모델보다 성능이 낮아졌다. 따라서 feature를 많이 넣는 것이 모든 individual에서 항상 좋은 것은 아니며, individual별 성능 변화를 함께 봐야 한다.

### 5.3 주요 feature

Permutation importance 기준 상위 feature는 다음과 같다.

| Rank | Feature | Permutation macro-F1 drop | Feature group |
|---:|---|---:|---|
| 1 | `skew_po` | 0.0464 | time statistic |
| 2 | `peak_val_pin` | 0.0306 | peak structure |
| 3 | `peak_val_pdmp` | 0.0306 | peak structure |
| 4 | `peak_val_po` | 0.0300 | peak structure |
| 5 | `fall_slope_pdmp` | 0.0238 | peak structure |
| 6 | `rise_mean_pin` | 0.0230 | stroke segment |
| 7 | `dtw_dist` | 0.0158 | similarity/timing |

No-FFT 모델에서는 peak structure, stroke segment, time statistic 계열 feature들이 중요하게 나타났다. 즉, FFT를 제외하더라도 파형의 모양, 압력 peak, 상승/하강 구간의 통계가 class 구분에 의미 있는 정보를 제공한다.

## 6. 두 모델 비교

| 모델 | Feature 수 | FFT band 포함 여부 | 평균 Accuracy | 평균 Macro F1 | Individual 6 Macro F1 |
|---|---:|---|---:|---:|---:|
| Compact 15-feature | 15 | 일부 포함 | 0.7568 | 0.7276 | 0.4449 |
| No-FFT 66-feature | 66 | 제외 | 0.7949 | 0.7734 | 0.6485 |

성능만 보면 No-FFT 66-feature 모델이 더 좋았다. 평균 macro F1이 0.7276에서 0.7734로 증가했고, Individual 6 macro F1도 0.4449에서 0.6485로 개선되었다.

하지만 compact 15-feature 모델은 feature 수가 적고, 각 feature의 물리적 해석이 상대적으로 명확하다는 장점이 있다. 반면 no-FFT 66-feature 모델은 성능은 더 좋지만 feature 수가 많아 해석성과 관리 측면에서 부담이 있다.

따라서 현재 결과를 바탕으로 보면, 66개 feature를 모두 최종 모델에 넣기보다는 no-FFT 모델에서 중요하게 나온 feature 중 일부를 compact 모델에 추가하는 방식이 더 적절할 수 있다.

후보로 볼 수 있는 feature는 다음과 같다.

- `skew_po`
- `peak_val_pdmp`
- `peak_val_po`
- `fall_slope_pdmp`
- `rise_mean_pin`
- `drop_mean_pdmp`
- `xcorr_peak_pin_po`

이 feature들은 no-FFT 모델에서 중요도가 높았고, 물리적으로도 비교적 설명 가능하다.

## 7. 생성한 결과물

이번 실험을 통해 `WEEK4` 폴더 안에 다음 결과물을 생성했다.

### Compact 15-feature 모델

- `WEEK4/compact_15/loio_metrics.csv`
- `WEEK4/compact_15/classification_report_loio.csv`
- `WEEK4/compact_15/confusion_matrix_loio.csv`
- `WEEK4/compact_15/rf_gini_importance.csv`
- `WEEK4/compact_15/permutation_importance_by_fold.csv`
- `WEEK4/compact_15/permutation_importance_summary.csv`
- `WEEK4/compact_15/rf_classifier.joblib`
- `WEEK4/compact_15/model_metadata.json`
- `WEEK4/compact_15/figures/`

### No-FFT 66-feature 모델

- `WEEK4/no_fft_66/loio_metrics.csv`
- `WEEK4/no_fft_66/classification_report_loio.csv`
- `WEEK4/no_fft_66/confusion_matrix_loio.csv`
- `WEEK4/no_fft_66/rf_gini_importance.csv`
- `WEEK4/no_fft_66/permutation_importance_by_fold.csv`
- `WEEK4/no_fft_66/permutation_importance_summary.csv`
- `WEEK4/no_fft_66/rf_no_fft_all_features.joblib`
- `WEEK4/no_fft_66/model_metadata.json`
- `WEEK4/no_fft_66/figures/`

## 8. 발표용 요약

이번 주에는 Week1-3 EDA에서 도출된 feature를 이용해 Random Forest 기반 fault classification 모델을 학습했다. 평가는 LOIO 방식으로 수행하여, 새로운 individual에 대한 일반화 성능을 확인했다.

먼저 15개의 해석 가능한 feature만 사용한 compact 모델을 실행했다. 이 모델은 평균 accuracy 0.7568, 평균 macro F1 0.7276을 기록했다. 중요한 feature는 `fft_47_pin`, `std_pdmp`, `fft_13_pin`이었고, C2, C3, C4, C6은 잘 분류되었다. 하지만 Individual 6 hold-out에서 macro F1이 0.4449로 낮아 일반화 문제가 확인되었다.

그 다음 FFT band를 제외한 66개 feature를 사용한 no-FFT 모델을 실행했다. 이 모델은 평균 accuracy 0.7949, 평균 macro F1 0.7734로 compact 모델보다 성능이 높았다. 특히 Individual 6 macro F1이 0.6485로 개선되었다.

결론적으로, feature를 늘리면 성능과 Individual 6 일반화가 개선될 수 있다는 것을 확인했다. 그러나 66개 feature를 모두 사용하는 것은 해석성이 떨어질 수 있으므로, 다음 단계에서는 no-FFT 모델에서 중요했던 일부 feature만 compact 모델에 추가하는 중간 모델을 실험하는 것이 좋다.

## 9. 다음 단계

1. Compact 15-feature 모델에서 `aligned_mse`, `std_pin` 제거 ablation 수행
2. No-FFT 모델에서 중요했던 feature 일부를 compact 모델에 추가
3. Individual 6 macro F1 개선 여부 확인
4. C5/C7/C8/C10 confusion이 줄어드는지 확인
5. 최종 feature set은 성능과 물리적 해석 가능성을 함께 고려해 결정


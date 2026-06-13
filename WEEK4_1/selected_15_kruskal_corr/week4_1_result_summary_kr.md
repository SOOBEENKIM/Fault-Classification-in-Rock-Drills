# WEEK4_1 Feature Selection 재실행 결과

## 1. 실험 목적

이번 실험은 기존에 정해진 15개 feature를 그대로 쓰지 않고, 사용 가능한 feature 후보군에서 feature selection을 다시 수행한 뒤 Random Forest 모델을 학습해보는 것이다.

목표는 다음 두 가지다.

1. Kruskal-Wallis H 값과 feature 간 correlation 기준으로 15개 feature를 다시 선택한다.
2. 이렇게 다시 선택한 15개 feature가 기존 compact 15개 feature와 같은지, 그리고 RF + LOIO 성능이 어떻게 나오는지 확인한다.

## 2. 사용 가능한 후보 feature

현재 workspace에는 raw signal에서 전체 feature를 다시 생성하는 원본 `features_all.csv`가 없다. 따라서 이번 feature selection은 현재 사용 가능한 dataframe을 기준으로 수행했다.

후보 feature는 다음과 같다.

- no-FFT EDA feature 66개
- compact dataframe에 포함되어 있는 FFT feature 2개
  - `fft_13_pin`
  - `fft_47_pin`

즉 총 후보 feature 수는 **68개**이다.

주의할 점은 전체 FFT band 후보가 모두 있는 것은 아니라는 점이다. 따라서 이번 실험은 “모든 가능한 FFT feature까지 포함한 완전한 feature selection”이 아니라, 현재 workspace에서 사용 가능한 68개 feature 안에서 다시 선택한 실험이다.

## 3. Feature selection 방법

Feature selection은 다음 순서로 진행했다.

1. 각 feature에 대해 label별 Kruskal-Wallis H 값을 계산한다.
2. H 값이 큰 feature부터 순위를 매긴다.
3. Spearman correlation 기준으로 이미 선택된 feature와 절대상관계수 `0.90` 이상이면 중복 feature로 보고 제외한다.
4. 위 과정을 반복해서 15개 feature를 선택한다.

선택 코드는 다음 파일에 저장했다.

- `WEEK4_1/select_features_kruskal_corr.py`

학습 실행 코드는 다음 파일이다.

- `WEEK4_1/train_rf_from_df.py`
- `WEEK4_1/selected_15_kruskal_corr/run_train.sh`

## 4. 새로 선택된 15개 feature

Kruskal H + correlation filtering으로 다시 선택된 feature는 다음과 같다.

| Rank | Feature | Feature group |
|---:|---|---|
| 1 | `fft_47_pin` | fft band |
| 2 | `fft_13_pin` | fft band |
| 3 | `rise_mean_po` | stroke segment |
| 4 | `skew_po` | time statistic |
| 5 | `rise_mean_pin` | stroke segment |
| 6 | `peak_val_pin` | peak structure |
| 7 | `xcorr_peak` | similarity/timing |
| 8 | `rise_rms_pdmp` | stroke segment |
| 9 | `peak_time_ratio_pdmp` | peak structure |
| 10 | `peak_val_po` | peak structure |
| 11 | `drop_mean_pdmp` | stroke segment |
| 12 | `drop_rms_po` | stroke segment |
| 13 | `max_po` | time statistic |
| 14 | `xcorr_peak_pin_po` | cross-sensor correlation |
| 15 | `dtw_dist` | similarity/timing |

기존 compact 15개 feature와 겹친 feature는 5개였다.

겹친 feature:

- `fft_47_pin`
- `fft_13_pin`
- `peak_val_pin`
- `xcorr_peak`
- `dtw_dist`

따라서 같은 15개가 다시 선택되지는 않았다. 자동 selection 기준에서는 stroke segment, peak structure, `po` 관련 feature가 더 많이 선택되었다.

## 5. Random Forest LOIO 평가 결과

새로 선택된 15개 feature로 Random Forest 모델을 학습하고 LOIO 방식으로 평가했다.

| Held-out individual | n_test | Accuracy | Macro F1 | Weighted F1 |
|---:|---:|---:|---:|---:|
| 1 | 7,311 | 0.7836 | 0.7402 | 0.7416 |
| 2 | 7,867 | 0.8770 | 0.8735 | 0.8748 |
| 4 | 7,597 | 0.8750 | 0.8698 | 0.8710 |
| 5 | 7,977 | 0.8504 | 0.8456 | 0.8460 |
| 6 | 3,293 | 0.7710 | 0.7331 | 0.7302 |

평균 성능은 다음과 같다.

- 평균 accuracy: **0.8314**
- 평균 macro F1: **0.8124**

특히 기존 compact 15개 모델에서 가장 낮았던 Individual 6 성능이 이번 feature set에서는 macro F1 **0.7331**로 높게 나왔다.

## 6. 주요 feature importance

Permutation importance 기준 상위 feature는 다음과 같다.

| Rank | Feature | Permutation macro-F1 drop |
|---:|---|---:|
| 1 | `fft_47_pin` | 0.1842 |
| 2 | `fft_13_pin` | 0.0806 |
| 3 | `drop_mean_pdmp` | 0.0661 |
| 4 | `skew_po` | 0.0628 |
| 5 | `rise_mean_pin` | 0.0349 |
| 6 | `peak_val_po` | 0.0316 |
| 7 | `peak_val_pin` | 0.0239 |
| 8 | `peak_time_ratio_pdmp` | 0.0223 |
| 9 | `rise_rms_pdmp` | 0.0207 |
| 10 | `dtw_dist` | 0.0195 |

상위 importance를 보면 `fft_47_pin`, `fft_13_pin`은 여전히 강한 feature로 유지되었다. 여기에 `drop_mean_pdmp`, `skew_po`, `rise_mean_pin`, `peak_val_po` 같은 no-FFT 계열 feature들이 추가로 중요한 역할을 했다.

## 7. 기존 compact 15개와의 차이

이번 자동 feature selection은 기존 compact 15개와 완전히 같은 feature를 선택하지 않았다.

기존 compact feature에는 `cycle_len_ms`, `pdrop_pin`, `mean_pin`, `mean_po`, `std_pin`, `std_pdmp`, `crest_pin`, `crest_po`, `spec_entropy_pin`, `aligned_mse`처럼 해석 가능성을 고려한 feature들이 많이 포함되어 있었다.

반면 이번 selection은 Kruskal H와 correlation 기준을 사용했기 때문에, class별 분리력이 큰 feature가 우선적으로 선택되었다. 그 결과 `rise_mean_po`, `skew_po`, `rise_mean_pin`, `rise_rms_pdmp`, `peak_time_ratio_pdmp`, `drop_mean_pdmp`, `xcorr_peak_pin_po` 같은 feature가 새로 선택되었다.

즉 차이는 다음처럼 정리할 수 있다.

- 기존 compact 15개: 물리적 해석과 EDA 판단이 많이 반영된 feature set
- WEEK4_1 새 15개: Kruskal H와 correlation filtering을 기준으로 자동 선택한 feature set

## 8. 해석

이번 실험에서는 자동 feature selection으로 선택된 15개 feature가 기존 compact 15개보다 LOIO 평균 성능이 높게 나왔다.

특히 Individual 6 성능이 크게 개선된 점이 중요하다. 이는 기존 compact feature set에 없던 stroke segment, peak structure, cross-sensor correlation feature들이 individual 간 일반화에 도움을 줄 수 있음을 시사한다.

다만 이번 결과만으로 새 feature set을 바로 최종 선택하는 것은 조심해야 한다. 자동 selection은 성능 중심으로 feature를 고르기 때문에 물리적 해석 가능성이나 feature 안정성은 별도로 확인해야 한다.

따라서 다음 단계에서는 이번에 선택된 feature 중 중요도가 높은 feature를 기존 compact feature set에 일부 추가하거나, ablation test를 통해 어떤 feature가 실제로 Individual 6과 약한 class 개선에 기여하는지 확인하는 것이 좋다.

## 9. 생성된 결과물

이번 실험에서 생성한 주요 파일은 다음과 같다.

- `feature_selection_ranking.csv`
  - 전체 68개 후보 feature의 Kruskal H ranking
- `feature_selection_audit.csv`
  - correlation filtering 과정에서 선택/제외된 feature 기록
- `selected_vs_original_compact_15.csv`
  - 새로 선택된 15개와 기존 compact 15개의 비교
- `df/selected_15_feature_list.csv`
  - 새로 선택된 15개 feature list
- `df/full_selected_15_kruskal_corr_labeled.csv`
  - 새 feature set으로 구성한 labeled dataframe
- `loio_metrics.csv`
  - LOIO individual별 성능
- `classification_report_loio.csv`
  - class별 precision, recall, F1
- `confusion_matrix_loio.csv`
  - confusion matrix
- `rf_gini_importance.csv`
  - RF Gini importance
- `permutation_importance_summary.csv`
  - permutation importance 요약
- `rf_selected_15_kruskal_corr.joblib`
  - 최종 RF 모델 파일

## 10. 결론

Feature selection을 다시 수행했을 때 기존 compact 15개와 동일한 feature가 선택되지는 않았다.

총 15개 중 5개만 겹쳤고, 새 feature set은 no-FFT 계열의 stroke segment, peak structure, cross-sensor correlation feature를 더 많이 포함했다.

새 feature set의 Random Forest LOIO 성능은 평균 macro F1 **0.8124**로 좋게 나왔고, Individual 6 macro F1도 **0.7331**로 개선되었다.

따라서 이번 실험은 “기존 feature set을 그대로 쓰는 것” 외에도, 통계적 ranking과 중복 제거를 이용해 더 성능 좋은 compact feature set을 구성할 가능성이 있음을 보여준다.


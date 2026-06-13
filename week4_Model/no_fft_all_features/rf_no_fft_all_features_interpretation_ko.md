# No-FFT 전체 EDA Feature RF 실험 결과

## Feature 구성

- 전체 입력 feature 수: **66** (전체 EDA 과정에서 선택된 feature)
- 제외한 feature: `fft_`로 시작하는 모든 Fourier band energy feature
- 유지한 feature: 시간 통계, pressure drop, waveform similarity, stroke segment 통계, peak structure, spectral entropy, sensor 간 correlation

## LOIO 성능

- 평균 accuracy: **0.7949**
- 평균 macro F1: **0.7734**
- 최종 RF OOB score: **0.9817**

| Held-out individual | n_test | Accuracy | Macro F1 | Weighted F1 |
|---:|---:|---:|---:|---:|
| 1 | 7311 | 0.6950 | 0.6502 | 0.6540 |
| 2 | 7867 | 0.8752 | 0.8716 | 0.8728 |
| 4 | 7597 | 0.8722 | 0.8661 | 0.8700 |
| 5 | 7977 | 0.8430 | 0.8308 | 0.8334 |
| 6 | 3293 | 0.6893 | 0.6485 | 0.6493 |

## 상위 Feature Importance

Permutation importance는 LOIO test fold에서 feature를 섞었을 때 macro F1이 얼마나 떨어지는지를 본 값이다. 이 실험처럼 feature가 많을 때는 RF Gini보다 permutation importance를 우선해서 해석하는 것이 낫다.

| Rank | Feature | Group | RF Gini | Permutation macro-F1 drop |
|---:|---|---|---:|---:|
| 1 | `skew_po` | time_stat | 0.0525 | 0.0464 |
| 2 | `peak_val_pin` | peak_structure | 0.0428 | 0.0306 |
| 3 | `peak_val_pdmp` | peak_structure | 0.0302 | 0.0306 |
| 4 | `peak_val_po` | peak_structure | 0.0306 | 0.0300 |
| 5 | `fall_slope_pdmp` | peak_structure | 0.0334 | 0.0238 |
| 6 | `rise_mean_pin` | stroke_segment | 0.0365 | 0.0230 |
| 7 | `dtw_dist` | similarity_timing | 0.0338 | 0.0158 |
| 8 | `drop_mean_pdmp` | stroke_segment | 0.0341 | 0.0117 |
| 9 | `rise_mean_pdmp` | stroke_segment | 0.0319 | 0.0108 |
| 10 | `xcorr_peak_pin_po` | cross_sensor_corr | 0.0229 | 0.0106 |
| 11 | `drop_std_po` | stroke_segment | 0.0108 | 0.0103 |
| 12 | `skew_pin` | time_stat | 0.0163 | 0.0103 |
| 13 | `drop_mean_pin` | stroke_segment | 0.0243 | 0.0096 |
| 14 | `peak_time_ratio_pdmp` | peak_structure | 0.0194 | 0.0092 |
| 15 | `kurt_po` | time_stat | 0.0102 | 0.0085 |
| 16 | `drop_rms_po` | stroke_segment | 0.0147 | 0.0069 |
| 17 | `mean_po` | time_stat | 0.0271 | 0.0068 |
| 18 | `rise_mean_po` | stroke_segment | 0.0280 | 0.0058 |
| 19 | `drop_mean_po` | stroke_segment | 0.0274 | 0.0054 |
| 20 | `fall_slope_pin` | peak_structure | 0.0117 | 0.0053 |
| 21 | `skew_pdmp` | time_stat | 0.0105 | 0.0050 |
| 22 | `xcorr_peak_pdmp_pin` | cross_sensor_corr | 0.0248 | 0.0037 |
| 23 | `kurt_pin` | time_stat | 0.0061 | 0.0033 |
| 24 | `xcorr_lag_pdmp_pin` | cross_sensor_corr | 0.0254 | 0.0031 |
| 25 | `crest_pin` | time_stat | 0.0068 | 0.0030 |

## Feature Group별 기여

| Group | n_features | Gini sum | Permutation drop sum | Permutation drop mean |
|---|---:|---:|---:|---:|
| peak_structure | 12 | 0.2076 | 0.1362 | 0.0114 |
| time_stat | 24 | 0.2930 | 0.1020 | 0.0042 |
| stroke_segment | 18 | 0.3075 | 0.0947 | 0.0053 |
| similarity_timing | 4 | 0.0667 | 0.0187 | 0.0047 |
| cross_sensor_corr | 4 | 0.0796 | 0.0167 | 0.0042 |
| spectral_entropy | 3 | 0.0191 | 0.0019 | 0.0006 |
| pressure_drop | 1 | 0.0266 | -0.0018 | -0.0018 |

## 클래스별 성능

| Label | Precision | Recall | F1 | Support |
|---:|---:|---:|---:|---:|
| 1 | 0.7279 | 0.6884 | 0.7076 | 3023 |
| 2 | 1.0000 | 1.0000 | 1.0000 | 3492 |
| 3 | 0.8704 | 0.8710 | 0.8707 | 3070 |
| 4 | 0.9857 | 0.9771 | 0.9814 | 3101 |
| 5 | 0.7830 | 0.7313 | 0.7563 | 3074 |
| 6 | 0.9720 | 1.0000 | 0.9858 | 3058 |
| 7 | 0.6339 | 0.5590 | 0.5941 | 3154 |
| 8 | 0.6248 | 0.4623 | 0.5314 | 3119 |
| 9 | 0.8153 | 0.8201 | 0.8177 | 3057 |
| 10 | 0.5684 | 0.8045 | 0.6662 | 2691 |
| 11 | 0.8789 | 0.9754 | 0.9246 | 3206 |

## 해석

푸리에 band feature를 제거하고 전체 EDA feature를 사용하면, 모델은 시간 통계와 stroke segment, peak structure, similarity feature에 더 많이 의존한다. 이 실험은 고주파 FFT band 없이도 분류가 어느 정도 가능한지 확인하는 ablation 성격이다.

기존 compact 모델과 비교할 때 봐야 할 포인트는 두 가지다.

1. 평균 LOIO macro F1이 개선되는가
2. Individual 6 hold-out 성능이 개선되는가

만약 전체 no-FFT 모델이 compact 모델보다 크게 좋아지지 않는다면, feature를 많이 늘리는 이점이 제한적이라는 의미다. 반대로 특정 class나 individual 6에서 개선이 있다면, 상위 no-FFT feature 중 해석 가능한 것만 compact feature set에 선별적으로 추가하는 전략이 좋다.

## Compact 15-feature 모델과 비교

| Model | n_features | FFT band 포함 | LOIO mean accuracy | LOIO mean macro F1 | Ind 6 macro F1 |
|---|---:|---|---:|---:|---:|
| Compact RF | 15 | 일부 포함: `fft_13_pin`, `fft_47_pin` | 0.7568 | 0.7276 | 0.4449 |
| No-FFT All EDA RF | 66 | 제외 | 0.7949 | 0.7734 | 0.6485 |

No-FFT 전체 feature 모델은 compact 모델보다 평균 macro F1이 **+0.0458** 높다. 특히 compact 모델에서 가장 약했던 Individual 6 hold-out macro F1이 **0.4449 → 0.6485**로 크게 개선되었다.

다만 이 개선은 feature 수가 15개에서 66개로 늘어난 결과이므로, 최종 모델에 그대로 66개를 모두 넣는 것은 해석성과 feature 관리 측면에서 부담이 있다. 따라서 이 실험의 가장 중요한 의미는 “FFT 없이도 성능을 보완하는 feature군이 무엇인지”를 찾는 것이다.

## 최종 feature 선별 관점의 시사점

No-FFT 전체 모델에서 상위권에 오른 feature는 크게 세 부류다.

1. **Peak structure**
   - `peak_val_pin`
   - `peak_val_pdmp`
   - `peak_val_po`
   - `fall_slope_pdmp`
   - `peak_time_ratio_pdmp`

2. **Stroke segment statistics**
   - `rise_mean_pin`
   - `drop_mean_pdmp`
   - `rise_mean_pdmp`
   - `drop_std_po`
   - `drop_mean_pin`

3. **Distribution shape**
   - `skew_po`
   - `skew_pin`
   - `kurt_po`

기존 compact 모델에 이미 들어간 feature 중에서는 `peak_val_pin`, `dtw_dist`, `mean_po`, `crest_pin`이 no-FFT 전체 모델에서도 일정 기여를 보였다. 반대로 `pdrop_pin`은 이 전체 feature 조합에서는 permutation importance가 음수에 가까웠다. 이는 p-drop 자체가 무의미하다는 뜻이라기보다, stroke segment와 peak 구조 feature들이 들어오면 p-drop의 독립 기여가 줄어든다는 의미로 해석하는 것이 안전하다.

## 다음 실험 제안

최종 feature를 너무 많이 만들지 않겠다는 원칙을 유지한다면, 66개 전체를 쓰기보다 다음 후보만 compact 모델에 추가하는 중간 모델을 실험하는 것이 좋다.

- `skew_po`
- `peak_val_pdmp`
- `peak_val_po`
- `fall_slope_pdmp`
- `rise_mean_pin`
- `drop_mean_pdmp`
- `xcorr_peak_pin_po`

이 7개는 no-FFT 전체 모델에서 상위권에 있으면서, 물리적 해석도 비교적 가능하다. 다음 단계에서는 기존 15개 compact feature에 이 후보들을 하나씩 또는 그룹별로 추가하는 ablation을 수행하고, Individual 6 macro F1과 C5/C7/C8/C10 혼동이 실제로 줄어드는지 확인하면 된다.

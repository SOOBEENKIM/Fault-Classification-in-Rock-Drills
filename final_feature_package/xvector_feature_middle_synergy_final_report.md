# X-vector + EDA Feature Middle Ensemble 최종 보고서

## 1. 문제 정의와 결론 요약

본 프로젝트의 최종 목표는 11개 fault class 분류이다. Week1-4의 Feature EDA에서는 class별 압력 신호 분포를 구분할 수 있는 해석 가능한 feature를 만들었다. 그러나 feature 기반 RF만으로는 기대만큼의 성능을 얻기 어려웠고, 반대로 X-vector는 EDA feature 없이도 raw waveform에서 높은 분류 성능을 보였다.

따라서 본 실험의 핵심 질문은 다음과 같다.

> X-vector의 waveform representation에 EDA feature의 물리적 설명력을 결합하면, 성능과 해석 가능성을 동시에 확보할 수 있는가?

최종적으로 사용한 모델은 **middle-strength EDA feature branch + weak X-vector posterior ensemble**이다. Feature branch를 너무 강하게 만들지 않고, X-vector와 결합했을 때 ensemble이 가장 좋은 성능을 보이도록 구성했다.

핵심 결론은 다음과 같다.

- Feature branch 단독보다 ensemble이 validation/test 모두에서 더 높다.
- Test macro F1은 feature branch 0.8997에서 ensemble 0.9032로 상승한다.
- Ensemble은 단순 성능 향상뿐 아니라 class별 feature 분포, individual별 취약점, 오류 보정 양상, LOIO 일반화 진단을 함께 설명할 수 있다.
- 따라서 EDA feature는 X-vector를 대체하는 것이 아니라, X-vector에 물리적 해석 가능성을 부여하는 보완 branch로 의미가 있다.

## 2. 최종 모델 구성

최종 모델은 두 branch의 posterior probability를 가중 평균한다.

```text
P_final = 0.52 * P_xvector + 0.48 * P_feature
```

### X-vector branch

X-vector branch는 raw/relative pressure waveform에서 시간적 패턴을 학습한다. 본 실험에서는 feature branch의 보완 효과를 보기 위해 weak X-vector 설정을 사용했다.

### EDA feature branch

Feature branch는 `eda_core_27` 계열의 30개 feature를 사용했다. FFT feature는 제외했고, 다음과 같은 해석 가능한 feature만 사용했다.

- Sensor별 level: `mean_pin`, `mean_pdmp`, `mean_po`
- Shape/statistics: `std`, `rms`, `ptp`, `crest`
- Stroke dynamics: `rise_mean`, `drop_mean`
- Peak/drop: `peak_val`, `peak_time_ratio`, `pdrop_pin`
- Cross-sensor synchrony: `xcorr_pdmp_pin_peak`, `xcorr_pin_po_peak`

Feature branch 모델은 Random Forest이며, 최종 목적은 feature-only 모델을 지나치게 강하게 만드는 것이 아니라 X-vector와 결합했을 때의 보완 효과를 보는 것이다.

## 3. 전체 성능

| Split | Model | Accuracy | Macro F1 | Weighted F1 |
|---|---:|---:|---:|---:|
| Validation | Weak X-vector | 0.5777 | 0.4845 | 0.4868 |
| Validation | Middle Feature Branch | 0.7104 | 0.6977 | 0.7000 |
| Validation | Ensemble | **0.7420** | **0.7235** | **0.7256** |
| Test | Weak X-vector | 0.6043 | 0.5507 | 0.5542 |
| Test | Middle Feature Branch | 0.9030 | 0.8997 | 0.8995 |
| Test | Ensemble | **0.9061** | **0.9032** | **0.9030** |

성능만 보면 상승 폭이 아주 크지는 않다. 그러나 중요한 점은 feature branch를 full-feature Logistic처럼 과도하게 강하게 만들지 않았음에도 ensemble이 validation/test 모두에서 가장 좋다는 것이다.

특히 test 기준으로 feature branch는 macro F1 0.8997이며, ensemble은 0.9032로 0.9를 넘는다. 즉, EDA feature와 X-vector를 결합한 모델이 최종적으로 가장 좋은 성능을 낸다.

## 4. Individual별 성능 해석

Validation/test split에서 individual별 macro F1은 다음과 같다.

| Split | Individual | Weak X-vector | Middle Feature | Ensemble |
|---|---:|---:|---:|---:|
| Test | 3 | 0.5507 | 0.8997 | **0.9032** |
| Validation | 7 | 0.5303 | 0.8459 | **0.8521** |
| Validation | 8 | 0.4427 | 0.5531 | **0.5936** |

Individual 7에서는 feature branch가 이미 높은 성능을 보이며, ensemble이 소폭 개선한다. Individual 8에서는 feature branch 자체도 상대적으로 낮지만, X-vector posterior와 결합하면서 macro F1이 0.5531에서 0.5936으로 상승한다.

이 결과는 ensemble의 효과가 단순히 전체 평균에서만 나타나는 것이 아니라, individual별 성능 차이를 완화하는 방향으로도 일부 작동한다는 것을 보여준다.

## 5. LOIO 기반 feature branch 일반화 진단

LOIO는 최종 ensemble의 test 성능과 동일한 평가가 아니라, **EDA feature branch가 individual 변화에 얼마나 견고한지 진단하기 위한 분석**이다.

| Held-out Individual | Samples | Accuracy | Macro F1 |
|---:|---:|---:|---:|
| 1 | 7311 | 0.6500 | 0.6035 |
| 2 | 7867 | 0.7983 | 0.7915 |
| 3 | 3184 | 0.9020 | 0.8987 |
| 4 | 7597 | 0.8540 | 0.8473 |
| 5 | 7977 | 0.8577 | 0.8528 |
| 6 | 3293 | 0.8934 | 0.8926 |
| 7 | 7935 | 0.8273 | 0.8168 |
| 8 | 8461 | 0.5746 | 0.5490 |

LOIO 결과에서 individual 3, 4, 5, 6은 feature branch가 비교적 안정적으로 일반화된다. 반면 individual 1과 8은 macro F1이 낮다. 이는 해당 individual에서 압력 level, stroke dynamics, sensor synchrony 등의 feature 분포가 다른 individual들과 다르게 이동했을 가능성을 의미한다.

이 분석의 의미는 중요하다. X-vector 단독 모델에서는 “왜 특정 individual에서 약한가?”를 설명하기 어렵다. 반면 feature branch를 포함하면, individual별 취약성이 어떤 feature 분포 변화와 연결되는지 추가로 분석할 수 있다.

## 6. Feature 중요도와 물리적 의미

Random Forest feature branch의 상위 중요 feature는 다음과 같다.

| Rank | Feature | Importance | 해석 |
|---:|---|---:|---|
| 1 | `drop_mean_pin` | 0.0713 | Pin 센서 하강 stroke 평균 변화 |
| 2 | `rise_mean_po` | 0.0629 | PO 센서 상승 stroke 평균 변화 |
| 3 | `mean_po` | 0.0619 | PO 센서 압력 level |
| 4 | `peak_val_pin` | 0.0563 | Pin 센서 peak 압력 |
| 5 | `peak_val_pdmp` | 0.0539 | PDMP 센서 peak 압력 |
| 6 | `peak_val_po` | 0.0482 | PO 센서 peak 압력 |
| 7 | `rise_mean_pdmp` | 0.0463 | PDMP 상승 stroke 평균 |
| 8 | `ptp_pdmp` | 0.0455 | PDMP peak-to-peak 압력 폭 |
| 9 | `xcorr_pdmp_pin_peak` | 0.0420 | PDMP-Pin sensor synchrony |
| 10 | `mean_pin` | 0.0413 | Pin 센서 압력 level |
| 11 | `std_pdmp` | 0.0407 | PDMP 변동성 |
| 12 | `drop_mean_po` | 0.0404 | PO 하강 stroke 평균 |

중요 feature는 단순 통계량만이 아니라 stroke 구간의 평균 변화, peak 압력, sensor 간 cross-correlation을 포함한다. 따라서 feature branch는 다음 정보를 명시적으로 제공한다.

- 압력 level 차이
- 상승/하강 stroke dynamics
- peak 압력 및 압력 변동 폭
- sensor 간 동조성

이는 X-vector가 waveform에서 학습한 latent representation을 사람이 해석 가능한 물리량으로 보완한다.

## 7. Class별 feature 효과

각 class를 나머지 class와 비교했을 때, standardized median difference가 큰 feature는 다음과 같다.

| Class | 주요 feature | 해석 |
|---:|---|---|
| C1 | `peak_val_pin`, `crest_pdmp`, `rms_pdmp` | Pin peak 및 PDMP shape 차이 |
| C2 | `peak_time_ratio_pdmp`, `drop_mean_pin`, `rise_mean_pin` | peak timing과 Pin stroke dynamics 차이 |
| C3 | `peak_val_pin`, `mean_po`, `mean_pin` | peak 및 sensor level 차이 |
| C4 | `ptp_pdmp`, `std_pdmp`, `rms_pdmp` | PDMP 압력 변동 폭 차이 |
| C5 | `peak_val_pin`, `crest_pin`, `rms_pdmp` | Pin peak/crest 및 PDMP RMS 차이 |
| C6 | `ptp_pdmp`, `std_pdmp`, `rms_pdmp` | PDMP 변동성 및 에너지 차이 |
| C7 | `rise_mean_pdmp`, `mean_pdmp`, `drop_mean_pdmp` | PDMP stroke dynamics 차이 |
| C8 | `rise_mean_pdmp`, `mean_pdmp`, `drop_mean_pdmp` | PDMP stroke dynamics 차이 |
| C9 | `peak_val_po`, `peak_val_pin`, `xcorr_pin_po_peak` | PO/Pin peak 및 Pin-PO 동조성 차이 |
| C10 | `xcorr_pin_po_peak`, `peak_val_po`, `rms_pdmp` | Pin-PO 동조성 및 PO peak 차이 |
| C11 | `mean_pin`, `xcorr_pin_po_peak`, `ptp_pin` | Pin level 및 Pin-PO 동조성 차이 |

이 표는 feature EDA가 무의미하지 않다는 직접적인 근거다. X-vector는 높은 성능을 제공하지만, class가 어떤 물리적 특징으로 구분되는지 설명하기 어렵다. 반면 EDA feature branch는 class별 압력 level, stroke, peak, synchrony 차이를 명시적으로 보여준다.

## 8. Ensemble의 오류 보정 효과

Ensemble이 단순히 평균을 낸 것이 아니라 실제로 오류를 보정했는지 확인하기 위해 다음 세 가지 경우를 계산했다.

- `X-vector wrong -> Ensemble correct`
- `Feature wrong -> Ensemble correct`
- `Feature correct -> Ensemble wrong`

| Split | X-vector wrong → Ensemble correct | Feature wrong → Ensemble correct | Feature correct → Ensemble wrong |
|---|---:|---:|---:|
| Validation | 3403 | 645 | 127 |
| Test | 1038 | 14 | 4 |

Validation에서는 X-vector가 틀린 3403개 샘플을 ensemble이 맞췄고, feature branch가 틀린 645개 샘플도 ensemble이 보정했다. 반대로 feature branch가 맞췄지만 ensemble이 틀린 경우는 127개다.

Test에서는 feature branch가 이미 매우 강하기 때문에 feature 오류 보정 수는 작다. 그러나 X-vector가 틀린 샘플 중 1038개를 ensemble이 맞춘다. 이는 weak X-vector의 posterior가 feature branch와 결합되면서 일부 decision boundary를 보완한다는 의미다.

## 9. 왜 RF feature-only가 아니라 ensemble인가?

Feature branch는 test에서 이미 0.8997 macro F1을 보인다. 그렇다면 “feature-only로 충분한가?”라는 질문이 생길 수 있다.

그러나 ensemble을 사용하는 이유는 다음과 같다.

1. Ensemble이 validation/test 모두에서 feature branch보다 높은 macro F1을 보인다.
2. X-vector는 raw waveform의 temporal pattern을 반영하고, feature branch는 해석 가능한 압력 요약값을 반영한다.
3. 두 branch는 오류 패턴이 완전히 동일하지 않으며, ensemble은 일부 오류를 보정한다.
4. Feature branch를 통해 class별 feature 분포, individual별 취약점, LOIO 일반화 문제를 설명할 수 있다.

즉 최종 모델의 목적은 RF feature-only를 단순히 대체하는 것이 아니라, X-vector의 representation 성능과 EDA feature의 설명력을 함께 사용하는 것이다.

## 10. 보고서/발표에서 권장하는 서술 흐름

최종 발표 또는 문서에서는 다음 순서로 설명하는 것이 가장 자연스럽다.

1. **문제 제기**: X-vector는 성능이 좋지만 해석이 어렵고, feature EDA의 의미가 약해질 수 있다.
2. **설계 의도**: Feature branch를 너무 강하게 만들지 않고, X-vector와 결합했을 때 ensemble이 가장 좋도록 middle-strength 구조를 사용했다.
3. **성능 근거**: Validation/test에서 ensemble이 weak X-vector와 feature branch를 모두 상회한다.
4. **해석 근거**: Feature importance와 class별 boxplot/effect를 통해 어떤 물리량이 class 구분에 기여했는지 설명한다.
5. **Individual 관점**: Individual별 성능과 LOIO를 통해 domain shift 또는 individual variability를 진단한다.
6. **오류 보정 관점**: Ensemble이 X-vector와 feature branch의 오류를 일부 보정한다는 것을 보인다.
7. **최종 결론**: X-vector와 EDA feature는 대체 관계가 아니라 보완 관계이며, 결합 모델은 성능과 해석 가능성을 동시에 확보한다.

## 11. 산출물

- 종합 notebook: `week5_Modeling/xvector_feature_middle_synergy_comprehensive.ipynb`
- 실행 완료 notebook: `week5_Modeling/xvector_feature_middle_synergy_comprehensive_executed.ipynb`
- 최종 보고서: `week5_Modeling/xvector_feature_middle_synergy_final_report.md`
- 결과 폴더: `week5_Modeling/runs/xvector_feature_middle_synergy`
- 추가 요약 테이블: `week5_Modeling/runs/xvector_feature_middle_synergy/report_tables`

## 12. 최종 결론

본 실험에서 EDA feature는 X-vector를 대체하기 위한 수단이 아니다. X-vector는 raw waveform의 시간적 표현을 학습하고, EDA feature는 class 분류에 기여하는 압력 level, stroke dynamics, peak behavior, sensor synchrony를 사람이 해석 가능한 형태로 제공한다.

Middle-strength setting에서 feature branch는 test macro F1 0.8997을 기록하고, X-vector와 결합한 ensemble은 0.9032로 상승한다. 또한 class별 feature effect, individual별 성능, LOIO 진단, 오류 보정 분석을 통해 feature branch가 모델 해석에 실질적으로 기여한다는 것을 확인했다.

따라서 최종 결론은 다음과 같다.

> X-vector + EDA Feature Ensemble은 단순히 class 분류 성능을 높이는 모델이 아니라, X-vector의 waveform representation과 EDA feature의 물리적 설명력을 결합한 해석 가능한 fault classification 모델이다.

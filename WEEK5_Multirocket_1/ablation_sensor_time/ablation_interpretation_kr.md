# MultiRocket Sensor/Time-window Ablation 해석

## 목적

MultiRocket 단독 모델이 단순히 성능만 좋은지, 아니면 실제로 어떤 센서와 파형 구간에 의존해서 분류하는지 확인하기 위해 ablation 실험을 진행했다.

방법은 학습된 LOIO fold별 MultiRocket 모델을 그대로 사용하고, test fold 입력에서 특정 센서 또는 시간 구간을 가린 뒤 macro F1이 얼마나 떨어지는지 비교하는 방식이다.

- Baseline mean macro F1: 0.9723
- Masking 방식: fold 표준화 이후 선택한 값들을 0으로 치환
- 표준화 이후 0은 학습 데이터 평균값에 해당하므로, 해당 센서/구간 정보를 평균적인 신호로 대체한 것으로 해석할 수 있다.

## 센서별 의존도

| Ablation | Mean Macro F1 | Drop |
|---|---:|---:|
| pin raw + 정상 대비 차이 신호 제거 | 0.0151 | 0.9572 |
| po raw + 정상 대비 차이 신호 제거 | 0.0154 | 0.9569 |
| 전체 raw channel 제거 | 0.0202 | 0.9521 |
| 전체 정상 대비 차이 channel 제거 | 0.1074 | 0.8650 |
| pdmp raw + 정상 대비 차이 신호 제거 | 0.3489 | 0.6234 |

해석하면, 모델은 `pin`과 `po`에 가장 크게 의존한다. `pdmp`도 영향을 주지만, `pin`/`po`만큼 결정적인 수준은 아니다. 또한 raw waveform을 제거했을 때 성능 하락이 매우 크기 때문에, 최종 판단은 수동 통계량보다 파형 자체의 local pattern에 강하게 의존한다고 볼 수 있다.

## 시간 구간별 의존도

| Ablation | Mean Macro F1 | Drop |
|---|---:|---:|
| 0-25% 초반 구간 제거 | 0.0185 | 0.9539 |
| 50-75% decay 구간 제거 | 0.0507 | 0.9217 |
| 25-50% rise/peak 구간 제거 | 0.1173 | 0.8551 |
| 75-100% 후반/drop 구간 제거 | 0.1919 | 0.7805 |

초반 0-25% 구간과 50-75% decay 구간을 제거했을 때 성능 하락이 가장 컸다. 즉 MultiRocket은 전체 파형을 균일하게 보는 것이 아니라, stroke 시작부의 응답과 중후반부 감쇠/변화 구간에서 고장 분류에 중요한 패턴을 잡는 것으로 해석할 수 있다.

## 발표용 해석

이번 실험은 feature 기반 모델이 MultiRocket보다 성능이 낮았더라도, EDA와 feature 분석이 의미 없다는 결론이 아님을 보여준다.

Feature EDA에서는 pressure drop, peak shift, oscillation, 정상 대비 차이 같은 물리적 변화가 중요하다고 봤고, ablation 결과에서도 MultiRocket이 실제로 `pin`, `po`, 초반 응답, decay 구간 같은 물리적으로 해석 가능한 파형 영역에 크게 의존하는 것으로 나타났다.

따라서 발표에서는 다음처럼 정리할 수 있다.

> 수동 feature를 직접 분류기에 넣었을 때는 LOIO 일반화 성능이 MultiRocket보다 낮았다.  
> 그러나 ablation 결과를 보면 MultiRocket이 임의의 black-box로 동작한 것이 아니라, EDA에서 중요하다고 본 압력 파형의 특정 센서와 시간 구간에 강하게 의존했다.  
> 즉 최종 성능은 파형 기반 자동 feature extraction이 담당하고, 수동 feature와 EDA는 모델이 보는 물리적 근거를 설명하는 역할로 사용한다.

## 주의점

이 실험은 masked input으로 모델을 다시 학습한 것이 아니라, 학습된 모델의 test 입력 일부를 가려서 평가한 것이다. 따라서 결과는 "이 센서만으로 학습하면 성능이 얼마인가"가 아니라, "이미 학습된 MultiRocket이 이 정보에 얼마나 의존했는가"로 해석해야 한다.

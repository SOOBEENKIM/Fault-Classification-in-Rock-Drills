# final_feature_package 재실행 점검 및 발표 메모

## 재실행 여부

`xvector_feature_middle_synergy_comprehensive_executed.ipynb`의 code cell을 컨테이너 환경에서 순서대로 재실행했다.

- 실행 위치: `final_feature_package`
- 실행 결과: 정상 완료
- 주요 결과 CSV와 report table 값은 기존 보고서의 수치와 일치함

## 핵심 성능 결과

| Split | Weak XVector | Feature RF | Ensemble |
|---|---:|---:|---:|
| Validation Macro F1 | 0.4845 | 0.6977 | 0.7235 |
| Test Macro F1 | 0.5507 | 0.8997 | 0.9032 |

해석:

- Ensemble은 validation/test 모두에서 가장 높다.
- Test 기준 Feature RF 대비 Ensemble 개선은 `0.8997 -> 0.9032`로 약 `+0.0034`이다.
- 따라서 "큰 성능 향상"보다는 "소폭 성능 개선 + feature 기반 해석 가능성 확보"로 설명하는 것이 정확하다.

## Individual별 해석

Validation individual별 macro F1:

| Individual | Weak XVector | Feature RF | Ensemble |
|---:|---:|---:|---:|
| 7 | 0.5303 | 0.8459 | 0.8521 |
| 8 | 0.4427 | 0.5531 | 0.5936 |

Test individual별 macro F1:

| Individual | Weak XVector | Feature RF | Ensemble |
|---:|---:|---:|---:|
| 3 | 0.5507 | 0.8997 | 0.9032 |

해석:

- Ind8은 feature branch도 낮지만 ensemble을 통해 `0.5531 -> 0.5936`으로 개선된다.
- Ind8의 낮은 성능은 feature distribution shift 그림과 연결해서 설명할 수 있다.
- 다만 "성능 저하 원인이 무조건 distribution shift"라고 단정하지 말고, "feature 분포 이동이 관찰되며 성능 저하의 가능한 원인으로 해석된다"라고 말하는 것이 안전하다.

## 오분류 보정 효과

Test에서 XVector가 틀렸지만 Ensemble이 맞춘 sample 수:

- C1: 136
- C3: 45
- C5: 222
- C7: 277
- C8: 91
- C10: 242

해석:

- Weak XVector의 오류 중 일부를 feature branch 결합이 보정한다.
- Feature RF가 이미 강하기 때문에 test에서 Feature wrong -> Ensemble correct 수는 크지 않다.
- 따라서 ensemble의 핵심 효과는 "XVector 단독 오류를 feature branch가 보완"하는 쪽에 가깝다.

## 주의해야 할 점

1. XVector는 강한 최종 모델이 아니라 약하게 학습된 branch이다.
   - 발표에서 "XVector를 일부러 성능 낮게 만들었다"라고 표현하면 위험하다.
   - 대신 "feature branch의 보완 효과를 보기 위해 capacity-constrained waveform branch를 사용했다"라고 설명한다.

2. Feature RF가 test 성능의 대부분을 담당한다.
   - Weak XVector test macro F1: 0.5507
   - Feature RF test macro F1: 0.8997
   - Ensemble test macro F1: 0.9032
   - 따라서 "XVector와 feature가 대등하게 결합해서 크게 좋아졌다"는 주장은 부정확하다.

3. `P_final = 0.52 * P_xvector + 0.48 * P_feature` 가중치 선택은 exploratory 성격이다.
   - 최종 검증에서는 validation 기준으로 weight를 선택하거나 nested validation이 필요하다.
   - 발표에서는 이 점을 투명하게 말하는 것이 좋다.

## 발표용 결론

권장 결론:

> 강한 waveform model에서는 feature를 추가해도 성능 기여가 잘 드러나지 않았기 때문에, 본 실험에서는 약한 XVector branch와 해석 가능한 feature RF branch를 posterior level에서 결합했다. 그 결과 validation/test 모두에서 ensemble이 가장 높은 macro F1을 보였고, 특히 feature branch를 통해 individual별 distribution shift와 class별 물리적 차이를 해석할 수 있었다. 따라서 feature는 단순히 성능을 올리기 위한 입력이라기보다, waveform model의 판단을 보완하고 오분류 원인을 설명하는 branch로 의미가 있다.

짧은 발표 문장:

> Feature를 넣어서 성능을 크게 올렸다는 주장보다는, feature branch가 XVector의 약한 예측을 일부 보완했고, 동시에 Ind8처럼 성능이 낮은 경우를 feature distribution shift 관점에서 설명할 수 있었다는 점을 핵심으로 잡는 것이 안전합니다.

## 보완하면 좋은 지점

1. Fusion weight를 test가 아니라 validation 기준으로 고정해서 다시 보고하기
2. Strong XVector 또는 MultiRocket과 결합했을 때 feature branch가 성능보다 해석에서 어떤 역할을 하는지 분리해서 설명하기
3. Ind8 distribution shift 그림과 해당 feature boxplot을 발표에 넣기
4. RF feature importance는 Gini importance이므로, 가능하면 permutation importance 또는 class별 feature effect와 함께 제시하기

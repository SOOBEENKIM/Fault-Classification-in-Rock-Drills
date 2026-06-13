# C7/C8 Cross-correlation/Template-distance + SVM Check

## 목적

A Hybrid Approach Combining Data-Driven and Signal-Processing-Based Methods for Fault Diagnosis of a Hydraulic Rock Drill 논문에서 사용한 signal-processing 기반 보정 아이디어가 우리 데이터의 C7/C8 혼동에도 적용 가능한지 확인했다.

처음에는 DTW까지 포함한 full LOIO 실험을 시도했지만 계산 비용이 너무 커서 중단했고, 우선 빠른 검증으로 cross-correlation peak/lag와 C7/C8 template에 대한 MSE 기반 feature를 사용했다.

## 방법

- C7/C8 sample만 사용했다.
- LOIO fold마다 train individual의 C7, C8 평균 파형 template을 만들었다.
- 각 sample에 대해 C7 template, C8 template과의 cross-correlation peak/lag, MSE를 feature로 추출했다.
- 추출한 feature로 RBF-SVM을 학습했다.
- held-out individual 정보는 template 생성과 SVM 학습에 사용하지 않았다.

## 결과

| heldout_individual   |   n_test_c7_c8 |   dtw_xcorr_svm_accuracy |   dtw_xcorr_svm_macro_f1 |   multirocket_c7_c8_accuracy |   multirocket_c7_c8_macro_f1 |
|:---------------------|---------------:|-------------------------:|-------------------------:|-----------------------------:|-----------------------------:|
| 1                    |           1324 |                   0.6699 |                   0.6532 |                       0.8988 |                       0.8983 |
| 2                    |           1436 |                   0.5028 |                   0.4026 |                       0.8336 |                       0.8312 |
| 4                    |           1400 |                   0.6014 |                   0.5493 |                       0.9000 |                       0.8989 |
| 5                    |           1497 |                   0.5898 |                   0.5886 |                       0.9593 |                       0.9593 |
| 6                    |            616 |                   0.5114 |                   0.5062 |                       0.9091 |                       0.9090 |
| mean                 |           6273 |                   0.5751 |                   0.5400 |                       0.9001 |                       0.8993 |

## 해석

- Cross-correlation/template-distance SVM의 평균 C7/C8 macro F1은 0.5400이다.
- 같은 C7/C8 subset에서 MultiRocket 평균 macro F1은 0.8993이다.
- 따라서 논문식 signal-processing feature + SVM 보정 방향은 C7/C8을 따로 떼어 봐도 MultiRocket보다 강하지 않았다.
- 결론적으로, 이 방법은 시도할 가치가 있는 검증 실험이지만 현재 데이터에서는 최종 성능 개선용으로 채택하기 어렵다.

## 발표용 문장

> 논문에서 제안한 signal-processing feature 기반 SVM 방식이 C7/C8 혼동을 줄일 수 있는지 별도로 검증했습니다. 우선 계산 가능한 cross-correlation/template-distance feature로 확인했지만, LOIO 기준으로 C7/C8만 떼어 봐도 MultiRocket이 더 높았습니다. 따라서 해당 방식은 참고 실험으로 제시하고, 최종 모델은 MultiRocket 단독을 유지하는 것이 타당하다고 판단했습니다.

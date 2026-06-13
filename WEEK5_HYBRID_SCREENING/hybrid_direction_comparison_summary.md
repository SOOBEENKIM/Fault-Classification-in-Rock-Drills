# Hybrid Direction Comparison

A Hybrid Approach Combining Data-Driven and Signal-Processing-Based Methods 논문을 참고해, feature와 waveform model을 결합하는 두 방향을 모두 확인했다.

논문은 전체 분류를 data-driven/deep model로 먼저 수행하고, deep model이 헷갈리는 fault mode를 signal-processing/SVM으로 보완하는 방향이다. 이번 실험에서는 그 방향과 반대 방향(feature-first)도 함께 비교했다.

## Overall Comparison

| experiment                        | setting                                   |   base_macro_f1 |   hybrid_macro_f1 |   delta | interpretation                                               |
|:----------------------------------|:------------------------------------------|----------------:|------------------:|--------:|:-------------------------------------------------------------|
| Feature SVM -> MultiRocket        | SVM confidence 낮으면 MultiRocket fallback   |          0.9723 |            0.9126 | -0.0598 | feature SVM confidence가 held-out individual에서 불안정해 성능 하락     |
| MultiRocket -> Feature SVM        | lowest-margin 5%를 feature SVM으로 재판정       |          0.9723 |            0.9678 | -0.0045 | low-confidence subset에서도 feature SVM이 MultiRocket보다 낮아 개선 없음 |
| Rule/Feature-first -> MultiRocket | C2 cycle_len_ms, C11 pdrop_pin rule 먼저 적용 |          0.9723 |            0.9563 | -0.0160 | C11 pdrop rule이 Ind6 domain shift를 타서 성능 하락                  |

## Detailed Result: MultiRocket -> Feature SVM

|   route_fraction |   rocket_macro_f1_mean |   feature_svm_macro_f1_mean |   hybrid_macro_f1_mean |   macro_f1_delta_vs_rocket_mean |   routed_rocket_accuracy_mean |   routed_svm_accuracy_mean |   n_routed_total |
|-----------------:|-----------------------:|----------------------------:|-----------------------:|--------------------------------:|------------------------------:|---------------------------:|-----------------:|
|           0.0500 |                 0.9723 |                      0.7829 |                 0.9678 |                         -0.0045 |                        0.6675 |                     0.5700 |        1704.0000 |
|           0.1000 |                 0.9723 |                      0.7829 |                 0.9509 |                         -0.0214 |                        0.7765 |                     0.5621 |        3407.0000 |
|           0.2000 |                 0.9723 |                      0.7829 |                 0.9113 |                         -0.0610 |                        0.8712 |                     0.5811 |        6812.0000 |
|           0.3000 |                 0.9723 |                      0.7829 |                 0.8781 |                         -0.0942 |                        0.9110 |                     0.6234 |       10217.0000 |

## Detailed Result: Feature SVM -> MultiRocket

| heldout_individual   |   threshold | threshold_selection                              |   val_accepted_precision |   val_coverage |   test_svm_accept_coverage |   test_svm_accepted_accuracy |   n_test |   n_svm_accepted |   svm_accuracy |   svm_macro_f1 |   rocket_accuracy |   rocket_macro_f1 |   cascade_accuracy |   cascade_macro_f1 |   cascade_delta_vs_rocket |
|:---------------------|------------:|:-------------------------------------------------|-------------------------:|---------------:|---------------------------:|-----------------------------:|---------:|-----------------:|---------------:|---------------:|------------------:|------------------:|-------------------:|-------------------:|--------------------------:|
| 1                    |      0.5850 | max coverage with val accepted precision >= 0.98 |                   0.9804 |         0.9714 |                     0.5810 |                       0.8943 |     7311 |             4248 |         0.7258 |         0.7003 |            0.9579 |            0.9552 |             0.9126 |             0.9105 |                   -0.0447 |
| 2                    |      0.5450 | max coverage with val accepted precision >= 0.98 |                   0.9806 |         0.9849 |                     0.6526 |                       0.9608 |     7867 |             5134 |         0.8164 |         0.8054 |            0.9654 |            0.9650 |             0.9579 |             0.9574 |                   -0.0076 |
| 4                    |      0.5300 | max coverage with val accepted precision >= 0.98 |                   0.9802 |         0.9913 |                     0.8634 |                       0.9498 |     7597 |             6559 |         0.8948 |         0.8857 |            0.9760 |            0.9753 |             0.9508 |             0.9497 |                   -0.0256 |
| 5                    |      0.5450 | max coverage with val accepted precision >= 0.98 |                   0.9805 |         0.9839 |                     0.8740 |                       0.8758 |     7977 |             6972 |         0.8305 |         0.8023 |            0.9922 |            0.9925 |             0.8906 |             0.8770 |                   -0.1154 |
| 6                    |      0.5300 | max coverage with val accepted precision >= 0.98 |                   0.9801 |         0.9904 |                     0.6602 |                       0.8321 |     3293 |             2174 |         0.7516 |         0.7207 |            0.9727 |            0.9737 |             0.8755 |             0.8683 |                   -0.1055 |
| mean                 |      0.5470 | mean                                             |                   0.9804 |         0.9844 |                     0.7262 |                       0.9026 |    34045 |            25087 |         0.8038 |         0.7829 |            0.9728 |            0.9723 |             0.9175 |             0.9126 |                   -0.0598 |

## Detailed Result: Rule/Feature-first -> MultiRocket

| heldout_individual   |   n_rules |   n_screened |   rocket_accuracy |   hybrid_accuracy |   rocket_macro_f1 |   hybrid_macro_f1 |   macro_f1_delta |
|:---------------------|----------:|-------------:|------------------:|------------------:|------------------:|------------------:|-----------------:|
| 1                    |    2.0000 |          478 |            0.9579 |            0.9579 |            0.9552 |            0.9552 |           0.0000 |
| 2                    |    2.0000 |          803 |            0.9654 |            0.9654 |            0.9650 |            0.9650 |           0.0000 |
| 4                    |    1.0000 |          776 |            0.9760 |            0.9760 |            0.9753 |            0.9753 |           0.0000 |
| 5                    |    1.0000 |          841 |            0.9922 |            0.9922 |            0.9925 |            0.9925 |           0.0000 |
| 6                    |    2.0000 |          947 |            0.9727 |            0.8831 |            0.9737 |            0.8936 |          -0.0802 |
| mean                 |    1.6000 |         3845 |            0.9728 |            0.9549 |            0.9723 |            0.9563 |          -0.0160 |

## Conclusion

- Feature를 앞단에 두는 방식은 LOIO에서 안정적이지 않았다. Feature SVM 또는 pdrop/cycle threshold가 train individual에서는 좋아 보여도 held-out individual에서는 domain shift를 타서 오히려 성능을 떨어뜨렸다.
- 논문식 방향인 waveform model 이후 feature SVM 보완도 실험했지만, 현재 feature SVM이 MultiRocket의 low-confidence subset에서도 더 정확하지 않아 성능 개선은 없었다.
- 따라서 현재 데이터에서는 feature를 성능 향상용 cascade로 쓰기보다, 혼동 class와 domain shift를 설명하는 분석 근거로 사용하는 것이 더 안전하다.
- 논문처럼 feature/SVM을 후단 보완으로 쓰려면, 먼저 waveform model이 반복적으로 틀리는 특정 class pair에서 feature가 MultiRocket보다 더 잘 맞는다는 조건이 필요하다. 현재 C7/C8 실험에서는 그 조건이 만족되지 않았다.

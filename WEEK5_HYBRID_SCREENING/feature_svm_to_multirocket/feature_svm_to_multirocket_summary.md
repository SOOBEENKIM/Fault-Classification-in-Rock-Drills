# Feature SVM -> MultiRocket Cascade

논문 hybrid 아이디어를 참고하되, 이번 실험은 feature 기반 SVM을 1차 분류기로 두고 SVM confidence가 낮은 sample은 MultiRocket 예측으로 넘기는 feature-first cascade로 구성했다.

SVM confidence threshold는 각 LOIO fold의 train individual 내부 validation에서만 선택했다. Held-out individual은 threshold 선택에 사용하지 않았다.

## LOIO Result

| heldout_individual   |   threshold | threshold_selection                              |   val_accepted_precision |   val_coverage |   test_svm_accept_coverage |   test_svm_accepted_accuracy |   n_test |   n_svm_accepted |   svm_accuracy |   svm_macro_f1 |   rocket_accuracy |   rocket_macro_f1 |   cascade_accuracy |   cascade_macro_f1 |   cascade_delta_vs_rocket |
|:---------------------|------------:|:-------------------------------------------------|-------------------------:|---------------:|---------------------------:|-----------------------------:|---------:|-----------------:|---------------:|---------------:|------------------:|------------------:|-------------------:|-------------------:|--------------------------:|
| 1                    |      0.5850 | max coverage with val accepted precision >= 0.98 |                   0.9804 |         0.9714 |                     0.5810 |                       0.8943 |     7311 |             4248 |         0.7258 |         0.7003 |            0.9579 |            0.9552 |             0.9126 |             0.9105 |                   -0.0447 |
| 2                    |      0.5450 | max coverage with val accepted precision >= 0.98 |                   0.9806 |         0.9849 |                     0.6526 |                       0.9608 |     7867 |             5134 |         0.8164 |         0.8054 |            0.9654 |            0.9650 |             0.9579 |             0.9574 |                   -0.0076 |
| 4                    |      0.5300 | max coverage with val accepted precision >= 0.98 |                   0.9802 |         0.9913 |                     0.8634 |                       0.9498 |     7597 |             6559 |         0.8948 |         0.8857 |            0.9760 |            0.9753 |             0.9508 |             0.9497 |                   -0.0256 |
| 5                    |      0.5450 | max coverage with val accepted precision >= 0.98 |                   0.9805 |         0.9839 |                     0.8740 |                       0.8758 |     7977 |             6972 |         0.8305 |         0.8023 |            0.9922 |            0.9925 |             0.8906 |             0.8770 |                   -0.1154 |
| 6                    |      0.5300 | max coverage with val accepted precision >= 0.98 |                   0.9801 |         0.9904 |                     0.6602 |                       0.8321 |     3293 |             2174 |         0.7516 |         0.7207 |            0.9727 |            0.9737 |             0.8755 |             0.8683 |                   -0.1055 |
| mean                 |      0.5470 | mean                                             |                   0.9804 |         0.9844 |                     0.7262 |                       0.9026 |    34045 |            25087 |         0.8038 |         0.7829 |            0.9728 |            0.9723 |             0.9175 |             0.9126 |                   -0.0598 |

## Interpretation

- Feature SVM 단독 성능이 MultiRocket보다 낮으면, cascade가 개선되려면 SVM이 매우 확실한 sample에서만 MultiRocket보다 더 정확해야 한다.
- validation에서 충분히 높은 precision을 만족하지 못하는 fold는 SVM acceptance를 꺼서 MultiRocket 결과를 유지한다.
- 이 실험은 단순 threshold screening이 아니라, 논문처럼 signal-processing feature 기반 분류기를 앞단에 둔 hybrid 구조의 가능성을 확인한다.

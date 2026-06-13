# C2 Screening + MultiRocket Pilot

`cycle_len_ms`로 C2를 먼저 screening하고, 나머지는 기존 MultiRocket 예측을 사용하는 hierarchical 구조를 LOIO로 확인했다.

Threshold는 각 fold에서 held-out individual을 보지 않고 train individual만 사용해 선택했다. Rule은 `cycle_len_ms <= threshold -> C2`이다.

## Results

| heldout_individual   |   threshold | threshold_selection                      |   train_screen_precision |   train_screen_recall |   test_screen_precision |   test_screen_recall |   test_screen_f1 |   n_test |   n_screened_as_c2 |   n_true_c2 |   false_screen_non_c2 |   missed_c2 |   rocket_accuracy |   hybrid_accuracy |   rocket_macro_f1 |   hybrid_macro_f1 |   macro_f1_delta |
|:---------------------|------------:|:-----------------------------------------|-------------------------:|----------------------:|------------------------:|---------------------:|-----------------:|---------:|-------------------:|------------:|----------------------:|------------:|------------------:|------------------:|------------------:|------------------:|-----------------:|
| 1                    |     12.7000 | max recall with train precision >= 0.995 |                   1.0000 |                0.9996 |                  1.0000 |               0.8282 |           0.9060 |     7311 |                617 |         745 |                     0 |         128 |            0.9579 |            0.9579 |            0.9552 |            0.9552 |           0.0000 |
| 2                    |     12.8400 | max recall with train precision >= 0.995 |                   0.9967 |                0.9981 |                  1.0000 |               1.0000 |           1.0000 |     7867 |                803 |         803 |                     0 |           0 |            0.9654 |            0.9654 |            0.9650 |            0.9650 |           0.0000 |
| 4                    |     12.8400 | max recall with train precision >= 0.995 |                   0.9967 |                0.9982 |                  1.0000 |               1.0000 |           1.0000 |     7597 |                776 |         776 |                     0 |           0 |            0.9760 |            0.9760 |            0.9753 |            0.9753 |           0.0000 |
| 5                    |     12.8000 | max recall with train precision >= 0.995 |                   0.9992 |                0.9928 |                  1.0000 |               1.0000 |           1.0000 |     7977 |                841 |         841 |                     0 |           0 |            0.9922 |            0.9922 |            0.9925 |            0.9925 |           0.0000 |
| 6                    |     12.8400 | max recall with train precision >= 0.995 |                   1.0000 |                0.9984 |                  0.9732 |               1.0000 |           0.9864 |     3293 |                336 |         327 |                     9 |           0 |            0.9727 |            0.9708 |            0.9737 |            0.9719 |          -0.0019 |
| mean                 |     12.8040 | mean                                     |                   0.9985 |                0.9974 |                  0.9946 |               0.9656 |           0.9785 |    34045 |               3373 |        3492 |                     9 |         128 |            0.9728 |            0.9725 |            0.9723 |            0.9720 |          -0.0004 |

## Interpretation

- C2는 cycle length가 짧아 feature 기반 screening 후보로 타당하다.
- 다만 기존 MultiRocket도 C2를 거의 완벽하게 맞추기 때문에, C2 screening이 전체 macro F1을 크게 올리지는 않는다.
- 이 실험은 성능 향상보다는 feature를 해석 가능한 1차 screening layer로 쓸 수 있는지 확인하는 pilot이다.

# C7/C8 SVM Check

C7/C8 혼동 보완 가능성을 보기 위해 C7/C8만 대상으로 RBF-SVM을 LOIO 방식으로 학습했다.

## Selected Features

- `raw / po / crest_factor`
- `raw / po / peak_to_peak`
- `raw / po / spectral_entropy`
- `raw / pdmp / fft_mid_energy_ratio`
- `raw / pdmp / fft_low_energy_ratio`
- `raw / pdmp / spectral_entropy`
- `raw / pdmp / kurtosis`
- `normal_diff / pdmp / fft_mid_energy_ratio`
- `normal_diff / pdmp / fft_low_energy_ratio`

## Binary C7/C8 LOIO Result

| heldout_individual   |   n_test_c7_c8 |   accuracy |   binary_macro_f1 |   c7_f1 |   c8_f1 |
|:---------------------|---------------:|-----------:|------------------:|--------:|--------:|
| 1                    |           1324 |     0.6065 |            0.6016 |  0.6458 |  0.5573 |
| 2                    |           1436 |     0.6455 |            0.6314 |  0.7036 |  0.5593 |
| 4                    |           1400 |     0.8014 |            0.7975 |  0.7691 |  0.8258 |
| 5                    |           1497 |     0.6433 |            0.6077 |  0.4895 |  0.7259 |
| 6                    |            616 |     0.5860 |            0.5083 |  0.7038 |  0.3127 |
| mean                 |           6273 |     0.6566 |            0.6293 |  0.6624 |  0.5962 |

## Approximate Postprocess Check

주의: 이 표는 전체 11-class 후처리가 아니라, 실제 정답이 C7/C8인 sample subset에서만 C7/C8 재판정 효과를 확인한 것이다. C7/C8이 아닌 sample이 1차 모델에서 C7/C8로 잘못 들어온 경우까지 보정하려면 전체 sample feature table을 추가로 만들어야 한다.

| heldout_individual   |   rocket_c7_c8_macro_f1 |   svm_postprocessed_c7_c8_macro_f1 |   rocket_c7_c8_accuracy |   svm_postprocessed_c7_c8_accuracy |   n_rocket_pred_c7_c8 |   n_svm_c7_c8_test |
|:---------------------|------------------------:|-----------------------------------:|------------------------:|-----------------------------------:|----------------------:|-------------------:|
| 1                    |                  0.8396 |                             0.5585 |                  0.8021 |                             0.5279 |                  1181 |               1324 |
| 2                    |                  0.8319 |                             0.6310 |                  0.8329 |                             0.6442 |                  1431 |               1436 |
| 4                    |                  0.9293 |                             0.7549 |                  0.8871 |                             0.7179 |                  1266 |               1400 |
| 5                    |                  0.9593 |                             0.6077 |                  0.9593 |                             0.6433 |                  1497 |               1497 |
| 6                    |                  0.9090 |                             0.5083 |                  0.9091 |                             0.5860 |                   616 |                616 |
| mean                 |                  0.8938 |                             0.6121 |                  0.8781 |                             0.6239 |                  5991 |               6273 |

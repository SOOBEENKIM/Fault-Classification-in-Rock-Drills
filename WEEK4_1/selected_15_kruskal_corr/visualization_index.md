# Week 4 RF Visualization Index

이 폴더의 그림은 `train_rf_classifier.py`가 만든 RF 결과 CSV를 바탕으로 생성했다.

## Figures

- `fig01_rf_feature_importance.png`: RF Gini importance와 permutation macro-F1 drop 비교
- `fig02_importance_agreement.png`: 두 중요도 지표의 일치/불일치 확인
- `fig03_loio_performance.png`: individual hold-out별 accuracy, macro F1, weighted F1
- `fig04_class_level_scores.png`: class별 precision, recall, F1
- `fig05_confusion_matrix.png`: row-normalized LOIO confusion matrix
- `fig06_top_feature_distributions.png`: permutation importance 상위 feature의 class별 분포

## Top Features By Permutation Importance

| Rank | Feature | Permutation macro-F1 drop | RF Gini |
|---:|---|---:|---:|
| 1 | `fft_47_pin` | 0.1842 | 0.0970 |
| 2 | `fft_13_pin` | 0.0806 | 0.1190 |
| 3 | `drop_mean_pdmp` | 0.0661 | 0.0757 |
| 4 | `skew_po` | 0.0628 | 0.0880 |
| 5 | `rise_mean_pin` | 0.0349 | 0.0636 |

## Reading Notes

- Permutation importance는 hold-out individual에서 feature를 섞었을 때 macro F1이 얼마나 떨어지는지를 본다.
- RF Gini importance는 최종 RF가 split에 feature를 얼마나 많이/유용하게 썼는지를 본다.
- 두 지표가 함께 높으면 현재 feature set에서 안정적으로 중요한 feature로 볼 수 있다.

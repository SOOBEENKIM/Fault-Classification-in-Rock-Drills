# Extra Visualization Index

방금 실행한 기존 compact 15개 고정 RF 모델 결과를 다른 관점에서 보여주는 figure다.

- `extra_fig01_permutation_by_individual.png`: held-out individual별 top feature permutation importance heatmap
- `extra_fig02_feature_stability.png`: LOIO fold 간 feature importance 안정성
- `extra_fig03_class_f1_sorted.png`: 약한 class가 먼저 보이도록 정렬한 class F1
- `extra_fig04_top_confusion_pairs.png`: 가장 많이 발생한 오분류 pair
- `extra_fig05_precision_recall_gap.png`: class별 precision/recall 불균형

기존 기본 figure가 전체 성능과 importance를 보여준다면, 이 extra figure들은 어떤 individual, feature, class가 약한지 설명하는 데 더 적합하다.

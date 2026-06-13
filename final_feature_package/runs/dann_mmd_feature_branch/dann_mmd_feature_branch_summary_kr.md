# DANN+MMD Feature Branch 실험 요약

## 목적

RF feature branch를 DANN+MMD feature branch로 바꿨을 때 individual/domain shift 보정 근거가 생기는지, 그리고 XVector posterior와 ensemble 했을 때 성능이 유지/개선되는지 확인했다.

## 설정

- 사용 feature: 기존 final package와 같은 해석 가능한 30개 feature
- Train domain: training individual 1,2,4,5,6
- Validation/test data는 DANN+MMD 학습에 사용하지 않음
- Validation label은 early stopping 및 fusion weight 선택에만 사용
- DANN: individual domain classifier + gradient reversal
- MMD: mini-batch 내 source individual embedding 분포 차이 감소

## 결과

| split      | model                                |   accuracy |   macro_f1 |   weighted_f1 |
|:-----------|:-------------------------------------|-----------:|-----------:|--------------:|
| validation | weak_xvector                         |     0.5777 |     0.4845 |        0.4868 |
| validation | middle_feature_branch                |     0.7104 |     0.6977 |        0.7000 |
| validation | middle_synergy_ensemble              |     0.7420 |     0.7235 |        0.7256 |
| test       | weak_xvector                         |     0.6043 |     0.5507 |        0.5542 |
| test       | middle_feature_branch                |     0.9030 |     0.8997 |        0.8995 |
| test       | middle_synergy_ensemble              |     0.9061 |     0.9032 |        0.9030 |
| validation | dann_mmd_feature_branch              |     0.7862 |     0.7765 |        0.7780 |
| test       | dann_mmd_feature_branch              |     0.8879 |     0.8831 |        0.8831 |
| validation | dann_mmd_xvector_ensemble_val_weight |     0.8021 |     0.7894 |        0.7907 |
| test       | dann_mmd_xvector_ensemble_val_weight |     0.8904 |     0.8841 |        0.8846 |
| validation | dann_mmd_xvector_ensemble_fixed_052  |     0.7951 |     0.7848 |        0.7862 |
| test       | dann_mmd_xvector_ensemble_fixed_052  |     0.8904 |     0.8857 |        0.8857 |

## 해석 메모

- DANN+MMD feature branch가 RF feature branch보다 높으면, feature 기반 domain-shift 보정 근거가 생긴다.
- DANN+MMD feature branch가 너무 강해서 ensemble 개선이 작아지면, 이는 feature branch 자체가 충분히 강하다는 뜻이지 실패는 아니다.
- 반대로 DANN+MMD가 RF보다 낮으면 현재 feature set/데이터 크기에서는 RF가 더 안정적이라는 결론이 된다.

## Individual별 추가 확인

| Split | Individual | RF Feature | RF Ensemble | DANN+MMD Feature |
|---|---:|---:|---:|---:|
| Validation | 7 | 0.8459 | 0.8521 | 0.8483 |
| Validation | 8 | 0.5531 | 0.5936 | 0.7087 |
| Test | 3 | 0.8997 | 0.9032 | 0.8831 |

해석:

- DANN+MMD는 validation Ind8처럼 feature distribution shift가 큰 domain에서는 RF feature branch보다 크게 좋아졌다.
- 하지만 test Ind3에서는 RF feature branch보다 낮았다.
- 따라서 DANN+MMD는 "무조건 최종 성능을 올리는 branch"라기보다는, 특정 individual shift를 완화하는 목적에는 근거가 있으나 test 일반화는 추가 검증이 필요한 방법으로 보는 것이 맞다.
- Ensemble 관점에서도 DANN+MMD branch를 붙인 결과는 test에서 기존 RF ensemble보다 낮았다. 따라서 현재 패키지 기준 최종 성능 모델은 RF feature ensemble이 더 안정적이다.

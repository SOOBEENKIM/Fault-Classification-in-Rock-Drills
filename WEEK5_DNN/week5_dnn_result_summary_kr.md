# WEEK5 DNN 모델링 결과 정리

## 1. 모델 선택 근거

Week4까지는 EDA 기반 feature를 사용한 Random Forest 모델을 중심으로 실험했다. 다음 단계에서는 raw waveform 자체를 입력으로 사용하는 DNN 모델을 실험했다.

모델 후보 중에서는 LSTM보다 CNN/InceptionTime 계열이 현재 데이터 특성과 더 잘 맞는다고 판단했다.

이유는 다음과 같다.

- Rock drill fault는 긴 문맥 의존성보다 특정 구간의 delay, peak shift, pressure drop, oscillation 변화처럼 local waveform distortion으로 나타난다.
- CNN 계열은 local pattern을 직접 잡는 데 적합하다.
- InceptionTime 계열은 여러 kernel size를 함께 사용하므로, 짧은 peak 변화와 조금 긴 pressure drop/oscillation 변화를 동시에 볼 수 있다.
- 기존 EDA에서도 reference-normalized waveform, residual, peak, p-drop, FFT 차이가 중요하게 나타났다.

따라서 첫 DNN 실험은 **raw waveform + reference residual을 입력으로 하는 InceptionTime-lite CNN**으로 진행했다.

## 2. 입력 구성

각 cycle을 고정 길이 `256`으로 resampling했다.

입력 channel은 총 6개다.

| Channel | 의미 |
|---|---|
| `pin` | input pressure raw waveform |
| `pdmp` | pump discharge pressure raw waveform |
| `po` | output pressure raw waveform |
| `pin_res` | `pin - reference_pin` |
| `pdmp_res` | `pdmp - reference_pdmp` |
| `po_res` | `po - reference_po` |

Reference는 각 individual/sensor별 normal reference cycle 20개의 평균 template을 사용했다.

## 3. 모델 구조

사용한 모델은 InceptionTime-lite CNN이다.

구조 요약:

- 1D convolution 기반
- multi-scale kernel 사용
  - kernel size: 9, 19, 39
- raw/residual 6채널 입력
- 3개 Inception block
- global average pooling
- dropout
- linear classifier

학습 및 평가는 기존 RF 실험과 동일하게 LOIO 방식으로 진행했다.

## 4. LOIO 결과

| Held-out individual | n_test | Accuracy | Macro F1 | Weighted F1 |
|---:|---:|---:|---:|---:|
| 1 | 7,311 | 0.8650 | 0.8636 | 0.8651 |
| 2 | 7,867 | 0.8798 | 0.8653 | 0.8677 |
| 4 | 7,597 | 0.8877 | 0.8819 | 0.8848 |
| 5 | 7,977 | 0.9525 | 0.9507 | 0.9494 |
| 6 | 3,293 | 0.9150 | 0.9044 | 0.9035 |

평균 성능:

- Mean accuracy: **0.9000**
- Mean macro F1: **0.8932**
- Mean weighted F1: **0.8941**

Individual 6 macro F1이 **0.9044**로 크게 개선되었다. 이는 raw waveform과 reference residual 입력이 domain shift가 컸던 individual에 대해 도움이 되었을 가능성을 보여준다.

## 5. 기존 RF 실험과 비교

| Model | Mean Accuracy | Mean Macro F1 | Ind 1 Macro F1 | Ind 6 Macro F1 |
|---|---:|---:|---:|---:|
| RF compact 15 | 0.7568 | 0.7276 | 0.8030 | 0.4449 |
| RF no-FFT 66 | 0.7949 | 0.7734 | 0.6502 | 0.6485 |
| RF selected 15 Kruskal+corr | 0.8314 | 0.8124 | 0.7402 | 0.7331 |
| InceptionTime-lite raw+residual | 0.9000 | 0.8932 | 0.8636 | 0.9044 |

InceptionTime-lite 모델은 기존 RF feature 모델들보다 평균 macro F1이 높았다. 특히 Individual 6에서 가장 큰 개선을 보였다.

이는 fault가 handcrafted summary feature만으로 표현되는 것이 아니라, waveform의 local shape 변화에 중요한 정보가 남아 있음을 시사한다.

## 6. Class별 해석

전체 class 기준 macro F1은 0.8957 수준이다.

상대적으로 잘 분류된 class:

- C2
- C3
- C4
- C6
- C9
- C11

상대적으로 약한 class:

- C7
- C8
- C10
- C1

RF에서도 약했던 C7/C8/C10은 DNN에서도 상대적으로 낮게 남아 있다. 다만 C8, C10은 RF compact 모델보다 개선되었다.

## 7. 생성된 파일

실험 코드는 다음 위치에 있다.

- `WEEK5_DNN/train_inception_residual_loio.py`

결과 폴더:

- `WEEK5_DNN/inception_residual_loio/`

주요 산출물:

- `loio_metrics.csv`
- `classification_report_loio.csv`
- `confusion_matrix_loio.csv`
- `training_history.csv`
- `model_metadata.json`
- `fold_ind*/model.pt`
- `figures/fig01_loio_performance.png`
- `figures/fig02_class_f1_sorted.png`
- `figures/fig03_confusion_matrix.png`
- `figures/fig04_training_history.png`

모델 비교 요약:

- `WEEK5_DNN/model_comparison_summary.csv`

## 8. 발표용 요약

이번 모델링에서는 기존 RF feature 기반 접근에서 한 단계 더 나아가, raw waveform과 reference residual을 직접 입력으로 사용하는 InceptionTime-lite CNN을 실험했다.

Rock drill fault는 긴 시계열 문맥보다 peak shift, delay, pressure drop, oscillation 변화 같은 local waveform distortion으로 나타나는 경우가 많기 때문에, multi-scale convolution 구조가 적합하다고 판단했다.

실험 결과 InceptionTime-lite raw+residual 모델은 LOIO 기준 평균 macro F1 **0.8932**를 기록했고, 기존 RF compact 15-feature 모델의 **0.7276**, no-FFT 66-feature 모델의 **0.7734**, Kruskal 재선택 RF 모델의 **0.8124**보다 높았다.

특히 기존 모델들에서 문제가 되었던 Individual 6의 macro F1이 **0.9044**로 크게 개선되었다. 이는 reference residual waveform을 입력으로 사용하는 방식이 individual 간 domain shift 완화에 도움이 될 수 있음을 보여준다.

다만 validation F1이 매우 높게 나왔기 때문에, 최종 결론을 내리기 전에는 seed 반복 실험, 모델 크기 조절, raw-only vs residual-only ablation, domain adaptation 실험이 추가로 필요하다.

## 9. 다음 단계

1. seed를 바꿔 3회 이상 반복 실험
2. raw-only, residual-only, raw+residual ablation 비교
3. InceptionTime-lite vs ResNet1D 비교
4. Individual 6을 target domain으로 둔 CORAL/MMD/DANN 실험
5. validation/test unlabeled 데이터에 대한 inference pipeline 구성


# C7/C8 Feature Check

C7과 C8 혼동 원인을 보기 위해 raw 파형과 정상 상태 기준 파형을 뺀 차이 신호에서 기초 통계량 및 FFT energy feature를 추출했다.

## Top Feature Differences

| signal_type   | sensor   | feature              |   c7_median |   c8_median |   median_diff_c8_minus_c7 |   kruskal_h |   kruskal_p |
|:--------------|:---------|:---------------------|------------:|------------:|--------------------------:|------------:|------------:|
| raw           | po       | crest_factor         |    1.876    |   1.9       |                 0.024     |       864.4 |  5.256e-190 |
| raw           | pdmp     | fft_mid_energy_ratio |    0.07493  |   0.09846   |                 0.02354   |       849.5 |  9.152e-187 |
| raw           | pdmp     | fft_low_energy_ratio |    0.9233   |   0.9001    |                -0.02321   |       838.2 |  2.66e-184  |
| raw           | pdmp     | spectral_entropy     |    0.5479   |   0.5554    |                 0.007489  |       664.9 |  1.304e-146 |
| raw           | po       | peak_to_peak         |    2.944    |   2.965     |                 0.02142   |       659   |  2.498e-145 |
| normal_diff   | pdmp     | fft_mid_energy_ratio |    0.2949   |   0.3684    |                 0.07351   |       529.8 |  3.14e-117  |
| raw           | po       | spectral_entropy     |    0.145    |   0.1473    |                 0.002286  |       529.2 |  4.149e-117 |
| raw           | pdmp     | kurtosis             |    2.158    |   1.835     |                -0.3232    |       520.5 |  3.314e-115 |
| raw           | pdmp     | std                  |    0.9974   |   0.9973    |                -8.383e-05 |       501.3 |  4.929e-111 |
| raw           | pdmp     | variance             |    0.9947   |   0.9946    |                -0.0001672 |       501.3 |  4.942e-111 |
| raw           | pdmp     | fft_total_energy     |    3.26e+04 |   3.259e+04 |                -5.478     |       501.2 |  5.268e-111 |
| raw           | pdmp     | rms                  |    0.9974   |   0.9973    |                -8.374e-05 |       500.9 |  5.998e-111 |
| raw           | pdmp     | crest_factor         |    3.776    |   3.679     |                -0.09767   |       499.5 |  1.202e-110 |
| normal_diff   | pdmp     | fft_low_energy_ratio |    0.6902   |   0.6203    |                -0.06994   |       488.9 |  2.443e-108 |
| raw           | po       | skewness             |    0.174    |   0.1834    |                 0.0094    |       420.5 |  1.904e-93  |

## Output Files

- `c7_c8_waveform_features.csv`: sample별 추출 feature
- `c7_c8_feature_stats.csv`: C7 vs C8 feature 차이 통계
- `figures/boxplot_top12_raw.png`, `figures/violin_top12_raw.png`: raw 파형 feature 비교
- `figures/boxplot_top12_normal_diff.png`, `figures/violin_top12_normal_diff.png`: 정상 대비 차이 신호 feature 비교
- `figures/boxplot_top6_by_individual.png`: individual별 C7/C8 차이 확인

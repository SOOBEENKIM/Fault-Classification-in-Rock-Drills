# MultiRocket Sensor/Time-window Ablation Summary

- Baseline mean macro F1: 0.9723
- Masking rule: selected fold-standardized values were set to zero, which corresponds to the training mean.
- Larger macro F1 drop means the trained MultiRocket depended more on that sensor or time region.

## Top drops

| Rank | Ablation | Type | Mean Macro F1 | Drop |
|---:|---|---|---:|---:|
| 1 | mask pin raw+normal diff | sensor | 0.0151 | 0.9572 |
| 2 | mask po raw+normal diff | sensor | 0.0154 | 0.9569 |
| 3 | Early 0-25% | time | 0.0185 | 0.9539 |
| 4 | mask all raw channels | sensor | 0.0202 | 0.9521 |
| 5 | Decay 50-75%, all_raw_channels | sensor_time | 0.0384 | 0.9340 |
| 6 | Early 0-25%, po | sensor_time | 0.0444 | 0.9279 |
| 7 | Early 0-25%, all_raw_channels | sensor_time | 0.0492 | 0.9231 |
| 8 | Decay 50-75% | time | 0.0507 | 0.9217 |
| 9 | Decay 50-75%, po | sensor_time | 0.0657 | 0.9066 |
| 10 | mask all normal diff channels | sensor | 0.1074 | 0.8650 |

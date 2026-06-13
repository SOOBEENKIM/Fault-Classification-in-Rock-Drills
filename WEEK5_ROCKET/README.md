# WEEK5 ROCKET Experiments

This folder contains MiniRocket/MultiRocket experiments on the same 6-channel
raw+residual waveform dataset used by `WEEK5_DNN`.

Input channels:

- `pin`
- `pdmp`
- `po`
- `pin - reference_pin`
- `pdmp - reference_pdmp`
- `po - reference_po`

The residual channels use each individual's available normal reference cycles.
This is a reference-aware setting, not a strict setting where target-domain
reference signals are unavailable.

## Experiments

- `minirocket1000_raw_residual_loio`
  - MiniRocket, `num_kernels=1000`
  - RidgeClassifierCV classifier
- `multirocket500_raw_residual_loio`
  - MultiRocket, `num_kernels=500`
  - RidgeClassifierCV classifier

Both use Leave-One-Individual-Out evaluation over individuals 1, 2, 4, 5, 6.

## Results

| Model | Mean Accuracy | Mean Macro F1 | Ind 1 Macro F1 | Ind 6 Macro F1 |
|---|---:|---:|---:|---:|
| MiniRocket1000 raw+residual | 0.9155 | 0.9115 | 0.8145 | 0.9568 |
| MultiRocket500 raw+residual | 0.9728 | 0.9723 | 0.9552 | 0.9737 |
| MultiRocket500 raw-only | 0.9535 | 0.9508 | 0.9823 | 0.9686 |

Full comparison with RF and DNN results:

- `model_comparison_with_rocket.csv`

Raw-only vs raw+residual comparison:

- `raw_only_vs_residual_comparison.csv`

## Raw-only Check

The raw-only experiment uses only:

- `pin`
- `pdmp`
- `po`

It does not use reference residual channels. This is useful as a stricter check
for whether the model can classify from waveform shape alone.

Result:

- MultiRocket500 raw-only mean macro F1: 0.9508
- MultiRocket500 raw+residual mean macro F1: 0.9723

Raw-only is already strong, but adding reference residual channels improves the
mean macro F1 by about 0.0216.

## Run

```bash
cd /workspace/fault_classification_rock_drills

python WEEK5_ROCKET/train_rocket_loio.py \
  --model minirocket \
  --num-kernels 1000 \
  --n-jobs 8 \
  --out WEEK5_ROCKET/minirocket1000_raw_residual_loio

python WEEK5_ROCKET/train_rocket_loio.py \
  --model multirocket \
  --num-kernels 500 \
  --n-jobs 8 \
  --out WEEK5_ROCKET/multirocket500_raw_residual_loio

python WEEK5_ROCKET/train_rocket_loio.py \
  --model multirocket \
  --input-mode raw_only \
  --num-kernels 500 \
  --n-jobs 8 \
  --out WEEK5_ROCKET/raw_only/multirocket500_loio
```

# WEEK5 DNN Modeling

This folder contains the first raw-waveform deep learning experiment after the
Week 4 Random Forest feature experiments.

## Rationale

Rock drill faults appear as local waveform distortions such as delay, peak
shift, pressure drop, and oscillation changes. A convolutional model is a more
direct fit for this than a plain LSTM because it can detect local and
multi-scale waveform patterns.

The first model is an InceptionTime-lite CNN:

- multi-scale 1D convolution kernels
- raw waveform channels: `pin`, `pdmp`, `po`
- reference-aware residual channels: `pin-ref`, `pdmp-ref`, `po-ref`
- Leave-One-Individual-Out evaluation on training individuals 1, 2, 4, 5, 6

## Run

```bash
cd /workspace/fault_classification_rock_drills
python WEEK5_DNN/train_inception_residual_loio.py \
  --out WEEK5_DNN/inception_residual_loio \
  --length 256 \
  --epochs 25 \
  --patience 5
```

Outputs:

- `loio_metrics.csv`
- `classification_report_loio.csv`
- `confusion_matrix_loio.csv`
- `training_history.csv`
- fold model checkpoints under `fold_ind*/model.pt`
- figures under `figures/`

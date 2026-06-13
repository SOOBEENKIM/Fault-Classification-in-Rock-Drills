# WEEK4_1 Feature Selection Re-run

This folder repeats Week 4 modeling after performing feature selection again.

Available candidate features in this workspace are:

- 66 no-FFT EDA features from `WEEK4/no_fft_66`
- 2 FFT features available in the compact dataframe: `fft_13_pin`, `fft_47_pin`

The original full FFT candidate table is not available here, so this re-selection
cannot re-rank every possible FFT band. It tests whether a transparent
Kruskal-Wallis + correlation-filter selection over the available 68 features
returns the same compact 15 features.

## Selection Rule

1. Compute Kruskal-Wallis H for every candidate feature across labels.
2. Sort features by descending H.
3. Greedily select features unless absolute Spearman correlation with an already
   selected feature is at least 0.90.
4. Stop after 15 selected features.

## Run

```bash
cd /workspace/fault_classification_rock_drills
python WEEK4_1/select_features_kruskal_corr.py

cd WEEK4_1/selected_15_kruskal_corr
./run_train.sh
```

Outputs are written under `WEEK4_1/selected_15_kruskal_corr`.

## Result

The re-selection chose 15 features from 68 available candidates. It did not
recover the original compact 15 feature set exactly; 5 of the 15 features
overlap with the original compact set.

Selected features:

- `fft_47_pin`
- `fft_13_pin`
- `rise_mean_po`
- `skew_po`
- `rise_mean_pin`
- `peak_val_pin`
- `xcorr_peak`
- `rise_rms_pdmp`
- `peak_time_ratio_pdmp`
- `peak_val_po`
- `drop_mean_pdmp`
- `drop_rms_po`
- `max_po`
- `xcorr_peak_pin_po`
- `dtw_dist`

Random Forest LOIO result:

- mean accuracy: 0.8314
- mean macro F1: 0.8124
- Individual 6 macro F1: 0.7331

See `selected_15_kruskal_corr/week4_1_result_summary_kr.md` for the Korean
summary.

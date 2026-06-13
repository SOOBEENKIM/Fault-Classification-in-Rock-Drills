from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from train_inception_residual_loio import INDIVIDUALS, save_figures


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "WEEK5_DNN" / "inception_residual_loio"


def main() -> None:
    loio = pd.read_csv(OUT / "loio_metrics.csv")
    dataset = np.load(OUT / "dataset_raw_residual_len256.npz")
    report_path = OUT / "classification_report_loio.csv"
    report = pd.read_csv(report_path, index_col=0)
    zero_based = [str(i) for i in range(11)]
    if all(index in report.index for index in zero_based):
        remapped = report.rename(index={str(i): str(i + 1) for i in range(11)})
        remapped.to_csv(report_path)
    metadata = {
        "model": "InceptionTime-lite CNN",
        "input": "raw pin/pdmp/po + reference residual pin/pdmp/po",
        "length": 256,
        "channels": dataset["channel_names"].tolist(),
        "individuals": INDIVIDUALS,
        "n_samples": int(len(dataset["y"])),
        "mean_accuracy_loio": float(loio["accuracy"].mean()),
        "mean_macro_f1_loio": float(loio["macro_f1"].mean()),
        "mean_weighted_f1_loio": float(loio["weighted_f1"].mean()),
        "note": "Finalized from existing fold outputs after training completed.",
    }
    (OUT / "model_metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    joblib.dump({"metadata": metadata}, OUT / "run_metadata.joblib")
    save_figures(OUT)
    print("Finalized", OUT)
    print(loio.to_string(index=False))
    print("Mean accuracy:", round(loio["accuracy"].mean(), 4))
    print("Mean macro F1:", round(loio["macro_f1"].mean(), 4))


if __name__ == "__main__":
    main()

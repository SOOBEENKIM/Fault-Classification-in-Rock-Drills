import json
import traceback
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
NB_PATH = ROOT / "week1_eda.ipynb"


def patched_source(src: str) -> str:
    src = src.replace("DATA_ROOT  = '../data'", "DATA_ROOT  = '.'")
    src = src.replace(
        "len_records = []   \n\nfor sensor in SENSORS:",
        "len_records = []   \nglobal_min = MAX_COLS\n\nfor sensor in SENSORS:",
    )
    return src


def main() -> int:
    nb = json.loads(NB_PATH.read_text())
    ns = {"__name__": "__main__"}
    for idx, cell in enumerate(nb.get("cells", []), 1):
        if cell.get("cell_type") != "code":
            continue
        src = "".join(cell.get("source", []))
        if not src.strip():
            continue
        src = patched_source(src)
        print(f"\n===== running code cell {idx} =====", flush=True)
        try:
            exec(compile(src, f"week1_eda.ipynb:cell_{idx}", "exec"), ns)
            plt.close("all")
        except Exception as exc:
            print(f"FAILED at code cell {idx}: {type(exc).__name__}: {exc}", flush=True)
            traceback.print_exc(limit=4)
            return 1
    print("NOTEBOOK_RUN_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

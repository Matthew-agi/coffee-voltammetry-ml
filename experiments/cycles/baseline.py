"""Run with Python, openpyxl and numpy. Data from https://doi.org/10.6084/m9.figshare.30811541 (Figure3d.xlsx, Python Data)."""

from pathlib import Path
import numpy as np
from openpyxl import load_workbook

root = Path(__file__).resolve().parent
sheet = load_workbook(root / "../data/Figure3d.xlsx", read_only=True, data_only=True)[
    "Python Data"
]
data = np.array(
    [row[:4] for row in sheet.iter_rows(min_row=2, values_only=True)], dtype=float
)
tds, roast, _, charge = data.T
charge = charge * 1e6
assert len(data) == 30 and np.all(np.unique(roast, return_counts=True)[1] == 5)
out = dict(tds_pct=tds, whole_bean_agtron=roast, charge_uC=charge)
for name, target, inputs in [
    ("tds_mean", tds, []),
    ("tds_charge", tds, [charge]),
    ("agtron_mean", roast, []),
    ("agtron_charge", roast, [charge]),
    ("agtron_charge_measured_tds", roast, [charge, tds]),
]:
    # Withhold all five concentrations of each roast. No tuning.
    X = np.column_stack([np.ones(len(tds)), *inputs])
    pred = np.empty_like(target)
    for level in np.unique(roast):
        test = roast == level
        coef = np.linalg.lstsq(X[~test], target[~test], rcond=None)[0]
        pred[test] = X[test] @ coef
    out[name] = pred
    print(name, "MAE", np.mean(abs(pred - target)))
np.savetxt(
    root / "baseline_predictions.csv",
    np.column_stack(list(out.values())),
    delimiter=",",
    header=",".join(out),
    comments="",
    fmt="%.9g",
)

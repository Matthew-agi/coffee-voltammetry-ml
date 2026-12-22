from classic import A, y, r, g, bins
from predict import fit
import numpy as np, csv
from pathlib import Path
from scipy.signal import savgol_filter
import os

os.chdir(Path(__file__).resolve().parent)
with open("processing_order.csv", "w") as f:
    w = csv.writer(f)
    w.writerow(
        [
            "method",
            "positions_per_leg",
            "smoothing_window_points",
            "tds_mae_roast",
            "tds_mae_dilution",
        ]
    )
    for method in ["differentiate_first", "bin_first", "subsample_first"]:
        for n in [22, 55, 110, 220, 550, 1101]:
            # Round to nearest odd number of samples, cubic fit requires at least 5 points
            window = (
                51
                if method == "differentiate_first"
                else max(5, 2 * round(25 * n / 1101) + 1)
            )

            def proc(s):
                if method == "differentiate_first":
                    return bins(savgol_filter(s, window, 3, deriv=1), n)
                z = (
                    bins(s, n)
                    if method == "bin_first"
                    else s[:, np.linspace(0, 1100, n).round().astype(int)]
                )
                return savgol_filter(z, window, 3, deriv=1)

            m = np.c_[proc(A[:, :1101]), proc(A[:, 1100:2201])]
            result = []
            for group in [r, g]:
                p = y[:, 0].copy()
                for j in np.unique(group):
                    t = group != j
                    co = fit(m[t], y[t, 0], 5)
                    p[~t] = co[0] + m[~t] @ co[1:]
                result.append(np.mean(abs(p - y[:, 0])))
            w.writerow([method, n, window, *result])

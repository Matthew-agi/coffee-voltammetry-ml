from classic import candidates, A, r, g, y, bins
from scipy.signal import savgol_filter
import numpy as np, csv, os
from pathlib import Path

os.chdir(Path(__file__).resolve().parent)
F = A[:, :1101]
B = A[:, 1100:2201]
with open("fixed.csv", "w") as f, open("fixed_predictions.csv", "w") as p:
    w = csv.writer(f)
    l = csv.writer(p)
    w.writerow(
        [
            "target",
            "model",
            "bins",
            "roast_mae",
            "dilution_mae",
            "roast_rmse",
            "dilution_rmse",
        ]
    )
    l.writerow(["target", "model", "bins", "split", "row", "actual", "predicted"])
    for j in [0, 1]:
        for n in [22, 55, 110, 220, 550, 1101]:
            X = (
                bins(F, n)
                if j
                else np.column_stack(
                    [bins(savgol_filter(v, 51, 3, deriv=1), n) for v in [F, B]]
                )
            )
            P = np.zeros((19, 2, 30))
            for s, group in enumerate([r, g]):
                for k in np.unique(group):
                    t = group != k
                    labels, values = candidates(X @ X.T, t, ~t)
                    P[:, s, :][:, ~t] = values[:, :, j]
            for model, pred in zip(labels, P):
                err = pred - y[:, j]
                name = ["tds", "agtron"][j]
                w.writerow(
                    [name, model, n, *abs(err).mean(1), *np.sqrt((err**2).mean(1))]
                )
                for s, key in enumerate(["roast", "dilution"]):
                    for i, v in enumerate(pred[s]):
                        l.writerow([name, model, n, key, i, y[i, j], v])

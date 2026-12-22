from classic import A, y, r, g
from predict import fit
from pathlib import Path
import numpy as np, os, csv
from scipy.signal import savgol_filter

os.chdir(Path(__file__).resolve().parent)


def score(x, j, tr, te):
    co = fit(x[tr], y[tr, j], (5, 3)[j])
    return abs(co[0] + x[te] @ co[1:] - y[te, j])


D = {}
for n in [11, 16, 20, 21, 22, 23, 24, 25, 28, 32, 44, 55, 110, 220, 550, 1101]:
    for offset in [0, 1, 5, 10, 20, 25] if n == 22 else [0]:
        idx = np.linspace(offset, 1100 - offset, n).round().astype(int)
        x, z = A[:, idx], A[:, idx + 1100]
        width = max(5, 2 * round(25 * n / 1101) + 1)
        D[n, offset] = (
            np.c_[
                savgol_filter(x, width, 3, deriv=1), savgol_filter(z, width, 3, deriv=1)
            ],
            x,
        )
with open("sparse.csv", "w") as f:
    w = csv.writer(f)
    w.writerow(["split", "n", "trim", "tds", "agtron"])
    for name, gr in [("roast", r), ("dilution", g)]:
        sums = np.zeros((len(D), 2))
        best = np.zeros(2)
        for fold in np.unique(gr):
            t = gr != fold

            def evaluate(a, b):
                return np.array(
                    [
                        [score(x, j, a, b).mean() for j, x in enumerate(pair)]
                        for pair in D.values()
                    ]
                )

            err = evaluate(t, ~t)
            sums += err
            inner = np.mean(
                [evaluate(t & (gr != k), gr == k) for k in np.unique(gr[t])], 0
            )
            best += err[inner.argmin(0), [0, 1]]
        for key, e in zip(D, sums / len(np.unique(gr))):
            w.writerow([name, *key, *e])
        w.writerow([name, "nested", "", *best / len(np.unique(gr))])

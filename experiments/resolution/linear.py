from classic import candidates, A, r, g, y, bins
from scipy.signal import savgol_filter
import numpy as np, csv, os
from pathlib import Path

os.chdir(Path(__file__).resolve().parent)
F = A[:, :1101]
B = A[:, 1100:2201]
inputs = {"out": F, "cycle": A[:, :2201]}
G = {}
for k, parts in [
    ("out", [F]),
    ("cycle", [F, B]),
    ("grad", [savgol_filter(s, 51, 3, deriv=1) for s in [F, B]]),
    ("five", [A[:, 1100 * i : 1100 * i + 1101] for i in range(10)]),
]:
    for n in [22, 55, 110, 220, 550, 1101]:
        X = np.column_stack([bins(p, n) for p in parts])
        G[k + str(n)] = X @ X.T
with open("linear.csv", "w") as f, open("linear_choices.csv", "w") as h:
    w = csv.writer(f)
    b = csv.writer(h)
    w.writerow(["split", "input", "TDS", "Agtron"])
    b.writerow(["split", "fold", "input", "TDS", "Agtron"])
    for split, group in [("roast", r), ("dilution", g)]:
        out = {}
        for i in np.unique(group):
            t = group != i
            err = {}
            test = {}
            for k, K in G.items():
                names, test[k] = candidates(K, t, ~t)
                e = []
                for j in np.unique(group[t]):
                    v = group == j
                    e.append(abs(candidates(K, t & ~v, v)[1] - y[v]).mean(1))
                err[k] = np.mean(e, axis=0)
            for key in [*G, "choose", "out", "grad", "cycle", "five"]:
                p = out.setdefault(key, np.zeros_like(y))
                chosen = []
                for m in [0, 1]:
                    _, k, l = min(
                        (e, k, l)
                        for k in G
                        if key == "choose"
                        or k == key
                        or (key not in G and k.startswith(key))
                        for l, e in enumerate(err[k][:, m])
                    )
                    p[~t, m] = test[k][l, :, m]
                    chosen.append((k, names[l]))
                b.writerow([split, i, key, *chosen])
        for key, p in out.items():
            w.writerow([split, key, *abs(p - y).mean(0)])

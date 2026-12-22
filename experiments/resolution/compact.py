"""Compact research prototype. Input is one nominal 0 to -1.1 V and back cycle, 2201 current values in microamps."""

from pathlib import Path
import numpy as np
from scipy.signal import savgol_filter

root = Path(__file__).resolve().parent


def features(x):
    x = np.atleast_2d(np.asarray(x, dtype=float))
    if x.shape[1] != 2201 or not np.isfinite(x).all():
        raise ValueError("Expected 2201 finite values per row")
    a, b = x[:, :1101], x[:, 1100:]
    idx = np.linspace(1, 1099, 22).round().astype(int)
    return np.column_stack(
        [savgol_filter(v[:, idx], 5, 3, deriv=1, axis=1) for v in (a, b)]
    ), np.column_stack([z.mean(1) for z in np.array_split(a, 55, axis=1)])


def fit(x, t, n):
    # PLS1 via conjugate gradients. Center columns, do not autoscale.
    m = x.mean(0)
    u = t.mean()
    z = x - m
    err = t - u
    p = z.T @ err
    g = p @ p
    coef = np.zeros_like(p)
    for _ in range(n):
        s = z @ p
        step = g / (s @ s)
        coef += step * p
        err -= step * s
        h = z.T @ err
        w = h @ h
        p = h + p * (w / g)
        g = w
    return np.r_[u - m @ coef, coef]


def predict(x):
    with np.load(root / "compact.npz") as d:
        return np.column_stack(
            [d[k][0] + v @ d[k][1:] for k, v in zip(["tds", "agtron"], features(x))]
        )


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1:
        print(predict(np.loadtxt(sys.argv[1], delimiter=",")))
    else:
        from common import A, y, r, g

        fields = features(A[:, :2201])
        params = {}
        for j, (key, n) in enumerate([("tds", 5), ("agtron", 3)]):
            x = fields[j]
            for split, group in [("roast", r), ("dilution", g)]:
                p = np.zeros(30)
                for f in np.unique(group):
                    a = group != f
                    w = fit(x[a], y[a, j], n)
                    p[~a] = w[0] + x[~a] @ w[1:]
                print(Path(__file__).stem, split, key, np.mean(abs(p - y[:, j])))
                np.savetxt(
                    root / f"{Path(__file__).stem}_{split}_{key}.csv",
                    np.column_stack((y[:, j], p)),
                    delimiter=",",
                    header="observed,predicted",
                    comments="",
                )
            params[key] = fit(x, y[:, j], n)
        np.savez(root / "compact.npz", **params)
        assert predict(A[:, :2201]).shape == (30, 2)

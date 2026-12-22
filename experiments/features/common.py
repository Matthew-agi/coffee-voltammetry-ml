import numpy as np
from pathlib import Path
import os

os.chdir(Path(__file__).resolve().parent)
d = np.load("raw.npz")
a = np.delete(d["x"][:, :, 1, :] * 1e6, 7, axis=0)
a = np.concatenate([a[:20], a[20:35].reshape(5, 3, 5, -1).mean(1), a[35:]])
A = np.concatenate([a[:, 0], a[:, 1:, :2200].reshape(30, -1)], axis=1)
y = d["y"][:, :2]
q = d["y"][:, 3:4] * 1e6
r = np.repeat(np.arange(6), 5)
g = np.tile(np.arange(5), 6)
splits = {"roast": r, "dilution": g}
assert np.isfinite(A).all() and A.shape == (30, 11001)


def bins(X, n):
    return np.column_stack([z.mean(1) for z in np.array_split(X, n, axis=1)])

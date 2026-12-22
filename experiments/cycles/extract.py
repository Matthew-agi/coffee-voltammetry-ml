from openpyxl import load_workbook
import numpy as np
from pathlib import Path
import os

os.chdir(Path(__file__).resolve().parent)


def wb(f):
    return load_workbook("../data/" + f + ".xlsx", read_only=True, data_only=True)


y = np.array([r[:4] for r in list(wb("Figure3d")["Python Data"].values)[1:]], float)
fig = np.array([r[3:5] for r in list(wb("Figure3b").worksheets[0].values)[3:]], float)
allx = []
names = []
for i in range(6):
    a = list(wb("S" + str(i + 11)).worksheets[0].values)
    h = a[1][1::2]
    names.extend(h[::5])
    for j, n in enumerate(h):
        assert (
            n.startswith("CURVE" + str(j % 5 + 1))
            and "1"
            + "abcdef"[i]
            + (
                "dil"
                + str(
                    (j // 5) // 3 if i == 4 else (j // 5) - int(i == 1 and j // 5 > 2)
                )
                if j // 5 >= (3 if i == 4 else 1)
                else "pure"
            )
            in n.lower()
        ), n
    x = np.array(a[2:], float).T.reshape(-1, 5, 2, 2201)
    print(
        i,
        x.shape,
        np.isnan(x).sum(),
        np.nanmin(x[:, :, 0]),
        np.nanmax(x[:, :, 0]),
        np.unique(np.nanargmin(x[:, :, 0], axis=-1)),
        np.nanmin(x[:, :, 1]),
        np.nanmax(x[:, :, 1]),
    )
    if i == 1:
        assert np.allclose(x[3, 0, 1], fig[:, 0], rtol=0, atol=1e-12)
        for r in [2, 3]:
            print(np.nanmax(abs(x[r, 0, 1, :2200] - fig[:2200, 0])))
    allx.extend(x)
np.savez("raw.npz", x=allx, y=y, names=names)

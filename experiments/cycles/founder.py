import numpy as np, pandas as pd
from sklearn.cross_decomposition import PLSRegression
from scipy.optimize import curve_fit
from pathlib import Path

d = np.load("raw.npz")
x = np.delete(d["x"][:, :, 1, :2200] * 1e6, 7, axis=0)


def combine(x):
    return np.concatenate(
        [x[:20], x[20:35].reshape(5, 3, x.shape[1], -1).mean(1), x[35:]]
    )


a = combine(x)
y = d["y"][:, :2]
R = np.repeat(np.arange(6), 5)
D = np.tile(np.arange(5), 6)


# Cathodic current magnitude, same fixed voltage interval across cycles
def current(x):
    return -x[:, :, 550:751].mean(axis=2)


q = current(a)
norm = q / q[:, 0, None]
t = np.arange(5.0)


def expo(t, b, c, k):
    return b + c * np.exp(-k * t)


k = []
p = []
for row in norm:
    pars = curve_fit(
        expo,
        t[:4],
        row[:4],
        p0=[0.25, 0.75, 0.9],
        bounds=([0, 0, 0], [1, 1, 10]),
        maxfev=5000,
    )[0]
    p.append(expo(4, *pars))
    k.append(pars[2])
print(
    "monotone",
    sum(np.all(np.diff(q) < 0, axis=1)),
    "median drop",
    np.median(1 - norm[:, -1]),
    "range",
    np.ptp(1 - norm[:, -1]),
)
print(
    "fifth cycle MAE relative to first, exponential then persistence",
    np.mean(abs(p - norm[:, 4])),
    np.mean(abs(norm[:, 3] - norm[:, 4])),
)
print(
    "repeats CV first response",
    np.std(current(x[20:35]).reshape(5, 3, 5)[:, :, 0], axis=1, ddof=1) / q[20:25, 0],
)
pd.DataFrame(
    dict(
        roast=R,
        dilution=D,
        k=k,
        predicted5=p,
        observed5=norm[:, 4],
        first=q[:, 0],
        loss=1 - norm[:, 4],
    )
).to_csv("fouling.csv", index=False)
F = a[:, 0, :]
C = a[:, 1:] - a[:, 0:1]
models = {
    "first": F,
    "cycles": a.reshape(30, -1),
    "changes": C.reshape(30, -1),
    "first_plus_changes": np.column_stack((F, C.reshape(30, -1))),
    "loss_only": 1 - norm[:, 1:],
    "scalar_dynamics": q,
    "first_window": q[:, :1],
    "published_charge": d["y"][:, 3:4] * 1e6,
    "prefix_550": F[:, :550],
    "prefix_750": F[:, :750],
    "outbound": F[:, :1101],
    "every_10th": F[:, ::10],
    "every_50th": F[:, ::50],
    "first_deriv": np.diff(F, axis=1),
}


# PLS1 via NIPALS on centered kernel, select dimension using inner grouped MAE
def path(x, y, train):
    B = x[:, train]
    B = B - B[train].mean(0)
    B = B - B.mean(1, keepdims=True)
    B = B / np.trace(B[train])
    mean = y[train].mean(0)
    res = y[train] - mean
    z = B @ res
    rho = (res * z[train]).sum(0)
    score = np.zeros_like(y)
    out = []
    for h in range(min(limit, 6)):
        step = rho / (z[train] ** 2).sum(0)
        score += z * step
        res -= z[train] * step
        v = B @ res
        new = (res * v[train]).sum(0)
        z = v + z * (new / rho)
        rho = new
        out.append(score + mean)
    return np.array(out)


from scipy.signal import savgol_filter

full = combine(np.delete(d["x"][:, 0, 1, :] * 1e6, 7, axis=0)[:, None, :])[:, 0]
models["full2201"] = full
for n, wid in [(22, 5), (1101, 51)]:
    idx = np.arange(n) if n == 1101 else np.linspace(1, 1099, n).round().astype(int)
    grad = [
        savgol_filter(leg[:, idx], wid, 3, deriv=1, axis=1)
        for leg in (full[:, :1101], full[:, 1100:])
    ]
    models["outgrad" + str(n)] = grad[0]
    models["bothgrad" + str(n)] = np.column_stack(grad)
pred = []
for name, X in models.items():
    limit = X.shape[1]
    K = X @ X.T
    for axis, g in [("roast", R), ("dilution", D)]:
        for o in np.unique(g):
            tr = g != o
            inner = []
            for i in np.unique(g[tr]):
                v = g == i
                inner.append(abs(path(K, y, tr & ~v)[:, v] - y[v]))
            choice = np.concatenate(inner, axis=1).mean(1).argmin(0)
            fit = path(K, y, tr)
            for j in np.where(~tr)[0]:
                for h, lab in enumerate(["TDS", "Agtron"]):
                    pred.append(
                        (
                            name,
                            axis,
                            j,
                            lab,
                            choice[h] + 1,
                            y[j, h],
                            fit[choice[h], j, h],
                        )
                    )
            if name == "first" and axis == "roast" and o == 0:
                ref = (
                    PLSRegression(n_components=3, scale=False)
                    .fit(X[tr], y[tr, 0])
                    .predict(X[~tr])
                    .ravel()
                )
                assert np.allclose(ref, fit[2, ~tr, 0])
r = pd.DataFrame(
    pred, columns="input holdout row target components observed predicted".split()
)
r["error"] = abs(r.observed - r.predicted)
r.to_csv("founder_predictions.csv", index=False)
tab = r.pivot_table(index="input", columns=["holdout", "target"], values="error")
print(tab.round(4))
tab.to_csv("founder.csv")
from scipy.stats import linregress

calibrations = []
for j in range(6):
    f = R == j
    fit = linregress(y[f, 0], d["y"][f, 3] * 1e6)
    calibrations.append([y[f, 1][0], fit.slope, fit.intercept, fit.rvalue**2])
    print("Agtron, slope, R2", y[f, 1][0], fit.slope, fit.rvalue**2)

pd.DataFrame(calibrations, columns=["agtron", "slope", "intercept", "r2"]).to_csv(
    "calibration.csv", index=False
)

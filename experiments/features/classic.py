from common import *
import csv
from scipy.signal import savgol_filter


def candidates(K, t, v):
    # Center training and test kernel using the training partition only
    B = K[:, t]
    B = B - B[t].mean(0)
    B = B - B.mean(1, keepdims=True)
    B = B / np.trace(B[t])
    Y = y[t] - y[t].mean(0)
    out = {}
    for h in range(1, 10):
        alpha = 10.0 ** (-h)
        out["ridge" + str(h)] = B[v] @ np.linalg.solve(
            B[t] + alpha * np.eye(t.sum()), Y
        )
    # PLS1 via conjugate gradients on the normal equations
    score = np.zeros((len(y), 2))
    res = Y.copy()
    z = B @ res
    rho = (res * z[t]).sum(0)
    for h in range(1, min(10, t.sum() - 1, 10) + 1):
        step = rho / (z[t] ** 2).sum(0)
        score += z * step
        res -= z[t] * step
        out["pls" + str(h)] = score[v].copy()
        u = B @ res
        new = (res * u[t]).sum(0)
        z = u + z * (new / rho)
        rho = new
    return list(out), np.array(list(out.values())) + y[t].mean(0)


F = A[:, :1101]
R = A[:, 1100:2201]
X = {"out": F, "return": R, "cycle": A[:, :2201], "five": A}


def unit(M):
    return M / np.linalg.norm(M, axis=1, keepdims=True)


for k, M in [("out", F), ("cycle", X["cycle"])]:
    X[k + "_unit"] = unit(M)
    X[k + "_snv"] = unit(M - M.mean(1, keepdims=True))
    for n in [1, 2]:
        X[k + "_d" + str(n)] = savgol_filter(M, 51, 3, deriv=n, axis=1)
cycles = np.stack([A[:, j * 2200 : (j + 1) * 2200 + 1] for j in range(5)], 1)
X["delta21"] = cycles[:, 1] - cycles[:, 0]
X["delta51"] = cycles[:, 4] - cycles[:, 0]
X["diffs"] = np.diff(cycles, axis=1).reshape(30, -1)
X["first+diffs"] = np.c_[cycles[:, 0], X["diffs"]]
for j in [1, 2, 3, 4, 5]:
    X["matched" + str(j)] = np.column_stack(
        [bins(cycles[:, i], 1100 // j if j != 3 or i < 2 else 368) for i in range(j)]
    )
    assert X["matched" + str(j)].shape == (30, 1100)
for j in range(100, 1101, 100):
    X["prefix" + str(j)] = F[:, : j + 1]
for j in range(0, 901, 50):
    X["window" + str(j)] = F[:, j : j + 201]
for n in [1, 2, 10]:
    X["nn_bins" + str(n)] = np.column_stack(
        [bins(A[:, 1100 * i : 1100 * i + 1101], 55) for i in range(n)]
    )
sets = {a: [k for k in X if k.startswith(a)] for a in ["window", "prefix", "matched"]}
sets["all"] = list(X) + ["separate", "blend"]
Gs = {k: M @ M.T for k, M in X.items()}


def estimate(t, v):
    out = {}
    for k, K in Gs.items():
        labs, p = candidates(K, t, v)
        out[k] = p
    # independent training-only regression encoders, averaged 50/50 or weighted by inner validation
    out["separate"] = (out["out"] + out["return"]) / 2
    out["blend"] = np.concatenate(
        [out["out"] * w + out["return"] * (1 - w) for w in [0, 0.25, 0.5, 0.75, 1]]
    )
    return out


if __name__ == "__main__":
    with (
        open("classical.csv", "w") as f,
        open("select.csv", "w") as h,
        open("detail.csv", "w") as z,
    ):
        w, b, l = map(csv.writer, (f, h, z))
        w.writerow(["split", "input", "tds", "agtron"])
        b.writerow(["split", "fold", "input", "tds_choice", "agtron_choice"])
        l.writerow(["split", "input", "index", "tds", "agtron"])
        for name, groups in splits.items():
            predictions = {
                k: y.copy()
                for k in list(Gs) + ["separate", "blend", "charge"] + list(sets)
            }
            for fold in np.unique(groups):
                t = groups != fold
                U = np.c_[np.ones(30), q]
                predictions["charge"][~t] = (
                    U[~t] @ np.linalg.lstsq(U[t], y[t], rcond=None)[0]
                )
                tests = estimate(t, ~t)
                ms = {k: [] for k in tests}
                for j in np.unique(groups[t]):
                    v = groups == j
                    for k, p in estimate(t & ~v, v).items():
                        ms[k].append(abs(p - y[v]).mean(1))
                for k in list(tests) + list(sets):
                    choices = []
                    for i in range(2):
                        err, feat, idx = min(
                            (e, feat, j)
                            for feat in sets.get(k, [k])
                            for j, e in enumerate(np.mean(ms[feat], 0)[:, i])
                        )
                        choices.append(feat + ":" + str(idx))
                        predictions[k][~t, i] = tests[feat][idx, :, i]
                    b.writerow([name, fold, k, *choices])
            for k, p in predictions.items():
                assert np.isfinite(p).all()
                w.writerow([name, k, *abs(p - y).mean(0)])
                for i, a in enumerate(p):
                    l.writerow([name, k, i, *a])

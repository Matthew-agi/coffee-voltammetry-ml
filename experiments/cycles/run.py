import numpy as np, csv, os
from pathlib import Path

os.chdir(Path(__file__).resolve().parent)
d = np.load("raw.npz")
x = d["x"][:, :, 1, :] * 1e6
y = d["y"][:, :2]
q = d["y"][:, 3:4] * 1e6
assert np.isfinite(x[:, :, :2200]).all() and np.isnan(x[:, 1:, -1]).all()


# Press successive CV cycles together, omitting padding.
def features(trial=None):
    a = np.delete(x, 7, axis=0)  # 1b dil2-2 matches Figure3b
    rep = a[20:35].reshape(5, 3, 5, -1)
    a = np.concatenate(
        [a[:20], rep.mean(1) if trial is None else rep[:, trial], a[35:]]
    )
    return np.concatenate([a[:, 0], a[:, 1:, :2200].reshape(30, -1)], axis=1)


A = features()
r = np.repeat(np.arange(6), 5)
g = np.tile(np.arange(5), 6)
assert len(set(y[:, 1])) == 6 and np.all(np.diff(y[:, 0].reshape(6, 5)) < 0)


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
    for h in range(1, min(10, t.sum() - 1, 4 if key == "charge_poly" else 10) + 1):
        step = rho / (z[t] ** 2).sum(0)
        score += z * step
        res -= z[t] * step
        out["pls" + str(h)] = score[v].copy()
        u = B @ res
        new = (res * u[t]).sum(0)
        z = u + z * (new / rho)
        rho = new
    return list(out), np.array(list(out.values())) + y[t].mean(0)


def fit(X, groups):
    losses[key] = {}
    K = X @ X.T
    pred = {s: np.zeros_like(y) for s in ["ridge", "pls", "joint_selection"]}
    for fold in np.unique(groups):
        t = groups != fold
        errors = []
        for j in np.unique(groups[t]):
            v = t & (groups == j)
            labels, tmp = candidates(K, t & ~v, v)
            errors.append(abs(tmp - y[v]))
        mae = np.concatenate(errors, axis=1).mean(1)
        losses[key][fold] = mae.min(0)
        _, tmp = candidates(K, t, ~t)
        for method in pred:
            mask = np.array(
                [n.startswith(method) or method == "joint_selection" for n in labels]
            )
            k = np.argmin(np.where(mask[:, None], mae, np.inf), axis=0)
            for i in range(2):
                pred[method][~t, i] = tmp[k[i], :, i]
            settings.append([split, key, method, fold, *[labels[l] for l in k]])
    return pred


def ols(X, groups):
    X = np.column_stack((np.ones(30), X))
    p = y.copy()
    for j in np.unique(groups):
        t = groups != j
        p[~t] = X[~t] @ np.linalg.lstsq(X[t], y[t], rcond=None)[0]
    return p


settings = []
summary = []
preds = []
for split, group in [("roast", r), ("dilution", g)]:
    losses = {}
    tests = {"charge": {"ols": ols(q, group)}}
    for key, X in (
        [
            ("outbound", A[:, :1101]),
            ("return", A[:, 1100:2201]),
            (
                "all_outbound",
                np.column_stack(
                    [A[:, :1101]]
                    + [A[:, 2200 * i + 1 : 2200 * i + 1101] for i in range(1, 5)]
                ),
            ),
            ("charge_poly", np.column_stack([(q / 40) ** i for i in range(1, 5)])),
            ("outbound_trim", A[:, 20:1081]),
        ]
        + [(str(h), A[:, : 2200 * h + 1]) for h in range(1, 6)]
        + [
            (
                f"{h}_trial{j + 1}",
                features(j)[:, : 1101 if h == "outbound" else 2200 * h + 1],
            )
            for j in range(3)
            for h in ["outbound", 1, 2, 5]
        ]
    ):
        tests[key] = fit(X, group)
    for key, options in [
        ("choose_full", list("12345")),
        ("choose_with_half", ["outbound", *list("12345")]),
    ]:
        chosen = np.zeros_like(y)
        for fold in np.unique(group):
            best = np.argmin([losses[n][fold] for n in options], axis=0)
            settings.append([split, key, "nested", fold, *[options[b] for b in best]])
            for i, k in enumerate(best):
                chosen[group == fold, i] = tests[options[k]]["joint_selection"][
                    group == fold, i
                ]
        tests[key] = {"nested": chosen}
        print(split, key, abs(chosen - y).mean(0))
    for key, test in tests.items():
        for method, p in test.items():
            e = abs(p - y)
            assert np.isfinite(p).all()
            summary.append([split, key, method, *e.mean(0), *np.sqrt((e**2).mean(0))])
            if "_" not in key:
                print(split, key, method, *np.round(e.mean(0), 5))
            for i in range(30):
                preds.append(
                    [
                        split,
                        key,
                        method,
                        "1" + "abcdef"[r[i]],
                        g[i],
                        q[i, 0],
                        *y[i],
                        *p[i],
                        *e[i],
                    ]
                )
for name, rows, head in [
    ("scores", summary, "tds_mae agtron_mae tds_rmse agtron_rmse"),
    (
        "predictions",
        preds,
        "roast dilution charge_microC tds agtron pred_tds pred_agtron abs_tds abs_agtron",
    ),
    ("choices", settings, "fold_zero_based tds_choice agtron_choice"),
]:
    with open(name + ".csv", "w") as f:
        w = csv.writer(f)
        w.writerow(("held_out input method " + head).split())
        w.writerows(rows)

from classic import *
import itertools

# Column 0 is unpermuted in each block
rng = np.random.default_rng(358)
Y = np.column_stack(
    [
        y[:, 0],
        np.stack(
            [rng.permuted(y[:, 0].reshape(6, 5), axis=1).ravel() for _ in range(999)]
        ).T,
        np.repeat(list(itertools.permutations(y[::5, 1])), 5, axis=1).T,
    ]
)
assert np.array_equal(Y[:, [0, 1000]], y)


def errors(t, v):
    # Stream candidates; retain inner best error and associated outer prediction
    for k, K in Gs.items():
        B = K[:, t]
        B = B - B[t].mean(0)
        B -= B.mean(1, keepdims=True)
        B /= np.trace(B[t])
        u = Y[t].mean(0)
        T = Y[t] - u
        out = []
        for h in range(1, 10):
            out.append(
                (np.linalg.solve(B[t] + 10.0**-h * np.eye(t.sum()), B[v].T).T @ T) + u
            )
        res = T.copy()
        f = np.zeros_like(Y)
        z = B @ res
        rho = (res * z[t]).sum(0)
        for h in range(10):
            a = rho / (z[t] ** 2).sum(0)
            f += z * a
            res -= z[t] * a
            out.append(f[v] + u)
            z1 = B @ res
            new = (res * z1[t]).sum(0)
            z = z1 + z * (new / rho)
            rho = new
        p = np.stack(out)
        if k == "out":
            F0 = p
        if k == "return":
            R0 = p
        yield k, abs(p - Y[v]).mean(1)
    for w in [0, 0.25, 0.5, 0.75, 1]:
        yield "blend" + str(w), abs(w * F0 + (1 - w) * R0 - Y[v]).mean(1)


totals = {}
for fold in range(6):
    t = r != fold
    gens = [errors(t & (r != j), r == j) for j in range(6) if j != fold]
    best = np.full(Y.shape[1], np.inf)
    chosen = best.copy()
    for k, e in errors(t, ~t):
        inner = sum(next(gen)[1] for gen in gens)
        idx = inner.argmin(0)
        col = np.arange(len(idx))
        score = inner[idx, col]
        outer = e[idx, col]
        chosen = np.where(score < best, outer, chosen)
        best = np.minimum(score, best)
        totals[k] = totals.get(k, 0) + outer / 6
    totals["all"] = totals.get("all", 0) + chosen / 6
    print("fold", fold, flush=True)
with open("permutation.csv", "w") as f:
    w = csv.writer(f)
    w.writerow(
        [
            "feature",
            "tds_mae",
            "tds_null_median",
            "tds_p",
            "agtron_mae",
            "agtron_null_median",
            "agtron_p",
        ]
    )
    for k, e in totals.items():
        row = [k]
        for v in [e[:1000], e[1000:]]:
            row.extend([v[0], np.median(v), (v <= v[0] + 1e-9).mean()])
        w.writerow(row)
        if k in ["all", "cycle_d1", "out", "five", "cycle"]:
            print(row)
# Minimum MAE across the same per-feature tuned pipelines under every shuffle
families = [k for k in totals if k != "all"]
M = np.stack([totals[k] for k in families])
np.savez_compressed("null.npz", mae=M, names=families)
for group in [M[:, :1000], M[:, 1000:]]:
    best = group.min(0)
    print(
        "search adjusted",
        families[group[:, 0].argmin()],
        best[0],
        np.median(best),
        np.sum(best <= best[0] + 1e-9),
        len(best),
    )

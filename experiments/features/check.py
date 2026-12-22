from classic import *
import classic

for n in [21, 51, 101]:
    for mode in ["legs", "trim", "both"]:
        for k in [1, 2]:
            Z = (
                np.column_stack(
                    [savgol_filter(s, n, 3, deriv=k, axis=1) for s in [F, R]]
                )
                if mode != "trim"
                else savgol_filter(X["cycle"], n, 3, deriv=k, axis=1)
            )
            if mode != "legs":
                Z = np.c_[Z[:, 51:1049], Z[:, 1152:-51]]
            Gs[f"{n}_{mode}_{k}"] = Z @ Z.T
Z = savgol_filter(X["cycle"], 51, 3, deriv=1, axis=1)
for tag, mat in {
    "51_noTurn": np.c_[Z[:, :1049], Z[:, 1152:]],
    "51_noEnds": Z[:, 51:-51],
    "51_turnOnly": Z[:, 1049:1152],
}.items():
    Gs[tag] = mat @ mat.T
for key in list(Gs):
    if key not in ("out", "return") and not key[0].isdigit():
        del Gs[key]
for foldtype, groups in splits.items():
    scores = {}
    for fold in np.unique(groups):
        t = groups != fold
        test = estimate(t, ~t)
        errs = []
        for j in np.unique(groups[t]):
            v = groups == j
            errs.append(
                {k: abs(p - y[v]).mean(1) for k, p in estimate(t & ~v, v).items()}
            )
        for k, p in test.items():
            sel = np.mean([a[k] for a in errs], 0).argmin(0)
            scores[k] = scores.get(k, 0) + abs(
                np.column_stack([p[j, :, i] for i, j in enumerate(sel)]) - y[~t]
            ).mean(0) / len(np.unique(groups))
    for k, v in scores.items():
        print(foldtype, k, *v)

from test import *
from compact import features as compact


def summary():
    rows = []
    curves = []
    for k in kinds:
        for l in rates:
            ds = [np.load(f"runs/{k}_{l}_{i}.npz") for i in range(6)]
            pred = np.stack([d["pred"].astype(float).mean(0) for d in ds])
            errors = np.abs(pred - y.reshape(6, 1, 5, 2)).mean((0, 2))
            loss = np.array([d["loss"] for d in ds]).mean((0, 1))
            for i, e in enumerate(errors):
                curves.append([k, l, (i + 1) * 5, *e, loss[i]])
            rows.append(
                [k, l, int(ds[0]["params"]), *errors[-1], *errors.min(0), loss[-1]]
            )
        print(
            k,
            rows[-1][2],
            [
                (round(x[1], 4), round(x[3], 5), round(x[4], 3), round(x[-1], 5))
                for x in rows[-4:]
            ],
        )
    for name, h, body in [
        ("neural", "model lr params tds roast min_tds min_roast train", rows),
        ("curves", "model lr epoch tds roast train", curves),
    ]:
        with open(name + ".csv", "w") as f:
            w = csv.writer(f)
            w.writerow(h.split())
            w.writerows(body)


def pls():
    F = A[:, :1101]
    B = A[:, 1100:2201]
    a, b = compact(A[:, :2201])
    data = {
        "compact_grad": a,
        "out55": b,
        "full_grad": np.column_stack(
            [savgol_filter(v, 51, 3, deriv=1) for v in [F, B]]
        ),
        "out1101": F,
        "bins": inputs(2, 55, "rich").numpy(),
        "full": features("cnn").numpy(),
    }
    with open("pls.csv", "w") as file:
        w = csv.writer(file)
        w.writerow(["representation", "standardized", "components", "tds", "roast"])
        for key, x in data.items():
            for scaled in [0, 1]:
                err = []
                for i in range(6):
                    t = r != i
                    z = x
                    if scaled:
                        X = torch.tensor(x, dtype=torch.float32)
                        z = ((X - X[t].mean(0)) / X[t].std(0).clamp_min(0.001)).numpy()
                    z = z.reshape(30, -1).astype(float)
                    labs, p = candidates(z @ z.T, t, ~t)
                    err.append(abs(p[9:] - y[~t]).mean(1))
                e = np.mean(err, 0)
                for j, row in enumerate(e):
                    w.writerow([key, scaled, j + 1, *row])
                print(
                    key,
                    scaled,
                    round(e[4, 0], 5),
                    round(e[2, 1], 4),
                    e.argmin(0) + 1,
                    e.min(0).round(5),
                )
    for name, x in [("out", F), ("grad", data["full_grad"])]:
        s = np.linalg.svd(x - x.mean(0), compute_uv=False) ** 2
        print(name, (s.cumsum() / s.sum())[:5])


if __name__ == "__main__":
    pls()
    summary()

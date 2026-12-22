from depth import *
import csv


def save(name, rows):
    with open(name + ".csv", "w") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


@lru_cache(None)
def load(k, f):
    with np.load(path(k, f)) as d:
        assert (
            tuple(d["fold"]) == f
            and np.isfinite(d["pred"]).all()
            and np.isfinite(d["loss"]).all()
        )
        return d["pred"].astype(float).mean(0), d["loss"].mean(0), d["epochs"]


def errors(k, i, b=None):
    f = (i,) if b == None else tuple(sorted([i, b]))
    p, l, e = load(k, f)
    q = i if b == None else b
    start = 5 * f.index(q)
    return abs(p[:, start : start + 5] - y[r == q]).mean(1)


def main():
    summary = []
    curves = []
    nested = []
    choices = []
    scores = {}
    outside = {}
    for f in outer + pairs:
        ref = Path("../patience/runs") / path("cnn_150_0", f).name
        if ref.exists():
            assert np.array_equal(
                np.load(ref)["pred"], np.load(path("plain2_0.03", f))["pred"]
            )
    for k in cfg:
        n, lr = k.split("_")
        out = np.stack([errors(k, i) for i in range(6)])
        outside[k] = out
        for i in range(6):
            scores[k, i] = np.mean([errors(k, i, b) for b in range(6) if b != i], 0)
        avg = out.mean(0)
        ep = load(k, (0,))[2]
        loss = np.mean([load(k, f)[1] for f in outer], 0)
        for t, step in enumerate(ep):
            curves.append(
                dict(
                    model=n,
                    lr=lr,
                    epoch=step,
                    tds=avg[t, 0],
                    agtron=avg[t, 1],
                    train_mse=loss[t],
                )
            )
        row = dict(
            model=n,
            lr=lr,
            params=sum(p.numel() for p in Deep(n).parameters()),
            train=loss[-1],
        )
        for j, target in enumerate(["tds", "agtron"]):
            row[target] = avg[-1, j]
            row[target + "_min"] = avg[:, j].min()
            row[target + "_epoch"] = ep[avg[:, j].argmin()]
            row.update({target + "_" + str(i): v for i, v in enumerate(out[:, -1, j])})
        summary.append(row)
        print(k, row["params"], "%.6f %.5f %.4f" % (loss[-1], *avg[-1]))
    for group in names + ["deep", "all"]:
        cand = [
            k
            for k in cfg
            if group == "all"
            or (group == "deep" and k.split("_")[0][-1] != "2")
            or k.startswith(group + "_")
        ]
        for early in [False, True]:
            row = dict(group=group, early=early)
            for j, target in enumerate(["tds", "agtron"]):
                res = []
                for i in range(6):
                    v, k, t = min(
                        (scores[key, i][t, j], key, t)
                        for key in cand
                        for t in (range(len(ep)) if early else [-1])
                    )
                    res.append(outside[k][i, t, j])
                    choices.append(
                        dict(
                            group=group,
                            early=early,
                            target=target,
                            roast=i,
                            choice=k,
                            epoch=ep[t],
                            validation=v,
                            test=res[-1],
                        )
                    )
                row[target] = np.mean(res)
            nested.append(row)
            print(group, early, round(row["tds"], 5), round(row["agtron"], 4))
    for name, rows in [
        ("summary", summary),
        ("curves", curves),
        ("nested", nested),
        ("choices", choices),
    ]:
        save(name, rows)


if __name__ == "__main__":
    main()

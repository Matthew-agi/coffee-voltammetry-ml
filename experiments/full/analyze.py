from sweep import *
import csv


def read(f):
    with open(f + ".csv") as h:
        return list(csv.DictReader(h))


def write(name, rows):
    with open(name + ".csv", "w") as h:
        w = csv.DictWriter(h, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def calc(paths):
    errors = []
    loss = []
    epochs = []
    trigs = []
    foldcurves = []
    for i, p in enumerate(paths):
        with np.load(p) as d:
            a = d["pred"].astype(float)
            ep = d["epochs"]
            ls = d["loss"]
            lr = d["lr"]
            assert (
                a.shape == (3, len(ep), 5, 2)
                and np.isfinite(a).all()
                and np.isfinite(ls).all()
                and d["fold"].tolist() == [i]
            )
            e = abs(a.mean(0) - y[r == i]).mean(1)
            errors.append(e)
            loss.append(ls.mean(0))
            epochs.append(ep)
            trigs.append(int(d["trigger"]))
            foldcurves.extend(
                [
                    [i, int(t), float(v), float(l), float(tds), float(ag)]
                    for t, v, l, (tds, ag) in zip(ep, lr, ls.mean(0), e)
                ]
            )
    final = np.mean([x[-1] for x in errors], 0)
    row = dict(
        tds=final[0],
        agtron=final[1],
        epochs=np.mean([ep[-1] for ep in epochs]),
        train_mse=np.mean([ls[-1] for ls in loss]),
        tds_min="",
        tds_step="",
        agtron_min="",
        agtron_step="",
    )
    if not any(trigs):
        assert all(np.array_equal(ep, epochs[0]) for ep in epochs)
        v = np.mean(errors, 0)
        for j, t in enumerate(["tds", "agtron"]):
            row[t + "_min"] = v[:, j].min()
            row[t + "_step"] = ep[v[:, j].argmin()]
    for j, t in enumerate(["tds", "agtron"]):
        for i in range(6):
            row[t + "_" + str(i)] = errors[i][-1, j]
    return row, foldcurves


def fullresults():
    b = read("baseline/summary")
    baseline = {(d["model"], d["lr"]): d for d in b}
    rows = []
    changes = []
    curves = []
    raw = {}
    for k in cfg:
        n, d, l = k.split("_")
        s, c = calc([path(k, f) for f in outer])
        raw[k] = s
        rows.append(dict(model=n, dilation=d, lr=l, **s))
        for i, t, v, loss, td, ag in c:
            curves.append(
                dict(config=k, fold=i, epoch=t, lr=v, train_mse=loss, tds=td, agtron=ag)
            )
        ref = baseline[n, l]
        changes.append(
            dict(
                model=n,
                dilation=d,
                lr=l,
                **{
                    t + "_pct": 100 * (s[t] / float(ref[t]) - 1)
                    for t in ["tds", "agtron"]
                },
            )
        )
    write("full", rows)
    write("changes", changes)
    write("curves", curves)
    frozen = []
    for choice in read("baseline/choices"):
        if choice["early"] == "True":
            continue
        n, l = choice["choice"].split("_")
        t = choice["target"]
        i = choice["roast"]
        assert np.isclose(float(choice["test"]), float(baseline[n, l][t + "_" + i]))
        frozen.append(
            dict(
                group=choice["group"],
                target=t,
                fold=i,
                model=n,
                lr=l,
                binned=choice["test"],
                native=raw[n + "_1_" + l][t + "_" + i],
                spaced=raw[n + "_20_" + l][t + "_" + i],
            )
        )
    write("locked", frozen)
    print("locked / binned, native, spaced")
    for n in names + ["deep", "all"]:
        print(
            n,
            *[
                np.round(
                    [
                        np.mean(
                            [
                                float(x[h])
                                for x in frozen
                                if x["group"] == n and x["target"] == t
                            ]
                        )
                        for h in ("binned", "native", "spaced")
                    ],
                    5,
                )
                for t in ("tds", "agtron")
            ],
        )
    for t in ("tds", "agtron"):
        for d in ["1", "20"]:
            z = [x[t + "_pct"] for x in changes if x["dilation"] == d]
            print(t, d, "wins, median change", sum(v < 0 for v in z), np.median(z))
            print(
                "best",
                min((r[t], r["model"], r["lr"]) for r in rows if r["dilation"] == d),
                "min",
                min(
                    (r[t + "_min"], r["model"], r["lr"], r[t + "_step"])
                    for r in rows
                    if r["dilation"] == d
                ),
            )


def screenresults():
    info = json.loads(Path("plan.json").read_text())
    rows = []
    curves = []
    seen = set()
    for stage, options in info.items():
        for spec in options:
            a = Spec(*spec)
            k = tag(a)
            s, c = calc([file(a, f) for f in outer])
            rows.append(dict(stage=stage, config=k, **a._asdict(), **s))
            if k not in seen:
                seen.add(k)
                for i, t, v, loss, td, ag in c:
                    curves.append(
                        dict(
                            config=k,
                            fold=i,
                            epoch=t,
                            lr=v,
                            train_mse=loss,
                            tds=td,
                            agtron=ag,
                        )
                    )
            print(
                stage,
                k,
                round(s["tds"], 5),
                round(s["agtron"], 4),
                round(s["epochs"], 2),
            )
    write("section7", rows)
    write("section7_curves", curves)
    print("unique", len(seen))


if __name__ == "__main__":
    if "--screen" not in sys.argv:
        fullresults()
    if "--full" not in sys.argv:
        screenresults()

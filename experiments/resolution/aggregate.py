from common import *
import csv, collections

os.chdir(Path(__file__).resolve().parent)


def items():
    for p in sorted(Path("outside").glob("*.npz")):
        d = np.load(p)
        key = p.stem
        other = Path("inner") / p.name
        evals = np.load(other) if other.exists() else None
        for ei, epoch in enumerate(d["epochs"]):
            for i in range(2):
                if ("_tds_" in key and i == 1) or ("_agtron_" in key and i == 0):
                    continue
                target = i if d["pred"].shape[-1] > 1 else 0
                vals = d["pred"][:, :, ei, :, target].transpose(1, 0, 2).reshape(3, 30)
                pred = vals.mean(0)
                diffs = abs(vals - y[:, i]).mean(1)
                stats = d["stats"][:, :, ei].mean((0, 1))
                inside = []
                if evals is not None:
                    v = evals["pred"][:, :, ei, :, target].mean(1)
                    for outer in range(6):
                        errs = []
                        for fold, points in zip(evals["folds"], v):
                            if outer in fold:
                                j = fold[0] if outer == fold[1] else fold[1]
                                idx = np.flatnonzero(np.isin(r, fold))
                                errs.extend(abs(points[r[idx] == j] - y[r == j, i]))
                        assert len(errs) == 25
                        inside.append(np.mean(errs))
                yield key, epoch, i, pred, diffs, stats, inside


def summarize():
    targets = ["tds", "agtron"]
    hold = collections.defaultdict(dict)
    with open("neural.csv", "w") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "configuration",
                "epoch",
                "target",
                "mae",
                "seed0",
                "seed1",
                "seed2",
                "train_mse",
                "grad_norm",
                "inner_available",
            ]
        )
        for k, e, i, p, sd, st, ins in items():
            w.writerow([k, e, targets[i], abs(p - y[:, i]).mean(), *sd, *st, bool(ins)])
            if ins:
                hold["grid", i][k, int(e)] = (ins, p)
                if (
                    k.startswith("cnn_1_")
                    and k.endswith("_pos_raw_8_0.01_both_0_0.01")
                    and e == 150
                ):
                    hold["resolution", i][k, int(e)] = (ins, p)
    with open("nested.csv", "w") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "search",
                "target",
                "fold",
                "configuration",
                "epoch",
                "inner_mae",
                "test_mae",
                "p0",
                "p1",
                "p2",
                "p3",
                "p4",
            ]
        )
        for (name, i), pool in hold.items():
            out = np.zeros(30)
            for j in range(6):
                k, e = min(pool, key=lambda z: pool[z][0][j])
                inside, p = pool[k, e]
                out[r == j] = p[r == j]
                w.writerow(
                    [
                        name,
                        targets[i],
                        j,
                        k,
                        e,
                        inside[j],
                        abs(out[r == j] - y[r == j, i]).mean(),
                        *out[r == j],
                    ]
                )
            print(name, targets[i], len(pool), abs(out - y[:, i]).mean())
    for target in targets:
        lines = sorted(
            (float(a["mae"]), a["configuration"], a["epoch"])
            for a in csv.DictReader(open("neural.csv"))
            if a["target"] == target
        )
        print(target, lines[:4])


if __name__ == "__main__":
    summarize()

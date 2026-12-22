from design import *
from common import *
import csv, json, sys
from contextlib import ExitStack


def writer(ctx, name, cols):
    w = csv.writer(ctx.enter_context(open(name + ".csv", "w")))
    w.writerow(("model schedule peak_lr " + cols).split())
    return w


def evaluate(partial=False):
    results = {}
    checks = 0
    with ExitStack() as ctx:
        points = writer(
            ctx,
            "curves",
            "step lr train_mse gradient_norm tds_mae agtron_mae tds_seed0 tds_seed1 tds_seed2 agtron_seed0 agtron_seed1 agtron_seed2",
        )
        summary = writer(
            ctx, "summary", "target best_step best_mae final_mae last50_mean"
        )
        folds = writer(ctx, "folds", "step roast tds_mae agtron_mae")
        for s in schedules:
            for p in sorted(Path(s).glob("*.npz")):
                if p.stat().st_size == 0:
                    continue
                m = (
                    "gru"
                    if p.stem.startswith("gru")
                    else "heads"
                    if "heads" in p.stem
                    else "rich"
                )
                lr = float(p.stem.split("_")[6])
                key = (m, s, lr)
                d = np.load(p)
                ep = d["epochs"]
                a = d["pred"].astype(float)
                stats = d["stats"].astype(float)
                assert (
                    a.shape == (6, 3, 63, 5, 2)
                    and (d["folds"].flatten() == np.arange(6)).all()
                )
                assert np.isfinite(a).all() and np.isfinite(stats).all()
                prev = Path("../curves/outside") / p.name
                if prev.exists() and s == "constant":
                    old = np.load(prev)
                    assert np.allclose(
                        a[:, :, np.isin(ep, old["epochs"])],
                        old["pred"],
                        rtol=1e-5,
                        atol=1e-5,
                    )
                    checks += 1
                err = a - y.reshape(6, 1, 1, 5, 2)
                fe = np.abs(err.mean(1)).mean(2)
                mae = fe.mean(0)
                se = np.abs(err).mean((0, 3))
                avg = stats.mean((0, 1))
                for j, t in enumerate(ep):
                    points.writerow(
                        [
                            *key,
                            t,
                            lr * mult(s, t),
                            *avg[j],
                            *mae[j],
                            *se[:, j].T.flatten(),
                        ]
                    )
                    for i in range(6):
                        folds.writerow([*key, t, "1" + "abcdef"[i], *fe[i, j]])
                for i, target in enumerate(["TDS", "Agtron"]):
                    z = mae[:, i]
                    summary.writerow(
                        [
                            *key,
                            target,
                            ep[z.argmin()],
                            z.min(),
                            z[-1],
                            z[ep > 250].mean(),
                        ]
                    )
                assert key not in results
                results[key] = np.column_stack(
                    [ep, mae, avg[:, 0], [lr * mult(s, t) for t in ep]]
                )
    print(len(results), "configurations;", checks, "prior traces verified")
    if not partial:
        assert set(results) == {
            (m, s, l) for m in models for s in schedules for l in rates
        }
    return results


if __name__ == "__main__":
    a = evaluate("--partial" in sys.argv)
    for m in models:
        for target in [1, 2]:
            b = [(z[-1, target], s, l) for (model, s, l), z in a.items() if m == model]
            early = [
                (z[:, target].min(), s, l, z[z[:, target].argmin(), 0])
                for (model, s, l), z in a.items()
                if m == model
            ]
            if b:
                print(m, target, "final", min(b), "best", min(early))

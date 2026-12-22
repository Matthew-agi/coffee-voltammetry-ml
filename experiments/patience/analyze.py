from controls import *
import csv
from collections import defaultdict

targets = ["TDS", "Agtron"]
nets = ["cnn", "gru", "hybrid"]


def keys(j):
    for k, (_, _, _, _, h) in cfg.items():
        if k.endswith("stable"):
            continue
        if h in ("both", ["tds", "agtron"][j]):
            yield k
    for net in nets:
        yield net + "_wsdfixed"
        for p in [5, 15, 30]:
            yield f"{net}_wsd{p}_{j}"


@lru_cache(None)
def load(k, f):
    with np.load(path(k, f)) as d:
        a = d["pred"].astype(float).mean(0)
        assert np.isfinite(a).all() and tuple(d["fold"]) == f
        return d["epochs"], a, d["lr"], int(d["trigger"]), d["loss"].mean(0)


def trace(k, i, j, b=None):
    f = (i,) if b is None else tuple(sorted([i, b]))
    ep, a, lr, t, loss = load(k, f)
    q = i if b is None else b
    start = 5 * f.index(q)
    z = a[:, start : start + 5, min(j, a.shape[-1] - 1)]
    return ep, abs(z - y[r == q, j]).mean(1), lr, t, loss


def write(file, rows):
    with open(file + ".csv", "w") as fh:
        w = csv.DictWriter(fh, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def summary(partial=False):
    curves = []
    summary = []
    inner = []
    selected = []
    detail = []
    for j, target in enumerate(targets):
        scores = defaultdict(dict)
        for k in keys(j):
            if partial and not all(path(k, f).exists() for f in outer):
                continue
            vals = []
            triggers = []
            before = []
            for i in range(6):
                ep, e, lr, t, loss = trace(k, i, j)
                triggers.append(t)
                vals.append(e)
                if t:
                    before.append(e[ep == t][0])
                for a, v, b, c in zip(ep, e, lr, loss):
                    curves.append(
                        dict(
                            target=target,
                            key=k,
                            outer_roast=i,
                            epoch=a,
                            mae=v,
                            lr=b,
                            trigger=t,
                            train_mse=c,
                        )
                    )
                if partial:
                    continue
                iv = [trace(k, i, j, b)[1] for b in range(6) if b != i]
                final = np.mean([z[-1] for z in iv])
                scores[i][k] = (final, -1)
                if not t:
                    mean = np.mean(iv, axis=0)
                    idx = mean.argmin()
                    scores[i][k + "@early"] = (mean[idx], idx)
                inner.append(
                    dict(
                        target=target,
                        key=k,
                        outer_roast=i,
                        validation_final=final,
                        validation_min=mean[idx] if not t else "",
                        epoch=ep[idx] if not t else "",
                    )
                )
            final = [v[-1] for v in vals]
            d = dict(
                target=target,
                key=k,
                final=np.mean(final),
                avg_epochs=np.mean([trace(k, i, j)[0][-1] for i in range(6)]),
                trigger_mae=np.mean(before) if t else "",
                trigger_mean=np.mean(triggers) if t else "",
                best_epoch="" if t else ep[np.mean(vals, axis=0).argmin()],
                best_mae="" if t else np.mean(vals, axis=0).min(),
            )
            d.update({"roast_" + str(i): v for i, v in enumerate(final)})
            summary.append(d)
        if partial:
            continue
        for group in [
            *[n + "_" + a for n in nets for a in ("patience", "cosine")],
            "cosine_final",
            "cosine_early",
            "wsd",
            "all_final",
            "all_plus_early",
            "cnn",
            "gru",
            "hybrid",
            "single",
            "joint150",
        ]:
            errors = []
            for i in range(6):

                def allow(key):
                    w = "wsd" in key
                    early = "@" in key
                    if group.endswith(("_patience", "_cosine")):
                        net, kind = group.split("_")
                        return (
                            key.startswith(net + "_")
                            and not early
                            and (
                                w and "fixed" not in key
                                if kind == "patience"
                                else not w and cfg[key][-1] == "both"
                            )
                        )
                    if group in nets:
                        return key.startswith(group + "_") and not early
                    if group == "single":
                        return key.endswith(("_tds", "_agtron"))
                    if group == "joint150":
                        return key in ["cnn_150_0", "gru_150_10", "hybrid_150_10"]
                    return dict(
                        cosine_final=not (w or early),
                        cosine_early=early,
                        wsd=w and "fixed" not in key,
                        all_final=not early,
                        all_plus_early=True,
                    )[group]

                key = min(
                    (k for k in scores[i] if allow(k)), key=lambda k: scores[i][k][0]
                )
                score, idx = scores[i][key]
                k = key.split("@")[0]
                ep, e, lr, t, loss = trace(k, i, j)
                errors.append(e[idx])
                detail.append(
                    dict(
                        target=target,
                        group=group,
                        outer_roast=i,
                        choice=key,
                        epoch=ep[idx],
                        trigger=t,
                        inner_mae=score,
                        outer_mae=e[idx],
                    )
                )
            selected.append(
                dict(
                    target=target,
                    group=group,
                    mae=np.mean(errors),
                    **{"roast_" + str(i): v for i, v in enumerate(errors)},
                )
            )
    if not partial:
        for file, rows in [
            ("summary", summary),
            ("curves", curves),
            ("inner", inner),
            ("selected", selected),
            ("choices", detail),
        ]:
            write(file, rows)
    return summary, selected


if __name__ == "__main__":
    rows, sel = summary("--partial" in sys.argv)
    for j, t in enumerate(targets):
        print(t)
        for d in sorted(
            [x for x in rows if x["target"] == t], key=lambda x: x["final"]
        ):
            print(
                "%-18s %.5f %3d" % (d["key"], d["final"], d["avg_epochs"]),
                round(d["trigger_mae"], 5) if d["trigger_mae"] else "",
            )
        for d in sel:
            if d["target"] == t:
                print(d["group"], round(d["mae"], 5))

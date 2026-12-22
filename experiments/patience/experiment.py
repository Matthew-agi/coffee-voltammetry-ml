import os
from nets import *
from functools import lru_cache
import math, json
from concurrent.futures import ProcessPoolExecutor

pairs = list(itertools.combinations(range(6), 2))
outer = [(i,) for i in range(6)]
cfg = {}
for net, lr in [("gru", 0.075), ("cnn", 0.03), ("hybrid", 0.03)]:
    for n in [75, 100, 125, 150, 300]:
        for pct in (
            [0, 2.5, 5, 10, 20] if net == "gru" else [0] if net == "cnn" else [10]
        ):
            cfg[f"{net}_{n}_{pct}"] = (net, lr, n, round(n * pct / 100), "both")
    for head in ["tds", "agtron"]:
        cfg[f"{net}_{150}_" + head] = (net, lr, 150, 0 if net == "cnn" else 15, head)
    cfg[net + "_stable"] = (net, lr, 120, 15, "both")


@lru_cache(None)
def features(net):
    return inputs(2, 55, "rich") if net == "cnn" else inputs(10, 55, "raw")


def path(key, fold):
    return Path("runs") / (key + "_" + "".join(map(str, fold)) + ".npz")


def fit(arg):
    key, fold, trigger = arg
    out = path(key, fold)
    if out.exists():
        return
    base = key.split("_wsd")[0] + "_stable" if trigger else key
    net, lr, n, w, head = cfg[base]
    if trigger:
        n = trigger + 30
    start = time.time()
    X = features(net)
    Y = torch.tensor(y, dtype=torch.float32)
    if head != "both":
        Y = Y[:, [int(head == "agtron")]]
    t = ~np.isin(r, fold)
    z = (X - X[t].mean(0)) / X[t].std(0).clamp_min(0.001)
    if net == "cnn":
        z = torch.cat([z, torch.linspace(0, -1.1, 55).expand(len(z), 1, 55)], 1)
    u = Y[t].mean(0)
    s = Y[t].std(0)
    T = (Y[t] - u) / s
    train = z[t]
    test = z[~t]

    def rate(i):
        if i <= w:
            return lr * i / w
        if trigger and i <= trigger or key.endswith("_stable"):
            return lr
        a = trigger or max(w, 1)
        return lr * 0.5 * (1 + math.cos(math.pi * (i - a) / (n - a)))

    rates = [rate(i) for i in range(1, n + 1)]
    epochs = [1, 2, 3] + list(range(5, n + 1, 5))
    results = []
    losses = []
    for seed in range(3):
        torch.manual_seed(2026 + seed)
        m = Model(z.size(1), net, 8, 1, head)
        opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=0.01)
        pred = []
        log = []
        for i, v in enumerate(rates, 1):
            opt.param_groups[0]["lr"] = v
            opt.zero_grad()
            loss = (m(train) - T).square().mean()
            loss.backward()
            opt.step()
            if i in epochs:
                with torch.no_grad():
                    pred.append((m(test) * s + u).numpy())
                log.append(loss.item())
        results.append(pred)
        losses.append(log)
    assert np.isfinite(results).all() and np.isfinite(losses).all()
    np.savez_compressed(
        out,
        epochs=epochs,
        lr=np.array(rates)[np.array(epochs) - 1],
        pred=results,
        loss=losses,
        trigger=trigger,
        fold=fold,
    )
    print(key, fold, round(time.time() - start, 2), flush=True)


def validation(key, i, j):
    errors = []
    for pair in pairs:
        if i not in pair:
            continue
        other = pair[1 - pair.index(i)]
        with np.load(path(key, pair)) as d:
            pred = (
                d["pred"]
                .astype(float)
                .mean(0)[:, 5 * pair.index(other) : 5 * pair.index(other) + 5]
            )
            errors.append(
                abs(pred[:, :, min(j, pred.shape[-1] - 1)] - y[r == other, j]).mean(1)
            )
            epochs = d["epochs"]
    return epochs, np.mean(errors, 0)


def patience(net, i, j, p):
    ep, e = validation(net + "_stable", i, j)
    best = np.inf
    for t, v in zip(ep, e):
        if t < 15:
            continue
        if v < best:
            best = v
            last = t
        if t - last >= p:
            return int(t)
    return 120


def wsd():
    for net in ["gru", "cnn", "hybrid"]:
        for j in [0, 1]:
            for p in [15, 5, 30]:
                for i in range(6):
                    yield (f"{net}_wsd{p}_{j}", (i,), patience(net, i, j, p))


if __name__ == "__main__":
    Path("runs").mkdir(exist_ok=True)
    with ProcessPoolExecutor(int(os.environ.get("COFFEE_WORKERS", "2"))) as pool:

        def run(tasks):
            list(pool.map(fit, [a for a in tasks if not path(a[0], a[1]).exists()]))

        run([(k, f, 0) for k in cfg if k.endswith("stable") for f in pairs])
        run(list(wsd()))
        run(
            [
                (k, f, 0)
                for k in sorted(cfg, key=lambda k: -cfg[k][2])
                if not k.endswith("stable")
                for f in pairs + outer
            ]
        )

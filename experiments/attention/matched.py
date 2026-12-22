import os
from test import *
from compact import features as compact


def match(arg):
    j, l, f = arg
    x = compact(A[:, :2201])[j].reshape(30, 1 if j else 2, -1)
    t = r != f
    X = torch.tensor(x, dtype=torch.float32)
    X = X - X[t].mean(0)
    X = X / X[t].square().mean().sqrt()
    u = y[t, j].mean()
    s = y[t, j].std(ddof=1)
    T = torch.tensor((y[t, j] - u) / s, dtype=torch.float32)
    pred = []
    for seed in range(3):
        torch.manual_seed(2026 + seed)
        m = Model(X.size(1), "cnn", 8, 1, "tds")
        o = torch.optim.AdamW(m.parameters(), lr=l, weight_decay=0.01)
        for i in range(150):
            o.param_groups[0]["lr"] = l * 0.5 * (1 + math.cos(math.pi * i / 149))
            o.zero_grad()
            loss = (m(X[t]).flatten() - T).square().mean()
            loss.backward()
            o.step()
        with torch.no_grad():
            pred.append(m(X[~t]).flatten().numpy() * s + u)
    return j, l, f, np.mean(abs(np.mean(pred, 0) - y[~t, j]))


if __name__ == "__main__":
    with ProcessPoolExecutor(int(os.environ.get("COFFEE_WORKERS", "2"))) as pool:
        rows = list(
            pool.map(
                match, [(j, l, f) for j in range(2) for l in rates for f in range(6)]
            )
        )
    with open("matched.csv", "w") as h:
        w = csv.writer(h)
        w.writerow(["target", "lr", "fold", "mae"])
        w.writerows(rows)
    for l in rates:
        print(
            l,
            [float(np.mean([x[3] for x in rows if x[:2] == (j, l)])) for j in range(2)],
        )

from full import *
from collections import namedtuple
import json

Spec = namedtuple(
    "Spec",
    "width arch kernel dropout wd noise schedule steps patience lr",
    defaults=[8, "plain2", 5, 0.0, 0.01, 0.0, "cos", 150, 0, 0.03],
)
device = os.environ.get(
    "COFFEE_DEVICE", "mps" if torch.backends.mps.is_available() else "cpu"
)


def tag(a):
    return "_".join(map(str, a))


def file(a, f):
    return Path("screen") / (tag(a) + "_" + "".join(map(str, f)) + ".npz")


class Net(nn.Module):
    def __init__(self, a):
        super().__init__()
        h = a.width
        k = a.kernel
        self.stem = nn.Sequential(
            nn.Conv1d(7, h, k, padding=k // 2),
            nn.SiLU(),
            nn.Conv1d(h, h, 3, padding=1),
            nn.SiLU(),
        )
        self.pool = nn.AdaptiveAvgPool1d(5)
        self.fc = nn.Linear(h * 5, 2)
        self.block = (
            nn.Sequential(
                nn.Conv1d(h, h, 3, padding=1),
                nn.SiLU(),
                nn.Conv1d(h, h, 3, padding=1),
                nn.SiLU(),
            )
            if a.arch != "plain2"
            else None
        )
        self.skip = a.arch == "res4"
        self.drop = nn.Dropout(a.dropout)

    def forward(self, x):
        z = self.stem(x)
        if self.block is not None:
            z = z + self.block(z) if self.skip else self.block(z)
        return self.fc(self.drop(self.pool(z).flatten(1)))


def prep(f):
    t = ~np.isin(r, f)
    x = features("cnn")
    Y = torch.tensor(y, dtype=torch.float32)
    z = (x - x[t].mean(0)) / x[t].std(0).clamp_min(0.001)
    z = torch.cat([z, torch.linspace(0, -1.1, 1101).expand(len(z), 1, 1101)], 1)
    u = Y[t].mean(0)
    s = Y[t].std(0)
    return z[t].to(device), z[~t].to(device), ((Y[t] - u) / s).to(device), u, s


def fit7(a, f, trigger=0):
    out = file(a, f)
    if out.exists():
        return
    X, V, T, u, s = prep(f)
    n = trigger + 30 if trigger else a.steps
    epochs = [1, 2, 3] + list(range(5, n + 1, 5))

    def rate(i):
        if a.schedule != "cos":
            if i <= 15:
                return a.lr * i / 15
            if not trigger or i <= trigger:
                return a.lr
        start = trigger or 1
        return a.lr * 0.5 * (1 + math.cos(math.pi * (i - start) / (n - start)))

    rates = [rate(i) for i in range(1, n + 1)]
    ps = []
    ls = []
    for j in range(3):
        torch.manual_seed(2026 + j)
        m = Net(a).to(device)
        opt = torch.optim.AdamW(m.parameters(), lr=a.lr, weight_decay=a.wd)
        pred = []
        log = []
        for i, v in enumerate(rates, 1):
            opt.param_groups[0]["lr"] = v
            opt.zero_grad(set_to_none=True)
            x = X
            if a.noise:
                x = torch.cat(
                    [X[:, :6] + a.noise * torch.randn_like(X[:, :6]), X[:, 6:]], 1
                )
            loss = (m(x) - T).square().mean()
            loss.backward()
            opt.step()
            if i in epochs:
                m.eval()
                with torch.no_grad():
                    pred.append(m(V))
                    log.append(loss.detach())
                m.train()
        ps.append((torch.stack(pred).cpu() * s + u).numpy())
        ls.append(torch.stack(log).cpu().numpy())
    assert np.isfinite(ps).all() and np.isfinite(ls).all(), a
    np.savez_compressed(
        out,
        epochs=epochs,
        pred=ps,
        loss=ls,
        fold=f,
        trigger=trigger,
        lr=np.array(rates)[np.array(epochs) - 1],
        device=device,
    )


def trace(a, i):
    with np.load(file(a, (i,))) as d:
        return (
            d["epochs"],
            abs(d["pred"].astype(float).mean(0) - y[r == i]).mean(1),
            int(d["trigger"]),
        )


def score(a):
    return np.mean([trace(a, i)[1][-1] for i in range(6)], 0)


def run(stage, options):
    for a in options:
        start = time.time()
        for f in outer:
            fit7(a, f)
        print(
            stage,
            tag(a),
            np.round(score(a), 6),
            round(time.time() - start, 2),
            flush=True,
        )
    winner = min(options, key=lambda a: np.prod(score(a)))
    plan[stage] = [list(a) for a in options]
    Path("plan.json").write_text(json.dumps(plan))
    return winner


plan = {}


def search():
    Path("screen").mkdir(exist_ok=True)
    a = run("width", [Spec(w) for w in [8, 16, 24, 32, 48, 64]])
    a = run("depth", [a._replace(arch=h) for h in ["plain2", "plain4", "res4"]])
    a = run("kernel", [a._replace(kernel=k) for k in [3, 5, 7, 11]])
    a = run(
        "regularization",
        [a]
        + [a._replace(dropout=p) for p in [0.1, 0.25]]
        + [a._replace(wd=p) for p in [0.0, 0.1]]
        + [a._replace(noise=p) for p in [0.01, 0.05]],
    )
    run("duration", [a._replace(steps=n) for n in [75, 100, 125, 150]])
    return a


if __name__ == "__main__":
    search()

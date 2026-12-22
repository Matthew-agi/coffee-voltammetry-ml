import os, sys, torch, numpy as np, time, itertools
from pathlib import Path
from torch import nn
from scipy.signal import savgol_filter
from common import A, y, r, g, bins

os.chdir(Path(__file__).resolve().parent)
torch.set_num_threads(1)
res = [22, 55, 110, 220, 550, 1101]


class Model(nn.Module):
    def __init__(self, c, mode, h, d, head):
        super().__init__()
        self.mode = mode
        if mode == "gru":
            self.enc = nn.GRU(c, h, batch_first=True)
        else:
            self.enc = nn.Sequential(
                nn.Conv1d(
                    2 if mode == "hybrid" else c, h, 5, padding=2 * d, dilation=d
                ),
                nn.SiLU(),
                nn.Conv1d(h, h, 3, padding=d, dilation=d),
                nn.SiLU(),
            )
            if mode == "hybrid":
                self.seq = nn.GRU(h * 5, h, batch_first=True)
        self.pool = nn.AdaptiveAvgPool1d(5)
        n = h if mode == "hybrid" else h * 5
        self.head = (
            nn.ModuleList(
                [
                    nn.Sequential(nn.Linear(n, 8), nn.SiLU(), nn.Linear(8, 1))
                    for _ in range(2)
                ]
            )
            if head == "heads"
            else nn.Linear(n, 2 if head == "both" else 1)
        )

    def forward(self, x):
        if self.mode == "hybrid":
            z = self.pool(self.enc(x.reshape(-1, 2, x.size(-1)))).reshape(len(x), 5, -1)
            a = self.seq(z)[0][:, -1]
        else:
            z = (
                self.enc(x.transpose(1, 2))[0].transpose(1, 2)
                if self.mode == "gru"
                else self.enc(x)
            )
            a = self.pool(z).flatten(1)
        return (
            torch.cat([m(a) for m in self.head], 1)
            if isinstance(self.head, nn.ModuleList)
            else self.head(a)
        )


def inputs(c, n, feat):
    L = [A[:, i * 1100 : i * 1100 + 1101] for i in range(c)]

    def proc(M, j):
        return np.stack(
            [
                bins(a if j == 0 else savgol_filter(a, 51, 3, deriv=j, axis=1), n)[
                    :, :: 1 if i % 2 == 0 else -1
                ]
                for i, a in enumerate(M)
            ],
            1,
        )

    raw = proc(L, 0)
    if feat == "grad":
        raw = proc(L, 1)
    if feat == "rich":
        raw = np.concatenate([raw, proc(L, 1), proc(L, 2)], 1)
    return torch.tensor(raw, dtype=torch.float32)


def job(
    mode="cnn",
    c=1,
    n=55,
    norm="pos",
    feat="raw",
    h=8,
    lr=0.01,
    head="both",
    physical=False,
    stage="outside",
    wd=0.01,
):
    name = "_".join(map(str, (mode, c, n, norm, feat, h, lr, head, int(physical), wd)))
    dest = Path(stage)
    dest.mkdir(exist_ok=True)
    path = dest / (name + ".npz")
    if path.exists():
        return
    X = inputs(c, n, feat)
    Y = torch.tensor(y, dtype=torch.float32)
    if head in ["tds", "agtron"]:
        Y = Y[:, [int(head == "agtron")]]
    group = g if stage == "dilution" else r
    pairs = (
        list(itertools.combinations(range(6), 2))
        if stage == "inner"
        else [(i,) for i in np.unique(group)]
    )
    results = []
    diagnostics = []
    begin = time.time()
    epochs = (
        [10, 25, 50, 100, 150]
        if mode == "gru" or n > 220
        else [10, 25, 50, 100, 150, 300]
    )
    for fold in pairs:
        t = ~np.isin(group, fold)
        if norm == "pos":
            Z = (X - X[t].mean(0)) / X[t].std(0).clamp_min(0.001)
        if norm in ["channel", "global", "center", "dual", "sample"]:
            axes = {"sample": (2,), "global": (0, 1, 2)}.get(norm, (0, 2))
            ref = X if norm == "sample" else X[t]
            mu = (
                ref.mean(axes, keepdim=True)
                if norm != "center"
                else ref.mean(0, keepdim=True)
            )
            Z = (X - mu) / ref.std(axes, keepdim=True).clamp_min(1e-8)
            if norm == "dual":
                Z = torch.cat(
                    [
                        Z,
                        (X - X.mean(2, keepdim=True))
                        / X.std(2, keepdim=True).clamp_min(1e-8),
                    ],
                    1,
                )
        if norm == "fixed":
            Z = X / 50
        if feat == "rich":
            Z = torch.cat([Z, torch.linspace(0, -1.1, n).expand(len(X), 1, n)], 1)
        u = Y[t].mean(0)
        s = Y[t].std(0)
        T = (Y[t] - u) / s
        train = Z[t]
        test = Z[~t]
        seeds = []
        log = []
        for seed in range(3):
            torch.manual_seed(2026 + seed)
            m = Model(
                Z.size(1), mode, h, max(1, round(n / 55)) if physical else 1, head
            )
            opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=wd)
            pred = []
            stats = []
            for step in range(1, max(epochs) + 1):
                opt.zero_grad()
                loss = (m(train) - T).square().mean()
                loss.backward()
                opt.step()
                if step in epochs:
                    with torch.no_grad():
                        pred.append((m(test) * s + u).numpy())
                        stats.append(
                            [
                                loss.item(),
                                sum(
                                    v.grad.square().sum().item() for v in m.parameters()
                                )
                                ** 0.5,
                            ]
                        )
            seeds.append(pred)
            log.append(stats)
        results.append(seeds)
        diagnostics.append(log)
    assert np.isfinite(results).all()
    np.savez_compressed(
        path, folds=pairs, epochs=epochs, pred=results, stats=diagnostics
    )
    print(name, stage, round(time.time() - begin, 2), flush=True)


if __name__ == "__main__":
    for item in sys.argv[1:]:
        mode, c, n = item.split(":")
        job(mode, int(c), int(n))

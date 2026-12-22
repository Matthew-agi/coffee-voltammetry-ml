from common import *
import torch, csv, sys, time
from torch import nn

torch.set_num_threads(1)
kind = sys.argv[1]
start = time.time()


class Net(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.encoder = (
            nn.Sequential(
                nn.Conv1d(c, 8, 5, padding=2),
                nn.SiLU(),
                nn.Conv1d(8, 8, 3, padding=1),
                nn.SiLU(),
            )
            if kind == "CNN"
            else nn.GRU(c, 8, batch_first=True)
        )
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool1d(5), nn.Flatten(), nn.Linear(40, 2)
        )

    def forward(self, x):
        h = (
            self.encoder(x)
            if kind == "CNN"
            else self.encoder(x.transpose(1, 2))[0].transpose(1, 2)
        )
        return self.head(h)


parts = [
    bins(A[:, i * 1100 : i * 1100 + 1101], 55)[:, :: (-1 if i % 2 else 1)]
    for i in range(10)
]
with open(kind + ".csv", "w") as file:
    w = csv.writer(file)
    w.writerow(["split", "legs", "seed", "index", "tds", "agtron"])
    for c in (1, 2, 10):
        X = torch.tensor(np.stack(parts[:c], axis=1), dtype=torch.float32)
        Y = torch.tensor(y, dtype=torch.float32)
        for label, group in splits.items():
            pred = np.zeros((3, 30, 2))
            for fold in np.unique(group):
                t = group != fold
                Z = (X - X[t].mean(0)) / X[t].std(0).clamp_min(0.001)
                u = Y[t].mean(0)
                s = Y[t].std(0)
                T = (Y[t] - u) / s
                for seed in range(3):
                    torch.manual_seed(2026 + seed)
                    m = Net(c)
                    opt = torch.optim.AdamW(m.parameters(), lr=0.01, weight_decay=0.01)
                    train = Z[t]
                    for epoch in range(150):
                        opt.zero_grad()
                        loss = (m(train) - T).square().mean()
                        loss.backward()
                        opt.step()
                    with torch.no_grad():
                        pred[seed, ~t] = m(Z[~t]) * s + u
            for seed, p in enumerate(pred):
                for i, row in enumerate(p):
                    w.writerow([label, c, seed, i, *row])
            print(
                kind,
                c,
                label,
                sum(v.numel() for v in m.parameters()),
                abs(pred.mean(0) - y).mean(0),
                abs(pred - y).mean(1),
                time.time() - start,
                flush=True,
            )
            file.flush()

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

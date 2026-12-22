import os
from full import *
from classic import candidates
import csv


class Tiny(nn.Module):
    def __init__(self, patch, flat):
        super().__init__()
        self.proj = nn.Linear(7 * (21 if patch else 1), 16)
        self.enc = nn.TransformerEncoderLayer(
            16, 2, 32, dropout=0.0, activation="gelu", batch_first=True, norm_first=True
        )
        self.head = nn.Linear(16 * (55 if flat else 5), 2)
        self.patch = patch
        self.flat = flat

    def forward(self, x):
        z = (
            x.unfold(-1, 21, 20).transpose(1, 2).flatten(2)
            if self.patch
            else x.transpose(1, 2)
        )
        h = self.enc(self.proj(z)).transpose(1, 2)
        if not self.flat:
            h = nn.functional.adaptive_avg_pool1d(h, 5)
        return self.head(h.flatten(1))


def run(arg):
    kind, lr, f = arg
    out = Path("runs") / f"{kind}_{lr}_{f}.npz"
    if out.exists():
        return
    st = time.time()
    x = features("cnn") if "full" in kind else inputs(2, 55, "rich")
    t = r != f
    x = (x - x[t].mean(0)) / x[t].std(0).clamp_min(0.001)
    x = torch.cat([x, torch.linspace(0, -1.1, x.size(-1)).expand(len(x), 1, -1)], 1)
    X, V = x[t], x[~t]
    Y = torch.tensor(y, dtype=torch.float32)
    u = Y[t].mean(0)
    s = Y[t].std(0)
    T = (Y[t] - u) / s
    res = []
    losses = []
    for seed in range(3):
        torch.manual_seed(2026 + seed)
        if kind.startswith("linear"):
            m = nn.Sequential(nn.Flatten(), nn.Linear(55 * 7, 2))
        elif kind.startswith("cnn"):
            m = Deep("plain2", 1)
            if "flat" in kind:
                m.stem.pool = nn.Identity()
                m.stem.head = nn.Linear(55 * 8, 2)
        else:
            m = Tiny("full" in kind, "flat" in kind)
        opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=0.01)
        log = []
        pred = []
        for i in range(150):
            opt.param_groups[0]["lr"] = lr * 0.5 * (1 + math.cos(math.pi * i / 149))
            opt.zero_grad()
            loss = (m(X) - T).square().mean()
            loss.backward()
            opt.step()
            if (i + 1) % 5 == 0:
                with torch.no_grad():
                    pred.append((m(V) * s + u).numpy())
                    log.append(loss.item())
        res.append(pred)
        losses.append(log)
    assert np.isfinite(res).all()
    np.savez_compressed(
        out, pred=res, loss=losses, params=sum(p.numel() for p in m.parameters())
    )
    print(kind, lr, f, round(time.time() - st, 2), flush=True)


kinds = [
    "tf_full",
    "tf_bins",
    "cnn_bins",
    "cnn_flat",
    "linear",
    "tf_full_flat",
    "tf_bins_flat",
]
rates = [0.003, 0.01, 0.001, 0.03]
if __name__ == "__main__":
    Path("runs").mkdir(exist_ok=True)
    with ProcessPoolExecutor(int(os.environ.get("COFFEE_WORKERS", "2"))) as pool:
        list(pool.map(run, [(k, l, i) for l in rates for k in kinds for i in range(6)]))

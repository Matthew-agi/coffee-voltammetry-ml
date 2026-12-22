from pathlib import Path
import numpy as np, csv, os
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parent
os.chdir(root)
y = np.load("raw.npz")["y"][:, :2]
fig, axes = plt.subplots(2, 2, figsize=(11.6, 7.2))
fig.subplots_adjust(
    left=0.08, right=0.97, top=0.755, bottom=0.11, hspace=0.55, wspace=0.19
)
ink = "#152e44"
fig.text(
    0.045,
    0.935,
    "When did predictions stop improving?",
    color=ink,
    fontsize=20,
    weight="bold",
)
fig.text(
    0.045,
    0.883,
    "Held-out roast error  ·  Lower is better  ·  Six folds, three seeds averaged before scoring",
    fontsize=11,
    color=ink,
)
rates = [0.003, 0.01, 0.03]
cols = ["#5273af", "#00806c", "#c34d1d"]
for j, (lr, col) in enumerate(zip(rates, cols)):
    fig.text(
        0.24 + j * 0.165, 0.831, "●  " + str(lr), color=col, weight="bold", fontsize=11
    )
fig.text(0.045, 0.831, "AdamW learning rate", color=ink, fontsize=11)
with open("curves.csv", "w") as f:
    w = csv.writer(f)
    w.writerow(["network", "lr", "epoch", "tds_mae", "color_mae", "train_mse"])
    for panel, (ax, k, i, title) in enumerate(
        zip(
            axes.flat,
            ["rich", "heads", "gru", "gru"],
            [0, 1, 0, 1],
            [
                "CNN with derivatives  ·  TDS (percentage points)",
                "CNN with separate heads  ·  Roast (Agtron)",
                "Five-cycle GRU  ·  TDS (percentage points)",
                "Five-cycle GRU  ·  Roast (Agtron)",
            ],
        )
    ):
        pts = []
        for lr, col in zip(rates, cols):
            p = (
                next(Path("outside").glob("*" + k + "*" + str(lr) + "_both*"))
                if k != "heads"
                else next(Path("outside").glob("*8_" + str(lr) + "_heads*"))
            )
            a = np.load(p)
            epochs = a["epochs"]
            old = Path("..") / p
            if old.exists():
                b = np.load(old)
                assert np.allclose(
                    a["pred"][:, :, np.isin(epochs, b["epochs"])], b["pred"]
                )
            e = abs(
                a["pred"].mean(1).transpose(1, 0, 2, 3).reshape(-1, 30, 2) - y
            ).mean(1)
            loss = a["stats"][:, :, :, 0].mean((0, 1))
            if panel != 3:
                for t, errs, l in zip(epochs, e, loss):
                    w.writerow([k, lr, t, *errs, l])
            z = e[:, i]
            j = z.argmin()
            print(
                panel,
                lr,
                epochs[j],
                round(z[j], 5),
                z[[4, 6, -1]].round(5),
                loss[[4, 6, -1]].round(6),
            )
            pts.append((z[j], epochs[j], col))
            ax.plot(epochs, z, "o-", lw=2, ms=4, color=col)
        low, t, color = min(pts)
        ax.scatter(
            [t],
            [low],
            s=95,
            facecolor="white",
            edgecolor=color,
            linewidth=2.4,
            zorder=5,
        )
        ax.spines[:].set_visible(False)
        ax.grid(axis="y", color="#dfe5ec")
        ax.set_axisbelow(True)
        ax.tick_params(length=0, labelcolor=ink, pad=5)
        ax.set_xticks([10, 50, 100, 150, 200, 250, 300])
        ax.margins(y=0.13)
        ax.set_title(title, loc="left", fontsize=11, weight="bold", color=ink, pad=10)
fig.text(
    0.045,
    0.023,
    "Epochs (one full-batch update each)   ·   Open circles mark the lowest recorded errors. Lines connect checkpoints.",
    color=ink,
)
fig.savefig("curves.png", dpi=135)

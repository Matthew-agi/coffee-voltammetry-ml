from scores import *
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def err(l, i, b=None):
    f = sorted([i, b]) if b != None else [i]
    q = i if b == None else b
    p = f"inner/{l}_{f[0]}{f[1]}.npz" if len(f) == 2 else f"runs/tf_full_{l}_{i}.npz"
    start = f.index(q) * 5
    z = np.load(p)["pred"].astype(float).mean(0)[:, start : start + 5]
    return abs(z - y[r == q]).mean(1)


rows = []
for i in range(6):
    v = np.array(
        [np.mean([err(l, i, b)[-1] for b in range(6) if i != b], 0) for l in rates]
    )
    for j in range(2):
        l = rates[v[:, j].argmin()]
        rows.append([i, j, l, err(l, i)[-1, j], err(0.003, i)[-1, j]])
print(rows)
print(np.mean(np.array(rows).reshape(6, 2, 5)[:, :, 3:], 0))
with open("nested.csv", "w") as h:
    w = csv.writer(h)
    w.writerow(["fold", "target", "selected_lr", "mae", "fixed_003_mae"])
    w.writerows(rows)
fig, axs = plt.subplots(1, 2, figsize=(11, 4.6))
fig.subplots_adjust(left=0.075, right=0.98, top=0.67, bottom=0.15, wspace=0.19)
fig.text(
    0.035,
    0.91,
    "Full-resolution transformer on unseen roasts",
    weight="bold",
    fontsize=18,
)
fig.text(
    0.035,
    0.835,
    "Six held-out roasts   /   Three seeds   /   Epochs 20–150   /   Lower is better",
    fontsize=11,
)
for j, ax in enumerate(axs):
    for l, c in zip(sorted(rates), ["#8c729d", "#007269", "#c45a2b", "#4a76ae"]):
        z = np.mean([err(l, i) for i in range(6)], 0)
        ax.plot(range(20, 151, 5), z[3:, j], color=c, label=str(l), lw=2)
    ax.axhline([0.02473, 2.8819][j], ls="--", c="#273849", label="Full-resolution PLS")
    ax.spines[["right", "top"]].set_visible(False)
    ax.set_title(
        ["TDS MAE (percentage points)", "Roast MAE (Agtron)"][j],
        loc="left",
        weight="bold",
        fontsize=11,
    )
    ax.grid(axis="y", alpha=0.27)
    ax.set_xlabel("Epoch")
fig.legend(
    *axs[0].get_legend_handles_labels(),
    ncol=5,
    loc="lower left",
    bbox_to_anchor=(0.025, 0.717),
    frameon=False,
    fontsize=9,
)
fig.savefig("comparison.png", dpi=155)

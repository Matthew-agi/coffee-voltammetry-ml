from results import *
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

labels = [
    "2 layers",
    "4 layers",
    "4 residual",
    "6 layers",
    "6 residual",
    "8 layers",
    "8 residual",
    "2 wide",
]
plt.rcParams.update(
    {
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.edgecolor": "#cad5db",
        "text.color": "#18334a",
        "ytick.color": "#40566b",
        "xtick.color": "#40566b",
        "font.size": 10,
    }
)
for lr in rates:
    fig, axs = plt.subplots(2, 2, figsize=(11, 7.8))
    fig.subplots_adjust(
        left=0.09, right=0.98, bottom=0.08, top=0.80, wspace=0.18, hspace=0.4
    )
    fig.text(
        0.04,
        0.935,
        "Does a deeper CNN generalize to unseen roasts?",
        fontsize=20,
        weight="bold",
    )
    fig.text(
        0.04,
        0.892,
        f"Peak learning rate {lr}    /    Cosine decay over 150 epochs    /    Mean absolute error across six held-out roasts",
        fontsize=11,
    )
    for i in [0, 1]:
        for j in [0, 1]:
            ax = axs[i, j]
            for n, l, c in zip(
                [0, 1 + i, 3 + i, 5 + i, 7],
                [
                    "2 layers",
                    "4 layers",
                    "6 layers",
                    "8 layers",
                    "2 layers, 18 filters",
                ],
                ["#35445b", "#008679", "#c05224", "#8451b3", "#399de0"],
            ):
                k = names[n] + "_" + str(lr)
                z = np.mean([errors(k, f) for f in range(6)], 0)[:, j]
                ep = load(k, (0,))[2]
                mask = ep >= 25
                ax.plot(
                    ep[mask],
                    z[mask],
                    label=l,
                    color=c,
                    lw=2,
                    ls="--" if n == 7 else "-",
                )
            ax.set_title(
                ("Residual blocks" if i else "Plain layers")
                + ("   /   TDS percentage points" if not j else "   /   Agtron"),
                loc="left",
                fontsize=12,
                weight="bold",
            )
            ax.grid(axis="y", alpha=0.25)
            ax.set_xticks(range(25, 151, 25))
            ax.set_xlabel("Epoch")
    fig.legend(
        *axs[0, 0].get_legend_handles_labels(),
        loc="upper left",
        bbox_to_anchor=(0.03, 0.886),
        ncol=5,
        frameon=False,
    )
    fig.savefig("depth-" + str(lr) + ".png", dpi=165)

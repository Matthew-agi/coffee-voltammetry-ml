from evaluate import *
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

a = evaluate()
data = {"epochs": next(iter(a.values()))[:, 0].astype(int).tolist()}
for m in models:
    data[m] = [[a[m, s, l][:, 1:].T.tolist() for l in rates] for s in schedules]
Path("explorer.html").write_text(
    Path("template.html")
    .read_text()
    .replace("DATA_HERE", json.dumps(data, separators=(",", ":"), allow_nan=False))
)
colors = ["#586273", "#007567", "#13a999", "#ac3c16", "#eb9222"]
labels = ["Constant", "Linear", "Linear + warmup", "Cosine", "Cosine + warmup"]
plt.rcParams.update(
    {
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#bdc9d2",
        "text.color": "#152d40",
        "ytick.color": "#415468",
        "xtick.color": "#415468",
        "font.size": 10,
    }
)
nets = {
    "rich": "CNN with derivatives",
    "heads": "Separate-head CNN",
    "gru": "Five-cycle GRU",
}
for mode in ["fixed", "optimal", "heat"]:
    heat = mode == "heat"
    fig, axs = plt.subplots(3, 2, figsize=(12, 9))
    fig.subplots_adjust(
        top=0.855 if heat else 0.815,
        bottom=0.075,
        left=0.14 if heat else 0.08,
        right=0.98,
        hspace=0.5,
        wspace=0.39 if heat else 0.17,
    )
    fig.text(
        0.035,
        0.951,
        "Final error across all eight peak learning rates"
        if heat
        else "Held-out error by training schedule"
        if mode == "optimal"
        else "Held-out error at a peak learning rate of 0.03",
        fontsize=20,
        weight="bold",
    )
    fig.text(
        0.035,
        0.912,
        "Epoch 300   /   Darker cells indicate lower error within each panel. The outline marks the minimum."
        if heat
        else "Epochs 25–300   /   Lower is better. Circles mark the lowest error shown for each schedule.",
        fontsize=11,
    )
    for i, (m, name) in enumerate(nets.items()):
        for j in [1, 2]:
            ax = axs[i, j - 1]
            ax.set_title(
                name
                + "   /   "
                + ("TDS (percentage points)" if j == 1 else "Roast color (Agtron)"),
                loc="left",
                weight="bold",
                fontsize=10,
            )
            b = np.array([[a[m, s, l][-1, j] for l in rates] for s in schedules])
            if heat:
                c = np.log(b / b.min()) / np.log(b.max() / b.min())
                ax.imshow(1 - 0.87 * c, cmap="Blues", vmin=0, vmax=1, aspect="auto")
                ax.set_xticks(range(8), rates, fontsize=9)
                ax.set_yticks(range(5), labels, fontsize=9)
                for (u, v), x in np.ndenumerate(b):
                    ax.text(
                        v,
                        u,
                        format(x, ".4f" if j == 1 else ".2f").lstrip("0"),
                        ha="center",
                        va="center",
                        color="white" if c[u, v] < 0.49 else "#122338",
                        fontsize=9,
                    )
                    if x == b.min():
                        ax.add_patch(
                            plt.Rectangle(
                                (v - 0.47, u - 0.47),
                                0.94,
                                0.94,
                                fill=False,
                                color="#ffb537",
                                lw=2,
                            )
                        )
            else:
                peak = rates[b.argmin() % 8] if mode == "optimal" else 0.03
                if mode == "optimal":
                    ax.set_title("LR " + str(peak), loc="right", fontsize=10)
                for k, s in enumerate(schedules):
                    z = a[m, s, peak]
                    z = z[z[:, 0] >= 25]
                    x, y0 = z[:, 0], z[:, j]
                    t = y0.argmin()
                    ax.plot(
                        x,
                        y0,
                        "--" if k in (2, 4) else "-",
                        color=colors[k],
                        lw=1.8,
                        label=labels[k],
                    )
                    ax.plot(x[t], y0[t], "o", mfc="white", mec=colors[k], ms=5, mew=1.6)
                ax.grid(axis="y", alpha=0.25)
                ax.set_xlim(21, 304)
                ax.set_xticks([25, 50, 100, 150, 200, 250, 300])
            if i == 2:
                ax.set_xlabel("Peak learning rate" if heat else "Epoch")
    if not heat:
        fig.legend(
            *axs[0, 0].get_legend_handles_labels(),
            ncol=5,
            frameon=False,
            loc="upper left",
            bbox_to_anchor=(0.026, 0.903),
            fontsize=9,
            columnspacing=1,
        )
    fig.savefig(
        "rates.png"
        if heat
        else "optimal.png"
        if mode == "optimal"
        else "evaluation.png",
        dpi=160,
    )

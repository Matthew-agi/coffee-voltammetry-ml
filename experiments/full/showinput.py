from common import *
import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt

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


def draw():
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.6))
    fig.subplots_adjust(left=0.08, right=0.98, bottom=0.17, top=0.73, wspace=0.25)
    fig.text(
        0.04, 0.9, "What the CNN sees at full resolution", fontsize=19, weight="bold"
    )
    fig.text(
        0.04,
        0.82,
        "First outbound leg of roast 1a at 1.56% TDS. Each old bin averaged 20 or 21 current readings.",
        fontsize=11,
    )
    x = np.arange(1101)
    z = A[0, :1101]
    pos = np.array([u.mean() for u in np.array_split(x, 55)])
    old = bins(z[None, :], 55)[0]
    for j, ax in enumerate(axs):
        ax.plot(
            -x,
            z,
            color="#0c7273",
            lw=1.8,
            marker="." if j else None,
            ms=3,
            label="1,101 readings",
        )
        ax.plot(
            -pos,
            old,
            "o",
            mfc="white",
            ms=6,
            mec="#cc541c",
            mew=1.7,
            label="55 bin means",
        )
        ax.grid(axis="y", alpha=0.2)
        if j:
            ax.set_xlim(-550, -670)
            ax.set_ylim(-58, -10)
        else:
            ax.set_xlim(0, -1100)
            ax.axvspan(-550, -670, color="#77869d", alpha=0.15)
            ax.legend(frameon=False, loc="lower left")
        ax.set_xlabel("Nominal potential (mV)")
        ax.set_ylabel("Current (µA)")
        ax.set_title(
            ["Entire outbound sweep", "Detail of the shaded region"][j],
            loc="left",
            weight="bold",
        )
    fig.savefig("input.png", dpi=165)


if __name__ == "__main__":
    draw()

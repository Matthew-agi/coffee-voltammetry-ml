from analyze import *
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

colors = ["#577288", "#028070", "#cc541c", "#7949ad", "#2070c6"]
plt.rcParams.update(
    {
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.edgecolor": "#bac9ca",
        "text.color": "#122f49",
        "xtick.color": "#476176",
        "ytick.color": "#476176",
        "font.size": 10,
    }
)


def plot(ax, x, z, label, c, style="-"):
    ax.plot(x, z, style, label=label, color=c, lw=2)
    ax.grid(axis="y", alpha=0.23)
    ax.yaxis.set_major_locator(MaxNLocator(5))


def setup(title, sub):
    fig, axs = plt.subplots(2, 2, figsize=(12, 8))
    fig.subplots_adjust(
        top=0.81, bottom=0.09, left=0.085, right=0.97, wspace=0.2, hspace=0.48
    )
    fig.text(0.04, 0.935, title, fontsize=20, weight="bold")
    fig.text(0.04, 0.89, sub, fontsize=11)
    return fig, axs


def wsdplot():
    fig, axs = setup(
        "When did validation trigger decay?",
        "One line per held-out roast. Each run used 15 warmup epochs, 15 epochs of patience and a 30-epoch cosine cooldown.",
    )
    for j, net in enumerate(["cnn", "gru"]):
        k = net + "_wsd15_" + str(j)
        ax, bx = axs[:, j]
        ax.set_title(
            ["CNN   /   Learning rate", "GRU   /   Learning rate"][j],
            loc="left",
            weight="bold",
        )
        bx.set_title(
            ["TDS error   /   Percentage points", "Roast error   /   Agtron"][j],
            loc="left",
            weight="bold",
        )
        for i in range(6):
            ep, e, lr, t, loss = trace(k, i, j)
            c = (colors + ["#b23468"])[i]
            for panel, v in [(ax, lr), (bx, e)]:
                keep = ep >= (1 if panel == ax else 25)
                plot(panel, ep[keep], v[keep], f"1{'abcdef'[i]}", c)
                panel.scatter(t, v[ep == t], s=35, color=c, edgecolors="w", zorder=5)
                panel.set_xlim(0 if panel == ax else 24, 152)
                panel.set_xlabel("Epoch")
        ax.legend(ncol=6, fontsize=8, loc="upper right", columnspacing=1, frameon=False)
        ax.set_ylim(-0.001, max(lr) * 1.25)
    fig.text(
        0.05,
        0.016,
        "Dots mark the final plateau update. Only inner validation controlled the trigger. The lower panels show held-out errors from epoch 25.",
        fontsize=10,
    )
    fig.savefig("triggers.png", dpi=165)


def duration():
    fig, axs = setup(
        "How much training helped?",
        "Mean absolute error across six held-out roasts. Curves start at epoch 25. Dots mark final checkpoints.",
    )
    for j, net in enumerate(["cnn", "gru"]):
        for i, ax in enumerate(axs[:, j]):
            ax.set_title(
                (
                    "CNN  /  TDS in percentage points"
                    if not j
                    else "GRU  /  Roast in Agtron"
                )
                + ("" if not i else "   ·   150 epochs"),
                loc="left",
                weight="bold",
                fontsize=11,
            )
            if not i:
                lines = [
                    (f"{net}_{n}_{10 * j}", str(n)) for n in (75, 100, 125, 150, 300)
                ]
            elif not j:
                lines = [
                    ("cnn_150_0", "Joint CNN"),
                    ("cnn_150_tds", "TDS only"),
                    ("hybrid_150_10", "Hybrid"),
                ]
            else:
                lines = [
                    ("gru_150_10", "Joint GRU"),
                    ("gru_150_agtron", "Roast only"),
                    ("hybrid_150_10", "Hybrid"),
                ]
            for q, (k, label) in enumerate(lines):
                ep = trace(k, 0, j)[0]
                z = np.mean([trace(k, b, j)[1] for b in range(6)], 0)
                plot(ax, ep[ep >= 25], z[ep >= 25], label, colors[q])
                ax.scatter(
                    ep[-1], z[-1], color=colors[q], s=30, edgecolors="white", zorder=5
                )
            ax.legend(
                loc="upper right", ncol=3, fontsize=9, frameon=False, columnspacing=1
            )
            ax.margins(y=0.18)
            ax.set_xlabel("Epoch")
    fig.savefig("duration.png", dpi=165)


def warmplot():
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.5))
    fig.subplots_adjust(top=0.74, bottom=0.14, left=0.09, right=0.98, wspace=0.25)
    fig.text(0.04, 0.9, "GRU warmup and training duration", fontsize=19, weight="bold")
    fig.text(
        0.04,
        0.82,
        "Final held-out error at a peak learning rate of 0.075. Darker cells indicate lower error within each panel.",
    )
    for j, ax in enumerate(axs):
        ns = [75, 100, 125, 150, 300]
        ws = [0, 2.5, 5, 10, 20]
        b = np.array(
            [
                [
                    np.mean([trace(f"gru_{n}_{w}", i, j)[1][-1] for i in range(6)])
                    for n in ns
                ]
                for w in ws
            ]
        )
        ax.imshow(b, cmap="Blues_r", aspect="auto")
        for (u, v), x in np.ndenumerate(b):
            ax.text(
                v,
                u,
                format(x, ".4f" if not j else ".3f"),
                ha="center",
                va="center",
                color="white" if x < (b.max() + b.min()) / 2 else "#102d47",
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
        ax.set_xticks(range(5), ns)
        ax.set_yticks(range(5), [str(w) + "%" for w in ws])
        ax.set_xlabel("Epochs")
        ax.set_title(
            ["TDS  /  Percentage points", "Roast  /  Agtron"][j],
            loc="left",
            weight="bold",
        )
    fig.savefig("warmup.png", dpi=165)


if __name__ == "__main__":
    wsdplot()
    if "--partial" not in sys.argv:
        duration()
        warmplot()

from showinput import *
from collections import defaultdict
import json, csv
from pathlib import Path


def read(f):
    with open(f + ".csv") as h:
        return list(csv.DictReader(h))


def curves():
    data = {}
    for fn in ["baseline/curves", "curves", "section7_curves"]:
        g = defaultdict(lambda: defaultdict(list))
        for x in read(fn):
            k = (
                x["config"]
                if fn != "baseline/curves"
                else "_".join([x["model"], "0", x["lr"]])
            )
            key = k + "@" + x["fold"] if "_wsd_" in k else k
            g[key][int(x["epoch"])].append(
                [float(x[j]) for j in ["tds", "agtron", "train_mse"]]
            )
        for k, d in g.items():
            assert all(
                len(a) == (1 if fn == "baseline/curves" or "@" in k else 6)
                for a in d.values()
            )
            data[k] = [
                [i] + np.mean(a, axis=0).round(8).tolist() for i, a in sorted(d.items())
            ]
    return data


def names(x):
    s = x["stage"]
    return dict(
        width=x["width"] + " filters",
        depth=x["arch"],
        kernel="Kernel " + x["kernel"],
        regularization="Dropout " + x["dropout"]
        if float(x["dropout"])
        else "Noise " + x["noise"]
        if float(x["noise"])
        else "Weight decay " + x["wd"]
        if x["wd"] != "0.01"
        else "Baseline",
        duration=x["steps"] + " epochs",
        wsd="Patience " + x["patience"] if int(x["patience"]) else "Fixed at 60",
    )[s]


def make():
    data = curves()
    menu = defaultdict(list)
    for x in read("section7"):
        menu[x["stage"]].append([x["config"], names(x)])
    Path("explorer.html").write_text(
        Path("template.html")
        .read_text()
        .replace("JSON_DATA", json.dumps(data, separators=(",", ":")))
        .replace("JSON_MENU", json.dumps(menu))
    )
    fig, axs = plt.subplots(2, 2, figsize=(11.2, 7.4))
    fig.subplots_adjust(
        left=0.08, bottom=0.085, right=0.975, top=0.79, hspace=0.43, wspace=0.19
    )
    fig.text(
        0.035,
        0.925,
        "How resolution changes prediction error",
        fontsize=19,
        weight="bold",
    )
    fig.text(
        0.035,
        0.875,
        "First cycle  /  Peak learning rate 0.03  /  Six held-out roasts  /  Lower is better",
        fontsize=11,
    )
    for i, (n, label) in enumerate(
        [("plain2", "2 layers, 8 filters"), ("res8", "8 layers, residual")]
    ):
        for j, target in enumerate(["TDS (percentage points)", "Roast color (Agtron)"]):
            ax = axs[i, j]
            for d, c, l in zip(
                [0, 1, 20],
                ["#556582", "#c15124", "#007a6d"],
                ["55 bins", "Full, adjacent readings", "Full, 20-step filter spacing"],
            ):
                z = np.array(data[f"{n}_{d}_0.03"])
                z = z[z[:, 0] >= 25]
                ax.plot(z[:, 0], z[:, j + 1], lw=2, label=l, color=c)
                ax.plot(150, z[-1, j + 1], "o", ms=5, mec="white", color=c)
            ax.set_xticks(range(25, 151, 25))
            ax.set_xlabel("Epoch")
            ax.grid(axis="y", alpha=0.25)
            ax.set_title(
                label + "   /   " + target, loc="left", weight="bold", fontsize=11
            )
    fig.legend(
        *axs[0, 0].get_legend_handles_labels(),
        ncol=3,
        loc="upper left",
        bbox_to_anchor=(0.025, 0.865),
        frameon=False,
    )
    fig.savefig("resolution.png", dpi=170)
    fig, axs = plt.subplots(2, 2, figsize=(11.7, 7.8))
    fig.subplots_adjust(
        left=0.088, bottom=0.1, right=0.943, top=0.8, hspace=0.55, wspace=0.32
    )
    fig.text(0.035, 0.932, "Full-resolution CNN sweep", fontsize=20, weight="bold")
    fig.text(
        0.035,
        0.885,
        "Final error across six held-out roasts. Each stage changes one setting from the previous winner.",
        fontsize=11,
    )
    pal = ["#146e75", "#c35025"]
    for ax, stage, title in zip(
        axs.flat,
        ["width", "kernel", "regularization", "duration"],
        [
            "Width",
            "First convolution kernel",
            "Regularization",
            "Cosine decay duration",
        ],
    ):
        rows = [x for x in read("section7") if x["stage"] == stage]
        ticks = [
            names(x)
            .replace(" filters", "")
            .replace("Kernel ", "")
            .replace("Weight decay ", "WD ")
            .replace("Dropout ", "Drop ")
            .replace(" epochs", "")
            .replace("Baseline", "Base")
            for x in rows
        ]
        for side, t in enumerate(["tds", "agtron"]):
            a = ax if not side else ax.twinx()
            v = [float(x[t]) for x in rows]
            a.plot(
                range(len(rows)),
                v,
                "o-" if not side else "s--",
                lw=2,
                ms=6,
                c=pal[side],
            )
            a.tick_params(axis="y", labelcolor=pal[side])
            a.margins(y=0.18)
            if not side:
                a.grid(axis="y", alpha=0.18)
        ax.set_title(title, loc="left", weight="bold")
        ax.set_xticks(
            range(len(ticks)),
            ticks,
            rotation=22 if stage == "regularization" else 0,
            ha="right" if stage == "regularization" else "center",
            fontsize=9,
        )
    fig.text(
        0.035,
        0.842,
        "●  TDS percentage points (left axis)",
        color=pal[0],
        weight="bold",
    )
    fig.text(
        0.4, 0.842, "■  Roast color in Agtron (right axis)", color=pal[1], weight="bold"
    )
    fig.savefig("stages.png", dpi=165)


if __name__ == "__main__":
    make()

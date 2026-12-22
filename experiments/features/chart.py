from common import *
import csv
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def rows(n):
    return list(csv.reader(open(n + ".csv")))[1:]


scores = {
    k: np.array([a, b], float) for s, k, a, b in rows("classical") if s == "roast"
}
with open("net_scores.csv", "w") as f:
    w = csv.writer(f)
    w.writerow(["split", "network", "legs", "tds_mae", "agtron_mae"])
    for n in ["GRU", "CNN"]:
        for label in splits:
            for c in [1, 2, 10]:
                pred = np.array(
                    [row[4:] for row in rows(n) if row[:2] == [label, str(c)]], float
                ).reshape(3, 30, 2)
                e = abs(pred.mean(0) - y).mean(0)
                w.writerow([label, n, c, *e])
                if label == "roast":
                    scores[n + str(c)] = e
assert np.allclose(scores["out"], [0.0487538, 2.881902], atol=1e-6)
assert np.allclose(scores["cycle_d1"], [0.02518147, 5.128476], atol=1e-6)
items = [
    ("Charge only", "charge"),
    ("Outbound sweep", "out"),
    ("Full cycle", "cycle"),
    ("Slope of full cycle", "cycle_d1"),
    ("Separate directions", "separate"),
    ("All five cycles", "five"),
    ("CNN · outbound", "CNN1"),
    ("GRU · outbound", "GRU1"),
    ("CNN · five cycles", "CNN10"),
    ("GRU · five cycles", "GRU10"),
]
fig, axs = plt.subplots(1, 2, figsize=(10.8, 5.7))
fig.subplots_adjust(left=0.212, right=0.96, top=0.75, bottom=0.12, wspace=0.16)
ink = "#173149"
fig.text(
    0.03,
    0.91,
    "Strength and roast color favor different parts of the signal",
    size=18,
    weight="bold",
    color=ink,
)
fig.text(
    0.03,
    0.85,
    "Mean absolute error on held-out roasts   /   Lower is better   /   Six roast levels, five strengths each",
    color=ink,
    size=11,
)
for i, ax in enumerate(axs):
    vals = [scores[k][i] for _, k in items]
    for j, v in enumerate(vals):
        col = (
            "#067b73"
            if v == min(vals)
            else "#a9512d"
            if j == 0
            else "#7893a9"
            if j < 6
            else "#9988b0"
        )
        ax.barh(j, v, color=col, height=0.57)
        ax.text(
            v + 0.018 * max(vals),
            j,
            f"{v:.4f}" if i == 0 else f"{v:.2f}",
            va="center",
            color=ink,
            weight="bold" if v == min(vals) else "normal",
        )
    ax.set_title(
        ["Strength  /  TDS percentage points", "Roast color  /  Agtron units"][i],
        fontsize=12,
        loc="left",
        color=ink,
        weight="bold",
    )
    ax.set_yticks(
        range(len(vals)), [x for x, k in items] if i == 0 else [""] * len(vals)
    )
    ax.invert_yaxis()
    ax.set_xlim(0, max(vals) * 1.22)
    ax.set_xticks([])
    ax.spines[:].set_visible(False)
    ax.tick_params(axis="y", length=0, colors=ink)
    ax.axhline(5.5, color="#d3dce4")
fig.text(
    0.03,
    0.045,
    "Blue bars use ridge or partial least squares selected inside each training fold. Purple bars average three neural network runs.",
    color=ink,
    size=10,
)
fig.savefig("comparison.png", dpi=145)

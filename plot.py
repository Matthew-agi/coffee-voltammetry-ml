"""Draw the paper's calibration question and the two prediction tests."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

root = Path(__file__).resolve().parent
data = pd.read_csv(root / "work/cycles/predictions.csv")
data = data[data.held_out.eq("roast")]
charge = data[data.input.eq("charge")]
out = data[data.input.eq("outbound") & data.method.eq("joint_selection")]
fig, axes = plt.subplots(1, 3, figsize=(13, 4.35), layout="constrained")
ink = "#173043"
plt.rcParams.update({"text.color": ink})
for ax in axes:
    ax.spines[["top", "right", "bottom", "left"]].set_visible(False)
    ax.grid(color="#e1e6e9", linewidth=0.7)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, pad=6, colors=ink)
a = axes[0]
for color, (roast, g) in zip(
    plt.cm.copper(np.linspace(0.85, 0.12, 6)), charge.groupby("roast")
):
    x = g.tds.to_numpy()
    a.plot(x, np.polyval(np.polyfit(x, g.charge_microC, 1), x), color=color, lw=1.5)
    a.scatter(x, g.charge_microC, s=27, color=color, label=f"{g.agtron.iloc[0]:.1f}")
a.set(
    title="Charge rises with strength",
    xlabel="Measured strength (% TDS)",
    ylabel="Charge (µC)",
)
a.legend(
    title="Roast (Agtron)",
    ncol=2,
    loc="upper left",
    frameon=False,
    fontsize=8,
    title_fontsize=9,
)
for ax, col, label, units in zip(
    axes[1:], ["tds", "agtron"], ["Strength", "Roast color"], ["% TDS", "Agtron"]
):
    pred = "pred_" + col
    values = pd.concat([charge[col], charge[pred], out[pred]])
    ax.plot(
        [values.min(), values.max()],
        [values.min(), values.max()],
        color=ink,
        lw=1,
        ls="--",
    )
    for frame, color, name in [
        (charge, "#bd6434", "Charge"),
        (out, "#00767b", "First outward sweep"),
    ]:
        ax.scatter(
            frame[col],
            frame[pred],
            label=name,
            color=color,
            alpha=0.82,
            s=28,
            edgecolors="white",
            linewidths=0.45,
        )
    ax.set(
        title=label + " on held-out roasts",
        xlabel=f"Measured ({units})",
        ylabel=f"Predicted ({units})",
    )
    ax.legend(loc="upper left", fontsize=9, frameon=False)
for ax in axes:
    ax.title.set_fontweight("bold")
fig.savefig(root / "work/comparison.png", dpi=155)

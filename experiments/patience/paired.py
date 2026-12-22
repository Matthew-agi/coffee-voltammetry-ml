from figures import *

fig, axs = setup(
    "Does a validation plateau help time the decay?",
    "Each comparison uses the same 15 warmup epochs, peak rate and total updates. Negative differences favor WSD.",
)
for j, (net, p) in enumerate([("cnn", 5), ("gru", 30)]):
    k = f"{net}_wsd{p}_{j}"
    ax, bx = axs[:, j]
    diff = []
    for i in range(6):
        ep, e, lr, t, loss = trace(k, i, j)
        _, b, cl, _, _ = trace(k.replace("wsd", "matched"), i, j)
        c = (colors + ["#b23468"])[i]
        plot(ax, ep, lr, "1" + "abcdef"[i], c)
        ax.scatter(t, lr[ep == t], s=38, color=c, edgecolors="w", zorder=5)
        diff.append(e[-1] - b[-1])
    ax.set_title(
        [
            "CNN  /  TDS  ·  5 epochs of patience",
            "GRU  /  Roast  ·  30 epochs of patience",
        ][j],
        loc="left",
        weight="bold",
    )
    ax.set_ylim(-max(lr) * 0.02, max(lr) * 1.12)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Learning rate")
    bx.set_title(
        [
            "Final error difference in percentage points",
            "Final error difference in Agtron",
        ][j],
        loc="left",
        weight="bold",
    )
    bx.axhline(0, color="#1e3a4e", lw=0.9)
    bx.bar(range(6), diff, color=colors + ["#b23468"], width=0.55)
    bx.set_xticks(range(6), ["1" + s for s in "abcdef"])
    bx.set_xlabel("Held-out roast")
    bx.yaxis.set_major_locator(MaxNLocator(5))
    bx.grid(axis="y", alpha=0.2)
fig.text(
    0.045,
    0.018,
    "Dots mark the start of decay. Some lines overlap because multiple folds triggered at the same epoch. Each color identifies one roast.",
    fontsize=10,
)
fig.savefig("paired.png", dpi=165)

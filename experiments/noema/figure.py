"""Generate the vector figure and a GitHub preview after checking the counts."""

from verify import verify, root
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

rows = verify()
plt.rcParams.update(
    {
        "font.size": 9,
        "pdf.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)
fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.85), layout="constrained", sharey=True)
for ax, title, series in zip(
    axes,
    ["A   Endpoint accuracy", "B   R with true previous position"],
    [
        [("D_final", 200, "D"), ("R_final", 200, "R")],
        [
            ("ignore_match_hits", 600, "Matches wall-blind rule"),
            ("teacher_wall_hits", 120, "Stops at a wall"),
        ],
    ],
):
    ax.set_title(title, loc="left", weight="bold", fontsize=10, pad=9)
    ax.set(
        xlim=(0.85, 5.15),
        ylim=(0, 105),
        xticks=range(1, 6),
        yticks=range(0, 101, 20),
        xlabel="Epoch",
    )
    ax.grid(axis="y", color="#dedede", linewidth=0.6)
    ax.set_axisbelow(True)
    for (k, n, label), style, color in zip(
        series, ["o-", "s--"], ["#164763", "#b24a1a"]
    ):
        ax.plot(
            range(1, 6),
            [100 * r[k] / n for r in rows],
            style,
            color=color,
            label=label,
            ms=4,
            lw=1.6,
        )
    ax.legend(
        loc="upper left" if ax == axes[0] else "center right", frameon=False, fontsize=8
    )
axes[0].set_ylabel("Percent")
for ext in ["pdf", "png"]:
    fig.savefig(root / ("validation." + ext), dpi=200, metadata={"Creator": "NOEMA"})

"""Distributions behind the features, in the style of the paper's Figs. 3, 5 and 8.

    python experiments/plot_descriptive.py   -> docs/descriptive_<dataset>.png
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from egofraud import data
from egofraud.features import build_graph, indices_table

COL = {0: ("normal", "#3b7dd8"), 1: ("fraudulent", "#d8513b")}


def survival(ax, values, label, color):
    v = np.sort(np.asarray(values, float))
    ax.step(v, 1 - np.arange(len(v)) / len(v), where="post", label=label, color=color, lw=2)


def main():
    out = data.ROOT / "docs"
    out.mkdir(exist_ok=True)
    for name in data.DATASETS:
        edges = data.load(name)
        y = data.label_users(edges)
        ix = indices_table(build_graph(edges), y.index.tolist())
        fig, axes = plt.subplots(1, 4, figsize=(17, 3.8))
        for cls, (lab, c) in COL.items():
            d = ix.loc[y[y == cls].index]
            survival(axes[0], d.k, lab, c)
            axes[1].hist(d[d.k >= 2].sp, bins=20, range=(0, 1), density=True, histtype="step", lw=2, color=c, label=lab)
            survival(axes[2], d.s_per_k, lab, c)
            survival(axes[3], d[d.ff + d.cy > 0].cycle_prob, lab, c)
        axes[0].set(xscale="log", yscale="log", xlabel="degree k", ylabel="P(X ≥ x)", title="Degree")
        axes[1].set(xlabel="sell probability SP (k ≥ 2)", ylabel="density", title="Share of partners rated")
        axes[2].set(xlabel="s / k", ylabel="P(X ≥ x)", title="Interactions per partner")
        axes[3].set(xlabel="cycle probability CYP", ylabel="P(X ≥ x)", title="Cyclic triangles")
        axes[0].legend(frameon=False)
        fig.suptitle(f"Bitcoin {name.upper()}: {int((y == 0).sum())} normal vs {int(y.sum())} fraudulent users", x=0.01, ha="left")
        fig.tight_layout()
        fig.savefig(out / f"descriptive_{name}.png", dpi=130)
        print("wrote", out / f"descriptive_{name}.png")


if __name__ == "__main__":
    main()

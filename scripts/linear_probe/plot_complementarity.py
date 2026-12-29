"""Run python plot_complementarity.py JOB_DIRECTORY after the probe scan."""
import csv
import sys
from pathlib import Path

import numpy as np


def heatmap(records, path):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(16, 5), constrained_layout=True)
    for ax, (key, title) in zip(axes, [("accuracy", "Joint accuracy (%)"),
                                      ("local_gain", "Gain over stronger constituent (pp)"),
                                      ("global_gain", "Gain over best standalone (pp)")]):
        values = np.full((max(r["dream"] for r in records), max(r["llada"] for r in records)), np.nan)
        for row in records:
            values[row["dream"]-1, row["llada"]-1] = row[key]*100
        if not np.isfinite(values).all():
            raise ValueError("Incomplete grid")
        limit = max(1, abs(values).max())
        gain = key != "accuracy"
        image = ax.imshow(values, origin="lower", cmap="RdBu" if gain else "viridis",
                          vmin=-limit if gain else 0, vmax=limit if gain else 100, aspect="auto",
                          extent=(.5, values.shape[1]+.5, .5, values.shape[0]+.5), interpolation="nearest")
        ax.set(xlabel="LLaDA layer", ylabel="Dream layer", title=title)
        fig.colorbar(image, ax=ax, shrink=.8)
    fig.suptitle("Prefix 0 · validation · " + path.stem)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot(path):
    with path.open() as f:
        rows = [dict(dream=int(r["dream"]), llada=int(r["llada"]),
                     **{k: float(r[k]) for k in ("accuracy", "local_gain", "global_gain")})
                for r in csv.DictReader(f)]
    heatmap(rows, path.with_suffix(".png"))


if __name__ == "__main__":
    for tag in ("raw", "standardized"):
        plot(Path(sys.argv[1]) / f"{tag}.csv")

"""Plot saved RN training logs without running actors, markets or updates."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    rows = [json.loads(line) for line in (args.run/"learning.jsonl").read_text().splitlines()]
    if not rows:
        parser.error("No training episodes")
    window = min(50, len(rows))
    episodes = np.array([row["episode"] for row in rows])
    profits = np.array([sum(row["profit"].values()) for row in rows])
    volumes = np.array([row["p2p_kwh"] for row in rows])
    fig, axes = plt.subplots(2, 1, figsize=(8, 5), sharex=True, layout="constrained")
    for axis, values, label, color in zip(axes, (profits, volumes),
                                        ("Community net cash\n(currency/episode)", "P2P volume\n(kWh/episode)"), ("#2367a8", "#228267")):
        axis.plot(episodes, values, color=color, alpha=.2, linewidth=.5, label="Episode")
        axis.plot(episodes[window-1:], np.convolve(values, np.ones(window)/window, mode="valid"),
                  color=color, linewidth=1.7, label=f"{window}-episode mean")
        axis.set_ylabel(label)
        axis.grid(alpha=.2)
    axes[0].legend(loc="lower right")
    axes[-1].set_xlabel("Training episode")
    fig.suptitle("Seed-0 RN pilot: training diagnostics, not a PT comparison")
    fig.savefig(args.run/"learning-curve.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()

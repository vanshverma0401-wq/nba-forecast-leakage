"""Render the independent, editable writing sample and its data-driven figure."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
import numpy as np
import pandas as pd

from nba_study.report import _pdf


RECIPES = {
    "current_without_later": "Target game added",
    "later_without_current": "Later games added",
    "joint": "Full season",
}


def leakage_figure(input_path, target):
    contrasts = pd.read_csv(input_path, dtype={"season_id": str})
    selected = contrasts.query(
        'season_id == "all" and phase == "all" and metric == "log_loss"'
    )
    positions = np.arange(len(RECIPES))
    fig, ax = plt.subplots(figsize=(7.1, 2.72), layout="constrained")
    for model, label, color, marker, offset in (
        ("logistic", "Logistic regression", "#194962", "o", -0.11),
        ("boosted", "Boosted trees", "#9b4d34", "s", 0.11),
    ):
        rows = selected.loc[selected.model.eq(model)].set_index("contrast").loc[list(RECIPES)]
        x = rows.estimate.to_numpy()
        interval = np.array([x - rows.lower_95.to_numpy(), rows.upper_95.to_numpy() - x])
        ax.errorbar(
            x, positions + offset, xerr=interval, fmt=marker, color=color,
            markersize=5.4, capsize=3.0, elinewidth=1.5, label=label,
        )
    ax.axvline(0, color="#667780", linewidth=1.1, linestyle="--", label="Pregame reference")
    ax.set_yticks(positions, list(RECIPES.values()))
    ax.invert_yaxis()
    ax.set_xlim(-0.012, 0.143)
    ax.xaxis.set_major_locator(MultipleLocator(0.025))
    ax.set_xlabel("Mean log-loss reduction (nats per game)")
    ax.grid(axis="x", color="#d6e0e4", linewidth=0.7)
    ax.set_axisbelow(True)
    ax.tick_params(axis="both", length=0, labelsize=9, pad=5)
    for boundary in ("top", "right", "left"):
        ax.spines[boundary].set_visible(False)
    ax.legend(loc="lower right", fontsize=8, frameon=False)
    fig.savefig(target, dpi=190)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("artifacts/draft-v1"))
    parser.add_argument("--manuscript", type=Path, default=Path("reports/writing-sample/nba-leakage.md"))
    args = parser.parse_args()
    prose = args.manuscript.read_text(encoding="utf-8")
    directory = args.manuscript.parent
    leakage_figure(args.results / "factorial_by_season.csv", directory / "figure-1-leakage-effects.png")
    _pdf(prose, directory, filename="nba-leakage-writing-sample.pdf",
         footer_text="Information leakage in NBA win probability forecasts")
    print(directory / "nba-leakage-writing-sample.pdf")


if __name__ == "__main__":
    main()

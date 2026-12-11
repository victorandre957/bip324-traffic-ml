"""Export the completed feature-dependence comparisons as publication figures."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT.parent / "personal_blog/static/images/bip324-ml-v2-20261124"
GROUPS = {
    "current_window": "Window sizes / counts",
    "whole_flow": "Whole-flow statistics",
    "burst_timing": "Burst timing",
    "neighboring_windows": "Neighboring windows",
    "opening_exchange": "Opening exchange",
    "connection_age": "Elapsed time + phase flags",
    "transport": "TCP / UDP",
}
TIME_GROUPS = {
    "elapsed_seconds_only": "Elapsed seconds only",
    "phase_flags_only": "Phase flags only",
}


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5), gridspec_kw={"width_ratios": [1.65, 1]})
    colors = {"xgboost": "#2878a5", "cnn": "#d47724"}
    for ax, labels, suffix in zip(axes, (GROUPS, TIME_GROUPS), ("permutation-full", "time")):
        y = np.arange(len(labels))
        for offset, architecture in zip((-0.18, 0.18), ("xgboost", "cnn")):
            source = ROOT / "artifacts/explanations" / f"steady-update-20261124-{architecture}-{suffix}"
            data = pd.read_csv(source / "permutation_importance.csv").set_index("group").loc[list(labels)]
            mean, std = (("macro_f1_drop_mean", "macro_f1_drop_std") if suffix == "permutation-full"
                         else ("mean", "std"))
            ax.barh(y + offset, data[mean], height=.32, xerr=data[std], capsize=2,
                    label="XGBoost" if architecture == "xgboost" else "CNN",
                    color=colors[architecture])
        ax.set_yticks(y, list(labels.values()))
        ax.invert_yaxis()
        ax.set_xlim(left=0)
        ax.set_xlabel("Decrease in mean class score (macro F1)")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="x", alpha=.2)
        ax.set_axisbelow(True)
    axes[0].set_title("Input groups")
    axes[1].set_title("Separating elapsed time from phase flags")
    axes[0].legend(loc="lower right", frameon=False)
    fig.suptitle("Frozen mixed models · complete new activity test · 3 shuffles", fontsize=12)
    fig.tight_layout()
    for extension in ("png", "svg"):
        fig.savefig(OUTPUT / f"feature-dependence.{extension}", dpi=180, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()

"""Render the formal K562 to RPE1 sample-efficiency figure."""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from evaluate_formal import OUTPUT, RESIDUAL, RIDGE, TARGET_MEAN


MODELS = {
    TARGET_MEAN: ("RPE1 mean", "#1d5d93", "o"),
    RESIDUAL: ("Mean residual", "#b34d22", "s"),
    RIDGE: ("Ridge calibration", "#087965", "^"),
}
BASELINES = {
    "direct_transfer": ("Direct transfer", "#373e4b", "--"),
    "source_mean": ("K562 mean", "#665371", ":"),
    "no_change": ("No change", "#6b7077", "-."),
}


def render(summary, output):
    with summary.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    figure, axes = plt.subplots(1, 2, figsize=(12.2, 5.9), facecolor="white")
    figure.subplots_adjust(left=0.085, right=0.975, top=0.76, bottom=0.25, wspace=0.34)
    figure.text(0.085, 0.92, "Few-shot transfer from K562 to RPE1",
                fontsize=22, weight="bold", color="#22252c")
    test_count = rows[0]["test_conditions"]
    seeds = next(row["adaptation_seeds"] for row in rows if int(row["budget"]) > 0)
    figure.text(0.085, 0.865, f"{test_count} held-out perturbations  ·  "
                f"{seeds} nested adaptation draws per nonzero budget",
                fontsize=12, color="#4d5360")
    for spine, ax in zip(("Mean response error", "Paired difference"), axes):
        ax.set_title(spine, loc="left", fontsize=13, weight="bold", pad=12)
        ax.set_xlabel("RPE1 adaptation conditions")
        ax.set_xticks([0, 5, 10, 20])
        ax.set_xlim(-0.8, 20.8)
        ax.grid(axis="y", color="#e4e7ec", linewidth=0.8)
        ax.set_axisbelow(True)
        ax.spines[["right", "top"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color("#9398a2")
        ax.tick_params(color="#9398a2", labelcolor="#313641")
    axes[0].set_ylabel("Mean Δ MAE")
    axes[1].set_ylabel("MAE minus direct transfer")
    metrics = (
        ("mean_delta_mae", "mae_ci_low", "mae_ci_high"),
        ("mean_mae_minus_direct", "paired_direct_ci_low", "paired_direct_ci_high"),
    )
    for model, (label, color, marker) in MODELS.items():
        points = sorted((row for row in rows if row["model"] == model),
                        key=lambda row: int(row["budget"]))
        if [int(point["budget"]) for point in points] != [5, 10, 20]:
            raise ValueError(f"Missing efficiency points for {model}")
        x = [int(point["budget"]) for point in points]
        for ax, (value_key, low_key, high_key) in zip(axes, metrics):
            value = [float(row[value_key]) for row in points]
            low = [float(row[low_key]) for row in points]
            high = [float(row[high_key]) for row in points]
            ax.fill_between(x, low, high, color=color, alpha=0.12, linewidth=0)
            ax.plot(x, value, color=color, marker=marker, markersize=5.5, linewidth=2, label=label)
    for model, (label, color, line) in BASELINES.items():
        value = next(row for row in rows if row["model"] == model and int(row["budget"]) == 0)
        for ax, (key, _, _) in zip(axes, metrics):
            y = float(value[key])
            ax.axhline(y, color=color, linestyle=line, linewidth=1.15, label=label, zorder=1)
            ax.plot(0, y, color=color, marker="D", markersize=4.2)
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.53, 0.095),
                  ncol=6, frameon=False, fontsize=9.2, columnspacing=1.7)
    figure.text(0.085, 0.045, "Shaded bands show 95% bootstrap intervals. Lower error is better.",
                color="#4d5360", fontsize=9.3)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=210, facecolor="white")
    plt.close(figure)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, default=OUTPUT / "summary.csv")
    parser.add_argument("--output", type=Path, default=OUTPUT / "sample_efficiency.png")
    args = parser.parse_args()
    render(args.summary, args.output)

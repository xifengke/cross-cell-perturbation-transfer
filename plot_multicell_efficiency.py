"""Render the formal four-target sample-efficiency figure and its plotted data."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
import numpy as np

from evaluate_multicell import OUTPUT as BASELINES
from split_multicell import ROOT
from stage1_audit import write_csv


OUTPUT = ROOT / "results" / "v2_delivery"
BUDGETS = (5, 10, 20)
RIDGE_COLOR = "#0072B2"
MEAN_COLOR = "#B84808"
REFERENCE_COLOR = "#566174"


def plot_points(results):
    with (results / "summary.csv").open(encoding="utf-8", newline="") as handle:
        summaries = {(int(row["budget"]), row["method"]): row for row in csv.DictReader(handle)}
    verification = json.loads((results / "verification.json").read_bytes())
    versus_zero = verification["ridge_minus_no_change_by_budget"]
    points = []
    for method in ("no_change", "direct_three_source"):
        points.append(("mae", method, 0, float(summaries[0, method]["mean_delta_mae"]), None, None))
    for budget in BUDGETS:
        for method in ("target_mean", "ridge"):
            points.append(("mae", method, budget, float(summaries[budget, method]["mean_delta_mae"]), None, None))
        row = summaries[budget, "ridge"]
        points.append(("paired_difference", "ridge_minus_no_change", budget, *versus_zero[str(budget)]))
        points.append(("paired_difference", "ridge_minus_target_mean", budget,
                       *(float(row[key]) for key in ("mean_mae_minus_target_mean",
                         "paired_target_mean_ci_low", "paired_target_mean_ci_high"))))
    return points


def render(results, output):
    points = plot_points(results)
    lookup = {(panel, method, budget): (value, low, high) for panel, method, budget, value, low, high in points}
    figure, (left, right) = plt.subplots(1, 2, figsize=(11.2, 5.0), facecolor="white")
    figure.subplots_adjust(left=0.093, right=0.977, top=0.75, bottom=0.27, wspace=0.38)
    figure.text(0.093, 0.91, "Few-shot transfer across four cell lines",
                fontsize=22, weight="bold", color="#202B38")
    figure.text(0.093, 0.85, "400 shared test perturbations per target  |  10 adaptation draws per nonzero budget",
                fontsize=11, color=REFERENCE_COLOR)

    for axis, title in ((left, "Mean response error"), (right, "Ridge vs. baseline")):
        axis.set_title(title, loc="left", fontweight="bold", fontsize=13, pad=12)
        axis.set_xlabel("Target adaptation conditions", fontsize=10, labelpad=8)
        axis.grid(axis="y", color="#E3E7ED", linewidth=0.8)
        axis.set_axisbelow(True)
        axis.spines[["top", "right"]].set_visible(False)
        axis.spines[["left", "bottom"]].set_color("#A2ACB9")
        axis.tick_params(color="#A2ACB9", labelsize=10, labelcolor="#243244")

    left.set_xticks([0, *BUDGETS])
    left.set_xlim(-0.9, 21.1)
    left.set_ylabel("Mean Δ MAE", fontsize=10)
    for method, label, color, marker in (("ridge", "Equal-source ridge", RIDGE_COLOR, "o"),
                                         ("target_mean", "Target adaptation mean", MEAN_COLOR, "s")):
        left.plot(BUDGETS, [lookup["mae", method, b][0] for b in BUDGETS], color=color, marker=marker,
                  label=label, linewidth=2.2, markersize=5.5)
    no_change = lookup["mae", "no_change", 0][0]
    left.axhline(no_change, color=REFERENCE_COLOR, linestyle="--", linewidth=1.2, label="No change (0 shot)")
    left.plot(0, no_change, marker="o", markersize=4.0, color=REFERENCE_COLOR)
    left.plot(0, lookup["mae", "direct_three_source", 0][0], linestyle="none", marker="D", markersize=6,
              color="#76638D", label="Three-source direct (0 shot)")
    left.legend(loc="upper center", bbox_to_anchor=(0.49, -0.24), ncol=2, frameon=False, fontsize=8.6,
                columnspacing=1.1, handletextpad=0.6)

    right.set_xticks(BUDGETS)
    right.set_xlim(3.2, 21.7)
    right.set_ylabel("Paired Δ MAE difference (×10⁻³)", fontsize=10)
    right.yaxis.set_major_locator(MultipleLocator(2.0))
    right.axhline(0.0, color=REFERENCE_COLOR, linestyle="--", linewidth=1.2)
    for method, label, offset, color, marker in (
        ("ridge_minus_no_change", "vs. no change", -0.35, RIDGE_COLOR, "o"),
        ("ridge_minus_target_mean", "vs. target mean", 0.35, MEAN_COLOR, "s"),
    ):
        value, low, high = 1000.0 * np.array([lookup["paired_difference", method, b] for b in BUDGETS]).T
        right.errorbar(np.asarray(BUDGETS) + offset, value, yerr=np.stack((value - low, high - value)),
                       linestyle="none", marker=marker, markersize=5.1, color=color, capsize=3.5,
                       elinewidth=1.45, label=label)
    right.legend(loc="upper center", bbox_to_anchor=(0.48, -0.24), ncol=2, frameon=False, fontsize=8.6)
    figure.text(0.093, 0.055, "Error bars show 95% paired bootstrap intervals. Lower is better in both panels.",
                fontsize=9.2, color=REFERENCE_COLOR)

    output.mkdir(parents=True, exist_ok=True)
    figure.savefig(output / "sample_efficiency.png", dpi=210, facecolor="white")
    plt.close(figure)
    write_csv(output / "sample_efficiency_data.csv", ("panel", "series", "budget", "value", "ci_low", "ci_high"), points)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baselines", type=Path, default=BASELINES)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    render(args.baselines, args.output)

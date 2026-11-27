"""Test whether the matching K562 response helps on the locked RPE1 test set."""

import argparse
import hashlib
import json
from pathlib import Path
import platform

import h5py
import numpy as np

from evaluate_cpu import BOOTSTRAP_REPEATS, BOOTSTRAP_SEED, load_panel
from evaluate_formal import (
    RIDGE, TARGET_MEAN, adaptation_predictions, condition_seed_bootstrap,
    fit_linear_calibration, intervals, write_table,
)
from prepare_cpu import sha256_file
from prepare_formal import FORMAL_DATA, adaptation_union
from split_formal import ROOT, SPLIT, read_formal_split
from stage1_audit import write_csv


OUTPUT = ROOT / "results" / "v2_source_pairing"
BUDGET = 20
N_REPEATS = 199
N_BINS = 8
PAIRING_SEED = 271828


def wrong_pairings(source_test):
    """Shuffle only among similarly large K562 responses and change every match."""
    order = np.argsort(np.abs(source_test).mean(axis=1), kind="stable")
    blocks = np.array_split(order, N_BINS)
    if any(len(block) < 2 for block in blocks):
        raise ValueError("The permutation bins must contain at least two test conditions")
    rng = np.random.default_rng(PAIRING_SEED)
    permutations = np.empty((N_REPEATS, len(order)), dtype=int)
    by_condition = np.empty(len(order), dtype=int)
    for bin_number, block in enumerate(blocks):
        by_condition[block] = bin_number
        for assigned in permutations:
            shuffled = rng.permutation(block)
            while np.any(shuffled == block):
                shuffled = rng.permutation(block)
            assigned[block] = shuffled
    if (np.any(permutations == np.arange(len(order)))
            or not np.all(np.sort(permutations, axis=1) == np.arange(len(order)))
            or not np.all(by_condition[permutations] == by_condition)):
        raise ValueError("The wrong pairings violate the locked permutation design")
    return permutations, by_condition


def summarize(correct, shuffled, target_mean):
    wrong_average = shuffled.mean(axis=1)
    n_seeds, n_test = correct.shape
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    condition_weights = rng.multinomial(n_test, np.full(n_test, 1 / n_test),
                                        size=BOOTSTRAP_REPEATS) / n_test
    seed_weights = rng.multinomial(n_seeds, np.full(n_seeds, 1 / n_seeds),
                                   size=BOOTSTRAP_REPEATS) / n_seeds
    comparisons = (
        ("correct_minus_wrong_k562", correct - wrong_average),
        ("correct_minus_rpe1_mean", correct - target_mean),
        ("wrong_k562_minus_rpe1_mean", wrong_average - target_mean),
    )
    paired = {}
    for label, difference in comparisons:
        low, high = intervals(condition_seed_bootstrap(difference, condition_weights, seed_weights))
        paired[label] = {
            "mean_mae_difference": float(difference.mean()),
            "paired_ci_low": low, "paired_ci_high": high,
            "test_conditions_with_lower_mean_mae": int((difference.mean(axis=0) < 0).sum()),
        }
    return {
        "mean_delta_mae": {
            "correct_k562": float(correct.mean()),
            "wrong_k562": float(shuffled.mean()),
            "rpe1_mean": float(target_mean.mean()),
        },
        "paired_comparisons": paired,
        "wrong_pairing_mae_range_95_percent": intervals(shuffled.mean(axis=(0, 2))),
    }


def evaluate(data_dir, split_path, output):
    manifest_path = data_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest["split_sha256"] != sha256_file(split_path):
        raise ValueError("The response cache does not match the locked split")
    split = read_formal_split(split_path)
    test = split["rpe1_test"]
    references = split["adaptation_pool_and_k562_reference"]
    adaptation = adaptation_union(split)
    source = load_panel(data_dir, manifest, "K562", references + test)
    target_adapt = load_panel(data_dir, manifest, "RPE1_adaptation", adaptation)
    if not np.array_equal(source["genes"], target_adapt["genes"]):
        raise ValueError("Source and adaptation gene axes differ")
    x_index = {name: i for i, name in enumerate(references)}
    y_index = {name: i for i, name in enumerate(adaptation)}
    if not np.array_equal(source["target_ids"][[x_index[name] for name in adaptation]],
                          target_adapt["target_ids"]):
        raise ValueError("Source and adaptation target IDs differ")
    source_test = source["delta"][len(references):]
    permutations, bins = wrong_pairings(source_test)
    fits = []
    for draw in split["draws"]:
        chosen = draw["ordered_conditions"][:BUDGET]
        fits.append(fit_linear_calibration(
            source["delta"][[x_index[name] for name in chosen]],
            target_adapt["delta"][[y_index[name] for name in chosen]],
            split["ridge"]["strength"],
        ))

    target = load_panel(data_dir, manifest, "RPE1_test", test)
    if (not np.array_equal(source["genes"], target["genes"])
            or not np.array_equal(source["target_ids"][len(references):], target["target_ids"])):
        raise ValueError("The test gene axes or target IDs do not align")
    truth = target["delta"]
    wrong = np.empty((len(fits), len(permutations), len(test)), dtype=np.float64)
    correct = np.empty((len(fits), len(test)), dtype=np.float64)
    target_mean = np.empty_like(correct)
    scratch = np.empty_like(truth)
    for i, fit in enumerate(fits):
        predictions = adaptation_predictions(source_test, fit)
        correct[i] = np.abs(predictions[RIDGE] - truth).mean(axis=1)
        target_mean[i] = np.abs(predictions[TARGET_MEAN] - truth).mean(axis=1)
        for j, assigned in enumerate(permutations):
            np.take(predictions[RIDGE], assigned, axis=0, out=scratch, mode="clip")
            np.subtract(scratch, truth, out=scratch)
            np.abs(scratch, out=scratch)
            wrong[i, j] = scratch.mean(axis=1)
        print(f"Scored {len(permutations)} wrong pairings for adaptation seed "
              f"{split['draws'][i]['seed']}", flush=True)

    output.mkdir(parents=True, exist_ok=True)
    write_table(output / "by_condition.csv", [{
        "condition": name,
        "k562_response_size_bin": bins[i],
        "correct_k562_mae": correct[:, i].mean(),
        "wrong_k562_mae": wrong[:, :, i].mean(),
        "rpe1_mean_mae": target_mean[:, i].mean(),
        "correct_minus_wrong": correct[:, i].mean() - wrong[:, :, i].mean(),
        "correct_minus_rpe1_mean": correct[:, i].mean() - target_mean[:, i].mean(),
    } for i, name in enumerate(test)])
    write_csv(output / "by_pairing.csv", ("repeat", "mean_wrong_k562_mae"),
              enumerate(wrong.mean(axis=(0, 2))))
    write_csv(output / "pairings.csv", ("repeat", "rpe1_test_condition", "wrong_k562_condition"),
              ((repeat, test[i], test[j])
               for repeat, row in enumerate(permutations) for i, j in enumerate(row)))
    record = {
        "split_sha256": sha256_file(split_path),
        "response_manifest_sha256": sha256_file(manifest_path),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "h5py": h5py.__version__,
        "rpe1_adaptation_budget": BUDGET,
        "adaptation_seeds": len(fits),
        "test_conditions": len(test),
        "wrong_pairing_repeats": len(permutations),
        "pairing_seed": PAIRING_SEED,
        "pairing_bins": N_BINS,
        "pairing_design": "Eight equal-sized bins by mean absolute K562 response over genes, "
                          "same-bin derangements, same assignment across all adaptation seeds.",
        "fit_design": "Match the locked stage 3 ridge calibration on the original adaptation pairs. "
                      "Change only the K562 test input.",
        "paired_interval_design": "Resample test conditions and adaptation seeds together across "
                                  "comparators, averaging over the fixed wrong pairings first.",
        **summarize(correct, wrong, target_mean),
    }
    (output / "summary.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(record["mean_delta_mae"], indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=FORMAL_DATA)
    parser.add_argument("--split", type=Path, default=SPLIT)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    evaluate(args.data_dir, args.split, args.output)

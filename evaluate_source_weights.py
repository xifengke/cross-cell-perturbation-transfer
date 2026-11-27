"""Fit nonnegative source coefficients on the locked V2 adaptation budgets."""

import argparse
from collections import defaultdict
import csv
import hashlib
from itertools import combinations, groupby
import json
from pathlib import Path
import platform
import tempfile
from typing import NamedTuple

import numpy as np

from evaluate_cpu import BOOTSTRAP_REPEATS, BOOTSTRAP_SEED
from evaluate_formal import RIDGE, TARGET_MEAN, condition_seed_bootstrap, intervals, write_table
from evaluate_multicell import OUTPUT as BASELINES, METRICS, SCORE_FIELDS, Run, average_curves, score_fold
from multicell_data import MULTICELL_DATA, MulticellFold
from prepare_cpu import sha256_file
from split_formal import RIDGE_STRENGTH
from split_multicell import CELL_LINES, ROOT, SPLIT


OUTPUT = ROOT / "results" / "v2_source_weights"
WEIGHTED = "weighted_ridge"


class SourceFit(NamedTuple):
    source_means: np.ndarray
    target_mean: np.ndarray
    coefficients: np.ndarray


def fit_source_weights(sources, target):
    """Fit nonnegative coefficients, shrinking their sum to one and their shares to equality."""
    source_means = sources.mean(axis=1)
    target_mean = target.mean(axis=0)
    n_sources = len(sources)
    x = (sources - source_means[:, None]).reshape(n_sources, -1)
    y = (target - target_mean).ravel()
    gram = x @ x.T
    average_power = float(np.trace(gram)) / n_sources
    if average_power == 0.0:
        return SourceFit(source_means, target_mean, np.full(n_sources, 1.0 / n_sources))
    pooled_power = float(np.square(x.mean(axis=0)).sum())
    scale_penalty = RIDGE_STRENGTH * (pooled_power or average_power)
    contrast_penalty = RIDGE_STRENGTH * average_power
    equality = np.ones((n_sources, n_sources))
    contrast = np.eye(n_sources) - equality / n_sources
    system = gram + scale_penalty * equality + contrast_penalty * contrast
    right = x @ y + scale_penalty

    # For a small number of sources, enumerate the active coefficient sets.
    best = np.zeros(n_sources)
    best_cost = 0.0
    for size in range(1, n_sources + 1):
        for active in combinations(range(n_sources), size):
            index = list(active)
            values = np.linalg.solve(system[np.ix_(index, index)], right[index])
            if np.any(values < 0.0):
                continue
            coefficients = np.zeros(n_sources)
            coefficients[index] = values
            cost = coefficients @ system @ coefficients - 2.0 * (right @ coefficients)
            if cost < best_cost:
                best = coefficients
                best_cost = cost
    return SourceFit(source_means, target_mean, best)


def make_weighted_predictions(fold):
    fits = {}
    records = []
    for budget in fold.split["budgets"][1:]:
        for draw in fold.split["draws"]:
            seed = draw["seed"]
            chosen, responses = fold.adaptation(budget, seed)
            sources = np.stack([responses[line] for line in fold.sources])
            fit = fit_source_weights(sources, responses[fold.target])
            fits[budget, seed] = fit
            scale = float(fit.coefficients.sum())
            coefficients = dict(zip(fold.sources, fit.coefficients))
            record = {
                "target_cell_line": fold.target, "budget": budget, "seed": seed,
                "target_conditions_used": len(chosen),
                "adaptation_prefix_sha256": hashlib.sha256("\n".join(chosen).encode()).hexdigest(),
                "overall_scale": scale,
            }
            for line in CELL_LINES:
                coefficient = coefficients.get(line)
                record[f"coefficient_{line}"] = coefficient
                record[f"weight_{line}"] = coefficient / scale if coefficient is not None and scale else None
            records.append(record)

    panels = fold.source_panels("target_test")
    source_test = np.stack([panels[line]["delta"] for line in fold.sources])
    predictions = {}
    for (budget, seed), fit in fits.items():
        pooled = np.einsum("s,scg->cg", fit.coefficients, source_test)
        intercept = fit.target_mean - fit.coefficients @ fit.source_means
        predictions[Run(budget, seed, WEIGHTED)] = pooled + intercept
    return predictions, records


def load_comparators(baselines, split, split_sha, cache_sha):
    run = json.loads((baselines / "run.json").read_bytes())
    if (run["split_sha256"], run["cache_sha256"], run["ridge_strength"]) != (split_sha, cache_sha, RIDGE_STRENGTH):
        raise ValueError("The locked V2 baseline run differs from the current split, cache, or ridge rule")
    verified = json.loads((baselines / "verification.json").read_bytes())["byte_identical_repeat_sha256"]
    score_path = baselines / "by_condition.csv"
    score_hash = sha256_file(score_path)
    if score_hash != verified[score_path.name] or sha256_file(baselines / "run.json") != verified["run.json"]:
        raise ValueError("The V2 comparator artifacts differ from their verified hashes")

    keys = ("target_cell_line", "budget", "seed", "method")
    test = split["partitions"]["target_test"]
    curves = defaultdict(dict)
    with score_path.open(encoding="utf-8", newline="") as handle:
        relevant = (row for row in csv.DictReader(handle) if row["method"] in {RIDGE, TARGET_MEAN})
        for (target, budget, seed, method), group in groupby(relevant, key=lambda row: tuple(row[key] for key in keys)):
            rows = list(group)
            key = int(budget), method, int(seed)
            if key in curves[target] or [row["target_ensembl_id"] for row in rows] != test:
                raise ValueError(f"Unpaired comparator scores: {target} {key}")
            curves[target][key] = np.array([float(row["delta_mae"]) for row in rows])

    expected = {(budget, method, draw["seed"]) for budget in split["budgets"][1:]
                for method in (RIDGE, TARGET_MEAN) for draw in split["draws"]}
    targets = {fold["target"] for fold in split["outer_folds"]}
    if set(curves) != targets or any(set(groups) != expected for groups in curves.values()):
        raise ValueError("V2 comparators do not cover all target folds, budgets, and seeds")
    references = {
        target: {(budget, method): np.stack([curves[target][budget, method, draw["seed"]] for draw in split["draws"]])
                 for budget in split["budgets"][1:] for method in (RIDGE, TARGET_MEAN)}
        for target in curves
    }
    return references, score_hash


def summarize(target, results, comparators, condition_weights, seed_weights):
    rows = []
    for budget, metrics in sorted(results.items()):
        error = metrics[:, :, 0]
        row = {"target_cell_line": target, "budget": budget,
               "test_conditions": error.shape[1], "adaptation_seeds": error.shape[0]}
        for i, metric in enumerate(METRICS):
            values = metrics[:, :, i]
            finite = values[np.isfinite(values)]
            row[f"mean_{metric}"] = float(finite.mean()) if len(finite) else None
        for method in (RIDGE, TARGET_MEAN):
            reference = comparators[budget, method]
            difference = error - reference
            low, high = intervals(condition_seed_bootstrap(difference, condition_weights, seed_weights))
            row[f"{method}_mean_delta_mae"] = float(reference.mean())
            row[f"mean_mae_minus_{method}"] = float(difference.mean())
            row[f"paired_{method}_ci_low"] = low
            row[f"paired_{method}_ci_high"] = high
            row[f"conditions_improved_vs_{method}"] = int((difference.mean(axis=0) < 0.0).sum())
        rows.append(row)
    return rows


def evaluate(data_dir, split_path, baselines, output):
    split = json.loads(split_path.read_bytes())
    split_sha = sha256_file(split_path)
    cache_sha = sha256_file(data_dir / "manifest.json")
    comparators, comparator_sha = load_comparators(baselines, split, split_sha, cache_sha)
    n_test = len(split["partitions"]["target_test"])
    n_seeds = len(split["draws"])
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    condition_weights = rng.multinomial(n_test, np.full(n_test, 1 / n_test), size=BOOTSTRAP_REPEATS) / n_test
    seed_weights = rng.multinomial(n_seeds, np.full(n_seeds, 1 / n_seeds), size=BOOTSTRAP_REPEATS) / n_seeds
    output.parent.mkdir(parents=True, exist_ok=True)
    fit_records, by_fold = [], []
    results_by_budget = defaultdict(list)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix="v2-weights-") as temporary:
        staging = Path(temporary)
        with (staging / "by_condition.csv").open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(SCORE_FIELDS)
            for definition in split["outer_folds"]:
                target = definition["target"]
                fold = MulticellFold(target, data_dir, split_path)
                predictions, records = make_weighted_predictions(fold)
                fit_records.extend(records)
                print(f"{target}: fitted {len(predictions)} weight vectors before opening target test", flush=True)
                scores = fold.score_test(predictions, lambda values, truth: score_fold(writer, target, values, truth))
                del predictions
                results = {budget: scores[budget, WEIGHTED, ""] for budget in split["budgets"][1:]}
                if any(values.shape != (n_seeds, n_test, len(METRICS)) for values in results.values()):
                    raise ValueError(f"Incomplete weighted scores for {target}")
                by_fold.extend(summarize(target, results, comparators[target], condition_weights, seed_weights))
                for budget, values in results.items():
                    results_by_budget[budget].append(values)
        macro = {budget: average_curves(values) for budget, values in results_by_budget.items()}
        references = {key: np.mean([values[key] for values in comparators.values()], axis=0)
                      for key in next(iter(comparators.values()))}
        write_table(staging / "summary.csv", summarize("macro", macro, references, condition_weights, seed_weights))
        write_table(staging / "by_fold.csv", by_fold)
        write_table(staging / "fit_audit.csv", fit_records)
        run = {
            "split_sha256": split_sha, "cache_sha256": cache_sha,
            "comparator_scores_sha256": comparator_sha, "python": platform.python_version(), "numpy": np.__version__,
            "budgets": split["budgets"][1:], "adaptation_seeds": n_seeds, "test_conditions_per_target": n_test,
            "ridge_strength": RIDGE_STRENGTH,
            "objective": "On the adaptation prefix, center each source and target by its per-gene mean. Fit one "
                         "nonnegative coefficient per source. Minimize squared error plus scale penalty times "
                         "(sum coefficients - 1)^2 and contrast penalty times squared deviations from their mean.",
            "scale_penalty": "Ridge strength times squared norm of the equally pooled centered adaptation input. "
                             "Use mean source power when the pooled centered input is zero.",
            "contrast_penalty": "Ridge strength times mean squared norm of the centered source adaptation inputs",
            "aggregation": "Equal weight per test condition, adaptation seed, and fixed target cell line",
            "bootstrap": {"seed": BOOTSTRAP_SEED, "repeats": BOOTSTRAP_REPEATS,
                          "pairing": "Resample shared condition IDs and seeds; keep the four target lines fixed"},
        }
        (staging / "run.json").write_text(json.dumps(run, indent=2) + "\n", encoding="utf-8")
        output.mkdir(parents=True, exist_ok=True)
        for path in sorted(staging.iterdir(), key=lambda entry: entry.name == "run.json"):
            path.replace(output / path.name)
    print(f"V2 source-weight comparison written to {output}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=MULTICELL_DATA)
    parser.add_argument("--split", type=Path, default=SPLIT)
    parser.add_argument("--baselines", type=Path, default=BASELINES)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    evaluate(args.data_dir, args.split, args.baselines, args.output)

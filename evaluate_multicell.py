"""Run the locked four-cell-line CPU baselines without fitting on target test outcomes."""

import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import platform
import tempfile
from typing import NamedTuple

import numpy as np

from evaluate_cpu import BOOTSTRAP_REPEATS, BOOTSTRAP_SEED, TOP_K, top_response_genes
from evaluate_formal import (
    RESIDUAL, RIDGE, TARGET_MEAN, adaptation_predictions, condition_seed_bootstrap,
    fit_linear_calibration, intervals, write_table,
)
from multicell_data import MULTICELL_DATA, MulticellFold
from prepare_cpu import sha256_file
from split_formal import RIDGE_STRENGTH
from split_multicell import ROOT, SPLIT


OUTPUT = ROOT / "results" / "v2_baselines"
SINGLE = "direct_single"
SINGLE_AVERAGE = "direct_single_average"
DIRECT = "direct_three_source"
METRICS = ("delta_mae", "delta_mae_target_masked", "delta_pearson", "top50_abs_response_recall")
SCORE_FIELDS = ("target_cell_line", "budget", "seed", "method", "source_cell_line", "target_ensembl_id",
                "target_case_cells", "target_gem_groups", "target_in_gene_axis", *METRICS)


class Run(NamedTuple):
    budget: int
    seed: object
    method: str
    source: str = ""


def make_predictions(fold):
    reference = fold.source_panels("source_fit")
    source_mean = np.mean([panel["delta"].mean(axis=0) for panel in reference.values()], axis=0)
    del reference
    fits = {}
    fit_records = []
    for budget in fold.split["budgets"][1:]:
        for draw in fold.split["draws"]:
            seed = draw["seed"]
            chosen, responses = fold.adaptation(budget, seed)
            pooled = np.mean([responses[line] for line in fold.sources], axis=0)
            fit = fit_linear_calibration(pooled, responses[fold.target], RIDGE_STRENGTH)
            fits[budget, seed] = fit
            fit_records.append({
                "target_cell_line": fold.target, "budget": budget, "seed": seed,
                "target_conditions_used": len(chosen), "ridge_slope": fit[2],
                "adaptation_prefix_sha256": hashlib.sha256("\n".join(chosen).encode()).hexdigest(),
            })

    source_test = fold.source_panels("target_test")
    direct = np.mean([panel["delta"] for panel in source_test.values()], axis=0)
    predictions = {
        Run(0, None, "no_change"): np.broadcast_to(0.0, direct.shape),
        Run(0, None, "source_reference_mean"): np.broadcast_to(source_mean, direct.shape),
        Run(0, None, DIRECT): direct,
    }
    for line, panel in source_test.items():
        predictions[Run(0, None, SINGLE, line)] = panel["delta"]
    for (budget, seed), fit in fits.items():
        for method, values in adaptation_predictions(direct, fit).items():
            predictions[Run(budget, seed, method)] = values
    return predictions, fit_records


def score_fold(writer, target, predictions, truth):
    observed = truth["delta"]
    observed_centered = observed - observed.mean(axis=1, keepdims=True)
    observed_norm = np.linalg.norm(observed_centered, axis=1)
    observed_top = [top_response_genes(row) for row in observed]
    genes = truth["genes"]
    ids = truth["target_ids"]
    columns = np.minimum(np.searchsorted(genes, ids), len(genes) - 1)
    in_axis = genes[columns] == ids
    summaries = defaultdict(list)
    for run, predicted in predictions.items():
        errors = np.abs(predicted - observed)
        mae = errors.mean(axis=1)
        masked_mae = (errors.sum(axis=1) - errors[np.arange(len(ids)), columns] * in_axis) / (len(genes) - in_axis)
        centered = predicted - predicted.mean(axis=1, keepdims=True)
        denominator = np.linalg.norm(centered, axis=1) * observed_norm
        pearson = np.divide(np.einsum("ij,ij->i", centered, observed_centered), denominator,
                            out=np.full(len(ids), np.nan), where=denominator > 0)
        predicted_top = ([top_response_genes(predicted[0])] * len(ids) if predicted.strides[0] == 0
                         else map(top_response_genes, predicted))
        recall = np.array([len(a & b) / len(b) if b else np.nan for a, b in zip(predicted_top, observed_top)])
        metrics = np.column_stack((mae, masked_mae, pearson, recall))
        summaries[run.budget, run.method, run.source].append(metrics)
        writer.writerows(
            (target, *run, target_id, int(cases), int(batches), bool(present),
             *(float(value) if np.isfinite(value) else "" for value in row))
            for target_id, cases, batches, present, row in zip(
                ids, truth["case_counts"], truth["batch_counts"], in_axis, metrics
            )
        )
    return {key: np.stack(runs) for key, runs in summaries.items()}


def average_curves(curves):
    values = np.stack(curves)
    finite = np.isfinite(values)
    count = finite.sum(axis=0)
    return np.divide(np.where(finite, values, 0.0).sum(axis=0), count,
                     out=np.full(values.shape[1:], np.nan), where=count > 0)


def summarize(target, summaries, condition_weights, seed_weights):
    bootstrap = {key: condition_seed_bootstrap(values[:, :, 0], condition_weights, seed_weights)
                 for key, values in summaries.items()}
    direct_key = (0, DIRECT, "")
    rows = []
    for key, values in sorted(summaries.items()):
        budget, method, source = key
        mae = values[:, :, 0]
        direct_difference = mae - summaries[direct_key][:, :, 0]
        low, high = intervals(bootstrap[key] - bootstrap[direct_key])
        row = {
            "target_cell_line": target, "budget": budget, "method": method, "source_cell_line": source,
            "test_conditions": mae.shape[1], "adaptation_seeds": mae.shape[0] if budget else 0,
            "mean_mae_minus_three_source_direct": float(direct_difference.mean()),
            "paired_direct_ci_low": low, "paired_direct_ci_high": high,
            "mean_mae_minus_target_mean": None, "paired_target_mean_ci_low": None, "paired_target_mean_ci_high": None,
        }
        if budget:
            target_mean_key = (budget, TARGET_MEAN, "")
            difference = mae - summaries[target_mean_key][:, :, 0]
            mean_low, mean_high = intervals(bootstrap[key] - bootstrap[target_mean_key])
            row.update(mean_mae_minus_target_mean=float(difference.mean()),
                       paired_target_mean_ci_low=mean_low, paired_target_mean_ci_high=mean_high)
        for i, metric in enumerate(METRICS):
            values_for_metric = values[:, :, i]
            finite = values_for_metric[np.isfinite(values_for_metric)]
            row[f"mean_{metric}"] = float(finite.mean()) if len(finite) else None
        rows.append(row)
    return rows


def evaluate(data_dir, split_path, output):
    split = json.loads(split_path.read_bytes())
    n_test = len(split["partitions"]["target_test"])
    n_seeds = len(split["draws"])
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    condition_weights = rng.multinomial(n_test, np.full(n_test, 1 / n_test), size=BOOTSTRAP_REPEATS) / n_test
    seed_weights = rng.multinomial(n_seeds, np.full(n_seeds, 1 / n_seeds), size=BOOTSTRAP_REPEATS) / n_seeds
    output.parent.mkdir(parents=True, exist_ok=True)
    fit_records = []
    per_fold = []
    macro_curves = defaultdict(list)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix="v2-baselines-") as temporary:
        staging = Path(temporary)
        with (staging / "by_condition.csv").open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(SCORE_FIELDS)
            for definition in split["outer_folds"]:
                target = definition["target"]
                fold = MulticellFold(target, data_dir, split_path)
                predictions, fits = make_predictions(fold)
                fit_records.extend(fits)
                print(f"{target}: prepared {len(predictions)} predictions before opening target test", flush=True)
                scores = fold.score_test(predictions, lambda values, truth: score_fold(writer, target, values, truth))
                del predictions
                for (budget, method, source), values in scores.items():
                    expected = (n_seeds if budget else 1, n_test, len(METRICS))
                    if values.shape != expected:
                        raise ValueError(f"Incomplete V2 result for {target} {budget} {method} {source}")
                single_scores = [scores[0, SINGLE, source] for source in fold.sources]
                scores[0, SINGLE_AVERAGE, ""] = average_curves(single_scores)
                per_fold.extend(summarize(target, scores, condition_weights, seed_weights))
                for key, values in scores.items():
                    if not key[2]:
                        macro_curves[key].append(values)
        macro = {key: average_curves(values) for key, values in macro_curves.items()}
        if any(len(values) != len(split["outer_folds"]) for values in macro_curves.values()):
            raise ValueError("Macro averages must cover all four target cell lines")
        write_table(staging / "summary.csv", summarize("macro", macro, condition_weights, seed_weights))
        write_table(staging / "by_fold.csv", per_fold)
        write_table(staging / "fit_audit.csv", fit_records)
        run = {
            "split_sha256": sha256_file(split_path), "cache_sha256": sha256_file(data_dir / "manifest.json"),
            "python": platform.python_version(), "numpy": np.__version__, "budgets": split["budgets"],
            "test_conditions_per_target": n_test, "adaptation_seeds": n_seeds, "genes": split["expression_genes"],
            "ridge_strength": RIDGE_STRENGTH, "top_k": TOP_K,
            "zero_shot_source_reference": "Equal mean across the three source lines and their source_fit conditions",
            "few_shot_source_input": "Equal mean of corresponding perturbation responses in the three source lines",
            "aggregation": "Equal weights over conditions, adaptation seeds, and the four fixed target lines. "
                           "The single-source average first averages the three directions for each target. "
                           "Undefined Pearson or recall values are omitted.",
            "bootstrap": {"repeats": BOOTSTRAP_REPEATS, "seed": BOOTSTRAP_SEED,
                          "pairing": "Resample test conditions and adaptation seeds, shared across methods and "
                                     "across the four fixed target lines for the macro intervals"},
            "target_test_access": "All predictions in an outer fold are produced before its target test outcomes are opened",
        }
        (staging / "run.json").write_text(json.dumps(run, indent=2) + "\n", encoding="utf-8")
        output.mkdir(parents=True, exist_ok=True)
        for path in sorted(staging.iterdir(), key=lambda entry: entry.name == "run.json"):
            path.replace(output / path.name)
    print(f"V2 CPU baselines written to {output}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=MULTICELL_DATA)
    parser.add_argument("--split", type=Path, default=SPLIT)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    evaluate(args.data_dir, args.split, args.output)

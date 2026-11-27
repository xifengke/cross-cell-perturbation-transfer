"""Run the locked zero-shot and few-shot comparisons on the formal RPE1 test set."""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np

from evaluate_cpu import (
    BOOTSTRAP_REPEATS, BOOTSTRAP_SEED, DIRECT, load_panel, score_predictions,
    zero_shot_predictions,
)
from prepare_cpu import sha256_file
from prepare_formal import FORMAL_DATA, adaptation_union
from split_formal import ROOT, SPLIT, read_formal_split
from stage1_audit import write_csv


TARGET_MEAN = "target_mean"
RESIDUAL = "mean_residual"
RIDGE = "ridge"
OUTPUT = ROOT / "results" / "stage3"


def fit_linear_calibration(source, target, strength):
    """One shared ridge slope, with a separate intercept for each gene."""
    source_mean = source.mean(axis=0)
    target_mean = target.mean(axis=0)
    source_centered = source - source_mean
    target_centered = target - target_mean
    source_ss = np.square(source_centered).sum()
    cross_product = (source_centered * target_centered).sum()
    penalty = strength * source_ss
    slope = float((cross_product + penalty) / (source_ss + penalty)) if source_ss else 1.0
    return source_mean, target_mean, slope


def adaptation_predictions(source_test, fit):
    source_mean, target_mean, slope = fit
    centered = source_test - source_mean
    return {
        TARGET_MEAN: np.broadcast_to(target_mean, source_test.shape),
        RESIDUAL: target_mean + centered,
        RIDGE: target_mean + slope * centered,
    }


def intervals(values):
    lower, upper = np.quantile(values, [0.025, 0.975])
    return float(lower), float(upper)


def condition_seed_bootstrap(mae, condition_weights, seed_weights):
    if len(mae) == 1:
        return condition_weights @ mae[0]
    seed_average_by_condition = seed_weights @ mae
    return np.einsum("ij,ij->i", condition_weights, seed_average_by_condition)


def mean_defined(groups, field):
    defined = [row[field] for rows in groups for row in rows if row[field] is not None]
    return (float(np.mean(defined)) if defined else None), len(defined)


def summarize(buckets, n_test, n_seeds):
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    condition_weights = rng.multinomial(
        n_test, np.full(n_test, 1 / n_test), size=BOOTSTRAP_REPEATS
    ) / n_test
    seed_weights = rng.multinomial(
        n_seeds, np.full(n_seeds, 1 / n_seeds), size=BOOTSTRAP_REPEATS
    ) / n_seeds
    matrices = {
        key: np.array([[row["delta_mae"] for row in rows] for rows in groups])
        for key, groups in buckets.items()
    }
    for (budget, model), mae in matrices.items():
        expected = (n_seeds if budget else 1, n_test)
        if mae.shape != expected:
            raise ValueError(f"Incomplete paired scores for {budget}, {model}")
    bootstrap = {
        key: condition_seed_bootstrap(mae, condition_weights, seed_weights)
        for key, mae in matrices.items()
    }
    direct_mae = matrices[(0, DIRECT)]
    direct_boot = bootstrap[(0, DIRECT)]
    summary = []
    per_seed = []
    for (budget, model), groups in buckets.items():
        key = budget, model
        mae = matrices[key]
        diff = mae - direct_mae
        mae_low, mae_high = intervals(bootstrap[key])
        diff_low, diff_high = intervals(bootstrap[key] - direct_boot)
        pearson, pearson_defined = mean_defined(groups, "delta_pearson")
        recall, _ = mean_defined(groups, "top50_abs_response_recall")
        masked, _ = mean_defined(groups, "delta_mae_target_masked")
        vs_mean = mean_low = mean_high = None
        if budget > 0:
            mean_key = budget, TARGET_MEAN
            vs_mean = float((mae - matrices[mean_key]).mean())
            mean_low, mean_high = intervals(bootstrap[key] - bootstrap[mean_key])
        seed_means = mae.mean(axis=1)
        summary.append({
            "budget": budget, "model": model, "test_conditions": n_test,
            "adaptation_seeds": n_seeds if budget else 0,
            "mean_delta_mae": float(mae.mean()), "mae_ci_low": mae_low, "mae_ci_high": mae_high,
            "mean_mae_minus_direct": float(diff.mean()),
            "paired_direct_ci_low": diff_low, "paired_direct_ci_high": diff_high,
            "mean_mae_minus_target_mean": vs_mean,
            "paired_target_mean_ci_low": mean_low, "paired_target_mean_ci_high": mean_high,
            "sd_of_seed_mean_mae": float(seed_means.std(ddof=1)) if budget else None,
            "mean_delta_pearson": pearson, "pearson_defined_scores": pearson_defined,
            "mean_top50_abs_response_recall": recall, "mean_delta_mae_target_masked": masked,
        })
        per_seed.extend({
            "budget": budget, "model": model, "seed": rows[0]["seed"],
            "test_conditions": n_test, "mean_delta_mae": float(seed_mae),
            "mean_mae_minus_direct": float(seed_diff.mean()),
        } for rows, seed_mae, seed_diff in zip(groups, seed_means, diff))
    return summary, per_seed


def add_scores(buckets, rows, budget, seed):
    by_model = defaultdict(list)
    for row in rows:
        by_model[row["model"]].append({"budget": budget, "seed": seed, **row})
    for model, scores in by_model.items():
        buckets[(budget, model)].append(scores)


def write_table(path, rows):
    write_csv(path, rows[0].keys(), (row.values() for row in rows))


def evaluate(data_dir, split_path, output):
    manifest_path = data_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    split_sha = sha256_file(split_path)
    if split_sha != manifest["split_sha256"]:
        raise ValueError("The split is inconsistent with the response cache")
    split = read_formal_split(split_path)
    test = split["rpe1_test"]
    references = split["adaptation_pool_and_k562_reference"]
    adaptation = adaptation_union(split)
    source = load_panel(data_dir, manifest, "K562", references + test)
    target_adaptation = load_panel(data_dir, manifest, "RPE1_adaptation", adaptation)
    if not np.array_equal(source["genes"], target_adaptation["genes"]):
        raise ValueError("The adaptation and source gene axes differ")
    reference_index = {name: i for i, name in enumerate(references)}
    adaptation_index = {name: i for i, name in enumerate(adaptation)}
    if not np.array_equal(source["target_ids"][[reference_index[name] for name in adaptation]],
                          target_adaptation["target_ids"]):
        raise ValueError("Perturbed target IDs differ across the adaptation panels")

    baselines = zero_shot_predictions(source["delta"], len(references))
    fits = {}
    fit_records = []
    for budget in split["budgets"][1:]:
        for draw in split["draws"]:
            seed = draw["seed"]
            chosen = draw["ordered_conditions"][:budget]
            source_adapt = source["delta"][[reference_index[name] for name in chosen]]
            target_adapt = target_adaptation["delta"][[adaptation_index[name] for name in chosen]]
            fit = fit_linear_calibration(source_adapt, target_adapt, split["ridge"]["strength"])
            fits[(budget, seed)] = fit
            fit_records.append({
                "budget": budget, "seed": seed, "target_conditions_used": len(chosen),
                "adaptation_prefix_sha256": hashlib.sha256("\n".join(chosen).encode()).hexdigest(),
                "ridge_slope": fit[2],
            })
    print("Source baselines and all adaptation fits complete. Opening RPE1 test for scoring.",
          flush=True)

    target = load_panel(data_dir, manifest, "RPE1_test", test)
    if not np.array_equal(source["genes"], target["genes"]):
        raise ValueError("The source and test gene axes differ")
    n_reference = len(references)
    if not np.array_equal(source["target_ids"][n_reference:], target["target_ids"]):
        raise ValueError("Perturbed target IDs differ across the test panels")
    direct = baselines[DIRECT]
    buckets = defaultdict(list)
    add_scores(buckets, score_predictions(baselines, source, target, test, n_reference), 0, None)
    for (budget, seed), fit in fits.items():
        predictions = adaptation_predictions(direct, fit)
        rows = score_predictions(predictions, source, target, test, n_reference, direct)
        add_scores(buckets, rows, budget, seed)
        print(f"Scored {budget:2d} target conditions for seed {seed}", flush=True)
    if any([row["condition"] for row in group] != test
           for groups in buckets.values() for group in groups):
        raise ValueError("Test condition order is inconsistent across runs")
    summary, per_seed = summarize(buckets, len(test), len(split["draws"]))
    detailed = [row for groups in buckets.values() for group in groups for row in group]
    output.mkdir(parents=True, exist_ok=True)
    write_table(output / "by_condition.csv", detailed)
    write_table(output / "summary.csv", summary)
    write_table(output / "by_seed.csv", per_seed)
    write_table(output / "fit_audit.csv", fit_records)
    record = {
        "scope": split["scope"],
        "split_sha256": split_sha,
        "input_manifest_sha256": sha256_file(manifest_path),
        "archive_record": manifest["zenodo_record"],
        "feature_count": len(target["genes"]),
        "feature_order_sha256": hashlib.sha256("\n".join(target["genes"]).encode()).hexdigest(),
        "test_conditions": len(test),
        "source_reference_conditions": n_reference,
        "adaptation_union_conditions": len(adaptation),
        "scored_rows": len(detailed),
        "test_target_responses_used_for_fit": 0,
        "budget_zero_target_responses_used_for_fit": 0,
        "adaptation_model_definitions": {
            TARGET_MEAN: "Mean target adaptation response, same for all test conditions",
            RESIDUAL: "Matching source response plus mean target-minus-source adaptation residual",
            RIDGE: "One pooled slope shrunk toward 1 plus a gene-specific intercept",
        },
        "ridge": split["ridge"],
        "intervals": {
            "type": "95% paired percentile bootstrap across test conditions and adaptation draws. "
                    "Baseline resampling uses test conditions only. Resampling is shared by models.",
            "seed": BOOTSTRAP_SEED, "repeats": BOOTSTRAP_REPEATS,
        },
        "versions": {key: manifest[key] for key in ("python", "numpy", "h5py")},
    }
    (output / "run.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {len(detailed)} scores and {len(summary)} summaries to {output}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=FORMAL_DATA)
    parser.add_argument("--split", type=Path, default=SPLIT)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    evaluate(args.data_dir, args.split, args.output)

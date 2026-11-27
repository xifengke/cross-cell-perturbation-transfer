"""Compare source weighting across agreement strata using V2 source validation only."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import tempfile

import numpy as np

from evaluate_cpu import BOOTSTRAP_REPEATS, BOOTSTRAP_SEED
from evaluate_formal import fit_linear_calibration, intervals, write_table
from evaluate_source_weights import fit_source_weights
from multicell_data import MULTICELL_DATA, MulticellFold
from prepare_cpu import sha256_file
from split_cpu import hash_order
from split_formal import RIDGE_STRENGTH
from split_multicell import ROOT, SPLIT


OUTPUT = ROOT / "results" / "v2_source_agreement"
TASK_FIELDS = ("outer_target", "pseudo_target", "source_a", "source_b")
STRATA = ("low", "middle", "high")
SCORE_FIELDS = (*TASK_FIELDS, "budget", "seed", "target_ensembl_id", "source_agreement_pearson",
                "stratum", "equal_ridge_delta_mae", "weighted_ridge_delta_mae")


def pairwise_response_agreement(source_query):
    centered = source_query - source_query.mean(axis=2, keepdims=True)
    denominator = np.linalg.norm(centered[0], axis=1) * np.linalg.norm(centered[1], axis=1)
    agreement = np.divide(np.einsum("ij,ij->i", centered[0], centered[1]), denominator,
                          out=np.full(source_query.shape[1], np.nan), where=denominator > 0)
    return np.clip(agreement, -1.0, 1.0)


def agreement_strata(source_query, conditions):
    agreement = pairwise_response_agreement(source_query)
    valid = np.flatnonzero(np.isfinite(agreement))
    ranked = sorted(valid, key=lambda i: (agreement[i], conditions[i]))
    strata = np.full(len(conditions), "undefined", dtype="<U9")
    for name, indices in zip(STRATA, np.array_split(np.array(ranked, dtype=int), len(STRATA))):
        strata[indices] = name
    return agreement, strata


def calibrated_predictions(source_support, pseudo_support, source_query):
    equal_input = source_support.mean(axis=0)
    source_mean, target_mean, equal_scale = fit_linear_calibration(equal_input, pseudo_support, RIDGE_STRENGTH)
    equal_pred = target_mean + equal_scale * (source_query.mean(axis=0) - source_mean)
    fit = fit_source_weights(source_support, pseudo_support)
    weighted_pred = fit.target_mean + np.einsum("s,scg->cg", fit.coefficients,
                                                source_query - fit.source_means[:, None])
    return equal_pred, weighted_pred, equal_scale, fit.coefficients


def evaluate_task(task, fit_panels, validation_panels, conditions, support_draws, budgets, writer):
    metadata = dict(zip(TASK_FIELDS, task))
    _, pseudo, source_a, source_b = task
    sources = (source_a, source_b)
    source_query = np.stack([validation_panels[line]["delta"] for line in sources])
    agreement, strata = agreement_strata(source_query, conditions)
    fits, stability, curves = [], [], {}
    for budget in budgets:
        trials, weights = [], []
        for seed, (ids, indices) in support_draws.items():
            chosen = indices[:budget]
            source_support = np.stack([fit_panels[line]["delta"][chosen] for line in sources])
            pseudo_support = fit_panels[pseudo]["delta"][chosen]
            equal, weighted, equal_scale, coefficients = calibrated_predictions(source_support, pseudo_support, source_query)
            truth = validation_panels[pseudo]["delta"]
            errors = np.column_stack((np.abs(equal - truth).mean(axis=1), np.abs(weighted - truth).mean(axis=1)))
            trials.append(errors)
            scale = float(coefficients.sum())
            weight_a = float(coefficients[0] / scale) if scale else None
            if weight_a is not None:
                weights.append(weight_a)
            fits.append({**metadata, "budget": budget, "seed": seed, "conditions_used": len(chosen),
                         "support_sha256": hashlib.sha256("\n".join(ids[:budget]).encode()).hexdigest(),
                         "equal_ridge_scale": equal_scale, "weighted_ridge_scale": scale,
                         "coefficient_a": coefficients[0], "coefficient_b": coefficients[1], "weight_a": weight_a})
            writer.writerows((
                *task, budget, seed, condition, float(correlation) if np.isfinite(correlation) else "", str(stratum),
                float(equal_mae), float(weighted_mae),
            ) for condition, correlation, stratum, (equal_mae, weighted_mae)
                in zip(conditions, agreement, strata, errors))
        curves[budget] = np.stack(trials)
        stability.append({
            **metadata, "budget": budget, "seeds_with_defined_weights": len(weights),
            "source_a_weight_mean": float(np.mean(weights)) if weights else None,
            "source_a_weight_sd": float(np.std(weights, ddof=1)) if len(weights) > 1 else None,
            "source_a_weight_min": min(weights) if weights else None, "source_a_weight_max": max(weights) if weights else None,
            "dominant_source_changes_across_seeds": bool(weights and min(weights) < 0.5 < max(weights)),
        })
    return agreement, strata, curves, fits, stability


def comparison(curves, mask, agreement):
    n_pairs = int(mask.sum())
    totals = np.where(mask[:, None, :, None], curves, 0.0).sum(axis=(0, 1, 2))
    equal, weighted = totals / (curves.shape[1] * n_pairs)
    correlations = agreement[mask & np.isfinite(agreement)]
    task_diff = np.where(mask[:, None], curves[..., 1] - curves[..., 0], 0.0).sum(axis=(1, 2))
    return {"task_condition_pairs": n_pairs, "pseudo_tasks": int(mask.any(axis=1).sum()),
            "mean_source_agreement_pearson": float(correlations.mean()) if len(correlations) else None,
            "equal_ridge_mean_delta_mae": float(equal), "weighted_ridge_mean_delta_mae": float(weighted),
            "weighted_minus_equal_mae": float(weighted - equal),
            "tasks_with_lower_weighted_mae": int((task_diff < 0.0).sum())}


def bootstrap_difference(curves, mask, condition_weights, seed_weights):
    differences = curves[..., 1] - curves[..., 0]
    gains = np.where(mask[:, None], differences, 0.0).sum(axis=0)
    numerator = np.einsum("ij,ij->i", seed_weights @ gains, condition_weights)
    denominator = condition_weights @ mask.sum(axis=0)
    return np.divide(numerator, denominator, out=np.full(len(numerator), np.nan), where=denominator > 0)


def summarize(tasks, results, budgets, seed_count):
    agreement = np.stack([task[0] for task in results])
    strata = np.stack([task[1] for task in results])
    tags = ("all", *STRATA, "undefined")
    n_conditions = strata.shape[1]
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    condition_weights = rng.multinomial(n_conditions, np.full(n_conditions, 1 / n_conditions), BOOTSTRAP_REPEATS)
    seed_weights = rng.multinomial(seed_count, np.full(seed_count, 1 / seed_count), BOOTSTRAP_REPEATS) / seed_count
    summary, by_task, contrasts = [], [], []
    for budget in budgets:
        curves = np.stack([result[2][budget] for result in results])
        estimates, replicates = {}, {}
        for tag in tags:
            mask = np.ones_like(strata, dtype=bool) if tag == "all" else strata == tag
            if not mask.any():
                continue
            values = comparison(curves, mask, agreement)
            samples = bootstrap_difference(curves, mask, condition_weights, seed_weights)
            low, high = intervals(samples[np.isfinite(samples)])
            estimates[tag], replicates[tag] = values["weighted_minus_equal_mae"], samples
            summary.append({"budget": budget, "stratum": tag, **values, "paired_ci_low": low, "paired_ci_high": high})
            for i, task in enumerate(tasks):
                if mask[i].any():
                    by_task.append({**dict(zip(TASK_FIELDS, task)), "budget": budget, "stratum": tag,
                                    **comparison(curves[i:i + 1], mask[i:i + 1], agreement[i:i + 1])})
        if "low" in estimates and "high" in estimates:
            contrast = replicates["low"] - replicates["high"]
            low, high = intervals(contrast[np.isfinite(contrast)])
            contrasts.append({"budget": budget, "low_minus_high_weighting_effect": estimates["low"] - estimates["high"],
                              "paired_ci_low": low, "paired_ci_high": high})
    return summary, by_task, contrasts


def evaluate(data_dir, split_path, output):
    split = json.loads(split_path.read_bytes())
    conditions = split["partitions"]["source_validation"]
    fit_ids = split["partitions"]["source_fit"]
    budgets = split["budgets"][1:]
    fit_index = {target: i for i, target in enumerate(fit_ids)}
    if set(fit_ids) & set(conditions):
        raise ValueError("Source fit and validation conditions overlap")
    support = {}
    for draw in split["draws"]:
        seed = draw["seed"]
        selected = hash_order(fit_ids, f"v2-inner-adapt:{seed}")[:max(budgets)]
        support[seed] = selected, [fit_index[target] for target in selected]

    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix="v2-agreement-") as temporary:
        staging = Path(temporary)
        tasks, results, fittings, weight_stability = [], [], [], []
        with (staging / "by_condition.csv").open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(SCORE_FIELDS)
            for definition in split["outer_folds"]:
                fold = MulticellFold(definition["target"], data_dir, split_path)
                fit = fold.source_panels("source_fit")
                validation = fold.source_panels("source_validation")
                for pseudo in fold.sources:
                    task = (fold.target, pseudo, *(line for line in fold.sources if line != pseudo))
                    agreement, strata, curves, records, stability = evaluate_task(
                        task, fit, validation, conditions, support, budgets, writer,
                    )
                    tasks.append(task)
                    results.append((agreement, strata, curves))
                    fittings.extend(records)
                    weight_stability.extend(stability)
                print(f"{fold.target} held out: {len(fold.sources)} source-validation tasks scored", flush=True)
        summary, by_task, contrasts = summarize(tasks, results, budgets, len(support))
        write_table(staging / "summary.csv", summary)
        write_table(staging / "by_task.csv", by_task)
        if contrasts:
            write_table(staging / "agreement_contrasts.csv", contrasts)
        write_table(staging / "fit_audit.csv", fittings)
        write_table(staging / "weight_stability.csv", weight_stability)
        run = {
            "split_sha256": sha256_file(split_path), "cache_sha256": sha256_file(data_dir / "manifest.json"),
            "pseudo_tasks": len(tasks), "source_validation_conditions": len(conditions), "budgets": budgets,
            "support_draws": {seed: ids for seed, (ids, _) in support.items()}, "ridge_strength": RIDGE_STRENGTH,
            "panels": ["source_fit", "source_validation"],
            "agreement_strata": "Rank defined Pearson correlations between the two source response vectors "
                                "within each validation task. Break ties by target ID and split into three equal-sized "
                                "rank groups; report undefined correlations separately.",
            "bootstrap": {"seed": BOOTSTRAP_SEED, "repeats": BOOTSTRAP_REPEATS,
                          "pairing": "Share resampled validation condition IDs and seeds across the fixed pseudo tasks. "
                                     "Keep source-defined strata fixed and pool task-condition pairs within a stratum."},
        }
        (staging / "run.json").write_text(json.dumps(run, indent=2) + "\n", encoding="utf-8")
        output.mkdir(parents=True, exist_ok=True)
        for path in sorted(staging.iterdir(), key=lambda entry: entry.name == "run.json"):
            path.replace(output / path.name)
    print(f"V2 source-validation agreement diagnostic written to {output}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=MULTICELL_DATA)
    parser.add_argument("--split", type=Path, default=SPLIT)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    evaluate(args.data_dir, args.split, args.output)

"""Verify the V2 source-weight fits, test predictions, and paired comparisons."""

import csv
import hashlib
from itertools import groupby
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

from evaluate_cpu import BOOTSTRAP_REPEATS, BOOTSTRAP_SEED
from evaluate_formal import RIDGE, TARGET_MEAN
from evaluate_multicell import OUTPUT as BASELINES
from evaluate_source_weights import OUTPUT, WEIGHTED
from multicell_data import MULTICELL_DATA, panel_targets
from prepare_cpu import sha256_file
from split_formal import RIDGE_STRENGTH
from split_multicell import ROOT, SPLIT
from verify_multicell_baselines import group_key, panel, read_table


def check_fits(split):
    targets = {fold["target"]: fold["sources"] for fold in split["outer_folds"]}
    adaptation_index = {target: pos for pos, target in enumerate(panel_targets(split)["adaptation"])}
    draws = {draw["seed"]: draw["ordered_targets"] for draw in split["draws"]}
    support = {line: panel(line, "adaptation")["delta"] for line in targets}
    baseline_fits = {(row["target_cell_line"], int(row["budget"]), int(row["seed"])): row
                     for row in read_table(BASELINES / "fit_audit.csv")}
    fits = {}
    max_optimality_error = 0.0
    improvements = []
    weight_vectors = []
    for row in read_table(OUTPUT / "fit_audit.csv"):
        target, budget, seed = row["target_cell_line"], int(row["budget"]), int(row["seed"])
        key = target, budget, seed
        assert key not in fits
        sources = targets[target]
        chosen = draws[seed][:budget]
        digest = hashlib.sha256("\n".join(chosen).encode()).hexdigest()
        base_fit = baseline_fits[key]
        assert row["adaptation_prefix_sha256"] == base_fit["adaptation_prefix_sha256"] == digest
        assert int(row["target_conditions_used"]) == int(base_fit["target_conditions_used"]) == budget
        assert not row[f"coefficient_{target}"] and not row[f"weight_{target}"]
        coefficients = np.array([float(row[f"coefficient_{line}"]) for line in sources])
        assert np.all(coefficients >= 0.0)
        scale = float(row["overall_scale"])
        np.testing.assert_allclose(scale, coefficients.sum(), rtol=0, atol=1e-12)
        if scale:
            w = np.array([float(row[f"weight_{line}"]) for line in sources])
            np.testing.assert_allclose(w, coefficients / scale, rtol=0, atol=1e-12)
            weight_vectors.append(w)
        else:
            assert all(not row[f"weight_{line}"] for line in sources)

        index = [adaptation_index[condition] for condition in chosen]
        source = np.stack([support[line][index] for line in sources])
        target_values = support[target][index]
        source_means = source.mean(axis=1)
        target_mean = target_values.mean(axis=0)
        x = source - source_means[:, None]
        y = target_values - target_mean
        powers = [float(np.sum(line * line)) for line in x]
        average_power = float(np.mean(powers))
        pooled = np.add.reduce(list(x)) / len(sources)
        pooled_power = float(np.sum(pooled * pooled))
        scale_penalty = RIDGE_STRENGTH * (pooled_power or average_power)
        contrast_penalty = RIDGE_STRENGTH * average_power

        def loss(values):
            residual = sum(c * design for c, design in zip(values, x)) - y
            return (float(np.sum(residual * residual)) + scale_penalty * (values.sum() - 1) ** 2
                    + contrast_penalty * float(np.sum(np.square(values - values.mean()))))

        residual = sum(c * design for c, design in zip(coefficients, x)) - y
        gradient = np.array([float(np.sum(design * residual)) for design in x])
        gradient += scale_penalty * (scale - 1.0) + contrast_penalty * (coefficients - coefficients.mean())
        violation = np.where(coefficients > 0.0, np.abs(gradient), np.maximum(-gradient, 0.0))
        max_optimality_error = max(max_optimality_error, float(violation.max()) / max(1.0, average_power))
        equal = np.full(len(sources), float(base_fit["ridge_slope"]) / len(sources))
        assert np.all(equal >= 0.0)
        learned_loss, equal_loss = loss(coefficients), loss(equal)
        assert learned_loss <= equal_loss + 1e-10 * max(1.0, equal_loss)
        improvements.append((equal_loss - learned_loss) / equal_loss if equal_loss else 0.0)
        fits[key] = coefficients, source_means, target_mean

    assert fits.keys() == baseline_fits.keys() and max_optimality_error < 1e-10
    weights = np.asarray(weight_vectors)
    return fits, {"fits_checked": len(fits), "max_normalized_optimality_violation": max_optimality_error,
                  "fits_with_lower_adaptation_objective": int(np.count_nonzero(np.array(improvements) > 1e-12)),
                  "mean_relative_adaptation_objective_reduction": float(np.mean(improvements)),
                  "min_weight": float(weights.min()) if len(weights) else None,
                  "max_weight": float(weights.max()) if len(weights) else None,
                  "mean_absolute_weight_difference_from_one_third": float(np.abs(weights - 1 / 3).mean())
                  if len(weights) else None}


def check_test_scores(split, fits):
    targets = {fold["target"]: fold["sources"] for fold in split["outer_folds"]}
    test_ids = split["partitions"]["target_test"]
    panels = {line: panel(line, "target_test") for line in targets}
    curves = {}
    max_mae_error = max_masked_error = 0.0
    with (OUTPUT / "by_condition.csv").open(encoding="utf-8", newline="") as handle:
        for (target, budget, seed, model, source), group in groupby(csv.DictReader(handle), key=group_key):
            key = target, budget, seed
            assert model == WEIGHTED and not source and key not in curves
            rows = list(group)
            assert [row["target_ensembl_id"] for row in rows] == test_ids
            coefficients, source_means, target_mean = fits[key]
            predicted = target_mean + sum(c * (panels[line]["delta"] - mean)
                                          for line, mean, c in zip(targets[target], source_means, coefficients))
            truth = panels[target]
            assert truth["target_ids"].tolist() == test_ids
            error = np.abs(predicted - truth["delta"])
            mae = error.mean(axis=1)
            masked = [float(values[truth["genes"] != condition].mean()) for condition, values in zip(test_ids, error)]
            actual = np.array([float(row["delta_mae"]) for row in rows])
            max_mae_error = max(max_mae_error, float(np.max(np.abs(mae - actual))))
            max_masked_error = max(max_masked_error, float(np.max(np.abs(
                np.array(masked) - [float(row["delta_mae_target_masked"]) for row in rows]))))
            curves[key] = actual
    assert curves.keys() == fits.keys() and max(max_mae_error, max_masked_error) < 1e-12
    return curves, {"test_score_rows_checked": len(curves) * len(test_ids),
                    "max_mae_error": max_mae_error, "max_masked_mae_error": max_masked_error}


def check_paired_results(split, candidate):
    targets = [fold["target"] for fold in split["outer_folds"]]
    budgets = split["budgets"][1:]
    seeds = [draw["seed"] for draw in split["draws"]]
    ids = split["partitions"]["target_test"]
    baseline = {}
    with (BASELINES / "by_condition.csv").open(encoding="utf-8", newline="") as handle:
        relevant = (row for row in csv.DictReader(handle) if row["method"] in (RIDGE, TARGET_MEAN))
        for (line, budget, seed, method, source), group in groupby(relevant, key=group_key):
            key = line, budget, seed, method
            rows = list(group)
            assert not source and key not in baseline and [row["target_ensembl_id"] for row in rows] == ids
            baseline[key] = np.array([float(row["delta_mae"]) for row in rows])

    rng = np.random.default_rng(BOOTSTRAP_SEED)
    test_weights = rng.multinomial(len(ids), np.full(len(ids), 1 / len(ids)), BOOTSTRAP_REPEATS) / len(ids)
    seed_weights = rng.multinomial(len(seeds), np.full(len(seeds), 1 / len(seeds)), BOOTSTRAP_REPEATS) / len(seeds)
    rows = read_table(OUTPUT / "by_fold.csv") + read_table(OUTPUT / "summary.csv")
    checked = set()
    for row in rows:
        line, budget = row["target_cell_line"], int(row["budget"])
        assert (line, budget) not in checked
        checked.add((line, budget))
        lines = targets if line == "macro" else [line]
        weighted = np.mean([[candidate[target, budget, seed] for seed in seeds] for target in lines], axis=0)
        np.testing.assert_allclose(float(row["mean_delta_mae"]), weighted.mean(), rtol=0, atol=1e-12)
        for method in (RIDGE, TARGET_MEAN):
            reference = np.mean([[baseline[target, budget, seed, method] for seed in seeds]
                                 for target in lines], axis=0)
            diff = weighted - reference
            samples = np.sum((seed_weights @ diff) * test_weights, axis=1)
            lower, upper = np.quantile(samples, [0.025, 0.975])
            expected = [reference.mean(), diff.mean(), lower, upper]
            reported = [float(row[column]) for column in (f"{method}_mean_delta_mae", f"mean_mae_minus_{method}",
                        f"paired_{method}_ci_low", f"paired_{method}_ci_high")]
            np.testing.assert_allclose(reported, expected, rtol=0, atol=1e-12)
            assert int(row[f"conditions_improved_vs_{method}"]) == int((diff.mean(axis=0) < 0.0).sum())
    assert checked == {(line, budget) for line in [*targets, "macro"] for budget in budgets}
    assert set(baseline) == {(*key, method) for key in candidate for method in (RIDGE, TARGET_MEAN)}
    return {"paired_summary_rows_checked": len(checked), "comparator_score_groups_checked": len(baseline)}


if __name__ == "__main__":
    split = json.loads(SPLIT.read_bytes())
    run = json.loads((OUTPUT / "run.json").read_bytes())
    assert run["split_sha256"] == sha256_file(SPLIT)
    assert run["cache_sha256"] == sha256_file(MULTICELL_DATA / "manifest.json")
    assert run["comparator_scores_sha256"] == sha256_file(BASELINES / "by_condition.csv")
    fits, optima = check_fits(split)
    candidate, scores = check_test_scores(split, fits)
    paired = check_paired_results(split, candidate)
    print(f"Verified {len(fits)} weight fits and {scores['test_score_rows_checked']} scored rows", flush=True)
    files = ("by_condition.csv", "by_fold.csv", "summary.csv", "fit_audit.csv", "run.json")
    with tempfile.TemporaryDirectory(dir=OUTPUT.parent, prefix="v2-weights-repeat-") as temporary:
        repeat = Path(temporary)
        subprocess.run([sys.executable, "-B", str(ROOT / "evaluate_source_weights.py"), "--output", str(repeat)],
                       cwd=ROOT, check=True)
        hashes = {name: sha256_file(OUTPUT / name) for name in files}
        assert all(sha256_file(repeat / name) == hashes[name] for name in files)
    verification = {**optima, **scores, **paired, "byte_identical_repeat_sha256": hashes}
    (OUTPUT / "verification.json").write_text(json.dumps(verification, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(verification), flush=True)

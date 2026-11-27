"""Recompute the source-agreement diagnostic and check the panels it reads."""

import csv
import hashlib
from itertools import groupby, product
import json
from pathlib import Path
import tempfile
from unittest.mock import patch

import numpy as np

from diagnose_source_agreement import OUTPUT, STRATA, TASK_FIELDS, evaluate
from evaluate_cpu import BOOTSTRAP_REPEATS, BOOTSTRAP_SEED, load_panel, pearson
from multicell_data import MULTICELL_DATA
from prepare_cpu import sha256_file
from split_formal import RIDGE_STRENGTH
from split_multicell import SPLIT
from verify_multicell_baselines import panel, read_table


def key(row):
    return tuple(row[f] for f in TASK_FIELDS), int(row["budget"]), int(row["seed"])


def check_numerics(split, run):
    fit_ids = split["partitions"]["source_fit"]
    conditions = split["partitions"]["source_validation"]
    assert not (set(conditions) | set(split["partitions"]["target_test"])) & set(fit_ids)
    positions = {condition: i for i, condition in enumerate(fit_ids)}
    budgets, seeds = split["budgets"][1:], [d["seed"] for d in split["draws"]]
    support = {seed: sorted(fit_ids, key=lambda g: (
        hashlib.sha256(f"v2-inner-adapt:{seed}:{g}".encode()).hexdigest(), g))[:max(budgets)] for seed in seeds}
    assert run["support_draws"] == {str(seed): ids for seed, ids in support.items()}
    lines = [fold["target"] for fold in split["outer_folds"]]
    tasks = [(fold["target"], pseudo, *(line for line in fold["sources"] if line != pseudo))
             for fold in split["outer_folds"] for pseudo in fold["sources"]]
    fit = {line: panel(line, "source_fit")["delta"] for line in lines}
    query = {line: panel(line, "source_validation")["delta"] for line in lines}
    strata, agreements = {}, {}
    for task in tasks:
        _, _, a, b = task
        correlations = [pearson(x, y) for x, y in zip(query[a], query[b])]
        ordered = sorted((i for i, val in enumerate(correlations) if val is not None),
                         key=lambda i: (correlations[i], conditions[i]))
        whole, extra = divmod(len(ordered), 3)
        assigned = np.full(len(conditions), "undefined", dtype="<U9")
        start = 0
        for i, label in enumerate(STRATA):
            stop = start + whole + int(i < extra)
            assigned[ordered[start:stop]] = label
            start = stop
        strata[task], agreements[task] = assigned, np.array(correlations, dtype=float)

    audits = {key(row): row for row in read_table(OUTPUT / "fit_audit.csv")}
    scores, weights = {}, {}
    max_error = max_optimality = 0.0
    with (OUTPUT / "by_condition.csv").open(encoding="utf-8", newline="") as handle:
        for scenario, group in groupby(csv.DictReader(handle), key):
            task, budget, seed = scenario
            assert scenario not in scores
            _, target, a, b = task
            rows = list(group)
            assert [row["target_ensembl_id"] for row in rows] == conditions
            assert [row["stratum"] for row in rows] == strata[task].tolist()
            np.testing.assert_allclose([float(r["source_agreement_pearson"]) if r["source_agreement_pearson"] else np.nan
                                        for r in rows], agreements[task], rtol=0, atol=1e-12)
            indices = [positions[g] for g in support[seed][:budget]]
            audit = audits[scenario]
            digest = hashlib.sha256("\n".join(support[seed][:budget]).encode()).hexdigest()
            assert audit["support_sha256"] == digest and int(audit["conditions_used"]) == budget
            x1, x2, y = fit[a][indices], fit[b][indices], fit[target][indices]
            mean1, mean2, mean_y = x1.mean(axis=0), x2.mean(axis=0), y.mean(axis=0)
            x = np.stack([x1 - mean1, x2 - mean2])
            centered_y = y - mean_y
            pooled = (x[0] + x[1]) / 2
            power = float(np.sum(pooled**2))
            scale_penalty = RIDGE_STRENGTH * power
            scale = (float(np.sum(pooled * centered_y)) + scale_penalty) / (power + scale_penalty) if power else 1.0
            np.testing.assert_allclose(scale, float(audit["equal_ridge_scale"]), rtol=0, atol=1e-12)
            ca, cb = float(audit["coefficient_a"]), float(audit["coefficient_b"])
            assert min(ca, cb) >= 0.0
            np.testing.assert_allclose(ca + cb, float(audit["weighted_ridge_scale"]), rtol=0, atol=1e-12)
            average_power = float(np.sum(x**2)) / 2
            contrast = RIDGE_STRENGTH * average_power
            gradient = np.array([np.sum(design * (ca * x[0] + cb * x[1] - centered_y)) for design in x])
            gradient += (scale_penalty or contrast) * (ca + cb - 1) + contrast * (np.array([ca, cb]) - (ca + cb) / 2)
            weighted_violation = np.where(np.array([ca, cb]) > 0, np.abs(gradient), np.maximum(-gradient, 0.0))
            max_optimality = max(max_optimality, float(weighted_violation.max()) / max(1.0, average_power))
            weights[scenario] = ca / (ca + cb) if ca + cb else None

            test1, test2 = query[a] - mean1, query[b] - mean2
            expected = np.column_stack((
                np.abs(mean_y + scale * (test1 + test2) / 2 - query[target]).mean(axis=1),
                np.abs(mean_y + ca * test1 + cb * test2 - query[target]).mean(axis=1),
            ))
            observed = np.array([(float(row["equal_ridge_delta_mae"]), float(row["weighted_ridge_delta_mae"])) for row in rows])
            max_error = max(max_error, float(np.max(np.abs(expected - observed))))
            scores[scenario] = observed
    assert set(scores) == set(audits) == set(product(tasks, budgets, seeds))
    assert max_error < 1e-12 and max_optimality < 1e-10
    return tasks, strata, scores, weights, {"fit_scenarios_checked": len(scores), "score_rows_checked": len(scores) * len(conditions),
                                           "max_mae_error": max_error, "max_normalized_optimality_violation": max_optimality}


def check_summaries(split, tasks, strata, scores, weights):
    budgets, seeds = split["budgets"][1:], [d["seed"] for d in split["draws"]]
    n = len(split["partitions"]["source_validation"])
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    test_draws = rng.multinomial(n, np.full(n, 1 / n), BOOTSTRAP_REPEATS)
    seed_draws = rng.multinomial(len(seeds), np.full(len(seeds), 1 / len(seeds)), BOOTSTRAP_REPEATS) / len(seeds)
    summary = read_table(OUTPUT / "summary.csv")
    by_task = read_table(OUTPUT / "by_task.csv")
    tests, means = {}, {}
    for row in summary + by_task:
        budget, level = int(row["budget"]), row["stratum"]
        included = [tuple(row[f] for f in TASK_FIELDS)] if "outer_target" in row else tasks
        values = [np.stack([scores[task, budget, seed] for seed in seeds]) for task in included]
        masks = [np.ones(n, dtype=bool) if level == "all" else strata[task] == level for task in included]
        flat = np.concatenate([x[:, mask, :].reshape(-1, 2) for x, mask in zip(values, masks)], axis=0)
        assert int(row["task_condition_pairs"]) == len(flat) // len(seeds)
        np.testing.assert_allclose([float(row["equal_ridge_mean_delta_mae"]), float(row["weighted_ridge_mean_delta_mae"]),
                                    float(row["weighted_minus_equal_mae"])],
                                   [*flat.mean(axis=0), np.diff(flat, axis=1).mean()], rtol=0, atol=1e-12)
        if included is tasks:
            numerator = sum((x[:, :, 1] - x[:, :, 0]) * mask for x, mask in zip(values, masks))
            counts = test_draws @ sum(mask.astype(int) for mask in masks)
            samples = ((seed_draws @ numerator) * test_draws).sum(axis=1) / np.where(counts > 0, counts, np.nan)
            confidence = np.nanquantile(samples, [0.025, 0.975])
            np.testing.assert_allclose(confidence, [float(row["paired_ci_low"]), float(row["paired_ci_high"])], rtol=0, atol=1e-12)
            tests[budget, level] = samples
            means[budget, level] = float(np.diff(flat, axis=1).mean())
    contrast = read_table(OUTPUT / "agreement_contrasts.csv")
    for row in contrast:
        budget = int(row["budget"])
        low_high = tests[budget, "low"] - tests[budget, "high"]
        expected = [means[budget, "low"] - means[budget, "high"], *np.nanquantile(low_high, [0.025, 0.975])]
        np.testing.assert_allclose(expected, [float(value) for name, value in row.items() if name != "budget"], rtol=0, atol=1e-12)

    stability = read_table(OUTPUT / "weight_stability.csv")
    flips, deviations = {}, {}
    for budget in budgets:
        rows = [row for row in stability if int(row["budget"]) == budget]
        assert len(rows) == len(tasks)
        shifts = []
        spreads = []
        for row in rows:
            task = tuple(row[f] for f in TASK_FIELDS)
            trial = [weights[task, budget, seed] for seed in seeds if weights[task, budget, seed] is not None]
            assert len(trial) == int(row["seeds_with_defined_weights"])
            switched = bool(trial and min(trial) < 0.5 < max(trial))
            assert str(switched) == row["dominant_source_changes_across_seeds"]
            shifts.append(switched)
            if len(trial) > 1:
                sd = float(np.std(trial, ddof=1))
                np.testing.assert_allclose(sd, float(row["source_a_weight_sd"]), rtol=0, atol=1e-12)
                spreads.append(sd)
        flips[budget] = sum(shifts)
        deviations[budget] = float(np.mean(spreads)) if spreads else None
    return {"stratum_rows_checked": len(summary) + len(by_task), "low_high_contrasts_checked": len(contrast),
            "weight_stability_rows_checked": len(stability), "tasks_with_source_preference_flip_by_budget": flips,
            "mean_weight_sd_by_budget": deviations}


if __name__ == "__main__":
    split = json.loads(SPLIT.read_bytes())
    run = json.loads((OUTPUT / "run.json").read_bytes())
    assert run["split_sha256"] == sha256_file(SPLIT)
    assert run["cache_sha256"] == sha256_file(MULTICELL_DATA / "manifest.json")
    tasks, strata, scores, weights, numeric = check_numerics(split, run)
    checks = check_summaries(split, tasks, strata, scores, weights)
    print(f"Independently verified {numeric['score_rows_checked']} validation score rows", flush=True)
    names = ("summary.csv", "by_condition.csv", "by_task.csv", "agreement_contrasts.csv",
             "fit_audit.csv", "weight_stability.csv", "run.json")
    with tempfile.TemporaryDirectory(dir=OUTPUT.parent, prefix="v2-agreement-repeat-") as directory:
        repeat = Path(directory)
        with patch("multicell_data.load_panel", wraps=load_panel) as accesses:
            evaluate(MULTICELL_DATA, SPLIT, repeat)
        expected = [f"{line}_{role}" for fold in split["outer_folds"] for role in ("source_fit", "source_validation")
                    for line in fold["sources"]]
        assert [call.args[2] for call in accesses.call_args_list] == expected
        hashes = {name: sha256_file(OUTPUT / name) for name in names}
        assert all(sha256_file(repeat / name) == hashes[name] for name in names)
    verification = {**numeric, **checks, "replay_loaded_panels": expected, "byte_identical_repeat_sha256": hashes}
    (OUTPUT / "verification.json").write_text(json.dumps(verification, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(verification), flush=True)

"""Independently check V2 baseline calculations and reproducibility."""

from collections import defaultdict
import csv
import hashlib
from itertools import groupby
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

from evaluate_cpu import BOOTSTRAP_REPEATS, BOOTSTRAP_SEED, pearson, top_response_genes
from evaluate_multicell import DIRECT, OUTPUT, SINGLE, SINGLE_AVERAGE
from multicell_data import MULTICELL_DATA, panel_targets
from prepare_cpu import sha256_file
from split_formal import RIDGE_STRENGTH
from split_multicell import ROOT, SPLIT


def read_table(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def panel(line, role):
    path = MULTICELL_DATA / f"{line.lower()}_{role}.npz"
    with np.load(path, allow_pickle=False) as bundle:
        return {key: bundle[key] for key in bundle.files}


def group_key(row):
    return (row["target_cell_line"], int(row["budget"]), int(row["seed"]) if row["seed"] else None,
            row["method"], row["source_cell_line"])


def recompute(output, split):
    roles = panel_targets(split)
    test_ids = roles["target_test"]
    support_index = {target: i for i, target in enumerate(roles["adaptation"])}
    draws = {record["seed"]: record["ordered_targets"] for record in split["draws"]}
    observations = {fold["target"]: panel(fold["target"], "target_test") for fold in split["outer_folds"]}
    support = {line: panel(line, "adaptation")["delta"] for line in observations}
    references = {line: panel(line, "source_fit")["delta"].mean(axis=0) for line in observations}
    sources_by_target = {fold["target"]: fold["sources"] for fold in split["outer_folds"]}
    direct = {target: np.add.reduce([observations[line]["delta"] for line in sources]) / len(sources)
              for target, sources in sources_by_target.items()}
    fit_audit = {(row["target_cell_line"], int(row["budget"]), int(row["seed"])): row
                 for row in read_table(output / "fit_audit.csv")}
    fits = {}
    actual_groups = set()
    curves = defaultdict(lambda: defaultdict(dict))
    max_mae_error = max_masked_error = max_slope_error = 0.0
    with (output / "by_condition.csv").open(encoding="utf-8", newline="") as handle:
        for key, chunk in groupby(csv.DictReader(handle), key=group_key):
            assert key not in actual_groups
            actual_groups.add(key)
            target, budget, seed, method, line = key
            rows = list(chunk)
            assert [row["target_ensembl_id"] for row in rows] == test_ids
            target_panel = observations[target]
            truth = target_panel["delta"]
            genes = target_panel["genes"]
            assert target_panel["target_ids"].tolist() == test_ids
            assert [int(row["target_case_cells"]) for row in rows] == target_panel["case_counts"].tolist()
            assert [int(row["target_gem_groups"]) for row in rows] == target_panel["batch_counts"].tolist()
            sources = sources_by_target[target]
            if budget == 0:
                base = {"no_change": 0.0, "source_reference_mean": sum(references[s] for s in sources) / len(sources),
                        DIRECT: direct[target], SINGLE: observations[line]["delta"] if line else None}
                predicted = np.broadcast_to(base[method], truth.shape)
            else:
                fit_key = target, budget, seed
                if fit_key not in fits:
                    ids = draws[seed][:budget]
                    indices = [support_index[g] for g in ids]
                    x = sum(support[s][indices] for s in sources) / len(sources)
                    y = support[target][indices]
                    x_mean, y_mean = x.mean(axis=0), y.mean(axis=0)
                    centered = (x - x_mean).ravel()
                    cross = float(centered @ (y - y_mean).ravel())
                    power = float(centered @ centered)
                    penalty = RIDGE_STRENGTH * power
                    slope = (cross + penalty) / (power + penalty) if power else 1.0
                    audit = fit_audit[fit_key]
                    assert int(audit["target_conditions_used"]) == budget
                    assert audit["adaptation_prefix_sha256"] == hashlib.sha256("\n".join(ids).encode()).hexdigest()
                    max_slope_error = max(max_slope_error, abs(slope - float(audit["ridge_slope"])))
                    fits[fit_key] = x_mean, y_mean, slope
                x_mean, y_mean, slope = fits[fit_key]
                adjustment = {"target_mean": 0.0, "mean_residual": 1.0, "ridge": slope}[method]
                predicted = y_mean + adjustment * (direct[target] - x_mean)

            errors = np.abs(truth - predicted)
            mae = errors.mean(axis=1)
            expected = [float(row["delta_mae"]) for row in rows]
            max_mae_error = max(max_mae_error, float(np.max(np.abs(mae - expected))))
            gene_columns = {gene: i for i, gene in enumerate(genes)}
            masked = []
            for row, target_id, error in zip(rows, test_ids, errors):
                column = gene_columns.get(target_id)
                assert row["target_in_gene_axis"] == str(column is not None)
                masked.append(float(np.delete(error, column).mean()) if column is not None else float(error.mean()))
            max_masked_error = max(max_masked_error, float(np.max(np.abs(
                np.array(masked) - [float(row["delta_mae_target_masked"]) for row in rows]))))
            correlation = pearson(predicted[0], truth[0])
            if correlation is None:
                assert not rows[0]["delta_pearson"]
            else:
                np.testing.assert_allclose(float(rows[0]["delta_pearson"]), correlation, rtol=0, atol=1e-12)
            actual_top, predicted_top = top_response_genes(truth[0]), top_response_genes(predicted[0])
            if actual_top:
                assert float(rows[0]["top50_abs_response_recall"]) == len(actual_top & predicted_top) / len(actual_top)
            else:
                assert not rows[0]["top50_abs_response_recall"]
            curves[target][budget, method, line][seed] = np.array(expected)

    expected_groups = set()
    for target, sources in sources_by_target.items():
        expected_groups.update((target, 0, None, method, "") for method in ("no_change", "source_reference_mean", DIRECT))
        expected_groups.update((target, 0, None, SINGLE, line) for line in sources)
        expected_groups.update((target, budget, seed, method, "") for budget in split["budgets"][1:]
                               for seed in draws for method in ("target_mean", "mean_residual", "ridge"))
    assert actual_groups == expected_groups and fits.keys() == fit_audit.keys()
    assert max(max_mae_error, max_masked_error, max_slope_error) < 1e-12
    print(f"Recomputed primary and masked MAE for {len(actual_groups) * len(test_ids)} scored rows", flush=True)
    measures = {"score_rows_checked": len(actual_groups) * len(test_ids), "fit_rows_checked": len(fits),
                "auxiliary_metric_rows_checked": len(actual_groups), "max_mae_error": max_mae_error,
                "max_masked_mae_error": max_masked_error, "max_ridge_slope_error": max_slope_error}
    return curves, measures


def verify_summaries(output, split, curves):
    per_line = {line: {key: np.stack([seeds[seed] for seed in sorted(seeds)]) for key, seeds in groups.items()}
                for line, groups in curves.items()}
    for groups in per_line.values():
        groups[0, SINGLE_AVERAGE, ""] = np.mean([curve for key, curve in groups.items() if key[1] == SINGLE], axis=0)
    macro = {key: np.mean([groups[key] for groups in per_line.values()], axis=0)
             for key in next(iter(per_line.values())) if not key[2]}
    all_curves = {**per_line, "macro": macro}
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    n = len(split["partitions"]["target_test"])
    seeds = len(split["draws"])
    condition_weights = rng.multinomial(n, np.full(n, 1 / n), BOOTSTRAP_REPEATS) / n
    seed_weights = rng.multinomial(seeds, np.full(seeds, 1 / seeds), BOOTSTRAP_REPEATS) / seeds

    def pair_check(diff):
        means = np.sum((seed_weights @ diff if len(diff) > 1 else diff) * condition_weights, axis=1)
        return float(diff.mean()), *np.quantile(means, [0.025, 0.975]).tolist()

    summary_rows = read_table(output / "by_fold.csv") + read_table(output / "summary.csv")
    checked = set()
    for row in summary_rows:
        line, key = row["target_cell_line"], (int(row["budget"]), row["method"], row["source_cell_line"])
        assert (line, key) not in checked
        checked.add((line, key))
        np.testing.assert_allclose(float(row["mean_delta_mae"]), all_curves[line][key].mean(), rtol=0, atol=1e-12)
        if line == "macro":
            values = macro[key]
            references = [(macro[0, DIRECT, ""], "three_source_direct", "direct")]
            if key[0]:
                references.append((macro[key[0], "target_mean", ""], "target_mean", "target_mean"))
            for reference, mean_name, interval_name in references:
                expected = pair_check(values - reference)
                actual = [float(row[column]) for column in (f"mean_mae_minus_{mean_name}",
                          f"paired_{interval_name}_ci_low", f"paired_{interval_name}_ci_high")]
                np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-12)
    assert checked == {(line, key) for line, groups in all_curves.items() for key in groups}
    direct_gain = pair_check(macro[0, DIRECT, ""] - macro[0, SINGLE_AVERAGE, ""])
    ridge_vs_no_change = {budget: pair_check(macro[budget, "ridge", ""] - macro[0, "no_change", ""])
                          for budget in split["budgets"][1:]}
    return {"summary_rows_checked": len(checked), "three_source_minus_average_single_source": direct_gain,
            "ridge_minus_no_change_by_budget": ridge_vs_no_change,
            "supplementary_pair_columns": ["mean_mae_difference", "paired_ci_low", "paired_ci_high"]}


if __name__ == "__main__":
    split = json.loads(SPLIT.read_bytes())
    run = json.loads((OUTPUT / "run.json").read_bytes())
    assert run["split_sha256"] == sha256_file(SPLIT)
    assert run["cache_sha256"] == sha256_file(MULTICELL_DATA / "manifest.json")
    curves, numeric = recompute(OUTPUT, split)
    summaries = verify_summaries(OUTPUT, split, curves)
    files = ("by_condition.csv", "by_fold.csv", "summary.csv", "fit_audit.csv", "run.json")
    with tempfile.TemporaryDirectory(dir=OUTPUT.parent, prefix="v2-baseline-repeat-") as temporary:
        repeat = Path(temporary)
        subprocess.run([sys.executable, "-B", str(ROOT / "evaluate_multicell.py"), "--output", str(repeat)],
                       cwd=ROOT, check=True)
        hashes = {name: sha256_file(OUTPUT / name) for name in files}
        assert all(sha256_file(repeat / name) == hashes[name] for name in files)
    verification = {**numeric, **summaries, "byte_identical_repeat_sha256": hashes}
    (OUTPUT / "verification.json").write_text(json.dumps(verification, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(verification), flush=True)

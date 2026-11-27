"""Check coverage, select paired-error examples, and test the control definition."""

import argparse
from collections import defaultdict
from contextlib import ExitStack
import csv
import json
from pathlib import Path

import numpy as np

from batch_diagnostics import compare_to_pooled
from evaluate_cpu import DIRECT, load_panel, zero_shot_predictions
from evaluate_formal import (
    OUTPUT as STAGE3, RESIDUAL, RIDGE, TARGET_MEAN,
    adaptation_predictions, fit_linear_calibration, write_table,
)
from prepare_cpu import sha256_file
from prepare_formal import FORMAL_DATA, adaptation_union
from split_formal import ROOT, SPLIT, read_formal_split
from stage1_audit import Screen, aligned_gene_columns, clean, h5ad_column, open_screen


OUTPUT = ROOT / "results" / "stage4"
BUDGET = 20
MIN_CASE_CELLS = 20
MIN_CONSISTENT_SEEDS = 8
ADAPTATION_MODELS = (TARGET_MEAN, RESIDUAL, RIDGE)
ZERO_MODELS = ("no_change", "source_mean", DIRECT)


def matched_mae(path, test, seeds):
    groups = defaultdict(dict)
    with path.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            budget = int(row["budget"])
            if budget in (0, BUDGET):
                key = budget, row["model"], row["seed"]
                if row["condition"] in groups[key]:
                    raise ValueError(f"Duplicate condition score for {key}")
                groups[key][row["condition"]] = float(row["delta_mae"])
    result = {}
    for budget, models, runs in ((0, ZERO_MODELS, [""]), (BUDGET, ADAPTATION_MODELS, seeds)):
        for model in models:
            values = []
            for seed in runs:
                scores = groups[budget, model, str(seed)]
                if set(scores) != set(test):
                    raise ValueError(f"Unexpected test set for {model}, seed {seed}")
                values.append([scores[condition] for condition in test])
            result[budget, model] = np.asarray(values)
    return result


def fit_draws(source, adaptation, reference, labels, split):
    x_index = {name: i for i, name in enumerate(reference)}
    y_index = {name: i for i, name in enumerate(labels)}
    for draw in split["draws"]:
        chosen = draw["ordered_conditions"][:BUDGET]
        x = source[[x_index[name] for name in chosen]]
        y = adaptation[[y_index[name] for name in chosen]]
        yield fit_linear_calibration(x, y, split["ridge"]["strength"])


def error_by_model(predictions, observed):
    return {model: np.abs(values - observed).mean(axis=1)
            for model, values in predictions.items()}


def pooled_mae(source, adaptation, target, reference, labels, split):
    zero = zero_shot_predictions(source, len(reference))
    baseline = {(0, model): values[None, :]
                for model, values in error_by_model(zero, target).items()}
    few = defaultdict(list)
    for fit in fit_draws(source, adaptation, reference, labels, split):
        scores = error_by_model(adaptation_predictions(zero[DIRECT], fit), target)
        for model, values in scores.items():
            few[BUDGET, model].append(values)
    return {**baseline, **{key: np.asarray(values) for key, values in few.items()}}


def sensitivity_rows(matched, pooled):
    result = []
    for (budget, model), ma in matched.items():
        pa = pooled[budget, model]
        result.append({
            "budget": budget, "model": model,
            "test_conditions": ma.shape[1], "adaptation_seeds": ma.shape[0] if budget else 0,
            "matched_mean_mae": float(ma.mean()), "pooled_mean_mae": float(pa.mean()),
            "pooled_minus_matched_mae": float((pa - ma).mean()),
            "matched_mae_minus_direct": float((ma - matched[0, DIRECT]).mean()),
            "pooled_mae_minus_direct": float((pa - pooled[0, DIRECT]).mean()),
            "matched_mae_minus_target_mean": (
                float((ma - matched[BUDGET, TARGET_MEAN]).mean()) if budget else None
            ),
            "pooled_mae_minus_target_mean": (
                float((pa - pooled[BUDGET, TARGET_MEAN]).mean()) if budget else None
            ),
        })
    return result


def condition_rows(test, source, target, k_cases, r_cases, k_shift, r_shift, matched, pooled):
    direct = matched[0, DIRECT][0]
    ridge = matched[BUDGET, RIDGE]
    mean = matched[BUDGET, TARGET_MEAN]
    rows = []
    for i, name in enumerate(test):
        k_cells = int(k_cases[i].sum())
        r_cells = int(r_cases[i].sum())
        rows.append({
            "condition": name,
            "target_ensembl_id": target["target_ids"][i],
            "k562_case_cells": k_cells, "rpe1_case_cells": r_cells,
            "k562_gem_groups": int(np.count_nonzero(k_cases[i])),
            "rpe1_gem_groups": int(np.count_nonzero(r_cases[i])),
            "k562_largest_gem_group_share": float(k_cases[i].max() / k_cells),
            "rpe1_largest_gem_group_share": float(r_cases[i].max() / r_cells),
            "k562_mean_absolute_control_adjustment": float(np.abs(k_shift[i]).mean()),
            "rpe1_mean_absolute_control_adjustment": float(np.abs(r_shift[i]).mean()),
            "rpe1_mean_absolute_observed_delta": float(np.abs(target["delta"][i]).mean()),
            "k562_mean_absolute_observed_delta": float(np.abs(source["delta"][i]).mean()),
            "no_change_mae": matched[0, "no_change"][0, i],
            "source_mean_mae": matched[0, "source_mean"][0, i],
            "direct_mae": direct[i],
            "target_mean20_mae": float(mean[:, i].mean()),
            "mean_residual20_mae": float(matched[BUDGET, RESIDUAL][:, i].mean()),
            "ridge20_mae": float(ridge[:, i].mean()),
            "ridge20_minus_direct": float((ridge[:, i] - direct[i]).mean()),
            "ridge20_minus_target_mean": float((ridge[:, i] - mean[:, i]).mean()),
            "ridge20_seed_wins_vs_direct": int((ridge[:, i] < direct[i]).sum()),
            "ridge20_seed_losses_vs_direct": int((ridge[:, i] > direct[i]).sum()),
            "ridge20_seed_wins_vs_target_mean": int((ridge[:, i] < mean[:, i]).sum()),
            "ridge20_seed_losses_vs_target_mean": int((ridge[:, i] > mean[:, i]).sum()),
            "pooled_ridge20_mae": float(pooled[BUDGET, RIDGE][:, i].mean()),
            "pooled_ridge20_minus_target_mean": float(
                (pooled[BUDGET, RIDGE][:, i] - pooled[BUDGET, TARGET_MEAN][:, i]).mean()
            ),
        })
    return rows


def stratify(conditions):
    cells = (("<20", 0, 20), ("20–49", 20, 50), ("50–99", 50, 100), ("100+", 100, np.inf))
    groups = (
        ("K562 case cells", "k562_case_cells", cells),
        ("RPE1 case cells", "rpe1_case_cells", cells),
        ("RPE1 largest GEM share", "rpe1_largest_gem_group_share",
         (("≤10%", -1, 0.10), (">10–25%", 0.10, 0.25), (">25%", 0.25, np.inf))),
    )
    result = []
    for name, field, bounds in groups:
        for label, low, high in bounds:
            if field.endswith("_share"):
                selected = [row for row in conditions if low < row[field] <= high]
            else:
                selected = [row for row in conditions if low <= row[field] < high]

            def mean(key):
                return float(np.mean([row[key] for row in selected])) if selected else None

            result.append({
                "stratification": name, "bin": label, "conditions": len(selected),
                "mean_rpe1_case_cells": mean("rpe1_case_cells"),
                "mean_rpe1_gem_groups": mean("rpe1_gem_groups"),
                "mean_rpe1_control_adjustment": mean("rpe1_mean_absolute_control_adjustment"),
                "mean_rpe1_absolute_observed_delta": mean("rpe1_mean_absolute_observed_delta"),
                "mean_direct_mae": mean("direct_mae"),
                "mean_target_mean20_mae": mean("target_mean20_mae"),
                "mean_ridge20_mae": mean("ridge20_mae"),
                "mean_ridge20_minus_direct": mean("ridge20_minus_direct"),
                "mean_ridge20_minus_target_mean": mean("ridge20_minus_target_mean"),
            })
    return result


def choose_cases(conditions):
    well_measured = [row for row in conditions if
                     min(row["k562_case_cells"], row["rpe1_case_cells"]) >= MIN_CASE_CELLS]
    cases = []
    for comparison in ("direct", "target_mean"):
        difference = f"ridge20_minus_{comparison}"
        for case, direction, outcome in (("success", -1, "wins"), ("failure", 1, "losses")):
            seed_count = f"ridge20_seed_{outcome}_vs_{comparison}"
            candidates = sorted(
                (row for row in well_measured if direction * row[difference] > 0
                 and row[seed_count] >= MIN_CONSISTENT_SEEDS),
                key=lambda row: (row[difference], row["condition"]),
            )
            if not candidates:
                raise ValueError(f"No condition matches the {case} rule for {comparison}")
            cases.append({"comparison": comparison, "case": case, "eligible_examples": len(candidates),
                          **candidates[(len(candidates) - 1) // 2]})
    return cases


def case_gene_rows(cases, test, source, adaptation, target, symbols, reference, labels, split):
    indices = [test.index(row["condition"]) for row in cases]
    positions = np.asarray(indices) + len(reference)
    x = source["delta"][positions]
    y = target["delta"][indices]
    ridge, mean = [], []
    for fit in fit_draws(source["delta"], adaptation["delta"], reference, labels, split):
        predictions = adaptation_predictions(x, fit)
        ridge.append(predictions[RIDGE])
        mean.append(predictions[TARGET_MEAN])
    ridge = np.asarray(ridge)
    mean = np.asarray(mean)
    ridge_mae = np.abs(ridge - y).mean(axis=0)
    mean_mae = np.abs(mean - y).mean(axis=0)
    rows = []
    genes = target["genes"]
    for i, case in enumerate(cases):
        if not np.isclose(ridge_mae[i].mean(), case["ridge20_mae"], atol=1e-14, rtol=0):
            raise ValueError("Case-level ridge MAE differs from the main score")
        if not np.isclose(mean_mae[i].mean(), case["target_mean20_mae"], atol=1e-14, rtol=0):
            raise ValueError("Case-level target mean MAE differs from the main score")
        top = np.argsort(-np.abs(y[i]), kind="stable")[:10].tolist()
        direct_gene = np.flatnonzero(genes == case["target_ensembl_id"])
        selected = list(dict.fromkeys(top + direct_gene.tolist()))
        for j in selected:
            rows.append({
                "comparison": case["comparison"], "case": case["case"], "condition": case["condition"],
                "ensembl_id": genes[j], "rpe1_gene_symbol": symbols[j],
                "is_perturbed_target": genes[j] == case["target_ensembl_id"],
                "in_rpe1_top10_absolute_delta": j in top,
                "k562_direct_delta": x[i, j], "rpe1_observed_delta": y[i, j],
                "ridge20_mean_prediction": float(ridge[:, i, j].mean()),
                "target_mean20_mean_prediction": float(mean[:, i, j].mean()),
                "ridge20_mae": ridge_mae[i, j], "target_mean20_mae": mean_mae[i, j],
            })
    return rows


def analyze(data_dir, split_path, stage3, output):
    split = read_formal_split(split_path)
    test, reference = split["rpe1_test"], split["adaptation_pool_and_k562_reference"]
    labels = adaptation_union(split)
    manifest_path = data_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    run = json.loads((stage3 / "run.json").read_text(encoding="utf-8"))
    if sha256_file(split_path) != run["split_sha256"] or (
        sha256_file(manifest_path) != run["input_manifest_sha256"]
    ):
        raise ValueError("Diagnostics require the original scored split and response cache")
    source = load_panel(data_dir, manifest, "K562", reference + test)
    adaptation = load_panel(data_dir, manifest, "RPE1_adaptation", labels)
    target = load_panel(data_dir, manifest, "RPE1_test", test)
    matched = matched_mae(stage3 / "by_condition.csv", test, [draw["seed"] for draw in split["draws"]])

    with ExitStack() as stack:
        k562 = Screen(open_screen(stack, ROOT, "K562", "local")[0])
        rpe1 = Screen(open_screen(stack, ROOT, "RPE1", "local")[0])
        genes, k_columns, r_columns = aligned_gene_columns(k562, rpe1)
        if not all(np.array_equal(panel["genes"], genes) for panel in (source, adaptation, target)):
            raise ValueError("The raw and cached gene axes differ")
        print("Measuring K562 GEM-group controls", flush=True)
        k_shift, k_cases, k_controls = compare_to_pooled(
            k562, k_columns, reference + test, source["case_counts"],
            data_dir / "k562_batch_counts.csv",
        )
        print("Measuring RPE1 GEM-group controls", flush=True)
        r_shift, r_cases, r_controls = compare_to_pooled(
            rpe1, r_columns, labels + test, np.r_[adaptation["case_counts"], target["case_counts"]],
            data_dir / "rpe1_batch_counts.csv",
        )
        symbols = clean(h5ad_column(rpe1.var, rpe1.var.attrs["_index"]))[r_columns]

    print("Scoring the pooled-control sensitivity", flush=True)
    pooled = pooled_mae(
        source["delta"] + k_shift, adaptation["delta"] + r_shift[:len(labels)],
        target["delta"] + r_shift[len(labels):], reference, labels, split,
    )
    positions = slice(len(reference), None)
    source_test = {"delta": source["delta"][positions]}
    diagnostics = condition_rows(
        test, source_test, target, k_cases[positions], r_cases[len(labels):],
        k_shift[positions], r_shift[len(labels):], matched, pooled,
    )
    stratified = stratify(diagnostics)
    cases = choose_cases(diagnostics)
    case_genes = case_gene_rows(cases, test, source, adaptation, target, symbols, reference, labels, split)
    controls = [{"screen": name, **row} for name, table in (("K562", k_controls), ("RPE1", r_controls))
                for row in table]
    tables = {
        "condition_diagnostics.csv": diagnostics, "stratified_errors.csv": stratified,
        "cases.csv": cases, "case_genes.csv": case_genes,
        "control_group_variation.csv": controls, "batch_sensitivity.csv": sensitivity_rows(matched, pooled),
    }
    output.mkdir(parents=True, exist_ok=True)
    for filename, table in tables.items():
        write_table(output / filename, table)
    record = {
        "split_sha256": run["split_sha256"], "formal_run_sha256": sha256_file(stage3 / "run.json"),
        "source_scores_sha256": sha256_file(stage3 / "by_condition.csv"),
        "sensitivity": "Change both domains to all non-targeting controls pooled within screen, "
                       "recompute responses, refit on the same adaptation lists, and score on the same test set.",
        "budget_for_diagnostics": BUDGET, "case_minimum_cells_per_domain": MIN_CASE_CELLS,
        "case_minimum_same_direction_seeds": MIN_CONSISTENT_SEEDS,
        "case_selection": "Median signed ridge-minus-comparator MAE within each eligible direction, "
                          "for direct transfer and the same-budget target mean separately. "
                          "Use the lower median for even groups and labels break ties.",
        "tables_sha256": {filename: sha256_file(output / filename) for filename in tables},
    }
    (output / "analysis.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote diagnostics for {len(diagnostics)} conditions to {output}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=FORMAL_DATA)
    parser.add_argument("--split", type=Path, default=SPLIT)
    parser.add_argument("--stage3", type=Path, default=STAGE3)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    analyze(args.data_dir, args.split, args.stage3, args.output)

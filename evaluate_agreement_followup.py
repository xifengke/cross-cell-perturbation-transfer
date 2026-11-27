"""Freeze, prepare, and evaluate the 70-condition V2 agreement follow-up."""

import argparse
from contextlib import ExitStack
import csv
import hashlib
from itertools import combinations
import json
from pathlib import Path
import tempfile

import numpy as np

from diagnose_source_agreement import calibrated_predictions, pairwise_response_agreement
from evaluate_cpu import BOOTSTRAP_REPEATS, BOOTSTRAP_SEED, load_panel
from evaluate_formal import condition_seed_bootstrap, intervals, write_table
from evaluate_multicell import SCORE_FIELDS, Run, score_fold
from multicell_data import MULTICELL_DATA, MulticellFold, gene_order_hash
from prepare_cpu import build_panel, sha256_file
from prepare_formal import write_panel
from prepare_multicell import read_csv
from split_cpu import write_locked_split
from split_formal import RIDGE_STRENGTH
from split_multicell import AUDIT, ROOT, SPLIT
from stage1_audit import Screen, open_screen


PROTOCOL = ROOT / "splits" / "multicell_agreement_followup.json"
DATA = ROOT / "data" / "multicell_followup"
OUTPUT = ROOT / "results" / "v2_agreement_followup"
BUDGET = 20
EQUAL, WEIGHTED, GATED = "equal_ridge", "weighted_ridge", "agreement_gated_ridge"


def source_agreement(responses):
    pairs = [pairwise_response_agreement(np.stack(pair)) for pair in combinations(responses, 2)]
    return np.mean(pairs, axis=0)


def lock():
    split = json.loads(SPLIT.read_bytes())
    used = {condition for draw in split["draws"] for condition in draw["ordered_targets"]}
    conditions = sorted(set(split["partitions"]["target_adaptation_pool"]) - used)
    if len(conditions) != 70 or BUDGET not in split["budgets"]:
        raise ValueError("The follow-up must use the 70 unused adaptation-pool conditions and the 20-shot budget")
    folds = []
    for definition in split["outer_folds"]:
        fold = MulticellFold(definition["target"])
        validation = fold.source_panels("source_validation")
        agreement = source_agreement([validation[line]["delta"] for line in fold.sources])
        defined = np.sort(agreement[np.isfinite(agreement)])
        n_high = len(defined) // 3
        if not n_high:
            raise ValueError(f"Too few source-validation conditions for {fold.target}")
        threshold = float(defined[-n_high])
        folds.append({**definition, "threshold": threshold, "finite_calibration_conditions": len(defined),
                      "calibration_gate_open": int((defined >= threshold).sum())})
    spec = {
        "split_sha256": sha256_file(SPLIT), "cache_sha256": sha256_file(MULTICELL_DATA / "manifest.json"),
        "scope": "Additional three-source validation on the unused V2 adaptation-pool conditions",
        "conditions": conditions, "budget": BUDGET, "seeds": [draw["seed"] for draw in split["draws"]],
        "folds": folds, "ridge_strength": RIDGE_STRENGTH,
        "agreement": "Mean of the three source-response Pearson correlations for an individual perturbation",
        "threshold": "Smallest score in the top floor(n/3) finite source-validation agreement scores for each fold",
        "gate": "Use learned weights at finite agreement greater than or equal to the fixed threshold. "
                "Use equal weights in the other cases.",
        "primary_comparison": "Gated minus equal-ridge delta MAE, averaged over the four fixed target lines, "
                              "70 matched conditions, and ten 20-shot support draws.",
        "secondary_comparison": "Gated minus always-weighted ridge on the same conditions and draws",
        "bootstrap": {"seed": BOOTSTRAP_SEED, "repeats": BOOTSTRAP_REPEATS,
                      "pairing": "Draw condition IDs and seeds jointly across the fixed target lines"},
    }
    write_locked_split(PROTOCOL, spec)
    print(f"Locked {len(conditions)} unused conditions and {len(folds)} source-validation thresholds", flush=True)


def read_protocol():
    spec = json.loads(PROTOCOL.read_bytes())
    if (spec["split_sha256"] != sha256_file(SPLIT)
            or spec["cache_sha256"] != sha256_file(MULTICELL_DATA / "manifest.json")
            or spec["ridge_strength"] != RIDGE_STRENGTH):
        raise ValueError("The V2 split, response cache, or ridge rule differs from the locked follow-up")
    return spec


def prepare():
    spec = read_protocol()
    split = json.loads(SPLIT.read_bytes())
    axis_path = AUDIT / "gene_axis.csv"
    coverage_path = AUDIT / "target_coverage.csv"
    for path in (axis_path, coverage_path):
        if sha256_file(path) != split["input_sha256"][path.relative_to(ROOT).as_posix()]:
            raise ValueError(f"Audited metadata changed at {path}")
    axis = read_csv(axis_path)
    genes = np.array([row["ensembl_id"] for row in axis])
    base_cache = json.loads((MULTICELL_DATA / "manifest.json").read_bytes())
    if gene_order_hash(genes) != base_cache["gene_order_sha256"]:
        raise ValueError("The follow-up requires the same gene order as V2")
    coverage = {row["target_ensembl_id"]: row for row in read_csv(coverage_path)
                if row["eligible_in_all_four"] == "1"}
    with tempfile.TemporaryDirectory(dir=DATA.parent, prefix="agreement-followup-") as temporary:
        stage = Path(temporary)
        metadata = {"protocol_sha256": sha256_file(PROTOCOL), "gene_order_sha256": gene_order_hash(genes),
                    "panels": {}, "inputs": {}}
        for definition in spec["folds"]:
            line = definition["target"]
            prefix = line.lower()
            with ExitStack() as stack:
                handle, source = open_screen(stack, ROOT, line, "local")
                screen = Screen(handle)
                columns = np.array([int(row[f"{prefix}_column"]) for row in axis])
                if not np.array_equal(genes, screen.genes[columns]):
                    raise ValueError(f"H5AD gene order differs for {line}")
                labels = [coverage[g][f"{prefix}_label"] for g in spec["conditions"]]
                panel, counts, _ = build_panel(screen, labels, genes, columns)
                if panel["target_ids"].tolist() != spec["conditions"]:
                    raise ValueError(f"H5AD target IDs differ for {line}")
                expected = np.array([int(coverage[g][f"{prefix}_matched_cells"]) for g in spec["conditions"]])
                missing = expected - panel["case_counts"]
                if np.any(missing < 0) or int(missing.sum()) != counts["zero_library_case_cells"]:
                    raise ValueError(f"H5AD case counts differ from audited metadata for {line}")
                panel["conditions"] = panel["target_ids"]
            metadata["panels"][line] = write_panel(stage, f"{prefix}.npz", panel)
            metadata["inputs"][line] = {**source, **counts}
            print(f"Prepared {len(labels)} additional responses for {line}", flush=True)
        (stage / "manifest.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        DATA.mkdir(parents=True, exist_ok=True)
        for path in sorted(stage.iterdir(), key=lambda entry: entry.name == "manifest.json"):
            path.replace(DATA / path.name)


def followup_panel(manifest, line, conditions):
    panel = load_panel(DATA, manifest, line, conditions)
    if (gene_order_hash(panel["genes"]) != manifest["gene_order_sha256"]
            or panel["target_ids"].tolist() != conditions):
        raise ValueError(f"Follow-up panel order differs for {line}")
    return panel


def make_predictions(fold, definition, conditions, manifest, seeds, budget):
    panels = [followup_panel(manifest, line, conditions) for line in fold.sources]
    sources = np.stack([panel["delta"] for panel in panels])
    similarity = source_agreement(sources)
    gate = np.isfinite(similarity) & (similarity >= definition["threshold"])
    predictions, fits = {}, []
    for seed in seeds:
        chosen, adaptation = fold.adaptation(budget, seed)
        support = np.stack([adaptation[line] for line in fold.sources])
        equal, weighted, equal_scale, coefficients = calibrated_predictions(support, adaptation[fold.target], sources)
        predictions[Run(budget, seed, EQUAL)] = equal
        predictions[Run(budget, seed, WEIGHTED)] = weighted
        predictions[Run(budget, seed, GATED)] = np.where(gate[:, None], weighted, equal)
        fits.append({"target_cell_line": fold.target, "seed": seed, "budget": len(chosen),
                     "support_sha256": hashlib.sha256("\n".join(chosen).encode()).hexdigest(),
                     "equal_ridge_scale": equal_scale, "weighted_ridge_scale": float(coefficients.sum())})
    expected = (len(conditions), fold.manifest["genes"])
    if any(matrix.shape != expected or not np.isfinite(matrix).all() for matrix in predictions.values()):
        raise ValueError(f"Incomplete predictions for {fold.target}")
    return predictions, fits, similarity, gate


def summarize(target, scores, gate_count, n_targets, condition_weights, seed_weights):
    means = {method: float(values.mean()) for method, values in scores.items()}
    paired = {}
    for comparator in (EQUAL, WEIGHTED):
        difference = scores[GATED] - scores[comparator]
        low, high = intervals(condition_seed_bootstrap(difference, condition_weights, seed_weights))
        paired[f"gated_minus_{comparator}"] = float(difference.mean())
        paired[f"paired_{comparator}_ci_low"] = low
        paired[f"paired_{comparator}_ci_high"] = high
    n_seeds, n_conditions = scores[GATED].shape
    return {"target_cell_line": target, "conditions": n_conditions, "condition_target_pairs": n_conditions * n_targets,
            "seeds": n_seeds, "gate_open_pairs": gate_count,
            **{f"{method}_mean_delta_mae": value for method, value in means.items()}, **paired}


def evaluate(output):
    spec = read_protocol()
    manifest_path = DATA / "manifest.json"
    manifest = json.loads(manifest_path.read_bytes())
    if manifest["protocol_sha256"] != sha256_file(PROTOCOL):
        raise ValueError("Additional response panels differ from the locked follow-up")
    conditions, seeds, budget = spec["conditions"], spec["seeds"], spec["budget"]
    n, n_seeds = len(conditions), len(seeds)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    condition_weights = rng.multinomial(n, np.full(n, 1 / n), BOOTSTRAP_REPEATS) / n
    seed_weights = rng.multinomial(n_seeds, np.full(n_seeds, 1 / n_seeds), BOOTSTRAP_REPEATS) / n_seeds
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix="v2-gated-scores-") as temporary:
        stage = Path(temporary)
        by_fold, all_scores, assignments, fits = [], [], [], []
        with (stage / "by_condition.csv").open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(SCORE_FIELDS)
            for definition in spec["folds"]:
                target = definition["target"]
                fold = MulticellFold(target)
                predictions, records, similarity, gate = make_predictions(fold, definition, conditions, manifest, seeds, budget)
                print(f"{target}: predictions fixed; scoring {len(conditions)} follow-up conditions", flush=True)
                truth = followup_panel(manifest, target, conditions)
                scored = score_fold(writer, target, predictions, truth)
                scores = {method: scored[budget, method, ""][..., 0] for method in (EQUAL, WEIGHTED, GATED)}
                if any(values.shape != (n_seeds, n) for values in scores.values()):
                    raise ValueError(f"Incomplete follow-up score grid for {target}")
                all_scores.append(scores)
                fits.extend(records)
                by_fold.append(summarize(target, scores, int(gate.sum()), 1, condition_weights, seed_weights))
                assignments.extend({"target_cell_line": target, "target_ensembl_id": condition,
                                    "source_agreement": float(score) if np.isfinite(score) else None,
                                    "threshold": definition["threshold"], "gate_open": bool(active)}
                                   for condition, score, active in zip(conditions, similarity, gate))
        macro = {method: np.mean([scores[method] for scores in all_scores], axis=0) for method in (EQUAL, WEIGHTED, GATED)}
        overall = summarize("macro", macro, sum(row["gate_open_pairs"] for row in by_fold),
                            len(by_fold), condition_weights, seed_weights)
        write_table(stage / "summary.csv", [overall])
        write_table(stage / "by_fold.csv", by_fold)
        write_table(stage / "gate_assignments.csv", assignments)
        write_table(stage / "fit_audit.csv", fits)
        run = {"protocol_sha256": sha256_file(PROTOCOL), "followup_cache_sha256": sha256_file(manifest_path),
               "budget": budget, "seeds": seeds, "conditions_per_target": n, "target_cell_lines": len(by_fold),
               "target_response_access": "After computing the gate assignments and all predictions in each target fold"}
        (stage / "run.json").write_text(json.dumps(run, indent=2) + "\n", encoding="utf-8")
        output.mkdir(parents=True, exist_ok=True)
        for path in sorted(stage.iterdir(), key=lambda entry: entry.name == "run.json"):
            path.replace(output / path.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("lock", "prepare", "evaluate"))
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    if args.step == "lock":
        lock()
    elif args.step == "prepare":
        prepare()
    else:
        evaluate(args.output)

"""Verify the source-selection artifacts and recompute explicit paired signal ablations."""

import argparse
from collections import defaultdict
import csv
import json
import math
from pathlib import Path

import numpy as np

from evaluate_formal import condition_seed_bootstrap, intervals, write_table
from evaluate_v3_sources import OUTPUT, PROTOCOL, SIGNALS, STRENGTHS, lock_protocol
from prepare_cpu import sha256_file
from split_v3 import LOCK, ROOT, require


def read_rows(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def paired_outputs(split, protocol, run, directory):
    tasks = {(fold["target"], pseudo): tuple(line for line in fold["sources"] if line != pseudo)
             for fold in split["outer_folds"] for pseudo in fold["sources"]}
    task_index = {task: i for i, task in enumerate(tasks)}
    blocks = {condition: i for i, conditions in enumerate(protocol["validation_blocks"]) for condition in conditions}
    ids = split["partitions"]["source_validation"]
    index = {condition: i for i, condition in enumerate(ids)}
    budgets, seeds, methods = protocol["budgets"], run["seeds"], run["methods"]
    require(set(blocks) == set(ids) and len(protocol["validation_blocks"][0]) ==
            len(protocol["validation_blocks"][1]) == 100, "Invalid cross-fitting blocks")
    arrays = {budget: np.full((len(tasks), len(seeds), len(ids), len(methods)), np.nan) for budget in budgets}
    agreement = np.full((len(tasks), len(ids)), np.nan)
    thresholds = np.full((len(tasks), 2), np.nan)
    strata = np.full(agreement.shape, "", dtype="<U9")
    rows = read_rows(directory / "by_condition.csv")
    for row in rows:
        task = row["outer_target"], row["pseudo_target"]
        t, c, b = task_index[task], index[row["condition"]], int(row["scoring_block"])
        s, budget = seeds.index(int(row["seed"])), int(row["budget"])
        point = arrays[budget][t, s, c]
        require(tuple(row[f"source_{slot}_line"] for slot in "ab") == tasks[task] and blocks[row["condition"]] == b
                and np.isnan(point).all(), "Wrong roles, held-out block, or duplicate score")
        point[:] = [float(row[method]) for method in methods]
        value, threshold = float(row["source_agreement"]), float(row["agreement_threshold"])
        group = "undefined" if np.isnan(value) else ("high" if value >= threshold else "low")
        require(row["stratum"] == group, "Incorrect agreement stratum")
        if strata[t, c]:
            require(strata[t, c] == group and np.isclose(agreement[t, c], value, equal_nan=True) and
                    thresholds[t, b] == threshold, "Strata varied with budget or seed")
        agreement[t, c], thresholds[t, b], strata[t, c] = value, threshold, group
    require(all(np.isfinite(scores).all() for scores in arrays.values()), "Missing or nonfinite paired scores")
    block = np.array([blocks[condition] for condition in ids])
    for t in range(len(tasks)):
        for b in range(2):
            require(thresholds[t, b] == np.nanmedian(agreement[t, block != b]),
                    "Threshold was not calculated from the opposite block")
    return arrays, task_index, strata, len(rows), block


def verify_choices(directory, arrays, task_index, run, block):
    grid = defaultdict(list)
    for row in read_rows(directory / "tuning.csv"):
        b = int(row["scoring_block"])
        require(int(row["tuning_block"]) == 1 - b, "Tuned on the scoring block")
        grid[row["outer_target"], int(row["budget"]), b, row["signal"]].append(row)
    choices = {}
    methods = run["methods"]
    for key, rows in grid.items():
        outer, budget, b, _ = key
        best = min(rows, key=lambda row: (float(row["tuning_mean_delta_mae"]), int(row["strength"])))
        require([int(row["strength"]) for row in rows] == list(STRENGTHS)
                and [row for row in rows if row["chosen"] == "True"] == [best], "Wrong strength selection")
        their_tasks = [i for task, i in task_index.items() if task[0] == outer]
        equal = arrays[budget][their_tasks][:, :, block != b, methods.index("equal")]
        require(abs(equal.mean() - float(rows[0]["tuning_mean_delta_mae"])) < 4e-15,
                "The zero strength score differs from the equal-weight calibration block")
        choices[key] = int(best["strength"])
    require(len(choices) == 4 * len(arrays) * 2 * len(SIGNALS), "Missing strength choices")

    source_rows = read_rows(directory / "source_comparisons.csv")
    similarities = {}
    for outer, pseudo in task_index:
        t = task_index[outer, pseudo]
        for budget, scores in arrays.items():
            source_curves = scores[t, ..., 1:3]
            best = int(source_curves.mean(axis=(0, 1)).argmin())
            observations = [row for row in source_rows if (row["outer_target"], row["pseudo_target"],
                                                             int(row["budget"])) == (outer, pseudo, budget)]
            closest = int(np.argmax([float(row["control_pearson"]) for row in observations]))
            similarities[outer, pseudo, budget] = [float(row["control_pearson"]) for row in observations]
            require(len(observations) == 2 and [row["oracle_fixed_single"] for row in observations][best] == "True"
                    and np.array_equal(source_curves[..., best], scores[t, ..., methods.index("oracle_fixed_single")])
                    and np.array_equal(source_curves[..., closest], scores[t, ..., methods.index("closest_control")]),
                    "Closest-source or retrospective best-source audit differs")

    checked = set()
    for row in read_rows(directory / "weights.csv"):
        outer, pseudo = row["outer_target"], row["pseudo_target"]
        budget, seed, b = (int(row[key]) for key in ("budget", "seed", "scoring_block"))
        a, loo = (choices[outer, budget, b, signal] for signal in SIGNALS)
        key = outer, pseudo, budget, seed, b
        require(key not in checked, "Duplicate weight audit record")
        checked.add(key)
        vals = arrays[budget][task_index[outer, pseudo], run["seeds"].index(seed), block == b, :]
        w_control, w_loo, w_joint = (float(row[key]) for key in
                                    ("control_weight_a", "loo_weight_a", "combined_weight_a"))
        similarity_a, similarity_b = similarities[outer, pseudo, budget]
        control_gap = a * (similarity_a - similarity_b)
        tiny = np.finfo(float).tiny
        loo_a, loo_b = (math.log(max(float(row[key]), tiny)) for key in ("loo_mae_a", "loo_mae_b"))
        loo_gap = loo * (loo_b - loo_a)
        expected_weights = [1 / (1 + math.exp(-max(-700, min(700, gap))))
                            for gap in (control_gap, loo_gap, control_gap + loo_gap)]
        require(np.allclose([w_control, w_loo, w_joint], expected_weights, rtol=0, atol=4e-15),
                "Logged softmax weights differ from the audited signals and strengths")
        if a == 0 or loo == 0:
            expected = "adaptation_loo" if a == 0 else "control_pearson"
            expect_w = w_loo if a == 0 else w_control
            require(abs(expect_w - w_joint) < 4e-15 and
                    np.array_equal(vals[:, methods.index(expected)], vals[:, methods.index("combined")]),
                    "Zero-strength signal ablation failed")
        require((a != 0 or w_control == 0.5) and (loo != 0 or w_loo == 0.5), "Zero strength changed equal weights")
    require(len(checked) == len(task_index) * len(arrays) * len(run["seeds"]) * 2, "Missing weight audits")
    return len(choices), len(checked)


def verify_summaries(directory, run, arrays, task_index, strata):
    methods = run["methods"]
    estimates = {}
    for file in ("summary.csv", "strata.csv"):
        for row in read_rows(directory / file):
            outer, budget, method, group = row["outer_target"], int(row["budget"]), row["method"], row["stratum"]
            keep = np.array([outer in ("all", task[0]) for task in task_index])
            selected = np.ones_like(strata[keep], dtype=bool) if group == "all" else strata[keep] == group
            scores = arrays[budget][keep].transpose(0, 2, 1, 3)[selected]
            m = methods.index(method)
            diff = (scores[..., m] - scores[..., 0]).mean()
            require(int(row["task_condition_pairs"]) == len(scores) and
                    abs(diff - float(row["minus_equal_mae"])) < 4e-15 and
                    abs(scores[..., m].mean() - float(row["method_mae"])) < 4e-15 and
                    abs(scores[..., 0].mean() - float(row["equal_mae"])) < 4e-15, "Paired score summary differs")
            estimates[outer, budget, method, group] = diff
    interactions = read_rows(directory / "interactions.csv")
    for row in interactions:
        key = row["outer_target"], int(row["budget"]), row["method"]
        require(abs(estimates[key + ("low",)] - estimates[key + ("high",)] -
                    float(row["low_minus_high_effect"])) < 4e-15,
                "Low-high interaction differs from the paired stratum estimates")
    return len(estimates), len(interactions)


def ablations(arrays, task_index, methods, protocol):
    pairs = (("control_pearson", "equal"), ("adaptation_loo", "equal"),
             ("combined", "adaptation_loo"), ("combined", "control_pearson"))
    if "agreement_shrinkage" in methods:
        pairs += (("agreement_shrinkage", "control_pearson"),)
    n_seed, n_id = next(iter(arrays.values())).shape[1:3]
    bootstrap = protocol["bootstrap"]
    rng = np.random.default_rng(bootstrap["seed"])
    cw = rng.multinomial(n_id, np.full(n_id, 1 / n_id), bootstrap["repeats"]) / n_id
    sw = rng.multinomial(n_seed, np.full(n_seed, 1 / n_seed), bootstrap["repeats"]) / n_seed
    rows = []
    for outer in ("all", *dict.fromkeys(task[0] for task in task_index)):
        keep = [i for task, i in task_index.items() if outer in ("all", task[0])]
        for budget, scores in arrays.items():
            for full, reduced in pairs:
                delta = (scores[keep, ..., methods.index(full)] - scores[keep, ..., methods.index(reduced)]).mean(axis=0)
                low, high = intervals(condition_seed_bootstrap(delta, cw, sw))
                rows.append({"outer_target": outer, "budget": budget, "full": full, "ablated": reduced,
                             "full_minus_ablated_mae": float(delta.mean()), "paired_ci_low": low, "paired_ci_high": high})
    return rows


def verify(directory, reproduction):
    split = json.loads(LOCK.read_bytes())
    protocol = json.loads(PROTOCOL.read_bytes())
    run = json.loads((directory / "run.json").read_bytes())
    require(protocol == lock_protocol(split) and run["protocol_sha256"] == sha256_file(PROTOCOL)
            and run["split_sha256"] == sha256_file(LOCK)
            and run["script_sha256"] == sha256_file(ROOT / "evaluate_v3_sources.py"),
            "Source-selection protocol or evaluator differs")
    hashes = run["output_sha256"]
    files = ("run.json", *hashes)
    require(all(sha256_file(directory / name) == digest for name, digest in hashes.items()), "Output hash differs")
    if reproduction is not None:
        require(all(sha256_file(directory / name) == sha256_file(reproduction / name) for name in files),
                "Controlled rerun differs from the primary results")
    access = run["access_counts"]
    sources = {fold["target"]: set(fold["sources"]) for fold in split["outer_folds"]}
    require(all(row["line"] in sources[row["outer_target"]] and
                row["scope"] in ("source_development", "source_validation", "controls") for row in access),
            "Experiment access trace includes an outer target or protected partition")
    arrays, tasks, strata, scores, block = paired_outputs(split, protocol, run, directory)
    choices, fits = verify_choices(directory, arrays, tasks, run, block)
    summaries, contrasts = verify_summaries(directory, run, arrays, tasks, strata)
    expected = json.loads((ROOT / "results" / "v3_split" / "verification.json").read_bytes())
    before = expected["development_baseline"]["macro_scores"]["equal_ridge"][0]
    current = arrays[20][..., run["methods"].index("equal")].mean()
    require(abs(current - before) < 4e-15, "Step-2 equal baseline differs from step 1")
    path = directory / "ablations.csv"
    write_table(path, ablations(arrays, tasks, run["methods"], protocol))
    report = {"pass": True, "protocol_sha256": sha256_file(PROTOCOL), "run_sha256": sha256_file(directory / "run.json"),
              "verification_script_sha256": sha256_file(Path(__file__)),
              "ablations_sha256": sha256_file(path), "matched_score_rows": scores, "strength_choices": choices,
              "weights_verified": fits, "summary_rows_verified": summaries, "interactions_verified": contrasts,
              "step_1_equal_mae_absolute_difference": float(abs(current - before)),
              "source_only_access_reads": sum(row["reads"] for row in access),
              "byte_identical_rerun_files": len(files) if reproduction is not None else None}
    (directory / "verification.json").write_bytes((json.dumps(report, indent=2) + "\n").encode("utf-8"))
    print(f"Verified {scores} matched score rows, {choices} strength choices, and {contrasts} interactions")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=OUTPUT)
    parser.add_argument("--reproduction", type=Path)
    args = parser.parse_args()
    verify(args.results, args.reproduction)

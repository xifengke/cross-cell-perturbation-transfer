"""Check V3 calibration scores, pairing, tuning and source-only reads."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from evaluate_cpu import top_response_genes
from evaluate_v3_calibration import METHODS, OUTPUT, PROTOCOL, RESIDUALS, ZERO_METHODS, lock_protocol, top_mask
from prepare_cpu import sha256_file
from split_v3 import LOCK, ROOT, require
from v3_calibration import loo_ridge_errors


def read_rows(path):
    with path.open(encoding="utf-8", newline="") as handle:
        yield from csv.DictReader(handle)


def check_boundaries(split, protocol, run):
    sources = {fold["target"]: fold["sources"] for fold in split["outer_folds"]}
    allowed = set(split["partitions"]["source_development"])
    inner = {condition for draw in split["inner_adaptation_draws"] for condition in draw["ordered_targets"]}
    training = protocol["training"]
    groups = [inner, set(training["query_ids"]), *(set(ids) for ids in training["support_banks"])]
    require(set.union(*groups) == allowed and sum(map(len, groups)) == len(allowed) and
            list(map(len, groups)) == [172, 408, 20, 20], "Unexpected residual-fit and support separation")
    validation = protocol["validation"]["pairs"]
    ordered = [pair[key] for pair in validation for key in ("B", "C")]
    require(ordered == split["partitions"]["source_validation"] and
            sum(pair["block"] == 0 for pair in validation) == 50 and
            sum(pair["block"] == 1 for pair in validation) == 50, "Development pair blocks changed")
    access = run["access_counts"]
    require(all(row["line"] in sources[row["outer_target"]] and row["scope"] in
                ("source_development", "source_validation") for row in access), "Run trace used a protected response")
    # A held support outcome can affect its own observed error, but not its leave-one-out prediction.
    x = np.arange(35, dtype=float).reshape(5, 7)
    y = np.square(x) / 30
    before = loo_ridge_errors(x, y)
    y[2] += 3.0
    require(np.max(np.abs(loo_ridge_errors(x, y)[2] - before[2] - 3.0)) < 1e-13,
            "The held-out support outcome changed its baseline prediction")
    # Match the V2 stable ordering for ties and zero-valued genes around the cutoff.
    samples = np.stack((np.zeros(70), np.arange(70) % 3, np.arange(70) - 35))
    require(all(set(np.flatnonzero(mask)) == top_response_genes(row) for row, mask in zip(samples, top_mask(samples))),
            "Top-response recall uses different tie behavior from V2")
    return sources, sum(row["reads"] for row in access)


def check_scores(directory, protocol, run, sources):
    pairs = protocol["validation"]["pairs"]
    layouts = {"delta_mae": {}, "top50_abs_response_recall": {}, "pair_delta_mae": {}}
    for i, pair in enumerate(pairs):
        b, c, block = pair["B"], pair["C"], pair["block"]
        layouts["pair_delta_mae"][b, c] = i, block
        for metric in ("delta_mae", "top50_abs_response_recall"):
            layouts[metric][b, ""] = i * 2, block
            layouts[metric][c, ""] = i * 2 + 1, block
    tasks = {(outer, pseudo): i for i, (outer, pseudo) in enumerate(
        (outer, pseudo) for outer, lines in sources.items() for pseudo in lines)}
    arrays, seen = {}, {}
    for budget in protocol["budgets"]:
        n_seeds = len(run["seeds"]) if budget else 1
        n_methods = len(METHODS if budget else ZERO_METHODS)
        for metric, values in layouts.items():
            shape = len(tasks), n_seeds, len(values)
            arrays[budget, metric] = np.full((*shape, n_methods), np.nan)
            seen[budget, metric] = np.zeros(shape, dtype=bool)
    count = 0
    for row in read_rows(directory / "scores.csv"):
        outer, pseudo = row["outer_target"], row["pseudo_target"]
        expected_sources = [line for line in sources[outer] if line != pseudo]
        require([row["source_a"], row["source_b"]] == expected_sources, "A score uses the wrong source roles")
        budget, seed = int(row["budget"]), int(row["seed"])
        metric = row["metric"]
        position, block = layouts[metric][row["B"], row["C"]]
        seed_i = run["seeds"].index(seed) if budget else 0
        point = tasks[outer, pseudo], seed_i, position
        require(int(row["block"]) == block and (budget or seed == -1) and not seen[budget, metric][point],
                "Duplicate score or mismatched scoring pair block")
        fields, blank = (METHODS, ZERO_METHODS) if budget else (ZERO_METHODS, METHODS)
        require(all(not row[method] for method in blank), "Unexpected budget/method combination")
        arrays[budget, metric][point] = [float(row[method]) for method in fields]
        seen[budget, metric][point] = True
        count += 1
    require(all(mask.all() for mask in seen.values()), "Missing condition or pair scores")
    require(all(np.isfinite(values).all() for (_, metric), values in arrays.items() if metric != "top50_abs_response_recall"),
            "Found a nonfinite absolute error")
    pair_zero = arrays[0, "pair_delta_mae"][:, 0, :, ZERO_METHODS.index("no_change")]
    for budget in protocol["budgets"][1:]:
        pair_mean = arrays[budget, "pair_delta_mae"][..., METHODS.index("target_mean")]
        require(np.max(np.abs(pair_mean - pair_zero[:, None, :])) < 4e-15,
                "Query-invariant predictions must match zero on the pair-difference metric")
    return tasks, arrays, count


def check_summary(directory, tasks, arrays, protocol):
    max_error = 0.0
    count = 0
    ci_count = 0
    main_bootstrap = {}
    repeats = protocol["bootstrap"]["repeats"]
    for metric in ("delta_mae", "pair_delta_mae"):
        rng = np.random.default_rng(protocol["bootstrap"]["seed"])
        _, seeds, ids, _ = arrays[20, metric].shape
        by_id = rng.multinomial(ids, np.repeat(1 / ids, ids), repeats) / ids
        by_seed = rng.multinomial(seeds, np.repeat(1 / seeds, seeds), repeats) / seeds
        main_bootstrap[metric] = by_seed, by_id
    for file in ("summary.csv", "nonlinearity.csv"):
        for row in read_rows(directory / file):
            budget = int(row["budget"])
            names = METHODS if budget else ZERO_METHODS
            key = budget, row["metric"]
            outer = row["outer_target"]
            use = [i for task, i in tasks.items() if outer in ("all", task[0])]
            values = arrays[key][use]
            left, right = (values[..., names.index(row[k])] for k in ("method", "reference"))
            error = max(abs(np.nanmean(left) - float(row["mean"])),
                        abs(np.nanmean(right) - float(row["reference_mean"])),
                        abs(np.nanmean(left - right) - float(row["difference"])))
            max_error = max(max_error, error)
            count += 1
            if outer == "all" and budget == 20 and row["metric"] in main_bootstrap:
                by_seed, by_id = main_bootstrap[row["metric"]]
                paired = (left - right).mean(axis=0)
                draws = np.sum((paired.T @ by_seed.T).T * by_id, axis=1)
                endpoints = [float(row["paired_ci_low"]), float(row["paired_ci_high"])]
                require(np.allclose(np.quantile(draws, [0.025, 0.975]), endpoints, rtol=0, atol=4e-15),
                        "Recomputed primary paired intervals differ")
                ci_count += 1
    require(max_error < 4e-15, "Recomputed summaries differ from the score table")
    baseline = json.loads((ROOT / "results/v3_split/verification.json").read_bytes())
    reference = baseline["development_baseline"]["macro_scores"]
    residual = max(abs(np.mean(arrays[20, metric][..., METHODS.index("equal_ridge")]) - expected)
                   for metric, expected in zip(("delta_mae", "pair_delta_mae"), reference["equal_ridge"]))
    require(residual < 4e-15, "Equal-ridge condition or pair baseline differs from step 1")
    return count, ci_count, max_error, residual


def check_fits(directory, protocol, run, tasks):
    rows = list(read_rows(directory / "fit_audit.csv"))
    expected = {(outer, pseudo, budget, seed) for outer, pseudo in tasks
                for budget in protocol["budgets"][1:] for seed in run["seeds"]}
    keys = {(row["outer_target"], row["pseudo_target"], int(row["budget"]), int(row["seed"])) for row in rows}
    require(keys == expected and len(rows) == len(expected), "Missing or duplicate adaptation audit")
    require(all(row["loo_conditions"] == row["budget"] and all(0 <= float(row[f"{m}_gain"]) <= 1 for m in RESIDUALS)
                for row in rows), "Incorrect leave-one-out count or residual gain")
    tuning = {}
    for row in read_rows(directory / "tuning.csv"):
        block = int(row["scoring_block"])
        require(block == 1 - int(row["tuning_block"]), "Tuning used the scoring block")
        tuning.setdefault((row["outer_target"], int(row["budget"]), block), []).append(row)
    require(len(tuning) == 24, "Missing cross-fit tuning results")
    for candidates in tuning.values():
        expected_grid = protocol["gene_ridge"]["relative_penalties"]
        best = min(candidates, key=lambda r: (float(r["tuning_mean_delta_mae"]), -float(r["penalty"])))
        require([float(r["penalty"]) for r in candidates] == expected_grid and
                [r for r in candidates if r["chosen"] == "True"] == [best], "Wrong gene penalty selection")
    return len(rows), len(tuning)


def verify(directory, reproduction):
    split = json.loads(LOCK.read_bytes())
    protocol = json.loads(PROTOCOL.read_bytes())
    run = json.loads((directory / "run.json").read_bytes())
    require(protocol == lock_protocol(split) and run["protocol_sha256"] == sha256_file(PROTOCOL)
            and run["split_sha256"] == sha256_file(LOCK), "Experiment lock differs")
    require(all(sha256_file(ROOT / name) == digest for name, digest in run["code_sha256"].items()),
            "Calibration source files changed")
    hashes = run["output_sha256"]
    require(all(sha256_file(directory / name) == digest for name, digest in hashes.items()), "Output hash differs")
    reproduced = None
    if reproduction is not None:
        files = ("run.json", *hashes)
        require(all(sha256_file(directory / name) == sha256_file(reproduction / name) for name in files),
                "Independent rerun differs from the delivered results")
        reproduced = len(files)
    sources, reading = check_boundaries(split, protocol, run)
    tasks, arrays, score_count = check_scores(directory, protocol, run, sources)
    row_count, ci_count, maximum_error, baseline_error = check_summary(directory, tasks, arrays, protocol)
    fit_count, tuning_count = check_fits(directory, protocol, run, tasks)
    report = {"pass": True, "run_sha256": sha256_file(directory / "run.json"),
              "verification_script_sha256": sha256_file(Path(__file__)), "score_rows": score_count,
              "summary_rows": row_count, "primary_intervals": ci_count, "summary_max_absolute_error": maximum_error,
              "step_1_ridge_max_absolute_error": baseline_error, "adaptation_fits": fit_count,
              "cross_fit_choices": tuning_count, "source_only_reads": reading,
              "byte_identical_rerun_files": reproduced}
    (directory / "verification.json").write_bytes((json.dumps(report, indent=2) + "\n").encode("utf-8"))
    print(f"Verified {score_count} condition, recall and pair-score rows and {fit_count} adaptation fits", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=OUTPUT)
    parser.add_argument("--reproduction", type=Path)
    args = parser.parse_args()
    verify(args.results, args.reproduction)

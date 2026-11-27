"""Independently aggregate the sealed V3 holdout scores and verify access order."""

import argparse
from collections import Counter
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

from evaluate_v3_holdout import (
    METRICS, OUTPUT, PRIMARY, PROTOCOL, Holdout, bootstrap, check_lock, ids_hash, lock_protocol,
    prepare_fold, read_rows,
)
from prepare_cpu import sha256_file
from split_v3 import LOCK, require


def verify_access(split, protocol, run, directory):
    folds = {fold["target"]: fold["sources"] for fold in split["outer_folds"]}
    trace = run["trace"]
    expected = Counter()
    for target, sources in folds.items():
        for line in sources:
            expected[target, "source_development", line] = 1
            expected[target, "evaluation_source", line] = 1
        for line in (*sources, target):
            expected[target, "controls", line] = 1
            expected[target, "outer_adaptation", line] = 30
        expected[target, "evaluation_target", target] = 1
    require(len(expected) == len(trace) and
            {(r["target"], r["scope"], r["line"]): r["reads"] for r in trace} == expected,
            "Unexpected holdout reads or fold roles")
    require(all(row["scope"] == "evaluation_target" for row in trace[-4:]) and
            run["prediction_seals_written_before_target_outcomes"], "Fit/prediction input followed a target outcome")
    gate = Holdout(split)
    with patch.object(gate, "_read_evaluation", side_effect=AssertionError("Unauthorized evaluation read")):
        try:
            gate.truth(next(iter(folds)))
        except ValueError:
            pass
        else:
            raise AssertionError("Unsealed target outcome was authorized")
    seal_rows = read_rows(directory / "prediction_seals.csv")
    seals = {(r["target"], int(r["budget"]), int(r["seed"]), r["method"], int(r["component"])): r["sha256"]
             for r in seal_rows}
    expected_keys = {(outer, int(budget), seed, method, component)
                     for outer in folds for budget, methods in protocol["methods"].items()
                     for seed in (run["seeds"] if int(budget) else [-1]) for method in methods
                     for component in range(1, 4 if method.startswith("two_source") else 2)}
    require(seals.keys() == expected_keys and len(seal_rows) == len(seals) and
            all(len(digest) == 64 for digest in seals.values()), "Unexpected prediction seal coverage")

    prefixes = {draw["seed"]: draw["ordered_targets"] for draw in split["outer_adaptation_draws"]}
    singles = read_rows(directory / "single_sources.csv")
    sims = {target: np.array([float(r["control_pearson"]) for r in singles if r["target"] == target])
            for target in folds}
    fits = read_rows(directory / "fit_audit.csv")
    actual = set()
    for row in fits:
        outer, budget, seed = row["target"], int(row["budget"]), int(row["seed"])
        actual.add((outer, budget, seed))
        weights = np.exp((sims[outer] - max(sims[outer])) * protocol["pearson_strength"][outer][str(budget)])
        require(row["support_sha256"] == ids_hash(prefixes[seed][:budget]) and int(row["target_observations"]) == budget and
                all(0 <= float(row[key]) <= 1 for key in ("equal_mlp_gain", "pearson_mlp_gain")) and
                np.allclose(weights / weights.sum(), [float(row[f"weight_{i}"]) for i in (1, 2, 3)], rtol=0, atol=1e-15),
                "Adaptation prefix, weights or gains differ from the lock")
    require(len(fits) == len(actual) == 120, "Adaptation fit audit coverage differs")
    return seals, sum(expected.values())


def read_scores(directory, split, protocol, run):
    targets = run["folds"]
    ids = split["partitions"]["v3_local_evaluation"]
    pairs = {(pair["B"], pair["C"]): j for j, pair in enumerate(split["scoring_pairs"])}
    positions = {condition: j for j, condition in enumerate(ids)}
    arrays, visited = {}, {}
    for budget, methods in protocol["methods"].items():
        b = int(budget)
        for metric in METRICS:
            shape = len(targets), len(run["seeds"]) if b else 1, len(pairs if metric == METRICS[2] else ids)
            arrays[b, metric] = {name: np.full(shape, np.nan) for name in methods}
            visited[b, metric] = np.zeros(shape, dtype=bool)
    groups = np.full((len(targets), len(ids)), "", dtype="<U9")
    for row in read_rows(directory / "scores.csv"):
        b, seed, metric = int(row["budget"]), int(row["seed"]), row["metric"]
        outer = row["target"]
        t = targets.index(outer)
        s = run["seeds"].index(seed) if b else 0
        if metric == METRICS[2]:
            j = pairs[row["B"], row["C"]]
        else:
            require(not row["C"], "Condition score includes a second ID")
            j = positions[row["B"]]
            rho = float(row["agreement"])
            group = "undefined" if not np.isfinite(rho) else ("high" if rho >= protocol["agreement_threshold"][outer] else "low")
            require(row["group"] == group and groups[t, j] in ("", group), "Invalid agreement assignment")
            groups[t, j] = group
        key = b, metric
        require((b or seed == -1) and not visited[key][t, s, j], "Duplicate or wrong score row")
        visited[key][t, s, j] = True
        for name, values in arrays[key].items():
            values[t, s, j] = float(row[name])
    require(all(mask.all() for mask in visited.values()) and
            all(np.isfinite(values).all() for table in arrays.values() for values in table.values()),
            "Incomplete or nonfinite holdout scores")
    constant = arrays[0, METRICS[2]]["no_change"]
    for budget in (5, 10, 20):
        require(np.max(np.abs(arrays[budget, METRICS[2]]["target_mean"] - constant)) < 3e-15,
                "Constant predictions changed the perturbation differences")
    return arrays, groups, sum(int(rows.sum()) for rows in visited.values())


def verify_summary(arrays, directory, targets):
    maximum = 0.0
    rows = read_rows(directory / "summary.csv")
    weights = {(budget, metric): bootstrap(next(iter(table.values())).shape[2], next(iter(table.values())).shape[1])
               for (budget, metric), table in arrays.items()}
    for row in rows:
        budget, metric = int(row["budget"]), row["metric"]
        table = arrays[budget, metric]
        keep = [i for i, target in enumerate(targets) if row["target"] in ("all", target)]
        if row["method"] == "factorial_interaction":
            left = table["pearson_mlp"] - table["equal_mlp"]
            right = table["pearson_ridge"] - table["equal_ridge"]
        else:
            left, right = table[row["method"]], table[row["reference"]]
        left, right = left[keep], right[keep]
        effect = (left - right).mean(axis=0)
        cw, sw = weights[budget, metric]
        resample = ((effect.T @ sw.T).T * cw).mean(axis=1)
        lo, hi = np.quantile(resample, (0.025, 0.975))
        vals = left.mean(), right.mean(), effect.mean(), lo, hi
        keys = "value", "reference_value", "difference", "paired_ci_low", "paired_ci_high"
        maximum = max(maximum, *(abs(x - float(row[k])) for x, k in zip(vals, keys)))
    require(maximum < 4e-15, "Independent summary or paired interval differs")
    return len(rows), maximum


def verify_groups(arrays, groups, directory, targets):
    rows = read_rows(directory / "strata.csv")
    effects = {}
    for row in rows:
        b, outer, group = int(row["budget"]), row["target"], row["group"]
        values = arrays[b, "delta_mae"]
        keep = [i for i, target in enumerate(targets) if outer in ("all", target)]
        choose = groups[keep] == group
        equal = values["equal_ridge"][keep].transpose(0, 2, 1)[choose]
        weighted = values["pearson_ridge"][keep].transpose(0, 2, 1)[choose]
        effect = (weighted - equal).mean()
        require(int(row["target_condition_count"]) == len(equal) and
                abs(effect - float(row["difference"])) < 4e-15, "Agreement group result differs")
        effects[b, outer, group] = effect
    interactions = read_rows(directory / "agreement_contrasts.csv")
    for row in interactions:
        b, outer = int(row["budget"]), row["target"]
        require(abs(effects[b, outer, "low"] - effects[b, outer, "high"] -
                    float(row["low_minus_high_difference"])) < 4e-15, "Group contrast changed")
    return len(rows), len(interactions)


def verify_failures(arrays, directory, split, targets):
    ids = split["partitions"]["v3_local_evaluation"]
    pairs = [(p["B"], p["C"]) for p in split["scoring_pairs"]]
    failures = read_rows(directory / "failure_cases.csv")
    matched = set()
    for target_i, target in enumerate(targets):
        for metric, labels in (("delta_mae", [(key, "") for key in ids]), ("pair_delta_mae", pairs)):
            table = arrays[20, metric]
            for method in PRIMARY[1:4]:
                delta = table[method][target_i].mean(axis=0) - table["equal_ridge"][target_i].mean(axis=0)
                expected = sorted((j for j, value in enumerate(delta) if value > 0),
                                  key=lambda j: (-delta[j], labels[j]))[:3]
                rows = [r for r in failures if (r["target"], r["metric"], r["method"]) == (target, metric, method)]
                require(len(rows) == len(expected), "Failure case count differs")
                for rank, (row, j) in enumerate(zip(rows, expected), 1):
                    require(int(row["rank"]) == rank and (row["B"], row["C"]) == labels[j] and
                            abs(float(row["increase"]) - delta[j]) < 4e-15, "Failure case rankings differ")
                    matched.add((target, metric, method, rank))
    require(len(matched) == len(failures), "Unexpected failure case rows")
    return len(matched)


def verify(directory, replay):
    split, protocol = (json.loads(file.read_bytes()) for file in (LOCK, PROTOCOL))
    run = json.loads((directory / "run.json").read_bytes())
    check_lock(protocol)
    require(protocol == lock_protocol(split) and run["protocol_sha256"] == sha256_file(PROTOCOL),
            "Source-validation candidate lock did not reproduce")
    require(all(sha256_file(directory / name) == digest for name, digest in run["output_sha256"].items()),
            "Output file differs from run manifest")
    seals, reads = verify_access(split, protocol, run, directory)
    arrays, groups, rows = read_scores(directory, split, protocol, run)
    summaries, error = verify_summary(arrays, directory, run["folds"])
    strata, comparisons = verify_groups(arrays, groups, directory, run["folds"])
    failures = verify_failures(arrays, directory, split, run["folds"])
    replay_count = 0
    if replay:
        data = Holdout(split)
        for fold in split["outer_folds"]:
            prepare_fold(fold, split, protocol, data)
        regenerated = {(outer, b, seed, method, i): digest for outer, batch in data.seals.items()
                       for (b, seed, method), digests in batch.items() for i, digest in enumerate(digests, 1)}
        require(not data.scored and regenerated == seals, "Prediction replay diverged")
        replay_count = len(regenerated)
    result = {"pass": True, "run_sha256": sha256_file(directory / "run.json"),
              "score_rows": rows, "summary_and_interval_rows": summaries, "max_summary_absolute_error": error,
              "strata_rows": strata, "low_high_contrasts": comparisons, "failure_cases_checked": failures,
              "traced_reads": reads, "target_truth_reads": 4, "sealed_predictions": len(seals),
              "reproduced_prediction_seals_without_target_scoring": replay_count}
    (directory / "verification.json").write_bytes((json.dumps(result, indent=2) + "\n").encode("utf-8"))
    print(f"Verified {rows} score rows, {summaries} intervals, {failures} cases and {replay_count} replayed seals")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=OUTPUT)
    parser.add_argument("--replay-predictions", action="store_true")
    args = parser.parse_args()
    verify(args.results, args.replay_predictions)

"""Check the frozen follow-up, reconstruct its scores, and trace cache access."""

import csv
import hashlib
from itertools import combinations, groupby, product
import json
from pathlib import Path
import tempfile
from unittest.mock import patch

import numpy as np

from evaluate_agreement_followup import DATA, EQUAL, GATED, OUTPUT, PROTOCOL, WEIGHTED, evaluate, followup_panel, lock
from evaluate_cpu import BOOTSTRAP_REPEATS, BOOTSTRAP_SEED, load_panel, pearson
from evaluate_multicell import OUTPUT as BASELINES
from evaluate_source_weights import OUTPUT as WEIGHT_FITS
from multicell_data import MULTICELL_DATA, panel_targets
from prepare_cpu import sha256_file
from split_multicell import AUDIT, SPLIT
from verify_multicell_baselines import group_key, panel, read_table


def agreement(responses):
    return np.array([np.mean([np.nan if score is None else score
                             for score in (pearson(a, b) for a, b in combinations(vectors, 2))])
                     for vectors in zip(*responses)])


def fitting_rows(path):
    return {(row["target_cell_line"], int(row["seed"])): row
            for row in read_table(path) if int(row["budget"]) == 20}


def verify_scores(split, spec, manifest):
    conditions, seeds = spec["conditions"], spec["seeds"]
    partitions = split["partitions"]
    prior_support = {g for draw in split["draws"] for g in draw["ordered_targets"]}
    assert set(conditions) == set(partitions["target_adaptation_pool"]) - prior_support
    assert all(not set(conditions) & set(values) for role, values in partitions.items()
               if role != "target_adaptation_pool")
    assert len(conditions) == len(set(conditions)) == 70
    assert spec["budget"] == 20 and seeds == [draw["seed"] for draw in split["draws"]]
    assert manifest["protocol_sha256"] == sha256_file(PROTOCOL)
    coverage = {row["target_ensembl_id"]: row for row in read_table(AUDIT / "target_coverage.csv")}
    roles = {fold["target"]: fold for fold in spec["folds"]}
    queries = {line: followup_panel(manifest, line, conditions) for line in roles}
    for line, query in queries.items():
        retained = query["case_counts"]
        expected = np.array([int(coverage[g][f"{line.lower()}_matched_cells"]) for g in conditions])
        assert np.all(retained <= expected)
        assert int((expected - retained).sum()) == manifest["inputs"][line]["zero_library_case_cells"]
    validation = {line: panel(line, "source_validation")["delta"] for line in roles}
    adaptation = {line: panel(line, "adaptation")["delta"] for line in roles}
    index = {g: i for i, g in enumerate(panel_targets(split)["adaptation"])}
    draws = {draw["seed"]: draw["ordered_targets"][:spec["budget"]] for draw in split["draws"]}
    gates = {}
    assignments = read_table(OUTPUT / "gate_assignments.csv")
    for definition in split["outer_folds"]:
        target, sources = definition["target"], definition["sources"]
        assert roles[target]["sources"] == sources
        calibration = agreement([validation[line] for line in sources])
        defined = sorted(calibration[np.isfinite(calibration)], reverse=True)
        threshold = defined[len(defined) // 3 - 1]
        np.testing.assert_allclose(threshold, roles[target]["threshold"], rtol=0, atol=1e-12)
        similarity = agreement([queries[line]["delta"] for line in sources])
        gate = np.isfinite(similarity) & (similarity >= roles[target]["threshold"])
        rows = [row for row in assignments if row["target_cell_line"] == target]
        assert [row["target_ensembl_id"] for row in rows] == conditions
        assert [row["gate_open"] for row in rows] == [str(bool(value)) for value in gate]
        np.testing.assert_allclose([float(row["source_agreement"]) if row["source_agreement"] else np.nan for row in rows],
                                   similarity, rtol=0, atol=1e-12)
        gates[target] = gate

    base = fitting_rows(BASELINES / "fit_audit.csv")
    learned = fitting_rows(WEIGHT_FITS / "fit_audit.csv")
    fits = fitting_rows(OUTPUT / "fit_audit.csv")
    assert set(fits) == set(product(roles, seeds))
    scores = {}
    max_error = 0.0
    with (OUTPUT / "by_condition.csv").open(encoding="utf-8", newline="") as handle:
        for (target, budget, seed, method, source), group in groupby(csv.DictReader(handle), key=group_key):
            key = target, seed
            assert budget == 20 and not source and (target, seed, method) not in scores
            rows = list(group)
            assert [row["target_ensembl_id"] for row in rows] == conditions
            chosen = draws[seed]
            assert not set(chosen) & set(conditions)
            prefix_hash = hashlib.sha256("\n".join(chosen).encode()).hexdigest()
            assert (fits[key]["support_sha256"] == base[key]["adaptation_prefix_sha256"]
                    == learned[key]["adaptation_prefix_sha256"] == prefix_hash)
            picks = [index[g] for g in chosen]
            target_mean = adaptation[target][picks].mean(axis=0)
            sources = roles[target]["sources"]
            centered = [queries[line]["delta"] - adaptation[line][picks].mean(axis=0) for line in sources]
            eq_slope = float(base[key]["ridge_slope"])
            coefficients = [float(learned[key][f"coefficient_{line}"]) for line in sources]
            np.testing.assert_allclose([eq_slope, sum(coefficients)],
                                      [float(fits[key]["equal_ridge_scale"]), float(fits[key]["weighted_ridge_scale"])],
                                      rtol=0, atol=1e-12)
            equal = target_mean + eq_slope * (sum(centered) / len(sources))
            weighted = target_mean + sum(coefficient * values for coefficient, values in zip(coefficients, centered))
            predicted = {EQUAL: equal, WEIGHTED: weighted, GATED: np.where(gates[target][:, None], weighted, equal)}[method]
            independent = np.abs(predicted - queries[target]["delta"]).mean(axis=1)
            observed = np.array([float(row["delta_mae"]) for row in rows])
            max_error = max(max_error, float(np.max(np.abs(observed - independent))))
            scores[target, seed, method] = observed
    assert scores.keys() == set(product(roles, seeds, (EQUAL, WEIGHTED, GATED))) and max_error < 1e-12
    return scores, gates, {"fit_scenarios_checked": len(fits), "score_rows_checked": len(scores) * len(conditions),
                           "gate_assignments_checked": len(assignments), "max_mae_error": max_error}


def verify_summary(spec, scores, gates):
    n, seeds = len(spec["conditions"]), spec["seeds"]
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    test_draws = rng.multinomial(n, np.full(n, 1 / n), BOOTSTRAP_REPEATS) / n
    seed_draws = rng.multinomial(len(seeds), np.full(len(seeds), 1 / len(seeds)), BOOTSTRAP_REPEATS) / len(seeds)
    methods = (EQUAL, WEIGHTED, GATED)
    rows = read_table(OUTPUT / "by_fold.csv") + read_table(OUTPUT / "summary.csv")
    assert {row["target_cell_line"] for row in rows} == {*gates, "macro"}
    for row in rows:
        line = row["target_cell_line"]
        targets = list(gates) if line == "macro" else [line]
        assert int(row["gate_open_pairs"]) == sum(int(gates[line].sum()) for line in targets)
        point = {method: np.mean([[scores[line, seed, method] for seed in seeds] for line in targets], axis=0)
                 for method in methods}
        np.testing.assert_allclose([curve.mean() for curve in point.values()],
                                  [float(row[f"{method}_mean_delta_mae"]) for method in methods], rtol=0, atol=1e-12)
        for method in (EQUAL, WEIGHTED):
            diff = point[GATED] - point[method]
            bootstrap = ((seed_draws @ diff) * test_draws).sum(axis=1)
            expected = [diff.mean(), *np.quantile(bootstrap, [0.025, 0.975])]
            np.testing.assert_allclose(expected, [float(row[f"gated_minus_{method}"]),
                                       float(row[f"paired_{method}_ci_low"]), float(row[f"paired_{method}_ci_high"])],
                                       rtol=0, atol=1e-12)
    return len(rows)


if __name__ == "__main__":
    split, spec = (json.loads(path.read_bytes()) for path in (SPLIT, PROTOCOL))
    manifest = json.loads((DATA / "manifest.json").read_bytes())
    access = []

    def trace_panel(directory, record, line, conditions):
        access.append(("fit", line))
        return load_panel(directory, record, line, conditions)

    def trace_query(record, line, conditions):
        access.append(("query", line))
        return followup_panel(record, line, conditions)

    lock()
    scores, gates, checks = verify_scores(split, spec, manifest)
    summary_count = verify_summary(spec, scores, gates)
    names = ("by_condition.csv", "by_fold.csv", "summary.csv", "gate_assignments.csv", "fit_audit.csv", "run.json")
    with tempfile.TemporaryDirectory(dir=OUTPUT.parent, prefix="v2-followup-repeat-") as temporary:
        repeat = Path(temporary)
        with patch("multicell_data.load_panel", side_effect=trace_panel), patch(
            "evaluate_agreement_followup.followup_panel", side_effect=trace_query,
        ):
            evaluate(repeat)
        expected = []
        for fold in spec["folds"]:
            target, sources = fold["target"], fold["sources"]
            expected.extend(("query", line) for line in sources)
            expected.extend(("fit", f"{line}_adaptation") for line in [*sources, target])
            expected.append(("query", target))
        assert access == expected
        hashes = {name: sha256_file(OUTPUT / name) for name in names}
        assert all(sha256_file(repeat / name) == hashes[name] for name in names)
    result = {**checks, "summary_rows_checked": summary_count, "protocol_sha256": sha256_file(PROTOCOL),
              "scoring_replay_panel_access": access, "byte_identical_repeat_sha256": hashes}
    (OUTPUT / "verification.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result), flush=True)

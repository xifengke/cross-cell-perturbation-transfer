"""Verify the V3 lock and run a source-only baseline on V2's source-validation IDs."""

import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from evaluate_formal import fit_linear_calibration
from multicell_data import panel_targets
from prepare_cpu import sha256_file
from split_formal import RIDGE_STRENGTH
from split_v3 import INPUTS, LOCK, ROOT, build_split, require, write_locked_split
from v3_data import V3Data, read_response_rows


OUTPUT = ROOT / "results" / "v3_split" / "verification.json"
ROLE_FILES = {"source_development": "source_fit", "source_validation": "source_validation",
              "outer_adaptation": "adaptation"}


def ids_hash(ids):
    return hashlib.sha256("\n".join(ids).encode("utf-8")).hexdigest()


def verify_lock(split):
    part = split["partitions"]
    evaluation = part["v3_local_evaluation"]
    provenance = split["candidate_provenance"]
    candidates = provenance["ranked_candidates"]
    ranked = sorted(candidates, key=lambda condition: (
        hashlib.sha256(f"{provenance['rank_seed']}:{condition}".encode("utf-8")).hexdigest(), condition))
    require(ranked == candidates and evaluation == ranked[:200], "V3 SHA-256 ranking differs")
    require([condition for pair in split["scoring_pairs"] for condition in (pair["B"], pair["C"])] == evaluation,
            "V3 pairs must cover the ranked holdout in consecutive order")
    require(len(set().union(*part.values())) == sum(map(len, part.values())), "Overlapping V3 partitions")
    outer = {condition for draw in split["outer_adaptation_draws"] for condition in draw["ordered_targets"]}
    inner = {condition for draw in split["inner_adaptation_draws"] for condition in draw["ordered_targets"]}
    require(not outer.intersection(set().union(*part.values())) and inner <= set(part["source_development"]),
            "V3 adaptation contains out-of-scope conditions")
    with TemporaryDirectory(prefix="verify-v3-") as directory:
        regenerated = Path(directory) / LOCK.name
        write_locked_split(regenerated, build_split())
        require(regenerated.read_bytes() == LOCK.read_bytes(), "Regenerated V3 lock is different")
        sample = np.arange(30, dtype="<f8").reshape(6, 5)
        sample_file = Path(directory) / "sample.npz"
        np.savez_compressed(sample_file, delta=sample)
        require(np.array_equal(read_response_rows(sample_file, [5, 0, 2], sample.shape), sample[[5, 0, 2]]),
                "Selected NPZ rows did not preserve request order")
    return {"byte_identical_regeneration": True, "rank_seed": provenance["rank_seed"],
            "ranked_candidates": len(candidates), "ranked_candidate_ids_sha256": ids_hash(candidates),
            "evaluation_ids_sha256": ids_hash(evaluation), "scoring_pairs": len(split["scoring_pairs"]),
            "partition_sizes": {key: len(ids) for key, ids in part.items()},
            "outer_adaptation_union": len(outer), "inner_adaptation_union": len(inner)}


def verify_history(split):
    part = split["partitions"]
    old_run = json.loads((ROOT / INPUTS["diagnostic"]).read_bytes())
    expected = {(fold["target"], pseudo, str(budget), seed): ids_hash(ids[:budget])
                for fold in split["outer_folds"] for pseudo in fold["sources"]
                for budget in old_run["budgets"] for seed, ids in old_run["support_draws"].items()}
    fit_file = ROOT / "results/v2_source_agreement/fit_audit.csv"
    with fit_file.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    actual = {(row["outer_target"], row["pseudo_target"], row["budget"], row["seed"]): row["support_sha256"]
              for row in rows}
    require(len(rows) == len(actual) == 360 and actual == expected, "Historical inner-fit audit differs")
    records = {fit_file.relative_to(ROOT).as_posix(): sha256_file(fit_file)}
    for partition, name in (("v2_formal_test_history", "v2_baselines"),
                            ("v2_followup_history", "v2_agreement_followup")):
        path = ROOT / f"results/{name}/by_condition.csv"
        with path.open(encoding="utf-8", newline="") as handle:
            observed = {(row["target_cell_line"], row["target_ensembl_id"]) for row in csv.DictReader(handle)}
        expected_ids = {(fold["target"], condition) for fold in split["outer_folds"] for condition in part[partition]}
        require(observed == expected_ids, f"Historical score coverage differs for {partition}")
        records[path.relative_to(ROOT).as_posix()] = sha256_file(path)
    provenance = split["candidate_provenance"]
    return {"v2_source_fit_and_mean_count": provenance["v2_source_fit_count"],
            "v1_adaptation_in_source_fit": len(provenance["v1_support_in_v2_source_fit"]),
            "v2_diagnostic_adaptation": len(provenance["v2_diagnostic_support"]),
            "historical_adaptation_overlap": provenance["historical_support_overlap_count"],
            "v2_diagnostic_fit_prefixes_verified": len(rows), "historical_result_sha256": records}


def scores(prediction, truth):
    condition_mae = np.abs(prediction - truth).mean()
    pair_error = (prediction[::2] - prediction[1::2]) - (truth[::2] - truth[1::2])
    return np.array([condition_mae, np.abs(pair_error).mean()])


def run_baseline(split, read):
    """Fit V2's ridge on two of the three outer sources, with the third as pseudo-target."""
    draws = [draw["ordered_targets"] for draw in split["inner_adaptation_draws"]]
    support = sorted(set().union(*draws))
    index = {condition: i for i, condition in enumerate(support)}
    validation = split["partitions"]["source_validation"]
    rows = []
    for fold in split["outer_folds"]:
        outer = fold["target"]
        source_lines = fold["sources"]
        panels = {line: read(outer, "source_development", line, support) for line in source_lines}
        for pseudo in source_lines:
            sources = [line for line in source_lines if line != pseudo]
            source_support = (panels[sources[0]] + panels[sources[1]]) / 2
            fits = []
            for draw in draws:
                pos = [index[condition] for condition in draw]
                require(len(pos) == 20, "Wrong inner baseline budget")
                fits.append(fit_linear_calibration(source_support[pos], panels[pseudo][pos], RIDGE_STRENGTH))

            direct = np.mean([read(outer, "source_validation", line, validation) for line in sources], axis=0)
            zero = np.broadcast_to(0.0, direct.shape)
            means = [np.broadcast_to(y, direct.shape) for _, y, _ in fits]
            ridge = [y + slope * (direct - x) for x, y, slope in fits]
            truth = read(outer, "source_validation", pseudo, validation)
            task_scores = {"no_change": scores(zero, truth), "equal_direct": scores(direct, truth),
                           "target_mean": np.mean([scores(pred, truth) for pred in means], axis=0),
                           "equal_ridge": np.mean([scores(pred, truth) for pred in ridge], axis=0)}
            require(np.allclose(task_scores["no_change"][1], task_scores["target_mean"][1], rtol=0, atol=1e-15),
                    "Constant predictions must give identical pair-difference scores")
            rows.append({"outer_target": outer, "pseudo_target": pseudo, "sources": sources,
                         "slopes_in_seed_order": [fit[2] for fit in fits],
                         "scores": {key: value.tolist() for key, value in task_scores.items()}})
    macro = {method: np.mean([row["scores"][method] for row in rows], axis=0).tolist()
             for method in rows[0]["scores"]}
    return {"scope": "Source-validation smoke test on two-source pseudo-target tasks",
            "metrics_in_order": ["delta_mae", "pair_delta_mae"],
            "validation_conditions": len(validation), "validation_pairs": len(validation) // 2,
            "validation_pairing": "Consecutive IDs in locked source-validation order, for this check only",
            "calibration_budget": 20, "seeds": len(draws), "ridge_fits": len(rows) * len(draws),
            "ridge_strength": RIDGE_STRENGTH, "macro_scores": macro, "tasks": rows}


def verify_access(split):
    data = V3Data()
    v2_panels = panel_targets(json.loads((ROOT / INPUTS["v2"]).read_bytes()))
    physical_indices = {role: {condition: i for i, condition in enumerate(ids)} for role, ids in v2_panels.items()}
    allowed = Counter()
    denied = Counter()
    holdout = split["partitions"]["v3_local_evaluation"][0]
    histories = split["partitions"]
    protected = set().union(histories["v3_local_evaluation"], histories["v2_formal_test_history"],
                            histories["v2_followup_history"])
    development = histories["source_development"][0]
    validation = histories["source_validation"][0]
    n_genes = split["expression_genes"]
    outer_ids = sorted(set().union(*(draw["ordered_targets"] for draw in split["outer_adaptation_draws"])))
    traces = []

    with patch("v3_data.read_response_rows", wraps=read_response_rows) as reader:
        def read(outer, scope, line, ids, **run):
            before = reader.call_count
            matrix = data.responses(outer, scope, line, ids, **run)
            require(matrix.shape == (len(ids), n_genes), "V3 response did not match the requested budget")
            require(scope == "outer_adaptation" or line != outer, "Development read reached the outer target")
            if ids:
                role = ROLE_FILES[scope]
                path, rows, shape = reader.call_args.args
                require(reader.call_count == before + 1 and path.name == f"{line.lower()}_{role}.npz" and
                        rows == [physical_indices[role][condition] for condition in ids] and
                        shape == (len(v2_panels[role]), n_genes), "Unexpected physical row selection")
            else:
                require(reader.call_count == before, "A zero-budget request read response rows")
            traces.append((outer, scope, line, tuple(ids)))
            allowed[(scope, len(ids) if scope == "outer_adaptation" else "all_requests")] += 1
            return matrix

        def reject(label, *args, **run):
            with patch.object(data, "_panel_index", side_effect=AssertionError("Denied request reached the cache")):
                try:
                    data.responses(*args, **run)
                except PermissionError:
                    denied[label] += 1
                else:
                    raise AssertionError(f"Out-of-scope response request accepted: {label}")

        baseline = run_baseline(split, read)
        require(all(scope in ("source_development", "source_validation") for _, scope, _, _ in traces),
                "The development baseline used an outer adaptation response")
        for fold in split["outer_folds"]:
            outer = fold["target"]
            source = fold["sources"][0]
            reject("outer_target_development", outer, "source_development", outer, [development])
            reject("outer_target_validation", outer, "source_validation", outer, [validation])
            reject("validation_id_in_fit", outer, "source_development", source, [validation])
            reject("holdout_fit_source", outer, "source_development", source, [holdout])
            reject("holdout_fit_outer_target", outer, "source_development", outer, [holdout])
            reject("holdout_prediction_step_1", outer, "evaluation_source", source, [holdout])
            reject("holdout_scoring_step_1", outer, "evaluation_target", outer, [holdout])
            reject("holdout_adaptation", outer, "outer_adaptation", outer, [holdout], budget=5, seed=0)
            for role in ("v2_formal_test_history", "v2_followup_history"):
                reject(role, outer, "source_development", source, histories[role][:1])
            read(outer, "outer_adaptation", outer, [], budget=0)
            reject("zero_budget_with_rows", outer, "outer_adaptation", outer, [development], budget=0)
            for line in (*fold["sources"], outer):
                data.controls(outer, line)
                allowed[("controls", "all_requests")] += 1
            for draw in split["outer_adaptation_draws"]:
                seed, ids = draw["seed"], draw["ordered_targets"]
                extra = next(condition for condition in outer_ids if condition not in ids)
                for budget in split["budgets"][1:]:
                    read(outer, "outer_adaptation", outer, ids[:budget], budget=budget, seed=seed)
                    reject("wrong_outer_prefix", outer, "outer_adaptation", outer, ids[1:budget] + ids[:1],
                           budget=budget, seed=seed)
                    reject("over_budget", outer, "outer_adaptation", outer, ids[:budget] + [extra],
                           budget=budget, seed=seed)
                    if seed == 0:
                        for line in fold["sources"]:
                            read(outer, "outer_adaptation", line, ids[:budget], budget=budget, seed=seed)

    protected_reads = sum(bool(protected.intersection(ids)) for _, _, _, ids in traces)
    require(protected_reads == 0, "A step-1 request materialized a protected condition")
    trace_hash = hashlib.sha256(json.dumps(traces, separators=(",", ":")).encode("utf-8")).hexdigest()
    return baseline, {"authorized_reads": {f"{scope}:{budget}": count for (scope, budget), count in allowed.items()},
                      "requests_denied_before_cache_lookup": dict(denied),
                      "cache_npz_sha256": {path.name: digest for path, digest in sorted(data._verified.items())},
                      "response_request_trace_sha256": trace_hash,
                      "response_reads_of_v3_evaluation_or_v2_scored_conditions": protected_reads,
                      "boundary": "Verified API reads and materialized response rows. File hashing and compressed "
                                  "stream traversal may touch the backing NPZ bytes outside the selected rows."}


def verify(output):
    split = json.loads(LOCK.read_bytes())
    lock_check = verify_lock(split)
    history_check = verify_history(split)
    baseline, access = verify_access(split)
    files = [LOCK, *(ROOT / INPUTS[key] for key in INPUTS), ROOT / "split_v3.py",
             ROOT / "v3_data.py", ROOT / "verify_v3.py"]
    result = {"pass": True, "sha256": {path.relative_to(ROOT).as_posix(): sha256_file(path) for path in files},
              "split": lock_check, "provenance": history_check, "access": access, "development_baseline": baseline}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes((json.dumps(result, indent=2, allow_nan=False) + "\n").encode("utf-8"))
    print(f"Verified V3 lock, access rules and {baseline['ridge_fits']} development fits. Report: {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    verify(parser.parse_args().output)

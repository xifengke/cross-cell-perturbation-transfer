"""Lock the V3 local holdout from historical split metadata, before scoring it."""

import csv
import hashlib
import io
import json

from split_cpu import ROOT, hash_order, write_locked_split


LOCK = ROOT / "splits" / "v3.json"
SEED = "v3-local-evaluation:20261125"
INPUTS = {
    "v2": "splits/multicell.json",
    "v1": "splits/formal.json",
    "coverage": "results/v2_data_audit/target_coverage.csv",
    "cache": "data/multicell/manifest.json",
    "diagnostic": "results/v2_source_agreement/run.json",
    "baseline": "results/v2_baselines/run.json",
    "followup": "splits/multicell_agreement_followup.json",
    "followup_run": "results/v2_agreement_followup/run.json",
}


def same_size(items, count):
    return len(items) == len(set(items)) == count


def require(condition, message):
    if not condition:
        raise ValueError(message)


def build_split():
    raw = {key: (ROOT / file).read_bytes() for key, file in INPUTS.items()}
    hashes = {key: hashlib.sha256(data).hexdigest() for key, data in raw.items()}
    records = {key: json.loads(data) for key, data in raw.items() if key != "coverage"}
    v2 = records["v2"]
    cache = records["cache"]
    diagnostic = records["diagnostic"]
    baseline = records["baseline"]
    followup = records["followup"]
    require(all(record["split_sha256"] == hashes["v2"] for record in
                (cache, diagnostic, baseline, followup)) and
            all(record["cache_sha256"] == hashes["cache"] for record in
                (diagnostic, baseline, followup)) and
            records["followup_run"]["protocol_sha256"] == hashes["followup"],
            "The historical runs and cache do not point to the same locked records")
    require(v2["input_sha256"][INPUTS["coverage"]] == hashes["coverage"] and
            v2["input_sha256"][INPUTS["v1"]] == hashes["v1"], "V2 provenance input changed")

    part = v2["partitions"]
    eligible = [row for row in csv.DictReader(io.StringIO(raw["coverage"].decode("utf-8")))
                if row["eligible_in_all_four"] == "1"]
    mapped = {row["rpe1_label"]: row["target_ensembl_id"] for row in eligible}
    require(len(eligible) == len(mapped) == len(set(mapped.values())) == 2053 and
            set(mapped.values()) == set().union(*part.values()) and
            sum(map(len, part.values())) == 2053, "Four-line eligibility or V2 partition changed")
    fit = part["source_fit"]
    require(same_size(fit, 820) and same_size(part["source_validation"], 200),
            "Unexpected V2 fitting or validation size")
    v1_support = {mapped[label] for draw in records["v1"]["draws"]
                  for label in draw["ordered_conditions"] if label in mapped}
    v1_in_fit = set(fit) & v1_support
    require(v1_in_fit == set(v2["v1_support_targets_restricted_to_source_fit"]),
            "V1 support IDs reconstructed from the coverage table disagree with V2")

    draws = v2["draws"]
    seeds = [draw["seed"] for draw in draws]
    require(seeds == list(range(10)) and v2["budgets"] == [0, 5, 10, 20] and
            all(same_size(draw["ordered_targets"], 20) for draw in draws),
            "Unexpected V2 adaptation seeds or budgets")
    old_inner = {str(seed): hash_order(fit, f"v2-inner-adapt:{seed}")[:20] for seed in seeds}
    require(old_inner == diagnostic["support_draws"] and diagnostic["pseudo_tasks"] == 12 and
            diagnostic["source_validation_conditions"] == 200 and diagnostic["budgets"] == [5, 10, 20],
            "Reconstructed V2 diagnostic draws disagree with the run record")
    v2_inner = set().union(*old_inner.values())
    overlap = v1_in_fit & v2_inner
    candidates = set(fit) - v1_in_fit - v2_inner
    require(tuple(map(len, (v1_in_fit, v2_inner, overlap, candidates))) == (189, 180, 42, 493),
            "Historical support and V3 candidate counts disagree with the plan")
    require(baseline["zero_shot_source_reference"] ==
            "Equal mean across the three source lines and their source_fit conditions",
            "V2 source-mean history changed")

    v2_adaptation = set().union(*(draw["ordered_targets"] for draw in draws))
    formal_test = part["target_test"]
    followup_test = followup["conditions"]
    require(same_size(formal_test, 400) and baseline["test_conditions_per_target"] == 400 and
            len(v2_adaptation) == 130 and same_size(followup_test, 70) and
            set(part["target_adaptation_pool"]) == v2_adaptation | set(followup_test) and
            not v2_adaptation.intersection(followup_test) and records["followup_run"]["conditions_per_target"] == 70,
            "V2 historical scoring or adaptation groups changed")
    folds = v2["outer_folds"]
    lines = [fold["target"] for fold in folds]
    require(same_size(lines, 4) and all(fold["sources"] == [line for line in lines if line != fold["target"]]
                                       for fold in folds), "Unexpected outer fold roles")

    ranked = hash_order(candidates, SEED)
    holdout = ranked[:200]
    development = sorted(set(fit) - set(holdout))
    require(len(development) == 620 and cache["genes"] == v2["expression_genes"] == 6642,
            "Unexpected V3 development size or expression axis")
    return {
        "version": 3,
        "scope": "Local V3 holdout on the same four cell lines and data release. All 200 rows were in "
                 "the V2 source_fit statistics for the source-reference mean.",
        "input_sha256": {file: hashes[key] for key, file in INPUTS.items()},
        "candidate_provenance": {
            "v2_source_fit_count": len(fit),
            "v1_support_in_v2_source_fit": sorted(v1_in_fit),
            "v2_diagnostic_support": sorted(v2_inner),
            "historical_support_overlap_count": len(overlap),
            "rank_seed": SEED,
            "ordering": "Ascending SHA-256 of UTF-8 rank_seed:target_ensembl_id, then target_ensembl_id",
            "ranked_candidates": ranked,
        },
        "partitions": {
            "source_development": development,
            "source_validation": part["source_validation"],
            "v3_local_evaluation": holdout,
            "v2_formal_test_history": formal_test,
            "v2_followup_history": followup_test,
        },
        "outer_folds": folds,
        "budgets": v2["budgets"],
        "outer_adaptation_draws": draws,
        "inner_adaptation_draws": [
            {"seed": seed, "ordered_targets": hash_order(development, f"v3-inner-adapt:{seed}")[:20]}
            for seed in seeds
        ],
        "expression_genes": cache["genes"],
        "gene_order_sha256": cache["gene_order_sha256"],
        "scoring_pairs": [{"B": b, "C": c} for b, c in zip(holdout[::2], holdout[1::2])],
        "scoring": {
            "delta_mae": "Mean over genes of absolute error in predicted perturbation delta.",
            "pair_delta_mae": "Mean over genes of abs((prediction_B - prediction_C) - (truth_B - truth_C)).",
            "strong_response_recall": "V2 top-50 absolute response gene recall per perturbation.",
            "aggregation": "Equal weights over conditions or fixed pairs, seeds and the four target lines. "
                           "Use matched condition or pair and seed resampling across methods and folds.",
        },
        "access_rules": {
            "source_development": "Three outer source lines only. Fit features and models on these 620 IDs. "
                                  "Inner calibration uses the budget prefix of a locked inner draw.",
            "source_validation": "Three outer source lines only, rotating the pseudo-target within them. "
                                 "Tune on these 200 IDs. Read pseudo-target outcomes after its predictions.",
            "controls": "Only non-targeting control expression is available in every line at every budget.",
            "outer_adaptation": "For outer calibration, read paired responses in the sources and outer target "
                                "only for one locked outer seed and budget prefix. Zero budget reads no responses.",
            "v3_local_evaluation": "After fitting and model selection, source responses for these IDs are "
                                   "prediction inputs. Read outer-target outcomes only after predictions are fixed.",
            "historical_scoring": "V2 formal and follow-up conditions are historical references only.",
        },
    }


if __name__ == "__main__":
    split = build_split()
    write_locked_split(LOCK, split)
    print(f"Locked {len(split['partitions']['v3_local_evaluation'])} conditions and "
          f"{len(split['scoring_pairs'])} scoring pairs in {LOCK}")

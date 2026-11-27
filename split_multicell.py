"""Lock V2 perturbation partitions and leave-one-cell-line-out folds."""

import csv
import hashlib
import io
import json

from split_cpu import ROOT, SPLIT as CPU_SPLIT, hash_order, write_locked_split
from split_formal import ADAPTATION_SEEDS, BUDGETS, N_TEST, SPLIT as FORMAL_SPLIT


SPLIT = ROOT / "splits" / "multicell.json"
AUDIT = ROOT / "results" / "v2_data_audit"
CELL_LINES = ("K562", "RPE1", "HepG2", "Jurkat")
PARTITION_SEED = 20261125
N_VALIDATION = 200
N_ADAPTATION_POOL = 200


def build_split():
    paths = {
        "target_coverage": AUDIT / "target_coverage.csv",
        "expression_axis": AUDIT / "gene_axis.csv",
        "v2_audit": AUDIT / "audit.json",
        "v1_pilot_audit": ROOT / "results" / "stage1" / "audit.json",
        "v1_cpu_split": CPU_SPLIT,
        "v1_formal_split": FORMAL_SPLIT,
    }
    data = {key: path.read_bytes() for key, path in paths.items()}
    audit = json.loads(data["v2_audit"])
    coverage = csv.DictReader(io.StringIO(data["target_coverage"].decode("utf-8")))
    panel = [row for row in coverage if row["eligible_in_all_four"] == "1"]
    eligible = {row["target_ensembl_id"] for row in panel}
    rpe1_ids = {row["rpe1_label"]: row["target_ensembl_id"] for row in panel}
    if len(eligible) != len(panel) or len(rpe1_ids) != len(panel) or len(panel) != audit["shared_targets"]:
        raise ValueError("V2 panel does not match the unique target IDs and RPE1 labels in the audit")
    if any(int(row[f"{line.lower()}_matched_cells"]) < 1 for row in panel for line in CELL_LINES):
        raise ValueError("A V2 target has no matched cells in one or more cell lines")

    cpu = json.loads(data["v1_cpu_split"])
    formal = json.loads(data["v1_formal_split"])
    v1_pilot = json.loads(data["v1_pilot_audit"])["pilot"]["condition"]
    v2_pilot = audit["pilot"]["target_ensembl_id"]
    if v2_pilot not in eligible:
        raise ValueError("The V2 audit pilot is outside the eligible panel")
    previously_scored = {
        "v1_formal_test": formal["rpe1_test"],
        "v1_cpu_test": cpu["rpe1_test"],
        "v1_audit_pilot": [v1_pilot],
    }
    excluded = {v2_pilot}
    prior_coverage = {}
    for role, labels in previously_scored.items():
        present = set(labels) & rpe1_ids.keys()
        excluded.update(rpe1_ids[label] for label in present)
        prior_coverage[role] = {
            "targets_in_panel": len(present),
            "labels_outside_panel": sorted(set(labels) - present),
        }

    historical_support = {rpe1_ids[label] for draw in formal["draws"]
                          for label in draw["ordered_conditions"] if label in rpe1_ids}
    fit_only = historical_support - excluded
    fresh = hash_order(eligible - excluded - fit_only, PARTITION_SEED)
    validation_end = N_TEST + N_VALIDATION
    adaptation_end = validation_end + N_ADAPTATION_POOL
    if len(fresh) <= adaptation_end or N_ADAPTATION_POOL < max(BUDGETS):
        raise ValueError("Too few eligible targets for the predefined V2 partitions")
    adaptation = sorted(fresh[validation_end:adaptation_end])

    return {
        "scope": "V2 leave one cell line out, using the other three as sources",
        "partition_seed": PARTITION_SEED,
        "ordering": "SHA-256 of UTF-8 seed:target_ensembl_id, then target_ensembl_id",
        "input_sha256": {path.relative_to(ROOT).as_posix(): hashlib.sha256(data[key]).hexdigest()
                         for key, path in paths.items()},
        "eligible_targets": len(eligible),
        "expression_genes": audit["shared_expression_genes"],
        "prior_coverage": prior_coverage,
        "v2_audit_pilot_target": v2_pilot,
        "v1_support_targets_restricted_to_source_fit": sorted(fit_only),
        "partitions": {
            "source_fit": sorted(set(fresh[adaptation_end:]) | fit_only),
            "source_validation": fresh[N_TEST:validation_end],
            "target_adaptation_pool": adaptation,
            "target_test": fresh[:N_TEST],
            "excluded_prior_evaluation": sorted(excluded),
        },
        "outer_folds": [{"target": target, "sources": [line for line in CELL_LINES if line != target]}
                        for target in CELL_LINES],
        "budgets": list(BUDGETS),
        "draws": [{"seed": seed, "ordered_targets": hash_order(adaptation, f"v2-adapt:{seed}")[:max(BUDGETS)]}
                  for seed in ADAPTATION_SEEDS],
        "access_rules": {
            "source_fit": "Fit on the three source lines using source_fit targets.",
            "source_validation": "Tune using source_validation targets in the three source lines. "
                                 "A source line can act as a pseudo-target with support from source_fit.",
            "outer_target_controls": "Non-targeting controls are available in the outer target line in every budget.",
            "target_adaptation_pool": "Each run uses the ordered prefix of one seed for its budget. "
                                      "The same target IDs apply in all outer folds. "
                                      "The corresponding source responses are available for paired adaptation.",
            "target_test": "Source responses for the test target IDs are available for prediction. "
                           "Outer target responses for these IDs are available for scoring after prediction.",
            "excluded_prior_evaluation": "Previously scored or inspected pilot targets are excluded from all V2 folds.",
        },
    }


if __name__ == "__main__":
    split = build_split()
    write_locked_split(SPLIT, split)
    print(f"Locked {len(split['outer_folds'])} outer folds with {len(split['draws'])} adaptation draws")
    for name, targets in split["partitions"].items():
        print(f"{name}: {len(targets)}")

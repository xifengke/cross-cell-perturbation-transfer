"""Freeze the formal target test, adaptation draws, and fitting rule before scoring."""

import hashlib
import json

from split_cpu import ROOT, SPLIT as CPU_SPLIT, eligible_conditions, hash_order, write_locked_split


SPLIT = ROOT / "splits" / "formal.json"
TEST_SEED = 20261123
N_TEST = 400
ADAPTATION_SEEDS = range(10)
BUDGETS = (0, 5, 10, 20)
RIDGE_STRENGTH = 0.1


def build_split(coverage_path, pilot_path):
    eligible, coverage_sha = eligible_conditions(coverage_path)
    pilot_bytes = pilot_path.read_bytes()
    pilot = set(json.loads(pilot_bytes)["rpe1_test"])
    if not pilot <= set(eligible):
        raise ValueError("The CPU test includes conditions outside the eligible universe")
    ordered = hash_order(set(eligible) - pilot, TEST_SEED)
    test = ordered[:N_TEST]
    pool = sorted(ordered[N_TEST:])
    if len(test) != N_TEST or len(pool) < max(BUDGETS):
        raise ValueError("Too few eligible conditions for the formal split")
    return {
        "scope": "Formal K562 to RPE1 condition split",
        "direction": "K562 to RPE1",
        "eligibility": "Stage 1 shared perturbations with aligned target ID and same-batch controls",
        "ordering": "SHA-256 of UTF-8 seed:condition, then condition",
        "coverage_sha256": coverage_sha,
        "cpu_split_sha256": hashlib.sha256(pilot_bytes).hexdigest(),
        "eligible_conditions": len(eligible),
        "test_seed": TEST_SEED,
        "rpe1_test": test,
        "rpe1_cpu_test_excluded": sorted(pilot),
        "adaptation_pool_and_k562_reference": pool,
        "budgets": list(BUDGETS),
        "draws": [
            {"seed": seed, "ordered_conditions": hash_order(pool, f"adapt:{seed}")[:max(BUDGETS)]}
            for seed in ADAPTATION_SEEDS
        ],
        "adaptation_selection": "Each budget is the ordered prefix for its seed",
        "ridge": {
            "strength": RIDGE_STRENGTH,
            "slope_prior": 1.0,
            "rule": "One shared slope after centering each gene across adaptation conditions. "
                    "Penalty strength times the centered source sum of squares, toward the prior.",
        },
    }


def read_formal_split(path):
    split = json.loads(path.read_text(encoding="utf-8"))
    test, pool, pilot = (split["rpe1_test"], split["adaptation_pool_and_k562_reference"],
                         split["rpe1_cpu_test_excluded"])
    groups = test + pool + pilot
    if len(test) != N_TEST or len(groups) != len(set(groups)) or len(groups) != split["eligible_conditions"]:
        raise ValueError("Formal test, adaptation, and pilot groups must be disjoint and complete")
    if tuple(split["budgets"]) != BUDGETS or split["ridge"]["strength"] != RIDGE_STRENGTH:
        raise ValueError("The formal fit specification differs from its predefined budgets or penalty")
    if split["ridge"]["slope_prior"] != 1.0:
        raise ValueError("The fixed slope prior must be one")
    if [draw["seed"] for draw in split["draws"]] != list(ADAPTATION_SEEDS):
        raise ValueError("An adaptation seed is missing or out of order")
    allowed = set(pool)
    for draw in split["draws"]:
        labels = draw["ordered_conditions"]
        if len(labels) != max(BUDGETS) or len(set(labels)) != len(labels) or not set(labels) <= allowed:
            raise ValueError(f"Invalid nested draw for adaptation seed {draw['seed']}")
    return split


if __name__ == "__main__":
    spec = build_split(ROOT / "results" / "stage1" / "condition_coverage.csv", CPU_SPLIT)
    write_locked_split(SPLIT, spec)
    print(f"Locked {len(spec['rpe1_test'])} test conditions, "
          f"{len(spec['adaptation_pool_and_k562_reference'])} adaptation candidates, "
          f"and {len(spec['draws'])} nested draws")

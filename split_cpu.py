"""Lock a CPU baseline split using only stage 1 condition metadata."""

import csv
import hashlib
import io
import json
from pathlib import Path


SEED = 20261122
N_TEST = 32
N_SOURCE_REFERENCE = 64
ROOT = Path(__file__).resolve().parent
SPLIT = ROOT / "splits" / "cpu_baseline.json"


def eligible_conditions(coverage_path):
    coverage = coverage_path.read_bytes()
    rows = list(csv.DictReader(io.StringIO(coverage.decode("utf-8"))))
    if len(rows) != len({row["condition"] for row in rows}):
        raise ValueError("The coverage file contains duplicate perturbation conditions")
    eligible = [
        row["condition"] for row in rows
        if not row["exclusion_reason"]
        and int(row["k562_matched_cells"]) > 0
        and int(row["rpe1_matched_cells"]) > 0
    ]
    return eligible, hashlib.sha256(coverage).hexdigest()


def hash_order(conditions, seed):
    def rank(condition):
        return hashlib.sha256(f"{seed}:{condition}".encode("utf-8")).digest(), condition

    return sorted(conditions, key=rank)


def build_split(coverage_path):
    eligible, coverage_sha = eligible_conditions(coverage_path)
    if len(eligible) < N_TEST + N_SOURCE_REFERENCE:
        raise ValueError("Too few eligible conditions for the CPU split")

    ordered = hash_order(eligible, SEED)
    return {
        "scope": "CPU baseline subset",
        "eligibility": "Shared perturbation with aligned target ID and same-batch controls",
        "ordering": "SHA-256 of UTF-8 seed:condition, then condition",
        "seed": SEED,
        "coverage_sha256": coverage_sha,
        "eligible_conditions": len(eligible),
        "rpe1_test": ordered[:N_TEST],
        "k562_reference": ordered[N_TEST:N_TEST + N_SOURCE_REFERENCE],
    }


def write_locked_split(path, split):
    payload = (json.dumps(split, indent=2) + "\n").encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with path.open("xb") as stream:
            stream.write(payload)
    except FileExistsError:
        if path.read_bytes() != payload:
            raise ValueError(f"The existing split differs from the computed split: {path}")


if __name__ == "__main__":
    split = build_split(ROOT / "results" / "stage1" / "condition_coverage.csv")
    write_locked_split(SPLIT, split)
    print(f"Verified {len(split['rpe1_test'])} target test and "
          f"{len(split['k562_reference'])} source reference conditions in {SPLIT}")

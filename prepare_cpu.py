"""Build the CPU fixture from the versioned full-screen H5AD files."""

import argparse
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import platform
import tempfile

import h5py
import numpy as np

from response import TARGET_SUM, aggregate_responses
from split_cpu import ROOT, SPLIT
from stage1_audit import RECORD, Screen, aligned_gene_columns, open_screen, write_csv


FIXTURE_DIR = ROOT / "fixtures" / "cpu"


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_split(path):
    split = json.loads(path.read_text(encoding="utf-8"))
    test = split["rpe1_test"]
    reference = split["k562_reference"]
    if not test or not reference or len(set(test + reference)) != len(test + reference):
        raise ValueError("Test and reference conditions must be distinct and nonempty")
    return test, reference


def build_panel(screen, conditions, genes, columns):
    delta, case_counts, by_batch, batches, ctrl, skipped_cases, skipped_ctrl = (
        aggregate_responses(screen, conditions, columns)
    )
    expected_cases = sum(screen.matched_counts[condition] for condition in conditions)
    used_batches = by_batch.sum(axis=0) > 0
    if int(case_counts.sum()) + skipped_cases != expected_cases:
        raise ValueError("Case coverage count disagrees with screen metadata")
    target_ids = []
    for condition in conditions:
        ids = screen.targets_by_condition.get(condition, set())
        if len(ids) != 1:
            raise ValueError(f"Missing or ambiguous target ID for {condition}")
        target_ids.append(next(iter(ids)))
    panel = {
        "genes": genes,
        "conditions": np.asarray(conditions),
        "target_ids": np.asarray(target_ids),
        "delta": delta,
        "case_counts": case_counts,
        "batch_counts": np.count_nonzero(by_batch, axis=1),
    }
    counts = {
        "conditions": len(conditions),
        "case_cells": int(case_counts.sum()),
        "control_cells": int(ctrl[used_batches].sum()),
        "used_gem_groups": int(used_batches.sum()),
        "zero_library_case_cells": skipped_cases,
        "zero_library_control_cells": skipped_ctrl,
    }
    rows = ((conditions[i], batches[j], by_batch[i, j], ctrl[j])
            for i, j in zip(*np.nonzero(by_batch)))
    return panel, counts, rows


def write_batch_counts(path, rows):
    write_csv(path, ("condition", "gem_group", "perturbed_cells", "control_cells"), rows)


def prepare(fixture_dir, split_path):
    test, reference = read_split(split_path)
    with ExitStack() as stack:
        k_handle, k_input = open_screen(stack, ROOT, "K562", "local")
        r_handle, r_input = open_screen(stack, ROOT, "RPE1", "local")
        k562, rpe1 = Screen(k_handle), Screen(r_handle)
        genes, k_columns, r_columns = aligned_gene_columns(k562, rpe1)
        for condition in test:
            target = k562.targets_by_condition.get(condition, set())
            if len(target) != 1 or target != rpe1.targets_by_condition.get(condition):
                raise ValueError(f"Target ID does not align for test condition {condition}")

        panels = (("K562", k562, reference + test, k_columns, k_input),
                  ("RPE1", rpe1, test, r_columns, r_input))
        fixture_dir.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=fixture_dir.parent) as temp:
            staging = Path(temp)
            metadata = {
                "zenodo_record": RECORD,
                "split_sha256": sha256_file(split_path),
                "python": platform.python_version(),
                "numpy": np.__version__,
                "h5py": h5py.__version__,
                "genes": len(genes),
                "library_size_target": TARGET_SUM,
                "normalization_universe": "shared unique Ensembl IDs",
                "transform": "per-cell total scaling, then log1p",
                "response": "cell-count-weighted within-GEM-group deltas",
                "panels": {},
            }
            for name, screen, conditions, columns, source in panels:
                print(f"Aggregating {name}: {len(conditions)} conditions", flush=True)
                panel, counts, rows = build_panel(screen, conditions, genes, columns)
                npz_path = staging / f"{name.lower()}.npz"
                np.savez_compressed(npz_path, **panel)
                write_batch_counts(staging / f"{name.lower()}_batch_counts.csv", rows)
                metadata["panels"][name] = {
                    "archive": source, "fixture_sha256": sha256_file(npz_path),
                    **counts,
                }
                print(f"{name}: {counts['case_cells']} usable cases, {counts['control_cells']} controls",
                      flush=True)
            (staging / "manifest.json").write_text(
                json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
            )
            for path in sorted(staging.iterdir(), key=lambda p: p.name == "manifest.json"):
                path.replace(fixture_dir / path.name)
    print(f"CPU fixture written to {fixture_dir}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture-dir", type=Path, default=FIXTURE_DIR)
    parser.add_argument("--split", type=Path, default=SPLIT)
    arguments = parser.parse_args()
    prepare(arguments.fixture_dir, arguments.split)

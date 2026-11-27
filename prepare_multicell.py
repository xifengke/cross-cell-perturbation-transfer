"""Build the local V2 response and non-targeting control caches."""

import argparse
from contextlib import ExitStack
import csv
import json
from pathlib import Path
import platform
import tempfile

import h5py
import numpy as np

from multicell_data import MULTICELL_DATA, gene_order_hash, panel_targets
from prepare_cpu import sha256_file, write_batch_counts
from prepare_formal import slice_panel, write_panel
from response import TARGET_SUM, aggregate_response_statistics
from split_multicell import AUDIT, CELL_LINES, ROOT, SPLIT
from stage1_audit import RECORD, Screen, open_screen


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def prepare_screen(staging, cell_line, groups, genes, axis, coverage):
    with ExitStack() as stack:
        handle, source = open_screen(stack, ROOT, cell_line, "local")
        screen = Screen(handle)
        prefix = cell_line.lower()
        columns = np.array([int(row[f"{prefix}_column"]) for row in axis])
        if not np.array_equal(genes, screen.genes[columns]):
            raise ValueError(f"H5AD gene axis differs from the audit for {cell_line}")

        targets = [target for group in groups.values() for target in group]
        labels = [coverage[target][f"{prefix}_label"] for target in targets]
        if len(set(labels)) != len(labels):
            raise ValueError(f"Ambiguous perturbation labels for {cell_line}")
        for target, label in zip(targets, labels):
            if screen.targets_by_condition.get(label) != {target}:
                raise ValueError(f"H5AD target ID differs from the audit for {cell_line} {label}")
        print(f"Aggregating {cell_line} with {len(targets)} perturbations", flush=True)
        stats = aggregate_response_statistics(screen, labels, columns, all_control_batches=True)
        expected = np.array([int(coverage[target][f"{prefix}_matched_cells"]) for target in targets])
        if np.any(stats.case_counts > expected) or int((expected - stats.case_counts).sum()) != stats.skipped_cases:
            raise ValueError(f"Perturbation coverage differs from the audit for {cell_line}")
        expected_controls = np.array([screen.controls_by_batch[batch] for batch in stats.batches])
        if (np.any(stats.control_counts == 0) or np.any(stats.control_counts > expected_controls)
                or int((expected_controls - stats.control_counts).sum()) != stats.skipped_controls):
            raise ValueError(f"Control coverage differs from the audit for {cell_line}")

    panel = {
        "genes": genes, "conditions": np.asarray(targets), "target_ids": np.asarray(targets),
        "delta": stats.delta, "case_counts": stats.case_counts,
        "batch_counts": np.count_nonzero(stats.cases_by_batch, axis=1),
    }
    panels = {}
    offset = 0
    for role, ids in groups.items():
        stop = offset + len(ids)
        key = f"{cell_line}_{role}"
        panels[key] = write_panel(staging, f"{key.lower()}.npz", slice_panel(panel, slice(offset, stop)))
        offset = stop
    batch_path = staging / f"{prefix}_batch_counts.csv"
    write_batch_counts(batch_path, (
        (targets[i], stats.batches[j], stats.cases_by_batch[i, j], stats.control_counts[j])
        for i, j in zip(*np.nonzero(stats.cases_by_batch))
    ))
    control_path = staging / f"{prefix}_controls.npz"
    np.savez_compressed(control_path, genes=genes, gem_groups=np.asarray(stats.batches),
                        control_counts=stats.control_counts, mean_log_expression=stats.control_means,
                        pooled_log_expression=np.average(stats.control_means, axis=0, weights=stats.control_counts))
    controls = {"file": control_path.name, "fixture_sha256": sha256_file(control_path),
                "control_cells": int(stats.control_counts.sum()), "gem_groups": len(stats.batches)}
    inputs = {**source, "case_cells": int(stats.case_counts.sum()),
              "zero_library_case_cells": stats.skipped_cases, "zero_library_control_cells": stats.skipped_controls,
              "batch_counts_file": batch_path.name, "batch_counts_sha256": sha256_file(batch_path)}
    return inputs, panels, controls


def prepare(data_dir, split_path):
    split = json.loads(split_path.read_bytes())
    for path in (AUDIT / "target_coverage.csv", AUDIT / "gene_axis.csv"):
        if sha256_file(path) != split["input_sha256"][path.relative_to(ROOT).as_posix()]:
            raise ValueError(f"The audit file differs from the locked split: {path}")
    groups = panel_targets(split)
    included = [target for ids in groups.values() for target in ids]
    coverage = {row["target_ensembl_id"]: row for row in read_csv(AUDIT / "target_coverage.csv")
                if row["eligible_in_all_four"] == "1"}
    if len(included) != len(set(included)) or not set(included) <= coverage.keys():
        raise ValueError("Response partitions must be disjoint and present in the eligible audit panel")
    axis = read_csv(AUDIT / "gene_axis.csv")
    genes = np.array([row["ensembl_id"] for row in axis])
    if len(genes) != split["expression_genes"] or genes.tolist() != sorted(set(genes)):
        raise ValueError("The V2 expression axis is malformed")

    data_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=data_dir.parent, prefix="multicell-stage-") as temporary:
        staging = Path(temporary)
        metadata = {
            "zenodo_record": RECORD, "split_sha256": sha256_file(split_path),
            "python": platform.python_version(), "numpy": np.__version__, "h5py": h5py.__version__,
            "genes": len(genes), "gene_order_sha256": gene_order_hash(genes),
            "library_size_target": TARGET_SUM, "normalization_universe": "locked V2 expression genes",
            "transform": "per-cell total scaling, then log1p",
            "response": "within-GEM-group perturbation minus control, weighted by perturbed cell count",
            "inputs": {}, "panels": {}, "controls": {},
        }
        for cell_line in CELL_LINES:
            inputs, panels, controls = prepare_screen(staging, cell_line, groups, genes, axis, coverage)
            metadata["inputs"][cell_line] = inputs
            metadata["panels"].update(panels)
            metadata["controls"][cell_line] = controls
        (staging / "manifest.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        data_dir.mkdir(parents=True, exist_ok=True)
        for path in sorted(staging.iterdir(), key=lambda entry: entry.name == "manifest.json"):
            path.replace(data_dir / path.name)
    print(f"V2 response caches written to {data_dir}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=MULTICELL_DATA)
    parser.add_argument("--split", type=Path, default=SPLIT)
    args = parser.parse_args()
    prepare(args.data_dir, args.split)

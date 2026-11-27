"""Aggregate formal responses and store drawn adaptation and held-out test responses separately."""

import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import platform
import tempfile

import h5py
import numpy as np

from prepare_cpu import build_panel, sha256_file, write_batch_counts
from response import TARGET_SUM
from split_formal import ROOT, SPLIT, read_formal_split
from stage1_audit import RECORD, Screen, aligned_gene_columns, open_screen


FORMAL_DATA = ROOT / "data" / "formal"


def adaptation_union(split):
    return sorted({name for draw in split["draws"] for name in draw["ordered_conditions"]})


def slice_panel(panel, selection):
    return {
        key: values if key == "genes" else values[selection]
        for key, values in panel.items()
    }


def write_panel(staging, filename, panel):
    path = staging / filename
    np.savez_compressed(path, **panel)
    return {
        "file": filename,
        "fixture_sha256": sha256_file(path),
        "conditions": len(panel["conditions"]),
        "case_cells": int(panel["case_counts"].sum()),
    }


def prepare(output, split_path):
    split = read_formal_split(split_path)
    test = split["rpe1_test"]
    reference = split["adaptation_pool_and_k562_reference"]
    adaptation = adaptation_union(split)
    output.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack, tempfile.TemporaryDirectory(dir=output.parent) as temp:
        staging = Path(temp)
        k_handle, k_input = open_screen(stack, ROOT, "K562", "local")
        r_handle, r_input = open_screen(stack, ROOT, "RPE1", "local")
        k562, rpe1 = Screen(k_handle), Screen(r_handle)
        genes, k_columns, r_columns = aligned_gene_columns(k562, rpe1)
        for condition in reference + test:
            target = k562.targets_by_condition.get(condition, set())
            if len(target) != 1 or target != rpe1.targets_by_condition.get(condition):
                raise ValueError(f"Target ID does not align for {condition}")

        print(f"Aggregating {len(reference) + len(test)} K562 conditions", flush=True)
        source, k_counts, k_rows = build_panel(k562, reference + test, genes, k_columns)
        source_info = write_panel(staging, "k562.npz", source)
        write_batch_counts(staging / "k562_batch_counts.csv", k_rows)
        del source

        print(f"Aggregating {len(adaptation)} RPE1 adaptation candidates "
              f"and {len(test)} RPE1 test conditions", flush=True)
        target, r_counts, r_rows = build_panel(rpe1, adaptation + test, genes, r_columns)
        adaptation_info = write_panel(
            staging, "rpe1_adaptation.npz", slice_panel(target, slice(len(adaptation)))
        )
        test_info = write_panel(
            staging, "rpe1_test.npz", slice_panel(target, slice(len(adaptation), None))
        )
        write_batch_counts(staging / "rpe1_batch_counts.csv", r_rows)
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
            "inputs": {"K562": {**k_input, **k_counts}, "RPE1": {**r_input, **r_counts}},
            "panels": {
                "K562": source_info, "RPE1_adaptation": adaptation_info, "RPE1_test": test_info,
            },
        }
        (staging / "manifest.json").write_text(
            json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
        )
        for path in sorted(staging.iterdir(), key=lambda p: p.name == "manifest.json"):
            path.replace(output / path.name)
    print(f"Formal response caches written to {output}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=FORMAL_DATA)
    parser.add_argument("--split", type=Path, default=SPLIT)
    args = parser.parse_args()
    prepare(args.data_dir, args.split)

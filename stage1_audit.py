"""Audit the two Replogle essential screens and export a matched-control pilot."""

import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack
import csv
import hashlib
import json
from pathlib import Path
import platform

import h5py
import numpy as np

from h5ad_range import RangeFile
from response import TARGET_SUM, log_normalize


RECORD = 13350497
SCREENS = {
    "K562": ("ReplogleWeissman2022_K562_essential.h5ad", 1546729675,
             "d8cba17576d1a8afc0f7d71b79cad0f7"),
    "RPE1": ("ReplogleWeissman2022_rpe1.h5ad", 1236886900,
             "cc7f1ec50aeb3a3e1b4a6cfa713d80fa"),
    "HepG2": ("NadigOConner2024_hepg2.h5ad", 850590740,
              "af2be47f7477cf32fa6e4bec1c6a4868"),
    "Jurkat": ("NadigOConner2024_jurkat.h5ad", 1293665804,
              "d8b05d00bfbd686d37ffdd4293bc6c8c"),
}


def h5ad_column(table, name):
    field = table[name]
    if isinstance(field, h5py.Dataset):
        return field.asstr()[:] if h5py.check_string_dtype(field.dtype) else field[:]

    categories = h5ad_column(field, "categories")
    codes = field["codes"][:]
    present = codes >= 0
    values = np.full(len(codes), "", dtype=object)
    values[present] = categories[codes[present]]
    return values


def clean(values):
    return np.array([str(value).strip() for value in values], dtype=str)


def known(values):
    return ~np.isin(np.char.lower(values), ["", "nan", "none", "<na>"])


def unique_identifiers(values):
    present = np.flatnonzero(known(values))
    identifiers, counts = np.unique(values[present], return_counts=True)
    return present[~np.isin(values[present], identifiers[counts > 1])]


def aligned_gene_columns(k562, rpe1):
    k_indices = unique_identifiers(k562.genes)
    r_indices = unique_identifiers(rpe1.genes)
    genes, k_positions, r_positions = np.intersect1d(
        k562.genes[k_indices], rpe1.genes[r_indices], assume_unique=True,
        return_indices=True,
    )
    if not len(genes):
        raise ValueError("No unique shared Ensembl gene identifiers")
    return genes, k_indices[k_positions], r_indices[r_positions]


def choose_windows(windows, minimum, limit):
    selected = []
    total = 0
    for start, count in sorted(windows, key=lambda entry: (-entry[1], entry[0]))[:limit]:
        selected.append(start)
        total += count
        if total >= minimum:
            return sorted(selected), total
    return [], 0


class Screen:
    def __init__(self, handle):
        self.obs = handle["obs"]
        self.var = handle["var"]
        self.matrix = handle["X"]
        if not isinstance(self.matrix, h5py.Dataset) or self.matrix.ndim != 2:
            raise ValueError("Expected the dense, two-dimensional X of these releases")
        self.batches = clean(h5ad_column(self.obs, "batch"))
        self.conditions = clean(h5ad_column(self.obs, "perturbation"))
        self.genes = clean(h5ad_column(self.var, "ensembl_id"))
        self.control = clean(h5ad_column(self.obs, "gene")) == "non-targeting"
        if (
            not np.array_equal(self.control, h5ad_column(self.obs, "nperts") == 0)
            or not np.array_equal(self.control, self.conditions == "control")
        ):
            raise ValueError("The gene, nperts and perturbation fields disagree about control cells")
        if self.matrix.shape != (len(self.conditions), len(self.genes)):
            raise ValueError("X is inconsistent with the obs and var lengths")
        self.valid_batch = known(self.batches)
        self.perturbed = ~self.control & known(self.conditions)
        target_ids = clean(h5ad_column(self.obs, "gene_id"))
        identified = self.perturbed & known(target_ids)
        self.missing_target_ids = int((self.perturbed & ~identified).sum())
        self.targets_by_condition = defaultdict(set)
        for condition, target_id in set(zip(self.conditions[identified], target_ids[identified])):
            self.targets_by_condition[condition].add(target_id)
        self.controls_by_batch = Counter(self.batches[self.control & self.valid_batch])
        self.matched = self.perturbed & np.isin(self.batches, list(self.controls_by_batch))
        self.condition_counts = Counter(self.conditions[self.perturbed])
        self.matched_counts = Counter(self.conditions[self.matched])
        self.batch_condition_counts = Counter(
            zip(self.batches[self.perturbed & self.valid_batch],
                self.conditions[self.perturbed & self.valid_batch])
        )

    def describe(self, source_info):
        return {
            **source_info,
            "shape": list(self.matrix.shape),
            "dtype": str(self.matrix.dtype),
            "chunks": self.matrix.chunks,
            "compression": self.matrix.compression,
            "obs_columns": list(self.obs.attrs["column-order"]),
            "var_columns": list(self.var.attrs["column-order"]),
            "control_labels": sorted(set(self.conditions[self.control])),
            "controls": int(self.control.sum()),
            "conditions": len(self.condition_counts),
            "batches": int(len(np.unique(self.batches[self.valid_batch]))),
            "batches_without_controls": sorted(
                set(self.batches[self.valid_batch]) - self.controls_by_batch.keys()
            ),
            "cells_missing_batch": int((~self.valid_batch).sum()),
            "noncontrol_cells_missing_condition": int((~self.control & ~self.perturbed).sum()),
            "perturbed_cells_missing_target_id": self.missing_target_ids,
            "conditions_without_target_id": sorted(
                self.condition_counts.keys() - self.targets_by_condition.keys()
            ),
            "perturbed_cells_without_matched_controls": int((self.perturbed & ~self.matched).sum()),
            "genes_without_unique_identifier": int(len(self.genes) - len(unique_identifiers(self.genes))),
        }

    def pilot_windows(self):
        """Find a small, contiguous example using coverage metadata only."""
        controls_by_batch = defaultdict(list)
        perturbations_by_batch = defaultdict(list)
        window_size = self.matrix.chunks[0] if self.matrix.chunks else 1024
        for start in range(0, len(self.conditions), window_size):
            stop = min(start + window_size, len(self.conditions))
            batches, conditions = self.batches[start:stop], self.conditions[start:stop]
            controls, matched = self.control[start:stop], self.matched[start:stop]
            for batch, count in Counter(batches[controls]).items():
                controls_by_batch[batch].append((start, count))
            for key, count in Counter(zip(batches[matched], conditions[matched])).items():
                perturbations_by_batch[key].append((start, count))

        control_choices = {
            batch: choose_windows(windows, minimum=10, limit=3)
            for batch, windows in controls_by_batch.items()
        }
        candidates = {}
        for (batch, condition), windows in sorted(perturbations_by_batch.items()):
            control_starts, n_control = control_choices[batch]
            perturbation_starts, n_perturbed = choose_windows(windows, minimum=3, limit=2)
            if not n_control or not n_perturbed:
                continue
            n_blocks = len(set(control_starts) | set(perturbation_starts))
            rank = (-n_blocks, n_perturbed, n_control)
            if condition not in candidates or rank > candidates[condition]["rank"]:
                candidates[condition] = {
                    "rank": rank, "batch": batch, "window_size": window_size,
                    "control_starts": control_starts, "perturbation_starts": perturbation_starts,
                    "perturbed": n_perturbed, "controls": n_control,
                }
        return candidates

    def pilot_means(self, condition, window, gene_indices):
        batch = window["batch"]
        control_starts = set(window["control_starts"])
        perturbation_starts = set(window["perturbation_starts"])
        blocks, cell_rows, cell_roles = [], [], []
        for start in sorted(control_starts | perturbation_starts):
            stop = min(start + window["window_size"], len(self.conditions))
            same_batch = self.batches[start:stop] == batch
            is_control = self.control[start:stop]
            is_perturbed = ~is_control & (self.conditions[start:stop] == condition)
            keep = same_batch & (
                (is_control & (start in control_starts))
                | (is_perturbed & (start in perturbation_starts))
            )
            blocks.append(self.matrix[start:stop][keep])
            cell_rows.extend(np.flatnonzero(keep) + start)
            cell_roles.extend(is_control[keep])
        counts = np.concatenate(blocks).astype(np.float64)
        control_rows = np.array(cell_roles, dtype=bool)
        if control_rows.sum() != window["controls"] or (~control_rows).sum() != window["perturbed"]:
            raise ValueError("The selected X rows disagree with the pilot coverage counts")
        if not np.isfinite(counts).all() or np.any(counts < 0) or np.any(counts != np.floor(counts)):
            raise ValueError("Pilot X entries must be finite, nonnegative integer counts")
        totals = h5ad_column(self.obs, "ncounts")[cell_rows]
        if not np.array_equal(counts.sum(axis=1), totals):
            raise ValueError("The pilot X row sums disagree with obs.ncounts")
        normalized, retained = log_normalize(counts[:, gene_indices])
        if not retained.all():
            raise ValueError("A selected pilot cell has no reads over the common genes")
        controls = normalized[control_rows].mean(axis=0)
        perturbed = normalized[~control_rows].mean(axis=0)
        rows = zip(cell_rows, np.where(control_rows, "control", "perturbed"))
        return controls, perturbed, list(rows)


def open_screen(stack, root, label, access):
    name, size, md5 = SCREENS[label]
    url = f"https://zenodo.org/records/{RECORD}/files/{name}?download=1"
    source = {"file": name, "bytes": size, "catalog_md5": md5, "url": url}
    if access == "range":
        cache = root / "data" / "range-cache" / str(RECORD) / name
        remote = stack.enter_context(RangeFile(url, size, cache))
        source["verification"] = "Content-Range and byte length per cached page"
        return stack.enter_context(h5py.File(remote, "r")), source

    path = root / "data" / "raw" / name
    if path.stat().st_size != size:
        raise ValueError(f"Incorrect size for {path}")
    digest = hashlib.md5()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    if digest.hexdigest() != md5:
        raise ValueError(f"Archive MD5 mismatch for {path}")
    source["verification"] = "Complete local file matched the archive MD5 and size"
    return stack.enter_context(h5py.File(path, "r")), source


def write_csv(path, columns, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(columns)
        writer.writerows(rows)


def exclusion_reason(condition, k562, rpe1, shared, aligned_targets):
    reasons = []
    for label, screen in (("K562", k562), ("RPE1", rpe1)):
        if not screen.condition_counts[condition]:
            reasons.append(f"{label}: absent")
        elif not screen.matched_counts[condition]:
            reasons.append(f"{label}: no same-batch control")
    if condition in shared and condition not in aligned_targets:
        reasons.append("No unique matching target ID")
    return " | ".join(reasons)


def run(root, output, access):
    with ExitStack() as stack:
        k_handle, k_source = open_screen(stack, root, "K562", access)
        print("Reading K562 obs and var", flush=True)
        k562 = Screen(k_handle)
        r_handle, r_source = open_screen(stack, root, "RPE1", access)
        print("Reading RPE1 obs and var", flush=True)
        rpe1 = Screen(r_handle)
        genes, k_columns, r_columns = aligned_gene_columns(k562, rpe1)
        shared = k562.condition_counts.keys() & rpe1.condition_counts.keys()
        aligned_targets = {
            name for name in shared
            if len(k562.targets_by_condition.get(name, ())) == 1
            and k562.targets_by_condition.get(name) == rpe1.targets_by_condition.get(name)
        }
        eligible = k562.matched_counts.keys() & rpe1.matched_counts.keys() & aligned_targets
        k_windows, r_windows = k562.pilot_windows(), rpe1.pilot_windows()
        pilot_candidates = k_windows.keys() & r_windows.keys() & eligible
        if not pilot_candidates:
            raise ValueError("No shared perturbation with a matched pilot in both screens")
        condition = min(pilot_candidates, key=lambda name: (
            -k_windows[name]["rank"][0] - r_windows[name]["rank"][0],
            -min(k_windows[name]["perturbed"], r_windows[name]["perturbed"]), name,
        ))
        print(f"Shared perturbations: {len(shared)}. Shared genes: {len(genes)}.", flush=True)
        windows = {"K562": k_windows[condition], "RPE1": r_windows[condition]}
        print(f"Reading matched X windows for {condition}", flush=True)
        k_control, k_perturbed, k_rows = k562.pilot_means(
            condition, windows["K562"], k_columns
        )
        r_control, r_perturbed, r_rows = rpe1.pilot_means(
            condition, windows["RPE1"], r_columns
        )
        summary = {
            "zenodo_record": RECORD,
            "python": platform.python_version(),
            "h5py": h5py.__version__,
            "numpy": np.__version__,
            "shared_perturbations": len(shared),
            "shared_perturbations_with_unique_matching_target_id": len(aligned_targets),
            "shared_perturbations_without_unique_matching_target_id": sorted(shared - aligned_targets),
            "shared_perturbations_with_same_batch_controls_in_each_screen": len(eligible),
            "shared_unique_ensembl_ids": len(genes),
            "screens": {"K562": k562.describe(k_source), "RPE1": rpe1.describe(r_source)},
            "pilot": {
                "condition": condition,
                "target_ensembl_id": next(iter(k562.targets_by_condition[condition])),
                "library_size_target": TARGET_SUM,
                "normalization_universe": "shared unique Ensembl IDs",
                "transform": "per-cell total scaling, then log1p",
                "response": "perturbed mean minus same-GEM-group non-targeting mean",
                "selection": "Per screen, select at least three perturbed and ten control cells "
                             "from the same GEM group across at most two perturbation and three "
                             "control storage row chunks. Prefer fewer total chunks, then greater "
                             "coverage. Cross-screen ties are broken by perturbation label.",
                "windows": {label: {key: value for key, value in window.items() if key != "rank"}
                            for label, window in windows.items()},
            },
        }

    output.mkdir(parents=True, exist_ok=True)
    labels = sorted(k562.condition_counts.keys() | rpe1.condition_counts.keys())
    write_csv(output / "condition_coverage.csv", (
        "condition", "k562_cells", "rpe1_cells", "k562_matched_cells",
        "rpe1_matched_cells", "exclusion_reason",
    ), (
        (name, k562.condition_counts[name], rpe1.condition_counts[name],
         k562.matched_counts[name], rpe1.matched_counts[name],
         exclusion_reason(name, k562, rpe1, shared, aligned_targets))
        for name in labels
    ))
    batch_rows = []
    for label, screen in (("K562", k562), ("RPE1", rpe1)):
        for batch in sorted(set(screen.batches[screen.valid_batch])):
            cell_counts = [count for (group, _), count in screen.batch_condition_counts.items()
                           if group == batch]
            batch_rows.append((label, batch, screen.controls_by_batch[batch],
                               sum(cell_counts), len(cell_counts)))
    write_csv(output / "batch_coverage.csv", (
        "screen", "gem_group", "control_cells", "perturbed_cells", "perturbations",
    ), batch_rows)
    write_csv(output / "pilot_cells.csv", ("screen", "obs_row_zero_based", "role"), (
        (label, row, role)
        for label, rows in (("K562", k_rows), ("RPE1", r_rows))
        for row, role in rows
    ))
    write_csv(output / "response_sample.csv", (
        "ensembl_id", "k562_control_mean", "k562_perturbed_mean", "k562_delta",
        "rpe1_control_mean", "rpe1_perturbed_mean", "rpe1_delta",
    ), zip(genes, k_control, k_perturbed, k_perturbed - k_control,
           r_control, r_perturbed, r_perturbed - r_control))
    (output / "audit.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Stage 1 results written to {output}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--access", choices=("local", "range"), default="local")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    project = Path(__file__).resolve().parent
    run(project, args.output or project / "results" / "stage1", args.access)

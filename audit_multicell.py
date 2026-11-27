"""Audit four essential-gene screens before defining V2 training or test splits."""

import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack
from itertools import combinations
import json
from pathlib import Path
import re

import numpy as np

from response import TARGET_SUM
from stage1_audit import RECORD, SCREENS, Screen, h5ad_column, open_screen, unique_identifiers, write_csv


ROOT = Path(__file__).resolve().parent
GENE_ID = re.compile(r"ENSG[0-9]{11}")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def target_map(screen):
    labels_by_id = defaultdict(list)
    for label, ids in screen.targets_by_condition.items():
        for gene_id in ids:
            labels_by_id[gene_id].append(label)
    return {
        gene_id: labels[0] for gene_id, labels in labels_by_id.items()
        if GENE_ID.fullmatch(gene_id) and len(labels) == 1
        and screen.targets_by_condition[labels[0]] == {gene_id}
    }


def audit(output, use_range):
    screens, sources = {}, {}
    pilot_rows, pilot_cells = [], []
    with ExitStack() as stack:
        for name, (filename, _, _) in SCREENS.items():
            local = ROOT / "data" / "raw" / filename
            access = "range" if use_range and not local.is_file() else "local"
            print(f"Reading {name} from {access}", flush=True)
            handle, sources[name] = open_screen(stack, ROOT, name, access)
            screen = Screen(handle)
            if not np.all(h5ad_column(screen.obs, "nperts")[~screen.control] == 1):
                raise ValueError(f"Unexpected non-single perturbations in {name}")
            screens[name] = screen
        targets = {name: target_map(screen) for name, screen in screens.items()}
        eligible = {
            name: {gene_id for gene_id, label in targets[name].items() if screen.matched_counts[label]}
            for name, screen in screens.items()
        }
        shared = set.intersection(*eligible.values())
        gene_columns = {
            name: {screen.genes[i]: i for i in unique_identifiers(screen.genes)
                   if GENE_ID.fullmatch(screen.genes[i])}
            for name, screen in screens.items()
        }
        genes = sorted(set.intersection(*(set(columns) for columns in gene_columns.values())))
        if not shared or not genes:
            raise ValueError("The four screens lack shared targets or shared expression genes")

        formal = read_json(ROOT / "splits" / "formal.json")["rpe1_test"]
        cpu = read_json(ROOT / "splits" / "cpu_baseline.json")["rpe1_test"]
        initial_pilot = read_json(ROOT / "results" / "stage1" / "audit.json")["pilot"]["condition"]
        excluded_pilot_labels = set(formal) | set(cpu) | {initial_pilot}
        windows = {name: screen.pilot_windows() for name, screen in screens.items()}
        candidates = [gene_id for gene_id in shared
                      if targets["RPE1"][gene_id] not in excluded_pilot_labels
                      and all(targets[name][gene_id] in windows[name] for name in screens)]
        if not candidates:
            raise ValueError("No eligible pilot target with matching local control windows")
        pilot = min(candidates, key=lambda gene_id: (
            -sum(windows[name][targets[name][gene_id]]["rank"][0] for name in screens), gene_id,
        ))
        print(f"Four-way overlap: {len(shared)} targets, {len(genes)} expression genes", flush=True)
        pilot_vectors = {}
        for name, screen in screens.items():
            print(f"Checking integer X and matched controls in {name} pilot", flush=True)
            label = targets[name][pilot]
            window = windows[name][label]
            columns = np.array([gene_columns[name][gene] for gene in genes])
            control, response, rows = screen.pilot_means(label, window, columns)
            pilot_vectors[name] = response - control
            pilot_rows.append((name, pilot, label, window["batch"], window["controls"],
                               window["perturbed"], len(genes), float(np.abs(response - control).mean())))
            pilot_cells.extend((name, row, role) for row, role in rows)

        descriptions = {name: screen.describe(sources[name]) for name, screen in screens.items()}

    target_rows, batch_rows = [], []
    for name, screen in screens.items():
        descriptions[name]["eligible_target_count"] = len(eligible[name])
        descriptions[name]["labels_without_unique_ensembl_target"] = sorted(
            screen.condition_counts.keys() - set(targets[name].values())
        )
        perturbed = Counter(screen.batches[screen.valid_batch & screen.perturbed])
        for batch in sorted(set(screen.controls_by_batch) | perturbed.keys()):
            batch_rows.append((name, batch, screen.controls_by_batch[batch], perturbed[batch]))
    for gene_id in sorted(set.union(*(set(mapping) for mapping in targets.values()))):
        row = [gene_id, int(gene_id in shared)]
        for name, screen in screens.items():
            label = targets[name].get(gene_id, "")
            row.extend((label, screen.condition_counts[label], screen.matched_counts[label]))
        target_rows.append(row)
    summary = {
        "zenodo_record": RECORD,
        "archive_license": "CC BY 4.0",
        "eligibility": "Unique ENSG target ID and at least one perturbation cell sharing a GEM group with a control in each included screen",
        "shared_targets": len(shared),
        "shared_expression_genes": len(genes),
        "shared_targets_also_on_expression_axis": len(shared.intersection(genes)),
        "shared_targets_with_different_labels": sum(
            len({targets[name][gene_id] for name in screens}) > 1 for gene_id in shared
        ),
        "pairwise": [{"screens": [a, b], "eligible_targets": len(eligible[a] & eligible[b]),
                      "shared_expression_genes": len(gene_columns[a].keys() & gene_columns[b].keys())}
                     for a, b in combinations(screens, 2)],
        "v1_formal_rpe1_test_targets_in_shared": len({targets["RPE1"][gene_id] for gene_id in shared} & set(formal)),
        "v1_cpu_rpe1_test_targets_in_shared": len({targets["RPE1"][gene_id] for gene_id in shared} & set(cpu)),
        "screens": descriptions,
        "pilot": {"target_ensembl_id": pilot, "library_size_target": TARGET_SUM,
                  "normalization_universe": "shared expression genes", "transform": "log1p",
                  "selection": "One metadata-selected target outside earlier RPE1 test and pilot lists, with bounded X windows in each screen",
                  "checks": "Selected X rows have nonnegative integer counts and sum to obs.ncounts, with positive library sizes on the common gene axis"},
    }
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "target_coverage.csv", ("target_ensembl_id", "eligible_in_all_four", *(
        f"{name.lower()}_{field}" for name in screens for field in ("label", "cells", "matched_cells")
    )), target_rows)
    write_csv(output / "gene_axis.csv", ("ensembl_id", *(f"{name.lower()}_column" for name in screens)),
              ((gene, *(columns[gene] for columns in gene_columns.values())) for gene in genes))
    write_csv(output / "batch_coverage.csv", ("screen", "gem_group", "controls", "perturbed"), batch_rows)
    write_csv(output / "pilot_summary.csv", (
        "screen", "target_ensembl_id", "label", "gem_group", "controls", "perturbed", "genes", "mean_abs_delta"
    ), pilot_rows)
    write_csv(output / "pilot_cells.csv", ("screen", "h5ad_row", "role"), pilot_cells)
    write_csv(output / "pilot_delta.csv", ("ensembl_id", *screens), zip(genes, *pilot_vectors.values()))
    (output / "audit.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "v2_data_audit")
    parser.add_argument("--range", action="store_true", help="Use HTTP Range for missing local archives")
    args = parser.parse_args()
    audit(args.output, args.range)

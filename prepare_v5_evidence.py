"""Cache gene-by-perturbation sampling moments from the same four local screens."""

from contextlib import ExitStack
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from multicell_data import MULTICELL_DATA, MulticellFold, gene_order_hash, panel_targets
from prepare_cpu import sha256_file
from prepare_multicell import read_csv
from response import aggregate_response_evidence
from split_multicell import AUDIT, CELL_LINES, ROOT, SPLIT
from stage1_audit import Screen, open_screen


EVIDENCE_DIR = ROOT / "data" / "v5_evidence"


def prepare():
    split = json.loads(SPLIT.read_bytes())
    groups = panel_targets(split)
    ids = [item for group in groups.values() for item in group]
    roles = ("source_fit", "source_validation", "adaptation", "target_test")
    axis_path, coverage_path = AUDIT / "gene_axis.csv", AUDIT / "target_coverage.csv"
    for path in (axis_path, coverage_path):
        if sha256_file(path) != split["input_sha256"][path.relative_to(ROOT).as_posix()]:
            raise ValueError(f"Locked data audit changed: {path}")
    genes_axis = read_csv(axis_path)
    genes = [row["ensembl_id"] for row in genes_axis]
    coverage = {row["target_ensembl_id"]: row for row in read_csv(coverage_path)}
    cache_manifest = sha256_file(MULTICELL_DATA / "manifest.json")
    manifest = {"multicell_manifest_sha256": cache_manifest, "gene_order_sha256": gene_order_hash(genes),
                "conditions": len(ids), "lines": {}}
    EVIDENCE_DIR.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=EVIDENCE_DIR) as directory:
        staging = Path(directory)
        for line in CELL_LINES:
            prefix = line.lower()
            labels = [coverage[item][f"{prefix}_label"] for item in ids]
            columns = [int(row[f"{prefix}_column"]) for row in genes_axis]
            with ExitStack() as stack:
                handle, _ = open_screen(stack, ROOT, line, "local")
                screen = Screen(handle)
                if screen.genes[columns].tolist() != genes or any(
                        screen.targets_by_condition.get(label) != {item} for item, label in zip(ids, labels)):
                    raise ValueError(f"Raw data alignment changed for {line}")
                print(f"{line}: aggregating sampling moments", flush=True)
                stats, evidence = aggregate_response_evidence(screen, labels, columns)
            fold = MulticellFold(line)
            if tuple(groups) != roles:
                raise ValueError("Unexpected response panel order")
            offset = 0
            max_delta = 0.0
            for role in roles:
                historical = fold._read_panel(line, role)
                current = slice(offset, offset + len(groups[role]))
                if not np.array_equal(stats.case_counts[current], historical["case_counts"]):
                    raise ValueError(f"Case counts differ for {line} {role}")
                max_delta = max(max_delta, float(np.max(np.abs(stats.delta[current] - historical["delta"]))))
                offset = current.stop
            if max_delta > 1e-12 or not np.isfinite(evidence.sampling_variance).all():
                raise ValueError(f"Response parity or sampling variance failed for {line}")
            path = staging / f"{prefix}.npz"
            np.savez(path, conditions=ids, variance=evidence.sampling_variance.astype(np.float32),
                     control_variance=evidence.pooled_control_variance)
            manifest["lines"][line] = {"file": path.name, "sha256": sha256_file(path),
                                      "max_historical_delta_difference": max_delta}
            print(f"{line}: matched historical responses (maximum difference {max_delta:.3g})", flush=True)
        manifest_path = staging / "manifest.json"
        manifest_path.write_bytes((json.dumps(manifest, indent=2) + "\n").encode("utf-8"))
        for path in sorted(staging.iterdir(), key=lambda item: item == manifest_path):
            path.replace(EVIDENCE_DIR / path.name)


if __name__ == "__main__":
    prepare()

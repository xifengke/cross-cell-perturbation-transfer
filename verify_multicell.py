"""Verify V2 cache coverage, selected raw-data contrasts, and fold access."""

from collections import Counter
from contextlib import ExitStack
import json
from unittest.mock import patch

import numpy as np

from evaluate_cpu import load_panel
from multicell_data import MULTICELL_DATA, SOURCE_ROLES, MulticellFold, panel_targets
from prepare_cpu import sha256_file
from prepare_multicell import read_csv
from response import TARGET_SUM
from split_multicell import AUDIT, CELL_LINES, ROOT, SPLIT
from stage1_audit import Screen, open_screen


def recompute(screen, labels, columns, batches):
    """Compute a handful of contrasts by explicitly averaging within each batch."""
    groups = ("control", *labels)
    index = {label: i for i, label in enumerate(groups)}
    batch_index = {batch: j for j, batch in enumerate(batches)}
    sums = np.zeros((len(groups), len(batches), len(columns)))
    counts = np.zeros((len(groups), len(batches)), dtype=np.int64)
    selected = np.isin(screen.conditions, groups) & np.isin(screen.batches, batches)
    height = screen.matrix.chunks[0] if screen.matrix.chunks else 1024
    for start in range(0, len(selected), height):
        stop = min(start + height, len(selected))
        rows = np.flatnonzero(selected[start:stop]) + start
        if not len(rows):
            continue
        raw = screen.matrix[start:stop][rows - start][:, columns].astype(np.float64)
        totals = raw.sum(axis=1)
        retained = totals > 0
        normalized = np.log1p(raw[retained] / totals[retained, None] * TARGET_SUM)
        pairs = list(zip(screen.conditions[rows[retained]], screen.batches[rows[retained]]))
        for label, batch in set(pairs):
            values = normalized[[pair == (label, batch) for pair in pairs]]
            i, j = index[label], batch_index[batch]
            sums[i, j] += values.sum(axis=0)
            counts[i, j] += len(values)

    control = sums[0] / counts[0, :, None]
    deltas = {}
    for i, label in enumerate(labels, start=1):
        used = counts[i] > 0
        means = sums[i, used] / counts[i, used, None]
        deltas[label] = np.average(means - control[used], axis=0, weights=counts[i, used])
    return control, counts, deltas


def verify_screen(cell_line, manifest, roles, axis, coverage):
    fold = MulticellFold(cell_line)
    control_cache = fold.controls(cell_line)
    genes = [row["ensembl_id"] for row in axis]
    assert control_cache["genes"].tolist() == genes
    batches = control_cache["gem_groups"].tolist()
    control_counts = dict(zip(batches, control_cache["control_counts"]))
    source = manifest["inputs"][cell_line]
    batch_file = MULTICELL_DATA / source["batch_counts_file"]
    assert sha256_file(batch_file) == source["batch_counts_sha256"]
    by_target = Counter()
    groups_by_target = Counter()
    target_batches = set()
    for row in read_csv(batch_file):
        target, batch = row["condition"], row["gem_group"]
        cells = int(row["perturbed_cells"])
        assert (target, batch) not in target_batches and cells > 0
        assert int(row["control_cells"]) == control_counts[batch]
        by_target[target] += cells
        groups_by_target[target] += 1
        target_batches.add((target, batch))

    prefix = cell_line.lower()
    expected, labels, case_totals = {}, [], {}
    for role, targets in roles.items():
        panel = load_panel(MULTICELL_DATA, manifest, f"{cell_line}_{role}", targets)
        assert panel["genes"].tolist() == genes and panel["target_ids"].tolist() == targets
        np.testing.assert_array_equal(panel["case_counts"], [by_target[target] for target in targets])
        np.testing.assert_array_equal(panel["batch_counts"], [groups_by_target[target] for target in targets])
        label = coverage[targets[0]][f"{prefix}_label"]
        labels.append(label)
        expected[label] = panel["delta"][0].copy()
        case_totals[label] = panel["case_counts"][0]
    exported_targets = {target for targets in roles.values() for target in targets}
    assert by_target.keys() == exported_targets
    assert sum(by_target.values()) == source["case_cells"]
    missing = [int(coverage[target][f"{prefix}_matched_cells"]) - count for target, count in by_target.items()]
    assert min(missing) >= 0 and sum(missing) == source["zero_library_case_cells"]

    columns = [int(row[f"{prefix}_column"]) for row in axis]
    with ExitStack() as stack:
        handle, _ = open_screen(stack, ROOT, cell_line, "local")
        means, counts, deltas = recompute(Screen(handle), labels, columns, batches)
    np.testing.assert_array_equal(counts[0], control_cache["control_counts"])
    np.testing.assert_allclose(means, control_cache["mean_log_expression"], rtol=0, atol=1e-12)
    np.testing.assert_allclose(np.average(means, weights=counts[0], axis=0),
                               control_cache["pooled_log_expression"], rtol=0, atol=1e-12)
    for i, label in enumerate(labels, start=1):
        assert counts[i].sum() == case_totals[label]
        np.testing.assert_allclose(deltas[label], expected[label], rtol=0, atol=1e-12)
    return {"response_rows_checked": len(by_target), "gem_groups_checked": len(batches),
            "raw_contrasts_recomputed": len(labels),
            "max_delta_error": max(float(np.max(np.abs(deltas[label] - expected[label]))) for label in labels),
            "max_control_mean_error": float(np.max(np.abs(means - control_cache["mean_log_expression"])))}


def verify_fold_access(cell_line, roles, split):
    fold = MulticellFold(cell_line)
    held_out_key = f"{cell_line}_target_test"
    prediction_shape = len(roles["target_test"]), split["expression_genes"]

    def checked_score(predictions, truth):
        assert predictions["access_probe"].shape == truth["delta"].shape
        assert truth["target_ids"].tolist() == roles["target_test"]
        return len(truth["conditions"])

    with patch("multicell_data.load_panel", wraps=load_panel) as reads:
        assert fold.adaptation(0) == ([], {}) and not reads.called
        for role in SOURCE_ROLES:
            assert set(fold.source_panels(role)) == set(fold.sources)
        for draw in split["draws"]:
            for budget in split["budgets"][1:]:
                chosen, matrices = fold.adaptation(budget, draw["seed"])
                assert chosen == draw["ordered_targets"][:budget]
                assert set(matrices) == {*fold.sources, cell_line}
                assert all(values.shape == (budget, prediction_shape[1]) for values in matrices.values())
        assert held_out_key not in {call.args[2] for call in reads.call_args_list}
        try:
            fold.score_test({"access_probe": np.zeros((0, prediction_shape[1]))}, checked_score)
        except ValueError:
            assert held_out_key not in {call.args[2] for call in reads.call_args_list}
        else:
            raise AssertionError("Incomplete predictions allowed a scoring call")
        assert fold.score_test({"access_probe": np.zeros(prediction_shape)}, checked_score) == prediction_shape[0]
        assert [call.args[2] for call in reads.call_args_list].count(held_out_key) == 1
        assert reads.call_args.args[2] == held_out_key
    return 1 + len(split["draws"]) * (len(split["budgets"]) - 1)


if __name__ == "__main__":
    manifest_path = MULTICELL_DATA / "manifest.json"
    manifest = json.loads(manifest_path.read_bytes())
    split = json.loads(SPLIT.read_bytes())
    roles = panel_targets(split)
    assert sha256_file(SPLIT) == manifest["split_sha256"]
    assert set(manifest["panels"]) == {f"{line}_{role}" for line in CELL_LINES for role in roles}
    axis = read_csv(AUDIT / "gene_axis.csv")
    coverage = {row["target_ensembl_id"]: row for row in read_csv(AUDIT / "target_coverage.csv")}
    verification = {"manifest_sha256": sha256_file(manifest_path), "screens": {},
                    "budget_access_runs_checked": {}}
    for line in CELL_LINES:
        print(f"Verifying response counts and raw contrasts for {line}", flush=True)
        verification["screens"][line] = verify_screen(line, manifest, roles, axis, coverage)
        verification["budget_access_runs_checked"][line] = verify_fold_access(line, roles, split)
    output = ROOT / "results" / "v2_cache" / "verification.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(verification, indent=2) + "\n", encoding="utf-8")
    print(f"Verified all V2 response caches. Audit at {output}", flush=True)

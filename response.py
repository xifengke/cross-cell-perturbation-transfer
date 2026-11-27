"""Aggregate per-cell expression responses using matched controls."""

from typing import NamedTuple

import numpy as np


TARGET_SUM = 10_000


class ResponseStatistics(NamedTuple):
    delta: np.ndarray
    case_counts: np.ndarray
    cases_by_batch: np.ndarray
    batches: list
    control_counts: np.ndarray
    skipped_cases: int
    skipped_controls: int
    control_means: np.ndarray


def log_normalize(raw_counts):
    counts = np.asarray(raw_counts, dtype=np.float64)
    if not np.isfinite(counts).all() or np.any(counts < 0) or np.any(counts != np.floor(counts)):
        raise ValueError("X entries must be finite, nonnegative integer counts")
    library_sizes = counts.sum(axis=1)
    retained = library_sizes > 0
    return np.log1p(counts[retained] * (TARGET_SUM / library_sizes[retained, None])), retained


def aggregate_responses(screen, conditions, gene_columns):
    """Compute each condition's cell-count-weighted mean of within-batch deltas."""
    return aggregate_response_statistics(screen, conditions, gene_columns)[:-1]


def aggregate_response_statistics(screen, conditions, gene_columns, *, all_control_batches=False):
    """Aggregate contrasts and retain the non-targeting control means."""
    batch_names = sorted(screen.controls_by_batch)
    batch_ids = {name: i for i, name in enumerate(batch_names)}
    condition_ids = {name: i for i, name in enumerate(conditions)}
    n_conditions = len(conditions)
    n_batches = len(batch_names)

    cell_batch = np.array([batch_ids.get(name, -1) for name in screen.batches])
    groups = np.full(len(screen.conditions), -1, dtype=int)
    case_cells = np.flatnonzero(screen.matched & np.isin(screen.conditions, conditions))
    groups[case_cells] = [condition_ids[name] for name in screen.conditions[case_cells]]
    involved_batches = np.unique(cell_batch[case_cells])
    control_batches = cell_batch >= 0 if all_control_batches else np.isin(cell_batch, involved_batches)
    control_cells = screen.control & control_batches
    groups[control_cells] = n_conditions + cell_batch[control_cells]

    totals = np.zeros((n_conditions + n_batches, len(gene_columns)), dtype=np.float64)
    group_counts = np.zeros(n_conditions + n_batches, dtype=np.int64)
    matched_case_counts = np.zeros((n_conditions, n_batches), dtype=np.int64)
    row_block = screen.matrix.chunks[0] if screen.matrix.chunks else 1024
    skipped_cases = skipped_controls = 0
    for start in range(0, len(groups), row_block):
        stop = min(start + row_block, len(groups))
        keep = groups[start:stop] >= 0
        if not keep.any():
            continue
        raw = screen.matrix[start:stop][keep][:, gene_columns]
        normalized, retained = log_normalize(raw)
        selected_groups = groups[start:stop][keep]
        skipped_cases += int((~retained & (selected_groups < n_conditions)).sum())
        skipped_controls += int((~retained & (selected_groups >= n_conditions)).sum())
        kept_groups = selected_groups[retained]
        if not len(kept_groups):
            continue
        order = np.argsort(kept_groups, kind="stable")
        sorted_groups = kept_groups[order]
        boundaries = np.r_[0, np.flatnonzero(np.diff(sorted_groups)) + 1]
        totals[sorted_groups[boundaries]] += np.add.reduceat(normalized[order], boundaries, axis=0)
        group_counts += np.bincount(kept_groups, minlength=len(group_counts))

        kept_batches = cell_batch[start:stop][keep][retained]
        is_case = kept_groups < n_conditions
        np.add.at(matched_case_counts, (kept_groups[is_case], kept_batches[is_case]), 1)

    counts = group_counts[:n_conditions]
    if not np.array_equal(counts, matched_case_counts.sum(axis=1)):
        raise ValueError("Condition and within-batch case counts disagree")
    if np.any(counts == 0):
        missing = [condition for condition, n in zip(conditions, counts) if n == 0]
        raise ValueError(f"No usable cases for locked conditions: {missing}")
    controls = group_counts[n_conditions:]
    if np.any((controls == 0) & (matched_case_counts.sum(axis=0) > 0)):
        raise ValueError("A case batch has no controls with positive library size")
    control_mean = totals[n_conditions:] / np.maximum(controls[:, None], 1)
    # Linear aggregation gives sum_b n_pb * (mean_pb - control_mean_b).
    delta = (totals[:n_conditions] - matched_case_counts @ control_mean) / counts[:, None]
    return ResponseStatistics(delta, counts, matched_case_counts, batch_names, controls,
                              skipped_cases, skipped_controls, control_mean)

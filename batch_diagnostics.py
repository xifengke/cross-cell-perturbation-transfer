"""Measure GEM-group control variation and construct a pooled-control sensitivity."""

import csv

import numpy as np

from response import log_normalize


def gem_control_means(screen, columns):
    batches = sorted(screen.controls_by_batch)
    batch_index = {name: i for i, name in enumerate(batches)}
    groups = np.full(len(screen.conditions), -1, dtype=int)
    ctrl = screen.control & screen.valid_batch
    groups[ctrl] = [batch_index[name] for name in screen.batches[ctrl]]
    totals = np.zeros((len(batches), len(columns)), dtype=np.float64)
    counts = np.zeros(len(batches), dtype=np.int64)
    height = screen.matrix.chunks[0] if screen.matrix.chunks else 1024
    for start in range(0, len(groups), height):
        stop = min(start + height, len(groups))
        selected = groups[start:stop] >= 0
        if not selected.any():
            continue
        raw = screen.matrix[start:stop][selected][:, columns]
        values, retained = log_normalize(raw)
        group = groups[start:stop][selected][retained]
        for index in np.unique(group):
            cells = values[group == index]
            totals[index] += cells.sum(axis=0)
            counts[index] += len(cells)
    if np.any(counts == 0):
        raise ValueError("A GEM group has no controls with positive library size")
    return batches, totals / counts[:, None], counts


def compare_to_pooled(screen, columns, conditions, case_counts, batch_file):
    batches, means, counts = gem_control_means(screen, columns)
    condition_index = {name: i for i, name in enumerate(conditions)}
    batch_index = {name: i for i, name in enumerate(batches)}
    cases = np.zeros((len(conditions), len(batches)), dtype=np.int64)
    with batch_file.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            condition = condition_index[row["condition"]]
            batch = batch_index[row["gem_group"]]
            n_case = int(row["perturbed_cells"])
            if cases[condition, batch] or n_case <= 0 or int(row["control_cells"]) != counts[batch]:
                raise ValueError("Invalid case/control count in the formal batch audit")
            cases[condition, batch] = n_case
    if not np.array_equal(cases.sum(axis=1), case_counts):
        raise ValueError("The formal condition and batch counts disagree")
    pooled = np.average(means, axis=0, weights=counts)
    # Matched Δ is mean(expression) minus the case-weighted control mean.
    # Adding this adjustment gives the response against the pooled control mean.
    adjustment = (cases / case_counts[:, None]) @ (means - pooled)
    control_rows = [
        {"gem_group": name, "control_cells": int(n),
         "mean_absolute_control_shift_from_pool": float(np.abs(mean - pooled).mean())}
        for name, n, mean in zip(batches, counts, means)
    ]
    return adjustment, cases, control_rows

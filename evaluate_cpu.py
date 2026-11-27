"""Score the three zero-shot baselines with the small, local CPU fixture."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from prepare_cpu import FIXTURE_DIR, read_split, sha256_file
from split_cpu import ROOT, SPLIT
from stage1_audit import write_csv


DIRECT = "direct_transfer"
TOP_K = 50
BOOTSTRAP_SEED = 314159
BOOTSTRAP_REPEATS = 10_000
OUTPUT_DIR = ROOT / "results" / "stage2"


def load_panel(fixture, manifest, screen, conditions):
    path = fixture / f"{screen.lower()}.npz"
    if sha256_file(path) != manifest["panels"][screen]["fixture_sha256"]:
        raise ValueError(f"Fixture checksum mismatch for {screen}")
    with np.load(path, allow_pickle=False) as bundle:
        panel = {name: bundle[name] for name in bundle.files}
    genes = panel["genes"]
    if panel["conditions"].tolist() != conditions:
        raise ValueError(f"{screen} conditions do not match the locked split")
    if genes.tolist() != sorted(set(genes)) or len(genes) < 2:
        raise ValueError(f"{screen} requires at least two sorted, unique gene IDs")
    if panel["delta"].shape != (len(conditions), len(genes)) or not np.isfinite(panel["delta"]).all():
        raise ValueError(f"{screen} response matrix has an invalid shape or nonfinite values")
    for name in ("case_counts", "batch_counts", "target_ids"):
        if panel[name].shape != (len(conditions),):
            raise ValueError(f"Invalid {screen} condition metadata for {name}")
    if np.any(panel["case_counts"] <= 0) or np.any(panel["batch_counts"] <= 0):
        raise ValueError(f"Empty condition in {screen}")
    return panel


def zero_shot_predictions(source_delta, n_reference):
    direct = source_delta[n_reference:]
    return {
        "no_change": np.zeros_like(direct),
        "source_mean": np.broadcast_to(source_delta[:n_reference].mean(axis=0), direct.shape),
        DIRECT: direct,
    }


def pearson(predicted, observed):
    pred_centered = predicted - predicted.mean()
    obs_centered = observed - observed.mean()
    denominator = np.linalg.norm(pred_centered) * np.linalg.norm(obs_centered)
    if denominator == 0:
        return None
    return float(np.dot(pred_centered, obs_centered) / denominator)


def top_response_genes(delta):
    magnitude = np.abs(delta)
    order = np.argsort(-magnitude, kind="stable")[:TOP_K]
    return set(order[magnitude[order] > 0])


def score_predictions(predictions, source, target, test, n_reference, direct_prediction=None):
    if direct_prediction is None:
        direct_prediction = predictions[DIRECT]
    rows = []
    for i, condition in enumerate(test):
        observed = target["delta"][i]
        gene_id = target["target_ids"][i]
        keep = target["genes"] != gene_id
        top_observed = top_response_genes(observed)
        direct_mae = np.abs(direct_prediction[i] - observed).mean()
        for model, values in predictions.items():
            predicted = values[i]
            absolute_error = np.abs(predicted - observed)
            mae = float(absolute_error.mean())
            top_predicted = top_response_genes(predicted)
            rows.append({
                "condition": condition,
                "model": model,
                "target_ensembl_id": gene_id,
                "k562_perturbed_cells": source["case_counts"][n_reference + i],
                "rpe1_perturbed_cells": target["case_counts"][i],
                "k562_gem_groups": source["batch_counts"][n_reference + i],
                "rpe1_gem_groups": target["batch_counts"][i],
                "delta_mae": mae,
                "mae_minus_direct": float(mae - direct_mae),
                "delta_pearson": pearson(predicted, observed),
                "top50_abs_response_recall": (
                    len(top_predicted & top_observed) / len(top_observed) if top_observed else None
                ),
                "delta_mae_target_masked": float(absolute_error[keep].mean()),
                "target_in_gene_axis": bool((~keep).any()),
            })
    return rows


def bootstrap_mean_interval(values, draws):
    lower, upper = np.quantile(values[draws].mean(axis=1), [0.025, 0.975])
    return float(lower), float(upper)


def summarize(rows, models, n_test):
    draws = np.random.default_rng(BOOTSTRAP_SEED).integers(
        0, n_test, size=(BOOTSTRAP_REPEATS, n_test)
    )
    summary = []
    for model in models:
        model_rows = [row for row in rows if row["model"] == model]
        if len(model_rows) != n_test:
            raise ValueError(f"Incorrect number of test conditions for {model}")
        mae = np.array([row["delta_mae"] for row in model_rows])
        paired = np.array([row["mae_minus_direct"] for row in model_rows])
        pearson_values = [row["delta_pearson"] for row in model_rows if row["delta_pearson"] is not None]
        recall = [row["top50_abs_response_recall"] for row in model_rows
                  if row["top50_abs_response_recall"] is not None]
        mae_low, mae_high = bootstrap_mean_interval(mae, draws)
        paired_low, paired_high = bootstrap_mean_interval(paired, draws)
        summary.append({
            "model": model,
            "test_conditions": n_test,
            "mean_delta_mae": float(mae.mean()),
            "mae_ci_low": mae_low,
            "mae_ci_high": mae_high,
            "mean_mae_minus_direct": float(paired.mean()),
            "paired_ci_low": paired_low,
            "paired_ci_high": paired_high,
            "mean_delta_pearson": float(np.mean(pearson_values)) if pearson_values else None,
            "pearson_defined_conditions": len(pearson_values),
            "mean_top50_abs_response_recall": float(np.mean(recall)) if recall else None,
            "mean_delta_mae_target_masked": float(np.mean(
                [row["delta_mae_target_masked"] for row in model_rows]
            )),
        })
    return summary


def evaluate(fixture, split_path, output):
    manifest_path = fixture / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    split_sha256 = sha256_file(split_path)
    if split_sha256 != manifest["split_sha256"]:
        raise ValueError("The split does not match the prepared fixture")
    test, reference = read_split(split_path)
    source = load_panel(fixture, manifest, "K562", reference + test)
    predictions = zero_shot_predictions(source["delta"], len(reference))

    # Scoring is the first operation that opens the RPE1 response archive.
    target = load_panel(fixture, manifest, "RPE1", test)
    if not np.array_equal(source["genes"], target["genes"]):
        raise ValueError("The two panels do not have identical gene axes")
    if not np.array_equal(source["target_ids"][len(reference):], target["target_ids"]):
        raise ValueError("Perturbed target IDs differ across the two panels")
    rows = score_predictions(predictions, source, target, test, len(reference))
    summary = summarize(rows, predictions, len(test))

    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "by_condition.csv", rows[0].keys(), (row.values() for row in rows))
    write_csv(output / "summary.csv", summary[0].keys(), (row.values() for row in summary))
    record = {
        "scope": "CPU baseline subset, K562 to RPE1",
        "split_sha256": split_sha256,
        "fixture_manifest_sha256": sha256_file(manifest_path),
        "feature_count": len(target["genes"]),
        "feature_order_sha256": hashlib.sha256(
            "\n".join(target["genes"]).encode("utf-8")
        ).hexdigest(),
        "test_conditions": len(test),
        "source_reference_conditions": len(reference),
        "target_perturbation_conditions_used_for_fit": 0,
        "baseline_definitions": {
            "no_change": "zero response",
            "source_mean": "mean of the source reference conditions, equal weight per condition",
            DIRECT: "the matching source condition response",
        },
        "paired_difference": "model MAE minus direct transfer MAE",
        "intervals": {
            "type": "95% percentile bootstrap, paired resampling by test condition",
            "seed": BOOTSTRAP_SEED, "repeats": BOOTSTRAP_REPEATS,
        },
    }
    (output / "run.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    for row in summary:
        print(f"{row['model']:16s} mean delta MAE {row['mean_delta_mae']:.8f}", flush=True)
    print(f"Wrote {len(rows)} scores and {len(summary)} summaries to {output}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture-dir", type=Path, default=FIXTURE_DIR)
    parser.add_argument("--split", type=Path, default=SPLIT)
    parser.add_argument("--output", type=Path, default=OUTPUT_DIR)
    arguments = parser.parse_args()
    evaluate(arguments.fixture_dir, arguments.split, arguments.output)

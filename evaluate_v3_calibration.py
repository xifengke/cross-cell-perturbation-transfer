"""Compare calibration flexibility on V3's source-validation pseudo-target tasks."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from evaluate_cpu import BOOTSTRAP_REPEATS, BOOTSTRAP_SEED, TOP_K
from evaluate_formal import condition_seed_bootstrap, fit_linear_calibration, intervals, write_table
from evaluate_v3_sources import SourceValidation
from prepare_cpu import sha256_file
from split_cpu import hash_order, write_locked_split
from split_formal import RIDGE_STRENGTH
from split_v3 import LOCK, ROOT, require
from v3_calibration import (
    GENE_SHRINKAGE, HIDDEN, LINEAR_L2, MLP_STEPS, PCA_SEED, RANK, RESIDUAL_GAIN_SHRINKAGE,
    fit_residual_models, gene_fit, loo_ridge_errors, residual_gain, ridge_predict,
)


PROTOCOL = ROOT / "splits" / "v3_calibration.json"
OUTPUT = ROOT / "results" / "v3_calibration"
TRAIN_PROXIES_SEED = "v3-residual-training-supports:20261125"
PAIR_BLOCK_SEED = "v3-calibration-validation-pair-blocks:20261125"
ZERO_METHODS = ("no_change", "equal_direct")
METHODS = ("equal_ridge", "target_mean", "gene_ridge", "linear_residual", "mlp_residual")
RESIDUALS = ("linear_residual", "mlp_residual")


def lock_protocol(split):
    inner_adapt = {condition for draw in split["inner_adaptation_draws"] for condition in draw["ordered_targets"]}
    train_rank = hash_order(set(split["partitions"]["source_development"]) - inner_adapt, TRAIN_PROXIES_SEED)
    source_validation = split["partitions"]["source_validation"]
    pairs = list(zip(source_validation[::2], source_validation[1::2]))
    ranking = hash_order(("|".join(pair) for pair in pairs), PAIR_BLOCK_SEED)
    block_one = set(ranking[1::2])
    return {
        "v3_split_sha256": sha256_file(LOCK), "budgets": split["budgets"],
        "methods": {"zero": list(ZERO_METHODS), "adapted": list(METHODS)},
        "gene_ridge": {"relative_penalties": list(GENE_SHRINKAGE),
                       "penalty_units": "Mean over genes of within-support source sum of squares",
                       "selection": "Within each outer fold and budget, minimize condition MAE in the opposite "
                                    "validation block over the three pseudo-targets and all ten adaptation seeds. "
                                    "In a tie take the larger penalty."},
        "training": {"support_seed": TRAIN_PROXIES_SEED,
                     "support_banks": [train_rank[:20], train_rank[20:40]], "query_ids": sorted(train_rank[40:]),
                     "fit": "Each outer fold pools the three simulated tasks from its three source lines only. "
                            "For each training query, average the two errors from shared ridge fitted separately "
                            "on two 20-shot source-development support banks. Reserve the union of the locked "
                            "validation-task adaptation draws outside this fit. Reuse one backbone for all budgets.",
                     "ridge_strength": RIDGE_STRENGTH, "input_output_rank": RANK, "pca_seed": PCA_SEED,
                     "pca": "Two separate centered randomized PCAs fitted on source training queries and their "
                            "ridge residuals. Standardize each latent coordinate by its training SD.",
                     "linear_l2_per_training_row": LINEAR_L2, "mlp_hidden": HIDDEN, "mlp_steps": MLP_STEPS,
                     "mlp": "One tanh hidden layer, full-batch Adam at 0.01, weight L2 0.0001, PCA seed plus 2.",
                     "adaptation": "Compare each frozen residual prediction with its leave-one-out shared ridge "
                                   "errors on budgeted support. Fit a single gain constrained to [0,1] on centered "
                                   "residual predictions. Center query residuals by the support mean before applying gain.",
                     "gain_shrinkage": RESIDUAL_GAIN_SHRINKAGE},
        "validation": {"pair_block_seed": PAIR_BLOCK_SEED,
                       "pairs": [{"B": b, "C": c, "block": int(f"{b}|{c}" in block_one)} for b, c in pairs],
                       "pair_metric": "Across genes, mean abs((prediction_B - prediction_C) - (truth_B - truth_C)).",
                       "recall": "Top-50 absolute response recall, with gene-axis order breaking ties as in V2."},
        "bootstrap": {"seed": BOOTSTRAP_SEED, "repeats": BOOTSTRAP_REPEATS,
                      "scope": "Share resampled condition or fixed pair indices and seed indices across methods "
                               "and tasks. Condition on the fitted models, tuned penalties and fixed cell lines."},
    }


def top_mask(rows):
    magnitude = np.abs(rows)
    n = min(TOP_K, magnitude.shape[1])
    ids = np.argpartition(-magnitude, n - 1, axis=1)[:, :n]
    cutoff = np.take_along_axis(magnitude, ids, axis=1).min(axis=1, keepdims=True)
    above = magnitude > cutoff
    tied = (magnitude == cutoff) & (cutoff > 0)
    mult = tied.sum(axis=1) > n - above.sum(axis=1)
    for i in np.flatnonzero(mult):
        keep = np.flatnonzero(tied[i])[:n - int(above[i].sum())]
        above[i, keep] = True
    return above | (tied & ~mult[:, None])


def score(prediction, truth, truth_mask):
    error = prediction - truth
    pair_mae = np.abs(error[::2] - error[1::2]).mean(axis=1)
    if prediction.strides[0] == 0:
        predicted_mask = top_mask(prediction[:1])
    else:
        predicted_mask = top_mask(prediction)
    denominator = truth_mask.sum(axis=1)
    recall = np.divide((predicted_mask & truth_mask).sum(axis=1), denominator,
                       out=np.full(len(truth), np.nan), where=denominator > 0)
    return np.stack((np.abs(error).mean(axis=1), recall), axis=-1), pair_mae


def train_backbone(outer, panels, training, indexes):
    lines = tuple(panels)
    query = [indexes[condition] for condition in training["query_ids"]]
    banks = [[indexes[condition] for condition in bank] for bank in training["support_banks"]]
    inputs, residuals = [], []
    for pseudo, target in panels.items():
        a, b = (line for line in lines if line != pseudo)
        source = (panels[a] + panels[b]) / 2
        query_source = source[query]
        fits = [fit_linear_calibration(source[bank], target[bank], RIDGE_STRENGTH) for bank in banks]
        residual = target[query] - sum(ridge_predict(fit, query_source) for fit in fits) / len(fits)
        inputs.append(query_source)
        residuals.append(residual)
    models, audit = fit_residual_models(np.concatenate(inputs), np.concatenate(residuals))
    return models, {"outer_target": outer, "training_tasks": len(lines), "query_conditions": len(query),
                    "support_banks": len(banks), **audit}


def score_batch(predictions, data, outer, pseudo, conditions):
    truth = data.responses(outer, "source_validation", pseudo, conditions)
    truth_mask = top_mask(truth)
    scores = [score(prediction, truth, truth_mask) for prediction in predictions]
    return np.stack([item[0] for item in scores], axis=-1), np.stack([item[1] for item in scores], axis=-1)


def score_task(outer, pseudo, panels, model, data, conditions, draws, budgets):
    a, b = (line for line in panels if line != pseudo)
    source = (panels[a] + panels[b]) / 2
    target = panels[pseudo]
    query = (data.responses(outer, "source_validation", a, conditions) +
             data.responses(outer, "source_validation", b, conditions)) / 2
    zeros = np.broadcast_to(np.zeros(query.shape[1]), query.shape)
    curves = {0: [score_batch((zeros, query), data, outer, pseudo, conditions)]}
    latent_query = model.latents(query)
    query_corrections = {key: latent_query[key] @ model.output.basis for key in RESIDUALS}
    audits = []
    for budget in budgets[1:]:
        curves[budget] = []
        for seed, ids in draws.items():
            positions = ids[:budget]
            x, y = source[positions], target[positions]
            shared = fit_linear_calibration(x, y, RIDGE_STRENGTH)
            base = ridge_predict(shared, query)
            predictions = [base, np.broadcast_to(shared[1], query.shape)]
            predictions.extend(ridge_predict(gene_fit(x, y, shared, weight), query) for weight in GENE_SHRINKAGE)
            loo = loo_ridge_errors(x, y)
            latent_support = model.latents(x)
            gains = {}
            for method in RESIDUALS:
                anchor, gain = residual_gain(loo, model.output, latent_support[method])
                predictions.append(base + gain * (query_corrections[method] - anchor @ model.output.basis))
                gains[f"{method}_gain"] = gain
            curves[budget].append(score_batch(predictions, data, outer, pseudo, conditions))
            audits.append({"outer_target": outer, "pseudo_target": pseudo, "budget": budget, "seed": seed,
                           "loo_conditions": len(loo), "shared_slope": shared[2],
                           "loo_ridge_mae": np.abs(loo).mean(), **gains})
    return (outer, pseudo, a, b), curves, audits


def choose_gene(raw, budget, pair_block):
    """Tune on condition MAE from the opposite block, with each pair kept together."""
    start, stop = 2, 2 + len(GENE_SHRINKAGE)
    choices, audit = [], []
    for block in range(2):
        mask = np.repeat(pair_block != block, 2)
        data = np.stack([row[0] for _, curves, _ in raw for row in curves[budget]])
        means = data[:, mask, 0, start:stop].mean(axis=(0, 1))
        choice = len(means) - 1 - means[::-1].argmin()
        choices.append(choice)
        for i, penalty in enumerate(GENE_SHRINKAGE):
            audit.append({"outer_target": raw[0][0][0], "budget": budget, "scoring_block": block,
                          "tuning_block": 1 - block, "penalty": penalty, "tuning_mean_delta_mae": means[i],
                          "chosen": i == choice})
    return np.asarray(choices), audit


def select_scores(raw, choices, block):
    """Positive-budget candidates hold target mean, ridge grid, then linear and MLP residuals."""
    condition, pair = raw
    condition_rows = np.arange(len(condition))
    pair_rows = np.arange(len(pair))
    condition_gene = condition[condition_rows, :, 2 + choices[np.repeat(block, 2)]]
    pair_gene = pair[pair_rows, 2 + choices[block]]
    return (np.concatenate((condition[..., :2], condition_gene[..., None], condition[..., -2:]), axis=-1),
            np.column_stack((pair[:, :2], pair_gene, pair[:, -2:])))


def summarize(tasks, arrays, seeds):
    rows, comparisons = [], []
    for budget, (conditions, pairs) in arrays.items():
        methods = METHODS if budget else ZERO_METHODS
        reference = methods[0]
        outcomes = {"delta_mae": conditions[..., 0, :], "pair_delta_mae": pairs,
                    "top50_abs_response_recall": conditions[..., 1, :]}
        for metric, scores in outcomes.items():
            n = scores.shape[2]
            rng = np.random.default_rng(BOOTSTRAP_SEED)
            cw = rng.multinomial(n, np.full(n, 1 / n), size=BOOTSTRAP_REPEATS) / n
            ns = scores.shape[1]
            sw = rng.multinomial(ns, np.full(ns, 1 / ns), size=BOOTSTRAP_REPEATS) / ns
            for outer in ("all", *dict.fromkeys(task[0] for task in tasks)):
                keep = np.asarray([outer in ("all", task[0]) for task in tasks])
                per_seed = np.nanmean(scores[keep], axis=0)
                check = {"outer_target": outer, "budget": budget, "metric": metric,
                         "units_per_task": n, "seeds": len(seeds) if budget else 0}
                contrasts = ([(method, reference) for method in methods] +
                             ([("mlp_residual", "linear_residual")] if budget else []))
                for method, other in contrasts:
                    left, right = (per_seed[..., methods.index(key)] for key in (method, other))
                    delta = left - right
                    if np.isfinite(delta).all():
                        lo, hi = intervals(condition_seed_bootstrap(delta, cw, sw))
                    else:
                        lo, hi = None, None
                    item = {**check, "method": method, "reference": other, "mean": np.nanmean(left),
                            "reference_mean": np.nanmean(right), "difference": np.nanmean(delta),
                            "paired_ci_low": lo, "paired_ci_high": hi}
                    (rows if other == reference else comparisons).append(item)
    return rows, comparisons


def evaluate(split, protocol, output):
    data = SourceValidation(split)
    conditions = split["partitions"]["source_validation"]
    development = split["partitions"]["source_development"]
    indexes = {condition: i for i, condition in enumerate(development)}
    draws = {draw["seed"]: [indexes[condition] for condition in draw["ordered_targets"]]
             for draw in split["inner_adaptation_draws"]}
    pair_block = np.array([pair["block"] for pair in protocol["validation"]["pairs"]])
    all_budgets = protocol["budgets"]
    arrays = {budget: ([], []) for budget in all_budgets}
    tasks, tuning, fits, training = [], [], [], []
    for fold in split["outer_folds"]:
        start = perf_counter()
        outer = fold["target"]
        panels = {line: data.responses(outer, "source_development", line, development) for line in fold["sources"]}
        models, audit = train_backbone(outer, panels, protocol["training"], indexes)
        training.append(audit)
        print(f"{outer}: PCA and residual training {perf_counter() - start:.1f}s", flush=True)
        raw = [score_task(outer, pseudo, panels, models, data, conditions, draws, all_budgets)
               for pseudo in fold["sources"]]
        choices = {}
        for budget in all_budgets[1:]:
            choices[budget], records = choose_gene(raw, budget, pair_block)
            tuning.extend(records)
        for task, curves, audit_rows in raw:
            tasks.append(task)
            fits.extend(audit_rows)
            for budget, batches in curves.items():
                chosen = [select_scores(item, choices[budget], pair_block) for item in batches] if budget else batches
                arrays[budget][0].append(np.stack([item[0] for item in chosen]))
                arrays[budget][1].append(np.stack([item[1] for item in chosen]))
        print(f"{outer}: all budgeted scores ready after {perf_counter() - start:.1f}s", flush=True)
    arrays = {budget: (np.stack(condition), np.stack(pair)) for budget, (condition, pair) in arrays.items()}
    summary, nonlinear = summarize(tasks, arrays, list(draws))
    run = {"protocol_sha256": sha256_file(PROTOCOL), "split_sha256": sha256_file(LOCK),
           "code_sha256": {name: sha256_file(ROOT / name) for name in
                           ("evaluate_v3_calibration.py", "v3_calibration.py", "v3_data.py")},
           "access_counts": [{"outer_target": outer, "scope": scope, "line": line, "reads": count}
                             for (outer, scope, line), count in sorted(data.trace.items())],
           "seeds": list(draws), "task_count": len(tasks), "genes": split["expression_genes"],
           "training_ids_sha256": {"queries": ids_hash(protocol["training"]["query_ids"]),
                                   "support_banks": [ids_hash(ids) for ids in protocol["training"]["support_banks"]]}}
    write_results(output, tasks, arrays, summary, nonlinear, training, tuning, fits, protocol, run)


def ids_hash(ids):
    return hashlib.sha256("\n".join(ids).encode("utf-8")).hexdigest()


def write_results(output, tasks, arrays, summary, nonlinear, training, tuning, fits, protocol, run):
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix="v3-calibration-") as temporary:
        staging = Path(temporary)
        for name, rows in (("summary", summary), ("nonlinearity", nonlinear), ("training", training),
                           ("tuning", tuning), ("fit_audit", fits)):
            write_table(staging / f"{name}.csv", rows)
        pairs_meta = protocol["validation"]["pairs"]
        conditions = [pair[key] for pair in pairs_meta for key in ("B", "C")]
        with (staging / "scores.csv").open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(("outer_target", "pseudo_target", "source_a", "source_b", "budget", "seed", "metric",
                             "B", "C", "block", *ZERO_METHODS, *METHODS))
            for budget, (conditions_values, pairs_values) in arrays.items():
                seeds = run["seeds"] if budget else [-1]
                for t, task in enumerate(tasks):
                    for i, seed in enumerate(seeds):
                        for m, metric in enumerate(("delta_mae", "top50_abs_response_recall")):
                            for j, values in enumerate(conditions_values[t, i, :, m]):
                                fields = ("", "", *values) if budget else (*values, "", "", "", "", "")
                                writer.writerow((*task, budget, seed, metric, conditions[j], "",
                                                 pairs_meta[j // 2]["block"], *fields))
                        for pair, values in zip(pairs_meta, pairs_values[t, i]):
                            fields = ("", "", *values) if budget else (*values, "", "", "", "", "")
                            writer.writerow((*task, budget, seed, "pair_delta_mae", pair["B"], pair["C"], pair["block"],
                                             *fields))
        run["output_sha256"] = {path.name: sha256_file(path) for path in sorted(staging.iterdir())}
        (staging / "run.json").write_bytes((json.dumps(run, indent=2, allow_nan=False) + "\n").encode("utf-8"))
        output.mkdir(parents=True, exist_ok=True)
        for path in sorted(staging.iterdir(), key=lambda entry: entry.name == "run.json"):
            path.replace(output / path.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--lock-only", action="store_true")
    args = parser.parse_args()
    split = json.loads(LOCK.read_bytes())
    protocol = lock_protocol(split)
    write_locked_split(PROTOCOL, protocol)
    if not args.lock_only:
        evaluate(split, protocol, args.output)

"""Compare source choices with a fixed ridge calibration on V3's source-validation tasks."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from diagnose_source_agreement import pairwise_response_agreement
from evaluate_cpu import BOOTSTRAP_REPEATS, BOOTSTRAP_SEED, pearson
from evaluate_formal import fit_linear_calibration, intervals, write_table
from prepare_cpu import sha256_file
from split_cpu import hash_order, write_locked_split
from split_formal import RIDGE_STRENGTH
from split_v3 import LOCK, ROOT, require
from v3_data import V3Data


PROTOCOL = ROOT / "splits" / "v3_source_selection.json"
OUTPUT = ROOT / "results" / "v3_source_selection"
BLOCK_SEED = "v3-source-selection-blocks:20261125"
STRENGTHS = (0, 1, 4, 16, 64)
SIGNALS = ("control_pearson", "adaptation_loo")
METHODS = ("equal", "source_a", "source_b", "closest_control", *SIGNALS, "combined", "oracle_fixed_single")
TISSUE = {"K562": "hematopoietic (myeloid)", "RPE1": "retinal pigment epithelium",
          "HepG2": "liver", "Jurkat": "hematopoietic (T cell)"}


def lock_protocol(split):
    conditions = split["partitions"]["source_validation"]
    ranked = hash_order(conditions, BLOCK_SEED)
    return {
        "v3_split_sha256": sha256_file(LOCK), "ridge_strength": RIDGE_STRENGTH,
        "validation_blocks": [ranked[::2], ranked[1::2]], "block_seed": BLOCK_SEED,
        "budgets": split["budgets"][1:], "methods": list(METHODS), "strength_grid": list(STRENGTHS),
        "control_pearson": "Pearson between pooled non-targeting log-expression vectors over the locked genes. "
                           "The closest source has highest Pearson, with ties broken by source order.",
        "adaptation_loo": "Negative log of mean absolute response error on each source's single-source "
                          "ridge, refitted from scratch leaving out each paired support condition.",
        "weights": "Softmax over sources. Use strength times a signal, or sum both scaled signals for combined. "
                   "Combine source responses with the same weights for support and query before fitting ridge.",
        "cross_fit": "For each outer target and budget, select each signal's strength by mean delta MAE "
                     "pooled over the three pseudo-targets and ten seeds in the opposite validation block. "
                     "Choose the smallest strength in a tie. Reuse these strengths for combined. Removing either "
                     "signal recovers the corresponding single-signal strategy; removing both recovers equal.",
        "agreement": "Pearson between the two query source responses per condition. In each pseudo-task "
                     "use the median finite agreement in the opposite block, separately by block. Values "
                     "at or above the threshold are high; undefined values have a separate group.",
        "conditional_shrinkage": "Explore agreement-dependent shrinkage only if the 20-shot control-only "
                                 "strategy has a pooled 95% paired upper bound below zero. In that case learn "
                                 "the group with greatest negative error difference on the opposite block, "
                                 "apply control weights there and equal weights everywhere else.",
        "oracle": "One retrospective best single source per pseudo-task and budget, considering all "
                  "validation conditions and seeds. Descriptive only.",
        "bootstrap": {"seed": BOOTSTRAP_SEED, "repeats": BOOTSTRAP_REPEATS,
                      "scope": "Resample shared validation condition IDs and adaptation seeds. Fixed tasks, "
                               "selected strengths and groups. Within agreement strata pool task-condition pairs."},
    }


def predict(support, truth, query):
    x, y, slope = fit_linear_calibration(support, truth, RIDGE_STRENGTH)
    return y + slope * (query - x)


def loo_mae(support, target):
    rows = np.arange(len(target))
    return float(np.mean([np.abs(predict(support[rows != i], target[rows != i], support[i]) - target[i]).mean()
                          for i in rows]))


def weight_on_first(logit_gap):
    gap = np.clip(logit_gap, -700, 700)
    return float(1 / (1 + np.exp(-gap)))


def predictor(support, target, query):
    support_gap = support[0] - support[1]
    query_gap = query[0] - query[1]

    def weighted(weight):
        return predict(support[1] + weight * support_gap, target, query[1] + weight * query_gap)

    return weighted


class SourceValidation:
    """Expose only source-line data and record every access during this experiment."""

    def __init__(self, split):
        self._data = V3Data()
        self._sources = {fold["target"]: set(fold["sources"]) for fold in split["outer_folds"]}
        self._ids = {key: set(ids) for key, ids in split["partitions"].items()}
        self.trace = Counter()

    def responses(self, outer, scope, line, ids):
        require(scope in ("source_development", "source_validation") and line in self._sources[outer]
                and set(ids) <= self._ids[scope], "Source selection requested an out-of-scope response")
        result = self._data.responses(outer, scope, line, ids)
        self.trace[(outer, scope, line)] += 1
        return result

    def controls(self, outer, line):
        require(line in self._sources[outer], "Source selection requested outer target controls")
        result = self._data.controls(outer, line)
        self.trace[(outer, "controls", line)] += 1
        return result


class Task:
    def __init__(self, outer, pseudo, sources, controls, development, validation, data, block):
        self.outer, self.pseudo, self.sources = outer, pseudo, sources
        self.data, self.validation, self.block = data, validation, block
        self.support = np.stack([development[line] for line in sources])
        self.pseudo_support = development[pseudo]
        self.query = np.stack([data.responses(outer, "source_validation", line, validation) for line in sources])
        self.similarity = [pearson(controls[line], controls[pseudo]) for line in sources]
        require(all(value is not None for value in self.similarity), "Undefined control-expression Pearson")
        self.closest = int(np.argmax(self.similarity))
        self.agreement = pairwise_response_agreement(self.query)
        finite = np.isfinite(self.agreement)
        self.thresholds = [float(np.median(self.agreement[(block != i) & finite])) for i in range(2)]
        require(np.isfinite(self.thresholds).all(), "Agreement calibration block has no finite observations")
        self.strata = np.where(finite, np.where(self.agreement >= np.asarray(self.thresholds)[block],
                                               "high", "low"), "undefined")
        self.runs = {}

    def truth(self):
        return self.data.responses(self.outer, "source_validation", self.pseudo, self.validation)

    def score_grid(self, budget, seed, indices):
        support = self.support[:, indices]
        target = self.pseudo_support[indices]
        loo = np.array([loo_mae(panel, target) for panel in support])
        gap = (self.similarity[0] - self.similarity[1],
               float(np.diff(np.log(np.maximum(loo, np.finfo(float).tiny)))[0]))
        make_prediction = predictor(support, target, self.query)
        grid_weights = np.array([[weight_on_first(scale * signal) for scale in STRENGTHS] for signal in gap])
        predictions = {float(w): make_prediction(w) for w in dict.fromkeys([0.0, 1.0, *grid_weights.ravel()])}
        truth = self.truth()
        errors = {w: np.abs(prediction - truth).mean(axis=1) for w, prediction in predictions.items()}
        if not hasattr(self, "response_similarity"):
            self.response_similarity = [float(np.nanmean(pairwise_response_agreement(np.stack((query, truth)))))
                                        for query in self.query]
        self.runs[budget, seed] = {"indices": indices, "loo": loo, "gap": gap, "weights": grid_weights,
                                   "grid": np.array([[errors[w] for w in row] for row in grid_weights]),
                                   "single": (errors[1.0], errors[0.0])}

    def finalize(self, key, choices):
        run = self.runs[key]
        grid, weights = run["grid"], run["weights"]
        condition = np.arange(len(self.validation))
        points = choices[self.block]
        control, loo = [grid[signal, points[:, signal], condition] for signal in range(2)]
        combo = np.empty(len(condition))
        idx = run["indices"]
        fitted = predictor(self.support[:, idx], self.pseudo_support[idx], self.query)
        combined_weights = []
        pending = []
        for i, (a, b) in enumerate(choices):
            mask = self.block == i
            combined_weights.append(weight_on_first(STRENGTHS[a] * run["gap"][0] + STRENGTHS[b] * run["gap"][1]))
            if a == 0 or b == 0:
                combo[mask] = (loo if a == 0 else control)[mask]
            else:
                pending.append((mask, fitted(combined_weights[-1])[mask]))
        if pending:
            truth = self.truth()
            for mask, prediction in pending:
                combo[mask] = np.abs(prediction - truth[mask]).mean(axis=1)
        singles = run["single"]
        audit = [{"outer_target": self.outer, "pseudo_target": self.pseudo, "budget": key[0], "seed": key[1],
                  "scoring_block": i, "loo_mae_a": run["loo"][0], "loo_mae_b": run["loo"][1],
                  "control_weight_a": weights[0, a], "loo_weight_a": weights[1, b],
                  "combined_weight_a": combined_weights[i]}
                 for i, (a, b) in enumerate(choices)]
        return np.stack((grid[0, 0], *singles, singles[self.closest], control, loo, combo), axis=-1), audit


def tune(tasks, budget, seeds, block):
    choices = np.empty((2, len(SIGNALS)), dtype=int)
    rows = []
    for i in range(2):
        mask = block != i
        errors = np.stack([task.runs[budget, seed]["grid"][..., mask] for task in tasks for seed in seeds])
        means = errors.mean(axis=(0, 3))
        choices[i] = means.argmin(axis=1)
        for signal, name in enumerate(SIGNALS):
            for j, strength in enumerate(STRENGTHS):
                rows.append({"outer_target": tasks[0].outer, "budget": budget, "scoring_block": i,
                             "tuning_block": 1 - i, "signal": name, "strength": strength,
                             "tuning_mean_delta_mae": means[signal, j], "chosen": j == choices[i, signal]})
    return choices, rows


def bootstrap_pair(differences, mask, condition_weights, seed_weights):
    by_seed_condition = (differences * mask[:, None, :]).sum(axis=0)
    num = np.einsum("ij,ij->i", seed_weights @ by_seed_condition, condition_weights)
    denom = condition_weights @ mask.sum(axis=0)
    return np.divide(num, denom, out=np.full(len(denom), np.nan), where=denom > 0)


def summarize(tasks, scores, budgets, seeds, methods):
    shape = len(tasks), len(tasks[0].validation)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    condition_weights = rng.multinomial(shape[1], np.full(shape[1], 1 / shape[1]), size=BOOTSTRAP_REPEATS)
    seed_weights = rng.multinomial(len(seeds), np.full(len(seeds), 1 / len(seeds)), size=BOOTSTRAP_REPEATS) / len(seeds)
    strata = np.stack([task.strata for task in tasks])
    groups = [("all", np.ones(shape, dtype=bool)), *((group, strata == group) for group in ("low", "high", "undefined"))]
    strata_methods = (*SIGNALS, "combined", "agreement_shrinkage")
    summary, by_stratum, interactions = [], [], []
    for outer in ("all", *dict.fromkeys(task.outer for task in tasks)):
        keep = np.array([outer in ("all", task.outer) for task in tasks])
        for budget in budgets:
            values = scores[budget][keep]
            for m, method in enumerate(methods):
                differences = values[..., m] - values[..., 0]
                base = {"outer_target": outer, "budget": budget, "method": method}
                effects = {}
                for tag, group in groups:
                    mask = group[keep]
                    if not mask.any() or (tag != "all" and method not in strata_methods):
                        continue
                    chosen = np.broadcast_to(mask[:, None, :], differences.shape)
                    samples = bootstrap_pair(differences, mask, condition_weights, seed_weights)
                    low, high = intervals(samples[np.isfinite(samples)])
                    diff = float(differences[chosen].mean())
                    row = {**base, "stratum": tag, "task_condition_pairs": int(mask.sum()),
                           "method_mae": float(values[..., m][chosen].mean()),
                           "equal_mae": float(values[..., 0][chosen].mean()), "minus_equal_mae": diff,
                           "paired_ci_low": low, "paired_ci_high": high}
                    (summary if tag == "all" else by_stratum).append(row)
                    effects[tag] = diff, samples
                if {"low", "high"} <= effects.keys():
                    low, high = effects["low"], effects["high"]
                    samples = low[1] - high[1]
                    start, end = intervals(samples[np.isfinite(samples)])
                    interactions.append({**base, "low_minus_high_effect": low[0] - high[0],
                                         "paired_ci_low": start, "paired_ci_high": end})
    return summary, by_stratum, interactions


def run_experiment(split, protocol, output):
    data = SourceValidation(split)
    validation = split["partitions"]["source_validation"]
    block_b = set(protocol["validation_blocks"][1])
    block = np.array([int(condition in block_b) for condition in validation])
    budgets = protocol["budgets"]
    draw_ids = {draw["seed"]: draw["ordered_targets"] for draw in split["inner_adaptation_draws"]}
    seeds = list(draw_ids)
    support_ids = sorted(set().union(*draw_ids.values()))
    positions = {condition: i for i, condition in enumerate(support_ids)}
    draws = {(budget, seed): [positions[condition] for condition in ids[:budget]]
             for seed, ids in draw_ids.items() for budget in budgets}
    tasks, tuning, weight_audit, source_compare = [], [], [], []
    scores = {budget: [] for budget in budgets}
    for fold in split["outer_folds"]:
        outer, lines = fold["target"], fold["sources"]
        controls = {line: data.controls(outer, line) for line in lines}
        support = {line: data.responses(outer, "source_development", line, support_ids) for line in lines}
        current = [Task(outer, pseudo, [line for line in lines if line != pseudo], controls, support,
                        validation, data, block) for pseudo in lines]
        for budget in budgets:
            for task in current:
                for seed in seeds:
                    task.score_grid(budget, seed, draws[budget, seed])
            choices, rows = tune(current, budget, seeds, block)
            tuning.extend(rows)
            for task in current:
                curves = []
                for seed in seeds:
                    values, audit = task.finalize((budget, seed), choices)
                    weight_audit.extend(audit)
                    curves.append(values)
                curves = np.stack(curves)
                oracle = int(curves[..., 1:3].mean(axis=(0, 1)).argmin())
                scores[budget].append(np.concatenate((curves, curves[..., 1 + oracle:2 + oracle]), axis=-1))
                for i, line in enumerate(task.sources):
                    source_compare.append({"outer_target": outer, "pseudo_target": task.pseudo, "source": line,
                                           "source_tissue": TISSUE[line], "pseudo_target_tissue": TISSUE[task.pseudo],
                                           "budget": budget, "control_pearson": task.similarity[i],
                                           "mean_raw_response_pearson": task.response_similarity[i],
                                           "single_ridge_mae": float(curves[..., 1 + i].mean()),
                                           "closest_control": i == task.closest, "oracle_fixed_single": i == oracle})
        tasks.extend(current)
        print(f"{outer} held out: scored all three pseudo-targets", flush=True)

    scores = {budget: np.stack(values) for budget, values in scores.items()}
    methods = list(METHODS)
    summary, strata, interactions = summarize(tasks, scores, budgets, seeds, methods)
    gate = next(row for row in summary if row["outer_target"] == "all" and row["budget"] == 20
                and row["method"] == "control_pearson")["paired_ci_high"] < 0
    if gate:
        methods.append("agreement_shrinkage")
        for budget in budgets:
            scores[budget] = add_shrinkage(tasks, scores[budget], budget, seeds, tuning)
        summary, strata, interactions = summarize(tasks, scores, budgets, seeds, methods)
    matches = [row for row in source_compare if row["budget"] == 20 and row["closest_control"]]
    run = {"protocol_sha256": sha256_file(PROTOCOL), "split_sha256": sha256_file(LOCK),
           "script_sha256": sha256_file(Path(__file__)),
           "access_counts": [dict(outer_target=outer, scope=scope, line=line, reads=count)
                             for (outer, scope, line), count in sorted(data.trace.items())],
           "task_count": len(tasks), "seeds": seeds, "scored_conditions_per_task": len(validation),
           "methods": methods, "adaptive_rule_ran": gate,
           "closest_control_matches_retrospective_single_at_20": sum(row["oracle_fixed_single"] for row in matches),
           "source_tissue_labels": TISSUE,
           "tissue_label_scope": "Descriptive cell-line origins only, never used to select or weight a source."}
    write_results(output, tasks, scores, methods, summary, strata, interactions, tuning, weight_audit,
                  source_compare, run, budgets, seeds)


def add_shrinkage(tasks, curves, budget, seeds, tuning):
    chosen = {(r["outer_target"], r["scoring_block"]): STRENGTHS.index(r["strength"]) for r in tuning
              if r["budget"] == budget and r["signal"] == "control_pearson" and r["chosen"]}
    results = curves[..., 0].copy()
    for t, task in enumerate(tasks):
        for i, threshold in enumerate(task.thresholds):
            k = chosen[task.outer, i]
            tuning_rows = task.block != i
            finite = np.isfinite(task.agreement)
            high = finite & (task.agreement >= threshold)
            low = finite & (task.agreement < threshold)
            effects = np.stack([task.runs[budget, s]["grid"][0, k] - task.runs[budget, s]["grid"][0, 0]
                                for s in seeds])
            groups = [low, high]
            means = [effects[:, tuning_rows & mask].mean() if (tuning_rows & mask).any() else np.inf
                     for mask in groups]
            best = int(np.argmin(means))
            if means[best] < 0:
                use = (task.block == i) & groups[best]
                results[t][:, use] = curves[t, :, :, METHODS.index("control_pearson")][:, use]
    return np.concatenate((curves, results[..., None]), axis=-1)


def write_results(output, tasks, scores, methods, summary, strata, interactions, tuning, audit,
                  source_compare, run, budgets, seeds):
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix="v3-source-selection-") as temporary:
        staging = Path(temporary)
        for name, rows in (("summary", summary), ("strata", strata), ("interactions", interactions),
                           ("tuning", tuning), ("weights", audit), ("source_comparisons", source_compare)):
            write_table(staging / f"{name}.csv", rows)
        with (staging / "by_condition.csv").open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(("outer_target", "pseudo_target", "source_a_line", "source_b_line", "budget", "seed",
                             "condition", "scoring_block", "source_agreement", "agreement_threshold", "stratum",
                             *methods))
            for t, task in enumerate(tasks):
                for budget in budgets:
                    for s, seed in enumerate(seeds):
                        writer.writerows((task.outer, task.pseudo, *task.sources, budget, seed, condition,
                                          task.block[c], task.agreement[c], task.thresholds[task.block[c]],
                                          task.strata[c], *scores[budget][t, s, c])
                                         for c, condition in enumerate(task.validation))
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
        run_experiment(split, protocol, args.output)

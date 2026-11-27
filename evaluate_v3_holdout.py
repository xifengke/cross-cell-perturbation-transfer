"""Lock source-selected candidates, then evaluate the four-cell V3 local holdout."""

import argparse
from collections import Counter
import csv
from functools import partial
import hashlib
from itertools import combinations
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from diagnose_source_agreement import pairwise_response_agreement
from evaluate_cpu import BOOTSTRAP_REPEATS, BOOTSTRAP_SEED, pearson
from evaluate_formal import condition_seed_bootstrap, fit_linear_calibration, intervals, write_table
from evaluate_v3_calibration import ids_hash, score, top_mask, train_backbone
from evaluate_v3_sources import bootstrap_pair
from prepare_cpu import sha256_file
from split_cpu import write_locked_split
from split_formal import RIDGE_STRENGTH
from split_v3 import LOCK, ROOT, require
from v3_calibration import loo_ridge_errors, residual_gain, ridge_predict
from v3_data import V3Data, read_response_rows


PROTOCOL = ROOT / "splits" / "v3_holdout.json"
OUTPUT = ROOT / "results" / "v3_holdout"
PRIMARY = ("equal_ridge", "pearson_ridge", "equal_mlp", "pearson_mlp", "target_mean")
ZERO = ("no_change", "equal_direct")
CHECKS = ("two_source_ridge", "two_source_mlp", "single_1", "single_2", "single_3", "closest_single")
METRICS = ("delta_mae", "top50_abs_response_recall", "pair_delta_mae")
EVIDENCE = ("splits/v3_source_selection.json", "splits/v3_calibration.json",
            "results/v3_source_selection/summary.csv", "results/v3_source_selection/tuning.csv",
            "results/v3_source_selection/verification.json", "results/v3_calibration/summary.csv",
            "results/v3_calibration/verification.json")
CODE = ("evaluate_v3_holdout.py", "v3_calibration.py", "evaluate_v3_calibration.py", "v3_data.py")


def read_rows(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def agreement(responses):
    correlations = [pairwise_response_agreement(responses[[i, j]]) for i, j in combinations(range(len(responses)), 2)]
    return np.mean(correlations, axis=0)


def validation_choices(split):
    sources = read_rows(ROOT / EVIDENCE[2])
    calibration = read_rows(ROOT / EVIDENCE[5])
    source_rows = [row for row in sources if row["outer_target"] == "all" and row["budget"] == "20" and
                   row["method"] in ("control_pearson", "adaptation_loo", "combined", "agreement_shrinkage") and
                   float(row["paired_ci_high"]) < 0]
    calibration_rows = [row for row in calibration if row["outer_target"] == "all" and row["budget"] == "20" and
                        row["method"] in ("gene_ridge", "linear_residual", "mlp_residual")]
    by_metric = {(r["method"], r["metric"]): r for r in calibration_rows}
    candidates = [method for method in ("gene_ridge", "linear_residual", "mlp_residual")
                  if all(float(by_metric[method, metric]["paired_ci_high"]) < 0 for metric in (METRICS[0], METRICS[2]))]
    calibration_choice = min(candidates, key=lambda m: tuple(float(by_metric[m, metric]["mean"])
                                                             for metric in (METRICS[0], METRICS[2])))
    source_choice = min(source_rows, key=lambda r: float(r["method_mae"]))["method"]
    require((calibration_choice, source_choice) == ("mlp_residual", "control_pearson"), "Development candidates changed")
    tuning = read_rows(ROOT / EVIDENCE[3])
    strengths = {}
    for fold in split["outer_folds"]:
        outer = fold["target"]
        strengths[outer] = {}
        for budget in split["budgets"][1:]:
            means = {}
            for row in tuning:
                if (row["outer_target"], int(row["budget"]), row["signal"]) == (outer, budget, source_choice):
                    means.setdefault(int(row["strength"]), []).append(float(row["tuning_mean_delta_mae"]))
            require(set(means) == {0, 1, 4, 16, 64} and all(len(values) == 2 for values in means.values()),
                    "Incomplete source-validation strength grid")
            strengths[outer][str(budget)] = min(means, key=lambda value: (np.mean(means[value]), value))
    return calibration_choice, source_choice, strengths


def lock_protocol(split):
    calibration, weighting, strengths = validation_choices(split)
    data = V3Data()
    ids = split["partitions"]["source_validation"]
    thresholds = {}
    for fold in split["outer_folds"]:
        outer = fold["target"]
        responses = np.stack([data.responses(outer, "source_validation", line, ids) for line in fold["sources"]])
        values = agreement(responses)
        thresholds[outer] = float(np.median(values[np.isfinite(values)]))
    return {
        "scope": "V3 local holdout on the same four cell lines and data release. All 200 IDs contributed "
                 "to V2 source-fit mean statistics. V2 formal and follow-up scores are historical references.",
        "split_sha256": sha256_file(LOCK),
        "evidence_sha256": {file: sha256_file(ROOT / file) for file in EVIDENCE},
        "code_sha256": {file: sha256_file(ROOT / file) for file in CODE},
        "calibration_candidate": calibration, "weighting_candidate": weighting,
        "selection": "Use 20-shot source-validation paired intervals to screen candidates. Rank eligible "
                     "calibrators by condition MAE then pair MAE. Rank eligible weights by condition MAE. "
                     "Refit control weight strength per fold and budget by averaging the two equal-size tuning "
                     "blocks, with ties favoring the smaller strength.",
        "pearson_strength": strengths, "agreement_threshold": thresholds,
        "agreement": "Mean of all three source-response Pearsons. Each fold uses its median on the locked "
                     "200 source-validation IDs. High includes the threshold; missing Pearson is undefined.",
        "prediction": "The frozen MLP is trained on two-source simulations with the step-3 procedure. "
                      "Use three sources in each primary method. In the joint arm apply the same weights to "
                      "support and query, and reuse the equal-trained frozen MLP with the same single gain rule.",
        "methods": {"0": list(ZERO), "5": list(PRIMARY), "10": list(PRIMARY), "20": list(PRIMARY + CHECKS)},
        "two_source_sensitivity": "At 20 shots, score each of the three equally weighted source pairs separately. "
                                  "Average their scores. Shared ridge for those same pairs is its reference.",
        "single_sources": "Slots 1 to 3 follow the locked source order. Closest is maximum control Pearson, "
                          "with ties following that order. A retrospective best fixed single is descriptive.",
        "factorial": "The four arms were enabled by development evidence. Evaluate each factor against "
                     "equal shared ridge. Report joint-minus-single and the factorial interaction. "
                     "Claim joint confirmation only if both standalone factors pass their primary criteria.",
        "bootstrap": {"seed": BOOTSTRAP_SEED, "repeats": BOOTSTRAP_REPEATS,
                      "scope": "Fixed four targets. Resample matching perturbation IDs or fixed pairs and "
                               "adaptation seeds across all methods and targets. Agreement strata pool "
                               "target-condition combinations using the same shared draws."},
        "failure_cases": "At 20 shots average seedwise candidate-minus-reference loss, retain three worst "
                         "positive changes per target per primary metric and candidate. Tie-break by ID.",
    }


def check_lock(protocol):
    require(protocol["split_sha256"] == sha256_file(LOCK), "V3 split hash changed")
    for key in ("evidence_sha256", "code_sha256"):
        require(all(sha256_file(ROOT / file) == expected for file, expected in protocol[key].items()),
                f"V3 holdout {key} changed")


def prediction_hash(values):
    return hashlib.sha256(np.ascontiguousarray(values, dtype="<f8")).hexdigest()


class Holdout:
    """Make all four folds' predictions immutable by digest before exposing outcomes."""

    def __init__(self, split):
        self.data = V3Data()
        self.ids = split["partitions"]["v3_local_evaluation"]
        self.sources = {fold["target"]: fold["sources"] for fold in split["outer_folds"]}
        self.genes = split["expression_genes"]
        self.trace = Counter()
        self.seals = {}
        self.scored = set()

    def inputs(self, outer, scope, line, ids, **run):
        require(not self.scored and outer not in self.seals, "Fit inputs are closed after prediction sealing")
        value = self.data.responses(outer, scope, line, ids, **run)
        self.trace[outer, scope, line] += 1
        return value

    def controls(self, outer, line):
        require(not self.scored and outer not in self.seals, "Control inputs are closed after prediction sealing")
        self.trace[outer, "controls", line] += 1
        return self.data.controls(outer, line)

    def _read_evaluation(self, outer, line, scope):
        path, index = self.data._panel_index(line, "source_fit")
        value = read_response_rows(path, [index[condition] for condition in self.ids], (len(index), self.genes))
        self.trace[outer, scope, line] += 1
        return value

    def queries(self, outer):
        require(not self.scored and outer not in self.seals, "Queries are closed after prediction sealing")
        return np.stack([self._read_evaluation(outer, line, "evaluation_source") for line in self.sources[outer]])

    def seal(self, outer, predictions):
        require(outer not in self.seals and predictions and not self.scored, "Invalid prediction seal")
        digests = {}
        for key, recipes in predictions.items():
            require(recipes, "Empty prediction batch")
            hashes = []
            for recipe in recipes:
                forecast = recipe()
                require(forecast.shape == (len(self.ids), self.genes) and np.isfinite(forecast).all(),
                        "Invalid holdout predictions")
                hashes.append(prediction_hash(forecast))
            digests[key] = hashes
        self.seals[outer] = digests

    def truth(self, outer):
        require(self.seals.keys() == self.sources.keys() and outer not in self.scored,
                "Target outcomes require sealed predictions from all four folds and one score pass per fold")
        self.scored.add(outer)
        return self._read_evaluation(outer, outer, "evaluation_target")


def softmax(scores, strength):
    centered = strength * (scores - scores.max())
    values = np.exp(centered)
    return values / values.sum()


def mixture(weights, panels):
    return np.einsum("s,scg->cg", weights, panels)


def residual_recipe(base, query, correction, anchor, gain):
    return ridge_predict(base, query) + gain * (correction - anchor)


def prepare_fold(fold, split, protocol, data):
    outer, sources = fold["target"], fold["sources"]
    development = split["partitions"]["source_development"]
    panels = {line: data.inputs(outer, "source_development", line, development) for line in sources}
    training = json.loads((ROOT / "splits/v3_calibration.json").read_bytes())["training"]
    model, _ = train_backbone(outer, panels, training, {condition: i for i, condition in enumerate(development)})
    del panels
    control = data.controls(outer, outer)
    similarity = np.array([pearson(data.controls(outer, line), control) for line in sources], dtype=float)
    require(np.isfinite(similarity).all(), "Undefined control-expression similarity")
    closest = int(np.argmax(similarity))
    equal = np.full(len(sources), 1 / len(sources))
    pairs = [np.eye(3)[[i, j]].mean(axis=0) for i, j in combinations(range(3), 2)]
    strengths = protocol["pearson_strength"][outer]
    unique = {budget: softmax(similarity, value) for budget, value in strengths.items()}
    fits, audits = prepare_fits(split, data, outer, sources, model, equal, pairs, unique, closest)
    query = data.queries(outer)
    agreement_values = agreement(query)
    threshold = protocol["agreement_threshold"][outer]
    group = np.where(np.isfinite(agreement_values), np.where(agreement_values >= threshold, "high", "low"), "undefined")
    query_equal = mixture(equal, query)
    zeros = np.broadcast_to(0.0, query_equal.shape)
    recipes = {(0, -1, "no_change"): [partial(np.asarray, zeros)],
               (0, -1, "equal_direct"): [partial(np.asarray, query_equal)]}
    query_pearson = {budget: mixture(weights, query) for budget, weights in unique.items()}
    query_pairs = [mixture(w, query) for w in pairs]
    forecast_inputs = {"equal": query_equal, **{f"pearson_{b}": q for b, q in query_pearson.items()},
                       **{f"pair_{i}": q for i, q in enumerate(query_pairs)}}
    corrections = {key: model.latents(q)["mlp_residual"] @ model.output.basis for key, q in forecast_inputs.items()}
    forecast_inputs.update({f"single_{i + 1}": q for i, q in enumerate(query)})
    for key, plans in fits.items():
        result = []
        for input_name, fit, adapt in plans:
            if input_name is None:
                result.append(partial(np.broadcast_to, fit, query_equal.shape))
            elif adapt is None:
                result.append(partial(ridge_predict, fit, forecast_inputs[input_name]))
            else:
                anchor, gain = adapt
                result.append(partial(residual_recipe, fit, forecast_inputs[input_name],
                                      corrections[input_name], anchor, gain))
        recipes[key] = result
    data.seal(outer, recipes)
    print(f"{outer}: predictions sealed", flush=True)
    return recipes, agreement_values, group, similarity, closest, audits


def prepare_fits(split, data, outer, sources, model, equal, pairs, strengths, closest):
    plans, audits = {}, []
    for budget in split["budgets"][1:]:
        weights = strengths[str(budget)]
        for draw in split["outer_adaptation_draws"]:
            seed = draw["seed"]
            chosen = draw["ordered_targets"][:budget]
            x = np.stack([data.inputs(outer, "outer_adaptation", line, chosen, budget=budget, seed=seed)
                          for line in sources])
            y = data.inputs(outer, "outer_adaptation", outer, chosen, budget=budget, seed=seed)

            def add(name, input_name, xs, residual=None):
                fit = fit_linear_calibration(xs, y, RIDGE_STRENGTH)
                plans.setdefault((budget, seed, name), []).append((input_name, fit, None))
                if residual:
                    latent = model.latents(xs)["mlp_residual"]
                    anchor, gain = residual_gain(loo_ridge_errors(xs, y), model.output, latent)
                    projected = anchor @ model.output.basis
                    plans.setdefault((budget, seed, residual), []).append((input_name, fit, (projected, gain)))
                    return gain
                return None

            gain_equal = add("equal_ridge", "equal", mixture(equal, x), "equal_mlp")
            gain_weight = add("pearson_ridge", f"pearson_{budget}", mixture(weights, x), "pearson_mlp")
            plans[budget, seed, "target_mean"] = [(None, y.mean(axis=0), None)]
            if budget == 20:
                for i, panel in enumerate(x):
                    name = f"single_{i + 1}"
                    add(name, name, panel)
                plans[budget, seed, "closest_single"] = plans[budget, seed, f"single_{closest + 1}"]
                for i, w in enumerate(pairs):
                    add("two_source_ridge", f"pair_{i}", mixture(w, x), "two_source_mlp")
            audits.append({"target": outer, "budget": budget, "seed": seed, "support_sha256": ids_hash(chosen),
                           "target_observations": len(y), "equal_mlp_gain": gain_equal, "pearson_mlp_gain": gain_weight,
                           **{f"weight_{i + 1}": value for i, value in enumerate(weights)}})
    return plans, audits


def score_fold(outer, prepared, data):
    recipes = prepared[0]
    truth = data.truth(outer)
    truth_mask = top_mask(truth)
    tables = {}
    for key, plans in recipes.items():
        values = []
        for plan, digest in zip(plans, data.seals[outer][key]):
            prediction = plan()
            require(prediction_hash(prediction) == digest, "Prediction changed after target outcomes were opened")
            values.append(score(prediction, truth, truth_mask))
        tables[key] = tuple(np.stack([value[i] for value in values]).mean(axis=0) for i in range(2))
    print(f"{outer}: scored sealed predictions", flush=True)
    return tables, np.abs(truth).mean(axis=1)


def pack_scores(scored, protocol, seeds):
    arrays = {}
    for label, methods in protocol["methods"].items():
        budget = int(label)
        group = seeds if budget else [-1]
        for position, metric in enumerate(METRICS):
            def values(result, seed, method):
                conditions, pairs = result[budget, seed, method]
                return pairs if position == 2 else conditions[:, position]

            arrays[budget, metric] = {
                name: np.array([[values(result, seed, name) for seed in group] for result in scored])
                for name in methods}
    return arrays


def bootstrap(n, seeds):
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    conditions = rng.multinomial(n, np.full(n, 1 / n), size=BOOTSTRAP_REPEATS)
    support = rng.multinomial(seeds, np.full(seeds, 1 / seeds), size=BOOTSTRAP_REPEATS) / seeds
    return conditions, support


def paired_stats(lhs, rhs, weights):
    differences = (lhs - rhs).mean(axis=0)
    cw, sw = weights
    lo, hi = intervals(condition_seed_bootstrap(differences, cw / lhs.shape[2], sw))
    return {"value": float(lhs.mean()), "reference_value": float(rhs.mean()), "difference": float(differences.mean()),
            "paired_ci_low": lo, "paired_ci_high": hi}


def summarize(arrays, targets):
    rows = []
    for (budget, metric), values in arrays.items():
        baseline = "equal_ridge" if budget else "no_change"
        shape = values[baseline].shape
        weights = bootstrap(shape[2], shape[1])
        for outer in ("all", *targets):
            keep = [i for i, target in enumerate(targets) if outer in ("all", target)]
            compare = [(method, baseline) for method in values if method != "two_source_mlp"]
            if budget:
                compare += [("pearson_mlp", "equal_mlp"), ("pearson_mlp", "pearson_ridge")]
            if budget == 20:
                compare += [("two_source_mlp", "two_source_ridge")]
            base = {"target": outer, "budget": budget, "metric": metric, "units_per_target": shape[2]}
            for lhs, rhs in compare:
                rows.append({**base, "method": lhs, "reference": rhs,
                             **paired_stats(values[lhs][keep], values[rhs][keep], weights)})
            if budget:
                # On a loss scale this is (joint - MLP) - (Pearson - equal).
                left = values["pearson_mlp"][keep] - values["equal_mlp"][keep]
                right = values["pearson_ridge"][keep] - values["equal_ridge"][keep]
                rows.append({**base, "method": "factorial_interaction", "reference": "additivity",
                             **paired_stats(left, right, weights)})
    return rows


def stratify(arrays, targets, groups, agreements):
    rows, interactions = [], []
    for budget in (5, 10, 20):
        vals = arrays[budget, "delta_mae"]
        base, choice = vals["equal_ridge"], vals["pearson_ridge"]
        cw, sw = bootstrap(base.shape[2], base.shape[1])
        for outer in ("all", *targets):
            keep = [i for i, target in enumerate(targets) if outer in ("all", target)]
            errors = choice[keep] - base[keep]
            paired = {}
            for group in ("low", "high", "undefined"):
                mask = groups[keep] == group
                if not mask.any():
                    continue
                selections = np.broadcast_to(mask[:, None, :], errors.shape)
                estimates = bootstrap_pair(errors, mask, cw, sw)
                lo, hi = intervals(estimates[np.isfinite(estimates)])
                delta = float(errors[selections].mean())
                paired[group] = delta, estimates
                rho = agreements[keep][mask]
                rows.append({"target": outer, "budget": budget, "group": group, "target_condition_count": int(mask.sum()),
                             "mean_source_agreement": float(rho.mean()) if group != "undefined" else None,
                             "equal_ridge": float(base[keep][selections].mean()),
                             "pearson_ridge": float(choice[keep][selections].mean()),
                             "difference": delta, "paired_ci_low": lo, "paired_ci_high": hi})
            if {"low", "high"} <= paired.keys():
                low, high = paired["low"], paired["high"]
                draws = low[1] - high[1]
                lo, hi = intervals(draws[np.isfinite(draws)])
                interactions.append({"target": outer, "budget": budget, "low_minus_high_difference": low[0] - high[0],
                                     "paired_ci_low": lo, "paired_ci_high": hi})
    return rows, interactions


def descriptive_cases(arrays, targets, pairs, groups, agreements, scales, prepared, split):
    failures, singles = [], []
    for t, outer in enumerate(targets):
        for metric in ("delta_mae", "pair_delta_mae"):
            values = arrays[20, metric]
            units = pairs if metric == "pair_delta_mae" else [{"B": pair[side], "C": ""}
                                                               for pair in pairs for side in ("B", "C")]
            ref = values["equal_ridge"][t].mean(axis=0)
            for method in ("equal_mlp", "pearson_ridge", "pearson_mlp"):
                result = values[method][t].mean(axis=0)
                delta = result - ref
                indexes = sorted(np.flatnonzero(delta > 0), key=lambda i: (-delta[i], units[i]["B"], units[i]["C"]))[:3]
                for rank, i in enumerate(indexes, 1):
                    indices = [i] if metric == "delta_mae" else [2 * i, 2 * i + 1]
                    failures.append({"target": outer, "metric": metric, "method": method, "rank": rank, **units[i],
                                     "candidate_mae": result[i], "reference_mae": ref[i], "increase": delta[i],
                                     "agreement_B": agreements[t, indices[0]], "group_B": groups[t, indices[0]],
                                     "agreement_C": agreements[t, indices[1]] if len(indices) == 2 else None,
                                     "group_C": groups[t, indices[1]] if len(indices) == 2 else None,
                                     "mean_abs_target_response": float(scales[t, indices].mean())})
        vals = arrays[20, "delta_mae"]
        scores = [vals[f"single_{i + 1}"][t].mean() for i in range(3)]
        for i, line in enumerate(split["outer_folds"][t]["sources"]):
            singles.append({"target": outer, "source": line, "source_slot": i + 1,
                            "control_pearson": prepared[t][3][i], "closest": i == prepared[t][4],
                            "retrospective_best": i == int(np.argmin(scores)), "delta_mae": scores[i],
                            "minus_equal": scores[i] - vals["equal_ridge"][t].mean()})
    return failures, singles


def evaluate(split, protocol, directory):
    check_lock(protocol)
    data = Holdout(split)
    targets = list(data.sources)
    prepared = [prepare_fold(fold, split, protocol, data) for fold in split["outer_folds"]]
    seeds = [draw["seed"] for draw in split["outer_adaptation_draws"]]
    for target in targets:
        expected = {(int(b), s, name) for b, names in protocol["methods"].items()
                    for s in seeds if b != "0" for name in names}
        expected.update((0, -1, name) for name in ZERO)
        require(data.seals[target].keys() == expected, "Incomplete prediction seal")
    sealed = [{"target": target, "budget": b, "seed": seed, "method": name, "component": i, "sha256": digest}
              for target in targets for (b, seed, name), hashes in sorted(data.seals[target].items())
              for i, digest in enumerate(hashes, 1)]
    groups = np.stack([item[2] for item in prepared])
    agreements = np.stack([item[1] for item in prepared])
    fit_audit = [row for item in prepared for row in item[-1]]
    directory.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=directory.parent, prefix="v3-holdout-") as temporary:
        staging = Path(temporary)
        write_table(staging / "prediction_seals.csv", sealed)
        outputs = [score_fold(target, item, data) for target, item in zip(targets, prepared)]
        arrays = pack_scores([item[0] for item in outputs], protocol, seeds)
        scales = np.stack([item[1] for item in outputs])
        summary = summarize(arrays, targets)
        strata, contrasts = stratify(arrays, targets, groups, agreements)
        failures, singles = descriptive_cases(arrays, targets, split["scoring_pairs"], groups, agreements,
                                               scales, prepared, split)
        for name, rows in (("summary", summary), ("strata", strata), ("agreement_contrasts", contrasts),
                           ("failure_cases", failures), ("single_sources", singles), ("fit_audit", fit_audit)):
            write_table(staging / f"{name}.csv", rows)
        write_scores(staging, arrays, split, targets, seeds, groups, agreements, scales)
        run = {"protocol_sha256": sha256_file(PROTOCOL), "folds": targets, "seeds": seeds,
               "prediction_seals_written_before_target_outcomes": True,
               "trace": [{"target": target, "scope": scope, "line": line, "reads": count}
                         for (target, scope, line), count in data.trace.items()],
               "output_sha256": {path.name: sha256_file(path) for path in sorted(staging.iterdir())}}
        (staging / "run.json").write_bytes((json.dumps(run, indent=2, allow_nan=False) + "\n").encode("utf-8"))
        directory.mkdir(parents=True, exist_ok=True)
        for path in sorted(staging.iterdir(), key=lambda entry: entry.name == "run.json"):
            path.replace(directory / path.name)


def write_scores(directory, arrays, split, targets, seeds, groups, agreements, scales):
    pairs = split["scoring_pairs"]
    ids = split["partitions"]["v3_local_evaluation"]
    columns = (*ZERO, *PRIMARY, *CHECKS)
    with (directory / "scores.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("target", "budget", "seed", "metric", "B", "C", "agreement", "group", "abs_target_response",
                         *columns))
        for (budget, metric), values in arrays.items():
            is_pair = metric == "pair_delta_mae"
            units = [(p["B"], p["C"]) for p in pairs] if is_pair else [(key, "") for key in ids]
            for t, target in enumerate(targets):
                for s, seed in enumerate(seeds if budget else [-1]):
                    writer.writerows((target, budget, seed, metric, b, c, "" if is_pair else agreements[t, j],
                                      "" if is_pair else groups[t, j], "" if is_pair else scales[t, j],
                                      *(values[name][t, s, j] if name in values else "" for name in columns))
                                     for j, (b, c) in enumerate(units))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("lock", "evaluate"))
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    split = json.loads(LOCK.read_bytes())
    if args.action == "lock":
        write_locked_split(PROTOCOL, lock_protocol(split))
        print(f"Locked candidates and thresholds: {PROTOCOL}")
    else:
        protocol = json.loads(PROTOCOL.read_bytes())
        evaluate(split, protocol, args.output)

"""Evaluate whether source cell counts improve cross-line transfer of measured effects."""

import argparse
from functools import partial
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from evaluate_cpu import pearson
from evaluate_formal import fit_linear_calibration, write_table
from evaluate_v3_calibration import score, top_mask
from evaluate_v3_holdout import (
    METRICS, Holdout, bootstrap, paired_stats, prediction_hash, softmax,
)
from prepare_cpu import sha256_file
from split_cpu import write_locked_split
from split_formal import RIDGE_STRENGTH
from split_multicell import SPLIT as V2_SPLIT
from split_v3 import LOCK as V3_SPLIT, ROOT
from v3_calibration import ridge_predict
from v3_data import read_response_rows


V3_PROTOCOL = ROOT / "splits" / "v3_holdout.json"
PROTOCOL = ROOT / "splits" / "v4_transfer.json"
OUTPUT = ROOT / "results" / "v4_transfer"
PANELS = ("v2_formal", "v3_local")
MIXES = ("equal", "pearson", "count_weighted")
SCALE_GRID = tuple(i / 20 for i in range(21))
BUDGET = 20
COMPARISONS = {
    0: (
        ("no_change", "no_change"),
        ("equal_direct", "no_change"),
        ("pearson_direct", "equal_direct"),
        ("count_weighted_direct", "pearson_direct"),
        ("equal_scaled", "no_change"),
        ("pearson_scaled", "equal_scaled"),
        ("count_weighted_scaled", "pearson_scaled"),
        ("count_weighted_scaled", "no_change"),
    ),
    BUDGET: (
        ("target_mean", "equal_ridge"),
        ("equal_ridge", "equal_ridge"),
        ("pearson_ridge", "equal_ridge"),
        ("count_weighted_ridge", "pearson_ridge"),
        ("count_weighted_ridge", "equal_ridge"),
    ),
}


class TransferHoldout(Holdout):
    """Use the existing fit and score guards for either historical evaluation panel."""

    def __init__(self, split, v2, panel):
        super().__init__(split)
        self.role = "source_fit"
        if panel == "v2_formal":
            self.role = "target_test"
            self.ids = v2["partitions"]["target_test"]
        else:
            self.ids = [pair[side] for pair in split["scoring_pairs"] for side in ("B", "C")]
            if set(self.ids) != set(split["partitions"]["v3_local_evaluation"]):
                raise ValueError("V3 pairs must cover the V3 holdout")
        if len(self.ids) % 2 or len(set(self.ids)) != len(self.ids):
            raise ValueError("Expected distinct evaluation IDs grouped into complete pairs")
        self._counts = {}

    def _read_evaluation(self, outer, line, scope):
        path, index = self.data._panel_index(line, self.role)
        value = read_response_rows(path, [index[item] for item in self.ids],
                                   (len(index), self.genes))
        self.trace[outer, scope, line] += 1
        return value

    def counts(self, outer, line, role, ids):
        if self.scored or outer in self.seals or line not in self.sources[outer]:
            raise ValueError("Evidence counts must come from an open fold's sources")
        path, index = self.data._panel_index(line, role)
        if path not in self._counts:
            with np.load(path, allow_pickle=False) as bundle:
                counts = bundle["case_counts"]
            if counts.shape != (len(index),) or counts.dtype.kind not in "iu" or (counts <= 0).any():
                raise ValueError(f"Invalid source counts in {path.name}")
            self._counts[path] = counts
        return self._counts[path][[index[item] for item in ids]]


def mix_responses(responses, counts, context_weights):
    # Limit the influence of coverage alone. A cell count is a proxy, not a variance estimate.
    relative = counts / np.median(counts, axis=0)
    quality = np.clip(np.sqrt(relative), 0.5, 2.0)
    weights = context_weights[:, None] * quality
    weights /= weights.sum(axis=0)
    return {
        "equal": responses.mean(axis=0),
        "pearson": np.einsum("s,scg->cg", context_weights, responses),
        "count_weighted": np.einsum("sc,scg->cg", weights, responses),
    }


def context_weights(controls, sources, target, strength):
    similarities = np.array([pearson(controls[line], controls[target]) for line in sources],
                            dtype=float)
    if not np.isfinite(similarities).all():
        raise ValueError("Undefined control-expression similarity")
    return softmax(similarities, strength)


def fit_scales(data, outer, split, strength):
    sources = data.sources[outer]
    ids = split["partitions"]["source_validation"]
    controls = {line: data.controls(outer, line) for line in sources}
    panels = {line: data.inputs(outer, "source_validation", line, ids) for line in sources}
    counts = {line: data.counts(outer, line, "source_validation", ids) for line in sources}
    losses = np.zeros((len(MIXES), len(SCALE_GRID)))
    for pseudo_target in sources:
        others = [line for line in sources if line != pseudo_target]
        mixes = mix_responses(np.stack([panels[line] for line in others]),
                              np.stack([counts[line] for line in others]),
                              context_weights(controls, others, pseudo_target, strength))
        for i, name in enumerate(MIXES):
            for j, scale in enumerate(SCALE_GRID):
                losses[i, j] += np.abs(scale * mixes[name] - panels[pseudo_target]).mean()
    losses /= len(sources)
    best = losses.argmin(axis=1)
    return {
        name: {"scale": SCALE_GRID[index], "source_validation_mae": float(losses[i, index])}
        for i, (name, index) in enumerate(zip(MIXES, best))
    }


def make_protocol(split, v2):
    first, second = (set(v2["partitions"]["target_test"]),
                     set(split["partitions"]["v3_local_evaluation"]))
    fit_ids = set(split["partitions"]["source_validation"])
    for draw in split["outer_adaptation_draws"]:
        fit_ids.update(draw["ordered_targets"][:BUDGET])
    if first & second or (first | second) & fit_ids:
        raise ValueError("V4 evaluation panels overlap another panel or fitting inputs")
    if sha256_file(V3_SPLIT) != json.loads(V3_PROTOCOL.read_bytes())["split_sha256"]:
        raise ValueError("V3 context weights were locked against a different split")
    strengths = json.loads(V3_PROTOCOL.read_bytes())["pearson_strength"]
    data = TransferHoldout(split, v2, "v3_local")
    return {
        "scope": "Retrospective evaluation on two historical panels from the same four lines",
        "input_sha256": {str(path.relative_to(ROOT).as_posix()): sha256_file(path)
                         for path in (V2_SPLIT, V3_SPLIT, V3_PROTOCOL, Path(__file__).resolve())},
        "panels": {"v2_formal": {"conditions": len(first), "pairs": "adjacent V2 locked IDs"},
                   "v3_local": {"conditions": len(second), "pairs": "V3 locked B-C pairs"}},
        "budget": BUDGET,
        "scale_grid": SCALE_GRID,
        "count_factor": "clip(sqrt(source_case_count / within-condition source median), 0.5, 2)",
        "scales": {outer: fit_scales(data, outer, split, strengths[outer][str(BUDGET)])
                   for outer in data.sources},
        "context_strength": {outer: strengths[outer][str(BUDGET)] for outer in data.sources},
    }


def predict_fold(data, outer, split, protocol):
    sources = data.sources[outer]
    controls = {line: data.controls(outer, line) for line in (*sources, outer)}
    weights = context_weights(controls, sources, outer, protocol["context_strength"][outer])
    counts = np.stack([data.counts(outer, line, data.role, data.ids) for line in sources])
    query = mix_responses(data.queries(outer), counts, weights)
    shape = query["equal"].shape
    recipes = {(0, -1, "no_change"): [partial(np.broadcast_to, 0.0, shape)]}
    for method, features in query.items():
        scale = protocol["scales"][outer][method]["scale"]
        recipes[0, -1, f"{method}_direct"] = [partial(np.asarray, features)]
        recipes[0, -1, f"{method}_scaled"] = [partial(np.multiply, scale, features)]
    for draw in split["outer_adaptation_draws"]:
        seed = draw["seed"]
        ids = draw["ordered_targets"][:BUDGET]
        args = (outer, "outer_adaptation")
        support = np.stack([data.inputs(*args, line, ids, budget=BUDGET, seed=seed)
                            for line in sources])
        support_counts = np.stack([data.counts(outer, line, "adaptation", ids) for line in sources])
        truth = data.inputs(*args, outer, ids, budget=BUDGET, seed=seed)
        recipes[BUDGET, seed, "target_mean"] = [partial(np.broadcast_to, truth.mean(axis=0), shape)]
        for method, features in mix_responses(support, support_counts, weights).items():
            fit = fit_linear_calibration(features, truth, RIDGE_STRENGTH)
            recipes[BUDGET, seed, f"{method}_ridge"] = [partial(ridge_predict, fit, query[method])]
    data.seal(outer, recipes)
    return recipes


def assess_panel(panel, split, v2, protocol):
    data = TransferHoldout(split, v2, panel)
    recipes = {outer: predict_fold(data, outer, split, protocol) for outer in data.sources}
    seeds = [draw["seed"] for draw in split["outer_adaptation_draws"]]
    scores, seals, summary, values = [], [], [], {}
    for outer, fold in recipes.items():
        truth = data.truth(outer)
        truth_mask = top_mask(truth)
        for (budget, seed, method), (predict,) in fold.items():
            prediction = predict()
            digest = prediction_hash(prediction)
            if data.seals[outer][budget, seed, method] != [digest]:
                raise ValueError("Prediction changed between seal and score")
            row = {"panel": panel, "target": outer, "budget": budget, "seed": seed, "method": method}
            seals.append({**row, "sha256": digest})
            conditions, pairs = score(prediction, truth, truth_mask)
            if not np.isfinite(conditions).all() or not np.isfinite(pairs).all():
                raise ValueError("Undefined V4 score on a locked evaluation panel")
            values[outer, budget, seed, method] = (conditions[:, 0], conditions[:, 1], pairs)
            scores.extend({**row, "condition": condition, "delta_mae": mae, "top50_abs_response_recall": recall}
                          for condition, (mae, recall) in zip(data.ids, conditions))
    for budget, comparisons in COMPARISONS.items():
        draws = seeds if budget else [-1]
        condition_weights = bootstrap(len(data.ids), len(draws))
        pair_weights = bootstrap(len(data.ids) // 2, len(draws))
        for method, reference in comparisons:
            for target in ("all", *data.sources):
                folds = tuple(data.sources) if target == "all" else (target,)
                for i, metric in enumerate(METRICS):
                    left, right = [np.array([[values[outer, budget, seed, name][i]
                                              for seed in draws] for outer in folds])
                                   for name in (method, reference)]
                    summary.append({"panel": panel, "target": target, "budget": budget, "metric": metric,
                                    "units_per_target": left.shape[2], "method": method, "reference": reference,
                                    **paired_stats(left, right, pair_weights if i == 2 else condition_weights)})
    pair_scores = [
        {"panel": panel, "target": outer, "budget": budget, "seed": seed, "method": method,
         "condition_b": b, "condition_c": c, "pair_delta_mae": error}
        for (outer, budget, seed, method), (_, _, pairs) in values.items()
        for b, c, error in zip(data.ids[::2], data.ids[1::2], pairs)
    ]
    target_reads = sum(count for (_, scope, _), count in data.trace.items() if scope == "evaluation_target")
    if target_reads != len(data.sources):
        raise ValueError("Each target must be opened exactly once for scoring")
    print(f"{panel}: {len(seals)} forecasts sealed, {target_reads} target outcome reads", flush=True)
    return {"scores.csv": scores, "pair_scores.csv": pair_scores, "prediction_seals.csv": seals,
            "summary.csv": summary}


def evaluate(output, split, v2, protocol):
    panels = [assess_panel(panel, split, v2, protocol) for panel in PANELS]
    output.mkdir(parents=True, exist_ok=True)
    for filename in panels[0]:
        write_table(output / filename, [row for panel in panels for row in panel[filename]])
    return tuple(panels[0])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("lock", "evaluate", "verify"))
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    split, v2 = (json.loads(path.read_bytes()) for path in (V3_SPLIT, V2_SPLIT))
    protocol = make_protocol(split, v2)
    if args.action == "lock":
        write_locked_split(PROTOCOL, protocol)
        print(f"Locked source-only scales in {PROTOCOL.name}")
        return
    if json.loads(json.dumps(protocol)) != json.loads(PROTOCOL.read_bytes()):
        raise ValueError("The V4 protocol no longer matches its inputs or source-only fits")
    if args.action == "evaluate":
        evaluate(args.output, split, v2, protocol)
        return
    with TemporaryDirectory(prefix="v4_replay_") as replay:
        path = Path(replay)
        hashes = {filename: sha256_file(path / filename)
                  for filename in evaluate(path, split, v2, protocol)}
    if any(sha256_file(args.output / name) != digest for name, digest in hashes.items()):
        raise ValueError("Stored results differ from a complete V4 replay")
    record = {"status": "verified", "protocol_sha256": sha256_file(PROTOCOL), "output_sha256": hashes}
    (args.output / "verification.json").write_bytes((json.dumps(record, indent=2) + "\n").encode("utf-8"))
    print("Verified complete replay of both V4 panels")


if __name__ == "__main__":
    main()

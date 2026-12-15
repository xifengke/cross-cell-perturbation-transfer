"""Source-only development and paired evaluation of CellularAI-inspired transfer."""

import argparse
import csv
from functools import partial
from gzip import GzipFile
from io import TextIOWrapper
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from evaluate_formal import fit_linear_calibration, write_table
from evaluate_v3_calibration import score, top_mask
from evaluate_v3_holdout import METRICS, bootstrap, paired_stats, prediction_hash
from evaluate_v4_transfer import (
    BUDGET, PANELS, PROTOCOL as V4_PROTOCOL, ROOT, SCALE_GRID, V2_SPLIT, V3_SPLIT,
    TransferHoldout, context_weights, mix_responses,
)
from multicell_data import MULTICELL_DATA, gene_order_hash
from prepare_cpu import sha256_file
from prepare_multicell import read_csv
from prepare_v5_evidence import EVIDENCE_DIR
from split_cpu import write_locked_split
from split_formal import RIDGE_STRENGTH
from split_multicell import AUDIT
from v3_calibration import ridge_predict
from v5_model import STAGES, SummaryTransfer


PROTOCOL = ROOT / "splits" / "v5_transfer.json"
OUTPUT = ROOT / "results" / "v5_transfer"
ARCHIVE = ROOT / "results" / "v3_holdout" / "scores.csv"
METRIC_NAMES = (*METRICS, "target_masked_delta_mae")
FEW_SHOT_STAGES = ("centered", "residual", "screened", "source_selected")
PRIOR_RIDGE = ("equal_ridge", "pearson_ridge", "v4_count_ridge")


class Evidence:
    def __init__(self):
        self.manifest = json.loads((EVIDENCE_DIR / "manifest.json").read_bytes())
        genes = [row["ensembl_id"] for row in read_csv(AUDIT / "gene_axis.csv")]
        if (gene_order_hash(genes) != self.manifest["gene_order_sha256"]
                or sha256_file(MULTICELL_DATA / "manifest.json") != self.manifest["multicell_manifest_sha256"]):
            raise ValueError("V5 evidence cache does not match the response cache")
        self.genes = {gene: i for i, gene in enumerate(genes)}
        self.rows = {}
        self.noise = {}
        for line, entry in self.manifest["lines"].items():
            path = EVIDENCE_DIR / entry["file"]
            if sha256_file(path) != entry["sha256"]:
                raise ValueError(f"V5 evidence checksum changed for {line}")
            with np.load(path, allow_pickle=False) as panel:
                self.noise[line] = panel["control_variance"]

    def own_target(self, ids):
        return np.asarray([self.genes.get(item, -1) for item in ids])

    def variance(self, line, ids):
        if line not in self.rows:
            with np.load(EVIDENCE_DIR / self.manifest["lines"][line]["file"], allow_pickle=False) as panel:
                keys = panel["conditions"].tolist()
                values = panel["variance"]
            if (len(keys) != len(set(keys)) or values.shape != (len(keys), len(self.genes))
                    or not np.isfinite(values).all() or (values < 0).any()):
                raise ValueError(f"Invalid V5 sampling variance for {line}")
            self.rows[line] = {key: i for i, key in enumerate(keys)}, values
        index, values = self.rows[line]
        return values[[index[item] for item in ids]]


def response_pack(data, evidence, outer, lines, scope, ids, **options):
    return ({line: data.inputs(outer, scope, line, ids, **options) for line in lines},
            {line: evidence.variance(line, ids) for line in lines})


def train(data, evidence, outer, split, sources, contexts):
    ids = split["partitions"]["source_development"]
    responses, variance = response_pack(data, evidence, outer, sources, "source_development", ids)
    controls = {line: data.controls(outer, line) for line in contexts}
    return SummaryTransfer(controls, evidence.noise, responses, variance, evidence.own_target(ids))


def select_source_model(data, evidence, outer, split):
    ids = split["partitions"]["source_validation"]
    sources = data.sources[outer]
    responses, variances = response_pack(data, evidence, outer, sources, "source_validation", ids)
    losses = np.zeros((len(STAGES), len(SCALE_GRID)))
    for pseudo in sources:
        others = tuple(line for line in sources if line != pseudo)
        predictor = train(data, evidence, outer, split, others, sources)
        stages = predictor.predict(pseudo, {line: responses[line] for line in others},
                                   {line: variances[line] for line in others}, evidence.own_target(ids))
        for i, name in enumerate(STAGES):
            for j, scale in enumerate(SCALE_GRID):
                losses[i, j] += np.abs(scale * stages[name] - responses[pseudo]).mean()
    losses /= len(sources)
    choices = {name: {"scale": SCALE_GRID[index], "validation_mae": float(losses[i, index])}
               for i, (name, index) in enumerate(zip(STAGES, losses.argmin(axis=1)))}
    best = min(STAGES, key=lambda name: choices[name]["validation_mae"])
    print(f"{outer}: source validation selected {best}", flush=True)
    return {"stages": choices, "selected": best}


def build_protocol(evidence, split, v2):
    first = set(v2["partitions"]["target_test"])
    second = set(split["partitions"]["v3_local_evaluation"])
    fit_ids = set(split["partitions"]["source_development"]) | set(split["partitions"]["source_validation"])
    for draw in split["outer_adaptation_draws"]:
        fit_ids.update(draw["ordered_targets"][:BUDGET])
    if first & second or (first | second) & fit_ids:
        raise ValueError("A fitting input overlaps an evaluation panel")
    data = TransferHoldout(split, v2, "v3_local")
    return {
        "scope": "V2 and V3 historical evaluation panels with source-only V5 tuning",
        "scale_grid": SCALE_GRID,
        "inputs": {path.relative_to(ROOT).as_posix(): sha256_file(path) for path in (
            V2_SPLIT, V3_SPLIT, V4_PROTOCOL, EVIDENCE_DIR / "manifest.json", ARCHIVE,
            ROOT / "evaluate_v5_transfer.py", ROOT / "v5_model.py", ROOT / "response.py",
            ROOT / "prepare_v5_evidence.py")},
        "folds": {outer: select_source_model(data, evidence, outer, split) for outer in data.sources},
    }


def predict_fold(data, evidence, outer, split, protocol, v4):
    sources = data.sources[outer]
    model = train(data, evidence, outer, split, sources, (*sources, outer))
    settings = protocol["folds"][outer]
    selected = settings["selected"]
    weights = context_weights(model.controls, sources, outer, v4["context_strength"][outer])
    counts = np.stack([data.counts(outer, line, data.role, data.ids) for line in sources])
    query = data.queries(outer)
    source_query = dict(zip(sources, query))
    variances = {line: evidence.variance(line, data.ids) for line in sources}
    query_stages = model.predict(outer, source_query, variances, evidence.own_target(data.ids))
    prior = mix_responses(query, counts, weights)
    queries = {name: prior[key] for name, key in zip(PRIOR_RIDGE, prior)}
    queries.update({f"{name}_ridge": query_stages[name] for name in FEW_SHOT_STAGES[:-1]})
    queries["source_selected_ridge"] = query_stages[selected]
    shape = query[0].shape
    recipes = {(0, -1, "no_change"): [partial(np.broadcast_to, 0.0, shape)]}
    v4_scale = v4["scales"][outer]["count_weighted"]["scale"]
    recipes[0, -1, "v4_count_scaled"] = [partial(np.multiply, v4_scale, prior["count_weighted"])]
    for name, forecast in query_stages.items():
        recipes[0, -1, name] = [partial(np.multiply, settings["stages"][name]["scale"], forecast)]
    recipes[0, -1, "source_selected"] = recipes[0, -1, selected]
    for draw in split["outer_adaptation_draws"]:
        seed, ids = draw["seed"], draw["ordered_targets"][:BUDGET]
        options = {"budget": BUDGET, "seed": seed}
        support, variance = response_pack(data, evidence, outer, sources, "outer_adaptation", ids, **options)
        counts = np.stack([data.counts(outer, line, "adaptation", ids) for line in sources])
        baselines = mix_responses(np.stack(list(support.values())), counts, weights)
        features = dict(zip(PRIOR_RIDGE, baselines.values()))
        adapted = model.predict(outer, support, variance, evidence.own_target(ids))
        features.update({f"{name}_ridge": adapted[name] for name in FEW_SHOT_STAGES[:-1]})
        features["source_selected_ridge"] = adapted[selected]
        truth = data.inputs(outer, "outer_adaptation", outer, ids, **options)
        recipes[BUDGET, seed, "target_mean"] = [partial(np.broadcast_to, truth.mean(axis=0), shape)]
        for method, input_rows in features.items():
            fit = fit_linear_calibration(input_rows, truth, RIDGE_STRENGTH)
            recipes[BUDGET, seed, method] = [partial(ridge_predict, fit, queries[method])]
    data.seal(outer, recipes)
    return recipes


def comparisons(budget, panel):
    if not budget:
        return [("v4_count_scaled", "no_change"),
                *((name, "v4_count_scaled") for name in (*STAGES, "source_selected")),
                *zip(STAGES[1:], STAGES[:-1])]
    methods = ["target_mean", "equal_ridge", "pearson_ridge", *(f"{name}_ridge" for name in FEW_SHOT_STAGES)]
    pairs = [(name, "v4_count_ridge") for name in methods]
    pairs.extend([("v4_count_ridge", "equal_ridge"), ("screened_ridge", "residual_ridge"),
                  ("residual_ridge", "centered_ridge")])
    if panel == "v3_local":
        pairs.extend((name, reference) for name in ("screened_ridge", "source_selected_ridge", "v4_count_ridge")
                     for reference in ("v3_equal_mlp", "v3_pearson_mlp"))
    return pairs


def archived_metrics(ids):
    methods = ("equal_mlp", "pearson_mlp")
    by_id = {}
    with ARCHIVE.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            if int(row["budget"]) == BUDGET:
                key = row["target"], int(row["seed"]), row["metric"], row["B"], row["C"]
                by_id[key] = tuple(float(row[method]) for method in methods)
    identifiers = [(item, "") for item in ids]
    paired = list(zip(ids[::2], ids[1::2]))
    values = {}
    for outer, seed in sorted({key[:2] for key in by_id}):
        for i, method in enumerate(methods):
            values[outer, BUDGET, seed, f"v3_{method}"] = tuple(
                np.array([by_id[outer, seed, metric, b, c][i]
                          for b, c in (paired if metric == "pair_delta_mae" else identifiers)])
                for metric in METRICS)
    return values


def assess(panel, evidence, split, v2, protocol, v4):
    data = TransferHoldout(split, v2, panel)
    recipes = {outer: predict_fold(data, evidence, outer, split, protocol, v4) for outer in data.sources}
    values = archived_metrics(data.ids) if panel == "v3_local" else {}
    records, seals, summary = [], [], []
    own = evidence.own_target(data.ids)
    present = own >= 0
    index = np.flatnonzero(present)
    for outer, fold in recipes.items():
        truth = data.truth(outer)
        mask = top_mask(truth)
        for (budget, seed, method), (predict,) in fold.items():
            prediction = predict()
            digest = prediction_hash(prediction)
            if data.seals[outer][budget, seed, method] != [digest]:
                raise ValueError("Prediction changed between seal and score")
            conditions, pairs = score(prediction, truth, mask)
            if not np.isfinite(conditions).all() or not np.isfinite(pairs).all():
                raise ValueError("Undefined score on a locked V5 evaluation panel")
            errors = np.abs(prediction[index, own[present]] - truth[index, own[present]])
            masked_sum = conditions[:, 0] * data.genes
            masked_sum[present] -= errors
            masked_mae = masked_sum / (data.genes - present.astype(int))
            values[outer, budget, seed, method] = (conditions[:, 0], conditions[:, 1], pairs, masked_mae)
            seals.append({"panel": panel, "target": outer, "budget": budget, "seed": seed,
                          "method": method, "sha256": digest})
    for (outer, budget, seed, method), metrics in values.items():
        # Keep matched pairs and individual effects in a common format for independent rescoring.
        for metric, scores in zip(METRIC_NAMES, metrics):
            pairs = zip(data.ids[::2], data.ids[1::2]) if metric == "pair_delta_mae" else (
                (item, "") for item in data.ids)
            records.extend({"panel": panel, "target": outer, "budget": budget, "seed": seed,
                            "method": method, "metric": metric, "b": b, "c": c, "value": value}
                           for (b, c), value in zip(pairs, scores))
    for budget in (0, BUDGET):
        draws = [draw["seed"] for draw in split["outer_adaptation_draws"]] if budget else [-1]
        weights = bootstrap(len(data.ids), len(draws)), bootstrap(len(data.ids) // 2, len(draws))
        for method, reference in comparisons(budget, panel):
            for outer in ("all", *data.sources):
                folds = tuple(data.sources) if outer == "all" else (outer,)
                for i, metric in enumerate(METRIC_NAMES):
                    if i == 3 and reference.startswith("v3_"):
                        continue
                    lhs, rhs = [np.array([[values[line, budget, seed, name][i]
                                           for seed in draws] for line in folds])
                                for name in (method, reference)]
                    summary.append({"panel": panel, "target": outer, "budget": budget, "method": method,
                                    "reference": reference, "metric": metric,
                                    **paired_stats(lhs, rhs, weights[1] if i == 2 else weights[0])})
    print(f"{panel}: sealed and scored {len(seals)} forecasts", flush=True)
    return {"scores.csv.gz": records, "summary.csv": summary, "prediction_seals.csv": seals}


def evaluate(output, evidence, split, v2, protocol):
    v4 = json.loads(V4_PROTOCOL.read_bytes())
    output.mkdir(parents=True, exist_ok=True)
    panels = [assess(panel, evidence, split, v2, protocol, v4) for panel in PANELS]
    for filename in panels[0]:
        rows = [row for panel in panels for row in panel[filename]]
        path = output / filename
        if filename.endswith(".gz"):
            with path.open("wb") as raw, GzipFile(filename="", fileobj=raw, mode="wb", mtime=0,
                                                  compresslevel=4) as compressed:
                with TextIOWrapper(compressed, encoding="utf-8", newline="") as stream:
                    writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
                    writer.writeheader()
                    writer.writerows(rows)
        else:
            write_table(path, rows)
    return tuple(panels[0])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("lock", "evaluate", "verify"))
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    evidence = Evidence()
    split, v2 = (json.loads(path.read_bytes()) for path in (V3_SPLIT, V2_SPLIT))
    if args.action == "lock":
        write_locked_split(PROTOCOL, build_protocol(evidence, split, v2))
        return
    protocol = json.loads(PROTOCOL.read_bytes())
    if any(sha256_file(ROOT / path) != digest for path, digest in protocol["inputs"].items()):
        raise ValueError("Changed input to locked V5 experiment")
    if args.action == "evaluate":
        evaluate(args.output, evidence, split, v2, protocol)
        return
    if json.loads(json.dumps(build_protocol(evidence, split, v2))) != protocol:
        raise ValueError("Source-only selection differs from the V5 protocol")
    with TemporaryDirectory(prefix="v5_replay_") as replay:
        path = Path(replay)
        hashes = {filename: sha256_file(path / filename)
                  for filename in evaluate(path, evidence, split, v2, protocol)}
    if any(sha256_file(args.output / name) != digest for name, digest in hashes.items()):
        raise ValueError("Stored results differ from a complete V5 replay")
    record = {"status": "verified", "protocol_sha256": sha256_file(PROTOCOL), "output_sha256": hashes}
    (args.output / "verification.json").write_bytes((json.dumps(record, indent=2) + "\n").encode("utf-8"))
    print("Verified both V5 panels", flush=True)


if __name__ == "__main__":
    main()

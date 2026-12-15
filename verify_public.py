"""Check archived V6 artifacts and recompute the V6.2 decision from paired scores."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results" / "v62"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def table(filename, key):
    with (OUT / filename).open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    index = {row[key]: row for row in rows}
    if len(index) != len(rows):
        raise ValueError(f"Duplicate {key} in {filename}")
    return index


def check_archives():
    count = 0
    for name in ("v6_transfer", "v61", "v62"):
        hashes = read_json(ROOT / "results" / name / "audit.json")["sha256"]
        for filename, expected in hashes.items():
            path = ROOT / filename.replace("\\", "/")
            if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
                raise ValueError(f"SHA-256 mismatch for {filename}")
            count += 1
    print(f"Verified {count} SHA-256 entries across three archives.")


def compare(row, **values):
    for key, value in values.items():
        np.testing.assert_allclose(float(row[key]), value, atol=1e-11, rtol=1e-10,
                                   err_msg=f"{row.get('name', row.get('method'))}: {key}")


def check_full(scores, ref):
    rows = table("full.csv", "method")
    for name, row in rows.items():
        mse = scores[name].mean()
        compare(row, R_mse=mse, gain_vs_R0=100 * (1 - mse / ref))
        for key in ("mae", "pearson", "top", "signed", "pair", "s", "d", "i"):
            compare(row, **{key: scores[name + "_" + key].mean()})
        if row["coverage_pct"]:
            compare(row, coverage_pct=100 * scores[name + "_coverage"].mean() /
                    scores["all_energy"].mean())
    print(f"Recomputed full responses for {len(rows)} methods.")


def check_decision(scores, ref):
    rows = table("contrasts.csv", "name")
    decision = read_json(OUT / "decision.json")
    rng = np.random.Generator(np.random.PCG64(20261214))
    # Sample 62 query pairs within each fold and use the same draws for all six roles.
    pairs = rng.multinomial(62, np.full(62, 1/62), size=(5000, 5)).reshape(5000, 310) / 310
    seeds = rng.multinomial(10, np.full(10, .1), size=5000) / 10

    def sample(x):
        return ((pairs @ x.mean(0).T) * seeds).sum(1)

    def interval(name, x, base=None):
        values = sample(x)
        point = x.mean()
        if base is not None:
            values /= sample(base)
            point /= base.mean()
        low, high = np.quantile(values, [.025, .975])
        compare(rows[name], mean=point, low=low, high=high)
        return float(low), float(high)

    criteria = {}
    for group, methods in (("paired", ("expr", "wrong", "matched", "meanwrong")),
                           ("sizing", ("fixed40", "pooled"))):
        criteria[group] = {}
        for key in methods:
            diff = (scores[key] - scores["length"]) * (100 / ref)
            low, _ = interval("length_vs_" + key, diff)
            criteria[group][key] = low > 0

    guards = {}
    for key in ("mae", "top", "signed"):
        base = scores["v4_" + key]
        diff = (scores["length_" + key] - base) * 100
        low, high = interval("length_vs_v4_" + key, diff, base if key == "mae" else None)
        guards[key] = high <= .5 if key == "mae" else low >= -.5
    criteria["guards"] = guards
    eligible = all(all(group.values()) for group in criteria.values())
    for key, expected in dict(criteria, eligible=eligible, primary="length", bootstrap=5000,
                              seed=20261214, default="V4").items():
        if expected != decision[key]:
            raise ValueError(f"Decision mismatch in {key}")
    compare(decision, error_scale=ref)
    print(f"Verified nine decision intervals. Eligible: {eligible}. Default: {decision['default']}.")


def main():
    check_archives()
    with np.load(OUT / "measurements.npz", allow_pickle=False) as archive:
        scores = {key: archive[key] for key in archive.files if key != "markers"}
    ref = scores["null"].mean()
    check_full(scores, ref)
    check_decision(scores, ref)


if __name__ == "__main__":
    main()

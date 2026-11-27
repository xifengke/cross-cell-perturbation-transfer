"""Rebuild the V2 report artifacts from four local H5AD archives."""

from collections import defaultdict
import csv
import json
import os
from pathlib import Path
import shutil
import tempfile

from prepare_cpu import sha256_file
from split_multicell import ROOT
from stage1_audit import SCREENS
from verify_delivery import compare_files, invoke


OUTPUT = ROOT / "results" / "v2_delivery"


def check_plot_means(work):
    scores = defaultdict(list)
    score_path = work / "results" / "v2_baselines" / "by_condition.csv"
    with score_path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            scores[row["method"], int(row["budget"])].append(float(row["delta_mae"]))
    means = {key: sum(values) / len(values) for key, values in scores.items()}
    data = work / "results" / "v2_delivery" / "sample_efficiency_data.csv"
    maximum_error = 0.0
    with data.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            series, budget = row["series"], int(row["budget"])
            if row["panel"] == "mae":
                expected = means[series, budget]
            else:
                comparator, ref_budget = ("no_change", 0) if series == "ridge_minus_no_change" else ("target_mean", budget)
                expected = means["ridge", budget] - means[comparator, ref_budget]
            maximum_error = max(maximum_error, abs(expected - float(row["value"])))
    if maximum_error >= 1e-12:
        raise ValueError("Figure values differ from the independently aggregated test scores")
    return maximum_error


def verify():
    with tempfile.TemporaryDirectory(dir=ROOT, prefix="v2-delivery-") as temporary:
        work = Path(temporary)
        for script in ROOT.glob("*.py"):
            shutil.copy2(script, work / script.name)
        for name in ("results/stage1/audit.json", "splits/cpu_baseline.json", "splits/formal.json"):
            destination = work / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / name, destination)
        raw = work / "data" / "raw"
        raw.mkdir(parents=True)
        for filename, _, _ in SCREENS.values():
            source = ROOT / "data" / "raw" / filename
            destination = raw / filename
            try:
                os.link(source, destination)
            except OSError:
                shutil.copy2(source, destination)

        reproduction = {}

        def run(script, *args):
            invoke(script, *args, directory=work)

        def check(stage, relative, names=None):
            regenerated = work / relative
            files = names or sorted(path.name for path in regenerated.iterdir() if path.is_file())
            reproduction[stage] = compare_files(regenerated, ROOT / relative, files)

        run("audit_multicell.py")
        check("data_audit", "results/v2_data_audit", ("audit.json", "batch_coverage.csv", "gene_axis.csv",
              "pilot_cells.csv", "pilot_delta.csv", "pilot_summary.csv", "target_coverage.csv"))
        run("split_multicell.py")
        check("base_split", "splits", ("multicell.json",))
        run("prepare_multicell.py")
        check("base_cache", "data/multicell")
        run("evaluate_multicell.py")
        check("baselines", "results/v2_baselines")
        # Use the existing independent verification only after the baseline bytes match it.
        baseline_verification = "results/v2_baselines/verification.json"
        verifier = json.loads((ROOT / baseline_verification).read_bytes())
        if verifier["byte_identical_repeat_sha256"] != reproduction["baselines"]:
            raise ValueError("The baseline audit differs from the regenerated results")
        shutil.copy2(ROOT / baseline_verification, work / baseline_verification)
        run("evaluate_source_weights.py")
        check("global_weights", "results/v2_source_weights")
        run("diagnose_source_agreement.py")
        check("source_agreement", "results/v2_source_agreement")
        run("evaluate_agreement_followup.py", "lock")
        check("followup_protocol", "splits", ("multicell_agreement_followup.json",))
        run("evaluate_agreement_followup.py", "prepare")
        check("followup_cache", "data/multicell_followup")
        run("evaluate_agreement_followup.py", "evaluate")
        check("followup_scores", "results/v2_agreement_followup")
        run("plot_multicell_efficiency.py")
        check("figure", "results/v2_delivery")
        maximum_error = check_plot_means(work)

    record = {"reproduced_artifact_count": sum(map(len, reproduction.values())),
              "max_figure_value_error_vs_condition_scores": maximum_error,
              "baseline_verification_sha256": sha256_file(ROOT / baseline_verification),
              "artifact_sha256": reproduction}
    output = OUTPUT / "reproduction.json"
    output.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(f"Verified {record['reproduced_artifact_count']} regenerated V2 files. See {output}", flush=True)


if __name__ == "__main__":
    verify()

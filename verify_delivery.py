"""Rebuild the main result from raw archives and check the portable CPU example."""

import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from prepare_cpu import sha256_file
from split_cpu import ROOT, build_split, write_locked_split
from split_formal import build_split as build_formal_split


def invoke(script, *args, directory=ROOT):
    subprocess.run([sys.executable, str(directory / script), *map(str, args)],
                   cwd=directory, check=True)


def compare_files(actual, expected, names):
    hashes = {}
    for name in names:
        calculated = sha256_file(actual / name)
        if calculated != sha256_file(expected / name):
            raise ValueError(f"Reproduction differs from the reference artifact {expected / name}")
        hashes[name] = calculated
    return hashes


def verify():
    with tempfile.TemporaryDirectory(dir=ROOT) as temp:
        work = Path(temp)
        stage1 = work / "stage1"
        invoke("stage1_audit.py", "--access", "local", "--output", stage1)
        audit_hashes = compare_files(stage1, ROOT / "results" / "stage1", (
            "audit.json", "condition_coverage.csv", "batch_coverage.csv",
            "pilot_cells.csv", "response_sample.csv",
        ))
        coverage = stage1 / "condition_coverage.csv"
        splits = work / "splits"
        cpu_split = splits / "cpu_baseline.json"
        formal_split = splits / "formal.json"
        write_locked_split(cpu_split, build_split(coverage))
        write_locked_split(formal_split, build_formal_split(coverage, cpu_split))
        split_hashes = compare_files(splits, ROOT / "splits", ("cpu_baseline.json", "formal.json"))

        data = work / "formal"
        stage3 = work / "stage3"
        invoke("prepare_formal.py", "--data-dir", data, "--split", formal_split)
        response_hashes = compare_files(data, ROOT / "data" / "formal", (
            "manifest.json", "k562.npz", "rpe1_adaptation.npz", "rpe1_test.npz",
            "k562_batch_counts.csv", "rpe1_batch_counts.csv",
        ))
        invoke("evaluate_formal.py", "--data-dir", data, "--split", formal_split, "--output", stage3)
        invoke("plot_efficiency.py", "--summary", stage3 / "summary.csv",
               "--output", stage3 / "sample_efficiency.png")
        main_hashes = compare_files(stage3, ROOT / "results" / "stage3", (
            "by_condition.csv", "by_seed.csv", "fit_audit.csv",
            "run.json", "summary.csv", "sample_efficiency.png",
        ))

        portable = work / "portable_cpu"
        portable.mkdir()
        for script in ("evaluate_cpu.py", "prepare_cpu.py", "response.py",
                       "split_cpu.py", "stage1_audit.py", "h5ad_range.py"):
            shutil.copy2(ROOT / script, portable / script)
        shutil.copytree(ROOT / "fixtures" / "cpu", portable / "fixtures" / "cpu")
        (portable / "splits").mkdir()
        shutil.copy2(cpu_split, portable / "splits" / cpu_split.name)
        if (portable / "data").exists():
            raise ValueError("The portable CPU test unexpectedly has a data directory")
        invoke("evaluate_cpu.py", directory=portable)
        cpu_hashes = compare_files(portable / "results" / "stage2", ROOT / "results" / "stage2", (
            "by_condition.csv", "summary.csv", "run.json",
        ))

    output = ROOT / "results" / "stage4" / "reproduction.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "stage1_from_raw_sha256": audit_hashes,
        "split_reconstruction_sha256": split_hashes,
        "formal_responses_from_raw_sha256": response_hashes,
        "main_results_and_figure_from_raw_sha256": main_hashes,
        "portable_cpu_no_raw_directory_sha256": cpu_hashes,
    }
    output.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(f"Verified {sum(map(len, record.values()))} regenerated artifacts. See {output}", flush=True)


if __name__ == "__main__":
    verify()

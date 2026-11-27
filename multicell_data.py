"""Read locked V2 panels through one outer fold's source and target roles."""

import hashlib
import json

import numpy as np

from evaluate_cpu import load_panel
from prepare_cpu import sha256_file
from split_multicell import ROOT, SPLIT


MULTICELL_DATA = ROOT / "data" / "multicell"
SOURCE_ROLES = ("source_fit", "source_validation", "target_test")


def panel_targets(split):
    partitions = split["partitions"]
    return {
        "source_fit": partitions["source_fit"],
        "source_validation": partitions["source_validation"],
        "adaptation": sorted({target for draw in split["draws"] for target in draw["ordered_targets"]}),
        "target_test": partitions["target_test"],
    }


def gene_order_hash(genes):
    return hashlib.sha256("\n".join(genes).encode("utf-8")).hexdigest()


class MulticellFold:
    """Expose source panels, a single target adaptation prefix, and controls."""

    def __init__(self, target, data_dir=MULTICELL_DATA, split_path=SPLIT):
        self.data_dir = data_dir
        self.split = json.loads(split_path.read_bytes())
        self.manifest = json.loads((data_dir / "manifest.json").read_bytes())
        if sha256_file(split_path) != self.manifest["split_sha256"]:
            raise ValueError("The V2 response cache is from a different split")
        folds = {fold["target"]: fold["sources"] for fold in self.split["outer_folds"]}
        if target not in folds:
            raise ValueError(f"Unknown target cell line: {target}")
        self.target = target
        self.sources = tuple(folds[target])
        self.targets = panel_targets(self.split)
        self._adaptation = {}

    def _read_panel(self, cell_line, role):
        panel = load_panel(self.data_dir, self.manifest, f"{cell_line}_{role}", self.targets[role])
        if gene_order_hash(panel["genes"]) != self.manifest["gene_order_sha256"]:
            raise ValueError(f"Gene order differs for {cell_line} {role}")
        if not np.array_equal(panel["conditions"], panel["target_ids"]):
            raise ValueError(f"Target IDs differ from the locked conditions for {cell_line} {role}")
        return panel

    def source_panels(self, role):
        if role not in SOURCE_ROLES:
            raise ValueError(f"Unknown source-only role: {role}")
        return {line: self._read_panel(line, role) for line in self.sources}

    def controls(self, cell_line):
        if cell_line not in (*self.sources, self.target):
            raise ValueError(f"Unknown cell line: {cell_line}")
        entry = self.manifest["controls"][cell_line]
        path = self.data_dir / entry["file"]
        if sha256_file(path) != entry["fixture_sha256"]:
            raise ValueError(f"Control checksum mismatch for {cell_line}")
        with np.load(path, allow_pickle=False) as bundle:
            panel = {key: bundle[key] for key in bundle.files}
        if gene_order_hash(panel["genes"]) != self.manifest["gene_order_sha256"]:
            raise ValueError(f"Control gene order differs for {cell_line}")
        return panel

    def adaptation(self, budget, seed=None):
        """Return aligned source and target responses for this run's budget only."""
        if budget not in self.split["budgets"]:
            raise ValueError(f"Unknown adaptation budget: {budget}")
        if budget == 0:
            return [], {}
        draws = {draw["seed"]: draw["ordered_targets"] for draw in self.split["draws"]}
        if seed not in draws:
            raise ValueError(f"Unknown adaptation seed: {seed}")
        chosen = draws[seed][:budget]
        index = {target: position for position, target in enumerate(self.targets["adaptation"])}
        positions = [index[target] for target in chosen]
        responses = {}
        for line in (*self.sources, self.target):
            if line not in self._adaptation:
                self._adaptation[line] = self._read_panel(line, "adaptation")["delta"]
            responses[line] = self._adaptation[line][positions]
        return chosen, responses

    def score_test(self, predictions, scorer):
        """Load held-out target outcomes after predictions have been generated."""
        shape = len(self.targets["target_test"]), self.manifest["genes"]
        if not predictions or any(value.shape != shape or not np.isfinite(value).all()
                                  for value in predictions.values()):
            raise ValueError(f"Expected finite predictions for each test target and gene, shape {shape}")
        return scorer(predictions, self._read_panel(self.target, "target_test"))

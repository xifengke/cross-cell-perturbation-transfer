"""Guard V3 development and adaptation reads from the existing V2 cache."""

import json
from zipfile import ZipFile

import numpy as np
from numpy.lib import format as npy

from multicell_data import MULTICELL_DATA, gene_order_hash, panel_targets
from prepare_cpu import sha256_file
from split_v3 import INPUTS, LOCK, ROOT


def read_response_rows(path, positions, expected_shape):
    """Materialize only the requested rows, in request order, from V2's compressed NPY member."""
    with ZipFile(path) as archive, archive.open("delta.npy") as member:
        if npy.read_magic(member) != (1, 0):
            raise ValueError(f"Unexpected V2 NPY format in {path}")
        shape, fortran_order, dtype = npy.read_array_header_1_0(member)
        if shape != expected_shape or fortran_order or dtype != np.dtype("<f8"):
            raise ValueError(f"Unexpected V2 response layout in {path}")
        start = member.tell()
        row_bytes = shape[1] * dtype.itemsize
        result = np.empty((len(positions), shape[1]), dtype=dtype)
        # Forward seeks traverse the compressed stream without returning skipped rows.
        for output_row, input_row in sorted(enumerate(positions), key=lambda item: item[1]):
            member.seek(start + input_row * row_bytes)
            result[output_row] = np.frombuffer(member.read(row_bytes), dtype=dtype)
    if not np.isfinite(result).all():
        raise ValueError(f"Nonfinite V3 responses in {path}")
    return result


class V3Data:
    """The step-1 reader exposes development, validation, controls and budgeted calibration only."""

    def __init__(self):
        self._lock = json.loads(LOCK.read_bytes())
        self._manifest = json.loads((ROOT / INPUTS["cache"]).read_bytes())
        for key in ("v2", "cache"):
            file = INPUTS[key]
            if sha256_file(ROOT / file) != self._lock["input_sha256"][file]:
                raise ValueError(f"V3 input checksum mismatch for {file}")
        self._panels = panel_targets(json.loads((ROOT / INPUTS["v2"]).read_bytes()))
        self._sources = {fold["target"]: tuple(fold["sources"]) for fold in self._lock["outer_folds"]}
        self._partitions = {role: set(ids) for role, ids in self._lock["partitions"].items()}
        self._development = self._partitions["source_development"]
        self._validation = self._partitions["source_validation"]
        self._evaluation = self._partitions["v3_local_evaluation"]
        if self._evaluation & (self._development | self._validation):
            raise ValueError("V3 evaluation overlaps a development partition")
        self._draws = {draw["seed"]: tuple(draw["ordered_targets"])
                       for draw in self._lock["outer_adaptation_draws"]}
        self._verified = {}
        self._indices = {}

    def _check_file(self, entry):
        path = MULTICELL_DATA / entry["file"]
        expected = entry["fixture_sha256"]
        if path not in self._verified:
            self._verified[path] = sha256_file(path)
        if self._verified[path] != expected:
            raise ValueError(f"V3 cache checksum mismatch for {path.name}")
        return path

    def _panel_index(self, line, role):
        tag = f"{line}_{role}"
        if tag in self._indices:
            return self._indices[tag]
        path = self._check_file(self._manifest["panels"][tag])
        with np.load(path, allow_pickle=False) as bundle:
            conditions = bundle["conditions"].tolist()
            if conditions != self._panels[role] or conditions != bundle["target_ids"].tolist():
                raise ValueError(f"V3 cache ID mismatch for {tag}")
            if gene_order_hash(bundle["genes"]) != self._lock["gene_order_sha256"]:
                raise ValueError(f"V3 gene axis mismatch for {tag}")
        self._indices[tag] = path, {condition: row for row, condition in enumerate(conditions)}
        return self._indices[tag]

    def responses(self, outer_target, scope, line, conditions, *, budget=None, seed=None):
        ids = tuple(conditions)
        sources = self._sources[outer_target]
        if len(ids) != len(set(ids)) or self._evaluation.intersection(ids):
            raise PermissionError("Duplicate IDs or V3 evaluation IDs in a step-1 response request")
        if scope in ("source_development", "source_validation"):
            if line not in sources or not ids or not set(ids) <= self._partitions[scope]:
                raise PermissionError(f"{line} and the requested conditions are outside {scope}")
            role = "source_fit" if scope == "source_development" else "source_validation"
        elif scope == "outer_adaptation":
            if line not in (*sources, outer_target) or budget not in self._lock["budgets"]:
                raise PermissionError("Invalid outer adaptation line or budget")
            if budget == 0:
                if ids:
                    raise PermissionError("Zero budget permits no response rows")
                return np.empty((0, self._lock["expression_genes"]))
            if seed not in self._draws or ids != self._draws[seed][:budget]:
                raise PermissionError("Expected exactly the locked outer adaptation prefix")
            role = "adaptation"
        else:
            raise PermissionError(f"Response scope unavailable in step 1: {scope}")
        path, index = self._panel_index(line, role)
        return read_response_rows(path, [index[condition] for condition in ids],
                                  (len(index), self._lock["expression_genes"]))

    def controls(self, outer_target, line):
        if line not in (*self._sources[outer_target], outer_target):
            raise PermissionError(f"Invalid control line: {line}")
        path = self._check_file(self._manifest["controls"][line])
        with np.load(path, allow_pickle=False) as bundle:
            controls = bundle["pooled_log_expression"]
            if (gene_order_hash(bundle["genes"]) != self._lock["gene_order_sha256"] or
                    controls.shape != (self._lock["expression_genes"],) or not np.isfinite(controls).all()):
                raise ValueError(f"Invalid V3 controls for {line}")
        return controls

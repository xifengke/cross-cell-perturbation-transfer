"""Read and authenticate the approved internal folds. Never reassign a historical row."""
import hashlib
import itertools
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
CACHE = ROOT / "data" / "v6_internal"
MULTI = ROOT / "data" / "multicell"
RESULT = ROOT / "results" / "v6_transfer"
SEED = 20261214
SPLITS = 20
REPS = 100
LOCK = "f5f357f5ff63fd508ef385e7eb0b233b02dfe30fca39267250d48326b7b2892d"


def digest(path, method="sha256"):
    h = hashlib.new(method)
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(2**20), b""):
            h.update(block)
    return h.hexdigest()


def check(cond, message):
    if not cond:
        raise ValueError(message)


def write(path, value):
    path.parent.mkdir(exist_ok=True, parents=True)
    text = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    tmp = path.with_suffix(path.suffix + ".partial")
    tmp.write_bytes(text.encode())
    tmp.replace(path)


def read(path):
    return json.loads(path.read_bytes())


def partitions():
    check(digest(HERE / "folds.json") == LOCK, "V6 fold digest")
    spec = read(HERE / "folds.json")
    for p, h in spec["input_sha256"].items():
        check(digest(ROOT / p) == h, p)
    sp = read(ROOT / "splits/v3.json")
    dev = [x for f in spec["folds"] for pair in f["query_pairs"] for x in pair]
    p = sp["partitions"]
    check(len(set(dev)) == len(dev) == 620 and set(dev) == set(p["source_development"]), "development")
    check([len(f["query_pairs"]) for f in spec["folds"]] == [62]*5, "fold sizes")
    draws = sp["outer_adaptation_draws"]
    support = sorted(set(x for d in draws for x in d["ordered_targets"]))
    sets = [set(rows) for rows in p.values()] + [set(support)]
    check(all(a.isdisjoint(b) for a, b in itertools.combinations(sets, 2)), "cross-partition ID overlap")
    check(len(support) == 130 and [d["seed"] for d in draws] == list(range(10)), "draws")
    index = np.array([[620+support.index(x) for x in d["ordered_targets"]] for d in draws])
    check(index.shape == (10,20) and all(len(set(r)) == 20 for r in index), "budget")
    lines = [f["target"] for f in sp["outer_folds"]]
    check([tuple(r["targets"]) for r in spec["roles"]] == list(itertools.combinations(lines,2)), "targets")
    for r in spec["roles"]:
        check(set(lines) - set(r["targets"]) == set(r["sources"]), "source roles")
    return spec, dev+support, index, lines


SPEC, IDS, DRAWS, LINES = partitions()
MAN = read(MULTI / "manifest.json")
with np.load(MULTI / "k562_controls.npz") as data:
    GENES = data["genes"]
check(len(set(GENES)) == SPEC["n_genes"] == 6642, "gene axis")
G = len(GENES)
COLUMNS = {g:i for i,g in enumerate(GENES)}
TARGET = np.array([COLUMNS.get(g,-1) for g in IDS])


def fold_ids(fold):
    q = np.arange(124*fold, 124*(fold+1))
    return np.delete(np.arange(620), q), q


def array(line, key):
    return np.load(CACHE / line / (key+".npy"), mmap_mode="r", allow_pickle=False)


def data_lock(verify=False):
    stamps = {}
    for s in LINES:
        d = CACHE / s
        m = read(d / "inputs.json")
        check(m["folds"]==LOCK and m["prep"]==digest(HERE/"prepare.py"), s+" stale preparation")
        if verify:
            for file, h in m["files"].items():
                check(digest(d/file) == h, s+" "+file)
        stamps[s] = digest(d/"inputs.json")
    return stamps

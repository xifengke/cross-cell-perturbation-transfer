"""Local I/O, reused locked V6 data, and integrity checks."""
import csv
from pathlib import Path
import numpy as np
from v6.protocol import (ROOT,CACHE,RESULT as OLD,SPEC,GENES,TARGET,G,IDS,MAN,
                         LINES,DRAWS,LOCK,read,write,digest,check,array,fold_ids)
from v6.predict import root, jobs, package
from v6.score import verify
from v6.summary import Bootstrap
from v6.metrics import load_npz

HERE = Path(__file__).resolve().parent
OUT = ROOT/"results/v61"
WORK = ROOT/"data/v61"
SEED = 20261215
ANCHOR = "e555afc1d7b59cb9f910309e195e7486232df4d47fde4c57af2816c058cac2db"


def verify_old():
    check(verify(False)==ANCHOR,"old run changed")
    for name,h in read(OLD/"audit.json")["sha256"].items():
        check(digest(ROOT/name)==h,"old file changed: "+name)


def old_load(job):
    r,f = job
    path = root(False)/f"r{r}f{f}"
    check(digest(path/"index.json")==read(root(False)/"sealed.json")["predictions"][path.name],"old index")
    hashes = read(path/"index.json")
    def load(name):
        file = path/(name+".npz")
        check(digest(file)==hashes[name],str(file))
        return load_npz(file)
    return load


def csvout(name,rows):
    OUT.mkdir(exist_ok=True,parents=True)
    with (OUT/(name+".csv")).open("w",encoding="utf8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def coded(names):
    return {name:digest(HERE/name) for name in names}


def interval(x,base=None):
    return Bootstrap().interval(x,base)

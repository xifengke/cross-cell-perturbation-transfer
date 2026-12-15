"""Snapshot locking and local I/O for V6.2."""
import csv
from pathlib import Path
import numpy as np
from v6.protocol import (ROOT,LOCK,SEED,LINES,DRAWS,TARGET,IDS,G,SPEC,fold_ids,
                         array,read,write,digest,check,data_lock,RESULT as OLD)
from v6.metrics import load_npz
from v6.predict import jobs,package
from v6.summary import Bootstrap
from v61.common import old_load,verify_old,OUT as PREV
from v61.score import scorer as previous,verify as verify_previous

HERE=Path(__file__).resolve().parent
WORK=ROOT/"data/v62"
OUT=ROOT/"results/v62"
AUDIT61="514fe535ee12ebb223cb7bdbe0fff7a701bb1a8152eefd38495c843dbd5bc161"
AUDIT6="c927f46870ead000984cae682e7db49281041f3e51fc1e30ca8d5d177ead70ce"
METHODS=("expr","proj","e_dir_p_len","p_dir_e_len","length","fixed40","pooled","direct","raw","v4")
CONTROLS=("wrong","matched","meanwrong")
METRICS=("mae","pearson","top","signed","pair","s","d","i","coverage")
REQUIRED=("expr","wrong","matched","meanwrong")
SCALE_TEST=("fixed40","pooled")


def old_check():
    check(digest(PREV/"audit.json")==AUDIT61 and digest(OLD/"audit.json")==AUDIT6,"changed audit")
    verify_old()
    a=read(PREV/"audit.json")
    check(verify_previous(False)==a["seal"],"previous seal")
    for k,v in a["sha256"].items():
        check(digest(ROOT/k)==v,k)
    for folder,key in ((OLD,"files"),(ROOT/"v6","code")):
        for k,v in read(OLD/"run.json")[key].items():
            check(digest(folder/k)==v,k)
    return a["seal"]


def folder(smoke):
    return WORK/("pilot" if smoke else "all")


def tag(job):
    return "r%df%d"%job


def table(name,rows):
    OUT.mkdir(exist_ok=True,parents=True)
    with (OUT/(name+".csv")).open("w",encoding="utf8",newline="") as stream:
        writer=csv.DictWriter(stream,list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read_table(name):
    with (OUT/(name+".csv")).open(encoding="utf8") as stream:
        return list(csv.DictReader(stream))


def fingerprint(files):
    return {k:digest(HERE/k) for k in files}
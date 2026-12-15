"""Descriptive, historical five-readout contrast. No model fitting or case selection by score."""
import csv
import json
import re
import h5py
import numpy as np
from .protocol import (ROOT, MAN, LINES, SPEC, GENES, IDS, DRAWS, TARGET, check, digest, RESULT)
from .metrics import load_npz,observed
from .score import verify,root
from .summary import table

MARKERS = ["MDM2","GADD45A","BAX","ZMAT3","CCNG1"]


def annotation():
    names = {}
    with (ROOT/"results/v2_data_audit/target_coverage.csv").open(encoding="utf8") as f:
        for row in csv.DictReader(f):
            names[row["target_ensembl_id"]] = row["rpe1_label"]
    for s in LINES:
        with h5py.File(ROOT/"data/raw"/MAN["inputs"][s]["file"]) as h:
            names.update(zip(h["var/ensembl_id"].asstr()[:],h["var/gene_name"].asstr()[:]))
    labels = list(map(names.get,GENES))
    check(all(labels.count(g)==1 for g in MARKERS),"ambiguous marker")
    return [labels.index(g) for g in MARKERS], np.array([names[k] for k in IDS])


def main():
    verify(False)
    RESULT.mkdir(parents=True,exist_ok=True)
    cols,labels = annotation()
    rp = np.array([bool(re.fullmatch("RP[LS][0-9]+A?",g)) for g in labels])
    near = rp[DRAWS].any(1)
    rows = []
    methods = ["observed","base","a1","a2","bi","v4"]
    for ri,role in enumerate(SPEC["roles"]):
        t = role["targets"]
        values = np.zeros((len(methods),10,620,len(cols)))
        for fold in range(5):
            d = root(False)/f"r{ri}f{fold}"
            hashes = json.loads((d/"index.json").read_bytes())
            def load(name):
                path = d/(name+".npz")
                check(digest(path)==hashes[name],"seal "+name)
                return load_npz(path)
            s = load("source")
            q,v,w = s["q"],s["v"],s["w"]
            x = s["src"].mean(0)
            ix = slice(fold*124,(fold+1)*124)
            for r in range(3):
                truth = np.stack([observed(a,r,q)[:,cols] for a in t])
                zmix = load(f"zero{r}")["v4"][:,:,cols]
                for seed in range(10):
                    p = load(f"p{r}_{seed}_20")
                    d0 = x-p["mx"]
                    base = p["mean"][:,None,cols]+p["alpha"][:,None,None]*d0[:,cols]
                    zv = d0@v
                    a1 = base+(zv*p["a1"][:,0,None,:])@v[cols].T
                    a2 = base+(zv@p["a2"][:,0])@v[cols].T
                    bi = x[:,cols]+((x@w)@p["bi"][:,0]+p["bi_offset"][:,0,None,:])@w[cols].T
                    v4 = p["v4offset"][:,None,cols]+p["v4alpha"][:,None,None]*zmix
                    z = np.stack((truth,base,a1,a2,bi,v4))
                    values[:,seed,ix] += (z[:,0]-z[:,1])/3
        # To keep all five readouts equally defined, exclude their direct perturbations
        # from this descriptive contrast only. Every query remains in the primary test.
        keep = ~np.isin(TARGET[:620],cols)
        high,low = keep&rp[:620],keep&~rp[:620]
        effect = values[:,:,high].mean(2)-values[:,:,low].mean(2)
        for group,sel in (("all",np.ones(10,bool)),("with_RP",near),("without_RP",~near)):
            for j,m in enumerate(methods):
                point = effect[j,sel].mean(0)
                loo = (point.sum()-point)/(len(point)-1)
                rows.append(dict(first=t[0],second=t[1],group=group,method=m,n_draws=int(sel.sum()),
                                 n_rp=int(high.sum()),n_other=int(low.sum()),contrast=point.mean(),
                                 drop_one_min=loo.min(),drop_one_max=loo.max(),**dict(zip(MARKERS,point))))
    table("marker_contrast",rows)
    print("exploratory RP subset",labels[:620][rp[:620]].tolist(),int(near.sum()),"draws with RP")


if __name__=="__main__":
    main()

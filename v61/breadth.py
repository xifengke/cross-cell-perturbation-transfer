"""Descriptive absolute magnitudes on single-target predictions. No DE calls."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from v6.metrics import observed
from .common import TARGET,G,SPEC,DRAWS,OUT,old_load,check,jobs,csvout
from .score import scorer,verify
from .fit import factor
from .diagnose import same_length

CUTS=(1.e-8,.01,.05,.1)
NAMES=("observed","off","select","asym50","length","corr_select","corr_asym50","corr_length")


def counts(x,q):
    mag=np.abs(x)
    ix=np.flatnonzero(TARGET[q]>=0)
    mag[:,ix,TARGET[q][ix]]=0
    return np.stack([np.count_nonzero(mag>c,axis=-1) for c in CUTS],axis=-1).astype(np.int16)


def block(job):
    load=scorer(job,False)
    old=old_load(job)
    h=load("basis")
    q=h["q"]
    rows=[]
    for r in range(3):
        obs=counts(np.stack([observed(t,r,q) for t in SPEC["roles"][job[0]]["targets"]]),q)
        z=old(f"zero{r}")
        for seed in range(10):
            p=load(f"p{r}_{seed}_20")
            check(np.array_equal(p["ids"],DRAWS[seed]),"draw")
            b=z["ab"]+p["offset"][:,None,:]
            co=factor(h["xq"],p)
            co["length"]=same_length(co["full"],co["asym50"])
            values={"observed":obs,"off":counts(b,q)}
            for k in ("select","asym50","length"):
                u=co[k]@h["v"].T
                values[k]=counts(b+u,q)
                values["corr_"+k]=counts(u,q)
            rows.append(np.stack([values[k] for k in NAMES]))
    return np.stack(rows)


def main(workers):
    verify(False)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        chunks=[]
        for i,chunk in enumerate(pool.map(block,jobs(False))):
            chunks.append(chunk)
            if (i+1)%5==0:
                print("magnitude checks",i+1,flush=True)
    x=np.stack(chunks).transpose(2,0,1,3,4,5).reshape(len(NAMES),-1,len(CUTS))
    check(x.shape==(8,620*6*2*10*3,4) and (np.diff(x,axis=-1)<=0).all() and x.max()<=G,"shape or monotonicity")
    np.savez_compressed(OUT/"breadth.npz",counts=x,methods=NAMES,cutoffs=CUTS)
    table=[]
    for k,m in enumerate(NAMES):
        print(m,np.median(x[k],axis=0))
        for j,c in enumerate(CUTS):
            a=x[k,:,j]
            table.append(dict(method=m,cutoff=c,median=np.median(a),mean=a.mean(),p25=np.quantile(a,.25),
                         p75=np.quantile(a,.75),fraction_above_observed=float(np.mean(a>x[0,:,j]))
                         if 0<k<5 else ""))
    csvout("breadth",table)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--workers",type=int,default=3)
    main(cli.parse_args().workers)
"""Exploratory decomposition of full-profile rankings. No adjustment to predictions or model choice."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from v6.metrics import FullMetrics, observed
from v6.predict import weighted
from .common import (OUT,OLD,TARGET,DRAWS,SPEC,Bootstrap,check,jobs,old_load,array,csvout)
from .score import scorer,verify

METRICS=("mae","top","signed","pearson")


def support(ss,ct,ctx,zero,v):
    w=weighted(zero[1],ct)
    mixed=np.einsum("ij,ijg->jg",w,ss)
    gain=np.sqrt(np.clip((zero[0][0]+.05)/(w.T@ctx[:,0]+.05),.25,4.))
    b=.1*mixed+.55*(mixed@v)@v.T
    return dict(fixed=.3*mixed,expr=.3*mixed*gain,prog=b,ab=b*gain)


def block(job):
    role=SPEC["roles"][job[0]]
    old=old_load(job)
    load=scorer(job,False)
    s=old("source")
    q=s["q"]
    rows=[]
    for r in range(3):
        z=old(f"zero{r}")
        metrics=FullMetrics(np.stack([observed(t,r,q) for t in role["targets"]]),TARGET[q])
        for seed,ids in enumerate(DRAWS):
            key=f"p{r}_{seed}_20"
            p=load(key)
            before=old(key)
            check(np.array_equal(ids,p["ids"]),"support")
            mask=TARGET[ids]
            mask=mask[mask>=0]
            ss=np.stack([array(t,"source")[ids] for t in role["sources"]])
            ss[:,:,mask]=0
            counts=np.stack([array(t,"counts")[ids].sum(1) for t in role["sources"]])
            variants=[support(ss,counts,s["context"],(z["context"][i],z["corr"][i]),s["b16"]) for i in range(2)]
            row={}
            for k in ("fixed","expr","prog","ab"):
                base=np.stack([u[k] for u in variants])
                base[:,:,mask]=0.
                offset=p["ybar"]-base.mean(1)
                if k=="ab":
                    np.testing.assert_allclose(offset,p["offset"],atol=1.e-11)
                    continue
                if k=="fixed":
                    v4=p["ybar"]-before["v4alpha"][:,None]*base.mean(1)/.3
                    np.testing.assert_allclose(v4,before["v4offset"],atol=1.e-11)
                pred=(.3*z["v4"] if k=="fixed" else z[k])+offset[:,None,:]
                out=metrics.score(pred)
                for m in METRICS:
                    row[k+"_"+m]=out[m]
            rows.append(row)
    return {k:np.array([u[k] for u in rows]).reshape(3,10,62).mean(0) for k in rows[0]}


def main(workers):
    verify(False)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        parts=[]
        for i,item in enumerate(pool.map(block,jobs(False))):
            parts.append(item)
            if (i+1)%5==0:
                print("baseline checks",i+1,flush=True)
    a={k:np.stack([p[k] for p in parts]).reshape(6,5,10,62).transpose(0,2,1,3).reshape(6,10,310)
       for k in parts[0]}
    names=("fixed","expr","prog","ab")
    with np.load(OUT/"measurements.npz") as f,np.load(OLD/"paired_scores.npz") as prev:
        for m in METRICS:
            a["ab_"+m]=f["off_"+m]
            a["v4_"+m]=f["v4_"+m]
            for k in names:
                a["zero_"+k+"_"+m]=prev["zero_"+("v4" if k=="fixed" else k)+"_"+m]
    np.savez_compressed(OUT/"baseline.npz",**a)
    rows=[]
    for k in ["v4",*names,*["zero_"+v for v in names]]:
        rows.append(dict(method=k,**{m:a[k+"_"+m].mean() for m in METRICS}))
    csvout("baseline",rows)
    boot=Bootstrap()
    rows=[]
    for x,y in (("fixed","v4"),("expr","fixed"),("prog","fixed"),("ab","expr"),("ab","prog"),
                ("ab","fixed"),("ab","v4"),*((k,"zero_"+k) for k in names)):
        for m in METRICS:
            v=a[x+"_"+m]-a[y+"_"+m]
            rec=dict(first=x,second=y,metric=m,**boot.interval(v*(100 if m in ("top","signed") else 1)))
            rows.append(rec)
            if m=="top":
                print(x,y,*(round(rec[k],6) for k in ("mean","low","high")))
    csvout("baseline_pairs",rows)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--workers",type=int,default=3)
    main(cli.parse_args().workers)
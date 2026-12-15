"""After seeing the registered result, challenge the fixed 40% comparator. No model selection."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from v6.metrics import observed,Frame,interaction,directions,pair_mask,lowrank_gain,diff
from v61.fit import ridge
from .common import (OUT,G,SPEC,DRAWS,TARGET,SEED,LINES,check,read,write,digest,
                     jobs,old_load,array,table,Bootstrap,old_check,HERE)
from .score import loader,verify
from .model import priors


def block(job):
    old=old_load(job)
    load=loader(job,False)
    h=load("basis")
    q=h["q"]
    v=h["v"]
    s=old("source")
    role=SPEC["roles"][job[0]]
    mask=pair_mask(TARGET[q],G)
    xq=diff(h["xq"])
    rows=[]
    for r in range(3):
        z=old(f"zero{r}")
        y=np.stack([observed(t,r,q) for t in role["targets"]])
        e=interaction(y-z["expr"])
        for seed,ids in enumerate(DRAWS):
            key=f"p{r}_{seed}_20"
            p=load(key)
            perm=old(key)["perms"]
            omit=TARGET[ids]
            omit=omit[omit>=0]
            ss=np.stack([array(t,"source")[ids] for t in role["sources"]])
            ss[:,:,omit]=0
            ct=np.stack([array(t,"counts")[ids].sum(1) for t in role["sources"]])
            _,w=ridge(ss.mean(0)@v,h["ridge"])
            rest=[]
            for j,t in enumerate(role["targets"]):
                support=array(t,f"support{r}")[ids-620]
                support[:,omit]=0.
                f,_=priors(ss,ct,s["context"],z["context"][j],z["corr"][j],s["b16"])
                f[:,omit]=0.
                residual=(support-f)@v
                rest.append(w@residual[perm])
                np.testing.assert_allclose(rest[-1][0],p["beta"][j,0],atol=1e-11)
            fr=Frame(directions(s["src"],mask,p["ybar"]),mask)
            comp=fr.components(v,fr.remove(e))
            a=.4*(xq@(p["beta"][0]-p["beta"][1])).transpose(1,0,2)
            b=.4*(xq@(rest[0]-rest[1])).transpose(1,0,2)
            first=lowrank_gain(fr,comp,a)
            second=lowrank_gain(fr,comp,b)
            extra=np.stack([a[:,1:101].mean(1),b[:,1:101].mean(1),-a[:,0]],axis=1)
            m=lowrank_gain(fr,comp,extra)
            if seed==0:
                np.testing.assert_allclose(second[:,104],fr.loss(e)-fr.loss(e-b[:,104]@v.T),atol=1e-11)
            rows.append(dict(delta=first[:,0],wrong=first[:,1:101].mean(1),matched=first[:,101:].mean(1),
                             wrong_mean=m[:,0],resid=second[:,1:101].mean(1),strat_resid=second[:,101:].mean(1),
                             resid_mean=m[:,1],swap=m[:,2]))
    return {k:np.stack([r[k] for r in rows]).reshape(3,10,62).mean(0) for k in rows[0]}


def main(workers):
    old_check()
    seal=verify(False)
    d=digest(OUT/"decision.json")
    with ProcessPoolExecutor(max_workers=workers) as pool:
        parts=[]
        for i,x in enumerate(pool.map(block,jobs(False))):
            parts.append(x)
            if (i+1)%5==0:
                print("extra checks",i+1,flush=True)
    a={k:np.stack([p[k] for p in parts]).reshape(6,5,10,62).transpose(0,2,1,3).reshape(6,10,310)
       for k in parts[0]}
    b=Bootstrap()
    rows=[]
    def add(k,x,unit="R",den=None):
        ci=b.interval(x,den)
        row=dict(contrast=k,unit=unit,**ci)
        rows.append(row)
        print(k,*(round(ci[f],6) for f in ("mean","low","high")))
    with np.load(OUT/"measurements.npz") as raw:
        np.testing.assert_allclose(a["delta"],raw["expr"]-raw["fixed40"],atol=1e-11)
        scale=100/raw["null"].mean()
        for k in a:
            if k!="delta":
                add("fixed40_vs_"+k,(a["delta"]-a[k])*scale)
        for k in ("proj","v4","prevlength"):
            add("fixed40_vs_"+k,(raw[k]-raw["fixed40"])*scale)
        for k in ("v4","expr"):
            for m in ("mae","top","signed","coverage","pearson"):
                base=raw[k+"_"+m]
                difference=raw["fixed40_"+m]-base
                add("fixed40_vs_"+k+"_"+m,difference*(1 if m=="pearson" else 100),
                    "percent" if m=="mae" else "delta" if m=="pearson" else "pp",
                    base if m=="mae" else raw["all_energy"] if m=="coverage" else None)
        for k in ("fixed40","length"):
            per=(raw["expr"]-raw[k])*scale
            for line in LINES:
                # Preserve pairs and common support draws after omitting roles having this target.
                group=[i for i,c in enumerate(SPEC["roles"]) if line not in c["targets"]]
                add(k+"_without_target_"+line,per[group])
    check(d==digest(OUT/"decision.json"),"original decision changed")
    np.savez_compressed(OUT/"followup.npz",**a)
    table("followup",rows)
    write(OUT/"followup.json",dict(exploratory=True,original_decision=d,seal=seal,
                                  program=digest(HERE/"followup.py"),seed=SEED,coefficient=.4))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--workers",type=int,default=3)
    main(parser.parse_args().workers)
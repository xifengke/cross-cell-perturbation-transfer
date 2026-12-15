"""Evaluate the post-hoc equal-length control on all queries and fixed negative controls."""
import argparse
import re
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from v6.metrics import observed, directions, interaction, Frame, FullMetrics, lowrank_gain
from v6.case_study import annotation
from .common import (TARGET,SPEC,DRAWS,OUT,old_load,array,csvout,check,jobs,write,digest,HERE,Bootstrap)
from .fit import factor,prior,ridge,loo,weights
from .diagnose import same_length,grid50
from .score import scorer,verify


def matched(xq, beta, g):
    # Batches of 201 assignments. Recalculate the length with each assignment's own labels.
    raw = xq@beta
    return same_length(raw,raw*g[:,None,:])


def contrasts(s,z,h,p,r,role,perm):
    ids = p["ids"]
    omit = TARGET[ids]
    omit = omit[omit>=0]
    ss = np.stack([array(t,"source")[ids] for t in role["sources"]])
    ss[:,:,omit] = 0.
    ct = np.stack([array(t,"counts")[ids].sum(1) for t in role["sources"]])
    v = h["v"]
    hat,w = ridge(ss.mean(0)@v,h["ridge"])
    co = []
    for j,t in enumerate(role["targets"]):
        y = array(t,"support"+str(r))[ids-620]
        y[:,omit] = 0.
        f = prior(s["context"],ss,ct,z["context"][j],z["corr"][j],s["b16"])
        f[:,omit] = 0.
        resid = (y@v)[perm]-f@v
        d,actual = loo(resid,hat)
        a,_ = weights(d,actual)
        g = grid50(d,actual,a)
        co.append(matched(h["xq"]-p["mx"][j],w@resid,g))
    return np.stack(co).transpose(0,2,1,3)


def block(job):
    ri,fi = job
    role = SPEC["roles"][ri]
    load = scorer(job,False)
    old = old_load(job)
    h,s = load("basis"),old("source")
    q = h["q"]
    cols,_ = annotation()
    rows,marker = [],[]
    for r in range(3):
        y = np.stack([observed(t,r,q) for t in role["targets"]])
        test = FullMetrics(y,TARGET[q])
        z = old(f"zero{r}")
        e = interaction(y-z["ab"])
        for seed, ids in enumerate(DRAWS):
            key = f"p{r}_{seed}_20"
            p = load(key)
            check(np.array_equal(p["ids"],ids),"IDs")
            co = contrasts(s,z,h,p,r,role,old(key)["perms"])
            direct = factor(h["xq"],p)
            np.testing.assert_allclose(co[:,:,0],same_length(direct["full"],direct["asym50"]),atol=1e-11)
            frame = Frame(directions(s["src"],test.pm,p["ybar"]),test.pm)
            comp = frame.components(h["v"],frame.remove(e))
            dx = co[0]-co[1]
            change = dx[::2]-dx[1::2]
            val = lowrank_gain(frame,comp,change)
            pred = z["ab"] + p["offset"][:,None,:] + co[:,:,0]@h["v"].T
            score = test.score(pred)
            score.update(gain=val[:,0],wrong=val[:,1:101].mean(1),matched=val[:,101:].mean(1),
                         mean_wrong=lowrank_gain(frame,comp,change[:,1:101].mean(1,keepdims=True))[:,0])
            rows.append(score)
            marker.append((pred[0]-pred[1])[:,cols].mean(1))
    return ({k:np.stack([x[k] for x in rows]).reshape(3,10,62).mean(0) for k in rows[0]},
            np.stack(marker).mean(0))


def main(workers):
    seal = verify(False)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        blocks = []
        for i,b in enumerate(pool.map(block,jobs(False))):
            blocks.append(b)
            if (i+1)%5==0:
                print("equal length checks",i+1,flush=True)
    a = {k:np.stack([p[0][k] for p in blocks]).reshape(6,5,10,62).transpose(0,2,1,3).reshape(6,10,310)
         for k in blocks[0][0]}
    marker = np.stack([p[1] for p in blocks]).reshape(6,620)
    cols,names = annotation()
    pos = np.array([bool(re.fullmatch("RP[LS][0-9]+A?",s)) for s in names[:620]])
    keep = ~np.isin(TARGET[:620],cols)
    bio = marker[:,pos&keep].mean(1)-marker[:,~pos&keep].mean(1)
    with np.load(OUT/"posthoc.npz") as f:
        np.testing.assert_allclose(a["gain"],f["equal"],atol=1e-11)
    np.savez_compressed(OUT/"length.npz",**a,marker=marker)
    boot = Bootstrap()
    records = []
    def add(name,x,unit="R",base=None):
        rec = dict(contrast=name,unit=unit,**boot.interval(x,base))
        records.append(rec)
        print(name,*(round(rec[k],6) for k in ("mean","low","high")))
    with np.load(OUT/"measurements.npz") as f:
        scale = 100/f["null"].mean()
        add("equal_vs_off",a["gain"]*scale)
        for k in ("wrong","matched","mean_wrong"):
            add("equal_vs_"+k,(a["gain"]-a[k])*scale)
        for m in ("v4","off"):
            ref = f[m+"_mae"]
            add("equal_vs_"+m+"_mae",(a["mae"]-ref)*100,"percent",ref)
            for metric in ("top","signed","pearson"):
                change = a[metric]-f[m+"_"+metric]
                add("equal_vs_"+m+"_"+metric,change if metric=="pearson" else 100*change,
                    "delta" if metric=="pearson" else "pp")
    csvout("length",records)
    csvout("length_roles",[dict(targets="+".join(role["targets"]),gain=a["gain"][i].mean()*scale,
                                marker=bio[i]) for i,role in enumerate(SPEC["roles"])])
    write(OUT/"length.json",dict(exploratory=True,seal=seal,implementation=digest(HERE/"check_length.py"),
          posthoc=digest(OUT/"posthoc.json"),decision_before=digest(OUT/"decision.json"),
          full={k:float(a[k].mean()) for k in ("mae","top","signed","pearson","i","d","pair","s")},
          positive_draws=int((a["gain"].mean((0,2))>0).sum())))


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers",type=int,default=3)
    main(parser.parse_args().workers)
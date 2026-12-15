"""Strictly score sealed V6.1 predictions. No access to a fit routine here."""
import argparse
import time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from v6.metrics import (observed,FullMetrics,Frame,directions,pair_mask,interaction,
                        diff,lowrank_gain,reconstruct)
from v6.predict import package
from .common import (TARGET,DRAWS,SPEC,G,old_load,check,verify_old,digest,read,
                     load_npz,WORK,write,jobs,coded,fold_ids)
from .fit import BLOCK,config,factor,METHODS


def trial(pilot):
    return "pilot" if pilot else "all"


def verify(pilot):
    verify_old()
    d=BLOCK/trial(pilot)
    seal=read(d/"seal.json")
    check(read(d/"plan.json")==config(pilot) and seal["plan"]==digest(d/"plan.json"),"bad plan")
    for ri,fi in jobs(pilot):
        k=f"r{ri}f{fi}"
        check(seal["blocks"][k]==digest(d/k/"index.json"),"bad block")
    return digest(d/"seal.json")


def scorer(job,pilot):
    ri,fi=job
    d=BLOCK/trial(pilot)/f"r{ri}f{fi}"
    hashes=read(d/"index.json")
    def load(name):
        p=d/(name+".npz")
        check(hashes[name]==digest(p),"prediction "+name)
        return load_npz(p)
    return load


def contrast(xq,p):
    # Target- and query-independent offsets drop out of the double difference.
    a=p["selected"][0]-p["selected"][1]
    return (diff(xq)@a).transpose(1,0,2)


def evaluate(s,z,h,p,y,full,validate=False):
    sm=full.pm
    refs=directions(s["src"],sm,p["ybar"])
    frame=Frame(refs,sm)
    truth=interaction(y)
    err=truth-interaction(z["ab"])
    out={"null":frame.loss(truth),"baseline":frame.loss(err)}
    xq,v=h["xq"],h["v"]
    coeff=factor(xq,p)
    proj=frame.remove(err)
    comp=frame.components(v,proj)
    ordinary=contrast(xq,p)
    vs=lowrank_gain(frame,comp,ordinary)
    out["wrong"]=vs[:,1:101].mean(1)
    out["matched"]=vs[:,101:].mean(1)
    out["mean_wrong"]=lowrank_gain(frame,comp,ordinary[:,1:101].mean(1,keepdims=True))[:,0]
    out["align"]=2*(ordinary[:,0]*comp[1]).sum(-1)/frame.g
    out["cost"]=out["align"]-vs[:,0]
    for key in METHODS:
        co=interaction(coeff[key])
        out[key]=lowrank_gain(frame,comp,co[:,None,:])[:,0]
        pred=z["ab"]+p["offset"][:,None,:]+coeff[key]@v.T
        if validate:
            direct=out["baseline"]-frame.loss(truth-interaction(pred))
            np.testing.assert_allclose(out[key],direct,atol=1e-11)
        for metric,value in full.score(pred).items():
            out[f"{key}_{metric}"]=value
    np.testing.assert_allclose(vs[:,0],out["select"],atol=1e-11)
    np.testing.assert_allclose(out["off"],0,atol=1e-13)
    ratio=z["context"][:,None,1,:]/np.maximum(s["context"][None,:,1,:],1e-8)
    ext=Frame(directions(s["src"],sm,p["ybar"],ratio),sm)
    for k in ("select","scalar"):
        out["sd_"+k]=ext.loss(err)-ext.loss(err-interaction(coeff[k])@v.T)
    return out


def one(args):
    job,pilot,signature=args
    r,f=job
    key=f"r{r}f{f}"
    outdir=WORK/"scores"/trial(pilot)
    target=outdir/(key+".npz")
    stamp=outdir/(key+".json")
    if stamp.exists():
        prev=read(stamp)
        check(prev["signature"]==signature and digest(target)==prev["sha"],"stale scoring")
        return key,prev["sha"]
    old=old_load(job)
    current=scorer(job,pilot)
    h=current("basis")
    s=old("source")
    q=h["q"]
    check(np.array_equal(q,fold_ids(f)[1][:len(q)]),"fold mismatch")
    s["src"]=s["src"][:,:len(q)]
    targets=SPEC["roles"][r]["targets"]
    scores={}
    gates=[]
    for rot in range(1 if pilot else 3):
        z=old(f"zero{rot}")
        z["ab"]=z["ab"][:,:len(q)]
        y=np.stack([observed(t,rot,q) for t in targets])
        full=FullMetrics(y,TARGET[q])
        for seed in range(1 if pilot else 10):
            p=current(f"p{rot}_{seed}_20")
            check(np.array_equal(p["ids"],DRAWS[seed]),"support IDs")
            out=evaluate(s,z,h,p,y,full,seed==0)
            for k,val in out.items():
                scores.setdefault(k,[]).append(val)
            gates.append(np.column_stack([p["scalar"],p["gate"]]))
    result={k:np.array(t).reshape(1 if pilot else 3,-1,len(q)//2).mean(0) for k,t in scores.items()}
    result["gates"]=np.stack(gates)
    sha=package(target,**result)
    write(stamp,dict(signature=signature,sha=sha))
    return key,sha


def main(pilot,workers):
    seal=verify(pilot)
    sig=dict(seal=seal,code=coded(["score.py"]))
    d=WORK/"scores"/trial(pilot)
    d.mkdir(parents=True,exist_ok=True)
    start=time.time()
    hashes={}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        tasks=[(job,pilot,sig) for job in jobs(pilot)]
        for i,(k,sha) in enumerate(pool.map(one,tasks)):
            hashes[k]=sha
            if (i+1)%5==0 or pilot:
                print("assessed",i+1, round(time.time()-start,1),flush=True)
    write(d/"index.json",dict(files=hashes,signature=sig))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--smoke",action="store_true")
    p.add_argument("--workers",type=int,default=4)
    args=p.parse_args()
    main(args.smoke,args.workers)

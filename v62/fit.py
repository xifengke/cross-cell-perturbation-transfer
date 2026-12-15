"""Fit and seal all coefficients before scoring V6.2."""
import argparse
import time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from .common import (ROOT,WORK,HERE,AUDIT61,AUDIT6,old_check,LOCK,SEED,SPEC,TARGET,DRAWS,
                     METHODS,CONTROLS,REQUIRED,SCALE_TEST,folder,tag,previous,old_load,fold_ids,
                     data_lock,check,write,read,digest,array,jobs,package,fingerprint)
from .model import priors,fit_target


def protocol(smoke):
    return dict(smoke=smoke,anchor6=AUDIT6,anchor61=AUDIT61,folds=LOCK,inputs=data_lock(False),
                code=fingerprint(["common.py","model.py","fit.py","PLAN.md","score.py","summary.py"]),
                methods=list(METHODS),primary="length",paired=list(REQUIRED),sizing=list(SCALE_TEST),
                rotations=1 if smoke else 3,draws=1 if smoke else 10,budget=20,
                random=100,stratified=100,bootstrap=5000,seed=SEED,alpha=50,rank=16)


def run(args):
    job,smoke=args
    ri,fi=job
    dest=folder(smoke)/tag(job)
    dest.mkdir(parents=True,exist_ok=True)
    index=dest/"index.json"
    if index.exists():
        for k,v in read(index).items():
            check(digest(dest/(k+".npz"))==v,"stale "+k)
        return digest(index)
    old=old_load(job)
    parent=previous(job,False)
    s=old("source")
    h=parent("basis")
    tr,q=fold_ids(fi)
    check(np.array_equal(s["q"],q) and np.array_equal(h["q"],q) and np.array_equal(s["train"],tr),"rows")
    q=q[:4] if smoke else q
    v=h["v"]
    np.testing.assert_allclose(v.T@v,np.eye(16),atol=1e-10)
    xq=s["src"][:,:len(q)].mean(0)@v
    np.testing.assert_allclose(xq,h["xq"][:len(q)],atol=1e-12)
    role=SPEC["roles"][ri]
    sources=role["sources"]
    targets=role["targets"]
    saved={"basis":package(dest/"basis.npz",q=q,v=v,ridge=h["ridge"],xq=xq)}
    counts=[array(t,"counts").sum(1) for t in sources]
    src=[array(t,"source") for t in sources]
    for r in range(1 if smoke else 3):
        z=old(f"zero{r}")
        for i in range(2):
            a,b=priors(s["src"][:,:len(q)],s["qcount"][:,:len(q)],s["context"],
                       z["context"][i],z["corr"][i],s["b16"])
            np.testing.assert_allclose(a,z["expr"][i,:len(q)],atol=1e-11)
            np.testing.assert_allclose(b,z["ab"][i,:len(q)],atol=1e-11)
        for j,ids in enumerate(DRAWS[:1] if smoke else DRAWS):
            name=f"p{r}_{j}_20"
            legacy=old(name)
            p=legacy["perms"]
            check(np.array_equal(legacy["ids"],ids) and np.all(ids>=620),"support IDs")
            check(p.shape==(201,20) and np.all(p[1:]!=np.arange(20)) and
                  np.all(p[0]==np.arange(20)) and np.all(np.sort(p)==np.arange(20)),"assignments")
            mask=TARGET[ids]
            mask=mask[mask>=0]
            ss=np.stack([x[ids] for x in src])
            ct=np.stack([x[ids] for x in counts])
            fits=[]
            for t,line in enumerate(targets):
                y=array(line,f"support{r}")[ids-620]
                fits.append(fit_target(ss,ct,s["context"],z["context"][t],z["corr"][t],s["b16"],
                                       v,h["ridge"],y,mask,p))
            out={k:np.stack([d[k] for d in fits]) for k in fits[0]}
            np.testing.assert_allclose(out["ybar"],legacy["mean"],atol=1.e-12)
            np.testing.assert_allclose(out["ybar"]-out["py"],parent(name)["offset"],atol=1.e-11)
            saved[name]=package(dest/(name+".npz"),ids=ids,**out)
    write(index,saved)
    return digest(index)


def main(smoke,workers):
    old_check()
    data_lock(True)
    dest=folder(smoke)
    plan=protocol(smoke)
    path=dest/"protocol.json"
    if path.exists():
        check(read(path)==plan,"changed protocol, use a separate work directory")
    else:
        write(path,plan)
    blocks={}
    start=time.time()
    todo=jobs(smoke)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i,(job,key) in enumerate(zip(todo,pool.map(run,[(x,smoke) for x in todo]))):
            blocks[tag(job)]=key
            if smoke or (i+1)%5==0:
                print("sealed",i+1,round(time.time()-start,1),flush=True)
    commit=dict(protocol=digest(path),blocks=blocks)
    output=dest/"seal.json"
    if output.exists():
        check(read(output)==commit,"changed predictions")
    else:
        write(output,commit)
    print("prediction seal",digest(output),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--smoke",action="store_true")
    parser.add_argument("--workers",type=int,default=3)
    args=parser.parse_args()
    main(args.smoke,args.workers)
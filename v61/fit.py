"""V6.1 fitting. No target query outcomes or other target's support in a fit."""
import argparse
import time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from v6.model import basis
from v6.predict import direct,weighted,package
from .common import (HERE,OUT,WORK,G,DRAWS,SEED,ANCHOR,IDS,TARGET,SPEC,array,check,
                     write,read,digest,verify_old,jobs,coded,old_load,fold_ids)

K=16
BLOCK=WORK/"predictions"
METHODS=("off","full","scalar","select","equal_norm","shuffle","asym2","asym50")
CODE=("common.py","fit.py","PLAN.md")


def ridge(x,penalty):
    """Support smoother and factor for centered query coefficients."""
    n=len(x)
    xc=x-x.mean(0)
    w=np.linalg.solve(xc.T@xc+np.eye(x.shape[1])*penalty,xc.T)
    return xc@w+1/n,w


def loo(z,h):
    """Deleted prediction vs the mean of the OTHER n-1 examples, including intercept."""
    d=1-np.diag(h)
    check(d.min()>1e-10,"invalid leave-one-out leverage")
    truth=(z-z.mean(-2,keepdims=True))*(len(h)/(len(h)-1))
    return truth-(z-h@z)/d[:,None],truth


def weights(d,t):
    e=(d*d).sum(-2)
    c=(d*t).sum(-2)
    avg=e.mean(-1,keepdims=True)
    a=np.clip(c.sum(-1,keepdims=True)/np.maximum(e.sum(-1,keepdims=True),1e-24),0,1)
    w=np.clip((c+avg*a)/np.maximum(e+avg,1e-24),0,1)
    return a,w


def asym(d,t,a,factor):
    grid=np.linspace(0.,1.,21)[:,None,None]
    pred=grid*d
    val=(((pred-t)**2)*np.where(abs(pred)>abs(t),factor,1.)).sum(1)
    val+=np.mean(np.sum(d*d,axis=0))*(grid[:,:,0]-a)**2
    return np.argmin(val,axis=0)/20.


def learn(x,yv,fv,penalty,perm,shuffle):
    """First fit is correct, then 100 unrestricted and 100 stratified mismatches."""
    h,w=ridge(x,penalty)
    z=yv[perm]-fv
    d,t=loo(z,h)
    a,g=weights(d,t)
    beta=w@z
    first=beta[0]
    b=g[0]
    return dict(beta=first,scalar=a[0,0],gate=b,
                selected=beta*g[:,None,:],shuffled=first*b[shuffle],
                asym2=first*asym(d[0],t[0],a[0],2),
                asym50=first*asym(d[0],t[0],a[0],50),
                evidence=(d[0]**2).sum(0),alignment=(d[0]*t[0]).sum(0))


def prior(states,ss,counts,context,sim,b16):
    # Same formula as v6.predict.blank_context for the frozen A+B prior.
    weight=weighted(sim,counts)
    mix=np.einsum("ij,ijg->jg",weight,ss)
    gain=np.sqrt(np.clip((context[0]+.05)/(weight.T@states[:,0]+.05),.25,4))
    return (.1*mix+.55*(mix@b16)@b16.T)*gain


def fit_one(ss,counts,states,context,sim,b16,y,v,mask,penalty,perm,shuffle):
    f=prior(states,ss,counts,context,sim,b16)
    f[:,mask]=0
    y=y.copy()
    y[:,mask]=0
    x=ss.mean(0)@v
    params=learn(x,y@v,f@v,penalty,perm,shuffle)
    return dict(params,offset=y.mean(0)-f.mean(0),ybar=y.mean(0),mx=x.mean(0))


def factor(xq,p):
    """Compact per-target predictions in the orthonormal output basis."""
    x=xq[None,:,:]-p["mx"][:,None,:]
    full=x@p["beta"]
    select=x@p["selected"][:,0]
    length=np.linalg.norm(select,axis=-1,keepdims=True)
    scale=length/np.maximum(np.linalg.norm(full,axis=-1,keepdims=True),1e-25)
    return dict(off=np.zeros_like(full),full=full,scalar=full*p["scalar"][:,None,None],
                select=select,equal_norm=full*scale,shuffle=x@p["shuffled"],
                asym2=x@p["asym2"],asym50=x@p["asym50"])


def run(job,pilot):
    ri,fold=job
    train,q=fold_ids(fold)
    location=BLOCK/("pilot" if pilot else "all")/f"r{ri}f{fold}"
    location.mkdir(exist_ok=True,parents=True)
    if (location/"index.json").exists():
        for f,h in read(location/"index.json").items():
            check(digest(location/(f+".npz"))==h,"stale result")
        return digest(location/"index.json")
    targets=SPEC["roles"][ri]["targets"]
    sources=SPEC["roles"][ri]["sources"]
    load=old_load(job)
    s=load("source")
    check(np.array_equal(s["q"],q) and np.array_equal(s["train"],train),"wrong rows")
    src=[array(line,"source") for line in sources]
    counts=[array(line,"counts") for line in sources]
    mu=direct(np.stack([a[train] for a in src]),train).mean(0)
    v=basis(mu,K)
    check(np.max(abs(v.T@v-np.eye(K)))<1e-9,"basis")
    lam=float(20*(mu@v).var(0).mean())
    check(lam>0,"ridge penalty")
    ix=np.arange(4 if pilot else len(q))
    xq=s["src"][:,ix].mean(0)@v
    hashes={}
    hashes["basis"]=package(location/"basis.npz",v=v,ridge=lam,xq=xq,q=q[ix])
    for r in range(1 if pilot else 3):
        zero=load(f"zero{r}")
        # Recheck the sealed prior on the very same allowed query inputs.
        for j in (0,1):
            f=prior(s["context"],s["src"][:,ix],s["qcount"][:,ix],zero["context"][j],
                    zero["corr"][j],s["b16"])
            np.testing.assert_allclose(f,zero["ab"][j,ix],atol=1e-11)
        for seed in range(1 if pilot else 10):
            ids=DRAWS[seed]
            key=f"p{r}_{seed}_20"
            old=load(key)
            perm=old["perms"]
            check(np.array_equal(ids,old["ids"]) and perm.shape==(201,20),"support")
            check(np.array_equal(perm[0],np.arange(20)) and (perm[1:]!=perm[0]).all(),"perms")
            shuffle=np.random.default_rng(SEED+100*ri+10*fold+seed).permutation(K)
            mask=TARGET[ids]
            mask=mask[mask>=0]
            ss=np.stack([a[ids] for a in src])
            ss[:,:,mask]=0
            ct=np.stack([a[ids].sum(1) for a in counts])
            fits=[]
            for j,t in enumerate(targets):
                y=array(t,"support"+str(r))[ids-620]
                ft=fit_one(ss,ct,s["context"],zero["context"][j],zero["corr"][j],
                           s["b16"],y,v,mask,lam,perm,shuffle)
                np.testing.assert_allclose(ft["ybar"],old["mean"][j],atol=1e-12)
                fits.append(ft)
            p={k:np.array([z[k] for z in fits]) for k in fits[0]}
            check(np.allclose(p["mx"][0],p["mx"][1]),"unequal paired sources")
            hashes[key]=package(location/(key+".npz"),ids=ids,**p)
    write(location/"index.json",hashes)
    return digest(location/"index.json")

def config(pilot):
    return dict(exploratory=True,anchor=ANCHOR,code=coded(CODE),smoke=pilot,
                structure=digest(OUT/"structure.csv"),protocol=read(OUT/"structure_plan.json")["implementation"],
                k=K,alpha=1,seed=SEED,primary="select",comparator="scalar",
                required=["off","wrong","equal_norm"],methods=list(METHODS),
                folds=5,roles=6,rotations=3,draws=10,support=20,reps=100)


def main(pilot,workers):
    verify_old()
    d=BLOCK/("pilot" if pilot else "all")
    plan=d/"plan.json"
    lock=config(pilot)
    if plan.exists():
        check(read(plan)==lock,"changed run, choose a different cache")
    else:
        write(plan,lock)
    start=time.time()
    todo=jobs(pilot)
    hashes={}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i,((r,f),sha) in enumerate(zip(todo,pool.map(lambda j:run(j,pilot),todo))):
            hashes[f"r{r}f{f}"]=sha
            if (i+1)%5==0:
                print("sealed",i+1,round(time.time()-start,2),flush=True)
    write(d/"seal.json",dict(plan=digest(plan),blocks=hashes))
    print("seal",digest(d/"seal.json"),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--smoke",action="store_true")
    p.add_argument("--workers",type=int,default=3)
    args=p.parse_args()
    main(args.smoke,args.workers)

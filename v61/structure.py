"""Energy in disjoint validation thirds. The selector never sees its two validation panels."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from v6.metrics import Frame,pair_mask,directions
from v6.model import basis
from v6.predict import direct
from .common import (WORK,OUT,HERE,SEED,SPEC,G,TARGET,IDS,DRAWS,LINES,read,write,
                     check,digest,verify_old,old_load,csvout,load_npz,array,jobs,Bootstrap)

GENE_K=(50,200,1000)
RANKS=(4,16,64)


def cross_terms(panels):
    # Rotate selection roles. Product of the two OTHER thirds for each coordinate.
    return np.roll(panels,1,axis=0)*np.roll(panels,-1,axis=0)


def selected(panels,ks):
    which=np.argpartition(-np.abs(panels),[k-1 for k in ks],axis=2)
    prod=cross_terms(panels)
    return [np.take_along_axis(prod,which[:,:,:k],axis=2).sum(2).mean(0) for k in ks]


def projected_scores(frame,v,z):
    # Gram-Schmidt in source order after projection; each prefix is a nested space.
    gram,_=frame.components(v,z[0])
    chol=np.linalg.cholesky(gram)
    raw=(z@v).transpose(1,2,0)
    return np.linalg.solve(chol,raw).transpose(2,0,1)


def shuffled(v,ctx,rng):
    # Shuffle entire rows in matched strata using SOURCE means and SD only.
    ix=np.arange(len(v))
    for bb in np.array_split(np.argsort(ctx[:,0].mean(0),kind="stable"),16):
        for sub in np.array_split(bb[np.argsort(ctx[:,1].mean(0)[bb],kind="stable")],8):
            ix[sub]=rng.permutation(sub)
    return v[ix]


def measure(job):
    ri,fold=job
    targets=SPEC["roles"][ri]["targets"]
    sources=SPEC["roles"][ri]["sources"]
    s=old_load(job)("source")
    q,tr=s["q"],s["train"]
    mask=pair_mask(TARGET[q],G)
    train=direct(np.stack([array(line,"source")[tr] for line in sources]),tr)
    v=basis(train.mean(0),64)
    check(np.min(np.linalg.svd(v[:,:4].T@s["v"],compute_uv=False))>.999999,"subspace")
    v0=shuffled(v,s["context"],np.random.default_rng(SEED+100*ri+fold))
    yc,ok=[],[]
    for t in targets:
        data=load_npz(WORK/(t+".npz"))
        yc.append(data["y"][:,q])
        ok.append(data["valid"][q])
    valid=np.logical_and(*ok).reshape(-1,2).all(1)
    support=[array(t,"support3") for t in targets]
    d=yc[0]-yc[1]
    raw=(d[:,::2]-d[:,1::2])*mask
    rows=[]
    for ids in DRAWS:
        y=np.array([a[ids-620] for a in support])
        ix=TARGET[ids]
        y[:,:,ix[ix>=0]]=0
        refs=directions(s["src"],mask,y.mean(1))
        f=Frame(refs,mask)
        z=np.stack([f.remove(a) for a in raw])
        out={"total":cross_terms(z).sum(2).mean(0),"raw":cross_terms(raw).sum(2).mean(0)}
        for label,data in (("genes",z),("rawgenes",raw)):
            for k,val in zip(GENE_K,selected(data,GENE_K)):
                out[label+str(k)]=val
        for label,w in (("pc",v),("shuffle",v0)):
            coords=projected_scores(f,w,z)
            prod=cross_terms(coords).mean(0)
            for k in RANKS:
                out[label+str(k)]=prod[:,:k].sum(1)
            for k,val in zip((4,16),selected(coords,(4,16))):
                out[label+"_adaptive"+str(k)]=val
        out={k:n*valid/f.g for k,n in out.items()}
        out["valid"]=valid
        rows.append(out)
    return {k:np.stack([a[k] for a in rows]) for k in rows[0]}


def main(workers):
    verify_old()
    for line in LINES:
        meta=read(WORK/(line+".json"))
        check(meta["hash"]==digest(WORK/(line+".npz")) and
              meta["code"]==digest(HERE/"thirds.py"),"stale thirds")
    OUT.mkdir(exist_ok=True,parents=True)
    write(OUT/"structure_plan.json",dict(seed=SEED,ranking=list(GENE_K),ranks=list(RANKS),
          splits="one selects, two measure, cycle roles",reference="6 directions with support mean",
          exclude="pair only when either target cannot supply 3 disjoint cells",
          implementation=digest(__file__),data=[read(WORK/(l+".json")) for l in LINES]))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        parts=[]
        for i,block in enumerate(pool.map(measure,jobs(False))):
            parts.append(block)
            if i%5==4:
                print("blocks",i+1,flush=True)
    a={k:np.array([p[k] for p in parts]).reshape(6,5,10,62).transpose(0,2,1,3).reshape(6,10,310)
       for k in parts[0]}
    np.savez_compressed(OUT/"structure_scores.npz",**a)
    print("valid per role",a["valid"][:,0].sum(1))
    b=Bootstrap()
    vals=[]
    for k in a:
        den="raw" if k.startswith("rawgenes") else "total"
        if k=="valid":
            continue
        value=a[k]*100
        if k in ("total","raw"):
            den="valid"
            value=a[k]
        iv=b.interval(value,a[den].astype(float))
        vals.append(dict(measure=k,denominator=den,**iv))
        print(k,*(round(iv[t],6) for t in ("mean","low","high")))
    for k in RANKS:
        iv=b.interval((a["pc"+str(k)]-a["shuffle"+str(k)])*100,a["total"])
        vals.append(dict(measure="pc_minus_shuffle"+str(k),denominator="total",**iv))
    csvout("structure",vals)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--workers",type=int,default=3)
    main(cli.parse_args().workers)

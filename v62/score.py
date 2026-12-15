"""Score V6.2 only after sealing every prediction. Outcome panels stay here."""
import time
import argparse
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from v6.metrics import (FullMetrics,observed,Frame,top,directions,interaction,lowrank_gain,reconstruct)
from v6.score import get_halves,repeat_measure
from v6.case_study import annotation
from .common import (SPEC,G,DRAWS,TARGET,METHODS,old_check,old_load,folder,tag,jobs,check,
                     write,read,digest,fold_ids,load_npz,package,data_lock)
from .fit import protocol
from .model import coefficients,bases


def verify(smoke):
    d=folder(smoke)
    seal=read(d/"seal.json")
    check(seal["protocol"]==digest(d/"protocol.json") and read(d/"protocol.json")==protocol(smoke),"protocol")
    for job in jobs(smoke):
        name=tag(job)
        check(seal["blocks"][name]==digest(d/name/"index.json"),name)
    return digest(d/"seal.json")


def loader(job,smoke):
    d=folder(smoke)/tag(job)
    index=read(d/"index.json")
    def get(name):
        path=d/(name+".npz")
        check(digest(path)==index[name],"changed "+name)
        return load_npz(path)
    return get


def crosspanels(targets,q,nrot):
    # Both scoring control thirds are disjoint from the third used by this fit.
    out=np.empty((nrot,len(targets),len(q),G))
    for t,line in enumerate(targets):
        for i in range(0,len(q),10):
            h=get_halves(line,q[i:i+10])
            for r in range(nrot):
                a,b=repeat_measure(h,r)
                out[r,t,i:i+10]=np.einsum("qsg,qsg->qg",a,b)/a.shape[1]
                del a,b
            del h
    return out


def per_pair(x):
    return x.reshape(2,-1,2).mean((0,2))


def captured(pred,metric,cross):
    # The selector only reads predictions. The product is averaged across all 20 splits.
    ix=top(pred*metric.mask)
    return per_pair(np.take_along_axis(cross,ix,axis=-1).sum(-1)/metric.n)


def evaluate(s,z,b,p,old,metric,truth,cross,cols,validate=False):
    mask=metric.pm
    fr=Frame(directions(s["src"],mask,p["ybar"]),mask)
    real=interaction(truth)
    remain=real-interaction(z["expr"])
    err=fr.loss(remain)
    comp=fr.components(b["v"],fr.remove(remain))
    allco,c,scale=coefficients(b["xq"],p)
    c["length"]=allco[:,0]
    # 201 assignments by query by component, then paired by adjacent query.
    diff=allco[0]-allco[1]
    changes=(diff[:,::2]-diff[:,1::2]).transpose(1,0,2)
    gains=lowrank_gain(fr,comp,changes)
    out=dict(null=fr.loss(real),wrong=err-gains[:,1:101].mean(1),
             matched=err-gains[:,101:].mean(1),
             meanwrong=err-lowrank_gain(fr,comp,changes[:,1:101].mean(1,keepdims=True))[:,0],
             all_energy=per_pair((cross*metric.mask).sum(-1)/metric.n))
    out["alignment"]=2*(changes[:,0]*comp[1]).sum(-1)/fr.g
    out["cost"]=out["alignment"]-gains[:,0]
    base=bases(z,p)
    out["scale"]=per_pair(scale)
    out["pool_scale"]=np.full(len(mask),p["pooled"].mean())
    out["gate"]=np.full(len(mask),p["g"][:,0].mean())
    ratio=z["context"][:,None,1,:]/np.maximum(s["context"][None,:,1,:],1.e-8)
    ext=Frame(directions(s["src"],mask,p["ybar"],ratio),mask)
    out["ext_expr"]=ext.loss(remain)
    if validate:
        for k in (0,1,99,101,200):
            np.testing.assert_allclose(fr.loss(remain-changes[:,k]@b["v"].T),err-gains[:,k],atol=1e-11)
    marker=[(truth[0]-truth[1])[:,cols]]
    for k in METHODS:
        if k=="v4":
            pred=reconstruct(s,old,z,"v4")
        elif k in base:
            pred=base[k]
        else:
            pred=base["expr"]+c[k]@b["v"].T
        out[k]=fr.loss(real-interaction(pred))
        if k=="length":
            out["ext_length"]=ext.loss(real-interaction(pred))
        for key,val in metric.score(pred).items():
            out[k+"_"+key]=val
        out[k+"_coverage"]=captured(pred,metric,cross)
        marker.append((pred[0]-pred[1])[:,cols])
    np.testing.assert_allclose(out["expr"],err,atol=1.e-11)
    np.testing.assert_allclose(out["length"],err-gains[:,0],atol=1.e-11)
    np.testing.assert_allclose(out["v4"],out["null"],atol=1.e-11)
    return out,np.stack(marker)


def block(args):
    job,smoke,seal,cols=args
    ri,fi=job
    name=tag(job)
    d=folder(smoke)/"scores"
    path=d/(name+".npz")
    stamp=d/(name+".json")
    if stamp.exists():
        m=read(stamp)
        check(m["seal"]==seal and m["score"]==digest(path),"stale score")
        return m["score"]
    old=old_load(job)
    get=loader(job,smoke)
    h=get("basis")
    q=h["q"]
    check(np.array_equal(q,fold_ids(fi)[1][:len(q)]),"fold")
    s=old("source")
    s["src"]=s["src"][:,:len(q)]
    targets=SPEC["roles"][ri]["targets"]
    nrot=1 if smoke else 3
    panels=crosspanels(targets,q,nrot)
    rows,markers=[],[]
    for r in range(nrot):
        z=old(f"zero{r}")
        for k in ("expr","ab","v4"):
            z[k]=z[k][:,:len(q)]
        y=np.stack([observed(t,r,q) for t in targets])
        metric=FullMetrics(y,TARGET[q])
        for j in range(1 if smoke else 10):
            key=f"p{r}_{j}_20"
            p=get(key)
            check(np.array_equal(p["ids"],DRAWS[j]),"support")
            row,m=evaluate(s,z,h,p,old(key),metric,y,panels[r],cols,j==0)
            rows.append(row)
            markers.append(m)
    out={k:np.stack([x[k] for x in rows]).reshape(nrot,-1,len(q)//2).mean(0) for k in rows[0]}
    sha=package(path,**out,markers=np.stack(markers).mean(0))
    write(stamp,dict(seal=seal,score=sha))
    return sha


def main(smoke,workers):
    old_check()
    data_lock(True)
    seal=verify(smoke)
    d=folder(smoke)/"scores"
    d.mkdir(exist_ok=True,parents=True)
    cols,_=annotation()
    files={}
    todo=jobs(smoke)
    start=time.time()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        tasks=[(job,smoke,seal,cols) for job in todo]
        for i,(job,h) in enumerate(zip(todo,pool.map(block,tasks))):
            files[tag(job)]=h
            if smoke or (i+1)%5==0:
                print("assessed",i+1,round(time.time()-start,1),flush=True)
    write(d/"index.json",dict(seal=seal,files=files))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--smoke",action="store_true")
    parser.add_argument("--workers",type=int,default=4)
    args=parser.parse_args()
    main(args.smoke,args.workers)
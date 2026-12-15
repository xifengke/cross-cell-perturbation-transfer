"""Recompute one real pair in full gene space with explicit deleted-row fits and SVD."""
import numpy as np
from v61.metrics_aux import literal_observation
from .common import (G,OUT,DRAWS,TARGET,SPEC,folder,array,old_load,check,read,write,digest)
from .score import loader,verify


def literal_beta(x,resid,penalty):
    d=[]; t=[]
    for k in range(len(x)):
        xx=np.delete(x,k,axis=0)
        zz=np.delete(resid,k,axis=1)
        cen=xx-xx.mean(0)
        w=np.linalg.solve(cen.T@cen+np.eye(x.shape[1])*penalty,cen.T)
        d.append(((x[k]-xx.mean(0))@w)@(zz-zz.mean(1,keepdims=True)))
        t.append(resid[:,k]-zz.mean(1))
    d=np.stack(d,axis=1)
    t=np.stack(t,axis=1)
    power=(d*d).sum((1,2))
    prior=((d*t).sum((1,2))/np.maximum(power,1.e-24)).clip(0.,1.)
    grid=np.linspace(0.,1.,21)
    costs=[]
    for q in grid:
        delta=t-q*d
        value=delta**2
        value[np.abs(q*d)>np.abs(t)]*=50
        costs.append(value.sum(axis=1)+(power/d.shape[-1]*(q-prior)**2)[:,None])
    gates=grid[np.argmin(np.stack(costs),axis=0)]
    xc=x-x.mean(0)
    b=np.linalg.solve(xc.T@xc+penalty*np.eye(x.shape[1]),xc.T@(resid-resid.mean(1,keepdims=True)))
    return b,gates


def coverage(line,r,ids,pred):
    vals=[]
    for i,q in enumerate(ids):
        kept=np.flatnonzero(np.arange(G)!=TARGET[q])
        chosen=kept[np.argsort(-abs(pred[i,kept]),kind="stable")[:50]]
        ct=array(line,"counts")[q]
        h=array(line,"half_n")[q]
        whole=array(line,"case")[q,chosen]
        half=array(line,"half")[q][:,chosen].astype(float)
        ctrl=array(line,"control")
        ca=ctrl[1+(r+1)%3][:,chosen]
        cb=ctrl[1+(r+2)%3][:,chosen]
        products=[]
        for s in range(len(h)):
            a=half[s]-np.average(ca,axis=0,weights=h[s])
            b=(whole*ct.sum()-half[s]*h[s].sum())/(ct-h[s]).sum()
            b-=np.average(cb,axis=0,weights=ct-h[s])
            products.append(a@b)
        vals.append(np.mean(products)/len(kept))
    return np.mean(vals)


def literal():
    seal=verify(False)
    job=(0,0)
    old=old_load(job)
    get=loader(job,False)
    s=old("source")
    h=get("basis")
    q=h["q"][:2]
    role=SPEC["roles"][0]
    v=h["v"]
    ids=DRAWS[0]
    mask=TARGET[ids]
    mask=mask[mask>=0]
    src=np.stack([array(t,"source")[ids] for t in role["sources"]])
    src[:,:,mask]=0
    x=src.mean(0)@v
    xq=s["src"][:,:2].mean(0)@v-x.mean(0)
    ct=np.stack([array(t,"counts")[ids].sum(1) for t in role["sources"]])
    kept=~np.isin(np.arange(G),TARGET[q])
    results=[]
    peak=0.
    for r in range(3):
        key=f"p{r}_0_20"
        p=get(key)
        perm=old(key)["perms"]
        z=old(f"zero{r}")
        delta=[]; means=[]; cap=[]; errors=[]
        for j,t in enumerate(role["targets"]):
            y=array(t,"support"+str(r))[ids-620]
            y[:,mask]=0.
            w=np.exp(8*z["corr"][j,:,None])*np.sqrt(ct/np.median(ct,axis=0)).clip(.5,2.)
            w/=w.sum(0)
            mix=w[0,:,None]*src[0]+w[1,:,None]*src[1]
            adj=(z["context"][j,0]+.05)/(w.T@s["context"][:,0]+.05)
            f=.30*mix*np.sqrt(np.clip(adj,.25,4.))
            b,g=literal_beta(x,(y@v)[perm]-f@v,h["ridge"])
            peak=max(peak,np.max(abs(b-p["beta"][j])),np.max(abs(g-p["g"][j])))
            raw=xq@b
            matched=raw*g[:,None,:]
            dy=raw@v.T
            dy*=np.linalg.norm(matched@v.T,axis=2,keepdims=True)/np.maximum(
                    np.linalg.norm(dy,axis=2,keepdims=True),1.e-24)
            base=z["expr"][j,:2]+(y-f).mean(0)
            delta.append(dy)
            means.append(y.mean(0))
            errors.append(literal_observation(t,r,q)-base)
            cap.append(coverage(t,r,q,base+dy[0]))
        ref=np.vstack([s["src"][:,:2].reshape(4,G),means])[:,kept]
        _,singval,vt=np.linalg.svd(ref,full_matrices=False)
        directions=vt[singval>singval[0]*1.e-10]
        def loss(vectors):
            a=vectors[...,kept]
            z=a-(a@directions.T)@directions
            return (z*z).mean(axis=-1)
        truth=errors[0]-errors[1]
        err=truth[0]-truth[1]
        dd=delta[0]-delta[1]
        change=dd[:,0]-dd[:,1]
        mse=loss(err-change)
        results.append([loss(err),mse[0],mse[1:101].mean(),mse[101:].mean(),
                        loss(err-change[1:101].mean(0)),np.mean(cap)])
    names=["expr","length","wrong","matched","meanwrong","length_coverage"]
    folder0=folder(False)/"scores"
    with np.load(folder0/"r0f0.npz") as a:
        expected=[a[k][0,0] for k in names]
    errors=np.abs(np.mean(results,axis=0)-expected)
    check(peak<1.e-9 and max(errors)<1.e-11,"independent replay mismatch")
    return dict(seal=seal,coefficient_error=float(peak),metric_errors=dict(zip(names,errors)),
                pair="r0f0, first two queries, first support draw",rotations=3,assignments=201)


if __name__=="__main__":
    result=literal()
    print(result)
    write(OUT/"verification.json",result)
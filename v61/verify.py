"""Independent literal 19-of-20 reconstruction and projected error check on a real block."""
import numpy as np
from .common import (G,TARGET,SPEC,WORK,OUT,HERE,ROOT,OLD,DRAWS,LINES,IDS,verify_old,
                     read,digest,write,old_load,array,check,coded)
from .score import scorer,verify
from .metrics_aux import literal_observation


def calculation():
    verify(False)
    old=old_load((0,0))
    s=old("source")
    load=scorer((0,0),False)
    info=load("basis")
    v=info["v"]
    names=SPEC["roles"][0]
    q=s["q"][:2]
    ids=DRAWS[0]
    skip=TARGET[ids]
    skip=skip[skip>=0]
    ss=np.stack([array(c,"source")[ids] for c in names["sources"]])
    counts=np.stack([array(c,"counts")[ids].sum(1) for c in names["sources"]])
    ss[:,:,skip]=0
    x=ss.mean(0)@v
    query=s["src"][:,:2].mean(0)@v-x.mean(0)
    mask=~np.isin(np.arange(G),TARGET[q])
    output=[]
    maxerr=0.
    for r in range(3):
        z=old("zero"+str(r))
        p=load(f"p{r}_0_20")
        perm=old(f"p{r}_0_20")["perms"]
        actual=[]
        pred=[]
        for t,line in enumerate(names["targets"]):
            actual.append(literal_observation(line,r,q))
            y=array(line,"support"+str(r))[ids-620]
            y[:,skip]=0
            alpha=np.exp(z["corr"][t]*8)
            probs=alpha[:,None]*np.clip(np.sqrt(counts/np.median(counts,axis=0)),.5,2.)
            a=probs/probs.sum(0)
            avg=ss[0]*a[0,:,None]+ss[1]*a[1,:,None]
            ratio=(z["context"][t,0]+.05)/(a.T@s["context"][:,0]+.05)
            f=(.10*avg+.55*(avg@s["b16"])@s["b16"].T)*np.sqrt(ratio.clip(.25,4))
            f[:,skip]=0
            zz=(y@v)[perm]-f@v
            num=np.zeros((len(perm),16))
            energy=np.zeros_like(num)
            for i in range(20):
                xx=np.delete(x,i,axis=0)
                yy=np.delete(zz,i,axis=1)
                xc=xx-xx.mean(0)
                kernel=np.linalg.solve(xc.T@xc+info["ridge"]*np.eye(16),xc.T)
                delta=((x[i]-xx.mean(0))@kernel)@yy
                truth=zz[:,i]-yy.mean(1)
                num+=delta*truth
                energy+=delta**2
            a=(num.sum(1)/np.maximum(energy.sum(1),1e-24)).clip(0,1)
            prior=energy.mean(1)[:,None]
            g=((num+prior*a[:,None])/np.maximum(energy+prior,1e-24)).clip(0,1)
            xc=x-x.mean(0)
            b=np.linalg.solve(xc.T@xc+info["ridge"]*np.eye(16),xc.T)@zz
            delta=(query@(b*g[:,None,:]))@v.T
            maxerr=max(maxerr,float(np.max(np.abs(b*g[:,None,:]-p["selected"][t]))))
            pred.append(delta)
        rows=np.vstack([s["src"][:,:2].reshape(4,G),p["ybar"]])[:,mask]
        _,vals,w=np.linalg.svd(rows,full_matrices=False)
        basis=w[vals>vals[0]*1e-10]
        def loss(e):
            j=e[...,mask]
            return ((j-(j@basis.T)@basis)**2).mean(-1)
        err=(actual[0]-actual[1])-(z["ab"][0,:2]-z["ab"][1,:2])
        error=err[0]-err[1]
        delta=pred[0]-pred[1]
        improvement=loss(error)-loss(error-delta[:,0]+delta[:,1])
        output.append([improvement[0],improvement[1:101].mean(),improvement[101:].mean()])
    with np.load(WORK/"scores/all/r0f0.npz") as f:
        ref=[f[k][0,0] for k in ["select","wrong","matched"]]
    err=float(np.max(abs(np.mean(output,0)-ref)))
    print("max coefficient and score errors",maxerr,err)
    check(maxerr<1e-9 and err<1e-11,"literal replay")
    return dict(max_coefficient_error=maxerr,max_score_error=err,job="r0f0, draw 0, first pair, 3 rotations",
                permutations_per_rotation=201)


if __name__=="__main__":
    verify_old()
    write(OUT/"verification.json",calculation())

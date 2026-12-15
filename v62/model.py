"""V6.2 fits use one target at a time. Targets' query measurements never enter."""
import numpy as np
from v6.predict import weighted
from v61.fit import ridge,loo,weights
from v61.diagnose import grid50


def norm(x):
    return np.sqrt(np.sum(x*x,axis=-1,keepdims=True))


def ratio(numer,denom):
    return np.divide(numer,denom,out=np.zeros_like(numer),where=denom>0)


def resize(original,reference):
    return original*ratio(norm(reference),norm(original))


def priors(src,counts,states,context,sim,basis):
    w=weighted(sim,counts)
    x=np.einsum("ij,ijg->jg",w,src)
    gain=np.sqrt(np.clip((context[0]+.05)/(w.T@states[:,0]+.05),.25,4.))
    return .3*x*gain,(.1*x+.55*(x@basis)@basis.T)*gain


def calibrate(x,y,f,lam,perms):
    h,w=ridge(x,lam)
    z=y[perms]-f
    d,t=loo(z,h)
    a,_=weights(d,t)
    g=grid50(d,t,a)
    base=d[0]
    pooled=ratio(np.linalg.norm(base*g[0]),np.linalg.norm(base))
    return w@z,g,pooled


def fit_target(src,ct,states,context,sim,basis,v,lam,y,mask,perms):
    src=src.copy()
    src[:,:,mask]=0.
    y=y.copy()
    y[:,mask]=0.
    e,p=priors(src,ct,states,context,sim,basis)
    e[:,mask]=0.
    p[:,mask]=0.
    x=src.mean(0)@v
    beta,g,pooled=calibrate(x,y@v,e@v,lam,perms)
    return dict(beta=beta,g=g,pooled=pooled,center=x.mean(0),
                ey=e.mean(0),py=p.mean(0),ybar=y.mean(0))


def coefficients(xq,p):
    # [target, assignment, query, direction]. Length depends on query inputs, never on labels.
    x=xq[None,:,:]-p["center"][:,None,:]
    raw=x[:,None]@p["beta"]
    direct=raw*p["g"][:,:,None,:]
    scale=ratio(norm(direct),norm(raw))
    return raw*scale,dict(raw=raw[:,0],fixed40=.4*raw[:,0],pooled=raw[:,0]*p["pooled"][:,None,None],
                          direct=direct[:,0]),scale[:,0,:,0]


def bases(z,p):
    e=z["expr"]-p["ey"][:,None,:]
    u=z["ab"]-p["py"][:,None,:]
    avg=p["ybar"][:,None,:]
    return dict(expr=avg+e,proj=avg+u,e_dir_p_len=avg+resize(e,u),p_dir_e_len=avg+resize(u,e))
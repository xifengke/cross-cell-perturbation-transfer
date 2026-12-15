"""Metrics for frozen predictions. Assessment only, no hyperparameter selection."""
import numpy as np
from .model import paired_projection
from .protocol import G, TARGET, array, check


def load_npz(path):
    with np.load(path) as z:
        return {k:z[k] for k in z.files}


def observed(line,r,q,no_small=False):
    cols = [1+(r+1)%3,1+(r+2)%3]
    n = array(line,"control_n")[cols]
    pooled = (array(line,"control")[cols]*n[:,:,None]).sum(0)/n.sum(0)[:,None]
    ct = array(line,"counts")[q].copy()
    if no_small:
        ct[:,array(line,"rare")] = 0
    x = array(line,"no_small" if no_small else "case")[q]
    return x - (ct@pooled)/ct.sum(1,keepdims=True)


def diff(z):
    return z[...,::2,:]-z[...,1::2,:]


def interaction(z):
    return diff(z[0]-z[1])


def pair_mask(cols,size):
    mask = np.ones((len(cols)//2,size),bool)
    ix = np.flatnonzero(cols>=0)
    mask[ix//2,cols[ix]]=False
    return mask


def directions(src,mask,means=None,ratio=None):
    p = len(mask)
    rows = src.reshape(2,p,2,-1).transpose(1,0,2,3).reshape(p,4,-1)
    allrows = [rows]
    if means is not None:
        allrows.append(np.broadcast_to(means,(p,*means.shape)))
    if ratio is not None:
        for z in ratio:
            allrows.append(rows*np.repeat(z,2,axis=0))
    return np.concatenate(allrows,axis=1)*mask[:,None,:]


class Frame:
    """Projection on the orthogonal complement of a masked row space."""
    def __init__(self,refs,mask):
        self.u = refs
        self.m = mask
        self.g = mask.sum(1)
        self.inv = paired_projection(lambda j:refs[j],refs@refs.transpose(0,2,1))

    def cross(self,z):
        return np.einsum("pbg,pg->pb",self.u,z)

    def remove(self,z):
        b = np.einsum("pij,pj->pi",self.inv,self.cross(z))
        return self.m*z-np.einsum("pi,pig->pg",b,self.u)

    def loss(self,z):
        c = self.cross(z)
        return (np.einsum("pg,pg,pg->p",z,z,self.m)-np.einsum("pi,pij,pj->p",c,self.inv,c))/self.g

    def components(self,v,truth_r):
        # V'PV after dropping one or two target coordinates and removing U.
        a = self.u.reshape(-1,self.u.shape[-1])@v
        a = a.reshape(*self.u.shape[:2],-1)
        projected = a.transpose(0,2,1)@self.inv@a
        gram = v.T@v - projected
        i,j = np.where(~self.m)
        if len(j):
            np.subtract.at(gram,i,v[j,:,None]*v[j,None,:])
        return gram,truth_r@v


def lowrank_gain(frame,components,z):
    """Per-pair loss reduction vs R=0. Evaluate each permutation before averaging."""
    gram,cross = components
    return np.einsum("pki,pki->pk",z,2*cross[:,None,:]-z@gram)/frame.g[:,None]


def top(z):
    mag = np.abs(z)
    ix = np.argpartition(-mag,49,axis=-1)[...,:50]
    lim = np.take_along_axis(mag,ix,axis=-1).min(-1,keepdims=True)
    ties = (mag>=lim).sum(-1)>50
    if ties.any():
        ix[ties] = np.argsort(-mag[ties],kind="stable",axis=-1)[:,:50]
    return ix


class FullMetrics:
    def __init__(self,truth,cols):
        self.mask = np.ones(truth.shape[1:],bool)
        k = np.flatnonzero(cols>=0)
        self.mask[k,cols[k]]=False
        self.pm = pair_mask(cols,truth.shape[-1])
        self.n = self.mask.sum(1)
        self.g = self.pm.sum(1)
        self.y = truth*self.mask
        self.my = self.y.sum(-1)/self.n
        self.norm = np.sqrt(np.maximum(0,(self.y**2).sum(-1)-self.n*self.my**2))
        self.wanted = top(self.y)
        self.sign = np.sign(np.take_along_axis(self.y,self.wanted,axis=-1))

    def score(self,pred):
        z = pred*self.mask
        mean = z.sum(-1)/self.n
        norm = np.sqrt(np.maximum(0,np.einsum("tpg,tpg->tp",z,z)-self.n*mean**2))
        den = self.norm*norm
        dot = np.einsum("tpg,tpg->tp",z,self.y)-self.n*mean*self.my
        corr = np.divide(dot,den,out=np.full_like(dot,np.nan),where=den>1e-15)
        ix = top(z)
        chosen = np.zeros(z.shape,bool)
        np.put_along_axis(chosen,ix,True,axis=-1)
        on = np.take_along_axis(chosen,self.wanted,axis=-1)
        sign = np.sign(np.take_along_axis(z,self.wanted,axis=-1))
        hit = on & (sign!=0) & (self.sign!=0)
        want = np.maximum(1,(self.sign!=0).sum(-1))
        err = z-self.y
        def avg(a):
            return a.reshape(2,-1,2).mean((0,2))
        d = err[0]-err[1]
        # Keep pair blocks intact even for single-perturbation metrics.
        return dict(mae=avg(np.abs(err).sum(-1)/self.n),pearson=avg(corr),
                    top=avg(hit.sum(-1)/want),signed=avg((hit&(self.sign==sign)).sum(-1)/want),
                    pair=(np.abs(diff(err))*self.pm).sum(-1).mean(0)/self.g,
                    s=(np.abs(err.mean(0)).sum(-1)/self.n).reshape(-1,2).mean(1),
                    d=(np.abs(d).sum(-1)/self.n).reshape(-1,2).mean(1),
                    i=(np.abs(diff(d))*self.pm).sum(-1)/self.g)


def coefficients(s,p):
    v = s["v"]
    zx = diff(s["src"].mean(0))@v
    a = p["a1"][0]-p["a1"][1]
    b = p["a2"][0]-p["a2"][1]
    return zx[:,None,:]*a,(zx@b).transpose(1,0,2)


def reconstruct(s,p,z,method):
    x = s["src"].mean(0)
    if method=="v4":
        return p["v4offset"][:,None,:]+p["v4alpha"][:,None,None]*z["v4"]
    if method=="compass":
        m = p["mean"]/np.maximum(np.linalg.norm(p["mean"],axis=1,keepdims=True),1e-15)
        return s["common"]+m[:,None,:]*s["beta"][None,:,None]
    if method=="mean":
        return np.broadcast_to(p["mean"][:,None,:],(2,*x.shape))
    if method.startswith("bi"):
        w = s["w"]
        return x+((x@w)@p[method][:,0]+p[method+"_offset"][:,0,None,:])@w.T
    idx = 1 if method in ("wrong1","wrong_all") else 0
    dx = x-p["mx"]
    slope = p["swap_alpha"][:,idx] if method=="wrong_all" else p["alpha"]
    if method=="nopair":
        slope = np.full(2,.3)
    base = p["mean"][:,None,:]+slope[:,None,None]*dx
    if method in ("base","nopair"):
        return base
    v = s["v"]
    a = dx@v
    if method in ("a1","wrong1","wrong_all"):
        c = a * p["a1"][:,idx,None,:]
    elif method=="a2":
        c = a @ p["a2"][:,idx]
    else:
        raise ValueError(method)
    return base+c@v.T

def assessment(s,p,z,truth,full=None,verify=False):
    x = s["src"].mean(0)
    cols = TARGET[s["q"]]
    mask = pair_mask(cols,x.shape[1])
    frame = Frame(directions(s["src"],mask,p["mean"]),mask)
    actual = interaction(truth)
    yr = frame.remove(actual)
    null = (yr**2).sum(1)/frame.g
    v = s["v"]
    c = frame.components(v,yr)
    a,b = coefficients(s,p)
    out = dict(null=null,nearest=p["nearest"].reshape(-1,2).mean(1))
    for name,zs in (("a1",a),("a2",b)):
        val = lowrank_gain(frame,c,zs)
        out[name] = val[:,0]
        out[name+"_wrong"] = val[:,1:101].mean(1)
        if zs.shape[1]>101:
            out[name+"_matched"] = val[:,101:].mean(1)
    if full is None:
        return out
    zx = diff(x)@v
    for key in ("random","rotated","first","raw"):
        w = {"random":s["random"],"rotated":v@s["rot"],"first":v[:,:1],"raw":v}[key]
        coef = diff(x)@w*(p[key][0]-p[key][1])
        out[key] = lowrank_gain(frame,frame.components(w,yr),coef[:,None,:])[:,0]
    w = s["w"]
    eig = frame.components(w,yr)
    for key in ("bi","bi001","bi01","bi10"):
        zz = ((diff(x)@w)@(p[key][0]-p[key][1])).transpose(1,0,2)
        vv = lowrank_gain(frame,eig,zz)
        out[key] = vv[:,0]
        if key=="bi":
            out["bi_wrong"] = vv[:,1:].mean(1)
    for name in ("expr","ab","sdgain","prog","v5","shuffled"):
        out[name] = null-frame.loss(interaction(z[name])-actual)
    out["expr_swap"] = null-frame.loss(-interaction(z["expr"])-actual)
    for name in ("a1","a2","base","bi","v4","compass","wrong_all","nopair"):
        pr = reconstruct(s,p,z,name)
        res = full.score(pr)
        for metric,value in res.items():
            out[name+"_"+metric] = value
        if verify:
            measured = null-frame.loss(interaction(pr)-actual)
            expected = out.get(name,np.zeros_like(null))
            if name=="wrong_all":
                expected = lowrank_gain(frame,c,a[:,1:2])[:,0]
            np.testing.assert_allclose(measured,expected,atol=2e-11)
    return out


def sensitivity(s,p,z,truth,kind):
    q = s["q"]
    ix = np.roll(np.arange(len(q)),-1) if kind=="roll" else np.arange(len(q))
    src = s["src"][:,ix]
    mask = pair_mask(TARGET[q[ix]],G)
    ratio = None
    if kind=="sd":
        ratio = z["context"][:,None,1,:]/np.maximum(s["context"][None,:,1,:],1e-8)
    frame = Frame(directions(src,mask,p["mean"],ratio),mask)
    yr = frame.remove(interaction(truth[:,ix]))
    c = frame.components(s["v"],yr)
    a = (diff(src.mean(0))@s["v"])[:,None,:]*(p["a1"][0]-p["a1"][1])
    g = lowrank_gain(frame,c,a)
    return {kind+"_a1":g[:,0],kind+"_wrong":g[:,1:101].mean(1)}

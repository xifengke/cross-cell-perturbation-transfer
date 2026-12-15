"""Small projected regressions. Only arrays passed explicitly can enter a fit."""
from itertools import permutations
import numpy as np

RCOND = 1e-10


def basis(x, k, center=True):
    """Economy right singular vectors via the row Gram matrix."""
    z = x-x.mean(0) if center else x
    e,w = np.linalg.eigh(z@z.T)
    if e[-k] <= max(e[-1]*1e-12, 0):
        raise ValueError("Insufficient rank in allowed source data")
    return z.T @ (w[:,::-1][:,:k]/np.sqrt(e[::-1][:k]))


def subspace(rows):
    _,s,vh = np.linalg.svd(rows, full_matrices=False)
    return vh[s > s[0]*RCOND]


def residual(z, rows):
    q = subspace(rows)
    return z-(z@q.T)@q


def paired_projection(ref, gram):
    """Batched (S S^T)^+ for short row bases with a direct SVD fallback."""
    e,w = np.linalg.eigh(gram)
    safe = e[:,0] > np.maximum(1e-8*e[:,-1], 0)
    out = np.empty_like(gram)
    out[safe] = (w[safe]/e[safe,None,:])@w[safe].transpose(0,2,1)
    for i in np.flatnonzero(~safe):
        m = np.linalg.pinv(ref(i),rcond=RCOND)
        out[i] = m.T@m
    return out


def mismatches(n,seed,reps,order=None):
    """Same permutation list for both targets. Order may stratify by source norm."""
    rng = np.random.Generator(np.random.PCG64(20261214+1000*seed+n))
    chunks = [np.arange(n)] if order is None else np.split(order,n//5)
    out = np.empty((reps,n),dtype=int)
    for p in out:
        for g in chunks:
            while True:
                a = rng.permutation(g)
                if np.all(a!=g):
                    p[g] = a
                    break
    return out


def slope(x,y):
    x0 = x-x.mean(0)
    e = np.sum(x0*x0)
    return (np.sum(x0*y)+.1*e)/(1.1*e) if e else 1.


def regression_inputs(sources,v):
    # Support only. The same source geometry applies to every permutation.
    _,n,g = sources.shape
    x = sources.mean(0)
    i,j = np.triu_indices(n,1)
    rows = sources.reshape(2*n,g)
    ix = np.stack([i,j,n+i,n+j],axis=1)
    gram = (rows@rows.T)[ix[:,:,None],ix[:,None,:]]
    inv = paired_projection(lambda a:rows[ix[a]],gram)
    sv = (rows@v)[ix]
    coeff = inv@sv
    gram_v = v.T@v - sv.transpose(0,2,1)@coeff
    scores = x@v
    return i,j,rows,ix,coeff,gram_v,scores[i]-scores[j],v


def projected_fit(geometry,y,perms,mixing=False):
    """Solve the same projected objective for identity and all wrong labels.

    Matrix B uses row convention. A 1 x k score vector d is mapped to d @ B.
    We never allocate a genes x genes projection or a perm x pair x genes array.
    """
    i,j,rows,ix,coeff,gram_v,d,v = geometry
    k = v.shape[1]
    vy,sy = y@v,y@rows.T
    # Contribution to H' r from any one support label for each pair.
    partial = vy[None,:,:] - sy.T[ix].transpose(0,2,1)@coeff
    if mixing:
        # Parameter order (input,output), C-order reshape.
        a = np.einsum("pi,pj,pkl->ikjl",d,d,gram_v,optimize=True).reshape(k*k,k*k)
        h = np.einsum("pi,pnk->pnik",d,partial).reshape(len(i),len(y),k*k)
    else:
        a = np.einsum("pi,pj,pij->ij",d,d,gram_v)
        h = partial*d[:,None,:]
    # Accumulate all pair differences into one linear map on assigned labels.
    lookup = np.zeros((len(y),len(y),len(a)))
    np.add.at(lookup,i,h)
    np.add.at(lookup,j,-h)
    rhs = lookup[np.arange(len(y)),perms].sum(1)
    reg = np.trace(a)/len(a)
    if reg<=0:
        return np.zeros_like(rhs)
    return np.linalg.solve(a+reg*np.eye(len(a)),rhs.T).T


def fit_target(geometry,y,perms):
    x = geometry[2].reshape(2,len(y),-1).mean(0)
    alpha = slope(x,y)
    diag = projected_fit(geometry,y,perms)
    full = projected_fit(geometry,y,perms,True)
    return dict(alpha=alpha,mean=y.mean(0),a1=diag,a2=full.reshape(len(perms),4,4))


def predict(x,mean_x,v,fit,method="a1",which=0):
    d = x-mean_x
    base = fit["mean"]+fit["alpha"]*d
    if method=="base":
        return base
    b = fit[method][which]
    z = d@v
    return base + (z*b if b.ndim==1 else z@b)@v.T


def bipert(x,y,w,mu,perms):
    # Local BiPert-FS. Orthogonal axes are fitted only on stacked training sources.
    u = x@w
    z = y@w
    u0,z0 = u-u.mean(0),z-z.mean(0)
    a = u0.T@u0
    gain = np.linalg.solve(a+mu*np.eye(len(a)),u0.T)
    db = gain@(z0[perms]-u0)
    shift = z.mean(0)-u.mean(0)-u.mean(0)@db
    return db,shift


def stability(train):
    a,b = (basis(t,4) for t in (train[::2],train[1::2]))
    overlap = a.T@b
    order = max(permutations(range(4)),key=lambda p:np.abs(overlap[range(4),p]).sum())
    rows = []
    for j,k in enumerate(order):
        aa,bb = a[:,j],b[:,k]
        ra,rb = (set(np.argsort(-np.abs(z),kind="stable")[:50]) for z in (aa,bb))
        keep = np.ones(len(aa),bool)
        keep[np.argmax(abs(aa))] = False
        cos = abs(aa[keep]@bb[keep])/(np.linalg.norm(aa[keep])*np.linalg.norm(bb[keep]))
        rows.append([abs(overlap[j,k]),len(ra&rb)/50,cos])
    angles = np.degrees(np.arccos(np.clip(np.linalg.svd(overlap,compute_uv=False),0,1)))
    return np.array(rows), angles
